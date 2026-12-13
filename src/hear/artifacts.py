from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from safetensors.torch import save_file

from src.hear.adapters import AdapterSpec
from src.hear.adapters import HearEncoderAdapter
from src.hear.adapters import build_encoder_adapter
from src.hear.adapters import resolve_adapter_spec
from src.hear.results import slugify_experiment_name

ARTIFACT_SCHEMA_VERSION = 1


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_state(
    checkpoint_path: Path,
    *,
    infer_step_from_filename: bool = True,
) -> tuple[dict[str, torch.Tensor], int | None, dict[str, str]]:
    suffix = checkpoint_path.suffix.lower()
    metadata: dict[str, str] = {}
    if suffix == ".safetensors":
        state_dict = load_file(checkpoint_path, device="cpu")
        with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
        step_value = metadata.get("global_step")
        step = int(step_value) if step_value is not None else None
    elif suffix == ".ckpt":
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        raw_state = checkpoint.get("state_dict", checkpoint)
        if not isinstance(raw_state, Mapping):
            raise ValueError(f"Checkpoint {checkpoint_path} has no state_dict")
        state_dict = {
            str(key): value
            for key, value in raw_state.items()
            if isinstance(value, torch.Tensor)
        }
        raw_step = checkpoint.get("global_step")
        step = int(raw_step) if raw_step is not None else None
        provenance = checkpoint.get("hear_provenance")
        if isinstance(provenance, Mapping):
            metadata = {str(key): str(value) for key, value in provenance.items()}
    else:
        raise ValueError(
            f"Unsupported checkpoint type {checkpoint_path.suffix!r}; "
            "expected .ckpt or .safetensors"
        )

    if step is None and infer_step_from_filename:
        match = re.search(r"step[=-]([0-9]+)", checkpoint_path.stem)
        if match:
            step = int(match.group(1))
    return state_dict, step, metadata


def _git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _artifact_name(
    experiment_name: str,
    step: int | None,
    checkpoint_hash: str,
) -> str:
    checkpoint_id = (
        f"step-{step}-{checkpoint_hash[:8]}"
        if step is not None
        else f"sha-{checkpoint_hash[:8]}"
    )
    return f"{slugify_experiment_name(experiment_name)}__{checkpoint_id}"


def _json_config(config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(config):
            value = OmegaConf.to_container(config, resolve=True)
            if not isinstance(value, dict):
                raise ValueError("Resolved training configuration must be a mapping")
            return value
    except ImportError:
        pass
    return json.loads(json.dumps(config))


def _sanitized_inference_config(config: Mapping[str, Any]) -> dict[str, Any]:
    model = config["model"]
    target = model["_target_"]
    net = model["net"]
    if target.endswith("BestRQ3Module"):
        sanitized_net = {
            "feature_encoder": net["feature_encoder"],
            "sampling": {"sample_rate": net["sampling"]["sample_rate"]},
            "encoder": net["encoder"],
        }
        sanitized_model = {"_target_": target, "net": sanitized_net}
    else:
        sanitized_net = {
            "spectrogram": net["spectrogram"],
            "patch_embed": net["patch_embed"],
            "encoder": net["encoder"],
        }
        sanitized_model = {
            "_target_": target,
            "spectrogram_adjustment_mode": model.get(
                "spectrogram_adjustment_mode", "pad"
            ),
            "net": sanitized_net,
        }
    return {
        "data": {"target_sample_rate": config["data"]["target_sample_rate"]},
        "model": sanitized_model,
    }


def export_hear_artifact(
    *,
    checkpoint_path: Path,
    training_config: Mapping[str, Any],
    experiment_name: str,
    training_experiment: str | None,
    wandb_run_path: str | None = None,
    wandb_checkpoint_name: str | None = None,
    hydra_overrides: list[str] | None = None,
    output_dir: Path,
    validation_seconds: float = 1.0,
    reuse_existing: bool = False,
) -> Path:
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not experiment_name.strip():
        raise ValueError(
            "The original W&B experiment name is required; model-family fallback is disabled"
        )
    training_config = _json_config(training_config)
    config = _sanitized_inference_config(training_config)
    spec = resolve_adapter_spec(config)
    source_state, step, checkpoint_metadata = _checkpoint_state(checkpoint_path)
    checkpoint_hash = sha256_file(checkpoint_path)

    output_dir = Path(output_dir)
    artifact_path = output_dir / _artifact_name(
        experiment_name,
        step,
        checkpoint_hash,
    )
    if artifact_path.exists():
        if reuse_existing:
            _, manifest = load_hear_artifact(artifact_path)
            if manifest["checkpoint"]["sha256"] != checkpoint_hash:
                raise ValueError(
                    f"Existing HEAR artifact checkpoint mismatch at {artifact_path}"
                )
            if manifest["experiment_name"] != experiment_name:
                raise ValueError(
                    f"Existing HEAR artifact experiment mismatch at {artifact_path}"
                )
            existing_wandb_path = (manifest.get("wandb_run") or {}).get("path")
            if existing_wandb_path != wandb_run_path:
                raise ValueError(
                    f"Existing HEAR artifact W&B run mismatch at {artifact_path}"
                )
            return artifact_path
        raise FileExistsError(
            f"Artifact already exists at {artifact_path}; choose another output directory"
        )
    adapter = build_encoder_adapter(config, source_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = Path(
        tempfile.mkdtemp(prefix=f".{artifact_path.name}.", dir=output_dir)
    )
    try:
        weights_path = temporary_path / "model.safetensors"
        canonical_state = {
            key: value.detach().cpu().clone().contiguous()
            for key, value in adapter.state_dict().items()
        }
        save_file(
            canonical_state,
            weights_path,
            metadata={
                "schema_version": str(ARTIFACT_SCHEMA_VERSION),
                "experiment_name": experiment_name,
                "model_target": spec.model_target,
                "adapter_key": spec.adapter_key,
                "global_step": "" if step is None else str(step),
            },
        )
        weights_hash = sha256_file(weights_path)

        adapter = build_encoder_adapter(config, canonical_state)
        validation_samples = max(1, round(spec.sample_rate * validation_seconds))
        with torch.inference_mode():
            validation = adapter.extract(
                torch.zeros(1, validation_samples),
                preset_name="native_one_phase",
            )
        if validation.timestamp_embeddings.ndim != 2:
            raise RuntimeError(
                "Artifact validation did not produce timestamp embeddings"
            )
        if validation.timestamp_embeddings.shape[-1] != spec.embedding_dim:
            raise RuntimeError(
                "Artifact embedding dimension mismatch: "
                f"expected {spec.embedding_dim}, got "
                f"{validation.timestamp_embeddings.shape[-1]}"
            )
        if not torch.isfinite(validation.timestamp_embeddings).all():
            raise RuntimeError("Artifact validation produced non-finite embeddings")

        exporter_git_revision = _git_revision()
        training_git_revision = checkpoint_metadata.get("git_revision") or None
        manifest = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "experiment_name": experiment_name,
            "experiment_slug": slugify_experiment_name(experiment_name),
            "wandb_run": (
                {
                    "name": experiment_name,
                    "path": wandb_run_path,
                    **(
                        {"checkpoint_name": wandb_checkpoint_name}
                        if wandb_checkpoint_name is not None
                        else {}
                    ),
                }
                if wandb_run_path is not None
                else None
            ),
            "training_experiment": training_experiment,
            "hydra_overrides": list(hydra_overrides or []),
            "adapter": spec.to_dict(),
            "training_config": config,
            **(
                {"config_recovery": training_config["config_recovery"]}
                if "config_recovery" in training_config
                else {}
            ),
            "checkpoint": {
                "source_name": checkpoint_path.name,
                "sha256": checkpoint_hash,
                "step": step,
                "metadata": checkpoint_metadata,
            },
            "weights": {
                "filename": weights_path.name,
                "sha256": weights_hash,
            },
            "git_revision": training_git_revision,
            "exporter_git_revision": exporter_git_revision,
            "validation": {
                "seconds": validation_seconds,
                "timestamp_count": validation.timestamp_embeddings.shape[0],
                "embedding_dim": validation.timestamp_embeddings.shape[1],
            },
        }
        (temporary_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        temporary_path.replace(artifact_path)
    except BaseException:
        shutil.rmtree(temporary_path, ignore_errors=True)
        raise
    return artifact_path


def load_hear_artifact(
    artifact_path: Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[HearEncoderAdapter, dict[str, Any]]:
    artifact_path = Path(artifact_path)
    manifest = load_hear_manifest(artifact_path)
    weights_path = artifact_path / manifest["weights"]["filename"]
    state_dict = load_file(weights_path, device="cpu")
    adapter = build_encoder_adapter(manifest["training_config"], state_dict).to(device)
    return adapter.eval(), manifest


def load_hear_manifest(artifact_path: Path) -> dict[str, Any]:
    """Validate an artifact without constructing its encoder."""

    artifact_path = Path(artifact_path)
    manifest_path = artifact_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing HEAR artifact manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported HEAR artifact schema {manifest.get('schema_version')!r}"
        )
    weights_path = artifact_path / manifest["weights"]["filename"]
    actual_hash = sha256_file(weights_path)
    if actual_hash != manifest["weights"]["sha256"]:
        raise ValueError(f"HEAR artifact weights checksum mismatch at {weights_path}")
    config = manifest["training_config"]
    adapter_metadata = dict(manifest["adapter"])
    adapter_metadata["supported_phase_offsets_samples"] = tuple(
        adapter_metadata["supported_phase_offsets_samples"]
    )
    adapter_spec = AdapterSpec(**adapter_metadata)
    resolved_spec = resolve_adapter_spec(config)
    if resolved_spec != adapter_spec:
        raise ValueError(
            "Artifact adapter metadata does not match its model configuration"
        )
    return manifest
