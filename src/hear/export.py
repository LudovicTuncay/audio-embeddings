from __future__ import annotations

import errno
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open

from src.hear.artifacts import export_hear_artifact
from src.hear.artifacts import load_hear_manifest
from src.hear.wandb_run import DEFAULT_CHECKPOINT_FILE
from src.hear.wandb_run import FALLBACK_CHECKPOINT_FILE
from src.hear.wandb_run import WandbDownloadProgress
from src.hear.wandb_run import download_wandb_training_run
from src.hear.wandb_run import normalize_wandb_checkpoint_name
from src.hear.wandb_run import normalize_wandb_run_reference
from src.hear.wsd_config import is_wsd_checkpoint

log = logging.getLogger(__name__)


def _cleanup_temporary_run(path: Path, *, attempts: int = 5) -> None:
    """Remove a downloaded run, tolerating delayed directory updates on mounts."""

    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError as error:
            retryable = error.errno in {errno.EBUSY, errno.ENOTEMPTY}
            if not retryable or attempt == attempts - 1:
                log.warning(
                    "Could not remove temporary W&B run directory %s: %s", path, error
                )
                return
            time.sleep(0.1 * (attempt + 1))


def checkpoint_provenance(checkpoint_path: Path) -> dict[str, str]:
    if checkpoint_path.suffix == ".safetensors":
        with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
            return dict(handle.metadata() or {})
    if checkpoint_path.suffix != ".ckpt":
        return {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint.get("hear_provenance", {})
    return (
        {str(key): str(value) for key, value in provenance.items()}
        if isinstance(provenance, Mapping)
        else {}
    )


def load_run_config(training_run_dir: Path) -> tuple[DictConfig, list[str]]:
    hydra_dir = training_run_dir / ".hydra"
    config_path = hydra_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Could not discover the training configuration at {config_path}. "
            "Pass --experiment-preset for a legacy checkpoint."
        )
    config = OmegaConf.load(config_path)
    overrides_path = hydra_dir / "overrides.yaml"
    overrides = OmegaConf.load(overrides_path) if overrides_path.is_file() else []
    return config, [str(value) for value in overrides]


def compose_preset(experiment_preset: str) -> tuple[DictConfig, list[str]]:
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "configs"
    override = f"experiment={experiment_preset}"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name="train.yaml", overrides=[override])
    return config, [override]


def _value(config: Any, path: str) -> Any:
    return OmegaConf.select(config, path, default=None)


def _experiment_selection(overrides: list[str]) -> str | None:
    for override in reversed(overrides):
        normalized = override.lstrip("+")
        if normalized.startswith("experiment="):
            return normalized.partition("=")[2]
    return None


def export_checkpoint_artifact(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    training_run_dir: Path | None = None,
    experiment_preset: str | None = None,
    experiment_name: str | None = None,
    source_experiment_name: str | None = None,
    wandb_run_path: str | None = None,
    wandb_checkpoint_name: str | None = None,
    validation_seconds: float = 1.0,
    reuse_existing: bool = False,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    if training_run_dir is not None:
        config, overrides = load_run_config(training_run_dir)
    elif experiment_preset:
        config, overrides = compose_preset(experiment_preset)
    else:
        raise ValueError("Provide training_run_dir or experiment_preset")

    provenance = checkpoint_provenance(checkpoint_path)
    resolved_experiment_name = (
        source_experiment_name
        or experiment_name
        or _value(config, "logger.wandb.name")
        or provenance.get("wandb_run_name")
    )
    if not resolved_experiment_name:
        raise ValueError(
            "The original training W&B run name could not be recovered. "
            "Pass experiment_name explicitly; encoder-family fallback is disabled."
        )
    target_sample_rate = _value(config, "data.target_sample_rate")
    if target_sample_rate is None:
        raise ValueError(
            "The training configuration has no data.target_sample_rate; "
            "the model input rate cannot be inferred safely."
        )
    selected = {
        "model": OmegaConf.to_container(config.model, resolve=True),
        "data": {"target_sample_rate": int(target_sample_rate)},
    }
    if config.get("config_recovery") is not None:
        selected["config_recovery"] = OmegaConf.to_container(
            config.config_recovery, resolve=True
        )
    return export_hear_artifact(
        checkpoint_path=checkpoint_path,
        training_config=selected,
        experiment_name=str(resolved_experiment_name),
        training_experiment=_experiment_selection(overrides) or experiment_preset,
        wandb_run_path=wandb_run_path,
        wandb_checkpoint_name=wandb_checkpoint_name,
        hydra_overrides=overrides,
        output_dir=output_dir,
        validation_seconds=validation_seconds,
        reuse_existing=reuse_existing,
    )


def _find_existing_wandb_artifact(
    output_dir: Path,
    *,
    run_path: str,
    checkpoint_name: str,
) -> Path | None:
    """Return a validated portable artifact exported from this W&B input."""

    if not output_dir.is_dir():
        return None
    wsd_artifacts = []
    for manifest_path in sorted(output_dir.glob("*/manifest.json")):
        try:
            candidate = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        wandb_source = candidate.get("wandb_run") or {}
        if wandb_source.get("path") != run_path:
            continue
        cached_checkpoint = wandb_source.get("checkpoint_name")
        if cached_checkpoint is None:
            if checkpoint_name != DEFAULT_CHECKPOINT_FILE:
                continue
            cached_checkpoint = candidate.get("checkpoint", {}).get("source_name")
            requested_checkpoint = PurePosixPath(checkpoint_name).name
        else:
            requested_checkpoint = checkpoint_name
        accepted_checkpoints = {requested_checkpoint}
        if checkpoint_name == DEFAULT_CHECKPOINT_FILE:
            accepted_checkpoints.add(FALLBACK_CHECKPOINT_FILE)
        if cached_checkpoint not in accepted_checkpoints:
            if checkpoint_name == DEFAULT_CHECKPOINT_FILE and is_wsd_checkpoint(
                str(cached_checkpoint)
            ):
                wsd_artifacts.append(manifest_path.parent)
            continue
        load_hear_manifest(manifest_path.parent)
        return manifest_path.parent
    if len(wsd_artifacts) == 1:
        load_hear_manifest(wsd_artifacts[0])
        return wsd_artifacts[0]
    return None


def export_wandb_run_artifact(
    run_reference: str,
    *,
    output_dir: Path = Path("artifacts/hear"),
    checkpoint_name: str = DEFAULT_CHECKPOINT_FILE,
    validation_seconds: float = 1.0,
    api: Any | None = None,
    progress_callback: Callable[[WandbDownloadProgress], None] | None = None,
) -> Path:
    """Download one W&B run and export its portable HEAR artifact."""

    output_dir = Path(output_dir)
    run_path = normalize_wandb_run_reference(run_reference)
    checkpoint_name = normalize_wandb_checkpoint_name(checkpoint_name)
    existing_artifact = _find_existing_wandb_artifact(
        output_dir,
        run_path=run_path,
        checkpoint_name=checkpoint_name,
    )
    if existing_artifact is not None:
        return existing_artifact
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=".wandb-hear-run-",
            dir=output_dir,
        )
    )
    try:
        downloaded = download_wandb_training_run(
            run_path,
            temporary_dir,
            checkpoint_name=checkpoint_name,
            api=api,
            progress_callback=progress_callback,
        )
        return export_checkpoint_artifact(
            checkpoint_path=downloaded.checkpoint_path,
            output_dir=output_dir,
            training_run_dir=downloaded.training_run_dir,
            source_experiment_name=downloaded.experiment_name,
            wandb_run_path=downloaded.run_path,
            wandb_checkpoint_name=downloaded.source_checkpoint_name,
            validation_seconds=validation_seconds,
            reuse_existing=True,
        )
    finally:
        _cleanup_temporary_run(temporary_dir)
