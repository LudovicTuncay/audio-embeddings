import glob
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from collections.abc import Mapping
from typing import Any

import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities import rank_zero_only
from lightning_utilities.core.rank_zero import rank_zero_warn
from safetensors.torch import save_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def convert_checkpoint_to_safetensors(
    checkpoint_path: Path,
    safetensors_path: Path | None = None,
    *,
    whitening_config: Mapping[str, Any] | None = None,
    device: torch.device | None = None,
) -> Path:
    """Convert a Lightning checkpoint to a weights-only safetensors file."""

    checkpoint_path = Path(checkpoint_path)
    safetensors_path = (
        Path(safetensors_path)
        if safetensors_path is not None
        else checkpoint_path.with_suffix(".safetensors")
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    provenance = checkpoint.get("hear_provenance", {})
    metadata = {str(key): str(value) for key, value in provenance.items()}
    if "global_step" in checkpoint:
        metadata["global_step"] = str(checkpoint["global_step"])
    clean_state_dict = {
        key: value.detach().clone().contiguous()
        for key, value in state_dict.items()
        if isinstance(value, torch.Tensor)
    }

    # Release the full optimizer state before constructing the calibration encoder.
    del checkpoint, state_dict

    if whitening_config is not None:
        from src.utils.embedding_whitening import fit_checkpoint_whitening

        weights, fit_metadata = fit_checkpoint_whitening(
            whitening_config, clean_state_dict, device or torch.device("cpu")
        )
        clean_state_dict.update(weights)
        metadata.update(fit_metadata)

    safetensors_path.parent.mkdir(parents=True, exist_ok=True)
    # WSD uses the presence of the weights file as its completion marker.
    with TemporaryDirectory(dir=safetensors_path.parent) as staging_dir:
        staged = Path(staging_dir) / safetensors_path.name
        staged_sidecar = staged.with_suffix(".safetensors.provenance.json")
        save_file(clean_state_dict, staged, metadata=metadata)
        sidecar = {
            **metadata,
            "checkpoint_filename": checkpoint_path.name,
            "checkpoint_sha256": _sha256(checkpoint_path),
            "safetensors_filename": safetensors_path.name,
            "safetensors_sha256": _sha256(staged),
        }
        staged_sidecar.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        staged_sidecar.replace(Path(f"{safetensors_path}.provenance.json"))
        staged.replace(safetensors_path)
    return safetensors_path


class SafetensorsCallback(Callback):
    """
    Export saved checkpoints at fit end and optionally at training epoch end.

    Full .ckpt files retain optimizer state for resuming training. Disabling
    epoch-end exports defers weight conversion and hashing until finalization.
    """

    def __init__(
        self,
        cleanup_orphan_safetensors: bool = False,
        export_on_train_epoch_end: bool = True,
    ) -> None:
        self.cleanup_orphan_safetensors = cleanup_orphan_safetensors
        self.export_on_train_epoch_end = export_on_train_epoch_end

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        if self.export_on_train_epoch_end and trainer.checkpoint_callback:
            self._convert_checkpoints(trainer.checkpoint_callback.dirpath)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["hear_provenance"] = self._training_provenance(trainer, pl_module)

    @staticmethod
    def _training_provenance(trainer, pl_module):
        run_name = None
        for logger in getattr(trainer, "loggers", ()):
            name = getattr(logger, "name", None)
            if isinstance(name, str) and name:
                run_name = name
                break
        sample_rate = None
        if hasattr(pl_module, "spectrogram"):
            sample_rate = getattr(pl_module.spectrogram.mel_spec, "sample_rate", None)
        if sample_rate is None and hasattr(pl_module, "section_sampler"):
            sample_rate = getattr(pl_module.section_sampler, "sample_rate", None)
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                check=False,
                text=True,
            ).stdout.strip()
        except OSError:
            revision = ""
        hydra_config_name = ""
        hydra_overrides = "[]"
        try:
            from hydra.core.hydra_config import HydraConfig

            if HydraConfig.initialized():
                hydra_config = HydraConfig.get()
                hydra_config_name = str(hydra_config.job.config_name or "")
                hydra_overrides = json.dumps(list(hydra_config.overrides.task))
        except (AttributeError, TypeError, ValueError):
            pass
        return {
            "wandb_run_name": run_name or "",
            "model_target": (
                f"{pl_module.__class__.__module__}.{pl_module.__class__.__name__}"
            ),
            "model_sample_rate": "" if sample_rate is None else str(sample_rate),
            "global_step": str(getattr(trainer, "global_step", "")),
            "git_revision": revision,
            "hydra_config_name": hydra_config_name,
            "hydra_overrides": hydra_overrides,
        }

    @rank_zero_only
    def on_fit_end(self, trainer, pl_module):
        if trainer.checkpoint_callback:
            self._convert_checkpoints(trainer.checkpoint_callback.dirpath)

    def _convert_checkpoints(self, dirpath):
        if not dirpath or not os.path.exists(dirpath):
            return

        # Find all .ckpt files
        ckpt_files = glob.glob(os.path.join(dirpath, "*.ckpt"))
        ckpt_stems = {
            os.path.splitext(os.path.basename(ckpt_path))[0] for ckpt_path in ckpt_files
        }

        if self.cleanup_orphan_safetensors:
            safetensors_files = glob.glob(os.path.join(dirpath, "*.safetensors"))
            for safetensors_path in safetensors_files:
                base_name = os.path.splitext(os.path.basename(safetensors_path))[0]
                if base_name not in ckpt_stems:
                    try:
                        os.remove(safetensors_path)
                        Path(f"{safetensors_path}.provenance.json").unlink(
                            missing_ok=True
                        )
                    except OSError as exc:
                        rank_zero_warn(
                            f"Failed to remove orphan safetensors file {safetensors_path}: {exc}"
                        )

        for ckpt_path in ckpt_files:
            # Construct safetensors path
            base_name = os.path.splitext(os.path.basename(ckpt_path))[0]
            sf_path = os.path.join(dirpath, f"{base_name}.safetensors")

            # Check if we should convert:
            # 1. If safetensors doesn't exist
            # 2. Or if ckpt is newer than safetensors (e.g. last.ckpt was updated)
            should_convert = False
            if not os.path.exists(sf_path):
                should_convert = True
            else:
                if os.path.getmtime(ckpt_path) > os.path.getmtime(sf_path):
                    should_convert = True

            if should_convert:
                try:
                    # We accept unsafe loading here because training produced this file.
                    convert_checkpoint_to_safetensors(
                        Path(ckpt_path),
                        Path(sf_path),
                    )

                except Exception as e:
                    rank_zero_warn(f"Failed to convert {ckpt_path} to safetensors: {e}")
