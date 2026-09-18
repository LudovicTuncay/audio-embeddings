"""Export a W&B run using its saved configuration and checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from omegaconf import OmegaConf

from src.hear.artifacts import sha256_file
from src.hear.wandb_run import DEFAULT_CHECKPOINT_FILE
from src.hear.wandb_run import WandbDownloadProgress
from src.hear.wandb_run import download_wandb_training_run
from src.hear.wandb_run import normalize_wandb_checkpoint_name
from src.hear.wandb_run import normalize_wandb_run_reference
from src.huggingface.export import export_huggingface_checkpoint


def export_wandb_huggingface_model(
    run_reference: str,
    *,
    output_dir: Path,
    checkpoint_name: str = DEFAULT_CHECKPOINT_FILE,
    model_name: str | None = None,
    extraction_preset: str = "overlap50_two_phase",
    expected_step: int | None = None,
    api: Any | None = None,
    progress_callback: Callable[[WandbDownloadProgress], None] | None = None,
) -> Path:
    """Download only export inputs, validate the bundle and remove temporary data."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    run_path = normalize_wandb_run_reference(run_reference)
    checkpoint_name = normalize_wandb_checkpoint_name(checkpoint_name)
    if expected_step is not None and expected_step < 0:
        raise ValueError("expected_step cannot be negative")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".wandb-hf-run-", dir=output_dir.parent
    ) as temporary:
        downloaded = download_wandb_training_run(
            run_path,
            Path(temporary),
            checkpoint_name=checkpoint_name,
            api=api,
            progress_callback=progress_callback,
            require_overrides=False,
        )
        config_path = downloaded.training_run_dir / ".hydra/config.yaml"
        config = OmegaConf.load(config_path)
        return export_huggingface_checkpoint(
            checkpoint_path=downloaded.checkpoint_path,
            training_config=config,
            output_dir=output_dir,
            model_name=model_name or downloaded.experiment_name,
            extraction_preset=extraction_preset,
            expected_step=expected_step,
            source={
                "wandb_run": {
                    "path": downloaded.run_path,
                    "name": downloaded.experiment_name,
                    "checkpoint_name": downloaded.source_checkpoint_name,
                },
                "training_config_sha256": sha256_file(config_path),
                "configured_max_steps": OmegaConf.select(config, "trainer.max_steps"),
            },
        )
