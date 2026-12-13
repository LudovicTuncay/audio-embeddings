from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import rootutils
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from threadpoolctl import threadpool_limits

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.hear.evaluator import run_hear_evaluation  # noqa: E402
from src.hear.export import export_wandb_run_artifact  # noqa: E402
from src.hear.progress import WandbDownloadProgressRenderer  # noqa: E402
from src.hear.wandb_run import DEFAULT_CHECKPOINT_FILE  # noqa: E402


def prepare_evaluation_argv(argv: Sequence[str]) -> list[str]:
    """Resolve evaluator-specific flags and return arguments for Hydra."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--wandb-run")
    parser.add_argument("--wandb-checkpoint", default=DEFAULT_CHECKPOINT_FILE)
    parser.add_argument(
        "--output-dir",
        "--artifact-output-dir",
        dest="artifact_output_dir",
        type=Path,
        default=Path("artifacts/hear"),
    )
    parser.add_argument("--export-validation-seconds", type=float, default=1.0)
    options, hydra_args = parser.parse_known_args(list(argv))
    if options.wandb_run is None:
        return list(argv)
    if any(argument.startswith("artifact=") for argument in hydra_args):
        raise ValueError("Do not combine --wandb-run with an artifact= override")

    with WandbDownloadProgressRenderer() as progress:
        artifact_path = export_wandb_run_artifact(
            options.wandb_run,
            output_dir=options.artifact_output_dir,
            checkpoint_name=options.wandb_checkpoint,
            validation_seconds=options.export_validation_seconds,
            progress_callback=progress.update,
        )
    return [*hydra_args, f"artifact={artifact_path.resolve()}"]


def _tasks(value: Any) -> str | list[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, ListConfig)):
        return [str(task) for task in value]
    raise ValueError("tasks must be an explicit list or 'all'")


@hydra.main(version_base="1.3", config_path="../configs", config_name="hear.yaml")
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    if int(config.cpu_threads) <= 0:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(int(config.cpu_threads))
    with threadpool_limits(limits=int(config.cpu_threads)):
        _evaluate(config)


def _evaluate(config: DictConfig) -> None:
    result = run_hear_evaluation(
        artifact_path=Path(config.artifact),
        tasks=_tasks(config.tasks),
        hear_root=Path(config.data.root),
        results_root=Path(config.results_root),
        extraction_preset=str(config.extraction.preset),
        device=str(config.device),
        grid_points=int(config.probe.grid_points),
        extraction_workers=int(config.extraction.workers),
        extraction_prefetch_factor=int(config.extraction.prefetch_factor),
        max_parallel_probes=int(config.probe.max_parallel),
        probe_gpu_memory_reserve_mb=int(config.probe.gpu_memory_reserve_mb),
        probe_min_gpu_memory_per_worker_mb=int(
            config.probe.min_gpu_memory_per_worker_mb
        ),
        load_probe_data_in_memory=bool(config.probe.load_data_in_memory),
        probe_max_ram_cache_gb=float(config.probe.max_ram_cache_gb),
        probe_pin_memory=bool(config.probe.pin_memory),
        probe_gpu_cache=bool(config.probe.gpu_cache),
        probe_max_gpu_cache_gb=float(config.probe.max_gpu_cache_gb),
        retain_embeddings=bool(config.extraction.retain_embeddings),
        extraction_async_write=bool(config.extraction.async_write),
        keep_encoder_on_device=bool(config.extraction.keep_encoder_on_device),
        resume_probes=bool(config.probe.resume),
        progress_interval_seconds=float(config.progress_interval_seconds),
        confirm_full_download=bool(config.data.confirm_full_download),
        wandb_mode=str(config.wandb.mode),
    )
    print(f"Combined result: {result}")


if __name__ == "__main__":
    sys.argv[1:] = prepare_evaluation_argv(sys.argv[1:])
    main()
