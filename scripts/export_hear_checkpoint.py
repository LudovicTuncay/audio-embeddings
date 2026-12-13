#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.hear.export import export_checkpoint_artifact  # noqa: E402
from src.hear.export import export_wandb_run_artifact  # noqa: E402
from src.hear.progress import WandbDownloadProgressRenderer  # noqa: E402
from src.hear.wandb_run import DEFAULT_CHECKPOINT_FILE  # noqa: E402

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a portable inference-only HEAR artifact."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--wandb-run",
        help="W&B run path entity/project/run_id or full run URL.",
    )
    parser.add_argument("--training-run-dir", type=Path)
    parser.add_argument("--experiment-preset")
    parser.add_argument("--experiment-name")
    parser.add_argument(
        "--wandb-checkpoint",
        default=DEFAULT_CHECKPOINT_FILE,
        help=(
            "Checkpoint run-file path used with --wandb-run "
            f"(default: {DEFAULT_CHECKPOINT_FILE}, or the unique WSD final checkpoint)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/hear"))
    parser.add_argument("--validation-seconds", type=float, default=1.0)
    return parser


def _print_artifact(artifact_path: Path) -> None:
    manifest = json.loads((artifact_path / "manifest.json").read_text())
    log.info("Exported HEAR artifact: %s", artifact_path)
    log.info("Experiment: %s", manifest["experiment_name"])
    log.info(
        "Adapter: %s / %s",
        manifest["adapter"]["adapter_key"],
        manifest["adapter"]["model_target"],
    )
    log.info("Model sampling rate: %s Hz", manifest["adapter"]["sample_rate"])


def main(argv: Sequence[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.wandb_run:
        if args.training_run_dir is not None or args.experiment_preset:
            parser.error(
                "--wandb-run already supplies the training configuration; do not "
                "combine it with --training-run-dir or --experiment-preset"
            )
        if args.experiment_name:
            parser.error(
                "--wandb-run uses the actual W&B run name; do not pass "
                "--experiment-name"
            )
        with WandbDownloadProgressRenderer() as progress:
            artifact_path = export_wandb_run_artifact(
                args.wandb_run,
                output_dir=args.output_dir,
                checkpoint_name=args.wandb_checkpoint,
                validation_seconds=args.validation_seconds,
                progress_callback=progress.update,
            )
    else:
        try:
            artifact_path = export_checkpoint_artifact(
                checkpoint_path=args.checkpoint,
                output_dir=args.output_dir,
                training_run_dir=args.training_run_dir,
                experiment_preset=args.experiment_preset,
                experiment_name=args.experiment_name,
                validation_seconds=args.validation_seconds,
            )
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))

    _print_artifact(artifact_path)
    return artifact_path


if __name__ == "__main__":
    main()
