#!/usr/bin/env python3
"""Create a validated local export; never uploads or starts a training run."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from omegaconf import OmegaConf  # noqa: E402

from src.hear.extraction import PRESETS  # noqa: E402
from src.hear.progress import WandbDownloadProgressRenderer  # noqa: E402
from src.hear.wandb_run import DEFAULT_CHECKPOINT_FILE  # noqa: E402
from src.huggingface.export import export_huggingface_checkpoint  # noqa: E402
from src.huggingface.export import export_huggingface_model  # noqa: E402
from src.huggingface.mock import create_mock_model  # noqa: E402
from src.huggingface.wandb import export_wandb_huggingface_model  # noqa: E402


def main(argv: Sequence[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--mock",
        metavar="VARIANT",
        help="E.g. best-rq-2, best-rq-2.1, best-rq-2.2, audio-jepa, best-rq-3",
    )
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Existing .safetensors or trusted Lightning .ckpt",
    )
    source.add_argument("--wandb-run", help="W&B entity/project/run_id or run URL")
    parser.add_argument(
        "--wandb-checkpoint",
        help=f"Checkpoint run-file path (default: {DEFAULT_CHECKPOINT_FILE})",
    )
    parser.add_argument(
        "--expected-step",
        type=int,
        help="Require this global_step in the saved checkpoint",
    )
    parser.add_argument(
        "--config", type=Path, help="Training run's resolved .hydra/config.yaml"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name", help="Display name for the generated model card"
    )
    parser.add_argument(
        "--extraction-preset", choices=sorted(PRESETS), default="overlap50_two_phase"
    )
    args = parser.parse_args(argv)
    if (args.mock or args.wandb_run) and args.config:
        parser.error("--mock and --wandb-run supply their own config; omit --config")
    if args.wandb_checkpoint and not args.wandb_run:
        parser.error("--wandb-checkpoint requires --wandb-run")
    if args.expected_step is not None and (args.mock or args.expected_step < 0):
        parser.error(
            "--expected-step must be nonnegative and requires a real checkpoint"
        )
    if args.checkpoint and not args.config:
        parser.error("--checkpoint requires --config from the matching training run")
    if args.wandb_run:
        with WandbDownloadProgressRenderer() as progress:
            return export_wandb_huggingface_model(
                args.wandb_run,
                output_dir=args.output_dir,
                checkpoint_name=args.wandb_checkpoint or DEFAULT_CHECKPOINT_FILE,
                model_name=args.model_name,
                extraction_preset=args.extraction_preset,
                expected_step=args.expected_step,
                progress_callback=progress.update,
            )
    if args.mock:
        config, model = create_mock_model(args.mock)
        return export_huggingface_model(
            training_config=config,
            state_dict=model.state_dict(),
            output_dir=args.output_dir,
            model_name=args.model_name or f"MOCK {args.mock}",
            extraction_preset=args.extraction_preset,
            mock=True,
        )
    return export_huggingface_checkpoint(
        checkpoint_path=args.checkpoint,
        training_config=OmegaConf.load(args.config),
        output_dir=args.output_dir,
        model_name=args.model_name or "Audio embeddings",
        extraction_preset=args.extraction_preset,
        expected_step=args.expected_step,
    )


if __name__ == "__main__":
    main()
