#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
from datetime import datetime

try:
    from .submit_naming import generate_wandb_name
    from .submit_template import render_script
    from .submit_timing import resolve_qos_and_max_time
except ImportError:
    from submit_naming import generate_wandb_name
    from submit_template import render_script
    from submit_timing import resolve_qos_and_max_time


def build_strategy_and_extra_args(
    gpus: int, unknown_args: list[str]
) -> tuple[str, str]:
    if gpus > 1:
        strategy = "ddp"
        extra_args_list = ["++trainer.sync_batchnorm=True"]
    else:
        strategy = "auto"
        extra_args_list = []

    for arg in unknown_args:
        if arg.startswith(("+", "~")):
            extra_args_list.append(arg)
        elif "=" in arg:
            extra_args_list.append("++" + arg)
        else:
            extra_args_list.append(arg)

    return strategy, " ".join(extra_args_list)


def get_override_value(unknown_args: list[str], key: str) -> str | None:
    """Return the last Hydra override value for a key, ignoring + prefixes."""
    for arg in reversed(unknown_args):
        normalized_arg = arg.lstrip("+")
        override_key, separator, value = normalized_arg.partition("=")
        if separator and override_key == key:
            value = value.strip("\"'")
            if value.lower() in {"", "none", "null"}:
                return None
            return value
    return None


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate and submit Slurm jobs for Audio Embeddings. "
            "WandB run names are generated from the experiment config "
            "(model, data, max_steps, effective batch size x GPUs, "
            "plus non-default variant tags), plus optional suffix."
        )
    )
    parser.add_argument(
        "experiment",
        type=str,
        help="Experiment config path (e.g., audio_jepa/baseline)",
    )
    parser.add_argument(
        "--gpus", type=int, default=1, help="Number of GPUs to request (default: 1)"
    )
    parser.add_argument(
        "--account",
        default=os.environ.get("SLURM_ACCOUNT", "YOUR_ACCOUNT"),
        help="Slurm account (defaults to SLURM_ACCOUNT or the site default).",
    )
    parser.add_argument(
        "--time",
        type=str,
        default="20:00:00",
        help=(
            "Slurm allocation limit (HH:MM:SS; default: 20:00:00). "
            "Lightning receives this duration minus --buffer-minutes. "
            "For resumed jobs, saved elapsed training time is added to that limit."
        ),
    )
    parser.add_argument(
        "--buffer-minutes",
        type=int,
        default=10,
        help="Time reserved for startup and shutdown (default: 10 minutes).",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        help=(
            "Optional suffix for WandB run name. "
            "Base name is derived from the experiment config: "
            "model + data + max_steps (k/m) + effective batch_size x GPUs, "
            "plus non-default variant tags."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated script without submitting",
    )
    parser.add_argument(
        "--ffmpeg-module",
        type=str,
        default="ffmpeg/6.1.1",
        help=(
            "FFmpeg environment module to load in the job script "
            "(default: ffmpeg/6.1.1)."
        ),
    )

    args, unknown = parser.parse_known_args()
    if not args.account or any(char.isspace() for char in args.account):
        parser.error("--account must be a non-empty account name without whitespace")
    if args.account == "YOUR_ACCOUNT" and not args.dry_run:
        parser.error("Set --account or SLURM_ACCOUNT before submitting a job")

    strategy, extra_args = build_strategy_and_extra_args(args.gpus, unknown)
    workdir = os.path.abspath(os.getcwd())

    config_path = os.path.join(
        workdir, "configs", "experiment", f"{args.experiment}.yaml"
    )
    wandb_name = generate_wandb_name(
        config_path,
        args.gpus,
        args.suffix,
        unknown_args=unknown,
    )

    job_name = wandb_name

    checkpoint_path = get_override_value(unknown, "ckpt_path")
    try:
        qos, max_time_str = resolve_qos_and_max_time(
            args.time, buffer_minutes=args.buffer_minutes
        )
    except Exception as e:
        raise ValueError(f"Invalid --time value '{args.time}': {e}") from e

    script_content = render_script(
        account=args.account,
        job_name=job_name,
        qos=qos,
        time=args.time,
        gpus=args.gpus,
        workdir=workdir,
        experiment=args.experiment,
        strategy=strategy,
        wandb_name=wandb_name,
        max_time=max_time_str,
        resume_checkpoint_path=shlex.quote(checkpoint_path or ""),
        ffmpeg_module=args.ffmpeg_module,
        extra_args=extra_args,
    )

    if args.dry_run:
        print("--- Dry Run: Generated Slurm Script ---")
        print(script_content)
        print("---------------------------------------")
        return

    script_dir = os.path.join(workdir, "slurm_scripts", ".generated")
    os.makedirs(script_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(script_dir, f"submit_{job_name}_{timestamp}.slurm")

    with open(filename, "w") as f:
        f.write(script_content)

    print(f"Generated script: {filename}")

    try:
        result = subprocess.run(
            ["sbatch", filename], check=True, capture_output=True, text=True
        )
        print(f"Submission successful: {result.stdout.strip()}")
    except subprocess.CalledProcessError as e:
        print("Error: Submission failed!")
        print(f"Stderr: {e.stderr}")


if __name__ == "__main__":
    main()
