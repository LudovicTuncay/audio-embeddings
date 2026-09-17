import argparse
import math
import sys
from collections.abc import Mapping
from datetime import timedelta
from numbers import Real
from pathlib import Path


def parse_slurm_time(time_str: str) -> timedelta:
    """Parse Slurm time strings into timedeltas."""
    days = 0
    if "-" in time_str:
        days_str, time_str = time_str.split("-")
        days = int(days_str)

    parts = list(map(int, time_str.split(":")))

    if len(parts) == 1:
        minutes = parts[0]
        hours = 0
        seconds = 0
    elif len(parts) == 2:
        minutes, seconds = parts
        hours = 0
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        raise ValueError(f"Invalid time format: {time_str}")

    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def format_timedelta(td: timedelta) -> str:
    """Format a timedelta as DD:HH:MM:SS for Lightning."""
    total_seconds = int(td.total_seconds())
    days, remainder = divmod(total_seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{days:02}:{hours:02}:{minutes:02}:{seconds:02}"


def select_qos(time_limit: timedelta) -> str:
    two_hours = timedelta(hours=2)
    twenty_hours = timedelta(hours=20)
    one_hundred_hours = timedelta(hours=100)

    if time_limit <= two_hours:
        return "qos_gpu_h100-dev"
    if time_limit <= twenty_hours:
        return "qos_gpu_h100-t3"
    if time_limit <= one_hundred_hours:
        return "qos_gpu_h100-t4"

    raise ValueError(
        "Requested time exceeds maximum supported QoS window (100h). "
        "Please request 100:00:00 or less."
    )


def resolve_qos_and_max_time(
    time_str: str,
    buffer_minutes: int = 10,
) -> tuple[str, str]:
    slurm_time_td = parse_slurm_time(time_str)
    qos = select_qos(slurm_time_td)
    buffer_time = timedelta(minutes=buffer_minutes)

    if slurm_time_td > buffer_time:
        max_time_td = slurm_time_td - buffer_time
    else:
        print(
            f"Warning: Requested time {time_str} is less than buffer ({buffer_minutes}m). Using full time."
        )
        max_time_td = slurm_time_td

    return qos, format_timedelta(max_time_td)


def parse_lightning_time(time_str: str) -> timedelta:
    """Parse Lightning's DD:HH:MM:SS duration format."""
    parts = time_str.split(":")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid Lightning duration {time_str!r}; expected DD:HH:MM:SS"
        )
    days, hours, minutes, seconds = map(int, parts)
    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def load_checkpoint_elapsed_time(checkpoint_path: str | Path) -> timedelta:
    """Read Lightning's accumulated training time from a resumable checkpoint."""
    import torch

    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint root must be a mapping")

    callbacks = checkpoint.get("callbacks")
    if not isinstance(callbacks, Mapping):
        raise ValueError("Checkpoint does not contain Lightning callback state")

    timer_state = callbacks.get("Timer")
    if not isinstance(timer_state, Mapping):
        raise ValueError("Checkpoint does not contain Lightning Timer state")

    elapsed_by_stage = timer_state.get("time_elapsed")
    if not isinstance(elapsed_by_stage, Mapping) or "train" not in elapsed_by_stage:
        raise ValueError("Checkpoint Timer state has no elapsed training time")

    elapsed_seconds = elapsed_by_stage["train"]
    if (
        isinstance(elapsed_seconds, bool)
        or not isinstance(elapsed_seconds, Real)
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds < 0
    ):
        raise ValueError(
            "Checkpoint Timer state contains an invalid elapsed training time: "
            f"{elapsed_seconds!r}"
        )
    return timedelta(seconds=float(elapsed_seconds))


def resolve_resume_max_time(
    checkpoint_path: str | Path,
    additional_time: str,
) -> str:
    """Add a new job's time allowance to a checkpoint's elapsed training time."""
    elapsed_time = load_checkpoint_elapsed_time(checkpoint_path)
    return format_timedelta(elapsed_time + parse_lightning_time(additional_time))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve cumulative Lightning max_time for a resumed job."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--additional-time", required=True)
    args = parser.parse_args()
    max_time = resolve_resume_max_time(args.checkpoint, args.additional_time)
    sys.stdout.write(f"{max_time}\n")


if __name__ == "__main__":
    main()
