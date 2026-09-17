#!/usr/bin/env python3
"""Plan balanced YT-Temporal-1B production ranges from a benchmark report."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from rich.console import Console
from rich.table import Table


DEFAULT_TARGET_WAVS = 100_000_000
DEFAULT_JOBS = 4
DEFAULT_FOLDERS_PER_BATCH = 4
CONSOLE = Console()


@dataclass(frozen=True)
class BatchRange:
    start: int
    stop: int


@dataclass(frozen=True)
class ProductionPlan:
    target_wavs: int
    existing_batches: int
    planned_batches: int
    folders_per_batch: int
    estimated_wavs_per_batch: float
    estimated_seconds_per_batch: float
    estimated_output_bytes_per_batch: float
    ranges: tuple[BatchRange, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate how many four-prefix batches reach a WAV target and print "
            "independently submittable Slurm commands."
        )
    )
    parser.add_argument("--benchmark-report", type=Path, required=True)
    parser.add_argument("--target-wavs", type=int, default=DEFAULT_TARGET_WAVS)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument(
        "--existing-batches",
        type=int,
        default=0,
        help=(
            "Already completed leading batches. Generated ranges begin at this "
            "index (default: 0)."
        ),
    )
    parser.add_argument(
        "--folders-per-batch",
        type=int,
        default=DEFAULT_FOLDERS_PER_BATCH,
    )
    parser.add_argument(
        "--slurm-script",
        default="slurm_scripts/yt1b_webdataset.slurm",
    )
    parser.add_argument(
        "--write-plan",
        type=Path,
        help="Optionally write the computed plan as JSON.",
    )
    return parser.parse_args()


def balanced_ranges(total: int, jobs: int) -> tuple[BatchRange, ...]:
    if total < 1:
        raise ValueError("total must be >= 1")
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    jobs = min(jobs, total)
    base, remainder = divmod(total, jobs)
    ranges: list[BatchRange] = []
    start = 0
    for job_index in range(jobs):
        length = base + (job_index < remainder)
        stop = start + length
        ranges.append(BatchRange(start, stop))
        start = stop
    return tuple(ranges)


def plan_from_report(
    report: dict[str, object],
    target_wavs: int,
    jobs: int,
    folders_per_batch: int,
    existing_batches: int = 0,
) -> ProductionPlan:
    if target_wavs < 1:
        raise ValueError("--target-wavs must be >= 1")
    if jobs < 1:
        raise ValueError("--jobs must be >= 1")
    if folders_per_batch < 1:
        raise ValueError("--folders-per-batch must be >= 1")
    if existing_batches < 0:
        raise ValueError("--existing-batches must be >= 0")
    if report.get("dataset") != "YT-Temporal-1B":
        raise ValueError("Benchmark report is not for YT-Temporal-1B")

    selection = report["prefix_folder_selection"]
    measured = report["measured"]
    timing = report["timing_seconds"]
    assert isinstance(selection, dict)
    assert isinstance(measured, dict)
    assert isinstance(timing, dict)
    selected_folders = int(selection["selected_count"])
    total_folders = int(selection["total_count"])
    measured_wavs = int(measured["kept_chunks"])
    measured_output_bytes = int(measured["output_bytes"])
    measured_seconds = float(timing["conversion"])
    if selected_folders < 1 or measured_wavs < 1 or measured_seconds <= 0:
        raise ValueError("Benchmark report contains no usable production measurement")

    scale = folders_per_batch / selected_folders
    wavs_per_batch = measured_wavs * scale
    seconds_per_batch = measured_seconds * scale
    bytes_per_batch = measured_output_bytes * scale
    planned_batches = math.ceil(target_wavs / wavs_per_batch)
    available_batches = total_folders // folders_per_batch
    if planned_batches > available_batches:
        raise ValueError(
            f"Target requires about {planned_batches} batches, but only "
            f"{available_batches} complete batches are available"
        )
    if existing_batches >= planned_batches:
        raise ValueError(
            f"The target requires about {planned_batches} batches, which is not "
            f"greater than --existing-batches={existing_batches}"
        )
    new_batch_count = planned_batches - existing_batches
    relative_ranges = balanced_ranges(new_batch_count, jobs)
    return ProductionPlan(
        target_wavs=target_wavs,
        existing_batches=existing_batches,
        planned_batches=planned_batches,
        folders_per_batch=folders_per_batch,
        estimated_wavs_per_batch=wavs_per_batch,
        estimated_seconds_per_batch=seconds_per_batch,
        estimated_output_bytes_per_batch=bytes_per_batch,
        ranges=tuple(
            BatchRange(
                start=batch_range.start + existing_batches,
                stop=batch_range.stop + existing_batches,
            )
            for batch_range in relative_ranges
        ),
    )


def format_duration(seconds: float) -> str:
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s"


def format_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    unit_index = 0
    while value >= 1024 and unit_index < len(units) - 1:
        value /= 1024
        unit_index += 1
    return f"{value:,.2f} {units[unit_index]}"


def print_plan(plan: ProductionPlan, slurm_script: str) -> None:
    table = Table(title="YT-Temporal-1B production plan")
    table.add_column("Metric", style="cyan")
    table.add_column("Estimate", justify="right")
    table.add_row("Target WAVs", f"{plan.target_wavs:,}")
    table.add_row("Existing batches", f"{plan.existing_batches:,}")
    table.add_row("Planned batches", f"{plan.planned_batches:,}")
    table.add_row("Folders per batch", f"{plan.folders_per_batch:,}")
    table.add_row("WAVs per batch", f"{plan.estimated_wavs_per_batch:,.0f}")
    table.add_row(
        "Expected WAVs",
        f"{plan.planned_batches * plan.estimated_wavs_per_batch:,.0f}",
    )
    table.add_row(
        "Expected output",
        format_bytes(plan.planned_batches * plan.estimated_output_bytes_per_batch),
    )
    table.add_row(
        "Expected aggregate wall time",
        format_duration(plan.planned_batches * plan.estimated_seconds_per_batch),
    )
    CONSOLE.print(table)

    CONSOLE.print("\nSubmit each command separately:")
    for batch_range in plan.ranges:
        estimated_seconds = (
            batch_range.stop - batch_range.start
        ) * plan.estimated_seconds_per_batch
        CONSOLE.print(
            f"\n# [{batch_range.start}, {batch_range.stop}) "
            f"approximately {format_duration(estimated_seconds)}"
        )
        CONSOLE.print(
            "sbatch "
            f"--job-name=yt1b-wds-{batch_range.start:04d}-{batch_range.stop:04d} "
            f"{slurm_script} {batch_range.start} {batch_range.stop} "
            f"{plan.planned_batches}"
        )
        if estimated_seconds > 10 * 3600:
            CONSOLE.print(
                "[yellow]This estimate exceeds the Slurm script's 10-hour limit. "
                "Use more jobs, or rerun this command after timeout to resume.[/yellow]"
            )


def main() -> None:
    args = parse_args()
    report_path = args.benchmark_report.expanduser().resolve()
    report = json.loads(report_path.read_text())
    plan = plan_from_report(
        report,
        target_wavs=args.target_wavs,
        jobs=args.jobs,
        folders_per_batch=args.folders_per_batch,
        existing_batches=args.existing_batches,
    )
    print_plan(plan, args.slurm_script)
    if args.write_plan is not None:
        output_path = args.write_plan.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    **asdict(plan),
                    "benchmark_report": str(report_path),
                },
                indent=2,
            )
            + "\n"
        )
        CONSOLE.print(f"\nPlan written to {output_path}")


if __name__ == "__main__":
    main()
