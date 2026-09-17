#!/usr/bin/env python3
"""Benchmark YT-Temporal-1B prefix folders as a WAV WebDataset."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import time

import rootutils
from rich.progress import BarColumn
from rich.progress import MofNCompleteColumn
from rich.progress import Progress
from rich.progress import TextColumn
from rich.progress import TimeElapsedColumn
from rich.table import Table

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.benchmark_yt180m_webdataset import _ffmpeg_version  # noqa: E402
from scripts.benchmark_yt180m_webdataset import available_cpu_count  # noqa: E402
from scripts.benchmark_yt180m_webdataset import build_report  # noqa: E402
from scripts.benchmark_yt180m_webdataset import CONSOLE  # noqa: E402
from scripts.benchmark_yt180m_webdataset import format_bytes  # noqa: E402
from scripts.benchmark_yt180m_webdataset import format_duration  # noqa: E402
from scripts.benchmark_yt180m_webdataset import load_input_manifest  # noqa: E402
from scripts.benchmark_yt180m_webdataset import PCM_BYTES_PER_SAMPLE  # noqa: E402
from scripts.benchmark_yt180m_webdataset import prepare_output_dir  # noqa: E402
from scripts.benchmark_yt180m_webdataset import run_conversion  # noqa: E402
from scripts.benchmark_yt180m_webdataset import TarShardWriter  # noqa: E402
from scripts.benchmark_yt180m_webdataset import verify_shards  # noqa: E402
from scripts.benchmark_yt180m_webdataset import WorkerConfig  # noqa: E402


DEFAULT_DATASET_ROOT = Path("/path/to/datasets/YT-Temporal-1B")
DEFAULT_FOLDERS_PER_BATCH = 4
DEFAULT_WORKERS = 96
DEFAULT_PROJECTED_WAV_COUNT = 90_000_000
DEFAULT_SHUFFLE_BUFFER_SAMPLES = 100_000
DEFAULT_MIN_ACTIVE_FRACTION = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark complete two-character prefix folders from YT-Temporal-1B "
            "using the production WAV and WebDataset settings."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Dataset root containing videos/ (default: {DEFAULT_DATASET_ROOT}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "New benchmark output directory. By default, create a timestamped "
            "directory under $SCRATCH/YT-Temporal-1B-webdataset/benchmarks/."
        ),
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        help=(
            "Reuse a newline-delimited MP4 manifest instead of discovering a prefix "
            "folder batch."
        ),
    )
    parser.add_argument(
        "--folders-per-batch",
        type=int,
        default=DEFAULT_FOLDERS_PER_BATCH,
        help=(
            "Complete two-character prefix folders selected per benchmark "
            f"(default: {DEFAULT_FOLDERS_PER_BATCH})."
        ),
    )
    parser.add_argument(
        "--folder-batch-index",
        type=int,
        default=0,
        help=(
            "Zero-based batch in the seeded prefix-folder order. Batch 0 with eight "
            "folders contains the same first four folders as batch 0 with four."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for prefix selection and FFmpeg work order (default: 0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Parallel single-threaded FFmpeg workers (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--silence-threshold-db", type=float, default=-50.0)
    parser.add_argument("--activity-window-ms", type=int, default=100)
    parser.add_argument(
        "--min-active-fraction",
        type=float,
        default=DEFAULT_MIN_ACTIVE_FRACTION,
    )
    parser.add_argument("--shard-size-gib", type=float, default=1.0)
    parser.add_argument(
        "--shuffle-buffer-samples",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER_SAMPLES,
        help=(
            "Streaming pre-shard shuffle capacity in retained WAVs "
            f"(default: {DEFAULT_SHUFFLE_BUFFER_SAMPLES})."
        ),
    )
    parser.add_argument(
        "--project-total-wavs",
        type=int,
        default=DEFAULT_PROJECTED_WAV_COUNT,
        help=(
            "Fixed output target for runtime and storage projection "
            f"(default: {DEFAULT_PROJECTED_WAV_COUNT})."
        ),
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip the post-benchmark tar member verification pass.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.folders_per_batch < 1:
        raise ValueError("--folders-per-batch must be >= 1")
    if args.folder_batch_index < 0:
        raise ValueError("--folder-batch-index must be >= 0")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.ffmpeg_threads < 1:
        raise ValueError("--ffmpeg-threads must be >= 1")
    if args.sample_rate < 1:
        raise ValueError("--sample-rate must be >= 1")
    if args.chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be > 0")
    if args.activity_window_ms < 1:
        raise ValueError("--activity-window-ms must be >= 1")
    if not 0.0 <= args.min_active_fraction <= 1.0:
        raise ValueError("--min-active-fraction must be in [0, 1]")
    if args.shard_size_gib <= 0:
        raise ValueError("--shard-size-gib must be > 0")
    if args.shuffle_buffer_samples < 0:
        raise ValueError("--shuffle-buffer-samples must be >= 0")
    if args.project_total_wavs < 1:
        raise ValueError("--project-total-wavs must be >= 1")


def resolve_output_dir(output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.expanduser().resolve()

    scratch = os.environ.get("SCRATCH")
    if not scratch:
        raise RuntimeError("--output-dir is required when $SCRATCH is not set")
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(scratch)
        / "YT-Temporal-1B-webdataset"
        / "benchmarks"
        / f"{timestamp}-{os.getpid()}"
    )


def prefix_directories(videos_dir: Path) -> list[Path]:
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {videos_dir}")
    directories = sorted(
        (path for path in videos_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    if not directories:
        raise RuntimeError(f"No prefix directories found under {videos_dir}")
    return directories


def discover_prefix_folder_batch(
    videos_dir: Path,
    folders_per_batch: int,
    folder_batch_index: int,
    seed: int,
) -> tuple[list[Path], list[str], int]:
    directories = prefix_directories(videos_dir)
    rng = random.Random(seed)
    rng.shuffle(directories)
    start = folder_batch_index * folders_per_batch
    if start >= len(directories):
        raise ValueError(
            f"Folder batch {folder_batch_index} starts at {start}, but only "
            f"{len(directories)} prefix folders exist"
        )
    selected_directories = directories[start : start + folders_per_batch]
    paths: list[Path] = []

    with Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        transient=True,
        console=CONSOLE,
    ) as progress:
        task_id = progress.add_task(
            "Enumerating prefix folders",
            total=len(selected_directories),
        )
        for directory in selected_directories:
            folder_paths = sorted(
                (
                    Path(entry.path)
                    for entry in os.scandir(directory)
                    if entry.is_file(follow_symlinks=True)
                    and entry.name.lower().endswith(".mp4")
                ),
                key=lambda path: path.name,
            )
            paths.extend(folder_paths)
            progress.advance(task_id)

    if not paths:
        raise RuntimeError(
            "Selected prefix folders contain no MP4 files: "
            + ", ".join(path.name for path in selected_directories)
        )
    rng.shuffle(paths)
    return (
        paths,
        [path.name for path in selected_directories],
        len(directories),
    )


def project_complete_inventory(
    total_prefix_folders: int,
    selected_prefix_folders: int,
    selected_videos: int,
    measured_wavs: int,
    conversion_seconds: float,
    output_bytes: int,
) -> dict[str, int | float]:
    scale = total_prefix_folders / selected_prefix_folders
    return {
        "folder_scale": scale,
        "estimated_videos": round(selected_videos * scale),
        "estimated_wavs": round(measured_wavs * scale),
        "wall_seconds_at_measured_throughput": conversion_seconds * scale,
        "output_bytes": round(output_bytes * scale),
    }


def print_summary(report: dict[str, object]) -> None:
    measured = report["measured"]
    configuration = report["configuration"]
    projection = report["projection"]
    selection = report["prefix_folder_selection"]
    full_projection = report["full_inventory_projection"]
    timing = report["timing_seconds"]
    assert isinstance(measured, dict)
    assert isinstance(configuration, dict)
    assert isinstance(projection, dict)
    assert isinstance(selection, dict)
    assert isinstance(full_projection, dict)
    assert isinstance(timing, dict)

    table = Table(title="YT-Temporal-1B WebDataset benchmark")
    table.add_column("Metric", style="cyan")
    table.add_column("Measured", justify="right")
    table.add_row(
        "Prefix folders",
        f"{selection['selected_count']:,} selected / {selection['total_count']:,} total",
    )
    table.add_row("Selected prefixes", ", ".join(selection["names"]))
    table.add_row(
        "Videos",
        f"{measured['successful_videos']:,} successful / "
        f"{measured['attempted_videos']:,} attempted",
    )
    table.add_row(
        "Conversion wall time",
        format_duration(float(timing["conversion"])),
    )
    table.add_row(
        "Video throughput",
        f"{float(measured['videos_per_second']):,.2f} videos/s",
    )
    table.add_row(
        "Aggregate throughput",
        f"{float(measured['realtime_factor']):,.1f}x realtime",
    )
    table.add_row(
        "Average CPU utilization",
        f"{float(measured['average_cpu_utilization_percent']):,.1f}%",
    )
    table.add_row(
        "Average read throughput",
        f"{format_bytes(float(measured['average_read_bytes_per_second']))}/s",
    )
    table.add_row(
        "Average write throughput",
        f"{format_bytes(float(measured['average_write_bytes_per_second']))}/s",
    )
    table.add_row("Full 10 s chunks", f"{measured['full_chunks']:,}")
    table.add_row("Retained chunks", f"{measured['kept_chunks']:,}")
    table.add_row("Silent chunks removed", f"{measured['silent_chunks']:,}")
    table.add_row(
        "Created audio",
        f"{float(measured['created_audio_hours']):,.2f} h",
    )
    table.add_row("Output shards", f"{measured['shards']:,}")
    table.add_row("Output size", format_bytes(float(measured["output_bytes"])))
    shuffle = measured["shuffle_buffer"]
    assert isinstance(shuffle, dict)
    table.add_row(
        "Peak shuffle buffer",
        (
            f"{int(shuffle['peak_samples']):,} WAVs / "
            f"{format_bytes(float(shuffle['peak_bytes']))}"
        ),
    )

    table.add_section()
    table.add_row(
        "Estimated complete local videos",
        f"{int(full_projection['estimated_videos']):,}",
    )
    table.add_row(
        "Estimated complete local WAVs",
        f"{int(full_projection['estimated_wavs']):,}",
    )
    table.add_row(
        "Projected complete-local time",
        format_duration(float(full_projection["wall_seconds_at_measured_throughput"])),
    )
    table.add_row(
        "Projected complete-local size",
        format_bytes(float(full_projection["output_bytes"])),
    )

    table.add_section()
    projected_target_seconds = projection["wall_seconds_at_measured_throughput"]
    projected_target_bytes = projection["output_bytes"]
    table.add_row(
        f"Projected time for {int(projection['assumed_total_wavs']):,} WAVs",
        (
            format_duration(float(projected_target_seconds))
            if projected_target_seconds is not None
            else "unavailable"
        ),
    )
    table.add_row(
        "Projected target audio",
        f"{float(projection['created_audio_hours']):,.2f} h",
    )
    table.add_row(
        "Projected target size",
        (
            format_bytes(float(projected_target_bytes))
            if projected_target_bytes is not None
            else "unavailable"
        ),
    )
    table.add_row("Workers", f"{configuration['workers']}")
    CONSOLE.print(table)
    CONSOLE.print(
        "[yellow]The complete-local projection scales selected prefix folders "
        "linearly. Repeat with a different folder batch before final planning.[/yellow]"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)

    ffmpeg_path = shutil.which(args.ffmpeg)
    if ffmpeg_path is None:
        raise FileNotFoundError(
            f"FFmpeg executable not found: {args.ffmpeg}. Load ffmpeg/8.1."
        )
    ffmpeg_version = _ffmpeg_version(ffmpeg_path)
    output_dir = resolve_output_dir(args.output_dir)
    prepare_output_dir(output_dir)
    videos_dir = args.dataset_root.expanduser().resolve() / "videos"

    discovery_start = time.perf_counter()
    if args.input_manifest is None:
        paths, selected_prefixes, total_prefix_folders = discover_prefix_folder_batch(
            videos_dir=videos_dir,
            folders_per_batch=args.folders_per_batch,
            folder_batch_index=args.folder_batch_index,
            seed=args.seed,
        )
    else:
        paths = load_input_manifest(
            manifest_path=args.input_manifest.expanduser().resolve(),
            videos_dir=videos_dir,
            max_videos=None,
        )
        selected_prefixes = sorted({path.parent.name for path in paths})
        total_prefix_folders = len(prefix_directories(videos_dir))
    discovery_seconds = time.perf_counter() - discovery_start

    manifest_path = output_dir / "selected-videos.txt"
    manifest_path.write_text("".join(f"{path}\n" for path in paths))
    prefixes_path = output_dir / "selected-prefixes.txt"
    prefixes_path.write_text("".join(f"{prefix}\n" for prefix in selected_prefixes))

    CONSOLE.print(
        f"Selected [bold]{len(paths):,}[/bold] videos from "
        f"[bold]{len(selected_prefixes)}[/bold] prefix folders in "
        f"{discovery_seconds:.2f}s."
    )
    CONSOLE.print(f"Prefixes: {', '.join(selected_prefixes)}")
    CONSOLE.print(f"Output: [bold]{output_dir}[/bold]")
    CONSOLE.print(
        f"Workers: {args.workers}; FFmpeg threads per worker: {args.ffmpeg_threads}"
    )
    estimated_shuffle_bytes = (
        args.shuffle_buffer_samples
        * round(args.sample_rate * args.chunk_seconds)
        * PCM_BYTES_PER_SAMPLE
    )
    CONSOLE.print(
        f"Pre-shard shuffle buffer: {args.shuffle_buffer_samples:,} WAVs "
        f"(approximately {format_bytes(estimated_shuffle_bytes)} of PCM)"
    )
    available_cpus = available_cpu_count()
    CONSOLE.print(f"CPUs available through process affinity: {available_cpus}")
    CONSOLE.print(ffmpeg_version)

    worker_config = WorkerConfig(
        ffmpeg=ffmpeg_path,
        sample_rate=args.sample_rate,
        chunk_seconds=args.chunk_seconds,
        silence_threshold_db=args.silence_threshold_db,
        activity_window_ms=args.activity_window_ms,
        min_active_fraction=args.min_active_fraction,
        ffmpeg_threads=args.ffmpeg_threads,
    )
    writer = TarShardWriter(
        output_dir=output_dir,
        max_size_bytes=round(args.shard_size_gib * 1024**3),
    )
    stats, failures, conversion_seconds, shuffle_stats = run_conversion(
        paths=paths,
        config=worker_config,
        workers=args.workers,
        available_cpus=available_cpus,
        writer=writer,
        shuffle_buffer_samples=args.shuffle_buffer_samples,
        shuffle_seed=args.seed,
    )

    failures_path = output_dir / "failures.jsonl"
    failures_path.write_text(
        "".join(
            json.dumps(
                {
                    "path": failure.path,
                    "error": failure.error,
                    "decoded_seconds": failure.decoded_seconds,
                }
            )
            + "\n"
            for failure in failures
        )
    )

    verification: dict[str, int] | None = None
    verification_seconds = 0.0
    if not args.skip_verification:
        verification_start = time.perf_counter()
        verification = verify_shards(writer.records)
        verification_seconds = time.perf_counter() - verification_start
        if (
            verification["members"] != stats.kept_chunks
            or verification["duplicates"] != 0
            or verification["invalid_members"] != 0
        ):
            raise RuntimeError(
                "Shard verification failed: "
                f"expected_members={stats.kept_chunks}, {verification}"
            )

    args.max_videos = len(paths)
    report = build_report(
        args=args,
        output_dir=output_dir,
        paths=paths,
        stats=stats,
        records=writer.records,
        discovery_seconds=discovery_seconds,
        conversion_seconds=conversion_seconds,
        verification_seconds=verification_seconds,
        verification=verification,
        ffmpeg_path=ffmpeg_path,
        ffmpeg_version=ffmpeg_version,
        available_cpus=available_cpus,
        shuffle_stats=shuffle_stats,
    )
    full_projection = project_complete_inventory(
        total_prefix_folders=total_prefix_folders,
        selected_prefix_folders=len(selected_prefixes),
        selected_videos=len(paths),
        measured_wavs=stats.kept_chunks,
        conversion_seconds=conversion_seconds,
        output_bytes=sum(record.bytes for record in writer.records),
    )
    report["dataset"] = "YT-Temporal-1B"
    report["prefix_folder_selection"] = {
        "seed": args.seed,
        "batch_index": (
            args.folder_batch_index if args.input_manifest is None else None
        ),
        "folders_per_batch": (
            args.folders_per_batch if args.input_manifest is None else None
        ),
        "selected_count": len(selected_prefixes),
        "total_count": total_prefix_folders,
        "names": selected_prefixes,
    }
    report["full_inventory_projection"] = full_projection
    report_path = output_dir / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print_summary(report)
    CONSOLE.print(f"Detailed report: [bold]{report_path}[/bold]")
    CONSOLE.print(f"Selected prefixes: [bold]{prefixes_path}[/bold]")
    CONSOLE.print(f"Reusable input manifest: [bold]{manifest_path}[/bold]")
    if failures:
        CONSOLE.print(
            f"[yellow]{len(failures):,} videos failed; see {failures_path}.[/yellow]"
        )


if __name__ == "__main__":
    main()
