#!/usr/bin/env python3
"""Create a resumable, shuffled YT-Temporal-1B WebDataset batch range."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any
from typing import Iterator

import rootutils
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.benchmark_yt180m_webdataset import AggregateStats  # noqa: E402
from scripts.benchmark_yt180m_webdataset import BoundedShuffleBuffer  # noqa: E402
from scripts.benchmark_yt180m_webdataset import TarShardWriter  # noqa: E402
from scripts.benchmark_yt180m_webdataset import WorkerConfig  # noqa: E402
from scripts.benchmark_yt180m_webdataset import available_cpu_count  # noqa: E402
from scripts.benchmark_yt180m_webdataset import format_bytes  # noqa: E402
from scripts.benchmark_yt180m_webdataset import iter_video_results  # noqa: E402
from scripts.benchmark_yt1b_webdataset import prefix_directories  # noqa: E402
from scripts.create_yt180m_webdataset import atomic_write_json  # noqa: E402
from scripts.create_yt180m_webdataset import atomic_write_text  # noqa: E402
from scripts.create_yt180m_webdataset import batch_input_digest  # noqa: E402
from scripts.create_yt180m_webdataset import ensure_run_configuration  # noqa: E402


SCHEMA_VERSION = 1
DEFAULT_DATASET_ROOT = Path("/path/to/datasets/YT-Temporal-1B")
DEFAULT_FOLDERS_PER_BATCH = 4
DEFAULT_WORKERS = 96
DEFAULT_SHUFFLE_BUFFER_SAMPLES = 100_000
CONSOLE = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an explicit half-open range of deterministic YT-Temporal-1B "
            "prefix-folder batches into resumable WAV-only WebDataset shards."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-start", type=int, required=True)
    parser.add_argument(
        "--batch-stop",
        type=int,
        required=True,
        help="Exclusive batch index.",
    )
    parser.add_argument(
        "--planned-batches",
        type=int,
        required=True,
        help=(
            "Total number of batches in the intended dataset. Root finalization "
            "occurs only after batches [0, planned-batches) are complete."
        ),
    )
    parser.add_argument(
        "--folders-per-batch",
        type=int,
        default=DEFAULT_FOLDERS_PER_BATCH,
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--shuffle-buffer-samples",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER_SAMPLES,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--silence-threshold-db", type=float, default=-50.0)
    parser.add_argument("--activity-window-ms", type=int, default=100)
    parser.add_argument("--min-active-fraction", type=float, default=0.25)
    parser.add_argument("--shard-size-gib", type=float, default=1.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_start < 0:
        raise ValueError("--batch-start must be >= 0")
    if args.batch_stop <= args.batch_start:
        raise ValueError("--batch-stop must be greater than --batch-start")
    if args.planned_batches < 1:
        raise ValueError("--planned-batches must be >= 1")
    if args.batch_stop > args.planned_batches:
        raise ValueError("--batch-stop must be <= --planned-batches")
    if args.folders_per_batch < 1:
        raise ValueError("--folders-per-batch must be >= 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.shuffle_buffer_samples < 1:
        raise ValueError("--shuffle-buffer-samples must be >= 1")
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


def ordered_prefix_directories(videos_dir: Path, seed: int) -> list[Path]:
    directories = prefix_directories(videos_dir)
    random.Random(seed).shuffle(directories)
    return directories


def batch_prefix_directories(
    directories: list[Path],
    batch_index: int,
    folders_per_batch: int,
) -> list[Path]:
    start = batch_index * folders_per_batch
    selected = directories[start : start + folders_per_batch]
    if len(selected) != folders_per_batch:
        raise ValueError(
            f"Batch {batch_index} requires prefix positions "
            f"[{start}, {start + folders_per_batch}), but only "
            f"{len(directories)} prefix folders exist"
        )
    return selected


def list_batch_videos(
    directories: list[Path],
    batch_index: int,
    seed: int,
) -> list[Path]:
    paths: list[Path] = []
    for directory in directories:
        paths.extend(
            sorted(
                (
                    Path(entry.path)
                    for entry in os.scandir(directory)
                    if entry.is_file(follow_symlinks=True)
                    and entry.name.lower().endswith(".mp4")
                ),
                key=lambda path: path.name,
            )
        )
    if not paths:
        raise RuntimeError(
            f"Batch {batch_index} contains no MP4 files in: "
            + ", ".join(path.name for path in directories)
        )
    random.Random(seed + batch_index * 1_000_003).shuffle(paths)
    return paths


def count_batch_videos(directories: list[Path]) -> int:
    return sum(
        1
        for directory in directories
        for entry in os.scandir(directory)
        if entry.is_file(follow_symlinks=True) and entry.name.lower().endswith(".mp4")
    )


def _ffmpeg_version(ffmpeg_path: str) -> str:
    result = subprocess.run(
        [ffmpeg_path, "-version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines()[0]


def build_run_configuration(
    args: argparse.Namespace,
    dataset_root: Path,
    output_root: Path,
    ordered_directories: list[Path],
    ffmpeg_version: str,
) -> dict[str, Any]:
    prefix_names = [path.name for path in ordered_directories]
    prefix_sha256 = hashlib.sha256(
        "".join(f"{name}\n" for name in prefix_names).encode()
    ).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "YT-Temporal-1B",
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "prefix_folder_count": len(prefix_names),
        "prefix_order_sha256": prefix_sha256,
        "folders_per_batch": args.folders_per_batch,
        "workers": args.workers,
        "shuffle_buffer_samples": args.shuffle_buffer_samples,
        "seed": args.seed,
        "ffmpeg_version": ffmpeg_version,
        "ffmpeg_threads": args.ffmpeg_threads,
        "sample_rate": args.sample_rate,
        "chunk_seconds": args.chunk_seconds,
        "silence_threshold_db": args.silence_threshold_db,
        "activity_window_ms": args.activity_window_ms,
        "min_active_fraction": args.min_active_fraction,
        "shard_size_gib": args.shard_size_gib,
    }


@contextmanager
def exclusive_lock(
    path: Path,
    description: str,
    *,
    blocking: bool = False,
) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock_file:
        operation = fcntl.LOCK_EX
        if not blocking:
            operation |= fcntl.LOCK_NB
        try:
            fcntl.flock(lock_file.fileno(), operation)
        except BlockingIOError as error:
            raise RuntimeError(f"{description} is already running: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def ensure_dataset_plan(
    output_root: Path,
    requested_batches: int,
    configuration_fingerprint: str,
) -> int:
    """Create or monotonically expand the dataset completion boundary."""
    plan_path = output_root / "dataset-plan.json"
    state_lock = output_root / "locks" / "dataset-state.lock"
    with exclusive_lock(state_lock, "Dataset state", blocking=True):
        previous_batches: int | None = None
        if plan_path.is_file():
            existing = json.loads(plan_path.read_text())
            if existing.get("configuration_fingerprint") != configuration_fingerprint:
                raise RuntimeError(f"Dataset plan configuration mismatch: {plan_path}")
            previous_batches = int(existing["planned_batches"])

        effective_batches = max(requested_batches, previous_batches or 0)
        if previous_batches == effective_batches:
            return effective_batches

        if previous_batches is not None:
            success_path = output_root / "_SUCCESS.json"
            if success_path.is_file():
                history_dir = output_root / "history"
                history_dir.mkdir(parents=True, exist_ok=True)
                os.replace(
                    success_path,
                    history_dir / f"_SUCCESS-{previous_batches:06d}.json",
                )

        payload = {
            "schema_version": SCHEMA_VERSION,
            "configuration_fingerprint": configuration_fingerprint,
            "planned_batches": effective_batches,
            "previous_planned_batches": previous_batches,
            "updated_at": datetime.now(tz=UTC).isoformat(),
        }
        atomic_write_json(plan_path, payload)
        if previous_batches is not None:
            CONSOLE.print(
                f"[bold green]Expanded dataset plan from {previous_batches} to "
                f"{effective_batches} batches.[/bold green]"
            )
            CONSOLE.print(
                "[yellow]The existing shards.txt remains the last completed "
                "snapshot until the expanded plan finishes.[/yellow]"
            )
        return effective_batches


def _load_completed_batch(
    batch_dir: Path,
    input_count: int,
    input_sha256: str,
    configuration_fingerprint: str,
) -> dict[str, Any] | None:
    if not batch_dir.exists():
        return None
    marker_path = batch_dir / "batch.json"
    if not marker_path.is_file():
        raise RuntimeError(f"Completed batch has no marker: {batch_dir}")
    marker = json.loads(marker_path.read_text())
    expected = {
        "input_count": input_count,
        "input_sha256": input_sha256,
        "configuration_fingerprint": configuration_fingerprint,
    }
    for field, value in expected.items():
        if marker.get(field) != value:
            raise RuntimeError(
                f"Resume marker mismatch for {batch_dir}: "
                f"{field}={marker.get(field)!r}, expected {value!r}"
            )
    for shard in marker["shards"]:
        shard_path = batch_dir / shard["name"]
        if not shard_path.is_file() or shard_path.stat().st_size != shard["bytes"]:
            raise RuntimeError(f"Missing or truncated completed shard: {shard_path}")
    return marker


def _prepare_incomplete_batch(output_root: Path, batch_index: int) -> Path:
    incomplete = output_root / f".batch-{batch_index:06d}.incomplete"
    if incomplete.exists():
        shutil.rmtree(incomplete)
    incomplete.mkdir(parents=True)
    return incomplete


def _write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(failure, sort_keys=True) + "\n" for failure in failures),
    )


def _convert_locked_range(
    args: argparse.Namespace,
    ordered_directories: list[Path],
    output_root: Path,
    configuration_fingerprint: str,
    worker_config: WorkerConfig,
    available_cpus: int,
) -> dict[str, Any]:
    batch_indices = range(args.batch_start, args.batch_stop)
    batch_directories = {
        batch_index: batch_prefix_directories(
            ordered_directories,
            batch_index,
            args.folders_per_batch,
        )
        for batch_index in batch_indices
    }
    total_videos = sum(
        count_batch_videos(directories)
        for directories in tqdm(
            batch_directories.values(),
            desc="Counting input videos",
            unit="batch",
            leave=False,
            mininterval=1.0,
            dynamic_ncols=False,
            ascii=True,
            file=sys.stderr,
        )
    )
    if total_videos == 0:
        raise RuntimeError("Selected batch range contains no MP4 files")

    run_start = time.perf_counter()
    main_cpu_start = time.process_time()
    run_stats = AggregateStats()
    run_output_bytes = 0
    committed_wavs = 0
    completed_markers: list[dict[str, Any]] = []
    current_batch_label = "starting"
    last_drain_refresh = time.monotonic()

    with tqdm(
        total=total_videos,
        desc=f"Batches [{args.batch_start},{args.batch_stop})",
        unit="video",
        mininterval=10.0,
        maxinterval=60.0,
        dynamic_ncols=False,
        ascii=True,
        file=sys.stderr,
    ) as overall_progress:
        for batch_index in batch_indices:
            prefix_dirs = batch_directories[batch_index]
            paths = list_batch_videos(prefix_dirs, batch_index, args.seed)
            input_sha256 = batch_input_digest(paths)
            batch_dir = output_root / f"batch-{batch_index:06d}"
            lock_path = output_root / "locks" / f"batch-{batch_index:06d}.lock"

            with exclusive_lock(lock_path, f"Batch {batch_index}"):
                completed = _load_completed_batch(
                    batch_dir,
                    input_count=len(paths),
                    input_sha256=input_sha256,
                    configuration_fingerprint=configuration_fingerprint,
                )
                if completed is not None:
                    completed_markers.append(completed)
                    committed_wavs += int(completed["stats"]["kept_chunks"])
                    current_batch_label = f"resume {batch_index}"
                    overall_progress.update(len(paths))
                    continue

                incomplete_dir = _prepare_incomplete_batch(output_root, batch_index)
                writer = TarShardWriter(
                    output_dir=incomplete_dir,
                    max_size_bytes=round(args.shard_size_gib * 1024**3),
                )
                shuffle = BoundedShuffleBuffer(
                    capacity_samples=args.shuffle_buffer_samples,
                    seed=args.seed + batch_index * 1_000_003,
                )
                batch_stats = AggregateStats()
                failures: list[dict[str, Any]] = []
                batch_start = time.perf_counter()
                current_batch_label = f"{batch_index}"

                def update_metrics(*, refresh: bool = False) -> None:
                    elapsed = max(time.perf_counter() - run_start, 1e-9)
                    cpu_seconds = run_stats.cpu_seconds + (
                        time.process_time() - main_cpu_start
                    )
                    current_bytes = run_output_bytes + writer.bytes_written
                    current_wavs = committed_wavs + writer.samples_written
                    overall_progress.set_postfix_str(
                        (
                            f"batch {current_batch_label} | "
                            f"RT {run_stats.decoded_seconds / elapsed:,.0f}x | "
                            f"CPU "
                            f"{100 * cpu_seconds / (elapsed * available_cpus):,.1f}% | "
                            f"{current_wavs:,} WAVs / "
                            f"{current_wavs * args.chunk_seconds / 3600:,.2f} h | "
                            f"buf {shuffle.buffered_samples:,}/"
                            f"{format_bytes(shuffle.buffered_bytes)} | "
                            f"R {format_bytes(run_stats.source_bytes / elapsed)}/s "
                            f"W {format_bytes(current_bytes / elapsed)}/s | "
                            f"tot R {format_bytes(run_stats.source_bytes)} "
                            f"W {format_bytes(current_bytes)}"
                        ),
                        refresh=False,
                    )
                    if refresh:
                        overall_progress.refresh()

                for result in iter_video_results(paths, worker_config, args.workers):
                    batch_stats.update(result)
                    run_stats.update(result)
                    if result.error is None:
                        for sample in result.samples:
                            outgoing = shuffle.push(sample)
                            if outgoing is not None:
                                writer.write(*outgoing)
                    else:
                        failures.append(
                            {
                                "path": result.path,
                                "error": result.error,
                                "decoded_seconds": result.decoded_seconds,
                            }
                        )
                    overall_progress.update()
                    update_metrics()

                buffered_samples = shuffle.buffered_samples
                current_batch_label = f"drain {batch_index} 0/{buffered_samples:,}"
                for sample_index, sample in enumerate(shuffle.drain(), start=1):
                    writer.write(*sample)
                    now = time.monotonic()
                    if now - last_drain_refresh >= 10.0:
                        current_batch_label = (
                            f"drain {batch_index} {sample_index:,}/{buffered_samples:,}"
                        )
                        update_metrics(refresh=True)
                        last_drain_refresh = now
                writer.close()
                current_batch_label = f"commit {batch_index}"
                update_metrics(refresh=True)

                _write_failures(incomplete_dir / "failures.jsonl", failures)
                marker = {
                    "schema_version": SCHEMA_VERSION,
                    "created_at": datetime.now(tz=UTC).isoformat(),
                    "batch_index": batch_index,
                    "prefix_folders": [path.name for path in prefix_dirs],
                    "input_count": len(paths),
                    "input_sha256": input_sha256,
                    "configuration_fingerprint": configuration_fingerprint,
                    "wall_seconds": time.perf_counter() - batch_start,
                    "stats": asdict(batch_stats),
                    "shuffle_buffer": asdict(shuffle.stats()),
                    "output_bytes": writer.bytes_written,
                    "failures": len(failures),
                    "shards": [
                        {
                            "name": Path(record.path).name,
                            "samples": record.samples,
                            "bytes": record.bytes,
                        }
                        for record in writer.records
                    ],
                }
                atomic_write_json(incomplete_dir / "batch.json", marker)
                os.replace(incomplete_dir, batch_dir)
                completed_markers.append(marker)
                committed_wavs += batch_stats.kept_chunks
                run_output_bytes += writer.bytes_written

    range_summary = {
        "schema_version": SCHEMA_VERSION,
        "completed_at": datetime.now(tz=UTC).isoformat(),
        "batch_start": args.batch_start,
        "batch_stop": args.batch_stop,
        "planned_batches": args.planned_batches,
        "configuration_fingerprint": configuration_fingerprint,
        "videos": sum(int(marker["input_count"]) for marker in completed_markers),
        "successful_videos": sum(
            int(marker["stats"]["successful_videos"]) for marker in completed_markers
        ),
        "failed_videos": sum(
            int(marker["stats"]["failed_videos"]) for marker in completed_markers
        ),
        "wav_samples": sum(
            int(marker["stats"]["kept_chunks"]) for marker in completed_markers
        ),
        "audio_hours": sum(
            int(marker["stats"]["kept_chunks"]) for marker in completed_markers
        )
        * args.chunk_seconds
        / 3600,
        "output_bytes": sum(
            int(marker["output_bytes"]) for marker in completed_markers
        ),
        "shards": sum(len(marker["shards"]) for marker in completed_markers),
        "batches": len(completed_markers),
    }
    range_path = (
        output_root
        / "ranges"
        / f"range-{args.batch_start:06d}-{args.batch_stop:06d}.json"
    )
    atomic_write_json(range_path, range_summary)
    return range_summary


def convert_range(
    args: argparse.Namespace,
    ordered_directories: list[Path],
    output_root: Path,
    configuration_fingerprint: str,
    worker_config: WorkerConfig,
    available_cpus: int,
) -> dict[str, Any]:
    with ExitStack() as range_locks:
        for batch_index in range(args.batch_start, args.batch_stop):
            range_locks.enter_context(
                exclusive_lock(
                    output_root / "claims" / f"batch-{batch_index:06d}.lock",
                    f"A job claiming batch {batch_index}",
                )
            )
        return _convert_locked_range(
            args,
            ordered_directories=ordered_directories,
            output_root=output_root,
            configuration_fingerprint=configuration_fingerprint,
            worker_config=worker_config,
            available_cpus=available_cpus,
        )


def print_range_summary(summary: dict[str, Any]) -> None:
    table = Table(title="YT-Temporal-1B production range")
    table.add_column("Metric", style="cyan")
    table.add_column("Completed", justify="right")
    table.add_row(
        "Batch range",
        f"[{summary['batch_start']}, {summary['batch_stop']})",
    )
    table.add_row(
        "Videos",
        f"{summary['successful_videos']:,} successful / "
        f"{summary['videos']:,} attempted",
    )
    table.add_row("Failed videos", f"{summary['failed_videos']:,}")
    table.add_row("WAVs", f"{summary['wav_samples']:,}")
    table.add_row("Audio", f"{float(summary['audio_hours']):,.2f} h")
    table.add_row("Shards", f"{summary['shards']:,}")
    table.add_row("Output", format_bytes(float(summary["output_bytes"])))
    table.add_row("Resume batches", f"{summary['batches']:,}")
    CONSOLE.print(table)


def finalize_dataset_if_complete(
    output_root: Path,
    configuration_fingerprint: str,
) -> bool:
    with exclusive_lock(
        output_root / "locks" / "dataset-state.lock",
        "Dataset state",
        blocking=True,
    ):
        plan_path = output_root / "dataset-plan.json"
        if not plan_path.is_file():
            raise RuntimeError(f"Dataset plan not found: {plan_path}")
        plan = json.loads(plan_path.read_text())
        if plan.get("configuration_fingerprint") != configuration_fingerprint:
            raise RuntimeError(f"Dataset plan configuration mismatch: {plan_path}")
        planned_batches = int(plan["planned_batches"])

        markers: list[dict[str, Any]] = []
        for batch_index in range(planned_batches):
            marker_path = output_root / f"batch-{batch_index:06d}" / "batch.json"
            if not marker_path.is_file():
                CONSOLE.print(
                    f"[yellow]Batch {batch_index} is not complete yet; "
                    "the root shard manifest was not finalized.[/yellow]"
                )
                return False
            marker = json.loads(marker_path.read_text())
            if marker.get("configuration_fingerprint") != configuration_fingerprint:
                raise RuntimeError(f"Batch configuration mismatch: {marker_path}")
            for shard in marker["shards"]:
                shard_path = marker_path.parent / shard["name"]
                if (
                    not shard_path.is_file()
                    or shard_path.stat().st_size != shard["bytes"]
                ):
                    raise RuntimeError(
                        f"Missing or truncated completed shard: {shard_path}"
                    )
            markers.append(marker)

        shard_paths = [
            output_root / f"batch-{int(marker['batch_index']):06d}" / shard["name"]
            for marker in markers
            for shard in marker["shards"]
        ]
        atomic_write_text(
            output_root / "shards.txt",
            "".join(f"{path}\n" for path in shard_paths),
        )
        configuration = json.loads((output_root / "dataset-config.json").read_text())
        chunk_seconds = float(configuration["chunk_seconds"])
        summary = {
            "schema_version": SCHEMA_VERSION,
            "completed_at": datetime.now(tz=UTC).isoformat(),
            "configuration_fingerprint": configuration_fingerprint,
            "batches": planned_batches,
            "videos": sum(int(marker["input_count"]) for marker in markers),
            "successful_videos": sum(
                int(marker["stats"]["successful_videos"]) for marker in markers
            ),
            "failed_videos": sum(
                int(marker["stats"]["failed_videos"]) for marker in markers
            ),
            "wav_samples": sum(
                int(marker["stats"]["kept_chunks"]) for marker in markers
            ),
            "audio_hours": sum(
                int(marker["stats"]["kept_chunks"]) for marker in markers
            )
            * chunk_seconds
            / 3600,
            "output_bytes": sum(int(marker["output_bytes"]) for marker in markers),
            "shards": len(shard_paths),
        }
        atomic_write_json(output_root / "_SUCCESS.json", summary)
        CONSOLE.print(
            f"[bold green]All {planned_batches} batches are complete. "
            f"Final shard manifest: {output_root / 'shards.txt'}[/bold green]"
        )
        return True


def main() -> None:
    args = parse_args()
    validate_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    ffmpeg_path = shutil.which(args.ffmpeg)
    if ffmpeg_path is None:
        raise FileNotFoundError(
            f"FFmpeg executable not found: {args.ffmpeg}. Load ffmpeg/8.1."
        )
    ffmpeg_version = _ffmpeg_version(ffmpeg_path)
    available_cpus = available_cpu_count()
    CONSOLE.print(ffmpeg_version)
    CONSOLE.print(
        f"Workers: {args.workers}; available CPUs: {available_cpus}; "
        f"shuffle buffer: {args.shuffle_buffer_samples:,} WAVs"
    )

    ordered_directories = ordered_prefix_directories(
        dataset_root / "videos",
        args.seed,
    )
    available_batches = len(ordered_directories) // args.folders_per_batch
    if args.planned_batches > available_batches:
        raise ValueError(
            f"--planned-batches={args.planned_batches} exceeds the "
            f"{available_batches} complete batches available with "
            f"{args.folders_per_batch} folders per batch"
        )

    configuration = build_run_configuration(
        args,
        dataset_root=dataset_root,
        output_root=output_root,
        ordered_directories=ordered_directories,
        ffmpeg_version=ffmpeg_version,
    )
    with exclusive_lock(
        output_root / "locks" / "configuration.lock",
        "Configuration",
        blocking=True,
    ):
        configuration_fingerprint = ensure_run_configuration(
            output_root,
            configuration,
        )
    args.planned_batches = ensure_dataset_plan(
        output_root,
        requested_batches=args.planned_batches,
        configuration_fingerprint=configuration_fingerprint,
    )

    worker_config = WorkerConfig(
        ffmpeg=ffmpeg_path,
        sample_rate=args.sample_rate,
        chunk_seconds=args.chunk_seconds,
        silence_threshold_db=args.silence_threshold_db,
        activity_window_ms=args.activity_window_ms,
        min_active_fraction=args.min_active_fraction,
        ffmpeg_threads=args.ffmpeg_threads,
    )
    summary = convert_range(
        args,
        ordered_directories=ordered_directories,
        output_root=output_root,
        configuration_fingerprint=configuration_fingerprint,
        worker_config=worker_config,
        available_cpus=available_cpus,
    )
    print_range_summary(summary)
    finalize_dataset_if_complete(
        output_root,
        configuration_fingerprint=configuration_fingerprint,
    )


if __name__ == "__main__":
    main()
