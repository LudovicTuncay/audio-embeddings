#!/usr/bin/env python3
"""Create a resumable, globally mixed YT-Temporal-180M WebDataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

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


SCHEMA_VERSION = 1
DEFAULT_NUM_PARTS = 4
DEFAULT_WORKERS = 96
DEFAULT_VIDEOS_PER_BATCH = 65_536
DEFAULT_SHUFFLE_BUFFER_SAMPLES = 100_000
CONSOLE = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one deterministic partition of YT-Temporal-180M into "
            "resumable, shuffled WAV-only WebDataset shards."
        )
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help=(
            "Shared newline-delimited MP4 manifest. When omitted, create or reuse "
            "<output-root>/source-videos.txt."
        ),
    )
    parser.add_argument("--part-index", type=int, required=True)
    parser.add_argument("--num-parts", type=int, default=DEFAULT_NUM_PARTS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--videos-per-batch",
        type=int,
        default=DEFAULT_VIDEOS_PER_BATCH,
        help=(
            "Atomic resume-checkpoint size in source videos "
            f"(default: {DEFAULT_VIDEOS_PER_BATCH})."
        ),
    )
    parser.add_argument(
        "--shuffle-buffer-samples",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER_SAMPLES,
        help=(
            "Streaming pre-shard shuffle capacity in retained WAVs "
            f"(default: {DEFAULT_SHUFFLE_BUFFER_SAMPLES})."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ffmpeg", type=str, default="ffmpeg")
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--silence-threshold-db", type=float, default=-50.0)
    parser.add_argument("--activity-window-ms", type=int, default=100)
    parser.add_argument("--min-active-fraction", type=float, default=0.25)
    parser.add_argument("--shard-size-gib", type=float, default=1.0)
    parser.add_argument(
        "--limit-videos",
        type=int,
        help="Limit this partition for a smoke test; omit for production.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_parts < 1:
        raise ValueError("--num-parts must be >= 1")
    if not 0 <= args.part_index < args.num_parts:
        raise ValueError("--part-index must be in [0, --num-parts)")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.videos_per_batch < 1:
        raise ValueError("--videos-per-batch must be >= 1")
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
    if args.limit_videos is not None and args.limit_videos < 1:
        raise ValueError("--limit-videos must be >= 1")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _manifest_details(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as manifest:
        for line in manifest:
            if not line.strip():
                continue
            digest.update(line)
            count += 1
    return count, digest.hexdigest()


def ensure_source_manifest(dataset_root: Path, manifest_path: Path) -> tuple[int, str]:
    if manifest_path.is_file():
        return _manifest_details(manifest_path)

    videos_dir = dataset_root / "videos"
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {videos_dir}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_name(
        f".{manifest_path.name}.incomplete-{os.getpid()}"
    )
    digest = hashlib.sha256()
    count = 0
    try:
        with temporary.open("w") as manifest:
            directories = sorted(path for path in videos_dir.iterdir() if path.is_dir())
            for directory in tqdm(
                directories,
                desc="Building source manifest",
                unit="directory",
                mininterval=10.0,
                dynamic_ncols=False,
                ascii=True,
                file=sys.stderr,
            ):
                filenames = sorted(
                    entry.name
                    for entry in os.scandir(directory)
                    if entry.is_file() and entry.name.lower().endswith(".mp4")
                )
                for filename in filenames:
                    line = f"{directory / filename}\n"
                    manifest.write(line)
                    digest.update(line.encode())
                count += len(filenames)
        os.replace(temporary, manifest_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return count, digest.hexdigest()


def load_partition_paths(
    manifest_path: Path,
    part_index: int,
    num_parts: int,
    limit_videos: int | None,
) -> list[Path]:
    paths: list[Path] = []
    for global_index, raw_line in enumerate(manifest_path.read_text().splitlines()):
        line = raw_line.strip()
        if not line or global_index % num_parts != part_index:
            continue
        paths.append(Path(line))
        if limit_videos is not None and len(paths) >= limit_videos:
            break
    if not paths:
        raise RuntimeError(f"Partition {part_index} contains no videos")
    return paths


def batch_input_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path}\n".encode())
    return digest.hexdigest()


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
    manifest_path: Path,
    manifest_count: int,
    manifest_sha256: str,
    ffmpeg_version: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "source_manifest": str(manifest_path),
        "source_manifest_count": manifest_count,
        "source_manifest_sha256": manifest_sha256,
        "num_parts": args.num_parts,
        "workers": args.workers,
        "videos_per_batch": args.videos_per_batch,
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
        "limit_videos": args.limit_videos,
    }


def ensure_run_configuration(output_root: Path, configuration: dict[str, Any]) -> str:
    configuration_path = output_root / "dataset-config.json"
    fingerprint = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    payload = {**configuration, "fingerprint": fingerprint}
    if configuration_path.exists():
        existing = json.loads(configuration_path.read_text())
        if existing != payload:
            raise RuntimeError(
                "Existing dataset configuration differs from this invocation. "
                f"Refusing an unsafe resume: {configuration_path}"
            )
    else:
        atomic_write_json(configuration_path, payload)
    return fingerprint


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


def _prepare_incomplete_batch(part_dir: Path, batch_index: int) -> Path:
    incomplete = part_dir / f".batch-{batch_index:06d}.incomplete"
    if incomplete.exists():
        shutil.rmtree(incomplete)
    incomplete.mkdir(parents=True)
    return incomplete


def _write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(failure, sort_keys=True) + "\n" for failure in failures),
    )


def convert_partition(
    args: argparse.Namespace,
    paths: list[Path],
    output_root: Path,
    configuration_fingerprint: str,
    worker_config: WorkerConfig,
    available_cpus: int,
) -> None:
    part_dir = output_root / f"part-{args.part_index:05d}-of-{args.num_parts:05d}"
    part_dir.mkdir(parents=True, exist_ok=True)
    batch_count = (len(paths) + args.videos_per_batch - 1) // args.videos_per_batch
    run_start = time.perf_counter()
    main_cpu_start = time.process_time()
    run_stats = AggregateStats()
    run_output_bytes = 0
    committed_wavs = 0
    completed_markers: list[dict[str, Any]] = []
    current_batch_label = "starting"
    last_drain_refresh = time.monotonic()

    with tqdm(
        total=len(paths),
        desc=f"Part {args.part_index + 1}/{args.num_parts}",
        unit="video",
        mininterval=10.0,
        maxinterval=60.0,
        dynamic_ncols=False,
        ascii=True,
        file=sys.stderr,
    ) as overall_progress:
        for batch_index in range(batch_count):
            start = batch_index * args.videos_per_batch
            batch_paths = paths[start : start + args.videos_per_batch]
            input_sha256 = batch_input_digest(batch_paths)
            batch_dir = part_dir / f"batch-{batch_index:06d}"
            completed = _load_completed_batch(
                batch_dir,
                input_count=len(batch_paths),
                input_sha256=input_sha256,
                configuration_fingerprint=configuration_fingerprint,
            )
            if completed is not None:
                completed_markers.append(completed)
                committed_wavs += int(completed["stats"]["kept_chunks"])
                current_batch_label = f"resume {batch_index + 1}/{batch_count}"
                overall_progress.update(len(batch_paths))
                continue

            incomplete_dir = _prepare_incomplete_batch(part_dir, batch_index)
            writer = TarShardWriter(
                output_dir=incomplete_dir,
                max_size_bytes=round(args.shard_size_gib * 1024**3),
            )
            shuffle = BoundedShuffleBuffer(
                capacity_samples=args.shuffle_buffer_samples,
                seed=args.seed + args.part_index * 1_000_003 + batch_index,
            )
            batch_stats = AggregateStats()
            failures: list[dict[str, Any]] = []
            batch_start = time.perf_counter()
            current_batch_label = f"{batch_index + 1}/{batch_count}"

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
                        f"CPU {100 * cpu_seconds / (elapsed * available_cpus):,.1f}% | "
                        f"{current_wavs:,} WAVs | "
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

            for result in iter_video_results(batch_paths, worker_config, args.workers):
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
            current_batch_label = (
                f"drain {batch_index + 1}/{batch_count} 0/{buffered_samples:,}"
            )
            for sample_index, sample in enumerate(shuffle.drain(), start=1):
                writer.write(*sample)
                now = time.monotonic()
                if now - last_drain_refresh >= 10.0:
                    current_batch_label = (
                        f"drain {batch_index + 1}/{batch_count} "
                        f"{sample_index:,}/{buffered_samples:,}"
                    )
                    update_metrics(refresh=True)
                    last_drain_refresh = now
            writer.close()
            current_batch_label = f"commit {batch_index + 1}/{batch_count}"
            update_metrics(refresh=True)

            _write_failures(incomplete_dir / "failures.jsonl", failures)
            marker = {
                "schema_version": SCHEMA_VERSION,
                "created_at": datetime.now(tz=UTC).isoformat(),
                "part_index": args.part_index,
                "num_parts": args.num_parts,
                "batch_index": batch_index,
                "input_count": len(batch_paths),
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

    part_summary = {
        "schema_version": SCHEMA_VERSION,
        "completed_at": datetime.now(tz=UTC).isoformat(),
        "part_index": args.part_index,
        "num_parts": args.num_parts,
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
    atomic_write_json(part_dir / "_SUCCESS.json", part_summary)
    _print_part_summary(part_summary)
    _finalize_dataset_if_complete(
        output_root, args.num_parts, configuration_fingerprint
    )


def _print_part_summary(summary: dict[str, Any]) -> None:
    table = Table(title="YT-Temporal-180M production part")
    table.add_column("Metric", style="cyan")
    table.add_column("Completed", justify="right")
    table.add_row("Part", f"{int(summary['part_index']) + 1}/{summary['num_parts']}")
    table.add_row(
        "Videos",
        f"{summary['successful_videos']:,} successful / {summary['videos']:,} attempted",
    )
    table.add_row("Failed videos", f"{summary['failed_videos']:,}")
    table.add_row("WAVs", f"{summary['wav_samples']:,}")
    table.add_row("Audio", f"{float(summary['audio_hours']):,.2f} h")
    table.add_row("Shards", f"{summary['shards']:,}")
    table.add_row("Output", format_bytes(float(summary["output_bytes"])))
    table.add_row("Resume batches", f"{summary['batches']:,}")
    CONSOLE.print(table)


def _finalize_dataset_if_complete(
    output_root: Path,
    num_parts: int,
    configuration_fingerprint: str,
) -> None:
    summaries: list[dict[str, Any]] = []
    for part_index in range(num_parts):
        part_dir = output_root / f"part-{part_index:05d}-of-{num_parts:05d}"
        success_path = part_dir / "_SUCCESS.json"
        if not success_path.is_file():
            CONSOLE.print(
                f"[yellow]Part {part_index + 1}/{num_parts} is not complete yet; "
                "the root shard manifest was not finalized.[/yellow]"
            )
            return
        summary = json.loads(success_path.read_text())
        if summary["configuration_fingerprint"] != configuration_fingerprint:
            raise RuntimeError(f"Part configuration mismatch: {success_path}")
        summaries.append(summary)

    shard_paths: list[Path] = []
    for part_index in range(num_parts):
        part_dir = output_root / f"part-{part_index:05d}-of-{num_parts:05d}"
        for marker_path in sorted(part_dir.glob("batch-*/batch.json")):
            marker = json.loads(marker_path.read_text())
            batch_dir = marker_path.parent
            shard_paths.extend(batch_dir / shard["name"] for shard in marker["shards"])

    atomic_write_text(
        output_root / "shards.txt",
        "".join(f"{path}\n" for path in shard_paths),
    )
    dataset_summary = {
        "schema_version": SCHEMA_VERSION,
        "completed_at": datetime.now(tz=UTC).isoformat(),
        "configuration_fingerprint": configuration_fingerprint,
        "parts": num_parts,
        "videos": sum(int(summary["videos"]) for summary in summaries),
        "successful_videos": sum(
            int(summary["successful_videos"]) for summary in summaries
        ),
        "failed_videos": sum(int(summary["failed_videos"]) for summary in summaries),
        "wav_samples": sum(int(summary["wav_samples"]) for summary in summaries),
        "audio_hours": sum(float(summary["audio_hours"]) for summary in summaries),
        "output_bytes": sum(int(summary["output_bytes"]) for summary in summaries),
        "shards": len(shard_paths),
    }
    atomic_write_json(output_root / "_SUCCESS.json", dataset_summary)
    CONSOLE.print(
        f"[bold green]All {num_parts} parts are complete. Final shard manifest: "
        f"{output_root / 'shards.txt'}[/bold green]"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        args.source_manifest.expanduser().resolve()
        if args.source_manifest is not None
        else output_root / "source-videos.txt"
    )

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

    manifest_count, manifest_sha256 = ensure_source_manifest(
        dataset_root,
        manifest_path,
    )
    CONSOLE.print(
        f"Source manifest: {manifest_count:,} videos; sha256={manifest_sha256}"
    )
    paths = load_partition_paths(
        manifest_path,
        part_index=args.part_index,
        num_parts=args.num_parts,
        limit_videos=args.limit_videos,
    )
    CONSOLE.print(
        f"Part {args.part_index + 1}/{args.num_parts}: {len(paths):,} videos; "
        f"{(len(paths) + args.videos_per_batch - 1) // args.videos_per_batch:,} batches"
    )

    configuration = build_run_configuration(
        args,
        dataset_root=dataset_root,
        output_root=output_root,
        manifest_path=manifest_path,
        manifest_count=manifest_count,
        manifest_sha256=manifest_sha256,
        ffmpeg_version=ffmpeg_version,
    )
    configuration_fingerprint = ensure_run_configuration(
        output_root,
        configuration,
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
    convert_partition(
        args,
        paths=paths,
        output_root=output_root,
        configuration_fingerprint=configuration_fingerprint,
        worker_config=worker_config,
        available_cpus=available_cpus,
    )


if __name__ == "__main__":
    main()
