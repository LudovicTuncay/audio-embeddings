#!/usr/bin/env python3
"""Benchmark YT-Temporal-180M MP4 to WAV WebDataset conversion."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import wave

import numpy as np
from rich.console import Console
from rich.console import Group
from rich.live import Live
from rich.progress import BarColumn
from rich.progress import MofNCompleteColumn
from rich.progress import Progress
from rich.progress import TaskProgressColumn
from rich.progress import TextColumn
from rich.progress import TimeElapsedColumn
from rich.progress import TimeRemainingColumn
from rich.table import Table

DEFAULT_DATASET_ROOT = Path("/path/to/datasets/YT-Temporal-180M")
DEFAULT_MIN_ACTIVE_FRACTION = 0.25
DEFAULT_PROJECTED_WAV_COUNT = 90_000_000
DEFAULT_SHUFFLE_BUFFER_SAMPLES = 0
PCM_BYTES_PER_SAMPLE = 2
TAR_BLOCK_SIZE = 512
TAR_TRAILER_SIZE = 2 * TAR_BLOCK_SIZE
CONSOLE = Console()


@dataclass(frozen=True)
class WorkerConfig:
    ffmpeg: str
    sample_rate: int
    chunk_seconds: float
    silence_threshold_db: float
    activity_window_ms: int
    min_active_fraction: float
    ffmpeg_threads: int


@dataclass
class VideoResult:
    path: str
    source_bytes: int
    decoded_seconds: float
    full_chunks: int
    kept_chunks: int
    silent_chunks: int
    tail_seconds: float
    worker_seconds: float
    cpu_seconds: float
    samples: list[tuple[str, bytes]]
    error: str | None = None


@dataclass(frozen=True)
class ShardRecord:
    path: str
    samples: int
    bytes: int


@dataclass(frozen=True)
class ShuffleStats:
    capacity_samples: int
    peak_samples: int
    peak_bytes: int


@dataclass
class AggregateStats:
    attempted_videos: int = 0
    successful_videos: int = 0
    failed_videos: int = 0
    source_bytes: int = 0
    decoded_seconds: float = 0.0
    full_chunks: int = 0
    kept_chunks: int = 0
    silent_chunks: int = 0
    tail_seconds: float = 0.0
    worker_seconds: float = 0.0
    cpu_seconds: float = 0.0

    def update(self, result: VideoResult) -> None:
        self.attempted_videos += 1
        self.source_bytes += result.source_bytes
        self.decoded_seconds += result.decoded_seconds
        self.full_chunks += result.full_chunks
        self.kept_chunks += result.kept_chunks
        self.silent_chunks += result.silent_chunks
        self.tail_seconds += result.tail_seconds
        self.worker_seconds += result.worker_seconds
        self.cpu_seconds += result.cpu_seconds
        if result.error is None:
            self.successful_videos += 1
        else:
            self.failed_videos += 1


class TarShardWriter:
    """Write wav-only WebDataset shards, finalizing each shard atomically."""

    def __init__(self, output_dir: Path, max_size_bytes: int) -> None:
        self.output_dir = output_dir
        self.max_size_bytes = max_size_bytes
        self.records: list[ShardRecord] = []
        self._tar: tarfile.TarFile | None = None
        self._partial_path: Path | None = None
        self._final_path: Path | None = None
        self._estimated_size = TAR_TRAILER_SIZE
        self._sample_count = 0
        self._finalized_bytes = 0

    @staticmethod
    def _member_size(payload_size: int) -> int:
        padded_payload = math.ceil(payload_size / TAR_BLOCK_SIZE) * TAR_BLOCK_SIZE
        return TAR_BLOCK_SIZE + padded_payload

    def _open(self) -> None:
        shard_index = len(self.records)
        self._final_path = self.output_dir / f"shard-{shard_index:06d}.tar"
        self._partial_path = self._final_path.with_suffix(".tar.partial")
        if self._final_path.exists() or self._partial_path.exists():
            raise FileExistsError(f"Refusing to overwrite shard {self._final_path}")
        self._tar = tarfile.open(self._partial_path, mode="w")
        self._estimated_size = TAR_TRAILER_SIZE
        self._sample_count = 0

    def write(self, key: str, wav_bytes: bytes) -> None:
        member_size = self._member_size(len(wav_bytes))
        if self._tar is not None and (
            self._sample_count > 0
            and self._estimated_size + member_size > self.max_size_bytes
        ):
            self._close_current()
        if self._tar is None:
            self._open()

        assert self._tar is not None
        info = tarfile.TarInfo(name=f"{key}.wav")
        info.size = len(wav_bytes)
        info.mode = 0o444
        info.mtime = 0
        self._tar.addfile(info, io.BytesIO(wav_bytes))
        self._estimated_size += member_size
        self._sample_count += 1

    @property
    def bytes_written(self) -> int:
        current_member_bytes = 0
        if self._tar is not None:
            current_member_bytes = self._estimated_size - TAR_TRAILER_SIZE
        return self._finalized_bytes + current_member_bytes

    @property
    def samples_written(self) -> int:
        return sum(record.samples for record in self.records) + self._sample_count

    def _close_current(self) -> None:
        if self._tar is None:
            return

        assert self._partial_path is not None
        assert self._final_path is not None
        self._tar.close()
        os.replace(self._partial_path, self._final_path)
        self.records.append(
            ShardRecord(
                path=str(self._final_path),
                samples=self._sample_count,
                bytes=self._final_path.stat().st_size,
            )
        )
        self._finalized_bytes += self.records[-1].bytes
        self._tar = None
        self._partial_path = None
        self._final_path = None
        self._estimated_size = TAR_TRAILER_SIZE
        self._sample_count = 0

    def close(self) -> None:
        self._close_current()

    def __enter__(self) -> TarShardWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class BoundedShuffleBuffer:
    """Approximate a global shuffle with bounded memory."""

    def __init__(self, capacity_samples: int, seed: int) -> None:
        self.capacity_samples = capacity_samples
        self._rng = random.Random(seed)
        self._samples: list[tuple[str, bytes]] = []
        self._buffered_bytes = 0
        self._peak_samples = 0
        self._peak_bytes = 0

    @property
    def buffered_samples(self) -> int:
        return len(self._samples)

    @property
    def buffered_bytes(self) -> int:
        return self._buffered_bytes

    def push(self, sample: tuple[str, bytes]) -> tuple[str, bytes] | None:
        if self.capacity_samples == 0:
            return sample

        key, payload = sample
        if len(self._samples) < self.capacity_samples:
            self._samples.append((key, payload))
            self._buffered_bytes += len(payload)
            self._update_peaks()
            return None

        index = self._rng.randrange(len(self._samples))
        outgoing = self._samples[index]
        self._samples[index] = (key, payload)
        self._buffered_bytes += len(payload) - len(outgoing[1])
        self._update_peaks()
        return outgoing

    def drain(self) -> Iterator[tuple[str, bytes]]:
        self._rng.shuffle(self._samples)
        while self._samples:
            sample = self._samples.pop()
            self._buffered_bytes -= len(sample[1])
            yield sample

    def stats(self) -> ShuffleStats:
        return ShuffleStats(
            capacity_samples=self.capacity_samples,
            peak_samples=self._peak_samples,
            peak_bytes=self._peak_bytes,
        )

    def _update_peaks(self) -> None:
        self._peak_samples = max(self._peak_samples, len(self._samples))
        self._peak_bytes = max(self._peak_bytes, self._buffered_bytes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark direct conversion of a small YT-Temporal-180M MP4 subset "
            "into wav-only WebDataset tar shards."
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
            "New directory for benchmark shards and reports. By default, create "
            "$SCRATCH/YT-Temporal-180M-webdataset/benchmarks/<timestamp>."
        ),
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        help=(
            "Optional newline-delimited MP4 path list. When omitted, quickly sample "
            "across the videos/ first-character directories."
        ),
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=256,
        help="Maximum number of MP4 videos to process (default: 256).",
    )
    parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=8,
        help=(
            "Quickly scan this many candidates per selected video in each directory "
            "before seeded sampling (default: 8)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for directory allocation, candidate sampling, and work order.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "12")),
        help="Parallel FFmpeg worker processes (default: SLURM_CPUS_PER_TASK or 12).",
    )
    parser.add_argument(
        "--ffmpeg",
        type=str,
        default="ffmpeg",
        help="FFmpeg executable or path (default: ffmpeg).",
    )
    parser.add_argument(
        "--ffmpeg-threads",
        type=int,
        default=1,
        help="Threads allowed inside each FFmpeg worker (default: 1).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16_000,
        help="Output sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=10.0,
        help="Length of each complete output chunk (default: 10).",
    )
    parser.add_argument(
        "--silence-threshold-db",
        type=float,
        default=-50.0,
        help="A short window above this RMS dBFS value is active (default: -50).",
    )
    parser.add_argument(
        "--activity-window-ms",
        type=int,
        default=100,
        help="Window size used for silence classification (default: 100 ms).",
    )
    parser.add_argument(
        "--min-active-fraction",
        type=float,
        default=DEFAULT_MIN_ACTIVE_FRACTION,
        help=(
            "Minimum fraction of active windows required to retain a chunk "
            f"(default: {DEFAULT_MIN_ACTIVE_FRACTION})."
        ),
    )
    parser.add_argument(
        "--shard-size-gib",
        type=float,
        default=1.0,
        help="Approximate maximum uncompressed tar shard size (default: 1 GiB).",
    )
    parser.add_argument(
        "--shuffle-buffer-samples",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER_SAMPLES,
        help=(
            "Retained WAVs held in a streaming pre-shard shuffle buffer. Zero "
            "preserves immediate writing (default: 0)."
        ),
    )
    parser.add_argument(
        "--project-total-wavs",
        type=int,
        default=DEFAULT_PROJECTED_WAV_COUNT,
        help=(
            "Output WAV count used for wall-time and size projections. The default "
            "is 180M source frames / 2 frames per 10-second WAV = 90M WAVs."
        ),
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip the post-benchmark tar member verification pass.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_videos < 1:
        raise ValueError("--max-videos must be >= 1")
    if args.candidate_multiplier < 1:
        raise ValueError("--candidate-multiplier must be >= 1")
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
        / "YT-Temporal-180M-webdataset"
        / "benchmarks"
        / f"{timestamp}-{os.getpid()}"
    )


def prepare_output_dir(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; refusing to overwrite: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def _quick_mp4_candidates(directory: Path, limit: int) -> list[Path]:
    candidates: list[Path] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".mp4"):
                continue
            if not entry.is_file(follow_symlinks=True):
                continue
            candidates.append(Path(entry.path))
            if len(candidates) >= limit:
                break
    return candidates


def discover_video_subset(
    videos_dir: Path,
    max_videos: int,
    candidate_multiplier: int,
    seed: int,
) -> list[Path]:
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {videos_dir}")

    directories = sorted(path for path in videos_dir.iterdir() if path.is_dir())
    if not directories:
        raise RuntimeError(f"No first-character directories found under {videos_dir}")

    rng = random.Random(seed)
    rng.shuffle(directories)
    selected_directories = directories[: min(len(directories), max_videos)]
    base, remainder = divmod(max_videos, len(selected_directories))

    selected: list[Path] = []
    with Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        transient=True,
        console=CONSOLE,
    ) as progress:
        task_id = progress.add_task(
            "Sampling video directories", total=len(selected_directories)
        )
        for index, directory in enumerate(selected_directories):
            quota = base + (1 if index < remainder else 0)
            candidates = _quick_mp4_candidates(
                directory,
                limit=max(quota, quota * candidate_multiplier),
            )
            if len(candidates) <= quota:
                selected.extend(candidates)
            else:
                selected.extend(rng.sample(candidates, quota))
            progress.advance(task_id)

    if len(selected) < max_videos:
        CONSOLE.print(
            f"[yellow]Requested {max_videos:,} videos but quickly found only "
            f"{len(selected):,}.[/yellow]"
        )
    rng.shuffle(selected)
    return selected


def load_input_manifest(
    manifest_path: Path,
    videos_dir: Path,
    max_videos: int | None,
) -> list[Path]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {manifest_path}")

    paths: list[Path] = []
    for raw_line in manifest_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        path = Path(line)
        if not path.is_absolute():
            path = videos_dir / path
        paths.append(path)
        if max_videos is not None and len(paths) >= max_videos:
            break
    if not paths:
        raise RuntimeError(f"No video paths found in {manifest_path}")
    return paths


def _active_fraction(
    pcm_bytes: bytes,
    sample_rate: int,
    window_ms: int,
    threshold_db: float,
) -> float:
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    window_samples = max(1, round(sample_rate * window_ms / 1000))
    window_count = len(samples) // window_samples
    if window_count == 0:
        return 0.0

    windows = samples[: window_count * window_samples].reshape(
        window_count, window_samples
    )
    rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1))
    threshold_amplitude = 32768.0 * (10.0 ** (threshold_db / 20.0))
    return float(np.count_nonzero(rms > threshold_amplitude) / window_count)


def _wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, mode="wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(PCM_BYTES_PER_SAMPLE)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


def _read_up_to(stream: io.BufferedReader, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _process_tree_cpu_seconds() -> float:
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    children_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        self_usage.ru_utime
        + self_usage.ru_stime
        + children_usage.ru_utime
        + children_usage.ru_stime
    )


def available_cpu_count() -> int:
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is not None:
        affinity = get_affinity(0)
        if affinity:
            return len(affinity)
    return os.cpu_count() or 1


def process_video(path_string: str, config: WorkerConfig) -> VideoResult:
    start_time = time.perf_counter()
    start_cpu_seconds = _process_tree_cpu_seconds()
    path = Path(path_string)
    try:
        source_bytes = path.stat().st_size
    except OSError:
        source_bytes = 0

    chunk_frames = round(config.sample_rate * config.chunk_seconds)
    chunk_bytes = chunk_frames * PCM_BYTES_PER_SAMPLE
    kept_pcm: list[tuple[int, bytes]] = []
    full_chunks = 0
    silent_chunks = 0
    decoded_bytes = 0
    tail_bytes = 0

    command = [
        config.ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(config.ffmpeg_threads),
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(config.sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]

    try:
        with tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                bufsize=chunk_bytes,
            )
            assert process.stdout is not None
            while True:
                pcm_bytes = _read_up_to(process.stdout, chunk_bytes)
                decoded_bytes += len(pcm_bytes)
                if len(pcm_bytes) < chunk_bytes:
                    tail_bytes = len(pcm_bytes)
                    break

                chunk_index = full_chunks
                full_chunks += 1
                active_fraction = _active_fraction(
                    pcm_bytes,
                    sample_rate=config.sample_rate,
                    window_ms=config.activity_window_ms,
                    threshold_db=config.silence_threshold_db,
                )
                if active_fraction >= config.min_active_fraction:
                    kept_pcm.append((chunk_index, pcm_bytes))
                else:
                    silent_chunks += 1

            return_code = process.wait()
            stderr_file.seek(0)
            stderr = stderr_file.read().decode(errors="replace").strip()
    except Exception as exc:
        return VideoResult(
            path=str(path),
            source_bytes=source_bytes,
            decoded_seconds=decoded_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
            full_chunks=full_chunks,
            kept_chunks=0,
            silent_chunks=silent_chunks,
            tail_seconds=tail_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
            worker_seconds=time.perf_counter() - start_time,
            cpu_seconds=_process_tree_cpu_seconds() - start_cpu_seconds,
            samples=[],
            error=f"{type(exc).__name__}: {exc}",
        )

    if return_code != 0:
        error = f"FFmpeg exited with code {return_code}"
        if stderr:
            error = f"{error}: {stderr[-2000:]}"
        return VideoResult(
            path=str(path),
            source_bytes=source_bytes,
            decoded_seconds=decoded_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
            full_chunks=full_chunks,
            kept_chunks=0,
            silent_chunks=silent_chunks,
            tail_seconds=tail_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
            worker_seconds=time.perf_counter() - start_time,
            cpu_seconds=_process_tree_cpu_seconds() - start_cpu_seconds,
            samples=[],
            error=error,
        )

    total_width = max(5, len(str(full_chunks)))
    video_id = path.stem
    samples = [
        (
            f"{video_id}_{chunk_index + 1:0{total_width}d}"
            f"of{full_chunks:0{total_width}d}",
            _wav_bytes(pcm_bytes, config.sample_rate),
        )
        for chunk_index, pcm_bytes in kept_pcm
    ]
    return VideoResult(
        path=str(path),
        source_bytes=source_bytes,
        decoded_seconds=decoded_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
        full_chunks=full_chunks,
        kept_chunks=len(samples),
        silent_chunks=silent_chunks,
        tail_seconds=tail_bytes / (config.sample_rate * PCM_BYTES_PER_SAMPLE),
        worker_seconds=time.perf_counter() - start_time,
        cpu_seconds=_process_tree_cpu_seconds() - start_cpu_seconds,
        samples=samples,
    )


def _failed_result(path: Path, exc: BaseException) -> VideoResult:
    try:
        source_bytes = path.stat().st_size
    except OSError:
        source_bytes = 0
    return VideoResult(
        path=str(path),
        source_bytes=source_bytes,
        decoded_seconds=0.0,
        full_chunks=0,
        kept_chunks=0,
        silent_chunks=0,
        tail_seconds=0.0,
        worker_seconds=0.0,
        cpu_seconds=0.0,
        samples=[],
        error=f"Worker failed: {type(exc).__name__}: {exc}",
    )


def _processing_progress(
    total: int,
) -> tuple[Progress, int, int, Progress, int, Progress, int]:
    overall = Progress(
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        TimeElapsedColumn(),
        auto_refresh=False,
        console=CONSOLE,
    )
    overall_id = overall.add_task("Converting videos", total=total)
    drain_id = overall.add_task(
        "Draining shuffle buffer",
        total=1,
        visible=False,
    )

    conversion_metrics = Progress(
        TextColumn(
            "RT {task.fields[throughput]} | CPU avg {task.fields[cpu]} | "
            "{task.fields[wavs]} WAVs | {task.fields[hours]} h created | "
            "buffer {task.fields[buffered]}"
        ),
        auto_refresh=False,
        console=CONSOLE,
    )
    conversion_metrics_id = conversion_metrics.add_task(
        "conversion metrics",
        total=None,
        throughput="0.0x",
        cpu="0.0%",
        wavs="0",
        hours="0.00",
        buffered="0 WAVs / 0 B",
    )

    io_metrics = Progress(
        TextColumn("I/O avg {task.fields[io_rates]} | totals {task.fields[io_totals]}"),
        auto_refresh=False,
        console=CONSOLE,
    )
    io_metrics_id = io_metrics.add_task(
        "I/O metrics",
        total=None,
        io_rates="R 0 B/s W 0 B/s",
        io_totals="R 0 B W 0 B",
    )
    return (
        overall,
        overall_id,
        drain_id,
        conversion_metrics,
        conversion_metrics_id,
        io_metrics,
        io_metrics_id,
    )


def iter_video_results(
    paths: list[Path],
    config: WorkerConfig,
    workers: int,
) -> Iterator[VideoResult]:
    """Process videos concurrently while bounding queued result payloads."""
    path_iterator = iter(paths)
    max_in_flight = min(len(paths), max(workers, workers * 2))
    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        pending: dict[Future[VideoResult], Path] = {}

        def submit_next() -> bool:
            try:
                next_path = next(path_iterator)
            except StopIteration:
                return False
            pending[executor.submit(process_video, str(next_path), config)] = next_path
            return True

        for _ in range(max_in_flight):
            submit_next()

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                path = pending.pop(future)
                try:
                    result = future.result()
                except BaseException as exc:
                    result = _failed_result(path, exc)
                submit_next()
                yield result


def run_conversion(
    paths: list[Path],
    config: WorkerConfig,
    workers: int,
    available_cpus: int,
    writer: TarShardWriter,
    shuffle_buffer_samples: int,
    shuffle_seed: int,
) -> tuple[AggregateStats, list[VideoResult], float, ShuffleStats]:
    stats = AggregateStats()
    failures: list[VideoResult] = []
    conversion_start = time.perf_counter()
    main_cpu_start = time.process_time()
    shuffle_buffer = BoundedShuffleBuffer(
        capacity_samples=shuffle_buffer_samples,
        seed=shuffle_seed,
    )
    (
        overall_progress,
        overall_id,
        drain_id,
        conversion_metrics,
        conversion_metrics_id,
        io_metrics,
        io_metrics_id,
    ) = _processing_progress(len(paths))

    with Live(
        Group(overall_progress, conversion_metrics, io_metrics),
        console=CONSOLE,
        refresh_per_second=10,
        transient=False,
    ):

        def update_metrics() -> None:
            elapsed = max(time.perf_counter() - conversion_start, 1e-9)
            total_cpu_seconds = stats.cpu_seconds + (
                time.process_time() - main_cpu_start
            )
            cpu_percent = 100.0 * total_cpu_seconds / (elapsed * available_cpus)
            output_bytes = writer.bytes_written
            written_samples = writer.samples_written
            conversion_metrics.update(
                conversion_metrics_id,
                throughput=f"{stats.decoded_seconds / elapsed:,.1f}x",
                cpu=f"{cpu_percent:,.1f}%",
                wavs=f"{written_samples:,}",
                hours=f"{written_samples * config.chunk_seconds / 3600:,.2f}",
                buffered=(
                    f"{shuffle_buffer.buffered_samples:,} WAVs / "
                    f"{format_bytes(shuffle_buffer.buffered_bytes)}"
                ),
            )
            io_metrics.update(
                io_metrics_id,
                io_rates=(
                    f"R {format_bytes(stats.source_bytes / elapsed)}/s "
                    f"W {format_bytes(output_bytes / elapsed)}/s"
                ),
                io_totals=(
                    f"R {format_bytes(stats.source_bytes)} "
                    f"W {format_bytes(output_bytes)}"
                ),
            )

        for result in iter_video_results(paths, config, workers):
            stats.update(result)
            if result.error is None:
                for key, wav_bytes in result.samples:
                    outgoing = shuffle_buffer.push((key, wav_bytes))
                    if outgoing is not None:
                        writer.write(*outgoing)
            else:
                failures.append(result)

            overall_progress.update(
                overall_id,
                advance=1,
            )
            update_metrics()

        buffered_samples = shuffle_buffer.buffered_samples
        if buffered_samples:
            overall_progress.update(
                drain_id,
                total=buffered_samples,
                completed=0,
                visible=True,
            )
            for sample_index, sample in enumerate(shuffle_buffer.drain(), start=1):
                writer.write(*sample)
                overall_progress.advance(drain_id)
                if sample_index % 256 == 0:
                    update_metrics()
            update_metrics()
            overall_progress.update(drain_id, visible=False)

    writer.close()
    elapsed = time.perf_counter() - conversion_start
    stats.cpu_seconds += time.process_time() - main_cpu_start
    return stats, failures, elapsed, shuffle_buffer.stats()


def verify_shards(records: list[ShardRecord]) -> dict[str, int]:
    member_count = 0
    duplicate_count = 0
    invalid_name_count = 0
    seen_names: set[str] = set()

    with Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        transient=True,
        console=CONSOLE,
    ) as progress:
        task_id = progress.add_task("Verifying tar shards", total=len(records))
        for record in records:
            with tarfile.open(record.path, mode="r") as shard:
                for member in shard:
                    member_count += 1
                    if (
                        not member.isfile()
                        or not member.name.endswith(".wav")
                        or "/" in member.name
                    ):
                        invalid_name_count += 1
                    if member.name in seen_names:
                        duplicate_count += 1
                    seen_names.add(member.name)
            progress.advance(task_id)

    return {
        "members": member_count,
        "duplicates": duplicate_count,
        "invalid_members": invalid_name_count,
    }


def format_bytes(n_bytes: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    value = float(n_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:,.2f} {unit}"
        value /= 1024.0
    return f"{value:,.2f} PiB"


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    days, remainder = divmod(seconds, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, secs = divmod(remainder, 60)
    if days >= 1:
        return f"{int(days):,}d {int(hours):02d}h {int(minutes):02d}m"
    if hours >= 1:
        return f"{int(hours):,}h {int(minutes):02d}m {int(secs):02d}s"
    return f"{int(minutes):02d}m {secs:04.1f}s"


def project_from_wav_throughput(
    target_wavs: int,
    measured_wavs: int,
    conversion_seconds: float,
    output_bytes: int,
    chunk_seconds: float,
) -> dict[str, int | float | str | None]:
    projected_audio_seconds = target_wavs * chunk_seconds
    if measured_wavs == 0:
        return {
            "assumed_total_wavs": target_wavs,
            "source_frame_equivalent": target_wavs * 2,
            "wall_seconds_at_measured_throughput": None,
            "wall_days_at_measured_throughput": None,
            "created_audio_seconds": projected_audio_seconds,
            "created_audio_hours": projected_audio_seconds / 3600,
            "output_bytes": None,
            "note": (
                "No WAV was retained in the benchmark, so runtime and output-size "
                "projections are unavailable."
            ),
        }

    scale = target_wavs / measured_wavs
    projected_seconds = conversion_seconds * scale
    return {
        "assumed_total_wavs": target_wavs,
        "source_frame_equivalent": target_wavs * 2,
        "wall_seconds_at_measured_throughput": projected_seconds,
        "wall_days_at_measured_throughput": projected_seconds / 86_400,
        "created_audio_seconds": projected_audio_seconds,
        "created_audio_hours": projected_audio_seconds / 3600,
        "output_bytes": output_bytes * scale,
        "note": (
            "Linear projection from measured retained-WAV throughput. It excludes "
            "queue time and full-dataset discovery overhead."
        ),
    }


def build_report(
    args: argparse.Namespace,
    output_dir: Path,
    paths: list[Path],
    stats: AggregateStats,
    records: list[ShardRecord],
    discovery_seconds: float,
    conversion_seconds: float,
    verification_seconds: float,
    verification: dict[str, int] | None,
    ffmpeg_path: str,
    ffmpeg_version: str,
    available_cpus: int,
    shuffle_stats: ShuffleStats,
) -> dict[str, object]:
    output_bytes = sum(record.bytes for record in records)
    projection = project_from_wav_throughput(
        target_wavs=args.project_total_wavs,
        measured_wavs=stats.kept_chunks,
        conversion_seconds=conversion_seconds,
        output_bytes=output_bytes,
        chunk_seconds=args.chunk_seconds,
    )

    return {
        "created_at": datetime.now(tz=UTC).isoformat(),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
            "available_cpu_count": available_cpus,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "configuration": {
            "dataset_root": str(args.dataset_root),
            "output_dir": str(output_dir),
            "requested_videos": args.max_videos,
            "selected_videos": len(paths),
            "seed": args.seed,
            "workers": args.workers,
            "ffmpeg": ffmpeg_path,
            "ffmpeg_version": ffmpeg_version,
            "ffmpeg_threads": args.ffmpeg_threads,
            "sample_rate": args.sample_rate,
            "chunk_seconds": args.chunk_seconds,
            "silence_threshold_db": args.silence_threshold_db,
            "activity_window_ms": args.activity_window_ms,
            "min_active_fraction": args.min_active_fraction,
            "shard_size_gib": args.shard_size_gib,
            "shuffle_buffer_samples": args.shuffle_buffer_samples,
            "project_total_wavs": args.project_total_wavs,
        },
        "timing_seconds": {
            "discovery": discovery_seconds,
            "conversion": conversion_seconds,
            "verification": verification_seconds,
            "end_to_end": discovery_seconds + conversion_seconds + verification_seconds,
            "sum_worker": stats.worker_seconds,
        },
        "measured": {
            **asdict(stats),
            "realtime_factor": (
                stats.decoded_seconds / conversion_seconds
                if conversion_seconds > 0
                else 0.0
            ),
            "videos_per_second": (
                stats.attempted_videos / conversion_seconds
                if conversion_seconds > 0
                else 0.0
            ),
            "average_cpu_utilization_percent": (
                100.0 * stats.cpu_seconds / (conversion_seconds * available_cpus)
                if conversion_seconds > 0
                else 0.0
            ),
            "average_read_bytes_per_second": (
                stats.source_bytes / conversion_seconds
                if conversion_seconds > 0
                else 0.0
            ),
            "average_write_bytes_per_second": (
                output_bytes / conversion_seconds if conversion_seconds > 0 else 0.0
            ),
            "total_read_bytes": stats.source_bytes,
            "total_written_bytes": output_bytes,
            "created_audio_seconds": stats.kept_chunks * args.chunk_seconds,
            "created_audio_hours": (stats.kept_chunks * args.chunk_seconds / 3600),
            "output_bytes": output_bytes,
            "shards": len(records),
            "shuffle_buffer": asdict(shuffle_stats),
        },
        "projection": projection,
        "shards": [asdict(record) for record in records],
        "verification": verification,
    }


def print_summary(report: dict[str, object]) -> None:
    measured = report["measured"]
    projection = report["projection"]
    configuration = report["configuration"]
    assert isinstance(measured, dict)
    assert isinstance(projection, dict)
    assert isinstance(configuration, dict)

    table = Table(title="YT-Temporal-180M WebDataset benchmark")
    table.add_column("Metric", style="cyan")
    table.add_column("Measured", justify="right")
    table.add_row(
        "Videos",
        f"{measured['successful_videos']:,} successful / "
        f"{measured['attempted_videos']:,} attempted",
    )
    table.add_row(
        "Decoded audio",
        f"{float(measured['decoded_seconds']) / 3600:,.2f} h",
    )
    table.add_row(
        "Conversion wall time",
        format_duration(float(report["timing_seconds"]["conversion"])),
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
    table.add_row(
        "Created audio",
        f"{float(measured['created_audio_hours']):,.2f} h",
    )
    table.add_row("Silent chunks removed", f"{measured['silent_chunks']:,}")
    table.add_row("Output shards", f"{measured['shards']:,}")
    table.add_row("Output size", format_bytes(float(measured["output_bytes"])))
    shuffle_buffer = measured["shuffle_buffer"]
    assert isinstance(shuffle_buffer, dict)
    if int(shuffle_buffer["capacity_samples"]) > 0:
        table.add_row(
            "Peak shuffle buffer",
            (
                f"{int(shuffle_buffer['peak_samples']):,} WAVs / "
                f"{format_bytes(float(shuffle_buffer['peak_bytes']))}"
            ),
        )
    table.add_section()
    projected_wall_seconds = projection["wall_seconds_at_measured_throughput"]
    projected_output_bytes = projection["output_bytes"]
    table.add_row(
        f"Projected time for {int(projection['assumed_total_wavs']):,} WAVs",
        (
            format_duration(float(projected_wall_seconds))
            if projected_wall_seconds is not None
            else "unavailable"
        ),
    )
    table.add_row(
        "Projected created audio",
        f"{float(projection['created_audio_hours']):,.2f} h",
    )
    table.add_row(
        "Projected output size",
        (
            format_bytes(float(projected_output_bytes))
            if projected_output_bytes is not None
            else "unavailable"
        ),
    )
    table.add_row("Workers", f"{configuration['workers']}")
    CONSOLE.print(table)
    CONSOLE.print(
        "[yellow]Projection is linear from this subset. Repeat with a larger sample "
        "before planning the full conversion.[/yellow]"
    )


def _ffmpeg_version(ffmpeg_path: str) -> str:
    result = subprocess.run(
        [ffmpeg_path, "-version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines()[0]


def main() -> None:
    args = parse_args()
    validate_args(args)

    ffmpeg_path = shutil.which(args.ffmpeg)
    if ffmpeg_path is None:
        raise FileNotFoundError(
            f"FFmpeg executable not found: {args.ffmpeg}. Load the FFmpeg module."
        )
    ffmpeg_version = _ffmpeg_version(ffmpeg_path)

    output_dir = resolve_output_dir(args.output_dir)
    prepare_output_dir(output_dir)
    videos_dir = args.dataset_root.expanduser().resolve() / "videos"

    discovery_start = time.perf_counter()
    if args.input_manifest is None:
        paths = discover_video_subset(
            videos_dir=videos_dir,
            max_videos=args.max_videos,
            candidate_multiplier=args.candidate_multiplier,
            seed=args.seed,
        )
    else:
        paths = load_input_manifest(
            manifest_path=args.input_manifest.expanduser().resolve(),
            videos_dir=videos_dir,
            max_videos=args.max_videos,
        )
    discovery_seconds = time.perf_counter() - discovery_start
    if not paths:
        raise RuntimeError(f"No MP4 videos selected under {videos_dir}")

    manifest_path = output_dir / "selected-videos.txt"
    manifest_path.write_text("".join(f"{path}\n" for path in paths))

    CONSOLE.print(
        f"Selected [bold]{len(paths):,}[/bold] videos across the dataset in "
        f"{discovery_seconds:.2f}s."
    )
    CONSOLE.print(f"Output: [bold]{output_dir}[/bold]")
    CONSOLE.print(
        f"Workers: {args.workers}; FFmpeg threads per worker: {args.ffmpeg_threads}"
    )
    if args.shuffle_buffer_samples:
        estimated_shuffle_bytes = (
            args.shuffle_buffer_samples
            * round(args.sample_rate * args.chunk_seconds)
            * PCM_BYTES_PER_SAMPLE
        )
        CONSOLE.print(
            f"Pre-shard shuffle buffer: {args.shuffle_buffer_samples:,} WAVs "
            f"(approximately {format_bytes(estimated_shuffle_bytes)} of PCM)"
        )
    else:
        CONSOLE.print("Pre-shard shuffle buffer: disabled")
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
    report_path = output_dir / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print_summary(report)
    CONSOLE.print(f"Detailed report: [bold]{report_path}[/bold]")
    CONSOLE.print(f"Reusable input manifest: [bold]{manifest_path}[/bold]")
    if failures:
        CONSOLE.print(
            f"[yellow]{len(failures):,} videos failed; see {failures_path}.[/yellow]"
        )


if __name__ == "__main__":
    main()
