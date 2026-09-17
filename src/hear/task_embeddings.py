from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import os
import shutil
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np
import soundfile as sf
import torch

from src.hear.adapters import EmbeddingOutput
from src.hear.audio import HearAudioPreprocessor
from src.hear.registry import HEAR_EXPECTED_SAMPLE_RATE
from src.hear.task_data import SplitArrays

_WORKER_PREPROCESSOR: HearAudioPreprocessor | None = None


class EmbeddingModel(Protocol):
    sample_rate: int
    embedding_dim: int

    def extract_one(self, waveform: torch.Tensor) -> EmbeddingOutput: ...


@dataclass(frozen=True)
class TaskEmbeddingData:
    metadata: dict[str, Any]
    label_to_idx: dict[str, int]
    splits: dict[str, SplitArrays]
    target_events_by_split: dict[str, dict[str, list[dict[str, Any]]]] | None
    cache_dir: Path
    cache_fingerprint: str
    resampling_provenance: dict[str, object]


@dataclass(frozen=True)
class EmbeddingProgress:
    task_name: str
    completed_files: int
    total_files: int
    stage: str


def resolve_extraction_workers(num_workers: int) -> int:
    """Resolve zero to a conservative CPU-process count; one disables the pool."""

    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")
    if num_workers:
        return num_workers
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        available_cpus = os.cpu_count() or 1
    return max(1, min(8, available_cpus))


def _initialize_audio_worker(
    target_sample_rate: int,
    expected_source_sample_rate: int,
    channel_policy: str,
) -> None:
    global _WORKER_PREPROCESSOR
    torch.set_num_threads(1)
    _WORKER_PREPROCESSOR = HearAudioPreprocessor(
        target_sample_rate,
        expected_source_sample_rate=expected_source_sample_rate,
        channel_policy=channel_policy,
    )


def _decode_and_prepare_audio(audio_path: Path) -> np.ndarray:
    if _WORKER_PREPROCESSOR is None:
        raise RuntimeError("HEAR audio worker was not initialized")
    audio, source_sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(audio.T.copy())
    prepared = _WORKER_PREPROCESSOR(
        waveform,
        source_sample_rate=int(source_sample_rate),
    )
    return prepared.waveform.numpy()


def _prepare_audio_serially(
    audio_path: Path,
    preprocessor: HearAudioPreprocessor,
) -> torch.Tensor:
    audio, source_sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(audio.T.copy())
    return preprocessor(
        waveform,
        source_sample_rate=int(source_sample_rate),
    ).waveform


def _prepared_waveforms(
    audio_paths: list[Path],
    *,
    preprocessor: HearAudioPreprocessor,
    num_workers: int,
    prefetch_factor: int,
):
    if num_workers == 1:
        for audio_path in audio_paths:
            yield _prepare_audio_serially(audio_path, preprocessor)
        return

    context = multiprocessing.get_context("spawn")
    max_pending = num_workers * prefetch_factor
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=context,
        initializer=_initialize_audio_worker,
        initargs=(
            preprocessor.target_sample_rate,
            preprocessor.expected_source_sample_rate,
            preprocessor.channel_policy,
        ),
    ) as executor:
        remaining = iter(audio_paths)
        pending: deque[Future[np.ndarray]] = deque()
        for _ in range(min(max_pending, len(audio_paths))):
            pending.append(executor.submit(_decode_and_prepare_audio, next(remaining)))
        while pending:
            yield torch.from_numpy(pending.popleft().result())
            try:
                audio_path = next(remaining)
            except StopIteration:
                continue
            pending.append(executor.submit(_decode_and_prepare_audio, audio_path))


def embedding_cache_fingerprint(
    *,
    artifact_fingerprint: str,
    task_id: str,
    extraction_preset: str,
    model_sample_rate: int,
    resampler: Mapping[str, Any],
) -> str:
    payload = {
        "artifact": artifact_fingerprint,
        "task": task_id,
        "extraction_preset": extraction_preset,
        "model_sample_rate": model_sample_rate,
        "resampler": dict(resampler),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _label_vocabulary(task_path: Path) -> dict[str, int]:
    with (task_path / "labelvocabulary.csv").open(newline="") as handle:
        rows = csv.DictReader(handle)
        result = {str(row["label"]): int(row["idx"]) for row in rows}
    if not result or set(result.values()) != set(range(len(result))):
        raise ValueError("HEAR label vocabulary indices must be contiguous from zero")
    return result


def _one_hot(labels: list[Any], label_to_idx: Mapping[str, int]) -> np.ndarray:
    target = np.zeros(len(label_to_idx), dtype=np.float32)
    for label in labels:
        target[label_to_idx[str(label)]] = 1.0
    return target


def _timestamp_targets(
    events: list[dict[str, Any]],
    timestamps_ms: np.ndarray,
    label_to_idx: Mapping[str, int],
) -> np.ndarray:
    targets = np.zeros((len(timestamps_ms), len(label_to_idx)), dtype=np.float32)
    for event in events:
        active = (timestamps_ms >= float(event["start"])) & (
            timestamps_ms <= float(event["end"]) + 0.0001
        )
        targets[active, label_to_idx[str(event["label"])]] = 1.0
    return targets


def _append_array(handle, values: np.ndarray) -> None:  # noqa: ANN001
    contiguous = np.asarray(values, dtype=np.float32, order="C")
    handle.write(contiguous.tobytes())


def _load_cached_splits(
    cache_dir: Path,
    metadata: Mapping[str, Any],
) -> dict[str, SplitArrays]:
    splits: dict[str, SplitArrays] = {}
    for split_name in metadata["splits"]:
        split_dir = cache_dir / split_name
        dimensions = json.loads((split_dir / "dimensions.json").read_text())
        count, embedding_dim, label_count = map(int, dimensions)
        embeddings = np.memmap(
            split_dir / "embeddings.f32",
            dtype=np.float32,
            mode="r",
            shape=(count, embedding_dim),
        )
        targets = np.memmap(
            split_dir / "targets.f32",
            dtype=np.float32,
            mode="r",
            shape=(count, label_count),
        )
        filenames = json.loads((split_dir / "filenames.json").read_text())
        timestamp_path = split_dir / "timestamps.f64.npy"
        timestamps = (
            np.load(timestamp_path, mmap_mode="r") if timestamp_path.is_file() else None
        )
        splits[split_name] = SplitArrays(
            embeddings=embeddings,
            targets=targets,
            filenames=filenames,
            timestamps_ms=timestamps,
        )
    return splits


def _normalized_event_targets(
    task_path: Path,
    metadata: Mapping[str, Any],
) -> dict[str, dict[str, list[dict[str, Any]]]] | None:
    if metadata["embedding_type"] != "event":
        return None
    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split_name in metadata["splits"]:
        split_data = json.loads((task_path / f"{split_name}.json").read_text())
        result[split_name] = {
            Path(filename).name: events for filename, events in split_data.items()
        }
    return result


def extract_task_embeddings(
    *,
    task_path: Path,
    cache_dir: Path,
    model: EmbeddingModel,
    preprocessor: HearAudioPreprocessor,
    extraction_preset: str,
    artifact_fingerprint: str,
    num_workers: int = 1,
    prefetch_factor: int = 2,
    progress_callback: Callable[[EmbeddingProgress], None] | None = None,
) -> TaskEmbeddingData:
    """Prepare audio in CPU processes and write ordered one-copy embedding stores."""

    task_path = Path(task_path)
    resolved_workers = resolve_extraction_workers(num_workers)
    if prefetch_factor <= 0:
        raise ValueError(f"prefetch_factor must be positive, got {prefetch_factor}")
    metadata = json.loads((task_path / "task_metadata.json").read_text())
    label_to_idx = _label_vocabulary(task_path)
    task_name = str(metadata.get("task_name", task_path.name))
    total_files = sum(
        len(json.loads((task_path / f"{split_name}.json").read_text()))
        for split_name in metadata["splits"]
    )
    provenance = preprocessor.provenance()
    fingerprint = embedding_cache_fingerprint(
        artifact_fingerprint=artifact_fingerprint,
        task_id=task_name,
        extraction_preset=extraction_preset,
        model_sample_rate=model.sample_rate,
        resampler=provenance,
    )
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "cache-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("fingerprint") == fingerprint:
            if progress_callback is not None:
                progress_callback(
                    EmbeddingProgress(task_name, total_files, total_files, "cached")
                )
            return TaskEmbeddingData(
                metadata=metadata,
                label_to_idx=label_to_idx,
                splits=_load_cached_splits(cache_dir, metadata),
                target_events_by_split=_normalized_event_targets(task_path, metadata),
                cache_dir=cache_dir,
                cache_fingerprint=fingerprint,
                resampling_provenance=provenance,
            )
        shutil.rmtree(cache_dir)
    elif cache_dir.exists():
        # A cache without a completion manifest is an interrupted generated
        # intermediate, never a dataset. Rebuild it from the preserved task.
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    embedding_type = str(metadata["embedding_type"])
    completed_files = 0
    if progress_callback is not None:
        progress_callback(
            EmbeddingProgress(task_name, completed_files, total_files, "extracting")
        )
    for split_name in metadata["splits"]:
        split_data = json.loads((task_path / f"{split_name}.json").read_text())
        split_dir = cache_dir / split_name
        split_dir.mkdir(parents=True)
        filenames: list[str] = []
        timestamps: list[np.ndarray] = []
        count = 0
        with (
            (split_dir / "embeddings.f32").open("wb") as embedding_handle,
            (split_dir / "targets.f32").open("wb") as target_handle,
        ):
            split_items = list(split_data.items())
            audio_paths = [
                (task_path / str(HEAR_EXPECTED_SAMPLE_RATE) / split_name / filename)
                for filename, _ in split_items
            ]
            waveforms = _prepared_waveforms(
                audio_paths,
                preprocessor=preprocessor,
                num_workers=resolved_workers,
                prefetch_factor=prefetch_factor,
            )
            for (filename, labels), waveform in zip(
                split_items, waveforms, strict=True
            ):
                # Resampling and channel conversion have completed before the model
                # sees the waveform. Adapter padding, phases, frontend, and windows
                # therefore all operate at the declared model sampling rate.
                output = model.extract_one(waveform)
                if embedding_type == "scene":
                    embeddings = output.scene_embedding.detach().cpu().numpy()[None]
                    targets = _one_hot(labels, label_to_idx)[None]
                    output_filenames = [Path(filename).name]
                elif embedding_type == "event":
                    embeddings = output.timestamp_embeddings.detach().cpu().numpy()
                    timestamp_values = (
                        output.timestamps_ms.detach().cpu().numpy().astype(np.float64)
                    )
                    targets = _timestamp_targets(labels, timestamp_values, label_to_idx)
                    output_filenames = [Path(filename).name] * len(embeddings)
                    timestamps.append(timestamp_values)
                else:
                    raise ValueError(f"Unknown HEAR embedding type {embedding_type!r}")
                if embeddings.shape[1] != model.embedding_dim:
                    raise ValueError(
                        f"Encoder returned dimension {embeddings.shape[1]}, "
                        f"expected {model.embedding_dim}"
                    )
                _append_array(embedding_handle, embeddings)
                _append_array(target_handle, targets)
                filenames.extend(output_filenames)
                count += embeddings.shape[0]
                completed_files += 1
                if progress_callback is not None:
                    progress_callback(
                        EmbeddingProgress(
                            task_name,
                            completed_files,
                            total_files,
                            "extracting",
                        )
                    )
        (split_dir / "dimensions.json").write_text(
            json.dumps([count, model.embedding_dim, len(label_to_idx)]) + "\n"
        )
        (split_dir / "filenames.json").write_text(json.dumps(filenames) + "\n")
        if embedding_type == "event":
            np.save(
                split_dir / "timestamps.f64.npy",
                np.concatenate(timestamps).astype(np.float64),
            )

    manifest_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "artifact_fingerprint": artifact_fingerprint,
                "extraction_preset": extraction_preset,
                "task_name": task_name,
                "resampling": provenance,
                "audio_workers": resolved_workers,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if progress_callback is not None:
        progress_callback(
            EmbeddingProgress(task_name, total_files, total_files, "complete")
        )
    return TaskEmbeddingData(
        metadata=metadata,
        label_to_idx=label_to_idx,
        splits=_load_cached_splits(cache_dir, metadata),
        target_events_by_split=_normalized_event_targets(task_path, metadata),
        cache_dir=cache_dir,
        cache_fingerprint=fingerprint,
        resampling_provenance=provenance,
    )
