import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.hear.audio import HearAudioPreprocessor
from src.hear.dummy import DummyEmbeddingModel
from src.hear.task_embeddings import embedding_cache_fingerprint
from src.hear.task_embeddings import EmbeddingProgress
from src.hear.task_embeddings import extract_task_embeddings
from src.hear.task_embeddings import resolve_extraction_workers
from src.hear.task_embeddings import AudioPreparationPool


def _write_scene_task(root: Path) -> None:
    metadata = {
        "task_name": "synthetic_scene",
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "evaluation": ["top1_acc"],
        "split_mode": "trainvaltest",
        "splits": ["train", "valid", "test"],
        "sample_rate": 48000,
        "sample_duration": 0.02,
    }
    (root / "task_metadata.json").write_text(json.dumps(metadata))
    (root / "labelvocabulary.csv").write_text("label,idx\nzero,0\none,1\n")
    for split in metadata["splits"]:
        (root / "48000" / split).mkdir(parents=True)
        split_labels = {}
        for index in range(2):
            filename = f"{split}-{index}.wav"
            waveform = np.full(960, index * 0.1, dtype=np.float32)
            sf.write(root / "48000" / split / filename, waveform, 48000)
            split_labels[filename] = ["one" if index else "zero"]
        (root / f"{split}.json").write_text(json.dumps(split_labels))


def _write_event_task(root: Path) -> None:
    metadata = {
        "task_name": "synthetic_event",
        "embedding_type": "event",
        "prediction_type": "multilabel",
        "evaluation": ["event_onset_200ms_fms"],
        "split_mode": "trainvaltest",
        "splits": ["train", "valid", "test"],
        "sample_rate": 48000,
        "sample_duration": 0.04,
    }
    (root / "task_metadata.json").write_text(json.dumps(metadata))
    (root / "labelvocabulary.csv").write_text("label,idx\nhit,0\n")
    for split in metadata["splits"]:
        (root / "48000" / split).mkdir(parents=True)
        filename = f"{split}.wav"
        sf.write(
            root / "48000" / split / filename,
            np.ones(1920, dtype=np.float32) * 0.1,
            48000,
        )
        (root / f"{split}.json").write_text(
            json.dumps({filename: [{"label": "hit", "start": 5.0, "end": 25.0}]})
        )


def test_extract_task_resamples_before_dummy_model(tmp_path: Path) -> None:
    task_path = tmp_path / "task"
    task_path.mkdir()
    _write_scene_task(task_path)
    model = DummyEmbeddingModel(sample_rate=16000, embedding_dim=4)
    preprocessor = HearAudioPreprocessor(16000)

    extracted = extract_task_embeddings(
        task_path=task_path,
        cache_dir=tmp_path / "cache",
        model=model,
        preprocessor=preprocessor,
        extraction_preset="native_one_phase",
        artifact_fingerprint="checkpoint-123",
    )

    assert extracted.splits["train"].embeddings.shape == (2, 4)
    assert extracted.splits["train"].targets.shape == (2, 2)
    assert model.seen_sample_lengths == [320] * 6
    assert extracted.resampling_provenance["source_sample_rate"] == 48000
    assert extracted.resampling_provenance["model_sample_rate"] == 16000


@pytest.mark.slow
@pytest.mark.integration
def test_extract_task_reports_file_progress(tmp_path: Path) -> None:
    task_path = tmp_path / "task"
    task_path.mkdir()
    _write_scene_task(task_path)
    events: list[EmbeddingProgress] = []

    extract_task_embeddings(
        task_path=task_path,
        cache_dir=tmp_path / "cache",
        model=DummyEmbeddingModel(sample_rate=16000, embedding_dim=4),
        preprocessor=HearAudioPreprocessor(16000),
        extraction_preset="native_one_phase",
        artifact_fingerprint="checkpoint-123",
        progress_callback=events.append,
        num_workers=2,
    )

    assert events[0] == EmbeddingProgress("synthetic_scene", 0, 6, "extracting")
    assert events[-1] == EmbeddingProgress("synthetic_scene", 6, 6, "complete")
    assert any(0 < event.completed_files < 6 for event in events)


def test_extraction_worker_auto_resolution_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.hear.task_embeddings.os.sched_getaffinity",
        lambda _: set(range(32)),
        raising=False,
    )
    assert resolve_extraction_workers(0) == 8
    assert resolve_extraction_workers(3) == 3


def test_cache_fingerprint_changes_with_resampler_or_rate() -> None:
    base = embedding_cache_fingerprint(
        artifact_fingerprint="abc",
        task_id="task",
        extraction_preset="overlap50_two_phase",
        model_sample_rate=16000,
        resampler={"method": "sinc", "rolloff": 0.99},
    )
    changed_rate = embedding_cache_fingerprint(
        artifact_fingerprint="abc",
        task_id="task",
        extraction_preset="overlap50_two_phase",
        model_sample_rate=24000,
        resampler={"method": "sinc", "rolloff": 0.99},
    )
    changed_resampler = embedding_cache_fingerprint(
        artifact_fingerprint="abc",
        task_id="task",
        extraction_preset="overlap50_two_phase",
        model_sample_rate=16000,
        resampler={"method": "sinc", "rolloff": 0.95},
    )
    assert len({base, changed_rate, changed_resampler}) == 3


def test_extract_timestamp_task_keeps_event_times_in_milliseconds(
    tmp_path: Path,
) -> None:
    task_path = tmp_path / "event-task"
    task_path.mkdir()
    _write_event_task(task_path)
    extracted = extract_task_embeddings(
        task_path=task_path,
        cache_dir=tmp_path / "event-cache",
        model=DummyEmbeddingModel(sample_rate=16000, embedding_dim=4),
        preprocessor=HearAudioPreprocessor(16000),
        extraction_preset="native_one_phase",
        artifact_fingerprint="event-checkpoint",
    )

    train = extracted.splits["train"]
    assert train.timestamps_ms is not None
    assert train.embeddings.shape[0] == train.timestamps_ms.shape[0]
    assert train.targets[:, 0].sum() > 0
    assert extracted.target_events_by_split["train"]["train.wav"][0] == {
        "label": "hit",
        "start": 5.0,
        "end": 25.0,
    }


@pytest.mark.parametrize("event_task", [False, True])
def test_async_writer_preserves_embedding_bytes_and_cache_reuse(tmp_path, event_task):
    task = tmp_path / "task"
    task.mkdir()
    (_write_event_task if event_task else _write_scene_task)(task)
    arguments = dict(
        task_path=task,
        preprocessor=HearAudioPreprocessor(16000),
        extraction_preset="native_one_phase",
        artifact_fingerprint="same",
    )
    for async_write in (False, True):
        extract_task_embeddings(
            **arguments,
            cache_dir=tmp_path / str(async_write),
            model=DummyEmbeddingModel(sample_rate=16000, embedding_dim=4),
            async_write=async_write,
        )
    for name in ("train", "valid", "test"):
        for filename in (
            "embeddings.f32",
            "targets.f32",
            "filenames.json",
            "dimensions.json",
        ):
            assert (tmp_path / "True" / name / filename).read_bytes() == (
                tmp_path / "False" / name / filename
            ).read_bytes()
        if event_task:
            assert (tmp_path / "True" / name / "timestamps.f64.npy").read_bytes() == (
                tmp_path / "False" / name / "timestamps.f64.npy"
            ).read_bytes()
    unused = DummyEmbeddingModel(sample_rate=16000, embedding_dim=4)
    extract_task_embeddings(**arguments, cache_dir=tmp_path / "True", model=unused)
    assert unused.seen_sample_lengths == []


@pytest.mark.integration
def test_persistent_audio_pool_matches_serial_across_tasks(tmp_path):
    preprocessor = HearAudioPreprocessor(16000)
    with AudioPreparationPool(preprocessor, 2) as pool:
        executor = pool.executor
        for index in range(2):
            task = tmp_path / f"task{index}"
            task.mkdir()
            _write_scene_task(task)
            kwargs = dict(
                task_path=task,
                preprocessor=preprocessor,
                extraction_preset="native_one_phase",
                artifact_fingerprint="pool",
            )
            serial = extract_task_embeddings(
                **kwargs,
                cache_dir=tmp_path / f"serial{index}",
                model=DummyEmbeddingModel(sample_rate=16000, embedding_dim=4),
                num_workers=1,
            )
            parallel = extract_task_embeddings(
                **kwargs,
                cache_dir=tmp_path / f"parallel{index}",
                model=DummyEmbeddingModel(sample_rate=16000, embedding_dim=4),
                num_workers=2,
                audio_pool=pool,
            )
            assert pool.executor is executor
            for name in serial.splits:
                np.testing.assert_array_equal(
                    serial.splits[name].embeddings, parallel.splits[name].embeddings
                )
