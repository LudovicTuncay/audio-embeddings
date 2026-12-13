"""Correctness gates for HEAR execution optimizations, including optional CUDA tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import median_filter

from src.hear import probe
from src.hear.scoring import (
    EventLayout,
    EventPostprocessor,
    _event_container,
    compute_event_scores,
    compute_scene_scores,
)
from src.hear.task_data import ConcatenatedArray, SplitArrays


def _split(name: str, count: int = 23) -> SplitArrays:
    values = np.random.default_rng(count).normal(size=(count, 4)).astype(np.float32)
    targets = np.eye(2, dtype=np.float32)[(values[:, 0] > 0).astype(int)]
    return SplitArrays(values, targets, [f"{name}-{i}.wav" for i in range(count)], None)


def _config() -> probe.ProbeConfig:
    return probe.ProbeConfig(1, 8, 0.1, 0.01, 2, 3, 1, 8, "xavier_uniform")


def _metadata() -> dict:
    return dict(
        task_name="synthetic",
        embedding_type="scene",
        prediction_type="multiclass",
        evaluation=["top1_acc", "mAP"],
        split_mode="trainvaltest",
        splits=["train", "valid", "test"],
    )


def test_vectorized_concatenation_preserves_order_duplicates_and_empty_slices():
    arrays = [np.arange(12).reshape(3, 4), np.arange(12, 32).reshape(5, 4)]
    joined = ConcatenatedArray(arrays)
    expected = np.concatenate(arrays)
    for indices in ([7, 0, 3, 3, -1], slice(2, 6), slice(0, 0), slice(None, None, -1)):
        np.testing.assert_array_equal(joined[indices], expected[indices])
    np.testing.assert_array_equal(np.asarray(joined), expected)
    with pytest.raises(IndexError):
        joined[[8]]


def test_memory_map_and_ram_batches_have_identical_contents(tmp_path: Path):
    split = _split("train")
    path = tmp_path / "embeddings.npy"
    np.save(path, split.embeddings)
    split = replace(split, embeddings=np.load(path, mmap_mode="r"))
    ram = probe._RamSplit(torch.tensor(split.embeddings), torch.tensor(split.targets))
    mapped_batches = probe._ArrayBatcher(split, 8, shuffle=True)
    ram_batches = probe._RamBatcher(ram, batch_size=8, device=torch.device("cpu"))
    for _ in range(3):
        for mapped, cached in zip(mapped_batches, ram_batches, strict=True):
            for actual, expected in zip(cached, mapped, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("output", ["top1_acc", "pitch_acc", "chroma_acc", "loss"])
def test_selective_prediction_matches_full_prediction(output: str):
    split = _split("valid")
    model = probe.FullyConnectedProbe(4, 2, "multiclass", _config())
    predictions, loss = probe._predict(
        model, split, batch_size=8, device=torch.device("cpu")
    )
    selected, selected_loss = probe._predict(
        model, split, batch_size=8, device=torch.device("cpu"), output=output
    )
    assert selected_loss == loss
    if output == "loss":
        assert selected is None
    else:
        assert (
            selected
            == compute_scene_scores([output], predictions, split.targets)[output]
        )


def test_training_uses_primary_metric_and_all_folds_receive_cached_data(monkeypatch):
    splits = {f"fold{i}": _split(f"fold{i}") for i in range(3)}
    metadata = {**_metadata(), "split_mode": "presplit_kfold", "splits": list(splits)}
    original_train = probe._train_probe
    original_predict = probe._predict
    training = []
    testing = []

    def train(**kwargs):
        assert kwargs["train_ram"] is not None
        assert kwargs["valid_ram"] is not None
        training.append(kwargs["progress_detail"])
        return original_train(**kwargs)

    def predict(*args, **kwargs):
        assert kwargs["ram_split"] is not None
        if kwargs.get("output") == "top1_acc":
            testing.append(False)
        else:
            testing.append(True)
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(probe, "_train_probe", train)
    monkeypatch.setattr(probe, "_predict", predict)
    result = probe.evaluate_task(
        metadata=metadata,
        label_to_idx={"a": 0, "b": 1},
        splits=splits,
        device=torch.device("cpu"),
        probe_configs=[_config()],
        load_data_in_memory=True,
        max_ram_cache_bytes=1024**2,
    )
    assert len(training) == 3
    assert sum(testing) == 3
    assert "test_mAP_mean" in result["aggregated_scores"]


def test_probe_checkpoints_resume_and_invalidate(tmp_path: Path, monkeypatch):
    kwargs = dict(
        metadata=_metadata(),
        label_to_idx={"a": 0, "b": 1},
        splits={name: _split(name) for name in ("train", "valid", "test")},
        device=torch.device("cpu"),
        probe_configs=[_config()],
        checkpoint_dir=tmp_path,
        resume_fingerprint="artifact-and-dataset-a",
    )
    first = probe.evaluate_task(**kwargs)
    assert len(list(tmp_path.glob("*.pt"))) == 1
    optimizer = torch.optim.Adam

    def forbidden(*args, **kwargs):
        raise AssertionError("completed probes must not retrain")

    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    second = probe.evaluate_task(**kwargs)
    assert first["test"] == second["test"]
    with pytest.raises(AssertionError, match="must not retrain"):
        probe.evaluate_task(**{**kwargs, "resume_fingerprint": "different-artifact"})
    with pytest.raises(AssertionError, match="must not retrain"):
        probe.evaluate_task(
            **{**kwargs, "probe_configs": [replace(_config(), lr=0.02)]}
        )
    monkeypatch.setattr(torch.optim, "Adam", optimizer)


def _legacy_events(
    predictions, filenames, timestamps_ms, labels, threshold, median_ms, minimum
):
    # Independent reference: original HEAR grouping/filtering implementation.
    grouped = {}
    for prediction, filename, timestamp in zip(
        predictions, filenames, timestamps_ms, strict=True
    ):
        grouped.setdefault(filename.split("/")[-1], []).append(
            (float(timestamp), prediction)
        )
    result = {}
    for filename, rows in grouped.items():
        rows.sort(key=lambda item: item[0])
        timestamps = np.asarray([row[0] for row in rows])
        values = np.stack([row[1] for row in rows])
        if median_ms and len(timestamps) > 1:
            delta = float(np.mean(np.diff(timestamps)))
            width = round(median_ms / delta) if delta > 0 else 0
            if width:
                values = median_filter(values, size=(width, 1))
        active = values > threshold
        events = []
        for label in range(active.shape[1]):
            indices = np.flatnonzero(active[:, label])
            if not indices.size:
                continue
            for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                start, end = float(timestamps[group[0]]), float(timestamps[group[-1]])
                if end - start >= minimum:
                    events.append(dict(label=labels[label], start=start, end=end))
        events.sort(key=lambda event: float(event["start"]))
        result[filename] = events
    return result


def test_event_grid_is_exact_with_unsorted_duplicate_timestamps_and_threshold_ties(
    monkeypatch,
):
    rng = np.random.default_rng(13)
    predictions = rng.choice([0.0, 0.5, 0.7, 1.0], size=(40, 2))
    filenames = ["a/file.wav", "b/another.wav"] * 20
    timestamps = rng.choice(np.arange(0, 1000, 50), size=40)
    labels = {0: "a", 1: "b"}
    processor = EventPostprocessor(
        predictions, EventLayout.build(filenames, timestamps), labels
    )
    for threshold in (0.5, 0.7):
        for median_ms in (0, 100, 250):
            for minimum in (0, 125, 250):
                expected = _legacy_events(
                    predictions,
                    filenames,
                    timestamps,
                    labels,
                    threshold,
                    median_ms,
                    minimum,
                )
                assert (
                    processor.events(
                        threshold=threshold,
                        median_filter_ms=median_ms,
                        min_duration=minimum,
                    )
                    == expected
                )
    # Duration changes reuse all filtering and threshold work.
    monkeypatch.setattr(
        "src.hear.scoring.median_filter",
        lambda *a, **k: pytest.fail("repeated median filter"),
    )
    processor.events(threshold=0.5, median_filter_ms=250, min_duration=500)


def test_per_file_event_scoring_matches_flat_container_reference():
    import sed_eval

    targets = {
        "a": [dict(label="hit", start=0.0, end=300.0)],
        "b": [],
        "c": [dict(label="hit", start=500.0, end=900.0)],
    }
    predictions = {
        "a": [dict(label="hit", start=50.0, end=300.0)],
        "b": [dict(label="hit", start=0.0, end=600.0)],
    }
    reference, estimated = _event_container(targets), _event_container(predictions)
    scorer = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=["hit"],
        evaluate_onset=True,
        evaluate_offset=False,
        t_collar=0.2,
    )
    for filename in targets:
        scorer.evaluate(
            reference.filter(filename=filename), estimated.filter(filename=filename)
        )
    expected = scorer.results_overall_metrics()["f_measure"]["f_measure"]
    actual = compute_event_scores(
        ["event_onset_200ms_fms"], predictions, targets, {"hit": 0}
    )
    assert actual["event_onset_200ms_fms"] == expected


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("resident", [False, True])
def test_cuda_batches_and_predictions_preserve_fp32_values(resident):
    device = torch.device("cuda")
    split = _split("gpu", 103)
    ram = probe._RamSplit(
        torch.tensor(split.embeddings).pin_memory(),
        torch.tensor(split.targets).pin_memory(),
    )
    if resident:
        ram = probe._RamSplit(ram.embeddings.to(device), ram.targets.to(device))
    batcher = probe._RamBatcher(ram, batch_size=8, device=device)
    reference = probe._ArrayBatcher(split, 8, shuffle=True)
    # Includes staging-slot reuse, the incomplete batch, and epoch boundaries.
    for _ in range(5):
        results = []
        expected = []
        for batch, cpu_batch in zip(batcher, reference, strict=True):
            results.append(tuple(value.clone() for value in batch))
            expected.append(cpu_batch)
        for batch, cpu_batch in zip(results, expected, strict=True):
            for value, cpu_value in zip(batch, cpu_batch, strict=True):
                torch.testing.assert_close(value.cpu(), cpu_value, rtol=0, atol=0)
    model = probe.FullyConnectedProbe(4, 2, "multiclass", _config()).to(device)
    baseline, loss = probe._predict(model, split, batch_size=8, device=device)
    cached, cached_loss = probe._predict(
        model, split, batch_size=8, device=device, ram_split=ram
    )
    np.testing.assert_array_equal(cached, baseline)
    assert cached_loss == loss
    accuracy, _ = probe._predict(
        model, split, batch_size=8, device=device, ram_split=ram, output="top1_acc"
    )
    assert (
        accuracy
        == compute_scene_scores(["top1_acc"], baseline, split.targets)["top1_acc"]
    )


@pytest.mark.parametrize(
    "device_name", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
def test_async_extraction_matches_original_frozen_encoder(device_name):
    from src.hear.adapters import build_encoder_adapter
    from src.hear.model import ArtifactEmbeddingModel
    from src.hear.task_embeddings import _cpu_output, _device_waveforms
    from tests.test_hear_artifacts import _tiny_config

    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(device_name)
    config, trained = _tiny_config()
    adapter = build_encoder_adapter(config, trained.state_dict()).to(device)
    model = ArtifactEmbeddingModel(adapter, {}, extraction_preset="overlap50_two_phase")
    generator = torch.Generator().manual_seed(81)
    waveforms = [
        torch.randn(1, length, generator=generator) for length in (321, 640, 1281, 1536)
    ]
    reference = [model.extract_one(waveform) for waveform in waveforms]
    copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    pending = []
    for waveform in _device_waveforms(iter(waveforms), device):
        with torch.inference_mode():
            output = model.extract_one(waveform)
        pending.append(
            (
                _cpu_output(output, "scene", copy_stream),
                _cpu_output(output, "event", copy_stream),
            )
        )
    for original, (scene_copy, event_copy) in zip(reference, pending, strict=True):
        for (host, ready), expected in (
            (scene_copy, [original.scene_embedding]),
            (event_copy, [original.timestamp_embeddings, original.timestamps_ms]),
        ):
            if ready is not None:
                ready.synchronize()
            for actual, value in zip(host, expected, strict=True):
                torch.testing.assert_close(actual, value.cpu(), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cache_limit", [1, 1024**2])
def test_cuda_parallel_grid_and_gpu_cache_fallback(cache_limit):
    result = probe.evaluate_task(
        metadata=_metadata(),
        label_to_idx={"a": 0, "b": 1},
        splits={name: _split(name) for name in ("train", "valid", "test")},
        device=torch.device("cuda"),
        probe_configs=[_config(), replace(_config(), lr=0.02)],
        max_parallel_probes=2,
        load_data_in_memory=True,
        max_ram_cache_bytes=1024**2,
        max_gpu_cache_bytes=cache_limit,
    )
    assert result["gpu_cached_embeddings"] == (cache_limit > 1)
    assert result["parallel_probe_workers"] == 2
    assert 0 <= result["test"]["test_top1_acc"] <= 1
