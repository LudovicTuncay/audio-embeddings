from __future__ import annotations

import functools
import sys
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import torchaudio

from src.callbacks.visualization_callback import VisualizationCallback
from src.models.best_rq3_module import BestRQ3Module


class _FakeAudio:
    def __init__(self, data: np.ndarray, sample_rate: int, caption: str) -> None:
        self.data = np.asarray(data)
        self.sample_rate = sample_rate
        self.caption = caption


class _FakeImage:
    def __init__(self, figure: Any, caption: str) -> None:
        self.figure = figure
        self.caption = caption


class _FakeTable:
    def __init__(self, columns: list[str], data: list[list[Any]]) -> None:
        self.columns = columns
        self.data = data


class _RecordingExperiment:
    def __init__(self) -> None:
        self.logged_payloads: list[dict[str, Any]] = []

    def log(self, payload: dict[str, Any]) -> None:
        self.logged_payloads.append(payload)


class _DummyWandbLogger:
    def __init__(self) -> None:
        self.experiment = _RecordingExperiment()


def _install_fake_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_wandb = SimpleNamespace(
        Audio=_FakeAudio,
        Image=_FakeImage,
        Table=_FakeTable,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)


def _make_tiny_waveform_net_config(num_sections: int) -> dict[str, object]:
    return {
        "feature_encoder": {
            "conv_layers_spec": [(16, 4, 2)],
            "in_channels": 1,
            "dropout": 0.0,
            "mode": "default",
            "conv_bias": False,
            "depthwise": False,
        },
        "masking": {
            "target_masks_per_context": 2,
            "target_prob": 0.2,
            "target_length": 4,
            "distance": 1,
        },
        "sampling": {
            "sample_rate": 16000,
            "enabled": True,
            "num_sections": num_sections,
            "section_seconds": 0.04,
            "train_only": True,
            "eval_mode": "center_single",
            "loudness_target_dbfs": -14.0,
            "instance_norm": True,
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 319,
            "img_size": (1, 319),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 319,
            "img_size": (1, 319),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
    }


def _make_best_rq3_module(num_sections: int) -> BestRQ3Module:
    return BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(num_sections=num_sections),
        codebook_dim=8,
        vocab_size=64,
    )


def _make_trainer() -> SimpleNamespace:
    return SimpleNamespace(
        current_epoch=0,
        datamodule=SimpleNamespace(target_sample_rate=16000),
    )


def _extract_logged_table(logger: _DummyWandbLogger) -> _FakeTable:
    payload = logger.experiment.logged_payloads[-1]
    return next(iter(payload.values()))


def test_multichannel_spectrogram_plot_uses_one_panel_per_channel() -> None:
    callback = VisualizationCallback()
    spec = np.random.default_rng(0).standard_normal((3, 8, 12)).astype(np.float32)
    mask = np.array([True, False, False, True])

    figure = callback._plot_spectrogram_with_mask(
        spec,
        mask,
        patch_size=(4, 6),
        grid_size=(2, 2),
        channel_labels=["Log-mel", "Δ Log-mel", "Δ² Log-mel"],
    )

    visible_axes = [axis for axis in figure.axes if axis.get_visible()]
    assert len(visible_axes) == 3
    assert [axis.get_title() for axis in visible_axes] == [
        "Log-mel",
        "Δ Log-mel",
        "Δ² Log-mel",
    ]
    plt.close(figure)


def test_log_mel_spectrogram_plot_labels_delta_channels() -> None:
    spec = torch.randn(3, 8, 12)
    spectrogram = SimpleNamespace(
        representation="log_mel",
        base_output_channels=1,
        add_delta=True,
        add_delta_delta=True,
    )

    display, labels = VisualizationCallback._prepare_spectrogram_for_plotting(
        spec,
        spectrogram,
    )

    assert display.shape == (3, 8, 12)
    assert labels == ["Log-mel", "Δ Log-mel", "Δ² Log-mel"]


def test_complex_spectrogram_plot_adds_magnitude_derivatives() -> None:
    torch.manual_seed(0)
    base = torch.randn(2, 8, 12)
    delta = torchaudio.functional.compute_deltas(
        base,
        win_length=5,
        mode="replicate",
    )
    delta_delta = torchaudio.functional.compute_deltas(
        delta,
        win_length=5,
        mode="replicate",
    )
    spec = torch.cat([base, delta, delta_delta])
    spectrogram = SimpleNamespace(
        representation="complex_mel",
        base_output_channels=2,
        add_delta=True,
        add_delta_delta=True,
        delta_win_length=5,
    )

    display, labels = VisualizationCallback._prepare_spectrogram_for_plotting(
        spec,
        spectrogram,
    )

    assert labels == [
        "Real",
        "Imaginary",
        "Δ Real",
        "Δ Imaginary",
        "Δ² Real",
        "Δ² Imaginary",
        "Magnitude (log-compressed)",
        "Δ Magnitude",
        "Δ² Magnitude",
    ]
    assert display.shape == (9, 8, 12)

    magnitude = torch.linalg.vector_norm(base, dim=0)
    magnitude_delta = torchaudio.functional.compute_deltas(
        magnitude,
        win_length=5,
        mode="replicate",
    )
    magnitude_delta_delta = torchaudio.functional.compute_deltas(
        magnitude_delta,
        win_length=5,
        mode="replicate",
    )
    torch.testing.assert_close(torch.from_numpy(display[6]), magnitude)
    torch.testing.assert_close(torch.from_numpy(display[7]), magnitude_delta)
    torch.testing.assert_close(torch.from_numpy(display[8]), magnitude_delta_delta)


def _table_rows(table: _FakeTable) -> list[dict[str, Any]]:
    return [dict(zip(table.columns, row, strict=True)) for row in table.data]


def test_best_rq3_visualization_logs_all_sections_for_selected_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_wandb(monkeypatch)
    torch.manual_seed(0)

    module = _make_best_rq3_module(num_sections=3)
    callback = VisualizationCallback(num_samples=2)
    trainer = _make_trainer()
    logger = _DummyWandbLogger()
    batch = {"waveform": torch.randn(3, 1, 1280)}

    expanded_batch = module.section_sampler.expand_batch(batch, training=True)
    module._cache_visualization_sections(batch["waveform"], expanded_batch["waveform"])

    callback._log_waveform_visualizations(
        logger=logger,  # type: ignore[arg-type]
        trainer=trainer,  # type: ignore[arg-type]
        pl_module=module,
        batch=batch,
        batch_idx=1,
    )

    rows = _table_rows(_extract_logged_table(logger))
    assert len(rows) == 8

    source_rows = [row for row in rows if row["Row Type"] == "source"]
    assert len(source_rows) == 2
    assert [row["Sample Idx"] for row in source_rows] == [0, 1]
    assert all(row["Section Idx"] is None for row in source_rows)

    section_rows = [row for row in rows if row["Row Type"] == "section"]
    assert len(section_rows) == 6
    assert [(row["Sample Idx"], row["Section Idx"]) for row in section_rows] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    ]


def test_best_rq3_visualization_uses_cached_sections_without_resampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_wandb(monkeypatch)
    torch.manual_seed(0)

    module = _make_best_rq3_module(num_sections=2)
    callback = VisualizationCallback(num_samples=1)
    trainer = _make_trainer()
    logger = _DummyWandbLogger()
    batch = {"waveform": torch.randn(2, 1, 1280)}

    expanded_batch = module.section_sampler.expand_batch(batch, training=True)
    module._cache_visualization_sections(batch["waveform"], expanded_batch["waveform"])
    expected_sections = expanded_batch["waveform"][:2, 0].detach().cpu().numpy()

    monkeypatch.setattr(
        module.section_sampler,
        "expand_batch",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("visualization should use cached training sections")
        ),
    )
    monkeypatch.setattr(
        module.section_sampler,
        "sample",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("visualization should not resample sections")
        ),
    )

    callback._log_waveform_visualizations(
        logger=logger,  # type: ignore[arg-type]
        trainer=trainer,  # type: ignore[arg-type]
        pl_module=module,
        batch=batch,
        batch_idx=0,
    )

    rows = _table_rows(_extract_logged_table(logger))
    section_rows = [row for row in rows if row["Row Type"] == "section"]
    assert len(section_rows) == 2
    for row, expected_audio in zip(section_rows, expected_sections, strict=True):
        np.testing.assert_allclose(row["Audio"].data, expected_audio)


def test_best_rq3_visualization_falls_back_to_source_rows_without_section_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_wandb(monkeypatch)
    torch.manual_seed(0)

    module = _make_best_rq3_module(num_sections=1)
    callback = VisualizationCallback(num_samples=2)
    trainer = _make_trainer()
    logger = _DummyWandbLogger()
    batch = {"waveform": torch.randn(3, 1, 1280)}

    callback._log_waveform_visualizations(
        logger=logger,  # type: ignore[arg-type]
        trainer=trainer,  # type: ignore[arg-type]
        pl_module=module,
        batch=batch,
        batch_idx=2,
    )

    rows = _table_rows(_extract_logged_table(logger))
    assert len(rows) == 2
    assert all(row["Row Type"] == "source" for row in rows)
    assert [row["Sample Idx"] for row in rows] == [0, 1]
    assert all(row["Section Idx"] is None for row in rows)
