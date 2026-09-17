from __future__ import annotations

import functools
from types import SimpleNamespace

import lightning as L
import pytest
import torch
import torch.nn as nn

from src.callbacks.flops_profiler_callback import FlopsProfilerCallback
from src.models.best_rq2_module import BestRQ2Module
from src.models.best_rq3_module import BestRQ3Module
from src.models.best_rq_module import BestRQModule
from src.utils import instantiate_callbacks


class _DummyLogger:
    def __init__(self) -> None:
        self.logged_hparams: list[dict[str, object]] = []

    def log_hyperparams(self, params: dict[str, object]) -> None:
        self.logged_hparams.append(params)


class _DummyProfileModule(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.spectrogram = SimpleNamespace(
            mel_spec=SimpleNamespace(sample_rate=16000),
        )
        self.train_profile_calls = 0
        self.train_no_mask_profile_calls = 0
        self.encoder_profile_calls = 0

    def training_step(self, batch, batch_idx):  # type: ignore[no-untyped-def]
        raise AssertionError("training_step should not be used for FLOPs profiling")

    def profile_train_loss(self, waveform: torch.Tensor) -> torch.Tensor:
        self.train_profile_calls += 1
        return self.layer(waveform.mean(dim=-1)).sum()

    def profile_train_forward_no_mask(self, waveform: torch.Tensor) -> torch.Tensor:
        self.train_no_mask_profile_calls += 1
        return self.layer(waveform.mean(dim=-1)).sum()

    def profile_encoder_only(self, waveform: torch.Tensor) -> torch.Tensor:
        self.encoder_profile_calls += 1
        return self.layer(waveform.mean(dim=-1))


def _make_tiny_spectrogram_net_config() -> dict[str, object]:
    return {
        "spectrogram": {
            "sample_rate": 16000,
            "n_fft": 256,
            "win_length": 256,
            "hop_length": 64,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8000,
        },
        "patch_embed": {
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "in_chans": 1,
            "embed_dim": 32,
        },
        "masking": {
            "input_size": (16, 16),
            "patch_size": (4, 4),
            "mask_ratio": (0.5, 0.5),
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "pos_embed_type": "rope",
        },
    }


def _make_tiny_waveform_net_config() -> dict[str, object]:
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
            "num_sections": 2,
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


def _fake_run_profile_values(
    values: list[int],
):
    iterator = iter(values)

    def _fake_run_profile(
        fn,
        with_backward: bool,
        device: torch.device,
    ) -> int:
        del device
        output = fn()
        if with_backward:
            output.backward()
        return next(iterator)

    return _fake_run_profile


def test_flops_callback_logs_hparams_and_uses_profile_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _DummyProfileModule()
    logger = _DummyLogger()
    trainer = SimpleNamespace(loggers=[logger], is_global_zero=True, datamodule=None)
    callback = FlopsProfilerCallback(duration_seconds=2.0, batch_size=3)

    values = iter([123, 67, 89, 45])

    def _fake_run_profile(
        fn,
        with_backward: bool,
        device: torch.device,
    ) -> int:
        output = fn()
        if with_backward:
            output.backward()
        return next(values)

    monkeypatch.setattr(callback, "_run_profile", _fake_run_profile)

    callback.on_fit_start(trainer=trainer, pl_module=module)

    assert module.train_profile_calls == 2
    assert module.train_no_mask_profile_calls == 1
    assert module.encoder_profile_calls == 1
    assert len(logger.logged_hparams) == 1

    logged = logger.logged_hparams[0]
    assert logged["model/flops/train"] == 123
    assert logged["model/flops/train_forward_backward"] == 123
    assert logged["model/flops/train_forward_only"] == 67
    assert logged["model/flops/train_forward_only_no_mask"] == 89
    assert logged["model/flops/inference"] == 45
    assert logged["model/flops/input_seconds"] == 2.0
    assert logged["model/flops/input_sample_rate"] == 16000
    assert logged["model/flops/batch_size"] == 3
    assert logged["model/flops/train_includes_backward"] is True
    assert logged["model/shapes/waveform"] == "(3, 1, 32000) (B, C, T)"
    assert logged["model/shapes/encoder_input"] == "N/A"
    assert logged["model/shapes/encoder_output"] == "N/A"
    assert logged["model/shapes/predictor_output"] == "N/A"
    assert logged["model/attention/api"] == "unknown"
    assert logged["model/attention/runtime_backend"] == "unknown"


def test_flops_callback_skips_profiling_for_distributed_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _DummyProfileModule()
    logger = _DummyLogger()
    trainer = SimpleNamespace(
        world_size=2,
        loggers=[logger],
        is_global_zero=True,
        datamodule=None,
    )
    callback = FlopsProfilerCallback(duration_seconds=2.0, batch_size=3)
    warnings: list[str] = []

    monkeypatch.setattr(
        callback,
        "_collect_flops_hparams",
        lambda **kwargs: pytest.fail("distributed profiling must be skipped"),
    )
    monkeypatch.setattr(
        "src.callbacks.flops_profiler_callback.log.warning",
        warnings.append,
    )

    callback.on_fit_start(trainer=trainer, pl_module=module)

    assert callback._has_profiled is False
    assert logger.logged_hparams == []
    assert warnings == [
        "Skipping FLOPs profiling because distributed training is active "
        "(world_size=2)."
    ]


def test_flops_callback_logs_summary_without_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _DummyProfileModule()
    trainer = SimpleNamespace(loggers=[], is_global_zero=True, datamodule=None)
    callback = FlopsProfilerCallback(duration_seconds=2.0, batch_size=1)
    values = iter([67_890_000_000, 89_012_000_000, 45_678_000_000])

    monkeypatch.setattr(
        callback,
        "_run_profile",
        lambda fn, with_backward, device: (
            123_456_000_000 if with_backward else next(values)
        ),
    )

    messages: list[str] = []
    monkeypatch.setattr(
        "src.callbacks.flops_profiler_callback.log.info",
        messages.append,
    )

    callback.on_fit_start(trainer=trainer, pl_module=module)

    assert callback._has_profiled is True
    assert len(messages) == 1
    assert "Model GFLOPs" in messages[0]
    assert "train (fwd+bwd):" in messages[0]
    assert "123.456 GFLOPs" in messages[0]
    assert "train (fwd only):" in messages[0]
    assert "67.890 GFLOPs" in messages[0]
    assert "train (fwd only + no mask):" in messages[0]
    assert "89.012 GFLOPs" in messages[0]
    assert "inference (encoder only):" in messages[0]
    assert "45.678 GFLOPs" in messages[0]
    assert "Model Shapes" in messages[0]
    assert "Model Attention" in messages[0]
    assert "waveform: (1, 1, 32000) (B, C, T)" in messages[0]
    assert "predictor output: N/A" in messages[0]


def test_flops_callback_reports_predictor_shape_as_na_for_best_rq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = BestRQModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_spectrogram_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )
    trainer = SimpleNamespace(datamodule=None)
    callback = FlopsProfilerCallback(duration_seconds=0.04, batch_size=2)
    monkeypatch.setattr(
        callback,
        "_run_profile",
        _fake_run_profile_values([123, 67, 89, 45]),
    )

    hparams = callback._collect_flops_hparams(trainer=trainer, pl_module=module)

    assert hparams["model/shapes/predictor_output"] == "N/A"
    assert hparams["model/attention/api"] == (
        "torch.nn.functional.scaled_dot_product_attention"
    )
    assert hparams["model/attention/runtime_backend"] == "cpu_sdpa"
    assert "device=cpu" in hparams["model/attention/backend_state"]


def test_flops_callback_collects_shape_and_attention_summary_for_best_rq2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_spectrogram_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )
    trainer = SimpleNamespace(datamodule=None)
    callback = FlopsProfilerCallback(duration_seconds=0.04, batch_size=2)
    monkeypatch.setattr(
        callback,
        "_run_profile",
        _fake_run_profile_values([123, 67, 89, 45]),
    )

    hparams = callback._collect_flops_hparams(trainer=trainer, pl_module=module)

    waveform = callback._build_synthetic_waveform(module, sample_rate=16000)
    with torch.no_grad():
        patches, grid_size = module._process_audio(waveform)
        encoder_out = module.encoder(patches, grid_size=grid_size)
        predictor_input = module.predictor_input_proj(encoder_out)
        predictor_out = module.predictor(
            predictor_input,
            pos_ids=None,
            grid_size=grid_size,
        )

    assert hparams["model/shapes/waveform"] == f"{tuple(waveform.shape)} (B, C, T)"
    assert hparams["model/shapes/encoder_input"] == f"{tuple(patches.shape)} (B, N, D)"
    assert hparams["model/shapes/encoder_output"] == (
        f"{tuple(encoder_out.shape)} (B, N, D)"
    )
    assert hparams["model/shapes/predictor_output"] == (
        f"{tuple(predictor_out.shape)} (B, N, D)"
    )
    assert hparams["model/attention/api"] == (
        "torch.nn.functional.scaled_dot_product_attention"
    )
    assert hparams["model/attention/runtime_backend"] == "cpu_sdpa"
    assert "device=cpu" in hparams["model/attention/backend_state"]


def test_flops_callback_collects_shape_and_attention_summary_for_best_rq3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )
    trainer = SimpleNamespace(datamodule=None)
    callback = FlopsProfilerCallback(duration_seconds=1.0, batch_size=2)
    monkeypatch.setattr(
        callback,
        "_run_profile",
        _fake_run_profile_values([123, 67, 89, 45]),
    )

    hparams = callback._collect_flops_hparams(trainer=trainer, pl_module=module)

    waveform = callback._build_synthetic_waveform(module, sample_rate=16000)
    with torch.no_grad():
        _, encoder_tokens, grid_size = module._process_waveform(waveform)
        encoder_out = module.encoder(encoder_tokens, grid_size=grid_size)
        predictor_input = module.predictor_input_proj(encoder_out)
        predictor_out = module.predictor(
            predictor_input,
            pos_ids=None,
            grid_size=grid_size,
        )

    assert waveform.shape == (4, 1, 640)
    assert hparams["model/shapes/waveform"] == f"{tuple(waveform.shape)} (B, C, T)"
    assert hparams["model/shapes/encoder_input"] == (
        f"{tuple(encoder_tokens.shape)} (B, N, D)"
    )
    assert hparams["model/shapes/encoder_output"] == (
        f"{tuple(encoder_out.shape)} (B, N, D)"
    )
    assert hparams["model/shapes/predictor_output"] == (
        f"{tuple(predictor_out.shape)} (B, N, D)"
    )
    assert hparams["model/attention/api"] == (
        "torch.nn.functional.scaled_dot_product_attention"
    )
    assert hparams["model/attention/runtime_backend"] == "cpu_sdpa"
    assert "device=cpu" in hparams["model/attention/backend_state"]


def test_flops_callback_can_be_disabled_via_hydra_config(cfg_train) -> None:  # type: ignore[no-untyped-def]
    cfg_train.callbacks.flops_profiler = None

    callbacks = instantiate_callbacks(cfg_train.callbacks)

    assert not any(isinstance(cb, FlopsProfilerCallback) for cb in callbacks)
