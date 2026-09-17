import functools

import pytest
import torch

from src.models.best_rq23_module import BestRQ23Module
from tests.test_best_rq22 import _make_tiny_best_rq22_net


def test_best_rq23_dense_training_step_supports_backward() -> None:
    torch.manual_seed(0)
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
        predict_all_tokens=True,
        context_loss={
            "enabled": True,
            "weight": 0.5,
            "distance_weighted": True,
            "warmup_start_pct": 0.0,
            "warmup_end_pct": 0.0,
        },
    )
    model.log = lambda *args, **kwargs: None

    loss = model.training_step(
        {"waveform": torch.randn(2, 1, 640)},
        batch_idx=0,
    )
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert model._last_loss_terms["context_loss_weight"].item() == 0.5
    assert model.predictor.blocks[0].attn.qkv.weight.grad is not None


def test_best_rq23_all_token_targets_include_visible_positions() -> None:
    torch.manual_seed(0)
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
        predict_all_tokens=True,
    )

    waveform = torch.randn(2, 1, 640)
    _, patches, grid_size = model._process_audio_with_spectrogram(waveform)
    mask_indices = torch.tensor([1, 3], dtype=torch.long)
    keep_indices = torch.tensor([0, 2], dtype=torch.long)
    target_indices = model._prediction_target_indices(
        mask_indices,
        num_patches=patches.shape[1],
    )

    mask = torch.zeros(1, patches.shape[1], dtype=torch.bool)
    mask[:, mask_indices] = True
    targets = model._make_targets(waveform, mask)
    encoder_out = model.compute_encoder(patches, keep_indices, grid_size)
    predictions = model.compute_predictor(
        encoder_out,
        keep_indices,
        mask_indices,
        grid_size,
    )

    torch.testing.assert_close(
        target_indices,
        torch.arange(patches.shape[1]),
    )
    assert targets.shape[1] == patches.shape[1]
    assert predictions.shape[1] == patches.shape[1]


def test_best_rq23_masked_targets_exclude_visible_positions() -> None:
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
        predict_all_tokens=False,
    )
    waveform = torch.randn(2, 1, 640)
    _, patches, grid_size = model._process_audio_with_spectrogram(waveform)
    mask_indices = torch.tensor([1, 3], dtype=torch.long)
    keep_indices = torch.tensor([0, 2], dtype=torch.long)

    encoder_out = model.compute_encoder(patches, keep_indices, grid_size)
    predictions = model.compute_predictor(
        encoder_out,
        keep_indices,
        mask_indices,
        grid_size,
    )

    torch.testing.assert_close(
        model._prediction_target_indices(mask_indices, patches.shape[1]),
        mask_indices,
    )
    assert predictions.shape[1] == mask_indices.numel()


def test_distance_weighted_context_loss_uses_nearest_mask_distance() -> None:
    keep_indices = torch.tensor([1, 2, 3], dtype=torch.long)
    mask_indices = torch.tensor([0, 4], dtype=torch.long)

    weights = BestRQ23Module._context_distance_weights(
        keep_indices=keep_indices,
        mask_indices=mask_indices,
        grid_size=(1, 5),
        distance_weighted=True,
    )

    torch.testing.assert_close(
        weights,
        torch.tensor([1.0, 1.0 / (2.0**0.5), 1.0]),
    )


def test_weighted_context_loss_splits_masked_and_visible_tokens() -> None:
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=2,
        predict_all_tokens=True,
        context_loss={
            "enabled": True,
            "weight": 0.5,
            "distance_weighted": True,
            "warmup_start_pct": 0.0,
            "warmup_end_pct": 0.0,
        },
    )
    logits = torch.tensor(
        [
            [
                [4.0, 0.0],
                [0.0, 4.0],
                [4.0, 0.0],
                [0.0, 4.0],
            ]
        ]
    )
    targets = torch.tensor([[0, 0, 0, 0]])
    mask = torch.tensor([[True, False, True, False]])

    loss = model._classification_loss_for_tokens(
        logits,
        targets,
        mask=mask,
        grid_size=(1, 4),
    )
    per_token = model._cross_entropy_per_token(logits, targets, vocab_size=2)
    expected_masked = per_token[:, [0, 2]].mean()
    expected_context = per_token[:, [1, 3]].mean()

    torch.testing.assert_close(loss, expected_masked + 0.5 * expected_context)
    torch.testing.assert_close(
        model._last_loss_terms["masked_ce_loss"],
        expected_masked,
    )
    torch.testing.assert_close(
        model._last_loss_terms["weighted_context_ce_loss"],
        expected_context,
    )


def test_context_loss_warmup_uses_training_percentages() -> None:
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
        predict_all_tokens=True,
        context_loss={
            "enabled": True,
            "weight": 0.5,
            "warmup_start_pct": 0.1,
            "warmup_end_pct": 0.2,
        },
    )

    assert model._context_warmup_bounds(total_steps=200_000) == (20_000, 40_000)
    assert (
        model._current_context_loss_weight(global_step=20_000, total_steps=200_000)
        == 0.0
    )
    assert model._current_context_loss_weight(
        global_step=30_000,
        total_steps=200_000,
    ) == pytest.approx(0.25)
    assert (
        model._current_context_loss_weight(global_step=40_000, total_steps=200_000)
        == 0.5
    )


def test_best_rq23_rejects_frontend_patch_channel_mismatch() -> None:
    net = _make_tiny_best_rq22_net()
    net["spectrogram"]["representation"] = "complex_mel"

    with pytest.raises(ValueError, match="output channels must match"):
        BestRQ23Module(
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
            net=net,
            spectrogram_adjustment_mode="truncate",
            codebook_dim=8,
            vocab_size=64,
        )
