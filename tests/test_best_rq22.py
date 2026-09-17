import functools
from typing import Any

import pytest
import torch

from src.models.best_rq22_module import BestRQ22Module
from src.models.components.patch_embed import HierarchicalMLPPatchEmbed
from src.models.components.patch_embed import PatchEmbed
from src.models.components.transformer import FullAttentionResidual
from src.models.components.vit import ViT
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay


def _make_tiny_best_rq22_net() -> dict[str, Any]:
    transformer = {
        "embed_dim": 32,
        "depth": 1,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "qkv_bias": True,
        "num_patches": 4,
        "img_size": (32, 8),
        "patch_size": (8, 8),
        "pos_embed_type": "rope",
        "residual_type": "full_attnres",
    }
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
            "img_size": (32, 8),
            "patch_size": (8, 8),
            "in_chans": 1,
            "embed_dim": 32,
            "stem_type": "hmlp",
        },
        "masking": {
            "input_size": (32, 8),
            "patch_size": (8, 8),
            "mask_ratio": (0.5, 0.5),
        },
        "encoder": dict(transformer),
        "predictor": dict(transformer),
    }


def test_hmlp_matches_the_paper_schedule_for_16x16_patches() -> None:
    stem = HierarchicalMLPPatchEmbed(
        img_size=(32, 32),
        patch_size=(16, 16),
        in_chans=3,
        embed_dim=32,
    )

    convs = [module for module in stem.proj if isinstance(module, torch.nn.Conv2d)]
    norms = [
        module for module in stem.proj if isinstance(module, torch.nn.SyncBatchNorm)
    ]

    assert stem.kernel_schedule == ((4, 4), (2, 2), (2, 2))
    assert [conv.kernel_size for conv in convs] == [(4, 4), (2, 2), (2, 2)]
    assert [conv.stride for conv in convs] == [(4, 4), (2, 2), (2, 2)]
    assert [conv.out_channels for conv in convs] == [8, 8, 32]
    assert len(norms) == 3


def test_hmlp_doubles_each_unfinished_axis_for_128x4_patches() -> None:
    stem = HierarchicalMLPPatchEmbed(
        img_size=(128, 512),
        patch_size=(128, 4),
        in_chans=1,
        embed_dim=32,
    )

    assert stem.kernel_schedule == (
        (4, 4),
        (2, 1),
        (2, 1),
        (2, 1),
        (2, 1),
        (2, 1),
    )

    tokens = stem(torch.randn(2, 1, 128, 512))

    assert tokens.shape == (2, 128, 32)
    assert torch.isfinite(tokens).all()


def test_hmlp_accepts_an_explicit_stage_schedule() -> None:
    patch_embed = PatchEmbed(
        img_size=(128, 512),
        patch_size=(128, 4),
        in_chans=1,
        embed_dim=32,
        stem_type="hmlp",
        hmlp_kernel_schedule=((8, 4), (4, 1), (4, 1)),
    )

    assert isinstance(patch_embed.patch_embed, HierarchicalMLPPatchEmbed)
    assert patch_embed.patch_embed.kernel_schedule == ((8, 4), (4, 1), (4, 1))

    tokens = patch_embed(torch.randn(2, 1, 128, 512))

    assert tokens.shape == (2, 128, 32)
    assert torch.isfinite(tokens).all()


def test_hmlp_rejects_a_stage_schedule_that_does_not_form_the_patch() -> None:
    with pytest.raises(ValueError, match="must multiply to patch_size"):
        HierarchicalMLPPatchEmbed(
            img_size=(128, 512),
            patch_size=(128, 4),
            in_chans=1,
            embed_dim=32,
            kernel_schedule=((4, 4), (2, 1)),
        )


def test_full_attention_residual_starts_as_uniform_depth_average() -> None:
    residual = FullAttentionResidual(dim=4)
    values = [
        torch.ones(2, 3, 4),
        torch.full((2, 3, 4), 3.0),
        torch.full((2, 3, 4), 8.0),
    ]

    mixed = residual(values)

    assert torch.count_nonzero(residual.query) == 0
    torch.testing.assert_close(mixed, torch.full((2, 3, 4), 4.0))


def test_full_attention_residual_validates_history_shapes() -> None:
    residual = FullAttentionResidual(dim=4)

    try:
        residual([torch.randn(2, 3, 4), torch.randn(2, 5, 4)])
    except ValueError as error:
        assert "identical shapes" in str(error)
    else:
        raise AssertionError("Expected mismatched history shapes to be rejected")


def test_vit_supports_full_attention_residuals() -> None:
    torch.manual_seed(0)
    model = ViT(
        embed_dim=32,
        depth=2,
        num_heads=4,
        num_patches=16,
        img_size=(16, 16),
        patch_size=(4, 4),
        pos_embed_type="rope",
        residual_type="full_attnres",
    )

    out = model(torch.randn(2, 16, 32), grid_size=(4, 4))

    assert model.residual_type == "full_attnres"
    assert isinstance(model.blocks[0].attention_residual, FullAttentionResidual)
    assert isinstance(model.blocks[0].mlp_residual, FullAttentionResidual)
    assert isinstance(model.output_residual, FullAttentionResidual)
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all()


def test_best_rq22_combined_training_step_supports_backward() -> None:
    torch.manual_seed(0)
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    model.log = lambda *args, **kwargs: None

    loss = model.training_step(
        {"waveform": torch.randn(2, 1, 640)},
        batch_idx=0,
    )
    loss.backward()

    assert model.patch_embed.stem_type == "hmlp"
    assert not hasattr(model, "predict_all_tokens")
    assert model.encoder.residual_type == "full_attnres"
    assert model.predictor.residual_type == "full_attnres"
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert model.encoder.blocks[0].mlp_residual is not None
    assert model.encoder.blocks[0].mlp_residual.query.grad is not None


def test_best_rq22_wires_warmup_stable_decay_scheduler() -> None:
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        warmup_pct=0.05,
        final_lr_ratio=0.001,
        lr_scheduler={
            "type": "warmup_stable_decay",
            "decay_start_pct": 0.9,
        },
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    model.trainer = type(
        "TrainerStub",
        (),
        {"max_steps": 200_000, "estimated_stepping_batches": 200_000},
    )()

    optim_config = model.configure_optimizers()
    scheduler = optim_config["lr_scheduler"]["scheduler"]
    lr_lambda = scheduler.lr_lambdas[0]

    assert isinstance(lr_lambda, LinearWarmupStableCosineDecay)
    assert lr_lambda.warmup_steps == 10_000
    assert lr_lambda.decay_start_step == 180_000
    assert lr_lambda.total_steps == 200_000
    assert lr_lambda.final_lr_ratio == 0.001
