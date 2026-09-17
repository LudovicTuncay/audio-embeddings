import functools
import warnings
from typing import Any
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.models.audio_jepa_module import AudioJEPAModule
from src.models.best_rq_module import BestRQModule
from src.models.best_rq2_module import BestRQ2Module
from src.models.best_rq3_module import BestRQ3Module
from src.models.components.codebook_usage import log_validation_codebook_usage
from src.models.components.codebook_usage import reset_validation_codebook_usage
from src.models.components.codebook_usage import update_validation_codebook_usage
from src.models.components.patch_embed import PatchEmbed
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.transformer import build_norm_layer
from src.models.components.vit import ViT
from src.models.rqa_jepa_module import RQAJEPAModule


def _make_tiny_net_config() -> dict[str, Any]:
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


def _make_full_height_rope_net_config() -> dict[str, Any]:
    net = _make_tiny_net_config()
    net["patch_embed"]["patch_size"] = (16, 4)
    net["masking"]["patch_size"] = (16, 4)

    for component_name in ("encoder", "predictor"):
        component = net[component_name]
        component["num_patches"] = 4
        component.pop("img_size")
        component.pop("patch_size")

    return net


def _make_tiny_waveform_net_config() -> dict[str, Any]:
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
            "num_sections": 8,
            "section_seconds": 2.0,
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


@pytest.mark.parametrize(
    "module_type",
    [AudioJEPAModule, RQAJEPAModule, BestRQModule, BestRQ2Module],
)
def test_patch_models_propagate_geometry_for_automatic_1d_rope(
    module_type: type[torch.nn.Module],
) -> None:
    kwargs: dict[str, Any] = {
        "optimizer": functools.partial(torch.optim.AdamW, lr=1e-3),
        "net": _make_full_height_rope_net_config(),
        "spectrogram_adjustment_mode": "truncate",
    }
    if module_type is RQAJEPAModule:
        kwargs.update(rq_input_type="teacher", codebook_dim=8, vocab_size=64)
    elif module_type in (BestRQModule, BestRQ2Module):
        kwargs.update(codebook_dim=8, vocab_size=64)

    module = module_type(**kwargs)
    transformers = [
        child
        for child in (
            getattr(module, "student", None),
            getattr(module, "teacher", None),
            getattr(module, "encoder", None),
            getattr(module, "predictor", None),
        )
        if child is not None
    ]

    assert transformers
    assert all(transformer.grid_size == (1, 4) for transformer in transformers)
    assert all(transformer.rope_mode == "1d" for transformer in transformers)


def test_vit_supports_rmsnorm_forward() -> None:
    torch.manual_seed(0)
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=16,
        img_size=(16, 16),
        patch_size=(4, 4),
        norm_type="rmsnorm",
        pos_embed_type="rope",
    )

    out = model(torch.randn(2, 16, 32), grid_size=(4, 4))

    assert isinstance(model.norm, torch.nn.RMSNorm)
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all()


def test_rmsnorm_uses_bf16_weight_view_without_dtype_mismatch_warning() -> None:
    norm = build_norm_layer(dim=32, norm_type="rmsnorm")
    inputs = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)

    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always")
        outputs = norm(inputs)

    mismatch_warnings = [
        warning
        for warning in warning_records
        if "Mismatch dtype between input and weight" in str(warning.message)
    ]
    assert not mismatch_warnings
    assert norm.weight.dtype == torch.float32
    assert outputs.dtype == torch.bfloat16

    outputs.float().square().mean().backward()
    assert norm.weight.grad is not None
    assert norm.weight.grad.dtype == torch.float32


def test_vit_supports_swiglu_forward() -> None:
    torch.manual_seed(0)
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.6666667,
        mlp_type="swiglu",
        num_patches=16,
        img_size=(16, 16),
        patch_size=(4, 4),
        pos_embed_type="rope",
    )

    out = model(torch.randn(2, 16, 32), grid_size=(4, 4))

    assert model.mlp_type == "swiglu"
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all()


def test_vit_and_patch_embed_support_bias_free_forward() -> None:
    torch.manual_seed(0)
    patch_embed = PatchEmbed(
        img_size=(16, 16),
        patch_size=(4, 4),
        in_chans=1,
        embed_dim=32,
        bias=False,
    )
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=16,
        img_size=(16, 16),
        patch_size=(4, 4),
        qkv_bias=False,
        proj_bias=False,
        mlp_bias=False,
        pos_embed_type="rope",
    )

    tokens = patch_embed(torch.randn(2, 1, 16, 16))
    out = model(tokens, grid_size=(4, 4))
    block = model.blocks[0]

    assert patch_embed.patch_embed.proj.bias is None
    assert block.attn.qkv.bias is None
    assert block.attn.proj.bias is None
    assert block.mlp.fc1.bias is None
    assert block.mlp.fc2.bias is None
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all()


def test_vit_supports_qk_norm_forward() -> None:
    torch.manual_seed(0)
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=16,
        img_size=(16, 16),
        patch_size=(4, 4),
        qk_norm=True,
        qk_norm_type="layernorm",
        pos_embed_type="rope",
    )

    out = model(torch.randn(2, 16, 32), grid_size=(4, 4))
    block = model.blocks[0]

    assert isinstance(block.attn.q_norm, torch.nn.LayerNorm)
    assert isinstance(block.attn.k_norm, torch.nn.LayerNorm)
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all()


def test_audio_jepa_training_step_returns_finite_scalar_loss() -> None:
    torch.manual_seed(0)
    module = AudioJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
    )
    module.log = lambda *args, **kwargs: None

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_audio_jepa_training_step_supports_perlin_masking() -> None:
    torch.manual_seed(0)
    net = _make_tiny_net_config()
    net["masking"]["noise_type"] = "perlin"
    module = AudioJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        spectrogram_adjustment_mode="truncate",
    )
    module.log = lambda *args, **kwargs: None

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_model_compile_runs_only_once_for_fit_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    module = AudioJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        ema_anneal_end_step=10,
        compile=True,
    )
    compiled_modules: list[torch.nn.Module] = []

    def fake_compile(child: torch.nn.Module, *, dynamic: bool) -> None:
        assert dynamic is True
        compiled_modules.append(child)
        child._compiled_call_impl = child._call_impl

    monkeypatch.setattr(torch.nn.Module, "compile", fake_compile)

    module.setup(stage="validate")
    assert compiled_modules == []

    module.setup(stage="fit")
    assert len(compiled_modules) == 7

    module.setup(stage="fit")
    assert len(compiled_modules) == 7


def test_best_rq2_rope_training_step_returns_finite_scalar_loss() -> None:
    torch.manual_seed(0)
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None

    assert module.encoder.pos_embed_type == "rope"
    assert module.encoder.rope is not None
    assert module.predictor.pos_embed_type == "rope"
    assert module.predictor.rope is not None

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_best_rq2_z_loss_adds_expected_term() -> None:
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
        z_loss_weight=1e-4,
    )
    logits = torch.randn(2, 3, 64)
    targets = torch.randint(0, 64, (2, 3))

    loss, ce_loss, z_loss = module._classification_loss(logits, targets)

    torch.testing.assert_close(loss, ce_loss + 1e-4 * z_loss)


def test_best_rq2_train_and_val_reuse_single_spectrogram_call() -> None:
    class CountingSpectrogram(torch.nn.Module):
        def __init__(self, wrapped: torch.nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped
            self.calls = 0

        def forward(self, waveform: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return self.wrapped(waveform)

    torch.manual_seed(0)
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    module.spectrogram = CountingSpectrogram(module.spectrogram)

    batch = {"waveform": torch.randn(2, 1, 640)}
    train_loss = module.training_step(batch, batch_idx=0)
    assert torch.isfinite(train_loss)
    assert module.spectrogram.calls == 1

    val_loss = module.validation_step(batch, batch_idx=0)
    assert torch.isfinite(val_loss)
    assert module.spectrogram.calls == 2


def test_best_rq2_codebook_usage_logs_epoch_aggregate() -> None:
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    logged: dict[str, torch.Tensor] = {}

    def capture_log(
        name: str, value: torch.Tensor, *args: object, **kwargs: object
    ) -> None:
        del args, kwargs
        logged[name] = value.detach()

    module.log = capture_log
    reset_validation_codebook_usage(module)
    update_validation_codebook_usage(module, torch.tensor([[0, 1, 1, 4]]))
    update_validation_codebook_usage(module, torch.tensor([[4, 4]]))
    log_validation_codebook_usage(module)

    expected_counts = torch.zeros(64)
    expected_counts[0] = 1
    expected_counts[1] = 2
    expected_counts[4] = 3
    expected_probs = expected_counts / expected_counts.sum()
    expected_nonzero_probs = expected_probs[expected_probs > 0]
    expected_entropy = -(expected_nonzero_probs * expected_nonzero_probs.log()).sum()
    expected_perplexity = expected_entropy.exp()
    expected_normalized_entropy = expected_entropy / torch.tensor(64.0).log()
    expected_gini = (
        (2 * torch.arange(1, 65, dtype=torch.float32) - torch.tensor(65.0))
        * expected_probs.sort().values
    ).sum() / 64

    assert logged["val/codebook_utilization"].item() == pytest.approx(3 / 64)
    assert logged["val/codebook_dead_code_fraction"].item() == pytest.approx(61 / 64)
    assert logged["val/codebook_perplexity"].item() == pytest.approx(
        expected_perplexity.item()
    )
    assert logged["val/codebook_normalized_entropy_utilization"].item() == (
        pytest.approx((expected_perplexity / 64).item())
    )
    assert logged["val/codebook_normalized_entropy"].item() == pytest.approx(
        expected_normalized_entropy.item()
    )
    assert logged["val/codebook_kl_to_uniform"].item() == pytest.approx(
        (torch.tensor(64.0).log() - expected_entropy).item()
    )
    assert logged["val/codebook_top1_usage"].item() == pytest.approx(3 / 6)
    assert logged["val/codebook_top10_usage"].item() == pytest.approx(1.0)
    assert logged["val/codebook_gini_coefficient"].item() == pytest.approx(
        expected_gini.item()
    )
    assert logged["val/codebook_used_words"].item() == 3
    assert logged["val/codebook_total_assignments"].item() == 6


def test_best_rq2_validation_updates_codebook_usage_counts() -> None:
    torch.manual_seed(0)
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    reset_validation_codebook_usage(module)

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.validation_step(batch, batch_idx=0)

    assert torch.isfinite(loss)
    assert module._val_codebook_counts.sum().item() > 0


def test_best_rq_validation_updates_codebook_usage_counts() -> None:
    torch.manual_seed(0)
    module = BestRQModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    reset_validation_codebook_usage(module)

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.validation_step(batch, batch_idx=0)

    assert torch.isfinite(loss)
    assert module._val_codebook_counts.sum().item() > 0


def test_best_rq3_validation_updates_codebook_usage_counts() -> None:
    torch.manual_seed(0)
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    reset_validation_codebook_usage(module)

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.validation_step(batch, batch_idx=0)

    assert torch.isfinite(loss)
    assert module._val_codebook_counts.sum().item() > 0


def test_best_rq_training_step_returns_finite_scalar_loss() -> None:
    torch.manual_seed(0)
    module = BestRQModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_best_rq3_training_step_returns_finite_scalar_loss() -> None:
    torch.manual_seed(0)
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_best_rq3_z_loss_adds_expected_term() -> None:
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(),
        codebook_dim=8,
        vocab_size=64,
        z_loss_weight=1e-4,
    )
    logits = torch.randn(2, 2, 3, 64)
    targets = torch.randint(0, 64, (2, 2, 3))

    loss, ce_loss, z_loss = module._classification_loss(logits, targets)

    torch.testing.assert_close(loss, ce_loss + 1e-4 * z_loss)


def test_random_projection_quantizer_handles_bf16_module_cast() -> None:
    torch.manual_seed(0)
    quantizer = RandomProjectionQuantizer(input_dim=16, cb_dim=8, cb_vocab=32).to(
        dtype=torch.bfloat16
    )

    assert quantizer.P.dtype == torch.bfloat16
    assert quantizer.CB.dtype == torch.bfloat16

    float_inputs = torch.randn(2, 4, 16, dtype=torch.float32)
    bf16_inputs = float_inputs.to(dtype=torch.bfloat16)

    float_outputs = quantizer(float_inputs)
    bf16_outputs = quantizer(bf16_inputs)

    assert float_outputs.shape == (2, 4)
    assert bf16_outputs.shape == (2, 4)
    assert float_outputs.dtype == torch.int64
    assert bf16_outputs.dtype == torch.int64


def test_best_rq3_context_plus_dilated_targets_covers_sequence() -> None:
    torch.manual_seed(0)
    net = _make_tiny_waveform_net_config()
    net["masking"]["distance"] = 1
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        codebook_dim=8,
        vocab_size=64,
    )

    n_tokens = 80
    context_mask, target_masks = module._sample_masks(
        batch_size=3,
        n_tokens=n_tokens,
        in_channels=1,
    )

    context_visible = ~context_mask
    target_union = torch.any(target_masks, dim=1)

    radius = module.context_receptive_radius_tokens
    if radius > 0:
        target_dilated = (
            F.max_pool1d(
                target_union.float().unsqueeze(1),
                kernel_size=(2 * radius) + 1,
                stride=1,
                padding=radius,
            )
            .squeeze(1)
            .bool()
        )
    else:
        target_dilated = target_union

    # No leakage: context excludes target receptive fields.
    assert torch.logical_and(context_visible, target_dilated).sum().item() == 0

    # Coverage: context + dilated targets covers the full sequence.
    assert torch.all(torch.logical_or(context_visible, target_dilated))


def test_best_rq3_context_distance_controls_context_band() -> None:
    target_masks = torch.zeros(1, 1, 9, dtype=torch.bool)
    target_masks[0, 0, 4] = True

    net_distance_0 = _make_tiny_waveform_net_config()
    net_distance_0["masking"]["distance"] = 0
    module_distance_0 = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net_distance_0,
        codebook_dim=8,
        vocab_size=64,
    )

    net_distance_1 = _make_tiny_waveform_net_config()
    net_distance_1["masking"]["distance"] = 1
    module_distance_1 = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net_distance_1,
        codebook_dim=8,
        vocab_size=64,
    )

    assert module_distance_1.context_receptive_radius_tokens == 1

    context_visible_distance_0 = ~module_distance_0._derive_context_mask_from_targets(
        target_masks
    )
    context_visible_distance_1 = ~module_distance_1._derive_context_mask_from_targets(
        target_masks
    )

    expected_distance_0 = torch.tensor(
        [[True, True, True, True, False, True, True, True, True]]
    )
    expected_distance_1 = torch.tensor(
        [[True, True, True, False, False, False, True, True, True]]
    )

    assert torch.equal(context_visible_distance_0, expected_distance_0)
    assert torch.equal(context_visible_distance_1, expected_distance_1)


def test_best_rq3_masking_distance_accepts_only_zero_or_one() -> None:
    for distance in (0, 1):
        net = _make_tiny_waveform_net_config()
        net["masking"]["distance"] = distance
        module = BestRQ3Module(
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
            net=net,
            codebook_dim=8,
            vocab_size=64,
        )
        assert module.target_context_distance == distance

    invalid_net = _make_tiny_waveform_net_config()
    invalid_net["masking"]["distance"] = 2
    with pytest.raises(ValueError, match="distance must be 0 or 1"):
        BestRQ3Module(
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
            net=invalid_net,
            codebook_dim=8,
            vocab_size=64,
        )


def test_best_rq3_target_groups_partition_single_target_set() -> None:
    torch.manual_seed(0)
    net = _make_tiny_waveform_net_config()
    net["masking"]["target_masks_per_context"] = 4
    net["masking"]["target_prob"] = 0.3
    net["masking"]["target_length"] = 2

    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        codebook_dim=8,
        vocab_size=64,
    )

    _, target_masks = module._sample_masks(batch_size=1, n_tokens=200, in_channels=1)
    group_masks = target_masks[0]

    # A token should belong to at most one group.
    assert torch.all(group_masks.sum(dim=0) <= 1)

    # Union should equal the sum across groups when groups are disjoint.
    union_count = int(torch.any(group_masks, dim=0).sum().item())
    summed_count = int(group_masks.sum().item())
    assert union_count == summed_count


def test_rqa_jepa_training_step_teacher_targets_returns_finite_scalar_loss() -> None:
    torch.manual_seed(0)
    module = RQAJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        rq_input_type="teacher",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    module.current_ema_decay = 0.99

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_rqa_jepa_training_step_spectrogram_targets_returns_finite_scalar_loss() -> (
    None
):
    torch.manual_seed(0)
    module = RQAJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        rq_input_type="spectrogram",
        codebook_dim=8,
        vocab_size=64,
    )
    module.log = lambda *args, **kwargs: None
    module.current_ema_decay = 0.99

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.training_step(batch, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_audio_jepa_configure_optimizers_wires_lambda_scheduler() -> None:
    module = AudioJEPAModule(
        optimizer=functools.partial(torch.optim.SGD, lr=1.0),
        net=_make_tiny_net_config(),
        warmup_pct=0.1,
        final_lr_ratio=0.05,
    )
    module.trainer = SimpleNamespace(max_steps=20, estimated_stepping_batches=20)

    optim_conf = module.configure_optimizers()
    optimizer = optim_conf["optimizer"]
    scheduler = optim_conf["lr_scheduler"]["scheduler"]

    for _ in range(20):
        optimizer.step()
        scheduler.step()

    lr = scheduler.get_last_lr()[0]
    assert 0.05 <= lr <= 1.0


@pytest.mark.parametrize(
    ("module", "blocked_attrs"),
    [
        (
            AudioJEPAModule(
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
                net=_make_tiny_net_config(),
                spectrogram_adjustment_mode="truncate",
            ),
            ("predictor",),
        ),
        (
            RQAJEPAModule(
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
                net=_make_tiny_net_config(),
                spectrogram_adjustment_mode="truncate",
                rq_input_type="teacher",
                codebook_dim=8,
                vocab_size=64,
            ),
            ("predictor", "quantizer"),
        ),
        (
            BestRQModule(
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
                net=_make_tiny_net_config(),
                spectrogram_adjustment_mode="truncate",
                codebook_dim=8,
                vocab_size=64,
            ),
            ("quantizer",),
        ),
        (
            BestRQ2Module(
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
                net=_make_tiny_net_config(),
                spectrogram_adjustment_mode="truncate",
                codebook_dim=8,
                vocab_size=64,
            ),
            ("predictor", "quantizer"),
        ),
        (
            BestRQ3Module(
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
                net=_make_tiny_waveform_net_config(),
                codebook_dim=8,
                vocab_size=64,
            ),
            ("predictor", "quantizer", "section_sampler"),
        ),
    ],
)
def test_profile_encoder_only_skips_training_only_components(
    monkeypatch: pytest.MonkeyPatch,
    module: torch.nn.Module,
    blocked_attrs: tuple[str, ...],
) -> None:
    waveform = torch.randn(2, 1, 640)

    for attr_name in blocked_attrs:
        attr = getattr(module, attr_name)
        if attr_name == "section_sampler":
            monkeypatch.setattr(
                attr,
                "expand_batch",
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError(
                        "section sampler should not be used for encoder-only profiling"
                    )
                ),
            )
            continue

        monkeypatch.setattr(
            attr,
            "forward",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError(
                    f"{attr_name} should not be used for encoder-only profiling"
                )
            ),
        )

    output = module.profile_encoder_only(waveform)

    assert output.shape[0] == waveform.shape[0]


def test_audio_jepa_profile_train_loss_does_not_update_teacher() -> None:
    torch.manual_seed(0)
    module = AudioJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
    )

    waveform = torch.randn(2, 1, 640)
    before = [parameter.detach().clone() for parameter in module.teacher.parameters()]

    loss = module.profile_train_loss(waveform)

    assert torch.isfinite(loss)
    for previous, current in zip(before, module.teacher.parameters()):
        assert torch.equal(previous, current)


def test_rqa_jepa_profile_train_loss_does_not_update_teacher() -> None:
    torch.manual_seed(0)
    module = RQAJEPAModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        rq_input_type="teacher",
        codebook_dim=8,
        vocab_size=64,
    )

    waveform = torch.randn(2, 1, 640)
    before = [parameter.detach().clone() for parameter in module.teacher.parameters()]

    loss = module.profile_train_loss(waveform)

    assert torch.isfinite(loss)
    for previous, current in zip(before, module.teacher.parameters()):
        assert torch.equal(previous, current)


def test_best_rq3_profile_train_loss_skips_section_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_waveform_net_config(),
        codebook_dim=8,
        vocab_size=64,
    )

    monkeypatch.setattr(
        module.section_sampler,
        "expand_batch",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError(
                "section sampler should not be used for BEST-RQ-3 FLOPs profiling"
            )
        ),
    )

    loss = module.profile_train_loss(torch.randn(1, 1, 640))

    assert torch.isfinite(loss)
