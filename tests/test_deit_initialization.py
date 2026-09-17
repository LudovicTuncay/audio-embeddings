import functools
from pathlib import Path
from types import SimpleNamespace

import hydra
import lightning as L
import pytest
import torch
from hydra import compose
from hydra import initialize
from safetensors.torch import save_file
from timm.models.deit import VisionTransformerDistilled
from torch.utils.data import DataLoader

from src.callbacks.deit_initialization import DeiTEncoderInitialization
from src.models.best_rq22_module import BestRQ22Module
from src.models.components.vit import ViT
from tests.test_best_rq22 import _make_tiny_best_rq22_net


def _source() -> VisionTransformerDistilled:
    # Same block implementation and state schema as DeiT-B, at test dimensions.
    return VisionTransformerDistilled(
        img_size=(16, 24),
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=4.0,
        num_classes=3,
        norm_layer=functools.partial(torch.nn.LayerNorm, eps=1e-6),
    )


def _model() -> BestRQ22Module:
    net = _make_tiny_best_rq22_net()
    net["encoder"].update(
        norm_type="layernorm",
        norm_eps=1e-6,
        mlp_type="gelu_mlp",
        mlp_ratio=4.0,
        qk_norm=False,
        pos_embed_type="learnable",
        residual_type="standard",
    )
    return BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=16,
    )


def _callback(path: Path) -> DeiTEncoderInitialization:
    return DeiTEncoderInitialization(
        str(path), source_grid_size=(2, 3), source_num_heads=4
    )


def _trainer(ckpt_path: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        ckpt_path=ckpt_path,
        strategy=SimpleNamespace(restore_checkpoint_after_setup=False),
    )


def test_transfer_matches_timm_blocks_without_image_prefix_tokens(
    tmp_path: Path,
) -> None:
    source = _source().eval()
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    encoder = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=6,
        img_size=(16, 24),
        patch_size=(8, 8),
        pos_embed_type="learnable",
        norm_eps=1e-6,
    ).eval()
    _callback(path).on_fit_start(_trainer(), SimpleNamespace(encoder=encoder))

    inputs = torch.randn(2, 6, 32)
    expected = source.norm(source.blocks(inputs + source.pos_embed[:, 2:]))
    torch.testing.assert_close(encoder(inputs), expected, rtol=1e-4, atol=1e-5)


def test_audio_grid_adaptation_leaves_stem_and_predictor_untouched(
    tmp_path: Path,
) -> None:
    source = _source()
    with torch.no_grad():
        source.pos_embed[:, :2].fill_(1000)
        source.pos_embed[:, 2:].fill_(2)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    model = _model()
    untouched = {
        name: value.clone()
        for name, value in model.state_dict().items()
        if not name.startswith("encoder.")
    }
    callback = _callback(path)
    callback.on_fit_start(_trainer(), model)

    assert model.encoder.pos_embed.shape == (1, 4, 32)
    torch.testing.assert_close(model.encoder.pos_embed, torch.full((1, 4, 32), 2.0))
    for name, value in untouched.items():
        torch.testing.assert_close(model.state_dict()[name], value)
    for name, value in source.state_dict().items():
        if name.startswith(("blocks.", "norm.")):
            torch.testing.assert_close(model.encoder.state_dict()[name], value)

    # A repeated fit with this callback must not reinitialize trained weights.
    with torch.no_grad():
        model.encoder.norm.weight.add_(1)
    trained_weight = model.encoder.norm.weight.clone()
    callback.on_fit_start(_trainer(), model)
    torch.testing.assert_close(model.encoder.norm.weight, trained_weight)


def test_resume_does_not_require_the_image_checkpoint(tmp_path: Path) -> None:
    model = _model()
    before = model.encoder.norm.weight.clone()
    _callback(tmp_path / "missing.safetensors").on_fit_start(
        _trainer("resume.ckpt"), model
    )
    torch.testing.assert_close(model.encoder.norm.weight, before)


def test_missing_checkpoint_fails_on_fresh_fit(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No download is attempted"):
        _callback(tmp_path / "missing.safetensors").on_fit_start(_trainer(), _model())


@pytest.mark.parametrize("problem", ["missing", "shape", "extra", "positions"])
def test_incompatible_checkpoint_fails_before_mutating_encoder(
    tmp_path: Path, problem: str
) -> None:
    state = _source().state_dict()
    if problem == "missing":
        del state["blocks.0.attn.qkv.weight"]
    elif problem == "shape":
        state["blocks.0.mlp.fc1.weight"] = torch.zeros(1, 1)
    elif problem == "extra":
        state["blocks.1.norm1.weight"] = torch.ones(32)
    else:
        state["pos_embed"] = torch.zeros(1, 7, 32)
    path = tmp_path / "invalid.safetensors"
    save_file(state, str(path))
    model = _model()
    before = {name: value.clone() for name, value in model.encoder.state_dict().items()}
    with pytest.raises(ValueError, match="DeiT"):
        _callback(path).on_fit_start(_trainer(), model)
    for name, value in before.items():
        torch.testing.assert_close(model.encoder.state_dict()[name], value)


def test_modern_encoder_is_rejected_without_loading_weights(tmp_path: Path) -> None:
    model = _model()
    model.encoder = ViT(embed_dim=32, depth=1, num_heads=4)
    with pytest.raises(ValueError, match="learnable positions"):
        _callback(tmp_path / "unused.safetensors").on_fit_start(_trainer(), model)


def test_new_experiment_is_isolated_from_existing_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    with initialize(version_base="1.3", config_path="../configs"):
        base_before = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/precision/bf16"],
        )
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/initialization/deit_200k"],
        )
        base_after = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/precision/bf16"],
        )
    assert base_before.model == base_after.model
    assert "deit_initialization" not in base_after.callbacks
    assert base_after.model.net.encoder.mlp_type == "swiglu"
    assert base_after.model.net.encoder.pos_embed_type == "rope"
    assert "norm_eps" not in base_after.model.net.encoder
    assert cfg.model.net.predictor == base_after.model.net.predictor
    assert cfg.model.net.patch_embed == base_after.model.net.patch_embed
    assert cfg.model.quantizer == base_after.model.quantizer
    assert cfg.trainer.max_steps == 200000
    assert cfg.trainer.precision == "bf16-mixed"
    assert cfg.experiment_batch_size == 256
    assert cfg.model.net.encoder.mlp_ratio == 4.0
    assert cfg.model.net.encoder.norm_eps == 1e-6
    callback = hydra.utils.instantiate(cfg.callbacks.deit_initialization)
    assert isinstance(callback, DeiTEncoderInitialization)


def test_default_normalization_epsilon_is_unchanged() -> None:
    encoder = ViT(embed_dim=32, depth=1, num_heads=4)
    assert encoder.norm.eps == torch.nn.LayerNorm(32).eps
    assert encoder.blocks[0].norm1.eps == torch.nn.LayerNorm(32).eps
    assert encoder.blocks[0].norm2.eps == torch.nn.LayerNorm(32).eps


def test_deit_initialized_training_and_resume_smoke(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_file(_source().state_dict(), str(path))
    loader = DataLoader(
        [{"waveform": torch.randn(1, 512)} for _ in range(4)], batch_size=2
    )
    model = _model()
    trainer = L.Trainer(
        accelerator="cpu",
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[_callback(path)],
    )
    trainer.fit(model, train_dataloaders=loader)
    checkpoint = tmp_path / "resume.ckpt"
    trainer.save_checkpoint(checkpoint)
    path.unlink()

    restored = _model()
    resumed = L.Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[_callback(path)],
    )
    resumed.fit(restored, train_dataloaders=loader, ckpt_path=checkpoint)
    assert resumed.global_step == 2
    assert torch.isfinite(restored.encoder.blocks[0].attn.qkv.weight).all()
