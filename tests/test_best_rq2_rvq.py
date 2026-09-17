import functools
from pathlib import Path
from typing import Any

import torch

from src.models.best_rq2_module import BestRQ2Module


def _tiny_net_config() -> dict[str, Any]:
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


def test_best_rq2_fitted_quantizer_sets_vocab_from_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "fitted.pt"
    torch.save(
        {
            "type": "fitted",
            "projection": torch.randn(16, 4),
            "centroids": torch.randn(11, 4),
            "input_dim": 16,
            "codebook_dim": 4,
            "vocab_size": 11,
        },
        artifact_path,
    )
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=4,
        vocab_size=64,
        quantizer={"type": "fitted", "artifact_path": str(artifact_path)},
    )
    module.log = lambda *args, **kwargs: None

    assert module.vocab_size == 11
    assert module.rq_proj.out_features == 11
    loss = module.training_step({"waveform": torch.randn(2, 1, 640)}, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_best_rq2_random_rvq_targets_logits_and_backward() -> None:
    torch.manual_seed(0)
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=4,
        vocab_size=64,
        rvq={
            "enabled": True,
            "num_stages": 4,
            "stage_vocab_size": 8,
            "mode": "random",
            "loss_reduction": "mean",
        },
    )
    module.log = lambda *args, **kwargs: None
    waveform = torch.randn(2, 1, 640)
    patches, grid_size = module._process_audio(waveform)
    mask = module.mask_generator(1, device=module.device, grid_size=grid_size)
    mask = mask.expand(patches.shape[0], -1)

    targets = module._make_targets(waveform, mask)
    predictions = module.compute_predictor(
        module.compute_encoder(patches, mask, grid_size),
        mask,
        grid_size,
    )
    logits_per_stage = [head(predictions) for head in module.rvq_heads]
    loss, _ = module._rvq_classification_loss(logits_per_stage, targets)
    loss.backward()

    assert targets.shape == (2, int(mask[0].sum().item()), 4)
    assert len(logits_per_stage) == 4
    assert logits_per_stage[0].shape == (2, int(mask[0].sum().item()), 8)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert module.rvq_heads[0].weight.grad is not None


def test_best_rq2_kmeans_init_rvq_supports_mixed_stage_vocab_sizes(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    artifact_path = tmp_path / "kmeans.pt"
    torch.save(
        {
            "type": "fitted",
            "projection": torch.randn(16, 4),
            "centroids": torch.randn(11, 4),
            "input_dim": 16,
            "codebook_dim": 4,
            "vocab_size": 11,
        },
        artifact_path,
    )
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=4,
        vocab_size=64,
        rvq={
            "enabled": True,
            "mode": "kmeans_init",
            "artifact_path": str(artifact_path),
            "num_stages": 3,
            "stage_vocab_size": 5,
            "loss_reduction": "mean",
        },
    )
    module.log = lambda *args, **kwargs: None
    waveform = torch.randn(2, 1, 640)
    patches, grid_size = module._process_audio(waveform)
    mask = module.mask_generator(1, device=module.device, grid_size=grid_size)
    mask = mask.expand(patches.shape[0], -1)

    targets = module._make_targets(waveform, mask)
    predictions = module.compute_predictor(
        module.compute_encoder(patches, mask, grid_size),
        mask,
        grid_size,
    )
    logits_per_stage = [head(predictions) for head in module.rvq_heads]
    loss, _ = module._rvq_classification_loss(logits_per_stage, targets)
    loss.backward()

    assert module.rvq_stage_vocab_sizes == [11, 5, 5]
    assert [head.out_features for head in module.rvq_heads] == [11, 5, 5]
    assert targets.shape == (2, int(mask[0].sum().item()), 3)
    assert int(targets[..., 0].max()) < 11
    assert int(targets[..., 1:].max()) < 5
    assert torch.isfinite(loss)
    assert module.rvq_heads[0].weight.grad is not None
