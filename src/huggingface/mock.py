"""Tiny real model instances for offline export validation."""

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf


def mock_training_config(variant: str) -> DictConfig:
    presets = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "configs/huggingface/mock.yaml"
    )
    if variant not in presets.variants:
        raise ValueError(
            f"Unknown mock variant {variant!r}; choose from {list(presets.variants)}"
        )
    config = OmegaConf.merge(
        presets.base,
        presets.modern
        if variant
        in {
            "best-rq-2.1",
            "best-rq-2.2",
            "best-rq-2.3",
        }
        else {},
        presets.variants[variant],
    )
    target = config.model._target_
    if not target.endswith("AudioJEPAModule"):
        config.model.codebook_dim = 4
        config.model.vocab_size = 16
    if target.endswith("BestRQ3Module"):
        del config.model.spectrogram_adjustment_mode
        config.model.net.masking = {
            "target_masks_per_context": 1,
            "target_prob": 0.5,
            "target_length": 2,
            "distance": 1,
        }
    return config


def create_mock_model(
    variant: str, *, seed: int = 17
) -> tuple[DictConfig, torch.nn.Module]:
    config = mock_training_config(variant)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = hydra.utils.instantiate(config.model).cpu().eval()
    return config, model
