from hydra import compose
from hydra import initialize
import pytest


MEL_BAND_EXPERIMENTS = {
    64: 64,
    96: 96,
    128: 128,
    160: 160,
    192: 192,
    224: 224,
    256: 256,
}

WARMUP_EXPERIMENTS = {
    1000: 0.01,
    2500: 0.025,
    5000: 0.05,
    10000: 0.1,
}

# Experiment names and model configs both use (mel, time).
PATCH_SIZE_EXPERIMENTS = {
    "2x128": ([2, 128], 128),
    "4x64": ([4, 64], 128),
    "8x32": ([8, 32], 128),
    "16x16": ([16, 16], 128),
    "32x8": ([32, 8], 128),
    "64x4": ([64, 4], 128),
    "128x2": ([128, 2], 128),
    "16x8": ([16, 8], 256),
    "8x8": ([8, 8], 512),
    "128x4": ([128, 4], 64),
    "32x16": ([32, 16], 64),
}


def _compose_experiment(experiment: str):
    with initialize(version_base="1.3", config_path="../configs"):
        return compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )


def _assert_icme_invariants(cfg, *, warmup_pct: float = 0.05) -> None:
    assert cfg.model._target_ == "src.models.audio_jepa_module.AudioJEPAModule"
    assert cfg.trainer.max_steps == 100000
    assert cfg.data.target_sample_rate == 16000
    assert cfg.model.warmup_pct == warmup_pct
    assert cfg.model.net.encoder.pos_embed_type == "sincos"
    assert cfg.model.net.predictor.pos_embed_type == "sincos"


@pytest.mark.parametrize(("n_mels", "num_patches"), MEL_BAND_EXPERIMENTS.items())
def test_icme_mel_band_experiments(n_mels: int, num_patches: int) -> None:
    cfg = _compose_experiment(f"audio_jepa/ICME/mel_bands/{n_mels}")

    _assert_icme_invariants(cfg)
    assert cfg.model.net.spectrogram.n_mels == n_mels
    assert cfg.model.net.patch_embed.img_size == [n_mels, 256]
    assert cfg.model.net.patch_embed.patch_size == [16, 16]
    assert cfg.model.net.masking.input_size == [n_mels, 256]
    assert cfg.model.net.masking.patch_size == [16, 16]
    assert cfg.model.net.encoder.num_patches == num_patches
    assert cfg.model.net.predictor.num_patches == num_patches


@pytest.mark.parametrize(("warmup_steps", "warmup_pct"), WARMUP_EXPERIMENTS.items())
def test_icme_warmup_experiments(
    warmup_steps: int,
    warmup_pct: float,
) -> None:
    cfg = _compose_experiment(f"audio_jepa/ICME/warmup/{warmup_steps}")

    _assert_icme_invariants(cfg, warmup_pct=warmup_pct)
    assert int(cfg.trainer.max_steps * cfg.model.warmup_pct) == warmup_steps
    assert cfg.model.net.spectrogram.n_mels == 128
    assert cfg.model.net.patch_embed.patch_size == [16, 16]


@pytest.mark.parametrize(
    ("name", "expected"),
    PATCH_SIZE_EXPERIMENTS.items(),
)
def test_icme_patch_size_experiments(
    name: str,
    expected: tuple[list[int], int],
) -> None:
    patch_size, num_patches = expected
    cfg = _compose_experiment(f"audio_jepa/ICME/patch_size/{name}")

    _assert_icme_invariants(cfg)
    assert cfg.model.net.spectrogram.n_mels == 128
    assert cfg.model.net.patch_embed.img_size == [128, 256]
    assert cfg.model.net.patch_embed.patch_size == patch_size
    assert cfg.model.net.masking.input_size == [128, 256]
    assert cfg.model.net.masking.patch_size == patch_size
    assert cfg.model.net.encoder.num_patches == num_patches
    assert cfg.model.net.predictor.num_patches == num_patches
