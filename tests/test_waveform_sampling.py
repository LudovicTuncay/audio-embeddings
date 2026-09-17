import torch

from src.models.components.waveform_sampling import WaveformSectionSampler


def test_waveform_sampling_train_expands_batch_and_repeats_metadata() -> None:
    sampler = WaveformSectionSampler(
        sample_rate=10,
        enabled=True,
        num_sections=3,
        section_seconds=0.5,
        instance_norm=False,
    )
    batch = {
        "waveform": torch.arange(0, 40, dtype=torch.float32).view(2, 1, 20),
        "audio_name": ["a", "b"],
        "target": torch.tensor([[1.0], [2.0]]),
    }

    out = sampler.expand_batch(batch, training=True)

    assert out["waveform"].shape == (6, 1, 5)
    assert out["target"].shape == (6, 1)
    assert out["audio_name"] == ["a", "a", "a", "b", "b", "b"]


def test_waveform_sampling_eval_uses_center_single_section() -> None:
    sampler = WaveformSectionSampler(
        sample_rate=10,
        enabled=True,
        num_sections=3,
        section_seconds=0.5,
        instance_norm=False,
    )
    waveform = torch.arange(0, 40, dtype=torch.float32).view(2, 1, 20)
    out = sampler.expand_batch({"waveform": waveform}, training=False)

    assert out["waveform"].shape == (2, 1, 5)
    expected = waveform[:, :, 7:12]
    assert torch.allclose(out["waveform"], sampler._normalize_loudness(expected))


def test_waveform_sampling_short_waveform_is_padded() -> None:
    sampler = WaveformSectionSampler(
        sample_rate=10,
        enabled=True,
        num_sections=2,
        section_seconds=0.5,
        instance_norm=False,
    )
    waveform = torch.ones(1, 1, 3)
    out = sampler.expand_batch({"waveform": waveform}, training=False)

    assert out["waveform"].shape == (1, 1, 5)
    assert torch.isfinite(out["waveform"]).all()
