import pytest
import torch
import torchaudio

from src.models.components.spectrogram import Spectrogram


@pytest.mark.parametrize(
    ("representation", "add_delta", "add_delta_delta", "expected_channels"),
    [
        ("log_mel", False, False, 1),
        ("log_mel", True, False, 2),
        ("log_mel", False, True, 2),
        ("log_mel", True, True, 3),
        ("complex_mel", False, False, 2),
        ("complex_mel", True, False, 4),
        ("complex_mel", False, True, 4),
        ("complex_mel", True, True, 6),
    ],
)
def test_spectrogram_channel_augmentations(
    representation: str,
    add_delta: bool,
    add_delta_delta: bool,
    expected_channels: int,
) -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        representation=representation,
        add_delta=add_delta,
        add_delta_delta=add_delta_delta,
    )

    output = spectrogram(torch.randn(2, 1, 640))

    assert spectrogram.output_channels == expected_channels
    assert output.shape[:3] == (2, expected_channels, 32)
    assert torch.isfinite(output).all()


def test_delta_delta_can_be_added_without_exposing_delta_channels() -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        add_delta=False,
        add_delta_delta=True,
    )
    waveform = torch.randn(2, 1, 640)

    base_and_delta_delta = spectrogram(waveform)

    assert base_and_delta_delta.shape[1] == 2
    assert not torch.equal(base_and_delta_delta[:, 0], base_and_delta_delta[:, 1])


def test_complex_mel_rejects_multichannel_waveforms() -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        representation="complex_mel",
    )

    with pytest.raises(ValueError, match="expects mono waveform"):
        spectrogram(torch.randn(2, 2, 640))


def test_complex_mel_uses_log_radius_and_preserves_phase() -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        representation="complex_mel",
        complex_log_dynamic_range_db=80.0,
    )
    waveform = torch.randn(2, 1, 640)

    output = spectrogram(waveform)
    output_complex = torch.complex(output[:, 0], output[:, 1])
    stft = spectrogram.mel_spec(waveform[:, 0])
    raw_complex_mel = torch.matmul(
        stft.transpose(-1, -2),
        spectrogram.mel_fb.to(dtype=stft.dtype),
    ).transpose(-1, -2)

    assert output_complex.abs().amax(dim=(-2, -1)).tolist() == pytest.approx([1.0, 1.0])
    retained = output_complex.abs() > 0
    torch.testing.assert_close(
        output_complex[retained] / output_complex[retained].abs(),
        raw_complex_mel[retained] / raw_complex_mel[retained].abs(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_complex_mel_silence_stays_zero() -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        representation="complex_mel",
    )

    output = spectrogram(torch.zeros(2, 1, 640))

    assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize("win_length", [3, 5, 9])
def test_deltas_match_torchaudio_compute_deltas(win_length: int) -> None:
    from src.models.components.spectrogram import _deltas

    spec = torch.randn(2, 3, 8, 17, dtype=torch.float64)
    torch.testing.assert_close(
        _deltas(spec, win_length),
        torchaudio.functional.compute_deltas(
            spec, win_length=win_length, mode="replicate"
        ),
    )


def test_deltas_stay_float32_under_autocast() -> None:
    spectrogram = Spectrogram(
        sample_rate=16_000,
        n_fft=256,
        win_length=256,
        hop_length=64,
        n_mels=32,
        f_max=8_000,
        representation="complex_mel",
        add_delta=True,
        add_delta_delta=True,
    )
    waveform = torch.randn(2, 1, 640)
    reference = spectrogram(waveform)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        autocast = spectrogram(waveform)
    assert autocast.dtype == torch.float32
    torch.testing.assert_close(autocast, reference)
