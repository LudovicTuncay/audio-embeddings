from __future__ import annotations

from dataclasses import dataclass

import torch
import torchaudio

from src.hear.registry import HEAR_EXPECTED_SAMPLE_RATE

RESAMPLER_CONFIG = {
    "resampling_method": "sinc_interp_hann",
    "lowpass_filter_width": 6,
    "rolloff": 0.99,
}


@dataclass(frozen=True)
class PreparedAudio:
    waveform: torch.Tensor
    source_sample_rate: int
    model_sample_rate: int
    resampled: bool
    channel_policy: str


class HearAudioPreprocessor:
    """Prepare pinned HEAR audio for one encoder without changing duration."""

    def __init__(
        self,
        target_sample_rate: int,
        *,
        expected_source_sample_rate: int = HEAR_EXPECTED_SAMPLE_RATE,
        channel_policy: str = "mono_mean",
    ) -> None:
        if target_sample_rate <= 0:
            raise ValueError(
                f"target_sample_rate must be positive, got {target_sample_rate}"
            )
        if channel_policy not in {"mono_mean", "preserve"}:
            raise ValueError(
                "channel_policy must be 'mono_mean' or 'preserve', got "
                f"{channel_policy!r}"
            )
        self.target_sample_rate = int(target_sample_rate)
        self.expected_source_sample_rate = int(expected_source_sample_rate)
        self.channel_policy = channel_policy
        self._resamplers: dict[
            tuple[int, int, torch.dtype, str], torchaudio.transforms.Resample
        ] = {}

    @staticmethod
    def _ensure_channels_first(waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(
                "Expected decoded waveform [samples] or [channels, samples], got "
                f"{tuple(waveform.shape)}"
            )
        if waveform.shape[-1] == 0:
            raise ValueError("Decoded waveform is empty")
        if not waveform.is_floating_point():
            waveform = waveform.float()
        return waveform

    def _resample(
        self,
        waveform: torch.Tensor,
        *,
        source_sample_rate: int,
    ) -> torch.Tensor:
        if source_sample_rate == self.target_sample_rate:
            return waveform

        device_key = str(waveform.device)
        key = (
            source_sample_rate,
            self.target_sample_rate,
            waveform.dtype,
            device_key,
        )
        if key not in self._resamplers:
            self._resamplers[key] = torchaudio.transforms.Resample(
                source_sample_rate,
                self.target_sample_rate,
                **RESAMPLER_CONFIG,
                dtype=waveform.dtype,
            ).to(waveform.device)
        output = self._resamplers[key](waveform)

        expected_length = round(
            waveform.shape[-1] * self.target_sample_rate / source_sample_rate
        )
        difference = output.shape[-1] - expected_length
        if abs(difference) > 1:
            raise RuntimeError(
                "Resampling changed the duration unexpectedly: "
                f"expected {expected_length} samples, got {output.shape[-1]}"
            )
        if difference > 0:
            output = output[..., :expected_length]
        elif difference < 0:
            output = torch.nn.functional.pad(output, (0, -difference))
        return output

    def __call__(
        self,
        waveform: torch.Tensor,
        *,
        source_sample_rate: int,
    ) -> PreparedAudio:
        source_sample_rate = int(source_sample_rate)
        if source_sample_rate != self.expected_source_sample_rate:
            raise ValueError(
                "Managed HEAR 2021.3 audio is expected 48000 Hz, got "
                f"{source_sample_rate} Hz"
            )

        waveform = self._ensure_channels_first(waveform)
        if self.channel_policy == "mono_mean" and waveform.shape[0] != 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        waveform = self._resample(
            waveform,
            source_sample_rate=source_sample_rate,
        )
        return PreparedAudio(
            waveform=waveform.contiguous(),
            source_sample_rate=source_sample_rate,
            model_sample_rate=self.target_sample_rate,
            resampled=source_sample_rate != self.target_sample_rate,
            channel_policy=self.channel_policy,
        )

    def provenance(self) -> dict[str, object]:
        return {
            "source_sample_rate": self.expected_source_sample_rate,
            "model_sample_rate": self.target_sample_rate,
            "resampling_required": (
                self.expected_source_sample_rate != self.target_sample_rate
            ),
            "channel_policy": self.channel_policy,
            "implementation": "torchaudio.transforms.Resample",
            "torchaudio_version": torchaudio.__version__,
            "parameters": dict(RESAMPLER_CONFIG),
        }
