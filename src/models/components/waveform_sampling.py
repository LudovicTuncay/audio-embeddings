from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


class WaveformSectionSampler:
    """
    Sample waveform sections and expand batch size with section multiplicity.
    """

    def __init__(
        self,
        sample_rate: int,
        enabled: bool = True,
        num_sections: int = 8,
        section_seconds: float = 2.0,
        train_only: bool = True,
        eval_mode: str = "center_single",
        loudness_target_dbfs: float = -14.0,
        instance_norm: bool = True,
        waveform_key: str = "waveform",
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.enabled = enabled
        self.num_sections = int(num_sections)
        self.section_seconds = float(section_seconds)
        self.train_only = train_only
        self.eval_mode = eval_mode
        self.loudness_target_dbfs = float(loudness_target_dbfs)
        self.instance_norm = instance_norm
        self.waveform_key = waveform_key

        section_samples = int(round(self.sample_rate * self.section_seconds))
        if section_samples <= 0:
            raise ValueError(
                "section_seconds and sample_rate produce non-positive length "
                f"(section_seconds={self.section_seconds}, sample_rate={self.sample_rate})"
            )
        self.section_samples = section_samples

    @staticmethod
    def _ensure_3d_waveform(waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            return waveform.unsqueeze(1)
        if waveform.ndim == 3:
            return waveform
        raise ValueError(
            f"Expected waveform shape [B, T] or [B, C, T], got {tuple(waveform.shape)}"
        )

    @staticmethod
    def _repeat_tensor_first_dim(x: torch.Tensor, factor: int) -> torch.Tensor:
        return x.repeat_interleave(factor, dim=0)

    @staticmethod
    def _repeat_list(values: list[Any], factor: int) -> list[Any]:
        out: list[Any] = []
        for item in values:
            out.extend([item] * factor)
        return out

    def _normalize_loudness(self, waveform: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(waveform**2, dim=(-2, -1), keepdim=True))
        safe_rms = torch.clamp(rms, min=1e-8)
        current_dbfs = 20.0 * torch.log10(safe_rms)
        gain_db = self.loudness_target_dbfs - current_dbfs
        gain_linear = torch.pow(
            torch.tensor(10.0, device=waveform.device), gain_db / 20.0
        )
        return waveform * gain_linear

    @staticmethod
    def _instance_normalize(waveform: torch.Tensor) -> torch.Tensor:
        mean = waveform.mean(dim=(-2, -1), keepdim=True)
        std = waveform.std(dim=(-2, -1), keepdim=True)
        return (waveform - mean) / (std + 1e-5)

    def _sample_random_sections(self, waveform: torch.Tensor, k: int) -> torch.Tensor:
        bsz, channels, length = waveform.shape
        target_len = self.section_samples
        if length < target_len:
            waveform = F.pad(waveform, (0, target_len - length))
            length = target_len

        if length == target_len:
            starts = torch.zeros((bsz, k), dtype=torch.long, device=waveform.device)
        else:
            max_start = length - target_len
            starts = torch.randint(
                low=0,
                high=max_start + 1,
                size=(bsz, k),
                device=waveform.device,
            )

        offsets = torch.arange(target_len, device=waveform.device)
        idx = starts.unsqueeze(-1) + offsets.view(1, 1, -1)  # [B, K, S]
        idx = idx.unsqueeze(2).expand(-1, -1, channels, -1)  # [B, K, C, S]

        expanded = waveform.unsqueeze(1).expand(-1, k, -1, -1)  # [B, K, C, L]
        sections = torch.gather(expanded, dim=3, index=idx)  # [B, K, C, S]
        return sections.reshape(bsz * k, channels, target_len)  # [B*K, C, S]

    def _sample_center_section(self, waveform: torch.Tensor) -> torch.Tensor:
        _, _, length = waveform.shape
        target_len = self.section_samples
        if length < target_len:
            waveform = F.pad(waveform, (0, target_len - length))
            length = target_len

        start = max(0, (length - target_len) // 2)
        end = start + target_len
        return waveform[:, :, start:end]

    def sample(self, waveform: torch.Tensor, training: bool) -> torch.Tensor:
        waveform = self._ensure_3d_waveform(waveform)

        if not self.enabled:
            return waveform
        elif training:
            sections = self._sample_random_sections(waveform, k=self.num_sections)
        else:
            if self.eval_mode == "center_single":
                sections = self._sample_center_section(waveform)
            else:
                raise ValueError(
                    f"Unknown eval_mode='{self.eval_mode}', expected 'center_single'"
                )

        sections = self._normalize_loudness(sections)
        if self.instance_norm:
            sections = self._instance_normalize(sections)
        return sections

    def expand_batch(self, batch: Mapping[str, Any], training: bool) -> dict[str, Any]:
        if self.waveform_key not in batch:
            return dict(batch)

        waveform = batch[self.waveform_key]
        if not torch.is_tensor(waveform):
            raise TypeError(
                f"Expected tensor at batch['{self.waveform_key}'], got {type(waveform)}"
            )

        waveform = self._ensure_3d_waveform(waveform)
        in_batch = waveform.shape[0]

        should_expand = self.enabled and training
        if self.train_only and not training:
            should_expand = False

        sampled = self.sample(waveform, training=should_expand)
        out_batch = dict(batch)
        out_batch[self.waveform_key] = sampled

        factor = 1 if in_batch == 0 else sampled.shape[0] // in_batch
        if factor <= 1:
            return out_batch

        for key, value in batch.items():
            if key == self.waveform_key:
                continue

            if torch.is_tensor(value) and value.shape[0] == in_batch:
                out_batch[key] = self._repeat_tensor_first_dim(value, factor)
                continue
            if isinstance(value, list) and len(value) == in_batch:
                out_batch[key] = self._repeat_list(value, factor)
                continue

            out_batch[key] = value

        return out_batch
