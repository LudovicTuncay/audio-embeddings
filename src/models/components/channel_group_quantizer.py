"""One projection quantizer per group of spectrogram channels."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from src.models.components.spectrogram import _ieee_fp32_matmul


class ChannelGroupQuantizer(nn.Module):
    """Quantize each channel group of flattened patches with its own codebook.

    Patches are flattened as (channel, frequency, time), so a channel occupies a
    contiguous block of `patch_area` features. Returns codes [..., G], one per group,
    with the same interface as the RVQ quantizers (`num_stages`,
    `stage_vocab_sizes`). Codes are computed in full FP32, like codebook fitting.
    """

    def __init__(
        self,
        names: Sequence[str],
        channel_indices: Sequence[Sequence[int]],
        quantizers: Sequence[nn.Module],
        patch_area: int,
    ) -> None:
        super().__init__()
        if not (len(names) == len(channel_indices) == len(quantizers)) or not names:
            raise ValueError("Each target group needs a name, channels and a quantizer")
        self.names = tuple(names)
        self.quantizers = nn.ModuleList(quantizers)
        for index, channels in enumerate(channel_indices):
            features = torch.cat(
                [torch.arange(c * patch_area, (c + 1) * patch_area) for c in channels]
            )
            self.register_buffer(f"features_{index}", features, persistent=False)
        self.num_stages = len(self.quantizers)
        self.stage_vocab_sizes = [int(q.cb_vocab) for q in self.quantizers]
        self.stage_vocab_size = max(self.stage_vocab_sizes)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        with _ieee_fp32_matmul(patches.device.type):
            patches = patches.float()
            codes = [
                quantizer(patches.index_select(-1, getattr(self, f"features_{i}")))
                for i, quantizer in enumerate(self.quantizers)
            ]
        return torch.stack(codes, dim=-1)
