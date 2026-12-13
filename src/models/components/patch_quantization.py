from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F


def infer_patch_input_dim(
    patch_size: tuple[int, int] | list[int],
    in_chans: int,
) -> int:
    """Return flattened spectrogram patch dimensionality."""
    patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
    return patch_h * patch_w * int(in_chans)


def adjust_spectrogram_to_patch_size(
    spec: torch.Tensor,
    patch_size: tuple[int, int] | list[int],
    mode: Literal["pad", "truncate"],
) -> torch.Tensor:
    """Adjust only the time axis to preserve the existing BEST-RQ-2 behavior."""
    if spec.ndim != 4:
        raise ValueError(f"Expected spectrogram [B, C, F, T], got {tuple(spec.shape)}")

    patch_time_dim = int(patch_size[1])
    time_dim = spec.shape[-1]
    remainder = time_dim % patch_time_dim

    if remainder == 0:
        return spec

    if mode == "pad":
        pad_amount = patch_time_dim - remainder
        return F.pad(spec, (0, pad_amount))
    if mode == "truncate":
        if time_dim < patch_time_dim:
            return F.pad(spec, (0, patch_time_dim - time_dim))
        return spec[..., : time_dim - remainder]

    raise ValueError(f"Unknown spectrogram_adjustment_mode: {mode}")


def resize_spectrogram_to_shape(
    spec: torch.Tensor,
    shape: tuple[int, int] | list[int] | None,
    mode: Literal["pad", "truncate"] = "truncate",
) -> torch.Tensor:
    """Pad or truncate frequency/time axes to a requested analysis shape."""
    if shape is None:
        return spec
    if spec.ndim != 4:
        raise ValueError(f"Expected spectrogram [B, C, F, T], got {tuple(spec.shape)}")

    target_f, target_t = int(shape[0]), int(shape[1])
    freq_dim, time_dim = int(spec.shape[-2]), int(spec.shape[-1])

    if mode == "truncate":
        spec = spec[..., : min(freq_dim, target_f), : min(time_dim, target_t)]
        pad_f = max(0, target_f - spec.shape[-2])
        pad_t = max(0, target_t - spec.shape[-1])
        if pad_f or pad_t:
            spec = F.pad(spec, (0, pad_t, 0, pad_f))
        return spec

    if mode == "pad":
        pad_f = max(0, target_f - freq_dim)
        pad_t = max(0, target_t - time_dim)
        if pad_f or pad_t:
            spec = F.pad(spec, (0, pad_t, 0, pad_f))
        return spec[..., :target_f, :target_t]

    raise ValueError(f"Unknown spectrogram resize mode: {mode}")


def extract_spectrogram_patches(
    spec: torch.Tensor,
    patch_size: tuple[int, int] | list[int],
) -> torch.Tensor:
    """Extract non-overlapping flattened spectrogram patches."""
    if spec.ndim != 4:
        raise ValueError(f"Expected spectrogram [B, C, F, T], got {tuple(spec.shape)}")

    patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
    batch, channels, height, width = spec.shape
    grid_h, grid_w = height // patch_h, width // patch_w
    # Same layout as F.unfold(stride=kernel).transpose(1, 2) — patches row-major,
    # features ordered (C, kh, kw) — without im2col's per-element gather.
    spec = spec[..., : grid_h * patch_h, : grid_w * patch_w]
    patches = spec.reshape(batch, channels, grid_h, patch_h, grid_w, patch_w)
    return patches.permute(0, 2, 4, 1, 3, 5).reshape(
        batch, grid_h * grid_w, channels * patch_h * patch_w
    )


def patch_energy(patches: torch.Tensor) -> torch.Tensor:
    """Compute RMS energy for flattened log-mel patches."""
    return patches.float().square().mean(dim=-1).sqrt()
