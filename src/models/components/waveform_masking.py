from __future__ import annotations

from typing import Optional
from typing import Tuple

import numpy as np
import torch
from einops import rearrange
from einops import repeat
from torch import nn


def compute_mask_indices(
    shape: Tuple[int, int],
    padding_mask: Optional[torch.Tensor],
    mask_prob: float,
    mask_length: int,
    mask_type: str = "static",
    mask_other: float = 0.0,
    min_masks: int = 0,
    no_overlap: bool = False,
    min_space: int = 0,
    require_same_masks: bool = True,
    mask_dropout: float = 0.0,
    add_masks: bool = False,
    seed: Optional[int] = None,
    epoch: Optional[int] = None,
    indices: Optional[torch.Tensor] = None,
    idc_select_ver: int = 1,
    num_mask_ver: int = 2,
) -> torch.Tensor:
    """
    Computes random mask spans for shape=(batch_size, time).
    """
    bsz, all_sz = shape
    mask = np.full((bsz, all_sz), False)

    if num_mask_ver == 1:
        all_num_mask = int(mask_prob * all_sz / float(mask_length) + np.random.rand())
        all_num_mask = max(min_masks, all_num_mask)

    mask_idcs: list[np.ndarray] = []
    for i in range(bsz):
        if seed is not None and epoch is not None and indices is not None:
            seed_i = int(hash((seed, epoch, indices[i].item())) % 1e6)
        else:
            seed_i = None
        rng = np.random.default_rng(seed_i)

        if padding_mask is not None:
            sz = all_sz - int(padding_mask[i].long().sum().item())
            if sz < 0:
                raise ValueError(
                    f"Invalid padding_mask produced negative valid size: {sz}"
                )
        else:
            sz = all_sz

        if num_mask_ver == 1:
            if padding_mask is not None:
                num_mask = int(mask_prob * sz / float(mask_length) + np.random.rand())
                num_mask = max(min_masks, num_mask)
            else:
                num_mask = all_num_mask
        elif num_mask_ver == 2:
            num_mask = int(mask_prob * sz / float(mask_length) + rng.random())
            num_mask = max(min_masks, num_mask)
        else:
            raise ValueError(f"Unknown num_mask_ver={num_mask_ver}")

        if mask_type == "static":
            lengths = np.full(num_mask, mask_length)
        elif mask_type == "uniform":
            lengths = rng.integers(mask_other, mask_length * 2 + 1, size=num_mask)
        elif mask_type == "normal":
            values = rng.normal(mask_length, mask_other, size=num_mask)
            lengths = np.asarray([max(1, int(round(v))) for v in values])
        elif mask_type == "poisson":
            values = rng.poisson(mask_length, size=num_mask)
            lengths = np.asarray([int(round(v)) for v in values])
        else:
            raise ValueError(f"Unknown mask_type={mask_type}")

        if lengths.sum() == 0:
            if mask_type == "static":
                raise ValueError("Static masking produced empty lengths")
            lengths = np.asarray([min(mask_length, max(1, sz - 1))])

        if no_overlap:
            mask_idc: list[int] = []

            def arrange(
                start: int, end: int, length: int, keep_length: int
            ) -> list[tuple[int, int]]:
                span_start = int(rng.integers(start, end - length))
                mask_idc.extend(span_start + j for j in range(length))
                new_parts: list[tuple[int, int]] = []
                if span_start - start - min_space >= keep_length:
                    new_parts.append((start, span_start - min_space + 1))
                if end - span_start - length - min_space > keep_length:
                    new_parts.append((span_start + length + min_space, end))
                return new_parts

            parts: list[tuple[int, int]] = [(0, sz)]
            min_length = int(np.min(lengths))
            for length in sorted(lengths, reverse=True):
                lens = np.fromiter(
                    (
                        end - start if end - start >= int(length) + min_space else 0
                        for start, end in parts
                    ),
                    dtype=np.int64,
                )
                if lens.sum() == 0:
                    break
                probs = lens / np.sum(lens)
                choice = int(rng.choice(len(parts), p=probs))
                s, e = parts.pop(choice)
                parts.extend(arrange(s, e, int(length), min_length))
            sampled = np.asarray(mask_idc)
        else:
            if idc_select_ver == 1:
                min_len = int(np.min(lengths))
                if sz - min_len <= num_mask:
                    min_len = sz - num_mask - 1
                start_positions = rng.choice(sz - min_len, num_mask, replace=False)
            elif idc_select_ver == 2:
                start_positions = rng.choice(sz, num_mask, replace=False)
            else:
                raise ValueError(f"Unknown idc_select_ver={idc_select_ver}")

            sampled = np.asarray(
                [
                    int(start_positions[j]) + int(offset)
                    for j in range(len(start_positions))
                    for offset in range(int(lengths[j]))
                ]
            )

        sampled = np.unique(sampled[sampled < sz])
        if len(sampled) > sz:
            raise ValueError("Entire sequence is masked")
        mask_idcs.append(sampled)

    target_len: Optional[int] = None
    if require_same_masks:
        if add_masks:
            target_len = max(len(m) for m in mask_idcs)
        else:
            target_len = min(len(m) for m in mask_idcs)

    for i, sampled in enumerate(mask_idcs):
        rng = np.random.default_rng(None if seed is None else int(seed) + i)
        selected = sampled
        if target_len is not None and len(selected) > target_len:
            selected = rng.choice(selected, target_len, replace=False)

        mask[i, selected] = True

        if target_len is not None and len(selected) < target_len:
            unmasked = np.flatnonzero(~mask[i])
            if len(unmasked) > 0:
                to_mask = rng.choice(
                    unmasked,
                    size=min(target_len - len(selected), len(unmasked)),
                    replace=False,
                )
                mask[i, to_mask] = True

        if mask_dropout > 0:
            masked = np.flatnonzero(mask[i])
            if len(masked) > 0:
                n_drop = int(np.rint(len(masked) * mask_dropout))
                if n_drop > 0:
                    to_drop = rng.choice(
                        masked, size=min(n_drop, len(masked)), replace=False
                    )
                    mask[i, to_drop] = False

    return torch.from_numpy(mask).to(dtype=torch.bool)


class TimeInverseSpanMasker(nn.Module):
    """
    WavJEPA-style temporal masking for context and multi-target groups.
    """

    def __init__(
        self,
        target_masks_per_context: int = 4,
        context_mask_prob: float = 0.65,
        context_mask_length: int = 10,
        target_prob: float = 0.25,
        target_length: int = 10,
        ratio_cutoff: float = 0.1,
        channel_based_masking: bool = False,
        max_sampling_attempts: int = 32,
    ) -> None:
        super().__init__()
        self.target_masks_per_context = target_masks_per_context
        self.context_mask_prob = context_mask_prob
        self.context_mask_length = context_mask_length
        self.target_prob = target_prob
        self.target_length = target_length
        self.ratio_cutoff = ratio_cutoff
        self.channel_based_masking = channel_based_masking
        self.max_sampling_attempts = max_sampling_attempts

    @staticmethod
    def _equalize_true_counts(mask: torch.Tensor) -> torch.Tensor:
        """
        For a bool mask tensor, drop excess True values so every row has same count.
        """
        if mask.numel() == 0:
            return mask
        flat = mask.reshape(-1, mask.shape[-1])
        counts = flat.sum(dim=1)
        positive_counts = counts[counts > 0]
        if positive_counts.numel() == 0:
            min_count = 1
        else:
            min_count = int(positive_counts.min().item())

        for i in range(flat.shape[0]):
            current = int(flat[i].sum().item())
            if current > min_count:
                true_idx = torch.nonzero(flat[i], as_tuple=False).flatten()
                perm = true_idx[torch.randperm(true_idx.numel())]
                drop = perm[min_count:]
                flat[i, drop] = False
            elif current < min_count:
                false_idx = torch.nonzero(~flat[i], as_tuple=False).flatten()
                if false_idx.numel() == 0:
                    continue
                add_count = min(min_count - current, int(false_idx.numel()))
                perm = false_idx[torch.randperm(false_idx.numel())]
                add = perm[:add_count]
                flat[i, add] = True
        return flat.reshape_as(mask)

    def _sample_single(
        self,
        n_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        best_context_visible = torch.zeros(n_tokens, dtype=torch.bool)
        best_targets = torch.zeros(
            self.target_masks_per_context,
            n_tokens,
            dtype=torch.bool,
        )
        best_ratio = -1.0

        for _ in range(self.max_sampling_attempts):
            context_visible = ~compute_mask_indices(
                shape=(1, n_tokens),
                padding_mask=None,
                mask_prob=self.context_mask_prob,
                mask_length=self.context_mask_length,
            )[0]

            targets = torch.zeros(
                self.target_masks_per_context,
                n_tokens,
                dtype=torch.bool,
            )
            for target_group in range(self.target_masks_per_context):
                targets[target_group] = compute_mask_indices(
                    shape=(1, n_tokens),
                    padding_mask=None,
                    mask_prob=self.target_prob,
                    mask_length=self.target_length,
                )[0]

            any_target = torch.any(targets, dim=0)
            context_visible = context_visible & ~any_target
            ratio = float(context_visible.float().mean().item())

            if ratio > best_ratio:
                best_ratio = ratio
                best_context_visible = context_visible
                best_targets = targets
            if ratio >= self.ratio_cutoff:
                break

        return best_context_visible, best_targets, best_ratio

    def forward(
        self,
        batch_size: int,
        n_tokens: int,
        in_channels: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context_visible = torch.zeros(batch_size, n_tokens, dtype=torch.bool)
        target_masks = torch.zeros(
            batch_size,
            self.target_masks_per_context,
            n_tokens,
            dtype=torch.bool,
        )

        for batch_idx in range(batch_size):
            best_context_visible, best_targets, _ = self._sample_single(
                n_tokens=n_tokens
            )
            context_visible[batch_idx] = best_context_visible
            target_masks[batch_idx] = best_targets

        # Equalize target counts across all (B,G) rows for vectorized gather/scatter.
        target_masks = self._equalize_true_counts(target_masks)

        # Ensure context does not include target positions.
        any_target = torch.any(target_masks, dim=1)
        context_visible = context_visible & ~any_target

        # Equalize visible context counts across batch by dropping extra visible positions.
        context_visible = self._equalize_true_counts(context_visible)
        context_mask = ~context_visible

        combined_visible_masks = torch.logical_xor(
            context_mask.unsqueeze(1),
            target_masks,
        )

        if self.channel_based_masking and in_channels > 1:
            context_mask = rearrange(
                repeat(context_mask, "b s -> b c s", c=in_channels),
                "b c s -> b (s c)",
            )
            target_masks = rearrange(
                repeat(target_masks, "b g s -> b c g s", c=in_channels),
                "b c g s -> b g (s c)",
            )
            combined_visible_masks = rearrange(
                repeat(combined_visible_masks, "b g s -> b c g s", c=in_channels),
                "b c g s -> b g (s c)",
            )

        return context_mask, target_masks, combined_visible_masks.to(torch.bool)
