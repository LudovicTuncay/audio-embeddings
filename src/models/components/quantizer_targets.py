"""Distance-based probability targets for the fixed BEST-RQ quantizers."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.patch_quantization import patch_energy
from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    FittedRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    KMeansInitRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    RandomRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    StratifiedProjectionQuantizer,
)


@dataclass(frozen=True)
class SoftQuantizerTargets:
    """Keep hard assignments for usage metrics and one probability tensor per head."""

    indices: torch.Tensor
    probabilities: tuple[torch.Tensor, ...]

    def stage(self, index: int) -> "SoftQuantizerTargets":
        return SoftQuantizerTargets(
            self.indices[..., index], (self.probabilities[index],)
        )


QuantizerTargets = torch.Tensor | SoftQuantizerTargets


def hard_target_indices(targets: QuantizerTargets) -> torch.Tensor:
    return targets.indices if isinstance(targets, SoftQuantizerTargets) else targets


def stage_targets(targets: QuantizerTargets, index: int) -> QuantizerTargets:
    if isinstance(targets, SoftQuantizerTargets):
        return targets.stage(index)
    return targets[..., index]


def _assignment_scores(
    quantizer: nn.Module, patches: torch.Tensor
) -> list[torch.Tensor]:
    """Scores equal -squared_distance/2 up to a per-patch additive constant.

    RVQ residuals follow hard assignments, preserving the existing stage semantics.
    Stratified targets retain the existing hard energy routing.
    """
    projected = F.normalize(patches.float() @ quantizer.P.float(), dim=-1)
    if isinstance(quantizer, (RandomProjectionQuantizer, FittedProjectionQuantizer)):
        return [F.linear(projected, quantizer.CB.float())]
    if isinstance(quantizer, StratifiedProjectionQuantizer):
        bins = torch.bucketize(patch_energy(patches), quantizer.energy_thresholds)
        scores = projected.new_full(
            (*projected.shape[:-1], quantizer.cb_vocab), -torch.inf
        )
        offset = 0
        for bin_index, bank in enumerate(quantizer.centroid_banks):
            count = bank.CB.shape[0]
            scores[..., offset : offset + count] = F.linear(
                projected, bank.CB.float()
            ).masked_fill((bins != bin_index).unsqueeze(-1), -torch.inf)
            offset += count
        return [scores]
    if isinstance(
        quantizer, (RandomRVQProjectionQuantizer, FittedRVQProjectionQuantizer)
    ):
        codebooks = list(quantizer.CB.float().unbind(0))
    elif isinstance(quantizer, KMeansInitRVQProjectionQuantizer):
        codebooks = [bank.CB.float() for bank in quantizer.codebook_banks]
    else:
        raise TypeError(f"Soft targets are unsupported for {type(quantizer).__name__}")
    scores_per_stage = []
    residual = projected
    for codebook in codebooks:
        # Fitted RVQ centroids need not have unit norm.
        scores = F.linear(residual, codebook) - 0.5 * codebook.square().sum(-1)
        scores_per_stage.append(scores)
        residual = residual - F.embedding(scores.argmax(-1), codebook)
    return scores_per_stage


@torch.no_grad()
def make_soft_targets(
    quantizer: nn.Module,
    patches: torch.Tensor,
    *,
    temperature: float,
    soft_weight: float,
) -> SoftQuantizerTargets:
    """Compute detached FP32 targets, including under mixed precision training."""
    with torch.autocast(device_type=patches.device.type, enabled=False):
        scores = _assignment_scores(quantizer, patches)
        indices = [values.argmax(-1) for values in scores]
        probabilities = []
        for values, index in zip(scores, indices, strict=True):
            # Subtract max before division to stay stable at very low temperatures.
            values = values - values.amax(-1, keepdim=True)
            probs = (values / temperature).softmax(-1)
            probs.mul_(soft_weight)
            probs.scatter_add_(
                -1,
                index.unsqueeze(-1),
                torch.full_like(
                    index.unsqueeze(-1), 1.0 - soft_weight, dtype=probs.dtype
                ),
            )
            probabilities.append(probs)
        is_rvq = hasattr(quantizer, "num_stages")
        hard = torch.stack(indices, -1) if is_rvq else indices[0]
        return SoftQuantizerTargets(hard, tuple(probabilities))
