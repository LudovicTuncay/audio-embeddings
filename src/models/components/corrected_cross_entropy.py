"""Hard-target cross-entropy without softmax collapse (arXiv:2610.31642v3).

Equation (6): exclude the target from logsumexp and apply softplus to the
non-target logit differences. Autodiff then obtains the target gradient as
the negative sum of non-target gradients, without subtracting one from a
rounded probability. This is a numerical correction, not a new objective.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CorrectedCrossEntropyLoss(nn.Module):
    """Unweighted hard-label CE for [N, C] logits and [N] integer targets.

    Accumulate BF16/FP16 inputs in FP32; retain FP64 for numerical verification.
    Soft-label distillation needs the paper's separate cancellation correction and
    is intentionally unsupported here. No ignored labels or label smoothing.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'")
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[-1] < 2:
            raise ValueError("Corrected CE requires [N, C] logits with C >= 2")
        if targets.shape != logits.shape[:1] or targets.dtype != torch.long:
            raise ValueError("Corrected CE requires [N] int64 hard targets")
        values = logits if logits.dtype == torch.float64 else logits.float()
        indices = targets.unsqueeze(-1)
        target_logits = values.gather(-1, indices)
        differences = (values - target_logits).scatter(-1, indices, -torch.inf)
        losses = F.softplus(torch.logsumexp(differences, dim=-1))
        if self.reduction == "none":
            return losses
        return losses.mean() if self.reduction == "mean" else losses.sum()
