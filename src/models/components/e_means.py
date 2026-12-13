"""Torch e-means (arXiv:2611.09501), with optional spherical assignments.

Uses the paper's Table 2 laws and Algorithm 1 last-epoch finalization. This is
an exact, chunked PyTorch implementation, not the authors' optimized GPU kernels.
"""

import math

import torch
import torch.nn.functional as F

from src.utils.pylogger import RankedLogger


log = RankedLogger(__name__, rank_zero_only=True)


def e_means_parameters(
    num_samples: int,
    num_clusters: int,
    num_epochs: int,
    batch_size: int | None = None,
    peak_step: float | None = None,
) -> tuple[int, float]:
    """Resolve the paper's batch and peak EMA-step laws (Equations 6 and 7)."""
    if num_samples <= 0 or not 0 < num_clusters <= num_samples:
        raise ValueError("e-means requires 0 < num_clusters <= num_samples")
    if not isinstance(num_epochs, int) or num_epochs <= 0:
        raise ValueError("num_epochs must be a positive integer")
    if batch_size is None:
        predicted = 0.035 * num_clusters**0.13 * num_samples**0.88 * num_epochs**0.81
        if num_samples > 2_000_000:
            predicted /= 8
        batch_size = 2 ** max(0, round(math.log2(predicted)))
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer or None")
    batch_size = min(batch_size, num_samples)
    if peak_step is None:
        peak_step = min(
            0.824
            * num_clusters**-0.46
            * batch_size**0.90
            * num_samples**-0.45
            * num_epochs**-0.11,
            1.0,
        )
    if not 0 < peak_step <= 1:
        raise ValueError("peak_step must be in (0, 1]")
    return batch_size, float(peak_step)


def nearest_euclidean_indices(
    data: torch.Tensor,
    centroids: torch.Tensor,
    chunk_size: int,
    *,
    spherical: bool = False,
) -> torch.Tensor:
    """Chunked exact L2 assignments, or max-dot assignments in spherical mode.

    Max-dot also matches the fitted cosine quantizer for zero-norm centroids.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    assignments = torch.empty(data.shape[0], dtype=torch.long, device=data.device)
    norms = centroids.square().sum(dim=-1)
    for start in range(0, data.shape[0], chunk_size):
        batch = data[start : start + chunk_size]
        distances = -2.0 * batch @ centroids.T
        if not spherical:
            distances = (
                batch.square().sum(dim=-1, keepdim=True)
                + norms.unsqueeze(0)
                + distances
            )
        assignments[start : start + batch.shape[0]] = distances.argmin(dim=-1)
    return assignments


def _revive_clusters(
    centroids: torch.Tensor,
    counts: torch.Tensor,
    *,
    threshold: float,
    split_epsilon: float,
    generator: torch.Generator,
) -> None:
    """Split mass-weighted live donors, without replacement (Appendix H)."""
    dead = counts < threshold * counts.mean()
    targets = dead.nonzero(as_tuple=True)[0]
    donors = (~dead & (counts > 0)).nonzero(as_tuple=True)[0]
    num_splits = min(targets.numel(), donors.numel())
    if num_splits == 0:
        return
    source = donors[
        torch.multinomial(
            counts[donors], num_splits, replacement=False, generator=generator
        )
    ]
    target = targets[:num_splits]
    original = centroids[source].clone()
    perturbation = torch.full_like(original[0], split_epsilon)
    perturbation[1::2] *= -1
    centroids[target] = original * (1 + perturbation)
    centroids[source] = original * (1 - perturbation)
    counts[source] *= 0.5
    counts[target] = counts[source]


@torch.no_grad()
def e_means(
    data: torch.Tensor,
    num_clusters: int,
    *,
    num_epochs: int = 3,
    batch_size: int | None = None,
    peak_step: float | None = None,
    min_step_ratio: float = 0.1,
    revival_interval: int = 5,
    revival_threshold: float = 0.1,
    split_epsilon: float = 0.0078125,
    assignment_chunk_size: int = 1024,
    seed: int = 0,
    normalize_centroids: bool = False,
) -> torch.Tensor:
    """Fit EMA centroids using shuffled full passes, including the partial batch.

    Statistics are stored as means plus masses, algebraically equivalent to
    the paper's sums plus masses, while retaining empty centroids if alpha=1.
    ``normalize_centroids=True`` projects assignment/returned centroids to the
    unit sphere; use normalized input vectors for the cosine codebook objective.
    EMA statistics remain unnormalized. Never-assigned final slots keep their
    latest centroid. The optional slow-EMA finalization is not implemented.
    """
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"Expected nonempty data [N, D], got {tuple(data.shape)}")
    if not data.is_floating_point() or not torch.isfinite(data).all():
        raise ValueError("data must contain finite floating-point vectors")
    batch_size, peak_step = e_means_parameters(
        data.shape[0], num_clusters, num_epochs, batch_size, peak_step
    )
    if not 0 < min_step_ratio <= 1:
        raise ValueError("min_step_ratio must be in (0, 1]")
    if not isinstance(revival_interval, int) or revival_interval <= 0:
        raise ValueError("revival_interval must be a positive integer")
    if not 0 <= revival_threshold < 1:
        raise ValueError("revival_threshold must be in [0, 1)")
    if not 0 < split_epsilon < 1:
        raise ValueError("split_epsilon must be in (0, 1)")
    if not isinstance(assignment_chunk_size, int) or assignment_chunk_size <= 0:
        raise ValueError("assignment_chunk_size must be a positive integer")

    data = data.detach().float()
    generator = torch.Generator(device=data.device).manual_seed(seed)
    initial = torch.randperm(data.shape[0], device=data.device, generator=generator)
    centroids = data[initial[:num_clusters]].clone()
    counts = torch.full((num_clusters,), 1e-10, device=data.device)
    last_counts = torch.zeros_like(counts)
    last_sums = torch.zeros_like(centroids)
    total_steps = num_epochs * math.ceil(data.shape[0] / batch_size)
    step = 0
    log.info(
        f"e-means: N={len(data)}, K={num_clusters}, epochs={num_epochs}, "
        f"batch_size={batch_size}, peak_step={peak_step:.6g}, "
        f"spherical={normalize_centroids}"
    )

    for epoch in range(num_epochs):
        order = torch.randperm(len(data), device=data.device, generator=generator)
        for start in range(0, len(data), batch_size):
            batch = data[order[start : start + batch_size]]
            assignment_centroids = (
                F.normalize(centroids, dim=-1) if normalize_centroids else centroids
            )
            assignments = nearest_euclidean_indices(
                batch,
                assignment_centroids,
                assignment_chunk_size,
                spherical=normalize_centroids,
            )
            batch_counts = torch.bincount(assignments, minlength=num_clusters).float()
            batch_sums = torch.zeros_like(centroids)
            batch_sums.index_add_(0, assignments, batch)
            if epoch == num_epochs - 1:
                last_counts += batch_counts
                last_sums += batch_sums

            alpha = peak_step * (
                min_step_ratio
                + (1 - min_step_ratio)
                * 0.5
                * (1 + math.cos(math.pi * step / total_steps))
            )
            counts.mul_(1 - alpha).add_(batch_counts, alpha=alpha)
            active = batch_counts > 0
            means = batch_sums[active] / batch_counts[active, None]
            weight = alpha * batch_counts[active] / counts[active]
            centroids[active] = torch.lerp(centroids[active], means, weight[:, None])
            step += 1
            if revival_threshold > 0 and step % revival_interval == 0:
                _revive_clusters(
                    centroids,
                    counts,
                    threshold=revival_threshold,
                    split_epsilon=split_epsilon,
                    generator=generator,
                )
        log.info(f"e-means: completed epoch {epoch + 1}/{num_epochs}")

    occupied = last_counts > 0
    centroids[occupied] = last_sums[occupied] / last_counts[occupied, None]
    return F.normalize(centroids, dim=-1) if normalize_centroids else centroids
