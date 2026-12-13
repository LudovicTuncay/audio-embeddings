"""SIGReg (LeJEPA): push embeddings toward an isotropic standard Gaussian.

Same statistic as the official implementation (github.com/rbalestr-lab/lejepa,
`SlicingUnivariateTest(EppsPulley(t_max=3, n_points=17), num_slices=256)` and the
`SIGReg` module of MINIMAL.md): project the embeddings on random unit directions and,
for each direction, take the Epps-Pulley distance between the empirical
characteristic function and exp(-t^2/2), integrated by the trapezoid rule on
[0, t_max] with doubled weights (the characteristic function is symmetric), times
the number of samples. The result is averaged over directions. Under DDP the
empirical characteristic function is averaged over ranks (differentiably) and the
statistic is multiplied by the world size, as in the official EppsPulley.
"""

from __future__ import annotations

import torch
from torch import distributed as dist


def _epps_pulley_weights(
    t_max: float, knots: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = torch.linspace(0, t_max, knots, dtype=torch.float32, device=device)
    dt = t_max / (knots - 1)
    weights = torch.full((knots,), 2 * dt, dtype=torch.float32, device=device)
    weights[[0, -1]] = dt
    phi = t.square().mul(0.5).neg().exp()
    return t, phi, weights * phi


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def sigreg_loss(
    x: torch.Tensor,
    *,
    num_slices: int = 256,
    t_max: float = 3.0,
    knots: int = 17,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SIGReg statistic of samples x [..., N, D], averaged over random slices.

    Computed in FP32 with autocast disabled. `generator` seeds the directions; give
    every rank the same seed (e.g. the global step) so the slices agree under DDP.
    """
    if knots % 2 != 1:
        raise ValueError("knots must be odd")
    if x.ndim < 2:
        raise ValueError(f"Expected samples [..., N, D], got {tuple(x.shape)}")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        with torch.no_grad():
            directions = torch.randn(
                x.shape[-1],
                num_slices,
                device=x.device,
                dtype=torch.float32,
                generator=generator,
            )
            directions /= directions.norm(p=2, dim=0)
        t, phi, weights = _epps_pulley_weights(t_max, knots, x.device)
        x_t = (x @ directions).unsqueeze(-1) * t  # [..., N, slices, knots]
        cos_mean = x_t.cos().mean(-3)
        sin_mean = x_t.sin().mean(-3)
        world_size = 1
        if _distributed():
            from torch.distributed.nn.functional import all_reduce

            world_size = dist.get_world_size()
            # SUM / world size == AVG, and works on every backend (gloo has no AVG).
            cos_mean = all_reduce(cos_mean, dist.ReduceOp.SUM) / world_size
            sin_mean = all_reduce(sin_mean, dist.ReduceOp.SUM) / world_size
        err = (cos_mean - phi).square() + sin_mean.square()
        statistic = (err @ weights) * x.shape[-2] * world_size
        return statistic.mean()
