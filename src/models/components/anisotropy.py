import torch


def _flatten_embeddings(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError(f"Expected at least 2D embeddings, got shape {tuple(x.shape)}")
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.dtype in {torch.float16, torch.bfloat16}:
        x = x.float()
    return x


def sigreg_strong_loss(x: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """
    Forces ECF(x) ~ ECF(Gaussian).
    Matches ALL Moments (Maximum Entropy Cloud).
    Exact implementation of LeJEPA Algorithm 1.
    """
    x = _flatten_embeddings(x)
    N, C = x.size()

    # 1. Projection (The Observer)
    # Project channels down to sketch_dim
    A = torch.randn(C, sketch_dim, device=x.device, dtype=x.dtype)
    A = A / (A.norm(p=2, dim=0, keepdim=True) + 1e-6)

    # 2. Integration Points
    t = torch.linspace(-5, 5, 17, device=x.device, dtype=x.dtype)

    # 3. Theoretical Gaussian CF
    exp_f = torch.exp(-0.5 * t**2)

    # 4. Empirical CF
    # proj: [N, sketch_dim]
    proj = x @ A

    # args: [N, sketch_dim, T]
    args = proj.unsqueeze(2) * t.view(1, 1, -1)

    # ecf: [sketch_dim, T] (Mean over batch)
    ecf = torch.exp(1j * args).mean(dim=0)

    # 5. Weighted L2 Distance
    # |ecf - gauss|^2 * gauss_weight
    diff_sq = (ecf - exp_f.unsqueeze(0)).abs().square()
    err = diff_sq * exp_f.unsqueeze(0)

    # 6. Integrate
    loss = torch.trapz(err, t, dim=1) * N

    return loss.mean()


def sigreg_weak_loss(x: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """
    Forces Covariance(x) ~ Identity.
    Matches the 2nd Moment (Spherical Cloud).
    """
    x = _flatten_embeddings(x)
    N, C = x.size()
    # 1. Sketching (Optional for C=512, but good for consistency)
    if C > sketch_dim:
        S = torch.randn(sketch_dim, C, device=x.device, dtype=x.dtype) / (C**0.5)
        x = x @ S.T  # [N, sketch_dim]
    else:
        sketch_dim = C

    # 2. Centering & Covariance
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / (N - 1 + 1e-6)

    # 3. Target Identity
    target = torch.eye(sketch_dim, device=x.device, dtype=x.dtype)

    # 4. Off-diagonal suppression + Diagonal maintenance
    return torch.norm(cov - target, p="fro")


def log_validation_sigreg(
    module: object,
    embeddings: torch.Tensor,
    batch_size: int,
    sketch_dim: int = 64,
) -> None:
    module.log(
        "val/sigreg",
        sigreg_strong_loss(embeddings, sketch_dim=sketch_dim),
        on_step=False,
        on_epoch=True,
        prog_bar=False,
        batch_size=batch_size,
        sync_dist=True,
    )
    module.log(
        "val/weak_sigreg",
        sigreg_weak_loss(embeddings, sketch_dim=sketch_dim),
        on_step=False,
        on_epoch=True,
        prog_bar=False,
        batch_size=batch_size,
        sync_dist=True,
    )
