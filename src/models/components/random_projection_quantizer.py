from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.patch_quantization import patch_energy


class RandomProjectionQuantizer(nn.Module):
    """Vector quantization using a projection and a randomly initialised codebook
    this is useful for models like BEST-RQ for instance.

    The output is the indices of the closest code in the codebook for each
    time step of the input.

    ref: https://arxiv.org/pdf/2202.01855

    Arguments
    ---------
    input_dim: int
        Input dimension (channels).
    cb_dim: int
        Size of each code in the codebook.
    cb_vocab: int
        Number of codes in the codebook

    Example
    -------
    >>> quantiser = RandomProjectionQuantizer(16, 16, 32)
    >>> inputs = torch.rand(10, 12, 16)
    >>> output = quantiser(inputs)
    >>> output.shape
    torch.Size([10, 12])
    """

    def __init__(self, input_dim, cb_dim, cb_vocab):
        super().__init__()

        self.input_dim = input_dim
        self.cb_dim = cb_dim
        self.cb_vocab = cb_vocab

        # Section 3.1 "projection matrix A use Xavier initialization"
        P_init = torch.empty((input_dim, cb_dim))
        self.register_buffer("P", nn.init.xavier_uniform_(P_init))

        # normalize random matrix for codebook
        self.register_buffer("CB", F.normalize(torch.randn(cb_vocab, cb_dim)))

    def forward(self, x):
        """Forward the latent vector to obtain a quantised output"""

        x = x.to(dtype=self.P.dtype)
        x = F.normalize(x @ self.P, dim=-1)
        # since both x and CB are normalized, we can just take the argmax of the dot product
        return F.linear(x, self.CB).argmax(dim=-1)


def _load_artifact(artifact_path: str | Path) -> dict[str, Any]:
    artifact = torch.load(Path(artifact_path), map_location="cpu", weights_only=False)
    if not isinstance(artifact, dict):
        raise ValueError(
            f"Expected quantizer artifact to be a dict, got {type(artifact).__name__}"
        )
    return artifact


def _artifact_tensor(
    artifact: dict[str, Any],
    *names: str,
    required: bool = True,
) -> torch.Tensor | None:
    for name in names:
        value = artifact.get(name)
        if value is not None:
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            return value
    if required:
        raise ValueError(f"Artifact is missing required field: {' or '.join(names)}")
    return None


def _project_normalized(x: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    x = x.to(dtype=projection.dtype)
    return F.normalize(x @ projection, dim=-1)


def _nearest_euclidean_indices(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    x_flat = x.reshape(-1, x.shape[-1])
    distances = (
        x_flat.square().sum(dim=-1, keepdim=True)
        + codebook.square().sum(dim=-1).unsqueeze(0)
        - 2.0 * x_flat @ codebook.transpose(0, 1)
    )
    indices = distances.argmin(dim=-1)
    return indices.view(x.shape[:-1])


def _gather_codebook_rows(
    codebook: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    flat = indices.reshape(-1)
    values = codebook.index_select(0, flat)
    return values.view(*indices.shape, codebook.shape[-1])


class _CentroidBank(nn.Module):
    def __init__(self, centroids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("CB", F.normalize(centroids.float(), dim=-1))


class _CodebookBank(nn.Module):
    def __init__(self, codebook: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("CB", codebook.float())


class FittedProjectionQuantizer(nn.Module):
    """Projection quantizer backed by a saved projection and fitted centroids."""

    def __init__(
        self,
        artifact_path: str | Path,
        expected_input_dim: int | None = None,
    ) -> None:
        super().__init__()
        artifact = _load_artifact(artifact_path)
        projection = _artifact_tensor(artifact, "projection", "P")
        centroids = _artifact_tensor(artifact, "centroids", "CB")
        if projection is None or centroids is None:
            raise ValueError("Artifact must include projection and centroids tensors")
        if projection.ndim != 2:
            raise ValueError(
                f"Expected projection [input_dim, cb_dim], got {projection.shape}"
            )
        if centroids.ndim != 2:
            raise ValueError(
                f"Expected centroids [vocab, cb_dim], got {centroids.shape}"
            )
        if projection.shape[1] != centroids.shape[1]:
            raise ValueError(
                "Projection/codebook dimension mismatch: "
                f"{projection.shape[1]} vs {centroids.shape[1]}"
            )
        if expected_input_dim is not None and projection.shape[0] != expected_input_dim:
            raise ValueError(
                f"Artifact input_dim={projection.shape[0]} does not match "
                f"expected_input_dim={expected_input_dim}"
            )

        self.input_dim = int(projection.shape[0])
        self.cb_dim = int(projection.shape[1])
        self.cb_vocab = int(centroids.shape[0])
        self.artifact_path = str(artifact_path)
        self.register_buffer("P", projection.float())
        self.register_buffer("CB", F.normalize(centroids.float(), dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = _project_normalized(x, self.P)
        return F.linear(projected, self.CB).argmax(dim=-1)


class StratifiedProjectionQuantizer(nn.Module):
    """Projection quantizer that routes patches to energy-stratified codebooks."""

    def __init__(
        self,
        artifact_path: str | Path,
        expected_input_dim: int | None = None,
    ) -> None:
        super().__init__()
        artifact = _load_artifact(artifact_path)
        projection = _artifact_tensor(artifact, "projection", "P")
        thresholds = _artifact_tensor(artifact, "energy_thresholds")
        code_counts = _artifact_tensor(artifact, "code_counts")
        if projection is None or thresholds is None or code_counts is None:
            raise ValueError(
                "Stratified artifact must include projection, energy_thresholds, "
                "and code_counts"
            )
        if projection.ndim != 2:
            raise ValueError(
                f"Expected projection [input_dim, cb_dim], got {projection.shape}"
            )
        if expected_input_dim is not None and projection.shape[0] != expected_input_dim:
            raise ValueError(
                f"Artifact input_dim={projection.shape[0]} does not match "
                f"expected_input_dim={expected_input_dim}"
            )

        raw_centroids = artifact.get("centroids_per_bin")
        if raw_centroids is None:
            raise ValueError("Stratified artifact is missing centroids_per_bin")
        if isinstance(raw_centroids, torch.Tensor):
            centroids_per_bin = [
                raw_centroids[idx] for idx in range(raw_centroids.shape[0])
            ]
        else:
            centroids_per_bin = [
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
                for value in raw_centroids
            ]

        code_counts = code_counts.to(dtype=torch.long)
        if len(centroids_per_bin) != int(code_counts.numel()):
            raise ValueError(
                "centroids_per_bin length must match code_counts length: "
                f"{len(centroids_per_bin)} vs {int(code_counts.numel())}"
            )
        if thresholds.numel() != max(0, int(code_counts.numel()) - 1):
            raise ValueError(
                "energy_thresholds must contain num_bins - 1 thresholds: "
                f"{thresholds.numel()} vs {int(code_counts.numel()) - 1}"
            )

        for bin_idx, (centroids, count) in enumerate(
            zip(centroids_per_bin, code_counts.tolist(), strict=True)
        ):
            if centroids.ndim != 2:
                raise ValueError(
                    f"Expected centroids_per_bin[{bin_idx}] to be 2D, got {centroids.shape}"
                )
            if centroids.shape[0] != int(count):
                raise ValueError(
                    f"Bin {bin_idx} code count mismatch: "
                    f"{centroids.shape[0]} vs {int(count)}"
                )
            if centroids.shape[1] != projection.shape[1]:
                raise ValueError(
                    f"Bin {bin_idx} centroid dim {centroids.shape[1]} does not match "
                    f"projection dim {projection.shape[1]}"
                )

        offsets = torch.cumsum(
            torch.cat([torch.zeros(1, dtype=torch.long), code_counts[:-1]]), dim=0
        )

        self.input_dim = int(projection.shape[0])
        self.cb_dim = int(projection.shape[1])
        self.cb_vocab = int(code_counts.sum().item())
        self.artifact_path = str(artifact_path)
        self.register_buffer("P", projection.float())
        self.register_buffer("energy_thresholds", thresholds.float().flatten())
        self.register_buffer("code_counts", code_counts)
        self.register_buffer("global_offsets", offsets)
        self.centroid_banks = nn.ModuleList(
            [_CentroidBank(centroids) for centroids in centroids_per_bin]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        energy = patch_energy(x).to(device=x.device)
        bin_ids = torch.bucketize(energy, self.energy_thresholds.to(device=x.device))
        projected = _project_normalized(x, self.P)
        targets = torch.empty(bin_ids.shape, dtype=torch.long, device=x.device)

        for bin_idx, bank in enumerate(self.centroid_banks):
            mask = bin_ids == bin_idx
            if not torch.any(mask):
                continue
            local = F.linear(projected[mask], bank.CB).argmax(dim=-1)
            targets[mask] = local + self.global_offsets[bin_idx].to(device=x.device)

        return targets


class RandomRVQProjectionQuantizer(nn.Module):
    """Random projection residual quantizer for multi-stage BEST-RQ targets."""

    def __init__(
        self,
        input_dim: int,
        cb_dim: int,
        num_stages: int,
        stage_vocab_size: int,
    ) -> None:
        super().__init__()
        if num_stages <= 0:
            raise ValueError(f"num_stages must be > 0, got {num_stages}")
        if stage_vocab_size <= 0:
            raise ValueError(f"stage_vocab_size must be > 0, got {stage_vocab_size}")

        self.input_dim = int(input_dim)
        self.cb_dim = int(cb_dim)
        self.num_stages = int(num_stages)
        self.stage_vocab_size = int(stage_vocab_size)
        self.stage_vocab_sizes = [self.stage_vocab_size] * self.num_stages
        self.cb_vocab = int(stage_vocab_size)

        p_init = torch.empty((input_dim, cb_dim))
        self.register_buffer("P", nn.init.xavier_uniform_(p_init))
        self.register_buffer(
            "CB",
            F.normalize(torch.randn(num_stages, stage_vocab_size, cb_dim), dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = _project_normalized(x, self.P)
        targets: list[torch.Tensor] = []
        for stage_idx in range(self.num_stages):
            codebook = self.CB[stage_idx]
            indices = _nearest_euclidean_indices(residual, codebook)
            residual = residual - _gather_codebook_rows(codebook, indices)
            targets.append(indices)
        return torch.stack(targets, dim=-1)


class KMeansInitRVQProjectionQuantizer(nn.Module):
    """Residual quantizer with a fitted first stage and random residual stages."""

    def __init__(
        self,
        artifact_path: str | Path,
        expected_input_dim: int | None = None,
        num_stages: int = 4,
        stage_vocab_size: int = 512,
    ) -> None:
        super().__init__()
        if num_stages <= 0:
            raise ValueError(f"num_stages must be > 0, got {num_stages}")
        if stage_vocab_size <= 0:
            raise ValueError(f"stage_vocab_size must be > 0, got {stage_vocab_size}")

        artifact = _load_artifact(artifact_path)
        projection = _artifact_tensor(artifact, "projection", "P")
        centroids = _artifact_tensor(artifact, "centroids", "CB")
        if projection is None or centroids is None:
            raise ValueError("K-means artifact must include projection and centroids")
        if projection.ndim != 2:
            raise ValueError(
                f"Expected projection [input_dim, cb_dim], got {projection.shape}"
            )
        if centroids.ndim != 2:
            raise ValueError(
                f"Expected centroids [vocab, cb_dim], got {centroids.shape}"
            )
        if projection.shape[1] != centroids.shape[1]:
            raise ValueError(
                "Projection/K-means codebook dimension mismatch: "
                f"{projection.shape[1]} vs {centroids.shape[1]}"
            )
        if expected_input_dim is not None and projection.shape[0] != expected_input_dim:
            raise ValueError(
                f"Artifact input_dim={projection.shape[0]} does not match "
                f"expected_input_dim={expected_input_dim}"
            )

        self.input_dim = int(projection.shape[0])
        self.cb_dim = int(projection.shape[1])
        self.num_stages = int(num_stages)
        self.stage_vocab_sizes = [int(centroids.shape[0])]
        self.stage_vocab_sizes.extend(
            [int(stage_vocab_size)] * max(0, self.num_stages - 1)
        )
        self.stage_vocab_size = (
            self.stage_vocab_sizes[0]
            if len(set(self.stage_vocab_sizes)) == 1
            else max(self.stage_vocab_sizes)
        )
        self.cb_vocab = self.stage_vocab_sizes[0]
        self.artifact_path = str(artifact_path)
        self.register_buffer("P", projection.float())

        codebooks = [F.normalize(centroids.float(), dim=-1)]
        codebooks.extend(
            F.normalize(
                torch.randn(stage_vocab_size, self.cb_dim),
                dim=-1,
            )
            for _ in range(self.num_stages - 1)
        )
        self.codebook_banks = nn.ModuleList(
            [_CodebookBank(codebook) for codebook in codebooks]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = _project_normalized(x, self.P)
        targets: list[torch.Tensor] = []
        for bank in self.codebook_banks:
            codebook = bank.CB
            indices = _nearest_euclidean_indices(residual, codebook)
            residual = residual - _gather_codebook_rows(codebook, indices)
            targets.append(indices)
        return torch.stack(targets, dim=-1)


class FittedRVQProjectionQuantizer(nn.Module):
    """Residual quantizer backed by a saved projection and stage codebooks."""

    def __init__(
        self,
        artifact_path: str | Path,
        expected_input_dim: int | None = None,
    ) -> None:
        super().__init__()
        artifact = _load_artifact(artifact_path)
        projection = _artifact_tensor(artifact, "projection", "P")
        stage_codebooks = _artifact_tensor(artifact, "stage_codebooks", "CB")
        if projection is None or stage_codebooks is None:
            raise ValueError("RVQ artifact must include projection and stage_codebooks")
        if projection.ndim != 2:
            raise ValueError(
                f"Expected projection [input_dim, cb_dim], got {projection.shape}"
            )
        if stage_codebooks.ndim != 3:
            raise ValueError(
                f"Expected stage_codebooks [K, vocab, cb_dim], got {stage_codebooks.shape}"
            )
        if projection.shape[1] != stage_codebooks.shape[2]:
            raise ValueError(
                "Projection/RVQ codebook dimension mismatch: "
                f"{projection.shape[1]} vs {stage_codebooks.shape[2]}"
            )
        if expected_input_dim is not None and projection.shape[0] != expected_input_dim:
            raise ValueError(
                f"Artifact input_dim={projection.shape[0]} does not match "
                f"expected_input_dim={expected_input_dim}"
            )

        self.input_dim = int(projection.shape[0])
        self.cb_dim = int(projection.shape[1])
        self.num_stages = int(stage_codebooks.shape[0])
        self.stage_vocab_size = int(stage_codebooks.shape[1])
        self.stage_vocab_sizes = [self.stage_vocab_size] * self.num_stages
        self.cb_vocab = int(stage_codebooks.shape[1])
        self.artifact_path = str(artifact_path)
        self.register_buffer("P", projection.float())
        self.register_buffer("CB", stage_codebooks.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = _project_normalized(x, self.P)
        targets: list[torch.Tensor] = []
        for stage_idx in range(self.num_stages):
            codebook = self.CB[stage_idx]
            indices = _nearest_euclidean_indices(residual, codebook)
            residual = residual - _gather_codebook_rows(codebook, indices)
            targets.append(indices)
        return torch.stack(targets, dim=-1)
