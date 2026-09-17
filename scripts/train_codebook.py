from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import hydra
import rootutils
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from omegaconf import OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.patch_quantization import adjust_spectrogram_to_patch_size  # noqa: E402
from src.models.components.patch_quantization import extract_spectrogram_patches  # noqa: E402
from src.models.components.patch_quantization import patch_energy  # noqa: E402
from src.models.components.patch_quantization import resize_spectrogram_to_shape  # noqa: E402
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer  # noqa: E402
from src.models.components.spectrogram import Spectrogram  # noqa: E402


def _select(cfg: DictConfig, key: str, default: Any) -> Any:
    value = OmegaConf.select(cfg, key)
    return default if value is None else value


def _device(name: str | None) -> torch.device:
    if name in {None, "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _pair(value: Any) -> tuple[int, int]:
    return int(value[0]), int(value[1])


def _nearest_euclidean_indices(
    x: torch.Tensor,
    centroids: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    centroid_norm = centroids.square().sum(dim=-1).unsqueeze(0)
    for start in range(0, x.shape[0], chunk_size):
        chunk = x[start : start + chunk_size]
        distances = (
            chunk.square().sum(dim=-1, keepdim=True)
            + centroid_norm
            - 2.0 * chunk @ centroids.transpose(0, 1)
        )
        out[start : start + chunk.shape[0]] = distances.argmin(dim=-1)
    return out


def mini_batch_kmeans(
    data: torch.Tensor,
    num_clusters: int,
    *,
    batch_size: int = 8192,
    num_iters: int = 100,
    seed: int = 0,
    normalize_centroids: bool = True,
) -> torch.Tensor:
    """Fit a compact torch mini-batch k-means codebook."""
    if data.ndim != 2:
        raise ValueError(f"Expected data [N, D], got {tuple(data.shape)}")
    if data.shape[0] == 0:
        raise ValueError("Cannot fit k-means with zero samples")
    if num_clusters <= 0:
        raise ValueError(f"num_clusters must be > 0, got {num_clusters}")

    generator = torch.Generator(device=data.device)
    generator.manual_seed(seed)
    init_idx = torch.randint(
        data.shape[0],
        (num_clusters,),
        generator=generator,
        device=data.device,
    )
    centroids = data.index_select(0, init_idx).clone()
    if normalize_centroids:
        centroids = F.normalize(centroids, dim=-1)

    counts = torch.zeros(num_clusters, device=data.device, dtype=torch.float32)
    effective_batch = min(int(batch_size), int(data.shape[0]))

    for _ in range(int(num_iters)):
        batch_idx = torch.randint(
            data.shape[0],
            (effective_batch,),
            generator=generator,
            device=data.device,
        )
        batch = data.index_select(0, batch_idx)
        assignments = _nearest_euclidean_indices(
            batch,
            centroids,
            chunk_size=effective_batch,
        )
        batch_counts = torch.bincount(assignments, minlength=num_clusters).float()
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assignments, batch)

        active = batch_counts > 0
        counts[active] += batch_counts[active]
        means = sums[active] / batch_counts[active].unsqueeze(-1)
        eta = (batch_counts[active] / counts[active]).unsqueeze(-1)
        centroids[active] = (1.0 - eta) * centroids[active] + eta * means
        if normalize_centroids:
            centroids = F.normalize(centroids, dim=-1)

    return F.normalize(centroids, dim=-1) if normalize_centroids else centroids


def _assign_and_residual(
    data: torch.Tensor,
    centroids: torch.Tensor,
    *,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assignments = _nearest_euclidean_indices(data, centroids, chunk_size=chunk_size)
    residual = data - centroids.index_select(0, assignments)
    return assignments, residual


def _collect_projected_patches(
    cfg: DictConfig,
    projection: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    max_patches = int(_select(cfg, "codebook_train.max_patches", 2_000_000))
    spectrogram_shape = _select(
        cfg,
        "codebook_train.spectrogram_shape",
        cfg.model.net.patch_embed.img_size,
    )
    patch_size = _pair(
        _select(cfg, "codebook_train.patch_size", cfg.model.net.patch_embed.patch_size)
    )

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    dataloader = datamodule.train_dataloader()
    spectrogram = Spectrogram(**cfg.model.net.get("spectrogram", {})).to(device)
    configured_channels = int(cfg.model.net.patch_embed.get("in_chans", 1))
    if spectrogram.output_channels != configured_channels:
        raise ValueError(
            "Spectrogram output channels must match patch_embed.in_chans: "
            f"{spectrogram.output_channels} vs {configured_channels}"
        )
    spectrogram.eval()
    projection = projection.to(device)

    vectors: list[torch.Tensor] = []
    energies: list[torch.Tensor] = []
    seen = 0

    with torch.no_grad():
        for batch in dataloader:
            waveform = batch["waveform"].to(device)
            spec = spectrogram(waveform)
            spec = resize_spectrogram_to_shape(
                spec,
                shape=spectrogram_shape,
                mode=str(
                    _select(cfg, "codebook_train.spectrogram_resize_mode", "truncate")
                ),
            )
            spec = adjust_spectrogram_to_patch_size(
                spec,
                patch_size=patch_size,
                mode=str(cfg.model.spectrogram_adjustment_mode),
            )
            patches = extract_spectrogram_patches(spec, patch_size=patch_size)
            patches = patches.reshape(-1, patches.shape[-1])
            remaining = max_patches - seen
            if patches.shape[0] > remaining:
                patches = patches[:remaining]
            projected = F.normalize(
                patches.to(dtype=projection.dtype) @ projection, dim=-1
            )
            vectors.append(projected.cpu())
            energies.append(patch_energy(patches).cpu())
            seen += int(patches.shape[0])
            if seen >= max_patches:
                break

    if seen == 0:
        raise RuntimeError("No patches were collected for codebook training")
    return torch.cat(vectors), torch.cat(energies), seen


def _base_metadata(
    cfg: DictConfig,
    *,
    input_dim: int,
    codebook_dim: int,
    actual_patches: int,
) -> dict[str, Any]:
    spectrogram_shape = _select(
        cfg,
        "codebook_train.spectrogram_shape",
        cfg.model.net.patch_embed.img_size,
    )
    patch_size = _select(
        cfg,
        "codebook_train.patch_size",
        cfg.model.net.patch_embed.patch_size,
    )
    dataset_config = OmegaConf.to_container(cfg.data, resolve=True)
    if isinstance(dataset_config, dict) and "data_dir" in dataset_config:
        dataset_target = str(dataset_config.get("_target_", ""))
        dataset_config["data_dir"] = (
            "<AUDIOSET_ROOT>"
            if dataset_target.endswith("AudioSetDataModule")
            else "<DATA_ROOT>"
        )

    return {
        "input_dim": int(input_dim),
        "codebook_dim": int(codebook_dim),
        "spectrogram_config": OmegaConf.to_container(
            cfg.model.net.get("spectrogram", {}),
            resolve=True,
        ),
        "spectrogram_shape": [int(spectrogram_shape[0]), int(spectrogram_shape[1])],
        "patch_size": [int(patch_size[0]), int(patch_size[1])],
        "dataset_config": dataset_config,
        "seed": int(_select(cfg, "codebook_train.seed", cfg.get("seed", 0))),
        "max_patches": int(_select(cfg, "codebook_train.max_patches", 2_000_000)),
        "actual_patches": int(actual_patches),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _fit_flat_or_stratified(
    cfg: DictConfig,
    data: torch.Tensor,
    energies: torch.Tensor,
    projection: torch.Tensor,
    *,
    input_dim: int,
    codebook_dim: int,
    actual_patches: int,
    device: torch.device,
) -> dict[str, Any]:
    vocab_size = int(_select(cfg, "codebook_train.vocab_size", cfg.model.vocab_size))
    batch_size = int(_select(cfg, "codebook_train.kmeans.batch_size", 8192))
    num_iters = int(_select(cfg, "codebook_train.kmeans.num_iters", 100))
    seed = int(_select(cfg, "codebook_train.seed", cfg.get("seed", 0)))
    stratified_enabled = bool(_select(cfg, "codebook_train.stratified.enabled", False))

    metadata = _base_metadata(
        cfg,
        input_dim=input_dim,
        codebook_dim=codebook_dim,
        actual_patches=actual_patches,
    )

    if not stratified_enabled:
        centroids = mini_batch_kmeans(
            data.to(device),
            vocab_size,
            batch_size=batch_size,
            num_iters=num_iters,
            seed=seed,
            normalize_centroids=True,
        ).cpu()
        return {
            "type": "fitted",
            "projection": projection.cpu(),
            "centroids": centroids,
            "vocab_size": int(vocab_size),
            "distance_metric": "cosine_dot",
            "normalization_mode": "projected_l2",
            **metadata,
        }

    num_bins = int(_select(cfg, "codebook_train.stratified.num_bins", 4))
    manual_counts = _select(cfg, "codebook_train.stratified.code_counts", None)
    if manual_counts is None:
        base = vocab_size // num_bins
        counts = [base] * num_bins
        counts[-1] += vocab_size - sum(counts)
    else:
        counts = [int(value) for value in manual_counts]
        if sum(counts) != vocab_size:
            raise ValueError(
                "Sum of stratified code_counts must equal vocab_size: "
                f"{sum(counts)} vs {vocab_size}"
            )
        if len(counts) != num_bins:
            raise ValueError(
                "Length of stratified code_counts must equal num_bins: "
                f"{len(counts)} vs {num_bins}"
            )

    thresholds = torch.quantile(
        energies.float(), torch.linspace(0, 1, num_bins + 1)[1:-1]
    )
    bin_ids = torch.bucketize(energies.float(), thresholds)
    centroids_per_bin: list[torch.Tensor] = []
    offsets = torch.cumsum(
        torch.tensor([0, *counts[:-1]], dtype=torch.long),
        dim=0,
    )
    data_device = data.to(device)

    for bin_idx, count in enumerate(counts):
        selected = data_device[bin_ids.to(device) == bin_idx]
        if selected.numel() == 0:
            raise ValueError(f"Energy bin {bin_idx} has no samples")
        centroids = mini_batch_kmeans(
            selected,
            int(count),
            batch_size=batch_size,
            num_iters=num_iters,
            seed=seed + bin_idx,
            normalize_centroids=True,
        )
        centroids_per_bin.append(centroids.cpu())

    return {
        "type": "stratified",
        "stratified": True,
        "projection": projection.cpu(),
        "energy_thresholds": thresholds.cpu(),
        "code_counts": torch.tensor(counts, dtype=torch.long),
        "centroids_per_bin": centroids_per_bin,
        "global_offsets": offsets,
        "vocab_size": int(sum(counts)),
        "distance_metric": "stratified_cosine_dot",
        "normalization_mode": "projected_l2",
        **metadata,
    }


def _fit_rvq(
    cfg: DictConfig,
    data: torch.Tensor,
    projection: torch.Tensor,
    *,
    input_dim: int,
    codebook_dim: int,
    actual_patches: int,
    device: torch.device,
) -> dict[str, Any]:
    num_stages = int(_select(cfg, "codebook_train.rvq.num_stages", 4))
    stage_vocab_size = int(_select(cfg, "codebook_train.rvq.stage_vocab_size", 512))
    batch_size = int(_select(cfg, "codebook_train.kmeans.batch_size", 8192))
    num_iters = int(_select(cfg, "codebook_train.kmeans.num_iters", 100))
    seed = int(_select(cfg, "codebook_train.seed", cfg.get("seed", 0)))

    residual = data.to(device).clone()
    stage_codebooks: list[torch.Tensor] = []
    for stage_idx in range(num_stages):
        centroids = mini_batch_kmeans(
            residual,
            stage_vocab_size,
            batch_size=batch_size,
            num_iters=num_iters,
            seed=seed + stage_idx,
            normalize_centroids=False,
        )
        _, residual = _assign_and_residual(
            residual,
            centroids,
            chunk_size=batch_size,
        )
        stage_codebooks.append(centroids.cpu())

    metadata = _base_metadata(
        cfg,
        input_dim=input_dim,
        codebook_dim=codebook_dim,
        actual_patches=actual_patches,
    )
    return {
        "type": "rvq",
        "projection": projection.cpu(),
        "stage_codebooks": torch.stack(stage_codebooks, dim=0),
        "num_stages": int(num_stages),
        "stage_vocab_size": int(stage_vocab_size),
        "distance_metric": "residual_euclidean",
        "normalization_mode": "initial_projected_l2",
        **metadata,
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:
    device = _device(_select(cfg, "codebook_train.device", "auto"))
    seed = int(_select(cfg, "codebook_train.seed", cfg.get("seed", 0)))
    torch.manual_seed(seed)

    patch_size = _pair(
        _select(cfg, "codebook_train.patch_size", cfg.model.net.patch_embed.patch_size)
    )
    input_dim = (
        patch_size[0]
        * patch_size[1]
        * int(cfg.model.net.patch_embed.get("in_chans", 1))
    )
    codebook_dim = int(
        _select(cfg, "codebook_train.codebook_dim", cfg.model.codebook_dim)
    )
    projection_source = RandomProjectionQuantizer(
        input_dim=input_dim,
        cb_dim=codebook_dim,
        cb_vocab=int(_select(cfg, "codebook_train.vocab_size", cfg.model.vocab_size)),
    )
    projection = projection_source.P.detach().clone()

    data, energies, actual_patches = _collect_projected_patches(
        cfg,
        projection,
        device=device,
    )

    mode = str(_select(cfg, "codebook_train.mode", "flat"))
    if mode == "rvq":
        artifact = _fit_rvq(
            cfg,
            data,
            projection,
            input_dim=input_dim,
            codebook_dim=codebook_dim,
            actual_patches=actual_patches,
            device=device,
        )
    elif mode == "flat":
        artifact = _fit_flat_or_stratified(
            cfg,
            data,
            energies,
            projection,
            input_dim=input_dim,
            codebook_dim=codebook_dim,
            actual_patches=actual_patches,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported codebook_train.mode: {mode}")

    output_path = Path(
        _select(
            cfg,
            "codebook_train.output_path",
            "artifacts/codebooks/codebook.pt",
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output_path)
    print(f"Saved {artifact['type']} codebook artifact to {output_path}")


if __name__ == "__main__":
    main()
