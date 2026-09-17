from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import matplotlib.pyplot as plt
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


def _pair(value: Any) -> tuple[int, int]:
    return int(value[0]), int(value[1])


def _device(name: str | None) -> torch.device:
    if name in {None, "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _quantiles(values: torch.Tensor) -> dict[str, float]:
    if values.numel() == 0:
        return {}
    qs = torch.tensor([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    out = torch.quantile(values.float().cpu(), qs)
    return {f"q{int(q * 100):02d}": float(v) for q, v in zip(qs.tolist(), out)}


def _perplexity(counts: torch.Tensor) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts.float() / total
    probs = probs[probs > 0]
    return float(torch.exp(-(probs * probs.log()).sum()).item())


def _normalized_entropy(counts: torch.Tensor) -> float:
    total = counts.sum()
    if total <= 0 or counts.numel() <= 1:
        return 0.0
    probs = counts.float() / total
    probs = probs[probs > 0]
    entropy = -(probs * probs.log()).sum()
    return float((entropy / torch.log(torch.tensor(float(counts.numel())))).item())


def _gini(counts: torch.Tensor) -> float:
    if counts.numel() == 0 or counts.sum() == 0:
        return 0.0
    values = counts.float().sort().values
    n = values.numel()
    index = torch.arange(1, n + 1, dtype=values.dtype)
    return float(((2 * index - n - 1) * values).sum() / (n * values.sum()))


def _top_fraction(counts: torch.Tensor, k: int) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    return float(counts.topk(min(k, counts.numel())).values.sum().item() / total.item())


def _usage_summary(counts: torch.Tensor) -> dict[str, Any]:
    used = int((counts > 0).sum().item())
    total_codes = int(counts.numel())
    return {
        "used_codes": used,
        "utilization": used / total_codes if total_codes else 0.0,
        "dead_code_fraction": 1.0 - (used / total_codes if total_codes else 0.0),
        "perplexity": _perplexity(counts),
        "normalized_entropy": _normalized_entropy(counts),
        "top1_usage": _top_fraction(counts, 1),
        "top10_usage": _top_fraction(counts, 10),
        "top100_usage": _top_fraction(counts, 100),
        "gini": _gini(counts),
        "total_assignments": int(counts.sum().item()),
    }


def _save_hist(values: torch.Tensor, path: Path, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values.float().cpu().numpy(), bins=100)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_rank_plot(counts: torch.Tensor, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ranked = counts.float().sort(descending=True).values.cpu()
    ax.plot(torch.arange(1, ranked.numel() + 1), ranked)
    ax.set_title("Code Usage Rank Plot")
    ax.set_xlabel("rank")
    ax.set_ylabel("assignments")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_energy_bin_heatmap(counts: torch.Tensor, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(
        counts.float().cpu().numpy(), aspect="auto", interpolation="nearest"
    )
    ax.set_title("Code Usage by Energy Bin")
    ax.set_xlabel("code id")
    ax.set_ylabel("energy bin")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_top_codes_energy_distribution(
    targets: torch.Tensor,
    energies: torch.Tensor,
    counts: torch.Tensor,
    path: Path,
) -> None:
    top_codes = counts.topk(min(10, counts.numel())).indices
    fig, ax = plt.subplots(figsize=(8, 5))
    for code in top_codes.tolist():
        selected = energies[targets == code].float().cpu()
        if selected.numel() > 0:
            ax.hist(selected.numpy(), bins=50, alpha=0.35, label=str(code))
    ax.set_title("Top Codes Energy Distribution")
    ax.set_xlabel("patch RMS energy")
    ax.set_ylabel("count")
    ax.legend(title="code")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:
    analysis_cfg = cfg.get("analysis", {})
    max_patches = int(_select(cfg, "analysis.max_patches", 1_000_000))
    output_dir = Path(_select(cfg, "analysis.output_dir", "logs/analysis/patch_quant"))
    device = _device(_select(cfg, "analysis.device", "auto"))
    near_silent_threshold = float(_select(cfg, "analysis.near_silent_threshold", 1e-4))
    num_energy_bins = int(_select(cfg, "analysis.num_energy_bins", 4))

    spectrogram_shape = _select(
        cfg,
        "analysis.spectrogram_shape",
        cfg.model.net.patch_embed.img_size,
    )
    patch_size = _pair(
        _select(cfg, "analysis.patch_size", cfg.model.net.patch_embed.patch_size)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("seed"):
        torch.manual_seed(int(cfg.seed))

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    dataloader = datamodule.train_dataloader()

    spectrogram = Spectrogram(**cfg.model.net.get("spectrogram", {})).to(device)
    input_dim = (
        patch_size[0]
        * patch_size[1]
        * int(cfg.model.net.patch_embed.get("in_chans", 1))
    )
    quantizer = RandomProjectionQuantizer(
        input_dim=input_dim,
        cb_dim=int(cfg.model.codebook_dim),
        cb_vocab=int(cfg.model.vocab_size),
    ).to(device)
    quantizer.eval()
    spectrogram.eval()

    patch_means: list[torch.Tensor] = []
    patch_stds: list[torch.Tensor] = []
    patch_energies: list[torch.Tensor] = []
    patch_l2_norms: list[torch.Tensor] = []
    projected_norms: list[torch.Tensor] = []
    max_cosines: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    projected_sum = torch.zeros(quantizer.cb_dim, dtype=torch.float64)
    projected_sumsq = torch.zeros(quantizer.cb_dim, dtype=torch.float64)
    projected_count = 0

    seen = 0
    with torch.no_grad():
        for batch in dataloader:
            waveform = batch["waveform"].to(device)
            spec = spectrogram(waveform)
            spec = resize_spectrogram_to_shape(
                spec,
                shape=spectrogram_shape,
                mode=str(analysis_cfg.get("spectrogram_adjustment_mode", "truncate")),
            )
            spec = adjust_spectrogram_to_patch_size(
                spec,
                patch_size=patch_size,
                mode=str(cfg.model.spectrogram_adjustment_mode),
            )
            patches = extract_spectrogram_patches(spec, patch_size=patch_size)
            if patches.numel() == 0:
                continue
            patches = patches.reshape(-1, patches.shape[-1])
            remaining = max_patches - seen
            if patches.shape[0] > remaining:
                patches = patches[:remaining]

            projected = patches.to(dtype=quantizer.P.dtype) @ quantizer.P
            projected_norm = projected.float().norm(dim=-1)
            projected_sum += projected.float().sum(dim=0).cpu().double()
            projected_sumsq += projected.float().square().sum(dim=0).cpu().double()
            projected_count += int(projected.shape[0])

            projected_unit = F.normalize(projected, dim=-1)
            scores = F.linear(projected_unit, quantizer.CB)
            max_cosine, targets = scores.max(dim=-1)

            patch_means.append(patches.float().mean(dim=-1).cpu())
            patch_stds.append(patches.float().std(dim=-1).cpu())
            patch_energies.append(patch_energy(patches).cpu())
            patch_l2_norms.append(patches.float().norm(dim=-1).cpu())
            projected_norms.append(projected_norm.cpu())
            max_cosines.append(max_cosine.float().cpu())
            targets_list.append(targets.cpu())

            seen += int(patches.shape[0])
            if seen >= max_patches:
                break

    if seen == 0:
        raise RuntimeError("No patches were collected for analysis")

    means = torch.cat(patch_means)
    stds = torch.cat(patch_stds)
    energies = torch.cat(patch_energies)
    l2_norms = torch.cat(patch_l2_norms)
    proj_norms = torch.cat(projected_norms)
    cosine_values = torch.cat(max_cosines)
    targets = torch.cat(targets_list)
    code_counts = torch.bincount(targets, minlength=int(cfg.model.vocab_size))

    bin_qs = torch.linspace(0, 1, num_energy_bins + 1)[1:-1]
    thresholds = (
        torch.quantile(energies.float(), bin_qs) if bin_qs.numel() else torch.tensor([])
    )
    energy_bin_ids = torch.bucketize(energies.float(), thresholds)
    energy_bin_counts = torch.zeros(
        num_energy_bins, code_counts.numel(), dtype=torch.long
    )
    per_bin: list[dict[str, Any]] = []
    for bin_idx in range(num_energy_bins):
        mask = energy_bin_ids == bin_idx
        bin_counts = torch.bincount(targets[mask], minlength=code_counts.numel())
        energy_bin_counts[bin_idx] = bin_counts
        dominant = bin_counts.topk(min(10, bin_counts.numel())).indices.tolist()
        per_bin.append(
            {
                "bin": bin_idx,
                "threshold_low": None
                if bin_idx == 0
                else float(thresholds[bin_idx - 1]),
                "threshold_high": None
                if bin_idx == num_energy_bins - 1
                else float(thresholds[bin_idx]),
                "utilization": _usage_summary(bin_counts)["utilization"],
                "top10_usage": _usage_summary(bin_counts)["top10_usage"],
                "perplexity": _usage_summary(bin_counts)["perplexity"],
                "dominant_code_ids": dominant,
            }
        )

    projected_mean = projected_sum / projected_count
    projected_var = (projected_sumsq / projected_count) - projected_mean.square()
    projected_std = projected_var.clamp_min(0.0).sqrt()

    summary = {
        "analysis": OmegaConf.to_container(analysis_cfg, resolve=True),
        "max_patches": max_patches,
        "actual_patches": seen,
        "spectrogram_shape": [int(spectrogram_shape[0]), int(spectrogram_shape[1])],
        "patch_size": list(patch_size),
        "patch_stats": {
            "mean_quantiles": _quantiles(means),
            "std_quantiles": _quantiles(stds),
            "rms_energy_quantiles": _quantiles(energies),
            "l2_norm_quantiles": _quantiles(l2_norms),
            "near_silent_threshold": near_silent_threshold,
            "near_silent_fraction": float(
                (energies <= near_silent_threshold).float().mean().item()
            ),
        },
        "projection_stats": {
            "projected_norm_quantiles": _quantiles(proj_norms),
            "projected_component_mean": projected_mean.tolist(),
            "projected_component_std": projected_std.tolist(),
            "max_cosine_quantiles": _quantiles(cosine_values),
        },
        "code_usage": _usage_summary(code_counts),
        "energy_bin_thresholds": thresholds.tolist(),
        "energy_bin_usage": per_bin,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    torch.save(code_counts, output_dir / "code_counts.pt")
    torch.save(energy_bin_counts, output_dir / "energy_bin_counts.pt")

    _save_hist(energies, output_dir / "patch_energy_hist.png", "Patch Energy", "RMS")
    _save_hist(l2_norms, output_dir / "patch_l2_norm_hist.png", "Patch L2 Norm", "L2")
    _save_hist(
        proj_norms,
        output_dir / "projected_norm_hist.png",
        "Projected Norm Before Normalization",
        "norm",
    )
    _save_rank_plot(code_counts, output_dir / "code_usage_rank_plot.png")
    _save_energy_bin_heatmap(
        energy_bin_counts,
        output_dir / "code_usage_by_energy_bin.png",
    )
    _save_top_codes_energy_distribution(
        targets,
        energies,
        code_counts,
        output_dir / "top_codes_energy_distribution.png",
    )


if __name__ == "__main__":
    main()
