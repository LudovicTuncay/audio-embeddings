"""Fit the X-ARES clip and frame transforms on unmasked encoder outputs."""

import hashlib
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import torch
from torchaudio.transforms import Resample

from src.hear.adapters import SpectrogramPatchAdapter, build_encoder_adapter
from src.models.components.patch_quantization import adjust_spectrogram_to_patch_size

log = logging.getLogger(__name__)


class EmbeddingMoments:
    def __init__(self, dim: int, device: torch.device) -> None:
        self.total = torch.zeros(dim, dtype=torch.float64, device=device)
        self.products = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        self.count = 0

    def update(self, values: torch.Tensor) -> None:
        rows = values.reshape(-1, self.total.numel()).double()
        self.total.add_(rows.sum(0))
        self.products.addmm_(rows.T, rows)
        self.count += len(rows)

    def finish(self, ridge_factor: float) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.count < 2:
            raise ValueError("Whitening requires at least two observations")
        mean = self.total.cpu() / self.count
        covariance = (self.products.cpu() - self.count * torch.outer(mean, mean)) / (
            self.count - 1
        )
        eigenvalues, basis = torch.linalg.eigh(covariance)
        ridge = ridge_factor * eigenvalues.mean().item()
        if not 0 < ridge < float("inf"):
            raise ValueError("Cannot fit whitening to a degenerate covariance")
        projection = basis * (eigenvalues.clamp_min(0) + ridge).rsqrt()
        return mean.float(), projection.float().contiguous(), ridge


@torch.inference_mode()
def fit_checkpoint_whitening(
    config: Mapping[str, Any],
    state: Mapping[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    options = config["whitening"]
    path = Path(options["data_path"])
    batch_size = int(options["batch_size"])
    ridge_factor = float(options["ridge_factor"])
    if batch_size < 1 or not 0 < ridge_factor < float("inf"):
        raise ValueError("Whitening batch_size and ridge_factor must be positive")

    # Reconstruct from precisely the state being exported, including BN buffers.
    with torch.random.fork_rng(devices=[]):
        adapter = build_encoder_adapter(config, state).to(device)
    if not isinstance(adapter, SpectrogramPatchAdapter):
        raise ValueError("Balanced AudioSet whitening requires a spectrogram encoder")
    moments = {
        level: EmbeddingMoments(adapter.embedding_dim, device)
        for level in ("clip", "frame")
    }
    metadata = {
        "whitening.ridge_factor": str(ridge_factor),
        "whitening.source": path.name,
    }
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with h5py.File(path, "r") as data:
            waves = data["waveform"]
            scales = data.get("waveform_scale")
            # Original AudioSet PCM predates the sample_rate attribute.
            source_rate = int(data.attrs.get("sample_rate", 32000))
            resample = (
                Resample(source_rate, adapter.sample_rate).to(device)
                if source_rate != adapter.sample_rate
                else None
            )
            metadata["whitening.source_sample_rate"] = str(source_rate)
            if (
                waves.ndim != 2
                or waves.dtype != "int16"
                or (scales is not None and scales.shape != (len(waves),))
                or waves.shape[1] != 10 * source_rate
                or len(waves) != options["expected_clips"]
            ):
                raise ValueError(
                    f"Expected the complete balanced AudioSet training split with ten-second PCM clips: {path}"
                )
            if "conversion_sha256" in data:
                metadata["whitening.source_conversion_digest"] = hashlib.sha256(
                    data["conversion_sha256"][:].tobytes()
                ).hexdigest()
            log.info(
                "Fitting clip and frame whitening on %d clips from %s", len(waves), path
            )
            patch_size = adapter.patch_embed.patch_size
            for start in range(0, len(waves), batch_size):
                rows = slice(start, start + batch_size)
                audio = (
                    torch.from_numpy(waves[rows])
                    .to(device=device, dtype=torch.float32)
                    .div_(32768)
                )
                if scales is not None:
                    audio.mul_(torch.from_numpy(scales[rows]).to(device).view(-1, 1))
                if resample is not None:
                    audio = resample(audio)
                spec = adjust_spectrogram_to_patch_size(
                    adapter.spectrogram(audio), patch_size, adapter.adjustment_mode
                )
                grid = (spec.shape[2] // patch_size[0], spec.shape[3] // patch_size[1])
                encoded = adapter.encoder(adapter.patch_embed(spec), grid_size=grid)
                frames = encoded.reshape(len(audio), *grid, -1).mean(1)
                moments["frame"].update(frames)
                moments["clip"].update(frames.mean(1))
    finally:
        torch.set_float32_matmul_precision(previous_precision)

    weights = {}
    for level, stats in moments.items():
        mean, projection, ridge = stats.finish(ridge_factor)
        weights[f"whitening.{level}.mean"] = mean
        weights[f"whitening.{level}.projection"] = projection
        metadata[f"whitening.{level}.count"] = str(stats.count)
        metadata[f"whitening.{level}.ridge"] = str(ridge)
    return weights, metadata
