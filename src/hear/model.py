from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.hear.adapters import EmbeddingOutput
from src.hear.adapters import HearEncoderAdapter
from src.hear.artifacts import load_hear_artifact
from src.hear.extraction import get_preset


class ArtifactEmbeddingModel(nn.Module):
    """HEAR-compatible wrapper around a portable inference artifact."""

    def __init__(
        self,
        adapter: HearEncoderAdapter,
        manifest: dict[str, Any],
        *,
        extraction_preset: str,
    ) -> None:
        super().__init__()
        get_preset(extraction_preset)
        self.adapter = adapter
        self.manifest = manifest
        self.extraction_preset = extraction_preset
        self.sample_rate = adapter.sample_rate
        self.embedding_dim = adapter.embedding_dim

    @property
    def device(self) -> torch.device:
        parameter = next(self.adapter.parameters(), None)
        if parameter is None:
            return torch.device("cpu")
        return parameter.device

    def extract_one(self, waveform: torch.Tensor) -> EmbeddingOutput:
        return self.adapter.extract(
            waveform.to(self.device),
            preset_name=self.extraction_preset,
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return get_scene_embeddings(audio, self)


def load_model(
    model_path: str | Path,
    *,
    extraction_preset: str = "overlap50_two_phase",
    device: str | torch.device | None = None,
) -> ArtifactEmbeddingModel:
    """Load a portable artifact using the public HEAR embedding-model API."""

    selected_device: str | torch.device
    if device is None:
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        selected_device = device
    adapter, manifest = load_hear_artifact(
        Path(model_path),
        device=selected_device,
    )
    model = ArtifactEmbeddingModel(
        adapter,
        manifest,
        extraction_preset=extraction_preset,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def _audio_batch(audio: torch.Tensor) -> torch.Tensor:
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.ndim != 2:
        raise ValueError(
            f"HEAR audio must have shape [batch, samples], got {tuple(audio.shape)}"
        )
    if audio.shape[-1] == 0:
        raise ValueError("Cannot embed empty audio")
    return audio


@torch.inference_mode()
def get_scene_embeddings(
    audio: torch.Tensor,
    model: ArtifactEmbeddingModel,
) -> torch.Tensor:
    """Return one embedding per clip, matching hear-eval-kit conventions."""

    batch = _audio_batch(audio)
    return torch.stack(
        [model.extract_one(waveform).scene_embedding for waveform in batch]
    )


@torch.inference_mode()
def get_timestamp_embeddings(
    audio: torch.Tensor,
    model: ArtifactEmbeddingModel,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return timestamp embeddings and their center times in milliseconds."""

    batch = _audio_batch(audio)
    outputs = [model.extract_one(waveform) for waveform in batch]
    counts = {output.timestamp_embeddings.shape[0] for output in outputs}
    if len(counts) != 1:
        raise ValueError(
            "Timestamp embeddings in a batch must have equal length; batch clips "
            "of equal duration or call this function one clip at a time"
        )
    embeddings = torch.stack([output.timestamp_embeddings for output in outputs])
    timestamps_ms = torch.stack([output.timestamps_ms for output in outputs])
    return embeddings, timestamps_ms
