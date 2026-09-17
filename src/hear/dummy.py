from __future__ import annotations

import torch

from src.hear.adapters import EmbeddingOutput


class DummyEmbeddingModel:
    """Deterministic, dependency-free encoder used by HEAR integration tests."""

    def __init__(self, *, sample_rate: int = 16_000, embedding_dim: int = 8) -> None:
        self.sample_rate = sample_rate
        self.embedding_dim = embedding_dim
        self.seen_sample_lengths: list[int] = []

    def extract_one(self, waveform: torch.Tensor) -> EmbeddingOutput:
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError("Dummy HEAR encoder expects mono [1, samples] audio")
        self.seen_sample_lengths.append(waveform.shape[-1])
        hop = max(1, self.sample_rate // 100)
        frames = waveform.unfold(-1, min(hop, waveform.shape[-1]), hop)
        if frames.shape[1] == 0:
            frames = waveform.unsqueeze(1)
        means = frames.mean(dim=-1).squeeze(0)
        stds = frames.std(dim=-1, unbiased=False).squeeze(0)
        features = torch.stack(
            [means, stds, means.square(), torch.ones_like(means)], dim=-1
        )
        if self.embedding_dim > features.shape[-1]:
            repeats = (self.embedding_dim + features.shape[-1] - 1) // features.shape[
                -1
            ]
            features = features.repeat(1, repeats)
        features = features[:, : self.embedding_dim]
        timestamps = (
            torch.arange(features.shape[0], dtype=torch.float32, device=waveform.device)
            * hop
            + (hop - 1) / 2.0
        ) * (1000.0 / self.sample_rate)
        return EmbeddingOutput(
            timestamp_embeddings=features,
            timestamps_ms=timestamps,
            scene_embedding=features.mean(dim=0),
        )
