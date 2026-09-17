from __future__ import annotations

from functools import partial
import glob
import io
from pathlib import Path
import random
from typing import Any
from typing import Iterable
from typing import Optional
import wave

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.audio_utils import collate_audio_batch
from src.utils import RankedLogger

try:
    import webdataset as wds
except ImportError:
    wds = None


log = RankedLogger(__name__, rank_zero_only=True)


def decode_pcm16_wav(
    payload: bytes,
    *,
    expected_sample_rate: int,
    expected_num_samples: int,
) -> torch.Tensor:
    """Decode the mono PCM16 WAV representation produced by the YT1B converter."""
    with wave.open(io.BytesIO(payload), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        pcm = wav_file.readframes(frame_count)

    if channels != 1:
        raise ValueError(f"Expected mono YT1B WAV, found {channels} channels")
    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit YT1B WAV, found {sample_width * 8}-bit samples"
        )
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"Expected {expected_sample_rate} Hz YT1B WAV, found {sample_rate} Hz"
        )

    waveform = torch.from_numpy(
        np.frombuffer(pcm, dtype="<i2").copy().astype(np.float32)
    )
    waveform.div_(32768.0)
    if waveform.numel() < expected_num_samples:
        waveform = torch.nn.functional.pad(
            waveform,
            (0, expected_num_samples - waveform.numel()),
        )
    elif waveform.numel() > expected_num_samples:
        waveform = waveform[:expected_num_samples]
    return waveform.unsqueeze(0)


class YT1BWebDatasetSampleDecoder:
    def __init__(self, sample_rate: int, chunk_seconds: float) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if chunk_seconds <= 0:
            raise ValueError(f"chunk_seconds must be > 0, got {chunk_seconds}")
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.num_samples = round(sample_rate * chunk_seconds)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        payload = sample.get("wav")
        if not isinstance(payload, bytes):
            raise TypeError("YT1B WebDataset sample does not contain WAV bytes")
        return {
            "waveform": decode_pcm16_wav(
                payload,
                expected_sample_rate=self.sample_rate,
                expected_num_samples=self.num_samples,
            ),
            "audio_name": str(sample.get("__key__", "")),
            "source_url": str(sample.get("__url__", "")),
        }


class YT1BWebDatasetDataModule(L.LightningDataModule):
    """Stream finalized YT-Temporal-1B PCM WAV WebDataset shards."""

    def __init__(
        self,
        data_dir: str = "data/YT-Temporal-1B",
        shard_manifest: str = "shards.txt",
        shard_globs: Optional[list[str]] = None,
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        target_sample_rate: int = 16_000,
        chunk_seconds: float = 10.0,
        collate_mode: str = "pad",
        val_num_shards: int = 32,
        test_num_shards: int = 32,
        split_seed: int = 42,
        train_shardshuffle: int = 2_000,
        train_sampleshuffle: int = 0,
        persistent_workers: bool = False,
        drop_last: bool = True,
        require_success: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        if wds is None:
            raise ImportError(
                "webdataset is required for YT1B streaming. Install with `uv sync`."
            )
        if val_num_shards < 0 or test_num_shards < 0:
            raise ValueError("val_num_shards and test_num_shards must be >= 0")
        if train_sampleshuffle < 0:
            raise ValueError("train_sampleshuffle must be >= 0")

        self.data_dir = Path(data_dir).expanduser()
        self.shard_manifest = shard_manifest
        self.shard_globs = shard_globs or ["batch-*/shard-*.tar"]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.target_sample_rate = target_sample_rate
        self.chunk_seconds = chunk_seconds
        self.collate_mode = collate_mode
        self.val_num_shards = val_num_shards
        self.test_num_shards = test_num_shards
        self.split_seed = split_seed
        self.train_shardshuffle = train_shardshuffle
        self.train_sampleshuffle = train_sampleshuffle
        self.persistent_workers = persistent_workers
        self.drop_last = drop_last
        self.require_success = require_success

        self.all_shards: list[str] = []
        self.train_shards: list[str] = []
        self.val_shards: list[str] = []
        self.test_shards: list[str] = []
        self.train_dataset: Optional[Iterable[Any]] = None
        self.val_dataset: Optional[Iterable[Any]] = None
        self.test_dataset: Optional[Iterable[Any]] = None
        self._splits_initialized = False

    def _manifest_shards(self) -> list[str]:
        manifest_path = self.data_dir / self.shard_manifest
        if not manifest_path.is_file():
            return []
        shards: list[str] = []
        for raw_line in manifest_path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if not path.is_absolute():
                path = self.data_dir / path
            shards.append(str(path))
        return shards

    def _glob_shards(self) -> list[str]:
        shards: list[str] = []
        for pattern in self.shard_globs:
            shards.extend(glob.glob(str(self.data_dir / pattern), recursive=True))
        return sorted(set(shards))

    def _initialize_splits(self) -> None:
        if not self.data_dir.is_dir():
            raise FileNotFoundError(
                f"YT1B data directory not found: {self.data_dir}. "
                "Create the data/YT-Temporal-1B symlink first."
            )
        if self.require_success and not (self.data_dir / "_SUCCESS.json").is_file():
            raise RuntimeError(
                f"YT1B dataset is not finalized: {self.data_dir / '_SUCCESS.json'}"
            )

        self.all_shards = self._manifest_shards() or self._glob_shards()
        if not self.all_shards:
            raise RuntimeError(f"No YT1B WebDataset shards found in {self.data_dir}")

        holdout = self.val_num_shards + self.test_num_shards
        if holdout >= len(self.all_shards):
            raise ValueError(
                "val_num_shards + test_num_shards must be smaller than the "
                f"available shard count ({len(self.all_shards)})"
            )

        shuffled = list(self.all_shards)
        random.Random(self.split_seed).shuffle(shuffled)
        self.test_shards = shuffled[: self.test_num_shards]
        self.val_shards = shuffled[
            self.test_num_shards : self.test_num_shards + self.val_num_shards
        ]
        self.train_shards = shuffled[holdout:]
        self._splits_initialized = True
        log.info(
            "YT1B shard split ready: "
            f"total={len(self.all_shards)} train={len(self.train_shards)} "
            f"val={len(self.val_shards)} test={len(self.test_shards)}"
        )

    def _build_dataset(
        self,
        shards: list[str],
        *,
        training: bool,
    ) -> Optional[Iterable[Any]]:
        if not shards:
            return None
        decoder = YT1BWebDatasetSampleDecoder(
            sample_rate=self.target_sample_rate,
            chunk_seconds=self.chunk_seconds,
        )
        dataset: Iterable[Any] = wds.WebDataset(
            shards,
            shardshuffle=self.train_shardshuffle if training else False,
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker,
            handler=wds.handlers.warn_and_continue,
        )
        if training and self.train_sampleshuffle > 0:
            dataset = dataset.shuffle(self.train_sampleshuffle)
        return dataset.map(
            decoder,
            handler=wds.handlers.warn_and_continue,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if not self._splits_initialized:
            self._initialize_splits()
        if stage in {"fit", None}:
            self.train_dataset = self._build_dataset(
                self.train_shards,
                training=True,
            )
            self.val_dataset = self._build_dataset(
                self.val_shards,
                training=False,
            )
        if stage in {"test", None}:
            self.test_dataset = self._build_dataset(
                self.test_shards,
                training=False,
            )

    def _loader(
        self,
        dataset: Optional[Iterable[Any]],
        *,
        drop_last: bool,
    ) -> DataLoader:
        if dataset is None:
            raise RuntimeError("YT1B dataset is not initialized; call setup() first")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0 and self.persistent_workers,
            drop_last=drop_last,
            collate_fn=partial(collate_audio_batch, mode=self.collate_mode),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, drop_last=self.drop_last)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, drop_last=False)
