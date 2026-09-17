from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from collections.abc import Mapping
from functools import partial
import itertools
import math
import os
import random
from typing import Any
from typing import Optional
from typing import Sequence

import lightning as L
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import IterableDataset
from torch.utils.data import get_worker_info

from src.data.audio_utils import collate_audio_batch
from src.utils import RankedLogger


log = RankedLogger(__name__, rank_zero_only=True)


def validate_mixture(
    source_names: Sequence[str],
    weights: Sequence[float],
) -> None:
    if not source_names:
        raise ValueError("At least one source is required")
    if len(source_names) != len(weights):
        raise ValueError(
            "source_names and weights must have the same length, got "
            f"{len(source_names)} and {len(weights)}"
        )
    if len(set(source_names)) != len(source_names):
        raise ValueError("source_names must be unique")
    if any(weight < 0 for weight in weights):
        raise ValueError("Mixture weights must be >= 0")
    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one mixture weight must be > 0")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Mixture weights must sum to 1, got {sum(weights):.8f}")


class _CyclingMapIterator:
    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        shard_index: int,
        shard_count: int,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.indices = list(range(shard_index, len(dataset), shard_count))
        if not self.indices:
            raise RuntimeError(
                "A map-style source has fewer samples than global data workers"
            )
        self.rng = random.Random(seed)
        self.iterator: Iterator[int] = iter(())

    def __next__(self) -> Any:
        try:
            index = next(self.iterator)
        except StopIteration:
            self.rng.shuffle(self.indices)
            self.iterator = iter(self.indices)
            index = next(self.iterator)
        return self.dataset[index]


class _CyclingIterableIterator:
    def __init__(self, dataset: IterableDataset[Any]) -> None:
        self.dataset = dataset
        self.iterator = iter(dataset)

    def __next__(self) -> Any:
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.dataset)
            try:
                return next(self.iterator)
            except StopIteration as error:
                raise RuntimeError("An iterable mixture source is empty") from error


class WeightedMixtureDataset(IterableDataset[dict[str, Any]]):
    """Infinitely sample datasets according to per-sample source probabilities."""

    def __init__(
        self,
        datasets: Sequence[Dataset[Any] | IterableDataset[Any]],
        source_names: Sequence[str],
        weights: Sequence[float],
        seed: int = 0,
    ) -> None:
        super().__init__()
        validate_mixture(source_names, weights)
        if len(datasets) != len(source_names):
            raise ValueError(
                "datasets and source_names must have the same length, got "
                f"{len(datasets)} and {len(source_names)}"
            )
        self.datasets = list(datasets)
        self.source_names = list(source_names)
        self.weights = [float(weight) for weight in weights]
        self.seed = seed
        self.cumulative_weights = list(itertools.accumulate(self.weights))
        self.cumulative_weights[-1] = 1.0

    @staticmethod
    def _distributed_worker() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = int(os.environ.get("RANK", "0"))
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        workers_per_rank = worker.num_workers if worker is not None else 1
        return (
            rank * workers_per_rank + worker_id,
            world_size * workers_per_rank,
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        global_worker, global_worker_count = self._distributed_worker()
        rng = random.Random(self.seed + global_worker * 1_000_003)
        iterators: list[_CyclingMapIterator | _CyclingIterableIterator | None] = []
        for source_index, (dataset, weight) in enumerate(
            zip(self.datasets, self.weights)
        ):
            if weight == 0:
                iterators.append(None)
            elif isinstance(dataset, IterableDataset):
                iterators.append(_CyclingIterableIterator(dataset))
            else:
                iterators.append(
                    _CyclingMapIterator(
                        dataset,
                        shard_index=global_worker,
                        shard_count=global_worker_count,
                        seed=self.seed
                        + global_worker * 1_000_003
                        + source_index * 10_007,
                    )
                )

        while True:
            source_index = bisect_left(self.cumulative_weights, rng.random())
            source_iterator = iterators[source_index]
            if source_iterator is None:
                continue
            sample = next(source_iterator)
            if not isinstance(sample, Mapping):
                raise TypeError(
                    f"Source {self.source_names[source_index]!r} returned "
                    f"{type(sample).__name__}, expected a mapping"
                )
            yield {
                **sample,
                "source": self.source_names[source_index],
            }


class WeightedMultiSourceDataModule(L.LightningDataModule):
    """Mix training samples from multiple LightningDataModules."""

    def __init__(
        self,
        sources: Sequence[L.LightningDataModule],
        source_names: Sequence[str],
        weights: Sequence[float],
        batch_size: int = 64,
        num_workers: int = 4,
        pin_memory: bool = True,
        target_sample_rate: int = 16_000,
        persistent_workers: bool = False,
        drop_last: bool = True,
        collate_mode: str = "pad",
        seed: int = 0,
        validation_source: str = "audioset",
        test_source: Optional[str] = None,
    ) -> None:
        super().__init__()
        validate_mixture(source_names, weights)
        if len(sources) != len(source_names):
            raise ValueError(
                "sources and source_names must have the same length, got "
                f"{len(sources)} and {len(source_names)}"
            )
        if validation_source not in source_names:
            raise ValueError(
                f"Unknown validation_source={validation_source!r}; "
                f"expected one of {list(source_names)}"
            )
        resolved_test_source = test_source or validation_source
        if resolved_test_source not in source_names:
            raise ValueError(
                f"Unknown test_source={resolved_test_source!r}; "
                f"expected one of {list(source_names)}"
            )
        for name, source in zip(source_names, sources):
            source_sample_rate = getattr(source, "target_sample_rate", None)
            if (
                source_sample_rate is not None
                and int(source_sample_rate) != target_sample_rate
            ):
                raise ValueError(
                    f"Source {name!r} uses {source_sample_rate} Hz, but the "
                    f"mixture target_sample_rate is {target_sample_rate} Hz"
                )

        self.sources = list(sources)
        self.source_names = list(source_names)
        self.weights = [float(weight) for weight in weights]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.target_sample_rate = target_sample_rate
        self.persistent_workers = persistent_workers
        self.drop_last = drop_last
        self.collate_mode = collate_mode
        self.seed = seed
        self.validation_source = validation_source
        self.test_source = resolved_test_source
        self.train_dataset: Optional[WeightedMixtureDataset] = None

    def _source(self, name: str) -> L.LightningDataModule:
        return self.sources[self.source_names.index(name)]

    def setup(self, stage: Optional[str] = None) -> None:
        for name, weight, source in zip(
            self.source_names,
            self.weights,
            self.sources,
        ):
            needed_for_training = stage in {"fit", None} and weight > 0
            needed_for_validation = (
                stage in {"fit", None} and name == self.validation_source
            )
            needed_for_test = stage in {"test", None} and name == self.test_source
            if needed_for_training or needed_for_validation or needed_for_test:
                source.setup(stage)
        if stage in {"fit", None}:
            train_datasets: list[Dataset[Any] | IterableDataset[Any]] = []
            active_names: list[str] = []
            active_weights: list[float] = []
            for name, weight, source in zip(
                self.source_names,
                self.weights,
                self.sources,
            ):
                if weight == 0:
                    continue
                dataset = getattr(source, "train_dataset", None)
                if not isinstance(dataset, (Dataset, IterableDataset)):
                    raise RuntimeError(
                        f"Source {name!r} did not initialize train_dataset"
                    )
                train_datasets.append(dataset)
                active_names.append(name)
                active_weights.append(weight)
            self.train_dataset = WeightedMixtureDataset(
                datasets=train_datasets,
                source_names=active_names,
                weights=active_weights,
                seed=self.seed,
            )
            log.info(
                "Training mixture ready: "
                + ", ".join(
                    f"{name}={weight:.4f}"
                    for name, weight in zip(self.source_names, self.weights)
                )
            )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Mixed train dataset is not initialized")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0 and self.persistent_workers,
            drop_last=self.drop_last,
            collate_fn=partial(collate_audio_batch, mode=self.collate_mode),
        )

    def _evaluation_dataloader(
        self,
        source_name: str,
        dataset_attribute: str,
    ) -> DataLoader:
        dataset = getattr(self._source(source_name), dataset_attribute, None)
        if not isinstance(dataset, (Dataset, IterableDataset)):
            raise RuntimeError(
                f"Source {source_name!r} did not initialize {dataset_attribute}"
            )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0 and self.persistent_workers,
            drop_last=False,
            collate_fn=partial(collate_audio_batch, mode=self.collate_mode),
        )

    def val_dataloader(self) -> DataLoader:
        return self._evaluation_dataloader(
            self.validation_source,
            "val_dataset",
        )

    def test_dataloader(self) -> DataLoader:
        return self._evaluation_dataloader(
            self.test_source,
            "test_dataset",
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        for source in self.sources:
            source.teardown(stage)
