from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import ParameterGrid

from src.hear.scoring import compute_event_scores
from src.hear.scoring import compute_scene_scores
from src.hear.scoring import predictions_to_events
from src.hear.scoring import score_mode
from src.hear.task_data import ConcatenatedArray
from src.hear.task_data import SplitArrays
from src.hear.task_data import combine_splits
from src.hear.task_data import data_splits_from_metadata

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeConfig:
    hidden_layers: int
    hidden_dim: int
    dropout: float
    lr: float
    patience: int
    max_epochs: int
    check_val_every_n_epoch: int
    batch_size: int
    initialization: str


@dataclass(frozen=True)
class ProbeProgress:
    task_name: str
    stage: str
    completed: int
    total: int | None
    detail: str


@dataclass(frozen=True)
class _RamSplit:
    embeddings: torch.Tensor
    targets: torch.Tensor

    @property
    def pinned(self) -> bool:
        return self.embeddings.is_pinned() and self.targets.is_pinned()


def _array_storage_bytes(values: Any) -> int:
    return int(np.prod(values.shape, dtype=np.int64)) * np.dtype(np.float32).itemsize


def _available_ram_bytes() -> int:
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError):
        return 0


def resolve_ram_cache_bytes(max_ram_cache_bytes: int) -> int:
    """Resolve zero to half of currently available physical RAM."""

    if max_ram_cache_bytes < 0:
        raise ValueError("max_ram_cache_bytes must be non-negative")
    if max_ram_cache_bytes:
        return max_ram_cache_bytes
    available = _available_ram_bytes()
    return available // 2 if available else 0


def _copy_array_to_tensor(values: Any, *, pin_memory: bool) -> torch.Tensor:
    destination = torch.empty(
        tuple(int(size) for size in values.shape),
        dtype=torch.float32,
        pin_memory=pin_memory,
    )
    destination_array = destination.numpy()
    if isinstance(values, ConcatenatedArray):
        offset = 0
        for array in values.arrays:
            end = offset + int(array.shape[0])
            np.copyto(
                destination_array[offset:end],
                np.asarray(array, dtype=np.float32),
            )
            offset = end
    else:
        np.copyto(destination_array, np.asarray(values, dtype=np.float32))
    return destination


def _materialize_probe_splits(
    train: SplitArrays,
    valid: SplitArrays,
    *,
    enabled: bool,
    max_ram_cache_bytes: int,
    pin_memory: bool,
) -> tuple[_RamSplit | None, _RamSplit | None, int]:
    if not enabled:
        return None, None, 0
    required_bytes = sum(
        _array_storage_bytes(values)
        for values in (
            train.embeddings,
            train.targets,
            valid.embeddings,
            valid.targets,
        )
    )
    cache_limit = resolve_ram_cache_bytes(max_ram_cache_bytes)
    if not cache_limit or required_bytes > cache_limit:
        log.warning(
            "Keeping HEAR probe arrays memory-mapped: %.2f GiB required, "
            "%.2f GiB RAM cache budget",
            required_bytes / 1024**3,
            cache_limit / 1024**3,
        )
        return None, None, required_bytes

    def materialize(selected: SplitArrays, *, pinned: bool) -> _RamSplit:
        return _RamSplit(
            embeddings=_copy_array_to_tensor(
                selected.embeddings,
                pin_memory=pinned,
            ),
            targets=_copy_array_to_tensor(
                selected.targets,
                pin_memory=pinned,
            ),
        )

    try:
        return (
            materialize(train, pinned=pin_memory),
            materialize(valid, pinned=pin_memory),
            required_bytes,
        )
    except RuntimeError:
        if not pin_memory:
            raise
        log.warning(
            "Could not pin the HEAR RAM cache; falling back to pageable memory",
            exc_info=True,
        )
        return (
            materialize(train, pinned=False),
            materialize(valid, pinned=False),
            required_bytes,
        )


class _RamBatcher:
    """Shuffle shared RAM tensors into reusable per-probe staging buffers."""

    def __init__(
        self,
        split: _RamSplit,
        *,
        batch_size: int,
        device: torch.device,
    ) -> None:
        self.split = split
        self.batch_size = batch_size
        self.device = device
        self.generator = torch.Generator().manual_seed(42)
        use_pinned_staging = device.type == "cuda" and split.pinned
        self.staging_slots = 2 if use_pinned_staging else 1
        self.embedding_buffer = torch.empty(
            (self.staging_slots, batch_size, split.embeddings.shape[1]),
            dtype=torch.float32,
            pin_memory=use_pinned_staging,
        )
        self.target_buffer = torch.empty(
            (self.staging_slots, batch_size, split.targets.shape[1]),
            dtype=torch.float32,
            pin_memory=use_pinned_staging,
        )
        self.non_blocking = use_pinned_staging
        self.copy_events: list[torch.cuda.Event | None] = [None] * self.staging_slots

    def __len__(self) -> int:
        return (self.split.embeddings.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        order = torch.randperm(
            self.split.embeddings.shape[0],
            generator=self.generator,
        )
        for batch_index, start in enumerate(range(0, len(order), self.batch_size)):
            slot = batch_index % self.staging_slots
            previous_copy = self.copy_events[slot]
            if previous_copy is not None:
                previous_copy.synchronize()
            indices = order[start : start + self.batch_size]
            count = len(indices)
            embeddings = self.embedding_buffer[slot, :count]
            targets = self.target_buffer[slot, :count]
            torch.index_select(self.split.embeddings, 0, indices, out=embeddings)
            torch.index_select(self.split.targets, 0, indices, out=targets)
            device_embeddings = embeddings.to(
                self.device,
                non_blocking=self.non_blocking,
            )
            device_targets = targets.to(self.device, non_blocking=self.non_blocking)
            if self.non_blocking:
                copy_complete = torch.cuda.Event()
                copy_complete.record(torch.cuda.current_stream(self.device))
                self.copy_events[slot] = copy_complete
            yield device_embeddings, device_targets


def _probe_memory_estimate_bytes(
    input_dim: int,
    output_dim: int,
    config: ProbeConfig,
    *,
    minimum_bytes: int,
) -> int:
    current_dim = input_dim
    parameter_count = 0
    activation_width = input_dim + output_dim
    for _ in range(config.hidden_layers):
        parameter_count += current_dim * config.hidden_dim + config.hidden_dim
        parameter_count += 2 * config.hidden_dim
        activation_width += 6 * config.hidden_dim
        current_dim = config.hidden_dim
    parameter_count += current_dim * output_dim + output_dim
    # Parameters, gradients, Adam moments, temporary kernels, and saved activations.
    estimated = parameter_count * 4 * 6 + config.batch_size * activation_width * 4 * 3
    return max(minimum_bytes, estimated)


def resolve_parallel_probe_workers(
    *,
    configurations: Sequence[ProbeConfig],
    input_dim: int,
    output_dim: int,
    device: torch.device,
    max_parallel: int,
    gpu_memory_reserve_bytes: int,
    min_gpu_memory_per_worker_bytes: int,
) -> int:
    """Choose grid concurrency from the current free CUDA-memory budget."""

    if max_parallel < 0:
        raise ValueError(f"max_parallel must be non-negative, got {max_parallel}")
    if gpu_memory_reserve_bytes < 0:
        raise ValueError("gpu_memory_reserve_bytes must be non-negative")
    if min_gpu_memory_per_worker_bytes <= 0:
        raise ValueError("min_gpu_memory_per_worker_bytes must be positive")
    if not configurations or device.type != "cuda":
        return 1

    try:
        free_memory, _ = torch.cuda.mem_get_info(device)
    except TypeError:
        with torch.cuda.device(device):
            free_memory, _ = torch.cuda.mem_get_info()
    largest_worker = max(
        _probe_memory_estimate_bytes(
            input_dim,
            output_dim,
            config,
            minimum_bytes=min_gpu_memory_per_worker_bytes,
        )
        for config in configurations
    )
    usable_memory = max(0, free_memory - gpu_memory_reserve_bytes)
    memory_limit = max(1, usable_memory // largest_worker)
    requested_limit = len(configurations) if max_parallel == 0 else max_parallel
    return max(1, min(len(configurations), requested_limit, memory_limit))


def validate_module_device(
    module: nn.Module,
    expected: torch.device,
    *,
    role: str,
) -> None:
    """Fail if an encoder or probe was not placed on its requested device."""

    try:
        actual = next(module.parameters()).device
    except StopIteration as error:
        raise RuntimeError(
            f"HEAR {role} has no parameters to place on a device"
        ) from error
    matches = actual.type == expected.type and (
        expected.index is None or actual.index == expected.index
    )
    if not matches:
        raise RuntimeError(
            f"HEAR {role} device mismatch: requested {expected}, got {actual}"
        )


def build_official_grid(
    grid_points: int = 8,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> list[ProbeConfig]:
    if not 1 <= grid_points <= 16:
        raise ValueError(
            "The official HEAR grid has 16 points; select between 1 and 16"
        )
    grid: dict[str, list[Any]] = {
        "hidden_layers": [1, 2],
        "hidden_dim": [1024],
        "dropout": [0.1],
        "lr": [3.2e-3, 1e-3, 3.2e-4, 1e-4],
        "patience": [20],
        "max_epochs": [500],
        "check_val_every_n_epoch": [3],
        "batch_size": [1024],
        "initialization": ["xavier_uniform", "xavier_normal"],
    }
    if metadata is not None:
        if metadata.get("task_name") == "dcase2016_task2":
            grid["check_val_every_n_epoch"] = [10]
        task_grid = metadata.get("evaluation_params", {}).get(
            "task_specific_param_grid", {}
        )
        unsupported = set(task_grid).difference(grid)
        if unsupported:
            raise ValueError(
                "Unsupported task-specific HEAR probe parameters: "
                f"{sorted(unsupported)}"
            )
        grid.update(task_grid)
    configurations = [
        ProbeConfig(
            hidden_layers=int(values["hidden_layers"]),
            hidden_dim=int(values["hidden_dim"]),
            dropout=float(values["dropout"]),
            lr=float(values["lr"]),
            patience=int(values["patience"]),
            max_epochs=int(values["max_epochs"]),
            check_val_every_n_epoch=int(values["check_val_every_n_epoch"]),
            batch_size=int(values["batch_size"]),
            initialization=str(values["initialization"]),
        )
        for values in ParameterGrid(grid)
    ]
    random.Random(42).shuffle(configurations)
    return configurations[:grid_points]


class _ArrayDataset(Dataset):
    def __init__(self, split: SplitArrays) -> None:
        self.embeddings = split.embeddings
        self.targets = split.targets

    def __len__(self) -> int:
        return self.embeddings.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.embeddings[index], dtype=torch.float32),
            torch.tensor(self.targets[index], dtype=torch.float32),
        )


class FullyConnectedProbe(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        prediction_type: str,
        config: ProbeConfig,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        last_activation = "linear"
        initialize = (
            nn.init.xavier_uniform_
            if config.initialization == "xavier_uniform"
            else nn.init.xavier_normal_
        )
        for _ in range(config.hidden_layers):
            linear = nn.Linear(current_dim, config.hidden_dim)
            initialize(linear.weight, gain=nn.init.calculate_gain(last_activation))
            layers.extend(
                [
                    linear,
                    nn.BatchNorm1d(config.hidden_dim),
                    nn.Dropout(config.dropout),
                    nn.ReLU(),
                ]
            )
            current_dim = config.hidden_dim
            last_activation = "relu"
        self.hidden = nn.Sequential(*layers)
        self.projection = nn.Linear(current_dim, output_dim)
        initialize(
            self.projection.weight,
            gain=nn.init.calculate_gain(last_activation),
        )
        self.prediction_type = prediction_type

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.projection(self.hidden(embeddings))

    def probabilities(self, embeddings: torch.Tensor) -> torch.Tensor:
        logits = self(embeddings)
        if self.prediction_type == "multilabel":
            return torch.sigmoid(logits)
        if self.prediction_type == "multiclass":
            return torch.softmax(logits, dim=-1)
        raise ValueError(f"Unknown HEAR prediction type {self.prediction_type!r}")


@dataclass
class _TrainingResult:
    state_dict: dict[str, torch.Tensor]
    validation_score: float
    epoch: int
    config: ProbeConfig
    postprocessing: dict[str, float]
    time_in_min: float


def _loss(
    logits: torch.Tensor, targets: torch.Tensor, prediction_type: str
) -> torch.Tensor:
    if prediction_type == "multilabel":
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if prediction_type == "multiclass":
        return nn.functional.cross_entropy(logits, targets.argmax(dim=1))
    raise ValueError(f"Unknown HEAR prediction type {prediction_type!r}")


@torch.inference_mode()
def _predict(
    model: FullyConnectedProbe,
    split: SplitArrays,
    *,
    batch_size: int,
    device: torch.device,
    ram_split: _RamSplit | None = None,
) -> tuple[np.ndarray, float]:
    model.eval()
    prediction_buffer = torch.empty(
        (split.embeddings.shape[0], model.projection.out_features),
        dtype=torch.float32,
        pin_memory=device.type == "cuda",
    )
    prediction_non_blocking = device.type == "cuda" and prediction_buffer.is_pinned()
    loss_total = torch.zeros((), device=device)
    count = 0
    if ram_split is None:
        pin_memory = device.type == "cuda"
        batches = DataLoader(
            _ArrayDataset(split),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin_memory,
        )
    else:
        pin_memory = ram_split.pinned
        batches = (
            (
                ram_split.embeddings[start : start + batch_size],
                ram_split.targets[start : start + batch_size],
            )
            for start in range(0, ram_split.embeddings.shape[0], batch_size)
        )
    non_blocking = device.type == "cuda" and pin_memory
    for embeddings_cpu, targets_cpu in batches:
        embeddings = embeddings_cpu.to(device, non_blocking=non_blocking)
        targets = targets_cpu.to(device, non_blocking=non_blocking)
        logits = model(embeddings)
        batch_loss = _loss(logits, targets, model.prediction_type)
        probabilities = (
            torch.sigmoid(logits)
            if model.prediction_type == "multilabel"
            else torch.softmax(logits, dim=-1)
        )
        prediction_buffer[count : count + embeddings.shape[0]].copy_(
            probabilities,
            non_blocking=prediction_non_blocking,
        )
        loss_total += batch_loss * embeddings.shape[0]
        count += embeddings.shape[0]
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    return prediction_buffer.numpy(), float(loss_total.cpu()) / count


def _target_events(
    target_events_by_split: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    split_names: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    combined: dict[str, list[dict[str, Any]]] = {}
    for split_name in split_names:
        for filename, events in target_events_by_split[split_name].items():
            if filename in combined:
                raise ValueError(f"Duplicate event target filename {filename!r}")
            combined[filename] = events
    return combined


def _score_predictions(
    *,
    metadata: Mapping[str, Any],
    label_to_idx: Mapping[str, int],
    split: SplitArrays,
    predictions: np.ndarray,
    target_events: Mapping[str, list[dict[str, Any]]] | None,
    postprocessing: Mapping[str, float] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    metric_names = list(metadata["evaluation"])
    if metadata["embedding_type"] == "scene":
        return compute_scene_scores(metric_names, predictions, split.targets), {}
    if split.timestamps_ms is None or target_events is None:
        raise ValueError("Event tasks require timestamps and original target events")
    grid = metadata.get("evaluation_params", {}).get(
        "event_postprocessing_grid",
        {"median_filter_ms": [250.0], "min_duration": [125.0, 250.0]},
    )
    configurations = (
        [dict(postprocessing)]
        if postprocessing is not None
        else [
            {key: float(value) for key, value in configuration.items()}
            for configuration in ParameterGrid(grid)
        ]
    )
    primary_metric = metric_names[0]
    mode = score_mode(primary_metric)
    candidates: list[tuple[float, dict[str, float], dict[str, float]]] = []
    idx_to_label = {index: label for label, index in label_to_idx.items()}
    for configuration in configurations:
        predicted_events = predictions_to_events(
            predictions,
            split.filenames,
            split.timestamps_ms,
            idx_to_label,
            **configuration,
        )
        scores = compute_event_scores(
            metric_names,
            predicted_events,
            target_events,
            label_to_idx,
        )
        primary = scores[primary_metric]
        ranking = -primary if mode == "min" else primary
        if np.isnan(ranking):
            ranking = -float("inf")
        candidates.append((ranking, scores, configuration))
    _, best_scores, best_configuration = max(candidates, key=lambda item: item[0])
    return best_scores, best_configuration


def _test_postprocessing(
    metadata: Mapping[str, Any],
    selected: Mapping[str, float],
) -> Mapping[str, float] | None:
    if metadata["embedding_type"] != "event":
        return None
    if selected:
        return selected
    if metadata.get("use_scoring_for_early_stopping", True):
        raise RuntimeError("Validation scoring did not select event post-processing")
    grid = metadata.get("evaluation_params", {}).get(
        "event_postprocessing_grid",
        {"median_filter_ms": [250.0], "min_duration": [125.0, 250.0]},
    )
    configurations = list(ParameterGrid(grid))
    if len(configurations) != 1:
        raise ValueError(
            "Event tasks that disable scoring-based early stopping must define "
            "exactly one post-processing configuration"
        )
    return {key: float(value) for key, value in configurations[0].items()}


def _train_probe(
    *,
    metadata: Mapping[str, Any],
    label_to_idx: Mapping[str, int],
    train: SplitArrays,
    valid: SplitArrays,
    valid_target_events: Mapping[str, list[dict[str, Any]]] | None,
    config: ProbeConfig,
    device: torch.device,
    progress_name: str,
    progress_detail: str,
    progress_callback: Callable[[ProbeProgress], None] | None = None,
    model: FullyConnectedProbe | None = None,
    train_ram: _RamSplit | None = None,
    valid_ram: _RamSplit | None = None,
) -> _TrainingResult:
    start = time.monotonic()
    if model is None:
        model = FullyConnectedProbe(
            train.embeddings.shape[1],
            train.targets.shape[1],
            str(metadata["prediction_type"]),
            config,
        )
    model = model.to(device)
    validate_module_device(model, device, role="probe")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    generator = torch.Generator().manual_seed(42)
    if train_ram is None:
        batches = DataLoader(
            _ArrayDataset(train),
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
            pin_memory=device.type == "cuda",
        )
    else:
        batches = _RamBatcher(
            train_ram,
            batch_size=config.batch_size,
            device=device,
        )
    primary_metric = str(metadata["evaluation"][0])
    mode = score_mode(primary_metric)
    use_score = bool(metadata.get("use_scoring_for_early_stopping", True))
    best_rank = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_score = float("nan")
    best_epoch = -1
    best_postprocessing: dict[str, float] = {}
    stale_checks = 0
    if progress_callback is not None:
        progress_callback(
            ProbeProgress(
                progress_name,
                "run",
                0,
                config.max_epochs,
                progress_detail,
            )
        )
    for epoch in range(config.max_epochs):
        model.train()
        total_batches = len(batches)
        if progress_callback is not None:
            progress_callback(
                ProbeProgress(
                    progress_name,
                    "training",
                    0,
                    total_batches,
                    f"{progress_detail} · epoch {epoch + 1}/{config.max_epochs}",
                )
            )
        for batch_index, (embeddings, targets) in enumerate(batches, start=1):
            non_blocking = device.type == "cuda"
            embeddings = embeddings.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(embeddings), targets, model.prediction_type)
            loss.backward()
            optimizer.step()
            progress_interval = max(1, total_batches // 20)
            if progress_callback is not None and (
                batch_index == total_batches or batch_index % progress_interval == 0
            ):
                progress_callback(
                    ProbeProgress(
                        progress_name,
                        "training",
                        batch_index,
                        total_batches,
                        f"{progress_detail} · epoch {epoch + 1}/{config.max_epochs}",
                    )
                )
        if (
            epoch + 1
        ) % config.check_val_every_n_epoch and epoch + 1 < config.max_epochs:
            if progress_callback is not None:
                progress_callback(
                    ProbeProgress(
                        progress_name,
                        "run",
                        epoch + 1,
                        config.max_epochs,
                        progress_detail,
                    )
                )
            continue
        if progress_callback is not None:
            progress_callback(
                ProbeProgress(
                    progress_name,
                    "validating",
                    0,
                    None,
                    f"{progress_detail} · epoch {epoch + 1}/{config.max_epochs}",
                )
            )
        predictions, validation_loss = _predict(
            model,
            valid,
            batch_size=config.batch_size,
            device=device,
            ram_split=valid_ram,
        )
        if use_score:
            scores, postprocessing = _score_predictions(
                metadata=metadata,
                label_to_idx=label_to_idx,
                split=valid,
                predictions=predictions,
                target_events=valid_target_events,
                postprocessing=None,
            )
            validation_score = scores[primary_metric]
            rank = -validation_score if mode == "min" else validation_score
        else:
            validation_score = validation_loss
            rank = -validation_loss
            postprocessing = {}
        if np.isnan(rank):
            rank = -float("inf")
        should_stop = False
        if best_state is None or rank > best_rank:
            best_rank = rank
            best_score = float(validation_score)
            best_epoch = epoch
            best_postprocessing = postprocessing
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_checks = 0
        else:
            stale_checks += 1
            should_stop = stale_checks >= config.patience
        if progress_callback is not None:
            if should_stop:
                stage = "run_complete"
                total = epoch + 1
                detail = (
                    f"{progress_detail} · early stopped at epoch "
                    f"{epoch + 1}/{config.max_epochs}"
                )
            else:
                stage = "run"
                total = config.max_epochs
                detail = progress_detail
            progress_callback(
                ProbeProgress(
                    progress_name,
                    stage,
                    epoch + 1,
                    total,
                    detail,
                )
            )
        if should_stop:
            break
    if best_state is None:
        raise RuntimeError("Probe training did not produce a validation checkpoint")
    return _TrainingResult(
        state_dict=best_state,
        validation_score=best_score,
        epoch=best_epoch,
        config=config,
        postprocessing=best_postprocessing,
        time_in_min=(time.monotonic() - start) / 60.0,
    )


def _train_probe_grid(
    *,
    metadata: Mapping[str, Any],
    label_to_idx: Mapping[str, int],
    train: SplitArrays,
    valid: SplitArrays,
    train_ram: _RamSplit | None,
    valid_ram: _RamSplit | None,
    valid_target_events: Mapping[str, list[dict[str, Any]]] | None,
    configurations: Sequence[ProbeConfig],
    device: torch.device,
    progress_callback: Callable[[ProbeProgress], None] | None,
    progress_name: str,
    max_parallel_probes: int,
    gpu_memory_reserve_bytes: int,
    min_gpu_memory_per_worker_bytes: int,
) -> tuple[list[_TrainingResult], int]:
    worker_count = resolve_parallel_probe_workers(
        configurations=configurations,
        input_dim=train.embeddings.shape[1],
        output_dim=train.targets.shape[1],
        device=device,
        max_parallel=max_parallel_probes,
        gpu_memory_reserve_bytes=gpu_memory_reserve_bytes,
        min_gpu_memory_per_worker_bytes=min_gpu_memory_per_worker_bytes,
    )
    callback_lock = threading.Lock()

    def report(event: ProbeProgress) -> None:
        if progress_callback is not None:
            with callback_lock:
                progress_callback(event)

    if worker_count == 1:
        candidates = []
        for config_index, config in enumerate(configurations, start=1):
            candidates.append(
                _train_probe(
                    metadata=metadata,
                    label_to_idx=label_to_idx,
                    train=train,
                    valid=valid,
                    valid_target_events=valid_target_events,
                    config=config,
                    device=device,
                    progress_callback=report,
                    progress_name=progress_name,
                    progress_detail=(
                        f"selection config {config_index}/{len(configurations)}"
                    ),
                    train_ram=train_ram,
                    valid_ram=valid_ram,
                )
            )
            report(
                ProbeProgress(
                    progress_name,
                    "configurations",
                    config_index,
                    len(configurations),
                    "hyperparameter grid · 1 worker",
                )
            )
        return candidates, worker_count

    # Construct CPU modules serially so initialization does not depend on thread
    # scheduling. Each training thread then owns one module and one CUDA stream.
    models = [
        FullyConnectedProbe(
            train.embeddings.shape[1],
            train.targets.shape[1],
            str(metadata["prediction_type"]),
            config,
        )
        for config in configurations
    ]
    candidates: list[_TrainingResult | None] = [None] * len(configurations)

    def train_one(config_index: int) -> tuple[int, _TrainingResult]:
        config = configurations[config_index]
        stream = torch.cuda.Stream(device=device)
        worker_progress_name = (
            f"{progress_name} · config {config_index + 1}/{len(configurations)}"
        )
        with torch.cuda.device(device), torch.cuda.stream(stream):
            result = _train_probe(
                metadata=metadata,
                label_to_idx=label_to_idx,
                train=train,
                valid=valid,
                valid_target_events=valid_target_events,
                config=config,
                device=device,
                progress_callback=report,
                progress_name=worker_progress_name,
                progress_detail=(
                    f"selection config {config_index + 1}/{len(configurations)}"
                ),
                model=models[config_index],
                train_ram=train_ram,
                valid_ram=valid_ram,
            )
        stream.synchronize()
        return config_index, result

    completed = 0
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="hear-probe",
    ) as executor:
        futures = [
            executor.submit(train_one, config_index)
            for config_index in range(len(configurations))
        ]
        for future in as_completed(futures):
            config_index, result = future.result()
            candidates[config_index] = result
            completed += 1
            report(
                ProbeProgress(
                    progress_name,
                    "configurations",
                    completed,
                    len(configurations),
                    f"hyperparameter grid · {worker_count} parallel workers",
                )
            )
    return [
        candidate for candidate in candidates if candidate is not None
    ], worker_count


def _json_hparams(config: ProbeConfig) -> dict[str, Any]:
    values = asdict(config)
    values.update(
        {
            "hidden_norm": "torch.nn.BatchNorm1d",
            "norm_after_activation": False,
            "embedding_norm": "torch.nn.Identity",
            "optim": "torch.optim.Adam",
        }
    )
    return values


def evaluate_task(
    *,
    metadata: Mapping[str, Any],
    label_to_idx: Mapping[str, int],
    splits: Mapping[str, SplitArrays],
    device: torch.device,
    probe_configs: Sequence[ProbeConfig] | None = None,
    target_events_by_split: Mapping[str, Mapping[str, list[dict[str, Any]]]]
    | None = None,
    test_prediction_path: Path | None = None,
    embedding_path: Path | None = None,
    progress_callback: Callable[[ProbeProgress], None] | None = None,
    progress_name: str | None = None,
    max_parallel_probes: int = 1,
    gpu_memory_reserve_bytes: int = 1024**3,
    min_gpu_memory_per_worker_bytes: int = 512 * 1024**2,
    load_data_in_memory: bool = False,
    max_ram_cache_bytes: int = 0,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Run HEAR validation selection, then evaluate each test fold exactly once."""

    torch.manual_seed(42)
    np.random.seed(42)
    configurations = list(probe_configs or build_official_grid())
    if not configurations:
        raise ValueError("At least one probe configuration is required")
    selected_progress_name = progress_name or str(metadata["task_name"])
    if progress_callback is not None:
        progress_callback(
            ProbeProgress(
                selected_progress_name,
                "preparing",
                0,
                None,
                "combining task splits",
            )
        )
    fold_splits = data_splits_from_metadata(metadata)
    first_fold = fold_splits[0]
    first_train = combine_splits(splits, first_fold["train"])
    first_valid = combine_splits(splits, first_fold["valid"])
    first_valid_events = (
        _target_events(target_events_by_split, first_fold["valid"])
        if target_events_by_split is not None
        else None
    )
    train_ram, valid_ram, ram_cache_bytes = _materialize_probe_splits(
        first_train,
        first_valid,
        enabled=load_data_in_memory,
        max_ram_cache_bytes=max_ram_cache_bytes,
        pin_memory=pin_memory and device.type == "cuda",
    )
    ram_cache_enabled = train_ram is not None and valid_ram is not None
    if progress_callback is not None and load_data_in_memory:
        detail = (
            f"loaded {ram_cache_bytes / 1024**3:.2f} GiB into "
            f"{'pinned ' if ram_cache_enabled and train_ram.pinned else ''}RAM"
            if ram_cache_enabled
            else (
                f"kept memory maps; {ram_cache_bytes / 1024**3:.2f} GiB "
                "exceeds RAM cache budget"
            )
        )
        progress_callback(
            ProbeProgress(selected_progress_name, "preparing", 1, 1, detail)
        )
    if progress_callback is not None:
        progress_callback(
            ProbeProgress(
                selected_progress_name,
                "configurations",
                0,
                len(configurations),
                "hyperparameter grid",
            )
        )
    candidates, parallel_probe_workers = _train_probe_grid(
        metadata=metadata,
        label_to_idx=label_to_idx,
        train=first_train,
        valid=first_valid,
        train_ram=train_ram,
        valid_ram=valid_ram,
        valid_target_events=first_valid_events,
        configurations=configurations,
        device=device,
        progress_callback=progress_callback,
        progress_name=selected_progress_name,
        max_parallel_probes=max_parallel_probes,
        gpu_memory_reserve_bytes=gpu_memory_reserve_bytes,
        min_gpu_memory_per_worker_bytes=min_gpu_memory_per_worker_bytes,
    )
    mode = (
        score_mode(str(metadata["evaluation"][0]))
        if metadata.get("use_scoring_for_early_stopping", True)
        else "min"
    )
    best = (
        max(candidates, key=lambda item: item.validation_score)
        if mode == "max"
        else min(candidates, key=lambda item: item.validation_score)
    )

    trained = [best]
    for fold_index, fold in enumerate(fold_splits[1:], start=2):
        trained.append(
            _train_probe(
                metadata=metadata,
                label_to_idx=label_to_idx,
                train=combine_splits(splits, fold["train"]),
                valid=combine_splits(splits, fold["valid"]),
                valid_target_events=(
                    _target_events(target_events_by_split, fold["valid"])
                    if target_events_by_split is not None
                    else None
                ),
                config=best.config,
                device=device,
                progress_callback=progress_callback,
                progress_name=selected_progress_name,
                progress_detail=f"fold {fold_index}/{len(fold_splits)}",
            )
        )

    test_results: dict[str, dict[str, float]] = {}
    for fold_index, (fold, training_result) in enumerate(
        zip(fold_splits, trained, strict=True),
        start=1,
    ):
        if progress_callback is not None:
            progress_callback(
                ProbeProgress(
                    selected_progress_name,
                    "testing",
                    fold_index - 1,
                    len(fold_splits),
                    f"fold {fold_index}/{len(fold_splits)}",
                )
            )
        test = combine_splits(splits, fold["test"])
        model = FullyConnectedProbe(
            test.embeddings.shape[1],
            test.targets.shape[1],
            str(metadata["prediction_type"]),
            training_result.config,
        ).to(device)
        validate_module_device(model, device, role="probe")
        model.load_state_dict(training_result.state_dict, strict=True)
        predictions, test_loss = _predict(
            model,
            test,
            batch_size=training_result.config.batch_size,
            device=device,
        )
        scores, _ = _score_predictions(
            metadata=metadata,
            label_to_idx=label_to_idx,
            split=test,
            predictions=predictions,
            target_events=(
                _target_events(target_events_by_split, fold["test"])
                if target_events_by_split is not None
                else None
            ),
            postprocessing=_test_postprocessing(
                metadata,
                training_result.postprocessing,
            ),
        )
        fold_name = "|".join(fold["test"])
        test_results[fold_name] = {
            "test_loss": test_loss,
            "test_score": scores[str(metadata["evaluation"][0])],
            **{f"test_{name}": value for name, value in scores.items()},
            "validation_score": training_result.validation_score,
            "epoch": training_result.epoch,
            "time_in_min": training_result.time_in_min,
        }
        if progress_callback is not None:
            progress_callback(
                ProbeProgress(
                    selected_progress_name,
                    "testing",
                    fold_index,
                    len(fold_splits),
                    f"fold {fold_index}/{len(fold_splits)}",
                )
            )

    if len(test_results) > 1:
        metric_names = sorted(
            set.intersection(*(set(values) for values in test_results.values()))
        )
        aggregate: dict[str, float] = {}
        for metric_name in metric_names:
            values = np.asarray(
                [fold[metric_name] for fold in test_results.values()],
                dtype=np.float64,
            )
            aggregate[f"{metric_name}_mean"] = float(np.mean(values))
            aggregate[f"{metric_name}_std"] = float(np.std(values, ddof=1))
        test_results["aggregated_scores"] = aggregate

    result: dict[str, Any] = {
        **test_results,
        "hparams": _json_hparams(best.config),
        "postprocessing": list(best.postprocessing.items()),
        "score_mode": mode,
        "embedding_path": "" if embedding_path is None else str(embedding_path),
        "parallel_probe_workers": parallel_probe_workers,
        "ram_cached_embeddings": ram_cache_enabled,
        "ram_cache_bytes": ram_cache_bytes if ram_cache_enabled else 0,
    }
    # Convenience alias for simple train/valid/test tasks.
    if list(test_results) == ["test"]:
        result["test"] = test_results["test"]
    if test_prediction_path is not None:
        test_prediction_path.parent.mkdir(parents=True, exist_ok=True)
        test_prediction_path.write_text(
            json.dumps(result, indent=2, allow_nan=True) + "\n"
        )
    if progress_callback is not None:
        progress_callback(
            ProbeProgress(selected_progress_name, "complete", 1, 1, "probe complete")
        )
    return result
