"""Short, warmup-excluded throughput measurements using the real training loader."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import lightning as L
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.profilers import SimpleProfiler
import torch

from src.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class TrainingBenchmark(Callback):
    """Write per-rank input wait, peak memory, and global throughput to JSON.

    Input wait is the host time inside Lightning's DataLoader fetch operation,
    not GPU idle time: asynchronous GPU work may overlap it. Measure with a
    SimpleProfiler, no validation, and a fixed optimizer-step budget.
    """

    def __init__(
        self,
        report_path: str,
        warmup_steps: int = 100,
        stop_after_steps: int | None = None,
    ) -> None:
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be >= 1")
        if stop_after_steps is not None and stop_after_steps <= warmup_steps:
            raise ValueError("stop_after_steps must exceed warmup_steps")
        self.stop_after_steps = stop_after_steps
        self.report_path = Path(report_path)
        self.warmup_steps = warmup_steps
        self._started_at: float | None = None
        self._start_step = 0
        self._samples = 0
        self._fetch_offsets: dict[str, int] = {}

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if not isinstance(trainer.profiler, SimpleProfiler):
            raise ValueError(
                "TrainingBenchmark requires trainer.profiler=SimpleProfiler"
            )
        self._started_at = None
        self._start_step = trainer.global_step
        self._samples = 0
        self._fetch_offsets = {}

    @staticmethod
    def _synchronize(trainer: L.Trainer) -> None:
        if trainer.strategy.root_device.type == "cuda":
            torch.cuda.synchronize(trainer.strategy.root_device)

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if (
            self.stop_after_steps is not None
            and trainer.global_step >= self.stop_after_steps
        ):
            trainer.should_stop = True
        if self._started_at is not None:
            self._samples += int(batch["waveform"].shape[0])
            return
        if trainer.global_step - self._start_step < self.warmup_steps:
            return
        self._synchronize(trainer)
        trainer.strategy.barrier("benchmark-warmup")
        if trainer.strategy.root_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.strategy.root_device)
        self._start_step = trainer.global_step
        self._fetch_offsets = {
            name: len(durations)
            for name, durations in trainer.profiler.recorded_durations.items()
            if name.endswith(".train_dataloader_next")
        }
        self._started_at = time.perf_counter()

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._started_at is None or not self._samples:
            log.warning("No benchmark samples after warmup; increase trainer.max_steps")
            return
        self._synchronize(trainer)
        elapsed = time.perf_counter() - self._started_at
        fetch_seconds = sum(
            sum(durations[self._fetch_offsets.get(name, 0) :])
            for name, durations in trainer.profiler.recorded_durations.items()
            if name.endswith(".train_dataloader_next")
        )
        device = trainer.strategy.root_device
        peak_bytes = (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        )
        values = torch.tensor(
            [elapsed, self._samples, fetch_seconds, peak_bytes],
            dtype=torch.float64,
            device=device,
        )
        ranks = trainer.strategy.all_gather(values).reshape(-1, 4).cpu().tolist()
        if not trainer.is_global_zero:
            return
        elapsed = max(row[0] for row in ranks)
        samples = sum(row[1] for row in ranks)
        steps = trainer.global_step - self._start_step
        data = trainer.datamodule
        report = {
            "warmup_steps": self.warmup_steps,
            "measured_optimizer_steps": steps,
            "elapsed_seconds": elapsed,
            "global_samples": int(samples),
            "global_samples_per_second": samples / elapsed,
            "optimizer_steps_per_second": steps / elapsed,
            "world_size": trainer.world_size,
            "batch_size_per_gpu": getattr(data, "batch_size", None),
            "num_workers_per_gpu": getattr(data, "num_workers", None),
            "prefetch_factor": getattr(data, "prefetch_factor", None),
            "accumulate_grad_batches": trainer.accumulate_grad_batches,
            "precision": trainer.precision,
            "torch_version": torch.__version__,
            "lightning_version": L.__version__,
            "device": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device),
            "compile": pl_module.hparams.get("compile", False),
            "compile_options": dict(pl_module.hparams.get("compile_options") or {}),
            "ranks": [
                {
                    "rank": rank,
                    "elapsed_seconds": row[0],
                    "samples": int(row[1]),
                    "input_fetch_seconds": row[2],
                    "input_fetch_fraction": row[2] / row[0],
                    "peak_allocated_bytes": int(row[3]),
                }
                for rank, row in enumerate(ranks)
            ],
            "input_wait_note": "Host DataLoader fetch time; may overlap GPU work, not GPU idle time.",
        }
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(report, indent=2) + "\n")
        log.info(f"Training benchmark report: {self.report_path}")
