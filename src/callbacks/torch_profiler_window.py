"""Record a short torch.profiler trace of real training steps after warmup."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import warnings

import lightning as L
from lightning.pytorch.callbacks import Callback
import torch

from src.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class TorchProfilerWindow(Callback):
    """Profile CPU and CUDA activity for `num_steps` optimizer steps on rank 0.

    Starts at `start_step` (after compilation and loader warmup) and writes a
    Chrome trace plus a kernel summary next to `trace_path`.
    """

    def __init__(
        self,
        trace_path: str,
        start_step: int = 250,
        num_steps: int = 5,
        record_syncs: bool = False,
    ) -> None:
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        self.trace_path = Path(trace_path)
        self.start_step = start_step
        self.num_steps = num_steps
        # Also log the Python file:line of every host-device synchronization.
        self.record_syncs = record_syncs
        self._sync_catcher: warnings.catch_warnings | None = None
        self._sync_records: list[warnings.WarningMessage] = []
        self._profiler: torch.profiler.profile | None = None
        self._done = False

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self._done or self._profiler is not None or not trainer.is_global_zero:
            return
        if trainer.global_step < self.start_step:
            return
        torch.cuda.synchronize()
        self._profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )
        self._profiler.__enter__()
        self._first_step = trainer.global_step
        if self.record_syncs:
            self._sync_catcher = warnings.catch_warnings(record=True)
            self._sync_records = self._sync_catcher.__enter__()
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self._profiler is None:
            return
        if trainer.global_step - self._first_step < self.num_steps:
            return
        if self._sync_catcher is not None:
            torch.cuda.set_sync_debug_mode(0)
            self._sync_catcher.__exit__(None, None, None)
            syncs = Counter(
                f"{w.filename}:{w.lineno}: {w.message}"
                for w in self._sync_records
                if "synchroniz" in str(w.message)
            )
            self.trace_path.with_suffix(".syncs.txt").write_text(
                "".join(f"{n:4d}  {where}\n" for where, n in syncs.most_common())
            )
            self._sync_catcher = None
        torch.cuda.synchronize()
        self._profiler.__exit__(None, None, None)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._profiler.export_chrome_trace(str(self.trace_path))
        table = self._profiler.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=60
        )
        self.trace_path.with_suffix(".txt").write_text(table)
        log.info(f"Profiler trace for {self.num_steps} steps: {self.trace_path}")
        self._profiler = None
        self._done = True
