from __future__ import annotations

import time
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback


class ThroughputCallback(Callback):
    """Log optimizer-step and global sample throughput during training.

    Also logs the host time spent between batches, which is mostly waiting for
    the DataLoader. It stays near zero while the GPU limits the step rate and
    grows when input loading does; it costs two clock reads per batch.
    """

    def __init__(
        self, batch_size_key: str = "waveform", every_n_steps: int | None = None
    ) -> None:
        super().__init__()
        if every_n_steps is not None and every_n_steps <= 0:
            raise ValueError("every_n_steps must be > 0")
        self.batch_size_key = batch_size_key
        self.every_n_steps = every_n_steps
        self._last_step = 0
        self._last_time: float | None = None
        self._samples_since_last_log = 0
        self._wait_seconds = 0.0
        self._last_batch_end: float | None = None

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._last_step = int(trainer.global_step)
        self._last_time = None
        self._samples_since_last_log = 0
        self._wait_seconds = 0.0
        self._last_batch_end = None

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self._last_batch_end is not None:
            # Fetching this batch (and moving it to the device) since the last.
            self._wait_seconds += time.perf_counter() - self._last_batch_end
        if self._last_time is None:
            self._synchronize(trainer)
            self._last_time = time.perf_counter()
            self._wait_seconds = 0.0

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._samples_since_last_log += self._batch_size(batch)
        self._log_window(trainer, pl_module)
        # After any logging synchronization, which is not input wait.
        self._last_batch_end = time.perf_counter()

    def _log_window(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        current_step = int(trainer.global_step)
        if current_step <= self._last_step or not self._should_log(
            trainer, current_step
        ):
            return

        self._synchronize(trainer)
        now = time.perf_counter()
        if self._last_time is None:
            self._last_time = now
            self._last_step = current_step
            self._samples_since_last_log = 0
            self._wait_seconds = 0.0
            return

        elapsed = now - self._last_time
        if elapsed <= 0:
            return

        steps = current_step - self._last_step
        global_samples = self._samples_since_last_log * int(trainer.world_size)
        pl_module.log(
            "throughput/steps_per_sec",
            steps / elapsed,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            rank_zero_only=True,
        )
        pl_module.log(
            "throughput/samples_per_sec",
            global_samples / elapsed,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            rank_zero_only=True,
        )
        pl_module.log(
            "throughput/data_wait_ms",
            1000 * self._wait_seconds / steps,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            rank_zero_only=True,
        )
        pl_module.log(
            "throughput/data_wait_fraction",
            self._wait_seconds / elapsed,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
            rank_zero_only=True,
        )

        self._last_step = current_step
        self._last_time = now
        self._samples_since_last_log = 0
        self._wait_seconds = 0.0

    def on_validation_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        # Validation can be much longer than a throughput window. Drop a partial
        # window so validation time is not attributed to the next training step.
        self._last_step = int(trainer.global_step)
        self._last_time = None
        self._samples_since_last_log = 0
        self._wait_seconds = 0.0
        self._last_batch_end = None

    def _should_log(self, trainer: L.Trainer, current_step: int) -> bool:
        interval = self.every_n_steps or int(trainer.log_every_n_steps)
        return interval > 0 and current_step % interval == 0

    def _batch_size(self, batch: Any) -> int:
        if not isinstance(batch, dict) or self.batch_size_key not in batch:
            raise TypeError(
                "ThroughputCallback expected a mapping batch containing "
                f"'{self.batch_size_key}'."
            )

        values = batch[self.batch_size_key]
        if isinstance(values, torch.Tensor):
            if values.ndim == 0:
                raise ValueError(
                    f"Batch value '{self.batch_size_key}' must have a batch dimension."
                )
            return int(values.shape[0])
        if hasattr(values, "__len__"):
            return len(values)
        raise TypeError(
            f"Batch value '{self.batch_size_key}' must be a tensor or sized object."
        )

    @staticmethod
    def _synchronize(trainer: L.Trainer) -> None:
        if trainer.strategy.root_device.type == "cuda":
            torch.cuda.synchronize(trainer.strategy.root_device)
