"""Lightning DDP strategy with fewer host-device synchronizations per step."""

from __future__ import annotations

from typing import Any

import lightning as L
from lightning.pytorch.strategies import DDPStrategy
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel


class LowSyncDDPStrategy(DDPStrategy):
    """Lightning's DDP with two per-step host syncs removed.

    - Lightning constructs DistributedDataParallel inside a fresh side stream. The
      AccumulateGrad nodes DDP creates then belong to that stream, and recent
      PyTorch synchronizes it with the backward stream for every gradient (and
      warns about the mismatch). The model is wrapped on the current stream.
    - Lightning broadcasts a SIGTERM flag and reads it with `.item()` after every
      training batch, a full device sync per step. It is checked every
      `sigterm_check_every_n_steps` batches instead; all ranks use the same batch
      counter, so the collective stays in lockstep.

    Communication, gradient buckets and numerics are unchanged.
    """

    def __init__(
        self, *args: Any, sigterm_check_every_n_steps: int = 50, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        if sigterm_check_every_n_steps < 1:
            raise ValueError("sigterm_check_every_n_steps must be >= 1")
        self.sigterm_check_every_n_steps = sigterm_check_every_n_steps

    def _setup_model(self, model: Module) -> DistributedDataParallel:
        device_ids = self.determine_ddp_device_ids()
        return DistributedDataParallel(
            module=model, device_ids=device_ids, **self._ddp_kwargs
        )

    def setup(self, trainer: L.Trainer) -> None:
        super().setup(trainer)
        epoch_loop = trainer.fit_loop.epoch_loop
        broadcast = epoch_loop._broadcast_sigterm_tensor
        every = self.sigterm_check_every_n_steps

        def throttled_broadcast() -> None:
            if epoch_loop.batch_progress.total.ready % every == 0:
                broadcast()

        epoch_loop._broadcast_sigterm_tensor = throttled_broadcast
