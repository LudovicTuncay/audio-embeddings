from datetime import timedelta
from math import isfinite
from time import monotonic
from typing import Any

from lightning import LightningModule
from lightning import Trainer
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks import TQDMProgressBar
from rich.progress import ProgressColumn
from rich.progress import Task
from rich.text import Text


def format_training_progress(
    *,
    current_step: int,
    total_target_steps: int,
    initial_step: int,
    elapsed_seconds: float,
) -> str:
    """Format global step progress and an ETA for the current training run."""
    eta = _format_eta(
        current_step=current_step,
        total_target_steps=total_target_steps,
        initial_step=initial_step,
        elapsed_seconds=elapsed_seconds,
    )
    return f"{current_step}/{total_target_steps} steps • ETA {eta}"


def _format_eta(
    *,
    current_step: int,
    total_target_steps: int,
    initial_step: int,
    elapsed_seconds: float,
) -> str:
    steps_completed = current_step - initial_step
    remaining_steps = max(0, total_target_steps - current_step)

    if steps_completed <= 0:
        return "-:--:--"

    remaining_seconds = elapsed_seconds * remaining_steps / steps_completed
    return str(timedelta(seconds=int(remaining_seconds)))


def _progress_metrics(
    *,
    trainer: Trainer,
    initial_step: int,
    training_started_at: float | None,
) -> tuple[str, str] | None:
    total_target_steps = _resolve_total_target_steps(trainer)
    if total_target_steps is None or training_started_at is None:
        return None

    elapsed_seconds = max(0.0, monotonic() - training_started_at)
    eta = _format_eta(
        current_step=trainer.global_step,
        total_target_steps=total_target_steps,
        initial_step=initial_step,
        elapsed_seconds=elapsed_seconds,
    )

    return f"{trainer.global_step}/{total_target_steps}", eta


def _resolve_total_target_steps(trainer: Trainer) -> int | None:
    max_steps = trainer.max_steps
    if isinstance(max_steps, (int, float)) and isfinite(max_steps) and max_steps > 0:
        return int(max_steps)

    estimated_steps = trainer.estimated_stepping_batches
    if (
        isinstance(estimated_steps, (int, float))
        and isfinite(estimated_steps)
        and estimated_steps > 0
    ):
        return int(estimated_steps)
    return None


class _TrainingProgressColumn(ProgressColumn):
    max_refresh = 0.5

    def __init__(
        self,
        callback: "TargetStepsRichProgressBar",
        trainer: Trainer,
    ) -> None:
        super().__init__()
        self._callback = callback
        self._trainer = trainer

    def render(self, task: Task) -> Text:
        callback = self._callback
        if task.id != callback.train_progress_bar_id:
            return Text("")

        total_target_steps = _resolve_total_target_steps(self._trainer)
        if total_target_steps is None or callback._training_started_at is None:
            return Text("")

        elapsed_seconds = max(0.0, monotonic() - callback._training_started_at)
        progress = format_training_progress(
            current_step=self._trainer.global_step,
            total_target_steps=total_target_steps,
            initial_step=callback._initial_global_step,
            elapsed_seconds=elapsed_seconds,
        )
        return Text(progress, style=callback.theme.time)


class TargetStepsRichProgressBar(RichProgressBar):
    """Rich progress bar with global training-step progress."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._training_started_at: float | None = None
        self._initial_global_step = 0

    def configure_columns(self, trainer: Trainer) -> list[ProgressColumn]:
        columns = super().configure_columns(trainer)
        columns.append(_TrainingProgressColumn(self, trainer))
        return columns

    def on_train_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        self._initial_global_step = trainer.global_step
        self._training_started_at = monotonic()
        super().on_train_start(trainer, pl_module)


class TargetStepsTQDMProgressBar(TQDMProgressBar):
    """TQDM progress bar with global training steps and run-level ETA."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._training_started_at: float | None = None
        self._initial_global_step = 0

    def on_train_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        self._initial_global_step = trainer.global_step
        self._training_started_at = monotonic()
        super().on_train_start(trainer, pl_module)

    def get_metrics(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> dict[str, int | str | float | dict[str, float]]:
        metrics = super().get_metrics(trainer, pl_module)
        progress = _progress_metrics(
            trainer=trainer,
            initial_step=self._initial_global_step,
            training_started_at=self._training_started_at,
        )
        if progress is not None:
            metrics["steps"] = progress[0]
            metrics["ETA"] = progress[1]
        return metrics
