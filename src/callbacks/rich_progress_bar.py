from collections import deque
from datetime import timedelta
from math import isfinite
from time import monotonic
from typing import Any

from lightning import LightningModule
from lightning import Trainer
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.callbacks.progress.tqdm_progress import Tqdm
from rich.progress import ProgressColumn
from rich.progress import Task
from rich.text import Text


class TrainingRateEstimator:
    """Run-level steps/s and ETA that ignore start-up and validation pauses.

    Elapsed time since the start is a poor basis: compilation and autotuning
    make the first steps take minutes, and validation stops training. Training
    time therefore only advances between training batches, and throughput is
    measured over its last ``window_seconds``, which start-up leaves within
    minutes. Each pause from a validation start to the next training batch
    (validation, checkpointing, data-loader restart) is timed, and the mean
    pause is added back once per validation still to come, at the step interval
    observed between validations.
    """

    def __init__(self, window_seconds: float = 120.0, min_window_steps: int = 10):
        self.window_seconds = float(window_seconds)
        self.min_window_steps = int(min_window_steps)
        self.reset(step=0, now=0.0)

    def reset(self, step: int, now: float) -> None:
        self._initial_step = int(step)
        self._train_clock = 0.0
        self._last_tick = now
        self._samples: deque[tuple[float, int]] = deque([(0.0, int(step))])
        self._pause_started: float | None = None
        self._pauses: list[float] = []
        self._validation_steps: list[int] = []

    def on_train_batch_start(self, now: float) -> None:
        if self._pause_started is not None:
            self._pauses.append(now - self._pause_started)
            self._pause_started = None
            self._last_tick = now

    def on_train_batch_end(self, step: int, now: float) -> None:
        self._train_clock += now - self._last_tick
        self._last_tick = now
        self._samples.append((self._train_clock, int(step)))
        cutoff = self._train_clock - self.window_seconds
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def on_validation_start(self, step: int, now: float) -> None:
        if self._pause_started is not None:
            return
        self._train_clock += now - self._last_tick
        self._last_tick = now
        self._pause_started = now
        if not self._validation_steps or step > self._validation_steps[-1]:
            self._validation_steps.append(int(step))

    def steps_per_second(self) -> float | None:
        first_clock, first_step = self._samples[0]
        last_clock, last_step = self._samples[-1]
        steps = last_step - first_step
        seconds = last_clock - first_clock
        if steps < self.min_window_steps or seconds <= 0:
            return None
        return steps / seconds

    def eta_seconds(self, current_step: int, total_steps: int) -> float | None:
        rate = self.steps_per_second()
        if rate is None:
            return None
        remaining = max(0, total_steps - current_step)
        seconds = remaining / rate
        interval = self._validation_interval()
        if self._pauses and interval:
            seconds += remaining / interval * (sum(self._pauses) / len(self._pauses))
        return seconds

    def _validation_interval(self) -> int | None:
        steps = self._validation_steps
        if len(steps) >= 2:
            return steps[-1] - steps[-2]
        if steps and steps[0] > self._initial_step:
            return steps[0] - self._initial_step
        return None


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-:--:--"
    return str(timedelta(seconds=int(seconds)))


def format_training_progress(
    *,
    current_step: int,
    total_target_steps: int,
    eta_seconds: float | None,
) -> str:
    """Format global step progress and the run ETA."""
    return (
        f"{current_step}/{total_target_steps} steps • "
        f"ETA {_format_duration(eta_seconds)}"
    )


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


class _TrainingRateHooks:
    """Feed a TrainingRateEstimator from the progress-bar callback hooks."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.rate_estimator = TrainingRateEstimator()
        self._training_started = False

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.rate_estimator.reset(step=trainer.global_step, now=monotonic())
        self._training_started = True
        super().on_train_start(trainer, pl_module)

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self.rate_estimator.on_train_batch_start(now=monotonic())
        super().on_train_batch_start(trainer, pl_module, batch, batch_idx)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.rate_estimator.on_train_batch_end(
            step=trainer.global_step, now=monotonic()
        )
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._training_started and not trainer.sanity_checking:
            self.rate_estimator.on_validation_start(
                step=trainer.global_step, now=monotonic()
            )
        super().on_validation_start(trainer, pl_module)

    def _run_eta_seconds(self, trainer: Trainer) -> tuple[int, float | None] | None:
        total_target_steps = _resolve_total_target_steps(trainer)
        if total_target_steps is None or not self._training_started:
            return None
        eta = self.rate_estimator.eta_seconds(trainer.global_step, total_target_steps)
        return total_target_steps, eta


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

        progress = callback._run_eta_seconds(self._trainer)
        if progress is None:
            return Text("")
        total_target_steps, eta = progress
        text = format_training_progress(
            current_step=self._trainer.global_step,
            total_target_steps=total_target_steps,
            eta_seconds=eta,
        )
        return Text(text, style=callback.theme.time)


class TargetStepsRichProgressBar(_TrainingRateHooks, RichProgressBar):
    """Rich progress bar with global training-step progress."""

    def configure_columns(self, trainer: Trainer) -> list[ProgressColumn]:
        columns = super().configure_columns(trainer)
        columns.append(_TrainingProgressColumn(self, trainer))
        return columns

    def get_metrics(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> dict[str, int | str | float | dict[str, float]]:
        metrics = super().get_metrics(trainer, pl_module)
        metrics.update(getattr(pl_module, "progress_bar_scalars", {}))
        return metrics


class TargetStepsTQDMProgressBar(_TrainingRateHooks, TQDMProgressBar):
    """TQDM progress bar with global training steps and run-level ETA."""

    # Lightning's training bar shows the epoch-average rate and an epoch ETA
    # derived from it; start-up and validation inflate both. Drop them and
    # show the estimator's steps/s and run ETA in the postfix instead.
    TRAIN_BAR_FORMAT = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]"

    def init_train_tqdm(self) -> Tqdm:
        bar = super().init_train_tqdm()
        bar.bar_format = self.TRAIN_BAR_FORMAT
        return bar

    def get_metrics(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> dict[str, int | str | float | dict[str, float]]:
        metrics = super().get_metrics(trainer, pl_module)
        metrics.update(getattr(pl_module, "progress_bar_scalars", {}))
        progress = self._run_eta_seconds(trainer)
        if progress is None:
            return metrics
        total_target_steps, eta = progress
        rate = self.rate_estimator.steps_per_second()
        run_metrics: dict[str, int | str | float | dict[str, float]] = {
            "steps": f"{trainer.global_step}/{total_target_steps}",
            "steps/s": "-" if rate is None else f"{rate:.2f}",
            "ETA": _format_duration(eta),
        }
        # First, so a narrow terminal truncates the loss metrics instead.
        return {**run_metrics, **metrics}
