from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING

from rich.console import Console
from rich.progress import BarColumn
from rich.progress import DownloadColumn
from rich.progress import MofNCompleteColumn
from rich.progress import Progress
from rich.progress import SpinnerColumn
from rich.progress import TaskProgressColumn
from rich.progress import TextColumn
from rich.progress import TimeElapsedColumn
from rich.progress import TimeRemainingColumn
from rich.progress import TransferSpeedColumn

if TYPE_CHECKING:
    from src.hear.task_embeddings import EmbeddingProgress
    from src.hear.probe import ProbeProgress
    from src.hear.wandb_run import WandbDownloadProgress


class WandbDownloadProgressRenderer:
    """Render byte count, transfer speed, and ETA for every W&B run file."""

    def __init__(self, console: Console | None = None) -> None:
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            DownloadColumn(binary_units=True),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self.rows: dict[str, int] = {}

    def __enter__(self) -> WandbDownloadProgressRenderer:
        self.progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.progress.stop()

    def update(self, event: WandbDownloadProgress) -> None:
        row = self.rows.get(event.file_name)
        if row is None:
            row = self.progress.add_task(
                f"{event.file_name} ({event.stage})",
                total=event.total_bytes or None,
            )
            self.rows[event.file_name] = row
        self.progress.update(
            row,
            completed=event.completed_bytes,
            total=event.total_bytes or None,
            description=f"{event.file_name} ({event.stage})",
        )


class EmbeddingProgressRenderer:
    """Render one file-level progress bar per embedding task or component."""

    def __init__(self, console: Console | None = None) -> None:
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self.rows: dict[str, int] = {}

    def __enter__(self) -> EmbeddingProgressRenderer:
        self.progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.progress.stop()

    def update(self, event: EmbeddingProgress) -> None:
        row = self.rows.get(event.task_name)
        if row is None:
            row = self.progress.add_task(
                f"{event.task_name} ({event.stage})",
                total=event.total_files,
            )
            self.rows[event.task_name] = row
        self.progress.update(
            row,
            completed=event.completed_files,
            total=event.total_files,
            description=f"{event.task_name} ({event.stage})",
        )


class ProbeProgressRenderer:
    """Render activity throughout HEAR probe selection and testing."""

    def __init__(self, console: Console | None = None) -> None:
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}", markup=False),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self.rows: dict[tuple[str, str], int] = {}
        self.totals: dict[tuple[str, str], int | None] = {}
        self.completions: dict[tuple[str, str], int] = {}

    def __enter__(self) -> ProbeProgressRenderer:
        self.progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.progress.stop()

    def update(self, event: ProbeProgress) -> None:
        stage_label = {
            "run": "epochs",
            "run_complete": "epochs",
            "training": "epoch batches",
            "validating": "epoch validation",
        }.get(event.stage, event.stage)
        description = f"{event.task_name} probe {stage_label}"
        if event.detail and event.detail != f"probe {event.stage}":
            description = f"{description} · {event.detail}"
        if event.stage == "configurations":
            track = "configurations"
        elif event.stage in {"run", "run_complete"}:
            track = "run"
        else:
            track = "epoch"
        row_key = (event.task_name, track)
        row = self.rows.get(row_key)
        if row is not None:
            current_total = self.totals[row_key]
            current_completed = self.completions[row_key]
            if (current_total is None) != (
                event.total is None
            ) or event.completed < current_completed:
                self.progress.remove_task(row)
                row = None
        if row is None:
            row = self.progress.add_task(
                description,
                total=event.total,
            )
            self.rows[row_key] = row
        self.totals[row_key] = event.total
        self.completions[row_key] = event.completed
        self.progress.update(
            row,
            completed=event.completed,
            total=event.total,
            description=description,
        )
