#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

import rootutils
from rich.console import Console
from rich.progress import BarColumn
from rich.progress import DownloadColumn
from rich.progress import Progress
from rich.progress import TextColumn
from rich.progress import TimeRemainingColumn
from rich.progress import TransferSpeedColumn
from rich.table import Table

project_root = rootutils.setup_root(
    __file__, indicator=".project-root", pythonpath=True
)

from src.hear.download import DownloadProgress  # noqa: E402
from src.hear.download import PinnedHearDownloader  # noqa: E402
from src.hear.registry import TASKS  # noqa: E402
from src.hear.registry import default_hear_root  # noqa: E402


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


class DownloadProgressRenderer:
    """Render one byte-level progress row for every requested HEAR task."""

    def __init__(self, console: Console, task_ids: Sequence[str]) -> None:
        self.progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            DownloadColumn(binary_units=True),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self.rows = {
            task_id: self.progress.add_task(
                f"{task_id} (queued)",
                total=TASKS[task_id].archive_size_bytes,
            )
            for task_id in task_ids
        }

    def __enter__(self) -> DownloadProgressRenderer:
        self.progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.progress.stop()

    def update(self, event: DownloadProgress) -> None:
        self.progress.update(
            self.rows[event.task_id],
            completed=event.completed_bytes,
            total=event.total_bytes,
            description=f"{event.task_id} ({event.stage})",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Download HEAR 2021.3 tasks from pinned Zenodo record 6332517.")
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--tasks", nargs="+", choices=tuple(TASKS))
    selection.add_argument(
        "--all",
        action="store_true",
        help="Download every registered HEAR task (roughly 103 GB of archives).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(project_root) / "data",
        help="Project data directory (HEAR/2021.3 is appended).",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep verified tar archives after extraction (uses extra disk space).",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=4,
        help="Maximum number of datasets downloaded concurrently (default: 4).",
    )
    return parser


def selected_task_ids(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(TASKS) if args.all else tuple(args.tasks)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    tasks = selected_task_ids(args)

    hear_root = default_hear_root(args.data_dir)
    hear_root.mkdir(parents=True, exist_ok=True)
    table = Table(title="Pinned HEAR 2021.3 download preflight")
    table.add_column("Task")
    table.add_column("Archive", justify="right")
    table.add_column("Peak estimate", justify="right")
    total_archive_bytes = 0
    for task_id in tasks:
        archive_bytes = sum(archive.size for archive in TASKS[task_id].archives)
        total_archive_bytes += archive_bytes
        table.add_row(
            task_id,
            f"{archive_bytes / 1024**3:.2f} GiB",
            f"{(archive_bytes * 2.25 + 2 * 1024**3) / 1024**3:.2f} GiB",
        )
    table.add_section()
    table.add_row(
        "TOTAL",
        f"{total_archive_bytes / 1024**3:.2f} GiB",
        f"{(total_archive_bytes * 2.25 + 2 * 1024**3) / 1024**3:.2f} GiB",
    )
    console = Console()
    console.print(table)
    console.print(
        f"Free space at {hear_root}: "
        f"{shutil.disk_usage(hear_root).free / 1024**3:.2f} GiB"
    )
    console.print(f"Parallel workers: {min(args.workers, len(tasks))}")
    with DownloadProgressRenderer(console, tasks) as progress:
        downloader = PinnedHearDownloader(
            hear_root,
            cleanup_archives=not args.keep_archives,
            progress_callback=progress.update,
        )
        paths = downloader.download_tasks(tasks, max_workers=args.workers)
    for task_id, path in paths.items():
        console.print(f"[green]Verified[/green] {task_id}: {path}")


if __name__ == "__main__":
    main()
