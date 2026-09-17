from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

import scripts.download_hear as download_cli
from scripts.download_hear import DownloadProgressRenderer
from scripts.download_hear import build_parser
from scripts.download_hear import selected_task_ids
from src.hear.download import DownloadProgress
from src.hear.download import PinnedHearDownloader
from src.hear.registry import HEAR_RECORD_ID
from src.hear.registry import HEAR_VERSION
from src.hear.registry import TASKS
from src.hear.registry import get_task


def test_download_cli_all_selects_every_registered_task() -> None:
    parser = build_parser()

    args = parser.parse_args(["--all"])

    assert selected_task_ids(args) == tuple(TASKS)


def test_download_cli_requires_exactly_one_task_selection() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--all", "--tasks", "gunshot_triangulation"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--all", "--workers", "0"])


def test_download_tasks_runs_datasets_in_parallel(tmp_path: Path) -> None:
    rendezvous = threading.Barrier(2)

    class RendezvousDownloader(PinnedHearDownloader):
        def download_task(self, task_id: str) -> Path:
            rendezvous.wait(timeout=1)
            return self.tasks_dir / task_id

    downloader = RendezvousDownloader(tmp_path)

    paths = downloader.download_tasks(
        ["gunshot_triangulation", "beijing_opera"],
        max_workers=2,
    )

    assert tuple(paths) == ("gunshot_triangulation", "beijing_opera")


def test_download_tasks_rejects_non_positive_worker_count(tmp_path: Path) -> None:
    downloader = PinnedHearDownloader(tmp_path)

    with pytest.raises(ValueError, match="max_workers"):
        downloader.download_tasks(["gunshot_triangulation"], max_workers=0)


def test_parallel_preflight_uses_combined_storage_estimate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoDownload(PinnedHearDownloader):
        def download_task(self, task_id: str) -> Path:
            raise AssertionError("workers must not start after a failed preflight")

    monkeypatch.setattr(
        "src.hear.download.shutil.disk_usage",
        lambda path: SimpleNamespace(free=90_000_000),
    )
    downloader = NoDownload(tmp_path, reserve_bytes=0)

    with pytest.raises(OSError, match="selected HEAR tasks"):
        downloader.download_tasks(
            ["gunshot_triangulation", "beijing_opera"],
            max_workers=2,
        )


def test_parallel_download_marks_failed_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[DownloadProgress] = []

    class FailingDownloader(PinnedHearDownloader):
        def download_task(self, task_id: str) -> Path:
            task = get_task(task_id)
            self._report_progress(task, 123, "downloading")  # noqa: SLF001
            raise RuntimeError("network failed")

    monkeypatch.setattr(
        "src.hear.download.shutil.disk_usage",
        lambda path: SimpleNamespace(free=10**12),
    )
    downloader = FailingDownloader(
        tmp_path,
        reserve_bytes=0,
        progress_callback=events.append,
    )

    with pytest.raises(RuntimeError, match="network failed"):
        downloader.download_tasks(["gunshot_triangulation"], max_workers=1)

    assert events[-1].stage == "failed"
    assert events[-1].completed_bytes == 123


def test_parallel_download_fails_fast_without_starting_remaining_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_started = threading.Event()
    remaining_started = threading.Event()

    class FailFastDownloader(PinnedHearDownloader):
        def download_task(self, task_id: str) -> Path:
            if task_id == "gunshot_triangulation":
                first_started.set()
                assert self._cancel_event.wait(timeout=1)  # noqa: SLF001
                self._raise_if_cancelled()  # noqa: SLF001
            if task_id == "beijing_opera":
                assert first_started.wait(timeout=1)
                raise RuntimeError("network failed")
            remaining_started.set()
            return self.tasks_dir / task_id

    monkeypatch.setattr(
        "src.hear.download.shutil.disk_usage",
        lambda path: SimpleNamespace(free=10**12),
    )
    downloader = FailFastDownloader(tmp_path, reserve_bytes=0)

    with pytest.raises(RuntimeError, match="network failed"):
        downloader.download_tasks(
            ["gunshot_triangulation", "beijing_opera", "crema_d"],
            max_workers=2,
        )

    assert not remaining_started.is_set()


def test_streaming_download_reports_transferred_bytes(tmp_path: Path) -> None:
    payload = b"hear-progress"

    class Response(io.BytesIO):
        status = 200
        headers: dict[str, str] = {}

        def geturl(self) -> str:
            return "https://zenodo.org/api/records/6332517/files/test.tar.gz/content"

    class Opener:
        def open(self, request):  # noqa: ANN001
            return Response(payload)

    downloader = PinnedHearDownloader(tmp_path)
    downloader.opener = Opener()
    transferred: list[int] = []
    destination = tmp_path / "test.tar.gz"

    downloader._download_file(  # noqa: SLF001 - exercise the streaming seam.
        "https://zenodo.org/api/records/6332517/files/test.tar.gz/content",
        destination,
        len(payload),
        progress_callback=transferred.append,
    )

    assert destination.read_bytes() == payload
    assert transferred == [0, len(payload)]


def test_verified_dataset_reports_complete_progress(tmp_path: Path) -> None:
    task = get_task("gunshot_triangulation")
    task_path = tmp_path / "tasks" / task.task_id
    task_path.mkdir(parents=True)
    (task_path / "task_metadata.json").write_text("{}\n")
    manifest_path = tmp_path / "manifests" / f"{task.task_id}.complete.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "provider": "zenodo",
                "record_id": HEAR_RECORD_ID,
                "version": HEAR_VERSION,
                "expected_sample_rate": 48_000,
                "task_id": task.task_id,
                "task_path": f"tasks/{task.task_id}",
                "components": [],
                "archives": [
                    {
                        "filename": archive.filename,
                        "size": archive.size,
                        "md5": archive.md5,
                    }
                    for archive in task.archives
                ],
            }
        )
    )
    events: list[DownloadProgress] = []
    downloader = PinnedHearDownloader(tmp_path, progress_callback=events.append)

    assert downloader.download_task(task.task_id) == task_path.resolve()
    assert events[-1] == DownloadProgress(
        task_id=task.task_id,
        completed_bytes=task.archive_size_bytes,
        total_bytes=task.archive_size_bytes,
        stage="complete",
    )


def test_progress_renderer_displays_one_row_per_dataset() -> None:
    stream = io.StringIO()
    renderer = DownloadProgressRenderer(
        Console(file=stream, force_terminal=False, width=160),
        ["gunshot_triangulation", "beijing_opera"],
    )

    with renderer:
        renderer.update(
            DownloadProgress(
                task_id="gunshot_triangulation",
                completed_bytes=10,
                total_bytes=10,
                stage="complete",
            )
        )
        renderer.update(
            DownloadProgress(
                task_id="beijing_opera",
                completed_bytes=5,
                total_bytes=10,
                stage="downloading",
            )
        )

    output = stream.getvalue()
    assert "gunshot_triangulation" in output
    assert "beijing_opera" in output
    assert "complete" in output
    assert "downloading" in output


def test_cli_passes_worker_limit_to_parallel_downloader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}

    class FakeDownloader:
        def __init__(self, root: Path, **kwargs: object) -> None:
            calls["root"] = root
            calls["progress_callback"] = kwargs["progress_callback"]

        def download_tasks(
            self,
            task_ids: tuple[str, ...],
            *,
            max_workers: int,
        ) -> dict[str, Path]:
            calls["task_ids"] = task_ids
            calls["max_workers"] = max_workers
            callback = calls["progress_callback"]
            assert callable(callback)
            for task_id in task_ids:
                total = TASKS[task_id].archive_size_bytes
                callback(DownloadProgress(task_id, total, total, "complete"))
            return {task_id: tmp_path / "tasks" / task_id for task_id in task_ids}

    monkeypatch.setattr(download_cli, "PinnedHearDownloader", FakeDownloader)

    download_cli.main(
        [
            "--tasks",
            "gunshot_triangulation",
            "beijing_opera",
            "--workers",
            "2",
            "--data-dir",
            str(tmp_path),
        ]
    )

    assert calls["task_ids"] == (
        "gunshot_triangulation",
        "beijing_opera",
    )
    assert calls["max_workers"] == 2
