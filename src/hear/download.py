from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tarfile
import threading
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlparse

from src.hear.registry import ArchiveSpec
from src.hear.registry import ARCHIVE_ALLOWLIST
from src.hear.registry import HEAR_LICENSE
from src.hear.registry import HEAR_RECORD_API_URL
from src.hear.registry import HEAR_RECORD_ID
from src.hear.registry import HEAR_RECORD_URL
from src.hear.registry import HEAR_VERSION
from src.hear.registry import TaskSpec
from src.hear.registry import get_task

log = logging.getLogger(__name__)

DownloadStage = Literal[
    "queued",
    "downloading",
    "verifying",
    "extracting",
    "complete",
    "failed",
]


@dataclass(frozen=True)
class DownloadProgress:
    task_id: str
    completed_bytes: int
    total_bytes: int
    stage: DownloadStage


class DownloadCancelledError(RuntimeError):
    """Raised inside a worker when another parallel HEAR download fails."""


def _content_range_start(value: str | None) -> int | None:
    if value is None:
        return None
    match = re.fullmatch(r"bytes ([0-9]+)-[0-9]+/[0-9*]+", value.strip())
    return int(match.group(1)) if match else None


def _record_id_in_url(url: str) -> int | None:
    parts = [part for part in urlparse(url).path.split("/") if part]
    for index, part in enumerate(parts[:-1]):
        if part == "records" and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return None


def validate_record_metadata(
    record: Mapping[str, Any],
    *,
    required_archives: Iterable[ArchiveSpec],
) -> dict[str, str]:
    record_id = int(record.get("id", -1))
    if record_id != HEAR_RECORD_ID:
        raise ValueError(f"Expected Zenodo record id {HEAR_RECORD_ID}, got {record_id}")
    metadata = record.get("metadata")
    version = metadata.get("version") if isinstance(metadata, Mapping) else None
    if version != HEAR_VERSION:
        raise ValueError(
            f"Expected HEAR dataset version {HEAR_VERSION}, got {version!r}"
        )

    file_entries = [
        file_metadata
        for file_metadata in record.get("files", [])
        if isinstance(file_metadata, Mapping)
    ]
    files = {
        str(file_metadata.get("key")): file_metadata for file_metadata in file_entries
    }
    if len(files) != len(file_entries):
        raise ValueError("Zenodo record contains duplicate file names")
    license_name, license_size, license_md5 = HEAR_LICENSE
    complete_allowlist = {
        **ARCHIVE_ALLOWLIST,
        license_name: ArchiveSpec(license_name, license_size, license_md5),
    }
    for filename, file_metadata in files.items():
        if filename not in complete_allowlist:
            raise ValueError(
                f"Zenodo record {HEAR_RECORD_ID} returned non-allowlisted file "
                f"{filename!r}"
            )
        allowed = complete_allowlist[filename]
        if int(file_metadata.get("size", -1)) != allowed.size:
            raise ValueError(f"Unexpected size for {filename}")
        if str(file_metadata.get("checksum", "")) != f"md5:{allowed.md5}":
            raise ValueError(f"Unexpected checksum for {filename}")
    urls: dict[str, str] = {}
    for archive in required_archives:
        if archive.filename not in files:
            raise ValueError(
                f"Zenodo record {HEAR_RECORD_ID} is missing {archive.filename}"
            )
        file_metadata = files[archive.filename]
        size = int(file_metadata.get("size", -1))
        checksum = str(file_metadata.get("checksum", ""))
        if size != archive.size:
            raise ValueError(
                f"Unexpected size for {archive.filename}: {size}, expected {archive.size}"
            )
        if checksum != f"md5:{archive.md5}":
            raise ValueError(
                f"Unexpected checksum for {archive.filename}: {checksum!r}"
            )
        links = file_metadata.get("links")
        url = links.get("self") if isinstance(links, Mapping) else None
        if not isinstance(url, str):
            raise ValueError(f"Missing content URL for {archive.filename}")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "zenodo.org":
            raise ValueError(
                f"Untrusted Zenodo content URL for {archive.filename}: {url}"
            )
        linked_record = _record_id_in_url(url)
        if linked_record != HEAR_RECORD_ID:
            raise ValueError(
                f"Content URL for {archive.filename} points at record {linked_record}"
            )
        urls[archive.filename] = url
    return urls


def md5_file(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024,
    *,
    cancellation_check: Callable[[], None] | None = None,
) -> str:
    digest = hashlib.md5()  # noqa: S324 - Zenodo publishes MD5 integrity values.
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            if cancellation_check is not None:
                cancellation_check()
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class _PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        linked_record = _record_id_in_url(newurl)
        if linked_record is not None and linked_record != HEAR_RECORD_ID:
            raise ValueError(
                f"Refusing redirect from record {HEAR_RECORD_ID} to {linked_record}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class PinnedHearDownloader:
    """Download selected HEAR tasks from only Zenodo record 6332517."""

    def __init__(
        self,
        root: Path,
        *,
        cleanup_archives: bool = True,
        reserve_bytes: int = 2 * 1024**3,
        progress_callback: Callable[[DownloadProgress], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.tasks_dir = self.root / "tasks"
        self.downloads_dir = self.root / "downloads"
        self.cache_dir = self.root / "cache"
        self.manifests_dir = self.root / "manifests"
        self.cleanup_archives = cleanup_archives
        self.reserve_bytes = int(reserve_bytes)
        self.progress_callback = progress_callback
        self.opener = urllib.request.build_opener(_PinnedRedirectHandler())
        self._record_lock = threading.Lock()
        self._record_cache: dict[str, Any] | None = None
        self._license_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._completed_bytes: dict[str, int] = {}
        self._cancel_event = threading.Event()

    def _raise_if_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise DownloadCancelledError(
                "HEAR download cancelled because another dataset failed"
            )

    def _report_progress(
        self,
        task: TaskSpec,
        completed_bytes: int,
        stage: DownloadStage,
    ) -> None:
        total_bytes = task.archive_size_bytes
        bounded_completed = max(0, min(int(completed_bytes), total_bytes))
        with self._progress_lock:
            self._completed_bytes[task.task_id] = bounded_completed
        if self.progress_callback is None:
            return
        self.progress_callback(
            DownloadProgress(
                task_id=task.task_id,
                completed_bytes=bounded_completed,
                total_bytes=total_bytes,
                stage=stage,
            )
        )

    def _download_task_with_failure_progress(self, task_id: str) -> Path:
        try:
            return self.download_task(task_id)
        except Exception:
            task = get_task(task_id)
            with self._progress_lock:
                completed_bytes = self._completed_bytes.get(task_id, 0)
            self._report_progress(task, completed_bytes, "failed")
            raise

    def _ensure_layout(self) -> None:
        for path in (
            self.tasks_dir,
            self.downloads_dir,
            self.cache_dir,
            self.manifests_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def _fetch_record(self) -> dict[str, Any]:
        with self.opener.open(HEAR_RECORD_API_URL) as response:
            record = json.load(response)
        if not isinstance(record, dict):
            raise ValueError("Zenodo record response must be a JSON object")
        return record

    def _validated_urls(self, task: TaskSpec) -> dict[str, str]:
        with self._record_lock:
            if self._record_cache is None:
                record = self._fetch_record()
                validate_record_metadata(record, required_archives=())
                _write_json(
                    self.manifests_dir / f"zenodo-{HEAR_RECORD_ID}.json",
                    {
                        "record_id": HEAR_RECORD_ID,
                        "record_url": HEAR_RECORD_URL,
                        "version": HEAR_VERSION,
                        "api_url": HEAR_RECORD_API_URL,
                        "validated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                self._record_cache = record
            record = self._record_cache
        return validate_record_metadata(record, required_archives=task.archives)

    def _download_file(
        self,
        url: str,
        destination: Path,
        expected_size: int,
        *,
        progress_callback: Callable[[int], None] | None = None,
    ) -> None:
        self._raise_if_cancelled()
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        current_size = partial.stat().st_size if partial.exists() else 0
        if current_size >= expected_size:
            partial.unlink(missing_ok=True)
            current_size = 0
        if progress_callback is not None:
            progress_callback(current_size)
        headers = {"Range": f"bytes={current_size}-"} if current_size else {}
        request = urllib.request.Request(url, headers=headers)
        with self.opener.open(request) as response:
            final_url = response.geturl()
            linked_record = _record_id_in_url(final_url)
            if linked_record is not None and linked_record != HEAR_RECORD_ID:
                raise ValueError(
                    f"Refusing content served from Zenodo record {linked_record}"
                )
            range_start = _content_range_start(response.headers.get("Content-Range"))
            append = (
                current_size > 0
                and getattr(response, "status", None) == 206
                and range_start == current_size
            )
            if current_size and not append:
                current_size = 0
                if progress_callback is not None:
                    progress_callback(0)
            mode = "ab" if append else "wb"
            with partial.open(mode) as output:
                while True:
                    self._raise_if_cancelled()
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    current_size += len(chunk)
                    if progress_callback is not None:
                        progress_callback(current_size)
        actual_size = partial.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"Downloaded {destination.name} has {actual_size} bytes, "
                f"expected {expected_size}"
            )
        partial.replace(destination)

    def _safe_extract(self, archive: Path, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                self._raise_if_cancelled()
                tar.extract(member, destination, filter="data")

    @staticmethod
    def _find_task_root(staging: Path) -> Path:
        metadata_files = list(staging.rglob("task_metadata.json"))
        roots = {path.parent.resolve() for path in metadata_files}
        if len(roots) != 1:
            raise ValueError(
                "Expected exactly one extracted HEAR task root, found "
                f"{len(roots)} under {staging}"
            )
        return next(iter(roots))

    def _preflight(self, task: TaskSpec) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        archive_bytes = sum(archive.size for archive in task.archives)
        estimated_required = int(archive_bytes * 2.25) + self.reserve_bytes
        free = shutil.disk_usage(self.root).free
        if free < estimated_required:
            raise OSError(
                f"Insufficient free space for {task.task_id}: approximately "
                f"{estimated_required / 1024**3:.1f} GiB required including reserve, "
                f"{free / 1024**3:.1f} GiB available"
            )

    def _preflight_tasks(self, task_ids: Iterable[str]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        pending: list[TaskSpec] = []
        for task_id in task_ids:
            try:
                self.verify_installed_task(task_id)
            except FileNotFoundError:
                pending.append(get_task(task_id))
        archive_bytes = sum(task.archive_size_bytes for task in pending)
        if archive_bytes == 0:
            return
        estimated_required = int(archive_bytes * 2.25) + self.reserve_bytes
        free = shutil.disk_usage(self.root).free
        if free < estimated_required:
            raise OSError(
                "Insufficient free space for the selected HEAR tasks: approximately "
                f"{estimated_required / 1024**3:.1f} GiB required including reserve, "
                f"{free / 1024**3:.1f} GiB available"
            )

    def _ensure_license(self) -> None:
        with self._license_lock:
            license_name, license_size, license_md5 = HEAR_LICENSE
            license_path = self.root / license_name
            if license_path.is_file():
                if (
                    license_path.stat().st_size != license_size
                    or md5_file(license_path) != license_md5
                ):
                    raise ValueError("Existing HEAR record LICENSE.txt is invalid")
                return
            license_url = f"{HEAR_RECORD_API_URL}/files/{quote(license_name)}/content"
            self._download_file(license_url, license_path, license_size)
            if md5_file(license_path) != license_md5:
                raise ValueError("HEAR record LICENSE.txt checksum mismatch")

    def task_manifest_path(self, task_id: str) -> Path:
        return self.manifests_dir / f"{task_id}.complete.json"

    def verify_installed_task(self, task_id: str) -> Path:
        task = get_task(task_id)
        manifest_path = self.task_manifest_path(task_id)
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing pinned HEAR provenance manifest: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("record_id") != HEAR_RECORD_ID:
            raise ValueError(f"{task_id} did not come from record {HEAR_RECORD_ID}")
        if manifest.get("version") != HEAR_VERSION:
            raise ValueError(f"{task_id} is not HEAR version {HEAR_VERSION}")
        if manifest.get("provider") != "zenodo" or manifest.get("task_id") != task_id:
            raise ValueError(f"Invalid pinned provenance identity for {task_id}")
        expected_archives = [
            {
                "filename": archive.filename,
                "size": archive.size,
                "md5": archive.md5,
            }
            for archive in task.archives
        ]
        if manifest.get("archives") != expected_archives:
            raise ValueError(f"Archive provenance mismatch for {task_id}")
        if manifest.get("expected_sample_rate") != 48_000:
            raise ValueError(f"Invalid source sampling-rate provenance for {task_id}")
        task_path = Path(manifest["task_path"])
        if not task_path.is_absolute():
            task_path = self.root / task_path
        task_path = task_path.resolve()
        if not task_path.is_relative_to(self.tasks_dir.resolve()):
            raise ValueError(f"Task path escapes the managed HEAR root: {task_path}")
        if task.components:
            for component in task.components:
                component_path = task_path / component
                if not (component_path / "task_metadata.json").is_file():
                    raise FileNotFoundError(
                        f"Incomplete HEAR task component at {component_path}"
                    )
        elif not (task_path / "task_metadata.json").is_file():
            raise FileNotFoundError(f"Incomplete HEAR task at {task_path}")
        return task_path

    def download_task(self, task_id: str) -> Path:
        task = get_task(task_id)
        self._raise_if_cancelled()
        self._ensure_layout()
        try:
            installed = self.verify_installed_task(task_id)
            self._report_progress(task, task.archive_size_bytes, "complete")
            return installed
        except FileNotFoundError:
            pass
        self._report_progress(task, 0, "queued")
        destination = self.tasks_dir / task_id
        if destination.exists():
            raise FileExistsError(
                f"Refusing unverified manually placed task data at {destination}. "
                "Re-verify it from the pinned record archive before evaluation."
            )

        self._preflight(task)
        urls = self._validated_urls(task)
        self._ensure_license()

        archive_paths: list[Path] = []
        archive_offset = 0
        for archive in task.archives:
            archive_path = self.downloads_dir / task_id / archive.filename
            if (
                not archive_path.is_file()
                or archive_path.stat().st_size != archive.size
            ):
                log.info(
                    "Downloading %s (%.2f GiB)",
                    archive.filename,
                    archive.size / 1024**3,
                )
                self._download_file(
                    urls[archive.filename],
                    archive_path,
                    archive.size,
                    progress_callback=lambda completed, offset=archive_offset: (
                        self._report_progress(
                            task,
                            offset + completed,
                            "downloading",
                        )
                    ),
                )
            self._report_progress(
                task,
                archive_offset + archive.size,
                "verifying",
            )
            checksum = md5_file(
                archive_path,
                cancellation_check=self._raise_if_cancelled,
            )
            if checksum != archive.md5:
                raise ValueError(
                    f"MD5 mismatch for {archive.filename}: {checksum}, expected {archive.md5}"
                )
            archive_paths.append(archive_path)
            archive_offset += archive.size

        staging = self.tasks_dir / ".staging" / task_id
        if staging.exists():
            shutil.rmtree(staging)
        extracted_roots: list[tuple[ArchiveSpec, Path]] = []
        self._report_progress(task, task.archive_size_bytes, "extracting")
        for archive, archive_path in zip(task.archives, archive_paths, strict=True):
            self._raise_if_cancelled()
            archive_staging = staging / "archives" / archive.filename
            self._safe_extract(archive_path, archive_staging)
            extracted_roots.append((archive, self._find_task_root(archive_staging)))
        if task.components:
            component_root = staging / "combined"
            component_root.mkdir(parents=True)
            for archive, extracted_root in extracted_roots:
                if archive.component not in task.components:
                    raise ValueError(
                        f"Missing component mapping for {archive.filename}"
                    )
                shutil.move(
                    str(extracted_root),
                    component_root / str(archive.component),
                )
            shutil.move(str(component_root), destination)
        else:
            if len(extracted_roots) != 1:
                raise ValueError(
                    f"Task {task_id} has multiple archives but no component registry"
                )
            shutil.move(str(extracted_roots[0][1]), destination)
        shutil.rmtree(staging)

        _write_json(
            self.task_manifest_path(task_id),
            {
                "provider": "zenodo",
                "record_id": HEAR_RECORD_ID,
                "version": HEAR_VERSION,
                "expected_sample_rate": 48_000,
                "task_id": task_id,
                "task_path": str(destination.relative_to(self.root)),
                "components": list(task.components),
                "archives": [
                    {
                        "filename": archive.filename,
                        "size": archive.size,
                        "md5": archive.md5,
                    }
                    for archive in task.archives
                ],
                "downloaded_and_extracted_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        if self.cleanup_archives:
            for archive_path in archive_paths:
                archive_path.unlink(missing_ok=True)
        self._report_progress(task, task.archive_size_bytes, "complete")
        return destination

    def download_tasks(
        self,
        task_ids: Iterable[str],
        *,
        max_workers: int = 4,
    ) -> dict[str, Path]:
        requested = tuple(task_ids)
        if not requested:
            raise ValueError(
                "Select at least one HEAR task; downloading all is not implicit"
            )
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        requested = tuple(dict.fromkeys(requested))
        self._preflight_tasks(requested)
        self._cancel_event.clear()
        worker_count = min(max_workers, len(requested))
        executor = ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="hear-download",
        )
        remaining = iter(requested)
        futures = {}
        results: dict[str, Path] = {}

        def submit_next() -> bool:
            try:
                task_id = next(remaining)
            except StopIteration:
                return False
            future = executor.submit(
                self._download_task_with_failure_progress,
                task_id,
            )
            futures[future] = task_id
            return True

        for _ in range(worker_count):
            submit_next()
        try:
            while futures:
                future = next(as_completed(tuple(futures)))
                task_id = futures.pop(future)
                results[task_id] = future.result()
                submit_next()
        except BaseException:
            self._cancel_event.set()
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            self._cancel_event.clear()
            raise
        else:
            executor.shutdown(wait=True)
        return {task_id: results[task_id] for task_id in requested}
