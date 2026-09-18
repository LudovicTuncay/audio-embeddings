from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from threading import Event, Thread
from typing import Any
from urllib.parse import urlparse

from src.callbacks.safetensors_callback import convert_checkpoint_to_safetensors


HYDRA_RUN_FILES = (".hydra/config.yaml", ".hydra/overrides.yaml")
DEFAULT_CHECKPOINT_FILE = "checkpoints/last.safetensors"
FALLBACK_CHECKPOINT_FILE = "checkpoints/last.ckpt"


@dataclass(frozen=True)
class DownloadedWandbRun:
    run_path: str
    experiment_name: str
    training_run_dir: Path
    checkpoint_path: Path
    source_checkpoint_name: str


@dataclass(frozen=True)
class WandbDownloadProgress:
    file_name: str
    completed_bytes: int
    total_bytes: int
    stage: str


def normalize_wandb_run_reference(reference: str) -> str:
    """Normalize a W&B run path or URL to entity/project/run_id."""

    value = reference.strip()
    parsed = urlparse(value)
    is_url = bool(parsed.scheme)
    if is_url and (parsed.scheme not in {"http", "https"} or not parsed.netloc):
        raise ValueError(f"Invalid W&B run URL: {reference!r}")
    parts = [part for part in (parsed.path if is_url else value).split("/") if part]
    if is_url and "runs" in parts:
        runs_index = parts.index("runs")
        if runs_index != 2 or runs_index + 1 >= len(parts):
            raise ValueError(f"Invalid W&B run reference: {reference!r}")
        parts = [parts[runs_index - 2], parts[runs_index - 1], parts[runs_index + 1]]
    if len(parts) != 3 or any(part in {".", ".."} for part in parts):
        raise ValueError(
            f"W&B run must be entity/project/run_id or a W&B run URL, got {reference!r}"
        )
    return "/".join(parts)


def normalize_wandb_checkpoint_name(name: str) -> str:
    """Validate and normalize a checkpoint run-file path."""

    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".safetensors":
        raise ValueError(
            "W&B checkpoint must be a relative .safetensors run-file path, got "
            f"{name!r}"
        )
    return path.as_posix()


def download_wandb_training_run(
    run_reference: str,
    destination: Path,
    *,
    checkpoint_name: str = DEFAULT_CHECKPOINT_FILE,
    api: Any | None = None,
    progress_callback: Callable[[WandbDownloadProgress], None] | None = None,
    require_overrides: bool = True,
) -> DownloadedWandbRun:
    """Download a training config and checkpoint for portable model exporters.

    HEAR also requires the original experiment overrides. Other consumers can
    make that file optional while still downloading it when available.
    """

    if api is None:
        import wandb

        api = wandb.Api()
    run_path = normalize_wandb_run_reference(run_reference)
    checkpoint_name = normalize_wandb_checkpoint_name(checkpoint_name)
    requested_names = [*HYDRA_RUN_FILES, checkpoint_name]
    run = api.run(run_path)
    files = {file.name: file for file in run.files(names=requested_names)}
    source_checkpoint_name = checkpoint_name
    checkpoint_file = files.get(checkpoint_name)
    checkpoint_size = getattr(checkpoint_file, "size", None)
    default_checkpoint_unavailable = checkpoint_file is None or checkpoint_size == 0
    if checkpoint_name == DEFAULT_CHECKPOINT_FILE and default_checkpoint_unavailable:
        files.pop(checkpoint_name, None)
        fallback_files = {
            file.name: file for file in run.files(names=[FALLBACK_CHECKPOINT_FILE])
        }
        if FALLBACK_CHECKPOINT_FILE in fallback_files:
            files.update(fallback_files)
            source_checkpoint_name = FALLBACK_CHECKPOINT_FILE
    required_names = [
        *(HYDRA_RUN_FILES if require_overrides else HYDRA_RUN_FILES[:1]),
        source_checkpoint_name,
    ]
    missing = [name for name in required_names if name not in files]
    if missing:
        if checkpoint_name == DEFAULT_CHECKPOINT_FILE and checkpoint_name in missing:
            missing[-1] = (
                f"{checkpoint_name} (fallback {FALLBACK_CHECKPOINT_FILE} also missing)"
            )
        raise FileNotFoundError(
            f"W&B run {run_path} is missing required run files: {', '.join(missing)}"
        )
    experiment_name = getattr(run, "name", None)
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError(f"W&B run {run_path} has no usable run name")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    download_names = [name for name in HYDRA_RUN_FILES if name in files]
    download_names.append(source_checkpoint_name)
    for name in download_names:
        remote_file = files[name]
        expected_size = max(0, int(getattr(remote_file, "size", 0) or 0))
        target = destination / name
        if progress_callback is not None:
            progress_callback(WandbDownloadProgress(name, 0, expected_size, "download"))
        polling_stopped = Event()

        def report_progress() -> None:
            while not polling_stopped.wait(0.1):
                if target.is_file() and progress_callback is not None:
                    try:
                        downloaded_size = target.stat().st_size
                    except FileNotFoundError:
                        continue
                    progress_callback(
                        WandbDownloadProgress(
                            name, downloaded_size, expected_size, "download"
                        )
                    )

        polling_thread = Thread(target=report_progress, daemon=True)
        polling_thread.start()
        try:
            handle = remote_file.download(
                root=str(destination),
                replace=True,
                api=api,
            )
        finally:
            polling_stopped.set()
            polling_thread.join()
        handle.close()
        actual_size = target.stat().st_size
        if expected_size and actual_size != expected_size:
            raise OSError(
                f"W&B file size mismatch for {name}: "
                f"expected {expected_size}, downloaded {actual_size}"
            )
        if progress_callback is not None:
            progress_callback(
                WandbDownloadProgress(
                    name,
                    actual_size,
                    expected_size or actual_size,
                    "complete",
                )
            )

    resolved_checkpoint_path = destination / checkpoint_name
    if source_checkpoint_name == FALLBACK_CHECKPOINT_FILE:
        convert_checkpoint_to_safetensors(
            destination / source_checkpoint_name,
            resolved_checkpoint_path,
        )

    return DownloadedWandbRun(
        run_path=run_path,
        experiment_name=experiment_name,
        training_run_dir=destination,
        checkpoint_path=resolved_checkpoint_path,
        source_checkpoint_name=source_checkpoint_name,
    )
