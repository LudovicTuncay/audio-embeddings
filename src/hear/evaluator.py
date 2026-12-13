from __future__ import annotations


import errno
import hashlib
import json
import logging
import shutil
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Mapping, Sequence
from uuid import uuid4

import torch
from rich.console import Console

from src.hear.artifacts import load_hear_artifact
from src.hear.artifacts import load_hear_manifest
from src.hear.audio import HearAudioPreprocessor
from src.hear.download import PinnedHearDownloader
from src.hear.model import ArtifactEmbeddingModel
from src.hear.probe import estimate_probe_workspace
from src.hear.probe import build_official_grid
from src.hear.probe import evaluate_task
from src.hear.probe import validate_module_device
from src.hear.progress import EmbeddingProgressRenderer
from src.hear.progress import ProbeProgressRenderer
from src.hear.registry import HEAR_RECORD_ID
from src.hear.registry import HEAR_VERSION
from src.hear.registry import TASKS
from src.hear.registry import TaskSpec
from src.hear.registry import validate_task_metadata
from src.hear.reporting import build_metric_rows
from src.hear.reporting import primary_aggregates
from src.hear.reporting import print_header
from src.hear.reporting import print_score_tables
from src.hear.reporting import report_payload
from src.hear.reporting import write_score_table
from src.hear.results import build_result_identity
from src.hear.task_embeddings import AudioPreparationPool
from src.hear.task_embeddings import extract_task_embeddings

log = logging.getLogger(__name__)

_WANDB_LOG_SCHEMA_VERSION = 2


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"
    if device.type == "mps":
        return "mps (Apple Metal)"
    return str(device)


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluation_only_configuration(
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Remove task-selection state from a persisted run configuration."""

    normalized = json.loads(json.dumps(configuration))
    dataset = normalized.get("dataset", {})
    normalized["dataset"] = {
        "record_id": dataset.get("record_id"),
        "version": dataset.get("version"),
    }
    normalized.pop("runtime", None)
    normalized.pop("task_runtime", None)
    return normalized


def _persisted_evaluation_fingerprint(payload: Mapping[str, Any]) -> str | None:
    fingerprint = payload.get("evaluation_fingerprint")
    if isinstance(fingerprint, str):
        return fingerprint
    configuration = payload.get("configuration")
    if isinstance(configuration, Mapping):
        return _sha256_json(_evaluation_only_configuration(configuration))
    fallback = payload.get("run_fingerprint")
    return fallback if isinstance(fallback, str) else None


def _load_persisted_results(
    *,
    combined_result_path: Path,
    resume_path: Path,
    output_dir: Path,
    result_id: str,
    evaluation_fingerprint: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    task_results: dict[str, dict[str, Any]] = {}
    dataset_manifests: dict[str, Any] = {}
    task_runtime: dict[str, Any] = {}
    if combined_result_path.is_file():
        existing = json.loads(combined_result_path.read_text())
        if _persisted_evaluation_fingerprint(existing) != evaluation_fingerprint:
            raise ValueError(
                "Existing HEAR result has a different evaluation fingerprint: "
                f"{combined_result_path}"
            )
        task_results.update(existing.get("task_results", {}))
        existing_configuration = existing.get("configuration", {})
        existing_dataset = existing_configuration.get("dataset", {})
        dataset_manifests.update(existing_dataset.get("manifests", {}))
        task_runtime.update(existing_configuration.get("task_runtime", {}))
        legacy_runtime = existing_configuration.get("runtime")
        if legacy_runtime is not None:
            for task_id in task_results:
                task_runtime.setdefault(task_id, legacy_runtime)

    if not resume_path.is_file():
        return task_results, dataset_manifests, task_runtime

    resume_state = json.loads(resume_path.read_text())
    resume_fingerprint = resume_state.get(
        "evaluation_fingerprint",
        resume_state.get("run_fingerprint"),
    )
    is_legacy_resume = "evaluation_fingerprint" not in resume_state
    if resume_fingerprint != evaluation_fingerprint and not is_legacy_resume:
        raise ValueError(
            f"Existing HEAR resume state has a different fingerprint: {resume_path}"
        )
    if resume_fingerprint != evaluation_fingerprint:
        log.warning(
            "Ignoring legacy HEAR resume state because its probe compatibility "
            "cannot be verified: %s",
            resume_path,
        )
        resume_path.unlink()
        return task_results, dataset_manifests, task_runtime
    dataset_manifests.update(resume_state.get("dataset_manifests", {}))
    task_runtime.update(resume_state.get("task_runtime", {}))
    for task_id in resume_state.get("completed_tasks", []):
        if task_id in task_results:
            continue
        task_result_path = (
            output_dir / f"{result_id}__{task_id}__test.predicted-scores.json"
        )
        if not task_result_path.is_file():
            raise FileNotFoundError(
                f"Missing completed HEAR task result: {task_result_path}"
            )
        task_results[task_id] = json.loads(task_result_path.read_text())
    return task_results, dataset_manifests, task_runtime


def _remove_embedding_cache(cache_path: Path) -> None:
    """Retire generated embeddings without letting cleanup discard probe results."""

    cleanup_path = cache_path
    try:
        # Remove the cache from lookup before recursive deletion. If deletion
        # fails partway through, a surviving manifest must not advertise a
        # partially deleted cache as reusable on the next evaluation.
        retired_path = cache_path.with_name(
            f".{cache_path.name}.deleting-{uuid4().hex}"
        )
        cache_path.rename(retired_path)
        cleanup_path = retired_path
        shutil.rmtree(cleanup_path)
    except FileNotFoundError:
        pass
    except OSError as error:
        log.warning(
            "Could not remove generated HEAR embeddings at %s: %s. "
            "Evaluation will continue; remove this directory manually once "
            "no evaluations are running.",
            cleanup_path,
            error,
        )


def _remove_completed_embedding_caches(
    cache_root: Path,
    completed_task_ids: Sequence[str],
) -> None:
    for task_id in completed_task_ids:
        completed_cache = cache_root / task_id
        if completed_cache.exists():
            log.info(
                "Removing persisted embeddings for completed HEAR task %s",
                task_id,
            )
            _remove_embedding_cache(completed_cache)


def _remove_empty_cache_directory(path: Path) -> None:
    try:
        path.rmdir()
    except OSError as error:
        # A directory can gain entries after an emptiness check. Asking the
        # filesystem directly also handles retained embeddings without a scan.
        if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
            log.warning(
                "Could not remove empty HEAR cache directory %s: %s", path, error
            )


def _remove_empty_cache_roots(cache_root: Path) -> None:
    _remove_empty_cache_directory(cache_root)
    _remove_empty_cache_directory(cache_root.parent)


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    temporary.replace(path)


def _checkpoint_id(manifest: Mapping[str, Any]) -> str:
    checkpoint = manifest["checkpoint"]
    return (
        f"step-{checkpoint['step']}-{checkpoint['sha256'][:8]}"
        if checkpoint.get("step") is not None
        else f"sha-{checkpoint['sha256'][:8]}"
    )


def _select_tasks(tasks: str | Sequence[str], confirm_full_download: bool) -> list[str]:
    if tasks == "all":
        if not confirm_full_download:
            raise ValueError(
                "tasks=all requires data.confirm_full_download=true; full HEAR data "
                "is never selected implicitly"
            )
        return list(TASKS)
    selected = [tasks] if isinstance(tasks, str) else list(tasks)
    if not selected:
        raise ValueError("Select at least one HEAR task")
    unknown = set(selected).difference(TASKS)
    if unknown:
        raise ValueError(f"Unknown HEAR task ids: {sorted(unknown)}")
    return selected


def _dataset_manifests(
    hear_root: Path,
    task_paths: Mapping[str, Path],
) -> dict[str, Any]:
    manifests: dict[str, Any] = {}
    for task_id, task_path in task_paths.items():
        path = hear_root / "manifests" / f"{task_id}.complete.json"
        manifest = json.loads(path.read_text())
        component_paths = _task_component_paths(TASKS[task_id], task_path)
        fingerprint_files: list[Path] = []
        for component_path in component_paths:
            metadata = json.loads((component_path / "task_metadata.json").read_text())
            fingerprint_files.extend(
                [
                    component_path / "task_metadata.json",
                    component_path / "labelvocabulary.csv",
                    *(component_path / f"{split}.json" for split in metadata["splits"]),
                ]
            )
        manifest["metadata_sha256"] = {
            file.relative_to(task_path).as_posix(): _sha256_file(file)
            for file in fingerprint_files
        }
        manifests[task_id] = manifest
    return manifests


def _task_component_paths(task: TaskSpec, task_path: Path) -> list[Path]:
    if task.components:
        return [task_path / component for component in task.components]
    return [task_path]


def _combine_component_results(
    component_results: Mapping[str, Mapping[str, Any]],
    *,
    embedding_path: Path,
) -> dict[str, Any]:
    test_values = {
        component: result["test"] for component, result in component_results.items()
    }
    metric_names = sorted(
        set.intersection(*(set(values) for values in test_values.values()))
    )
    aggregated: dict[str, float] = {}
    for metric_name in metric_names:
        values = [float(result[metric_name]) for result in test_values.values()]
        aggregated[f"{metric_name}_mean"] = fmean(values)
        aggregated[f"{metric_name}_std"] = stdev(values) if len(values) > 1 else 0.0
    modes = {str(result["score_mode"]) for result in component_results.values()}
    if len(modes) != 1:
        raise ValueError("HEAR task components produced inconsistent score modes")
    return {
        "components": dict(component_results),
        "aggregated_scores": aggregated,
        "hparams": {
            component: result["hparams"]
            for component, result in component_results.items()
        },
        "postprocessing": {
            component: result["postprocessing"]
            for component, result in component_results.items()
        },
        "score_mode": modes.pop(),
        "embedding_path": str(embedding_path),
    }


def _flatten_wandb_metrics(
    rows,  # noqa: ANN001
    aggregates,  # noqa: ANN001
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for row in rows:
        if not row.primary:
            continue
        metrics[f"task/{row.task_id}/raw/{row.metric}"] = row.raw
        if row.normalized is not None:
            metrics[f"task/{row.task_id}/normalized/{row.metric}"] = row.normalized
    for scope, values in aggregates.items():
        slug = scope.lower().replace(" ", "_")
        metrics[f"aggregate/{slug}/raw"] = values.raw
        metrics[f"aggregate/{slug}/normalized"] = values.normalized
        metrics[f"coverage/{slug}"] = values.completed / values.total
    return metrics


def _log_wandb(
    *,
    mode: str,
    result_id: str,
    experiment_name: str,
    output_dir: Path,
    configuration: Mapping[str, Any],
    rows,  # noqa: ANN001
    aggregates,  # noqa: ANN001
) -> Path | str | None:
    import wandb

    wandb_id = (
        f"hear-v{_WANDB_LOG_SCHEMA_VERSION}-"
        f"{hashlib.sha256(result_id.encode()).hexdigest()[:16]}"
    )
    resume = "allow" if mode == "online" else None
    run = wandb.init(
        project="HEAR",
        id=wandb_id,
        name=result_id[:128],
        group=experiment_name[:128],
        mode=mode,
        resume=resume,
        allow_val_change=True,
        dir=str(output_dir),
        config=dict(configuration),
        settings=wandb.Settings(silent=True),
    )
    if run is None:
        return None
    run.log(_flatten_wandb_metrics(rows, aggregates))
    completed = aggregates.get("Global").completed if "Global" in aggregates else 0
    run.summary["coverage/tasks"] = completed / len(TASKS)
    run.summary["coverage/status"] = (
        "COMPLETE" if completed == len(TASKS) else "PARTIAL"
    )
    location: Path | str | None
    if mode == "offline" and getattr(run, "dir", None):
        location = Path(run.dir).parent
    else:
        location = getattr(run, "url", None)
    run.finish()
    return location


def run_hear_evaluation(
    *,
    artifact_path: Path,
    tasks: str | Sequence[str],
    hear_root: Path,
    results_root: Path,
    extraction_preset: str = "overlap50_two_phase",
    device: str | torch.device = "cpu",
    grid_points: int = 8,
    extraction_workers: int = 1,
    extraction_prefetch_factor: int = 2,
    max_parallel_probes: int = 1,
    probe_gpu_memory_reserve_mb: int = 1024,
    probe_min_gpu_memory_per_worker_mb: int = 512,
    load_probe_data_in_memory: bool = True,
    probe_max_ram_cache_gb: float = 0.0,
    probe_pin_memory: bool = True,
    confirm_full_download: bool = False,
    wandb_mode: str = "offline",
    console: Console | None = None,
    probe_gpu_cache: bool = True,
    probe_max_gpu_cache_gb: float = 0.0,
    retain_embeddings: bool = False,
    resume_probes: bool = True,
    keep_encoder_on_device: bool = False,
    extraction_async_write: bool = True,
    progress_interval_seconds: float = 0.2,
) -> Path:
    selected_tasks = _select_tasks(tasks, confirm_full_download)
    selected_console = console or Console()
    if str(device) == "auto":
        if torch.cuda.is_available():
            selected_device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            selected_device = torch.device("mps")
        else:
            selected_device = torch.device("cpu")
    else:
        selected_device = torch.device(device)
    selected_device_label = _device_label(selected_device)
    artifact_path = Path(artifact_path)
    manifest = load_hear_manifest(artifact_path)
    adapter_metadata = manifest["adapter"]
    preprocessor = HearAudioPreprocessor(
        int(adapter_metadata["sample_rate"]),
        channel_policy=str(adapter_metadata["channel_policy"]),
    )
    experiment_name = str(manifest["experiment_name"])
    result_id = build_result_identity(
        experiment_name=experiment_name,
        checkpoint_step=manifest["checkpoint"].get("step"),
        checkpoint_sha256=manifest["checkpoint"]["sha256"],
        extraction_preset=extraction_preset,
    )
    output_dir = (
        Path(results_root)
        / "HEAR"
        / manifest["experiment_slug"]
        / _checkpoint_id(manifest)
        / extraction_preset
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_configuration = {
        "artifact_weights_sha256": manifest["weights"]["sha256"],
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "dataset": {
            "record_id": HEAR_RECORD_ID,
            "version": HEAR_VERSION,
        },
        "extraction_preset": extraction_preset,
        "probe": {
            "protocol_commit": "855964977238e89dfc76394aa11c37010edb6f20",
            "grid_points": grid_points,
            "max_epochs": 500,
            "batch_size": 1024,
        },
        "resampling": preprocessor.provenance(),
        "runtime": {
            "device_type": selected_device.type,
            "device": selected_device_label,
            "torch_version": torch.__version__,
            "extraction_workers": extraction_workers,
            "extraction_prefetch_factor": extraction_prefetch_factor,
            "max_parallel_probes": max_parallel_probes,
            "probe_gpu_memory_reserve_mb": probe_gpu_memory_reserve_mb,
            "probe_min_gpu_memory_per_worker_mb": (probe_min_gpu_memory_per_worker_mb),
            "load_probe_data_in_memory": load_probe_data_in_memory,
            "probe_max_ram_cache_gb": probe_max_ram_cache_gb,
            "probe_pin_memory": probe_pin_memory,
            "probe_gpu_cache": probe_gpu_cache,
            "probe_max_gpu_cache_gb": probe_max_gpu_cache_gb,
            "retain_embeddings": retain_embeddings,
            "resume_probes": resume_probes,
            "keep_encoder_on_device": keep_encoder_on_device,
            "extraction_async_write": extraction_async_write,
        },
    }
    evaluation_fingerprint = _sha256_json(
        _evaluation_only_configuration(evaluation_configuration)
    )
    combined_result_path = output_dir / f"{result_id}__hear-results.json"
    resume_path = output_dir / f"{result_id}__resume.json"
    task_results, dataset_manifests, task_runtime = _load_persisted_results(
        combined_result_path=combined_result_path,
        resume_path=resume_path,
        output_dir=output_dir,
        result_id=result_id,
        evaluation_fingerprint=evaluation_fingerprint,
    )

    cache_root = hear_root / "cache" / "embeddings" / result_id
    if not retain_embeddings:
        _remove_completed_embedding_caches(cache_root, list(task_results))

    missing_tasks = [
        task_id for task_id in selected_tasks if task_id not in task_results
    ]
    task_paths: dict[str, Path] = {}
    if missing_tasks:
        downloader = PinnedHearDownloader(hear_root)
        task_paths = {
            task_id: downloader.verify_installed_task(task_id)
            for task_id in missing_tasks
        }
        dataset_manifests.update(_dataset_manifests(hear_root, task_paths))
    else:
        log.info("All selected HEAR tasks already have persisted results")

    completed_task_ids = list(task_results)
    if missing_tasks:
        selected_console.print(
            f"[bold]Compute device[/bold] : {selected_device_label} (encoder + probe)"
        )
        adapter, _ = load_hear_artifact(artifact_path, device=selected_device)
        model = ArtifactEmbeddingModel(
            adapter,
            manifest,
            extraction_preset=extraction_preset,
        )
        with AudioPreparationPool(preprocessor, extraction_workers) as audio_pool:
            for task_id in missing_tasks:
                task_spec = TASKS[task_id]
                task_cache = cache_root / task_id
                component_results: dict[str, dict[str, Any]] = {}
                component_paths = _task_component_paths(task_spec, task_paths[task_id])
                for component_path in component_paths:
                    component_name = (
                        component_path.name if task_spec.components else task_id
                    )
                    component_cache = (
                        task_cache / component_name
                        if task_spec.components
                        else task_cache
                    )
                    log.info("Extracting HEAR embeddings for %s", component_name)
                    adapter.to(selected_device)
                    validate_module_device(adapter, selected_device, role="encoder")
                    with EmbeddingProgressRenderer(
                        selected_console, min_interval=progress_interval_seconds
                    ) as extraction_progress:
                        extracted = extract_task_embeddings(
                            task_path=component_path,
                            cache_dir=component_cache,
                            model=model,
                            preprocessor=preprocessor,
                            extraction_preset=extraction_preset,
                            artifact_fingerprint=(
                                f"{manifest['weights']['sha256']}:"
                                f"{_sha256_json(dataset_manifests[task_id])}"
                            ),
                            progress_callback=extraction_progress.update,
                            num_workers=extraction_workers,
                            prefetch_factor=extraction_prefetch_factor,
                            audio_pool=audio_pool,
                            async_write=extraction_async_write,
                        )
                    validate_task_metadata(
                        task_spec,
                        extracted.metadata,
                        component=bool(task_spec.components),
                    )
                    probe_grid = build_official_grid(
                        grid_points=grid_points,
                        metadata=extracted.metadata,
                    )
                    # Keep a small encoder resident when the probe workspace still fits.
                    keep_resident = (
                        keep_encoder_on_device and selected_device.type == "cuda"
                    )
                    if keep_resident:
                        free_memory, _ = torch.cuda.mem_get_info(selected_device)
                        first_split = next(iter(extracted.splits.values()))
                        workspace = estimate_probe_workspace(
                            probe_grid,
                            first_split.embeddings.shape[1],
                            first_split.targets.shape[1],
                            max_parallel=max_parallel_probes,
                            minimum_bytes=probe_min_gpu_memory_per_worker_mb * 1024**2,
                        )
                        keep_resident = (
                            free_memory
                            > probe_gpu_memory_reserve_mb * 1024**2 + workspace
                        )
                    if not keep_resident:
                        adapter.to("cpu")
                        if selected_device.type == "cuda":
                            torch.cuda.empty_cache()
                    with ProbeProgressRenderer(
                        selected_console, min_interval=progress_interval_seconds
                    ) as probe_progress:
                        component_results[component_name] = evaluate_task(
                            metadata=extracted.metadata,
                            label_to_idx=extracted.label_to_idx,
                            splits=extracted.splits,
                            target_events_by_split=extracted.target_events_by_split,
                            device=selected_device,
                            probe_configs=probe_grid,
                            embedding_path=component_cache,
                            progress_callback=probe_progress.update,
                            progress_name=f"{component_name} [{selected_device_label}]",
                            max_parallel_probes=max_parallel_probes,
                            gpu_memory_reserve_bytes=probe_gpu_memory_reserve_mb
                            * 1024**2,
                            min_gpu_memory_per_worker_bytes=(
                                probe_min_gpu_memory_per_worker_mb * 1024**2
                            ),
                            load_data_in_memory=load_probe_data_in_memory,
                            max_ram_cache_bytes=int(probe_max_ram_cache_gb * 1024**3),
                            pin_memory=probe_pin_memory,
                            gpu_cache=probe_gpu_cache,
                            max_gpu_cache_bytes=int(probe_max_gpu_cache_gb * 1024**3),
                            checkpoint_dir=(
                                output_dir
                                / "probe-checkpoints"
                                / task_id
                                / component_name
                            )
                            if resume_probes
                            else None,
                            resume_fingerprint=extracted.cache_fingerprint,
                        )
                    del extracted
                    # Retention only concerns generated embeddings; source audio is preserved.
                    if not retain_embeddings:
                        _remove_embedding_cache(component_cache)

                if task_spec.components:
                    task_results[task_id] = _combine_component_results(
                        component_results,
                        embedding_path=task_cache,
                    )
                else:
                    task_results[task_id] = component_results[task_id]
                task_result_path = (
                    output_dir / f"{result_id}__{task_id}__test.predicted-scores.json"
                )
                _write_json_atomic(task_result_path, task_results[task_id])
                task_runtime[task_id] = evaluation_configuration["runtime"]
                if selected_device.type == "cuda":
                    torch.cuda.empty_cache()
                _remove_empty_cache_directory(task_cache)
                completed_task_ids.append(task_id)
                _write_json_atomic(
                    resume_path,
                    {
                        "evaluation_fingerprint": evaluation_fingerprint,
                        "completed_tasks": completed_task_ids,
                        "dataset_manifests": dataset_manifests,
                        "task_runtime": task_runtime,
                    },
                )

            if selected_device.type == "cuda":
                torch.cuda.empty_cache()
            del model
            del adapter

    _remove_empty_cache_roots(cache_root)

    run_configuration = dict(evaluation_configuration)
    run_configuration["dataset"] = {
        "record_id": HEAR_RECORD_ID,
        "version": HEAR_VERSION,
        "tasks": sorted(task_results),
        "manifests": dataset_manifests,
    }
    run_configuration["task_runtime"] = task_runtime

    rows = build_metric_rows(task_results)
    aggregates = primary_aggregates(rows)
    completed = aggregates.get("Global").completed if "Global" in aggregates else 0
    score_table_path = output_dir / f"{result_id}__score-table.csv"
    write_score_table(score_table_path, rows)
    status = "COMPLETE" if completed == len(TASKS) else "PARTIAL"
    payload = {
        "schema_version": 2,
        "result_id": result_id,
        "status": status,
        "coverage": {"completed": completed, "total": len(TASKS)},
        "evaluation_fingerprint": evaluation_fingerprint,
        "run_fingerprint": evaluation_fingerprint,
        "configuration": run_configuration,
        "artifact": manifest,
        "task_results": task_results,
        "reporting": report_payload(rows, aggregates),
    }
    _write_json_atomic(combined_result_path, payload)
    resume_path.unlink(missing_ok=True)

    print_header(
        selected_console,
        experiment=experiment_name,
        checkpoint=_checkpoint_id(manifest),
        adapter=str(adapter_metadata["adapter_key"]).replace("_", "-"),
        model_target=str(adapter_metadata["model_target"]),
        extraction=extraction_preset,
        dataset_root=hear_root / "tasks",
        model_sample_rate=int(adapter_metadata["sample_rate"]),
        compute_device=selected_device_label,
        completed=completed,
    )
    print_score_tables(selected_console, rows, aggregates)
    selected_console.print(f"Results: {output_dir}")
    wandb_location = _log_wandb(
        mode=wandb_mode,
        result_id=result_id,
        experiment_name=experiment_name,
        output_dir=output_dir,
        configuration=run_configuration,
        rows=rows,
        aggregates=aggregates,
    )
    selected_console.print(f"W&B: project=HEAR, mode={wandb_mode}")
    if wandb_mode == "offline" and wandb_location is not None:
        selected_console.print(f"W&B sync: uv run wandb sync --append {wandb_location}")
    elif wandb_location is not None:
        selected_console.print(f"W&B run: {wandb_location}")
    return combined_result_path
