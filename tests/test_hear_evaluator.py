# ruff: noqa: E402
import errno
import json
import shutil
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from rich.console import Console

pytest.importorskip("sklearn", reason="install the hear dependency group")

from src.hear.artifacts import export_hear_artifact
from src.hear.evaluator import run_hear_evaluation
from src.hear.evaluator import _combine_component_results
from src.hear.evaluator import _load_persisted_results
from src.hear.evaluator import _remove_embedding_cache
from src.hear.evaluator import _remove_empty_cache_roots
from src.hear.probe import ProbeConfig
from src.hear.registry import TASKS
from tests.test_hear_artifacts import _tiny_config


def test_composite_task_results_average_components(tmp_path: Path) -> None:
    result = _combine_component_results(
        {
            "fold0": {
                "test": {"test_aucroc": 0.8, "test_score": 0.8},
                "hparams": {"hidden_layers": 1},
                "postprocessing": [],
                "score_mode": "max",
            },
            "fold1": {
                "test": {"test_aucroc": 0.6, "test_score": 0.6},
                "hparams": {"hidden_layers": 2},
                "postprocessing": [],
                "score_mode": "max",
            },
        },
        embedding_path=tmp_path,
    )
    assert result["aggregated_scores"]["test_aucroc_mean"] == 0.7
    assert result["aggregated_scores"]["test_aucroc_std"] > 0


def test_incompatible_legacy_resume_is_discarded_without_combined_result(
    tmp_path: Path,
) -> None:
    resume_path = tmp_path / "result__resume.json"
    resume_path.write_text(
        json.dumps(
            {
                "run_fingerprint": "legacy-task-and-probe-fingerprint",
                "completed_tasks": ["gunshot_triangulation"],
            }
        )
    )
    (tmp_path / "result__gunshot_triangulation__test.predicted-scores.json").write_text(
        json.dumps({"test": {"test_top1_acc": 0.75}})
    )

    task_results, manifests, runtimes = _load_persisted_results(
        combined_result_path=tmp_path / "result__hear-results.json",
        resume_path=resume_path,
        output_dir=tmp_path,
        result_id="result",
        evaluation_fingerprint="current-protocol-fingerprint",
    )

    assert task_results == {}
    assert manifests == {}
    assert runtimes == {}
    assert not resume_path.exists()


def _managed_synthetic_task(
    hear_root: Path,
    task_id: str = "gunshot_triangulation",
) -> None:
    spec = TASKS[task_id]
    task_path = hear_root / "tasks" / task_id
    task_path.mkdir(parents=True)
    metadata = {
        "task_name": task_id,
        "embedding_type": spec.embedding_type,
        "prediction_type": spec.prediction_type,
        "split_mode": spec.split_mode,
        "nfolds": spec.folds,
        "splits": [f"fold{index:02d}" for index in range(spec.folds)],
        "evaluation": list(spec.metrics),
        "sample_duration": 0.04,
    }
    (task_path / "task_metadata.json").write_text(json.dumps(metadata))
    (task_path / "labelvocabulary.csv").write_text("label,idx\nmic1,0\nmic2,1\n")
    for split in metadata["splits"]:
        (task_path / "48000" / split).mkdir(parents=True)
        labels = {}
        for index in range(2):
            filename = f"{split}-{index}.wav"
            sf.write(
                task_path / "48000" / split / filename,
                np.full(1920, index % 2 * 0.1, dtype=np.float32),
                48000,
            )
            labels[filename] = ["mic1" if index % 2 == 0 else "mic2"]
        (task_path / f"{split}.json").write_text(json.dumps(labels))
    manifest = {
        "provider": "zenodo",
        "record_id": 6332517,
        "version": "2021.3",
        "expected_sample_rate": 48000,
        "task_id": task_id,
        "task_path": f"tasks/{task_id}",
        "archives": [
            {
                "filename": archive.filename,
                "size": archive.size,
                "md5": archive.md5,
            }
            for archive in spec.archives
        ],
    }
    (hear_root / "manifests").mkdir(parents=True, exist_ok=True)
    (hear_root / "manifests" / f"{task_id}.complete.json").write_text(
        json.dumps(manifest)
    )


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_end_to_end_evaluator_writes_experiment_named_outputs(
    tmp_path: Path, monkeypatch, caplog, cleanup_fails: bool
) -> None:
    config, module = _tiny_config()
    checkpoint = tmp_path / "best-step-12.ckpt"
    torch.save({"state_dict": module.state_dict(), "global_step": 12}, checkpoint)
    artifact = export_hear_artifact(
        checkpoint_path=checkpoint,
        training_config=config,
        experiment_name="my-real-training-run",
        training_experiment="best_rq_2_1/default",
        output_dir=tmp_path / "artifacts",
        validation_seconds=0.01,
    )
    hear_root = tmp_path / "data" / "HEAR" / "2021.3"
    _managed_synthetic_task(hear_root)
    tiny_probe = ProbeConfig(
        hidden_layers=1,
        hidden_dim=8,
        dropout=0.1,
        lr=0.01,
        patience=1,
        max_epochs=2,
        check_val_every_n_epoch=1,
        batch_size=4,
        initialization="xavier_uniform",
    )
    monkeypatch.setattr(
        "src.hear.evaluator.build_official_grid",
        lambda grid_points, metadata: [tiny_probe],
    )
    monkeypatch.setattr("src.hear.evaluator._log_wandb", lambda **kwargs: None)
    console = Console(record=True, width=110, color_system=None)
    if cleanup_fails:
        original_rmtree = shutil.rmtree

        def fail_cache_cleanup(path, *args, **kwargs):
            if ".deleting-" in Path(path).name:
                raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))
            return original_rmtree(path, *args, **kwargs)

        monkeypatch.setattr("src.hear.evaluator.shutil.rmtree", fail_cache_cleanup)

    result_path = run_hear_evaluation(
        artifact_path=artifact,
        tasks=["gunshot_triangulation"],
        hear_root=hear_root,
        results_root=tmp_path / "logs",
        extraction_preset="native_one_phase",
        grid_points=1,
        wandb_mode="offline",
        console=console,
    )

    assert result_path.name.startswith("my-real-training-run__step-12-")
    assert (
        result_path.parent
        / result_path.name.replace("__hear-results.json", "__score-table.csv")
    ).is_file()
    assert (
        len(
            list(
                result_path.parent.glob(
                    "my-real-training-run*__gunshot_triangulation__test.predicted-scores.json"
                )
            )
        )
        == 1
    )
    assert (
        not (hear_root / "cache" / "embeddings")
        .joinpath(
            result_path.name.removesuffix("__hear-results.json"),
            "gunshot_triangulation",
        )
        .exists()
    )
    assert (hear_root / "tasks" / "gunshot_triangulation").is_dir()
    if cleanup_fails:
        assert "Could not remove generated HEAR embeddings" in caplog.text
        assert list((hear_root / "cache" / "embeddings").rglob(".gunshot*.deleting-*"))
    rendered = console.export_text()
    assert "Compute device : cpu (encoder + probe)" in rendered
    assert "gunshot_triangulation [cpu] probe complete" in rendered
    assert "PARTIAL 1/19" in rendered
    assert "HEAR aggregate scores" in rendered

    payload = json.loads(result_path.read_text())
    result_id = payload["result_id"]
    result_path.unlink()
    (result_path.parent / f"{result_id}__resume.json").write_text(
        json.dumps(
            {
                "evaluation_fingerprint": payload["evaluation_fingerprint"],
                "completed_tasks": ["gunshot_triangulation"],
            }
        )
    )

    def fail_if_recomputed(**kwargs):
        raise AssertionError("completed task was recomputed instead of resumed")

    monkeypatch.setattr("src.hear.evaluator.evaluate_task", fail_if_recomputed)
    resumed_path = run_hear_evaluation(
        artifact_path=artifact,
        tasks=["gunshot_triangulation"],
        hear_root=hear_root,
        results_root=tmp_path / "logs",
        extraction_preset="native_one_phase",
        grid_points=1,
        wandb_mode="offline",
        console=Console(width=110, color_system=None),
    )
    assert resumed_path == result_path
    assert resumed_path.is_file()
    assert not (result_path.parent / f"{result_id}__resume.json").exists()


def test_failed_cache_deletion_cannot_leave_a_reusable_partial_cache(
    tmp_path, monkeypatch, caplog
):
    cache = tmp_path / "task"
    cache.mkdir()
    (cache / "cache-manifest.json").write_text("{}")
    (cache / "embeddings.f32").write_bytes(b"embeddings")

    def partial_delete(path):
        (path / "embeddings.f32").unlink()
        raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))

    monkeypatch.setattr("src.hear.evaluator.shutil.rmtree", partial_delete)
    _remove_embedding_cache(cache)

    assert not cache.exists()
    retired = list(tmp_path.glob(".task.deleting-*"))
    assert len(retired) == 1
    assert (retired[0] / "cache-manifest.json").exists()
    assert str(retired[0]) in caplog.text


def test_cache_rename_failure_leaves_original_cache_intact(
    tmp_path, monkeypatch, caplog
):
    cache = tmp_path / "task"
    cache.mkdir()
    (cache / "cache-manifest.json").write_text("{}")

    def busy_directory(self, target):
        raise OSError(errno.EBUSY, "Device or resource busy", str(self))

    monkeypatch.setattr(Path, "rename", busy_directory)
    _remove_embedding_cache(cache)

    assert (cache / "cache-manifest.json").read_text() == "{}"
    assert "Device or resource busy" in caplog.text


def test_cache_root_cleanup_handles_directory_becoming_nonempty(tmp_path, monkeypatch):
    cache_root = tmp_path / "embeddings" / "model"
    cache_root.mkdir(parents=True)
    original_rmdir = Path.rmdir

    def concurrent_file(self):
        if self == cache_root:
            (self / "new-file").touch()
        original_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", concurrent_file)
    _remove_empty_cache_roots(cache_root)

    assert (cache_root / "new-file").exists()


def test_evaluator_accumulates_tasks_and_replays_cached_scores(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config, module = _tiny_config()
    checkpoint = tmp_path / "best-step-12.ckpt"
    torch.save({"state_dict": module.state_dict(), "global_step": 12}, checkpoint)
    artifact = export_hear_artifact(
        checkpoint_path=checkpoint,
        training_config=config,
        experiment_name="incremental-run",
        training_experiment="best_rq_2_1/default",
        output_dir=tmp_path / "artifacts",
        validation_seconds=0.01,
    )
    hear_root = tmp_path / "data" / "HEAR" / "2021.3"
    _managed_synthetic_task(hear_root, "gunshot_triangulation")
    _managed_synthetic_task(hear_root, "beijing_opera")
    evaluated: list[str] = []

    def fake_evaluate_task(**kwargs):
        evaluated.append(str(kwargs["metadata"]["task_name"]))
        return {
            "test": {"test_top1_acc": 0.75},
            "hparams": {},
            "postprocessing": {},
            "score_mode": "max",
        }

    monkeypatch.setattr("src.hear.evaluator.evaluate_task", fake_evaluate_task)
    monkeypatch.setattr(
        "src.hear.evaluator.build_official_grid",
        lambda grid_points, metadata: [],
    )
    monkeypatch.setattr("src.hear.evaluator._log_wandb", lambda **kwargs: None)

    first = run_hear_evaluation(
        artifact_path=artifact,
        tasks=["gunshot_triangulation"],
        hear_root=hear_root,
        results_root=tmp_path / "logs",
        extraction_preset="native_one_phase",
        grid_points=1,
        wandb_mode="offline",
        console=Console(width=110, color_system=None),
    )
    legacy_payload = json.loads(first.read_text())
    legacy_payload["schema_version"] = 1
    legacy_payload.pop("evaluation_fingerprint")
    legacy_payload["run_fingerprint"] = "legacy-task-selection-fingerprint"
    legacy_payload["configuration"].pop("task_runtime", None)
    legacy_payload["configuration"]["runtime"] = {
        "device_type": "cuda",
        "torch_version": "legacy-version",
    }
    first.write_text(json.dumps(legacy_payload))
    second_output = StringIO()
    second_console = Console(
        record=True,
        width=110,
        color_system=None,
        file=second_output,
    )
    second = run_hear_evaluation(
        artifact_path=artifact,
        tasks=["beijing_opera"],
        hear_root=hear_root,
        results_root=tmp_path / "logs",
        extraction_preset="native_one_phase",
        grid_points=1,
        wandb_mode="offline",
        console=second_console,
    )

    assert second == first
    assert evaluated == ["gunshot_triangulation", "beijing_opera"]
    payload = json.loads(second.read_text())
    assert set(payload["task_results"]) == {
        "gunshot_triangulation",
        "beijing_opera",
    }
    assert "Gunshot Triangulation" in second_output.getvalue()
    assert "Beijing Opera Percussion" in second_output.getvalue()
    assert "beijing_opera (complete)" in second_output.getvalue()
    assert not (hear_root / "cache" / "embeddings").exists()

    stale_cache = (
        hear_root
        / "cache"
        / "embeddings"
        / payload["result_id"]
        / "gunshot_triangulation"
    )
    stale_cache.mkdir(parents=True)
    (stale_cache / "embeddings.f32").write_bytes(b"stale")

    def fail_if_encoder_loaded(*args, **kwargs):
        raise AssertionError("cached scores should not load the encoder")

    monkeypatch.setattr(
        "src.hear.evaluator.load_hear_artifact",
        fail_if_encoder_loaded,
    )
    shutil.rmtree(hear_root / "tasks" / "gunshot_triangulation")
    (hear_root / "manifests" / "gunshot_triangulation.complete.json").unlink()
    cached_output = StringIO()
    cached_console = Console(
        record=True,
        width=110,
        color_system=None,
        file=cached_output,
    )
    run_hear_evaluation(
        artifact_path=artifact,
        tasks=["gunshot_triangulation"],
        hear_root=hear_root,
        results_root=tmp_path / "logs",
        extraction_preset="native_one_phase",
        grid_points=1,
        wandb_mode="offline",
        console=cached_console,
    )
    assert evaluated == ["gunshot_triangulation", "beijing_opera"]
    assert "Gunshot Triangulation" in cached_output.getvalue()
    assert not stale_cache.exists()


def test_retained_embeddings_are_reused_with_a_fresh_results_root(
    tmp_path, monkeypatch
):
    config, module = _tiny_config()
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": module.state_dict()}, checkpoint)
    artifact = export_hear_artifact(
        checkpoint_path=checkpoint,
        training_config=config,
        experiment_name="retained",
        training_experiment="best_rq_2_1/default",
        output_dir=tmp_path / "artifacts",
        validation_seconds=0.01,
    )
    hear_root = tmp_path / "hear"
    _managed_synthetic_task(hear_root, "gunshot_triangulation")
    monkeypatch.setattr(
        "src.hear.evaluator.evaluate_task",
        lambda **kwargs: {
            "test": {"test_top1_acc": 0.75},
            "hparams": {},
            "postprocessing": {},
            "score_mode": "max",
        },
    )
    monkeypatch.setattr("src.hear.evaluator._log_wandb", lambda **kwargs: None)
    kwargs = dict(
        artifact_path=artifact,
        tasks=["gunshot_triangulation"],
        hear_root=hear_root,
        extraction_preset="native_one_phase",
        grid_points=1,
        retain_embeddings=True,
    )
    run_hear_evaluation(**kwargs, results_root=tmp_path / "first")
    assert list((hear_root / "cache").rglob("cache-manifest.json"))

    def forbidden(*args, **kwargs):
        raise AssertionError("retained embeddings should avoid encoder inference")

    monkeypatch.setattr(
        "src.hear.evaluator.ArtifactEmbeddingModel.extract_one", forbidden
    )
    run_hear_evaluation(**kwargs, results_root=tmp_path / "second")
