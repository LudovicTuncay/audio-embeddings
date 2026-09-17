# ruff: noqa: E402
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from rich.console import Console

pytest.importorskip("sklearn", reason="install the hear dependency group")

from src.hear.progress import ProbeProgressRenderer
from src.hear.probe import ProbeConfig
from src.hear.probe import ProbeProgress
from src.hear.probe import _test_postprocessing
from src.hear.probe import build_official_grid
from src.hear.probe import evaluate_task
from src.hear.probe import resolve_parallel_probe_workers
from src.hear.probe import validate_module_device
from src.hear.scoring import compute_scene_scores
from src.hear.scoring import compute_event_scores
from src.hear.task_data import SplitArrays
from src.hear.task_data import data_splits_from_metadata


def test_official_grid_is_deterministic_and_contains_both_depths() -> None:
    first = build_official_grid(grid_points=8)
    second = build_official_grid(grid_points=8)

    assert first == second
    assert len(first) == 8
    assert {config.hidden_layers for config in first} == {1, 2}
    assert all(config.hidden_dim == 1024 for config in first)
    assert all(config.batch_size == 1024 for config in first)
    assert all(config.max_epochs == 500 for config in first)
    assert [
        (config.hidden_layers, config.lr, config.initialization) for config in first
    ] == [
        (1, 1e-4, "xavier_normal"),
        (2, 1e-3, "xavier_uniform"),
        (1, 1e-3, "xavier_normal"),
        (1, 3.2e-4, "xavier_normal"),
        (2, 3.2e-4, "xavier_normal"),
        (2, 3.2e-4, "xavier_uniform"),
        (2, 3.2e-3, "xavier_normal"),
        (2, 3.2e-3, "xavier_uniform"),
    ]


def test_parallel_probe_workers_respect_free_memory_and_user_cap(monkeypatch) -> None:
    configurations = build_official_grid(grid_points=8)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (5 * gib, 8 * gib))
    arguments = {
        "configurations": configurations,
        "input_dim": 768,
        "output_dim": 50,
        "device": torch.device("cuda"),
        "gpu_memory_reserve_bytes": gib,
        "min_gpu_memory_per_worker_bytes": gib,
    }

    assert resolve_parallel_probe_workers(max_parallel=0, **arguments) == 4
    assert resolve_parallel_probe_workers(max_parallel=2, **arguments) == 2
    assert (
        resolve_parallel_probe_workers(
            max_parallel=0,
            **{**arguments, "device": torch.device("cpu")},
        )
        == 1
    )


def test_official_fold_rotation() -> None:
    metadata = {
        "split_mode": "presplit_kfold",
        "splits": ["fold02", "fold00", "fold01"],
    }
    assert data_splits_from_metadata(metadata) == [
        {"train": ["fold02"], "valid": ["fold01"], "test": ["fold00"]},
        {"train": ["fold00"], "valid": ["fold02"], "test": ["fold01"]},
        {"train": ["fold01"], "valid": ["fold00"], "test": ["fold02"]},
    ]


def test_scene_scores_match_hear_names() -> None:
    predictions = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    targets = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = compute_scene_scores(
        ["top1_acc", "mAP", "aucroc", "d_prime"],
        predictions,
        targets,
    )
    assert scores["top1_acc"] == 1.0
    assert scores["mAP"] == 1.0
    assert scores["aucroc"] == 1.0
    assert scores["d_prime"] == pytest.approx(float("inf"))


def test_event_scores_match_hear_names() -> None:
    events = {"clip.wav": [{"label": "hit", "start": 100.0, "end": 400.0}]}
    scores = compute_event_scores(
        ["event_onset_200ms_fms", "segment_1s_er"],
        events,
        events,
        {"hit": 0},
    )
    assert scores["event_onset_200ms_fms"] == pytest.approx(1.0)
    assert scores["event_onset_200ms_fms_precision"] == pytest.approx(1.0)
    assert scores["segment_1s_er"] == pytest.approx(0.0)


def test_event_postprocessing_never_selects_on_test_data() -> None:
    metadata = {
        "embedding_type": "event",
        "use_scoring_for_early_stopping": False,
        "evaluation_params": {
            "event_postprocessing_grid": {
                "median_filter_ms": [250],
                "min_duration": [125, 250],
            }
        },
    }
    with pytest.raises(ValueError, match="exactly one"):
        _test_postprocessing(metadata, {})
    metadata["evaluation_params"]["event_postprocessing_grid"]["min_duration"] = [125]
    assert _test_postprocessing(metadata, {}) == {
        "median_filter_ms": 250.0,
        "min_duration": 125.0,
    }


def test_synthetic_scene_protocol_selects_and_tests_once(tmp_path: Path) -> None:
    label_to_idx = {"negative": 0, "positive": 1}
    splits: dict[str, SplitArrays] = {}
    generator = np.random.default_rng(3)
    for name, count in (("train", 32), ("valid", 12), ("test", 12)):
        values = generator.normal(size=(count, 4)).astype(np.float32)
        labels = (values[:, 0] > 0).astype(np.int64)
        targets = np.eye(2, dtype=np.float32)[labels]
        splits[name] = SplitArrays(
            embeddings=values,
            targets=targets,
            filenames=[f"{name}-{index}.wav" for index in range(count)],
            timestamps_ms=None,
        )

    metadata = {
        "task_name": "synthetic_scene",
        "embedding_type": "scene",
        "prediction_type": "multiclass",
        "evaluation": ["top1_acc"],
        "split_mode": "trainvaltest",
        "splits": ["train", "valid", "test"],
    }
    configs = [
        ProbeConfig(
            hidden_layers=1,
            hidden_dim=8,
            dropout=0.1,
            lr=0.01,
            patience=2,
            max_epochs=8,
            check_val_every_n_epoch=1,
            batch_size=16,
            initialization="xavier_uniform",
        ),
        ProbeConfig(
            hidden_layers=2,
            hidden_dim=8,
            dropout=0.1,
            lr=0.01,
            patience=2,
            max_epochs=8,
            check_val_every_n_epoch=1,
            batch_size=16,
            initialization="xavier_uniform",
        ),
    ]
    progress_events: list[ProbeProgress] = []
    result = evaluate_task(
        metadata=metadata,
        label_to_idx=label_to_idx,
        splits=splits,
        device=torch.device("cpu"),
        probe_configs=configs,
        progress_callback=progress_events.append,
        test_prediction_path=tmp_path / "test.predictions.json",
        load_data_in_memory=True,
        max_ram_cache_bytes=1024**2,
    )

    assert result["score_mode"] == "max"
    assert result["ram_cached_embeddings"] is True
    assert result["ram_cache_bytes"] > 0
    assert set(result) >= {"test", "hparams", "postprocessing"}
    assert 0.0 <= result["test"]["test_top1_acc"] <= 1.0
    prediction_payload = json.loads((tmp_path / "test.predictions.json").read_text())
    assert prediction_payload["score_mode"] == "max"
    assert progress_events[0].stage == "preparing"
    assert any(event.stage == "training" for event in progress_events)
    validation_events = [
        event for event in progress_events if event.stage == "validating"
    ]
    assert validation_events
    assert all(event.total is None for event in validation_events)
    configuration_events = [
        event for event in progress_events if event.stage == "configurations"
    ]
    assert [(event.completed, event.total) for event in configuration_events] == [
        (0, 2),
        (1, 2),
        (2, 2),
    ]
    run_events = [event for event in progress_events if event.stage == "run"]
    assert len([event for event in run_events if event.completed == 0]) == 2
    assert all(event.total == 8 for event in run_events)
    assert any(event.completed > 0 for event in run_events)
    assert any(event.stage == "testing" for event in progress_events)
    assert progress_events[-1].stage == "complete"
    assert all(event.task_name == "synthetic_scene" for event in progress_events)


def test_probe_progress_renderer_shows_current_stage() -> None:
    console = Console(record=True, width=120, color_system=None)

    with ProbeProgressRenderer(console) as progress:
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "configurations",
                0,
                8,
                "hyperparameter grid",
            )
        )
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "run",
                12,
                500,
                "selection config 3/8",
            )
        )
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "training",
                4,
                4,
                "selection config 3/8 · epoch 12/500",
            )
        )
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "validating",
                0,
                None,
                "selection config 3/8 · epoch 12/500",
            )
        )
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "configurations",
                3,
                8,
                "hyperparameter grid",
            )
        )
        assert len(progress.progress.tasks) == 3
        run_row = progress.rows[("beehive_states [cuda:0]", "run")]
        run_task = next(task for task in progress.progress.tasks if task.id == run_row)
        assert (run_task.completed, run_task.total) == (12, 500)
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "run_complete",
                40,
                40,
                "selection config 3/8 · early stopped at epoch 40/500",
            )
        )
        completed_run_row = progress.rows[("beehive_states [cuda:0]", "run")]
        completed_run = next(
            task for task in progress.progress.tasks if task.id == completed_run_row
        )
        assert completed_run.finished
        progress.update(
            ProbeProgress(
                "beehive_states [cuda:0]",
                "run",
                0,
                500,
                "selection config 4/8",
            )
        )
        assert progress.rows[("beehive_states [cuda:0]", "run")] != run_row
        assert len(progress.progress.tasks) == 3
        row = progress.rows[("beehive_states [cuda:0]", "epoch")]
        task = next(task for task in progress.progress.tasks if task.id == row)
        assert task.total is None

    rendered = console.export_text()
    assert "beehive_states [cuda:0]" in rendered
    assert "epoch validation" in rendered
    assert "selection config 3/8" in rendered
    assert "0/?" in rendered
    assert "configurations" in rendered
    assert "3/8" in rendered
    assert "selection config 4/8" in rendered


def test_module_device_validation_checks_actual_parameters() -> None:
    module = torch.nn.Linear(2, 2)

    validate_module_device(module, torch.device("cpu"), role="probe")
    with pytest.raises(RuntimeError, match="requested meta, got cpu"):
        validate_module_device(module, torch.device("meta"), role="probe")
