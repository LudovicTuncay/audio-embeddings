# ruff: noqa: E402
import hashlib
import sys
from types import SimpleNamespace

import pytest
from rich.console import Console

pytest.importorskip("sklearn", reason="install the hear dependency group")

from src.hear.evaluator import _log_wandb
from src.hear.reporting import build_metric_rows
from src.hear.reporting import primary_aggregates
from src.hear.reporting import print_score_tables


def _task_results() -> dict:
    return {
        "gunshot_triangulation": {
            "test": {
                "test_top1_acc": 0.75,
                "test_mAP": 0.60,
                "test_d_prime": 1.62,
            },
            "hparams": {},
            "postprocessing": {},
            "score_mode": "max",
        },
        "beijing_opera": {
            "test": {"test_top1_acc": 0.90},
            "hparams": {},
            "postprocessing": {},
            "score_mode": "max",
        },
        "dcase2016_task2": {
            "test": {
                "test_event_onset_200ms_fms": 0.55,
                "test_segment_1s_er": 0.40,
            },
            "hparams": {},
            "postprocessing": {},
            "score_mode": "max",
        },
    }


def test_rich_tables_show_raw_normalized_and_aggregate_scores() -> None:
    rows = build_metric_rows(_task_results())
    aggregates = primary_aggregates(rows)
    console = Console(record=True, width=110, color_system=None)

    print_score_tables(console, rows, aggregates)
    rendered = console.export_text()

    assert "HEAR task scores" in rendered
    assert "Embed type" in rendered
    assert "scene" in rendered
    assert "event" in rendered
    assert "Normalized ↑" in rendered
    assert "d_prime" not in rendered
    assert "segment_1s_er" not in rendered
    assert "0.8740" not in rendered
    assert " P " not in rendered
    assert "HEAR aggregate scores" in rendered
    assert "Mean of means" in rendered
    assert "3/19" in rendered


def test_wandb_logging_is_metric_only_and_offline(monkeypatch, tmp_path) -> None:
    rows = build_metric_rows(_task_results())
    aggregates = primary_aggregates(rows)
    calls = {}

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}
            self.dir = str(tmp_path / "wandb" / "offline-run-test" / "files")
            self.url = "https://wandb.ai/team/HEAR/runs/test"

        def log(self, values) -> None:
            calls["metrics"] = values

        def finish(self) -> None:
            calls["finished"] = True

    def fake_init(**kwargs):
        calls["init"] = kwargs
        return FakeRun()

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=fake_init, Settings=lambda **kwargs: kwargs),
    )
    location = _log_wandb(
        mode="offline",
        result_id="experiment__step-1-12345678__native_one_phase",
        experiment_name="experiment",
        output_dir=tmp_path,
        configuration={"dataset": {"record_id": 6332517}},
        rows=rows,
        aggregates=aggregates,
    )

    assert calls["init"]["project"] == "HEAR"
    assert calls["init"]["mode"] == "offline"
    assert calls["init"]["group"] == "experiment"
    assert calls["init"]["id"].startswith("hear-v2-")
    assert calls["init"]["allow_val_change"] is True
    assert "task/gunshot_triangulation/raw/top1_acc" in calls["metrics"]
    assert "task/gunshot_triangulation/raw/mAP" not in calls["metrics"]
    assert "task/gunshot_triangulation/normalized/d_prime" not in calls["metrics"]
    assert "task/dcase2016_task2/raw/event_onset_200ms_fms" in calls["metrics"]
    assert "task/dcase2016_task2/raw/segment_1s_er" not in calls["metrics"]
    assert calls["finished"] is True
    assert location == tmp_path / "wandb" / "offline-run-test"


@pytest.mark.parametrize(
    ("result_id", "experiment_name"),
    [
        ("experiment__step-1-12345678__native_one_phase", "experiment"),
        ("r" * 127, "e" * 127),
        ("r" * 128, "e" * 128),
        ("r" * 129, "experiment"),
        ("result", "e" * 129),
        ("r" * 200 + "first", "e" * 200),
        ("r" * 200 + "second", "e" * 200),
    ],
)
def test_wandb_online_mode_resumes_the_stable_evaluation_run(
    monkeypatch,
    tmp_path,
    result_id,
    experiment_name,
) -> None:
    rows = build_metric_rows(_task_results())
    aggregates = primary_aggregates(rows)
    calls = {}

    class FakeRun:
        summary = {}
        url = "https://wandb.ai/team/HEAR/runs/test"

        def log(self, values) -> None:
            pass

        def finish(self) -> None:
            pass

    def fake_init(**kwargs):
        calls.update(kwargs)
        return FakeRun()

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=fake_init, Settings=lambda **kwargs: kwargs),
    )

    location = _log_wandb(
        mode="online",
        result_id=result_id,
        experiment_name=experiment_name,
        output_dir=tmp_path,
        configuration={},
        rows=rows,
        aggregates=aggregates,
    )

    assert calls["mode"] == "online"
    assert calls["resume"] == "allow"
    assert calls["name"] == result_id[:128]
    assert calls["group"] == experiment_name[:128]
    assert len(calls["name"]) <= 128
    assert len(calls["group"]) <= 128
    assert (
        calls["id"] == f"hear-v2-{hashlib.sha256(result_id.encode()).hexdigest()[:16]}"
    )
    assert location == "https://wandb.ai/team/HEAR/runs/test"
