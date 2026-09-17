from types import SimpleNamespace

import pytest
from hydra import compose
from hydra import initialize
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

import src.callbacks.rich_progress_bar as progress_bar_module
from src.callbacks.rich_progress_bar import TargetStepsRichProgressBar
from src.callbacks.rich_progress_bar import TargetStepsTQDMProgressBar
from src.callbacks.rich_progress_bar import format_training_progress


def test_rich_progress_bar_config_uses_target_steps_callback() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml")

    callback = instantiate(cfg.callbacks.rich_progress_bar)

    assert isinstance(callback, TargetStepsRichProgressBar)
    assert callback.refresh_rate == cfg.trainer.log_every_n_steps == 10


def test_cluster_experiment_configures_target_steps_progress_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=xares/best_rq_2_2_hmlp"],
        )

    progress_targets = {
        callback.get("_target_")
        for callback in cfg.callbacks.values()
        if callback is not None
    }
    assert (
        "src.callbacks.rich_progress_bar.TargetStepsTQDMProgressBar" in progress_targets
    )
    callback = instantiate(cfg.callbacks.rich_progress_bar)
    assert callback.refresh_rate == cfg.trainer.log_every_n_steps == 10


@pytest.mark.parametrize(
    ("overrides", "expected_refresh_rate"),
    [
        (["experiment=best_rq_2_2/scaling/vit_b"], 50),
        (
            [
                "experiment=xares/best_rq_2_2_hmlp",
                "trainer.log_every_n_steps=200",
            ],
            200,
        ),
    ],
)
def test_progress_refresh_rate_tracks_experiment_logging_interval(
    monkeypatch: pytest.MonkeyPatch,
    overrides: list[str],
    expected_refresh_rate: int,
) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=overrides,
        )

    callback = instantiate(cfg.callbacks.rich_progress_bar)
    assert callback.refresh_rate == cfg.trainer.log_every_n_steps
    assert callback.refresh_rate == expected_refresh_rate


def test_tqdm_progress_metrics_report_global_steps_and_eta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(progress_bar_module, "monotonic", lambda: 100.0)
    callback = TargetStepsTQDMProgressBar()
    callback._training_started_at = 0.0
    trainer = SimpleNamespace(
        estimated_stepping_batches=100,
        global_step=25,
        loggers=[],
        max_steps=100,
        progress_bar_metrics={},
    )

    metrics = callback.get_metrics(trainer, SimpleNamespace())

    assert metrics["steps"] == "25/100"
    assert metrics["ETA"] == "0:05:00"


def test_training_progress_reports_steps_and_eta() -> None:
    progress = format_training_progress(
        current_step=25,
        total_target_steps=100,
        initial_step=0,
        elapsed_seconds=100.0,
    )

    assert progress == "25/100 steps • ETA 0:05:00"


def test_training_progress_eta_uses_steps_completed_since_resume() -> None:
    progress = format_training_progress(
        current_step=60,
        total_target_steps=100,
        initial_step=50,
        elapsed_seconds=100.0,
    )

    assert progress == "60/100 steps • ETA 0:06:40"


def test_training_progress_has_unknown_eta_before_first_step() -> None:
    progress = format_training_progress(
        current_step=0,
        total_target_steps=100,
        initial_step=0,
        elapsed_seconds=100.0,
    )

    assert progress == "0/100 steps • ETA -:--:--"
