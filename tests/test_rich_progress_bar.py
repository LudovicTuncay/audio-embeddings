from types import SimpleNamespace

import pytest
from hydra import compose
from hydra import initialize
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from src.callbacks.rich_progress_bar import TargetStepsRichProgressBar
from src.callbacks.rich_progress_bar import TargetStepsTQDMProgressBar
from src.callbacks.rich_progress_bar import TrainingRateEstimator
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


def _feed(
    estimator: TrainingRateEstimator, start: float, steps: range, dt: float
) -> float:
    now = start
    for step in steps:
        now += dt
        estimator.on_train_batch_start(now=now - dt)
        estimator.on_train_batch_end(step=step, now=now)
    return now


def test_rate_ignores_start_up_once_it_leaves_the_window() -> None:
    estimator = TrainingRateEstimator(window_seconds=60.0)
    estimator.reset(step=0, now=0.0)
    # Compilation: the first step takes four minutes.
    estimator.on_train_batch_start(now=0.0)
    estimator.on_train_batch_end(step=1, now=240.0)
    assert estimator.steps_per_second() is None

    _feed(estimator, 240.0, range(2, 400), dt=0.25)

    assert estimator.steps_per_second() == pytest.approx(4.0)
    assert estimator.eta_seconds(399, 1399) == pytest.approx(250.0)


def test_validation_pauses_are_excluded_from_rate_and_added_to_eta() -> None:
    estimator = TrainingRateEstimator(window_seconds=60.0)
    estimator.reset(step=0, now=0.0)
    now = _feed(estimator, 0.0, range(1, 101), dt=0.5)
    for _ in range(2):
        last = estimator._samples[-1][1]
        estimator.on_validation_start(step=last, now=now)
        now += 30.0  # validation + checkpointing
        now = _feed(estimator, now, range(last + 1, last + 101), dt=0.5)

    assert estimator.steps_per_second() == pytest.approx(2.0)
    # 700 steps left at 2 steps/s, plus 7 validations of 30 s every 100 steps.
    assert estimator.eta_seconds(300, 1000) == pytest.approx(350.0 + 210.0)


def test_rate_is_unknown_before_enough_steps() -> None:
    estimator = TrainingRateEstimator(min_window_steps=10)
    estimator.reset(step=50, now=0.0)
    _feed(estimator, 0.0, range(51, 55), dt=1.0)

    assert estimator.steps_per_second() is None
    assert estimator.eta_seconds(54, 100) is None


def test_tqdm_progress_metrics_report_global_steps_rate_and_eta() -> None:
    callback = TargetStepsTQDMProgressBar()
    callback._training_started = True
    callback.rate_estimator.reset(step=0, now=0.0)
    _feed(callback.rate_estimator, 0.0, range(1, 26), dt=4.0)
    trainer = SimpleNamespace(
        estimated_stepping_batches=100,
        global_step=25,
        loggers=[],
        max_steps=100,
        progress_bar_metrics={},
    )

    metrics = callback.get_metrics(trainer, SimpleNamespace())

    assert list(metrics)[:3] == ["steps", "steps/s", "ETA"]
    assert metrics["steps"] == "25/100"
    assert metrics["steps/s"] == "0.25"
    assert metrics["ETA"] == "0:05:00"


def test_training_progress_reports_steps_and_eta() -> None:
    progress = format_training_progress(
        current_step=25, total_target_steps=100, eta_seconds=300.0
    )

    assert progress == "25/100 steps • ETA 0:05:00"


def test_training_progress_has_unknown_eta_without_a_rate() -> None:
    progress = format_training_progress(
        current_step=0, total_target_steps=100, eta_seconds=None
    )

    assert progress == "0/100 steps • ETA -:--:--"


@pytest.mark.parametrize(
    "callback_cls", [TargetStepsTQDMProgressBar, TargetStepsRichProgressBar]
)
def test_estimator_tracks_a_real_fit(callback_cls, tmp_path) -> None:
    from lightning import Trainer
    from lightning.pytorch.demos.boring_classes import BoringModel

    callback = callback_cls()
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_steps=30,
        val_check_interval=10,
        limit_val_batches=2,
        num_sanity_val_steps=2,
        callbacks=[callback],
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    trainer.fit(BoringModel())

    estimator = callback.rate_estimator
    # The sanity check is not a training pause; the three fit validations are.
    assert estimator._validation_steps == [10, 20, 30]
    assert len(estimator._pauses) == 2
    assert estimator._samples[-1][1] == 30
