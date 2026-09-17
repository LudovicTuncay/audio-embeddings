from src.utils.lr_schedulers import LinearWarmupCosineDecay
from src.utils.lr_schedulers import LinearWarmupStable
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay


def test_lr_scheduler_warmup_increases_linearly() -> None:
    scheduler = LinearWarmupCosineDecay(
        warmup_steps=4,
        total_steps=20,
        final_lr_ratio=0.1,
    )

    values = [scheduler(step) for step in range(4)]

    assert values[0] == 0.0
    assert values[1] > values[0]
    assert values[2] > values[1]
    assert values[3] > values[2]


def test_lr_scheduler_decay_stays_within_bounds() -> None:
    final_lr_ratio = 0.2
    scheduler = LinearWarmupCosineDecay(
        warmup_steps=2,
        total_steps=10,
        final_lr_ratio=final_lr_ratio,
    )

    values = [scheduler(step) for step in range(0, 16)]

    assert all(final_lr_ratio <= value <= 1.0 for value in values[2:])
    assert abs(scheduler(10) - final_lr_ratio) < 1e-8
    assert abs(scheduler(15) - final_lr_ratio) < 1e-8


def test_warmup_stable_decay_scheduler_holds_then_cools_down() -> None:
    scheduler = LinearWarmupStableCosineDecay(
        warmup_steps=2,
        decay_start_step=8,
        total_steps=10,
        final_lr_ratio=0.1,
    )

    assert scheduler(0) == 0.0
    assert scheduler(1) == 0.5
    assert scheduler(2) == 1.0
    assert scheduler(7) == 1.0
    assert scheduler(8) == 1.0
    assert scheduler(9) == 0.55
    assert scheduler(10) == 0.1
    assert scheduler(15) == 0.1


def test_warmup_stable_decay_scheduler_supports_one_step_smoke_runs() -> None:
    scheduler = LinearWarmupStableCosineDecay(
        warmup_steps=0,
        decay_start_step=0,
        total_steps=1,
        final_lr_ratio=0.1,
    )

    assert scheduler(0) == 1.0
    assert scheduler(1) == 0.1


def test_warmup_stable_scheduler_is_horizon_free_after_warmup() -> None:
    scheduler = LinearWarmupStable(warmup_steps=2)

    assert [scheduler(step) for step in range(6)] == [0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
