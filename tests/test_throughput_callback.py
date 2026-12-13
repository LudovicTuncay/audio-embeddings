from types import SimpleNamespace

import pytest
import torch

from src.callbacks.throughput_callback import ThroughputCallback


class _Module:
    def __init__(self) -> None:
        self.logged: list[tuple[str, float, dict[str, object]]] = []

    def log(self, name: str, value: float, **kwargs: object) -> None:
        self.logged.append((name, value, kwargs))


def _trainer(*, global_step: int, world_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        global_step=global_step,
        log_every_n_steps=10,
        world_size=world_size,
        strategy=SimpleNamespace(root_device=torch.device("cpu")),
    )


def test_logs_step_and_global_sample_throughput_at_trainer_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr(
        "src.callbacks.throughput_callback.time.perf_counter", lambda: clock["now"]
    )
    callback = ThroughputCallback()
    module = _Module()
    trainer = _trainer(global_step=0, world_size=4)
    batch = {"waveform": torch.zeros(3, 1, 8)}

    callback.on_train_start(trainer, module)  # type: ignore[arg-type]
    # Each step: 150 ms between batch start and end, then 50 ms fetching the
    # next batch. The window runs from the first start to the tenth end.
    for batch_idx in range(10):
        clock["now"] = 100.0 + 0.2 * batch_idx
        callback.on_train_batch_start(trainer, module, batch, batch_idx)  # type: ignore[arg-type]
        clock["now"] += 0.15
        trainer.global_step = batch_idx + 1
        callback.on_train_batch_end(  # type: ignore[arg-type]
            trainer, module, None, batch, batch_idx
        )

    elapsed = 1.95
    assert [name for name, _, _ in module.logged] == [
        "throughput/steps_per_sec",
        "throughput/samples_per_sec",
        "throughput/data_wait_ms",
        "throughput/data_wait_fraction",
    ]
    values = [value for _, value, _ in module.logged]
    assert values == pytest.approx(
        [10 / elapsed, 120 / elapsed, 1000 * 0.45 / 10, 0.45 / elapsed]
    )
    assert all(metrics["on_step"] is True for _, _, metrics in module.logged)
    assert all(metrics["rank_zero_only"] is True for _, _, metrics in module.logged)


def test_data_wait_excludes_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(
        "src.callbacks.throughput_callback.time.perf_counter", lambda: clock["now"]
    )
    callback = ThroughputCallback(every_n_steps=2)
    module = _Module()
    trainer = _trainer(global_step=0)
    batch = {"waveform": torch.zeros(2, 1, 8)}

    callback.on_train_start(trainer, module)  # type: ignore[arg-type]
    callback.on_train_batch_start(trainer, module, batch, 0)  # type: ignore[arg-type]
    clock["now"] = 1.0
    trainer.global_step = 1
    callback.on_train_batch_end(trainer, module, None, batch, 0)  # type: ignore[arg-type]
    callback.on_validation_start(trainer, module)  # type: ignore[arg-type]
    clock["now"] = 60.0  # validation, then the first batch after it
    callback.on_train_batch_start(trainer, module, batch, 1)  # type: ignore[arg-type]
    clock["now"] = 61.0
    trainer.global_step = 2
    callback.on_train_batch_end(trainer, module, None, batch, 1)  # type: ignore[arg-type]
    clock["now"] = 61.5  # 0.5 s fetching batch 3
    callback.on_train_batch_start(trainer, module, batch, 2)  # type: ignore[arg-type]
    clock["now"] = 62.0
    trainer.global_step = 3
    callback.on_train_batch_end(trainer, module, None, batch, 2)  # type: ignore[arg-type]
    clock["now"] = 62.5
    callback.on_train_batch_start(trainer, module, batch, 3)  # type: ignore[arg-type]
    clock["now"] = 63.0
    trainer.global_step = 4
    callback.on_train_batch_end(trainer, module, None, batch, 3)  # type: ignore[arg-type]

    waits = [v for name, v, _ in module.logged if name == "throughput/data_wait_ms"]
    rates = [v for name, v, _ in module.logged if name == "throughput/steps_per_sec"]
    # Step 2 closes a window from the post-validation start (60 s to 61 s):
    # the 59 s of validation are not input wait. Steps 3-4 (61 s to 63 s) each
    # waited 0.5 s for their batch.
    assert rates == pytest.approx([1.0, 1.0])
    assert waits == pytest.approx([0.0, 500.0])
    fractions = [
        v for name, v, _ in module.logged if name == "throughput/data_wait_fraction"
    ]
    assert fractions == pytest.approx([0.0, 0.5])


def test_rejects_a_batch_without_the_configured_sample_key() -> None:
    callback = ThroughputCallback()
    trainer = _trainer(global_step=1)

    with pytest.raises(TypeError, match="waveform"):
        callback.on_train_batch_end(  # type: ignore[arg-type]
            trainer, _Module(), None, {"target": torch.zeros(2)}, 0
        )


def test_throughput_interval_can_be_less_frequent_than_logger() -> None:
    callback = ThroughputCallback(every_n_steps=100)
    trainer = _trainer(global_step=10)
    assert not callback._should_log(trainer, 10)
    assert not callback._should_log(trainer, 50)
    assert callback._should_log(trainer, 100)
