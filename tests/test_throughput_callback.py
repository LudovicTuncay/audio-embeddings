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
    times = iter([100.0, 102.0])
    monkeypatch.setattr(
        "src.callbacks.throughput_callback.time.perf_counter", lambda: next(times)
    )
    callback = ThroughputCallback()
    module = _Module()
    trainer = _trainer(global_step=0, world_size=4)
    batch = {"waveform": torch.zeros(3, 1, 8)}

    callback.on_train_start(trainer, module)  # type: ignore[arg-type]
    callback.on_train_batch_start(trainer, module, batch, 0)  # type: ignore[arg-type]
    for batch_idx in range(10):
        trainer.global_step = batch_idx + 1
        callback.on_train_batch_end(  # type: ignore[arg-type]
            trainer, module, None, batch, batch_idx
        )

    assert [(name, value) for name, value, _ in module.logged] == [
        ("throughput/steps_per_sec", 5.0),
        ("throughput/samples_per_sec", 60.0),
    ]
    assert all(metrics["on_step"] is True for _, _, metrics in module.logged)
    assert all(metrics["rank_zero_only"] is True for _, _, metrics in module.logged)


def test_rejects_a_batch_without_the_configured_sample_key() -> None:
    callback = ThroughputCallback()
    trainer = _trainer(global_step=1)

    with pytest.raises(TypeError, match="waveform"):
        callback.on_train_batch_end(  # type: ignore[arg-type]
            trainer, _Module(), None, {"target": torch.zeros(2)}, 0
        )
