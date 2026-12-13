import functools
from types import SimpleNamespace

import pytest
import torch

from src.models.best_rq22_module import BestRQ22Module
from tests.test_best_rq22 import _make_tiny_best_rq22_net


def test_metrics_reduce_once_per_optimizer_window_and_weight_partial_batches() -> None:
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        train_metric_interval=2,
    )
    logged = []
    reduced = []
    model.log = lambda name, value, **kwargs: logged.append((name, value, kwargs))

    def reduce(values, *, reduce_op):
        assert reduce_op == "sum"
        reduced.append(values.clone())
        # Other rank: ce numerator 6 over 3 examples, loss numerator 12 over 3.
        return values + values.new_tensor([6, 12, 3, 3])

    trainer = SimpleNamespace(
        global_step=0,
        is_last_batch=False,
        should_stop=False,
        max_steps=10,
        strategy=SimpleNamespace(reduce=reduce),
    )
    model._trainer = trainer
    model.on_train_start()
    # Four microbatches, two optimizer updates; the last microbatch is smaller.
    for index, (step, size, value) in enumerate(
        [(0, 2, 1), (1, 2, 3), (1, 2, 5), (2, 1, 7)]
    ):
        loss = torch.tensor(float(value), requires_grad=True)
        model._log_stage_metric("loss", loss, stage="train", batch_size=size)
        model._log_stage_metric("ce_loss", loss / 2, stage="train", batch_size=size)
        trainer.global_step = step
        model.on_train_batch_end(None, None, index)
        if index < 3:
            assert not reduced
    assert len(reduced) == 1
    assert not reduced[0].requires_grad
    windows = {name: value for name, value, _ in logged if name.endswith("_step")}
    assert windows["train/loss_step"].item() == pytest.approx((25 + 12) / 10)
    assert windows["train/ce_loss_step"].item() == pytest.approx((12.5 + 6) / 10)
    assert all(
        kwargs["on_step"] is False and kwargs["sync_dist"] is True
        for name, _, kwargs in logged
        if name.endswith("_epoch")
    )
    assert all(
        kwargs["sync_dist"] is False
        for name, _, kwargs in logged
        if name.endswith("_step")
    )
    assert not model._train_metric_sums


@pytest.mark.parametrize("ending", ["is_last_batch", "should_stop", "max_steps"])
def test_short_final_metric_window_is_flushed(ending: str) -> None:
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        train_metric_interval=100,
    )
    logged = []
    model.log = lambda name, value, **kwargs: logged.append((name, value))
    trainer = SimpleNamespace(
        global_step=0,
        is_last_batch=False,
        should_stop=False,
        max_steps=1000,
        strategy=SimpleNamespace(reduce=lambda value, **kwargs: value),
    )
    model._trainer = trainer
    model.on_train_start()
    model._log_stage_metric("loss", torch.tensor(3.0), stage="train", batch_size=2)
    trainer.global_step = 1
    setattr(trainer, ending, 1 if ending == "max_steps" else True)
    model.on_train_batch_end(None, None, 0)
    assert logged[-1][0] == "train/loss_step"
    assert logged[-1][1].item() == 3.0
    # Shown in the progress bar as a host float, not a per-step prog_bar tensor.
    assert model.progress_bar_scalars == {"train/loss_step": 3.0}


def test_progress_bars_show_window_loss_without_prog_bar_tensors() -> None:
    from src.callbacks.rich_progress_bar import TargetStepsRichProgressBar
    from src.callbacks.rich_progress_bar import TargetStepsTQDMProgressBar

    module = SimpleNamespace(progress_bar_scalars={"train/loss_step": 2.5})
    trainer = SimpleNamespace(
        progress_bar_metrics={},
        loggers=[],
        max_steps=10,
        global_step=0,
    )
    for bar in (TargetStepsTQDMProgressBar(), TargetStepsRichProgressBar()):
        metrics = bar.get_metrics(trainer, module)
        assert metrics["train/loss_step"] == 2.5


def test_validation_logging_does_not_enter_training_window() -> None:
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        train_metric_interval=100,
    )
    logged = []
    model.log = lambda name, value, **kwargs: logged.append((name, kwargs))
    model._log_stage_metric("ce_loss", torch.tensor(2.0), stage="val", batch_size=2)
    assert logged == [
        (
            "val/ce_loss",
            dict(
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=2,
                sync_dist=True,
            ),
        )
    ]
    assert not model._train_metric_sums
