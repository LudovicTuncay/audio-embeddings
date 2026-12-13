import json
from types import SimpleNamespace

from lightning.pytorch.profilers import SimpleProfiler
import pytest
import torch

from src.callbacks.training_benchmark import TrainingBenchmark


def test_report_excludes_warmup_and_aggregates_all_ranks(tmp_path, monkeypatch):
    times = iter([100.0, 110.0])
    monkeypatch.setattr(
        "src.callbacks.training_benchmark.time.perf_counter", lambda: next(times)
    )
    callback = TrainingBenchmark(str(tmp_path / "benchmark.json"), warmup_steps=1)
    profiler = SimpleProfiler()
    fetch = "[_TrainingEpochLoop].train_dataloader_next"
    trainer = SimpleNamespace(
        global_step=0,
        world_size=2,
        is_global_zero=True,
        profiler=profiler,
        precision="bf16-mixed",
        accumulate_grad_batches=1,
        datamodule=SimpleNamespace(batch_size=4, num_workers=8, prefetch_factor=2),
        strategy=SimpleNamespace(
            root_device=torch.device("cpu"),
            barrier=lambda *args: None,
            all_gather=lambda values: torch.stack(
                [values, values * values.new_tensor([1.2, 1, 2, 1])]
            ),
        ),
    )
    module = SimpleNamespace(
        hparams={"compile": True, "compile_options": {"dynamic": "auto"}}
    )
    batch = {"waveform": torch.zeros(4, 1, 16)}
    callback.on_train_start(trainer, module)
    profiler.recorded_durations[fetch].append(5.0)
    trainer.global_step = 1
    callback.on_train_batch_end(trainer, module, None, batch, 0)
    for step in (2, 3):
        trainer.global_step = step
        profiler.recorded_durations[fetch].append(0.5)
        callback.on_train_batch_end(trainer, module, None, batch, step - 1)
    callback.on_train_end(trainer, module)
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert report["global_samples"] == 16
    assert report["measured_optimizer_steps"] == 2
    assert report["elapsed_seconds"] == 12.0
    assert report["global_samples_per_second"] == pytest.approx(16 / 12)
    assert [rank["input_fetch_seconds"] for rank in report["ranks"]] == [1, 2]


def test_benchmark_recipe_runs_training_and_writes_report_on_cpu(tmp_path):
    from tests.test_train import _run_train_command

    result = _run_train_command(
        tmp_path,
        extra_overrides=[
            "experiment=best_rq_2_2/profiling/vit_l",
            "model.compile=false",
            "model.optimizer.fused=false",
            "model.quantizer.type=random",
            "model.quantizer.artifact_path=null",
            "model.vocab_size=8",
            "model.codebook_dim=4",
            "model.net.patch_embed.hmlp_kernel_schedule=null",
            "model.train_metric_interval=2",
            "trainer.log_every_n_steps=1",
            "callbacks.benchmark.warmup_steps=1",
            "+callbacks.benchmark.stop_after_steps=4",
            "~data.return_keys",
            "~data.train_drop_last",
            "~data.prefetch_factor",
        ],
        trainer_overrides=[
            "trainer.max_steps=100",
            "+trainer.max_epochs=1",
            "+trainer.limit_train_batches=20",
            "trainer.limit_val_batches=0",
            "trainer.num_sanity_val_steps=0",
        ],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert report["measured_optimizer_steps"] == 3
    assert report["global_samples"] == 6
    assert report["global_samples_per_second"] > 0


def test_stop_budget_must_leave_measured_steps(tmp_path):
    with pytest.raises(ValueError, match="exceed warmup_steps"):
        TrainingBenchmark(
            str(tmp_path / "benchmark.json"), warmup_steps=100, stop_after_steps=100
        )
