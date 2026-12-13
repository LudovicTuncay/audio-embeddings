from pathlib import Path

import hydra
from hydra import compose
from hydra import initialize
from omegaconf import OmegaConf
import pytest

from slurm_scripts.submit_naming import generate_wandb_name
from slurm_scripts.submit_timing import resolve_qos_and_max_time
from src.train import _multitarget_plan
from src.utils.lr_schedulers import LinearWarmupCosineDecay
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay
from src.utils.wsd_multitarget import build_wsd_multitarget_plan


@pytest.mark.parametrize("audioset_pct", [0, 25, 50, 75])
def test_yt1b_suite_instantiates_loaders_and_identifies_runs(
    audioset_pct: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    variant = "default" if audioset_pct == 0 else f"audioset_{audioset_pct}"
    experiment = f"best_rq_2_2/yt1b/{variant}"
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
        baseline = compose(
            config_name="train", overrides=["experiment=best_rq_2_2/default"]
        )

    # The suite changes sampling and runtime cadence, not the production model.
    assert OmegaConf.to_container(cfg.model) == OmegaConf.to_container(baseline.model)
    assert cfg.trainer.max_steps == 200000
    assert cfg.trainer.val_check_interval == 10000
    assert cfg.trainer.check_val_every_n_epoch is None
    assert cfg.callbacks.model_checkpoint.every_n_train_steps == 5000
    assert cfg.callbacks.model_checkpoint.every_n_epochs == 0
    assert cfg.callbacks.model_checkpoint.save_on_train_epoch_end is False
    assert cfg.callbacks.model_checkpoint.save_last is True

    # Instantiation catches leaked AudioSet-only kwargs in streaming loaders.
    datamodule = hydra.utils.instantiate(cfg.data)
    assert datamodule.batch_size == 256
    assert datamodule.num_workers == 8
    if audioset_pct == 0:
        assert datamodule.data_dir == tmp_path / "data" / "YT-Temporal-1B"
    else:
        assert datamodule.source_names == ["audioset", "yt1b"]
        assert datamodule.weights == [audioset_pct / 100, 1 - audioset_pct / 100]
        assert datamodule.validation_source == "audioset"
        assert datamodule.test_source == "audioset"
        assert datamodule.sources[1].data_dir == tmp_path / "data" / "YT-Temporal-1B"

    ratio = f"yt1b-{100 - audioset_pct}pct-audioset-{audioset_pct}pct"
    assert ratio in cfg.logger.wandb.name
    assert "200000steps" in cfg.logger.wandb.name
    config_path = Path(__file__).resolve().parents[1] / "configs" / "experiment"
    slurm_name = generate_wandb_name(str(config_path / f"{experiment}.yaml"), 1)
    assert ratio in slurm_name
    assert "200k" in slurm_name

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "24")
    assert cfg.data.num_workers == 24


def test_vit_l_20pct_audioset_wsd_2m_recipe(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    # This recipe pins the measured worker count instead of deriving it from CPUs.
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    experiment = "best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m"
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])

    data = hydra.utils.instantiate(cfg.data)
    assert data.source_names == ["audioset", "yt1b"]
    assert data.weights == [0.2, 0.8]
    assert data.num_workers == 24
    assert data.batch_size == 64
    assert data.drop_last and data.persistent_workers and data.pin_memory
    assert data.validation_source == "audioset"
    assert cfg.trainer.devices == 4
    assert cfg.trainer.num_nodes == 1
    assert cfg.trainer.strategy == "ddp"
    assert cfg.trainer.precision == "bf16-mixed"
    assert cfg.trainer.accumulate_grad_batches == 1
    assert cfg.trainer.max_steps == 2000000
    assert cfg.trainer.val_check_interval == 10000
    assert cfg.callbacks.model_checkpoint.every_n_train_steps == 5000
    assert cfg.model.net.patch_embed.embed_dim == 1024
    assert cfg.model.net.encoder.embed_dim == 1024
    assert cfg.model.net.encoder.depth == 24
    assert cfg.model.net.encoder.num_heads == 16
    assert list(cfg.model.net.masking.mask_ratio) == [0.8, 0.8]
    schedule = cfg.model.lr_scheduler
    assert schedule.type == "warmup_stable_decay"
    plan = build_wsd_multitarget_plan(OmegaConf.to_container(schedule, resolve=True))
    assert [target.target_steps for target in plan.targets] == [
        100000,
        200000,
        300000,
        500000,
        1000000,
        2000000,
    ]
    assert [target.cooldown_steps for target in plan.targets] == [
        10000,
        20000,
        30000,
        50000,
        100000,
        200000,
    ]
    assert plan.fork_steps == (90000, 180000, 270000, 450000, 900000, 1800000)
    assert (
        plan.stable_end_step + sum(target.cooldown_steps for target in plan.targets)
        == 2210000
    )
    decay_start = plan.stable_end_step
    assert schedule.warmup_steps == 10000
    assert decay_start == 1800000
    lr = LinearWarmupStableCosineDecay(
        warmup_steps=schedule.warmup_steps,
        decay_start_step=decay_start,
        total_steps=cfg.trainer.max_steps,
        final_lr_ratio=cfg.model.final_lr_ratio,
    )
    assert lr(10000) == pytest.approx(1.0)
    assert lr(1800000) == pytest.approx(1.0)
    assert lr(1900000) == pytest.approx(0.5005)
    assert lr(2000000) == pytest.approx(0.001)
    name = generate_wandb_name(
        str(
            Path(__file__).resolve().parents[1]
            / "configs/experiment"
            / f"{experiment}.yaml"
        ),
        4,
    )
    assert "yt1b-80pct-audioset-20pct" in name
    assert "2m" in name
    assert resolve_qos_and_max_time("60:00:00") == ("qos_gpu_h100-t4", "02:11:50:00")


def test_vit_l_20pct_audioset_cosine_2m_recipe(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    experiment = "best_rq_2_2/yt1b/audioset_20_vit_l_cosine_2m"
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
        wsd = compose(
            config_name="train",
            overrides=["experiment=best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m"],
        )

    # Change the schedule without changing data, architecture, or effective batch.
    for key in ("data", "trainer"):
        assert OmegaConf.to_container(cfg[key]) == OmegaConf.to_container(wsd[key])
    for key in ("net", "optimizer"):
        assert OmegaConf.to_container(cfg.model[key]) == OmegaConf.to_container(
            wsd.model[key]
        )
    assert cfg.data.num_workers == 24
    assert cfg.data.batch_size == 64
    assert _multitarget_plan(cfg) is None
    assert cfg.model.lr_scheduler.type == "cosine"
    assert cfg.model.lr_scheduler.warmup_steps == 10000
    lr = LinearWarmupCosineDecay(
        warmup_steps=cfg.model.lr_scheduler.warmup_steps,
        total_steps=cfg.trainer.max_steps,
        final_lr_ratio=cfg.model.final_lr_ratio,
    )
    assert lr(0) == 0
    assert lr(10000) == pytest.approx(1.0)
    assert lr(1005000) == pytest.approx(0.5005)
    assert lr(2000000) == pytest.approx(0.001)
    checkpoint = cfg.callbacks.model_checkpoint
    assert checkpoint.save_top_k == 0
    assert checkpoint.save_last is True
    assert checkpoint.every_n_train_steps == 5000
    assert "cosine" in cfg.logger.wandb.name
    name = generate_wandb_name(
        str(
            Path(__file__).resolve().parents[1]
            / "configs/experiment"
            / f"{experiment}.yaml"
        ),
        4,
    )
    assert "cosine" in name
    assert "yt1b-80pct-audioset-20pct" in name
    assert "2m" in name
