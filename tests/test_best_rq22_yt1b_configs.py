from pathlib import Path

import hydra
from hydra import compose
from hydra import initialize
from omegaconf import OmegaConf
import pytest

from slurm_scripts.submit_naming import generate_wandb_name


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
    assert cfg.trainer.val_check_interval == 5000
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
