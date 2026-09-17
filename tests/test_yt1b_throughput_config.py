from hydra import compose
from hydra import initialize


def test_yt1b_throughput_smoke_uses_long_mock_recipe(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=smoke/yt1b_webdataset_throughput"],
        )

    assert cfg.data._target_.endswith("YT1BWebDatasetDataModule")
    assert cfg.data.batch_size == 256
    assert cfg.data.num_workers == 12
    assert cfg.trainer.max_steps == 10_000
    assert cfg.trainer.limit_train_batches == 10_000
    assert cfg.trainer.limit_val_batches == 0
    assert cfg.trainer.num_sanity_val_steps == 0
    assert cfg.trainer.enable_checkpointing is False
    assert cfg.test is False

    # The throughput ceiling should use the tiny model from the short smoke
    # recipe, not the full BEST-RQ-2.2 training architecture.
    assert cfg.model.net.patch_embed.embed_dim == 32
    assert cfg.model.net.encoder.depth == 1
    assert cfg.model.net.predictor.depth == 1
