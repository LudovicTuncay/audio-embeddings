from pathlib import Path

import hydra
from hydra import compose
from hydra import initialize
from hydra.core.hydra_config import HydraConfig
from hydra.core.global_hydra import GlobalHydra
import pytest
from omegaconf import DictConfig
from omegaconf import OmegaConf
from omegaconf import open_dict
import rootutils


def test_train_config(cfg_train: DictConfig) -> None:
    """Tests the training configuration provided by the `cfg_train` pytest fixture.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert cfg_train.trainer
    assert cfg_train.trainer.log_every_n_steps == 10

    HydraConfig().set_config(cfg_train)

    hydra.utils.instantiate(cfg_train.data)
    hydra.utils.instantiate(cfg_train.model)
    hydra.utils.instantiate(cfg_train.trainer)


def test_train_config_with_mock_data(cfg_train: DictConfig) -> None:
    """The train config should compose and instantiate with mock data overrides."""
    with open_dict(cfg_train):
        cfg_train.data = OmegaConf.create(
            {
                "_target_": "src.data.mock_audioset_datamodule.MockAudioSetDataModule",
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "max_audio_length_sec": 0.1,
                "target_sample_rate": 16000,
                "collate_mode": "pad",
            }
        )

    HydraConfig().set_config(cfg_train)

    datamodule = hydra.utils.instantiate(cfg_train.data)
    model = hydra.utils.instantiate(cfg_train.model)
    trainer = hydra.utils.instantiate(cfg_train.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


@pytest.mark.parametrize(
    ("experiment", "expected_interval"),
    [
        ("local/m4_mock_jepa", 10),
        ("best_rq_2_2/scaling/vit_b", 50),
        ("smoke/yt1b_webdataset_throughput", 200),
    ],
)
def test_experiment_logging_intervals_scale_with_the_new_default(
    experiment: str,
    expected_interval: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.trainer.log_every_n_steps == expected_interval


def test_best_rq3_config_with_mock_data(cfg_train: DictConfig) -> None:
    model_cfg_path = Path(__file__).resolve().parents[1] / "configs/model/best_rq3.yaml"
    best_rq3_cfg = OmegaConf.load(model_cfg_path)

    with open_dict(cfg_train):
        cfg_train.data = OmegaConf.create(
            {
                "_target_": "src.data.mock_audioset_datamodule.MockAudioSetDataModule",
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "max_audio_length_sec": 0.2,
                "target_sample_rate": 16000,
                "collate_mode": "pad",
            }
        )
        cfg_train.model = best_rq3_cfg

    HydraConfig().set_config(cfg_train)

    datamodule = hydra.utils.instantiate(cfg_train.data)
    model = hydra.utils.instantiate(cfg_train.model)
    trainer = hydra.utils.instantiate(cfg_train.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


def test_xares_audio_jepa_reproduces_the_published_training_recipe() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=xares/audio_jepa"],
        )

    assert cfg.model._target_ == "src.models.audio_jepa_module.AudioJEPAModule"
    assert cfg.seed == 21072023
    assert cfg.experiment_batch_size == 256
    assert cfg.trainer.max_steps == 200000
    unresolved = OmegaConf.to_container(cfg, resolve=False)
    assert unresolved["data"]["data_dir"] == "${paths.data_dir}"
    assert cfg.data.train_h5 == "AudioSet/full_unbal_bal_train_wav.h5"
    assert cfg.data.val_h5 == "AudioSet/eval_soxrhq.h5"
    assert cfg.logger.wandb.offline is True
    assert cfg.logger.wandb.log_model is False


def test_xares_best_rq_vit_reproduces_the_published_training_recipe() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=xares/best_rq_vit"],
        )

    assert cfg.model._target_ == "src.models.best_rq_module.BestRQModule"
    assert cfg.seed == 21072023
    assert cfg.experiment_batch_size == 256
    assert cfg.trainer.max_steps == 200000
    assert cfg.data.train_h5 == "full_unbal_bal_train_wav.h5"
    assert cfg.data.val_h5 == "eval_soxrhq.h5"
    assert cfg.model.net.encoder.pos_embed_type == "sincos"


def test_xares_best_rq_2_restores_paper_sincos_positions() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=xares/best_rq_2"],
        )

    assert cfg.model._target_ == "src.models.best_rq2_module.BestRQ2Module"
    assert cfg.seed == 21072023
    assert cfg.experiment_batch_size == 256
    assert cfg.trainer.max_steps == 200000
    assert cfg.model.net.encoder.pos_embed_type == "sincos"
    assert cfg.model.net.predictor.pos_embed_type == "sincos"
    assert cfg.model.quantizer.type == "random"
    assert cfg.model.rvq.enabled is False


@pytest.mark.parametrize(
    "experiment",
    ["best_rq_2_1/default", "xares/best_rq_2_1"],
)
def test_best_rq_2_1_configs_use_the_fitted_modern_vit_recipe(
    experiment: str,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    unresolved = OmegaConf.to_container(cfg, resolve=False)
    artifact_path = unresolved["model"]["quantizer"]["artifact_path"]

    assert cfg.model._target_ == "src.models.best_rq2_module.BestRQ2Module"
    assert cfg.seed == 21072023
    assert cfg.experiment_batch_size == 256
    assert cfg.trainer.max_steps == 200000
    assert cfg.model.net.spectrogram.win_length_ms == 64
    assert cfg.model.net.spectrogram.hop_length_ms == 19.53125
    assert cfg.model.net.patch_embed.img_size == [128, 512]
    assert cfg.model.net.patch_embed.patch_size == [128, 4]
    assert cfg.model.net.masking.input_size == [128, 512]
    assert cfg.model.net.masking.patch_size == [128, 4]
    assert cfg.model.net.encoder.num_patches == 128
    assert cfg.model.net.predictor.num_patches == 128
    assert cfg.model.net.encoder.pos_embed_type == "rope"
    assert cfg.model.net.predictor.pos_embed_type == "rope"
    assert cfg.model.net.encoder.rope_mode == "1d"
    assert cfg.model.net.predictor.rope_mode == "1d"
    assert cfg.model.net.encoder.norm_type == "rmsnorm"
    assert cfg.model.net.predictor.norm_type == "rmsnorm"
    assert cfg.model.net.encoder.mlp_type == "swiglu"
    assert cfg.model.net.predictor.mlp_type == "swiglu"
    assert cfg.model.net.encoder.qk_norm is True
    assert cfg.model.net.predictor.qk_norm is True
    assert cfg.model.net.patch_embed.bias is False
    assert cfg.model.net.encoder.qkv_bias is False
    assert cfg.model.net.predictor.qkv_bias is False
    assert cfg.model.z_loss_weight == 1e-4
    assert cfg.model.quantizer.type == "fitted"
    assert artifact_path.endswith(
        "artifacts/codebooks/audioset_best_128x512_128x4_kmeans_2m.pt}"
    )
    assert cfg.model.rvq.enabled is False


@pytest.mark.parametrize(
    (
        "experiment",
        "expected_stem",
        "expected_residual_type",
        "expected_hmlp_schedule",
    ),
    [
        (
            "best_rq_2_2/default",
            "hmlp",
            "standard",
            [[4, 4], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1]],
        ),
        (
            "xares/best_rq_2_2_hmlp",
            "hmlp",
            "standard",
            [[4, 4], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1]],
        ),
        ("best_rq_2_2/attnres", "linear", "full_attnres", None),
        (
            "best_rq_2_2/hmlp_attnres",
            "hmlp",
            "full_attnres",
            [[4, 4], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1]],
        ),
    ],
)
def test_best_rq_2_2_variants_extend_best_rq_2_1(
    experiment: str,
    expected_stem: str,
    expected_residual_type: str,
    expected_hmlp_schedule: list[list[int]] | None,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.model._target_ == "src.models.best_rq22_module.BestRQ22Module"
    assert cfg.model.net.patch_embed.patch_size == [128, 4]
    assert cfg.model.net.patch_embed.stem_type == expected_stem
    assert cfg.model.net.patch_embed.hmlp_kernel_schedule == expected_hmlp_schedule
    assert cfg.model.net.residual_type == expected_residual_type
    assert cfg.model.net.encoder.residual_type == expected_residual_type
    assert cfg.model.net.predictor.residual_type == expected_residual_type
    assert cfg.model.quantizer.type == "fitted"
    assert cfg.model.net.encoder.norm_type == "rmsnorm"
    assert cfg.model.net.predictor.norm_type == "rmsnorm"
    expected_batch_size = 128 if expected_residual_type == "full_attnres" else 256
    assert cfg.experiment_batch_size == expected_batch_size


@pytest.mark.parametrize(
    ("experiment", "expected_max_steps"),
    [
        ("best_rq_2_2/runtime/100k", 100000),
        ("best_rq_2_2/runtime/300k", 300000),
    ],
)
def test_best_rq_2_2_runtime_variants_extend_default(
    experiment: str,
    expected_max_steps: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.model._target_ == "src.models.best_rq22_module.BestRQ22Module"
    assert cfg.model.net.patch_embed.stem_type == "hmlp"
    assert cfg.model.net.masking.mask_ratio == [0.8, 0.8]
    assert cfg.experiment_batch_size == 256
    assert cfg.trainer.max_steps == expected_max_steps
    assert cfg.trainer.precision == "bf16-mixed"


@pytest.mark.parametrize(
    (
        "experiment",
        "expected_embed_dim",
        "expected_depth",
        "expected_num_heads",
        "expected_batch_size",
    ),
    [
        ("best_rq_2_2/scaling/vit_b", 768, 12, 12, 256),
        ("best_rq_2_2/scaling/vit_l", 1024, 24, 16, 64),
        ("best_rq_2_2/scaling/vit_h", 1280, 32, 16, 64),
    ],
)
def test_best_rq_2_2_500k_scaling_variants(
    experiment: str,
    expected_embed_dim: int,
    expected_depth: int,
    expected_num_heads: int,
    expected_batch_size: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.trainer.max_steps == 500000
    assert cfg.model.net.patch_embed.stem_type == "hmlp"
    assert cfg.model.net.masking.mask_ratio == [0.8, 0.8]
    assert cfg.model.net.patch_embed.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.depth == expected_depth
    assert cfg.model.net.encoder.num_heads == expected_num_heads
    assert cfg.model.net.predictor.embed_dim == expected_embed_dim
    assert cfg.model.net.predictor.num_heads == expected_num_heads
    assert cfg.experiment_batch_size == expected_batch_size
    assert cfg.trainer.log_every_n_steps == 50
    assert cfg.trainer.precision == "bf16-mixed"


def test_best_rq_2_2_bf16_precision_config() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/precision/bf16"],
        )

    assert cfg.model._target_ == "src.models.best_rq22_module.BestRQ22Module"
    assert cfg.model.net.patch_embed.stem_type == "hmlp"
    assert cfg.model.net.masking.mask_ratio == [0.8, 0.8]
    assert cfg.trainer.max_steps == 200000
    assert cfg.trainer.precision == "bf16-mixed"
    assert "predict_all_tokens" not in cfg.model
    assert "context_loss" not in cfg.model
    assert "representation" not in cfg.model.net.spectrogram
    assert "add_delta" not in cfg.model.net.spectrogram
    assert "add_delta_delta" not in cfg.model.net.spectrogram


def test_best_rq_2_2_warmup_stable_decay_config() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/lr_schedule/warmup_stable_decay"],
        )

    assert cfg.model._target_ == "src.models.best_rq22_module.BestRQ22Module"
    assert cfg.model.net.patch_embed.stem_type == "hmlp"
    assert cfg.model.net.masking.mask_ratio == [0.8, 0.8]
    assert cfg.model.warmup_pct == 0.05
    assert cfg.model.final_lr_ratio == 0.001
    assert cfg.model.lr_scheduler.type == "warmup_stable_decay"
    assert cfg.model.lr_scheduler.warmup_steps == 10000
    assert cfg.model.lr_scheduler.decay_start_pct == 0.9
    assert cfg.trainer.max_steps == 200000
    assert cfg.trainer.precision == "bf16-mixed"


def test_best_rq_2_2_multitarget_wsd_config() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/lr_schedule/multi_target"],
        )

    assert cfg.model.lr_scheduler.warmup_steps == 10000
    assert list(cfg.model.lr_scheduler.target_steps) == [
        100000,
        200000,
        300000,
        500000,
    ]
    assert cfg.model.lr_scheduler.cooldown_steps == 0.1
    assert cfg.model.lr_scheduler.stable_checkpoint_top_k == 1
    assert cfg.model.lr_scheduler.stable_checkpoint_monitor is None
    assert cfg.trainer.max_steps == 500000


@pytest.mark.parametrize(
    ("experiment", "expected_embed_dim", "expected_depth"),
    [
        ("best_rq_2_2/lr_schedule/multi_target_1m_vit_l", 1024, 24),
        ("best_rq_2_2/lr_schedule/multi_target_1m_vit_h", 1280, 32),
    ],
)
def test_best_rq_2_2_multitarget_1m_scaling_configs(
    experiment: str,
    expected_embed_dim: int,
    expected_depth: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.trainer.max_steps == 1000000
    assert cfg.experiment_batch_size == 64
    assert cfg.experiment_num_workers == 24
    assert cfg.data.num_workers == 24
    assert cfg.data.pin_memory is True
    assert cfg.data.prefetch_factor == 2
    assert cfg.callbacks.model_checkpoint.every_n_train_steps == 10000
    assert cfg.model.net.patch_embed.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.depth == expected_depth
    assert cfg.model.net.encoder.num_heads == 16
    assert cfg.model.net.predictor.embed_dim == expected_embed_dim
    assert cfg.model.net.predictor.num_heads == 16
    assert cfg.model.lr_scheduler.warmup_steps == 10000
    assert list(cfg.model.lr_scheduler.target_steps) == [
        100000,
        200000,
        300000,
        500000,
        1000000,
    ]
    assert cfg.model.lr_scheduler.cooldown_steps == 0.1


@pytest.mark.parametrize(
    ("experiment", "expected_embed_dim", "expected_heads"),
    [
        ("best_rq_2_2/masking/80", 768, 12),
        ("best_rq_2_2/yt1b/audioset_20_vit_l_cosine_2m", 1024, 16),
        ("best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m", 1024, 16),
        ("best_rq_2_2/audioset_200k/ed1536", 1536, 24),
    ],
)
def test_best_rq_2_2_predictor_matches_encoder(
    experiment: str,
    expected_embed_dim: int,
    expected_heads: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])

    assert cfg.model.net.encoder.embed_dim == expected_embed_dim
    assert cfg.model.net.predictor.embed_dim == expected_embed_dim
    assert cfg.model.net.predictor.num_heads == expected_heads
    assert cfg.model.net.predictor.depth == 4


def test_best_rq_2_3_default_uses_distance_weighted_context() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_3/default"],
        )

    assert cfg.model._target_ == "src.models.best_rq23_module.BestRQ23Module"
    assert cfg.model.predict_all_tokens is True
    assert cfg.model.context_loss.enabled is True
    assert cfg.model.context_loss.weight == 0.5
    assert cfg.model.context_loss.distance_weighted is True
    assert cfg.model.context_loss.warmup_start_pct == pytest.approx(0.1)
    assert cfg.model.context_loss.warmup_end_pct == pytest.approx(0.2)
    assert cfg.model.net.spectrogram.complex_log_dynamic_range_db == 80.0


@pytest.mark.parametrize(
    ("experiment", "predict_all_tokens", "context_loss_enabled"),
    [
        ("best_rq_2_3/objective/masked_tokens", False, False),
        ("best_rq_2_3/objective/all_tokens", True, False),
        ("best_rq_2_3/default", True, True),
    ],
)
def test_best_rq_2_3_objective_configs(
    experiment: str,
    predict_all_tokens: bool,
    context_loss_enabled: bool,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.model._target_ == "src.models.best_rq23_module.BestRQ23Module"
    assert cfg.model.predict_all_tokens is predict_all_tokens
    assert cfg.model.context_loss.enabled is context_loss_enabled


@pytest.mark.parametrize(
    (
        "experiment",
        "expected_representation",
        "expected_delta",
        "expected_delta_delta",
        "expected_channels",
    ),
    [
        ("best_rq_2_3/input/complex_mel", "complex_mel", False, False, 2),
        ("best_rq_2_3/input/complex_mel_delta", "complex_mel", True, False, 4),
        ("best_rq_2_3/input/complex_mel_delta2", "complex_mel", False, True, 4),
        (
            "best_rq_2_3/input/complex_mel_delta_delta2",
            "complex_mel",
            True,
            True,
            6,
        ),
        ("best_rq_2_3/input/log_mel_delta", "log_mel", True, False, 2),
        ("best_rq_2_3/input/log_mel_delta2", "log_mel", False, True, 2),
        (
            "best_rq_2_3/input/log_mel_delta_delta2",
            "log_mel",
            True,
            True,
            3,
        ),
    ],
)
def test_best_rq_2_3_multichannel_input_configs(
    experiment: str,
    expected_representation: str,
    expected_delta: bool,
    expected_delta_delta: bool,
    expected_channels: int,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.model._target_ == "src.models.best_rq23_module.BestRQ23Module"
    assert cfg.model.predict_all_tokens is True
    assert cfg.model.context_loss.enabled is True
    assert cfg.model.quantizer.type == "fitted"
    assert cfg.model.net.spectrogram.representation == expected_representation
    assert cfg.model.net.spectrogram.add_delta is expected_delta
    assert cfg.model.net.spectrogram.add_delta_delta is expected_delta_delta
    assert cfg.model.net.patch_embed.in_chans == expected_channels
    unresolved = OmegaConf.to_container(cfg, resolve=False)
    assert f"_{expected_channels}ch_kmeans_2m.pt" in str(
        unresolved["model"]["quantizer"]["artifact_path"]
    )


@pytest.mark.parametrize(
    ("experiment", "expected_width", "expected_num_patches"),
    [
        ("best_rq_2/audioset/time_resolution/2x", 512, 256),
        ("best_rq_2/audioset/time_resolution/4x", 1024, 512),
        ("best_rq_2/audioset/time_resolution/25_10ms", 992, 496),
    ],
)
def test_best_rq2_time_resolution_configs_compose_with_expected_sizes(
    experiment: str, expected_width: int, expected_num_patches: int, tmp_path: Path
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[f"experiment={experiment}", "data=mock_audioset"],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.logger = False
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

    assert cfg.model.net.patch_embed.img_size == [128, expected_width]
    assert cfg.model.net.masking.input_size == [128, expected_width]
    assert cfg.model.net.encoder.num_patches == expected_num_patches
    assert cfg.model.net.predictor.num_patches == expected_num_patches

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


@pytest.mark.parametrize(
    ("experiment", "expected_patch_size", "expected_num_patches"),
    [
        ("best_rq_2/best", [128, 4], 128),
        ("best_rq_2/audioset/patch_size/32x8", [32, 8], 128),
        ("best_rq_2/audioset/patch_size/64x4", [64, 4], 128),
        ("best_rq_2/audioset/patch_size/128x4", [128, 4], 64),
        ("best_rq_2/audioset/patch_size/64x4_time_res2x", [64, 4], 256),
        ("best_rq_2/audioset/patch_size/128x4_time_res2x", [128, 4], 128),
        ("best_rq_2/audioset/patch_size/128x4_time_res25_10ms", [128, 4], 248),
    ],
)
def test_best_rq2_patch_size_configs_compose_with_expected_shapes(
    experiment: str,
    expected_patch_size: list[int],
    expected_num_patches: int,
    tmp_path: Path,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[f"experiment={experiment}", "data=mock_audioset"],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.logger = False
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

    assert cfg.model.net.patch_embed.patch_size == expected_patch_size
    assert cfg.model.net.masking.patch_size == expected_patch_size
    assert cfg.model.net.encoder.num_patches == expected_num_patches
    assert cfg.model.net.predictor.num_patches == expected_num_patches

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


def test_best_rq2_best_matches_existing_best_config() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        best_cfg = compose(
            config_name="train.yaml",
            return_hydra_config=False,
            overrides=["experiment=best_rq_2/best", "data=mock_audioset"],
        )

    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        existing_cfg = compose(
            config_name="train.yaml",
            return_hydra_config=False,
            overrides=[
                "experiment=best_rq_2/audioset/patch_size/128x4_time_res2x",
                "data=mock_audioset",
            ],
        )

    assert OmegaConf.to_container(best_cfg, resolve=False) == OmegaConf.to_container(
        existing_cfg, resolve=False
    )


def test_best_rq2_single_gpu_fp32_runtime_config() -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=False,
            overrides=[
                "experiment=best_rq_2/audioset/runtime/best_single_gpu_128bs_fp32"
            ],
        )

    assert cfg.experiment_batch_size == 128
    assert cfg.experiment_num_workers == 12
    assert cfg.trainer.precision == "32-true"
    assert cfg.trainer.accumulate_grad_batches == 2
    assert cfg.model.optimizer.fused is True
    assert cfg.data.return_keys == ["waveform"]
    assert cfg.data.worker_torch_num_threads == 1
    assert cfg.data.shuffle_mode == "block"
    assert cfg.data.shuffle_block_size == 1024


def test_audio_jepa_128x4_time_res2x_config_compose_with_expected_shapes(
    tmp_path: Path,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=audio_jepa/audioset/patch_size/128x4_time_res2x",
                "data=mock_audioset",
            ],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.logger = False
        cfg.data = OmegaConf.create(
            {
                "_target_": "src.data.mock_audioset_datamodule.MockAudioSetDataModule",
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "max_audio_length_sec": 0.2,
                "target_sample_rate": 16000,
                "collate_mode": "pad",
            }
        )
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

    assert cfg.trainer.max_steps == 200000
    assert cfg.model.net.patch_embed.img_size == [128, 512]
    assert cfg.model.net.patch_embed.patch_size == [128, 4]
    assert cfg.model.net.masking.input_size == [128, 512]
    assert cfg.model.net.masking.patch_size == [128, 4]
    assert cfg.model.net.encoder.num_patches == 128
    assert cfg.model.net.encoder.img_size == [128, 512]
    assert cfg.model.net.encoder.patch_size == [128, 4]
    assert cfg.model.net.predictor.num_patches == 128
    assert cfg.model.net.predictor.img_size == [128, 512]
    assert cfg.model.net.predictor.patch_size == [128, 4]

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


def test_audio_jepa_128x4_time_res2x_rope_config_compose_with_expected_shapes(
    tmp_path: Path,
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=audio_jepa/audioset/patch_size/128x4_time_res2x_rope",
                "data=mock_audioset",
            ],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.logger = False
        cfg.data = OmegaConf.create(
            {
                "_target_": "src.data.mock_audioset_datamodule.MockAudioSetDataModule",
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "max_audio_length_sec": 0.2,
                "target_sample_rate": 16000,
                "collate_mode": "pad",
            }
        )
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

    assert cfg.trainer.max_steps == 200000
    assert cfg.model.net.patch_embed.img_size == [128, 512]
    assert cfg.model.net.patch_embed.patch_size == [128, 4]
    assert cfg.model.net.masking.input_size == [128, 512]
    assert cfg.model.net.masking.patch_size == [128, 4]
    assert cfg.model.net.encoder.num_patches == 128
    assert cfg.model.net.encoder.img_size == [128, 512]
    assert cfg.model.net.encoder.patch_size == [128, 4]
    assert cfg.model.net.encoder.pos_embed_type == "rope"
    assert cfg.model.net.predictor.num_patches == 128
    assert cfg.model.net.predictor.img_size == [128, 512]
    assert cfg.model.net.predictor.patch_size == [128, 4]
    assert cfg.model.net.predictor.pos_embed_type == "rope"

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None


@pytest.mark.parametrize(
    ("experiment", "expected_embed_dim", "expected_num_heads"),
    [
        ("best_rq_2/audioset/embedding_dim/128", 128, 2),
        ("best_rq_2/audioset/embedding_dim/256", 256, 4),
        ("best_rq_2/audioset/embedding_dim/512", 512, 8),
        ("best_rq_2/audioset/embedding_dim/1024", 1024, 16),
    ],
)
def test_best_rq2_embedding_dim_configs_compose_with_expected_widths(
    experiment: str, expected_embed_dim: int, expected_num_heads: int, tmp_path: Path
) -> None:
    GlobalHydra.instance().clear()

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[f"experiment={experiment}", "data=mock_audioset"],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.logger = False
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

    assert cfg.model.net.patch_embed.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.embed_dim == expected_embed_dim
    assert cfg.model.net.predictor.embed_dim == expected_embed_dim
    assert cfg.model.net.encoder.num_heads == expected_num_heads
    assert cfg.model.net.predictor.num_heads == expected_num_heads

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None
