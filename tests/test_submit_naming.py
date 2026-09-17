from pathlib import Path

from omegaconf import OmegaConf

from slurm_scripts.submit_naming import _bias_tags
from slurm_scripts.submit_naming import _codebook_tag
from slurm_scripts.submit_naming import _normalize_precision_tag
from slurm_scripts.submit_naming import generate_wandb_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = PROJECT_ROOT / "configs" / "experiment"


def _config_path(experiment: str) -> str:
    return str((EXPERIMENT_ROOT / experiment).with_suffix(".yaml"))


def test_generate_wandb_name_uses_experiment_batch_size_from_composed_config() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2/audioset/default"),
        num_gpus=1,
    )

    assert name == "best-rq-2_audioset_200k_256x1bs"


def test_generate_wandb_name_distinguishes_reproduction_recipes() -> None:
    names = {
        experiment: generate_wandb_name(_config_path(experiment), num_gpus=1)
        for experiment in (
            "xares/audio_jepa",
            "xares/best_rq_vit",
            "xares/best_rq_2",
            "best_rq_2_1/default",
            "xares/best_rq_2_1",
        )
    }

    assert names == {
        "xares/audio_jepa": "audio-jepa_audioset_200k_256x1bs",
        "xares/best_rq_vit": "best-rq_audioset_200k_256x1bs",
        "xares/best_rq_2": "best-rq-2_audioset_200k_256x1bs",
        "best_rq_2_1/default": "best-rq-2-1_audioset_200k_256x1bs",
        "xares/best_rq_2_1": (
            "best-rq-2-1_audioset_200k_256x1bs_tr2x_ps128x4_rope_kmeans_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
    }


def test_generate_wandb_name_identifies_best_rq_2_2_variants() -> None:
    names = {
        experiment: generate_wandb_name(_config_path(experiment), num_gpus=num_gpus)
        for experiment, num_gpus in (
            ("best_rq_2_2/default", 1),
            ("xares/best_rq_2_2_hmlp", 1),
            ("best_rq_2_2/attnres", 2),
            ("best_rq_2_2/hmlp_attnres", 2),
        )
    }

    assert names == {
        "best_rq_2_2/default": "best-rq-2-2-hmlp_audioset_200k_256x1bs",
        "xares/best_rq_2_2_hmlp": (
            "best-rq-2-2-hmlp_audioset_200k_256x1bs_tr2x_ps128x4_rope_kmeans_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
        "best_rq_2_2/attnres": "best-rq-2-2-attnres_audioset_200k_128x2bs",
        "best_rq_2_2/hmlp_attnres": "best-rq-2-2-hmlp-attnres_audioset_200k_128x2bs",
    }


def test_generate_wandb_name_identifies_best_rq_2_2_runtime_variants() -> None:
    names = {
        experiment: generate_wandb_name(_config_path(experiment), num_gpus=1)
        for experiment in (
            "best_rq_2_2/runtime/100k",
            "best_rq_2_2/runtime/300k",
        )
    }

    assert names == {
        "best_rq_2_2/runtime/100k": (
            "best-rq-2-2-hmlp_audioset_100k_256x1bs_bf16-mixed"
        ),
        "best_rq_2_2/runtime/300k": (
            "best-rq-2-2-hmlp_audioset_300k_256x1bs_bf16-mixed"
        ),
    }


def test_generate_wandb_name_identifies_best_rq_2_2_scaling_variants() -> None:
    names = {
        experiment: generate_wandb_name(_config_path(experiment), num_gpus=num_gpus)
        for experiment, num_gpus in (
            ("best_rq_2_2/scaling/vit_b", 2),
            ("best_rq_2_2/scaling/vit_l", 4),
            ("best_rq_2_2/scaling/vit_h", 4),
        )
    }

    assert names == {
        "best_rq_2_2/scaling/vit_b": (
            "best-rq-2-2-hmlp_audioset_500k_256x2bs_bf16-mixed"
        ),
        "best_rq_2_2/scaling/vit_l": (
            "best-rq-2-2-hmlp_audioset_500k_64x4bs_ed1024_enc24l_bf16-mixed"
        ),
        "best_rq_2_2/scaling/vit_h": (
            "best-rq-2-2-hmlp_audioset_500k_64x4bs_ed1280_enc32l_bf16-mixed"
        ),
    }


def test_generate_wandb_name_identifies_best_rq_2_2_multitarget_1m_scaling() -> None:
    names = {
        experiment: generate_wandb_name(_config_path(experiment), num_gpus=4)
        for experiment in (
            "best_rq_2_2/lr_schedule/multi_target_1m_vit_l",
            "best_rq_2_2/lr_schedule/multi_target_1m_vit_h",
        )
    }

    assert names == {
        "best_rq_2_2/lr_schedule/multi_target_1m_vit_l": (
            "best-rq-2-2-hmlp-wsd-multitarget_audioset_1m_64x4bs_"
            "ed1024_enc24l_bf16-mixed"
        ),
        "best_rq_2_2/lr_schedule/multi_target_1m_vit_h": (
            "best-rq-2-2-hmlp-wsd-multitarget_audioset_1m_64x4bs_"
            "ed1280_enc32l_bf16-mixed"
        ),
    }


def test_generate_wandb_name_appends_variant_tags_after_batch_size() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2/audioset/optimizer/muon"),
        num_gpus=4,
    )

    assert name == "best-rq-2_audioset_200k_256x4bs_muon"


def test_generate_wandb_name_respects_runtime_step_override() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2/audioset/optimizer/muon"),
        num_gpus=1,
        unknown_args=["trainer.max_steps=10000"],
    )

    assert name == "best-rq-2_audioset_10k_256x1bs_muon"


def test_generate_wandb_name_uses_effective_batch_size_override() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2/audioset/runtime/128bs"),
        num_gpus=4,
    )

    assert name == "best-rq-2_audioset_200k_128x4bs"


def test_generate_wandb_name_detects_non_default_precision() -> None:
    bf16_name = generate_wandb_name(
        _config_path("best_rq_2/audioset/precision/bf16"),
        num_gpus=1,
    )
    bf16_true_name = generate_wandb_name(
        _config_path("best_rq_3/audioset/precision/bf16-true"),
        num_gpus=1,
    )

    assert bf16_name == "best-rq-2_audioset_200k_256x1bs_bf16-mixed"
    assert bf16_true_name == "best-rq-3_audioset_200k_48x1bs_8x2s_bf16-true"


def test_generate_wandb_name_identifies_best_rq_2_2_bf16_precision() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2_2/precision/bf16"),
        num_gpus=1,
    )

    assert name == "best-rq-2-2-hmlp_audioset_200k_256x1bs_bf16-mixed"


def test_generate_wandb_name_identifies_best_rq_2_2_wsd_schedule() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2_2/lr_schedule/warmup_stable_decay"),
        num_gpus=1,
    )

    assert name == "best-rq-2-2-hmlp-wsd_audioset_200k_256x1bs_bf16-mixed"


def test_generate_wandb_name_identifies_best_rq_2_3() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2_3/default"),
        num_gpus=1,
    )

    assert name == "best-rq-2-3-hmlp-weighted-context_audioset_200k_256x1bs"


def test_generate_wandb_names_identify_best_rq_2_3_objectives() -> None:
    names = {
        experiment: generate_wandb_name(
            _config_path(f"best_rq_2_3/objective/{experiment}"),
            num_gpus=1,
        )
        for experiment in ("masked_tokens", "all_tokens")
    }

    assert names == {
        "masked_tokens": ("best-rq-2-3-hmlp-masked-targets_audioset_200k_256x1bs"),
        "all_tokens": ("best-rq-2-3-hmlp-all-targets_audioset_200k_256x1bs"),
    }


def test_generate_wandb_names_identify_multichannel_inputs() -> None:
    experiments = (
        "complex_mel",
        "complex_mel_delta",
        "complex_mel_delta2",
        "complex_mel_delta_delta2",
        "log_mel_delta",
        "log_mel_delta2",
        "log_mel_delta_delta2",
    )

    names = {
        experiment: generate_wandb_name(
            _config_path(f"best_rq_2_3/input/{experiment}"),
            num_gpus=1,
        )
        for experiment in experiments
    }

    assert names == {
        "complex_mel": ("best-rq-2-3-hmlp-complex-mel_audioset_200k_256x1bs"),
        "complex_mel_delta": (
            "best-rq-2-3-hmlp-complex-mel-delta_audioset_200k_256x1bs"
        ),
        "complex_mel_delta2": (
            "best-rq-2-3-hmlp-complex-mel-delta-2_audioset_200k_256x1bs"
        ),
        "complex_mel_delta_delta2": (
            "best-rq-2-3-hmlp-complex-mel-delta-delta-2_audioset_200k_256x1bs"
        ),
        "log_mel_delta": ("best-rq-2-3-hmlp-log-mel-delta_audioset_200k_256x1bs"),
        "log_mel_delta2": ("best-rq-2-3-hmlp-log-mel-delta-2_audioset_200k_256x1bs"),
        "log_mel_delta_delta2": (
            "best-rq-2-3-hmlp-log-mel-delta-delta-2_audioset_200k_256x1bs"
        ),
    }


def test_generate_wandb_name_detects_time_resolution_variants() -> None:
    name_2x = generate_wandb_name(
        _config_path("best_rq_2/audioset/time_resolution/2x"),
        num_gpus=1,
    )
    name_4x = generate_wandb_name(
        _config_path("best_rq_2/audioset/time_resolution/4x"),
        num_gpus=1,
    )
    name_25_10ms = generate_wandb_name(
        _config_path("best_rq_2/audioset/time_resolution/25_10ms"),
        num_gpus=1,
    )

    assert name_2x == "best-rq-2_audioset_200k_256x1bs_tr2x"
    assert name_4x == "best-rq-2_audioset_200k_256x1bs_tr4x"
    assert name_25_10ms == "best-rq-2_audioset_200k_256x1bs_tr25_10ms"


def test_generate_wandb_name_detects_patch_size_variants() -> None:
    name_32x8 = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/32x8"),
        num_gpus=1,
    )
    name_64x4 = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/64x4"),
        num_gpus=1,
    )
    name_128x4 = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/128x4"),
        num_gpus=1,
    )
    name_128x4_time_res25_10ms = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/128x4_time_res25_10ms"),
        num_gpus=1,
    )
    name_64x4_time_res2x = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/64x4_time_res2x"),
        num_gpus=1,
    )
    name_128x4_time_res2x = generate_wandb_name(
        _config_path("best_rq_2/audioset/patch_size/128x4_time_res2x"),
        num_gpus=1,
    )

    assert name_32x8 == "best-rq-2_audioset_200k_256x1bs_ps32x8"
    assert name_64x4 == "best-rq-2_audioset_200k_256x1bs_ps64x4"
    assert name_128x4 == "best-rq-2_audioset_200k_256x1bs_ps128x4"
    assert (
        name_128x4_time_res25_10ms
        == "best-rq-2_audioset_200k_256x1bs_tr25_10ms_ps128x4"
    )
    assert name_64x4_time_res2x == "best-rq-2_audioset_200k_256x1bs_tr2x_ps64x4"
    assert name_128x4_time_res2x == "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4"


def test_generate_wandb_name_detects_embedding_dim_variants() -> None:
    name_128 = generate_wandb_name(
        _config_path("best_rq_2/audioset/embedding_dim/128"),
        num_gpus=1,
    )
    name_256 = generate_wandb_name(
        _config_path("best_rq_2/audioset/embedding_dim/256"),
        num_gpus=1,
    )
    name_512 = generate_wandb_name(
        _config_path("best_rq_2/audioset/embedding_dim/512"),
        num_gpus=1,
    )
    name_1024 = generate_wandb_name(
        _config_path("best_rq_2/audioset/embedding_dim/1024"),
        num_gpus=1,
    )

    assert name_128 == "best-rq-2_audioset_200k_256x1bs_ed128"
    assert name_256 == "best-rq-2_audioset_200k_256x1bs_ed256"
    assert name_512 == "best-rq-2_audioset_200k_256x1bs_ed512"
    assert name_1024 == "best-rq-2_audioset_200k_256x1bs_ed1024"


def test_generate_wandb_name_detects_depth_variants() -> None:
    name = generate_wandb_name(
        _config_path("best_rq_2/audioset/best/combined/depth/encoder_8"),
        num_gpus=1,
    )

    assert (
        name == "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4_enc8l_"
        "rmsnorm_swiglu_no-bias_zloss"
    )


def test_generate_wandb_name_detects_best_rq2_codebook_variants() -> None:
    names = {
        "kmeans": generate_wandb_name(
            _config_path(
                "best_rq_2/audioset/best/combined/architecture/"
                "vit_l_encoder_fitted_kmeans"
            ),
            num_gpus=1,
        ),
        "rvq+random": generate_wandb_name(
            _config_path("best_rq_2/audioset/best/combined/all"),
            num_gpus=1,
            unknown_args=[
                "model.rvq.enabled=true",
                "model.rvq.mode=random",
            ],
        ),
        "rvq": generate_wandb_name(
            _config_path("best_rq_2/audioset/best/combined/quantizer/rvq"),
            num_gpus=1,
        ),
        "rvq+kmeans": generate_wandb_name(
            _config_path("best_rq_2/audioset/best/combined/quantizer/rvq_kmeans_init"),
            num_gpus=1,
        ),
    }

    assert names == {
        "kmeans": (
            "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4_ed1024_enc24l_kmeans_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
        "rvq+random": (
            "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4_rvq+random_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
        "rvq": (
            "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4_rvq+fitted_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
        "rvq+kmeans": (
            "best-rq-2_audioset_200k_256x1bs_tr2x_ps128x4_rvq+kmeans_"
            "rmsnorm_swiglu_no-bias_zloss"
        ),
    }


def test_generate_wandb_name_detects_best_rq2_transformer_ablations() -> None:
    names = {
        "rmsnorm": generate_wandb_name(
            _config_path("best_rq_2/audioset/architecture/rmsnorm"),
            num_gpus=4,
        ),
        "swiglu": generate_wandb_name(
            _config_path("best_rq_2/audioset/architecture/swiglu"),
            num_gpus=4,
        ),
        "no_bias": generate_wandb_name(
            _config_path("best_rq_2/audioset/architecture/no_bias"),
            num_gpus=4,
        ),
        "qk_norm": generate_wandb_name(
            _config_path("best_rq_2/audioset/stability/qk_norm"),
            num_gpus=4,
        ),
        "z_loss": generate_wandb_name(
            _config_path("best_rq_2/audioset/stability/z_loss"),
            num_gpus=4,
        ),
    }

    assert names == {
        "rmsnorm": "best-rq-2_audioset_200k_256x4bs_rmsnorm",
        "swiglu": "best-rq-2_audioset_200k_256x4bs_swiglu",
        "no_bias": "best-rq-2_audioset_200k_256x4bs_no-bias",
        "qk_norm": "best-rq-2_audioset_200k_256x4bs_qk-norm",
        "z_loss": "best-rq-2_audioset_200k_256x4bs_zloss",
    }


def test_generate_wandb_name_detects_best_rq3_transformer_ablations() -> None:
    names = {
        "rmsnorm": generate_wandb_name(
            _config_path("best_rq_3/audioset/architecture/rmsnorm"),
            num_gpus=4,
        ),
        "swiglu": generate_wandb_name(
            _config_path("best_rq_3/audioset/architecture/swiglu"),
            num_gpus=4,
        ),
        "no_bias": generate_wandb_name(
            _config_path("best_rq_3/audioset/architecture/no_bias"),
            num_gpus=4,
        ),
        "qk_norm": generate_wandb_name(
            _config_path("best_rq_3/audioset/stability/qk_norm"),
            num_gpus=4,
        ),
        "z_loss": generate_wandb_name(
            _config_path("best_rq_3/audioset/stability/z_loss"),
            num_gpus=4,
        ),
    }

    assert names == {
        "rmsnorm": "best-rq-3_audioset_200k_48x4bs_8x2s_rmsnorm",
        "swiglu": "best-rq-3_audioset_200k_48x4bs_8x2s_swiglu",
        "no_bias": "best-rq-3_audioset_200k_48x4bs_8x2s_no-bias",
        "qk_norm": "best-rq-3_audioset_200k_48x4bs_8x2s_qk-norm",
        "z_loss": "best-rq-3_audioset_200k_48x4bs_8x2s_zloss",
    }


def test_generate_wandb_name_detects_best_rq3_sampling_shape() -> None:
    names = {
        "1s": generate_wandb_name(
            _config_path("best_rq_3/audioset/audio_length/1s"),
            num_gpus=1,
        ),
        "5s": generate_wandb_name(
            _config_path("best_rq_3/audioset/audio_length/5s"),
            num_gpus=1,
        ),
        "8x2s": generate_wandb_name(
            _config_path("best_rq_3/audioset/audio_length/8x2s"),
            num_gpus=1,
        ),
    }

    assert names == {
        "1s": "best-rq-3_audioset_200k_480x1bs_1x1s",
        "5s": "best-rq-3_audioset_200k_96x1bs_1x5s",
        "8x2s": ("best-rq-3_audioset_200k_32x1bs_8x2s_rmsnorm_swiglu_no-bias_zloss"),
    }


def test_bias_tags_use_detailed_patch_only_name() -> None:
    base_cfg = OmegaConf.create(
        {
            "model": {
                "net": {
                    "patch_embed": {"bias": True},
                    "encoder": {},
                    "predictor": {},
                }
            }
        }
    )
    current_cfg = OmegaConf.create(
        {
            "model": {
                "net": {
                    "patch_embed": {"bias": False},
                    "encoder": {},
                    "predictor": {},
                }
            }
        }
    )

    assert _bias_tags(current_cfg, base_cfg) == ["no-patch-bias"]


def test_codebook_tag_uses_compact_names() -> None:
    assert (
        _codebook_tag(OmegaConf.create({"model": {"quantizer": {"type": "random"}}}))
        is None
    )
    assert (
        _codebook_tag(OmegaConf.create({"model": {"quantizer": {"type": "fitted"}}}))
        == "kmeans"
    )
    assert (
        _codebook_tag(
            OmegaConf.create({"model": {"rvq": {"enabled": True, "mode": "random"}}})
        )
        == "rvq+random"
    )
    assert (
        _codebook_tag(
            OmegaConf.create({"model": {"rvq": {"enabled": True, "mode": "kmeans"}}})
        )
        == "rvq+fitted"
    )
    assert (
        _codebook_tag(
            OmegaConf.create(
                {"model": {"rvq": {"enabled": True, "mode": "kmeans_init"}}}
            )
        )
        == "rvq+kmeans"
    )


def test_normalize_precision_tag_preserves_fp16_and_bf16_modes() -> None:
    assert _normalize_precision_tag("16-mixed") == "fp16-mixed"
    assert _normalize_precision_tag("16-true") == "fp16-true"
    assert _normalize_precision_tag("fp16-mixed") == "fp16-mixed"
    assert _normalize_precision_tag("bf16-mixed") == "bf16-mixed"
    assert _normalize_precision_tag("bf16-true") == "bf16-true"
