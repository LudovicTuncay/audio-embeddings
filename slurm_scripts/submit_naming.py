from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from hydra import compose
from hydra import initialize_config_dir
from omegaconf import DictConfig
from omegaconf import ListConfig
from omegaconf import OmegaConf


MODEL_BASE_EXPERIMENTS = {
    "audio_jepa": "audio_jepa/audioset/default",
    "best_rq": "best_rq/audioset/default",
    "best_rq2": "best_rq_2/audioset/default",
    "best_rq3": "best_rq_3/audioset/default",
    "rqa_jepa": "rqa_jepa/audioset/default",
}


def _normalize_choice_name(choice: str | None) -> str | None:
    if choice is None:
        return None

    normalized = choice.replace("_", "-")
    return re.sub(r"(?<=[A-Za-z])(\d+)$", r"-\1", normalized)


def _format_steps(steps: Any) -> str | None:
    if steps is None:
        return None

    try:
        steps_int = int(steps)
    except (TypeError, ValueError):
        return None

    if steps_int >= 1_000_000:
        return f"{steps_int // 1_000_000}m"
    if steps_int >= 1_000:
        return f"{steps_int // 1_000}k"
    return str(steps_int)


def _normalize_precision_tag(precision: Any) -> str | None:
    if precision is None:
        return None

    normalized = str(precision).strip().strip("'\"").lower()
    if normalized in {"", "32", "32-true", "fp32", "fp32-true"}:
        return None

    normalized = normalized.replace("_", "-")
    if normalized == "16":
        return "fp16"
    if normalized.startswith("16-"):
        return f"fp16-{normalized.removeprefix('16-')}"
    if normalized.startswith("fp16") or normalized.startswith("bf16"):
        return normalized
    return normalized


def _normalize_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_int(value: Any) -> int | None:
    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_int_sequence(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None

    if isinstance(value, str):
        parsed = OmegaConf.create({"value": value})
        value = OmegaConf.select(parsed, "value")

    if not isinstance(value, (list, tuple, ListConfig)):
        return None

    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError):
        return None


def _format_numeric_tag_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p")


def _format_scientific_tag_value(value: float) -> str:
    if 0 < abs(value) < 1e-3:
        mantissa, exponent = f"{value:.0e}".split("e")
        formatted = f"{mantissa}e{int(exponent)}"
    else:
        formatted = f"{value:g}"
    return formatted.replace(".", "p")


def _format_mlp_ratio_tag_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.7g}".replace(".", "p")


def _format_mask_ratio_value(value: float) -> str:
    return f"{value:g}"


def _normalize_mask_ratio(mask_ratio: Any) -> tuple[float, ...] | None:
    if mask_ratio is None:
        return None

    if isinstance(mask_ratio, str):
        parsed = OmegaConf.create({"value": mask_ratio})
        mask_ratio = OmegaConf.select(parsed, "value")

    if not isinstance(mask_ratio, (list, tuple, ListConfig)):
        return None

    try:
        return tuple(float(value) for value in mask_ratio)
    except (TypeError, ValueError):
        return None


def _mask_ratio_tag(mask_ratio: tuple[float, ...] | None) -> str | None:
    if mask_ratio is None or len(mask_ratio) != 2:
        return None

    low, high = mask_ratio
    if low == high:
        return f"mask{_format_mask_ratio_value(low)}"
    return f"mask{_format_mask_ratio_value(low)}-{_format_mask_ratio_value(high)}"


def _pos_embed_types(cfg: DictConfig) -> tuple[str, ...]:
    candidates = [
        OmegaConf.select(cfg, "model.net.encoder.pos_embed_type"),
        OmegaConf.select(cfg, "model.net.predictor.pos_embed_type"),
    ]
    return tuple(
        sorted(
            {
                str(value).strip().strip("'\"").lower()
                for value in candidates
                if value is not None
            }
        )
    )


def _pos_embed_tag(pos_embed_types: tuple[str, ...]) -> str | None:
    if not pos_embed_types:
        return None
    if len(pos_embed_types) == 1:
        return pos_embed_types[0]
    return "-".join(pos_embed_types)


def _optimizer_tag(cfg: DictConfig) -> str | None:
    name = OmegaConf.select(cfg, "model.optimizer.name")
    if name is not None:
        return str(name).strip().strip("'\"").lower().replace("_", "-")

    target = OmegaConf.select(cfg, "model.optimizer._target_")
    if target is None:
        return None

    target_name = str(target).rsplit(".", maxsplit=1)[-1].lower()
    if target_name == "adamw":
        return None

    return target_name.replace("_", "-")


def _codebook_tag(cfg: DictConfig) -> str | None:
    rvq_enabled = _normalized_bool(
        OmegaConf.select(cfg, "model.rvq.enabled"),
        default=False,
    )
    if rvq_enabled:
        mode = _normalized_choice(
            OmegaConf.select(cfg, "model.rvq.mode"),
            default="random",
        )
        if mode == "random":
            return "rvq+random"
        if mode == "kmeans":
            return "rvq+fitted"
        if mode == "kmeans-init":
            return "rvq+kmeans"
        return f"rvq+{mode}"

    quantizer_type = _normalized_choice(
        OmegaConf.select(cfg, "model.quantizer.type"),
        default="random",
    )
    if quantizer_type == "fitted":
        return "kmeans"
    if quantizer_type == "stratified":
        return "strat-kmeans"
    return None


def _normalized_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().strip("'\"").lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return default


def _normalized_choice(value: Any, default: str) -> str:
    if value is None:
        return default
    return str(value).strip().strip("'\"").lower().replace("_", "-")


def _encoder_predictor_choices(
    cfg: DictConfig,
    field: str,
    *,
    default: str,
) -> tuple[str, str]:
    return (
        _normalized_choice(
            OmegaConf.select(cfg, f"model.net.encoder.{field}"),
            default,
        ),
        _normalized_choice(
            OmegaConf.select(cfg, f"model.net.predictor.{field}"),
            default,
        ),
    )


def _encoder_predictor_floats(
    cfg: DictConfig,
    field: str,
) -> tuple[float | None, float | None]:
    return (
        _normalize_float(OmegaConf.select(cfg, f"model.net.encoder.{field}")),
        _normalize_float(OmegaConf.select(cfg, f"model.net.predictor.{field}")),
    )


def _norm_type_tags(current_cfg: DictConfig, base_cfg: DictConfig) -> list[str]:
    current = _encoder_predictor_choices(current_cfg, "norm_type", default="layernorm")
    base = _encoder_predictor_choices(base_cfg, "norm_type", default="layernorm")
    if current == base:
        return []
    if current[0] == current[1]:
        return [current[0]]

    tags: list[str] = []
    if current[0] != base[0]:
        tags.append(f"norm-enc-{current[0]}")
    if current[1] != base[1]:
        tags.append(f"norm-pred-{current[1]}")
    return tags


def _mlp_tags(current_cfg: DictConfig, base_cfg: DictConfig) -> list[str]:
    tags: list[str] = []
    current_type = _encoder_predictor_choices(
        current_cfg,
        "mlp_type",
        default="gelu-mlp",
    )
    base_type = _encoder_predictor_choices(base_cfg, "mlp_type", default="gelu-mlp")
    if current_type != base_type:
        if current_type[0] == current_type[1]:
            tags.append(current_type[0])
        else:
            if current_type[0] != base_type[0]:
                tags.append(f"mlp-enc-{current_type[0]}")
            if current_type[1] != base_type[1]:
                tags.append(f"mlp-pred-{current_type[1]}")

    current_ratio = _encoder_predictor_floats(current_cfg, "mlp_ratio")
    base_ratio = _encoder_predictor_floats(base_cfg, "mlp_ratio")
    if current_ratio != base_ratio:
        if current_type == ("swiglu", "swiglu"):
            return tags

        current_values = [value for value in current_ratio if value is not None]
        if len(current_values) == 2 and current_values[0] == current_values[1]:
            tags.append(f"mlp{_format_mlp_ratio_tag_value(current_values[0])}")
        else:
            enc_ratio, pred_ratio = current_ratio
            base_enc_ratio, base_pred_ratio = base_ratio
            if enc_ratio is not None and enc_ratio != base_enc_ratio:
                tags.append(f"mlp-enc{_format_mlp_ratio_tag_value(enc_ratio)}")
            if pred_ratio is not None and pred_ratio != base_pred_ratio:
                tags.append(f"mlp-pred{_format_mlp_ratio_tag_value(pred_ratio)}")
    return tags


def _transformer_biases(cfg: DictConfig) -> tuple[bool, ...]:
    values: list[bool] = []
    for module_name in ("encoder", "predictor"):
        values.extend(
            [
                _normalized_bool(
                    OmegaConf.select(cfg, f"model.net.{module_name}.qkv_bias"),
                    default=True,
                ),
                _normalized_bool(
                    OmegaConf.select(cfg, f"model.net.{module_name}.proj_bias"),
                    default=True,
                ),
                _normalized_bool(
                    OmegaConf.select(cfg, f"model.net.{module_name}.mlp_bias"),
                    default=True,
                ),
            ]
        )
    return tuple(values)


def _patch_embed_bias(cfg: DictConfig) -> bool:
    return _normalized_bool(
        OmegaConf.select(cfg, "model.net.patch_embed.bias"),
        default=True,
    )


def _bias_tags(current_cfg: DictConfig, base_cfg: DictConfig) -> list[str]:
    current_transformer_biases = _transformer_biases(current_cfg)
    base_transformer_biases = _transformer_biases(base_cfg)
    transformer_no_bias = (
        current_transformer_biases != base_transformer_biases
        and not any(current_transformer_biases)
    )

    current_patch_bias = _patch_embed_bias(current_cfg)
    base_patch_bias = _patch_embed_bias(base_cfg)
    patch_no_bias = (
        current_patch_bias != base_patch_bias and current_patch_bias is False
    )

    if transformer_no_bias and patch_no_bias:
        return ["no-bias"]
    if transformer_no_bias:
        return ["no-bias"]
    if patch_no_bias:
        return ["no-patch-bias"]
    return []


def _qk_norm_tags(current_cfg: DictConfig, base_cfg: DictConfig) -> list[str]:
    current_enabled = (
        _normalized_bool(
            OmegaConf.select(current_cfg, "model.net.encoder.qk_norm"),
            default=False,
        ),
        _normalized_bool(
            OmegaConf.select(current_cfg, "model.net.predictor.qk_norm"),
            default=False,
        ),
    )
    base_enabled = (
        _normalized_bool(
            OmegaConf.select(base_cfg, "model.net.encoder.qk_norm"),
            default=False,
        ),
        _normalized_bool(
            OmegaConf.select(base_cfg, "model.net.predictor.qk_norm"),
            default=False,
        ),
    )
    if current_enabled == base_enabled:
        return []

    tags = ["qk-norm"] if all(current_enabled) else []
    current_type = _encoder_predictor_choices(
        current_cfg,
        "qk_norm_type",
        default="layernorm",
    )
    if all(current_enabled) and current_type[0] == current_type[1] != "layernorm":
        tags.append(f"qk-{current_type[0]}")
    return tags


def _z_loss_tag(current_cfg: DictConfig, base_cfg: DictConfig) -> str | None:
    current_weight = _normalize_float(
        OmegaConf.select(current_cfg, "model.z_loss_weight")
    )
    base_weight = _normalize_float(OmegaConf.select(base_cfg, "model.z_loss_weight"))
    current_weight = 0.0 if current_weight is None else current_weight
    base_weight = 0.0 if base_weight is None else base_weight
    if current_weight == base_weight or current_weight <= 0.0:
        return None
    return "zloss"


def _best_rq3_sampling_tag(
    current_cfg: DictConfig, model_name: str | None
) -> str | None:
    if model_name != "best-rq-3":
        return None

    num_sections = _normalize_int(
        OmegaConf.select(current_cfg, "model.net.sampling.num_sections")
    )
    section_seconds = _normalize_float(
        OmegaConf.select(current_cfg, "model.net.sampling.section_seconds")
    )
    if num_sections is None or section_seconds is None:
        return None

    return f"{num_sections}x{_format_numeric_tag_value(section_seconds)}s"


def _time_resolution_tag(current_cfg: DictConfig, base_cfg: DictConfig) -> str | None:
    current_win = _normalize_float(
        OmegaConf.select(current_cfg, "model.net.spectrogram.win_length_ms")
    )
    current_hop = _normalize_float(
        OmegaConf.select(current_cfg, "model.net.spectrogram.hop_length_ms")
    )
    base_win = _normalize_float(
        OmegaConf.select(base_cfg, "model.net.spectrogram.win_length_ms")
    )
    base_hop = _normalize_float(
        OmegaConf.select(base_cfg, "model.net.spectrogram.hop_length_ms")
    )

    if (
        current_win is None
        or current_hop is None
        or base_win is None
        or base_hop is None
    ):
        return None

    if current_win == base_win and current_hop == base_hop:
        return None

    win_ratio = base_win / current_win if current_win else None
    hop_ratio = base_hop / current_hop if current_hop else None

    if win_ratio is not None and hop_ratio is not None:
        rounded_ratio = round(win_ratio)
        if (
            rounded_ratio > 0
            and abs(win_ratio - hop_ratio) < 1e-6
            and abs(win_ratio - rounded_ratio) < 1e-6
        ):
            return f"tr{rounded_ratio}x"

    return (
        f"tr{_format_numeric_tag_value(current_win)}_"
        f"{_format_numeric_tag_value(current_hop)}ms"
    )


def _patch_size_tag(current_cfg: DictConfig, base_cfg: DictConfig) -> str | None:
    current_patch_size = _normalize_int_sequence(
        OmegaConf.select(current_cfg, "model.net.patch_embed.patch_size")
    )
    base_patch_size = _normalize_int_sequence(
        OmegaConf.select(base_cfg, "model.net.patch_embed.patch_size")
    )

    if current_patch_size is None or current_patch_size == base_patch_size:
        return None
    if len(current_patch_size) != 2:
        return None

    return f"ps{current_patch_size[0]}x{current_patch_size[1]}"


def _embedding_dim_tag(current_cfg: DictConfig, base_cfg: DictConfig) -> str | None:
    current_embed_dim = OmegaConf.select(current_cfg, "model.net.patch_embed.embed_dim")
    base_embed_dim = OmegaConf.select(base_cfg, "model.net.patch_embed.embed_dim")

    if current_embed_dim is None or current_embed_dim == base_embed_dim:
        return None

    try:
        return f"ed{int(current_embed_dim)}"
    except (TypeError, ValueError):
        return f"ed{str(current_embed_dim).strip()}"


def _depth_tags(current_cfg: DictConfig, base_cfg: DictConfig) -> list[str]:
    tags: list[str] = []
    for module_name, tag_prefix in (("encoder", "enc"), ("predictor", "pred")):
        current_depth = _normalize_int(
            OmegaConf.select(current_cfg, f"model.net.{module_name}.depth")
        )
        base_depth = _normalize_int(
            OmegaConf.select(base_cfg, f"model.net.{module_name}.depth")
        )
        if current_depth is not None and current_depth != base_depth:
            tags.append(f"{tag_prefix}{current_depth}l")
    return tags


def _compose_config(config_dir: Path, overrides: list[str]) -> DictConfig:
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(
            config_name="train",
            overrides=overrides,
            return_hydra_config=True,
        )


def _filter_hydra_overrides(unknown_args: list[str]) -> list[str]:
    return [arg for arg in unknown_args if "=" in arg or arg.startswith(("+", "~"))]


def _config_dir_and_experiment(config_path: str) -> tuple[Path, str]:
    resolved = Path(config_path).resolve()
    parts = resolved.parts
    configs_index = parts.index("configs")
    configs_dir = Path(*parts[: configs_index + 1])
    experiment_dir = configs_dir / "experiment"
    experiment = resolved.relative_to(experiment_dir).with_suffix("").as_posix()
    return configs_dir, experiment


def _find_base_experiment(
    config_dir: Path,
    experiment: str,
    model_choice: str | None,
) -> str:
    parts = experiment.split("/")
    if parts[-1] == "default":
        return experiment

    experiment_root = config_dir / "experiment"
    for depth in range(len(parts) - 1, 0, -1):
        candidate = "/".join(parts[:depth] + ["default"])
        if (experiment_root / f"{candidate}.yaml").is_file():
            return candidate

    model_base = MODEL_BASE_EXPERIMENTS.get(model_choice or "")
    if model_base is not None and (experiment_root / f"{model_base}.yaml").is_file():
        return model_base

    return experiment


def generate_wandb_name(
    config_path: str,
    num_gpus: int,
    suffix: str | None = None,
    unknown_args: list[str] | None = None,
) -> str:
    unknown_args = unknown_args or []

    try:
        config_dir, experiment = _config_dir_and_experiment(config_path)
        hydra_overrides = _filter_hydra_overrides(unknown_args)

        current_cfg = _compose_config(
            config_dir,
            [f"experiment={experiment}", *hydra_overrides],
        )
        model_choice = current_cfg.hydra.runtime.choices.get("model")
        base_experiment = _find_base_experiment(
            config_dir,
            experiment,
            model_choice,
        )
        base_cfg = _compose_config(
            config_dir,
            [f"experiment={base_experiment}"],
        )
    except Exception as exc:
        print(
            "Warning: Failed to compose config for auto-generated name "
            f"from {config_path}: {exc}"
        )
        return "experiment"

    choices = current_cfg.hydra.runtime.choices
    configured_prefix = OmegaConf.select(current_cfg, "run_name_prefix")
    model_name = _normalize_choice_name(
        str(configured_prefix)
        if configured_prefix is not None
        else choices.get("model")
    )
    dataset_name = choices.get("data")
    steps_tag = _format_steps(OmegaConf.select(current_cfg, "trainer.max_steps"))

    batch_size = OmegaConf.select(current_cfg, "data.batch_size")
    if batch_size is None:
        batch_size = OmegaConf.select(current_cfg, "experiment_batch_size")

    extra_tags: list[str] = []

    target_mode = OmegaConf.select(
        current_cfg, "model.target_loss.mode", default="hard"
    )
    if target_mode in {"soft", "hybrid"}:
        tau = OmegaConf.select(current_cfg, "model.target_loss.tau", default=0.1)
        extra_tags.append(f"{target_mode}-tau{_format_numeric_tag_value(tau)}")
        if target_mode == "hybrid":
            alpha = OmegaConf.select(
                current_cfg, "model.target_loss.alpha", default=0.5
            )
            extra_tags.append(f"alpha{_format_numeric_tag_value(alpha)}")

    sampling_tag = _best_rq3_sampling_tag(current_cfg, model_name)
    if sampling_tag is not None:
        extra_tags.append(sampling_tag)

    time_resolution_tag = _time_resolution_tag(current_cfg, base_cfg)
    if time_resolution_tag is not None:
        extra_tags.append(time_resolution_tag)

    patch_size_tag = _patch_size_tag(current_cfg, base_cfg)
    if patch_size_tag is not None:
        extra_tags.append(patch_size_tag)

    embedding_dim_tag = _embedding_dim_tag(current_cfg, base_cfg)
    if embedding_dim_tag is not None:
        extra_tags.append(embedding_dim_tag)

    extra_tags.extend(_depth_tags(current_cfg, base_cfg))

    current_mask_ratio = _normalize_mask_ratio(
        OmegaConf.select(current_cfg, "model.net.masking.mask_ratio")
    )
    base_mask_ratio = _normalize_mask_ratio(
        OmegaConf.select(base_cfg, "model.net.masking.mask_ratio")
    )
    if current_mask_ratio != base_mask_ratio:
        mask_ratio_tag = _mask_ratio_tag(current_mask_ratio)
        if mask_ratio_tag is not None:
            extra_tags.append(mask_ratio_tag)

    current_pos_embed_types = _pos_embed_types(current_cfg)
    base_pos_embed_types = _pos_embed_types(base_cfg)
    if current_pos_embed_types != base_pos_embed_types:
        pos_embed_tag = _pos_embed_tag(current_pos_embed_types)
        if pos_embed_tag is not None:
            extra_tags.append(pos_embed_tag)

    current_precision = _normalize_precision_tag(
        OmegaConf.select(current_cfg, "trainer.precision")
    )
    base_precision = _normalize_precision_tag(
        OmegaConf.select(base_cfg, "trainer.precision")
    )
    if current_precision != base_precision and current_precision is not None:
        extra_tags.append(current_precision)

    current_optimizer = _optimizer_tag(current_cfg)
    base_optimizer = _optimizer_tag(base_cfg)
    if current_optimizer != base_optimizer and current_optimizer is not None:
        extra_tags.append(current_optimizer)

    current_codebook = _codebook_tag(current_cfg)
    base_codebook = _codebook_tag(base_cfg)
    if current_codebook != base_codebook and current_codebook is not None:
        extra_tags.append(current_codebook)

    extra_tags.extend(_norm_type_tags(current_cfg, base_cfg))
    extra_tags.extend(_mlp_tags(current_cfg, base_cfg))
    bias_tags = _bias_tags(current_cfg, base_cfg)
    extra_tags.extend(bias_tags)
    if "no-bias" not in bias_tags:
        extra_tags.extend(_qk_norm_tags(current_cfg, base_cfg))

    z_loss_tag = _z_loss_tag(current_cfg, base_cfg)
    if z_loss_tag is not None:
        extra_tags.append(z_loss_tag)

    parts: list[str] = []
    if model_name:
        parts.append(model_name)
    if dataset_name:
        parts.append(str(dataset_name))
    if steps_tag:
        parts.append(steps_tag)
    if batch_size is not None:
        parts.append(f"{int(batch_size)}x{num_gpus}bs")

    parts.extend(extra_tags)

    if suffix:
        parts.append(suffix)

    return "_".join(parts) if parts else "experiment"
