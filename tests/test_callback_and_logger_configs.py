from pathlib import Path

from hydra import compose
from hydra import initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig
from omegaconf import OmegaConf
from omegaconf import open_dict
import pytest
import rootutils

from src.utils import instantiate_callbacks
from src.utils import instantiate_loggers


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
CALLBACKS_DIR = CONFIGS_DIR / "callbacks"
MODEL_DIR = CONFIGS_DIR / "model"

CALLBACK_GROUPS = ["default", "none"]
CALLBACK_LEAF_CONFIGS = sorted(
    path.stem
    for path in CALLBACKS_DIR.glob("*.yaml")
    if path.stem not in {"default", "none"}
)
LOGGER_GROUPS = ["csv", "wandb"]


def _compose_train_config(
    tmp_path: Path, overrides: list[str] | None = None
) -> DictConfig:
    if overrides is None:
        overrides = []

    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=overrides,
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.strategy = "auto"
        cfg.trainer.precision = "32-true"
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False

    return cfg


@pytest.mark.parametrize("callback_group", CALLBACK_GROUPS)
def test_callback_group_configs_compose_and_instantiate(
    callback_group: str,
    tmp_path: Path,
) -> None:
    cfg = _compose_train_config(tmp_path, overrides=[f"callbacks={callback_group}"])

    callbacks = instantiate_callbacks(cfg.callbacks)

    assert isinstance(callbacks, list)


@pytest.mark.parametrize("callback_name", CALLBACK_LEAF_CONFIGS)
def test_individual_callback_configs_instantiate(
    callback_name: str,
    tmp_path: Path,
) -> None:
    cfg = _compose_train_config(tmp_path)
    callback_cfg = OmegaConf.load(CALLBACKS_DIR / f"{callback_name}.yaml")

    with open_dict(cfg):
        if callback_name == "ema_weight_averaging":
            cfg.model = OmegaConf.load(MODEL_DIR / "best_rq2.yaml")
        cfg.callbacks = callback_cfg
        if callback_name == "early_stopping":
            cfg.callbacks.early_stopping.monitor = "val/loss"

    callbacks = instantiate_callbacks(cfg.callbacks)

    assert isinstance(callbacks, list)
    assert len(callbacks) >= 1


@pytest.mark.parametrize("logger_name", LOGGER_GROUPS)
def test_logger_group_configs_compose_and_instantiate(
    logger_name: str,
    tmp_path: Path,
) -> None:
    cfg = _compose_train_config(tmp_path, overrides=[f"logger={logger_name}"])

    with open_dict(cfg):
        if logger_name == "wandb":
            cfg.logger.wandb.offline = True
            cfg.logger.wandb.log_model = False
            cfg.logger.wandb.project = "audio-embeddings-tests"

    loggers = instantiate_loggers(cfg.logger)

    assert isinstance(loggers, list)
    assert len(loggers) == 1

    if logger_name == "wandb":
        import wandb

        if wandb.run:
            wandb.finish()
