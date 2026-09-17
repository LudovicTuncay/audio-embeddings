from pathlib import Path

import hydra
from hydra import compose
from hydra import initialize
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from omegaconf import open_dict
import pytest
import rootutils


pytestmark = [pytest.mark.integration, pytest.mark.slow]


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
EXPERIMENTS_DIR = CONFIGS_DIR / "experiment"
MOCK_DATA_CFG = OmegaConf.load(CONFIGS_DIR / "data" / "mock_audioset.yaml")

EXPERIMENT_CONFIGS = sorted(
    path.relative_to(EXPERIMENTS_DIR).with_suffix("").as_posix()
    for path in EXPERIMENTS_DIR.rglob("*.yaml")
)


@pytest.mark.parametrize("experiment", EXPERIMENT_CONFIGS)
def test_experiment_configs_compose_and_instantiate_on_cpu(
    experiment: str,
    tmp_path: Path,
) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[f"experiment={experiment}"],
        )

    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.strategy = "auto"
        cfg.trainer.precision = "32-true"
        cfg.data = OmegaConf.create(
            OmegaConf.to_container(MOCK_DATA_CFG, resolve=False)
        )
        cfg.data.batch_size = 2
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.data.max_audio_length_sec = 0.2
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None

        quantizer = cfg.model.get("quantizer")
        if (
            quantizer is not None
            and quantizer.get("type") in {"fitted", "stratified"}
            and quantizer.get("artifact_path") is not None
            and not Path(str(quantizer.artifact_path)).exists()
        ):
            # Some experiment configs intentionally point to cluster-generated
            # dictionaries that are not tracked in the repository.
            quantizer.type = "random"
            quantizer.artifact_path = None

    HydraConfig().set_config(cfg)

    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)

    assert datamodule is not None
    assert model is not None
    assert trainer is not None
