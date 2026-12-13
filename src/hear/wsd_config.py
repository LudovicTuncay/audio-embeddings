"""Recover export configuration for WSD runs predating per-stage snapshots."""

from __future__ import annotations

import io
import json
import logging
import re
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from src.utils.wsd_multitarget import build_wsd_multitarget_plan

log = logging.getLogger(__name__)

WSD_CHECKPOINT_PATTERN = re.compile(
    r"wsd_artifacts/final/target-(\d+)-fork-(\d+)-cooldown-(\d+)\.safetensors"
)


def is_wsd_checkpoint(name: str) -> bool:
    return WSD_CHECKPOINT_PATTERN.fullmatch(name) is not None


def recover_wsd_run_config(
    metadata_path: Path,
    *,
    checkpoint_name: str,
    destination: Path,
    run_config: dict[str, Any],
) -> None:
    """Compose recorded launch arguments against YAML from the recorded commit.

    Only configuration files are read from Git; historical Python is never run.
    Missing history or a mismatched branch fails instead of using today's preset.
    """
    metadata = json.loads(metadata_path.read_text())
    revision = metadata.get("git", {}).get("commit", "")
    overrides = metadata.get("args")
    if (
        not isinstance(revision, str)
        or not re.fullmatch(r"[0-9a-fA-F]{40}", revision)
        or not (
            isinstance(overrides, list)
            and all(isinstance(value, str) for value in overrides)
            and any(value.lstrip("+").startswith("experiment=") for value in overrides)
        )
    ):
        raise ValueError(
            "Legacy WSD recovery needs recorded Git commit and Hydra arguments"
        )
    match = WSD_CHECKPOINT_PATTERN.fullmatch(checkpoint_name)
    if match is None:
        raise ValueError(f"Not a WSD final checkpoint: {checkpoint_name}")

    repo_root = Path(__file__).resolve().parents[2]
    archived = subprocess.run(
        ["git", "archive", revision, "configs"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if archived.returncode:
        raise ValueError(
            f"Cannot recover legacy WSD configuration: Git revision {revision} "
            "must be available locally. Fetch the training history or export using "
            "the original local training directory."
        )
    with TemporaryDirectory(prefix="hear-wsd-config-") as temporary:
        config_root = Path(temporary)
        with tarfile.open(fileobj=io.BytesIO(archived.stdout)) as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or path.parts[0] != "configs"
                    or path.suffix not in {".yaml", ".yml"}
                ):
                    continue
                source = archive.extractfile(member)
                if source is not None:
                    target = config_root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read())
        with initialize_config_dir(
            version_base="1.3", config_dir=str(config_root / "configs")
        ):
            cfg = compose(config_name="train", overrides=overrides)
            plan = build_wsd_multitarget_plan(
                OmegaConf.to_container(cfg.model.lr_scheduler, resolve=True)
            )
            target_steps, fork_steps, cooldown_steps = map(int, match.groups())
            if not any(
                (target.target_steps, target.decay_start_step, target.cooldown_steps)
                == (target_steps, fork_steps, cooldown_steps)
                for target in plan.targets
            ):
                raise ValueError(
                    "WSD checkpoint does not match the recorded training plan"
                )
            with open_dict(cfg):
                cfg.paths.root_dir = str(repo_root)
                cfg.trainer.max_steps = target_steps
                cfg.model.lr_scheduler.decay_start_step = fork_steps
                # Lightning logged the actual data sample rate even in old runs.
                if "target_sample_rate" in run_config:
                    cfg.data.target_sample_rate = run_config["target_sample_rate"]
            recovered = OmegaConf.create(
                {
                    "model": OmegaConf.to_container(cfg.model, resolve=True),
                    "data": {"target_sample_rate": int(cfg.data.target_sample_rate)},
                    "trainer": {"max_steps": target_steps},
                    "config_recovery": {
                        "source": "wandb-metadata.json",
                        "git_revision": revision,
                    },
                }
            )
    hydra_dir = destination / ".hydra"
    hydra_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(recovered, hydra_dir / "config.yaml")
    if not (hydra_dir / "overrides.yaml").is_file():
        OmegaConf.save(OmegaConf.create(overrides), hydra_dir / "overrides.yaml")
    log.warning(
        "Recovered legacy WSD export config from launch arguments and Git %s. "
        "Uncommitted configuration changes cannot be recovered; encoder weights "
        "will be checked strictly during export.",
        revision,
    )
