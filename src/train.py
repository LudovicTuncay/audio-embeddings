from __future__ import annotations

import gc
import json
import shutil
import time
import warnings
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence

import hydra
import lightning as L
import rootutils
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.callbacks.safetensors_callback import (  # noqa: E402
    convert_checkpoint_to_safetensors,
)
from src.utils import RankedLogger, extras  # noqa: E402
from src.utils import instantiate_callbacks, instantiate_loggers  # noqa: E402
from src.utils.logging_utils import upload_hydra_snapshot  # noqa: E402
from src.utils.wsd_multitarget import StableMilestoneCheckpoint  # noqa: E402
from src.utils.wsd_multitarget import WSDMultiTargetPlan, WSDTarget  # noqa: E402
from src.utils.wsd_multitarget import build_wsd_multitarget_plan  # noqa: E402
from src.utils.wsd_multitarget import select_stable_checkpoints  # noqa: E402
from slurm_scripts.submit_timing import format_timedelta  # noqa: E402
from slurm_scripts.submit_timing import load_checkpoint_elapsed_time  # noqa: E402
from slurm_scripts.submit_timing import parse_lightning_time  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)

# Lightning's pytree helper (2.5.6, unchanged on its master) still builds
# torch's LeafSpec, which torch 2.14 deprecates. Harmless; silence only that.
warnings.filterwarnings(
    "ignore",
    message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
    category=FutureWarning,
)


def _run_single_training(
    cfg: DictConfig,
    *,
    extra_callbacks: Sequence[Callback] = (),
    run_test: bool = True,
) -> Dict[str, Any]:
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: L.LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: L.LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[L.Callback] = instantiate_callbacks(cfg.get("callbacks"))
    callbacks.extend(extra_callbacks)

    callbacks_cfg = cfg.get("callbacks")
    if (
        isinstance(callbacks_cfg, DictConfig)
        and "model_checkpoint" in callbacks_cfg
        and callbacks_cfg.model_checkpoint is None
        and cfg.trainer.get("enable_checkpointing", True)
    ):
        log.warning(
            "`callbacks.model_checkpoint` is null in the composed config. "
            "Lightning will use its default ModelCheckpoint callback, which may not "
            "save `last.ckpt` and can change filename conventions. Remove the null "
            "override or set explicit checkpoint fields in the experiment config."
        )

    if (
        cfg.get("train")
        and cfg.trainer.get("enable_checkpointing", True)
        and not any(isinstance(callback, ModelCheckpoint) for callback in callbacks)
    ):
        log.warning(
            "No explicit ModelCheckpoint callback was instantiated from config; "
            "Lightning default checkpointing behavior will be used."
        )

    log.info("Instantiating loggers...")
    logger: List[L.Logger] = instantiate_loggers(cfg.get("logger"))

    torch.set_float32_matmul_precision("medium")
    for lg in logger:
        if isinstance(lg, WandbLogger):
            config_tree_path = Path(cfg.paths.output_dir, "config_tree.log")
            if config_tree_path.exists():
                log.info("Logging config tree to WandB...")
                lg.experiment.save(
                    str(config_tree_path), policy="now", base_path=cfg.paths.output_dir
                )

            upload_hydra_snapshot(lg, Path(cfg.paths.output_dir))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=logger,
    )

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    if cfg.get("test") and run_test:
        _run_test(object_dict)

    return object_dict


def _run_test(object_dict: Dict[str, Any]) -> None:
    log.info("Starting testing!")
    trainer: L.Trainer = object_dict["trainer"]
    ckpt_path = None
    checkpoint_callback = trainer.checkpoint_callback
    if checkpoint_callback is not None:
        ckpt_cb = checkpoint_callback
        if isinstance(ckpt_cb, ModelCheckpoint) and ckpt_cb.best_model_path:
            ckpt_path = ckpt_cb.best_model_path
        elif isinstance(ckpt_cb, ModelCheckpoint) and ckpt_cb.last_model_path:
            ckpt_path = ckpt_cb.last_model_path
            log.info("Best ckpt not found. Using last checkpoint for testing.")
        else:
            log.info("No checkpoint found. Using current weights for testing.")
    trainer.test(
        model=object_dict["model"],
        datamodule=object_dict["datamodule"],
        ckpt_path=ckpt_path,
    )


def _checkpoint_defaults(cfg: DictConfig) -> tuple[int, str | None, str]:
    callbacks_cfg = cfg.get("callbacks")
    if not isinstance(callbacks_cfg, DictConfig):
        return 1, None, "min"
    checkpoint_cfg = callbacks_cfg.get("model_checkpoint")
    if not isinstance(checkpoint_cfg, DictConfig):
        return 1, None, "min"
    return (
        int(checkpoint_cfg.get("save_top_k", 1)),
        checkpoint_cfg.get("monitor"),
        str(checkpoint_cfg.get("mode", "min")),
    )


def _multitarget_plan(cfg: DictConfig) -> WSDMultiTargetPlan | None:
    scheduler_cfg = cfg.model.get("lr_scheduler")
    if not isinstance(scheduler_cfg, DictConfig):
        return None
    raw_targets = scheduler_cfg.get("target_steps")
    if not isinstance(raw_targets, (list, tuple, ListConfig)) or not raw_targets:
        return None
    top_k, monitor, mode = _checkpoint_defaults(cfg)
    return build_wsd_multitarget_plan(
        scheduler_cfg,
        default_top_k=top_k,
        default_monitor=monitor,
        default_mode=mode,
    )


def _base_wandb_name(cfg: DictConfig) -> str:
    logger_cfg = cfg.get("logger")
    if isinstance(logger_cfg, DictConfig):
        wandb_cfg = logger_cfg.get("wandb")
        if isinstance(wandb_cfg, DictConfig) and wandb_cfg.get("name"):
            return str(wandb_cfg.name)
    return str(cfg.get("run_name_prefix", "wsd"))


def _stage_config(
    cfg: DictConfig,
    *,
    output_dir: Path,
    run_name: str,
) -> DictConfig:
    stage_cfg = deepcopy(cfg)
    with open_dict(stage_cfg):
        stage_cfg.paths.output_dir = str(output_dir)
        stage_cfg.trainer.default_root_dir = str(output_dir)
        if isinstance(stage_cfg.get("logger"), DictConfig):
            wandb_cfg = stage_cfg.logger.get("wandb")
            if isinstance(wandb_cfg, DictConfig):
                wandb_cfg.name = run_name
                wandb_cfg.save_dir = str(output_dir)
                wandb_cfg.group = f"{_base_wandb_name(cfg)}-multitarget"
        callbacks_cfg = stage_cfg.get("callbacks")
        if isinstance(callbacks_cfg, DictConfig):
            checkpoint_cfg = callbacks_cfg.get("model_checkpoint")
            if isinstance(checkpoint_cfg, DictConfig):
                checkpoint_cfg.dirpath = str(output_dir / "checkpoints")
                checkpoint_cfg.save_last = True
                checkpoint_cfg.save_top_k = 0
                checkpoint_cfg.save_weights_only = False
    return stage_cfg


@rank_zero_only
def _materialize_stage_hydra_snapshot(
    cfg: DictConfig,
    *,
    source_hydra_dir: Path,
) -> None:
    """Persist the effective config used by an individual WSD stage."""

    output_dir = Path(str(cfg.paths.output_dir))
    stage_hydra_dir = output_dir / ".hydra"
    stage_hydra_dir.mkdir(parents=True, exist_ok=True)

    if source_hydra_dir.is_dir():
        for source_path in source_hydra_dir.iterdir():
            if source_path.is_file() and source_path.name != "config.yaml":
                shutil.copy2(source_path, stage_hydra_dir / source_path.name)

    # The root Hydra snapshot describes the overall multi-target request. Each
    # stage needs the effective config after max_steps, scheduler, checkpoint,
    # logger, and output paths have been specialized for that stage.
    OmegaConf.save(cfg, stage_hydra_dir / "config.yaml", resolve=True)
    if not (stage_hydra_dir / "overrides.yaml").is_file():
        OmegaConf.save(OmegaConf.create([]), stage_hydra_dir / "overrides.yaml")


def _stable_config(
    cfg: DictConfig,
    plan: WSDMultiTargetPlan,
    *,
    output_dir: Path,
) -> DictConfig:
    stage_cfg = _stage_config(
        cfg,
        output_dir=output_dir,
        run_name=f"{_base_wandb_name(cfg)}-stable",
    )
    with open_dict(stage_cfg):
        stage_cfg.test = False
        stage_cfg.trainer.max_steps = plan.stable_end_step
        stage_cfg.model.lr_scheduler.type = "warmup_stable"
        stage_cfg.model.lr_scheduler.warmup_steps = plan.warmup_steps
        callbacks_cfg = stage_cfg.get("callbacks")
        if isinstance(callbacks_cfg, DictConfig):
            if "safetensors" in callbacks_cfg:
                callbacks_cfg.safetensors = None
            if "wandb_offline_checkpoint" in callbacks_cfg:
                callbacks_cfg.wandb_offline_checkpoint = None
    return stage_cfg


def _cooldown_config(
    cfg: DictConfig,
    target: WSDTarget,
    *,
    output_dir: Path,
    checkpoint_path: Path,
) -> DictConfig:
    stage_cfg = _stage_config(
        cfg,
        output_dir=output_dir,
        run_name=f"{_base_wandb_name(cfg)}-{target.artifact_stem}",
    )
    with open_dict(stage_cfg):
        stage_cfg.ckpt_path = str(checkpoint_path)
        stage_cfg.trainer.max_steps = target.target_steps
        stage_cfg.model.lr_scheduler.type = "warmup_stable_decay"
        stage_cfg.model.lr_scheduler.warmup_steps = int(
            cfg.model.lr_scheduler.warmup_steps
        )
        stage_cfg.model.lr_scheduler.decay_start_step = target.decay_start_step
        callbacks_cfg = stage_cfg.get("callbacks")
        if isinstance(callbacks_cfg, DictConfig):
            if "safetensors" in callbacks_cfg:
                # Export one unambiguously named final file after the target finishes.
                callbacks_cfg.safetensors = None
            if "wandb_offline_checkpoint" in callbacks_cfg:
                callbacks_cfg.wandb_offline_checkpoint = None
    return stage_cfg


def _export_final_checkpoint(
    cfg: DictConfig, trainer: L.Trainer, checkpoint: Path, output: Path
) -> None:
    if trainer.is_global_zero:
        calibrate = cfg.get("whitening", {}).get("enabled", False)
        convert_checkpoint_to_safetensors(
            checkpoint,
            output,
            whitening_config=cfg if calibrate else None,
            device=trainer.strategy.root_device,
        )
    trainer.strategy.barrier("export-final-checkpoint")


def _finish_wandb() -> None:
    try:
        import wandb

        if wandb.run:
            wandb.finish()
    except ImportError:
        return


@rank_zero_only
def _upload_files(
    loggers: Sequence[L.Logger],
    paths: Sequence[Path],
    *,
    base_path: Path,
) -> None:
    for logger in loggers:
        if not isinstance(logger, WandbLogger):
            continue
        for path in paths:
            if path.is_file():
                logger.experiment.save(
                    str(path),
                    base_path=str(base_path),
                    policy="now",
                )


def _release_training_objects(object_dict: Dict[str, Any]) -> None:
    object_dict.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _multitarget_output_root(cfg: DictConfig) -> Path:
    """Keep resumed multi-stage work in its original Hydra output directory."""

    checkpoint_value = cfg.get("ckpt_path")
    if checkpoint_value:
        checkpoint_path = Path(str(checkpoint_value)).expanduser().resolve()
        parts = checkpoint_path.parts
        for stage_directory in ("wsd_stable", "wsd_targets"):
            if stage_directory in parts:
                stage_index = parts.index(stage_directory)
                if stage_index > 0:
                    return Path(*parts[:stage_index])
    return Path(str(cfg.paths.output_dir)).resolve()


def _resume_checkpoint_for_target(
    cfg: DictConfig,
    target: WSDTarget,
    *,
    fork_checkpoint: Path,
) -> Path:
    checkpoint_value = cfg.get("ckpt_path")
    if not checkpoint_value:
        return fork_checkpoint
    candidate = Path(str(checkpoint_value)).expanduser().resolve()
    if target.artifact_stem in candidate.parts:
        return candidate
    return fork_checkpoint


def _job_deadline(cfg: DictConfig) -> float | None:
    max_time = cfg.trainer.get("max_time")
    if max_time is None:
        return None
    if isinstance(max_time, timedelta):
        configured_seconds = max_time.total_seconds()
    else:
        configured_seconds = parse_lightning_time(str(max_time)).total_seconds()
    elapsed_seconds = 0.0
    checkpoint_value = cfg.get("ckpt_path")
    if checkpoint_value:
        try:
            elapsed_seconds = load_checkpoint_elapsed_time(
                Path(str(checkpoint_value)).expanduser()
            ).total_seconds()
        except (OSError, TypeError, ValueError):
            # Local/test checkpoints may not include a Timer. Lightning will still
            # enforce the configured wall-time from zero for those runs.
            elapsed_seconds = 0.0
    remaining_seconds = max(0.0, configured_seconds - elapsed_seconds)
    return time.monotonic() + remaining_seconds


def _apply_job_deadline(
    stage_cfg: DictConfig,
    *,
    checkpoint_path: Path | None,
    deadline: float | None,
) -> float | None:
    if deadline is None:
        return None
    remaining_seconds = max(0.0, deadline - time.monotonic())
    checkpoint_elapsed = timedelta(0)
    if checkpoint_path is not None:
        try:
            checkpoint_elapsed = load_checkpoint_elapsed_time(checkpoint_path)
        except (OSError, TypeError, ValueError):
            checkpoint_elapsed = timedelta(0)
    cumulative_limit = checkpoint_elapsed + timedelta(seconds=remaining_seconds)
    with open_dict(stage_cfg):
        stage_cfg.trainer.max_time = format_timedelta(cumulative_limit)
    return remaining_seconds


@rank_zero_only
def _finalize_stable_retention(
    *,
    retained_records,
    root_output: Path,
    plan: WSDMultiTargetPlan,
    final_artifacts: Sequence[Path],
) -> None:
    retained_paths = {Path(record.path).absolute() for record in retained_records}
    stable_checkpoint_dir = root_output / "wsd_stable" / "checkpoints"
    for checkpoint_path in stable_checkpoint_dir.glob("*.ckpt"):
        if checkpoint_path.absolute() not in retained_paths:
            checkpoint_path.unlink(missing_ok=True)
    summary = {
        "additional_stable_steps": list(plan.additional_stable_steps),
        "warmup_steps": plan.warmup_steps,
        "stable_checkpoint_top_k": plan.stable_checkpoint_top_k,
        "stable_checkpoint_monitor": plan.monitor,
        "stable_checkpoint_mode": plan.mode,
        "execution_order": [asdict_target(target) for target in plan.execution_order],
        "retained_stable_checkpoints": [
            str(Path(record.path)) for record in retained_records
        ],
        "final_artifacts": [str(path) for path in final_artifacts],
    }
    summary_path = root_output / "wsd_artifacts" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def _completed_multitarget_artifacts(
    *,
    summary_path: Path,
    plan: WSDMultiTargetPlan,
) -> tuple[Path, ...] | None:
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, TypeError, ValueError):
        return None
    expected_plan = [asdict_target(target) for target in plan.execution_order]
    if (
        summary.get("additional_stable_steps", []) != list(plan.additional_stable_steps)
        or summary.get("warmup_steps") != plan.warmup_steps
        or summary.get("stable_checkpoint_top_k") != plan.stable_checkpoint_top_k
        or summary.get("stable_checkpoint_monitor") != plan.monitor
        or summary.get("stable_checkpoint_mode") != plan.mode
        or summary.get("execution_order") != expected_plan
    ):
        return None
    final_artifacts = tuple(Path(path) for path in summary.get("final_artifacts", ()))
    if len(final_artifacts) != len(plan.targets) or not all(
        path.is_file() for path in final_artifacts
    ):
        return None
    return final_artifacts


def _save_wsd_resume_checkpoint(trainer: L.Trainer) -> None:
    """Persist the exact stopping step, even between periodic checkpoint saves."""
    callback = trainer.checkpoint_callback
    if not isinstance(callback, ModelCheckpoint) or not callback.save_last:
        raise RuntimeError(
            "Multi-target WSD requires ModelCheckpoint with save_last=True"
        )
    if not callback.last_model_path:
        if callback.dirpath is None:
            raise RuntimeError(
                "Multi-target WSD checkpoint directory is not configured"
            )
        callback.last_model_path = str(Path(callback.dirpath) / "last.ckpt")
    # Lightning's on_train_end can leave last.ckpt at an earlier periodic save.
    # All ranks must participate so distributed optimizer state is preserved.
    trainer.save_checkpoint(callback.last_model_path, weights_only=False)


def _run_multitarget_wsd(
    cfg: DictConfig,
    plan: WSDMultiTargetPlan,
) -> Dict[str, Any]:
    root_output = _multitarget_output_root(cfg)
    stable_output = root_output / "wsd_stable"
    stable_checkpoint_dir = stable_output / "checkpoints"
    final_artifact_dir = root_output / "wsd_artifacts" / "final"
    final_artifact_dir.mkdir(parents=True, exist_ok=True)
    summary_path = root_output / "wsd_artifacts" / "summary.json"
    completed_artifacts = _completed_multitarget_artifacts(
        summary_path=summary_path,
        plan=plan,
    )
    if completed_artifacts is not None:
        log.info("This multi-target WSD plan is already complete; nothing to run.")
        return {
            "cfg": cfg,
            "plan": plan,
            "status": "complete",
            "final_artifacts": list(completed_artifacts),
        }
    deadline = _job_deadline(cfg)

    log.info(
        "Starting multi-target WSD: "
        f"warmup={plan.warmup_steps}, forks={list(plan.fork_steps)}, "
        f"targets={[target.target_steps for target in plan.execution_order]}"
    )
    milestone_callback = StableMilestoneCheckpoint(
        milestone_steps=plan.fork_steps,
        dirpath=stable_checkpoint_dir,
        monitor=plan.monitor,
    )
    existing_fork_steps = {record.step for record in milestone_callback.records}
    stable_is_complete = all(step in existing_fork_steps for step in plan.fork_steps)
    if not stable_is_complete:
        checkpoint_value = cfg.get("ckpt_path")
        if checkpoint_value and "wsd_targets" in Path(str(checkpoint_value)).parts:
            raise RuntimeError(
                "Cannot reconstruct missing stable fork checkpoints from a cooldown "
                "branch checkpoint. Restore the original wsd_stable directory or "
                "resume from a stable-stage checkpoint."
            )
        stable_cfg = _stable_config(cfg, plan, output_dir=stable_output)
        stable_resume = (
            Path(str(stable_cfg.ckpt_path)).expanduser()
            if stable_cfg.get("ckpt_path")
            else None
        )
        _apply_job_deadline(
            stable_cfg,
            checkpoint_path=stable_resume,
            deadline=deadline,
        )
        _materialize_stage_hydra_snapshot(
            stable_cfg,
            source_hydra_dir=root_output / ".hydra",
        )
        stable_objects = _run_single_training(
            stable_cfg,
            extra_callbacks=(milestone_callback,),
        )
        _save_wsd_resume_checkpoint(stable_objects["trainer"])
        stable_step = int(stable_objects["trainer"].global_step)

        if stable_step < plan.stable_end_step:
            checkpoint_callback = stable_objects["trainer"].checkpoint_callback
            resume_path = None
            if isinstance(checkpoint_callback, ModelCheckpoint):
                resume_path = checkpoint_callback.last_model_path
            if resume_path:
                _upload_files(
                    stable_objects["logger"],
                    (Path(resume_path),),
                    base_path=stable_output,
                )
            log.warning(
                f"Stable trajectory stopped at step {stable_step} before required "
                f"step {plan.stable_end_step}. Resume from "
                f"{resume_path or 'the latest Lightning checkpoint'}; cooldown "
                "branches were not started."
            )
            _finish_wandb()
            return {
                "cfg": cfg,
                "plan": plan,
                "status": "stable_incomplete",
                "global_step": stable_step,
                "resume_checkpoint": resume_path,
            }

        retained_records = select_stable_checkpoints(
            milestone_callback.records,
            top_k=plan.stable_checkpoint_top_k,
            mode=plan.mode,
        )
        _upload_files(
            stable_objects["logger"],
            tuple(Path(record.path) for record in retained_records),
            base_path=stable_output,
        )
        _finish_wandb()
        _release_training_objects(stable_objects)
    else:
        log.info("All stable fork checkpoints already exist; skipping stable training.")

    records_by_step = {record.step: record for record in milestone_callback.records}
    missing_forks = [step for step in plan.fork_steps if step not in records_by_step]
    if missing_forks:
        raise RuntimeError(
            "Stable training completed without required fork checkpoints at steps "
            f"{missing_forks}"
        )

    retained_records = select_stable_checkpoints(
        milestone_callback.records,
        top_k=plan.stable_checkpoint_top_k,
        mode=plan.mode,
    )

    final_artifacts: list[Path] = []
    for target in plan.execution_order:
        final_safetensors = final_artifact_dir / f"{target.artifact_stem}.safetensors"
        if final_safetensors.is_file():
            log.info(f"Finished target {target.target_steps} already exists; skipping.")
            final_artifacts.append(final_safetensors)
            continue
        fork_checkpoint = Path(records_by_step[target.decay_start_step].path)
        branch_resume_checkpoint = _resume_checkpoint_for_target(
            cfg,
            target,
            fork_checkpoint=fork_checkpoint,
        )
        branch_output = root_output / "wsd_targets" / target.artifact_stem
        branch_cfg = _cooldown_config(
            cfg,
            target,
            output_dir=branch_output,
            checkpoint_path=branch_resume_checkpoint,
        )
        remaining_seconds = _apply_job_deadline(
            branch_cfg,
            checkpoint_path=branch_resume_checkpoint,
            deadline=deadline,
        )
        if remaining_seconds is not None and remaining_seconds < 60.0:
            log.warning(
                "Less than one minute remains in this allocation. Resume the "
                f"multi-target run from {branch_resume_checkpoint} to start target "
                f"{target.target_steps}."
            )
            return {
                "cfg": cfg,
                "plan": plan,
                "status": "cooldown_pending",
                "target": target,
                "resume_checkpoint": str(branch_resume_checkpoint),
                "final_artifacts": final_artifacts,
            }
        log.info(
            f"Running cooldown target={target.target_steps} from stable "
            f"step={target.decay_start_step} for {target.cooldown_steps} steps"
        )
        _materialize_stage_hydra_snapshot(
            branch_cfg,
            source_hydra_dir=root_output / ".hydra",
        )
        branch_objects = _run_single_training(branch_cfg, run_test=False)
        _save_wsd_resume_checkpoint(branch_objects["trainer"])
        branch_step = int(branch_objects["trainer"].global_step)
        if branch_step < target.target_steps:
            checkpoint_callback = branch_objects["trainer"].checkpoint_callback
            resume_path = None
            if isinstance(checkpoint_callback, ModelCheckpoint):
                resume_path = checkpoint_callback.last_model_path
            log.warning(
                f"Cooldown target {target.target_steps} stopped at step "
                f"{branch_step}. Resume this branch from "
                f"{resume_path or 'the latest Lightning checkpoint'}."
            )
            _finish_wandb()
            return {
                "cfg": cfg,
                "plan": plan,
                "status": "cooldown_incomplete",
                "target": target,
                "global_step": branch_step,
                "resume_checkpoint": resume_path,
                "final_artifacts": final_artifacts,
            }

        if cfg.get("test"):
            _run_test(branch_objects)

        checkpoint_callback = branch_objects["trainer"].checkpoint_callback
        if not isinstance(checkpoint_callback, ModelCheckpoint):
            raise RuntimeError(
                "Cooldown branch did not have a ModelCheckpoint callback"
            )
        final_checkpoint = Path(checkpoint_callback.last_model_path)
        _export_final_checkpoint(
            branch_cfg, branch_objects["trainer"], final_checkpoint, final_safetensors
        )
        provenance_path = Path(f"{final_safetensors}.provenance.json")
        _upload_files(
            branch_objects["logger"],
            (final_safetensors, provenance_path),
            base_path=root_output,
        )
        if branch_objects["trainer"].is_global_zero:
            for branch_checkpoint in Path(checkpoint_callback.dirpath).glob("*.ckpt"):
                branch_checkpoint.unlink(missing_ok=True)
        branch_objects["trainer"].strategy.barrier(f"cleanup-{target.artifact_stem}")
        final_artifacts.append(final_safetensors)
        _finish_wandb()
        _release_training_objects(branch_objects)

    _finalize_stable_retention(
        retained_records=retained_records,
        root_output=root_output,
        plan=plan,
        final_artifacts=final_artifacts,
    )
    return {
        "cfg": cfg,
        "plan": plan,
        "status": "complete",
        "stable_checkpoints": retained_records,
        "final_artifacts": final_artifacts,
    }


def asdict_target(target: WSDTarget) -> dict[str, int]:
    return {
        "target_steps": target.target_steps,
        "cooldown_steps": target.cooldown_steps,
        "decay_start_step": target.decay_start_step,
        "requested_index": target.requested_index,
    }


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Dict[str, Any]:
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)
    extras(cfg)

    plan = _multitarget_plan(cfg)
    if plan is not None:
        return _run_multitarget_wsd(cfg, plan)
    if not (cfg.get("train") and cfg.get("whitening", {}).get("enabled", False)):
        return _run_single_training(cfg)
    objects = _run_single_training(cfg, run_test=False)
    trainer = objects["trainer"]
    if (
        trainer.checkpoint_callback is not None
        and not trainer.fast_dev_run
        and trainer.max_steps > 0
        and trainer.global_step >= trainer.max_steps
    ):
        # Save the exact endpoint even when the last periodic save was earlier.
        checkpoint = Path(trainer.checkpoint_callback.dirpath) / "last.ckpt"
        trainer.save_checkpoint(checkpoint)
        output = checkpoint.with_suffix(".safetensors")
        _export_final_checkpoint(cfg, trainer, checkpoint, output)
        _upload_files(
            objects["logger"],
            (output, Path(f"{output}.provenance.json")),
            base_path=checkpoint.parent.parent,
        )
        objects["final_artifacts"] = [output]
    if cfg.get("test"):
        _run_test(objects)
    return objects


if __name__ == "__main__":
    main()
