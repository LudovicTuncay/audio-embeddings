from pathlib import Path

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.train import _run_multitarget_wsd
from src.utils.lr_schedulers import LinearWarmupStable
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay
from src.utils.wsd_multitarget import StableCheckpointRecord
from src.utils.wsd_multitarget import StableMilestoneCheckpoint
from src.utils.wsd_multitarget import build_wsd_multitarget_plan
from src.utils.wsd_multitarget import select_stable_checkpoints

pytestmark = pytest.mark.wsd


class _TinyWSDModel(L.LightningModule):
    def __init__(
        self,
        *,
        warmup_steps: int,
        decay_start_step: int | None = None,
        total_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.warmup_steps = warmup_steps
        self.decay_start_step = decay_start_step
        self.total_steps = total_steps

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        return torch.nn.functional.mse_loss(inputs * self.weight, targets)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        if self.decay_start_step is None:
            schedule = LinearWarmupStable(self.warmup_steps)
        else:
            schedule = LinearWarmupStableCosineDecay(
                warmup_steps=self.warmup_steps,
                decay_start_step=self.decay_start_step,
                total_steps=int(self.total_steps),
                final_lr_ratio=0.01,
            )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class _TinyConfiguredWSDModel(L.LightningModule):
    def __init__(self, lr_scheduler) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.scheduler_config = lr_scheduler

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        return torch.nn.functional.mse_loss(inputs * self.weight, targets)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        scheduler_type = str(self.scheduler_config.type)
        if scheduler_type == "warmup_stable":
            schedule = LinearWarmupStable(int(self.scheduler_config.warmup_steps))
        else:
            schedule = LinearWarmupStableCosineDecay(
                warmup_steps=int(self.scheduler_config.warmup_steps),
                decay_start_step=int(self.scheduler_config.decay_start_step),
                total_steps=int(self.scheduler_config.total_steps),
                final_lr_ratio=float(self.scheduler_config.final_lr_ratio),
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule),
                "interval": "step",
            },
        }


class _TinyDataModule(L.LightningDataModule):
    def train_dataloader(self) -> DataLoader:
        return _loader()


def _loader() -> DataLoader:
    dataset = TensorDataset(torch.ones(32, 1), torch.zeros(32, 1))
    return DataLoader(dataset, batch_size=1)


def _trainer(*, max_steps: int, callbacks, root: Path) -> L.Trainer:
    return L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=max_steps,
        max_epochs=2,
        logger=False,
        callbacks=list(callbacks),
        default_root_dir=root,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )


def test_plan_orders_branches_by_fork_step_not_target_step() -> None:
    plan = build_wsd_multitarget_plan(
        {
            "type": "warmup_stable_decay",
            "warmup_steps": 10,
            "target_steps": [100, 200],
            "cooldown_steps": [0.1, 0.6],
            "stable_checkpoint_top_k": 1,
        }
    )

    assert plan.fork_steps == (80, 90)
    assert [target.target_steps for target in plan.execution_order] == [200, 100]
    assert [target.cooldown_steps for target in plan.execution_order] == [120, 10]


def test_fixed_cooldown_and_topk_retention() -> None:
    plan = build_wsd_multitarget_plan(
        {
            "type": "warmup_stable_decay",
            "warmup_steps": 10,
            "target_steps": [100, 200, 300],
            "cooldown_steps": 20,
        }
    )
    records = [
        StableCheckpointRecord(step=80, path="80.ckpt", score=3.0),
        StableCheckpointRecord(step=180, path="180.ckpt", score=2.0),
        StableCheckpointRecord(step=280, path="280.ckpt", score=1.0),
    ]

    assert plan.fork_steps == (80, 180, 280)
    assert [
        record.step
        for record in select_stable_checkpoints(records, top_k=1, mode="min")
    ] == [280]
    assert [
        record.step
        for record in select_stable_checkpoints(records, top_k=-1, mode="min")
    ] == [80, 180, 280]


def test_dummy_model_trains_one_stable_prefix_and_two_cooldown_branches(
    tmp_path: Path,
) -> None:
    plan = build_wsd_multitarget_plan(
        {
            "type": "warmup_stable_decay",
            "warmup_steps": 2,
            "target_steps": [6, 10],
            "cooldown_steps": 2,
            "stable_checkpoint_top_k": -1,
        }
    )
    milestone = StableMilestoneCheckpoint(
        milestone_steps=plan.fork_steps,
        dirpath=tmp_path / "stable",
    )
    stable_trainer = _trainer(
        max_steps=plan.stable_end_step,
        callbacks=[milestone],
        root=tmp_path / "stable-run",
    )
    stable_trainer.fit(_TinyWSDModel(warmup_steps=2), train_dataloaders=_loader())

    assert [record.step for record in milestone.records] == [4, 8]
    assert all(Path(record.path).is_file() for record in milestone.records)

    records_by_step = {record.step: record for record in milestone.records}
    for target in plan.execution_order:
        checkpoint = ModelCheckpoint(
            dirpath=tmp_path / target.artifact_stem,
            save_last=True,
            save_top_k=0,
        )
        branch_trainer = _trainer(
            max_steps=target.target_steps,
            callbacks=[checkpoint],
            root=tmp_path / f"branch-{target.target_steps}",
        )
        branch_trainer.fit(
            _TinyWSDModel(
                warmup_steps=2,
                decay_start_step=target.decay_start_step,
                total_steps=target.target_steps,
            ),
            train_dataloaders=_loader(),
            ckpt_path=records_by_step[target.decay_start_step].path,
        )

        assert branch_trainer.global_step == target.target_steps
        assert Path(checkpoint.last_model_path).is_file()


def test_orchestrator_exports_every_target_and_applies_stable_topk(
    tmp_path: Path,
) -> None:
    scheduler_config = {
        "type": "warmup_stable_decay",
        "warmup_steps": 2,
        "total_steps": 10,
        "target_steps": [6, 10],
        "cooldown_steps": [1, 6],
        "final_lr_ratio": 0.01,
        "stable_checkpoint_top_k": 1,
        "stable_checkpoint_monitor": None,
        "stable_checkpoint_mode": "min",
    }
    cfg = OmegaConf.create(
        {
            "train": True,
            "test": False,
            "ckpt_path": None,
            "run_name_prefix": "tiny-wsd",
            "paths": {"output_dir": str(tmp_path)},
            "data": {"_target_": f"{__name__}._TinyDataModule"},
            "model": {
                "_target_": f"{__name__}._TinyConfiguredWSDModel",
                "lr_scheduler": scheduler_config,
            },
            "callbacks": {
                "model_checkpoint": {
                    "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "dirpath": str(tmp_path / "checkpoints"),
                    "save_last": True,
                    "save_top_k": 1,
                    "save_weights_only": False,
                }
            },
            "logger": None,
            "trainer": {
                "_target_": "lightning.pytorch.Trainer",
                "accelerator": "cpu",
                "devices": 1,
                "max_steps": 10,
                "max_epochs": 2,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "limit_val_batches": 0,
                "num_sanity_val_steps": 0,
            },
        }
    )
    plan = build_wsd_multitarget_plan(scheduler_config)
    root_hydra_dir = tmp_path / ".hydra"
    root_hydra_dir.mkdir()
    (root_hydra_dir / "config.yaml").write_text("root: true\n")
    (root_hydra_dir / "overrides.yaml").write_text("- experiment=tiny-wsd\n")

    result = _run_multitarget_wsd(cfg, plan)

    assert result["status"] == "complete"
    assert [target.target_steps for target in plan.execution_order] == [10, 6]
    final_artifacts = sorted(
        (tmp_path / "wsd_artifacts" / "final").glob("*.safetensors")
    )
    assert len(final_artifacts) == 2
    assert (
        tmp_path / "wsd_stable" / "checkpoints" / "stable-step-000000005.ckpt"
    ).is_file()
    assert not (
        tmp_path / "wsd_stable" / "checkpoints" / "stable-step-000000004.ckpt"
    ).exists()
    assert len(list((tmp_path / "wsd_stable" / "checkpoints").glob("*.ckpt"))) == 1
    assert not list((tmp_path / "wsd_targets").rglob("*.ckpt"))
    assert (tmp_path / "wsd_artifacts" / "summary.json").is_file()

    stable_config = OmegaConf.load(tmp_path / "wsd_stable" / ".hydra" / "config.yaml")
    assert stable_config.trainer.max_steps == plan.stable_end_step
    assert stable_config.model.lr_scheduler.type == "warmup_stable"
    assert (
        tmp_path / "wsd_stable" / ".hydra" / "overrides.yaml"
    ).read_text() == "- experiment=tiny-wsd\n"

    for target in plan.targets:
        branch_hydra_dir = tmp_path / "wsd_targets" / target.artifact_stem / ".hydra"
        branch_config = OmegaConf.load(branch_hydra_dir / "config.yaml")
        assert branch_config.trainer.max_steps == target.target_steps
        assert branch_config.model.lr_scheduler.type == "warmup_stable_decay"
        assert (
            branch_config.model.lr_scheduler.decay_start_step == target.decay_start_step
        )
        assert (branch_hydra_dir / "overrides.yaml").read_text() == (
            "- experiment=tiny-wsd\n"
        )

    repeated_result = _run_multitarget_wsd(cfg, plan)
    assert repeated_result["status"] == "complete"
    assert len(repeated_result["final_artifacts"]) == 2
