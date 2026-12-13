"""Planning and checkpoint helpers for multi-target WSD training."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from lightning.pytorch.callbacks import Callback


@dataclass(frozen=True)
class WSDTarget:
    """One cooldown branch produced from the shared stable trajectory."""

    target_steps: int
    cooldown_steps: int
    decay_start_step: int
    requested_index: int

    @property
    def artifact_stem(self) -> str:
        return (
            f"target-{self.target_steps:09d}-fork-{self.decay_start_step:09d}-"
            f"cooldown-{self.cooldown_steps:09d}"
        )


@dataclass(frozen=True)
class WSDMultiTargetPlan:
    """Validated execution plan for a shared WSD stable trajectory."""

    warmup_steps: int
    targets: tuple[WSDTarget, ...]
    stable_checkpoint_top_k: int
    monitor: str | None
    mode: str
    additional_stable_steps: tuple[int, ...] = ()

    @property
    def fork_steps(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {target.decay_start_step for target in self.targets}
                | set(self.additional_stable_steps)
            )
        )

    @property
    def stable_end_step(self) -> int:
        return max(self.fork_steps)

    @property
    def execution_order(self) -> tuple[WSDTarget, ...]:
        # A larger target can fork earlier when it has a longer relative cooldown.
        return tuple(
            sorted(
                self.targets,
                key=lambda target: (
                    target.decay_start_step,
                    target.target_steps,
                    target.requested_index,
                ),
            )
        )


@dataclass(frozen=True)
class StableCheckpointRecord:
    """Metadata used to retain stable checkpoints after all branches finish."""

    step: int
    path: str
    score: float | None


def _as_int_steps(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{field} must contain integer optimizer steps, got {value!r}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{field} must be positive, got {result}")
    return result


def _cooldown_to_steps(value: Any, *, target_steps: int) -> int:
    if isinstance(value, bool):
        raise TypeError("cooldown_steps cannot be boolean")
    if isinstance(value, Integral):
        cooldown_steps = int(value)
        if cooldown_steps <= 0:
            raise ValueError(
                f"absolute cooldown_steps must be positive, got {cooldown_steps}"
            )
        return cooldown_steps
    if isinstance(value, Real):
        fraction = float(value)
        if not 0.0 < fraction < 1.0:
            raise ValueError(
                f"fractional cooldown_steps must be between 0 and 1, got {fraction}"
            )
        # Rounding is explicit so fractions such as one third behave predictably.
        return max(1, int(round(target_steps * fraction)))
    raise TypeError(
        "cooldown_steps entries must be positive integer steps or fractions in "
        f"(0, 1), got {value!r}"
    )


def build_wsd_multitarget_plan(
    scheduler_config: Mapping[str, Any],
    *,
    default_top_k: int = 1,
    default_monitor: str | None = None,
    default_mode: str = "min",
) -> WSDMultiTargetPlan:
    """Validate config and calculate every fork/cooldown boundary."""

    schedule_type = str(scheduler_config.get("type", "")).replace("-", "_")
    if schedule_type != "warmup_stable_decay":
        raise ValueError(
            "multi-target training requires lr_scheduler.type="
            f"warmup_stable_decay, got {schedule_type!r}"
        )

    warmup_steps = _as_int_steps(
        scheduler_config.get("warmup_steps"), field="warmup_steps"
    )
    raw_targets = scheduler_config.get("target_steps")
    if not isinstance(raw_targets, Sequence) or isinstance(raw_targets, (str, bytes)):
        raise TypeError("target_steps must be a non-empty list of optimizer steps")
    targets = [
        _as_int_steps(value, field="target_steps") for value in list(raw_targets)
    ]
    if not targets:
        raise ValueError("target_steps must not be empty")

    raw_cooldowns = scheduler_config.get("cooldown_steps")
    if isinstance(raw_cooldowns, Sequence) and not isinstance(
        raw_cooldowns, (str, bytes)
    ):
        cooldowns = list(raw_cooldowns)
        if len(cooldowns) != len(targets):
            raise ValueError(
                "a cooldown_steps list must have one entry per target_steps entry: "
                f"got {len(cooldowns)} cooldowns for {len(targets)} targets"
            )
    else:
        cooldowns = [raw_cooldowns] * len(targets)

    planned_targets: list[WSDTarget] = []
    for index, (target_steps, raw_cooldown) in enumerate(zip(targets, cooldowns)):
        cooldown_steps = _cooldown_to_steps(
            raw_cooldown,
            target_steps=target_steps,
        )
        decay_start_step = target_steps - cooldown_steps
        if decay_start_step <= warmup_steps:
            raise ValueError(
                "each cooldown must begin after the fixed warmup: "
                f"target={target_steps}, cooldown={cooldown_steps}, "
                f"fork={decay_start_step}, warmup={warmup_steps}"
            )
        planned_targets.append(
            WSDTarget(
                target_steps=target_steps,
                cooldown_steps=cooldown_steps,
                decay_start_step=decay_start_step,
                requested_index=index,
            )
        )

    identities = [
        (target.target_steps, target.cooldown_steps) for target in planned_targets
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("target_steps/cooldown_steps pairs must be unique")

    top_k = int(scheduler_config.get("stable_checkpoint_top_k", default_top_k))
    if top_k < -1:
        raise ValueError(f"stable_checkpoint_top_k must be -1 or >= 0, got {top_k}")
    raw_additional = scheduler_config.get("additional_stable_steps", [])
    if not isinstance(raw_additional, Sequence) or isinstance(
        raw_additional, (str, bytes)
    ):
        raise TypeError("additional_stable_steps must be a list of optimizer steps")
    additional = tuple(
        sorted(
            {
                _as_int_steps(value, field="additional_stable_steps")
                for value in raw_additional
            }
        )
    )
    stable_end = max(target.decay_start_step for target in planned_targets)
    if any(not warmup_steps < step <= stable_end for step in additional):
        raise ValueError(
            "additional_stable_steps must be after warmup and within the stable trajectory"
        )
    if additional and top_k != -1:
        raise ValueError(
            "additional_stable_steps requires stable_checkpoint_top_k=-1 to retain all forks"
        )
    mode = str(scheduler_config.get("stable_checkpoint_mode", default_mode)).lower()
    if mode not in {"min", "max"}:
        raise ValueError(f"stable checkpoint mode must be min or max, got {mode!r}")
    monitor_value = scheduler_config.get("stable_checkpoint_monitor", default_monitor)
    monitor = None if monitor_value in {None, "", "null"} else str(monitor_value)

    return WSDMultiTargetPlan(
        warmup_steps=warmup_steps,
        targets=tuple(planned_targets),
        stable_checkpoint_top_k=top_k,
        monitor=monitor,
        mode=mode,
        additional_stable_steps=additional,
    )


def select_stable_checkpoints(
    records: Iterable[StableCheckpointRecord],
    *,
    top_k: int,
    mode: str,
) -> tuple[StableCheckpointRecord, ...]:
    """Apply Lightning-like top-k retention, with latest-step fallback."""

    records_tuple = tuple(records)
    if top_k == -1:
        return tuple(sorted(records_tuple, key=lambda record: record.step))
    if top_k == 0:
        return ()
    if all(
        record.score is not None and math.isfinite(record.score)
        for record in records_tuple
    ):
        reverse = mode == "max"
        ranked = sorted(
            records_tuple,
            key=lambda record: (float(record.score), record.step),
            reverse=reverse,
        )
    else:
        # This also matches the expected behavior when validation is disabled: keep
        # the most recent stable forks, rather than making an arbitrary score choice.
        ranked = sorted(records_tuple, key=lambda record: record.step, reverse=True)
    return tuple(sorted(ranked[:top_k], key=lambda record: record.step))


class StableMilestoneCheckpoint(Callback):
    """Save full-state temporary checkpoints at exact WSD fork steps."""

    def __init__(
        self,
        *,
        milestone_steps: Sequence[int],
        dirpath: str | Path,
        monitor: str | None = None,
        manifest_name: str = "stable-checkpoints.json",
    ) -> None:
        super().__init__()
        self.milestone_steps = tuple(sorted({int(step) for step in milestone_steps}))
        self.dirpath = Path(dirpath)
        self.monitor = monitor
        self.manifest_path = self.dirpath / manifest_name
        self._records: dict[int, StableCheckpointRecord] = {}
        self._load_existing_manifest()

    @property
    def records(self) -> tuple[StableCheckpointRecord, ...]:
        return tuple(self._records[step] for step in sorted(self._records))

    @property
    def state_key(self) -> str:
        return (
            f"{self.__class__.__qualname__}:{','.join(map(str, self.milestone_steps))}"
        )

    def state_dict(self) -> dict[str, Any]:
        return {"records": [asdict(record) for record in self.records]}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        for raw_record in state_dict.get("records", []):
            record = StableCheckpointRecord(**raw_record)
            self._records[record.step] = record
        self._write_manifest()

    def _load_existing_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        raw_records = json.loads(self.manifest_path.read_text()).get("checkpoints", [])
        for raw_record in raw_records:
            record = StableCheckpointRecord(**raw_record)
            if Path(record.path).is_file():
                self._records[record.step] = record

    def _score(self, trainer) -> float | None:
        if self.monitor is None:
            return None
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return None
        try:
            return float(value.detach().cpu().item())
        except AttributeError:
            return float(value)

    def _write_manifest(self) -> None:
        if not self._records:
            return
        self.dirpath.mkdir(parents=True, exist_ok=True)
        payload = {"checkpoints": [asdict(record) for record in self.records]}
        temporary_path = self.manifest_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary_path.replace(self.manifest_path)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if step not in self.milestone_steps or step in self._records:
            return
        checkpoint_path = self.dirpath / f"stable-step-{step:09d}.ckpt"
        record = StableCheckpointRecord(
            step=step,
            path=str(checkpoint_path.resolve()),
            score=self._score(trainer),
        )
        # Update callback state before serialization so a resumed last.ckpt knows
        # that this milestone was already produced.
        self._records[step] = record
        try:
            trainer.save_checkpoint(checkpoint_path, weights_only=False)
        except Exception:
            self._records.pop(step, None)
            raise
        if trainer.is_global_zero:
            self._write_manifest()
