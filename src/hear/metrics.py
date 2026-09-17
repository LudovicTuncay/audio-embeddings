from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from statistics import fmean
from typing import Mapping

from src.hear.registry import TASKS

_BOUNDED_METRICS = {
    "accuracy",
    "top1_accuracy",
    "top1_acc",
    "pitch_accuracy",
    "pitch_acc",
    "chroma_acc",
    "mAP",
    "AUROC",
    "aucroc",
    "f_measure",
    "precision",
    "recall",
}
_EVENT_METRIC_PREFIXES = (
    "event_onset_200ms_fms",
    "event_onset_50ms_fms",
    "event_onset_offset_50ms_20perc_fms",
)
_EVENT_SUBSCORES = ("f_measure", "precision", "recall")


def _bounded(value: float, metric_name: str) -> float:
    if value < -1e-6 or value > 1.0 + 1e-6:
        warnings.warn(
            f"HEAR metric {metric_name} was expected in [0, 1], got {value}",
            stacklevel=2,
        )
    return min(1.0, max(0.0, value))


def normalize_metric(metric_name: str, raw_value: float) -> float | None:
    """Convert a HEAR metric to a comparable higher-is-better [0, 1] score."""

    value = float(raw_value)
    if math.isnan(value):
        return None
    if metric_name in _BOUNDED_METRICS:
        return _bounded(value, metric_name)
    if any(
        metric_name == prefix or metric_name == f"{prefix}_{subscore}"
        for prefix in _EVENT_METRIC_PREFIXES
        for subscore in ("", *_EVENT_SUBSCORES)
    ):
        return _bounded(value, metric_name)
    if metric_name in {"segment_1s_er", "segment_1s_er_error_rate"}:
        return min(1.0, max(0.0, 1.0 - value))
    if metric_name == "d_prime":
        if value == math.inf:
            return 1.0
        if value == -math.inf:
            return 0.0
        # Phi(d' / sqrt(2)) = 0.5 * (1 + erf(d' / 2)).
        return _bounded(0.5 * (1.0 + math.erf(value / 2.0)), metric_name)
    if metric_name in {"epoch", "time_in_min", "validation_score"}:
        return None
    raise ValueError(f"Unknown HEAR metric {metric_name!r}")


@dataclass(frozen=True)
class AggregateScore:
    raw: float
    normalized: float
    completed: int
    total: int

    @property
    def coverage(self) -> str:
        return f"{self.completed}/{self.total}"


_DOMAIN_TOTALS = {
    domain: sum(task.domain == domain for task in TASKS.values())
    for domain in ("Speech", "Environment", "Music")
}


def aggregate_primary_scores(
    task_scores: Mapping[str, tuple[float, float]],
) -> dict[str, AggregateScore]:
    unknown = set(task_scores).difference(TASKS)
    if unknown:
        raise ValueError(f"Unknown HEAR task ids in aggregation: {sorted(unknown)}")
    if not task_scores:
        return {}

    aggregates: dict[str, AggregateScore] = {}
    for domain, total in _DOMAIN_TOTALS.items():
        values = [
            scores
            for task_id, scores in task_scores.items()
            if TASKS[task_id].domain == domain
        ]
        if values:
            aggregates[domain] = AggregateScore(
                raw=fmean(value[0] for value in values),
                normalized=fmean(value[1] for value in values),
                completed=len(values),
                total=total,
            )

    all_values = list(task_scores.values())
    aggregates["Global"] = AggregateScore(
        raw=fmean(value[0] for value in all_values),
        normalized=fmean(value[1] for value in all_values),
        completed=len(all_values),
        total=len(TASKS),
    )
    domain_values = [
        aggregates[domain]
        for domain in ("Speech", "Environment", "Music")
        if domain in aggregates
    ]
    aggregates["Mean of means"] = AggregateScore(
        raw=fmean(value.raw for value in domain_values),
        normalized=fmean(value.normalized for value in domain_values),
        completed=len(domain_values),
        total=3,
    )
    return aggregates
