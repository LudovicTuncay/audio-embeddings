from __future__ import annotations

import math
from collections import ChainMap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from scipy.ndimage import median_filter
from sklearn.metrics import average_precision_score, roc_auc_score

EVENT_METRICS = {
    "event_onset_200ms_fms": {
        "kind": "event",
        "scores": ("f_measure", "precision", "recall"),
        "params": {"evaluate_onset": True, "evaluate_offset": False, "t_collar": 0.2},
    },
    "event_onset_50ms_fms": {
        "kind": "event",
        "scores": ("f_measure", "precision", "recall"),
        "params": {"evaluate_onset": True, "evaluate_offset": False, "t_collar": 0.05},
    },
    "event_onset_offset_50ms_20perc_fms": {
        "kind": "event",
        "scores": ("f_measure", "precision", "recall"),
        "params": {
            "evaluate_onset": True,
            "evaluate_offset": True,
            "t_collar": 0.05,
            "percentage_of_length": 0.2,
        },
    },
    "segment_1s_er": {
        "kind": "segment",
        "scores": ("error_rate",),
        "params": {"time_resolution": 1.0},
    },
}


def score_mode(metric_name: str) -> str:
    return "min" if metric_name == "segment_1s_er" else "max"


def compute_scene_scores(
    metric_names: Sequence[str],
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    if predictions.ndim != 2 or targets.shape != predictions.shape:
        raise ValueError(
            "Scene predictions and one-hot targets must have equal 2-D shapes"
        )
    result: dict[str, float] = {}
    for metric_name in metric_names:
        if metric_name in {"top1_acc", "pitch_acc"}:
            result[metric_name] = float(
                np.mean(np.argmax(predictions, axis=1) == np.argmax(targets, axis=1))
            )
        elif metric_name == "chroma_acc":
            result[metric_name] = float(
                np.mean(
                    np.argmax(predictions, axis=1) % 12
                    == np.argmax(targets, axis=1) % 12
                )
            )
        elif metric_name == "mAP":
            result[metric_name] = float(
                average_precision_score(targets, predictions, average="macro")
            )
        elif metric_name in {"aucroc", "d_prime"}:
            try:
                if metric_name == "aucroc":
                    value = roc_auc_score(targets, predictions, average="macro")
                else:
                    auc = roc_auc_score(targets, predictions, average=None)
                    value = np.mean(stats.norm().ppf(auc) * math.sqrt(2.0))
                result[metric_name] = float(value)
            except ValueError:
                result[metric_name] = float("nan")
        else:
            raise ValueError(f"Unknown HEAR scene metric {metric_name!r}")
    return result


@dataclass(frozen=True)
class EventLayout:
    """Stable per-file ordering, built once for an evaluation split."""

    files: tuple[tuple[str, np.ndarray, np.ndarray], ...]
    count: int

    @classmethod
    def build(cls, filenames: Sequence[str], timestamps_ms: Any) -> EventLayout:
        if len(filenames) != len(timestamps_ms):
            raise ValueError(
                "Event predictions require aligned filename/timestamp metadata"
            )
        grouped: dict[str, list[int]] = {}
        for index, filename in enumerate(filenames):
            grouped.setdefault(str(filename).split("/")[-1], []).append(index)
        timestamps = np.asarray(timestamps_ms, dtype=np.float64)
        files = []
        for filename, indices in grouped.items():
            rows = np.asarray(indices)
            rows = rows[np.argsort(timestamps[rows], kind="stable")]
            files.append((filename, rows, timestamps[rows]))
        return cls(tuple(files), len(filenames))


class EventPostprocessor:
    """Reuse filtering and detected segments across one prediction grid."""

    def __init__(
        self,
        predictions: np.ndarray,
        layout: EventLayout,
        idx_to_label: Mapping[int, str],
    ) -> None:
        if len(predictions) != layout.count:
            raise ValueError(
                "Event predictions require aligned filename/timestamp metadata"
            )
        self.predictions = predictions
        self.layout = layout
        self.idx_to_label = idx_to_label
        self.filtered: dict[float, list[np.ndarray]] = {}
        self.segments: dict[tuple[float, float], dict[str, list[dict[str, Any]]]] = {}

    def events(
        self,
        *,
        threshold: float = 0.5,
        median_filter_ms: float = 250.0,
        min_duration: float = 125.0,
    ) -> dict[str, list[dict[str, Any]]]:
        key = (median_filter_ms, threshold)
        if median_filter_ms not in self.filtered:
            filtered = []
            for _, rows, timestamps in self.layout.files:
                values = self.predictions[rows]
                if median_filter_ms and len(timestamps) > 1:
                    delta = float(np.mean(np.diff(timestamps)))
                    width = round(median_filter_ms / delta) if delta > 0 else 0
                    if width:
                        values = median_filter(values, size=(width, 1))
                filtered.append(values)
            self.filtered[median_filter_ms] = filtered
        if key not in self.segments:
            result = {}
            for (filename, _, timestamps), values in zip(
                self.layout.files, self.filtered[median_filter_ms], strict=True
            ):
                active = values > threshold
                events = []
                for label_index in range(active.shape[1]):
                    indices = np.flatnonzero(active[:, label_index])
                    if indices.size == 0:
                        continue
                    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
                    for group in np.split(indices, boundaries):
                        events.append(
                            {
                                "label": self.idx_to_label[label_index],
                                "start": float(timestamps[group[0]]),
                                "end": float(timestamps[group[-1]]),
                            }
                        )
                events.sort(key=lambda event: float(event["start"]))
                result[filename] = events
            self.segments[key] = result
        return {
            filename: [
                event
                for event in events
                if event["end"] - event["start"] >= min_duration
            ]
            for filename, events in self.segments[key].items()
        }


def predictions_to_events(
    predictions: np.ndarray,
    filenames: Sequence[str],
    timestamps_ms: np.ndarray,
    idx_to_label: Mapping[int, str],
    *,
    threshold: float = 0.5,
    median_filter_ms: float = 250.0,
    min_duration: float = 125.0,
) -> dict[str, list[dict[str, Any]]]:
    return EventPostprocessor(
        predictions, EventLayout.build(filenames, timestamps_ms), idx_to_label
    ).events(
        threshold=threshold,
        median_filter_ms=median_filter_ms,
        min_duration=min_duration,
    )


def prepare_event_references(
    targets: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    return {
        filename: _event_container({filename: events})
        for filename, events in targets.items()
    }


def _event_container(
    events_by_file: Mapping[str, Sequence[Mapping[str, Any]]],
):
    from dcase_util.containers import MetaDataContainer

    return MetaDataContainer(
        [
            {
                "event_label": str(event["label"]),
                "event_onset": float(event["start"]) / 1000.0,
                "event_offset": float(event["end"]) / 1000.0,
                "file": filename,
            }
            for filename, events in events_by_file.items()
            for event in events
        ]
    )


def compute_event_scores(
    metric_names: Sequence[str],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    targets: Mapping[str, Sequence[Mapping[str, Any]]],
    label_to_idx: Mapping[str, int],
    *,
    references: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    import sed_eval

    references = prepare_event_references(targets) if references is None else references
    estimated = {
        filename: _event_container({filename: predictions.get(filename, [])})
        for filename in targets
    }
    result: dict[str, float] = {}
    for metric_name in metric_names:
        if metric_name not in EVENT_METRICS:
            raise ValueError(f"Unknown HEAR event metric {metric_name!r}")
        definition = EVENT_METRICS[metric_name]
        score_class = (
            sed_eval.sound_event.EventBasedMetrics
            if definition["kind"] == "event"
            else sed_eval.sound_event.SegmentBasedMetrics
        )
        scorer = score_class(
            event_label_list=list(label_to_idx),
            **definition["params"],
        )
        for filename in targets:
            scorer.evaluate(
                reference_event_list=references[filename],
                estimated_event_list=estimated[filename],
            )
        nested = scorer.results_overall_metrics()
        flattened = dict(ChainMap(*nested.values()))
        subscores = definition["scores"]
        result[metric_name] = float(flattened[subscores[0]])
        for subscore in subscores:
            result[f"{metric_name}_{subscore}"] = float(flattened[subscore])
    return result
