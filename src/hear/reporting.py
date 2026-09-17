from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from rich.console import Console
from rich.table import Table

from src.hear.metrics import AggregateScore
from src.hear.metrics import aggregate_primary_scores
from src.hear.metrics import normalize_metric
from src.hear.registry import TASKS


@dataclass(frozen=True)
class MetricRow:
    task_id: str
    dataset: str
    domain: str
    metric: str
    primary: bool
    raw: float
    normalized: float | None


def _test_metric_values(task_result: Mapping[str, Any]) -> dict[str, float]:
    aggregated = task_result.get("aggregated_scores")
    if isinstance(aggregated, Mapping):
        return {
            key.removeprefix("test_").removesuffix("_mean"): float(value)
            for key, value in aggregated.items()
            if str(key).startswith("test_")
            and str(key).endswith("_mean")
            and str(key) not in {"test_loss_mean", "test_score_mean"}
        }
    test = task_result.get("test")
    if not isinstance(test, Mapping):
        fold_values = [
            value
            for key, value in task_result.items()
            if isinstance(value, Mapping) and key not in {"hparams", "postprocessing"}
        ]
        if len(fold_values) != 1:
            raise ValueError("Could not identify HEAR test metrics")
        test = fold_values[0]
    return {
        key.removeprefix("test_"): float(value)
        for key, value in test.items()
        if str(key).startswith("test_") and str(key) not in {"test_loss", "test_score"}
    }


def build_metric_rows(
    task_results: Mapping[str, Mapping[str, Any]],
) -> list[MetricRow]:
    rows: list[MetricRow] = []
    for task_id, task_result in task_results.items():
        task = TASKS[task_id]
        for metric, raw in _test_metric_values(task_result).items():
            rows.append(
                MetricRow(
                    task_id=task_id,
                    dataset=task.display_name,
                    domain=task.domain,
                    metric=metric,
                    primary=metric == task.primary_metric,
                    raw=raw,
                    normalized=normalize_metric(metric, raw),
                )
            )
    return rows


def primary_aggregates(rows: list[MetricRow]) -> dict[str, AggregateScore]:
    primary: dict[str, tuple[float, float]] = {}
    for row in rows:
        if row.primary and row.normalized is not None:
            primary[row.task_id] = (row.raw, row.normalized)
    return aggregate_primary_scores(primary)


def write_score_table(path: Path, rows: list[MetricRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(asdict(rows[0]))
            if rows
            else [
                "task_id",
                "dataset",
                "domain",
                "metric",
                "primary",
                "raw",
                "normalized",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_header(
    console: Console,
    *,
    experiment: str,
    checkpoint: str,
    adapter: str,
    model_target: str,
    extraction: str,
    dataset_root: Path,
    model_sample_rate: int,
    compute_device: str,
    completed: int,
) -> None:
    status = "COMPLETE" if completed == len(TASKS) else "PARTIAL"
    console.print("[bold]HEAR evaluation[/bold]")
    for label, value in (
        ("Experiment", experiment),
        ("Checkpoint", checkpoint),
        ("Adapter", f"{adapter} / {model_target.split('.')[-1]}"),
        ("Extraction", extraction),
        ("Dataset root", dataset_root),
        ("Dataset source", "Zenodo 6332517 / version 2021.3"),
        ("Audio", f"48000 Hz -> {model_sample_rate} Hz, mono"),
        ("Compute device", f"{compute_device} (encoder + probe)"),
        ("Coverage", f"{status} {completed}/{len(TASKS)}"),
    ):
        console.print(f"[bold]{label:<15}[/bold]: {value}")


def print_score_tables(
    console: Console,
    rows: list[MetricRow],
    aggregates: Mapping[str, AggregateScore],
) -> None:
    task_table = Table(title="HEAR task scores")
    task_table.add_column("Dataset")
    task_table.add_column("Domain")
    task_table.add_column("Embed type")
    task_table.add_column("Metric")
    task_table.add_column("Raw", justify="right")
    task_table.add_column("Normalized ↑", justify="right")
    for row in rows:
        if not row.primary:
            continue
        task_table.add_row(
            row.dataset,
            row.domain,
            TASKS[row.task_id].embedding_type,
            row.metric,
            f"{row.raw:.4f}",
            "—" if row.normalized is None else f"{row.normalized:.4f}",
        )
    console.print(task_table)

    aggregate_table = Table(title="HEAR aggregate scores")
    aggregate_table.add_column("Scope")
    aggregate_table.add_column("Raw mean*", justify="right")
    aggregate_table.add_column("Normalized ↑", justify="right")
    aggregate_table.add_column("Coverage", justify="right")
    for scope in ("Speech", "Environment", "Music", "Global", "Mean of means"):
        if scope not in aggregates:
            continue
        value = aggregates[scope]
        coverage = (
            f"{value.coverage} domains" if scope == "Mean of means" else value.coverage
        )
        aggregate_table.add_row(
            scope,
            f"{value.raw:.4f}",
            f"{value.normalized:.4f}",
            coverage,
        )
    console.print(aggregate_table)
    console.print(
        "[dim]* Raw aggregate is diagnostic; normalized aggregate is the comparable score.[/dim]"
    )


def report_payload(
    rows: list[MetricRow],
    aggregates: Mapping[str, AggregateScore],
) -> dict[str, Any]:
    return {
        "metrics": [asdict(row) for row in rows],
        "aggregates": {scope: asdict(value) for scope, value in aggregates.items()},
    }
