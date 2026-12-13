"""Rebuild HEAR documentation tables from the pinned, offline source snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from decimal import ROUND_HALF_UP
from decimal import Decimal
from pathlib import Path
from statistics import fmean

import rootutils

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.hear.metrics import aggregate_primary_scores  # noqa: E402
from src.hear.metrics import normalize_metric  # noqa: E402
from src.hear.registry import TASKS  # noqa: E402

DATA = ROOT / "docs/data/hear"
TASK_COLUMNS = {
    "Beehive": "beehive_states",
    "Beijing Opera": "beijing_opera",
    "CREMA-D": "crema_d",
    "DCASE 2016": "dcase2016_task2",
    "ESC-50": "esc50",
    "FSD50K": "fsd50k",
    "GTZAN Genre": "gtzan_genre",
    "GTZAN Music/Speech": "gtzan_music_speech",
    "Gunshot": "gunshot_triangulation",
    "Libricount": "libricount",
    "Maestro 5h": "maestro_5h",
    "Mridangam Stroke": "mridangam_stroke",
    "Mridangam Tonic": "mridangam_tonic",
    "NSynth Pitch 50h": "nsynth_pitch_50h",
    "NSynth Pitch 5h": "nsynth_pitch_5h",
    "Speech commands 5h": "speech_commands_5h",
    "Speech commands full": "speech_commands_full",
    "Vocal Imitation": "vocal_imitation",
    "VoxLingua107 top 10": "vox_lingua_top10",
}
SCOPES = ("Speech", "Music", "Environment", "Global", "Mean of means")
BASELINES = ("wav2vec2", "CREPE", "OpenL3")
HEADER = "Model | Speech | Music | Environment | Global Mean | Mean of Means"


def percentage(value: float) -> str:
    scaled = Decimal(str(value)) * 100
    return str(scaled.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def aggregate_cells(row: dict[str, str]) -> list[str]:
    scores = {}
    for column, task_id in TASK_COLUMNS.items():
        if row[column] == "":
            continue
        raw = float(row[column])
        if not 0 <= raw <= 1:
            raise ValueError(
                f"Unexpected primary score: {row['Model']}/{column}: {raw}"
            )
        normalized = normalize_metric(TASKS[task_id].primary_metric, raw)
        if normalized is None:
            raise ValueError(f"Missing normalized score: {row['Model']}/{column}")
        scores[task_id] = (raw, normalized)
    observed = aggregate_primary_scores(scores)
    zero_filled = aggregate_primary_scores(
        {task_id: scores.get(task_id, (0.0, 0.0)) for task_id in TASKS}
    )
    incomplete = len(scores) != len(TASKS)
    cells = []
    for scope in SCOPES:
        value = observed.get(scope)
        cell = "—" if value is None else percentage(value.normalized)
        if incomplete:
            cell += f" ({percentage(zero_filled[scope].normalized)})"
        cells.append(cell)
    return [*cells, f"{len(scores)}/{len(TASKS)}"]


def replace_table(path: Path, name: str, table: str, *, check: bool) -> None:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    text = path.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected exactly one {name} table in {path}")
    before, rest = text.split(start)
    _, after = rest.split(end)
    updated = f"{before}{start}\n\n{table}\n\n{end}{after}"
    if check and updated != text:
        raise SystemExit(f"Stale HEAR table: {path}; run scripts/build_hear_tables.py")
    if not check:
        path.write_text(updated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    provenance = json.loads((DATA / "provenance.json").read_text())
    csv_path = DATA / "leaderboard.csv"
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != provenance["sha256"]:
        raise ValueError("Leaderboard snapshot hash differs from provenance")
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or []) != {
            *TASK_COLUMNS,
            "Model",
            "URL",
            "Submission Date",
        }:
            raise ValueError("Unexpected leaderboard columns")
        rows = list(reader)
    by_name = {row["Model"]: row for row in rows}
    if len(by_name) != len(rows) or set(by_name) != set(provenance["models"]):
        raise ValueError("Model identities differ from parameter provenance")
    if set(TASK_COLUMNS.values()) != set(TASKS):
        raise ValueError("Task registry differs from the leaderboard mapping")

    compact = [
        f"| {HEADER} | Coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in BASELINES:
        compact.append(
            "| " + " | ".join([name, *aggregate_cells(by_name[name])]) + " |"
        )
    projects = json.loads((DATA / "project_results.json").read_text())
    for row in projects["models"]:
        if row["completed_tasks"] != len(TASKS) or row["total_tasks"] != len(TASKS):
            raise ValueError("Partial project runs require task-level scores")
        values = [
            row[key]
            for key in ("speech", "music", "environment", "global", "mean_of_means")
        ]
        if not all(0 <= value <= 1 for value in values):
            raise ValueError(f"Invalid project scores: {row['model']}")
        if abs(fmean(values[:3]) - values[-1]) > 1e-5:
            raise ValueError(f"Inconsistent project domain means: {row['model']}")
        domain_sizes = [
            sum(task.domain == domain for task in TASKS.values())
            for domain in SCOPES[:3]
        ]
        weighted = sum(
            value * size for value, size in zip(values[:3], domain_sizes, strict=True)
        ) / len(TASKS)
        if abs(weighted - row["global"]) > 1e-5:
            raise ValueError(f"Inconsistent project global mean: {row['model']}")
        compact.append(
            "| "
            + " | ".join(
                [
                    row["model"],
                    *[percentage(v) for v in values],
                    f"{row['completed_tasks']}/{row['total_tasks']}",
                ]
            )
            + " |"
        )
    replace_table(
        ROOT / "README.md", "hear-summary", "\n".join(compact), check=args.check
    )
    replace_table(
        ROOT / "docs/hear_results.md",
        "hear-summary",
        "\n".join(compact),
        check=args.check,
    )

    full = [
        "| Model | Embedding params (M) | Speech | Music | Environment | Global Mean | Mean of Means | Coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        name = row["Model"]
        metadata = provenance["models"][name]
        source = metadata["parameter_source"]
        marker = (
            "P" if "arxiv.org" in source else "A" if "RicherMans/CED" in source else "C"
        )
        precision = 2 if marker == "C" else 1
        params = f"[{metadata['parameters_m']:.{precision}f} {marker}]({source})"
        full.append("| " + " | ".join([name, params, *aggregate_cells(row)]) + " |")
    replace_table(
        ROOT / "docs/hear_results.md",
        "hear-all-models",
        "\n".join(full),
        check=args.check,
    )


if __name__ == "__main__":
    main()
