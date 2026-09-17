#!/usr/bin/env python3
"""Finalize or verify an expandable YT-Temporal-1B WebDataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.create_yt1b_webdataset import finalize_dataset_if_complete  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate every batch in the current dataset plan and regenerate "
            "shards.txt plus _SUCCESS.json when complete."
        )
    )
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    configuration_path = output_root / "dataset-config.json"
    if not configuration_path.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {configuration_path}"
        )
    configuration = json.loads(configuration_path.read_text())
    complete = finalize_dataset_if_complete(
        output_root,
        configuration_fingerprint=str(configuration["fingerprint"]),
    )
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
