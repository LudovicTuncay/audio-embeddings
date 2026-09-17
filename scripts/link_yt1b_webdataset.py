#!/usr/bin/env python3
"""Link the finalized YT1B WebDataset into the repository data directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import rootutils


ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
DEFAULT_RELATIVE_LINK = Path("data/YT-Temporal-1B")


def default_dataset_root() -> Path:
    configured = os.environ.get("YT1B_OUTPUT")
    if configured:
        return Path(configured)
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "YT-Temporal-1B-webdataset" / "production-16k-pcm-v2"
    raise RuntimeError(
        "--dataset-root is required when YT1B_OUTPUT and SCRATCH are unset"
    )


def create_dataset_link(dataset_root: Path, link_path: Path) -> None:
    dataset_root = dataset_root.expanduser().resolve()
    link_path = link_path.expanduser().absolute()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"YT1B dataset directory not found: {dataset_root}")
    if not (dataset_root / "_SUCCESS.json").is_file():
        raise RuntimeError(
            f"YT1B dataset is not finalized: {dataset_root / '_SUCCESS.json'}"
        )

    if link_path.is_symlink():
        if link_path.resolve() == dataset_root:
            print(f"YT1B data link already points to {dataset_root}: {link_path}")
            return
        raise FileExistsError(
            f"Refusing to replace existing symlink {link_path} -> "
            f"{link_path.readlink()}"
        )
    if link_path.exists():
        raise FileExistsError(f"Refusing to replace existing path: {link_path}")

    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(dataset_root, target_is_directory=True)
    print(f"Created {link_path} -> {dataset_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument(
        "--link-path",
        type=Path,
        default=ROOT / DEFAULT_RELATIVE_LINK,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_dataset_link(
        dataset_root=args.dataset_root or default_dataset_root(),
        link_path=args.link_path,
    )


if __name__ == "__main__":
    main()
