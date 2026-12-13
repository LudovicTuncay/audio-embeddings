"""Convert AudioSet HDF5 to verified 16 kHz scaled int16, optionally replacing originals."""

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audioset_conversion import convert_audioset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Separate output for a single source"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Atomically replace each original only after verification",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument("--target-rate", type=int, default=16000)
    parser.add_argument(
        "--limit-rows",
        type=int,
        help="Create a small validation sample; forbidden with --replace",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output is not None and len(args.sources) != 1:
        parser.error("--output requires exactly one source")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    for source in args.sources:
        convert_audioset(
            source,
            args.output,
            target_rate=args.target_rate,
            workers=args.workers,
            batch_rows=args.batch_rows,
            replace=args.replace,
            limit_rows=args.limit_rows,
            device=args.device,
        )


if __name__ == "__main__":
    main()
