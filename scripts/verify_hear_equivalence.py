"""Compare optimized probe training against a Git revision with identical RNG draws."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.hear import probe  # noqa: E402
from src.hear.task_data import SplitArrays  # noqa: E402

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-ref", default="747d480bd1a63f2c0a148edf104a7610084f6f5c"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    source = subprocess.check_output(
        ["git", "show", f"{args.baseline_ref}:src/hear/probe.py"],
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    with tempfile.TemporaryDirectory(prefix="hear-equivalence-") as directory:
        module_path = Path(directory) / "baseline.py"
        module_path.write_text(source)
        spec = importlib.util.spec_from_file_location(
            "_hear_baseline_probe", module_path
        )
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        rng = np.random.default_rng(91)
        splits = []
        for name, count in (("train", 67), ("valid", 35)):
            values = rng.normal(size=(count, 16)).astype(np.float32)
            targets = np.eye(3, dtype=np.float32)[rng.integers(0, 3, count)]
            splits.append(
                SplitArrays(
                    values, targets, [f"{name}-{i}" for i in range(count)], None
                )
            )
        for prediction_type, primary in (
            ("multiclass", "top1_acc"),
            ("multilabel", "mAP"),
        ):
            metadata = dict(
                task_name="equivalence",
                embedding_type="scene",
                prediction_type=prediction_type,
                evaluation=[primary, "aucroc"],
            )
            results = []
            for implementation in (baseline, probe):
                torch.manual_seed(42)
                config = implementation.ProbeConfig(
                    2, 32, 0.1, 0.001, 4, 6, 1, 16, "xavier_uniform"
                )
                cached = []
                for split in splits:
                    embeddings, targets = (
                        torch.tensor(split.embeddings),
                        torch.tensor(split.targets),
                    )
                    if device.type == "cuda":
                        if implementation is probe:
                            embeddings, targets = (
                                embeddings.to(device),
                                targets.to(device),
                            )
                        else:
                            embeddings, targets = (
                                embeddings.pin_memory(),
                                targets.pin_memory(),
                            )
                    cached.append(implementation._RamSplit(embeddings, targets))
                results.append(
                    implementation._train_probe(
                        metadata=metadata,
                        label_to_idx={"a": 0, "b": 1, "c": 2},
                        train=splits[0],
                        valid=splits[1],
                        valid_target_events=None,
                        config=config,
                        device=device,
                        progress_name="equivalence",
                        progress_detail="",
                        train_ram=cached[0],
                        valid_ram=cached[1],
                    )
                )
            before, after = results
            if (
                before.epoch != after.epoch
                or before.validation_score != after.validation_score
            ):
                raise AssertionError(f"Selection differs for {prediction_type}")
            for name, expected in before.state_dict.items():
                torch.testing.assert_close(
                    after.state_dict[name],
                    expected,
                    rtol=0,
                    atol=0,
                    msg=f"{prediction_type}: {name}",
                )
            log.info(
                "PASS %s on %s: identical selected epoch, score and every state tensor",
                prediction_type,
                device,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
