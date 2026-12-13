"""Measure model FLOPs and parameter counts for the BEST-RQ-2.3 loop controls.

Uses the actual masked loss and backward, with compilation disabled so compiled
graphs cannot inflate dispatch-level FLOP counts. Budgets exclude the optimizer,
elementwise operations not counted by PyTorch, I/O, validation, and checkpoints.
"""

import argparse
import gc
import json
import logging
import math
import os
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import RankedLogger  # noqa: E402

log = RankedLogger(__name__, rank_zero_only=True)
EXPERIMENT_ROOT = "best_rq_2_3/candidates/loops"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("PROJECT_ROOT", str(ROOT))
    os.environ.setdefault("SLURM_CPUS_PER_TASK", "4")
    if not torch.cuda.is_available():
        raise RuntimeError("The BF16 loop-budget profile requires a CUDA GPU")
    torch.set_num_threads(4)
    rows = []
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        for name in (
            "baseline",
            "plain",
            "additive",
            "gated",
            "plain_depth_compute",
            "additive_depth_compute",
            "gated_depth_compute",
        ):
            cfg = compose(
                config_name="train",
                overrides=[
                    f"experiment={EXPERIMENT_ROOT}/{name}",
                    "model.compile=false",
                    "model.compile_loss=false",
                ],
            )
            torch.manual_seed(cfg.seed)
            np.random.seed(cfg.seed)
            model = instantiate(cfg.model).cuda().train()
            waveform = torch.randn(1, 160000, device="cuda") * 0.1
            encoder_inputs = {}

            def capture_encoder_inputs(module, inputs, kwargs):
                encoder_inputs["tokens"] = inputs[0].detach().requires_grad_(True)
                encoder_inputs["kwargs"] = kwargs

            handle = model.encoder.register_forward_pre_hook(
                capture_encoder_inputs, with_kwargs=True
            )
            with FlopCounterMode(display=False) as counter:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.profile_train_loss(waveform)
                loss.backward()
            handle.remove()
            train_flops = counter.get_total_flops()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {name}")
            model.zero_grad(set_to_none=True)
            # Count the encoder alone with input gradients, as in real training.
            with FlopCounterMode(display=False) as counter:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    encoded = model.encoder(
                        encoder_inputs["tokens"], **encoder_inputs["kwargs"]
                    )
                    encoder_loss = encoded.float().sum()
                encoder_loss.backward()
            encoder_flops = counter.get_total_flops()
            model.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    representations = model(waveform)
            row = {
                "experiment": f"{EXPERIMENT_ROOT}/{name}",
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "training_flops_per_sample": train_flops,
                "encoder_training_flops_per_sample": encoder_flops,
                "encoder_parameters": sum(
                    p.numel() for p in model.encoder.parameters()
                ),
                "encoder_depth": int(cfg.model.net.encoder.depth),
                "encoder_passes": int(cfg.model.net.encoder.num_passes),
                "inference_flops_per_sample": counter.get_total_flops(),
                "inference_shape": list(representations.shape),
                "matched_steps": (
                    int(cfg.loop_control.baseline_steps)
                    if name == "baseline" or name.endswith("_depth_compute")
                    else int(cfg.loop_control.compute_steps)
                ),
            }
            rows.append(row)
            log.info(f"{name}: {row}")
            encoder_inputs.clear()
            del (
                model,
                loss,
                representations,
                waveform,
                encoded,
                encoder_loss,
            )
            gc.collect()
            torch.cuda.empty_cache()
    baseline = rows[0]["training_flops_per_sample"]
    baseline_encoder = rows[0]["encoder_training_flops_per_sample"]
    for row in rows:
        ratio = row["training_flops_per_sample"] / baseline
        row["training_compute_ratio"] = ratio
        row["encoder_training_compute_ratio"] = (
            row["encoder_training_flops_per_sample"] / baseline_encoder
        )
        row["ideal_matched_steps"] = math.floor(200000 / ratio)
        row["matched_budget_ratio"] = row["matched_steps"] * ratio / 200000
    payload = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "precision": "bf16-mixed",
        "input_seconds": 10,
        "input_samples": 160000,
        "batch_size": 1,
        "baseline_steps": 200000,
        "global_batch_size": 256,
        "scope": "Eager model forward + backward FLOPs; optimizer and uncounted elementwise operations excluded",
        "experiments": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
