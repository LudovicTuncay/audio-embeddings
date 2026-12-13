"""Estimate what FP8 GEMMs would save per training step, without training in FP8.

Records every matmul (forward and backward) of one BF16 BEST-RQ-2.2 training step,
then times each distinct shape on the current GPU in BF16 and as rowwise-scaled
FP8 (e4m3) `torch._scaled_mm`, with and without the dynamic quantization of both
operands. The step itself is never run in FP8.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PROJECT_ROOT"] = str(ROOT)
os.environ.setdefault("SLURM_CPUS_PER_TASK", "4")

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

aten = torch.ops.aten
FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
FP8_KEYS = (
    "fp8_gemm_ms",
    "fp8_with_quant_ms",
    "fp8_tensorwise_gemm_ms",
    "fp8_tensorwise_with_quant_ms",
)


class MatmulCensus(TorchDispatchMode):
    """Count (M, K, N, module-group) for every 2D/3D matmul dispatched."""

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[tuple[int, int, int]] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (aten.mm.default, aten.addmm.default):
            a, b = (args[0], args[1]) if func is aten.mm.default else (args[1], args[2])
            if a.dtype == torch.bfloat16:
                self.counts[(a.shape[0], a.shape[1], b.shape[1])] += 1
        elif func is aten.bmm.default and args[0].dtype == torch.bfloat16:
            a, b = args[0], args[1]
            batch = a.shape[0]
            self.counts[(batch * a.shape[1], a.shape[2], b.shape[2])] += 1
        return func(*args, **kwargs)


def time_cuda(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def quantize_rowwise(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax(dim=dim, keepdim=True).float().clamp_min(1e-12)
    scale = FP8_MAX / amax
    return (x.float() * scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale.reciprocal()


def bench_bf16(m: int, k: int, n: int, iters: int) -> float:
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    return time_cuda(lambda: a @ b, iters)


def bench_shape(m: int, k: int, n: int, iters: int) -> dict[str, float]:
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bt = b.t()
    bf16_ms = time_cuda(lambda: a @ bt, iters)
    a8, sa = quantize_rowwise(a, 1)
    b8, sb = quantize_rowwise(b, 1)

    def fp8_mm():
        return torch._scaled_mm(
            a8, b8.t(), scale_a=sa, scale_b=sb.t(), out_dtype=torch.bfloat16
        )

    def fp8_with_quant():
        qa, qsa = quantize_rowwise(a, 1)
        qb, qsb = quantize_rowwise(b, 1)
        return torch._scaled_mm(
            qa, qb.t(), scale_a=qsa, scale_b=qsb.t(), out_dtype=torch.bfloat16
        )

    one = torch.ones((), device="cuda")

    def fp8_tensorwise_mm():
        return torch._scaled_mm(
            a8, b8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16
        )

    def fp8_tensorwise_with_quant():
        qa, qsa = quantize_rowwise(a.reshape(1, -1), 1)
        qb, qsb = quantize_rowwise(b.reshape(1, -1), 1)
        return torch._scaled_mm(
            qa.reshape(m, k),
            qb.reshape(n, k).t(),
            scale_a=qsa.reshape(()),
            scale_b=qsb.reshape(()),
            out_dtype=torch.bfloat16,
        )

    fp8_ms = time_cuda(fp8_mm, iters)
    fp8_tensorwise_ms = time_cuda(fp8_tensorwise_mm, iters)
    compiled_quant = torch.compile(fp8_with_quant, dynamic=False)
    fp8_quant_ms = time_cuda(compiled_quant, iters)
    fp8_tensorwise_quant_ms = time_cuda(
        torch.compile(fp8_tensorwise_with_quant, dynamic=False), iters
    )
    return {
        "fp8_tensorwise_with_quant_ms": fp8_tensorwise_quant_ms,
        "bf16_ms": bf16_ms,
        "fp8_gemm_ms": fp8_ms,
        "fp8_tensorwise_gemm_ms": fp8_tensorwise_ms,
        "fp8_with_quant_ms": fp8_quant_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["b", "l", "h"], default="b")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--step-ms", type=float, help="Measured BF16 step time to compare against"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                f"experiment=best_rq_2_2/performance/vit_{args.variant}",
                f"model.net.patch_embed.img_size=[128,{args.width}]",
                f"model.net.masking.input_size=[128,{args.width}]",
                f"model.net.encoder.num_patches={args.width // 4}",
                f"model.net.predictor.num_patches={args.width // 4}",
                "model.compile=false",
                "model.compile_loss=false",
            ]
            + args.override,
        )
    torch.manual_seed(0)
    model = instantiate(cfg.model).cuda().train()
    model.setup("fit")
    sr = int(cfg.model.net.spectrogram.sample_rate)
    hop = int(sr * cfg.model.net.spectrogram.hop_length_ms / 1000)
    wave = torch.randn(args.batch, (args.width - 1) * hop, device="cuda") * 0.1

    census = MatmulCensus()
    with census, torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model.profile_train_loss(wave)
    with census:
        loss.backward()

    rows = []
    totals = Counter()
    for (m, k, n), count in sorted(
        census.counts.items(), key=lambda x: -x[0][0] * x[0][1] * x[0][2] * x[1]
    ):
        # FP8 recipes convert transformer linears; tiny dims (16-dim codebook) stay BF16.
        eligible = min(m, k, n) >= 256 and not (k % 16 or n % 16)
        timing = {"bf16_ms": bench_bf16(m, k, n, args.iters)}
        if eligible:
            timing = bench_shape(m, k, n, args.iters)
        for key in FP8_KEYS:
            totals[key] += timing.get(key, timing["bf16_ms"]) * count
        totals["bf16_ms"] += timing["bf16_ms"] * count
        rows.append(
            {
                "m": m,
                "k": k,
                "n": n,
                "count": count,
                "fp8_eligible": eligible,
                "gflop": 2 * m * k * n * count / 1e9,
                **timing,
            }
        )
        print(json.dumps(rows[-1]), flush=True)

    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "variant": args.variant,
        "width": args.width,
        "batch": args.batch,
        "overrides": args.override,
        "note": "Isolated per-shape timings; sums ignore overlap and epilogue fusion.",
        "gemm_ms_per_step": dict(totals),
        "step_ms": args.step_ms,
        "shapes": rows,
    }
    if args.step_ms:
        for key in FP8_KEYS:
            saved = totals["bf16_ms"] - totals[key]
            report[f"estimated_step_ms_{key}"] = args.step_ms - saved
            report[f"estimated_speedup_{key}"] = args.step_ms / (args.step_ms - saved)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "shapes"}, indent=2))


if __name__ == "__main__":
    main()
