"""Benchmark BEST-RQ-2.2/2.3 training across environments and opt-in performance recipes."""

import argparse
import importlib.metadata
import inspect
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PROJECT_ROOT"] = str(ROOT)
os.environ.setdefault("SLURM_CPUS_PER_TASK", "4")

from src.utils import RankedLogger  # noqa: E402

logging.basicConfig(level=logging.INFO)
log = RankedLogger(__name__, rank_zero_only=True)

parser = argparse.ArgumentParser()
parser.add_argument("--performance", action="store_true")
parser.add_argument("--variant", choices=["b", "l", "h"], default="b")
# Any experiment config, e.g. best_rq_2_3/input/complex_mel_delta_delta2 (overrides
# --performance/--variant).
parser.add_argument("--experiment")
parser.add_argument("--width", type=int, default=512, help="Time frames; multiple of 4")
parser.add_argument("--batch", type=int, default=4)
# Microbatches per optimizer step; effective batch = batch * accumulate.
parser.add_argument("--accumulate", type=int, default=1)
parser.add_argument("--warmup", type=int, default=30)
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--config-only", action="store_true")
parser.add_argument("--override", action="append", default=[])
parser.add_argument("--profile", action="store_true")
parser.add_argument("--data-dir", type=Path)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--compile-loss", action="store_true")
parser.add_argument("--channels-last-stem", action="store_true")
parser.add_argument("--cudnn-benchmark", action="store_true")
# Experiment toggles: prefer memory-efficient SDPA; allow Inductor GEMM autotuning
# on GPUs below its 68-SM threshold (H100 already qualifies).
parser.add_argument("--no-flash-sdp", action="store_true")
parser.add_argument("--force-gemm-autotune", action="store_true")
args = parser.parse_args()
if args.width % 4:
    parser.error("--width must be a multiple of the 4-frame patch width")
with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
    cfg = compose(
        config_name="train.yaml",
        overrides=[
            "experiment="
            + (
                args.experiment
                or f"best_rq_2_2/{'performance' if args.performance else 'scaling'}/vit_{args.variant}"
            ),
            f"model.net.patch_embed.img_size=[128,{args.width}]",
            f"model.net.masking.input_size=[128,{args.width}]",
            f"model.net.encoder.num_patches={args.width // 4}",
            f"model.net.predictor.num_patches={args.width // 4}",
        ]
        + args.override,
    )
model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
if args.config_only:
    sys.stdout.write(json.dumps(model_cfg, indent=2) + "\n")
    sys.exit(0)

torch.set_num_threads(4)
if args.no_flash_sdp:
    torch.backends.cuda.enable_flash_sdp(False)
if args.force_gemm_autotune:
    import torch._inductor.utils as inductor_utils

    inductor_utils.is_big_gpu = lambda *_args, **_kwargs: True
torch.set_float32_matmul_precision("medium")
torch.manual_seed(1234)
np.random.seed(1234)
model = instantiate(cfg.model).cuda().train()
model.setup("fit")
if args.compile_loss:
    model._classification_loss = torch.compile(
        model._classification_loss, dynamic=False
    )
if args.channels_last_stem:
    model.patch_embed.to(memory_format=torch.channels_last)
    model.patch_embed.register_forward_pre_hook(
        lambda module, inputs: (
            inputs[0].contiguous(memory_format=torch.channels_last),
        )
    )
if args.cudnn_benchmark or cfg.trainer.get("benchmark", False):
    torch.backends.cudnn.benchmark = True

log.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
# As in configure_optimizers: Muon routes parameters by module.
if "module" in inspect.signature(model.optimizer_config).parameters:
    optimizer = model.optimizer_config(module=model)
else:
    optimizer = model.optimizer_config(params=model.parameters())
sr = int(cfg.model.net.spectrogram.sample_rate)
hop = int(sr * cfg.model.net.spectrogram.hop_length_ms / 1000)
# Centered STFT gives exactly width frames; both versions receive identical input.
wave = torch.randn(args.batch, (args.width - 1) * hop, device="cuda") * 0.1

loader = None
iterator = None
fetch_seconds = 0.0
if args.data_dir:
    if args.width != 512:
        raise ValueError(
            "The AudioSet loader produces the 10-second / 512-frame workload only"
        )
    torch.manual_seed(5678)
    dm = instantiate(
        cfg.data,
        data_dir=str(args.data_dir),
        batch_size=args.batch,
        num_workers=args.workers,
    )
    dm.setup("fit")
    loader = dm.train_dataloader()
    iterator = iter(loader)


def get_wave():
    global fetch_seconds
    if iterator is None:
        return wave
    start = time.perf_counter()
    batch = next(iterator)
    fetch_seconds += time.perf_counter() - start
    return batch["waveform"].to("cuda", non_blocking=True)


def step():
    optimizer.zero_grad(set_to_none=True)
    for _ in range(args.accumulate):
        inputs = get_wave()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.profile_train_loss(inputs)
        (loss / args.accumulate if args.accumulate > 1 else loss).backward()
    optimizer.step()
    return loss


start = time.perf_counter()
for i in range(args.warmup):
    loss = step()
    if i % 10 == 0:
        log.info(f"warmup {i}: loss={loss.item():.5f}")
torch.cuda.synchronize()
warmup_s = time.perf_counter() - start
torch.cuda.reset_peak_memory_stats()
times = []
losses = []
fetch_times = []
for repeat in range(args.repeats):
    fetch_before = fetch_seconds
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    value = loss.item()
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite training loss")
    times.append(elapsed / args.steps)
    fetch_times.append((fetch_seconds - fetch_before) / args.steps)
    losses.append(value)
    log.info(f"repeat {repeat}: {times[-1] * 1000:.2f} ms/step, loss={value:.5f}")
result = dict(
    experiment=args.experiment,
    variant=args.variant,
    width=args.width,
    batch=args.batch,
    accumulate=args.accumulate,
    effective_batch=args.batch * args.accumulate,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    performance_recipe=args.performance,
    compile_loss=args.compile_loss or bool(cfg.model.get("compile_loss", False)),
    channels_last_stem=args.channels_last_stem
    or bool(cfg.model.net.patch_embed.get("channels_last", False)),
    cudnn_benchmark=torch.backends.cudnn.benchmark,
    versions={
        p: importlib.metadata.version(p)
        for p in [
            "torchcodec",
            "torchaudio",
            "torchvision",
            "triton",
            "timm",
            "lightning",
        ]
    },
    gpu=torch.cuda.get_device_name(),
    warmup_steps=args.warmup,
    warmup_seconds=warmup_s,
    measured_steps_per_repeat=args.steps,
    step_seconds=times,
    median_step_seconds=statistics.median(times),
    samples_per_second=args.batch * args.accumulate / statistics.median(times),
    losses=losses,
    data_dir=str(args.data_dir) if args.data_dir else None,
    workers=args.workers,
    fetch_seconds_per_step=fetch_times,
    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    model_config=model_cfg,
    scope=(
        "Real AudioSet read-only DataLoader + H2D"
        if iterator is not None
        else "Synthetic GPU-resident waveform"
    )
    + "; actual profile_train_loss + backward + configured optimizer; no DDP, Lightning logging or checkpoints",
)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2))
if args.profile:
    # Instrument only the separate profiling pass; throughput timings above are uninstrumented.
    for name in [
        "_process_audio_with_spectrogram",
        "_make_targets_from_spec",
        "compute_encoder",
        "compute_predictor",
        "_classification_loss",
    ]:
        original = getattr(model, name)

        def wrapped(*a, _original=original, _name=name, **kw):
            with torch.profiler.record_function(_name):
                return _original(*a, **kw)

        setattr(model, name, wrapped)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
    ) as prof:
        for _ in range(5):
            inputs = get_wave()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.profile_train_loss(inputs)
            with torch.profiler.record_function("backward"):
                loss.backward()
            with torch.profiler.record_function("optimizer"):
                optimizer.step()
            prof.step()
        torch.cuda.synchronize()
    args.output.with_suffix(".profile.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    )
    entries = []
    for event in prof.key_averages():
        entries.append(
            dict(
                name=event.key,
                count=event.count,
                self_cpu_us=event.self_cpu_time_total,
                cpu_us=event.cpu_time_total,
                self_device_us=getattr(event, "self_device_time_total", 0),
                device_us=getattr(event, "device_time_total", 0),
            )
        )
    args.output.with_suffix(".profile.json").write_text(json.dumps(entries, indent=2))
    prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
