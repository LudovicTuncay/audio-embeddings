# HEAR performance and GPU verification

Branch: `optim/hear`. Baseline: `747d480bd1a63f2c0a148edf104a7610084f6f5c`.

These changes preserve the encoder's clip/window batch sizes, FP32 arithmetic,
Adam implementation, probe batch boundaries, losses, extraction preset, grid,
validation schedule, and final metric definitions. Random draws may differ
between the old DataLoader fallback and the new batch iterator, between parallel
probe schedules, and when resuming completed configurations. The cache does not
normalize, quantize, or cast embeddings to reduced precision.

Compilation, mixed precision, TF32 enablement, fused Adam, and larger encoder
batches are intentionally excluded: their changes are not limited to RNG draws.
Existing external precision/backend settings still apply; use the same settings
for baseline and optimized runs.

## Implemented paths

- Validation calculates only the primary metric. Accuracy retains the original
  softmax/sigmoid before argmax, including tie behavior, and transfers an integer
  count. Loss-based selection does not construct or download predictions. Final
  testing still computes all original metrics.
- Selection, subsequent folds, and final testing use bounded fold-local caches.
  CUDA caches are shared by concurrent configurations. The GPU budget reserves
  the estimated concurrent probe workspace and configured free-memory headroom.
  Oversized folds use pinned RAM, then vectorized memory-map batch reads. Caches
  are released between folds rather than duplicating all fold combinations.
- RAM training batches use reusable pinned staging slots and a separate CUDA
  copy stream with events. GPU-resident batches use the same CPU-generated
  permutation and GPU indexing. Batch sizes and the incomplete final batch stay
  unchanged.
- CPU audio workers and their resamplers persist across splits/components/tasks.
  The queue is refilled before yielding a prepared clip. Input transfers prefetch
  one clip ahead. Output transfers and file writes use a single ordered writer,
  with at most two pending output jobs. Original filenames, timestamps, and label
  alignment are preserved. Worker count and prefetch depth remain configurable.
- Event validation caches stable file/timestamp ordering and reference event
  containers per probe. Filtering and threshold segments are reused within each
  post-processing grid; minimum-duration variants do not repeat filtering.
  Scorers receive per-file containers without repeatedly filtering a global list.
- Progress rendering is throttled. Probe training shows configuration and epoch
  bars, without the lower-level batch/validation bar. Preparation and testing
  activity remain visible. The CLI limits PyTorch and BLAS CPU thread pools.
- Small encoders can remain on CUDA when configured workspace fits. This avoids
  repeated CPU/GPU transfers without changing inference. Probe data budgets use
  actual remaining free VRAM with the resident encoder present.
- Optional embedding retention avoids extraction when rerunning probes. Atomic
  completed-probe checkpoints resume selection configurations and later folds.
  They include embedding provenance, metadata, labels, train/valid filenames,
  complete probe configuration, and PyTorch version in their identity. An
  interrupted individual probe restarts; mid-epoch RNG/optimizer state is not
  checkpointed. Final testing is rerun if the entire task result was not saved.

## Configuration

`configs/hear_4070.yaml` is a starting point, not a measured optimum:

```bash
uv sync --group hear --group dev
uv run --group hear src/evaluate_hear.py --config-name hear_4070 \
  artifact=/path/to/portable-artifact 'tasks=[beijing_opera]'
```

The standard `hear.yaml` also enables the equivalent fast paths. New controls:

| Setting | Default | Meaning |
| --- | --- | --- |
| `cpu_threads` | `1` | Parent PyTorch and BLAS threads |
| `probe.gpu_cache` | `true` | Cache the current fold on CUDA when it fits |
| `probe.max_gpu_cache_gb` | `0` | Auto GPU budget, or an explicit GiB ceiling |
| `probe.resume` | `true` | Reuse completed configuration/fold checkpoints |
| `extraction.async_write` | `true` | Prefetch input transfers and overlap output copies/writes |
| `extraction.retain_embeddings` | `false` | Keep completed generated embeddings |
| `extraction.keep_encoder_on_device` | `true` | Retain the encoder if probe workspace fits |
| `progress_interval_seconds` | `0.2` | Minimum interval for repeated progress updates |

The 4070 preset targets a 64 GB host with six audio workers, up to four concurrent
probes, a 40 GiB fold-cache ceiling, and 2 GiB GPU headroom. The RAM ceiling is not
a limit on total process memory. GPU caching still uses its automatic free-memory
budget; extra RAM only helps folds that exceeded the previous cache budget.
Compare `probe.max_parallel=2`, `4`, and `8` on the same tasks before choosing the
fastest setting. Low VRAM allocation alone does not establish low GPU compute
utilization or prove that more concurrency is faster.
Large event tasks can fall back to RAM. RAM capacity and the operating
system's pinned-memory allowance still limit caching. `probe.load_data_in_memory=false`
disables both full-fold RAM and GPU caches. Memory-map batches remain vectorized.

Probe checkpoints live under the result directory's `probe-checkpoints/` folder.
`probe.resume=false` ignores them. To rerun a completed task, use a fresh
`results_root`; completed task scores otherwise take precedence over extraction
and probing. Embedding caches are under `data.root/cache/embeddings/`, independent
of `results_root`, so retained embeddings can be reused with a fresh results root.
Run comparisons sequentially if they share `data.root`.

Completed embedding cleanup is best effort: filesystem errors produce a warning
without losing task results. Caches are renamed to hidden `.TASK.deleting-*`
directories before removal so a failed partial deletion cannot be reused as a
complete cache. If cleanup fails, remove the directory named in the warning when
no evaluations are running. These leftovers still occupy disk space. An empty
embedding cache plus a fresh `results_root` forces extraction again;
`extraction.retain_embeddings=false` controls cleanup, not reuse of existing caches.

## Correctness checks on the GPU machine

Run from the optimized checkout after installing the locked environment:

```bash
uv run --group dev --group hear pytest tests/test_hear*.py -q
uv run --group dev --group hear pytest tests/test_hear_performance.py -m gpu -q
uv run --group hear scripts/verify_hear_equivalence.py --device cuda
```

The last command imports the original probe implementation from the baseline Git
revision, fixes random draws, and requires exact equality of the chosen epoch,
validation score, and all saved state tensors. It compares original pinned-RAM
training against optimized GPU-resident training for multiclass and multilabel
probes. A failed comparison must be investigated before claiming equivalence.
This is a focused gate, not proof for every possible model/task/backend.

The GPU pytest cases check asynchronous staging-slot reuse, epoch boundaries,
incomplete batches, GPU-resident prediction, and scalar accuracy against the
full prediction path. CPU tests check event post-processing against an independent
copy of the original algorithm, including ties and duplicate/unsorted timestamps,
as well as all-fold caching, cache invalidation, and synchronous/asynchronous
embedding output equality.

## End-to-end timing

Use Linux/WSL tooling appropriate for the GPU installation. Record the OS, CPU,
RAM, storage, NVIDIA driver, CUDA/PyTorch versions, and external precision flags.
Keep datasets and compiler-independent environment setup outside the timed run.

Create a baseline worktree and install its environment before measuring:

```bash
git worktree add --detach ../audio-embeddings-hear-baseline \
  747d480bd1a63f2c0a148edf104a7610084f6f5c
```

Use the same absolute artifact and data paths in each checkout. Example optimized
run (replace the paths and use a new results root for every repeat):

```bash
/usr/bin/time -v uv run --group hear src/evaluate_hear.py --config-name hear_4070 \
  artifact=/path/to/portable-artifact data.root=/path/to/HEAR/2021.3 \
  'tasks=[beijing_opera,fsd50k,dcase2016_task2]' \
  results_root=logs/hear-timing/optimized-01 \
  probe.resume=false extraction.retain_embeddings=false wandb.mode=disabled
```

Baseline command from the baseline worktree, matching the updated preset's
concurrency and cache budget:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v \
  uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/portable-artifact data.root=/path/to/HEAR/2021.3 \
  'tasks=[beijing_opera,fsd50k,dcase2016_task2]' device=cuda \
  extraction.workers=6 probe.max_parallel=4 probe.gpu_memory_reserve_mb=2048 \
  probe.max_ram_cache_gb=40 \
  results_root=logs/hear-timing/baseline-01 wandb.mode=disabled
```

Use three sequential repeats, alternate baseline/optimized order, and report
median full-task wall time and peak VRAM/RAM. Ensure every run actually extracts
and trains rather than reporting cached results. Distinguish first-run filesystem
cache effects from later warm runs. Test 1/2/4/8 concurrent probes and 4/6/8 audio
workers after the initial comparison; also compare retained versus offloaded
encoders. Keep extraction preset and grid points fixed. Retained embeddings with
fresh result directories and `probe.resume=false` can isolate probe timing.

For full real-model equivalence, first compare extracted FP32 embedding files
from the two branches exactly, including timestamp and target files. Keep
`probe.max_parallel=1` for fixed-RNG checks. Parallel full-task scores may differ
because random draws are explicitly allowed to differ; use the fixed-RNG gate
to distinguish that from a numerical implementation change.
