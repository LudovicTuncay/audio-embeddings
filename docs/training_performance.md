# BEST-RQ-2.2 throughput measurements

The production recipes keep BF16, fused AdamW, and encoder/predictor compilation.
Performance gains still need measurement on the target GPUs. None of these
changes rewrites the source datasets.

## Logging and validation

`DeviceStatsMonitor` is disabled in the default callbacks. Enable it explicitly
for resource diagnostics with
`+callbacks.device_stats._target_=lightning.pytorch.callbacks.DeviceStatsMonitor`.
It queries device statistics and writes additional logger records at logging
intervals; turning it off does not remove existing W&B history.

BEST-RQ-2.2 uses `model.train_metric_interval=100`: detached, sample-weighted
training metrics are reduced together once per 100 optimizer steps. Short final
windows are also flushed. Gradient synchronization is unchanged. Existing
`train/loss_step`, `train/ce_loss_step`, and `train/z_loss_step` names now contain
window averages; their `_epoch` counterparts remain global epoch averages.
Validation metrics retain their original aggregation. Set the interval to zero
to restore per-step metric synchronization. Keep `trainer.log_every_n_steps` a
divisor of this interval so W&B records each full window.

Throughput measurements synchronize CUDA every 100 optimizer steps in these
recipes; `callbacks.throughput.every_n_steps` controls that interval separately.
YT1B and AudioSet/YT1B mixtures validate every 10,000 training batches, while
recovery checkpoints remain every 5,000 optimizer steps. With gradient
accumulation, training batches and optimizer steps are different units.

## Compilation and partial batches

AudioSet BEST-RQ-2.2 recipes set `data.train_drop_last=true`. This drops the last
incomplete batch **per DDP rank per epoch**, not a single batch for the entire
run. YT1B and mixture loaders already use `drop_last=true`; iterable loaders can
drop an incomplete batch per worker. Validation keeps all batches.

`model.compile_options.dynamic=auto` selects `dynamic=false` for a fixed mask
ratio and `dynamic=true` for a range of ratios. A fixed ratio fixes the masked
token count for a given input grid; random mask positions still change normally.
Compilation remains limited to gradient-enabled training calls, preserving
eager validation and checkpoint keys.

Dropping partial batches removes variation in batch size. It does not guarantee
fixed waveform lengths: collation still pads to the longest example in each
batch, and a changed input grid can trigger recompilation. Use
`model.compile_options.dynamic=true` for variable-length workloads if this is
observed. Do not change the crop/padding policy merely to hide shape changes.

For fixed-shape experiments, benchmark
`+model.compile_options.mode=max-autotune` against the default compiler mode.
`max-autotune-no-cudagraphs` is an alternative if CUDA graph capture causes
problems. These modes are opt-in until measured on the target GPUs. Broader
compilation can also be tested with
`model.compile_modules=[encoder,predictor,predictor_input_proj,rq_proj]` for the
standard non-RVQ objective. The hMLP SyncBatchNorm stem remains eager.

## Four-GPU worker comparison

The checked-in `best_rq_2_2/profiling/vit_l` recipe uses the real AudioSet loader
and ViT-L, batch 64 per GPU, 400 optimizer steps, and 100 warmup steps. It disables
validation, test, and checkpoint/export work. The short LR schedule is for
throughput measurement, not a model-quality comparison. Supply the same dataset
and fitted codebook used for production training.

On a GPU machine, from the repository root:

```bash
uv run src/train.py experiment=best_rq_2_2/profiling/vit_l \
  trainer.devices=4 +trainer.strategy=ddp +trainer.sync_batchnorm=true \
  experiment_num_workers=8
```

Matching Slurm submission (one node, four H100s):

```bash
uv run slurm_scripts/submit.py best_rq_2_2/profiling/vit_l \
  --gpus 4 --time 01:00:00 --suffix workers8 experiment_num_workers=8
```

Run the same commands with 16 and 24 workers, changing the Slurm suffix to
`workers16` and `workers24`. Add `--dry-run` to preview a submission. Run the
comparisons sequentially when possible to avoid competing for filesystem
bandwidth. Keep batch size, compilation options, and all other settings fixed.
Repeat the winning and baseline settings to assess cache/run-to-run variation.

Each run writes the following under its Hydra output directory (normally
`logs/train/runs/<timestamp>`):

- `benchmark.json`: warmup-excluded global examples/second, optimizer steps/second,
  per-rank DataLoader fetch time, peak GPU allocated memory, and run settings.
- `benchmark-profile*.txt`: Lightning SimpleProfiler timing details per rank.
- `.hydra/config.yaml`: the exact composed configuration.

Send the three `benchmark.json` files back, labeled by worker count. If a run
fails, include the Slurm log instead. The profiler reports and composed configs
are useful follow-up evidence if a result is surprising.

Choose primarily by `global_samples_per_second`. `input_fetch_fraction` measures
host time blocked in DataLoader fetching; it is **not GPU idle percentage**,
because GPU work can overlap the host wait. The JSON uses the slowest rank's
elapsed time and sums sample counts across ranks. Warmup excludes the first 100
updates, but later compilation can still affect results if shapes keep changing.

## Vocabulary-loss fusion

For unweighted hard targets without label smoothing, the objective can be written
as `mean(logsumexp(logits) - target_logit + lambda * logsumexp(logits)^2)`.
A fused implementation can share the log-sum-exp reduction and preserve this
mathematical objective and its derivatives. Floating-point operation order and
autocast precision can still change numerical results. Any future fusion needs
loss and gradient comparisons, including the z-loss, before use. No custom loss
kernel or preprocessing-cache change is included in the current optimizations.

## Forkserver worker startup

The throughput overlay (inherited by BEST-RQ-2.2/2.3 recipes) enables
`data.forkserver_preload=true`. Before the first forkserver starts, the AudioSet
DataModule configures it to import `src.forkserver_preload`, which limits
native numerical libraries to one thread and imports PyTorch, torchaudio, NumPy
and h5py once. These thread limits apply to the server and its workers, not the
trainer. Workers inherit those imports instead of initializing them separately.
Pandas, Lightning and the data package are deliberately left to workers: their
transitive PyArrow import starts a jemalloc background thread in our environment,
which would leave the forkserver multithreaded.
The preload imports definitions only: it creates no model, CUDA context, dataset
or open HDF5 handle. Dataset files still open independently in each worker.
Keep this module's import-time code free of CUDA initialization, background
threads and dataset construction.

AudioSet defaults to `data.eval_num_workers=1` for the initial validation sanity
check before training, subsequent epoch validation, and final testing. Lightning
uses the same validation DataLoader for sanity checking and epoch validation;
the first pass therefore also starts only one worker. Training still uses `data.num_workers` (24 for the candidate recipes).
Use `data.eval_num_workers=0` to evaluate without subprocesses, or `null` to
reuse the training worker count. Prefetch, persistence and multiprocessing
options follow each loader's worker count independently.

Preloading applies to training, validation and test worker pools. Persistent workers
retain their state across epochs. Set `data.forkserver_preload=false` for a
comparison in a **new training process**: Python's forkserver configuration is
process-wide and changing it cannot reconfigure a server already running.
Preloading is ignored with zero workers or a different multiprocessing context.
A startup log confirms registration; it does not mean imports have finished.

This targets repeated import overhead and shared-filesystem reads during worker
startup, not torch.compile or model numerics. The first server import can still
block on storage; no Jean Zay startup speedup has yet been measured. A rebuildable
environment on SCRATCH can complement preloading, but this option does not move
or recreate the environment. Keep its lockfile on durable storage and account
for SCRATCH's unused-file purge policy.
