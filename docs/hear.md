# HEAR 2021.3 evaluation

Start with the [short benchmark tutorial](hear_quickstart.md), or see the
[HEAR results and submitted-model comparison](hear_results.md).

This implementation evaluates frozen project encoders on the
[19 HEAR 2021 tasks](https://hearbenchmark.com/hear-tasks.html). The PyTorch
shallow-probe protocol is based on
[`hear-eval-kit` commit `8559649`](https://github.com/hearbenchmark/hear-eval-kit/tree/855964977238e89dfc76394aa11c37010edb6f20)
and has been updated for Python 3.12 and current PyTorch. Probe selection always
uses original HEAR metrics; normalization is reporting-only.

## Install

```bash
uv sync --group hear
```

## Export a checkpoint

### Download, export, and evaluate in one command

After authenticating W&B on the evaluation machine, the evaluator can retrieve
the training configuration and checkpoint, create (or reuse) the portable
artifact under `artifacts/hear`, and immediately start evaluation:

```bash
uv run wandb login
uv run --group hear src/evaluate_hear.py \
  --wandb-run <entity>/<project>/<run-id> \
  'tasks=[gunshot_triangulation]'
```

Hydra evaluation overrides follow the W&B option unchanged, so multiple tasks
and a full run use the usual forms:

```bash
uv run --group hear src/evaluate_hear.py \
  --wandb-run <entity>/<project>/<run-id> \
  'tasks=[gunshot_triangulation,beijing_opera]' \
  extraction.preset=overlap50_two_phase

uv run --group hear src/evaluate_hear.py \
  --wandb-run <entity>/<project>/<run-id> \
  tasks=all data.confirm_full_download=true
```

Use `--wandb-checkpoint checkpoints/<name>.safetensors` for a non-default run
file, or `--output-dir /some/path` to override `artifacts/hear`.
Before contacting W&B, the command checks that output directory for a validated
portable artifact from the same run and checkpoint path. If one exists, it is
reused without downloading the training files again.

### Directly from a W&B training run

On the evaluation machine, authenticate once and pass either the run path shown
in W&B's Overview panel or the full run URL:

```bash
uv run wandb login
uv run --group hear scripts/export_hear_checkpoint.py \
  --wandb-run <entity>/<project>/<run-id> \
  --output-dir artifacts/hear
```

The exporter downloads only `.hydra/config.yaml`, `.hydra/overrides.yaml`, and
`checkpoints/last.safetensors`; it does not download media, logs, or the entire
run. If the default safetensors file is missing or is an empty W&B placeholder,
the exporter downloads `checkpoints/last.ckpt` instead, converts it locally to
`last.safetensors`, and continues with the normal HEAR artifact export. The
actual W&B run name becomes the experiment identity. Temporary run files are
removed after the validated portable bundle is created. If a run uses a
different safetensors filename, select it explicitly:

```bash
uv run --group hear scripts/export_hear_checkpoint.py \
  --wandb-run https://wandb.ai/<entity>/<project>/runs/<run-id> \
  --wandb-checkpoint checkpoints/best-step-200000.safetensors \
  --output-dir artifacts/hear
```

W&B authentication can instead be provided non-interactively through the
standard `WANDB_API_KEY` environment variable.

WSD cooldown sub-runs use the same command. If neither default checkpoint exists,
the exporter discovers the unique final file under `wsd_artifacts/final/`. Multiple
finals require an explicit `--wandb-checkpoint wsd_artifacts/final/<name>.safetensors`.
The original checkpoint path is retained in the manifest and cached exports are
reused on subsequent invocations.

For older WSD sub-runs missing `.hydra/config.yaml` (including empty uploaded
placeholders), the exporter reads `wandb-metadata.json` and composes the saved
Hydra arguments using the configuration YAML from the recorded Git commit.
That commit must be available in the local repository; missing history or a
checkpoint inconsistent with the recorded WSD plan fails before weight download.
Historical Python is not executed. The manifest records `config_recovery`, and
export still validates the encoder weights strictly. Uncommitted configuration
changes cannot be reconstructed, so the original training snapshot is preferred.

Future stable and cooldown sub-runs upload their own resolved `.hydra/config.yaml`
and `.hydra/overrides.yaml`. These snapshots are real copies inside the W&B files
directory, so moving an offline run for synchronization does not leave dangling
links to the training directory.

Both the standalone exporter and the one-command evaluator show one progress
bar per downloaded W&B file, with byte count, transfer speed, and estimated
time remaining.

### From an already-downloaded training directory

```bash
uv run --group hear scripts/export_hear_checkpoint.py \
  --checkpoint /path/to/training-run/checkpoints/last.safetensors \
  --training-run-dir /path/to/training-run \
  --output-dir artifacts/hear
```

The exporter reads the resolved `.hydra/config.yaml` and its overrides from the
training run. Legacy checkpoints can use `--experiment-preset`, and
`--experiment-name` can supply a missing historical W&B name. An actual
experiment name is mandatory: the exporter never substitutes a model-family
name. The portable directory contains an inference-only safetensors file and a
manifest with the adapter, sampling rate, source-checkpoint hash, training
selection, training Git revision, exporter Git revision, and integrity hashes.
Exports created with `--wandb-run` additionally record the canonical W&B run
path. A small inference pass validates the bundle before the command succeeds.

In both workflows, `artifact=/path/...` in the evaluation command means the
local portable directory printed by the exporter. It is distinct from a W&B
Artifact object and is not uploaded automatically.

Supported adapters are selected from the resolved model target:

| Family | Inference path |
| --- | --- |
| Audio-JEPA, RQA-JEPA | spectrogram, patch embedding, student encoder |
| BEST-RQ, BEST-RQ-2/2.1/2.2/2.3 | spectrogram, patch embedding, encoder |
| BEST-RQ-3 | convolutional feature encoder, input projection, encoder |

Unknown future targets fail with a registration error. Relevant model and data
sampling-rate fields must both exist and agree.

The evaluator defaults to `device=auto`, selecting CUDA first, then Apple MPS,
then CPU. Override it with `device=cuda` or `HEAR_DEVICE=cuda` when needed.

Audio decoding, channel conversion, and resampling are prefetched in spawned
CPU processes during embedding extraction. `extraction.workers=0` (the
default) selects up to eight CPUs from the process affinity; set it to `1` to
disable multiprocessing or to an explicit count to tune it. The workers never
initialize CUDA: the parent process keeps sole ownership of the frozen encoder
and consumes prepared waveforms in deterministic dataset order.
`extraction.prefetch_factor` controls queued waveforms per worker.

Once extraction finishes, the evaluator caches the current fold's embeddings
and targets on CUDA when they fit after reserving probe workspace. Otherwise it
uses pinned RAM, then vectorized memory-map batches. Selection, later folds, and
final testing all use this path. RAM training batches use double-buffered staging
and a separate CUDA transfer stream. `probe.gpu_cache=false` disables the GPU
cache; `probe.load_data_in_memory=false` disables both full-fold caches.
`probe.max_ram_cache_gb=0` allows up to half of currently available RAM, and
`probe.max_gpu_cache_gb=0` uses the available GPU budget. Explicit limits use GiB.
Audio workers persist across splits and tasks; ordered output writes and transfers
can overlap extraction. `extraction.async_write=false` disables that pipeline.

The [performance guide](hear_performance.md) documents the equivalent fast paths,
the `--config-name hear_4070` hardware preset, and exact-equivalence/GPU timing
commands. Precision, encoder batch sizes, Adam, and the evaluation protocol stay
unchanged. `cpu_threads=1` limits nested CPU thread pools in the CLI.

The probe grid trains on independent CUDA streams. `probe.max_parallel=0` (the
default) caps concurrency using current free VRAM, a 1024 MiB reserve, and a
conservative minimum budget of 512 MiB per probe. Explicit
`probe.max_parallel=N` values remain clamped to the memory budget. Tune
`probe.gpu_memory_reserve_mb` and `probe.min_gpu_memory_per_worker_mb` for
unusually small or large GPUs. CPU and MPS probe grids remain serial. Event
metric computation and post-processing remain CPU work, so event tasks such as
`dcase2016_task2` still have expected GPU-idle validation intervals.

For example, to use four preparation processes and at most three concurrent
probe configurations:

```bash
uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/exported-artifact \
  'tasks=[gunshot_triangulation,beijing_opera]' \
  extraction.workers=4 \
  probe.max_ram_cache_gb=8 \
  probe.max_parallel=3
```

After each embedding pass, a separate probe progress display reports the
overall hyperparameter-grid progress. Parallel configurations receive their
own epoch rows; batch/validation rows are hidden. Fold retraining, final testing,
and completion
continue on the task-level rows.

## Download tasks

Download a selection with up to two datasets transferring concurrently:

```bash
uv run --group hear scripts/download_hear.py \
  --tasks gunshot_triangulation beijing_opera \
  --workers 2
```

Download all 19 registered tasks explicitly:

```bash
uv run --group hear scripts/download_hear.py --all --workers 4
```

There is intentionally no record or version option. The downloader accepts only
[Zenodo record `6332517`](https://zenodo.org/records/6332517), metadata version
`2021.3`, and the checked-in archive
filename, size, and MD5 allowlist. It is resumable, validates range responses,
rejects cross-record redirects, checks free space, extracts safely, preserves
licenses, writes a completion manifest, and removes the verified archive by
default to avoid duplicate storage.

`--tasks` and `--all` are mutually exclusive. The default is four parallel
workers; use `--workers 1` for sequential operation or a smaller peak I/O load.
The terminal shows one byte-level progress bar per dataset, including transfer
speed and estimated time remaining. Multi-archive tasks use one aggregate bar.
Before any parallel work begins, the downloader checks that the selected tasks'
combined conservative storage estimate fits on the target filesystem.

All managed data and third-party caches remain beneath:

```text
data/HEAR/2021.3/
├── tasks/
├── downloads/
├── cache/
└── manifests/
```

The complete record is roughly 103 GB of archives before considering extraction
overhead. `--all` is therefore always explicit; it is never selected as a
default or evaluation side effect.

## Evaluate

```bash
uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/exported-artifact \
  'tasks=[gunshot_triangulation,beijing_opera]' \
  extraction.preset=overlap50_two_phase \
  wandb.mode=offline
```

Embedding extraction displays one file-level progress bar per task (or per
component for composite tasks), including completed/total files, elapsed time,
and ETA. Embedding stores and memory maps are deleted after their probe
evaluation succeeds unless `extraction.retain_embeddings=true`; downloaded
datasets and score files are preserved. Completed probe configurations and folds
are checkpointed under the result directory for resumption. Set `probe.resume=false`
to ignore those checkpoints when measuring a fresh run.

Results are cumulative for a given artifact and extraction preset. A later run
may request different tasks: scores already present in the combined result file
are loaded directly, only missing tasks are extracted and evaluated, and the
terminal tables are rebuilt from all accumulated scores. A cached-only request
does not require the corresponding dataset to remain installed.

Full evaluation requires both explicit settings:

```bash
uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/exported-artifact \
  tasks=all \
  data.confirm_full_download=true
```

The default extraction uses 50 percent overlap and two temporal phases. Other
presets are `native_one_phase`, `overlap25_one_phase`,
`overlap50_one_phase`, `native_two_phase`, and `overlap25_two_phase`.
Repeated contextual embeddings receive normalized positive triangular weights.
Two-phase scene embeddings average within each phase before averaging the phase
means.

Audio is decoded at its actual rate and managed inputs must report exactly
48,000 Hz. Channels are averaged deterministically to mono, then audio is
resampled before padding, phase shifts, frontend processing, or windowing. The
full clip is retained, event annotations remain in milliseconds, and the model
sampling rate plus explicit torchaudio resampler settings are part of the cache
and result fingerprints. Permanent resampled dataset copies are never created.

The encoder stays frozen. The probe grid selects one or two hidden layers with
1,024 units, batch normalization, dropout 0.1, Adam, batch size 1,024, up to 500
epochs, validation-based early stopping, and one final test pass. The default
uses the same deterministic eight-point subset of the 16 official combinations.

## Scores and results

Every original metric is retained. Reporting additionally maps metrics to a
higher-is-better `[0, 1]` range:

- already bounded metrics are validated and clamped;
- `segment_1s_er` becomes `clip(1 - raw, 0, 1)`;
- `d_prime` becomes `Phi(raw / sqrt(2))`;
- unavailable values appear as `—` and do not enter aggregates.

Aggregates use each dataset's primary metric only. The terminal prints one row
per task with its embedding type (`scene` or `event`), primary metric, raw and
normalized score, followed by Speech/Environment/Music means, the equal-task
Global mean, the mean of domain means, and coverage. Auxiliary official metrics
remain in the local JSON and CSV outputs for protocol compatibility but are
omitted from both the terminal table and W&B. Partial task selections are marked
`PARTIAL`.

Results live at:

```text
logs/HEAR/<training-run-slug>/<checkpoint-id>/<extraction-preset>/
```

Every score filename starts with the original training W&B run slug. One
offline-by-default W&B run is written to project `HEAR`, named by the complete
result identifier and grouped by the original training run name. Both W&B display
fields are truncated to 128 characters; the stable run ID still uses the full
result identifier. It logs only
metrics and provenance, never audio, datasets, embeddings, or weights.
Generated task embeddings are removed after each successful task by default;
`extraction.retain_embeddings=true` preserves them for repeated probe experiments.
Downloaded datasets are preserved.

To stream an evaluation directly to W&B, authenticate and override the default:

```bash
uv run wandb login
uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/exported-artifact \
  'tasks=[gunshot_triangulation]' \
  wandb.mode=online
```

Offline runs print their exact synchronization command when evaluation ends:

```bash
uv run wandb sync --append /path/printed/by/the/evaluator/offline-run-...
```

The evaluator uses a stable, versioned W&B run ID, so later task batches update
the same online evaluation run while logging-schema changes start a clean run.
To locate an older offline run, look beneath the result directory's `wandb/`
subdirectory and pass its `offline-run-*` directory to
`uv run wandb sync --append`. Each offline invocation writes a separate local
directory; sync each directory if you want the complete metric history. Because
every invocation logs the cumulative score table, syncing only the latest
directory is sufficient for the latest aggregate snapshot.

## Slurm

```bash
uv run --group hear slurm_scripts/submit_hear.py \
  /path/to/exported-artifact \
  --tasks gunshot_triangulation beijing_opera \
  --gpus 1 \
  --time 20:00:00 \
  --dry-run
```
