# YT-Temporal-1B WebDataset production conversion

The production converter groups the seeded list of 4,096 two-character prefix
folders into deterministic batches of four folders. A job owns a half-open range
of batch indices such as `[0, 50)`.

The output is mono, 16 kHz, PCM16 WAV in approximately 1 GiB tar shards. Each
atomic four-folder batch has its own 100,000-WAV pre-shard shuffle buffer.

## Plan the ranges

Use a representative YT-Temporal-1B benchmark report to estimate the number of
batches needed for the target and split them into independently submitted jobs:

```bash
mkdir -p logs/slurm

.venv/bin/python scripts/plan_yt1b_webdataset.py \
    --benchmark-report "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/<run>/benchmark.json" \
    --target-wavs 100000000 \
    --jobs 4
```

The planner prints every `sbatch` command with literal start, exclusive stop, and
total planned batch counts. Submit each command separately when desired. The
estimate rounds up to a complete four-prefix batch, so the final WAV count will
normally be slightly above the target.

## Resume and concurrency behavior

- Rerun exactly the same `sbatch` command after timeout, cancellation, or node
  failure. Completed batches are validated and skipped.
- The interrupted batch is written in a hidden incomplete directory. It is
  deleted and recomputed on resume.
- Disjoint ranges may run concurrently against the same output root.
- Do not submit overlapping ranges. A per-batch filesystem lock rejects them
  instead of allowing two writers to corrupt the same batch.
- Conversion settings are immutable for one output root. The planned batch
  count is stored separately in `dataset-plan.json` and may only increase.
- An older submission command cannot shrink an expanded plan.
- `shards.txt` and the root `_SUCCESS.json` appear only after every batch in
  `[0, planned-batches)` is complete.

## Expand an existing production dataset

To expand a completed dataset, submit only new, non-overlapping ranges and pass
the new total planned batch count. The planner can generate only the appended
ranges by receiving the current completed boundary:

```bash
.venv/bin/python scripts/plan_yt1b_webdataset.py \
    --benchmark-report "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/<run>/benchmark.json" \
    --target-wavs <new-total-wav-target> \
    --existing-batches 145 \
    --jobs 4
```

The generated commands begin at batch 145 and all carry the new total planned
batch count. The first expansion job atomically raises the plan. Existing
batches are preserved. If the previous dataset had `_SUCCESS.json`, it is moved
to a batch-counted file such as `history/_SUCCESS-000145.json`. The existing
`shards.txt` remains available as the last completed snapshot and is regenerated
with all batches once the expanded plan finishes.

Every conversion job attempts finalization automatically. It can also be
requested explicitly after all ranges complete:

```bash
.venv/bin/python scripts/finalize_yt1b_webdataset.py \
    --output-root "$SCRATCH/YT-Temporal-1B-webdataset/production-16k-pcm-v2"
```

The Slurm job defaults to 96 FFmpeg workers on the 48-core `compil_h100`
allocation, FFmpeg 8.1, and this output root:

```text
$SCRATCH/YT-Temporal-1B-webdataset/production-16k-pcm-v2
```

Override it consistently for all jobs by exporting `YT1B_OUTPUT` before each
submission. The source root can similarly be overridden with
`YT1B_DATASET_ROOT`.

After finalization, follow `docs/yt1b_training.md` to create the repository data
symlink and run standalone or mixed-source loader/training smoke tests.
