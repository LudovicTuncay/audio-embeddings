# YT-Temporal-1B WebDataset benchmark

The benchmark processes complete two-character YouTube-ID prefix folders from:

```text
/path/to/datasets/YT-Temporal-1B/videos
```

It uses the intended production settings:

- 96 single-threaded FFmpeg workers on 48 physical CPU cores;
- mono 16 kHz PCM16 WAV;
- complete 10-second chunks;
- at least 25% active 100 ms windows above -50 dBFS;
- approximately 1 GiB WebDataset tar shards;
- a 100,000-WAV pre-shard shuffle buffer.

Prefix folders are placed in a deterministic shuffled order. The order is fixed
by `--seed`, which defaults to zero. `--folder-batch-index` selects a
non-overlapping batch in that order.

## Four-folder benchmark

Open an interactive shell on the compilation node for 30 minutes:

```bash
srun \
    --account=YOUR_ACCOUNT \
    --partition=compil_h100 \
    --cpus-per-task=48 \
    --hint=nomultithread \
    --time=00:30:00 \
    --pty bash
```

After the allocation starts:

```bash
module purge
module load arch/h100
module load ffmpeg/8.1

.venv/bin/python -u scripts/benchmark_yt1b_webdataset.py \
    --output-dir "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/4folders_$SLURM_JOB_ID" \
    --folders-per-batch 4 \
    --folder-batch-index 0
```

The run saves `selected-prefixes.txt`, `selected-videos.txt`, `benchmark.json`,
the output shards, and any failures.

## Eight-folder comparison

Request a new 30-minute allocation and run:

```bash
module purge
module load arch/h100
module load ffmpeg/8.1

.venv/bin/python -u scripts/benchmark_yt1b_webdataset.py \
    --output-dir "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/8folders_$SLURM_JOB_ID" \
    --folders-per-batch 8 \
    --folder-batch-index 0
```

With the same seed and batch index, the first four prefixes in this run are the
same four used by the four-folder run. This makes the throughput comparison
less sensitive to prefix-specific content.

## Exact rerun

Reuse a prior manifest to repeat exactly the same inputs:

```bash
.venv/bin/python -u scripts/benchmark_yt1b_webdataset.py \
    --output-dir "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/repeat_$SLURM_JOB_ID" \
    --input-manifest "$SCRATCH/YT-Temporal-1B-webdataset/benchmarks/4folders_PREVIOUS_JOB_ID/selected-videos.txt"
```

Every output directory must be new. The report projects both:

- the complete local inventory, by scaling the measured prefix folders to all
  discovered prefix folders;
- a fixed target of 90 million retained WAVs.
