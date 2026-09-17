# Training with YT-Temporal-1B WebDataset

## Link the finalized dataset

The repository ignores `data/`, so the machine-specific dataset path is not
committed. Create an idempotent local symlink after conversion is finalized:

```bash
uv run scripts/link_yt1b_webdataset.py \
    --dataset-root "$SCRATCH/YT-Temporal-1B-webdataset/production-16k-pcm-v2"
```

This creates:

```text
data/YT-Temporal-1B -> $SCRATCH/YT-Temporal-1B-webdataset/production-16k-pcm-v2
```

The command refuses an unfinished dataset and refuses to replace an unrelated
file, directory, or symlink.

## Loader behavior

`data=yt1b` reads `data/YT-Temporal-1B/shards.txt`, requires `_SUCCESS.json`,
and deterministically reserves shards for validation and testing. The samples
are already mono, 16 kHz, 10-second PCM16 WAVs, so the loader decodes them
directly without FFmpeg or TorchCodec.

Run the three-step loader and BEST-RQ-2.2 hMLP smoke test on one GPU:

```bash
uv run src/train.py experiment=smoke/yt1b_webdataset
```

Matching Slurm submission:

```bash
uv run slurm_scripts/submit.py smoke/yt1b_webdataset \
    --gpus 1 \
    --time 00:30:00
```

## Sustained throughput smoke test

The longer throughput recipe keeps the same small mock BEST-RQ-2.2 model, uses
the production batch size of 256 per GPU, and runs for up to 10,000 steps. It
skips validation, testing, and checkpointing so that the measured rate is a
useful upper-bound proxy for YT1B loading plus minimal training. On Slurm, the
loader automatically uses `SLURM_CPUS_PER_TASK` workers.

Run it on one GPU:

```bash
uv run slurm_scripts/submit.py smoke/yt1b_webdataset_throughput \
    --gpus 1 \
    --time 02:00:00
```

Lightning's progress bar reports iterations per second. With the fixed batch
and clip duration, convert that rate as follows:

```text
samples/s = iterations/s * 256 * number of GPUs
audio realtime factor = samples/s * 10 seconds
```

The 10,000-step single-GPU run processes 2,560,000 clips, equivalent to about
7,111 hours of audio. The full training model will be slower; this recipe is
intended to expose the approximate ceiling of the input pipeline.

## Weighted AudioSet and YT1B training

`data=audioset_yt1b` mixes sources per training sample. The ordered
`source_names` and `weights` lists must have the same length; weights must be
non-negative and sum to one:

```yaml
source_names: [audioset, yt1b]
weights: [0.5, 0.5]
```

Validation and testing use AudioSet by default. To add another source later,
append its DataModule under `sources`, append its name, and append its weight.

Run a three-step mixed-data BEST-RQ-2.2 hMLP smoke test:

```bash
uv run src/train.py experiment=smoke/audioset_yt1b
```

Matching Slurm submission:

```bash
uv run slurm_scripts/submit.py smoke/audioset_yt1b \
    --gpus 1 \
    --time 00:30:00
```

Override proportions without editing the config:

```bash
uv run src/train.py \
    experiment=smoke/audioset_yt1b \
    'data.weights=[0.25,0.75]'
```

Source selection is deterministic per rank and worker. Map-style datasets such
as AudioSet are partitioned across all distributed workers; WebDataset sources
perform their own node and worker splitting. Because selection happens per
sample, equal batch sizes are not required to preserve the requested ratio.
