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

### BEST-RQ-2.2 production suite: 200,000 steps

These four independent recipes use the full BEST-RQ-2.2 hMLP model, fixed 80%
masking, and a batch size of 256 per GPU. AudioSet percentages are per-sample
training probabilities, with the remaining samples drawn from YT1B.

| Recipe under `best_rq_2_2/yt1b/` | YT1B | AudioSet | Validation/test |
| --- | --- | --- | --- |
| `default` | 100% | 0% | YT1B |
| `audioset_25` | 75% | 25% | AudioSet |
| `audioset_50` | 50% | 50% | AudioSet |
| `audioset_75` | 25% | 75% | AudioSet |

Run from the repository root on a GPU machine:

```bash
uv run src/train.py experiment=best_rq_2_2/yt1b/default
uv run src/train.py experiment=best_rq_2_2/yt1b/audioset_25
uv run src/train.py experiment=best_rq_2_2/yt1b/audioset_50
uv run src/train.py experiment=best_rq_2_2/yt1b/audioset_75
```

Matching one-GPU Slurm submissions:

```bash
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/default --gpus 1 --time 20:00:00
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/audioset_25 --gpus 1 --time 20:00:00
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/audioset_50 --gpus 1 --time 20:00:00
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/audioset_75 --gpus 1 --time 20:00:00
```

Append `--dry-run` to preview a submission. Both direct W&B names and generated
Slurm names include the model, both source percentages, and the training step
budget. Workers default to eight outside Slurm and use `SLURM_CPUS_PER_TASK`
inside an allocation.

Validation runs every 10,000 training batches. The resumable `last.ckpt` is
updated every 5,000 optimizer steps, without waiting for an epoch boundary.
The standard Slurm launcher stops training before the allocation expires, so
200,000 steps may require a longer allocation or resuming with `ckpt_path=...`.

All four recipes retain the standard AudioSet-fitted k-means codebook. Thus,
the 100% YT1B recipe uses only YT1B training audio but is not an AudioSet-free
codebook ablation. Link the finalized YT1B dataset as described above, and
provide the usual `data/AudioSet` files for the three mixed runs.

### ViT-L: 20% AudioSet / 80% YT1B, WSD for 2M steps

`best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m` uses BEST-RQ-2.2-Large,
BF16, four GPUs on one node, batch 64 per GPU (global 256), and 24 loader
workers per GPU. The source percentages are sampling probabilities, not
fixed subsets of either dataset. It retains the AudioSet-fitted codebook,
80% masking, and AudioSet validation/test data.

The shared trajectory warms up for 10,000 optimizer steps and then stays at
the peak learning rate of `1e-4` until step 1,800,000. After that, the existing
multi-target runner trains six independent cosine cooldown branches to `1e-7`:

| Final model step | Stable fork step | Cooldown steps |
| --- | --- | --- |
| 100,000 | 90,000 | 10,000 |
| 200,000 | 180,000 | 20,000 |
| 300,000 | 270,000 | 30,000 |
| 500,000 | 450,000 | 50,000 |
| 1,000,000 | 900,000 | 100,000 |
| 2,000,000 | 1,800,000 | 200,000 |

This costs 2,210,000 optimizer updates overall, reusing the stable trajectory.
The six final weight artifacts are written under `wsd_artifacts/final/` as
`.safetensors` files with provenance sidecars. After all branches complete,
the runner retains the latest full stable checkpoint and removes temporary
branch checkpoints. Final cooled models are produced after the shared stable
trajectory finishes, not as that trajectory crosses each target step.
Validation is every 10,000 training batches; recovery checkpoints are every
5,000 optimizer steps.

Direct run on a four-GPU machine:

```bash
uv run src/train.py experiment=best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m
```

Matching 60-hour Jean Zay submission:

```bash
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/audioset_20_vit_l_wsd_2m \
    --gpus 4 --time 60:00:00
```

The launcher selects `qos_gpu_h100-t4` and allows 59h50m of training to leave
shutdown time. Two million steps are the largest finished model's horizon,
not a guarantee that all branches finish within one allocation. If interrupted
by the time limit, resubmit the same command with `ckpt_path` set to the
resumable checkpoint printed in the job log. Keep the whole WSD output
directory: the runner reuses its fork checkpoints and skips completed targets.

### ViT-L: 20% AudioSet / 80% YT1B, cosine decay for 2M steps

`best_rq_2_2/yt1b/audioset_20_vit_l_cosine_2m` keeps the same model, source
sampling probabilities, four-GPU DDP setup, BF16, global batch 256 (64 per GPU),
and 24 loader workers per GPU. It uses one trajectory: 10,000 steps of linear
warmup to `1e-4`, then cosine decay to `1e-7` at step 2,000,000.

There are no intermediate milestone models or cooldown branches. Only the
resumable `checkpoints/last.ckpt` is retained, overwritten every 5,000 optimizer
steps and at training end. At 2M steps this is the final model, also exported
as `last.safetensors`. Validation remains every 10,000 training batches.

Direct run on a four-GPU machine:

```bash
uv run src/train.py experiment=best_rq_2_2/yt1b/audioset_20_vit_l_cosine_2m
```

Matching 60-hour Jean Zay submission:

```bash
uv run slurm_scripts/submit.py best_rq_2_2/yt1b/audioset_20_vit_l_cosine_2m \
    --gpus 4 --time 60:00:00
```

The launcher allows 59h50m of training. If that is insufficient for 2M steps,
resubmit with `ckpt_path=.../checkpoints/last.ckpt` pointing to the previous
run's checkpoint. The resumed run continues the same cosine schedule.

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
