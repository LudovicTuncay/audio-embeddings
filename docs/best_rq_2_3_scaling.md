# BEST-RQ-2.3 scaling

The released checkpoints use the `multi_target_vit_{t,s,m,b,l}` recipes.
Each example is drawn independently from YT-Temporal-1B (80%) or AudioSet (20%).
The predictor learns masked patch codes using corrected cross-entropy and a
[fixed spherical e-means codebook](../artifacts/codebooks/audioset_best_128x512_128x4_e_means_8192_2m.pt)
with 8,192 centroids. The separate visible-token objective is experimental.

All five sizes use an effective batch of 256 and a peak learning rate of
`2e-4` for Muon and AdamW. Each endpoint has a 10% cosine cooldown after
a shared warmup and stable phase. Final exports fit separate frame and clip
[whitening transforms](../configs/whitening/balanced_audioset.yaml) using
the balanced AudioSet training split. Keep `native_one_phase` when loading
the [released encoders](../README.md#hugging-face-loading-and-fine-tuning).

## Benchmarks

For each of `benchmark_vit_b`, `benchmark_vit_l`, `benchmark_vit_l_4gpu`:

```bash
uv run src/train.py experiment=best_rq_2_3/scaling/benchmark_vit_b
uv run slurm_scripts/submit.py best_rq_2_3/scaling/benchmark_vit_b --gpus 1 --account YOUR_ACCOUNT --time 02:00:00 --ffmpeg-module ffmpeg/8.1
```

Substitute the variant name; use `--gpus 4` for `benchmark_vit_l_4gpu`.
Benchmarks stop after 600 optimizer steps, measuring after 100 warmup steps,
without changing the 2M-step LR horizon. Validation, testing, checkpoint exports
and FLOP profiling are disabled. This measures training throughput, not
validation/checkpoint overhead. Reports are in each run's `benchmark.json`.
Compare report steady-state time with Slurm Start/End/Elapsed to include process
startup, compilation, warmup, loader startup and teardown in allocation planning.
Use the standard shared compiler caches, so results reflect their current state.

## Sequential training

Keep `trainer.max_steps=2000000` on every resumed allocation. WSD warms up for
10000 steps, stays stable through step 1800000, and decays over the final 200000.
Resume with the full Lightning `last.ckpt` (optimizer/scheduler/global step),
not a safetensors export. The submit helper supports `ckpt_path` and adds saved
Lightning timer state to each new allocation's time budget. It reserves ten
minutes of shutdown time; compilation/startup still needs measured allowance.

Do not set max_steps to 500k/1M/1.5M per segment: max_steps defines the scheduler
horizon. Use time-bounded jobs with the same horizon, or a separately validated
step-boundary stop callback for exact 500k segments. WSD cooldown branches at
each milestone are a separate experiment, not a reset of the continuous run.
No full 2M training chain is submitted by the benchmark recipes.

## Cooldown pilot: 10% versus 20%

Use `cooldown_pilot_vit_b` for the requested ViT-B pilot (one H100, batch 256,
no accumulation). `cooldown_pilot_vit_l` is also available for ViT-L. Both use 5000 warmup steps,
the same 80% YT1B / 20% AudioSet mixture, Muon 2e-4 and the 8K e-means codebook.

The runner trains a horizon-free warmup/stable trajectory to 90000, saving
full-state forks at 80000 and 90000. It then independently trains 80000→100000
with a 20000-step cosine cooldown and 90000→100000 with a 10000-step cooldown.
Both finish at LR ratio 0.001. Total work is 120000 optimizer steps. Compare
both final artifacts using the same downstream evaluation protocol; AudioSet
validation loss is also logged every 10000 steps. Testing is disabled to avoid
the historical post-training testing hang.

```bash
uv run src/train.py experiment=best_rq_2_3/scaling/cooldown_pilot_vit_b
uv run slurm_scripts/submit.py best_rq_2_3/scaling/cooldown_pilot_vit_b \
    --gpus 1 --account YOUR_ACCOUNT --time 04:00:00 --ffmpeg-module ffmpeg/8.1
```

The pilot keeps both full Lightning checkpoints in its original run directory:

- `wsd_stable/checkpoints/stable-step-000080000.ckpt`
- `wsd_stable/checkpoints/stable-step-000090000.ckpt`

Final inference artifacts are in `wsd_artifacts/final/`, named with target,
fork, and cooldown steps. Keep the entire run directory including manifests.
Do not continue long training from a cooled 100k model.

## ViT-B and ViT-L: 2M endpoints with 10% cooldown

`multi_target_vit_b` and `multi_target_vit_l` use 5000 warmup steps and 10% cosine cooldowns for
100k, 200k, 300k, 500k, 750k, 1M, 1.5M and 2M. The shared stable trajectory
runs to 1.8M before the independent cooldown branches are executed. All full
stable checkpoints are retained, including optional 20% fork points:

| Endpoint | 10% fork (executed) | 20% fork (retained) |
| --- | --- | --- |
| 100k | 90k | 80k |
| 200k | 180k | 160k |
| 300k | 270k | 240k |
| 500k | 450k | 400k |
| 750k | 675k | 600k |
| 1M | 900k | 800k |
| 1.5M | 1.35M | 1.2M |
| 2M | 1.8M | 1.6M |

This is 2.435M optimizer updates including all cooldown branches from scratch.
Each completed pilot already supplies 90k stable steps and the 100k/10% result,
leaving 2.335M updates. The extra 20% checkpoints add storage and checkpoint
I/O, not training steps. Keep the complete pilot directory and its manifests.
ViT-L uses the same schedule, retention and time budget as ViT-B, with width
1024, depth 24 and 16 heads. Both use one H100, batch 256 and no accumulation.

On Jean Zay, continue the existing ViT-B pilot with one H100 and account `ojz`:

```bash
PILOT_RUN="$WORK/audio-embeddings/logs/train/runs/2026-11-17_21-18-23_354930"
RESUME_CKPT="$PILOT_RUN/wsd_stable/checkpoints/stable-step-000090000.ckpt"
uv run slurm_scripts/submit.py best_rq_2_3/scaling/multi_target_vit_b \
    --gpus 1 --account YOUR_ACCOUNT --time 20:00:00 --buffer-minutes 60 \
    --ffmpeg-module ffmpeg/8.1 "ckpt_path=$RESUME_CKPT"
```

Equivalent direct training command (inside an allocation with the environment
loaded), adding the checkpoint's accumulated timer to the new 19-hour budget:

```bash
TRAINER_LIMIT=$(uv run python -m slurm_scripts.submit_timing \
    --checkpoint "$RESUME_CKPT" --additional-time 00:19:00:00)
uv run src/train.py experiment=best_rq_2_3/scaling/multi_target_vit_b \
    "ckpt_path=$RESUME_CKPT" "trainer.max_time=$TRAINER_LIMIT"
```

Each submission allows 19 hours of new training, leaving one hour for startup,
checkpoint writing and shutdown before Slurm's 20-hour allocation limit. The
runner shares this budget across stages and saves the exact stopping step,
including optimizer, LR scheduler and timer state. Periodic saves remain every
5000 steps. It logs the full resume checkpoint path at a graceful stop.

For the next allocation, set `RESUME_CKPT` to that logged path and repeat the
same submission. During stable training it is under `wsd_stable/checkpoints/`;
during a cooldown it is under `wsd_targets/<target-fork-cooldown>/checkpoints/`.
Use the exact path (Lightning may version `last.ckpt` filenames). Do not resume
from a safetensors file or a cooled model to extend the stable trajectory.
Finished branches are skipped, and the original output root is reused.
Streaming data iterator position is not checkpointed, so data ordering across
a restart is not bitwise identical.

To run the 20% alternatives later, repeat the same submission with
`model.lr_scheduler.cooldown_steps=0.2`, resuming from a retained stable
checkpoint and keeping the same run directory. The stable trajectory is reused;
the 20% artifacts have distinct filenames, so they coexist with the 10% ones.
Final models are under `wsd_artifacts/final/`; the completed plan and retained
checkpoints are recorded in `wsd_artifacts/summary.json`.


For ViT-L, use its own completed pilot, preserving the original directory:

```bash
PILOT_RUN="$WORK/audio-embeddings/logs/train/runs/2026-11-17_23-29-59_359612"
RESUME_CKPT="$PILOT_RUN/wsd_stable/checkpoints/stable-step-000090000.ckpt"
uv run slurm_scripts/submit.py best_rq_2_3/scaling/multi_target_vit_l \
    --gpus 1 --account YOUR_ACCOUNT --time 20:00:00 --buffer-minutes 60 \
    --ffmpeg-module ffmpeg/8.1 "ckpt_path=$RESUME_CKPT"
```

Equivalent direct command inside an allocation:

```bash
TRAINER_LIMIT=$(uv run python -m slurm_scripts.submit_timing \
    --checkpoint "$RESUME_CKPT" --additional-time 00:19:00:00)
uv run src/train.py experiment=best_rq_2_3/scaling/multi_target_vit_l \
    "ckpt_path=$RESUME_CKPT" "trainer.max_time=$TRAINER_LIMIT"
```

The same resubmission instructions above apply to ViT-L. Only the 10% branches
are executed by default; all 20% forks remain available for future runs.


## ViT-Tiny, Small and Medium

The `multi_target_vit_t`, `multi_target_vit_s`, and `multi_target_vit_m` recipes
inherit the ViT-B multi-target experiment, changing only encoder dimensions and
the matching patch-embedding output width:

| Recipe | Hidden width | Encoder layers | Attention heads |
| --- | --- | --- | --- |
| `multi_target_vit_t` | 192 | 12 | 3 |
| `multi_target_vit_s` | 384 | 12 | 6 |
| `multi_target_vit_m` | 512 | 12 | 8 |

All three keep the 20% AudioSet / 80% YT1B mixture, the fitted 8K e-means
codebook, batch 256 on one H100 without accumulation, and Muon at 2e-4 with
`adjust_lr_fn: match_rms_adamw`. The existing predictor configuration is retained,
as in the B/L comparison. They use 5k warmup, the same eight endpoints through
2M, execute only 10% cooldowns, and retain all 16 stable fork checkpoints for
both 10% and optional 20% cooldowns. The stable trajectory ends at 1.8M;
including all cooldown branches, each fresh experiment performs 2.435M updates.

Start each architecture from scratch: the B/L pilot weights are incompatible.
Submit the three independent experiments on Jean Zay with:

```bash
cd "$WORK/audio-embeddings"
for variant in t s m; do
    uv run slurm_scripts/submit.py "best_rq_2_3/scaling/multi_target_vit_${variant}" \
        --gpus 1 --account YOUR_ACCOUNT --time 20:00:00 --buffer-minutes 60 \
        --ffmpeg-module ffmpeg/8.1
done
```

Equivalent direct command for one architecture inside an allocation:

```bash
uv run src/train.py experiment=best_rq_2_3/scaling/multi_target_vit_t
```

Substitute `s` or `m` for the other architectures. Each allocation has 19 hours
of new training allowance, with exact stopping-state checkpoints and periodic
saves every 5k steps. For later allocations, submit the same architecture with
`ckpt_path=<resume path printed in its previous job log>`; the submission helper
adds the saved timer history to the new budget. Keep each run's directory and
manifests together. The job loop above submits only the first allocation of each
experiment; subsequent allocations must resume their respective checkpoints.

## ViT-B encoder residual experiments at 200k

The `residuals/full_attnres` and `residuals/dca` recipes inherit the ViT-B
multi-target scaling run. Both use only its 200k endpoint, with 5k warmup
steps, peak LR 2e-4, and a 20k cosine cooldown starting at 180k. The
four-block predictor uses standard residuals. Full AttnRes attends to all
preceding sublayer outputs. DCA routes separate inputs to the query, key, and
value projections. Each router can select the original patch embedding, the
four most recent block updates, and the sum of older updates.
[DeepCrossAttention, section 3](https://proceedings.mlr.press/v267/heddes25a.html)

Inside an allocation, run either experiment directly.

```bash
uv run src/train.py experiment=best_rq_2_3/residuals/full_attnres
uv run src/train.py experiment=best_rq_2_3/residuals/dca
```

Submit both jobs on Jean Zay with the `YOUR_ACCOUNT` account.

```bash
for mode in full_attnres dca; do
    uv run slurm_scripts/submit.py "best_rq_2_3/residuals/${mode}" \
        --account YOUR_ACCOUNT --gpus 1 --time 20:00:00 --buffer-minutes 60 \
        --ffmpeg-module ffmpeg/8.1
done
```

### Whitening the final embeddings

BEST-RQ-2.3 fits two regularized PCA transforms after each completed cooldown,
or at the final step of a single-stage run. Calibration reads all 21,022
ten-second clips from the balanced AudioSet training split, including silent
clips. The default input is `data/AudioSet/balanced_train_soxrhq.h5`.
Use `whitening.data_path=...` to select its cluster location. The fitter accepts
the scaled 16 kHz conversion used in local evaluation and resamples original
32 kHz PCM when needed. Set `whitening.enabled=false` to skip calibration.

For the two ablations, use the weights in
`wsd_artifacts/final/target-000200000-fork-000180000-cooldown-000020000.safetensors`.
Single-stage runs write `checkpoints/last.safetensors`. The inference file
contains `whitening.{clip,frame}.{mean,projection}` alongside the encoder.
Each fit uses the unbiased covariance and a ridge of 0.1 times its mean
eigenvalue. The fit counts and ridge values are in the safetensors metadata.
Lightning checkpoints used for resuming training store the training state.

With the updated X-ARES checkout, pass the final checkpoint and its matching
Hydra config as usual. Native, single-phase, full-encoder extraction applies
the embedded transforms automatically and records results under the
`_whitened` suffix. HEAR and Hugging Face exports retain the transforms for
the `native_one_phase` extraction preset. Clip embeddings are mean-pooled
before applying the clip transform. Frame embeddings use the frame transform.
Both paths L2-normalize after projection.
