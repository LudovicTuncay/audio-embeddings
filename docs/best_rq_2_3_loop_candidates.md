# BEST-RQ-2.3 candidates: shared encoder loops

Ten recipes isolate recurrent encoder processing at fixed training steps,
at an approximately matched model-compute budget by shortening training, and
at matched encoder-block compute by reducing shared depth. They retain BEST-RQ-2.2's masked-only fitted
codebook objective, hMLP stem, 80% masking, 768-dimensional encoder,
four-layer predictor, BF16, and global batch 256. They deliberately inherit
`best_rq_2_2/audioset_200k/default`, not the existing BEST-RQ-2.3 context-loss
experiments. The existing `BestRQ22Module` training path is reused.

All use Muon at LR `2e-4`, momentum 0.95, `match_rms_adamw`, and weight decay
0.05. Non-Muon parameters use fused AdamW at LR `2e-4` and weight decay 0.05.
Feedback Linear weights also go to Muon. All ten recipes use WSD: a fixed
10,000-step linear warmup, stable LR `2e-4`, and cosine cooldown over the last
10% of the target horizon to LR `2e-7`. Fixing warmup in absolute steps allows
the 150k and 200k versions of each method to reuse one stable trajectory.
Standalone runs start from the same seed; the paired launch overlay below
produces both results from shared checkpoints.

## Ten experiments

Prefix each name below with `best_rq_2_3/candidates/loops/`.

| Recipe | Encoder layers × passes | Steps | Trainable parameters | Model training FLOPs / baseline |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 12 × 1 | 200,000 | 120,763,776 | 1.0000 |
| `plain` | 12 × 2 | 200,000 | 120,763,776 | 1.3186 |
| `additive` | 12 × 2 | 200,000 | 121,353,600 | 1.3208 |
| `gated` | 12 × 2 | 200,000 | 121,943,424 | 1.3230 |
| `plain_compute` | 12 × 2 | 150,000 | 120,763,776 | 1.3186 |
| `additive_compute` | 12 × 2 | 150,000 | 121,353,600 | 1.3208 |
| `gated_compute` | 12 × 2 | 150,000 | 121,943,424 | 1.3230 |
| `plain_depth_compute` | 6 × 2 | 200,000 | 78,285,696 | 1.0000 |
| `additive_depth_compute` | 6 × 2 | 200,000 | 78,875,520 | 1.0022 |
| `gated_depth_compute` | 6 × 2 | 200,000 | 79,465,344 | 1.0044 |

The FLOP column is **per step**, not total-run compute. The three 150k recipes
use 98.89%, 99.06%, and 99.22% of the baseline's total counted model FLOPs.
The user-requested 150k round number is 0.8–1.1% below an exact match.

Only the full-depth plain loop is exactly parameter-matched to the baseline. Additive and
gated fusion add 589,824 (0.49%) and 1,179,648 (0.98%) parameters respectively.
The full-depth fixed-step comparison holds the encoder/predictor backbone and data exposure
constant while changing the method and its small fusion projections. It does
not establish a strict equal-parameter comparison for those projections; doing
that would require additional capacity controls beyond these ten recipes.

## Recurrence and supervision

Let `X` be the original visible hMLP embeddings and `E` the encoder, including
its existing final normalization. `H1 = E(X)` and:

- Plain: `H2 = E(H1)`.
- Additive: `H2 = E(RMSNorm(X + Wu(H1)))`.
- Gated: `H2 = E(RMSNorm(Wu(H1) * sigmoid(Wg(X))))`.

`Wu` and `Wg` are bias-free learned projections. Feedback RMSNorm has no affine
parameters and uses epsilon `1e-6`; the plain loop uses the already-normalized
encoder output directly. This normalization is part of the fusion method, not
an independently controlled ablation. Within a fixed encoder depth, common model parameters have identical
initial values across feedback variants at the same seed; initializing feedback weights
does not advance the RNG stream used by the predictor. Reducing encoder depth
changes parameter allocation and the downstream initialization RNG stream; the
six-layer and twelve-layer models are not promised identical predictor weights.

Weights are shared across passes, gradients flow through both passes, and the
same visible positions and original RoPE IDs are used throughout. No token
shift, new mask, target embedding, detached state, or sequence concatenation is
introduced. DropPath retains the existing behavior on each encoder evaluation.

There is **one predictor evaluation and one final-pass loss** per batch. With
128 total patches and 80% masking, both encoder passes have shape `[B, 26, 768]`.
The predictor sees 26 final visible states plus 102 mask tokens, in original
position order. Masked logits have shape `[B, 102, 8192]`. At inference the
encoder runs both passes over all tokens, returning `[B, 128, 768]` for the
standard ten-second input. The predictor is discarded.

Loop settings live in `model.net.encoder.num_passes` and `.feedback`, so the
native HEAR adapter reconstructs the recurrent encoder from the training config.
Keep the saved config alongside checkpoints; a plain-loop state dict alone
cannot distinguish one pass from two because its parameters are identical.

## Corrected cross-entropy and the historical baseline

Every recipe uses the hard-target correction in equation (6) of
[A Fix for Softmax and Cross-Entropy, v3](https://arxiv.org/html/2610.31642v3#S2):

`CE(z,t) = softplus(logsumexp(z[j] - z[t], j != t))`.

The target entry is excluded before reduction. Autodiff obtains the target
gradient from the negative sum of non-target contributions, avoiding subtraction
of one from a rounded probability. FP16/BF16 logits accumulate in FP32. This
implementation is for hard targets only; it does not implement the paper's
separate teacher-logit correction for soft-target distillation. Attention
softmax and the existing `1e-4` z-loss are unchanged.

The prior [Muon LR 2e-4 run](https://forge.coreweave.com/wandb/tuncay-ludovic/audio%20embeddings/runs/3lw9e6pi)
used ordinary cross-entropy and full-horizon cosine decay. It is a useful
historical reference, but reusing it as the only baseline would confound
recurrence with both the loss correction and the schedule change.
**Nine loop outcomes plus a fresh corrected-loss WSD baseline are recommended.**
The depth controls add three independent 200k runs to the original seven outcomes.

## Compute accounting

[Measured profile](data/loop_candidates_compute.json), collected on the local
RTX 4070 Ti SUPER with PyTorch 2.14.1, uses the real fitted-codebook loss and
backward on a ten-second synthetic waveform in BF16. Compilation is disabled
during counting to avoid counting compiler tracing as model execution.

The baseline costs 41.866 GFLOPs/sample for forward + backward; the variants
cost 55.203, 55.295, and 55.387 GFLOPs/sample. Exact matching would use:

`steps = floor(200000 * baseline_flops / candidate_flops)`.

This gives 151,679 / 151,427 / 151,176 steps, retained in the profile as
`ideal_matched_steps`. All three configured controls instead use **150,000**
steps. The profile's `matched_steps` and `matched_budget_ratio` describe that
rounded budget. These approximately match counted model FLOPs, not GPU-hours: optimizer work, uncounted
elementwise operations, data loading, validation, compilation, and checkpointing
are excluded. Parameter reuse does not remove activation-memory costs. The
shortened runs also see fewer examples and optimizer updates, as intended for
this compute-budget comparison. Recalibrate if changing masking, dimensions,
input resolution, predictor, batch geometry, or the number of passes.

Inference FLOPs/sample are 23.149G for the baseline and 45.496G / 45.647G /
45.798G for plain / additive / gated: approximately 1.97–1.98 times the baseline,
with the frontend computed once. Token count and representation width do not grow.

Reproduce the accounting locally (this profiles models; it does not train a run
or submit a cluster job):

```bash
uv run scripts/profile_loop_candidates.py --output /tmp/loop-candidates-compute.json
```

## Depth controls at 200k steps

The three `_depth_compute` recipes retain the complete 200k WSD schedule and
halve only `model.net.encoder.depth` from 12 to 6. Each of the six blocks is
reused on the second pass, so both baseline and candidate execute twelve blocks
per example. The four-layer predictor and frontend stay unchanged. These are
independent training runs; they cannot reuse a full-depth checkpoint.

The measured encoder forward + backward costs are **13.337 GFLOPs/sample** for
both the baseline and plain depth control, **13.429G** for additive, and
**13.521G** for gated. Thus encoder compute is respectively **1.0000×, 1.0069×,
and 1.0138×** baseline. Full-model training costs are 41.866G, 41.958G, and
42.050G: exactly matched counted FLOPs for plain, and approximately **0.22% /
0.44%** overhead for additive/gated. Projection overhead cannot be eliminated
by halving integer block counts alone; an extra final normalization and other
uncounted elementwise operations also remain.

This comparison holds steps, examples, width, and block evaluations fixed while
trading unique encoder capacity for recurrence. Encoder parameters fall from
84.957M to 42.479M / 43.069M / 43.658M. Total model parameters fall by about 35%,
since the frontend, predictor, and classification head are retained. The variants
are compute controls, not parameter controls.

Inference costs are 23.149G / 23.300G / 23.451G per ten-second example, versus
23.149G for the baseline. Output shape remains `[B, 128, 768]`. These are FLOP
measurements, not wall-clock benchmarks; existing timing measurements below
cover the twelve-layer variants only.

For these three experiments, use their standalone recipe without
`+loop_wsd=paired`: both budgets already use 200k steps. The original four
launches plus these three standalone launches produce **ten outcomes from seven
launches**. Start with `plain_depth_compute` alongside the baseline and paired
plain experiment, then add the feedback variants.

Local example and matching Slurm preview (no submission):

```bash
uv run src/train.py experiment=best_rq_2_3/candidates/loops/plain_depth_compute \
  experiment_batch_size=64 +trainer.accumulate_grad_batches=4 \
  experiment_num_workers=4

uv run slurm_scripts/submit.py best_rq_2_3/candidates/loops/plain_depth_compute \
  --gpus 1 --time 09:00:00 --dry-run
```

Substitute `additive_depth_compute` or `gated_depth_compute` for the other two.

## Measured local speed and H100 estimates

[Timing measurements](data/loop_candidates_timing.json), 2026-11-07: local RTX
4070 Ti SUPER, BF16, compiled model/loss, fused Muon plus AdamW, microbatch 64,
four accumulations (effective batch 256). Each method completed 15 warmup steps
and three 20-step timed windows with finite losses. The input was synthetic,
GPU-resident audio with 512 spectrogram frames; these are performance checks,
not model-quality measurements.

| Recipe | Local ms / optimizer step | Local projected hours | H100 estimated hours |
| --- | ---: | ---: | ---: |
| `baseline` | 267.7 | 14.9 | 5.1 |
| `plain` | 322.9 | 17.9 | 6.8 |
| `additive` | 321.3 | 17.9 | 6.8 |
| `gated` | 324.4 | 18.0 | 6.8 |
| `plain_compute` | 322.9 | 13.5 | 5.1 |
| `additive_compute` | 321.3 | 13.4 | 5.1 |
| `gated_compute` | 324.4 | 13.5 | 5.1 |

Local projections exclude data loading, validation, checkpointing, and Lightning
overhead; allow additional time for those in real training. Cold compilation and
warmup took approximately 1–4 minutes per benchmark, recorded separately. Peak
allocated GPU memory was 4.38 GiB for the baseline and 5.06–5.08 GiB for the loops,
excluding the desktop, CUDA context, reserved memory, and other processes.
The sub-1% timing differences among loop methods should not be interpreted as a
reliable speed ranking. The shorter recipes have identical step computations to
their 200k counterparts; their hours are obtained by changing the step count.
The short timing benchmark uses a constant optimizer LR without a scheduler.
Its measured per-step times are reused for WSD estimates, not presented as new
full-run WSD measurements.

H100 times are **estimates, not new measurements**. They multiply the recorded
18,465-second duration of the historical Muon LR 2e-4 run (one H100, batch 256,
200k steps) by each model-FLOP ratio and relative step count. That run includes
overhead and used ordinary CE; the corrected loss, compiler version, and kernel
efficiency can change the result. Use roughly 6–8 hours as a planning range for
the full loop runs and 4–6 hours for the baseline/matched-compute runs. The
9-hour Slurm previews below provide additional margin.

Local wall time increases by about 20–21%, while counted model FLOPs increase by
32%. Shared optimizer/frontend work and kernel efficiency explain why these
controls approximately match **model compute**, not elapsed time. Consequently,
shortened controls can finish sooner locally than the baseline.

Reproduce one local timing measurement (no Slurm submission):

```bash
uv run scripts/benchmark_torch_training.py \
  --experiment best_rq_2_3/candidates/loops/gated \
  --batch 64 --accumulate 4 --warmup 15 --steps 20 --repeats 3 \
  --output logs/loop-candidates/gated.json
```

Validation also covers float64 CE agreement, high-margin target gradients,
compiled CUDA loss, sparse position IDs, gradients through both passes, one
predictor call, common initialization, parameter counts, Muon routing,
checkpoint round-trips, native HEAR extraction, recipe composition, matched
budgets, and a Hydra CPU fast training/validation run. All seven Slurm commands
were checked in dry-run mode only. The WSD update additionally checks identical
pre-cooldown schedules, both branch budgets, and all four launch previews. A
small paired Hydra training run restored both stable checkpoints and exported
both final models successfully; no full training or cluster job was submitted.
The broader loop/WSD/all-experiment test run passed 257 tests; three unrelated
BEST-RQ-3 input recipes failed because their fitted codebook artifacts are absent
locally (`complex_mel_delta2`, `complex_mel_delta_delta2`, and `polar`). All seven
loop candidates and the WSD tests passed.

The depth-control update passed 44 focused loop tests, full-size CUDA BF16
forward/backward and inference profiling for all three new models, a two-step
Hydra training smoke test retaining six shared encoder blocks at reduced width,
and all three additional Slurm dry-runs. Formatting and lint checks passed.

## Paired WSD launches for the original seven outcomes

Use `+loop_wsd=paired` with `plain`, `additive`, or `gated` to activate the
existing multi-target WSD runner. This is a launch overlay, not an eighth
experiment. For each method it:

1. Warms up for 10k steps and follows the stable trajectory to 180k, saving full
   training-state checkpoints at 135k and 180k.
2. Restores the 135k checkpoint and cools down for 15k steps, producing the 150k
   compute-control model.
3. Restores the 180k checkpoint and cools down for 20k steps, producing the 200k
   fixed-step model.

The runner executes these stages sequentially on one GPU; they are not concurrent
GPU jobs. It restores optimizer state and constructs the appropriate cooldown
schedule for each branch. Both stable checkpoints are retained. Final artifacts
are written under `wsd_artifacts/final/`, with a summary in
`wsd_artifacts/summary.json` and effective stage configs under `wsd_targets/`.

The total executed work is `180k + 15k + 20k = 215k` steps rather than 350k for
two independent runs: approximately **39% less training work per pair**. Each
model's scientific budget still includes its own prefix (150k or 200k steps).
The 150k final model is not the raw 150k checkpoint of the longer stable run:
it has its own completed cooldown. The two outcomes share training history and
are not independent seed repetitions. Different methods cannot share a prefix.

Per paired job, the existing timings project approximately **19.2–19.4 hours
locally** or **7.3 hours on one H100**, before additional branching/checkpoint
overhead. The H100 estimate still uses the historical cosine-run anchor; WSD
model quality and complete-job timing have not been measured. This shared-prefix
use follows the [WSD schedule's intended branching design](https://openreview.net/pdf?id=m51BgoqvbP).

Start the fresh `baseline` first or alongside the **paired plain run**. Then run
paired `gated` and paired `additive`. This gives the same seven final experiments
from **four launches**. Evaluate every cooled-down output with the same frozen
encoder benchmark protocol and extraction preset.

Local paired training command:

```bash
uv run src/train.py experiment=best_rq_2_3/candidates/loops/plain +loop_wsd=paired \
  experiment_batch_size=64 +trainer.accumulate_grad_batches=4 \
  experiment_num_workers=4
```

Matching H100 preview (no submission):

```bash
uv run slurm_scripts/submit.py best_rq_2_3/candidates/loops/plain \
  +loop_wsd=paired --gpus 1 --time 10:00:00 --dry-run
```

Substitute `gated` or `additive` for the other pairs. Do not also launch the
corresponding `_compute` recipe unless intentionally repeating that experiment.
The baseline remains a standalone 200k WSD run.

## Standalone run commands

A separate pooled-SIGReg control is available as
`best_rq_2_3/candidates/sigreg/pooled`. It inherits `loops/baseline` at 200k
steps and adds `0.02 * SIGReg(mean(visible_encoder_tokens))`, with 256 random
directions, no projector, no CLS token, and no registers. The initial weight
0.02 is an experimental choice, not a calibrated optimum for BEST-RQ. It reuses
`BestRQ3CandidateModule` solely for its existing auxiliary-loss support; the
input channels, targets, network dimensions, corrected CE, and optimizer remain
the baseline's. DDP combines statistics across ranks; gradient accumulation is
rejected. This extra control is separate from the ten loop/depth recipes above.

Jean Zay commands for the baseline and its pooled-SIGReg counterpart (these
submit jobs; append `--dry-run` to preview):

```bash
uv run slurm_scripts/submit.py best_rq_2_3/candidates/loops/baseline \
  --gpus 1 --time 09:00:00
uv run slurm_scripts/submit.py best_rq_2_3/candidates/sigreg/pooled \
  --gpus 1 --time 09:00:00
```

All ten recipes remain independently runnable if shared-prefix execution is
not desired. These controls compare fixed data exposure and approximately fixed
model compute; WSD is held consistent across all ten.

Local training example (substitute any recipe name above):

```bash
uv run src/train.py experiment=best_rq_2_3/candidates/loops/plain \
  experiment_batch_size=64 +trainer.accumulate_grad_batches=4 \
  experiment_num_workers=4
```

Set the data directory/codebook artifact through the existing configuration or
environment. The inherited recipe expects the 16 kHz AudioSet HDF5 copy. If only
the original 32 kHz file exists, add `data.train_h5=full_unbal_bal_train_wav.h5`;
the inherited GPU-resampling path handles it. A local microbatch of 64 with four
accumulations keeps global batch 256, but hMLP BatchNorm statistics still differ
from an H100 microbatch of 256. Use the H100 recipe for the primary comparison.

Matching H100 submission preview, **not submission**:

```bash
uv run slurm_scripts/submit.py best_rq_2_3/candidates/loops/plain \
  --gpus 1 --time 09:00:00 --dry-run
```

To inspect all ten standalone launch scripts without submitting:

```bash
for variant in baseline plain plain_compute gated gated_compute additive additive_compute \
  plain_depth_compute additive_depth_compute gated_depth_compute; do
  uv run slurm_scripts/submit.py "best_rq_2_3/candidates/loops/$variant" \
    --gpus 1 --time 09:00:00 --dry-run
done
```
