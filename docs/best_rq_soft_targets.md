# Soft and hybrid BEST-RQ-2 targets

All BEST-RQ-2 variants (2, 2.1, 2.2 and 2.3) accept `model.target_loss`:

```yaml
target_loss:
  mode: hard  # hard | soft | hybrid
  tau: 0.1
  alpha: 0.5
```

`hard` is the default. Existing experiments still call the original quantizer
and integer-label criterion. No parameter or buffer was added to model state,
and checkpoints without `target_loss` load in hard mode. Inference is unchanged.
Changing objectives when resuming a run changes its training recipe; start fresh
for the comparisons below.

For an uncorrupted spectrogram patch, let `z = normalize(x @ P)` and let `c[k]`
be a codeword. The probability target is

```text
q[k] = softmax(-||z - c[k]||² / (2*tau))
soft:   target = q
hybrid: target = (1-alpha)*one_hot(nearest_code) + alpha*q
loss = -sum_k target[k] * log_softmax(student_logits)[k]
```

For flat random/fitted codebooks, vectors are normalized, so `softmax(z @ CB.T / tau)`
is equivalent. `alpha=0` gives the hard-label objective mathematically, and
`alpha=1` gives the soft objective. Student logits are not temperature-scaled;
there is no distillation `tau²` multiplier. `tau` controls only target softness.

Targets are detached and computed in FP32, including during mixed precision.
The existing z-loss, masking, RVQ stage reduction and optional 2.3 context weighting
continue to apply. Soft/hybrid modes require `CrossEntropyLoss`, zero label
smoothing, and a negative `ignore_index` (there are no ignored probability rows).
Class weights and the criterion's reduction follow PyTorch probability-target
semantics; with class weights, the mean differs from integer-label CE's weighted
normalization. Existing hard-mode criterion behavior is preserved.

Stratified quantizers distribute probability only within the patch's original
energy bin. Residual quantizers use negative squared Euclidean distances at each
stage, including centroid norms, and subtract the hard nearest codeword before
the next stage. This preserves residual stage meanings and supports unequal
vocabulary sizes. These are fixed-codebook targets; no EMA teacher is introduced.

The loss follows [PyTorch probability-target cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
The choice to supervise visible patches is inspired by [TIPSv2 iBOT++](https://arxiv.org/html/2604.12012v1#S3.SS3);
its EMA teacher targets are different from these codebook targets.

## What the experiments compare

| Experiment | Patches contributing | Targets |
| --- | --- | --- |
| `best_rq_2_2/precision/bf16` | Masked | Hard baseline |
| `best_rq_2_2/objective/soft` | Masked | Soft |
| `best_rq_2_2/objective/hybrid` | Masked | Hybrid |
| `best_rq_2_3/objective/all_tokens` | All, uniformly weighted | Hard baseline |
| `best_rq_2_3/objective/soft` | All, uniformly weighted | Soft |
| `best_rq_2_3/objective/hybrid` | All, uniformly weighted | Hybrid |

All six inherit the same fitted codebook, 80% mask ratio, hMLP encoder/predictor
recipe, BF16 precision and 200k-step schedule. The existing
`best_rq_2_3/default` instead uses distance-weighted visible loss with a warm-up;
it is unchanged. The new 2.3 configs explicitly inherit `objective/all_tokens`
to isolate the change in supervised positions.

## Four initial experiments

Run from the project root on a training machine with the AudioSet files and
fitted codebook available. `BEST_RQ2_KMEANS_ARTIFACT` can select the same artifact
for every run. Direct execution also needs `SLURM_CPUS_PER_TASK` set (for example
`export SLURM_CPUS_PER_TASK=8`) because the inherited data config uses it.

Direct training commands (run separately):

```bash
uv run src/train.py experiment=best_rq_2_2/objective/soft model.target_loss.tau=0.1
uv run src/train.py experiment=best_rq_2_2/objective/hybrid model.target_loss.tau=0.1 model.target_loss.alpha=0.5
uv run src/train.py experiment=best_rq_2_3/objective/soft model.target_loss.tau=0.1
uv run src/train.py experiment=best_rq_2_3/objective/hybrid model.target_loss.tau=0.1 model.target_loss.alpha=0.5
```

Matching Slurm commands (remove `--dry-run` to submit):

```bash
uv run slurm_scripts/submit.py best_rq_2_2/objective/soft --gpus 1 --time 20:00:00 model.target_loss.tau=0.1 --dry-run
uv run slurm_scripts/submit.py best_rq_2_2/objective/hybrid --gpus 1 --time 20:00:00 model.target_loss.tau=0.1 model.target_loss.alpha=0.5 --dry-run
uv run slurm_scripts/submit.py best_rq_2_3/objective/soft --gpus 1 --time 20:00:00 model.target_loss.tau=0.1 --dry-run
uv run slurm_scripts/submit.py best_rq_2_3/objective/hybrid --gpus 1 --time 20:00:00 model.target_loss.tau=0.1 model.target_loss.alpha=0.5 --dry-run
```

The submission helper adds the mode, tau and (for hybrid) alpha to run names,
including values overridden on the command line. For example, `hybrid-tau0p05_alpha0p25`.
The 20-hour allocation is a starting resource request, not a measured completion
estimate. Keep training steps matched if jobs reach their wall-time limits.

## Recommended sequential search

1. Establish hard baselines for 2.2 and uniform-all-patch 2.3, or reuse runs with
   exactly matching data, codebook, seed, steps and effective batch size.
2. Start with 2.2 soft at `tau=0.1`. Inspect target diagnostics immediately;
   there is no need to finish a long run to discover nearly uniform targets.
   Try `tau=0.05` and `0.2` as a small initial bracket. If all are diffuse, move
   down (for example `0.02`); if all are nearly one-hot, move up. These numbers
   are starting hypotheses, not established optima for this codebook.
3. At the most promising tau, run 2.2 hybrid with `alpha=0.5`. If hard remains
   strongest, try `alpha=0.25`; if soft is strongest, try `alpha=0.75`. Do not
   repeat alpha endpoints: they reproduce the hard/soft objectives. A weak soft
   run does not rule out a useful hybrid result.
4. Transfer the selected tau and alpha to the two 2.3 configs. Compare each
   against the 2.3 hard baseline as well as its 2.2 counterpart. Test a neighboring
   tau or alpha in 2.3 if the ranking changes; the best setting can depend on
   whether visible patches contribute.
5. Repeat the winner and its matched hard baseline with additional seeds before
   committing a larger budget. Treat the existing distance-weighted 2.3 recipe
   as a subsequent, separate ablation.

For the hard baselines:

```bash
uv run src/train.py experiment=best_rq_2_2/precision/bf16
uv run src/train.py experiment=best_rq_2_3/objective/all_tokens

uv run slurm_scripts/submit.py best_rq_2_2/precision/bf16 --gpus 1 --time 20:00:00 --dry-run
uv run slurm_scripts/submit.py best_rq_2_3/objective/all_tokens --gpus 1 --time 20:00:00 --dry-run
```

To screen the extra temperatures, run the following two candidates after the
initial `tau=0.1` result, when the diagnostics justify the bracket:

```bash
for rq_tau in 0.05 0.2; do
  uv run src/train.py experiment=best_rq_2_2/objective/soft model.target_loss.tau="$rq_tau"
done
```

Matching Slurm loop:

```bash
for rq_tau in 0.05 0.2; do
  uv run slurm_scripts/submit.py best_rq_2_2/objective/soft --gpus 1 --time 20:00:00 model.target_loss.tau="$rq_tau" --dry-run
done
```

Change `model.target_loss.tau` and `model.target_loss.alpha` in the four initial
commands to the values chosen by the earlier runs. Keep the full training
schedule fixed when comparing early checkpoints; shortening `trainer.max_steps`
also changes the learning-rate schedule.

## Interpreting results and cost

`train/target_entropy`, `val/target_entropy`, and `target_top1_probability` report
the effective target after hybrid mixing. Entropy is in nats, averaged over
patches and then RVQ stages where applicable. `exp(entropy)` indicates the
geometric-mean effective number of classes. For a flat vocabulary of size K,
entropy near `log(K)` and top-1 probability near `1/K` indicate diffuse targets;
entropy near zero and top-1 near one indicate targets close to hard labels.
For stratified targets, use the active bin's vocabulary size as the reference.
Hybrid top-1 mass is necessarily at least `1-alpha`.

Select winners using the same downstream embedding evaluation (for example the
existing HEAR protocol) at matching steps. Raw CE is not comparable across tau
or alpha because the target entropy changes; 2.2 and 2.3 also supervise different
positions. Even entropy-subtracted KL measures fit to different target tasks,
so it is not a replacement for a common downstream metric.

Probability targets use FP32 storage proportional to B*N*K per head, whereas hard
labels need only B*N indices. As an illustration, B=256, N=128 and K=8192 require
1 GiB for one target probability tensor, before temporary scores and logits.
All-patch supervision increases the classified positions from roughly 80% to
100% for these recipes. Profile memory/throughput first. If a smaller batch is
needed, keep the effective batch size consistent across the compared runs.

## Compiler recompile-limit warnings

`GLOBAL_STATE changed: grad_mode` means that the latest call did not match a
compiled graph's gradient-mode guard. It commonly appears when moving between
gradient-enabled training, no-grad evaluation and Lightning inference-mode
validation. It names only the last failed guard; the earlier variants can also
come from batch/token shapes, module mode and RoPE cache initialization.
After the recompile limit is exhausted, PyTorch falls back to eager execution
for the affected function. This is primarily a performance warning.

The shared compile helper now compiles only calls with both `training=True` and
gradients enabled. Validation, inference and no-grad teacher calls run eagerly.
Training compilation uses `dynamic=True` to accommodate varying batch and token
counts. The module identity, hooks, checkpoint keys and deepcopy behavior are
preserved. No recompile limit is increased, and the loss is unchanged. Validation
may run slower than a successfully compiled validation graph, but it no longer
adds those mode variants to the compilation cache.

Restart the process with the updated code, resuming a checkpoint if necessary;
an already-running job retains its previous compiled dispatch. If warnings remain,
set `TORCH_LOGS=recompiles` in the environment before using the training or Slurm
commands above and inspect the full series of guard failures. Dynamic shapes do
not eliminate every possible specialization (for example size-one dimensions or
Python control-flow changes). `model.compile=false` remains an eager fallback.
See [PyTorch compiler troubleshooting](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html).
