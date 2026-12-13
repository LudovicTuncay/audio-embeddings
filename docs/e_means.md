# E-means codebooks

The experiments in `best_rq_2_3/candidates/e_means/` extend the 2.3 candidate
control (`candidates/loops/baseline`): Muon and its AdamW fallback both at
`2e-4`, corrected cross-entropy, 200k training steps, and 128×4 log-mel patches.
The e-means recipes override the control's WSD schedule with 10k warmup steps
followed by cosine decay (final learning-rate ratio 0.001). They use batch size
256 with no gradient accumulation. The variants are `default` (8192 entries), `half` (4096), and `double`
(16384). Projection dimension stays at 16.

Fit the default codebook locally, from the repository root:

```bash
uv run scripts/train_codebook.py \
  experiment=best_rq_2_3/candidates/e_means/default
```

This collects up to 2 million projected AudioSet patches and fits spherical
e-means for three full shuffled epochs. It selects CUDA when available, otherwise
CPU. It writes
`artifacts/codebooks/audioset_best_128x512_128x4_e_means_8192_2m.pt`.
The saved artifact contains the projection, centroids, actual sample count,
seed, preprocessing metadata, and resolved clustering parameters. It is required
before starting model training; it is not generated automatically by `src/train.py`.

Then train the default-size model locally:

```bash
uv run src/train.py \
  experiment=best_rq_2_3/candidates/e_means/default
```

Replace `default` with `half` or `double` in **both** commands to fit and train
the other variants. Each size has a distinct artifact path and run-name prefix.
The fitting vocabulary and model vocabulary use the same config value.

Local runs expose `experiment_name` in the training config and in W&B's config.
W&B's display name defaults to this label, for example
`best-rq-2-3-candidate-e-means-8192-muon-cosine`. Vocabulary overrides update the
name automatically. Use `experiment_name=my-experiment` to change both the label
and the default W&B name, or `logger.wandb.name=my-run` for a separate run name.
Existing explicit names, including Slurm-generated names, take precedence.

The inherited dataset recipe expects `data/AudioSet/full_unbal_bal_train_wav.16000hz.h5`
and its existing CSV/evaluation files. To use the original 32 kHz training HDF5,
append `data.train_h5=full_unbal_bal_train_wav.h5` to both commands. For another
dataset directory, append `data.data_dir=/path/to/AudioSet` to both commands.
Local runs default to four data-loader workers; use `data.num_workers=...` to
adjust. Existing GPU training, batch-size, and compilation defaults are inherited
from the candidate control.

To train with an existing 25-epoch quality-sweep artifact, use the following
helper from the repository root. It starts a fresh model with cosine decay;
it does not resume the interrupted WSD run.

```bash
train_emeans() {
  local k="$1"
  uv run src/train.py \
    experiment=best_rq_2_3/candidates/e_means/default \
    model.vocab_size="$k" \
    model.quantizer.artifact_path="artifacts/codebooks/vocabulary_sweep/audioset_128x4_e_means_quality25_k${k}_seed21072023.pt" \
    data.train_h5=full_unbal_bal_train_wav.h5 \
    trainer=gpu trainer.devices=1 \
    experiment_batch_size=256 trainer.accumulate_grad_batches=1
}

train_emeans 8192
# Other sizes: train_emeans 4096, train_emeans 16384, train_emeans 65536
```

For a different artifact location, override `model.quantizer.artifact_path` in
both commands; `codebook_train.output_path` follows it. Overrides for fitting
include `codebook_train.e_means.num_epochs=5`,
`codebook_train.e_means.batch_size=8192`, and
`codebook_train.e_means.assignment_chunk_size=512`. The assignment chunk size
only controls distance-matrix memory; it does not change the logical EMA batch.

## Implementation and scope

`src/models/components/e_means.py` implements the
[e-means paper](https://arxiv.org/abs/2611.09501), Algorithm 1:

- Random initialization without replacement and fresh shuffling each epoch.
- EMA counts/means, equivalent to EMA counts/sums, with initial mass `1e-10`.
- Cosine step annealing with a 0.1 floor and automatic batch/step scaling from
  Table 2. Above 2M samples, the predicted batch size is divided by eight before
  rounding. Explicit batch and peak-step overrides are supported.
- Every five updates, split live donors sampled without replacement in proportion
  to their mass to revive clusters below 0.1 of mean mass. Split perturbation is
  BF16 epsilon, as specified in Appendix H. When there are more dead slots than
  live donors, revive at most one slot per donor in that check.
- Final means from assignments accumulated during the last epoch. Empty slots
  retain their current centroids. Partial batches are included.

The new flat experiments use the spherical adaptation: normalize centroids for
assignment and output while maintaining raw EMA statistics. This matches the
existing fitted quantizer's normalized projections and cosine assignments. The
standalone function also supports Euclidean fitting (`normalize_centroids=False`),
used for residual stages. Flat, stratified, and RVQ artifact fitting can select
`codebook_train.algorithm=e_means`; the historical default remains `kmeans`.

This implementation uses chunked exact FP32 PyTorch assignments. It does not use
the paper's custom GPU kernels or approximate search, and does not implement the
optional slow-EMA finalization. Runtime speedups and quality on these 16-dimensional
audio projections have not been benchmarked. The paper's scaling laws were fitted
on higher-dimensional embeddings, so they are a starting point here.
