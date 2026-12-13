# Audio Embeddings

[![BEST-RQ-2 paper: arXiv 2606.30700](https://img.shields.io/badge/arXiv-2606.30700-b31b1b.svg)](https://arxiv.org/abs/2606.30700)

Self-supervised audio representation learning with PyTorch Lightning and Hydra.
This repository contains Audio-JEPA, BEST-RQ, and the BEST-RQ-2 model family,
with training recipes in [`configs/experiment/`](configs/experiment/).

## Hugging Face loading and fine-tuning

**BEST-RQ-2.3** includes separate whitening transforms for frame and clip embeddings.
Choose a checkpoint by encoder size and training budget.

| Encoder | Embedding dimensions | Training recipe |
| --- | ---: | --- |
| [ViT-T · 2M](https://huggingface.co/ltuncay/BEST-RQ-2.3-tiny-2M-whitened) | 192 | [ViT-T](configs/experiment/best_rq_2_3/scaling/multi_target_vit_t.yaml) |
| [ViT-S · 2M](https://huggingface.co/ltuncay/BEST-RQ-2.3-small-2M-whitened) | 384 | [ViT-S](configs/experiment/best_rq_2_3/scaling/multi_target_vit_s.yaml) |
| [ViT-M · 2M](https://huggingface.co/ltuncay/BEST-RQ-2.3-medium-2M-whitened) | 512 | [ViT-M](configs/experiment/best_rq_2_3/scaling/multi_target_vit_m.yaml) |
| [ViT-B · 200k](https://huggingface.co/ltuncay/BEST-RQ-2.3-base-200k-whitened) | 768 | [ViT-B](configs/experiment/best_rq_2_3/scaling/multi_target_vit_b.yaml) |
| [ViT-B · 2M](https://huggingface.co/ltuncay/BEST-RQ-2.3-base-2M-whitened) | 768 | [ViT-B](configs/experiment/best_rq_2_3/scaling/multi_target_vit_b.yaml) |
| [ViT-L · 2M](https://huggingface.co/ltuncay/BEST-RQ-2.3-large-2M-whitened) | 1024 | [ViT-L](configs/experiment/best_rq_2_3/scaling/multi_target_vit_l.yaml) |

Earlier releases include [BEST-RQ-2.2-base-2M](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M),
[BEST-RQ-2.2-base](https://huggingface.co/ltuncay/BEST-RQ-2.2-base),
[BEST-RQ-2.1-base](https://huggingface.co/ltuncay/BEST-RQ-2.1-base),
[BEST-RQ-2](https://huggingface.co/ltuncay/BEST-RQ-2),
[BEST-RQ-ViT](https://huggingface.co/ltuncay/BEST-RQ-ViT), or
[Audio-JEPA-base](https://huggingface.co/ltuncay/Audio-JEPA-base) encoders (AudioSet, MIT). Browse the
[BEST-RQ-2 family collection](https://huggingface.co/collections/ltuncay/best-rq-2-family-6aad761396dfe31da48ff91a).

Load a pretrained encoder directly with Transformers, without cloning or
installing this repository. Install the runtime dependencies first:

```bash
pip install "torch>=2.9.1" "torchaudio>=2.9.1" "timm>=0.9" "einops>=0.7" "transformers>=4.57,<6"
```

Use matching PyTorch and torchaudio versions. This example loads the
whitened BEST-RQ-2.3 ViT-B trained for two million steps.

```python
import torch
from transformers import AutoFeatureExtractor, AutoModel

model_name = "ltuncay/BEST-RQ-2.3-base-2M-whitened"
processor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval()
output_dim = model.config.encoder_kwargs["embed_dim"]  # 768

# Replace with your mono waveform, resampled to 16 kHz.
audio = torch.zeros(16000)
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
with torch.inference_mode():
    outputs = model(**inputs)

clip_embeddings = outputs.pooler_output        # [batch, 768]
frame_embeddings = outputs.last_hidden_state  # [batch, frames, 768]
```

Change `model_name` to any of the repositories linked above. They share this
API and expect mono 16 kHz audio. The feature extractor pads inputs but does not
resample them. Custom model code requires `trust_remote_code=True`; `revision` is
optional, and a full commit hash can be supplied to both loaders for reproducibility.

The encoders support downstream fine-tuning with `model.train()` and a task head.
See the [Hugging Face guide](docs/huggingface.md) for fine-tuning, variable-length
batches, mock exports, and exporting existing `.safetensors`/`.ckpt` checkpoints
or W&B runs using `--wandb-run "entity/project/run_id"`. Self-supervised pretraining
and Lightning checkpoint recovery retain their existing Hydra/Lightning workflow.

## X-ARES results

Scores on [X-ARES](https://arxiv.org/abs/2505.16369) (0–100, higher is better).
Audio-JEPA, BEST-RQ (Conformer), BEST-RQ (ViT), and the original BEST-RQ-2
variants below use the **same AudioSet split for 200,000 steps**.
**BEST-RQ-2.2 (2M)** uses **2,000,000 steps**, with batch size 128 per GPU
on two GPUs (effective batch 256). The pretrained baselines are shown for comparison.

| Model | Speech | Music | Environment | Global Mean | Mean of Means | Training recipe |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| data2vec | 50.62 | 23.24 | 15.41 | 37.83 | 29.76 | Pretrained baseline |
| wav2vec 2.0 | 41.79 | 34.94 | 29.52 | 37.84 | 35.42 | Pretrained baseline |
| Whisper | 49.19 | 38.67 | 28.61 | 42.75 | 38.82 | Pretrained baseline |
| Audio-JEPA | 29.64 | 44.27 | 25.61 | 31.18 | 33.17 | [audio_jepa/audioset/default.yaml](configs/experiment/audio_jepa/audioset/default.yaml) |
| BEST-RQ (Conformer) | 40.43 | 35.58 | 30.81 | 37.43 | 35.60 | Separate codebase (recipe unavailable) |
| BEST-RQ (ViT) | 32.87 | 41.62 | 34.50 | 34.88 | 36.33 | [best_rq/audioset/default.yaml](configs/experiment/best_rq/audioset/default.yaml) |
| BEST-RQ-2 (Interspeech 2026) | 38.49 | 54.40 | 46.39 | 43.21 | 46.43 | [best_rq_2/default.yaml](configs/experiment/best_rq_2/default.yaml) |
| BEST-RQ-2.1 | 52.60 | 62.23 | 53.38 | 54.59 | 56.07 | [best_rq_2_1/masking/80.yaml](configs/experiment/best_rq_2_1/masking/80.yaml) |
| BEST-RQ-2.2 | 53.78 | 63.90 | 55.71 | 56.11 | 57.80 | [best_rq_2_2/masking/80.yaml](configs/experiment/best_rq_2_2/masking/80.yaml) |
| BEST-RQ-2.2 (2M) | 58.62 | 65.74 | 61.80 | 58.77 | 62.05 | [ViT-B recipe + 2M overrides](#best-rq-22-2m-training) |
| BEST-RQ-2.2 (2M, overlap50) | 60.87 | 65.78 | 65.90 | 61.13 | 64.18 | [ViT-B recipe + 2M overrides](#best-rq-22-2m-training) |
| BEST-RQ-2.3 (ViT-B, 200k, whitened) | 72.92 | 67.91 | 68.99 | 70.08 | 69.94 | [ViT-B](configs/experiment/best_rq_2_3/scaling/multi_target_vit_b.yaml) |
| BEST-RQ-2.3 (ViT-B, 2M, whitened) | 75.21 | 68.63 | 69.38 | 71.69 | 71.07 | [ViT-B](configs/experiment/best_rq_2_3/scaling/multi_target_vit_b.yaml) |
| BEST-RQ-2.3 (ViT-L, 2M, whitened) | **77.41** | **69.29** | **70.74** | **73.51** | **72.48** | [ViT-L](configs/experiment/best_rq_2_3/scaling/multi_target_vit_l.yaml) |

Global Mean averages all benchmark task scores. Mean of Means gives equal
weight to the Speech, Music, and Environment category means.

The two BEST-RQ-2.2 2M rows report the same training checkpoint with different extraction
settings: [original evaluation](https://wandb.ai/tuncay-ludovic/X-ARES/runs/cw0rrt7o)
and [50% overlapping windows](https://wandb.ai/tuncay-ludovic/X-ARES/runs/a7a3fy9z).
BEST-RQ-2.3 uses non-overlapping windows and whitened embeddings.
These five rows use the **Combined** metric with equal weight for the linear-probe
and k-NN aggregates, excluding unavailable tasks separately for each method.
The earlier rows retain previously reported scores. Extraction and evaluation
settings differ across runs, so this is not a controlled training-duration ablation.

**X-ARES k-NN normalization bug.** The [upstream implementation](https://github.com/jimbozhang/xares/blob/4434d00f64f532a431f6719e0b804fe3b436af1c/src/xares/trainer.py#L266)
transposes the training embeddings before L2 normalization. With shape
`[features, clips]`, `dim=1` normalizes across clips. To compute cosine
similarities, normalize each clip across its features **before** transposing.
Replace line 266 in `src/xares/trainer.py` with this line:

```python
self.train_features = normalize(train_features.to(self.device), dim=1, p=2).T
```

Audio-JEPA scores come from W&B run
[`jp6l70l6`](https://wandb.ai/tuncay-ludovic/audio%20embeddings/runs/jp6l70l6).
Its saved `audio_jepa/baseline` configuration matches the current
[`audio_jepa/audioset/default.yaml`](configs/experiment/audio_jepa/audioset/default.yaml)
recipe. This is the 16 kHz, 200,000-step run exported as Audio-JEPA-base,
not an exact reproduction of the ICME run, which used 32 kHz audio and
100,000 training steps. This newer checkpoint performs better;
the Audio-JEPA row above refers to this run. The original
ICME checkpoint remains at
[`ltuncay/Audio-JEPA`](https://huggingface.co/ltuncay/Audio-JEPA).

## HEAR results

Scores on [HEAR](https://arxiv.org/abs/2203.03022) (0–100, higher is better).
Project results use `overlap50_two_phase` W&B evaluations.
The original challenge baselines use published leaderboard task scores.

<!-- hear-summary:start -->

| Model | Speech | Music | Environment | Global Mean | Mean of Means | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| wav2vec2 | 60.63 (60.63) | 68.65 (68.65) | 60.35 (48.28) | 64.13 (60.76) | 63.21 (59.19) | 18/19 |
| CREPE | 24.43 | 79.93 | 48.40 | 54.11 | 50.92 | 19/19 |
| OpenL3 | 50.73 | 75.42 | 71.67 | 66.63 | 65.94 | 19/19 |
| Audio-JEPA | 36.53 | 74.20 | 51.85 | 56.42 | 54.19 | 19/19 |
| BEST-RQ-2 | 50.74 | 79.46 | 69.21 | 67.69 | 66.47 | 19/19 |
| BEST-RQ-2.1 | 64.74 | 86.47 | 70.83 | 75.50 | 74.02 | 19/19 |
| BEST-RQ-2.2 | 65.76 | 85.13 | 76.19 | 76.66 | 75.69 | 19/19 |
| BEST-RQ-2.2 (2M) | 70.18 | 85.38 | 81.82 | 79.64 | 79.13 | 19/19 |

<!-- hear-summary:end -->

Incomplete baseline rows show **supported-task mean (all-task mean)**, with
missing tasks assigned **zero** in parentheses. Global Mean weights tasks
equally; Mean of Means weights the three domains equally.
All five project evaluations cover all 19 tasks. BEST-RQ-2.2 (2M) uses
2,000,000 training steps; the other project rows use 200,000 steps.
The [2M evaluation](https://wandb.ai/tuncay-ludovic/HEAR/runs/hear-v2-aa56c55deb6099f6) matches the released checkpoint hash.
Historical baselines and project runs may use different probing/extraction settings.

See the [HEAR tutorial](docs/hear_quickstart.md) to evaluate a local checkpoint
or W&B training run, and the [full HEAR comparison](docs/hear_results.md) for
all 34 leaderboard models, parameter counts, coverage, recipes, and sources.

## Models

**BEST-RQ (Conformer)** predicts frozen random-projection quantizer targets
from masked audio features using a Conformer encoder. It is the original
BEST-RQ architecture used as a baseline here.

**BEST-RQ (ViT)** replaces the Conformer with a Vision Transformer operating
on spectrogram patches. A single encoder processes the masked sequence and
predicts the discrete targets, without a separate predictor.

**BEST-RQ-2** separates contextualization from prediction. A ViT encoder
processes only visible spectrogram patches, then a lightweight predictor
predicts the frozen random-projection targets of masked patches. The
Interspeech 2026 recipe uses sinusoidal positional encodings (`sincos`) in
both modules. The predictor is discarded for downstream inference.

**BEST-RQ-2.1** adds temporal RoPE and a modern Transformer architecture:
RMSNorm, SwiGLU, QK normalization, and bias-free projections and MLPs. It uses
an auxiliary z-loss, a frozen codebook fitted with K-means (8,192 centroids),
and an 80% masking ratio. The spectrogram grows from 128 × 256 to 128 × 512,
with 128 × 4 strip patches replacing 16 × 16 patches, retaining 128 tokens.

**BEST-RQ-2.2** keeps the BEST-RQ-2.1 recipe and 80% masking, trains with
bfloat16 mixed precision (`bf16-mixed`), and replaces the linear patch
projection with a hierarchical MLP (hMLP) stem. The stem uses one 4 × 4 stage
followed by five 2 × 1 stages to embed each 128 × 4 strip.

**Audio-JEPA** predicts latent representations of masked spectrogram patches
with an encoder–predictor architecture. **RQA-JEPA** combines this objective
with BEST-RQ targets and motivated BEST-RQ-2.

**BEST-RQ-2.3** samples each training example independently. On average,
a batch contains **80% YT-Temporal-1B (YT-1B) and 20% AudioSet**.
The encoder sees the unmasked 20% of spectrogram patches. The predictor
learns codes for masked patches only, using an 8,192-entry spherical e-means
codebook fitted on AudioSet, corrected cross-entropy and a z-loss penalty.

The [scaling runs](docs/best_rq_2_3_scaling.md) use Muon with AdamW, an effective
batch of 256 and 5,000 warmup steps. Each checkpoint branches from the shared
training run for a cosine cooldown over the final 10% of its step budget.

After training, we fit separate whitening transforms to frame embeddings and
mean-pooled clip embeddings on the balanced AudioSet training split. The released
models apply both automatically with `native_one_phase`. Use `pooler_output` for
clip features because averaging whitened frames gives a different result.

**BEST-RQ-3** explores a learnable front end for target generation.

Separate [BEST-RQ-2.3 loop candidates](docs/best_rq_2_3_loop_candidates.md)
compare plain, additive, and gated encoder recurrence at 200k steps and 150k
approximately matched-FLOP budgets, plus six-layer, two-pass controls at 200k
steps. All use Muon LR `2e-4`, WSD, and corrected hard-target cross-entropy.
These ten recipes retain the BEST-RQ-2.2 masked-only
objective; paired WSD launches share training prefixes to produce both budgets.

### BEST-RQ-2.2 2M training

The [released 2M model](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M)
uses [the ViT-B recipe](configs/experiment/best_rq_2_2/scaling/vit_b.yaml) with
`trainer.max_steps=2000000`, `experiment_batch_size=128`, `trainer.devices=2`,
`trainer.strategy=ddp`, and `trainer.sync_batchnorm=true`.
The saved checkpoint verifies 2,000,000 optimizer steps. The source is
[W&B run `sq96rg53`](https://wandb.ai/tuncay-ludovic/audio%20embeddings/runs/sq96rg53).
[Evaluation scores and provenance](docs/data/best_rq_2_2_2m_results.json) include
both X-ARES extraction settings and all 19 HEAR task results.

## Setup and training

Requires Python ≥3.12 and `uv`.

```bash
uv sync
```

Choose a recipe from the table and omit its `.yaml` extension:

```bash
uv run src/train.py experiment=best_rq_2_2/masking/80 experiment_num_workers=4
```

The Slurm submission script is designed for the **Jean Zay compute cluster**
and may need to be adapted to your own Slurm configuration. Preview a job
with the command below, then remove `--dry-run` to submit:

```bash
uv run slurm_scripts/submit.py best_rq_2_2/masking/80 --gpus 1 --time 20:00:00 --dry-run
```

Set your Slurm account with `--account` or `SLURM_ACCOUNT`. For the standalone
`.slurm` scripts, pass `sbatch --account=<your-account>` and set the dataset
paths through the environment variables documented in each script.

Set `paths.data_dir` to your dataset root. AudioSet recipes use
`AudioSet/full_unbal_bal_train_wav.h5` for training and `AudioSet/eval_soxrhq.h5`
for evaluation, with the CSV manifests specified in
[`configs/data/audioset.yaml`](configs/data/audioset.yaml). BEST-RQ-2.1 and
BEST-RQ-2.2 also require a fitted codebook, selected via
`BEST_RQ2_KMEANS_ARTIFACT` or `model.quantizer.artifact_path`.
BEST-RQ-2.3 uses the bundled e-means codebook, [YT-1B shards](docs/yt1b_training.md)
and `AudioSet/balanced_train_soxrhq.h5` for whitening.

AudioSet loading supports both legacy 32 kHz int16 and pre-resampled 16 kHz
int16 HDF5 files, including per-clip scales that preserve resampling peaks.
See [AudioSet storage and verified conversion](docs/audioset-storage.txt) for the
format, disk requirements, and resumable conversion commands.

For four-GPU worker benchmarks, compilation options, and logging cadence, see
the [training performance guide](docs/training_performance.md).

### Review Slurm logs and sync W&B runs

```bash
uv run scripts/review_slurm_logs.sh
uv run scripts/review_slurm_logs.sh --since 24h --dry-run
uv run scripts/review_slurm_logs.sh --include-synced
```

The review shows each job's status, log location, and W&B sync target. Choose
`s` to sync, `n` or Enter to defer, or `v` to move the log into `logs/slurm/never/`.
Choose `q` to cancel the review before any uploads or file moves. Decisions are
applied after the review; `--dry-run` previews everything without prompting or
changing files. Colors are automatic in terminals and respect `NO_COLOR`.

Selected runs are synced with W&B's `--include-synced` option, so stale `.synced`
markers from older clients cannot silently skip the upload. If a previous review
already moved logs into `logs/slurm/synced/` without uploading their runs, use the
review script's `--include-synced` option to select those logs again. WSD stable
and cooldown runs are grouped under one decision, with their Hydra snapshots
included. Failed uploads keep the log in place and return a nonzero exit status.
Logs without a sync command are reported separately; they may still be running.

## Development

Training recipes and model settings live in [`configs/`](configs/). Model
implementations are in [`src/models/`](src/models/), data loading is in
[`src/data/`](src/data/), and tests are in [`tests/`](tests/).

Install the development dependencies, then run the tests and formatting checks:

```bash
uv sync --group dev
uv run --group dev pytest
uv run pre-commit run --all-files
```

## Citations

If you use Audio-JEPA, please cite:

```bibtex
@inproceedings{tuncay2025audio,
  title={Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning},
  author={Tuncay, Ludovic and Labb{\'e}, Etienne and Benetos, Emmanouil and Pellegrini, Thomas},
  booktitle={ICME 2025},
  year={2025}
}
```

If you use BEST-RQ-2 or one of its variants, please cite:

```bibtex
@inproceedings{tuncay2026best,
  title={BEST-RQ-2: Contextualize-Then-Predict, a Two-Step Approach for Self-Supervised Audio Representations},
  author={Tuncay, Ludovic K and Labb{\'e}, Etienne and Pellegrini, Thomas},
  booktitle={Interspeech 2026},
  year={2026}
}
```

## License

MIT for the main repository. See `LICENSE`.

Vendored third-party code notices live in `THIRD_PARTY_LICENSES.md` and `licenses/APACHE-2.0-LIGHTNING.txt`.
