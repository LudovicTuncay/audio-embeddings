# Audio Embeddings

Self-supervised audio representation learning with PyTorch Lightning and Hydra.
This repository contains Audio-JEPA, BEST-RQ, and the BEST-RQ-2 model family,
with training recipes in [`configs/experiment/`](configs/experiment/).

## X-ARES results

Scores on [X-ARES](https://arxiv.org/abs/2505.16369) (0–100, higher is better).
BEST-RQ (Conformer), BEST-RQ (ViT),
and all BEST-RQ-2 variants reported below are trained on the **same AudioSet
split for 200,000 steps**. The pretrained baselines are shown for comparison.

| Model | Speech | Music | Environment | Global Mean | Mean of Means | Training recipe |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| data2vec | 50.62 | 23.24 | 15.41 | 37.83 | 29.76 | Pretrained baseline |
| wav2vec 2.0 | 41.79 | 34.94 | 29.52 | 37.84 | 35.42 | Pretrained baseline |
| Whisper | 49.19 | 38.67 | 28.61 | 42.75 | 38.82 | Pretrained baseline |
| BEST-RQ (Conformer) | 40.43 | 35.58 | 30.81 | 37.43 | 35.60 | Separate codebase (recipe unavailable) |
| BEST-RQ (ViT) | 32.87 | 41.62 | 34.50 | 34.88 | 36.33 | [best_rq/audioset/default.yaml](configs/experiment/best_rq/audioset/default.yaml) |
| BEST-RQ-2 (Interspeech 2026) | 38.49 | 54.40 | 46.39 | 43.21 | 46.43 | [best_rq_2/default.yaml](configs/experiment/best_rq_2/default.yaml) |
| BEST-RQ-2.1 | 52.60 | 62.23 | 53.38 | 54.59 | 56.07 | [best_rq_2_1/masking/80.yaml](configs/experiment/best_rq_2_1/masking/80.yaml) |
| BEST-RQ-2.2 | **53.78** | **63.90** | **55.71** | **56.11** | **57.80** | [best_rq_2_2/masking/80.yaml](configs/experiment/best_rq_2_2/masking/80.yaml) |

Global Mean averages all benchmark task scores. Mean of Means gives equal
weight to the Speech, Music, and Environment category means.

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

**BEST-RQ-2.3** adds supervision on visible context tokens, while **BEST-RQ-3**
explores a learnable front end for target generation. Both are **work in
progress** and have not improved on BEST-RQ-2.2's X-ARES results so far.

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
