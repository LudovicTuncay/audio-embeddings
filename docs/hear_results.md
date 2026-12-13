# HEAR results and submitted models

Scores use **0–100, higher is better**. They are arithmetic means of each
task's primary score, grouped using this repository's
[task registry](../src/hear/registry.py). They are not the standardized,
winsorized scores used for the challenge paper's heatmaps, nor an official
HEAR overall ranking. The [HEAR paper](https://arxiv.org/abs/2203.03022)
describes the tasks, original baselines, submissions, and evaluation protocol.

## Project models and the three original baselines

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

For incomplete entries, every score is **supported-task mean (all-task mean)**.
The parenthesized value assigns **zero** to each missing task. Complete entries
show a single value. Missing leaderboard scores are treated as unsupported for
this reporting convention; they do not establish architectural inability.

The four original project rows report W&B evaluations of AudioSet models trained for
200,000 steps with `overlap50_two_phase` extraction, scaled by 100.
**All five runs, including the 2M model, cover all 19 tasks**, so their supported-only and all-task
averages are identical. The source screenshot from 2026-09-19 does not include
complete run IDs, probe-grid settings, or per-task scores. Values and precision
are retained in
[project_results.json](data/hear/project_results.json).

The added BEST-RQ-2.2 (2M) row comes from [W&B run `hear-v2-aa56c55deb6099f6`](https://wandb.ai/tuncay-ludovic/HEAR/runs/hear-v2-aa56c55deb6099f6).
It uses 2,000,000 training steps, the same extraction preset, and an eight-point probe grid.
All 19 task scores reproduce the aggregates, and the evaluation checkpoint hash
matches the released model. [Full 2M score provenance](data/best_rq_2_2_2m_results.json).

Recipe references for these model families are
[Audio-JEPA](../configs/experiment/audio_jepa/audioset/default.yaml),
[BEST-RQ-2](../configs/experiment/best_rq_2/default.yaml),
[BEST-RQ-2.1](../configs/experiment/best_rq_2_1/masking/80.yaml), and
[BEST-RQ-2.2](../configs/experiment/best_rq_2_2/masking/80.yaml).
These links identify the current recipes, not a verification of each truncated
historical run's resolved configuration.

Baseline scores come from the official leaderboard, not reruns with this
repository. In particular, the baseline is the VoxPopuli-pretrained large
wav2vec2 model, not an interchangeable wav2vec2 checkpoint. The default
eight-point probe grid and extraction settings can differ from the challenge's
wrappers and protocol. Treat the table as a comparison of reported evaluations.

## Every model in the official leaderboard snapshot

All **34 entries** available on 2026-09-19 are included: the three original
baselines, 26 other HEAR 2021 entries, and five later submissions. The last five
rows are the two EfficientAT entries (2023-01-05) and three CED entries
(2023-09-26). Rows preserve source order rather than ranking incomplete averages.

<!-- hear-all-models:start -->

| Model | Embedding params (M) | Speech | Music | Environment | Global Mean | Mean of Means | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AMAAI Lab wav2vec2+DDSP | [98.8 P](https://arxiv.org/pdf/2203.03022#page=25) | 33.32 (27.77) | 35.34 (26.51) | 40.94 (32.75) | 36.16 (28.55) | 36.54 (29.01) | 15/19 |
| AMAAI wav2vec2 music+speech | [300.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 38.71 (38.71) | 48.41 (48.41) | 51.90 (41.52) | 45.95 (43.53) | 46.34 (42.88) | 18/19 |
| Sony UDONS ViT | [11.1 P](https://arxiv.org/pdf/2203.03022#page=25) | 37.19 (37.19) | 73.04 (73.04) | 70.33 (56.26) | 60.49 (57.30) | 60.19 (55.50) | 18/19 |
| CP-JKU PaSST 2lvl | [86.2 P](https://arxiv.org/pdf/2203.03022#page=25) | 50.52 (50.52) | 77.25 (67.59) | 86.05 (68.84) | 69.89 (62.53) | 71.27 (62.32) | 17/19 |
| CP-JKU PaSST 2lvl+mel | [86.2 P](https://arxiv.org/pdf/2203.03022#page=25) | 50.52 (50.52) | 77.25 (67.59) | 86.36 (69.08) | 69.96 (62.59) | 71.38 (62.40) | 17/19 |
| CP-JKU PaSST base | [86.2 P](https://arxiv.org/pdf/2203.03022#page=25) | 50.52 (50.52) | 77.25 (67.59) | 82.92 (66.34) | 69.15 (61.87) | 70.23 (61.48) | 17/19 |
| CREPE | [22.2 P](https://arxiv.org/pdf/2203.03022#page=25) | 24.43 | 79.93 | 48.40 | 54.11 | 50.92 | 19/19 |
| CVSSP PANNS | [80.8 P](https://arxiv.org/pdf/2203.03022#page=25) | 45.93 (45.93) | 62.20 (62.20) | 53.80 (43.04) | 54.91 (52.02) | 53.98 (50.39) | 18/19 |
| Descript/MARL Wav2CLIP | [11.7 P](https://arxiv.org/pdf/2203.03022#page=25) | 32.96 | 63.43 | 56.38 | 51.95 | 50.92 | 19/19 |
| GURA Avg H+w+C | [1339.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 54.78 (54.78) | 81.97 (81.97) | 54.85 (43.88) | 66.88 (63.36) | 63.86 (60.21) | 18/19 |
| GURA Avg Hubert+Crepe | [1022.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 51.58 (51.58) | 82.01 (82.01) | 53.62 (42.90) | 65.56 (62.11) | 62.40 (58.83) | 18/19 |
| GURA Avg Hubert+wav2vec2 | [634.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 67.28 (67.28) | 62.22 (62.22) | 53.27 (42.61) | 61.92 (58.66) | 60.92 (57.37) | 18/19 |
| GURA Cat H+w+C | [1339.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 61.99 (61.99) | 83.10 (83.10) | 59.68 (47.74) | 70.86 (67.13) | 68.26 (64.28) | 18/19 |
| GURA Cat Hubert+wav2vec2 | [634.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 67.70 (67.70) | 62.35 (62.35) | 55.75 (44.60) | 62.67 (59.37) | 61.93 (58.22) | 18/19 |
| GURA Cat wav2vec2+crepe | [339.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 53.66 (53.66) | 81.11 (81.11) | 49.90 (39.92) | 65.02 (61.60) | 61.55 (58.23) | 18/19 |
| GURA Fuse Cat H+w+C | [1339.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 71.50 (71.50) | 84.60 (84.60) | 72.84 (58.27) | 77.62 (73.53) | 76.31 (71.46) | 18/19 |
| GURA Fuse Cat H+w+C (time) | [1339.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 69.41 (69.41) | 84.39 (84.39) | 68.96 (55.17) | 75.97 (71.97) | 74.25 (69.66) | 18/19 |
| GURA Fuse Hubert | [1000.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 70.64 (70.64) | 72.50 (72.50) | 72.78 (58.22) | 71.94 (68.15) | 71.97 (67.12) | 18/19 |
| GURA Fuse wav2vec2 | [317.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 69.18 (69.18) | 69.22 (69.22) | 71.58 (57.27) | 69.73 (66.06) | 69.99 (65.22) | 18/19 |
| GURA Hubert | [1000.0 P](https://arxiv.org/pdf/2203.03022#page=25) | 67.22 (67.22) | 62.69 (62.69) | 60.82 (48.66) | 63.78 (60.43) | 63.58 (59.52) | 18/19 |
| IUT-CSE MLP (audio) | [0.2 P](https://arxiv.org/pdf/2203.03022#page=25) | 31.32 | 57.48 | 32.40 | 42.62 | 40.40 | 19/19 |
| IUT-CSE MLP (keyword) | [0.4 P](https://arxiv.org/pdf/2203.03022#page=25) | 51.10 | 67.17 | 55.27 | 58.96 | 57.85 | 19/19 |
| Kuroyanagi hearline | [10.17 C](https://github.com/ibkuroyagi/hear2021-submit/blob/d080afbe176140493e1c343f813f46751470433a/hearline/models/conformer.py) | 37.60 (37.60) | 64.88 (64.88) | 37.35 (22.41) | 50.39 (45.09) | 46.61 (41.63) | 17/19 |
| Logitech AI SERAB BYOL-S | [5.3 P](https://arxiv.org/pdf/2203.03022#page=25) | 65.36 | 71.82 | 67.23 | 68.57 | 68.14 | 19/19 |
| OpenL3 | [4.7 P](https://arxiv.org/pdf/2203.03022#page=25) | 50.73 | 75.42 | 71.67 | 66.63 | 65.94 | 19/19 |
| RedRice EfficientNet-B2 | [7.7 P](https://arxiv.org/pdf/2203.03022#page=25) | 47.80 | 64.38 | 74.86 | 61.90 | 62.35 | 19/19 |
| Soundsensing YAMNet | [3.8 P](https://arxiv.org/pdf/2203.03022#page=25) | 34.86 (34.86) | 53.92 (40.44) | 51.11 (40.89) | 46.07 (38.79) | 46.63 (38.73) | 16/19 |
| Stellenbosch LSL DBERT | [316.8 P](https://arxiv.org/pdf/2203.03022#page=25) | 45.15 | 66.79 | 50.96 | 55.79 | 54.30 | 19/19 |
| wav2vec2 | [315.4 P](https://arxiv.org/pdf/2203.03022#page=25) | 60.63 (60.63) | 68.65 (68.65) | 60.35 (48.28) | 64.13 (60.76) | 63.21 (59.19) | 18/19 |
| CP-JKU mn40_as (e1+l+all_se) | [68.43 C](https://github.com/fschmid56/EfficientAT_HEAR/tree/738e57daca70f2762f84f1af481c46dd8b7ebfe5) | 58.48 | 70.99 | 76.38 | 68.46 | 68.62 | 19/19 |
| CP-JKU mn04_as (e1+l) | [0.98 C](https://github.com/fschmid56/EfficientAT_HEAR/tree/738e57daca70f2762f84f1af481c46dd8b7ebfe5) | 39.39 | 61.63 | 68.89 | 56.52 | 56.64 | 19/19 |
| RedRice ced_mini | [9.6 A](https://github.com/RicherMans/CED/blob/4b2149dc9ba1ed25c6348083f82dba03f00a5022/README.md) | 57.28 | 76.24 | 79.01 | 70.98 | 70.84 | 19/19 |
| RedRice ced_small | [22.0 A](https://github.com/RicherMans/CED/blob/4b2149dc9ba1ed25c6348083f82dba03f00a5022/README.md) | 59.47 | 77.40 | 79.41 | 72.27 | 72.09 | 19/19 |
| RedRice ced_base | [86.0 A](https://github.com/RicherMans/CED/blob/4b2149dc9ba1ed25c6348083f82dba03f00a5022/README.md) | 62.47 | 79.91 | 78.39 | 74.01 | 73.59 | 19/19 |

<!-- hear-all-models:end -->

### Parameter accounting

Parameter counts concern the **audio embedding model**, excluding the
task-specific HEAR probe. An ensemble needs all of its constituent encoders;
averaging their outputs does not reduce that parameter budget. Training teachers,
optimizers, and a visual encoder used only for pretraining are not part of the
desired inference budget. Reusing one model across windows or temporal phases
does not multiply its parameter count.

Every count links to its source and carries an evidence label:

- **P**: the rounded model count reported in Table 3 of the HEAR paper, page 25.
  These are source-reported embedding-model sizes, **not independently verified
  minimal inference-graph counts**. The paper does not specify a consistent
  policy for pruning unused heads. For example, it reports 300 M for AMAAI
  music+speech while the submitted wrapper advertises 768-dimensional outputs;
  the exact inference-only count for that checkpoint remains unverified. The
  table retains the reported value.
- **A**: author-reported CED student size, excluding the distillation teacher.
  The sources round these to 9.6/22/86 M; an exact count after removing unused
  output heads was not verified.
- **C**: counted from the linked architecture source without loading weights.
  Kuroyanagi hearline needs **10,172,288** parameters for its returned scene and
  timestamp embeddings (`conformer_encoder` + `fc1`). Its loaded model contains
  10,435,456 parameters, but `fc2` and the final `layer_norm` only compute the
  unused `embedding_z`. EfficientAT uses **68,427,303** (width 4.0) or **983,599**
  (width 0.4) parameters, including the 527-class head because logits are part
  of the submitted `e1+l` embedding. Mel features add no learned parameters.

Thus the table distinguishes measured counts from published approximations;
the P/A rows should not be cited as an audited exact minimum for deployment.
Per-model source links, revisions, and counting notes are saved in
[provenance.json](data/hear/provenance.json). The
[submission registry](https://github.com/hearbenchmark/hear2021-submitted-models/blob/main/models.json)
identifies the original wrappers/checkpoints.

### Aggregation and coverage

| Domain | Tasks |
| --- | --- |
| Speech (6) | CREMA-D, LibriCount, Speech Commands 5h/full, Vocal Imitations, VoxLingua107 Top10 |
| Music (8) | Beijing Opera, GTZAN Genre, GTZAN Music/Speech, MAESTRO 5h, Mridangam Stroke/Tonic, NSynth Pitch 5h/50h |
| Environment (5) | Beehive States, DCASE 2016 Task 2, ESC-50, FSD50K, Gunshot Triangulation |

For a domain with `k` available scores and `N` registered tasks:

- Supported-task mean = `100 × sum(available primary scores) / k`.
- All-task mean = `100 × sum(available primary scores) / N` (missing = 0).
- Global Mean uses the same formulas across all 19 tasks.
- Mean of Means averages the three unrounded domain means, separately for
  supported-only and zero-filled results. An entirely absent domain would be
  omitted from the supported-only mean and count as zero in the all-task mean.

All primary scores in this snapshot are already bounded in `[0, 1]`, so the
repository's normalization leaves them unchanged. No auxiliary metric is counted
as an extra task. Beehive is one task despite its two components. The five-hour
and full/50-hour variants are separate tasks. Round only the final displayed
scores to two decimals; displayed domain means may not exactly reproduce a
rounded Mean of Means.

For example, wav2vec2 lacks Beehive: Environment averages four supported tasks,
while its parenthesized Environment mean divides the same sum by five. Global
Mean divides by 18 versus 19. Parenthesized values also appear in its complete
Speech and Music domains, where they equal the supported-task means.

### Sources and reproduction

The [official leaderboard](https://hearbenchmark.com/hear-leaderboard.html)
loads a public CSV. The checked-in [snapshot](data/hear/leaderboard.csv) matches
[source revision 9d9e55b](https://github.com/hearbenchmark/hear-benchmark/blob/9d9e55b26a8e4e708db840442e8b4e4e1acff168/docs/leaderboard.csv).
Only the final newline was normalized. Both source and snapshot SHA-256 hashes
are stored alongside the parameter provenance. The paper provides
context and parameter counts; the CSV supplies the numerical task results.
The additional parameter sources are the original
[hearline implementation](https://github.com/ibkuroyagi/hear2021-submit/tree/d080afbe176140493e1c343f813f46751470433a),
[EfficientAT HEAR implementation](https://github.com/fschmid56/EfficientAT_HEAR),
and [CED authors' model table](https://github.com/RicherMans/CED#pretrained-models).

Rebuild both Markdown tables offline, or verify that the checked-in tables match
the source data and current domain mapping:

```bash
uv run scripts/build_hear_tables.py
uv run scripts/build_hear_tables.py --check
```

To evaluate another checkpoint, follow the [short tutorial](hear_quickstart.md).
