# Run a HEAR benchmark

HEAR evaluates a **frozen encoder** by training small downstream classifiers
on its embeddings. This repository supports Audio-JEPA, RQA-JEPA, BEST-RQ,
and BEST-RQ-2/2.1/2.2/2.3/3 checkpoints. Other architectures need a registered
[encoder adapter](../src/hear/adapters.py); a model name alone is not sufficient.

Run the commands below from the repository root. Install the evaluation tools:

```bash
uv sync --group hear
```

## 1. Choose a model

### From a W&B training run

Authenticate on the evaluation machine, then use the training run path
`entity/project/run-id` (or its full W&B URL):

```bash
uv run --group hear wandb login
uv run --group hear src/evaluate_hear.py \
  --wandb-run 'entity/project/run-id' \
  'tasks=[gunshot_triangulation,beijing_opera]' \
  extraction.preset=overlap50_two_phase \
  wandb.mode=online
```

This downloads the saved Hydra configuration and `checkpoints/last.safetensors`,
exports an inference-only artifact, downloads the selected tasks if needed,
and evaluates it. If the default safetensors file is absent or empty, the
exporter falls back to `checkpoints/last.ckpt`. The training run must contain
the saved configuration and a checkpoint; logged metrics alone are insufficient.
Use `--wandb-checkpoint checkpoints/<filename>.safetensors` to select another
checkpoint. A previously exported matching artifact is reused automatically.

WSD cooldown sub-runs work with the same `--wandb-run` option. When the normal
`checkpoints/last.*` files are absent, the exporter selects the unique
`wsd_artifacts/final/target-…-fork-…-cooldown-….safetensors` file. If several
finals are present, select one explicitly with `--wandb-checkpoint`.

Older WSD runs without a Hydra snapshot are recovered from `wandb-metadata.json`:
the recorded launch arguments are composed against the YAML configs at the
recorded Git commit, which must exist in your local Git history. Recovery is
reported in the export log and manifest; it cannot recover uncommitted config
changes. New WSD runs save a resolved Hydra snapshot in every stable/cooldown
sub-run, including copies retained inside offline W&B directories for later sync.

`--wandb-run` identifies the **source training run**. `wandb.mode=online` logs
the **new evaluation** to the `HEAR` W&B project. Omit that override for offline
logging, or use `wandb.mode=disabled` for local score files only.

### From a local checkpoint

Export the checkpoint with its training directory, which contains
`.hydra/config.yaml` and `.hydra/overrides.yaml`:

```bash
uv run --group hear scripts/export_hear_checkpoint.py \
  --checkpoint /path/to/training-run/checkpoints/last.safetensors \
  --training-run-dir /path/to/training-run \
  --output-dir artifacts/hear
```

Use the artifact directory printed by the exporter:

```bash
uv run --group hear src/evaluate_hear.py \
  artifact=/path/to/exported-artifact \
  'tasks=[gunshot_triangulation,beijing_opera]' \
  extraction.preset=overlap50_two_phase
```

The evaluator selects CUDA, then MPS, then CPU. Set `device=cuda` explicitly
when running on an allocated GPU.

## 2. Run all 19 tasks

After the small run succeeds, request the complete benchmark explicitly:

```bash
uv run --group hear src/evaluate_hear.py \
  --wandb-run 'entity/project/run-id' \
  tasks=all data.confirm_full_download=true \
  extraction.preset=overlap50_two_phase \
  wandb.mode=online
```

For a local export, replace `--wandb-run 'entity/project/run-id'` with
`artifact=/path/to/exported-artifact`. Do not combine the two. The full dataset
has roughly 103 GB of compressed archives and needs additional extraction
space. Existing task results are reused; repeat the same command to resume.

Defaults use eight probe configurations, up to 500 epochs, and validation-based
early stopping. `probe.grid_points=16` evaluates the full configuration grid.
When changing the evaluation protocol, use a fresh `results_root` to avoid
mixing incompatible cached results. These defaults are a repository protocol,
not a claim of exact reproduction of the 2021 challenge.

## 3. Read the results

Results are written under
`logs/HEAR/<training-run-slug>/<checkpoint-id>/<extraction-preset>/` as JSON
and CSV. The terminal reports task scores, domain averages, Global Mean,
Mean of Means, and task coverage. Check for **COMPLETE 19/19** before describing
a run as a full benchmark. The epoch and configuration progress bars stay visible.

Offline W&B runs print their synchronization command at the end:

```bash
uv run --group hear wandb sync --append /path/to/offline-run-directory
```

Downloaded datasets and results are retained. Embeddings are removed after
successful probing unless `extraction.retain_embeddings=true`.

## Slurm equivalent

Export first on a machine with W&B access, using
`scripts/export_hear_checkpoint.py --wandb-run 'entity/project/run-id'`, then
make the printed artifact directory available on the cluster. Preview the
one-GPU equivalent of the two-task run:

```bash
uv run --group hear slurm_scripts/submit_hear.py \
  /path/to/exported-artifact \
  --tasks gunshot_triangulation beijing_opera \
  --gpus 1 --time 20:00:00 --dry-run
```

Remove `--dry-run` to submit after setting up the cluster environment and Slurm
account (for example, `SBATCH_ACCOUNT=<your-account>`). This helper takes an
exported artifact and explicit task names; it
does not accept `--wandb-run` or expand `--tasks all`. For all tasks, list the
19 IDs from the [task registry](../src/hear/registry.py), or adapt the generated
script to use `tasks=all data.confirm_full_download=true`. Jobs log offline by
default; synchronize the printed W&B directory after completion.

See the [full reference](hear.md), [performance guide](hear_performance.md),
and [results and model comparison](hear_results.md) for details.
