# AGENTS Guide - audio-embeddings

Repo-specific rules for coding agents. Prefer these over generic defaults.

## Environment
- Python `>=3.12`; dependency manager: `uv`.
- Main stack: PyTorch, PyTorch Lightning, Hydra, OmegaConf, TorchCodec, WebDataset.
- Project root marker: `.project-root`; main entrypoint: `src/train.py`.
- No extra Cursor/Copilot rule files are currently present (`.cursor/rules/`, `.cursorrules`, `.github/copilot-instructions.md`).

## Setup
```bash
uv sync
uv sync --all-groups
git config core.hooksPath .githooks
```

Notes:
- Run Python commands through `uv run`.
- `.githooks/post-checkout`, `.githooks/post-merge`, and `.githooks/post-rewrite` run `uv sync` when hooks are enabled.

## Architecture
- `configs/`: Hydra composition. Prefer config changes over hardcoded Python changes when behavior should be tunable.
- `src/train.py`: orchestration only. Keep model and data behavior in dedicated modules.
- `src/models/` and `src/models/components/`: LightningModules and reusable `nn.Module` building blocks.
- `src/data/`: DataModules, datasets, and collate logic.
- `src/callbacks/`, `src/utils/`, `scripts/`, `slurm_scripts/`: callbacks, helpers, maintenance scripts, and cluster tooling.
- `tests/`: pytest coverage plus targeted `tests/verify_*.py` scripts.

## Commands

Training:
```bash
uv run src/train.py trainer=cpu trainer.fast_dev_run=True
uv run src/train.py data=mock_audioset trainer=cpu +trainer.fast_dev_run=True
uv run src/train.py experiment=<experiment>
```

Cluster submission pattern:
```bash
uv run slurm_scripts/submit.py <experiment> --gpus 1 --time 20:00:00 --dry-run
```

When giving an experiment run command, also provide the matching Slurm submission command unless the user asks for local-only execution. Default new Slurm suggestions to `--gpus 1` unless compute, memory, runtime, or the user's request justifies more GPUs.

Lint and static checks:
```bash
uv run pre-commit run --all-files
uv run pre-commit run ruff-check --all-files
uv run pre-commit run ruff-format --all-files
uv run python -m compileall src
```

Tests:
```bash
uv run --group dev pytest
uv run --group dev pytest tests/test_train.py::test_train_fast_dev_run_cpu -q
uv run --group dev pytest tests/test_configs.py tests/test_experiment_configs.py -q
uv run --group dev pytest -m "integration or data"
```

Targeted verification scripts:
```bash
uv run tests/verify_rope.py
uv run tests/verify_custom_rope.py
uv run tests/verify_masking_noise.py
uv run tests/verify_data.py
uv run tests/verify_ups_webdataset.py
uv run tests/verify_yt1b_torchcodec.py
```

Slurm log review:
```bash
uv run scripts/review_slurm_logs.sh --since 24h
bash scripts/review_slurm_logs.sh --since 24h
```

Notes:
- Default pytest excludes `slow`, `data`, and `gpu` tests via `pyproject.toml`.
- Use `integration` and `data` markers for heavier end-to-end checks.
- On macOS, TorchCodec-backed integration/data checks may need `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/opt/homebrew/opt/ffmpeg/lib`.
- Slurm log review expects logs under `logs/slurm/`.

## Working Rules
- Use absolute imports from `src.*`; group standard library, third-party, then local imports.
- Keep functions focused, typed, and free of unrelated reformatting.
- Use ranked loggers or warnings instead of `print()` in new code paths.
- Use `pathlib.Path`; never hardcode machine-specific data paths.
- Keep heavy compute out of constructors.
- Use `forward()` for inference and `training_step()` for training behavior.
- Instantiate configurable components through Hydra.
- Validate critical tensor assumptions and raise informative errors.
- Do not bypass Hydra or add abstractions before checking existing modules.
- Current dataset configs are `audioset`, `mock_audioset`, `peoples_speech`, `ups`, and `yt1b`.

## Validation
- Run the smallest meaningful check first, then broaden only as risk requires.
- If you touch training logic, run at least one fast training sanity check.
- If you touch model components, run the relevant pytest file or `tests/verify_*.py` script.
- If you touch Hydra config wiring, run a config-backed `uv run src/train.py ...` command.
- If behavior changes, update the relevant configs or docs.

## Public Release
Private-to-public mirror workflow:
```bash
uv run scripts/sanitize_for_public.py --config .public-sanitize.yml
uv run pre-commit run --all-files
uv run scripts/sanitize_for_public.py --config .public-sanitize.yml --check-only
scripts/publish_public.sh v0.2.0 --dry-run
```

Rules:
- Keep `origin` as the private canonical repository and `public` as the public mirror.
- `scripts/publish_public.sh` expects branch `release/<version>`, a clean working tree, and an existing `public` remote.
- Before first public publish, and periodically after, run `gitleaks detect --source . --verbose`.

## Git Hygiene
- Do not revert unrelated local changes.
- Keep commits scoped to one concern.
- Use Conventional Commit-like messages, for example `fix(scope): intent`.
- Common types: `feat`, `fix`, `conf`, `build`, `docs`, `style`, `chore`.
- Never commit secrets, credentials, or environment-specific absolute paths.
