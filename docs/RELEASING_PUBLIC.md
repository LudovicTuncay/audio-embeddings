# Private Development and Public Releases

This repository uses a private-first workflow:

- `origin` is the private canonical repository.
- `public` is the public mirror repository.
- Public publishes are release-gated from `release/*` branches only.

Slurm templates are included in public releases with account and dataset-path
placeholders. Generated job scripts under `slurm_scripts/.generated/` remain
private. Training submissions accept `--account` or `SLURM_ACCOUNT`; standalone
jobs accept `sbatch --account=<your-account>`.

## 1) One-time setup on a new machine

All machines that can access your GitHub account can work with the private repo.

Fresh clone (recommended):

```bash
gh auth login
git clone https://github.com/LudovicTuncay/audio-embeddings-private.git audio-embeddings
cd audio-embeddings
git remote add public https://github.com/LudovicTuncay/audio-embeddings.git
git config core.hooksPath .githooks
uv sync --all-groups
```

Notes:

- Without the explicit folder argument (`audio-embeddings`), git will create
  `audio-embeddings-private`.
- Keep `origin` pointing to private and `public` pointing to the public mirror.

Verify:

```bash
git remote -v
```

Expected:

- `origin` -> `audio-embeddings-private`
- `public` -> `audio-embeddings`

## 2) One-time migration setup for an existing clone

Run these from a clean working tree.

```bash
# Optional rollback/audit marker before rewiring remotes.
git tag migration-public-baseline-$(date +%Y%m%d)

# Keep the current public repo as the "public" remote.
git remote rename origin public

# Add the private canonical repository as "origin".
git remote add origin git@github.com:LudovicTuncay/audio-embeddings-private.git

# Verify topology.
git remote -v
```

Expected:

- `origin` points to `audio-embeddings-private`.
- `public` points to `audio-embeddings`.

## 3) Normal day-to-day development (private repo)

```bash
# Sync private master
git checkout master
git pull origin master

# Create a feature branch
git checkout -b feat/<topic>

# Develop and run checks
uv run --group dev pytest

# Commit and push to private
git add <files>
git commit -m "type(scope): message"
git push -u origin feat/<topic>
```

Then open a PR into private `master` and merge there.

## 4) Security gate before first release (and periodically)

Run a full-history secret scan before the first public publish from private.

```bash
# Example with gitleaks (install separately if needed).
gitleaks detect --source . --verbose
```

If a real credential leak is found:

1. Rotate the credential immediately.
2. Rewrite git history to purge it.
3. Re-scan until clean.
4. Only then continue with public publishing.

## 5) Cut a release branch in private

```bash
git checkout master
git pull origin master
git checkout -b release/v0.2.0
git push -u origin release/v0.2.0
```

`scripts/publish_public.sh` requires the current branch name to match
`release/<version>` exactly.

## 6) Dry-run publication

```bash
scripts/publish_public.sh v0.2.0 --dry-run
```

What this does:

1. Creates a temporary worktree from the release branch.
2. Applies `.public-sanitize.yml` via `scripts/sanitize_for_public.py`.
3. Runs `uv run pre-commit run --all-files`.
4. Enforces policy checks (blocked patterns and private absolute paths).
5. Builds a public commit snapshot on top of `public/master`.

No push or tag occurs in dry-run mode.

## 7) Publish for real

```bash
scripts/publish_public.sh v0.2.0
```

This pushes:

- The sanitized commit to `public/master`.
- Annotated tag `v0.2.0` to `public`.

## 8) OSS intake loop (public-first triage)

Public repository labels:

- `accepted`
- `needs-private-port`
- `scheduled-release`

Workflow:

1. Triage public issue/PR in the public repo.
2. Merge accepted PR in public for contributor visibility.
3. Port accepted change into private `master` (for example with `cherry-pick`).
4. Include that port in the next `release/<version>` publish.

## 9) Branch protection notes

Private repository (`origin`, branch `master`):

- Require PRs.
- Require status checks once CI jobs are wired in.
- Restrict force-push/deletions.

Public repository (`public`, branch `master`):

- Restrict force-push/deletions and keep release-gated process.
- Release script is the normal write path.

GitHub limitation:

- User/team push restrictions for protected branches are only available for
  organization repositories, not personal repositories.
