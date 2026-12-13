from datetime import datetime, timezone
from pathlib import Path
import os
import re
import shutil
import subprocess

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SOURCE = PROJECT_ROOT / "scripts" / "review_slurm_logs.sh"


def _write_log(path: Path, tail_lines: list[str]) -> None:
    path.write_text("\n".join(["header", *tail_lines]) + "\n")


def _make_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    logs_dir = repo_root / "logs" / "slurm"
    scripts_dir = repo_root / "scripts"

    logs_dir.mkdir(parents=True)
    scripts_dir.mkdir(parents=True)
    (repo_root / ".project-root").write_text("")
    shutil.copy2(SCRIPT_SOURCE, scripts_dir / "review_slurm_logs.sh")

    return repo_root, logs_dir


def _make_run(tmp_path: Path, name: str) -> str:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "run-test.wandb").write_bytes(b"offline run fixture")
    return str(directory)


def _make_uv_stub(tmp_path: Path, *, fail_targets: set[str] | None = None) -> Path:
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    log_path = tmp_path / "uv_calls.txt"
    fail_targets = fail_targets or set()
    fail_lines: list[str] = []
    for target in sorted(fail_targets):
        fail_lines.extend(
            [
                f"  {target!r})",
                "    exit 1",
                "    ;;",
            ]
        )

    stub_path = stub_dir / "uv"
    stub_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"LOG_PATH={str(log_path)!r}",
                'printf \'%s\\n\' "$*" >> "$LOG_PATH"',
                "target=${*: -1}",
                'case "$target" in',
                *fail_lines,
                "esac",
                "exit 0",
            ]
        )
    )
    stub_path.chmod(0o755)
    return stub_dir


def _run_script(
    repo_root: Path,
    stdin: str,
    path_prefix: Path,
    *args: str,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = f"{path_prefix}:{env['PATH']}"

    return subprocess.run(
        ["bash", "scripts/review_slurm_logs.sh", *args],
        cwd=repo_root,
        env=env,
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )


def test_review_script_moves_and_syncs_selected_logs(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    sync_target = _make_run(tmp_path, "run-a")
    failed_syncable_target = _make_run(tmp_path, "run-b")

    _write_log(
        logs_dir / "syncable.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {sync_target}",
        ],
    )
    _write_log(
        logs_dir / "failed_syncable.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {failed_syncable_target}",
            "srun: error: task 0 exited with exit code 1",
        ],
    )
    _write_log(logs_dir / "failed_only.log", ["plain output", "still failing"])

    uv_stub_dir = _make_uv_stub(tmp_path)
    result = _run_script(repo_root, "v\ns\n", uv_stub_dir)

    assert result.returncode == 0, result.stderr
    assert "FAILED — inspect the log" in result.stdout
    assert "NO SYNC PATH — possibly still running" in result.stdout
    assert "logs/slurm/failed_syncable.log" in result.stdout
    assert "logs/slurm/failed_only.log" in result.stdout
    assert (logs_dir / "syncable.log").is_file() is False
    assert (logs_dir / "failed_only.log").is_file()
    assert (logs_dir / "never" / "failed_syncable.log").is_file()
    assert (logs_dir / "synced" / "syncable.log").is_file()
    uv_calls = (tmp_path / "uv_calls.txt").read_text().splitlines()
    assert uv_calls == [f"run wandb sync --include-synced --yes {sync_target}"]
    assert re.search(r"Queued for sync:\s+1\b", result.stdout)
    assert re.search(r"Moved to never:\s+1\b", result.stdout)
    assert re.search(r"Synced:\s+1\b", result.stdout)
    assert re.search(r"Sync failures:\s+0\b", result.stdout)


def test_review_script_leaves_not_now_and_failed_syncs_in_place(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    sync_target = _make_run(tmp_path, "retry-me")
    later_target = _make_run(tmp_path, "later")

    _write_log(
        logs_dir / "retry.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {sync_target}",
        ],
    )
    _write_log(
        logs_dir / "later.log",
        [
            "\u001b[1;34mwandb\u001b[0m: You can sync this run to the cloud by running:",
            f"\u001b[1;34mwandb\u001b[0m: \u001b[1mwandb sync {later_target}\u001b[0m",
        ],
    )

    uv_stub_dir = _make_uv_stub(tmp_path, fail_targets={sync_target})
    result = _run_script(repo_root, "n\ns\n", uv_stub_dir)

    assert result.returncode == 1, result.stderr
    assert (logs_dir / "retry.log").is_file()
    assert (logs_dir / "later.log").is_file()
    assert not (logs_dir / "never").exists()
    assert (
        "Failed to sync retry. Leaving logs/slurm/retry.log in place." in result.stdout
    )
    assert re.search(r"Queued for sync:\s+1\b", result.stdout)
    assert re.search(r"Synced:\s+0\b", result.stdout)
    assert re.search(r"Sync failures:\s+1\b", result.stdout)


def test_review_script_syncs_all_wsd_subruns_and_backfills_hydra(
    tmp_path: Path,
) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    run_root = repo_root / "logs" / "train" / "runs" / "wsd-run"
    root_hydra = run_root / ".hydra"
    root_hydra.mkdir(parents=True)
    (root_hydra / "config.yaml").write_text("trainer:\n  max_steps: 1000000\n")
    (root_hydra / "overrides.yaml").write_text("- experiment=wsd\n")

    stable_offline = run_root / "wsd_stable" / "wandb" / "offline-run-stable"
    target_100k_offline = (
        run_root
        / "wsd_targets"
        / "target-000100000-fork-000090000-cooldown-000010000"
        / "wandb"
        / "offline-run-100k"
    )
    target_1m_offline = (
        run_root
        / "wsd_targets"
        / "target-001000000-fork-000900000-cooldown-000100000"
        / "wandb"
        / "offline-run-1m"
    )
    offline_runs = [stable_offline, target_100k_offline, target_1m_offline]
    for offline_run in offline_runs:
        (offline_run / "files").mkdir(parents=True)
        (offline_run / "run-test.wandb").write_bytes(b"offline run fixture")

    _write_log(
        logs_dir / "wsd.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {target_1m_offline}",
        ],
    )

    uv_stub_dir = _make_uv_stub(tmp_path)
    result = _run_script(repo_root, "s\n", uv_stub_dir)

    assert result.returncode == 0, result.stderr
    assert "WSD stages: 3 W&B sub-runs" in result.stdout
    assert (logs_dir / "synced" / "wsd.log").is_file()
    uv_calls = (tmp_path / "uv_calls.txt").read_text().splitlines()
    assert uv_calls == [
        f"run wandb sync --include-synced --yes {offline_run}"
        for offline_run in sorted(offline_runs)
    ]
    for offline_run in offline_runs:
        stage_dir = offline_run.parent.parent
        assert (stage_dir / ".hydra" / "config.yaml").is_file()
        assert (offline_run / "files" / ".hydra" / "config.yaml").is_file()
        assert (offline_run / "files" / ".hydra" / "overrides.yaml").is_file()
    assert re.search(r"Synced:\s+1\b", result.stdout)
    assert re.search(r"W&B runs synced:\s+3\b", result.stdout)


def test_review_script_refuses_wsd_sync_without_hydra_config(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    run_root = repo_root / "logs" / "train" / "runs" / "wsd-run"
    offline_run = run_root / "wsd_stable" / "wandb" / "offline-run-stable"
    (offline_run / "files").mkdir(parents=True)
    (offline_run / "run-test.wandb").write_bytes(b"offline run fixture")
    _write_log(
        logs_dir / "wsd-missing-config.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {offline_run}",
        ],
    )

    uv_stub_dir = _make_uv_stub(tmp_path)
    result = _run_script(repo_root, "s\n", uv_stub_dir)

    assert result.returncode == 1, result.stderr
    assert "ERROR: No Hydra config found for WSD sub-run" in result.stderr
    assert (logs_dir / "wsd-missing-config.log").is_file()
    assert not (tmp_path / "uv_calls.txt").exists()
    assert re.search(r"Synced:\s+0\b", result.stdout)
    assert re.search(r"W&B runs synced:\s+0\b", result.stdout)
    assert re.search(r"Sync failures:\s+1\b", result.stdout)


def test_review_script_reports_when_no_logs_are_present(tmp_path: Path) -> None:
    repo_root, _ = _make_fake_repo(tmp_path)
    uv_stub_dir = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "", uv_stub_dir)

    assert result.returncode == 0, result.stderr
    assert "No .log files to review in ./logs/slurm/." in result.stdout


def test_review_script_filters_logs_by_since_timestamp(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    cutoff_epoch = 1_700_000_000
    cutoff_spec = datetime.fromtimestamp(cutoff_epoch, tz=timezone.utc).isoformat()
    old_target = _make_run(tmp_path, "old")
    new_target = _make_run(tmp_path, "new")

    old_log = logs_dir / "old.log"
    new_log = logs_dir / "new.log"
    _write_log(
        old_log,
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {old_target}",
        ],
    )
    _write_log(
        new_log,
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {new_target}",
        ],
    )
    os.utime(old_log, (cutoff_epoch - 60, cutoff_epoch - 60))
    os.utime(new_log, (cutoff_epoch + 60, cutoff_epoch + 60))

    uv_stub_dir = _make_uv_stub(tmp_path)
    result = _run_script(repo_root, "s\n", uv_stub_dir, "--since", cutoff_spec)

    assert result.returncode == 0, result.stderr
    assert (logs_dir / "old.log").is_file()
    assert (logs_dir / "synced" / "new.log").is_file()
    uv_calls = (tmp_path / "uv_calls.txt").read_text().splitlines()
    assert uv_calls == [f"run wandb sync --include-synced --yes {new_target}"]
    assert re.search(r"Reviewed:\s+1\b", result.stdout)
    assert re.search(r"Queued for sync:\s+1\b", result.stdout)


def test_review_script_rejects_invalid_since_values(tmp_path: Path) -> None:
    repo_root, _ = _make_fake_repo(tmp_path)
    uv_stub_dir = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "", uv_stub_dir, "--since", "yesterday-ish")

    assert result.returncode == 1
    assert "ERROR: Invalid --since value: yesterday-ish" in result.stderr


def test_review_script_finds_quoted_target_before_last_ten_lines(
    tmp_path: Path,
) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "run with spaces")
    _write_log(
        logs_dir / "buried.log",
        [f'wandb: wandb sync --append "{target}"', *["cleanup output"] * 25],
    )
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "s\n", uv_stub)

    assert result.returncode == 0, result.stderr
    assert (logs_dir / "synced" / "buried.log").is_file()
    assert (tmp_path / "uv_calls.txt").read_text().splitlines() == [
        f"run wandb sync --include-synced --yes {target}"
    ]


@pytest.mark.parametrize("stdin", ["", "\n"])
def test_review_script_defers_on_eof_or_enter(tmp_path: Path, stdin: str) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "defer")
    _write_log(logs_dir / "defer.log", [f"wandb: wandb sync {target}"])
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, stdin, uv_stub)

    assert result.returncode == 0, result.stderr
    assert (logs_dir / "defer.log").is_file()
    assert not (tmp_path / "uv_calls.txt").exists()
    assert not (logs_dir / "synced").exists()


def test_review_script_cancel_discards_pending_decisions(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "cancel")
    for name in ["a.log", "b.log", "c.log"]:
        _write_log(logs_dir / name, [f"wandb: wandb sync {target}"])
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "s\nv\nq\n", uv_stub)

    assert result.returncode == 0, result.stderr
    assert "Review cancelled" in result.stdout
    assert len(list(logs_dir.glob("*.log"))) == 3
    assert not (tmp_path / "uv_calls.txt").exists()
    assert not (logs_dir / "never").exists()


def test_review_script_preview_is_read_only_and_has_no_ansi(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "preview")
    _write_log(logs_dir / "preview.log", [f"wandb: wandb sync {target}"])
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "s\n", uv_stub, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "SLURM RUN REVIEW" in result.stdout
    assert "REVIEW COMPLETE" in result.stdout
    assert "Preview only" in result.stdout
    assert "\x1b" not in result.stdout
    assert "[s]" not in result.stderr
    assert (logs_dir / "preview.log").is_file()
    assert not (tmp_path / "uv_calls.txt").exists()
    assert not (logs_dir / "synced").exists()


def test_review_script_can_retry_archived_logs(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "retry-archived")
    (Path(target) / "run-test.wandb.synced").touch()
    archived = logs_dir / "synced" / "archived.log"
    archived.parent.mkdir()
    _write_log(archived, [f"wandb: wandb sync {target}"])
    uv_stub = _make_uv_stub(tmp_path)

    default = _run_script(repo_root, "", uv_stub, "--dry-run")
    assert "No .log files to review" in default.stdout
    result = _run_script(repo_root, "s\n", uv_stub, "--include-synced")

    assert result.returncode == 0, result.stderr
    assert archived.is_file()
    assert re.search(r"Synced:\s+1\b", result.stdout)
    assert "--include-synced" in (tmp_path / "uv_calls.txt").read_text()


@pytest.mark.parametrize("exists", [False, True])
def test_review_script_keeps_logs_for_missing_or_empty_runs(
    tmp_path: Path, exists: bool
) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = tmp_path / "no-data"
    if exists:
        target.mkdir()
        (target / "run-empty.wandb").touch()
    _write_log(logs_dir / "no-data.log", [f"wandb: wandb sync {target}"])
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "s\n", uv_stub)

    assert result.returncode == 1
    assert (logs_dir / "no-data.log").is_file()
    assert not (logs_dir / "synced" / "no-data.log").exists()
    assert not (tmp_path / "uv_calls.txt").exists()


def test_review_script_does_not_overwrite_archived_log(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    target = _make_run(tmp_path, "collision")
    _write_log(logs_dir / "collision.log", [f"wandb: wandb sync {target}"])
    archived = logs_dir / "synced" / "collision.log"
    archived.parent.mkdir()
    archived.write_text("previous log")
    uv_stub = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "s\n", uv_stub)

    assert result.returncode == 1
    assert "Archive already exists" in result.stderr
    assert archived.read_text() == "previous log"
    assert (logs_dir / "collision.log").is_file()
