from datetime import datetime, timezone
from pathlib import Path
import os
import shutil
import subprocess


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
    )


def test_review_script_moves_and_syncs_selected_logs(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    sync_target = "/cluster/run-a"
    failed_syncable_target = "/cluster/run-b"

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
    assert (
        "run failed_syncable failed. Check the logs at logs/slurm/failed_syncable.log"
        in result.stdout
    )
    assert (
        "run failed_only failed. Check the logs at logs/slurm/failed_only.log"
        in result.stdout
    )
    assert (logs_dir / "syncable.log").is_file() is False
    assert (logs_dir / "failed_only.log").is_file()
    assert (logs_dir / "never" / "failed_syncable.log").is_file()
    assert (logs_dir / "synced" / "syncable.log").is_file()
    uv_calls = (tmp_path / "uv_calls.txt").read_text().splitlines()
    assert uv_calls == [f"run wandb sync {sync_target}"]
    assert "Queued for sync: 1" in result.stdout
    assert "Moved to never: 1" in result.stdout
    assert "Synced: 1" in result.stdout
    assert "Sync failures: 0" in result.stdout


def test_review_script_leaves_not_now_and_failed_syncs_in_place(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    sync_target = "/cluster/retry-me"
    later_target = "/cluster/later"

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

    assert result.returncode == 0, result.stderr
    assert (logs_dir / "retry.log").is_file()
    assert (logs_dir / "later.log").is_file()
    assert not (logs_dir / "never").exists()
    assert (
        "Failed to sync retry. Leaving logs/slurm/retry.log in place." in result.stdout
    )
    assert "Queued for sync: 1" in result.stdout
    assert "Synced: 0" in result.stdout
    assert "Sync failures: 1" in result.stdout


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
    assert "Detected WSD run wsd with 3 W&B sub-runs." in result.stdout
    assert (logs_dir / "synced" / "wsd.log").is_file()
    uv_calls = (tmp_path / "uv_calls.txt").read_text().splitlines()
    assert uv_calls == [
        f"run wandb sync {offline_run}" for offline_run in sorted(offline_runs)
    ]
    for offline_run in offline_runs:
        stage_dir = offline_run.parent.parent
        assert (stage_dir / ".hydra" / "config.yaml").is_file()
        assert (offline_run / "files" / ".hydra" / "config.yaml").is_file()
        assert (offline_run / "files" / ".hydra" / "overrides.yaml").is_file()
    assert "Synced: 1" in result.stdout
    assert "W&B runs synced: 3" in result.stdout


def test_review_script_refuses_wsd_sync_without_hydra_config(tmp_path: Path) -> None:
    repo_root, logs_dir = _make_fake_repo(tmp_path)
    run_root = repo_root / "logs" / "train" / "runs" / "wsd-run"
    offline_run = run_root / "wsd_stable" / "wandb" / "offline-run-stable"
    (offline_run / "files").mkdir(parents=True)
    _write_log(
        logs_dir / "wsd-missing-config.log",
        [
            "wandb: You can sync this run to the cloud by running:",
            f"wandb: wandb sync {offline_run}",
        ],
    )

    uv_stub_dir = _make_uv_stub(tmp_path)
    result = _run_script(repo_root, "s\n", uv_stub_dir)

    assert result.returncode == 0, result.stderr
    assert "ERROR: No Hydra config found for WSD sub-run" in result.stderr
    assert (logs_dir / "wsd-missing-config.log").is_file()
    assert not (tmp_path / "uv_calls.txt").exists()
    assert "Synced: 0" in result.stdout
    assert "W&B runs synced: 0" in result.stdout
    assert "Sync failures: 1" in result.stdout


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
    old_target = "/cluster/old"
    new_target = "/cluster/new"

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
    assert uv_calls == [f"run wandb sync {new_target}"]
    assert "Reviewed: 1" in result.stdout
    assert "Queued for sync: 1" in result.stdout


def test_review_script_rejects_invalid_since_values(tmp_path: Path) -> None:
    repo_root, _ = _make_fake_repo(tmp_path)
    uv_stub_dir = _make_uv_stub(tmp_path)

    result = _run_script(repo_root, "", uv_stub_dir, "--since", "yesterday-ish")

    assert result.returncode == 1
    assert "ERROR: Invalid --since value: yesterday-ish" in result.stderr
