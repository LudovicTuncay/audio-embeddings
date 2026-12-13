import builtins
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from slurm_scripts.submit import main
from slurm_scripts.submit_timing import load_checkpoint_elapsed_time
from slurm_scripts.submit_timing import main as timing_main


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("use_environment", [False, True])
def test_submission_account_is_configurable(
    use_environment: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(PROJECT_ROOT)
    arguments = ["submit.py", "best_rq_2/default", "--dry-run"]
    monkeypatch.setenv("SLURM_ACCOUNT", "environment-account")
    if not use_environment:
        arguments.extend(["--account", "explicit-account"])
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    expected = "environment-account" if use_environment else "explicit-account"
    assert f"#SBATCH --account={expected}" in capsys.readouterr().out


def test_resumed_dry_run_does_not_import_torch_on_frontend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_path = tmp_path / "last.ckpt"
    original_import = builtins.__import__

    def import_without_torch(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("libcudnn.so.9: cannot open shared object file")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setattr(builtins, "__import__", import_without_torch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit.py",
            "best_rq_2/audioset/default",
            "--time",
            "05:00:00",
            "--dry-run",
            f"ckpt_path={checkpoint_path}",
        ],
    )

    main()

    generated_script = capsys.readouterr().out
    assert "#SBATCH --time=05:00:00" in generated_script
    assert str(checkpoint_path) in generated_script
    assert ".venv/bin/python -m slurm_scripts.submit_timing" in generated_script
    assert 'TRAINER_MAX_TIME="00:04:50:00"' in generated_script


def test_resume_checkpoint_without_timer_state_fails_clearly(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "last.ckpt"
    torch.save({"callbacks": {}}, checkpoint_path)

    with pytest.raises(ValueError, match="Timer"):
        load_checkpoint_elapsed_time(checkpoint_path)


def test_fresh_job_keeps_requested_time_less_shutdown_buffer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit.py",
            "best_rq_2/audioset/default",
            "--time",
            "05:00:00",
            "--dry-run",
        ],
    )

    main()

    generated_script = capsys.readouterr().out
    assert "#SBATCH --time=05:00:00" in generated_script
    assert "# New Trainer Time Allowance: 00:04:50:00" in generated_script
    assert '++trainer.max_time="$TRAINER_MAX_TIME"' in generated_script


def test_resumed_job_adds_checkpoint_elapsed_time_to_trainer_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint_path = tmp_path / "last.ckpt"
    torch.save(
        {
            "callbacks": {
                "Timer": {
                    "time_elapsed": {
                        "train": 15 * 60 * 60,
                    }
                }
            }
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit_timing.py",
            "--checkpoint",
            str(checkpoint_path),
            "--additional-time",
            "00:04:50:00",
        ],
    )

    timing_main()

    assert capsys.readouterr().out.strip() == "00:19:50:00"


def test_twenty_hour_job_reserves_one_hour(monkeypatch, capsys):
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit.py",
            "best_rq_2_3/scaling/multi_target_vit_b",
            "--time",
            "20:00:00",
            "--buffer-minutes",
            "60",
            "--dry-run",
        ],
    )
    main()
    script = capsys.readouterr().out
    assert "#SBATCH --time=20:00:00" in script
    assert 'TRAINER_MAX_TIME="00:19:00:00"' in script


@pytest.mark.parametrize("minutes", [-1, 1200, 1201])
def test_invalid_shutdown_buffers_are_rejected(minutes):
    from slurm_scripts.submit_timing import resolve_qos_and_max_time

    with pytest.raises(ValueError, match="buffer"):
        resolve_qos_and_max_time("20:00:00", buffer_minutes=minutes)
