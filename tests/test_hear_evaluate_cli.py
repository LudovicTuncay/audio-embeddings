# ruff: noqa: E402
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("sklearn", reason="install the hear dependency group")

import src.evaluate_hear as evaluate_cli


def test_wandb_run_cli_exports_to_default_directory_and_forwards_hydra_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    artifact = tmp_path / "artifacts" / "portable"

    def fake_export(run_reference: str, **kwargs: object) -> Path:
        captured["run_reference"] = run_reference
        captured.update(kwargs)
        return artifact

    monkeypatch.setattr(evaluate_cli, "export_wandb_run_artifact", fake_export)

    hydra_args = evaluate_cli.prepare_evaluation_argv(
        [
            "--wandb-run",
            "team/audio-embeddings/abc123",
            "tasks=[beehive_states]",
        ]
    )

    assert captured["run_reference"] == "team/audio-embeddings/abc123"
    assert captured["output_dir"] == Path("artifacts/hear")
    assert hydra_args == [
        "tasks=[beehive_states]",
        f"artifact={artifact.resolve()}",
    ]


def test_wandb_run_cli_preserves_existing_artifact_mode(tmp_path: Path) -> None:
    artifact = tmp_path / "model"
    assert evaluate_cli.prepare_evaluation_argv(
        [f"artifact={artifact}", "tasks=[beehive_states]"]
    ) == [f"artifact={artifact}", "tasks=[beehive_states]"]


def test_wandb_run_cli_accepts_custom_checkpoint_and_output_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_export(run_reference: str, **kwargs: object) -> Path:
        captured.update(kwargs)
        return tmp_path / "portable"

    monkeypatch.setattr(evaluate_cli, "export_wandb_run_artifact", fake_export)

    evaluate_cli.prepare_evaluation_argv(
        [
            "--wandb-run",
            "team/project/run",
            "--wandb-checkpoint",
            "checkpoints/best.safetensors",
            "--output-dir",
            str(tmp_path / "exports"),
            "tasks=[beehive_states]",
        ]
    )

    assert captured["checkpoint_name"] == "checkpoints/best.safetensors"
    assert captured["output_dir"] == tmp_path / "exports"


def test_wandb_run_cli_rejects_an_explicit_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluate_cli,
        "export_wandb_run_artifact",
        lambda *args, **kwargs: Path("unused"),
    )
    with pytest.raises(ValueError, match="artifact"):
        evaluate_cli.prepare_evaluation_argv(
            ["--wandb-run", "team/project/run", f"artifact={tmp_path / 'model'}"]
        )
