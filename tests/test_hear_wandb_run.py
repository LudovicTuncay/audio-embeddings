# ruff: noqa: E402
from __future__ import annotations

import errno
import io
import json
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sklearn", reason="install the hear dependency group")

import scripts.export_hear_checkpoint as export_cli
import src.hear.export as hear_export
import src.hear.wsd_config as wsd_config
from omegaconf import OmegaConf
from safetensors import safe_open
from scripts.export_hear_checkpoint import build_parser
from src.hear.export import export_wandb_run_artifact
from src.hear.wandb_run import WandbDownloadProgress
from src.hear.wandb_run import download_wandb_training_run
from src.hear.wandb_run import normalize_wandb_run_reference


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("team/audio-embeddings/abc123", "team/audio-embeddings/abc123"),
        (
            "https://wandb.ai/team/audio-embeddings/runs/abc123",
            "team/audio-embeddings/abc123",
        ),
        (
            "https://wandb.ai/team/audio-embeddings/runs/abc123/overview?nw=nwuser",
            "team/audio-embeddings/abc123",
        ),
    ],
)
def test_wandb_run_reference_accepts_path_or_url(
    reference: str,
    expected: str,
) -> None:
    assert normalize_wandb_run_reference(reference) == expected


def test_wandb_run_reference_rejects_extra_path_components() -> None:
    with pytest.raises(ValueError, match="entity/project/run_id"):
        normalize_wandb_run_reference("team/audio-embeddings/abc123/extra")


def test_temporary_wandb_run_cleanup_retries_enotempty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_run = tmp_path / ".wandb-hear-run-test"
    (temporary_run / "checkpoints").mkdir(parents=True)
    real_rmtree = hear_export.shutil.rmtree
    attempts = 0

    def flaky_rmtree(path: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", path)
        real_rmtree(path)

    monkeypatch.setattr(hear_export.shutil, "rmtree", flaky_rmtree)

    hear_export._cleanup_temporary_run(temporary_run)

    assert attempts == 2
    assert not temporary_run.exists()


def test_wandb_run_download_fetches_only_export_inputs(tmp_path: Path) -> None:
    contents = {
        ".hydra/config.yaml": "model:\n  _target_: example.Model\n",
        ".hydra/overrides.yaml": "- experiment=best_rq_2/default\n",
        "checkpoints/last.safetensors": "checkpoint-bytes",
        "media/large-audio.wav": "must-not-download",
    }
    requested_names: list[str] = []

    class FakeFile:
        def __init__(self, name: str) -> None:
            self.name = name

        def download(self, root: str, **kwargs: object):
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents[self.name])
            return path.open()

    class FakeRun:
        name = "best-rq-2-1_audioset_200k"

        def files(self, *, names: list[str]):
            requested_names.extend(names)
            return [FakeFile(name) for name in names if name in contents]

    class FakeApi:
        def __init__(self) -> None:
            self.requested_run: str | None = None

        def run(self, path: str) -> FakeRun:
            self.requested_run = path
            return FakeRun()

    api = FakeApi()

    downloaded = download_wandb_training_run(
        "https://wandb.ai/team/audio-embeddings/runs/abc123",
        tmp_path,
        api=api,
    )

    assert api.requested_run == "team/audio-embeddings/abc123"
    assert requested_names == [
        ".hydra/config.yaml",
        ".hydra/overrides.yaml",
        "checkpoints/last.safetensors",
    ]
    assert downloaded.training_run_dir == tmp_path
    assert downloaded.checkpoint_path == tmp_path / "checkpoints/last.safetensors"
    assert downloaded.source_checkpoint_name == "checkpoints/last.safetensors"
    assert downloaded.experiment_name == "best-rq-2-1_audioset_200k"
    assert not (tmp_path / "media/large-audio.wav").exists()


def test_wandb_run_download_reports_byte_progress_for_every_file(
    tmp_path: Path,
) -> None:
    contents = {
        ".hydra/config.yaml": b"config",
        ".hydra/overrides.yaml": b"overrides",
        "checkpoints/last.safetensors": b"weights",
    }
    events: list[WandbDownloadProgress] = []

    class FakeFile:
        def __init__(self, name: str) -> None:
            self.name = name
            self.size = len(contents[name])

        def download(self, root: str, **kwargs: object):
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = contents[self.name]
            if self.name == "checkpoints/last.safetensors":
                with path.open("wb") as handle:
                    midpoint = len(payload) // 2
                    handle.write(payload[:midpoint])
                    handle.flush()
                    time.sleep(0.15)
                    handle.write(payload[midpoint:])
            else:
                path.write_bytes(payload)
            return path.open("rb")

    class FakeRun:
        name = "progress-run"

        def files(self, *, names: list[str]):
            return [FakeFile(name) for name in names]

    class FakeApi:
        def run(self, path: str) -> FakeRun:
            return FakeRun()

    download_wandb_training_run(
        "team/audio-embeddings/abc123",
        tmp_path,
        api=FakeApi(),
        progress_callback=events.append,
    )

    for name, payload in contents.items():
        file_events = [event for event in events if event.file_name == name]
        assert file_events[0] == WandbDownloadProgress(
            name, 0, len(payload), "download"
        )
        assert file_events[-1] == WandbDownloadProgress(
            name,
            len(payload),
            len(payload),
            "complete",
        )
    checkpoint_events = [
        event for event in events if event.file_name == "checkpoints/last.safetensors"
    ]
    assert any(
        0 < event.completed_bytes < event.total_bytes for event in checkpoint_events
    )


def test_wandb_run_download_rejects_missing_export_inputs(tmp_path: Path) -> None:
    class IncompleteRun:
        name = "incomplete-run"

        def files(self, *, names: list[str] | None = None):
            return []

    class FakeApi:
        def run(self, path: str) -> IncompleteRun:
            return IncompleteRun()

    with pytest.raises(FileNotFoundError, match="checkpoints/last.safetensors"):
        download_wandb_training_run(
            "team/audio-embeddings/abc123",
            tmp_path,
            api=FakeApi(),
        )


def test_wandb_run_download_converts_last_ckpt_when_safetensors_is_missing(
    tmp_path: Path,
) -> None:
    checkpoint = {
        "state_dict": {"encoder.weight": torch.ones(2, 2)},
        "global_step": 17,
        "hear_provenance": {"wandb_run_name": "legacy-run"},
    }
    requested_names: list[list[str]] = []

    class FakeFile:
        def __init__(self, name: str) -> None:
            self.name = name
            self.size = 0 if name == "checkpoints/last.safetensors" else None

        def download(self, root: str, **kwargs: object):
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.name == "checkpoints/last.ckpt":
                torch.save(checkpoint, path)
            else:
                path.write_text("model: {}\n")
            return path.open("rb")

    class FakeRun:
        name = "legacy-run"

        def files(self, *, names: list[str]):
            requested_names.append(names)
            available = {
                ".hydra/config.yaml",
                ".hydra/overrides.yaml",
                "checkpoints/last.safetensors",
                "checkpoints/last.ckpt",
            }
            return [FakeFile(name) for name in names if name in available]

    class FakeApi:
        def run(self, path: str) -> FakeRun:
            return FakeRun()

    downloaded = download_wandb_training_run(
        "team/audio-embeddings/legacy",
        tmp_path,
        api=FakeApi(),
    )

    assert requested_names == [
        [
            ".hydra/config.yaml",
            ".hydra/overrides.yaml",
            "checkpoints/last.safetensors",
        ],
        ["checkpoints/last.ckpt"],
    ]
    assert downloaded.source_checkpoint_name == "checkpoints/last.ckpt"
    assert downloaded.checkpoint_path == tmp_path / "checkpoints/last.safetensors"
    with safe_open(downloaded.checkpoint_path, framework="pt", device="cpu") as handle:
        assert handle.metadata() == {
            "global_step": "17",
            "wandb_run_name": "legacy-run",
        }
        assert torch.equal(handle.get_tensor("encoder.weight"), torch.ones(2, 2))


@pytest.mark.parametrize(
    ("checkpoint_name", "recorded_checkpoint_name"),
    [
        ("checkpoints/last.safetensors", None),
        ("checkpoints/last.safetensors", "checkpoints/last.ckpt"),
        ("checkpoints/best.safetensors", "checkpoints/best.safetensors"),
        (
            "checkpoints/last.safetensors",
            "wsd_artifacts/final/target-000000010-fork-000000008-cooldown-000000002.safetensors",
        ),
    ],
)
def test_wandb_export_reuses_an_existing_local_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_name: str,
    recorded_checkpoint_name: str | None,
) -> None:
    output_dir = tmp_path / "artifacts"
    artifact = output_dir / "experiment__sha-12345678"
    artifact.mkdir(parents=True)
    wandb_run = {
        "name": "experiment",
        "path": "team/audio-embeddings/abc123",
    }
    if recorded_checkpoint_name is not None:
        wandb_run["checkpoint_name"] = recorded_checkpoint_name
    manifest = {
        "wandb_run": wandb_run,
        "checkpoint": {"source_name": PurePosixPath(checkpoint_name).name},
    }
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(hear_export, "load_hear_manifest", lambda path: manifest)

    class NoDownloadApi:
        def run(self, path: str):
            raise AssertionError(f"W&B should not be queried for cached run {path}")

    resolved = export_wandb_run_artifact(
        "https://wandb.ai/team/audio-embeddings/runs/abc123",
        output_dir=output_dir,
        checkpoint_name=checkpoint_name,
        api=NoDownloadApi(),
    )

    assert resolved == artifact


def test_export_cli_accepts_exactly_one_local_or_wandb_source() -> None:
    parser = build_parser()

    wandb_args = parser.parse_args(["--wandb-run", "team/audio-embeddings/abc123"])

    assert wandb_args.wandb_run == "team/audio-embeddings/abc123"
    assert wandb_args.checkpoint is None
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--wandb-run",
                "team/audio-embeddings/abc123",
                "--checkpoint",
                "last.safetensors",
            ]
        )


def test_export_cli_downloads_wandb_run_then_exports_portable_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_export_wandb_run(
        run_reference: str,
        **kwargs: object,
    ) -> Path:
        captured["run_reference"] = run_reference
        captured.update(kwargs)
        artifact = tmp_path / "artifacts" / "portable"
        artifact.mkdir(parents=True)
        (artifact / "manifest.json").write_text(
            """{
  "experiment_name": "best-rq-2-1_audioset_200k",
  "adapter": {
    "adapter_key": "spectrogram-patch",
    "model_target": "example.Model",
    "sample_rate": 16000
  }
}
"""
        )
        return artifact

    monkeypatch.setattr(
        export_cli,
        "export_wandb_run_artifact",
        fake_export_wandb_run,
    )

    export_cli.main(
        [
            "--wandb-run",
            "https://wandb.ai/team/audio-embeddings/runs/abc123",
            "--output-dir",
            str(tmp_path / "artifacts"),
        ]
    )

    assert captured["run_reference"] == (
        "https://wandb.ai/team/audio-embeddings/runs/abc123"
    )
    assert captured["output_dir"] == tmp_path / "artifacts"
    assert captured["checkpoint_name"] == "checkpoints/last.safetensors"
    assert callable(captured["progress_callback"])


WSD_CHECKPOINT = (
    "wsd_artifacts/final/target-000000010-fork-000000008-cooldown-000000002.safetensors"
)


def _file_api(contents: dict[str, bytes]):
    downloads = []

    class File:
        def __init__(self, name):
            self.name = name
            self.size = len(contents[name])

        def download(self, root, **kwargs):
            downloads.append(self.name)
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents[self.name])
            return path.open("rb")

    class Run:
        name = "tiny-wsd-target"
        config = {"target_sample_rate": 16000}

        def files(self, names=None):
            return [File(name) for name in contents if names is None or name in names]

    return SimpleNamespace(run=lambda path: Run()), downloads


@pytest.fixture
def archived_wsd_metadata(monkeypatch):
    # A minimal historical Hydra tree, deliberately independent of today's presets.
    historical_config = {
        "paths": {"root_dir": "unused"},
        "model": {
            "_target_": "historical.Model",
            "lr_scheduler": {
                "type": "warmup_stable_decay",
                "warmup_steps": 2,
                "target_steps": [10],
                "cooldown_steps": 2,
            },
            "sample_rate": "${data.target_sample_rate}",
        },
        "trainer": {"max_steps": 100},
        "data": {"target_sample_rate": 8000},
    }
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        for name, payload in {
            "configs/train.yaml": OmegaConf.to_yaml(historical_config),
            "configs/experiment/tiny.yaml": "# @package _global_\n{}\n",
        }.items():
            data = payload.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

    def archive_run(command, **kwargs):
        assert command == ["git", "archive", "a" * 40, "configs"]
        return subprocess.CompletedProcess(command, 0, archive_bytes.getvalue())

    monkeypatch.setattr(wsd_config.subprocess, "run", archive_run)
    return json.dumps(
        {
            "git": {"commit": "a" * 40},
            "args": ["+experiment=tiny"],
        }
    ).encode()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_wsd_download_selects_final_and_recovers_legacy_config(
    tmp_path,
    archived_wsd_metadata,
    legacy,
    explicit,
):
    contents = {
        WSD_CHECKPOINT: b"weights",
        "wandb-metadata.json": archived_wsd_metadata,
        ".hydra/config.yaml": b"" if legacy else b"model: {source: uploaded}\n",
        ".hydra/overrides.yaml": b"" if legacy else b"[]\n",
        "media/audio.wav": b"not-needed",
    }
    api, downloads = _file_api(contents)
    result = download_wandb_training_run(
        "team/project/run",
        tmp_path,
        api=api,
        checkpoint_name=WSD_CHECKPOINT if explicit else "checkpoints/last.safetensors",
    )
    assert result.checkpoint_path == tmp_path / WSD_CHECKPOINT
    assert result.source_checkpoint_name == WSD_CHECKPOINT
    assert "media/audio.wav" not in downloads
    config = OmegaConf.load(tmp_path / ".hydra/config.yaml")
    if legacy:
        assert downloads == ["wandb-metadata.json", WSD_CHECKPOINT]
        assert config.model._target_ == "historical.Model"
        assert config.model.sample_rate == 16000
        assert config.trainer.max_steps == 10
        assert config.model.lr_scheduler.decay_start_step == 8
        assert config.config_recovery.git_revision == "a" * 40
        assert OmegaConf.load(tmp_path / ".hydra/overrides.yaml") == [
            "+experiment=tiny"
        ]
    else:
        assert config.model.source == "uploaded"
        assert "wandb-metadata.json" not in downloads


def test_wsd_download_rejects_ambiguous_final_checkpoints(tmp_path):
    api, downloads = _file_api(
        {
            WSD_CHECKPOINT: b"weights",
            WSD_CHECKPOINT.replace("target-000000010", "target-000000020"): b"weights",
        }
    )
    with pytest.raises(ValueError, match="--wandb-checkpoint"):
        download_wandb_training_run("team/project/run", tmp_path, api=api)
    assert not downloads


def test_wsd_recovery_rejects_wrong_plan_before_downloading_weights(
    tmp_path,
    archived_wsd_metadata,
):
    api, downloads = _file_api(
        {
            WSD_CHECKPOINT.replace("fork-000000008", "fork-000000007"): b"weights",
            "wandb-metadata.json": archived_wsd_metadata,
        }
    )
    with pytest.raises(ValueError, match="does not match"):
        download_wandb_training_run("team/project/run", tmp_path, api=api)
    assert downloads == ["wandb-metadata.json"]


def test_wsd_recovery_requires_recorded_git_history(
    tmp_path,
    archived_wsd_metadata,
    monkeypatch,
):
    api, downloads = _file_api(
        {
            WSD_CHECKPOINT: b"weights",
            "wandb-metadata.json": archived_wsd_metadata,
        }
    )
    monkeypatch.setattr(
        wsd_config.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, b""),
    )
    with pytest.raises(ValueError, match="must be available locally"):
        download_wandb_training_run("team/project/run", tmp_path, api=api)
    assert downloads == ["wandb-metadata.json"]
