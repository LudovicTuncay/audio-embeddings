import functools
import json
from pathlib import Path

import torch
from safetensors import safe_open

from src.callbacks.safetensors_callback import SafetensorsCallback
from src.hear.artifacts import export_hear_artifact
from src.hear.artifacts import load_hear_artifact
from src.hear.model import get_scene_embeddings
from src.hear.model import get_timestamp_embeddings
from src.hear.model import load_model
from src.models.best_rq2_module import BestRQ2Module


def _tiny_config() -> tuple[dict, BestRQ2Module]:
    net = {
        "spectrogram": {
            "sample_rate": 16_000,
            "n_fft": 64,
            "win_length": 64,
            "hop_length": 16,
            "n_mels": 16,
            "f_min": 0,
            "f_max": 8_000,
        },
        "patch_embed": {
            "img_size": (16, 16),
            "patch_size": (16, 4),
            "in_chans": 1,
            "embed_dim": 16,
        },
        "masking": {
            "input_size": (16, 16),
            "patch_size": (16, 4),
            "mask_ratio": (0.5, 0.5),
        },
        "encoder": {
            "embed_dim": 16,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 4,
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 16,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 4,
            "pos_embed_type": "rope",
        },
    }
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        codebook_dim=8,
        vocab_size=64,
        spectrogram_adjustment_mode="truncate",
    ).eval()
    config = {
        "data": {"target_sample_rate": 16_000},
        "model": {
            "_target_": "src.models.best_rq2_module.BestRQ2Module",
            "spectrogram_adjustment_mode": "truncate",
            "net": net,
        },
    }
    return config, module


def test_portable_artifact_uses_experiment_name_and_loads_inference_only(
    tmp_path: Path,
) -> None:
    config, module = _tiny_config()
    config["config_recovery"] = {
        "source": "wandb-metadata.json",
        "git_revision": "a" * 40,
    }
    checkpoint = tmp_path / "best-step-000123.ckpt"
    torch.save(
        {
            "state_dict": module.state_dict(),
            "global_step": 123,
            "hear_provenance": {"git_revision": "training-revision-abc123"},
        },
        checkpoint,
    )

    artifact_path = export_hear_artifact(
        checkpoint_path=checkpoint,
        training_config=config,
        experiment_name="best-rq-2-1_audioset_mask80",
        training_experiment="best_rq_2_1/masking/80",
        wandb_run_path="team/audio-embeddings/run123",
        wandb_checkpoint_name="checkpoints/last.safetensors",
        output_dir=tmp_path / "artifacts",
        validation_seconds=0.05,
    )
    manifest = json.loads((artifact_path / "manifest.json").read_text())
    loaded, loaded_manifest = load_hear_artifact(artifact_path)
    reused_path = export_hear_artifact(
        checkpoint_path=checkpoint,
        training_config=config,
        experiment_name="best-rq-2-1_audioset_mask80",
        training_experiment="best_rq_2_1/masking/80",
        wandb_run_path="team/audio-embeddings/run123",
        wandb_checkpoint_name="checkpoints/last.safetensors",
        output_dir=tmp_path / "artifacts",
        validation_seconds=0.05,
        reuse_existing=True,
    )

    assert artifact_path.name.startswith("best-rq-2-1_audioset_mask80__step-123-")
    assert reused_path == artifact_path
    assert manifest["experiment_name"] == "best-rq-2-1_audioset_mask80"
    assert manifest["adapter"]["model_target"].endswith("BestRQ2Module")
    assert manifest["checkpoint"]["step"] == 123
    assert manifest["git_revision"] == "training-revision-abc123"
    assert manifest["config_recovery"] == config["config_recovery"]
    assert "exporter_git_revision" in manifest
    assert manifest["wandb_run"] == {
        "checkpoint_name": "checkpoints/last.safetensors",
        "name": "best-rq-2-1_audioset_mask80",
        "path": "team/audio-embeddings/run123",
    }
    assert loaded_manifest == manifest
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    assert set(loaded.state_dict()).isdisjoint(
        {key for key in module.state_dict() if key.startswith("predictor.")}
    )

    api_model = load_model(artifact_path, extraction_preset="native_one_phase")
    audio = torch.zeros(2, 800)
    scenes = get_scene_embeddings(audio, api_model)
    timestamps, times_ms = get_timestamp_embeddings(audio, api_model)
    assert scenes.shape == (2, 16)
    assert timestamps.shape[:2] == times_ms.shape
    assert timestamps.shape[0] == 2


def test_training_safetensors_contains_compact_hear_provenance(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "last.ckpt"
    torch.save(
        {
            "state_dict": {"encoder.weight": torch.ones(2, 2)},
            "global_step": 42,
            "hear_provenance": {
                "wandb_run_name": "best-rq-2-1-real-run",
                "model_sample_rate": "16000",
            },
        },
        checkpoint_path,
    )
    SafetensorsCallback()._convert_checkpoints(tmp_path)

    safetensors_path = tmp_path / "last.safetensors"
    with safe_open(safetensors_path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    sidecar = json.loads((tmp_path / "last.safetensors.provenance.json").read_text())
    assert metadata["wandb_run_name"] == "best-rq-2-1-real-run"
    assert metadata["global_step"] == "42"
    assert sidecar["checkpoint_sha256"]
    assert sidecar["safetensors_sha256"]
