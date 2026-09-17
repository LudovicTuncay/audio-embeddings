import os
from pathlib import Path
import subprocess
import sys

import pytest


def _tiny_model_overrides() -> list[str]:
    """Overrides to keep fast-dev-run smoke tests lightweight on CPU."""
    return [
        "model.net.spectrogram.n_fft=256",
        "model.net.spectrogram.win_length_ms=16",
        "model.net.spectrogram.hop_length_ms=4",
        "model.net.spectrogram.n_mels=32",
        "model.net.patch_embed.img_size=[16,16]",
        "model.net.patch_embed.patch_size=[4,4]",
        "model.net.patch_embed.embed_dim=32",
        "model.net.masking.input_size=[16,16]",
        "model.net.masking.patch_size=[4,4]",
        "model.net.encoder.embed_dim=32",
        "model.net.encoder.depth=1",
        "model.net.encoder.num_heads=4",
        "model.net.encoder.mlp_ratio=2.0",
        "model.net.encoder.num_patches=16",
        "model.net.encoder.pos_embed_type=rope",
        "model.net.predictor.embed_dim=32",
        "model.net.predictor.depth=1",
        "model.net.predictor.num_heads=4",
        "model.net.predictor.mlp_ratio=2.0",
        "model.net.predictor.num_patches=16",
        "model.net.predictor.pos_embed_type=rope",
    ]


def _tiny_waveform_model_overrides() -> list[str]:
    """Overrides to keep BEST-RQ-3 smoke tests lightweight on CPU."""
    return [
        'model.net.feature_encoder.conv_layers_spec="[(16, 4, 2)]"',
        "model.net.masking.target_masks_per_context=2",
        "model.net.masking.target_prob=0.2",
        "model.net.masking.target_length=4",
        "model.net.sampling.section_seconds=0.04",
        "model.net.sampling.num_sections=2",
        "model.net.encoder.embed_dim=32",
        "model.net.encoder.depth=1",
        "model.net.encoder.num_heads=4",
        "model.net.encoder.mlp_ratio=2.0",
        "model.net.encoder.num_patches=319",
        "model.net.encoder.img_size=[1,319]",
        "model.net.encoder.patch_size=[1,1]",
        "model.net.predictor.embed_dim=32",
        "model.net.predictor.depth=1",
        "model.net.predictor.num_heads=4",
        "model.net.predictor.mlp_ratio=2.0",
        "model.net.predictor.num_patches=319",
        "model.net.predictor.img_size=[1,319]",
        "model.net.predictor.patch_size=[1,1]",
    ]


def _run_train_command(
    tmp_path: Path,
    extra_overrides: list[str],
    trainer_overrides: list[str] | None = None,
    model_overrides: list[str] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        "src/train.py",
        "data=mock_audioset",
        "trainer=cpu",
        "logger=[]",
        "callbacks=none",
        "test=false",
        "extras.enforce_tags=false",
        "extras.print_config=false",
        "data.batch_size=2",
        "data.max_audio_length_sec=0.2",
        f"hydra.run.dir={tmp_path}",
    ]
    if trainer_overrides is None:
        trainer_overrides = ["+trainer.fast_dev_run=true"]
    if model_overrides is None:
        model_overrides = _tiny_model_overrides()
    env = os.environ.copy()
    if env_overrides is not None:
        env.update(env_overrides)
    command.extend(trainer_overrides)
    command.extend(model_overrides)
    command.extend(extra_overrides)
    return subprocess.run(
        command,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _single_step_trainer_overrides() -> list[str]:
    return [
        "+trainer.max_steps=1",
        "+trainer.max_epochs=1",
        "+trainer.limit_train_batches=1",
        "+trainer.limit_val_batches=0",
        "+trainer.num_sanity_val_steps=0",
    ]


def _single_step_existing_max_steps_trainer_overrides() -> list[str]:
    return [
        "trainer.max_steps=1",
        "+trainer.max_epochs=1",
        "+trainer.limit_train_batches=1",
        "+trainer.limit_val_batches=0",
        "+trainer.num_sanity_val_steps=0",
    ]


def test_train_fast_dev_run_cpu(tmp_path: Path) -> None:
    """Train entrypoint should complete a fast-dev-run on CPU."""
    result = _run_train_command(tmp_path=tmp_path, extra_overrides=[])

    assert result.returncode == 0, result.stderr
    assert "Starting training!" in result.stdout


@pytest.mark.slow
@pytest.mark.integration
def test_train_best_rq2_rope_one_step_cpu(tmp_path: Path) -> None:
    """BEST-RQ-2 should compose and train for one RoPE step on CPU mock data."""
    result = _run_train_command(
        tmp_path=tmp_path,
        extra_overrides=[
            "model=best_rq2",
            "model.codebook_dim=8",
            "model.vocab_size=64",
        ],
        trainer_overrides=_single_step_trainer_overrides(),
    )

    assert result.returncode == 0, result.stderr
    assert (
        "Instantiating model <src.models.best_rq2_module.BestRQ2Module>"
        in result.stdout
    )
    assert "Starting training!" in result.stdout


@pytest.mark.slow
@pytest.mark.integration
def test_train_best_rq2_clustered_noise_one_step_cpu(tmp_path: Path) -> None:
    """BEST-RQ-2 should train for one CPU step with clustered patch masking."""
    result = _run_train_command(
        tmp_path=tmp_path,
        extra_overrides=[
            "model=best_rq2",
            "model.codebook_dim=8",
            "model.vocab_size=64",
            "model.net.masking.noise_type=clustered",
        ],
        trainer_overrides=_single_step_trainer_overrides(),
    )

    assert result.returncode == 0, result.stderr
    assert (
        "Instantiating model <src.models.best_rq2_module.BestRQ2Module>"
        in result.stdout
    )
    assert "Starting training!" in result.stdout


@pytest.mark.slow
@pytest.mark.integration
def test_train_best_rq2_muon_one_step_cpu(tmp_path: Path) -> None:
    """BEST-RQ-2 should train for one CPU step with Muon enabled."""
    result = _run_train_command(
        tmp_path=tmp_path,
        extra_overrides=[
            "experiment=best_rq_2/audioset/optimizer/muon",
            "data=mock_audioset",
            "trainer=cpu",
            "logger=[]",
            "callbacks=none",
            "data.num_workers=0",
            "data.pin_memory=false",
            "model.codebook_dim=8",
            "model.vocab_size=64",
            "model.optimizer.adamw.lr=5e-4",
        ],
        trainer_overrides=_single_step_existing_max_steps_trainer_overrides(),
    )

    assert result.returncode == 0, result.stderr
    assert (
        "Instantiating model <src.models.best_rq2_module.BestRQ2Module>"
        in result.stdout
    )
    assert "Starting training!" in result.stdout


@pytest.mark.slow
@pytest.mark.integration
def test_train_best_rq3_muon_one_step_cpu(tmp_path: Path) -> None:
    """BEST-RQ-3 should train for one CPU step with Muon enabled."""
    result = _run_train_command(
        tmp_path=tmp_path,
        extra_overrides=[
            "experiment=best_rq_3/audioset/optimizer/muon",
            "data=mock_audioset",
            "trainer=cpu",
            "logger=[]",
            "callbacks=none",
            "data.num_workers=0",
            "data.pin_memory=false",
            "model.codebook_dim=8",
            "model.vocab_size=64",
            "model.optimizer.adamw.lr=5e-4",
        ],
        trainer_overrides=_single_step_existing_max_steps_trainer_overrides(),
        model_overrides=_tiny_waveform_model_overrides(),
    )

    assert result.returncode == 0, result.stderr
    assert (
        "Instantiating model <src.models.best_rq3_module.BestRQ3Module>"
        in result.stdout
    )
    assert "Starting training!" in result.stdout


@pytest.mark.slow
def test_train_fast_dev_run_checkpoint_dir_created(tmp_path: Path) -> None:
    """When checkpoint callback is enabled, the run should create a checkpoint folder."""
    result = _run_train_command(
        tmp_path=tmp_path,
        extra_overrides=[
            "callbacks=default",
            "callbacks.device_stats=null",
            "callbacks.visualization=null",
            "callbacks.safetensors=null",
            "callbacks.model_checkpoint.save_last=true",
            "callbacks.model_checkpoint.save_top_k=0",
        ],
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "checkpoints").exists()
