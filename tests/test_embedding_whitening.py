from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from src.callbacks.safetensors_callback import convert_checkpoint_to_safetensors
from src.hear.adapters import (
    SpectrogramPatchAdapter,
    build_encoder_adapter,
    resolve_adapter_spec,
)


def test_fit_export_and_apply_independent_whitening(tmp_path: Path) -> None:
    data = tmp_path / "balanced.h5"
    rate, count, dim = 100, 7, 8
    config = {
        "model": {
            "_target_": "src.models.best_rq22_module.BestRQ22Module",
            "spectrogram_adjustment_mode": "truncate",
            "net": {
                "spectrogram": {
                    "sample_rate": rate,
                    "n_fft": 32,
                    "hop_length": 10,
                    "n_mels": 8,
                    "f_max": 50,
                },
                "patch_embed": {
                    "img_size": [8, 100],
                    "patch_size": [8, 4],
                    "embed_dim": dim,
                },
                "encoder": {
                    "embed_dim": dim,
                    "num_heads": 2,
                    "num_patches": 25,
                    "depth": 2,
                    "residual_type": "dca",
                },
            },
        },
        "whitening": {
            "data_path": str(data),
            "batch_size": 3,
            "ridge_factor": 0.1,
            "expected_clips": count,
        },
    }
    rng = np.random.default_rng(42)
    pcm = rng.integers(-30000, 30000, size=(count, rate * 10), dtype=np.int16)
    scales = np.linspace(1, 1.4, count, dtype=np.float32)
    with h5py.File(data, "w") as f:
        f.attrs["sample_rate"] = rate
        f["waveform"], f["waveform_scale"] = pcm, scales
    adapter = SpectrogramPatchAdapter(config, resolve_adapter_spec(config)).eval()
    source = tmp_path / "final.ckpt"
    torch.save({"state_dict": adapter.state_dict(), "global_step": 10}, source)
    output = convert_checkpoint_to_safetensors(source, whitening_config=config)
    state = load_file(output)
    calibrated = build_encoder_adapter(config, state)
    audio = torch.from_numpy(pcm).float().div(32768) * torch.from_numpy(scales)[:, None]
    with torch.no_grad(), safe_open(output, framework="pt") as fit:
        raw = [adapter.extract(clip, preset_name="native_one_phase") for clip in audio]
        result = calibrated.extract(audio[0], preset_name="native_one_phase")
        assert fit.metadata()["global_step"] == "10"
        for level, values, example, actual in (
            (
                "clip",
                torch.stack([r.scene_embedding for r in raw]),
                raw[0].scene_embedding,
                result.scene_embedding,
            ),
            (
                "frame",
                torch.cat([r.timestamp_embeddings for r in raw]),
                raw[0].timestamp_embeddings,
                result.timestamp_embeddings,
            ),
        ):
            mean = state[f"whitening.{level}.mean"]
            proj = state[f"whitening.{level}.projection"]
            torch.testing.assert_close(mean, values.mean(0))
            assert int(fit.metadata()[f"whitening.{level}.count"]) == len(values)
            cov = values.double().T.cov()
            ridge = 0.1 * cov.diag().mean()
            torch.testing.assert_close(
                proj.double().T @ (cov + torch.eye(dim) * ridge) @ proj.double(),
                torch.eye(dim, dtype=torch.float64),
                atol=2e-5,
                rtol=0,
            )
            torch.testing.assert_close(
                actual, F.normalize((example - mean) @ proj, dim=-1)
            )
