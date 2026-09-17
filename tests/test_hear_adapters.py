import functools

import pytest
import torch

from src.hear.adapters import build_encoder_adapter
from src.hear.adapters import resolve_adapter_spec
from src.hear.extraction import PRESETS
from src.hear.extraction import fuse_context_windows
from src.hear.extraction import merge_phases
from src.models.best_rq2_module import BestRQ2Module
from src.models.best_rq3_module import BestRQ3Module


@pytest.mark.parametrize(
    ("target", "adapter_key", "encoder_prefix"),
    [
        (
            "src.models.audio_jepa_module.AudioJEPAModule",
            "spectrogram_patch",
            "student",
        ),
        (
            "src.models.rqa_jepa_module.RQAJEPAModule",
            "spectrogram_patch",
            "student",
        ),
        (
            "src.models.best_rq_module.BestRQModule",
            "spectrogram_patch",
            "encoder",
        ),
        (
            "src.models.best_rq2_module.BestRQ2Module",
            "spectrogram_patch",
            "encoder",
        ),
        (
            "src.models.best_rq22_module.BestRQ22Module",
            "spectrogram_patch",
            "encoder",
        ),
        (
            "src.models.best_rq23_module.BestRQ23Module",
            "spectrogram_patch",
            "encoder",
        ),
        (
            "src.models.best_rq3_module.BestRQ3Module",
            "waveform_conv",
            "encoder",
        ),
    ],
)
def test_current_models_resolve_to_hear_adapters(
    target: str,
    adapter_key: str,
    encoder_prefix: str,
) -> None:
    net = {
        "encoder": {"embed_dim": 32, "num_patches": 16},
        "sampling": {"sample_rate": 16_000},
        "feature_encoder": {
            "conv_layers_spec": [(32, 4, 2)],
            "in_channels": 1,
        },
    }
    if adapter_key == "spectrogram_patch":
        net |= {
            "spectrogram": {"sample_rate": 16_000},
            "patch_embed": {
                "img_size": [32, 16],
                "patch_size": [32, 4],
                "embed_dim": 32,
            },
        }
    config = {
        "data": {"target_sample_rate": 16_000},
        "model": {"_target_": target, "net": net},
    }

    spec = resolve_adapter_spec(config)

    assert spec.adapter_key == adapter_key
    assert spec.encoder_prefix == encoder_prefix
    assert spec.sample_rate == 16_000
    assert spec.embedding_dim == 32


def test_adapter_resolution_rejects_sample_rate_mismatch() -> None:
    config = {
        "data": {"target_sample_rate": 32_000},
        "model": {
            "_target_": "src.models.best_rq2_module.BestRQ2Module",
            "net": {
                "spectrogram": {"sample_rate": 16_000},
                "patch_embed": {
                    "img_size": [32, 16],
                    "patch_size": [32, 4],
                    "embed_dim": 32,
                },
                "encoder": {"embed_dim": 32, "num_patches": 4},
            },
        },
    }

    with pytest.raises(ValueError, match="sampling-rate mismatch"):
        resolve_adapter_spec(config)


def test_overlapping_context_windows_average_each_token() -> None:
    tokens = torch.ones(1, 7, 3)
    calls: list[int] = []

    def encode(window: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        calls.append(window.shape[1])
        assert position_ids.shape == (window.shape[1],)
        return window

    embeddings = fuse_context_windows(
        tokens,
        max_context_tokens=4,
        overlap=0.5,
        encode_window=encode,
    )

    assert calls == [4, 4, 4]
    assert embeddings.shape == (7, 3)
    assert torch.equal(embeddings, torch.ones_like(embeddings))


def test_two_phases_are_interleaved_and_scene_pooling_is_phase_balanced() -> None:
    merged, timestamps, scene = merge_phases(
        [
            (torch.tensor([[1.0], [3.0]]), torch.tensor([0.0, 2.0])),
            (torch.tensor([[10.0]]), torch.tensor([1.0])),
        ]
    )

    assert PRESETS["overlap50_two_phase"].num_phases == 2
    assert timestamps.tolist() == [0.0, 1.0, 2.0]
    assert merged.squeeze(-1).tolist() == [1.0, 10.0, 3.0]
    assert scene.item() == pytest.approx(6.0)


def test_best_rq2_adapter_matches_native_forward_without_overlap() -> None:
    net = {
        "spectrogram": {
            "sample_rate": 16_000,
            "n_fft": 256,
            "win_length": 256,
            "hop_length": 64,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8_000,
        },
        "patch_embed": {
            "img_size": (32, 16),
            "patch_size": (32, 4),
            "in_chans": 1,
            "embed_dim": 32,
        },
        "masking": {
            "input_size": (32, 16),
            "patch_size": (32, 4),
            "mask_ratio": (0.5, 0.5),
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 4,
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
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
    adapter = build_encoder_adapter(config, module.state_dict()).eval()
    waveform = torch.randn(1, 640)

    with torch.inference_mode():
        expected = module(waveform.unsqueeze(0))
        output = adapter.extract(waveform, preset_name="native_one_phase")

    assert output.timestamp_embeddings.shape == expected.squeeze(0).shape
    assert torch.allclose(output.timestamp_embeddings, expected.squeeze(0), atol=1e-6)
    assert output.timestamps_ms.shape == (expected.shape[1],)
    assert output.scene_embedding.shape == (32,)

    student_state = {
        (
            f"student.{key.removeprefix('encoder.')}"
            if key.startswith("encoder.")
            else key
        ): value
        for key, value in module.state_dict().items()
    }
    for target in (
        "src.models.audio_jepa_module.AudioJEPAModule",
        "src.models.rqa_jepa_module.RQAJEPAModule",
    ):
        student_config = {
            **config,
            "model": {**config["model"], "_target_": target},
        }
        student_adapter = build_encoder_adapter(
            student_config,
            student_state,
        ).eval()
        with torch.inference_mode():
            student_output = student_adapter.extract(
                waveform,
                preset_name="native_one_phase",
            )
        assert torch.allclose(
            student_output.timestamp_embeddings,
            expected.squeeze(0),
            atol=1e-6,
        )


def test_best_rq3_adapter_matches_native_forward() -> None:
    net = {
        "feature_encoder": {
            "conv_layers_spec": [(16, 4, 2)],
            "in_channels": 1,
            "dropout": 0.0,
            "mode": "default",
            "conv_bias": False,
            "depthwise": False,
        },
        "masking": {
            "target_masks_per_context": 1,
            "target_prob": 0.5,
            "target_length": 2,
            "distance": 1,
        },
        "sampling": {
            "sample_rate": 16_000,
            "enabled": True,
            "num_sections": 1,
            "section_seconds": 1.0,
            "train_only": True,
            "eval_mode": "center_single",
            "loudness_target_dbfs": -14.0,
            "instance_norm": True,
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (1, 16),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (1, 16),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
    }
    module = BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        codebook_dim=8,
        vocab_size=64,
    ).eval()
    config = {
        "data": {"target_sample_rate": 16_000},
        "model": {
            "_target_": "src.models.best_rq3_module.BestRQ3Module",
            "net": net,
        },
    }
    adapter = build_encoder_adapter(config, module.state_dict()).eval()
    waveform = torch.randn(1, 20)

    with torch.inference_mode():
        expected = module(waveform.unsqueeze(0))
        output = adapter.extract(waveform, preset_name="native_one_phase")

    assert torch.allclose(output.timestamp_embeddings, expected.squeeze(0), atol=1e-6)
    assert output.timestamps_ms.shape == (expected.shape[1],)
