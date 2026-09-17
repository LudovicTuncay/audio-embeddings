from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from src.data.audioset_datamodule import AudioSetDataset
from src.data.audioset_datamodule import AudioSetDataModule
from src.data.audioset_datamodule import BlockShuffleSampler
from src.data.audio_utils import DatasetResamplerCropper
from src.data.audio_utils import collate_audio_batch
from src.models.audio_jepa_module import AudioJEPAModule


def test_collate_audio_batch_pad_mode() -> None:
    batch = [
        {"waveform": torch.ones(1, 3), "index": 1},
        {"waveform": torch.ones(1, 5), "index": 2},
    ]

    collated = collate_audio_batch(batch=batch, mode="pad")

    assert collated["waveform"].shape == (2, 1, 5)
    assert collated["index"].shape == (2,)
    assert collated["index"].tolist() == [1, 2]


def test_collate_audio_batch_truncate_mode() -> None:
    batch = [
        {"waveform": torch.ones(1, 6), "meta": "a"},
        {"waveform": torch.ones(1, 4), "meta": "b"},
    ]

    collated = collate_audio_batch(batch=batch, mode="truncate")

    assert collated["waveform"].shape == (2, 1, 4)
    assert collated["meta"] == ["a", "b"]


def test_collate_audio_batch_include_exclude_keys() -> None:
    batch = [
        {"waveform": torch.ones(1, 3), "index": 1, "audio_name": "x"},
        {"waveform": torch.ones(1, 3), "index": 2, "audio_name": "y"},
    ]

    collated = collate_audio_batch(
        batch=batch,
        include_keys=["index", "audio_name"],
        exclude_keys=["audio_name"],
    )

    assert "index" in collated
    assert "audio_name" not in collated
    assert "waveform" in collated


def test_collate_audio_batch_raises_on_empty_batch() -> None:
    with pytest.raises(ValueError, match="Empty batch"):
        collate_audio_batch(batch=[])


def test_collate_audio_batch_raises_on_invalid_mode() -> None:
    batch = [{"waveform": torch.ones(1, 4)}]

    with pytest.raises(ValueError, match="Unknown mode"):
        collate_audio_batch(batch=batch, mode="invalid")


def test_dataset_resampler_cropper_same_sample_rate_crops_to_max_length() -> None:
    np.random.seed(0)
    cropper = DatasetResamplerCropper(target_sr=16000, max_length=100)
    waveform = torch.randn(300)

    output = cropper(waveform, source_sr=16000)

    assert output.shape[-1] == 100
    assert len(cropper.resamplers) == 0


def test_dataset_resampler_cropper_reuses_resampler_cache() -> None:
    np.random.seed(0)
    cropper = DatasetResamplerCropper(target_sr=16000, max_length=80)
    waveform = torch.randn(320)

    _ = cropper(waveform, source_sr=32000)
    _ = cropper(waveform, source_sr=32000)

    assert 32000 in cropper.resamplers
    assert len(cropper.resamplers) == 1


def test_dataset_resampler_cropper_short_input_is_returned_as_is() -> None:
    cropper = DatasetResamplerCropper(target_sr=16000, max_length=100)
    waveform = torch.randn(80)

    output = cropper(waveform, source_sr=16000)

    assert output.shape[-1] == 80
    assert torch.equal(output, waveform)


def test_dataset_resampler_cropper_max_energy_selects_highest_energy_window() -> None:
    cropper = DatasetResamplerCropper(
        target_sr=16000,
        max_length=8,
        crop_mode="max energy",
        energy_hop_sec=4 / 16000,
    )
    waveform = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0]
    )

    output = cropper(waveform, source_sr=16000)

    expected = torch.tensor([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0])
    assert torch.equal(output, expected)


def test_dataset_resampler_cropper_min_energy_selects_lowest_energy_window() -> None:
    cropper = DatasetResamplerCropper(
        target_sr=16000,
        max_length=8,
        crop_mode="min energy",
        energy_hop_sec=4 / 16000,
    )
    waveform = torch.tensor(
        [4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]
    )

    output = cropper(waveform, source_sr=16000)

    expected = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0])
    assert torch.equal(output, expected)


def test_dataset_resampler_cropper_energy_crop_works_with_resampling() -> None:
    cropper = DatasetResamplerCropper(
        target_sr=16000,
        max_length=20,
        crop_mode="max energy",
        energy_hop_sec=5 / 8000,
    )
    waveform = torch.cat([torch.zeros(10), torch.ones(10), torch.zeros(10)])

    output = cropper(waveform, source_sr=8000)

    assert output.shape[-1] == 20
    assert output.mean().item() > 0.5


def test_dataset_resampler_cropper_rejects_invalid_crop_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported crop_mode"):
        DatasetResamplerCropper(target_sr=16000, max_length=100, crop_mode="energy")


def test_dataset_resampler_cropper_rejects_invalid_energy_mode() -> None:
    cropper = DatasetResamplerCropper(target_sr=16000, max_length=100)

    with pytest.raises(ValueError, match="Unsupported energy mode"):
        cropper.crop_energy(torch.ones(120), crop_length=100, hop_length=10, mode="mid")


def test_dataset_resampler_cropper_rejects_non_positive_energy_hop() -> None:
    with pytest.raises(ValueError, match="energy_hop_sec must be > 0"):
        DatasetResamplerCropper(
            target_sr=16000, max_length=100, crop_mode="max energy", energy_hop_sec=0.0
        )


def test_audioset_collate_variable_length_and_model_step() -> None:
    torch.manual_seed(0)
    batch = [
        {
            "waveform": torch.randn(1, 320),
            "target": torch.zeros(527),
            "audio_name": "a",
            "index": 0,
        },
        {
            "waveform": torch.randn(1, 520),
            "target": torch.zeros(527),
            "audio_name": "b",
            "index": 1,
        },
        {
            "waveform": torch.randn(1, 410),
            "target": torch.zeros(527),
            "audio_name": "c",
            "index": 2,
        },
    ]

    collated = AudioSetDataModule.collate_fn(batch, mode="pad")
    assert collated["waveform"].shape == (3, 1, 520)

    module = AudioJEPAModule(
        optimizer=torch.optim.AdamW,
        net={
            "spectrogram": {
                "sample_rate": 16000,
                "n_fft": 256,
                "win_length": 256,
                "hop_length": 64,
                "n_mels": 32,
                "f_min": 0,
                "f_max": 8000,
            },
            "patch_embed": {
                "img_size": (16, 16),
                "patch_size": (4, 4),
                "in_chans": 1,
                "embed_dim": 32,
            },
            "masking": {
                "input_size": (16, 16),
                "patch_size": (4, 4),
                "mask_ratio": (0.5, 0.5),
            },
            "encoder": {
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "qkv_bias": True,
                "num_patches": 16,
                "img_size": (16, 16),
                "patch_size": (4, 4),
                "pos_embed_type": "rope",
            },
            "predictor": {
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "qkv_bias": True,
                "num_patches": 16,
                "img_size": (16, 16),
                "patch_size": (4, 4),
                "pos_embed_type": "rope",
            },
        },
        spectrogram_adjustment_mode="pad",
    )
    module.log = lambda *args, **kwargs: None
    loss = module.training_step({"waveform": collated["waveform"]}, batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def _write_tiny_audioset_h5(path: Path) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate"] = 16000
        f.create_dataset(
            "waveform",
            data=np.arange(24, dtype=np.int16).reshape(3, 8),
        )
        f.create_dataset("target", data=np.zeros((3, 527), dtype=bool))
        f.create_dataset(
            "audio_name",
            data=np.array([b"a", b"b", b"c"]),
        )


def test_audioset_dataset_return_keys_can_skip_metadata_reads(tmp_path: Path) -> None:
    h5_path = tmp_path / "audioset.h5"
    _write_tiny_audioset_h5(h5_path)

    dataset = AudioSetDataset(
        h5_path=str(h5_path),
        max_length=8,
        target_sample_rate=16000,
        return_keys=["waveform"],
    )

    sample = dataset[1]

    assert set(sample.keys()) == {"waveform"}
    assert sample["waveform"].shape == (1, 8)


def test_block_shuffle_sampler_covers_each_index_once() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(10))
    generator = torch.Generator().manual_seed(0)
    sampler = BlockShuffleSampler(
        dataset,
        block_size=3,
        shuffle_within_block=True,
        generator=generator,
    )

    indices = list(iter(sampler))

    assert sorted(indices) == list(range(10))
    assert len(indices) == len(set(indices))
