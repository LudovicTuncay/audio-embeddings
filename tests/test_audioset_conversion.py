"""Conversion integrity and CPU/GPU scaled-int16 decoding regressions."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torchaudio

from src.data import audioset_conversion
from src.data.audioset_datamodule import AudioSetDataModule, AudioSetDataset


def _source(path: Path) -> np.ndarray:
    t = np.arange(3200)
    square = np.where((t // 80) % 2, 32767, -32768).astype(np.int16)
    pcm = np.stack([square, square // 4, np.zeros_like(square)])
    with h5py.File(path, "w") as f:
        f.attrs["sample_rate"] = 32000
        f.attrs["custom_metadata"] = "preserve me"
        f.create_dataset("waveform", data=pcm)
        f.create_dataset("audio_name", data=np.array([b"loud", b"quiet", b"silent"]))
        f.create_dataset("target", data=np.eye(3, dtype=bool))
    return pcm


@pytest.fixture
def converted(tmp_path):
    source, output = tmp_path / "source.h5", tmp_path / "converted.h5"
    pcm = _source(source)
    report = audioset_conversion.convert_audioset(
        source, output, workers=1, batch_rows=2
    )
    return source, output, pcm, report


def test_conversion_preserves_peaks_metadata_and_duration(converted):
    source, output, pcm, report = converted
    expected = torchaudio.transforms.Resample(32000, 16000)(
        torch.from_numpy(pcm.astype(np.float32) / 32768)
    )
    assert expected.abs().max() > 1.0  # Exercise real filter overshoot.
    with h5py.File(output, "r") as f:
        assert f["waveform"].dtype == np.dtype("int16")
        assert f["waveform"].shape == (3, 1600)
        assert f["waveform"].chunks == (1, 1600)
        assert f.attrs["sample_rate"] == 16000
        assert f.attrs["conversion_verified"]
        assert f.attrs["custom_metadata"] == "preserve me"
        assert f["waveform_scale"][0] > 1
        assert f["waveform_scale"][2] == 1
        np.testing.assert_array_equal(f["target"][:], np.eye(3, dtype=bool))
    dataset = AudioSetDataset(str(output), target_sample_rate=16000)
    for idx in range(3):
        actual = dataset[idx]["waveform"][0]
        torch.testing.assert_close(actual, expected[idx], rtol=0, atol=2.5e-5)
    assert dataset[0]["waveform"].abs().max() > 1
    assert dataset[0]["audio_name"] == b"loud"
    assert report["verified_rows"] == 3
    with h5py.File(source, "r") as f:
        assert f.attrs["sample_rate"] == 32000


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_deferred_hook_restores_scaled_pcm(converted, device):
    _, output, _, _ = converted
    dm = AudioSetDataModule(
        data_dir=str(output.parent),
        train_h5=output.name,
        val_h5=output.name,
        batch_size=3,
        num_workers=0,
        gpu_resample=True,
        return_keys=["waveform"],
        max_audio_length_sec=0.1,
    )
    dm.setup("fit")
    dm._trainer = SimpleNamespace(training=True, testing=False)
    batch = next(iter(dm.val_dataloader()))
    assert set(batch) == {"waveform", "waveform_scale"}
    batch = {key: value.to(device) for key, value in batch.items()}
    result = dm.on_after_batch_transfer(batch, 0)
    cpu = AudioSetDataset(str(output), target_sample_rate=16000)
    expected = torch.stack([cpu[i]["waveform"] for i in range(3)])
    torch.testing.assert_close(result["waveform"].cpu(), expected, rtol=0, atol=0)
    assert "waveform_scale" not in result
    assert not dm._gpu_resamplers  # Already 16 kHz: no filter is created.


def test_verification_failure_preserves_original_and_can_resume(tmp_path, monkeypatch):
    source = tmp_path / "original.h5"
    _source(source)
    original = source.read_bytes()
    verify = audioset_conversion.verify_conversion

    def fail(*args):
        raise ValueError("injected verification failure")

    monkeypatch.setattr(audioset_conversion, "verify_conversion", fail)
    with pytest.raises(ValueError, match="injected"):
        audioset_conversion.convert_audioset(
            source, replace=True, workers=1, batch_rows=2
        )
    assert source.read_bytes() == original
    partial = source.with_name(source.name + ".16000hz.partial")
    with h5py.File(partial, "r+") as f:
        # Simulate unfinished writes beyond the last durable block checkpoint.
        f.attrs["conversion_completed_rows"] = 2
        f["waveform"][2] = 17
        f["conversion_sha256"][1] = b"unfinished"
    monkeypatch.setattr(audioset_conversion, "verify_conversion", verify)
    audioset_conversion.convert_audioset(source, replace=True, workers=1, batch_rows=2)
    with h5py.File(source, "r") as f:
        assert f.attrs["sample_rate"] == 16000
        assert f.attrs["conversion_verified"]
    assert (
        audioset_conversion.convert_audioset(source, replace=True)["status"]
        == "already_target_rate"
    )


def test_verifier_rejects_corruption(converted):
    source, output, _, _ = converted
    with h5py.File(output, "r+") as f:
        f["waveform"][0, 10] += 1
    with pytest.raises(ValueError, match="checksum mismatch"):
        audioset_conversion.verify_conversion(source, output)


def test_subset_and_invalid_scale(tmp_path):
    source, output = tmp_path / "source.h5", tmp_path / "subset.h5"
    _source(source)
    audioset_conversion.convert_audioset(source, output, workers=1, limit_rows=1)
    with h5py.File(output, "r+") as f:
        assert f["target"].shape == (1, 3)
        f["waveform_scale"][0] = np.nan
    dataset = AudioSetDataset(str(output), target_sample_rate=16000)
    with pytest.raises(ValueError, match="Invalid waveform_scale"):
        dataset[0]
    with pytest.raises(ValueError, match="--replace"):
        audioset_conversion.convert_audioset(source, replace=True, limit_rows=1)


def test_exclusion_indices_still_select_matching_scale_and_label(converted, tmp_path):
    _, output, _, _ = converted
    csv = tmp_path / "excluded.csv"
    csv.write_text("Index\n0\n")
    filtered = AudioSetDataset(
        str(output), exclude_csv_path=str(csv), target_sample_rate=16000
    )
    complete = AudioSetDataset(str(output), target_sample_rate=16000)
    assert len(filtered) == 2
    assert filtered[0]["index"] == 1
    assert filtered[0]["audio_name"] == b"quiet"
    torch.testing.assert_close(filtered[0]["waveform"], complete[1]["waveform"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_conversion_matches_cpu_rounding_tolerance(tmp_path):
    source = tmp_path / "source.h5"
    _source(source)
    output = tmp_path / "cuda.h5"
    result = audioset_conversion.convert_audioset(
        source, output, workers=1, device="cuda"
    )
    assert result["conversion_device"] == "cuda"
    assert result["sampled_max_error"] < 2.5e-5
    assert result["maximum_scale"] > 1
