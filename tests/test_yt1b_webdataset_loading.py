from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import wave

import h5py
import hydra
from hydra import compose
from hydra import initialize
import lightning as L
import numpy as np
from omegaconf import open_dict
import pytest
import rootutils
import torch
from torch.utils.data import Dataset
from torch.utils.data import IterableDataset

from scripts.link_yt1b_webdataset import create_dataset_link
from src.data.weighted_multi_source_datamodule import WeightedMixtureDataset
from src.data.weighted_multi_source_datamodule import validate_mixture
from src.data.yt1b_webdataset_datamodule import YT1BWebDatasetDataModule
from src.data.yt1b_webdataset_datamodule import decode_pcm16_wav


REPO_ROOT = Path(__file__).resolve().parents[1]


def _wav_bytes(
    *,
    sample_rate: int,
    num_samples: int,
    frequency: float,
) -> bytes:
    time = np.arange(num_samples, dtype=np.float32) / sample_rate
    waveform = 0.1 * np.sin(2 * np.pi * frequency * time)
    pcm = np.clip(waveform * 32768, -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _create_yt1b_fixture(
    root: Path,
    *,
    sample_rate: int = 16_000,
    chunk_seconds: float = 0.2,
    shard_count: int = 5,
    samples_per_shard: int = 3,
) -> Path:
    num_samples = round(sample_rate * chunk_seconds)
    shard_paths: list[Path] = []
    for shard_index in range(shard_count):
        batch_dir = root / f"batch-{shard_index // 2:06d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        shard_path = batch_dir / f"shard-{shard_index:06d}.tar"
        with tarfile.open(shard_path, "w") as archive:
            for sample_index in range(samples_per_shard):
                payload = _wav_bytes(
                    sample_rate=sample_rate,
                    num_samples=num_samples,
                    frequency=220 + 10 * shard_index + sample_index,
                )
                info = tarfile.TarInfo(
                    f"video-{shard_index:02d}_{sample_index:05d}of00003.wav"
                )
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        shard_paths.append(shard_path.resolve())

    (root / "shards.txt").write_text("".join(f"{path}\n" for path in shard_paths))
    (root / "_SUCCESS.json").write_text(json.dumps({"shards": shard_count}) + "\n")
    return root


def _create_audioset_fixture(
    root: Path,
    *,
    sample_rate: int = 16_000,
    num_samples: int = 3_200,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for filename in ("train.h5", "val.h5"):
        with h5py.File(root / filename, "w") as h5_file:
            h5_file.attrs["sample_rate"] = sample_rate
            waveforms = np.stack(
                [
                    (
                        np.sin(
                            2
                            * np.pi
                            * (220 + index)
                            * np.arange(num_samples)
                            / sample_rate
                        )
                        * 3000
                    ).astype(np.int16)
                    for index in range(8)
                ]
            )
            h5_file.create_dataset("waveform", data=waveforms)
    return root


def _run_micro_training(
    tmp_path: Path,
    overrides: list[str],
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "src/train.py",
        "trainer=cpu",
        "logger=[]",
        "callbacks=none",
        "test=false",
        "extras.enforce_tags=false",
        "extras.print_config=false",
        "data.batch_size=2",
        "data.num_workers=0",
        "data.pin_memory=false",
        "+trainer.fast_dev_run=true",
        f"hydra.run.dir={tmp_path / 'run'}",
        *overrides,
    ]
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_pcm16_decoder_returns_expected_waveform() -> None:
    payload = _wav_bytes(
        sample_rate=16_000,
        num_samples=3_200,
        frequency=440,
    )

    waveform = decode_pcm16_wav(
        payload,
        expected_sample_rate=16_000,
        expected_num_samples=3_200,
    )

    assert waveform.shape == (1, 3_200)
    assert waveform.dtype == torch.float32
    assert waveform.abs().max() <= 1.0
    assert waveform.abs().max() > 0.05


def test_yt1b_datamodule_loads_finalized_shards(tmp_path: Path) -> None:
    data_root = _create_yt1b_fixture(tmp_path / "yt1b")
    datamodule = YT1BWebDatasetDataModule(
        data_dir=str(data_root),
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        target_sample_rate=16_000,
        chunk_seconds=0.2,
        val_num_shards=1,
        test_num_shards=1,
        train_shardshuffle=0,
        persistent_workers=False,
    )
    datamodule.setup()

    assert len(datamodule.train_shards) == 3
    assert len(datamodule.val_shards) == 1
    assert len(datamodule.test_shards) == 1
    for loader in (
        datamodule.train_dataloader(),
        datamodule.val_dataloader(),
        datamodule.test_dataloader(),
    ):
        batch = next(iter(loader))
        assert batch["waveform"].shape == (2, 1, 3_200)
        assert len(batch["audio_name"]) == 2


def test_yt1b_datamodule_rejects_unfinalized_dataset(tmp_path: Path) -> None:
    data_root = _create_yt1b_fixture(tmp_path / "yt1b")
    (data_root / "_SUCCESS.json").unlink()
    datamodule = YT1BWebDatasetDataModule(
        data_dir=str(data_root),
        val_num_shards=1,
        test_num_shards=1,
    )

    with pytest.raises(RuntimeError, match="not finalized"):
        datamodule.setup("fit")


class _NamedMapDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, value: float) -> None:
        self.value = value

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "waveform": torch.full((1, 16), self.value),
            "index": torch.tensor(index),
        }


class _NamedIterableDataset(IterableDataset[dict[str, torch.Tensor]]):
    def __iter__(self):
        for _ in range(8):
            yield {"waveform": torch.ones(1, 16)}


def test_weighted_mixture_matches_configured_proportions() -> None:
    dataset = WeightedMixtureDataset(
        datasets=[_NamedMapDataset(0.0), _NamedIterableDataset()],
        source_names=["map", "iterable"],
        weights=[0.25, 0.75],
        seed=123,
    )

    iterator = iter(dataset)
    counts = Counter(next(iterator)["source"] for _ in range(10_000))

    assert counts["map"] / 10_000 == pytest.approx(0.25, abs=0.02)
    assert counts["iterable"] / 10_000 == pytest.approx(0.75, abs=0.02)


def test_mixture_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        validate_mixture(["audioset", "yt1b"], [0.5, 0.6])


def test_map_source_is_partitioned_across_distributed_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = WeightedMixtureDataset(
        datasets=[_NamedMapDataset(0.0)],
        source_names=["map"],
        weights=[1.0],
        seed=123,
    )
    monkeypatch.setenv("WORLD_SIZE", "2")

    monkeypatch.setenv("RANK", "0")
    rank_zero_iterator = iter(dataset)
    rank_zero = {int(next(rank_zero_iterator)["index"]) for _ in range(4)}

    monkeypatch.setenv("RANK", "1")
    rank_one_iterator = iter(dataset)
    rank_one = {int(next(rank_one_iterator)["index"]) for _ in range(4)}

    assert rank_zero.isdisjoint(rank_one)
    assert rank_zero | rank_one == set(range(8))


def test_mixed_hydra_config_instantiates(tmp_path: Path) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=["data=audioset_yt1b"])
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))

    datamodule = hydra.utils.instantiate(cfg.data)

    assert isinstance(datamodule, L.LightningDataModule)
    assert datamodule.source_names == ["audioset", "yt1b"]
    assert datamodule.weights == [0.5, 0.5]


@pytest.mark.parametrize(
    "experiment",
    [
        "smoke/yt1b_webdataset",
        "smoke/audioset_yt1b",
    ],
)
def test_yt1b_smoke_experiments_use_best_rq22_bf16(experiment: str) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )

    assert cfg.trainer.precision == "bf16-mixed"
    assert cfg.model._target_ == "src.models.best_rq22_module.BestRQ22Module"
    assert cfg.model.net.patch_embed.stem_type == "hmlp"
    assert cfg.model.net.predictor.depth == 1
    assert cfg.model.quantizer.type == "random"
    assert "best-rq-2.2" in cfg.tags
    assert "bf16" in cfg.tags


def test_data_link_is_idempotent_and_refuses_replacement(tmp_path: Path) -> None:
    dataset_root = _create_yt1b_fixture(tmp_path / "dataset")
    link_path = tmp_path / "data" / "YT-Temporal-1B"

    create_dataset_link(dataset_root, link_path)
    create_dataset_link(dataset_root, link_path)

    assert link_path.is_symlink()
    assert link_path.resolve() == dataset_root.resolve()

    other_root = _create_yt1b_fixture(tmp_path / "other")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        create_dataset_link(other_root, link_path)


@pytest.mark.slow
@pytest.mark.integration
def test_yt1b_webdataset_micro_training(tmp_path: Path) -> None:
    data_root = _create_yt1b_fixture(tmp_path / "yt1b")
    result = _run_micro_training(
        tmp_path,
        overrides=[
            "experiment=smoke/yt1b_webdataset",
            f"data.data_dir={data_root}",
            "data.chunk_seconds=0.2",
            "data.val_num_shards=1",
            "data.test_num_shards=1",
            "data.train_shardshuffle=0",
        ],
    )

    assert result.returncode == 0, result.stderr
    assert "Starting training!" in result.stdout


@pytest.mark.slow
@pytest.mark.integration
def test_audioset_yt1b_mixture_micro_training(tmp_path: Path) -> None:
    yt1b_root = _create_yt1b_fixture(tmp_path / "yt1b")
    audioset_root = _create_audioset_fixture(tmp_path / "audioset")
    result = _run_micro_training(
        tmp_path,
        overrides=[
            "experiment=smoke/audioset_yt1b",
            f"data.sources.0.data_dir={audioset_root}",
            "data.sources.0.train_h5=train.h5",
            "data.sources.0.train_csv=missing.csv",
            "data.sources.0.val_h5=val.h5",
            "data.sources.0.val_csv=missing.csv",
            "data.sources.0.max_audio_length_sec=0.2",
            "data.sources.0.return_keys=[waveform]",
            f"data.sources.1.data_dir={yt1b_root}",
            "data.sources.1.chunk_seconds=0.2",
            "data.sources.1.val_num_shards=1",
            "data.sources.1.test_num_shards=1",
            "data.sources.1.train_shardshuffle=0",
        ],
    )

    assert result.returncode == 0, result.stderr
    assert "Starting training!" in result.stdout
