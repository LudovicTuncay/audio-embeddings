from pathlib import Path
import tarfile

import numpy as np

from scripts.benchmark_yt180m_webdataset import BoundedShuffleBuffer
from scripts.benchmark_yt180m_webdataset import DEFAULT_MIN_ACTIVE_FRACTION
from scripts.benchmark_yt180m_webdataset import TarShardWriter
from scripts.benchmark_yt180m_webdataset import _active_fraction
from scripts.benchmark_yt180m_webdataset import _wav_bytes
from scripts.benchmark_yt180m_webdataset import discover_video_subset
from scripts.benchmark_yt180m_webdataset import project_from_wav_throughput
from scripts.benchmark_yt180m_webdataset import verify_shards


def test_active_fraction_distinguishes_silence_and_tone() -> None:
    sample_rate = 16_000
    silence = np.zeros(sample_rate, dtype="<i2").tobytes()
    tone = np.full(sample_rate, 2_000, dtype="<i2").tobytes()

    assert _active_fraction(silence, sample_rate, 100, -50.0) == 0.0
    assert _active_fraction(tone, sample_rate, 100, -50.0) == 1.0


def test_tar_shard_writer_creates_valid_wav_only_shards(tmp_path: Path) -> None:
    wav_bytes = _wav_bytes(np.zeros(160, dtype="<i2").tobytes(), 16_000)
    writer = TarShardWriter(tmp_path, max_size_bytes=1_500)

    with writer:
        writer.write("video_00001of00002", wav_bytes)
        assert writer.bytes_written > 0
        assert writer.samples_written == 1
        writer.write("video_00002of00002", wav_bytes)

    assert len(writer.records) == 2
    assert writer.bytes_written == sum(record.bytes for record in writer.records)
    assert writer.samples_written == 2
    assert verify_shards(writer.records) == {
        "members": 2,
        "duplicates": 0,
        "invalid_members": 0,
    }
    with tarfile.open(writer.records[0].path) as shard:
        assert shard.getnames() == ["video_00001of00002.wav"]


def test_discover_video_subset_samples_across_directories(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    for dirname in ["-", "0", "A", "z"]:
        directory = videos_dir / dirname
        directory.mkdir(parents=True)
        for index in range(5):
            (directory / f"{dirname}{index}.mp4").touch()

    selected = discover_video_subset(
        videos_dir=videos_dir,
        max_videos=8,
        candidate_multiplier=2,
        seed=7,
    )

    assert len(selected) == 8
    assert {path.parent.name for path in selected} == {"-", "0", "A", "z"}
    assert all(path.suffix == ".mp4" for path in selected)


def test_projection_targets_90_million_wavs() -> None:
    projection = project_from_wav_throughput(
        target_wavs=90_000_000,
        measured_wavs=900,
        conversion_seconds=90.0,
        output_bytes=288_000_000,
        chunk_seconds=10.0,
    )

    assert projection["source_frame_equivalent"] == 180_000_000
    assert projection["created_audio_hours"] == 250_000
    assert projection["wall_seconds_at_measured_throughput"] == 9_000_000
    assert projection["output_bytes"] == 28_800_000_000_000


def test_default_minimum_active_fraction_is_twenty_five_percent() -> None:
    assert DEFAULT_MIN_ACTIVE_FRACTION == 0.25


def test_bounded_shuffle_emits_every_sample_once() -> None:
    shuffle = BoundedShuffleBuffer(capacity_samples=3, seed=7)
    inputs = [(f"sample-{index}", bytes(index)) for index in range(10)]
    outputs = [
        outgoing for sample in inputs if (outgoing := shuffle.push(sample)) is not None
    ]
    outputs.extend(shuffle.drain())

    assert sorted(outputs) == sorted(inputs)
    assert outputs != inputs
    assert shuffle.buffered_samples == 0
    assert shuffle.buffered_bytes == 0
    assert shuffle.stats().peak_samples == 3
    assert shuffle.stats().peak_bytes <= sum(len(payload) for _, payload in inputs)


def test_zero_capacity_shuffle_preserves_input_order() -> None:
    shuffle = BoundedShuffleBuffer(capacity_samples=0, seed=7)
    inputs = [(f"sample-{index}", bytes(index)) for index in range(5)]

    assert [shuffle.push(sample) for sample in inputs] == inputs
    assert list(shuffle.drain()) == []
