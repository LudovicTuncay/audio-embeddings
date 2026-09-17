import json
from pathlib import Path

import pytest

from scripts.create_yt180m_webdataset import _load_completed_batch
from scripts.create_yt180m_webdataset import _prepare_incomplete_batch
from scripts.create_yt180m_webdataset import DEFAULT_NUM_PARTS
from scripts.create_yt180m_webdataset import batch_input_digest
from scripts.create_yt180m_webdataset import ensure_run_configuration
from scripts.create_yt180m_webdataset import ensure_source_manifest
from scripts.create_yt180m_webdataset import load_partition_paths


def test_manifest_partitions_are_deterministic_and_disjoint(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    for directory_name, filenames in {
        "B": ["B2.mp4", "B1.mp4"],
        "a": ["a2.mp4", "a1.mp4"],
    }.items():
        directory = dataset_root / "videos" / directory_name
        directory.mkdir(parents=True)
        for filename in filenames:
            (directory / filename).touch()

    manifest_path = tmp_path / "source-videos.txt"
    count, digest = ensure_source_manifest(dataset_root, manifest_path)
    part_zero = load_partition_paths(manifest_path, 0, 2, None)
    part_one = load_partition_paths(manifest_path, 1, 2, None)

    assert count == 4
    assert len(digest) == 64
    assert set(part_zero).isdisjoint(part_one)
    assert set(part_zero + part_one) == {
        dataset_root / "videos" / "B" / "B1.mp4",
        dataset_root / "videos" / "B" / "B2.mp4",
        dataset_root / "videos" / "a" / "a1.mp4",
        dataset_root / "videos" / "a" / "a2.mp4",
    }
    assert batch_input_digest(part_zero) == batch_input_digest(part_zero)


def test_production_defaults_to_four_partitions() -> None:
    assert DEFAULT_NUM_PARTS == 4


def test_slurm_job_accepts_one_explicit_part() -> None:
    script = Path("slurm_scripts/yt180m_webdataset.slurm").read_text()

    assert "#SBATCH --partition=compil_h100" in script
    assert "#SBATCH --cpus-per-task=48" in script
    assert "#SBATCH --nodes" not in script
    assert "#SBATCH --ntasks" not in script
    assert "#SBATCH --mem" not in script
    assert "#SBATCH --array" not in script
    assert 'part_index="${1:?' in script
    assert '--part-index "$part_index"' in script


def test_run_configuration_refuses_incompatible_resume(tmp_path: Path) -> None:
    configuration = {"schema_version": 1, "sample_rate": 16_000}
    fingerprint = ensure_run_configuration(tmp_path, configuration)

    assert ensure_run_configuration(tmp_path, configuration) == fingerprint
    with pytest.raises(RuntimeError, match="unsafe resume"):
        ensure_run_configuration(
            tmp_path,
            {"schema_version": 1, "sample_rate": 48_000},
        )


def test_completed_batch_validates_marker_and_shard_size(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch-000000"
    batch_dir.mkdir()
    shard_path = batch_dir / "shard-000000.tar"
    shard_path.write_bytes(b"shard")
    marker = {
        "input_count": 2,
        "input_sha256": "input-digest",
        "configuration_fingerprint": "config-digest",
        "shards": [
            {
                "name": shard_path.name,
                "samples": 3,
                "bytes": shard_path.stat().st_size,
            }
        ],
    }
    (batch_dir / "batch.json").write_text(json.dumps(marker))

    assert (
        _load_completed_batch(
            batch_dir,
            input_count=2,
            input_sha256="input-digest",
            configuration_fingerprint="config-digest",
        )
        == marker
    )

    shard_path.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="truncated"):
        _load_completed_batch(
            batch_dir,
            input_count=2,
            input_sha256="input-digest",
            configuration_fingerprint="config-digest",
        )


def test_incomplete_batch_is_removed_before_retry(tmp_path: Path) -> None:
    part_dir = tmp_path / "part"
    incomplete = part_dir / ".batch-000003.incomplete"
    incomplete.mkdir(parents=True)
    (incomplete / "partial.tar").write_bytes(b"partial")

    prepared = _prepare_incomplete_batch(part_dir, batch_index=3)

    assert prepared == incomplete
    assert list(prepared.iterdir()) == []
