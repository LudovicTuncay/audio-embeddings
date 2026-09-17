import argparse
import json
from pathlib import Path

import pytest

from scripts.create_yt1b_webdataset import _load_completed_batch
from scripts.create_yt1b_webdataset import _prepare_incomplete_batch
from scripts.create_yt1b_webdataset import batch_prefix_directories
from scripts.create_yt1b_webdataset import build_run_configuration
from scripts.create_yt1b_webdataset import ensure_dataset_plan
from scripts.create_yt1b_webdataset import exclusive_lock
from scripts.create_yt1b_webdataset import finalize_dataset_if_complete
from scripts.create_yt1b_webdataset import list_batch_videos
from scripts.create_yt1b_webdataset import ordered_prefix_directories
from scripts.plan_yt1b_webdataset import balanced_ranges
from scripts.plan_yt1b_webdataset import plan_from_report


def _make_dataset(tmp_path: Path) -> Path:
    dataset_root = tmp_path / "dataset"
    for prefix in ("aa", "ab", "ac", "ad", "ae", "af", "ag", "ah"):
        directory = dataset_root / "videos" / prefix
        directory.mkdir(parents=True)
        for index in range(2):
            (directory / f"{prefix}-{index}.mp4").touch()
    return dataset_root


def _args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "planned_batches": 2,
        "folders_per_batch": 4,
        "workers": 96,
        "shuffle_buffer_samples": 100_000,
        "seed": 0,
        "ffmpeg_threads": 1,
        "sample_rate": 16_000,
        "chunk_seconds": 10.0,
        "silence_threshold_db": -50.0,
        "activity_window_ms": 100,
        "min_active_fraction": 0.25,
        "shard_size_gib": 1.0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_prefix_batches_are_deterministic_and_disjoint(tmp_path: Path) -> None:
    dataset_root = _make_dataset(tmp_path)
    first_order = ordered_prefix_directories(dataset_root / "videos", seed=4)
    second_order = ordered_prefix_directories(dataset_root / "videos", seed=4)
    batch_zero = batch_prefix_directories(first_order, 0, 4)
    batch_one = batch_prefix_directories(first_order, 1, 4)

    assert [path.name for path in first_order] == [path.name for path in second_order]
    assert set(batch_zero).isdisjoint(batch_one)
    assert set(batch_zero + batch_one) == set(first_order)


def test_video_order_is_deterministic_within_batch(tmp_path: Path) -> None:
    dataset_root = _make_dataset(tmp_path)
    prefixes = ordered_prefix_directories(dataset_root / "videos", seed=7)[:4]

    first = list_batch_videos(prefixes, batch_index=3, seed=7)
    second = list_batch_videos(prefixes, batch_index=3, seed=7)

    assert first == second
    assert len(first) == 8


def test_run_configuration_does_not_include_job_range(tmp_path: Path) -> None:
    dataset_root = _make_dataset(tmp_path)
    directories = ordered_prefix_directories(dataset_root / "videos", seed=0)
    configuration = build_run_configuration(
        _args(batch_start=0, batch_stop=1),
        dataset_root,
        tmp_path / "output",
        directories,
        "ffmpeg version",
    )

    assert "batch_start" not in configuration
    assert "batch_stop" not in configuration
    assert "planned_batches" not in configuration


def test_dataset_plan_only_expands_and_archives_old_success(tmp_path: Path) -> None:
    fingerprint = "configuration-digest"
    assert ensure_dataset_plan(tmp_path, 145, fingerprint) == 145
    (tmp_path / "_SUCCESS.json").write_text('{"batches": 145}\n')

    assert ensure_dataset_plan(tmp_path, 200, fingerprint) == 200
    assert not (tmp_path / "_SUCCESS.json").exists()
    assert (tmp_path / "history" / "_SUCCESS-000145.json").is_file()

    assert ensure_dataset_plan(tmp_path, 145, fingerprint) == 200
    plan = json.loads((tmp_path / "dataset-plan.json").read_text())
    assert plan["planned_batches"] == 200
    assert plan["previous_planned_batches"] == 145


def test_dataset_plan_rejects_another_configuration(tmp_path: Path) -> None:
    ensure_dataset_plan(tmp_path, 145, "first-digest")

    with pytest.raises(RuntimeError, match="configuration mismatch"):
        ensure_dataset_plan(tmp_path, 200, "second-digest")


def test_finalization_uses_latest_expanded_plan(tmp_path: Path) -> None:
    fingerprint = "configuration-digest"
    (tmp_path / "dataset-config.json").write_text(
        json.dumps({"fingerprint": fingerprint, "chunk_seconds": 10.0})
    )

    def write_batch(batch_index: int) -> None:
        batch_dir = tmp_path / f"batch-{batch_index:06d}"
        batch_dir.mkdir()
        shard_path = batch_dir / "shard-000000.tar"
        shard_path.write_bytes(f"shard-{batch_index}".encode())
        marker = {
            "batch_index": batch_index,
            "configuration_fingerprint": fingerprint,
            "input_count": 2,
            "output_bytes": shard_path.stat().st_size,
            "stats": {
                "successful_videos": 2,
                "failed_videos": 0,
                "kept_chunks": 3,
            },
            "shards": [
                {
                    "name": shard_path.name,
                    "samples": 3,
                    "bytes": shard_path.stat().st_size,
                }
            ],
        }
        (batch_dir / "batch.json").write_text(json.dumps(marker))

    ensure_dataset_plan(tmp_path, 2, fingerprint)
    write_batch(0)
    write_batch(1)
    assert finalize_dataset_if_complete(tmp_path, fingerprint)
    assert json.loads((tmp_path / "_SUCCESS.json").read_text())["batches"] == 2

    ensure_dataset_plan(tmp_path, 3, fingerprint)
    assert not (tmp_path / "_SUCCESS.json").exists()
    assert (tmp_path / "history" / "_SUCCESS-000002.json").is_file()
    assert not finalize_dataset_if_complete(tmp_path, fingerprint)
    assert len((tmp_path / "shards.txt").read_text().splitlines()) == 2

    write_batch(2)
    assert finalize_dataset_if_complete(tmp_path, fingerprint)
    assert json.loads((tmp_path / "_SUCCESS.json").read_text())["batches"] == 3
    assert len((tmp_path / "shards.txt").read_text().splitlines()) == 3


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
    incomplete = tmp_path / ".batch-000003.incomplete"
    incomplete.mkdir()
    (incomplete / "partial.tar").write_bytes(b"partial")

    prepared = _prepare_incomplete_batch(tmp_path, batch_index=3)

    assert prepared == incomplete
    assert list(prepared.iterdir()) == []


def test_overlapping_batch_lock_is_rejected(tmp_path: Path) -> None:
    lock_path = tmp_path / "batch.lock"
    with exclusive_lock(lock_path, "Batch 3"):
        with pytest.raises(RuntimeError, match="already running"):
            with exclusive_lock(lock_path, "Batch 3"):
                pass


def test_planner_makes_balanced_contiguous_ranges() -> None:
    ranges = balanced_ranges(total=10, jobs=4)

    assert [(item.start, item.stop) for item in ranges] == [
        (0, 3),
        (3, 6),
        (6, 8),
        (8, 10),
    ]


def test_planner_scales_benchmark_to_four_folder_batches() -> None:
    report = {
        "dataset": "YT-Temporal-1B",
        "prefix_folder_selection": {
            "selected_count": 8,
            "total_count": 4096,
        },
        "measured": {
            "kept_chunks": 800_000,
            "output_bytes": 240_000_000_000,
        },
        "timing_seconds": {"conversion": 1200.0},
    }

    plan = plan_from_report(
        report,
        target_wavs=90_000_000,
        jobs=4,
        folders_per_batch=4,
    )

    assert plan.estimated_wavs_per_batch == 400_000
    assert plan.estimated_seconds_per_batch == 600.0
    assert plan.planned_batches == 225
    assert [(item.start, item.stop) for item in plan.ranges] == [
        (0, 57),
        (57, 113),
        (113, 169),
        (169, 225),
    ]


def test_planner_only_emits_ranges_after_existing_batches() -> None:
    report = {
        "dataset": "YT-Temporal-1B",
        "prefix_folder_selection": {
            "selected_count": 4,
            "total_count": 4096,
        },
        "measured": {
            "kept_chunks": 500_000,
            "output_bytes": 150_000_000_000,
        },
        "timing_seconds": {"conversion": 600.0},
    }

    plan = plan_from_report(
        report,
        target_wavs=100_000_000,
        jobs=4,
        folders_per_batch=4,
        existing_batches=145,
    )

    assert plan.planned_batches == 200
    assert [(item.start, item.stop) for item in plan.ranges] == [
        (145, 159),
        (159, 173),
        (173, 187),
        (187, 200),
    ]


def test_slurm_job_accepts_an_explicit_batch_range() -> None:
    script = Path("slurm_scripts/yt1b_webdataset.slurm").read_text()

    assert "#SBATCH --partition=compil_h100" in script
    assert "#SBATCH --cpus-per-task=48" in script
    assert "#SBATCH --nodes" not in script
    assert "#SBATCH --ntasks" not in script
    assert "#SBATCH --mem" not in script
    assert "#SBATCH --array" not in script
    assert 'batch_start="${1:?' in script
    assert 'batch_stop="${2:?' in script
    assert 'planned_batches="${3:?' in script
    assert '--batch-start "$batch_start"' in script
    assert '--batch-stop "$batch_stop"' in script
    assert "production-16k-pcm-v2" in script
