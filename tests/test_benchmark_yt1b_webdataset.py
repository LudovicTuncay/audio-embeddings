from pathlib import Path

from scripts.benchmark_yt1b_webdataset import discover_prefix_folder_batch
from scripts.benchmark_yt1b_webdataset import project_complete_inventory


def _make_prefix_folders(videos_dir: Path) -> None:
    for prefix in ["--", "-_", "00", "aW", "zz"]:
        directory = videos_dir / prefix
        directory.mkdir(parents=True)
        for index in range(3):
            (directory / f"{prefix}video{index}.mp4").touch()
        (directory / "ignore.txt").touch()


def test_prefix_folder_batch_is_deterministic_and_complete(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    _make_prefix_folders(videos_dir)

    paths, prefixes, total = discover_prefix_folder_batch(
        videos_dir=videos_dir,
        folders_per_batch=2,
        folder_batch_index=0,
        seed=7,
    )
    repeated_paths, repeated_prefixes, repeated_total = discover_prefix_folder_batch(
        videos_dir=videos_dir,
        folders_per_batch=2,
        folder_batch_index=0,
        seed=7,
    )

    assert total == repeated_total == 5
    assert prefixes == repeated_prefixes
    assert paths == repeated_paths
    assert len(prefixes) == 2
    assert len(paths) == 6
    assert {path.parent.name for path in paths} == set(prefixes)
    assert all(path.suffix == ".mp4" for path in paths)


def test_eight_folder_selection_extends_first_four(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    for index in range(12):
        directory = videos_dir / f"{index:02x}"
        directory.mkdir(parents=True)
        (directory / f"{index:02x}video.mp4").touch()

    _, four_prefixes, _ = discover_prefix_folder_batch(
        videos_dir,
        folders_per_batch=4,
        folder_batch_index=0,
        seed=11,
    )
    _, eight_prefixes, _ = discover_prefix_folder_batch(
        videos_dir,
        folders_per_batch=8,
        folder_batch_index=0,
        seed=11,
    )

    assert eight_prefixes[:4] == four_prefixes


def test_folder_batch_index_selects_disjoint_prefixes(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    for index in range(8):
        directory = videos_dir / f"{index:02x}"
        directory.mkdir(parents=True)
        (directory / f"{index:02x}video.mp4").touch()

    _, first_prefixes, _ = discover_prefix_folder_batch(
        videos_dir,
        folders_per_batch=4,
        folder_batch_index=0,
        seed=3,
    )
    _, second_prefixes, _ = discover_prefix_folder_batch(
        videos_dir,
        folders_per_batch=4,
        folder_batch_index=1,
        seed=3,
    )

    assert set(first_prefixes).isdisjoint(second_prefixes)


def test_complete_inventory_projection_scales_prefix_folders() -> None:
    projection = project_complete_inventory(
        total_prefix_folders=4096,
        selected_prefix_folders=4,
        selected_videos=18_000,
        measured_wavs=450_000,
        conversion_seconds=600.0,
        output_bytes=144_000_000_000,
    )

    assert projection == {
        "folder_scale": 1024.0,
        "estimated_videos": 18_432_000,
        "estimated_wavs": 460_800_000,
        "wall_seconds_at_measured_throughput": 614_400.0,
        "output_bytes": 147_456_000_000_000,
    }
