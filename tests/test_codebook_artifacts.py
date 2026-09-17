from pathlib import Path

from omegaconf import OmegaConf
import torch

from scripts.train_codebook import _base_metadata
from scripts.train_codebook import mini_batch_kmeans
from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    FittedRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    KMeansInitRVQProjectionQuantizer,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CODEBOOK_ROOT = REPO_ROOT / "artifacts" / "codebooks"


def test_codebook_metadata_does_not_store_machine_specific_dataset_roots() -> None:
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "data": {
                "_target_": "src.data.audioset_datamodule.AudioSetDataModule",
                "data_dir": "/private/machine/AudioSet",
                "train_h5": "train.h5",
            },
            "model": {
                "net": {
                    "spectrogram": {},
                    "patch_embed": {
                        "img_size": [128, 512],
                        "patch_size": [128, 4],
                    },
                }
            },
            "codebook_train": {"max_patches": 10},
        }
    )

    metadata = _base_metadata(
        cfg,
        input_dim=512,
        codebook_dim=16,
        actual_patches=10,
    )

    assert metadata["dataset_config"]["data_dir"] == "<AUDIOSET_ROOT>"
    assert metadata["dataset_config"]["train_h5"] == "train.h5"

    cfg.data._target_ = "src.data.peoples_speech_datamodule.PeoplesSpeechDataModule"
    metadata = _base_metadata(
        cfg,
        input_dim=512,
        codebook_dim=16,
        actual_patches=10,
    )

    assert metadata["dataset_config"]["data_dir"] == "<DATA_ROOT>"


def test_tracked_codebook_artifacts_use_a_portable_dataset_root() -> None:
    artifact_paths = sorted(CODEBOOK_ROOT.glob("*.pt"))

    assert artifact_paths
    for artifact_path in artifact_paths:
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        assert artifact["dataset_config"]["data_dir"] == "<AUDIOSET_ROOT>"


def test_tracked_fitted_codebook_preserves_the_published_tensor_shapes() -> None:
    artifact_path = CODEBOOK_ROOT / "audioset_best_128x512_128x4_kmeans_2m.pt"

    quantizer = FittedProjectionQuantizer(artifact_path, expected_input_dim=512)

    assert quantizer.P.shape == (512, 16)
    assert quantizer.CB.shape == (8192, 16)


def test_mini_batch_kmeans_returns_normalized_centroids() -> None:
    torch.manual_seed(0)
    data = torch.nn.functional.normalize(torch.randn(32, 4), dim=-1)

    centroids = mini_batch_kmeans(
        data,
        num_clusters=6,
        batch_size=8,
        num_iters=4,
        seed=0,
        normalize_centroids=True,
    )

    assert centroids.shape == (6, 4)
    torch.testing.assert_close(
        centroids.norm(dim=-1),
        torch.ones(6),
        atol=1e-5,
        rtol=1e-5,
    )


def test_flat_codebook_artifact_schema_loads(tmp_path: Path) -> None:
    artifact_path = tmp_path / "flat.pt"
    artifact = {
        "type": "fitted",
        "projection": torch.randn(4, 3),
        "centroids": torch.randn(5, 3),
        "input_dim": 4,
        "codebook_dim": 3,
        "vocab_size": 5,
        "spectrogram_config": {},
        "spectrogram_shape": [16, 16],
        "patch_size": [4, 4],
        "dataset_config": {"name": "toy"},
        "seed": 0,
        "max_patches": 16,
        "actual_patches": 16,
        "distance_metric": "cosine_dot",
        "normalization_mode": "projected_l2",
        "created_at": "2026-05-11T00:00:00+00:00",
    }
    torch.save(artifact, artifact_path)

    quantizer = FittedProjectionQuantizer(artifact_path, expected_input_dim=4)

    assert quantizer.input_dim == 4
    assert quantizer.cb_dim == 3
    assert quantizer.cb_vocab == 5


def test_rvq_codebook_artifact_schema_loads(tmp_path: Path) -> None:
    artifact_path = tmp_path / "rvq.pt"
    artifact = {
        "type": "rvq",
        "projection": torch.randn(4, 3),
        "stage_codebooks": torch.randn(2, 5, 3),
        "input_dim": 4,
        "codebook_dim": 3,
        "num_stages": 2,
        "stage_vocab_size": 5,
        "spectrogram_config": {},
        "spectrogram_shape": [16, 16],
        "patch_size": [4, 4],
        "dataset_config": {"name": "toy"},
        "seed": 0,
        "max_patches": 16,
        "actual_patches": 16,
        "distance_metric": "residual_euclidean",
        "normalization_mode": "initial_projected_l2",
        "created_at": "2026-05-11T00:00:00+00:00",
    }
    torch.save(artifact, artifact_path)

    quantizer = FittedRVQProjectionQuantizer(artifact_path, expected_input_dim=4)

    assert quantizer.input_dim == 4
    assert quantizer.num_stages == 2
    assert quantizer.stage_vocab_size == 5


def test_flat_codebook_artifact_can_seed_first_rvq_stage(tmp_path: Path) -> None:
    artifact_path = tmp_path / "flat.pt"
    artifact = {
        "type": "fitted",
        "projection": torch.randn(4, 3),
        "centroids": torch.randn(5, 3),
        "input_dim": 4,
        "codebook_dim": 3,
        "vocab_size": 5,
        "spectrogram_config": {},
        "spectrogram_shape": [16, 16],
        "patch_size": [4, 4],
        "dataset_config": {"name": "toy"},
        "seed": 0,
        "max_patches": 16,
        "actual_patches": 16,
        "distance_metric": "cosine_dot",
        "normalization_mode": "projected_l2",
        "created_at": "2026-05-11T00:00:00+00:00",
    }
    torch.save(artifact, artifact_path)

    quantizer = KMeansInitRVQProjectionQuantizer(
        artifact_path,
        expected_input_dim=4,
        num_stages=3,
        stage_vocab_size=7,
    )

    assert quantizer.input_dim == 4
    assert quantizer.num_stages == 3
    assert quantizer.stage_vocab_sizes == [5, 7, 7]
