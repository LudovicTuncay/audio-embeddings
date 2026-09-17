from pathlib import Path

import torch

from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    FittedRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    KMeansInitRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    RandomRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    StratifiedProjectionQuantizer,
)


def test_random_projection_quantizer_old_constructor_still_returns_flat_ids() -> None:
    torch.manual_seed(0)
    quantizer = RandomProjectionQuantizer(input_dim=4, cb_dim=3, cb_vocab=8)

    targets = quantizer(torch.randn(2, 5, 4))

    assert targets.shape == (2, 5)
    assert targets.dtype == torch.long
    assert int(targets.min()) >= 0
    assert int(targets.max()) < 8


def test_fitted_projection_quantizer_loads_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "fitted.pt"
    torch.save(
        {
            "type": "fitted",
            "projection": torch.eye(4, 3),
            "centroids": torch.randn(7, 3),
            "input_dim": 4,
            "codebook_dim": 3,
            "vocab_size": 7,
        },
        artifact_path,
    )

    quantizer = FittedProjectionQuantizer(artifact_path, expected_input_dim=4)
    targets = quantizer(torch.randn(2, 6, 4))

    assert targets.shape == (2, 6)
    assert int(targets.min()) >= 0
    assert int(targets.max()) < 7
    assert quantizer.cb_vocab == 7


def test_stratified_projection_quantizer_routes_by_energy(tmp_path: Path) -> None:
    artifact_path = tmp_path / "stratified.pt"
    torch.save(
        {
            "type": "stratified",
            "projection": torch.eye(2),
            "energy_thresholds": torch.tensor([1.0]),
            "code_counts": torch.tensor([2, 2]),
            "centroids_per_bin": [
                torch.tensor([[1.0, 0.0], [-1.0, 0.0]]),
                torch.tensor([[0.0, 1.0], [0.0, -1.0]]),
            ],
            "global_offsets": torch.tensor([0, 2]),
        },
        artifact_path,
    )
    quantizer = StratifiedProjectionQuantizer(artifact_path, expected_input_dim=2)
    patches = torch.tensor([[[0.5, 0.0], [0.0, 4.0]]])

    targets = quantizer(patches)

    assert targets.shape == (1, 2)
    assert targets.tolist() == [[0, 2]]


def test_random_rvq_projection_quantizer_returns_stage_ids() -> None:
    torch.manual_seed(0)
    quantizer = RandomRVQProjectionQuantizer(
        input_dim=4,
        cb_dim=3,
        num_stages=4,
        stage_vocab_size=5,
    )

    targets = quantizer(torch.randn(2, 6, 4))

    assert targets.shape == (2, 6, 4)
    assert int(targets.min()) >= 0
    assert int(targets.max()) < 5


def test_fitted_rvq_projection_quantizer_loads_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "rvq.pt"
    torch.save(
        {
            "type": "rvq",
            "projection": torch.eye(4, 3),
            "stage_codebooks": torch.randn(3, 5, 3),
            "input_dim": 4,
            "codebook_dim": 3,
            "num_stages": 3,
            "stage_vocab_size": 5,
        },
        artifact_path,
    )

    quantizer = FittedRVQProjectionQuantizer(artifact_path, expected_input_dim=4)
    targets = quantizer(torch.randn(2, 6, 4))

    assert targets.shape == (2, 6, 3)
    assert int(targets.min()) >= 0
    assert int(targets.max()) < 5


def test_kmeans_init_rvq_projection_quantizer_uses_flat_artifact_first_stage(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "kmeans.pt"
    torch.save(
        {
            "type": "fitted",
            "projection": torch.eye(4, 3),
            "centroids": torch.randn(7, 3),
            "input_dim": 4,
            "codebook_dim": 3,
            "vocab_size": 7,
        },
        artifact_path,
    )

    quantizer = KMeansInitRVQProjectionQuantizer(
        artifact_path,
        expected_input_dim=4,
        num_stages=3,
        stage_vocab_size=5,
    )
    targets = quantizer(torch.randn(2, 6, 4))

    assert targets.shape == (2, 6, 3)
    assert quantizer.stage_vocab_sizes == [7, 5, 5]
    assert int(targets[..., 0].min()) >= 0
    assert int(targets[..., 0].max()) < 7
    assert int(targets[..., 1:].min()) >= 0
    assert int(targets[..., 1:].max()) < 5
