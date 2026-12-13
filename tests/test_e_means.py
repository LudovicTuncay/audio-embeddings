"""Numerical and artifact integration checks for offline e-means fitting."""

import math
from pathlib import Path

from hydra import compose
from hydra import initialize
from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from scripts.train_codebook import _fit_flat_or_stratified
from scripts.train_codebook import _fit_rvq
from src.models.components.e_means import _revive_clusters
from src.models.components.e_means import e_means
from src.models.components.e_means import e_means_parameters
from src.models.components.e_means import nearest_euclidean_indices
from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    FittedRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    StratifiedProjectionQuantizer,
)


def test_scaling_laws_and_explicit_overrides() -> None:
    batch, alpha = e_means_parameters(2_000_000, 8192, 3)
    expected_batch = 2 ** round(
        math.log2(0.035 * 8192**0.13 * 2_000_000**0.88 * 3**0.81)
    )
    assert batch == expected_batch
    assert alpha == pytest.approx(
        0.824 * 8192**-0.46 * batch**0.90 * 2_000_000**-0.45 * 3**-0.11
    )
    large_batch, _ = e_means_parameters(4_000_000, 8192, 3)
    assert large_batch == 2 ** round(
        math.log2(0.035 / 8 * 8192**0.13 * 4_000_000**0.88 * 3**0.81)
    )
    assert e_means_parameters(10, 2, 1, batch_size=100, peak_step=0.4) == (10, 0.4)


def test_chunked_assignments_match_dense_distances() -> None:
    rng = torch.Generator().manual_seed(4)
    data, centroids = (
        torch.randn(23, 4, generator=rng),
        torch.randn(7, 4, generator=rng),
    )
    expected = torch.cdist(data, centroids).argmin(-1)
    torch.testing.assert_close(nearest_euclidean_indices(data, centroids, 3), expected)


def test_spherical_assignments_match_quantizer_with_zero_centroid() -> None:
    data = F.normalize(torch.tensor([[0.2, 0.98]]), dim=-1)
    centroids = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    actual = nearest_euclidean_indices(data, centroids, 1, spherical=True)
    torch.testing.assert_close(actual, F.linear(data, centroids).argmax(-1))
    assert actual.item() == 1


def test_ema_matches_sum_and_count_reference(monkeypatch) -> None:
    """Check intermediate EMA readouts and finalization against Equations 2-5."""
    from src.models.components import e_means as module

    data = torch.randn(19, 4, generator=torch.Generator().manual_seed(11))
    generator = torch.Generator().manual_seed(7)
    initial = data[torch.randperm(19, generator=generator)[:3]].double()
    counts = torch.full((3,), 1e-10, dtype=torch.float64)
    sums = initial * counts[:, None]
    expected_readouts = []
    final_counts, final_sums = torch.zeros_like(counts), torch.zeros_like(sums)
    step = 0
    for epoch in range(2):
        order = torch.randperm(19, generator=generator)
        for start in range(0, 19, 5):
            batch = data[order[start : start + 5]].double()
            centroids = sums / counts[:, None]
            expected_readouts.append(centroids.float())
            ids = torch.cdist(batch, centroids).argmin(-1)
            n = torch.bincount(ids, minlength=3).double()
            s = torch.zeros_like(sums).index_add_(0, ids, batch)
            alpha = 0.3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / 8)))
            counts = (1 - alpha) * counts + alpha * n
            sums = (1 - alpha) * sums + alpha * s
            if epoch == 1:
                final_counts += n
                final_sums += s
            step += 1
    observed = []
    assign = module.nearest_euclidean_indices

    def capture(batch, centroids, chunk_size, **kwargs):
        observed.append(centroids.clone())
        return assign(batch, centroids, chunk_size, **kwargs)

    monkeypatch.setattr(module, "nearest_euclidean_indices", capture)
    result = e_means(
        data, 3, num_epochs=2, batch_size=5, peak_step=0.3, seed=7, revival_threshold=0
    )
    assert len(observed) == len(expected_readouts)
    for actual, expected in zip(observed, expected_readouts, strict=True):
        torch.testing.assert_close(actual, expected)
    expected = sums / counts[:, None]
    active = final_counts > 0
    expected[active] = final_sums[active] / final_counts[active, None]
    torch.testing.assert_close(result, expected.float())


def test_last_epoch_mean_includes_partial_batch() -> None:
    data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]])
    result = e_means(data, 1, batch_size=2, num_epochs=2, peak_step=1)
    torch.testing.assert_close(result[0], data.mean(0))


def test_revival_splits_donors_and_halves_mass() -> None:
    centroids = torch.tensor([[2.0, 4.0], [99.0, 99.0], [88.0, 88.0]])
    counts = torch.tensor([10.0, 0.0, 0.0])
    _revive_clusters(
        centroids,
        counts,
        threshold=0.1,
        split_epsilon=0.01,
        generator=torch.Generator().manual_seed(0),
    )
    torch.testing.assert_close(counts, torch.tensor([5.0, 5.0, 0.0]))
    torch.testing.assert_close(centroids[:2].mean(0), torch.tensor([2.0, 4.0]))
    assert not torch.equal(centroids[0], centroids[1])
    assert centroids[2].tolist() == [88.0, 88.0]


def test_spherical_fit_is_reproducible_normalized_and_chunk_independent() -> None:
    data = F.normalize(
        torch.randn(64, 4, generator=torch.Generator().manual_seed(9)), dim=-1
    )
    before = data.clone()
    options = dict(batch_size=7, seed=4, normalize_centroids=True, peak_step=1)
    first = e_means(data, 8, assignment_chunk_size=3, **options)
    second = e_means(data, 8, assignment_chunk_size=64, **options)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first.norm(dim=-1), torch.ones(8))
    torch.testing.assert_close(data, before)
    assert not first.requires_grad


def test_duplicate_and_zero_vectors_remain_finite_with_unit_step() -> None:
    for data in (torch.zeros(20, 4), torch.ones(20, 4)):
        result = e_means(data, 10, batch_size=1, peak_step=1, normalize_centroids=True)
        assert torch.isfinite(result).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_epochs": 0},
        {"num_epochs": 1.5},
        {"batch_size": 0},
        {"peak_step": 0},
        {"peak_step": float("nan")},
        {"assignment_chunk_size": 0},
        {"min_step_ratio": 0},
        {"revival_interval": 0},
        {"revival_threshold": 1},
    ],
)
def test_invalid_settings_fail(kwargs) -> None:
    with pytest.raises(ValueError):
        e_means(torch.ones(4, 2), 2, **kwargs)


@pytest.mark.parametrize(
    "data,k",
    [
        (torch.empty(0, 4), 1),
        (torch.ones(2, 4), 3),
        (torch.full((4, 2), float("nan")), 2),
    ],
)
def test_invalid_data_fail(data, k) -> None:
    with pytest.raises(ValueError):
        e_means(data, k)


@pytest.mark.parametrize("mode", ["flat", "stratified", "rvq"])
def test_e_means_artifacts_load_in_existing_quantizers(
    tmp_path: Path, mode: str
) -> None:
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "data": {"name": "toy"},
            "model": {
                "vocab_size": 8,
                "net": {
                    "spectrogram": {},
                    "patch_embed": {"img_size": [4, 4], "patch_size": [2, 2]},
                },
            },
            "codebook_train": {
                "algorithm": "e_means",
                "e_means": {"batch_size": 8},
                "stratified": {"enabled": mode == "stratified", "num_bins": 2},
                "rvq": {"num_stages": 2, "stage_vocab_size": 4},
            },
        }
    )
    rng = torch.Generator().manual_seed(5)
    patches = torch.randn(32, 4, generator=rng)
    projection = torch.randn(4, 3, generator=rng)
    data = F.normalize(patches @ projection, dim=-1)
    options = dict(
        input_dim=4, codebook_dim=3, actual_patches=32, device=torch.device("cpu")
    )
    if mode == "rvq":
        artifact = _fit_rvq(cfg, data, projection, **options)
        cls = FittedRVQProjectionQuantizer
    else:
        artifact = _fit_flat_or_stratified(
            cfg, data, torch.arange(32).float(), projection, **options
        )
        cls = (
            FittedProjectionQuantizer
            if mode == "flat"
            else StratifiedProjectionQuantizer
        )
    path = tmp_path / "codebook.pt"
    torch.save(artifact, path)
    quantizer = cls(path, expected_input_dim=4)
    codes = quantizer(patches)
    assert codes.min() >= 0
    assert codes.max() < (4 if mode == "rvq" else 8)
    settings = artifact["clustering"]
    for item in settings if isinstance(settings, list) else [settings]:
        assert item["algorithm"] == "e_means"
        assert item["batch_size"] == 8
        assert item["peak_step"] > 0


@pytest.mark.parametrize(
    "name,size", [("half", 4096), ("default", 8192), ("double", 16384)]
)
def test_experiments_preserve_candidate_and_wire_artifacts(
    monkeypatch, name, size
) -> None:
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment=best_rq_2_3/candidates/e_means/{name}"],
        )
    assert cfg.model.vocab_size == cfg.codebook_train.vocab_size == size
    assert cfg.model.quantizer.type == "fitted"
    assert cfg.model.quantizer.artifact_path == cfg.codebook_train.output_path
    assert f"e_means_{size}_2m.pt" in cfg.codebook_train.output_path
    assert cfg.model.optimizer.name == "muon"
    assert cfg.model.optimizer.muon.lr == cfg.model.optimizer.adamw.lr == 2e-4
    assert cfg.model.lr_scheduler.type == "cosine"
    assert cfg.model.lr_scheduler.warmup_steps == 10000
    assert cfg.data.batch_size == 256
    assert cfg.trainer.accumulate_grad_batches == 1
    expected_name = f"best-rq-2-3-candidate-e-means-{size}-muon-cosine"
    assert cfg.experiment_name == expected_name
    assert cfg.logger.wandb.name == expected_name
    assert cfg.logger.wandb.config.experiment_name == expected_name
    assert cfg.model.criterion._target_.endswith("CorrectedCrossEntropyLoss")
    assert cfg.model.net.patch_embed.patch_size == [128, 4]
    assert cfg.trainer.max_steps == 200000
    assert cfg.data.num_workers == 4


@pytest.mark.parametrize(
    "overrides,label,run_name",
    [
        (
            ["model.vocab_size=65536"],
            "best-rq-2-3-candidate-e-means-65536-muon-cosine",
            "best-rq-2-3-candidate-e-means-65536-muon-cosine",
        ),
        (
            ["experiment_name=custom-experiment"],
            "custom-experiment",
            "custom-experiment",
        ),
        (
            ["experiment_name=custom-experiment", "logger.wandb.name=custom-run"],
            "custom-experiment",
            "custom-run",
        ),
    ],
)
def test_local_wandb_receives_plain_experiment_metadata(
    tmp_path, overrides, label, run_name
) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=best_rq_2_3/candidates/e_means/default",
                *overrides,
            ],
        )
    cfg.paths.output_dir = str(tmp_path)
    logger = instantiate(cfg.logger.wandb)
    # W&B silently drops entries if its init config is still an OmegaConf object.
    # Inspect the arguments without starting a run or contacting W&B.
    assert isinstance(logger._wandb_init["config"], dict)
    assert logger._wandb_init["config"]["experiment_name"] == label
    assert logger._wandb_init["name"] == run_name
