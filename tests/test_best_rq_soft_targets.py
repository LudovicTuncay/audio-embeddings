import functools
from pathlib import Path
from typing import Any

import lightning as L
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize

from slurm_scripts.submit_naming import generate_wandb_name
from src.models.best_rq2_module import BestRQ2Module
from src.models.best_rq22_module import BestRQ22Module
from src.models.best_rq23_module import BestRQ23Module
from src.models.components.quantizer_targets import make_soft_targets
from tests.test_best_rq22 import _make_tiny_best_rq22_net
from tests.test_train import _run_train_command


def _model(
    model_class: type[BestRQ2Module] = BestRQ2Module, **kwargs: Any
) -> BestRQ2Module:
    return model_class(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=4,
        vocab_size=8,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kind", ["random", "fitted", "stratified", "rvq", "rvq_fitted", "rvq_mixed"]
)
def test_soft_quantizer_matches_distances_and_hard_assignments(
    kind: str, tmp_path: Path
) -> None:
    torch.manual_seed(1)
    artifact = tmp_path / "codebook.pt"
    projection = torch.randn(64, 4)
    centroids = torch.randn(8, 4)
    torch.save(
        {
            "projection": projection,
            "centroids": centroids,
            "energy_thresholds": torch.tensor([1.0]),
            "code_counts": torch.tensor([3, 5]),
            "centroids_per_bin": [centroids[:3], centroids[3:]],
            "stage_codebooks": torch.randn(2, 8, 4),
        },
        artifact,
    )
    kwargs = {}
    if kind in {"fitted", "stratified"}:
        kwargs["quantizer"] = {"type": kind, "artifact_path": str(artifact)}
    elif kind.startswith("rvq"):
        kwargs["rvq"] = {
            "enabled": True,
            "num_stages": 2,
            "stage_vocab_size": 5,
            "mode": {
                "rvq": "random",
                "rvq_fitted": "fitted",
                "rvq_mixed": "kmeans_init",
            }[kind],
            "artifact_path": str(artifact),
        }
        # The public config calls a fitted RVQ dictionary 'kmeans'.
        if kind == "rvq_fitted":
            kwargs["rvq"]["mode"] = "kmeans"
    quantizer = _model(**kwargs).quantizer
    patches = torch.randn(2, 3, 64) * torch.tensor([0.1, 2.0]).view(2, 1, 1)
    patches.requires_grad_()
    tau = 0.17
    targets = make_soft_targets(quantizer, patches, temperature=tau, soft_weight=1.0)
    torch.testing.assert_close(targets.indices, quantizer(patches))
    projected = F.normalize(patches.detach() @ quantizer.P, dim=-1)
    if kind == "stratified":
        for batch_idx, bank in enumerate(quantizer.centroid_banks):
            start = 0 if batch_idx == 0 else 3
            count = bank.CB.shape[0]
            expected = (
                -torch.cdist(projected[batch_idx], bank.CB).square() / (2 * tau)
            ).softmax(-1)
            torch.testing.assert_close(
                targets.probabilities[0][batch_idx, :, start : start + count], expected
            )
            assert (
                torch.count_nonzero(targets.probabilities[0][batch_idx, :, :start]) == 0
            )
            assert (
                torch.count_nonzero(
                    targets.probabilities[0][batch_idx, :, start + count :]
                )
                == 0
            )
    else:
        if kind == "rvq_mixed":
            codebooks = [bank.CB for bank in quantizer.codebook_banks]
        elif kind.startswith("rvq"):
            codebooks = list(quantizer.CB.unbind(0))
        else:
            codebooks = [quantizer.CB]
        residual = projected
        for codebook, probabilities in zip(
            codebooks, targets.probabilities, strict=True
        ):
            distances = torch.cdist(residual, codebook).square()
            expected = (-distances / (2 * tau)).softmax(-1)
            torch.testing.assert_close(probabilities, expected, atol=2e-6, rtol=2e-5)
            residual = residual - F.embedding(distances.argmin(-1), codebook)
    for probabilities in targets.probabilities:
        assert not probabilities.requires_grad
        assert probabilities.dtype == torch.float32
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 3))


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 1.0])
def test_hybrid_loss_and_gradients_equal_convex_combination(alpha: float) -> None:
    model = _model(target_loss={"mode": "hybrid", "tau": 0.1, "alpha": alpha})
    patches = torch.randn(2, 3, 64)
    targets = model._quantize_targets(patches)
    soft = make_soft_targets(model.quantizer, patches, temperature=0.1, soft_weight=1.0)
    logits = torch.randn(2, 3, 8, requires_grad=True)
    actual, _, _ = model._classification_loss(logits, targets)
    hard_loss = F.cross_entropy(logits.reshape(-1, 8), soft.indices.reshape(-1))
    soft_loss = -(soft.probabilities[0] * logits.log_softmax(-1)).sum(-1).mean()
    expected = (1 - alpha) * hard_loss + alpha * soft_loss
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
    )


def test_temperature_limits_and_mixed_precision() -> None:
    model = _model()
    patches = torch.randn(2, 3, 64)
    cold = make_soft_targets(
        model.quantizer, patches, temperature=1e-8, soft_weight=1.0
    )
    hot = make_soft_targets(model.quantizer, patches, temperature=1e8, soft_weight=1.0)
    torch.testing.assert_close(
        cold.probabilities[0], F.one_hot(cold.indices, 8).float()
    )
    torch.testing.assert_close(hot.probabilities[0], torch.full((2, 3, 8), 1 / 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = make_soft_targets(
            model.quantizer, patches, temperature=0.1, soft_weight=0.5
        )
    plain = make_soft_targets(
        model.quantizer, patches, temperature=0.1, soft_weight=0.5
    )
    torch.testing.assert_close(
        mixed.probabilities[0], plain.probabilities[0], rtol=0, atol=0
    )


@pytest.mark.parametrize("model_class", [BestRQ2Module, BestRQ22Module, BestRQ23Module])
@pytest.mark.parametrize("mode", ["hard", "soft", "hybrid"])
@pytest.mark.parametrize("rvq", [False, True])
def test_training_validation_and_backward(
    model_class: type[BestRQ2Module], mode: str, rvq: bool
) -> None:
    kwargs = {"target_loss": {"mode": mode}}
    if rvq:
        kwargs["rvq"] = {"enabled": True, "num_stages": 2, "stage_vocab_size": 5}
    if model_class is BestRQ23Module:
        kwargs.update(
            predict_all_tokens=True,
            context_loss={
                "enabled": True,
                "weight": 0.5,
                "distance_weighted": True,
                "warmup_start_pct": 0.0,
                "warmup_end_pct": 0.0,
            },
        )
    model = _model(model_class, **kwargs)
    model.log = lambda *args, **kwargs: None
    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = model.training_step(batch, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.encoder.blocks[0].attn.qkv.weight.grad is not None
    assert all(p.grad is None for p in model.quantizer.parameters())
    with torch.no_grad():
        assert torch.isfinite(model.validation_step(batch, 0))
    if mode != "hard":
        assert torch.isfinite(model._target_metrics["target_entropy"])


def test_soft_context_loss_preserves_token_weighting() -> None:
    model = _model(
        BestRQ23Module,
        target_loss={"mode": "soft"},
        predict_all_tokens=True,
        context_loss={
            "enabled": True,
            "weight": 0.5,
            "distance_weighted": False,
            "warmup_start_pct": 0.0,
            "warmup_end_pct": 0.0,
        },
    )
    targets = model._quantize_targets(torch.randn(1, 4, 64))
    logits = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, False, True, False]])
    actual = model._classification_loss_for_tokens(
        logits, targets, mask=mask, grid_size=(1, 4)
    )
    per_token = -(targets.probabilities[0] * logits.log_softmax(-1)).sum(-1)
    expected = per_token[:, [0, 2]].mean() + 0.5 * per_token[:, [1, 3]].mean()
    torch.testing.assert_close(actual, expected)


def test_legacy_checkpoint_loads_without_target_loss(tmp_path: Path) -> None:
    legacy = _model()
    checkpoint = {
        "state_dict": legacy.state_dict(),
        "hyper_parameters": dict(legacy.hparams),
        "pytorch-lightning_version": L.__version__,
    }
    checkpoint["hyper_parameters"].pop("target_loss", None)
    path = tmp_path / "legacy.ckpt"
    torch.save(checkpoint, path)
    restored = BestRQ2Module.load_from_checkpoint(
        path,
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        weights_only=False,
    )
    assert restored.target_loss_mode == "hard"
    patches = torch.randn(2, 3, 64)
    indices = restored._quantize_targets(patches)
    torch.testing.assert_close(indices, legacy.quantizer(patches))
    logits = torch.randn(2, 3, 8)
    torch.testing.assert_close(
        restored._classification_loss(logits, indices)[0],
        F.cross_entropy(logits.reshape(-1, 8), indices.reshape(-1)),
    )
    soft = _model(target_loss={"mode": "soft"})
    soft.load_state_dict(legacy.state_dict(), strict=True)


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "invalid"},
        {"tau": 0},
        {"tau": -1},
        {"tau": float("nan")},
        {"tau": float("inf")},
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"alpha": float("nan")},
    ],
)
def test_invalid_target_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="target_loss"):
        _model(target_loss=settings)


@pytest.mark.parametrize("version", ["2_2", "2_3"])
@pytest.mark.parametrize("mode", ["soft", "hybrid"])
def test_experiment_configs_and_names(version: str, mode: str) -> None:
    experiment = f"best_rq_{version}/objective/{mode}"
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    assert cfg.model.target_loss.mode == mode
    assert cfg.model.target_loss.tau == 0.1
    assert cfg.model.quantizer.type == "fitted"
    assert list(cfg.model.net.masking.mask_ratio) == [0.8, 0.8]
    if version == "2_3":
        assert cfg.model.predict_all_tokens
        assert not cfg.model.context_loss.enabled
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiment"
        / f"{experiment}.yaml"
    )
    name = generate_wandb_name(
        str(path),
        1,
        unknown_args=["model.target_loss.tau=0.05", "model.target_loss.alpha=0.25"],
    )
    assert f"{mode}-tau0p05" in name
    if mode == "hybrid":
        assert "alpha0p25" in name


@pytest.mark.parametrize(
    "version,mode",
    [("2_2", "soft"), ("2_2", "hybrid"), ("2_3", "soft"), ("2_3", "hybrid")],
)
def test_new_experiments_fast_dev_run(tmp_path: Path, version: str, mode: str) -> None:
    result = _run_train_command(
        tmp_path,
        extra_overrides=[
            f"experiment=best_rq_{version}/objective/{mode}",
            "model.compile=false",
            "model.optimizer.fused=false",
            "model.quantizer.type=random",
            "model.quantizer.artifact_path=null",
            "model.codebook_dim=4",
            "model.vocab_size=8",
            "model.net.patch_embed.hmlp_kernel_schedule=null",
            "trainer.precision=32-true",
            "data.num_workers=0",
            "data.persistent_workers=false",
            "~data.return_keys",
            "~data.train_drop_last",
        ]
        + (
            # BEST-RQ-2.3 recipes include configs/perf/throughput.yaml; its AudioSet
            # loader options and hMLP GEMM path do not apply to this tiny mock setup.
            [
                "~data.gpu_resample",
                "~data.copy_stream",
                "~data.multiprocessing_context",
                "~data.forkserver_preload",
                "model.net.patch_embed.hmlp_gemm=false",
            ]
            if version == "2_3"
            else []
        ),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Starting training!" in result.stdout
