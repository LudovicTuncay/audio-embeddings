"""Numerical loss correctness and weight-shared encoder experiment controls."""

import functools
import io
import json
from pathlib import Path

from hydra import compose, initialize
from hydra.utils import instantiate
import pytest
import torch
import torch.nn.functional as F

from src.models.best_rq22_module import BestRQ22Module
from src.hear.adapters import build_encoder_adapter
from src.models.components.corrected_cross_entropy import CorrectedCrossEntropyLoss
from src.models.components.vit import ViT
from src.utils.optimizers import build_optimizer
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay
from src.utils.wsd_multitarget import build_wsd_multitarget_plan
from tests.test_best_rq22 import _make_tiny_best_rq22_net


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_corrected_ce_matches_float64_loss_and_gradients(reduction: str) -> None:
    torch.manual_seed(4)
    logits = torch.randn(7, 11, dtype=torch.float64, requires_grad=True)
    targets = torch.arange(7)
    actual = CorrectedCrossEntropyLoss(reduction)(logits, targets)
    expected = F.cross_entropy(logits, targets, reduction=reduction)
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("margin", [18.0, 50.0, 80.0])
def test_corrected_ce_preserves_confident_target_gradient(margin: float) -> None:
    logits = torch.tensor([[margin, 0.0, 0.0]], requires_grad=True)
    loss = CorrectedCrossEntropyLoss()(logits, torch.tensor([0]))
    loss.backward()
    expected = 2 * torch.exp(torch.tensor(-margin, dtype=torch.float64))
    assert loss > 0
    assert logits.grad[0, 0] < 0
    torch.testing.assert_close(loss.double(), torch.log1p(expected), rtol=1e-5, atol=0)
    torch.testing.assert_close(logits.grad.sum(), torch.tensor(0.0), atol=1e-12, rtol=0)
    torch.testing.assert_close(
        logits.grad[0, 0].double(), -expected / (1 + expected), rtol=1e-5, atol=0
    )


def test_corrected_ce_is_finite_for_wrong_targets_and_ties() -> None:
    logits = torch.tensor([[1000.0, -1000.0, 0.0], [5.0, 5.0, 5.0]], requires_grad=True)
    targets = torch.tensor([1, 2])
    loss = CorrectedCrossEntropyLoss()(logits, targets)
    loss.backward()
    torch.testing.assert_close(loss, F.cross_entropy(logits, targets))
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_corrected_ce_accumulates_in_fp32(dtype: torch.dtype) -> None:
    logits = torch.tensor([[9.0, -9.0, -9.0]], dtype=dtype, requires_grad=True)
    loss = CorrectedCrossEntropyLoss()(logits, torch.tensor([0]))
    assert loss.dtype == torch.float32
    loss.backward()
    assert logits.grad[0, 0] < 0


def _model(feedback: str = "plain", passes: int = 2) -> BestRQ22Module:
    net = _make_tiny_best_rq22_net()
    net["encoder"]["residual_type"] = "standard"
    net["predictor"]["residual_type"] = "standard"
    net["encoder"].update(num_passes=passes, feedback=feedback, norm_type="rmsnorm")
    return BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=2e-4),
        net=net,
        criterion=CorrectedCrossEntropyLoss(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=4,
        vocab_size=8,
    )


@pytest.mark.parametrize("feedback", ["plain", "additive", "gated"])
def test_loop_retains_sparse_positions_and_backpropagates_through_both_passes(feedback):
    model = _model(feedback)
    patches = torch.randn(2, 4, 32, requires_grad=True)
    keep = torch.tensor([0, 3])
    seen_positions, states = [], []

    def hook(module, args, kwargs, output):
        seen_positions.append(kwargs["pos_ids"].clone())
        output.retain_grad()
        states.append(output)

    handle = model.encoder.blocks[0].register_forward_hook(hook, with_kwargs=True)
    encoded = model.compute_encoder(patches, keep, (4, 1))
    model.compute_predictor(
        encoded, keep, torch.tensor([1, 2]), (4, 1)
    ).square().sum().backward()
    handle.remove()
    assert encoded.shape == (2, 2, 32)
    assert len(states) == 2
    for positions, state in zip(seen_positions, states, strict=True):
        torch.testing.assert_close(positions, keep.expand(2, -1))
        assert state.grad is not None and torch.count_nonzero(state.grad) > 0
    assert torch.count_nonzero(patches.grad[:, [1, 2]]) == 0
    for name, parameter in model.encoder.named_parameters():
        if name.startswith("feedback_"):
            assert (
                parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
            )


@pytest.mark.parametrize("feedback", ["plain", "additive", "gated"])
def test_loop_matches_explicit_unroll_and_checkpoint_roundtrip(feedback):
    model = _model(feedback).eval()
    encoder = model.encoder
    x = torch.randn(2, 4, 32)
    first = encoder._forward_once(x)
    if feedback == "plain":
        second_input = first
    else:
        state = encoder.feedback_state(first)
        fused = (
            state + x
            if feedback == "additive"
            else state * encoder.feedback_gate(x).sigmoid()
        )
        second_input = F.rms_norm(fused, (32,), eps=1e-6)
    torch.testing.assert_close(encoder(x), encoder._forward_once(second_input))
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = _model(feedback).eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    wave = torch.randn(2, 1, 512)
    torch.testing.assert_close(model(wave), restored(wave))
    assert model(wave).shape == (2, 4, 32)


def test_loop_initialization_controls_shared_weights_and_parameter_count():
    models = []
    for feedback, passes in [("plain", 1), ("plain", 2), ("additive", 2), ("gated", 2)]:
        torch.manual_seed(7)
        models.append(_model(feedback, passes))
    baseline = models[0].state_dict()
    for model in models[1:]:
        for name, value in baseline.items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
    counts = [sum(p.numel() for p in model.parameters()) for model in models]
    assert [count - counts[0] for count in counts] == [0, 0, 32**2, 2 * 32**2]


def test_feedback_projections_are_routed_to_muon():
    model = _model("gated")
    optimizer = build_optimizer(module=model, name="muon", adamw={"lr": 2e-4})
    muon_ids = {
        id(p) for g in optimizer.muon_optimizer.param_groups for p in g["params"]
    }
    assert id(model.encoder.feedback_state.weight) in muon_ids
    assert id(model.encoder.feedback_gate.weight) in muon_ids


@pytest.mark.parametrize("feedback", ["plain", "additive", "gated"])
def test_hear_adapter_preserves_recurrent_encoder(feedback):
    net = _make_tiny_best_rq22_net()
    # One frequency token so timestamp outputs correspond to native tokens.
    net["patch_embed"]["patch_size"] = (32, 4)
    net["patch_embed"]["img_size"] = (32, 16)
    net["masking"]["patch_size"] = (32, 4)
    net["masking"]["input_size"] = (32, 16)
    net["encoder"].update(num_passes=2, feedback=feedback, rope_mode="1d")
    model = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=2e-4),
        net=net,
        criterion=CorrectedCrossEntropyLoss(),
        spectrogram_adjustment_mode="truncate",
        vocab_size=8,
    ).eval()
    config = {
        "data": {"target_sample_rate": 16000},
        "model": {
            "_target_": "src.models.best_rq22_module.BestRQ22Module",
            "net": net,
            "spectrogram_adjustment_mode": "truncate",
        },
    }
    adapter = build_encoder_adapter(config, model.state_dict()).eval()
    waveform = torch.randn(1, 960)
    with torch.no_grad():
        expected = model(waveform.unsqueeze(0)).squeeze(0)
        actual = adapter.extract(waveform, preset_name="native_one_phase")
    assert adapter.encoder.num_passes == 2
    torch.testing.assert_close(actual.timestamp_embeddings, expected)


@pytest.mark.parametrize("feedback", ["plain", "additive", "gated"])
def test_training_runs_encoder_twice_and_predictor_once(feedback):
    model = _model(feedback)
    calls = []
    handle = model.predictor.register_forward_hook(lambda *args: calls.append(1))
    loss = model.profile_train_loss(torch.randn(2, 1, 512))
    loss.backward()
    handle.remove()
    assert torch.isfinite(loss)
    assert calls == [1]


def test_loss_and_loop_compile_without_graph_breaks():
    model = _model("gated").eval()
    inputs = torch.randn(2, 4, 32)
    compiled = torch.compile(model.encoder, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(inputs), model.encoder(inputs))
    logits = torch.randn(5, 8, requires_grad=True)
    targets = torch.arange(5)
    compiled_loss = torch.compile(model.criterion, backend="eager", fullgraph=True)
    loss = compiled_loss(logits, targets)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compiled_cuda_loss_preserves_confident_target_gradients():
    logits = torch.tensor(
        [[18.0, 0.0, 0.0], [40.0, 0.0, 0.0], [80.0, 0.0, 0.0]],
        device="cuda",
        requires_grad=True,
    )
    targets = torch.zeros(3, device="cuda", dtype=torch.long)
    compiled = torch.compile(CorrectedCrossEntropyLoss("none"), fullgraph=True)
    losses = compiled(logits, targets)
    losses.sum().backward()
    reference = logits.detach().double().requires_grad_()
    expected = CorrectedCrossEntropyLoss("none")(reference, targets)
    expected.sum().backward()
    assert (logits.grad[:, 0] < 0).all()
    torch.testing.assert_close(losses.double(), expected, rtol=2e-5, atol=0)
    torch.testing.assert_close(logits.grad.double(), reference.grad, rtol=2e-5, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_passes=0),
        dict(num_passes=1.5),
        dict(num_passes=2, pos_embed_type="sincos"),
        dict(feedback="unknown"),
        dict(feedback="gated"),
    ],
)
def test_loop_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ViT(**kwargs)


@pytest.mark.parametrize(
    "name",
    [
        "baseline",
        "plain",
        "additive",
        "gated",
        "plain_compute",
        "additive_compute",
        "gated_compute",
        "plain_depth_compute",
        "additive_depth_compute",
        "gated_depth_compute",
    ],
)
def test_candidate_recipes_preserve_controlled_training_settings(name):
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train",
            overrides=[f"experiment=best_rq_2_3/candidates/loops/{name}"],
        )
    assert cfg.model.optimizer.adamw.lr == cfg.model.optimizer.muon.lr == 2e-4
    assert cfg.model.optimizer.name == "muon"
    assert cfg.model.lr_scheduler.type == "warmup_stable_decay"
    assert cfg.model.lr_scheduler.warmup_steps == 10000
    assert cfg.model.lr_scheduler.decay_start_pct == 0.9
    assert cfg.experiment_batch_size == 256
    assert cfg.model.target_loss.mode == "hard"
    assert cfg.model.net.masking.mask_ratio == [0.8, 0.8]
    assert cfg.model.net.predictor.depth == 4
    assert "predict_all_tokens" not in cfg.model
    assert isinstance(instantiate(cfg.model.criterion)(), CorrectedCrossEntropyLoss)
    assert cfg.model.net.encoder.num_passes == (1 if name == "baseline" else 2)
    if name.endswith("_depth_compute"):
        assert cfg.trainer.max_steps == 200000
        assert cfg.model.net.encoder.depth == 6
        assert cfg.loop_control.budget == "matched_compute_depth"
    elif name.endswith("_compute"):
        assert cfg.trainer.max_steps == 150000
        assert cfg.loop_control.budget == "matched_compute"
    else:
        assert cfg.trainer.max_steps == 200000


def test_compute_recipes_match_measured_model_budget():
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root / "docs/data/loop_candidates_compute.json").read_text())
    baseline = profile["experiments"][0]["training_flops_per_sample"]
    budget = baseline * profile["baseline_steps"]
    for row in profile["experiments"][1:]:
        if row["experiment"].endswith("_depth_compute"):
            continue
        with initialize(version_base="1.3", config_path="../configs"):
            cfg = compose(
                config_name="train",
                overrides=[f"experiment={row['experiment']}_compute"],
            )
        total = cfg.trainer.max_steps * row["training_flops_per_sample"]
        assert cfg.trainer.max_steps == row["matched_steps"] == 150000
        assert 0.985 <= total / budget <= 1.0
        assert total / budget == pytest.approx(row["matched_budget_ratio"])


def test_depth_controls_match_baseline_encoder_compute_at_200k():
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root / "docs/data/loop_candidates_compute.json").read_text())
    baseline = profile["experiments"][0]
    rows = [
        r for r in profile["experiments"] if r["experiment"].endswith("_depth_compute")
    ]
    assert len(rows) == 3
    for row in rows:
        with initialize(version_base="1.3", config_path="../configs"):
            cfg = compose(
                config_name="train", overrides=[f"experiment={row['experiment']}"]
            )
        assert cfg.trainer.max_steps == row["matched_steps"] == 200000
        assert cfg.model.net.encoder.depth == row["encoder_depth"] == 6
        assert cfg.model.net.encoder.num_passes == row["encoder_passes"] == 2
        assert row["encoder_depth"] * row["encoder_passes"] == baseline["encoder_depth"]
        assert row["encoder_parameters"] < baseline["encoder_parameters"]
        assert 1.0 <= row["encoder_training_compute_ratio"] < 1.015
        assert 1.0 <= row["training_compute_ratio"] < 1.005
        assert row["matched_budget_ratio"] == pytest.approx(
            row["training_compute_ratio"]
        )
        if cfg.model.net.encoder.feedback == "plain":
            assert row["encoder_training_compute_ratio"] == 1.0


@pytest.mark.parametrize("method", ["plain", "additive", "gated"])
def test_paired_wsd_reuses_prefix_and_matches_standalone_schedules(method):
    with initialize(version_base="1.3", config_path="../configs"):
        long = compose(
            config_name="train",
            overrides=[f"experiment=best_rq_2_3/candidates/loops/{method}"],
        )
        short = compose(
            config_name="train",
            overrides=[f"experiment=best_rq_2_3/candidates/loops/{method}_compute"],
        )
        paired = compose(
            config_name="train",
            overrides=[
                f"experiment=best_rq_2_3/candidates/loops/{method}",
                "+loop_wsd=paired",
            ],
        )
    plan = build_wsd_multitarget_plan(paired.model.lr_scheduler)
    assert plan.warmup_steps == 10000
    assert plan.fork_steps == (135000, 180000)
    assert plan.stable_end_step + sum(t.cooldown_steps for t in plan.targets) == 215000
    assert paired.loop_control.budget == "paired_budgets"
    schedules = []
    for cfg, target in zip((short, long), plan.targets, strict=True):
        assert cfg.trainer.max_steps == target.target_steps
        assert (
            int(cfg.trainer.max_steps * cfg.model.lr_scheduler.decay_start_pct)
            == target.decay_start_step
        )
        assert cfg.model.net == paired.model.net
        assert cfg.model.optimizer == paired.model.optimizer
        schedules.append(
            LinearWarmupStableCosineDecay(
                warmup_steps=cfg.model.lr_scheduler.warmup_steps,
                decay_start_step=target.decay_start_step,
                total_steps=target.target_steps,
                final_lr_ratio=cfg.model.final_lr_ratio,
            )
        )
    for step in (0, 5000, 10000, 100000, 135000):
        assert schedules[0](step) == schedules[1](step)
    assert schedules[0](150000) == pytest.approx(0.001)
    assert schedules[1](150000) == 1.0
    assert schedules[1](200000) == pytest.approx(0.001)
