import copy
import functools

import hydra
import pytest
import torch
from hydra import compose
from hydra import initialize
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from omegaconf import open_dict

from src.models.best_rq2_module import BestRQ2Module
from src.models.best_rq3_module import BestRQ3Module
from src.utils.optimizers import HybridMuonAdamW
from src.utils.optimizers import RowSplitMuon
from src.utils.optimizers import build_optimizer


def _make_tiny_best_rq2() -> BestRQ2Module:
    net = {
        "spectrogram": {
            "sample_rate": 16000,
            "n_fft": 256,
            "win_length": 256,
            "hop_length": 64,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8000,
        },
        "patch_embed": {
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "in_chans": 1,
            "embed_dim": 32,
        },
        "masking": {
            "input_size": (16, 16),
            "patch_size": (4, 4),
            "mask_ratio": (0.5, 0.5),
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 16,
            "img_size": (16, 16),
            "patch_size": (4, 4),
            "pos_embed_type": "rope",
        },
    }
    return BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )


def _make_tiny_best_rq3() -> BestRQ3Module:
    net = {
        "feature_encoder": {
            "conv_layers_spec": [(16, 4, 2)],
            "in_channels": 1,
            "dropout": 0.0,
            "mode": "default",
            "conv_bias": False,
            "depthwise": False,
        },
        "masking": {
            "target_masks_per_context": 2,
            "target_prob": 0.2,
            "target_length": 4,
            "distance": 1,
        },
        "sampling": {
            "sample_rate": 16000,
            "enabled": True,
            "num_sections": 8,
            "section_seconds": 2.0,
            "train_only": True,
            "eval_mode": "center_single",
            "loudness_target_dbfs": -14.0,
            "instance_norm": True,
        },
        "encoder": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 319,
            "img_size": (1, 319),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
        "predictor": {
            "embed_dim": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "qkv_bias": True,
            "num_patches": 319,
            "img_size": (1, 319),
            "patch_size": (1, 1),
            "pos_embed_type": "rope",
        },
    }
    return BestRQ3Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        codebook_dim=8,
        vocab_size=64,
    )


def _optimizer_name_sets(
    module: torch.nn.Module, optimizer: HybridMuonAdamW
) -> tuple[set[str], set[str]]:
    name_by_id = {
        id(parameter): name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }
    muon_names = {
        name_by_id[id(parameter)]
        for group in optimizer.muon_optimizer.param_groups
        for parameter in group["params"]
    }
    fallback_names = {
        name_by_id[id(parameter)]
        for group in optimizer.fallback_optimizer.param_groups
        for parameter in group["params"]
    }
    return muon_names, fallback_names


def test_build_optimizer_routes_best_rq2_hidden_linears_to_muon() -> None:
    module = _make_tiny_best_rq2()

    optimizer = build_optimizer(
        module=module,
        name="muon",
        muon={"lr": 5e-4, "weight_decay": 0.01},
        fallback={"lr": 2e-4, "weight_decay": 0.02},
    )

    assert isinstance(optimizer, HybridMuonAdamW)
    muon_names, fallback_names = _optimizer_name_sets(module, optimizer)

    assert "encoder.blocks.0.attn.qkv.weight" in muon_names
    assert "encoder.blocks.0.mlp.fc1.weight" in muon_names
    assert "predictor_input_proj.weight" in muon_names
    assert "rq_proj.weight" in fallback_names
    assert "encoder.blocks.0.norm1.weight" in fallback_names
    assert "encoder.blocks.0.attn.qkv.bias" in fallback_names
    assert "patch_embed.patch_embed.proj.weight" in fallback_names
    assert optimizer.muon_optimizer.param_groups[0]["lr"] == 5e-4
    assert optimizer.fallback_optimizer.param_groups[0]["lr"] == 2e-4


def test_build_optimizer_routes_best_rq3_internal_projections_to_muon() -> None:
    module = _make_tiny_best_rq3()

    optimizer = build_optimizer(
        module=module,
        name="muon",
        muon={"lr": 3e-4, "weight_decay": 0.03},
        fallback={"lr": 1e-4, "weight_decay": 0.04},
    )

    assert isinstance(optimizer, HybridMuonAdamW)
    muon_names, fallback_names = _optimizer_name_sets(module, optimizer)

    assert "encoder.blocks.0.attn.proj.weight" in muon_names
    assert "predictor.blocks.0.mlp.fc2.weight" in muon_names
    assert "encoder_input_proj.weight" in muon_names
    assert "predictor_input_proj.weight" in muon_names
    assert "rq_proj.weight" in fallback_names
    assert "feature_encoder.cnn.0.0.weight" in fallback_names
    assert "encoder.norm.weight" in fallback_names


def test_build_optimizer_muon_inherits_adamw_lr_and_weight_decay_defaults() -> None:
    module = _make_tiny_best_rq2()

    optimizer = build_optimizer(
        module=module,
        name="muon",
        adamw={"lr": 7e-4, "weight_decay": 0.07},
        muon={"momentum": 0.95},
        fallback={},
    )

    assert isinstance(optimizer, HybridMuonAdamW)
    assert optimizer.muon_optimizer.param_groups[0]["lr"] == 7e-4
    assert optimizer.muon_optimizer.param_groups[0]["weight_decay"] == 0.07
    assert optimizer.fallback_optimizer.param_groups[0]["lr"] == 7e-4
    assert optimizer.fallback_optimizer.param_groups[0]["weight_decay"] == 0.07


def test_hybrid_optimizer_state_dict_round_trip_and_scheduler_updates() -> None:
    module = _make_tiny_best_rq2()
    optimizer = build_optimizer(
        module=module,
        name="muon",
        muon={"lr": 5e-4, "weight_decay": 0.01},
        fallback={"lr": 2e-4, "weight_decay": 0.02},
    )
    assert isinstance(optimizer, HybridMuonAdamW)

    for parameter in module.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.randn_like(parameter)
    optimizer.step()

    state_dict = copy.deepcopy(optimizer.state_dict())
    restored = build_optimizer(
        module=module,
        name="muon",
        muon={"lr": 5e-4, "weight_decay": 0.01},
        fallback={"lr": 2e-4, "weight_decay": 0.02},
    )
    assert isinstance(restored, HybridMuonAdamW)
    restored.load_state_dict(state_dict)

    scheduler = torch.optim.lr_scheduler.LambdaLR(restored, lr_lambda=lambda _: 0.5)
    for parameter in module.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.randn_like(parameter)
    restored.step()
    scheduler.step()

    assert restored.muon_optimizer.param_groups[0]["lr"] == 2.5e-4
    assert restored.fallback_optimizer.param_groups[0]["lr"] == 1e-4
    assert len(restored.muon_optimizer.state) > 0
    assert len(restored.fallback_optimizer.state) > 0


def test_best_rq2_configure_optimizers_supports_muon_builder() -> None:
    module = _make_tiny_best_rq2()
    module.optimizer_config = functools.partial(
        build_optimizer,
        name="muon",
        muon={"lr": 5e-4, "weight_decay": 0.01},
        fallback={"lr": 2e-4, "weight_decay": 0.02},
    )
    module.trainer = type(
        "TrainerStub", (), {"max_steps": 20, "estimated_stepping_batches": 20}
    )()

    optim_conf = module.configure_optimizers()

    assert isinstance(optim_conf["optimizer"], HybridMuonAdamW)


def test_best_rq3_configure_optimizers_supports_muon_builder() -> None:
    module = _make_tiny_best_rq3()
    module.optimizer_config = functools.partial(
        build_optimizer,
        name="muon",
        muon={"lr": 5e-4, "weight_decay": 0.01},
        fallback={"lr": 2e-4, "weight_decay": 0.02},
    )
    module.trainer = type(
        "TrainerStub", (), {"max_steps": 20, "estimated_stepping_batches": 20}
    )()

    optim_conf = module.configure_optimizers()

    assert isinstance(optim_conf["optimizer"], HybridMuonAdamW)


def test_best_rq2_muon_config_overrides_are_applied(cfg_train: DictConfig) -> None:
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2/audioset/optimizer/muon"],
        )

    with open_dict(cfg):
        cfg.model.optimizer.adamw.lr = 5e-4

    with open_dict(cfg_train):
        cfg_train.model = cfg.model

    HydraConfig().set_config(cfg_train)
    model = hydra.utils.instantiate(cfg_train.model)
    model.trainer = type(
        "TrainerStub", (), {"max_steps": 20, "estimated_stepping_batches": 20}
    )()

    optim_conf = model.configure_optimizers()
    optimizer = optim_conf["optimizer"]
    scheduler = optim_conf["lr_scheduler"]["scheduler"]

    assert isinstance(optimizer, HybridMuonAdamW)
    assert scheduler.base_lrs == [5e-4, 5e-4]


def _muon_steps(optimizer: torch.optim.Optimizer, params, grads) -> None:
    for step_grads in grads:
        for parameter, grad in zip(params, step_grads):
            parameter.grad = grad.clone()
        optimizer.step()


def test_row_split_muon_without_splits_matches_torch_muon() -> None:
    torch.manual_seed(0)
    initial = [torch.randn(12, 6), torch.randn(6, 9)]
    grads = [[torch.randn_like(p) for p in initial] for _ in range(4)]
    kwargs = {"lr": 1e-2, "weight_decay": 0.1, "adjust_lr_fn": "match_rms_adamw"}

    reference = [torch.nn.Parameter(p.clone()) for p in initial]
    _muon_steps(torch.optim.Muon(reference, **kwargs), reference, grads)
    candidate = [torch.nn.Parameter(p.clone()) for p in initial]
    _muon_steps(RowSplitMuon(candidate, fused=False, **kwargs), candidate, grads)

    for expected, actual in zip(reference, candidate):
        assert torch.equal(expected, actual)


def test_row_split_muon_matches_separate_q_k_v_matrices() -> None:
    torch.manual_seed(0)
    d = 8
    fused_initial = torch.randn(3 * d, d)
    fused_grads = [[torch.randn(3 * d, d)] for _ in range(4)]

    for adjust_lr_fn in (None, "match_rms_adamw"):
        for nesterov in (True, False):
            kwargs = {
                "lr": 1e-2,
                "weight_decay": 0.1,
                "nesterov": nesterov,
                "adjust_lr_fn": adjust_lr_fn,
            }
            separate = [
                torch.nn.Parameter(block.clone()) for block in fused_initial.chunk(3)
            ]
            separate_grads = [list(g.chunk(3)) for (g,) in fused_grads]
            _muon_steps(torch.optim.Muon(separate, **kwargs), separate, separate_grads)

            fused = torch.nn.Parameter(fused_initial.clone())
            optimizer = RowSplitMuon(
                [fused], row_splits={fused: 3}, fused=False, **kwargs
            )
            _muon_steps(optimizer, [fused], fused_grads)

            assert torch.equal(fused, torch.cat(list(separate)))


def test_build_optimizer_splits_only_qkv_weights() -> None:
    module = _make_tiny_best_rq2()
    names = {id(p): n for n, p in module.named_parameters()}

    optimizer = build_optimizer(module=module, name="muon", adamw={"lr": 1e-3})
    split_names = {names[i] for i in optimizer.muon_optimizer._row_splits}
    assert split_names == {
        "encoder.blocks.0.attn.qkv.weight",
        "predictor.blocks.0.attn.qkv.weight",
    }
    assert set(optimizer.muon_optimizer._row_splits.values()) == {3}

    whole = build_optimizer(
        module=module, name="muon", adamw={"lr": 1e-3}, split_qkv=False
    )
    assert whole.muon_optimizer._row_splits == {}


def test_row_split_muon_loads_state_saved_by_torch_muon() -> None:
    """Muon checkpoints written before the split resume unchanged."""
    module = _make_tiny_best_rq2()
    torch.manual_seed(0)
    for parameter in module.parameters():
        parameter.grad = torch.randn_like(parameter)
    current = build_optimizer(module=module, name="muon", adamw={"lr": 1e-3})
    muon_params = current.muon_optimizer.param_groups[0]["params"]

    previous = torch.optim.Muon(muon_params, lr=1e-3)
    previous.step()
    saved = copy.deepcopy(previous.state_dict())

    current.muon_optimizer.load_state_dict(saved)
    assert current.muon_optimizer.state_dict()["state"].keys() == saved["state"].keys()
    for index, parameter in enumerate(muon_params):
        assert torch.equal(
            current.muon_optimizer.state[parameter]["momentum_buffer"],
            saved["state"][index]["momentum_buffer"],
        )
    current.step()


def test_qkv_split_hint_is_not_in_the_state_dict() -> None:
    module = _make_tiny_best_rq2()
    assert module.encoder.blocks[0].attn.qkv.muon_row_splits == 3
    assert not any("muon_row_splits" in key for key in module.state_dict())


def _fused_and_per_matrix_muon(
    initial: list[torch.Tensor],
    grads: list[list[torch.Tensor]],
    row_splits: dict[int, int],
    **kwargs,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list, list]:
    results = []
    for fused in (False, True):
        params = [torch.nn.Parameter(p.clone()) for p in initial]
        optimizer = RowSplitMuon(
            params,
            row_splits={params[i]: s for i, s in row_splits.items()},
            fused=fused,
            compile_update=False,
            **kwargs,
        )
        _muon_steps(optimizer, params, grads)
        results.append((params, optimizer))
    (per_matrix, per_matrix_opt), (fused, fused_opt) = results
    return per_matrix, fused, per_matrix_opt, fused_opt


def test_fused_muon_matches_per_matrix_steps() -> None:
    """Batched Newton-Schulz over same-shape blocks: same step up to BF16 rounding."""
    torch.manual_seed(0)
    # Two fused QKV-like weights, two of their block shape, one wide, one tall.
    initial = [
        torch.randn(24, 8),
        torch.randn(24, 8),
        torch.randn(8, 8),
        torch.randn(8, 8),
        torch.randn(8, 20),
        torch.randn(20, 8),
    ]
    grads = [[torch.randn_like(p) for p in initial] for _ in range(4)]
    for nesterov in (True, False):
        for adjust_lr_fn in (None, "match_rms_adamw"):
            kwargs = {
                "lr": 1e-2,
                "weight_decay": 0.1,
                "nesterov": nesterov,
                "adjust_lr_fn": adjust_lr_fn,
            }
            per_matrix, fused, per_matrix_opt, fused_opt = _fused_and_per_matrix_muon(
                initial, grads, {0: 3, 1: 3}, **kwargs
            )
            for start, expected, actual in zip(initial, per_matrix, fused):
                # The difference is BF16 rounding inside Newton-Schulz, small
                # next to the four steps' total change.
                step = (expected - start).abs().max()
                assert (actual - expected).abs().max() <= 0.02 * step
            for expected, actual in zip(per_matrix, fused):
                torch.testing.assert_close(
                    fused_opt.state[actual]["momentum_buffer"],
                    per_matrix_opt.state[expected]["momentum_buffer"],
                )


def test_fused_muon_state_dict_matches_per_matrix_layout() -> None:
    """Checkpoints move between the fused and per-matrix steps unchanged."""
    torch.manual_seed(0)
    initial = [torch.randn(24, 8), torch.randn(8, 20)]
    grads = [[torch.randn_like(p) for p in initial] for _ in range(2)]
    _, _, per_matrix_opt, fused_opt = _fused_and_per_matrix_muon(
        initial, grads, {0: 3}, lr=1e-2
    )
    per_matrix_state = per_matrix_opt.state_dict()
    fused_state = fused_opt.state_dict()
    assert per_matrix_state["param_groups"] == fused_state["param_groups"]
    assert per_matrix_state["state"].keys() == fused_state["state"].keys()

    params = [torch.nn.Parameter(p.clone()) for p in initial]
    resumed = RowSplitMuon(params, row_splits={params[0]: 3}, lr=1e-2)
    resumed.load_state_dict(per_matrix_state)
    _muon_steps(resumed, params, grads)


def test_build_optimizer_uses_fused_muon_by_default() -> None:
    module = _make_tiny_best_rq2()
    optimizer = build_optimizer(module=module, name="muon", adamw={"lr": 1e-3})
    assert optimizer.muon_optimizer.fused
    assert optimizer.muon_optimizer.compile_update
    per_matrix = build_optimizer(
        module=module,
        name="muon",
        adamw={"lr": 1e-3},
        muon={"fused": False},
    )
    assert not per_matrix.muon_optimizer.fused


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_fused_muon_matches_eager_fused_on_cuda() -> None:
    torch.manual_seed(0)
    initial = [torch.randn(96, 32, device="cuda"), torch.randn(32, 80, device="cuda")]
    grads = [[torch.randn_like(p) for p in initial] for _ in range(3)]
    results = []
    for compile_update in (False, True):
        params = [torch.nn.Parameter(p.clone()) for p in initial]
        optimizer = RowSplitMuon(
            params,
            row_splits={params[0]: 3},
            lr=1e-2,
            compile_update=compile_update,
        )
        _muon_steps(optimizer, params, grads)
        results.append(params)
    for start, eager, compiled in zip(initial, *results):
        step = (eager - start).abs().max()
        assert (compiled - eager).abs().max() <= 0.02 * step
