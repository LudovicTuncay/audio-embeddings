import copy
import functools

import hydra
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
