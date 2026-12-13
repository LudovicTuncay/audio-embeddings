import functools
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from hydra import compose
from hydra import initialize
from lightning.pytorch.loggers import WandbLogger
import pytest
import torch

from src.callbacks.safetensors_callback import SafetensorsCallback
from src.callbacks.wandb_callbacks import WandbOfflineCheckpointCallback
from src.models.best_rq22_module import BestRQ22Module
from src.models.best_rq23_module import BestRQ23Module
from src.models.components.vit import ViT
from src.models.compile_utils import compile_named_modules_for_fit
from tests.test_best_rq22 import _make_tiny_best_rq22_net


def test_selective_compile_keeps_preprocessing_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        compile=True,
        compile_modules=["encoder", "predictor"],
    )
    compiled: list[tuple[torch.nn.Module, dict]] = []

    def fake_compile(child: torch.nn.Module, **kwargs: object) -> None:
        compiled.append((child, kwargs))
        child._compiled_call_impl = child._call_impl

    monkeypatch.setattr(torch.nn.Module, "compile", fake_compile)

    module.setup("validate")
    assert compiled == []
    module.setup("fit")
    module.setup("fit")
    assert compiled == [
        (module.encoder, {"dynamic": True}),
        (module.predictor, {"dynamic": True}),
    ]


@pytest.mark.parametrize(
    "mask_ratio, dynamic", [([0.8, 0.8], False), ([0.6, 0.9], True)]
)
def test_auto_compilation_policy_preserves_ranged_mask_support(
    monkeypatch, mask_ratio, dynamic
):
    net = _make_tiny_best_rq22_net()
    net["masking"]["mask_ratio"] = mask_ratio
    module = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        compile=True,
        compile_modules=["encoder", "predictor"],
        compile_options={"dynamic": "auto", "mode": "max-autotune"},
    )
    options = []

    def fake_compile(child, **kwargs):
        options.append(kwargs)
        child._compiled_call_impl = child._call_impl

    monkeypatch.setattr(torch.nn.Module, "compile", fake_compile)
    module.setup("fit")
    assert options == [{"dynamic": dynamic, "mode": "max-autotune"}] * 2


def test_compilation_preserves_checkpoint_keys_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise the actual in-place API without compiling native CUDA kernels.
    monkeypatch.setattr(
        torch, "compile", functools.partial(torch.compile, backend="eager")
    )
    module = torch.nn.Module()
    module.encoder = torch.nn.Linear(3, 2)
    module.hparams = {"compile": True}
    original_encoder = module.encoder
    eager = torch.nn.Linear(3, 2)
    eager.load_state_dict(module.encoder.state_dict())
    original_keys = tuple(module.state_dict())

    compile_named_modules_for_fit(module, stage="fit", module_names=["encoder"])
    inputs = torch.randn(4, 3)
    actual = module.encoder(inputs)
    expected = eager(inputs)
    actual.sum().backward()
    expected.sum().backward()

    assert module.encoder is original_encoder
    assert tuple(module.state_dict()) == original_keys
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(module.encoder.weight.grad, eager.weight.grad)
    restored = torch.nn.Module()
    restored.encoder = torch.nn.Linear(3, 2)
    restored.load_state_dict(module.state_dict(), strict=True)
    torch.testing.assert_close(restored.encoder(inputs), actual)

    copied = copy.deepcopy(module)
    assert copied.encoder._compiled_call_impl is None
    with torch.no_grad():
        copied.encoder.weight.add_(1.0)
    assert not torch.allclose(copied.encoder(inputs), module.encoder(inputs))


@pytest.mark.parametrize("backend_name", ["eager", "aot_eager"])
def test_compiled_vit_reuses_training_graphs_across_evaluation_and_shapes(
    monkeypatch: pytest.MonkeyPatch,
    backend_name: str,
) -> None:
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.reset()
    graphs: list[torch.fx.GraphModule] = []

    def backend(graph: torch.fx.GraphModule, inputs: list[object]):
        graphs.append(graph)
        return lookup_backend(backend_name)(graph, inputs)

    monkeypatch.setattr(
        torch, "compile", functools.partial(torch.compile, backend=backend)
    )
    module = torch.nn.Module()
    module.hparams = {"compile": True}
    module.encoder = ViT(
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_patches=16,
        img_size=(1, 16),
        patch_size=(1, 1),
        rope_mode="1d",
    )
    eager = copy.deepcopy(module.encoder)
    compile_named_modules_for_fit(module, stage="fit", module_names=["encoder"])
    try:
        with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
            # Lightning sanity validation runs before training and uses inference mode.
            module.eval()
            with torch.inference_mode():
                module.encoder(torch.randn(2, 16, 16), grid_size=(1, 16))
            assert not graphs
            for batch_size, tokens in [(2, 4), (3, 6), (4, 8), (5, 10), (6, 12)]:
                module.train()
                x = torch.randn(batch_size, tokens, 16, requires_grad=True)
                pos_ids = torch.arange(tokens).expand(batch_size, -1)
                actual = module.encoder(x, pos_ids=pos_ids, grid_size=(1, 16))
                expected = eager(x, pos_ids=pos_ids, grid_size=(1, 16))
                torch.testing.assert_close(actual, expected)
                actual.sum().backward()
                assert x.grad is not None
                training_graphs = len(graphs)
                for context in (torch.no_grad, torch.inference_mode):
                    for training in (True, False):
                        module.train(training)
                        with context():
                            module.encoder(
                                torch.randn(batch_size + 1, 16, 16), grid_size=(1, 16)
                            )
                        assert len(graphs) == training_graphs
            # Dynamic shapes should avoid one specialization per input shape.
            assert 1 <= len(graphs) <= 3
    finally:
        torch._dynamo.reset()


def test_compiled_best_rq23_training_after_sanity_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch._dynamo.reset()
    monkeypatch.setattr(
        torch, "compile", functools.partial(torch.compile, backend="aot_eager")
    )
    model = BestRQ23Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        codebook_dim=4,
        vocab_size=8,
        compile=True,
        compile_modules=["encoder", "predictor"],
        predict_all_tokens=True,
        target_loss={"mode": "hybrid"},
    )
    model.log = lambda *args, **kwargs: None
    model.setup("fit")
    batch = {"waveform": torch.randn(2, 1, 640)}
    try:
        for _ in range(2):
            model.eval()
            with torch.inference_mode():
                assert torch.isfinite(model.validation_step(batch, 0))
            model.train()
            loss = model.training_step(batch, 0)
            loss.backward()
            assert torch.isfinite(loss)
            assert model.encoder.blocks[0].attn.qkv.weight.grad is not None
            model.zero_grad(set_to_none=True)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("export_each_epoch", [False, True])
def test_safetensors_export_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export_each_epoch: bool
) -> None:
    callback = SafetensorsCallback(export_on_train_epoch_end=export_each_epoch)
    trainer = SimpleNamespace(checkpoint_callback=SimpleNamespace(dirpath=tmp_path))
    converted: list[Path] = []
    monkeypatch.setattr(callback, "_convert_checkpoints", converted.append)

    callback.on_train_epoch_end(trainer, None)
    assert converted == ([tmp_path] if export_each_epoch else [])
    converted.clear()
    callback.on_fit_end(trainer, None)
    assert converted == [tmp_path]


def test_deferred_wandb_registration_runs_only_at_fit_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = WandbOfflineCheckpointCallback(save_on_train_epoch_end=False)
    logger = Mock(spec=WandbLogger)
    trainer = SimpleNamespace(logger=logger, checkpoint_callback=object())
    save = Mock()
    monkeypatch.setattr(callback, "_save_checkpoints", save)

    callback.on_train_epoch_end(trainer, None)
    save.assert_not_called()
    callback.on_fit_end(trainer, None)
    save.assert_called_once_with(logger, trainer)


@pytest.mark.parametrize(
    "experiment",
    [
        "best_rq_2_2/runtime/300k",
        "best_rq_2_2/scaling/vit_l",
        "best_rq_2_3/default",
        "xares/best_rq_2_2_hmlp",
    ],
)
def test_hmlp_recipes_enable_performance_settings(experiment: str) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])

    assert cfg.model.compile is True
    if experiment.startswith("best_rq_2_3/"):
        # BEST-RQ-2.3 recipes include configs/perf/throughput.yaml.
        assert list(cfg.model.compile_modules) == [
            "patch_embed",
            "encoder",
            "predictor",
            "predictor_input_proj",
            "rq_proj",
        ]
        assert cfg.model.compile_loss is True
        assert cfg.model.net.spectrogram.fused_log_mel is True
        assert cfg.data.gpu_resample is True
    else:
        assert list(cfg.model.compile_modules) == ["encoder", "predictor"]
    assert cfg.model.optimizer.fused is True
    assert cfg.data.persistent_workers is True
    assert list(cfg.data.return_keys) == ["waveform"]
    assert cfg.callbacks.safetensors.export_on_train_epoch_end is False
    assert cfg.callbacks.wandb_offline_checkpoint.save_on_train_epoch_end is False
    assert cfg.callbacks.device_stats is None
    if experiment != "xares/best_rq_2_2_hmlp":
        assert cfg.model.train_metric_interval == 100
        assert cfg.model.compile_options.dynamic == "auto"
        assert cfg.data.train_drop_last is True
        assert cfg.callbacks.throughput.every_n_steps == 100
