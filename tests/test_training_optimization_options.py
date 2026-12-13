"""Opt-in performance settings preserve losses, gradients and checkpoint keys."""

import copy
import functools

import numpy as np
import pytest
import torch

from src.models import best_rq2_module
from src.models.best_rq22_module import BestRQ22Module
from src.models.components.patch_embed import PatchEmbed
from tests.test_best_rq22 import _make_tiny_best_rq22_net


@pytest.mark.parametrize("stem_type", ["linear", "hmlp"])
def test_channels_last_preserves_training_and_checkpoint(stem_type):
    kwargs = dict(
        img_size=(32, 16), patch_size=(8, 4), embed_dim=16, stem_type=stem_type
    )
    eager = PatchEmbed(**kwargs)
    optimized = PatchEmbed(**kwargs, channels_last=True)
    optimized.load_state_dict(eager.state_dict(), strict=True)
    assert tuple(eager.state_dict()) == tuple(optimized.state_dict())
    x = torch.randn(2, 1, 32, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a, b = eager(x), optimized(y)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-3, atol=1e-6)
    for p, q in zip(eager.parameters(), optimized.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-3, atol=1e-6)


def test_compiled_loss_matches_eager_and_preserves_model_copy(monkeypatch):
    compiled = torch.compile(best_rq2_module._hard_classification_loss, backend="eager")
    calls = []

    def get_compiled():
        calls.append(True)
        return compiled

    monkeypatch.setattr(
        best_rq2_module, "_compiled_hard_classification_loss", get_compiled
    )
    eager = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        vocab_size=32,
        z_loss_weight=1e-4,
    )
    optimized = copy.deepcopy(eager)
    optimized.hparams.compile_loss = True
    x = torch.randn(2, 3, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    targets = torch.randint(32, (2, 3))
    expected = eager._classification_loss(x, targets)
    actual = optimized._classification_loss(y, targets)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b)
    expected[0].backward()
    actual[0].backward()
    torch.testing.assert_close(x.grad, y.grad)
    assert calls == [True]
    assert tuple(eager.state_dict()) == tuple(optimized.state_dict())
    cloned = copy.deepcopy(optimized)
    cloned.z_loss_weight = 0.5
    assert cloned._classification_loss(y, targets)[0] > actual[0]
    optimized.eval()
    calls.clear()
    optimized._classification_loss(y, targets)
    assert calls == []


@pytest.mark.parametrize("resume_channels_last", [False, True])
def test_adamw_resume_across_memory_formats(resume_channels_last):
    from src.utils.optimizers import align_adamw_state_layout

    source_format = (
        torch.contiguous_format if resume_channels_last else torch.channels_last
    )
    target_format = (
        torch.channels_last if resume_channels_last else torch.contiguous_format
    )
    source = torch.nn.Parameter(
        torch.randn(4, 3, 2, 2).contiguous(memory_format=source_format)
    )
    optimizer = torch.optim.AdamW([source], lr=0.01, amsgrad=True)
    source.grad = torch.randn_like(source)
    optimizer.step()
    target = torch.nn.Parameter(
        source.detach().clone().contiguous(memory_format=target_format)
    )
    resumed = torch.optim.AdamW([target], lr=0.01, amsgrad=True)
    resumed.register_load_state_dict_post_hook(align_adamw_state_layout)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        assert resumed.state[target][key].stride() == target.stride()
        torch.testing.assert_close(
            resumed.state[target][key], optimizer.state[source][key]
        )
    gradient = torch.randn_like(source)
    source.grad = gradient
    target.grad = gradient.contiguous(memory_format=target_format)
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(source, target)


def test_model_registers_adamw_resume_layout_hook():
    from types import SimpleNamespace
    from src.utils.optimizers import align_adamw_state_layout

    module = BestRQ22Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_best_rq22_net(),
        vocab_size=32,
    )
    module._trainer = SimpleNamespace(max_steps=100)
    optimizer = module.configure_optimizers()["optimizer"]
    assert (
        align_adamw_state_layout
        in optimizer._optimizer_load_state_dict_post_hooks.values()
    )


@pytest.mark.parametrize(
    "shape,patch_size",
    [((3, 1, 128, 512), (128, 4)), ((2, 2, 32, 16), (8, 4)), ((2, 1, 34, 19), (8, 4))],
)
def test_reshape_patch_extraction_matches_unfold(shape, patch_size):
    from src.models.components.patch_quantization import extract_spectrogram_patches

    spec = torch.randn(*shape)
    expected = torch.nn.functional.unfold(
        spec, kernel_size=patch_size, stride=patch_size
    ).transpose(1, 2)
    assert torch.equal(extract_spectrogram_patches(spec, patch_size), expected)


@pytest.mark.parametrize(
    "img_size,patch_size,schedule",
    [
        ((32, 16), (8, 4), None),  # automatic schedule, 4x4 patch grid
        ((128, 8), (128, 4), [[4, 4], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1]]),
    ],
)
@pytest.mark.parametrize("channels_last", [False, True])
def test_hmlp_gemm_matches_convolution_stem(
    img_size, patch_size, schedule, channels_last
):
    kwargs = dict(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=16,
        stem_type="hmlp",
        hmlp_kernel_schedule=schedule,
        bias=False,
        channels_last=channels_last,
    )
    # Float64 keeps BatchNorm's gradient cancellation far below the tolerances.
    torch.manual_seed(0)
    conv = PatchEmbed(**kwargs).double()
    gemm = PatchEmbed(**kwargs, hmlp_gemm=True).double()
    gemm.load_state_dict(conv.state_dict(), strict=True)
    assert tuple(conv.state_dict()) == tuple(gemm.state_dict())
    x = torch.randn(3, 1, *img_size, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a, b = conv(x), gemm(y)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    weight = torch.randn_like(a)
    (a * weight).sum().backward()
    (b * weight).sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-4, atol=1e-5)
    for p, q in zip(conv.parameters(), gemm.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)
    for p, q in zip(conv.buffers(), gemm.buffers()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
    conv.eval()
    gemm.eval()
    torch.testing.assert_close(conv(x), gemm(x), rtol=1e-4, atol=1e-5)


def test_hmlp_gemm_rejects_width_merges_and_linear_stem():
    with pytest.raises(ValueError, match="merge only along height"):
        PatchEmbed(
            img_size=(16, 16),
            patch_size=(8, 8),
            embed_dim=16,
            stem_type="hmlp",
            hmlp_kernel_schedule=[[4, 4], [2, 2]],
            hmlp_gemm=True,
        )
    with pytest.raises(ValueError, match="requires stem_type='hmlp'"):
        PatchEmbed(img_size=(16, 16), patch_size=(8, 8), embed_dim=16, hmlp_gemm=True)


def test_fused_log_mel_matches_torchaudio_and_preserves_state(monkeypatch):
    from src.models.components import spectrogram as spectrogram_module
    from src.models.components.spectrogram import Spectrogram

    compiled = torch.compile(spectrogram_module._power_mel_db, backend="eager")
    calls = []

    def get_compiled():
        calls.append(True)
        return compiled

    monkeypatch.setattr(spectrogram_module, "_compiled_power_mel_db", get_compiled)
    kwargs = dict(
        sample_rate=16000,
        n_fft=512,
        win_length_ms=16,
        hop_length_ms=10,
        n_mels=32,
        f_max=8000,
    )
    reference = Spectrogram(**kwargs)
    fused = Spectrogram(**kwargs, fused_log_mel=True)
    assert tuple(reference.state_dict()) == tuple(fused.state_dict())
    waveform = torch.randn(2, 1, 8000) * 0.1
    for training in (True, False):
        reference.train(training)
        fused.train(training)
        calls.clear()
        torch.testing.assert_close(
            fused(waveform), reference(waveform), rtol=0, atol=1e-4
        )
        assert calls == ([True] if training else [])
    torch.testing.assert_close(
        fused(waveform[:, 0]), reference(waveform[:, 0]), rtol=0, atol=1e-4
    )
    with pytest.raises(ValueError, match="fused_log_mel"):
        Spectrogram(**kwargs, power=1.0, fused_log_mel=True)


def test_fused_complex_mel_features_match_eager(monkeypatch):
    from src.models.components import spectrogram as spectrogram_module
    from src.models.components.spectrogram import Spectrogram

    compiled = torch.compile(spectrogram_module._complex_mel_features, backend="eager")
    calls = []

    def get_compiled():
        calls.append(True)
        return compiled

    monkeypatch.setattr(
        spectrogram_module, "_compiled_complex_mel_features", get_compiled
    )
    kwargs = dict(
        sample_rate=16000,
        n_fft=512,
        win_length_ms=16,
        hop_length_ms=10,
        n_mels=32,
        f_max=8000,
        representation="complex_mel",
        add_delta=True,
        add_delta_delta=True,
    )
    reference = Spectrogram(**kwargs)
    fused = Spectrogram(**kwargs, fused_log_mel=True)
    assert tuple(reference.state_dict()) == tuple(fused.state_dict())
    waveform = torch.randn(2, 1, 8000) * 0.1
    for training in (True, False):
        reference.train(training)
        fused.train(training)
        calls.clear()
        torch.testing.assert_close(fused(waveform), reference(waveform))
        assert calls == ([True] if training else [])


def test_best_rq23_compiled_context_loss_matches_eager_without_syncs(monkeypatch):
    from src.models import best_rq23_module
    from src.models.best_rq23_module import BestRQ23Module

    compiled = torch.compile(
        best_rq23_module._context_classification_loss, backend="eager"
    )
    monkeypatch.setattr(
        best_rq23_module, "_compiled_context_classification_loss", lambda: compiled
    )
    context_loss = {
        "enabled": True,
        "weight": 0.5,
        "distance_weighted": True,
        "warmup_start_pct": 0.0,
        "warmup_end_pct": 0.0,
    }
    models = [
        BestRQ23Module(
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
            net=_make_tiny_best_rq22_net(),
            codebook_dim=8,
            vocab_size=16,
            predict_all_tokens=True,
            context_loss=context_loss,
            compile_loss=compile_loss,
        )
        for compile_loss in (False, True)
    ]
    torch.manual_seed(0)
    logits = torch.randn(3, 10, 16)
    targets = torch.randint(0, 16, (3, 10))
    token_mask = torch.zeros(10, dtype=torch.bool)
    token_mask[[0, 3, 4, 8]] = True
    mask = token_mask.unsqueeze(0).expand(3, -1)
    results = []
    for model in models:
        x = logits.clone().requires_grad_()
        loss = model._classification_loss_for_tokens(
            x, targets, mask=mask, grid_size=(2, 5)
        )
        loss.backward()
        results.append((loss, x.grad, dict(model._last_loss_terms)))
    (eager_loss, eager_grad, eager_terms), (loss, grad, terms) = results
    torch.testing.assert_close(loss, eager_loss)
    torch.testing.assert_close(grad, eager_grad)
    for name in eager_terms:
        torch.testing.assert_close(terms[name], eager_terms[name])

    # Same weights as the index-based helper, at the context positions.
    keep = torch.nonzero(~token_mask).flatten()
    expected = BestRQ23Module._context_distance_weights(
        keep_indices=keep,
        mask_indices=torch.nonzero(token_mask).flatten(),
        grid_size=(2, 5),
        distance_weighted=True,
    )
    dense = BestRQ23Module._dense_context_weights(
        token_mask, grid_size=(2, 5), distance_weighted=True
    )
    torch.testing.assert_close(dense[keep], expected)
    assert torch.all(dense[token_mask] == 0)
    # A mask that differs between samples is still rejected.
    with pytest.raises(ValueError, match="shared mask"):
        models[0]._classification_loss_for_tokens(
            logits,
            targets,
            mask=torch.stack([token_mask, ~token_mask, token_mask]),
            grid_size=(2, 5),
        )


def test_sdpa_backend_preference_keeps_attention_and_falls_back_on_cpu():
    from src.models.components.rope import RoPEAttention
    from src.models.components.vit import ViT

    default = RoPEAttention(32, num_heads=4)
    efficient = RoPEAttention(32, num_heads=4, sdpa_backend="efficient")
    efficient.load_state_dict(default.state_dict())
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(efficient(x), default(x))
    vit = ViT(embed_dim=32, depth=1, num_heads=4, sdpa_backend="efficient")
    assert vit.blocks[0].attn.sdpa_backends[0].name == "EFFICIENT_ATTENTION"
    with pytest.raises(ValueError, match="sdpa_backend"):
        RoPEAttention(32, num_heads=4, sdpa_backend="fast")


def test_vit_b_performance_recipe_enables_equivalent_fast_paths():
    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_2/performance/vit_b"],
        )
    net = cfg.model.net
    assert net.spectrogram.fused_log_mel is True
    assert net.patch_embed.hmlp_gemm is True
    assert net.encoder.sdpa_backend == "efficient"
    assert net.predictor.sdpa_backend == "efficient"
    assert cfg.experiment_batch_size == 256


def _write_pcm_h5(path, waveforms, sample_rate=32000):
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("waveform", data=waveforms)
        f.create_dataset("target", data=np.zeros((len(waveforms), 2), dtype=np.float32))
        f.create_dataset("audio_name", data=np.array([b"a"] * len(waveforms)))
        f.attrs["sample_rate"] = sample_rate


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_gpu_resample_matches_cpu_resampling(tmp_path, device):
    from src.data.audioset_datamodule import AudioSetDataModule
    from src.data.audioset_datamodule import AudioSetDataset

    rng = np.random.default_rng(0)
    pcm = rng.integers(-20000, 20000, size=(3, 32000 * 2), dtype=np.int16)
    _write_pcm_h5(tmp_path / "train.h5", pcm)
    common = dict(
        max_length=16000 * 2, target_sample_rate=16000, return_keys=["waveform"]
    )
    cpu = AudioSetDataset(str(tmp_path / "train.h5"), **common)
    deferred = AudioSetDataset(
        str(tmp_path / "train.h5"), defer_resample=True, **common
    )
    dm = AudioSetDataModule(
        data_dir=str(tmp_path),
        target_sample_rate=16000,
        max_audio_length_sec=2.0,
        gpu_resample=True,
    )
    for idx in range(3):
        expected = cpu[idx]["waveform"]
        raw = deferred[idx]["waveform"]
        assert raw.dtype == torch.int16 and raw.shape == (1, 64000)
        actual = dm.resample_pcm(raw.unsqueeze(0).to(device), 32000)[0].cpu()
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)


def test_gpu_resample_hook_only_touches_int16_batches(tmp_path):
    from src.data.audioset_datamodule import AudioSetDataModule
    from src.data.audioset_datamodule import AudioSetDataset

    dm = AudioSetDataModule(data_dir=str(tmp_path), gpu_resample=True)
    floats = {"waveform": torch.zeros(2, 1, 10)}
    assert dm.on_after_batch_transfer(floats, 0)["waveform"] is floats["waveform"]
    off = AudioSetDataModule(data_dir=str(tmp_path))
    ints = {"waveform": torch.zeros(2, 1, 10, dtype=torch.int16)}
    assert off.on_after_batch_transfer(ints, 0)["waveform"].dtype == torch.int16
    _write_pcm_h5(tmp_path / "x.h5", np.zeros((1, 100), dtype=np.int16))
    with pytest.raises(ValueError, match="defer_resample"):
        AudioSetDataset(
            str(tmp_path / "x.h5"), crop_mode="max energy", defer_resample=True
        )


def test_forkserver_workers_load_the_same_batches(tmp_path):
    from src.data.audioset_datamodule import AudioSetDataModule

    rng = np.random.default_rng(0)
    pcm = rng.integers(-20000, 20000, size=(4, 32000), dtype=np.int16)
    for name in ("train.h5", "val.h5"):
        _write_pcm_h5(tmp_path / name, pcm)
    batches = {}
    for context in (None, "forkserver"):
        dm = AudioSetDataModule(
            data_dir=str(tmp_path),
            train_h5="train.h5",
            val_h5="val.h5",
            batch_size=2,
            num_workers=2,
            max_audio_length_sec=1.0,
            return_keys=["waveform"],
            gpu_resample=True,
            persistent_workers=True,
            multiprocessing_context=context,
        )
        dm.setup("fit")
        loader = dm.val_dataloader()
        assert loader.multiprocessing_context is None or (
            loader.multiprocessing_context.get_start_method() == context
        )
        batches[context] = torch.cat([b["waveform"] for b in loader])
    torch.testing.assert_close(batches["forkserver"], batches[None], rtol=0, atol=0)


@pytest.mark.parametrize(
    "experiment",
    [
        "best_rq_2_2/audioset_200k/default",
        "best_rq_2_3/candidates/loops/baseline",
        "best_rq_2_3/candidates/loops/plain_compute",
        "best_rq_2_3/candidates/sigreg/pooled",
    ],
)
def test_throughput_overlay_starts_workers_with_forkserver(experiment):
    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={experiment}"],
        )
    assert cfg.data.multiprocessing_context == "forkserver"
    assert cfg.data.forkserver_preload is True
    assert cfg.data.eval_num_workers == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_copy_stream_transfer_matches_default_transfer(tmp_path):
    from src.data.audioset_datamodule import AudioSetDataModule

    batch = {
        "waveform": torch.randint(-100, 100, (4, 1, 64), dtype=torch.int16).pin_memory()
    }
    device = torch.device("cuda")
    plain = AudioSetDataModule(data_dir=str(tmp_path))
    side = AudioSetDataModule(data_dir=str(tmp_path), copy_stream=True)
    expected = plain.transfer_batch_to_device(dict(batch), device, 0)["waveform"]
    actual = side.transfer_batch_to_device(dict(batch), device, 0)["waveform"]
    assert actual.device.type == "cuda"
    torch.testing.assert_close(actual.float().sum(), expected.float().sum())
    torch.testing.assert_close(actual, expected)


def test_low_sync_ddp_strategy_throttles_sigterm_broadcast(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.strategies import DDPStrategy

    from src.utils.ddp_strategy import LowSyncDDPStrategy

    monkeypatch.setattr(DDPStrategy, "setup", lambda self, trainer: None)
    calls = []
    progress = SimpleNamespace(total=SimpleNamespace(ready=0))
    epoch_loop = SimpleNamespace(
        batch_progress=progress, _broadcast_sigterm_tensor=lambda: calls.append(1)
    )
    trainer = SimpleNamespace(fit_loop=SimpleNamespace(epoch_loop=epoch_loop))
    strategy = LowSyncDDPStrategy(sigterm_check_every_n_steps=3)
    strategy.setup(trainer)
    for ready in range(1, 10):
        progress.total.ready = ready
        epoch_loop._broadcast_sigterm_tensor()
    assert len(calls) == 3  # batches 3, 6 and 9
    with pytest.raises(ValueError, match="sigterm_check_every_n_steps"):
        LowSyncDDPStrategy(sigterm_check_every_n_steps=0)
