"""BEST-RQ-3 candidate: configurable spectrogram channels and per-group targets."""

import functools
import math

from hydra import compose, initialize
from lightning import Trainer
from lightning.pytorch.callbacks import GradientAccumulationScheduler
from omegaconf import OmegaConf
import pytest
import torch
from torch.utils.data import DataLoader

from src.models import best_rq3_candidate_module
from src.models.best_rq3_candidate_module import BestRQ3CandidateModule
from src.models.components.channel_group_quantizer import ChannelGroupQuantizer
from src.models.components.patch_quantization import extract_spectrogram_patches
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.spectrogram import Spectrogram
from src.models.components.spectrogram import parse_spectrogram_channel
from tests.test_best_rq22 import _make_tiny_best_rq22_net

SPEC = dict(
    sample_rate=16_000,
    n_fft=256,
    win_length=256,
    hop_length=64,
    n_mels=32,
    f_max=8_000,
)


def test_channel_names_parse_and_validate() -> None:
    assert parse_spectrogram_channel("log_mel") == ("log_mel", 0)
    assert parse_spectrogram_channel("complex_mel_delta") == ("complex_mel", 1)
    assert parse_spectrogram_channel("complex_mel_phase_delta2") == (
        "complex_mel_phase",
        2,
    )
    with pytest.raises(ValueError, match="Unknown spectrogram channel"):
        parse_spectrogram_channel("phase")
    with pytest.raises(ValueError, match="unique"):
        Spectrogram(**SPEC, channels=["log_mel", "log_mel"])
    with pytest.raises(ValueError, match="replaces representation"):
        Spectrogram(**SPEC, channels=["log_mel"], add_delta=True)


@pytest.mark.parametrize(
    ("legacy", "channels"),
    [
        (
            dict(representation="complex_mel", add_delta=True, add_delta_delta=True),
            ["complex_mel", "complex_mel_delta", "complex_mel_delta2"],
        ),
        (dict(add_delta=True), ["log_mel", "log_mel_delta"]),
    ],
)
def test_explicit_channels_match_legacy_representations(legacy, channels) -> None:
    waveform = torch.randn(2, 1, 1600) * 0.1
    reference = Spectrogram(**SPEC, **legacy)(waveform)
    explicit = Spectrogram(**SPEC, channels=channels)(waveform)
    torch.testing.assert_close(explicit, reference, rtol=1e-5, atol=1e-4)


def test_polar_channels_are_consistent_and_full_precision() -> None:
    spectrogram = Spectrogram(
        **SPEC,
        channels=[
            "complex_mel",
            "complex_mel_magnitude",
            "complex_mel_phase",
            "complex_mel_phase_delta",
        ],
    )
    assert spectrogram.output_channels == 5
    assert spectrogram.channel_indices(["complex_mel_phase", "complex_mel"]) == [
        3,
        0,
        1,
    ]
    assert spectrogram.channel_labels[:2] == [
        "complex_mel (real)",
        "complex_mel (imaginary)",
    ]
    waveform = torch.randn(2, 1, 1600) * 0.1
    output = spectrogram(waveform)
    real, imag, magnitude, phase, phase_delta = output.unbind(1)
    torch.testing.assert_close(torch.hypot(real, imag), magnitude)
    retained = magnitude > 1e-3
    torch.testing.assert_close(
        (magnitude * torch.cos(math.pi * phase))[retained], real[retained]
    )
    assert phase.abs().max() <= 1.0
    # Wrapped differences: at most sum(k) / sum(k^2) * 1 = 0.3 for a 5-frame window.
    assert phase_delta.abs().max() <= 0.3 + 1e-6
    with torch.autocast("cpu", dtype=torch.bfloat16):
        autocast = spectrogram(waveform)
    assert autocast.dtype == torch.float32
    torch.testing.assert_close(autocast, output)


def test_phase_delta_has_no_jump_at_the_wrap_point() -> None:
    from src.models.components.spectrogram import _deltas

    # Phase advancing by 0.1 per frame wraps from 1 to -1; its derivative stays 0.1.
    phase = torch.remainder(torch.arange(40) * 0.1 + 1.0, 2.0) - 1.0
    delta = _deltas(phase.view(1, 1, 1, -1), 5, period=2.0)
    torch.testing.assert_close(delta[..., 2:-2], torch.full_like(delta[..., 2:-2], 0.1))


def test_channel_group_quantizer_selects_each_groups_channels() -> None:
    torch.manual_seed(0)
    spec = torch.randn(2, 3, 8, 8)
    patches = extract_spectrogram_patches(spec, (8, 4))
    first = RandomProjectionQuantizer(input_dim=64, cb_dim=4, cb_vocab=16)
    second = RandomProjectionQuantizer(input_dim=32, cb_dim=4, cb_vocab=8)
    grouped = ChannelGroupQuantizer(["a", "b"], [[2, 0], [1]], [first, second], 32)
    codes = grouped(patches)
    assert codes.shape == (2, 2, 2)
    assert grouped.stage_vocab_sizes == [16, 8]
    torch.testing.assert_close(
        codes[..., 0], first(extract_spectrogram_patches(spec[:, [2, 0]], (8, 4)))
    )
    torch.testing.assert_close(
        codes[..., 1], second(extract_spectrogram_patches(spec[:, [1]], (8, 4)))
    )


def _candidate(**kwargs) -> BestRQ3CandidateModule:
    net = _make_tiny_best_rq22_net()
    net["spectrogram"] = dict(
        net["spectrogram"],
        channels=["complex_mel_magnitude", "complex_mel_phase", "log_mel_delta"],
    )
    net["patch_embed"] = dict(net["patch_embed"], in_chans=None)
    return BestRQ3CandidateModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=32,
        **kwargs,
    )


@pytest.mark.parametrize("scheduled", [False, True])
def test_sigreg_rejects_accumulation_before_training(scheduled, tmp_path) -> None:
    model = _candidate(sigreg={"weight": 0.02, "on": ["clip"]})
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        accumulate_grad_batches=1 if scheduled else 2,
        callbacks=[GradientAccumulationScheduler({0: 1, 3: 2})] if scheduled else [],
        max_steps=1,
    )
    loader = DataLoader([{"waveform": torch.randn(1, 512)}] * 4, batch_size=2)
    with pytest.raises(
        ValueError, match="SIGReg does not support gradient accumulation"
    ):
        trainer.fit(model, train_dataloaders=loader)
    assert trainer.global_step == 0


@pytest.mark.parametrize(("weight", "accumulation"), [(0.02, 1), (0.0, 2)])
def test_sigreg_accumulation_guard_allows_supported_training(
    weight, accumulation, tmp_path
):
    model = _candidate(sigreg={"weight": weight, "on": ["clip"]}, warmup_pct=0.0)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
        accumulate_grad_batches=accumulation,
        max_steps=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    loader = DataLoader([{"waveform": torch.randn(1, 512)}] * 4, batch_size=2)
    trainer.fit(model, train_dataloaders=loader)
    assert trainer.global_step == 1


def test_sigreg_rejects_accumulation_enabled_after_setup(tmp_path) -> None:
    model = _candidate(sigreg={"weight": 0.02, "on": ["clip"]})
    model.trainer = Trainer(
        logger=False, enable_checkpointing=False, default_root_dir=tmp_path
    )
    model.setup("fit")
    model.trainer.accumulate_grad_batches = 2
    with pytest.raises(ValueError, match="trainer.accumulate_grad_batches=1"):
        model.on_train_batch_start({}, 0)


TARGETS = [
    {"name": "magnitude", "channels": ["complex_mel_magnitude"]},
    {
        "name": "phase",
        "channels": ["complex_mel_phase"],
        "weight": 0.5,
        "quantizer": {"type": "random", "vocab_size": 16},
    },
]


def test_candidate_without_targets_is_one_flat_target() -> None:
    model = _candidate()
    assert model.patch_embed.in_chans == 3
    assert not model.rvq_enabled
    assert model.quantizer.input_dim == 8 * 8 * 3


def test_candidate_trains_one_head_per_target_group() -> None:
    torch.manual_seed(0)
    model = _candidate(targets=TARGETS)
    model.log = lambda *args, **kwargs: None
    assert [head.out_features for head in model.rvq_heads] == [32, 16]
    assert model.target_group_weights == (1.0, 0.5)
    loss = model.training_step({"waveform": torch.randn(2, 1, 640)}, batch_idx=0)
    loss.backward()
    terms = model._last_loss_terms
    assert set(terms) == {"target_magnitude_loss", "target_phase_loss"}
    expected = (terms["target_magnitude_loss"] + 0.5 * terms["target_phase_loss"]) / 1.5
    torch.testing.assert_close(loss.detach(), expected)
    assert all(head.weight.grad is not None for head in model.rvq_heads)
    assert model.encoder.blocks[0].attn.qkv.weight.grad is not None


def test_candidate_compiled_group_loss_matches_eager(monkeypatch) -> None:
    compiled = torch.compile(
        best_rq3_candidate_module._grouped_hard_classification_loss, backend="eager"
    )
    monkeypatch.setattr(
        best_rq3_candidate_module,
        "_compiled_grouped_hard_classification_loss",
        lambda: compiled,
    )
    torch.manual_seed(0)
    logits = [torch.randn(3, 5, 32), torch.randn(3, 5, 16)]
    targets = torch.stack(
        [torch.randint(0, 32, (3, 5)), torch.randint(0, 16, (3, 5))], dim=-1
    )
    results = []
    for compile_loss in (False, True):
        model = _candidate(targets=TARGETS, compile_loss=compile_loss).train()
        inputs = [x.clone().requires_grad_() for x in logits]
        loss, _ = model._rvq_classification_loss(inputs, targets)
        loss.backward()
        results.append((loss, [x.grad for x in inputs], model._last_loss_terms))
    (eager, eager_grads, eager_terms), (loss, grads, terms) = results
    torch.testing.assert_close(loss, eager)
    for grad, eager_grad in zip(grads, eager_grads, strict=True):
        torch.testing.assert_close(grad, eager_grad)
    for name, value in eager_terms.items():
        torch.testing.assert_close(terms[name], value)


def test_candidate_validates_target_groups(tmp_path) -> None:
    with pytest.raises(ValueError, match="not inputs"):
        _candidate(targets=[{"name": "x", "channels": ["complex_mel"]}])
    with pytest.raises(ValueError, match="unique"):
        _candidate(targets=[TARGETS[0], TARGETS[0]])
    with pytest.raises(ValueError, match="mode=hard"):
        _candidate(targets=TARGETS, target_loss={"mode": "soft"})
    artifact = tmp_path / "codebook.pt"
    torch.save(
        {
            "projection": torch.randn(64, 8),
            "centroids": torch.randn(32, 8),
            "channels": ["complex_mel_phase"],
        },
        artifact,
    )
    with pytest.raises(ValueError, match="codebook fitted on"):
        _candidate(
            targets=[
                {
                    "name": "magnitude",
                    "channels": ["complex_mel_magnitude"],
                    "quantizer": {"type": "fitted", "artifact_path": str(artifact)},
                }
            ]
        )


def test_candidate_compile_modules_map_the_output_head() -> None:
    model = _candidate(
        targets=TARGETS, compile=True, compile_modules=["encoder", "rq_proj"]
    )
    calls = []
    original = best_rq3_candidate_module.compile_named_modules_for_fit
    best_rq3_candidate_module.compile_named_modules_for_fit = (
        lambda module, *, stage, module_names: calls.append(list(module_names))
    )
    try:
        model.setup("fit")
    finally:
        best_rq3_candidate_module.compile_named_modules_for_fit = original
    assert calls == [["encoder", "rvq_heads"]]


@pytest.mark.parametrize(
    "experiment",
    [
        "best_rq_3_candidate/default",
        "best_rq_3_candidate/input/log_mel_delta",
        "best_rq_3_candidate/input/complex_mel_delta2",
        "best_rq_3_candidate/input/complex_mel_delta_delta2",
        "best_rq_3_candidate/input/polar",
        "best_rq_3_candidate/sigreg_registers",
        "best_rq_3_candidate/patch_128x8",
    ],
)
def test_candidate_recipes_compose(experiment: str) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])
    assert cfg.model._target_.endswith("BestRQ3CandidateModule")
    assert cfg.model.net.patch_embed.in_chans is None
    channels = list(cfg.model.net.spectrogram.channels)
    spectrogram = Spectrogram(
        **{
            key: value
            for key, value in cfg.model.net.spectrogram.items()
            if key != "sample_rate"
        },
        sample_rate=16_000,
    )
    for group in cfg.model.targets or []:
        spectrogram.channel_indices(list(group.channels))
    assert channels


def test_candidate_polar_recipe_fast_dev_run(tmp_path) -> None:
    from tests.test_train import _run_train_command

    result = _run_train_command(
        tmp_path,
        extra_overrides=[
            "experiment=best_rq_3_candidate/input/polar",
            "model.compile=false",
            "model.optimizer.fused=false",
            "model.codebook_dim=4",
            "model.vocab_size=8",
            "model.targets.0.quantizer.type=random",
            "model.targets.1.quantizer.type=random",
            "model.net.patch_embed.hmlp_kernel_schedule=null",
            "model.net.patch_embed.hmlp_gemm=false",
            "trainer.precision=32-true",
            "data.num_workers=0",
            "data.persistent_workers=false",
            "~data.return_keys",
            "~data.train_drop_last",
            "~data.gpu_resample",
            "~data.copy_stream",
            "~data.multiprocessing_context",
            "~data.forkserver_preload",
            "~data.train_h5",
        ],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Starting training!" in result.stdout


def test_patch_128x8_recipe_builds_a_64_token_gemm_stem() -> None:
    from src.models.components.patch_embed import PatchEmbed

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_3_candidate/patch_128x8"],
        )
    net = cfg.model.net
    assert list(net.masking.patch_size) == list(net.patch_embed.patch_size) == [128, 8]
    assert net.encoder.num_patches == net.predictor.num_patches == 64
    raw = OmegaConf.to_container(cfg, resolve=False)
    assert raw["codebook_train"]["output_path"] == "${model.quantizer.artifact_path}"
    assert "128x512_128x8_kmeans_2m.pt" in raw["model"]["quantizer"]["artifact_path"]
    stem_cfg = {k: v for k, v in net.patch_embed.items() if k != "in_chans"}
    stem = PatchEmbed(**stem_cfg, in_chans=1)
    reference = PatchEmbed(**dict(stem_cfg, hmlp_gemm=False), in_chans=1)
    reference.load_state_dict(stem.state_dict())
    stem.eval(), reference.eval()
    spec = torch.randn(2, 1, 128, 512)
    tokens = stem(spec)
    assert tokens.shape == (2, 64, 768)
    torch.testing.assert_close(tokens, reference(spec), rtol=1e-4, atol=1e-4)
