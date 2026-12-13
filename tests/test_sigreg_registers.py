"""SIGReg and register tokens of the BEST-RQ-3 candidate."""

import functools
import pytest
import torch

from src.models.best_rq3_candidate_module import BestRQ3CandidateModule
from src.models.components.rope import RotaryEmbedding1D
from src.models.components.sigreg import sigreg_loss
from src.models.components.vit import ViT
from tests.test_best_rq22 import _make_tiny_best_rq22_net


class _OfficialMinimalSIGReg(torch.nn.Module):
    """SIGReg from github.com/rbalestr-lab/lejepa MINIMAL.md, with directions passed in."""

    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj, A):
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


@pytest.mark.parametrize("shape", [(512, 64), (3, 200, 32)])
def test_sigreg_matches_the_official_implementation(shape) -> None:
    torch.manual_seed(0)
    x = torch.randn(*shape) * 1.5 + 0.3
    directions = torch.randn(shape[-1], 256, generator=torch.Generator().manual_seed(7))
    directions /= directions.norm(p=2, dim=0)
    a = x.clone().requires_grad_()
    reference = _OfficialMinimalSIGReg()(a, directions)
    reference.backward()
    b = x.clone().requires_grad_()
    value = sigreg_loss(b, generator=torch.Generator().manual_seed(7))
    value.backward()
    torch.testing.assert_close(value, reference)
    torch.testing.assert_close(b.grad, a.grad)


def test_sigreg_is_small_for_gaussian_and_large_otherwise() -> None:
    gaussian = torch.randn(4096, 64)
    generator = functools.partial(lambda: torch.Generator().manual_seed(0))
    assert sigreg_loss(gaussian, generator=generator()) < 3
    assert sigreg_loss(gaussian * 4 + 1, generator=generator()) > 100
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value = sigreg_loss(gaussian.bfloat16(), generator=generator())
    assert value.dtype == torch.float32


def test_registers_keep_the_output_shape_and_skip_rope(monkeypatch) -> None:
    plain = ViT(embed_dim=32, depth=2, num_heads=4, img_size=(8, 16), patch_size=(8, 4))
    assert "registers" not in dict(plain.named_parameters())
    vit = ViT(
        embed_dim=32,
        depth=2,
        num_heads=4,
        img_size=(8, 16),
        patch_size=(8, 4),
        rope_mode="1d",
        num_registers=3,
    )
    rotated = []
    original = RotaryEmbedding1D.forward

    def record(self, q, k, pos_ids, grid_size):
        rotated.append(q.shape[2])
        return original(self, q, k, pos_ids, grid_size)

    monkeypatch.setattr(RotaryEmbedding1D, "forward", record)
    x = torch.randn(2, 4, 32)
    out = vit(x, pos_ids=torch.tensor([0, 1, 2, 3]), grid_size=(1, 4))
    assert out.shape == (2, 4, 32)
    assert rotated and set(rotated) == {4}  # only the 4 patch tokens are rotated
    out.square().mean().backward()
    assert vit.registers.grad is not None and vit.registers.grad.abs().sum() > 0
    with torch.no_grad():
        # A constant shift would be removed by LayerNorm; change the direction.
        vit.registers.add_(torch.randn_like(vit.registers))
    assert not torch.allclose(vit(x, grid_size=(1, 4)), out)


def _model(**kwargs) -> BestRQ3CandidateModule:
    net = _make_tiny_best_rq22_net()
    net["spectrogram"] = dict(net["spectrogram"], channels=["log_mel", "log_mel_delta"])
    net["patch_embed"] = dict(net["patch_embed"], in_chans=None)
    net["encoder"] = dict(net["encoder"], num_registers=2)
    return BestRQ3CandidateModule(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=net,
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=32,
        **kwargs,
    )


def test_candidate_trains_with_sigreg_and_registers() -> None:
    torch.manual_seed(0)
    model = _model(sigreg={"weight": 0.02, "on": ["tokens", "clip"], "num_slices": 32})
    logged = {}
    model.log = lambda name, value, **kwargs: logged.__setitem__(name, value)
    loss = model.training_step({"waveform": torch.randn(4, 1, 640)}, batch_idx=0)
    loss.backward()
    terms = model._auxiliary_loss_terms
    assert set(terms) == {"sigreg_tokens", "sigreg_clip"}
    assert {"train/sigreg_tokens", "train/sigreg_clip"} <= set(logged)
    assert torch.isfinite(loss)
    assert model.encoder.registers.grad is not None
    # Same directions for the same step (identical on every rank).
    first = model._sigreg_generator_for(torch.device("cpu"), 3).initial_seed()
    assert first == model._sigreg_generator_for(torch.device("cpu"), 3).initial_seed()
    with pytest.raises(ValueError, match="sigreg.on"):
        _model(sigreg={"weight": 0.1, "on": ["patches"]})


def test_candidate_without_extras_has_no_auxiliary_terms() -> None:
    model = _model()
    model.log = lambda *args, **kwargs: None
    model.training_step({"waveform": torch.randn(2, 1, 640)}, batch_idx=0)
    assert model._auxiliary_loss_terms == {}


def test_sigreg_registers_recipe_fast_dev_run(tmp_path) -> None:
    from tests.test_train import _run_train_command

    result = _run_train_command(
        tmp_path,
        extra_overrides=[
            "experiment=best_rq_3_candidate/sigreg_registers",
            "model.compile=false",
            "model.optimizer.fused=false",
            "model.quantizer.type=random",
            "model.codebook_dim=4",
            "model.vocab_size=8",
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
