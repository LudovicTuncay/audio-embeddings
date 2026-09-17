import functools

import torch

from src.models.best_rq2_module import BestRQ2Module
from src.models.components.anisotropy import sigreg_strong_loss
from src.models.components.anisotropy import sigreg_weak_loss
from tests.test_model_forward import _make_tiny_net_config


def test_sigreg_losses_handle_token_embeddings() -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(2, 8, 32)

    sigreg = sigreg_strong_loss(embeddings, sketch_dim=8)
    weak_sigreg = sigreg_weak_loss(embeddings, sketch_dim=8)

    assert sigreg.ndim == 0
    assert weak_sigreg.ndim == 0
    assert torch.isfinite(sigreg)
    assert torch.isfinite(weak_sigreg)


def test_sigreg_losses_handle_bfloat16_inputs() -> None:
    torch.manual_seed(0)
    embeddings = torch.randn(16, 32, dtype=torch.bfloat16)

    assert torch.isfinite(sigreg_strong_loss(embeddings, sketch_dim=8))
    assert torch.isfinite(sigreg_weak_loss(embeddings, sketch_dim=8))


def test_best_rq2_validation_logs_sigreg_metrics() -> None:
    torch.manual_seed(0)
    module = BestRQ2Module(
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
        net=_make_tiny_net_config(),
        spectrogram_adjustment_mode="truncate",
        codebook_dim=8,
        vocab_size=64,
    )
    logged: dict[str, torch.Tensor] = {}

    def capture_log(
        name: str, value: torch.Tensor, *args: object, **kwargs: object
    ) -> None:
        del args, kwargs
        logged[name] = value.detach()

    module.log = capture_log

    batch = {"waveform": torch.randn(2, 1, 640)}
    loss = module.validation_step(batch, batch_idx=0)

    assert torch.isfinite(loss)
    assert "val/sigreg" in logged
    assert "val/weak_sigreg" in logged
    assert torch.isfinite(logged["val/sigreg"])
    assert torch.isfinite(logged["val/weak_sigreg"])
