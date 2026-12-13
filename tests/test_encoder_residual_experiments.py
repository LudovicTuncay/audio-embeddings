from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from src.models.components.vit import ViT
from src.train import _multitarget_plan


@pytest.mark.parametrize("mode", ("full_attnres", "dca"))
def test_200k_encoder_residual_recipe(mode: str) -> None:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"),
    ):
        cfg = compose(
            config_name="train", overrides=[f"experiment=best_rq_2_3/residuals/{mode}"]
        )
    plan = _multitarget_plan(cfg)
    assert plan.fork_steps == (180000,)
    assert plan.warmup_steps == 5000
    assert [target.target_steps for target in plan.targets] == [200000]
    assert cfg.trainer.max_steps == 200000
    assert cfg.data.batch_size * cfg.trainer.accumulate_grad_batches == 256
    assert cfg.model.net.encoder.residual_type == mode
    assert cfg.model.net.predictor.residual_type == "standard"
    assert cfg.model.net.encoder.depth == 12 and cfg.model.net.encoder.embed_dim == 768
    assert cfg.whitening.enabled


def test_dca_starts_as_standard_and_learns_all_routes() -> None:
    options = dict(
        embed_dim=16,
        depth=5,
        num_heads=2,
        num_patches=12,
        img_size=(8, 24),
        patch_size=(8, 2),
        rope_mode="1d",
        num_registers=1,
        qk_norm=True,
    )
    standard = ViT(**options)
    model = ViT(**options, residual_type="dca", dca_history=2)
    model.load_state_dict(standard.state_dict(), strict=False)
    tokens = torch.randn(2, 4, 16)
    positions = torch.tensor([[1, 3, 5, 7], [0, 2, 4, 6]])
    output = model(tokens, pos_ids=positions)
    torch.testing.assert_close(
        output, standard(tokens, pos_ids=positions), atol=1e-5, rtol=1e-5
    )
    (output * torch.randn_like(output)).sum().backward()
    for router in [r for block in model.blocks for r in block.depth_routers] + [
        model.dca_readout
    ]:
        for param in router.parameters():
            assert (
                param.grad is not None
                and param.grad.isfinite().all()
                and param.grad.abs().max() > 0
            )
    assert model.blocks[-1].depth_routers[0].base.shape == (4, 16)
