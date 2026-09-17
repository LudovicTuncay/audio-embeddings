import pytest
import torch

from src.models.components.rope import RoPEAttention
from src.models.components.rope import RotaryEmbedding1D
from src.models.components.rope import RotaryEmbedding2D
from src.models.components.vit import ViT


def test_rotary_embedding_requires_dim_divisible_by_four() -> None:
    with pytest.raises(AssertionError, match="divisible by 4"):
        RotaryEmbedding2D(dim=10)


def test_rotary_embedding_preserves_tensor_shapes() -> None:
    rope = RotaryEmbedding2D(dim=8, max_res=(2, 2))

    q = torch.randn(2, 1, 4, 8)
    k = torch.randn(2, 1, 4, 8)
    pos_ids = torch.arange(4)

    q_rot, k_rot = rope(q, k, pos_ids=pos_ids, grid_size=(2, 2))

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_rotary_embedding_axis_selectivity() -> None:
    rope = RotaryEmbedding2D(dim=64, max_res=(4, 4))
    q = torch.ones(1, 1, 16, 64)
    k = torch.ones(1, 1, 16, 64)
    pos_ids = torch.arange(16).unsqueeze(0)

    q_rot, _ = rope(q, k, pos_ids=pos_ids, grid_size=(4, 4))
    q_grid = q_rot.reshape(4, 4, 64)

    diff_w_first_half = (q_grid[0, 0, :32] - q_grid[0, 1, :32]).abs().sum()
    diff_w_second_half = (q_grid[0, 0, 32:] - q_grid[0, 1, 32:]).abs().sum()
    diff_h_first_half = (q_grid[0, 0, :32] - q_grid[1, 0, :32]).abs().sum()
    diff_h_second_half = (q_grid[0, 0, 32:] - q_grid[1, 0, 32:]).abs().sum()

    assert diff_w_first_half < 1e-5
    assert diff_w_second_half > 1.0
    assert diff_h_first_half > 1.0
    assert diff_h_second_half < 1e-5


def test_rotary_embedding_1d_uses_full_head_for_time() -> None:
    rope = RotaryEmbedding1D(dim=8, max_seq_len=4)
    q = torch.ones(1, 1, 4, 8)
    k = torch.ones(1, 1, 4, 8)
    pos_ids = torch.arange(4)

    q_rot, k_rot = rope(q, k, pos_ids=pos_ids, grid_size=(1, 4))

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert (q_rot[0, 0, 0, :4] - q_rot[0, 0, 1, :4]).abs().sum() > 0
    assert (q_rot[0, 0, 0, 4:] - q_rot[0, 0, 1, 4:]).abs().sum() > 0


def test_vit_selects_1d_rope_and_runs_full_frequency_patch_grid() -> None:
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=4,
        img_size=(8, 8),
        patch_size=(8, 2),
        rope_mode="1d",
    )

    output = model(torch.randn(2, 4, 32), grid_size=(1, 4))

    assert isinstance(model.rope, RotaryEmbedding1D)
    assert output.shape == (2, 4, 32)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    ("patch_size", "expected_mode", "expected_type"),
    [
        ((8, 2), "1d", RotaryEmbedding1D),
        ((7, 2), "2d", RotaryEmbedding2D),
        ((4, 2), "2d", RotaryEmbedding2D),
    ],
)
def test_vit_automatically_selects_rope_mode_from_patch_geometry(
    patch_size: tuple[int, int],
    expected_mode: str,
    expected_type: type[RotaryEmbedding1D] | type[RotaryEmbedding2D],
) -> None:
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=8,
        img_size=(8, 8),
        patch_size=patch_size,
        rope_mode="auto",
    )

    assert model.rope_mode == expected_mode
    assert isinstance(model.rope, expected_type)


def test_vit_explicit_rope_mode_overrides_patch_geometry() -> None:
    model = ViT(
        embed_dim=32,
        depth=1,
        num_heads=4,
        num_patches=4,
        img_size=(8, 8),
        patch_size=(8, 2),
        rope_mode="2d",
    )

    assert model.rope_mode == "2d"
    assert isinstance(model.rope, RotaryEmbedding2D)


def _reference_attention(
    module: RoPEAttention,
    x: torch.Tensor,
    pos_ids: torch.Tensor | None = None,
    grid_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    bsz, num_tokens, channels = x.shape
    qkv = (
        module.qkv(x)
        .reshape(bsz, num_tokens, 3, module.num_heads, channels // module.num_heads)
        .permute(2, 0, 3, 1, 4)
    )
    q, k, v = qkv[0], qkv[1], qkv[2]

    if module.rope is not None and pos_ids is not None and grid_size is not None:
        q, k = module.rope(q, k, pos_ids, grid_size)

    attn = (q @ k.transpose(-2, -1)) * module.scale
    attn = attn.softmax(dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, channels)
    out = module.proj(out)
    out = module.proj_drop(out)
    return out


def test_rope_attention_matches_reference_without_rope() -> None:
    torch.manual_seed(0)
    module = RoPEAttention(dim=32, num_heads=4, qkv_bias=True)
    module.eval()

    x = torch.randn(2, 7, 32)

    expected = _reference_attention(module, x)
    actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_rope_attention_matches_reference_with_rope() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding2D(dim=8, max_res=(2, 4))
    module = RoPEAttention(dim=32, num_heads=4, qkv_bias=True, rope=rope)
    module.eval()

    x = torch.randn(2, 8, 32)
    pos_ids = torch.arange(8).unsqueeze(0).expand(2, -1)
    grid_size = (2, 4)

    expected = _reference_attention(module, x, pos_ids=pos_ids, grid_size=grid_size)
    actual = module(x, pos_ids=pos_ids, grid_size=grid_size)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_rope_attention_supports_qk_norm() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding2D(dim=8, max_res=(2, 4))
    module = RoPEAttention(
        dim=32,
        num_heads=4,
        qkv_bias=True,
        rope=rope,
        qk_norm=True,
        qk_norm_type="layernorm",
    )
    module.eval()

    x = torch.randn(2, 8, 32)
    pos_ids = torch.arange(8).unsqueeze(0).expand(2, -1)
    out = module(x, pos_ids=pos_ids, grid_size=(2, 4))

    assert isinstance(module.q_norm, torch.nn.LayerNorm)
    assert isinstance(module.k_norm, torch.nn.LayerNorm)
    assert out.shape == (2, 8, 32)
    assert torch.isfinite(out).all()
