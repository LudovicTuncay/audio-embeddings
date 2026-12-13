from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

import torch
import torch.nn as nn
from timm.layers import DropPath
from timm.layers import Mlp

from src.models.components.normalization import MixedPrecisionRMSNorm
from src.models.components.rope import RoPEAttention
from src.models.components.rope import RotaryEmbedding1D
from src.models.components.rope import RotaryEmbedding2D


class BufferedDropPath(DropPath):
    """timm DropPath with the drop rate held in a buffer instead of a float.

    Dynamo guards on Python float attributes, so blocks that differ only in their
    stochastic-depth rate would each compile separately; with a buffer they share
    one graph under per-block compilation. Same masking and scaling as timm.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__(drop_prob)
        self.register_buffer(
            "keep_prob", torch.tensor(1.0 - drop_prob), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(self.keep_prob)
        return x * random_tensor.div_(self.keep_prob)


class DepthRouter(nn.Module):
    """GRN-v3 (Heddes et al.): per-source channel weights plus token-dependent gates."""

    def __init__(self, sources: int, dim: int) -> None:
        super().__init__()
        self.base = nn.Parameter(torch.ones(sources, dim))
        self.direction = nn.Parameter(torch.zeros(dim))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # Choose the right derivative of ReLU at zero so an initially neutral
        # router can learn its dynamic weights on the first backward pass.
        scores = history @ self.direction.to(history.dtype)
        gates = torch.where(scores >= 0, scores, 0.0)
        weights = self.base.to(history.dtype)[:, None, None, :] + gates.unsqueeze(-1)
        return (weights * history).sum(dim=0)


class FullAttentionResidual(nn.Module):
    """Softmax attention over all preceding outputs along model depth."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = MixedPrecisionRMSNorm(dim)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        if not values:
            raise ValueError("FullAttentionResidual requires at least one value")

        expected_shape = values[0].shape
        if len(expected_shape) != 3 or expected_shape[-1] != self.dim:
            raise ValueError(
                "FullAttentionResidual values must have shape [B, N, D] with "
                f"D={self.dim}, got {expected_shape}"
            )
        for index, value in enumerate(values[1:], start=1):
            if value.shape != expected_shape:
                raise ValueError(
                    "FullAttentionResidual values must have identical shapes; "
                    f"value 0 has {expected_shape}, value {index} has {value.shape}"
                )

        stacked_values = torch.stack(tuple(values), dim=0)
        keys = self.norm(stacked_values)
        logits = torch.einsum("d,l b n d->l b n", self.query, keys)
        weights = logits.softmax(dim=0)
        return torch.einsum("l b n,l b n d->b n d", weights, stacked_values)


def build_norm_layer(
    *,
    dim: int,
    norm_type: str = "layernorm",
    norm_layer: Callable[[int], nn.Module] | None = None,
    norm_eps: float | None = None,
) -> nn.Module:
    """Build a token-channel normalization layer.

    `norm_layer` is kept for backward compatibility with direct Python
    construction. Configs should prefer `norm_type` so choices are explicit in
    Hydra overrides and experiment files.
    """
    if norm_layer is not None:
        if norm_eps is not None:
            raise ValueError("Set norm_eps or a custom norm_layer, not both")
        return norm_layer(dim)

    if norm_eps is not None and norm_eps <= 0:
        raise ValueError(f"norm_eps must be positive, got {norm_eps}")
    kwargs = {} if norm_eps is None else {"eps": norm_eps}
    normalized = norm_type.strip().lower().replace("_", "")
    if normalized == "layernorm":
        return nn.LayerNorm(dim, **kwargs)
    if normalized == "rmsnorm":
        return MixedPrecisionRMSNorm(dim, **kwargs)

    raise ValueError(
        f"Unknown norm_type={norm_type!r}; expected 'layernorm' or 'rmsnorm'"
    )


def build_gelu_mlp(
    *,
    dim: int,
    mlp_ratio: float,
    act_layer: type[nn.Module],
    drop: float,
    bias: bool = True,
) -> nn.Module:
    """Build the baseline ViT feed-forward layer used before ablations."""
    return Mlp(
        in_features=dim,
        hidden_features=int(dim * mlp_ratio),
        act_layer=act_layer,
        bias=bias,
        drop=drop,
    )


class SwiGLUMlp(nn.Module):
    """SwiGLU feed-forward layer for transformer ablations.

    The hidden dimension is controlled by `mlp_ratio` in the same place as the
    baseline MLP. GLU variants normally use a smaller ratio such as 8/3 because
    they have two input projections before the output projection.
    """

    def __init__(
        self,
        *,
        dim: int,
        hidden_features: int,
        drop: float,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden_features, bias=bias)
        self.value = nn.Linear(dim, hidden_features, bias=bias)
        self.proj = nn.Linear(hidden_features, dim, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.silu(self.gate(x)) * self.value(x)
        x = self.drop(x)
        x = self.proj(x)
        return self.drop(x)


def build_mlp(
    *,
    dim: int,
    mlp_ratio: float,
    mlp_type: str = "gelu_mlp",
    act_layer: type[nn.Module],
    drop: float,
    bias: bool = True,
) -> nn.Module:
    """Build the transformer feed-forward layer selected by config."""
    hidden_features = int(dim * mlp_ratio)
    normalized = mlp_type.strip().lower().replace("-", "_")

    if normalized == "gelu_mlp":
        return build_gelu_mlp(
            dim=dim,
            mlp_ratio=mlp_ratio,
            act_layer=act_layer,
            drop=drop,
            bias=bias,
        )
    if normalized == "swiglu":
        return SwiGLUMlp(
            dim=dim,
            hidden_features=hidden_features,
            drop=drop,
            bias=bias,
        )

    raise ValueError(f"Unknown mlp_type={mlp_type!r}; expected 'gelu_mlp' or 'swiglu'")


class RoPEBlock(nn.Module):
    """Pre-norm transformer block with RoPE-aware attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        mlp_bias: bool = True,
        qk_norm: bool = False,
        qk_norm_type: str = "layernorm",
        mlp_type: str = "gelu_mlp",
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_type: str = "layernorm",
        norm_layer: Callable[[int], nn.Module] | None = None,
        rope: RotaryEmbedding1D | RotaryEmbedding2D | None = None,
        residual_type: str = "standard",
        norm_eps: float | None = None,
        sdpa_backend: str | None = None,
        dca_sources: int = 1,
    ) -> None:
        super().__init__()
        self.residual_type = residual_type.strip().lower().replace("-", "_")
        if self.residual_type not in {"standard", "full_attnres", "dca"}:
            raise ValueError(
                f"Unknown residual_type={residual_type!r}; expected 'standard' "
                "or 'full_attnres' or 'dca'"
            )
        self.norm1 = build_norm_layer(
            dim=dim,
            norm_type=norm_type,
            norm_layer=norm_layer,
            norm_eps=norm_eps,
        )
        self.attn = RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            rope=rope,
            qk_norm=qk_norm,
            qk_norm_type=qk_norm_type,
            sdpa_backend=sdpa_backend,
        )
        self.norm2 = build_norm_layer(
            dim=dim,
            norm_type=norm_type,
            norm_layer=norm_layer,
            norm_eps=norm_eps,
        )
        self.mlp = build_mlp(
            dim=dim,
            mlp_ratio=mlp_ratio,
            mlp_type=mlp_type,
            act_layer=act_layer,
            drop=proj_drop,
            bias=mlp_bias,
        )
        self.drop_path = (
            BufferedDropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )
        self.depth_routers = (
            nn.ModuleList(DepthRouter(dca_sources, dim) for _ in range(3))
            if self.residual_type == "dca"
            else None
        )
        if self.residual_type == "full_attnres":
            self.attention_residual = FullAttentionResidual(dim)
            self.mlp_residual = FullAttentionResidual(dim)
        else:
            self.attention_residual = None
            self.mlp_residual = None

    def dca_update(
        self,
        history: torch.Tensor,
        pos_ids: torch.Tensor | None,
        grid_size: tuple[int, int],
    ) -> torch.Tensor:
        """Return the block contribution, keeping the routed query on the MLP skip."""
        query, key, value = (router(history) for router in self.depth_routers)
        attention = self.drop_path(
            self.attn(
                self.norm1(query),
                pos_ids=pos_ids,
                grid_size=grid_size,
                kv_inputs=(self.norm1(key), self.norm1(value)),
            )
        )
        return attention + self.mlp_output(query + attention)

    def attention_output(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        grid_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        return self.drop_path(
            self.attn(self.norm1(x), pos_ids=pos_ids, grid_size=grid_size)
        )

    def mlp_output(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop_path(self.mlp(self.norm2(x)))

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        grid_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        x = x + self.attention_output(x, pos_ids=pos_ids, grid_size=grid_size)
        x = x + self.mlp_output(x)
        return x
