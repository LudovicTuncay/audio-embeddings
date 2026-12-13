from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend
from torch.nn.attention import sdpa_kernel

from src.models.components.normalization import MixedPrecisionRMSNorm


_SDPA_BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "math": SDPBackend.MATH,
}


def _sdpa_backend_priority(backend: str | None) -> list[SDPBackend] | None:
    """Try the requested SDPA backend first, falling back to PyTorch's order."""
    if backend is None:
        return None
    normalized = backend.strip().lower()
    if normalized not in _SDPA_BACKENDS:
        raise ValueError(
            f"Unknown sdpa_backend={backend!r}; expected one of {sorted(_SDPA_BACKENDS)}"
        )
    preferred = _SDPA_BACKENDS[normalized]
    return [preferred] + [b for b in _SDPA_BACKENDS.values() if b != preferred]


def _cos_sin_table(
    length: int, inv_freq: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(length, device=device, dtype=dtype)
    freqs = torch.einsum("i,j->ij", positions, inv_freq)
    embedding = torch.cat((freqs, freqs), dim=-1)
    return embedding.cos(), embedding.sin()


def _build_qk_norm(norm_type: str, head_dim: int) -> nn.Module:
    normalized = norm_type.strip().lower().replace("_", "")
    if normalized == "layernorm":
        return nn.LayerNorm(head_dim)
    if normalized == "rmsnorm":
        return MixedPrecisionRMSNorm(head_dim)
    raise ValueError(
        f"Unknown qk_norm_type={norm_type!r}; expected 'layernorm' or 'rmsnorm'"
    )


class RotaryEmbedding2D(nn.Module):
    def __init__(
        self,
        dim: int,
        max_res: Tuple[int, int] = (128, 256),
        temperature: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_h, self.max_w = max_res
        self.temperature = temperature

        # Check if dim is divisible by 4 (since we split into 2 for H/W, and each needs 2 for complex)
        assert dim % 4 == 0, "Embedding dimension must be divisible by 4 for 2D RoPE"

        dim_h = dim // 2
        dim_w = dim // 2

        # Generate frequencies for H and W
        # inv_freq_h: [dim_h // 2]
        inv_freq_h = 1.0 / (temperature ** (torch.arange(0, dim_h, 2).float() / dim_h))
        inv_freq_w = 1.0 / (temperature ** (torch.arange(0, dim_w, 2).float() / dim_w))

        self.register_buffer("inv_freq_h", inv_freq_h)
        self.register_buffer("inv_freq_w", inv_freq_w)

        # Cache
        self.cached_cos_sin_h = None
        self.cached_cos_sin_w = None

    def _update_cache(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        # Generate grid
        # We need to support arbitrary positions, but usually we just precompute for max_res
        # or compute on the fly for the given indices.
        # Let's compute for max_res and index into it.

        if self.cached_cos_sin_h is None or self.cached_cos_sin_h[0].shape[0] < h:
            self.cached_cos_sin_h = _cos_sin_table(h, self.inv_freq_h, device, dtype)

        if self.cached_cos_sin_w is None or self.cached_cos_sin_w[0].shape[0] < w:
            self.cached_cos_sin_w = _cos_sin_table(w, self.inv_freq_w, device, dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_ids: torch.Tensor,
        grid_size: Tuple[int, int],
    ):
        # q, k: [B, num_heads, N, head_dim]
        # pos_ids: [B, N] or [N] (indices of patches)
        # grid_size: (H, W) - original grid size to decode pos_ids

        B, num_heads, N, D = q.shape
        H_grid, W_grid = grid_size

        # Decode pos_ids to (h, w)
        # pos_ids are indices in flattened grid [0, H*W-1]
        # h = pos_ids // W_grid
        # w = pos_ids % W_grid

        h_idx = pos_ids.div(W_grid, rounding_mode="floor")  # [B, N]
        w_idx = pos_ids % W_grid  # [B, N]

        if torch.compiler.is_compiling():
            # Same values as the cache, built in-graph: compiled calls must not
            # mutate module state (CUDA graphs, per-block compilation).
            cos_sin_h = _cos_sin_table(H_grid, self.inv_freq_h, q.device, q.dtype)
            cos_sin_w = _cos_sin_table(W_grid, self.inv_freq_w, q.device, q.dtype)
        else:
            self._update_cache(H_grid, W_grid, q.device, q.dtype)
            cos_sin_h, cos_sin_w = self.cached_cos_sin_h, self.cached_cos_sin_w

        # Fetch cos/sin for H and W
        # cos_h: [B, N, dim_h]
        # We need to gather from cached [max_h, dim_h] using h_idx

        # Handle shared pos_ids (if [N])
        if h_idx.ndim == 1:
            h_idx = h_idx.unsqueeze(0).expand(B, -1)
            w_idx = w_idx.unsqueeze(0).expand(B, -1)

        cos_h = F.embedding(h_idx, cos_sin_h[0])  # [B, N, dim_h]
        sin_h = F.embedding(h_idx, cos_sin_h[1])
        cos_w = F.embedding(w_idx, cos_sin_w[0])  # [B, N, dim_w]
        sin_w = F.embedding(w_idx, cos_sin_w[1])

        # Split q, k into halves
        # q: [B, num_heads, N, D] -> [B, N, num_heads, D] for easier manipulation?
        # Usually RoPE is applied on [B, num_heads, N, D] or [N, B, num_heads, D]
        # Let's keep [B, num_heads, N, D]

        dim_half = D // 2
        q_h, q_w = q.split(dim_half, dim=-1)
        k_h, k_w = k.split(dim_half, dim=-1)

        # Apply RoPE
        # We need to reshape cos/sin to broadcast over num_heads
        # cos_h: [B, N, dim_h] -> [B, 1, N, dim_h]
        cos_h = cos_h.unsqueeze(1)
        sin_h = sin_h.unsqueeze(1)
        cos_w = cos_w.unsqueeze(1)
        sin_w = sin_w.unsqueeze(1)

        q_h_rot = self._apply_rotary(q_h, cos_h, sin_h)
        k_h_rot = self._apply_rotary(k_h, cos_h, sin_h)

        q_w_rot = self._apply_rotary(q_w, cos_w, sin_w)
        k_w_rot = self._apply_rotary(k_w, cos_w, sin_w)

        q_rot = torch.cat((q_h_rot, q_w_rot), dim=-1)
        k_rot = torch.cat((k_h_rot, k_w_rot), dim=-1)

        return q_rot, k_rot

    def _apply_rotary(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, num_heads, N, dim_half]
        # cos, sin: [B, 1, N, dim_half]
        # Standard RoPE rotation:
        # x = [x1, x2]
        # out = [x1*cos - x2*sin, x1*sin + x2*cos]
        # This assumes pairs are adjacent.
        # My inv_freq generation: cat(freqs, freqs).
        # This corresponds to x = [x_first_half, x_second_half] pairing?
        # Usually RoPE pairs even/odd or first/second half.
        # "The standard implementation ... pairs feature i with i + d/2"
        # My emb generation: cat(freqs, freqs) -> [f0, f1, ..., f0, f1, ...] ? No.
        # freqs is [0, 2, ...]
        # cat(freqs, freqs) -> [f0, f2, ..., f0, f2, ...]
        # So it expects x to be split into two halves and rotated.
        # rotate_half(x) = [-x2, x1]

        return (x * cos) + (self._rotate_half(x) * sin)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding1D(nn.Module):
    """Apply RoPE over the temporal axis using the full attention head."""

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 256,
        temperature: float = 10000.0,
    ) -> None:
        super().__init__()
        assert dim % 2 == 0, "Embedding dimension must be divisible by 2 for 1D RoPE"

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.temperature = temperature
        inv_freq = 1.0 / (temperature ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.cached_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None

    def _update_cache(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if self.cached_cos_sin is None or self.cached_cos_sin[0].shape[0] < seq_len:
            self.cached_cos_sin = _cos_sin_table(seq_len, self.inv_freq, device, dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_ids: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate using each patch's time coordinate from the flattened grid."""
        batch_size = q.shape[0]
        _, width = grid_size
        time_indices = pos_ids % width

        if time_indices.ndim == 1:
            time_indices = time_indices.unsqueeze(0).expand(batch_size, -1)

        if torch.compiler.is_compiling():
            # Same values as the cache, built in-graph: compiled calls must not
            # mutate module state (CUDA graphs, per-block compilation).
            cos_sin = _cos_sin_table(width, self.inv_freq, q.device, q.dtype)
        else:
            self._update_cache(width, q.device, q.dtype)
            cos_sin = self.cached_cos_sin
        cos = F.embedding(time_indices, cos_sin[0]).unsqueeze(1)
        sin = F.embedding(time_indices, cos_sin[1]).unsqueeze(1)

        return self._apply_rotary(q, cos, sin), self._apply_rotary(k, cos, sin)

    def _apply_rotary(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        return (x * cos) + (self._rotate_half(x) * sin)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rope: Optional[RotaryEmbedding1D | RotaryEmbedding2D] = None,
        qk_norm: bool = False,
        qk_norm_type: str = "layernorm",
        sdpa_backend: str | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.rope = rope
        self.qk_norm = qk_norm

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # Q, K and V are stacked row blocks of one weight; Muon orthogonalizes
        # each block on its own (src/utils/optimizers.py). A plain attribute: it
        # is not part of the state dict and does not affect the forward pass.
        self.qkv.muon_row_splits = 3
        self.q_norm = _build_qk_norm(qk_norm_type, head_dim) if qk_norm else None
        self.k_norm = _build_qk_norm(qk_norm_type, head_dim) if qk_norm else None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        # Short token sequences can favor a non-default fused kernel; the choice
        # changes kernels only, not the attention computed.
        self.sdpa_backends = _sdpa_backend_priority(sdpa_backend)

    def _attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
            scale=self.scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor = None,
        grid_size: Tuple[int, int] = None,
        kv_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        if kv_inputs is None:
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        else:
            weights = self.qkv.weight.chunk(3)
            biases = (
                self.qkv.bias.chunk(3) if self.qkv.bias is not None else (None,) * 3
            )
            q, k, v = (
                F.linear(source, weight, bias)
                .reshape(B, N, self.num_heads, -1)
                .transpose(1, 2)
                for source, weight, bias in zip(
                    (x, *kv_inputs), weights, biases, strict=True
                )
            )

        if self.rope is not None and pos_ids is not None and grid_size is not None:
            # Tokens without a position (leading register tokens) are not rotated.
            prefix = N - pos_ids.shape[-1]
            if prefix:
                q_rot, k_rot = self.rope(
                    q[:, :, prefix:], k[:, :, prefix:], pos_ids, grid_size
                )
                q = torch.cat([q[:, :, :prefix], q_rot], dim=2)
                k = torch.cat([k[:, :, :prefix], k_rot], dim=2)
            else:
                q, k = self.rope(q, k, pos_ids, grid_size)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.sdpa_backends is None:
            x = self._attention(q, k, v)
        else:
            with sdpa_kernel(self.sdpa_backends, set_priority=True):
                x = self._attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
