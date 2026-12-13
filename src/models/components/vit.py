from collections.abc import Mapping
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from timm.layers import build_sincos2d_pos_embed

from src.models.components.rope import RotaryEmbedding1D
from src.models.components.rope import RotaryEmbedding2D
from src.models.components.transformer import build_norm_layer
from src.models.components.transformer import DepthRouter
from src.models.components.transformer import FullAttentionResidual
from src.models.components.transformer import RoPEBlock


def vit_config_with_patch_geometry(
    config: Mapping[str, Any],
    *,
    img_size: tuple[int, int],
    patch_size: tuple[int, int],
) -> dict[str, Any]:
    """Return a ViT config aligned with the patch embedding's actual geometry."""
    resolved = dict(config)
    resolved["img_size"] = tuple(img_size)
    resolved["patch_size"] = tuple(patch_size)
    resolved.setdefault("rope_mode", "auto")
    return resolved


class ViT(nn.Module):
    """
    Vision Transformer with support for RoPE and 2D positional embeddings.

    Args:
        embed_dim (int): Embedding dimension.
        depth (int): Number of transformer blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
        qkv_bias (bool): Enable bias for QKV projections.
        drop_rate (float): Dropout rate.
        attn_drop_rate (float): Attention dropout rate.
        drop_path_rate (float): Stochastic depth rate.
        norm_layer (nn.Module): Normalization layer.
        norm_eps (float | None): Explicit normalization epsilon; None preserves
            the normalization implementation's default.
        act_layer (nn.Module): Activation layer.
        num_patches (int): Total number of patches (used for learnable/sincos pos embed).
        img_size (tuple[int, int]): Input image size (H, W).
        patch_size (tuple[int, int]): Patch size (H, W).
        pos_embed_type (str): Type of positional embedding ("rope", "sincos", "learnable").
        rope_mode (str | None): RoPE axes ("2d" or temporal "1d"). ``None``
            or ``"auto"`` selects 1D when the patch height equals the image height,
            otherwise 2D.
        sdpa_backend (str | None): Preferred fused attention kernel ("flash",
            "efficient", "cudnn" or "math"); None keeps PyTorch's selection.
        num_registers (int): Learnable register tokens (Darcet et al., 2023) prepended
            to the sequence; they take part in attention without a position and are
            removed from the output, so the output keeps one token per input patch.
        num_passes (int): Number of weight-shared passes, including the first.
        feedback (str): Inter-pass fusion: "plain", "additive", or "gated".
            Recurrent passes require RoPE and retain the original position IDs.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        mlp_type: str = "gelu_mlp",
        qkv_bias: bool = True,
        proj_bias: bool = True,
        mlp_bias: bool = True,
        qk_norm: bool = False,
        qk_norm_type: str = "layernorm",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: nn.Module | None = None,
        norm_type: str = "layernorm",
        act_layer: nn.Module = nn.GELU,
        num_patches: int = 128,
        img_size: tuple[int, int] = (128, 256),
        patch_size: tuple[int, int] = (16, 16),
        pos_embed_type: str = "rope",
        rope_mode: str | None = "2d",
        residual_type: str = "standard",
        norm_eps: float | None = None,
        sdpa_backend: str | None = None,
        num_registers: int = 0,
        num_passes: int = 1,
        feedback: str = "plain",
        dca_history: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        if (
            isinstance(num_passes, bool)
            or not isinstance(num_passes, int)
            or num_passes < 1
        ):
            raise ValueError("num_passes must be a positive integer")
        if feedback not in {"plain", "additive", "gated"}:
            raise ValueError("feedback must be 'plain', 'additive', or 'gated'")
        if num_passes == 1 and feedback != "plain":
            raise ValueError("Feedback projections require num_passes > 1")
        if num_passes > 1 and pos_embed_type != "rope":
            raise ValueError("Recurrent ViT currently requires pos_embed_type='rope'")
        self.num_passes = num_passes
        self.feedback = feedback
        if num_registers < 0:
            raise ValueError(f"num_registers must be >= 0, got {num_registers}")
        self.num_registers = int(num_registers)
        self.num_patches = num_patches
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.pos_embed_type = pos_embed_type
        requested_rope_mode = (
            "auto" if rope_mode is None else rope_mode.strip().lower().replace("-", "_")
        )
        if requested_rope_mode == "auto":
            self.rope_mode = "1d" if patch_size[0] == img_size[0] else "2d"
        else:
            self.rope_mode = requested_rope_mode
        self.norm_type = norm_type
        self.mlp_type = mlp_type
        self.residual_type = residual_type.strip().lower().replace("-", "_")
        if self.residual_type not in {"standard", "full_attnres", "dca"}:
            raise ValueError(
                f"Unknown residual_type={residual_type!r}; expected 'standard' "
                "or 'full_attnres' or 'dca'"
            )

        if (
            not isinstance(dca_history, int)
            or isinstance(dca_history, bool)
            or dca_history < 1
        ):
            raise ValueError("dca_history must be a positive integer")
        self.dca_history = dca_history

        # Positional Embeddings
        if pos_embed_type == "rope":
            head_dim = embed_dim // num_heads
            if self.rope_mode == "2d":
                self.rope = RotaryEmbedding2D(dim=head_dim, max_res=self.grid_size)
            elif self.rope_mode == "1d":
                self.rope = RotaryEmbedding1D(
                    dim=head_dim,
                    max_seq_len=self.grid_size[1],
                )
            else:
                raise ValueError(
                    f"Unknown rope_mode: {rope_mode!r}; expected 'auto', '1d', or '2d'"
                )
            self.pos_embed = None
        elif pos_embed_type == "sincos":
            self.rope = None
            # build_sincos2d_pos_embed(feat_shape, dim, ...)
            # We assume grid_size matches num_patches
            pos_embed = build_sincos2d_pos_embed(self.grid_size, embed_dim)
            self.register_buffer("pos_embed", pos_embed.unsqueeze(0))  # [1, N, D]
        elif pos_embed_type == "learnable":
            self.rope = None
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            raise ValueError(f"Unknown pos_embed_type: {pos_embed_type}")

        # Stochastic Depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList(
            [
                RoPEBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    mlp_type=mlp_type,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    mlp_bias=mlp_bias,
                    qk_norm=qk_norm,
                    qk_norm_type=qk_norm_type,
                    proj_drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_type=norm_type,
                    norm_layer=norm_layer,
                    norm_eps=norm_eps,
                    act_layer=act_layer,
                    rope=self.rope,
                    residual_type=self.residual_type,
                    dca_sources=min(i + 1, dca_history + 2),
                    sdpa_backend=sdpa_backend,
                )
                for i in range(depth)
            ]
        )

        self.norm = build_norm_layer(
            dim=embed_dim,
            norm_type=norm_type,
            norm_layer=norm_layer,
            norm_eps=norm_eps,
        )
        self.output_residual = (
            FullAttentionResidual(embed_dim)
            if self.residual_type == "full_attnres"
            else None
        )

        self.dca_readout = (
            DepthRouter(min(depth + 1, dca_history + 2), embed_dim)
            if self.residual_type == "dca"
            else None
        )
        self.registers = (
            nn.Parameter(torch.zeros(1, self.num_registers, embed_dim))
            if self.num_registers
            else None
        )

        self.apply(self._init_weights)
        if self.registers is not None:
            nn.init.trunc_normal_(self.registers, std=0.02)

        # Preserve the initialization stream for the predictor and other shared
        # components across ablations with the same seed. One set of projections
        # is reused for every feedback pass; the encoder blocks are never copied.
        self.feedback_state: nn.Linear | None = None
        self.feedback_gate: nn.Linear | None = None
        if num_passes > 1 and feedback != "plain":
            with torch.random.fork_rng(devices=[]):
                self.feedback_state = nn.Linear(embed_dim, embed_dim, bias=False)
                self._init_weights(self.feedback_state)
                if feedback == "gated":
                    self.feedback_gate = nn.Linear(embed_dim, embed_dim, bias=False)
                    self._init_weights(self.feedback_gate)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.RMSNorm):
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
        add_pos_embed: bool = True,
        grid_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Refine the same tokens without detaching states or shifting positions."""
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError(
                f"ViT expects [B, N, {self.embed_dim}], got {tuple(x.shape)}"
            )
        original = x
        # The gate is anchored to the original patch embeddings on every pass.
        gate = (
            self.feedback_gate(original).sigmoid()
            if self.feedback_gate is not None
            else None
        )
        for pass_index in range(self.num_passes):
            if pass_index and self.feedback_state is not None:
                state = self.feedback_state(x)
                fused = state * gate if gate is not None else original + state
                # Affine-free normalization adds no trainable parameters. The
                # plain loop feeds back the already-normalized ViT output directly.
                x = torch.nn.functional.rms_norm(fused, (self.embed_dim,), eps=1e-6)
            x = self._forward_once(x, pos_ids, add_pos_embed, grid_size)
        return x

    def _forward_once(
        self,
        x: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
        add_pos_embed: bool = True,
        grid_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor [B, N, D].
            pos_ids (Optional[torch.Tensor]): Positional indices [B, N] or [N].
            add_pos_embed (bool): Whether to add positional embeddings (for non-RoPE).
            grid_size (Optional[Tuple[int, int]]): Grid size for RoPE/PosEmbed.

        Returns:
            torch.Tensor: Output tensor [B, N, D].
        """
        # Determine grid size
        if grid_size is None:
            if pos_ids is None:
                # Infer from x assuming full sequence
                B, N, D = x.shape
                H_grid = self.grid_size[0]
                W_grid = N // H_grid
                current_grid_size = (H_grid, W_grid)
            else:
                # Cannot infer, use default (might be wrong if variable length)
                current_grid_size = self.grid_size
        else:
            current_grid_size = grid_size

        if self.pos_embed_type != "rope" and add_pos_embed:
            if pos_ids is not None:
                # Select positional embeddings
                if pos_ids.ndim == 1:
                    # Shared pos_ids across batch
                    pos_embed = self.pos_embed[:, pos_ids, :]  # [1, N_subset, D]
                else:
                    # Different pos_ids per sample
                    pos_embed = self.pos_embed.expand(x.shape[0], -1, -1)
                    pos_embed = torch.gather(
                        pos_embed,
                        1,
                        pos_ids.unsqueeze(-1).expand(-1, -1, self.embed_dim),
                    )
                x = x + pos_embed
            else:
                # Assume full sequence
                if x.shape[1] == self.num_patches:
                    x = x + self.pos_embed
                elif (
                    self.pos_embed is not None and x.shape[1] <= self.pos_embed.shape[1]
                ):
                    x = x + self.pos_embed[:, : x.shape[1], :]

        # For RoPE, we need pos_ids. If not provided, generate them.
        if self.pos_embed_type == "rope" and pos_ids is None:
            device = x.device
            # We need to generate pos_ids for the current grid
            # If we inferred current_grid_size, we should use it.
            # pos_ids should be 0..N-1
            B, N, D = x.shape
            pos_ids = torch.arange(N, device=device)

        if self.registers is not None:
            x = torch.cat([self.registers.expand(x.shape[0], -1, -1), x], dim=1)

        if self.dca_readout is not None:
            # Keep the original patch embedding, sum older block updates, and
            # expose the most recent k updates individually (paper section 3.1).
            history = [x]
            for block in self.blocks:
                update = block.dca_update(
                    torch.stack(history), pos_ids, current_grid_size
                )
                history.append(update)
                if len(history) > self.dca_history + 2:
                    history[1:3] = [history[1] + history[2]]
            x = self.dca_readout(torch.stack(history))
        elif self.residual_type == "full_attnres":
            values = [x]
            for block in self.blocks:
                if block.attention_residual is None or block.mlp_residual is None:
                    raise RuntimeError(
                        "Full AttnRes block is missing depth aggregators"
                    )
                attention_input = block.attention_residual(values)
                values.append(
                    block.attention_output(
                        attention_input,
                        pos_ids=pos_ids,
                        grid_size=current_grid_size,
                    )
                )
                mlp_input = block.mlp_residual(values)
                values.append(block.mlp_output(mlp_input))

            if self.output_residual is None:
                raise RuntimeError("Full AttnRes ViT is missing its output aggregator")
            x = self.output_residual(values)
        else:
            for block in self.blocks:
                x = block(x, pos_ids=pos_ids, grid_size=current_grid_size)

        x = self.norm(x)
        if self.registers is not None:
            x = x[:, self.num_registers :]
        return x
