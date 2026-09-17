from pathlib import Path

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from safetensors.torch import load_file

from src.models.components.vit import ViT
from src.utils.pylogger import RankedLogger


log = RankedLogger(__name__, rank_zero_only=True)


class DeiTEncoderInitialization(Callback):
    """Initialize only the encoder from local distilled DeiT weights on fresh fit.

    The audio stem, predictor and prediction head are not loaded. The image
    checkpoint is never needed for validation, inference, or resumed training.
    Each DDP rank loads the same local file; this hook must not be rank-zero-only.
    """

    def __init__(
        self,
        checkpoint_path: str,
        source_grid_size: tuple[int, int] = (24, 24),
        source_num_heads: int = 12,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        self.source_grid_size = tuple(source_grid_size)
        if len(self.source_grid_size) != 2 or min(self.source_grid_size) <= 0:
            raise ValueError("source_grid_size must contain two positive dimensions")
        if source_num_heads <= 0:
            raise ValueError("source_num_heads must be positive")
        self.source_num_heads = source_num_heads
        self._initialized = False

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._initialized:
            return
        if trainer.ckpt_path is not None:
            self._initialized = True
            return
        # Single-GPU/DDP strategies have resolved and restored resume checkpoints
        # by this point. Do not guess whether a deferred-restore fit is fresh.
        if trainer.strategy.restore_checkpoint_after_setup:
            raise ValueError(
                "DeiT initialization supports single-GPU and DDP strategies"
            )
        encoder = getattr(pl_module, "encoder", None)
        if not isinstance(encoder, ViT):
            raise TypeError(
                "DeiT initialization requires a src.models.components.vit.ViT encoder"
            )
        self._validate_encoder(encoder)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Local DeiT checkpoint not found: {self.checkpoint_path}. "
                "Download model.safetensors on the front-end node first, or set "
                "DEIT_CHECKPOINT to its location. No download is attempted during fit."
            )

        state = load_file(str(self.checkpoint_path), device="cpu")
        adapted = self._adapt_state(encoder, state)
        # All names and shapes are checked before mutating the encoder.
        encoder.load_state_dict(adapted, strict=True)
        self._initialized = True
        log.info(
            f"Initialized {len(encoder.blocks)} encoder blocks from {self.checkpoint_path}; "
            f"adapted DeiT positions {self.source_grid_size} -> {encoder.grid_size}. "
            "Audio stem, predictor and prediction head retain their initialization."
        )

    def _validate_encoder(self, encoder: ViT) -> None:
        if encoder.pos_embed_type != "learnable" or encoder.residual_type != "standard":
            raise ValueError(
                "DeiT initialization requires learnable positions and standard residuals"
            )
        if encoder.mlp_type != "gelu_mlp":
            raise ValueError("DeiT initialization requires gelu_mlp, not SwiGLU")
        if encoder.num_patches != encoder.grid_size[0] * encoder.grid_size[1]:
            raise ValueError("Encoder num_patches must match its audio patch grid")
        norms = [encoder.norm]
        for block in encoder.blocks:
            if block.attn.num_heads != self.source_num_heads:
                raise ValueError(
                    "Encoder attention head count does not match the DeiT source"
                )
            if block.attn.q_norm is not None or block.attn.k_norm is not None:
                raise ValueError("DeiT initialization requires qk_norm=false")
            if not isinstance(block.mlp.act, nn.GELU):
                raise ValueError("DeiT initialization requires a GELU activation")
            norms.extend([block.norm1, block.norm2])
        if any(
            not isinstance(norm, nn.LayerNorm) or norm.eps != 1e-6 for norm in norms
        ):
            raise ValueError(
                "DeiT initialization requires LayerNorm with norm_eps=1e-6"
            )

    def _adapt_state(
        self, encoder: ViT, state: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        expected = encoder.state_dict()
        # Exactly these source tensors belong to the discarded image interface.
        ignored = {
            "cls_token",
            "dist_token",
            "patch_embed.proj.weight",
            "patch_embed.proj.bias",
            "head.weight",
            "head.bias",
            "head_dist.weight",
            "head_dist.bias",
        }
        missing = set(expected) - state.keys()
        unexpected = state.keys() - set(expected) - ignored
        if missing or unexpected:
            raise ValueError(
                f"Incompatible DeiT encoder keys: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        height, width = self.source_grid_size
        positions = state["pos_embed"]
        expected_shape = (1, height * width + 2, encoder.embed_dim)
        if tuple(positions.shape) != expected_shape:
            raise ValueError(
                f"Expected distilled DeiT pos_embed {expected_shape} including two "
                f"prefix tokens, got {tuple(positions.shape)}"
            )
        # Drop CLS/distillation positions; resize the image patch grid to audio.
        grid = positions[:, 2:].float().reshape(1, height, width, encoder.embed_dim)
        grid = F.interpolate(
            grid.permute(0, 3, 1, 2),
            size=encoder.grid_size,
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        adapted = {name: state[name] for name in expected}
        adapted["pos_embed"] = grid.flatten(2).transpose(1, 2).contiguous()
        for name, target in expected.items():
            if adapted[name].shape != target.shape:
                raise ValueError(
                    f"Incompatible DeiT tensor {name}: checkpoint shape "
                    f"{tuple(adapted[name].shape)}, encoder shape {tuple(target.shape)}"
                )
        return adapted
