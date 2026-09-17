from typing import Any, Dict, Optional, Tuple

import torch

from src.models.best_rq22_module import BestRQ22Module
from src.models.components.quantizer_targets import QuantizerTargets
from src.models.components.quantizer_targets import hard_target_indices
from src.models.components.quantizer_targets import stage_targets


class BestRQ23Module(BestRQ22Module):
    """BEST-RQ-2.3 objective and input-representation experiments."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        net: Dict[str, Any],
        warmup_pct: float = 0.1,
        final_lr_ratio: float = 0.001,
        spectrogram_adjustment_mode: str = "pad",
        codebook_dim: int = 16,
        vocab_size: int = 8192,
        z_loss_weight: float = 0.0,
        predict_all_tokens: bool = False,
        context_loss: Optional[Dict[str, Any]] = None,
        criterion: Optional[torch.nn.Module] = None,
        ema: Optional[Dict[str, Any]] = None,
        compile: bool = False,
        quantizer: Optional[Dict[str, Any]] = None,
        rvq: Optional[Dict[str, Any]] = None,
        compile_modules: Optional[list[str]] = None,
        target_loss: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            optimizer=optimizer,
            net=net,
            warmup_pct=warmup_pct,
            final_lr_ratio=final_lr_ratio,
            spectrogram_adjustment_mode=spectrogram_adjustment_mode,
            codebook_dim=codebook_dim,
            vocab_size=vocab_size,
            z_loss_weight=z_loss_weight,
            criterion=criterion,
            ema=ema,
            compile=compile,
            quantizer=quantizer,
            rvq=rvq,
            compile_modules=compile_modules,
            target_loss=target_loss,
        )

        self.predict_all_tokens = bool(predict_all_tokens)
        self.context_loss_config = dict(context_loss or {})
        self.context_loss_enabled = bool(self.context_loss_config.get("enabled", False))
        self.context_loss_weight = float(self.context_loss_config.get("weight", 0.5))
        self.context_loss_distance_weighted = bool(
            self.context_loss_config.get("distance_weighted", True)
        )
        self.context_loss_warmup_start_pct = float(
            self.context_loss_config.get("warmup_start_pct", 0.1)
        )
        self.context_loss_warmup_end_pct = float(
            self.context_loss_config.get("warmup_end_pct", 0.2)
        )
        self._validate_best_rq23_config()
        self.hparams["predict_all_tokens"] = self.predict_all_tokens
        self.hparams["context_loss"] = self.context_loss_config

    def _validate_best_rq23_config(self) -> None:
        if self.spectrogram.output_channels != self.patch_embed.in_chans:
            raise ValueError(
                "Spectrogram output channels must match patch_embed.in_chans: "
                f"{self.spectrogram.output_channels} vs {self.patch_embed.in_chans}"
            )
        if self.context_loss_enabled and not self.predict_all_tokens:
            raise ValueError("context_loss.enabled requires predict_all_tokens=true")
        if self.context_loss_weight < 0.0:
            raise ValueError(
                f"context_loss.weight must be non-negative, got {self.context_loss_weight}"
            )
        if not 0.0 <= self.context_loss_warmup_start_pct <= 1.0:
            raise ValueError("context_loss.warmup_start_pct must be in [0, 1]")
        if not 0.0 <= self.context_loss_warmup_end_pct <= 1.0:
            raise ValueError("context_loss.warmup_end_pct must be in [0, 1]")
        if self.context_loss_warmup_end_pct < self.context_loss_warmup_start_pct:
            raise ValueError(
                "context_loss.warmup_end_pct must be greater than or equal to "
                "context_loss.warmup_start_pct"
            )

    def _prediction_target_indices(
        self,
        mask_indices: torch.Tensor,
        num_patches: int,
    ) -> torch.Tensor:
        if self.predict_all_tokens:
            return torch.arange(num_patches, device=mask_indices.device)
        return super()._prediction_target_indices(mask_indices, num_patches)

    def _select_prediction_tokens(
        self,
        pred_out: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.predict_all_tokens:
            return pred_out
        return super()._select_prediction_tokens(pred_out, mask_indices)

    def _cross_entropy_per_token(
        self,
        logits: torch.Tensor,
        targets: QuantizerTargets,
        *,
        vocab_size: int,
    ) -> torch.Tensor:
        losses = self._cross_entropy_for_targets(
            logits,
            targets,
            vocab_size=vocab_size,
            reduction="none",
        )
        return losses.reshape(hard_target_indices(targets).shape)

    @staticmethod
    def _context_distance_weights(
        *,
        keep_indices: torch.Tensor,
        mask_indices: torch.Tensor,
        grid_size: Tuple[int, int],
        distance_weighted: bool,
    ) -> torch.Tensor:
        if keep_indices.numel() == 0 or mask_indices.numel() == 0:
            raise ValueError("Context loss requires both context and masked tokens")
        if not distance_weighted:
            return torch.ones(
                keep_indices.numel(),
                device=keep_indices.device,
                dtype=torch.float32,
            )

        grid_width = int(grid_size[1])
        context_positions = torch.stack(
            [
                torch.div(keep_indices, grid_width, rounding_mode="floor"),
                keep_indices.remainder(grid_width),
            ],
            dim=-1,
        ).float()
        mask_positions = torch.stack(
            [
                torch.div(mask_indices, grid_width, rounding_mode="floor"),
                mask_indices.remainder(grid_width),
            ],
            dim=-1,
        ).float()
        min_distances = (
            torch.cdist(
                context_positions.unsqueeze(0),
                mask_positions.unsqueeze(0),
                p=2,
            )
            .amin(dim=-1)
            .squeeze(0)
        )
        return min_distances.sqrt().reciprocal()

    def _total_training_steps(self, total_steps: int | None = None) -> int:
        if total_steps is not None:
            if total_steps <= 0:
                raise ValueError("total_steps must be positive")
            return int(total_steps)

        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            max_steps = int(getattr(trainer, "max_steps", -1))
            if max_steps > 0:
                return max_steps
            estimated_steps = int(getattr(trainer, "estimated_stepping_batches", 0))
            if estimated_steps > 0:
                return estimated_steps

        if (
            self.context_loss_warmup_start_pct == 0.0
            and self.context_loss_warmup_end_pct == 0.0
        ):
            return 1
        raise RuntimeError(
            "The percentage-based context-loss warmup requires total training steps"
        )

    def _context_warmup_bounds(
        self,
        total_steps: int | None = None,
    ) -> tuple[int, int]:
        resolved_total = self._total_training_steps(total_steps)
        return (
            int(resolved_total * self.context_loss_warmup_start_pct),
            int(resolved_total * self.context_loss_warmup_end_pct),
        )

    def _current_context_loss_weight(
        self,
        global_step: int | None = None,
        *,
        total_steps: int | None = None,
    ) -> float:
        if not self.context_loss_enabled:
            return 0.0
        if global_step is None:
            trainer = getattr(self, "_trainer", None)
            global_step = 0 if trainer is None else int(trainer.global_step)

        start, end = self._context_warmup_bounds(total_steps)
        if global_step < start:
            return 0.0
        if global_step >= end:
            return self.context_loss_weight
        if end == start:
            return self.context_loss_weight
        progress = (global_step - start) / (end - start)
        return self.context_loss_weight * progress

    def _split_context_loss(
        self,
        per_token_loss: torch.Tensor,
        *,
        mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        token_mask = mask[0]
        if per_token_loss.shape[:2] != mask.shape:
            raise ValueError(
                "Per-token loss and mask shapes must match: "
                f"{tuple(per_token_loss.shape)} vs {tuple(mask.shape)}"
            )
        if not torch.equal(mask, token_mask.unsqueeze(0).expand_as(mask)):
            raise ValueError(
                "Weighted context loss currently requires one shared mask per batch"
            )

        mask_indices = torch.nonzero(token_mask).flatten()
        keep_indices = torch.nonzero(~token_mask).flatten()
        distance_weights = self._context_distance_weights(
            keep_indices=keep_indices,
            mask_indices=mask_indices,
            grid_size=grid_size,
            distance_weighted=self.context_loss_distance_weighted,
        ).to(dtype=per_token_loss.dtype)

        masked_loss = per_token_loss[:, mask_indices].mean()
        context_loss = (
            per_token_loss[:, keep_indices] * distance_weights.unsqueeze(0)
        ).mean()
        context_weight = self._current_context_loss_weight()
        combined = masked_loss + context_weight * context_loss
        return combined, masked_loss, context_loss, context_weight

    def _classification_loss_for_tokens(
        self,
        logits: torch.Tensor,
        targets: QuantizerTargets,
        *,
        mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> torch.Tensor:
        if not self.context_loss_enabled:
            return super()._classification_loss_for_tokens(
                logits,
                targets,
                mask=mask,
                grid_size=grid_size,
            )

        per_token_loss = self._cross_entropy_per_token(
            logits,
            targets,
            vocab_size=self.vocab_size,
        )
        ce_loss, masked_loss, context_loss, context_weight = self._split_context_loss(
            per_token_loss,
            mask=mask,
            grid_size=grid_size,
        )
        z_loss = logits.logsumexp(dim=-1).square().mean()
        loss = ce_loss + self.z_loss_weight * z_loss
        self._last_loss_terms = {
            "ce_loss": ce_loss.detach(),
            "masked_ce_loss": masked_loss.detach(),
            "weighted_context_ce_loss": context_loss.detach(),
            "context_loss_weight": logits.new_tensor(context_weight),
            "z_loss": z_loss.detach(),
        }
        return loss

    def _rvq_classification_loss_for_tokens(
        self,
        logits_per_stage: list[torch.Tensor],
        targets: QuantizerTargets,
        *,
        mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if not self.context_loss_enabled:
            return super()._rvq_classification_loss_for_tokens(
                logits_per_stage,
                targets,
                mask=mask,
                grid_size=grid_size,
            )

        indices = hard_target_indices(targets)
        if indices.shape[-1] != len(logits_per_stage):
            raise ValueError(
                "RVQ target stage count does not match logits: "
                f"{indices.shape[-1]} vs {len(logits_per_stage)}"
            )

        stage_losses: list[torch.Tensor] = []
        loss_terms: dict[str, torch.Tensor] = {}
        for stage_idx, logits in enumerate(logits_per_stage):
            stage_vocab_size = self.rvq_stage_vocab_sizes[stage_idx]
            per_token_loss = self._cross_entropy_per_token(
                logits,
                stage_targets(targets, stage_idx),
                vocab_size=stage_vocab_size,
            )
            ce_loss, masked_loss, context_loss, context_weight = (
                self._split_context_loss(
                    per_token_loss,
                    mask=mask,
                    grid_size=grid_size,
                )
            )
            z_loss = logits.logsumexp(dim=-1).square().mean()
            stage_losses.append(ce_loss + self.z_loss_weight * z_loss)
            loss_terms[f"rvq_loss_stage_{stage_idx}"] = ce_loss.detach()
            loss_terms[f"rvq_masked_loss_stage_{stage_idx}"] = masked_loss.detach()
            loss_terms[f"rvq_context_loss_stage_{stage_idx}"] = context_loss.detach()
            loss_terms["context_loss_weight"] = logits.new_tensor(context_weight)
            if self.z_loss_weight > 0.0:
                loss_terms[f"rvq_z_loss_stage_{stage_idx}"] = z_loss.detach()

        stacked = torch.stack(stage_losses)
        loss = stacked.mean() if self.rvq_loss_reduction == "mean" else stacked.sum()
        self._last_loss_terms = loss_terms
        return loss, stage_losses

    def _log_optional_loss_terms(
        self,
        *,
        stage: str,
        batch_size: int,
    ) -> None:
        if self.z_loss_weight > 0.0 or not self.context_loss_enabled:
            super()._log_optional_loss_terms(stage=stage, batch_size=batch_size)
            return

        for name, value in self._last_loss_terms.items():
            if not (
                name.startswith("rvq_loss_stage_")
                or "masked_" in name
                or "context_" in name
            ):
                continue
            self.log(
                f"{stage}/{name}",
                value,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=False,
                batch_size=batch_size,
                sync_dist=True,
            )
