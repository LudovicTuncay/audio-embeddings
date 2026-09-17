import functools
import inspect
from typing import Any
from typing import Dict
from typing import Optional
from typing import Tuple

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.anisotropy import log_validation_sigreg
from src.models.components.codebook_usage import init_codebook_usage
from src.models.components.codebook_usage import log_validation_codebook_usage
from src.models.components.codebook_usage import reset_validation_codebook_usage
from src.models.components.codebook_usage import update_validation_codebook_usage
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.vit import ViT
from src.models.components.waveform_feature_encoder import WaveformFeatureEncoder
from src.models.components.waveform_sampling import WaveformSectionSampler
from src.models.compile_utils import compile_named_modules_for_fit
from src.utils.lr_schedulers import LinearWarmupCosineDecay


class BestRQ3Module(L.LightningModule):
    """
    BEST-RQ-3 Lightning Module.

    Waveform front-end + wavjepa-style masking + random projection quantization.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        net: Dict[str, Any],
        warmup_pct: float = 0.1,
        final_lr_ratio: float = 0.001,
        codebook_dim: int = 16,
        vocab_size: int = 8192,
        z_loss_weight: float = 0.0,
        criterion: Optional[torch.nn.Module] = None,
        ema: Optional[Dict[str, Any]] = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=["criterion", "net", "optimizer", "ema"]
        )

        self.warmup_pct = warmup_pct
        self.final_lr_ratio = final_lr_ratio
        self.vocab_size = vocab_size
        self.z_loss_weight = float(z_loss_weight)
        self.ema_config = ema or {}

        self.optimizer_config = optimizer
        if criterion is not None:
            self.criterion = (
                criterion()
                if isinstance(criterion, (type, functools.partial))
                or (callable(criterion) and not isinstance(criterion, nn.Module))
                else criterion
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        feature_encoder_cfg = dict(net.get("feature_encoder", {}))
        self.feature_encoder = WaveformFeatureEncoder(**feature_encoder_cfg)

        masking_cfg = dict(net.get("masking", {}))
        self.target_masks_per_context = int(
            masking_cfg.pop("target_masks_per_context", 4)
        )
        self.target_prob = float(masking_cfg.pop("target_prob", 0.25))
        self.target_length = max(1, int(masking_cfg.pop("target_length", 10)))
        self.target_context_distance = int(masking_cfg.pop("distance", 1))
        if masking_cfg:
            unknown = ", ".join(sorted(masking_cfg.keys()))
            raise ValueError(
                "Unsupported BEST-RQ-3 masking keys: "
                f"{unknown}. Supported keys are: target_masks_per_context, "
                "target_prob, target_length, distance"
            )

        if self.target_masks_per_context <= 0:
            raise ValueError(
                "target_masks_per_context must be > 0, got "
                f"{self.target_masks_per_context}"
            )
        if not (0.0 < self.target_prob <= 1.0):
            raise ValueError(f"target_prob must be in (0, 1], got {self.target_prob}")
        if self.target_context_distance not in {0, 1}:
            raise ValueError(
                f"distance must be 0 or 1, got {self.target_context_distance}"
            )

        self.context_receptive_radius_tokens = (
            self._compute_context_receptive_radius_tokens()
        )

        sampling_cfg = dict(net.get("sampling", {}))
        sample_rate = int(sampling_cfg.pop("sample_rate", 16000))
        self.section_sampler = WaveformSectionSampler(
            sample_rate=sample_rate,
            **sampling_cfg,
        )

        self.encoder = ViT(**net.get("encoder", {}))
        predictor_cfg = net.get("predictor", {})
        self.predictor = ViT(**predictor_cfg)

        feature_dim = self.feature_encoder.embedding_dim
        encoder_dim = net.get("encoder", {}).get("embed_dim", 768)
        predictor_dim = predictor_cfg.get("embed_dim", 768)
        self.predictor_dim = predictor_dim

        if feature_dim != encoder_dim:
            self.encoder_input_proj: nn.Module = nn.Linear(feature_dim, encoder_dim)
        else:
            self.encoder_input_proj = nn.Identity()

        self.predictor_input_proj = nn.Linear(encoder_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.quantizer = RandomProjectionQuantizer(
            input_dim=feature_dim,
            cb_dim=codebook_dim,
            cb_vocab=vocab_size,
        )
        for param in self.quantizer.parameters():
            param.requires_grad = False

        self.rq_proj = nn.Linear(predictor_dim, vocab_size)
        self.muon_excluded_module_names = frozenset({"rq_proj"})
        self._visualization_section_cache: dict[str, Any] | None = None
        init_codebook_usage(self, vocab_size=vocab_size)
        self._compiled_for_fit = False

    def setup(self, stage: str | None = None) -> None:
        compile_named_modules_for_fit(
            self,
            stage=stage,
            module_names=(
                "feature_encoder",
                "encoder",
                "predictor",
                "encoder_input_proj",
                "predictor_input_proj",
                "rq_proj",
            ),
        )

    def _classification_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ce_loss = self.criterion(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
        )
        z_loss = logits.logsumexp(dim=-1).square().mean()
        loss = ce_loss + self.z_loss_weight * z_loss
        return loss, ce_loss, z_loss

    def _log_optional_loss_terms(
        self,
        *,
        stage: str,
        ce_loss: torch.Tensor,
        z_loss: torch.Tensor,
        batch_size: int,
    ) -> None:
        if self.z_loss_weight <= 0.0 or stage not in {"train", "val"}:
            return

        self.log(
            f"{stage}/ce_loss",
            ce_loss.detach(),
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            f"{stage}/z_loss",
            z_loss.detach(),
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=False,
            batch_size=batch_size,
            sync_dist=True,
        )

    def _cache_visualization_sections(
        self,
        source_waveform: torch.Tensor,
        expanded_waveform: torch.Tensor,
    ) -> None:
        if source_waveform.ndim == 2:
            source_waveform = source_waveform.unsqueeze(1)
        if expanded_waveform.ndim == 2:
            expanded_waveform = expanded_waveform.unsqueeze(1)

        source_batch_size = int(source_waveform.shape[0])
        expanded_batch_size = int(expanded_waveform.shape[0])
        if (
            source_batch_size <= 0
            or expanded_batch_size <= 0
            or expanded_batch_size % source_batch_size != 0
        ):
            self._visualization_section_cache = None
            return

        section_factor = expanded_batch_size // source_batch_size
        if section_factor <= 1:
            self._visualization_section_cache = None
            return

        self._visualization_section_cache = {
            "waveform": expanded_waveform.detach().cpu(),
            "source_batch_size": source_batch_size,
            "section_factor": section_factor,
            "source_sample_indices": torch.arange(
                source_batch_size, dtype=torch.long
            ).repeat_interleave(section_factor),
            "section_indices": torch.arange(section_factor, dtype=torch.long).repeat(
                source_batch_size
            ),
        }

    def get_visualization_section_cache(self) -> dict[str, Any] | None:
        return self._visualization_section_cache

    @staticmethod
    def _gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return torch.gather(
            tokens,
            dim=1,
            index=indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]),
        )

    @staticmethod
    def _bool_mask_to_indices(mask: torch.Tensor) -> torch.Tensor:
        counts = mask.sum(dim=1)
        if counts.numel() == 0:
            raise ValueError("Cannot convert empty mask to indices")
        if not torch.all(counts == counts[0]):
            raise ValueError("Mask rows must contain equal number of True values")
        num_true = int(counts[0].item())
        if num_true <= 0:
            raise ValueError("Mask must contain at least one True value per row")
        idx = torch.nonzero(mask, as_tuple=False)[:, 1]
        return idx.view(mask.shape[0], num_true)

    @staticmethod
    def _target_indices_from_masks(target_masks: torch.Tensor) -> torch.Tensor:
        bsz, groups, _ = target_masks.shape
        out: list[torch.Tensor] = []
        for group_idx in range(groups):
            out.append(
                BestRQ3Module._bool_mask_to_indices(target_masks[:, group_idx, :])
            )
        return torch.stack(out, dim=1).view(bsz, groups, -1)

    def _process_waveform(
        self, waveform: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        local_features = self.feature_encoder(waveform)  # [B, N, F]
        encoder_tokens = self.encoder_input_proj(local_features)  # [B, N, D]
        grid_size = (1, local_features.shape[1])
        return local_features, encoder_tokens, grid_size

    def _compute_context_receptive_radius_tokens(self) -> int:
        receptive_field, stride = self._compute_frontend_receptive_params()
        if stride <= 0:
            return 0
        return max(0, (receptive_field - 1) // stride)

    def _compute_frontend_receptive_params(self) -> tuple[int, int]:
        stride_total = 1
        receptive_field = 1
        for _, kernel, stride in self.feature_encoder.conv_layers_spec:
            receptive_field += (kernel - 1) * stride_total
            stride_total *= stride
        return int(receptive_field), int(stride_total)

    def token_mask_to_sample_mask(
        self, token_mask: torch.Tensor, num_samples: int
    ) -> torch.Tensor:
        if token_mask.ndim != 1:
            raise ValueError(
                f"Expected 1D token mask, got shape {tuple(token_mask.shape)}"
            )

        num_samples = int(num_samples)
        if num_samples <= 0:
            raise ValueError(f"num_samples must be > 0, got {num_samples}")

        receptive_field, stride = self._compute_frontend_receptive_params()
        if stride <= 0 or receptive_field <= 0:
            raise ValueError(
                "Invalid frontend receptive parameters: "
                f"receptive_field={receptive_field}, stride={stride}"
            )

        token_mask = token_mask.to(dtype=torch.bool)
        if token_mask.numel() == 0 or not torch.any(token_mask):
            return torch.zeros(num_samples, dtype=torch.bool, device=token_mask.device)

        starts = torch.arange(token_mask.numel(), device=token_mask.device) * stride
        selected_starts = starts[token_mask]
        selected_ends = torch.clamp(selected_starts + receptive_field, max=num_samples)

        diff = torch.zeros(num_samples + 1, device=token_mask.device, dtype=torch.int32)
        one = torch.ones_like(selected_starts, dtype=torch.int32)
        diff.index_add_(0, selected_starts, one)
        diff.index_add_(0, selected_ends, -one)
        return torch.cumsum(diff[:-1], dim=0) > 0

    def _derive_context_mask_from_targets(
        self, target_masks: torch.Tensor
    ) -> torch.Tensor:
        target_union = torch.any(target_masks, dim=1)
        radius = self.context_receptive_radius_tokens * self.target_context_distance
        if radius <= 0:
            dilated_target = target_union
        else:
            dilated = F.max_pool1d(
                target_union.float().unsqueeze(1),
                kernel_size=(2 * radius) + 1,
                stride=1,
                padding=radius,
            ).squeeze(1)
            dilated_target = dilated > 0

        context_visible = ~dilated_target
        if not torch.all(context_visible.sum(dim=1) > 0):
            raise ValueError(
                "Context became empty after removing target receptive fields; "
                "reduce target masking density"
            )
        return ~context_visible

    def _sample_target_masks_template(self, n_tokens: int) -> torch.Tensor:
        chunk_size = self.target_length
        n_chunks = max(1, n_tokens // chunk_size)
        n_groups = self.target_masks_per_context

        raw_target_chunks = int(round(self.target_prob * n_chunks))
        min_chunks = n_groups
        max_chunks = (n_chunks // n_groups) * n_groups
        if max_chunks <= 0:
            raise ValueError(
                "Not enough token chunks to allocate at least one target chunk per group: "
                f"n_chunks={n_chunks}, target_masks_per_context={n_groups}"
            )

        candidate_chunks = list(range(min_chunks, max_chunks + 1, n_groups))
        n_chunks_to_mask = min(
            candidate_chunks,
            key=lambda c: (
                abs(c - raw_target_chunks),
                abs(c / n_chunks - self.target_prob),
            ),
        )

        target_template = torch.zeros(n_groups, n_tokens, dtype=torch.bool)

        selected_chunks = torch.randperm(n_chunks)[:n_chunks_to_mask]
        chunks_per_group = n_chunks_to_mask // n_groups
        selected_chunks = selected_chunks.view(n_groups, chunks_per_group)

        for group_idx in range(n_groups):
            for chunk_idx in selected_chunks[group_idx].tolist():
                start = chunk_idx * chunk_size
                end = min(start + chunk_size, n_tokens)
                target_template[group_idx, start:end] = True

        return target_template

    def _sample_masks(
        self,
        batch_size: int,
        n_tokens: int,
        in_channels: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del in_channels
        target_template = self._sample_target_masks_template(n_tokens=n_tokens)
        target_masks = target_template.unsqueeze(0).expand(batch_size, -1, -1).clone()
        context_mask = self._derive_context_mask_from_targets(target_masks)
        return context_mask, target_masks

    def _run_encoder(
        self,
        encoder_tokens: torch.Tensor,
        context_mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context_visible = ~context_mask
        context_indices = self._bool_mask_to_indices(context_visible)
        context_tokens = self._gather_tokens(encoder_tokens, context_indices)

        encoder_out = self.encoder(
            context_tokens,
            pos_ids=context_indices,
            grid_size=grid_size,
        )
        return encoder_out, context_indices

    def _run_predictor_group(
        self,
        encoder_out: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> torch.Tensor:
        bsz, num_context, _ = encoder_out.shape
        num_target = target_indices.shape[1]

        context_proj = self.predictor_input_proj(encoder_out)
        mask_tokens = self.mask_token.expand(bsz, num_target, -1)

        if self.predictor.pos_embed_type != "rope":
            if self.predictor.pos_embed is None:
                raise ValueError(
                    "Predictor positional embedding tensor is missing for non-RoPE mode"
                )
            pos_embed = self.predictor.pos_embed.expand(bsz, -1, -1)
            target_pos_embed = torch.gather(
                pos_embed,
                dim=1,
                index=target_indices.unsqueeze(-1).expand(-1, -1, self.predictor_dim),
            )
            mask_tokens = mask_tokens + target_pos_embed

        predictor_in = torch.cat([context_proj, mask_tokens], dim=1)
        all_indices = torch.cat([context_indices, target_indices], dim=1)
        sort_idx = torch.argsort(all_indices, dim=1)

        predictor_in = torch.gather(
            predictor_in,
            dim=1,
            index=sort_idx.unsqueeze(-1).expand(-1, -1, predictor_in.shape[-1]),
        )
        sorted_pos_ids = torch.gather(all_indices, dim=1, index=sort_idx)

        if self.predictor.pos_embed_type == "rope":
            pred_out = self.predictor(
                predictor_in,
                pos_ids=sorted_pos_ids,
                grid_size=grid_size,
            )
        else:
            pred_out = self.predictor(predictor_in, add_pos_embed=False)

        is_target = torch.cat(
            [
                torch.zeros(
                    bsz,
                    num_context,
                    dtype=torch.bool,
                    device=pred_out.device,
                ),
                torch.ones(
                    bsz,
                    num_target,
                    dtype=torch.bool,
                    device=pred_out.device,
                ),
            ],
            dim=1,
        )
        is_target = torch.gather(is_target, dim=1, index=sort_idx)
        pred_target = pred_out.masked_select(is_target.unsqueeze(-1)).view(
            bsz,
            num_target,
            pred_out.shape[-1],
        )
        return pred_target

    def _shared_step(self, batch: Dict[str, Any], stage: str) -> torch.Tensor:
        source_waveform = batch["waveform"]
        batch = self.section_sampler.expand_batch(batch, training=self.training)
        if stage == "train":
            self._cache_visualization_sections(
                source_waveform=source_waveform,
                expanded_waveform=batch["waveform"],
            )
        else:
            self._visualization_section_cache = None
        waveform = batch["waveform"]
        return self._profile_loss_from_waveform(waveform, stage=stage)

    def _profile_loss_from_waveform(
        self,
        waveform: torch.Tensor,
        stage: str | None = None,
    ) -> torch.Tensor:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)

        local_features, encoder_tokens, grid_size = self._process_waveform(waveform)
        bsz, n_tokens, _ = encoder_tokens.shape

        context_mask, target_masks = self._sample_masks(
            batch_size=bsz,
            n_tokens=n_tokens,
            in_channels=waveform.shape[1],
        )
        context_mask = context_mask.to(device=self.device)
        target_masks = target_masks.to(device=self.device)

        target_indices = self._target_indices_from_masks(target_masks)
        num_groups = target_indices.shape[1]
        num_targets = target_indices.shape[2]

        encoder_out, context_indices = self._run_encoder(
            encoder_tokens=encoder_tokens,
            context_mask=context_mask,
            grid_size=grid_size,
        )

        predictions: list[torch.Tensor] = []
        for group_idx in range(num_groups):
            preds = self._run_predictor_group(
                encoder_out=encoder_out,
                context_indices=context_indices,
                target_indices=target_indices[:, group_idx, :],
                grid_size=grid_size,
            )
            predictions.append(preds)
        pred = torch.stack(predictions, dim=1)  # [B, G, Nt, P]

        with torch.no_grad():
            target_feats: list[torch.Tensor] = []
            for group_idx in range(num_groups):
                target_feats.append(
                    self._gather_tokens(local_features, target_indices[:, group_idx, :])
                )
            target_input = torch.stack(target_feats, dim=1)  # [B, G, Nt, F]
            targets = self.quantizer(
                target_input.reshape(bsz, num_groups * num_targets, -1)
            )
            targets = targets.view(bsz, num_groups, num_targets)

        logits = self.rq_proj(pred)  # [B, G, Nt, vocab]
        loss, ce_loss, z_loss = self._classification_loss(logits, targets)

        if stage == "train":
            self.log(
                "train/loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=bsz,
                sync_dist=True,
            )
            self._log_optional_loss_terms(
                stage=stage,
                ce_loss=ce_loss,
                z_loss=z_loss,
                batch_size=bsz,
            )
        elif stage == "val":
            update_validation_codebook_usage(self, targets)
            self.log(
                "val/loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=bsz,
                sync_dist=True,
            )
            self._log_optional_loss_terms(
                stage=stage,
                ce_loss=ce_loss,
                z_loss=z_loss,
                batch_size=bsz,
            )
            log_validation_sigreg(self, encoder_out, batch_size=bsz)
        return loss

    def on_validation_epoch_start(self) -> None:
        reset_validation_codebook_usage(self)

    def on_validation_epoch_end(self) -> None:
        log_validation_codebook_usage(self)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.profile_encoder_only(waveform)

    def profile_encoder_only(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        _, encoder_tokens, grid_size = self._process_waveform(waveform)
        return self.encoder(encoder_tokens, grid_size=grid_size)

    def profile_train_forward_no_mask(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        _, encoder_tokens, grid_size = self._process_waveform(waveform)
        encoder_out = self.encoder(encoder_tokens, grid_size=grid_size)
        predictor_input = self.predictor_input_proj(encoder_out)

        if self.predictor.pos_embed_type == "rope":
            pred_out = self.predictor(
                predictor_input, pos_ids=None, grid_size=grid_size
            )
        else:
            pred_out = self.predictor(predictor_input, add_pos_embed=False)

        return pred_out.sum()

    def profile_train_loss(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._profile_loss_from_waveform(waveform, stage=None)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch=batch, stage="train")

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch=batch, stage="val")

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self.validation_step(batch=batch, batch_idx=batch_idx)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer_signature = inspect.signature(self.optimizer_config)
        if "module" in optimizer_signature.parameters:
            optimizer = self.optimizer_config(module=self)
        else:
            optimizer = self.optimizer_config(params=self.parameters())

        if self.trainer.max_steps and self.trainer.max_steps > 0:
            total_steps = self.trainer.max_steps
        else:
            total_steps = self.trainer.estimated_stepping_batches

        warmup_steps = int(total_steps * self.warmup_pct)
        lr_lambda = LinearWarmupCosineDecay(
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            final_lr_ratio=self.final_lr_ratio,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "step",
                "frequency": 1,
            },
        }
