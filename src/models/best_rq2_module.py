from collections.abc import Callable
import functools
import inspect
import math
from typing import Any, Dict, Optional, Tuple

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.anisotropy import log_validation_sigreg
from src.models.components.codebook_usage import init_codebook_usage
from src.models.components.codebook_usage import log_validation_codebook_usage
from src.models.components.codebook_usage import reset_validation_codebook_usage
from src.models.components.codebook_usage import update_validation_codebook_usage
from src.models.components.masking import MaskingGenerator
from src.models.components.patch_quantization import adjust_spectrogram_to_patch_size
from src.models.components.patch_quantization import extract_spectrogram_patches
from src.models.components.patch_quantization import infer_patch_input_dim
from src.models.components.patch_embed import PatchEmbed
from src.models.components.quantizer_targets import QuantizerTargets
from src.models.components.quantizer_targets import SoftQuantizerTargets
from src.models.components.quantizer_targets import hard_target_indices
from src.models.components.quantizer_targets import make_soft_targets
from src.models.components.quantizer_targets import stage_targets
from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    FittedRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    KMeansInitRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.random_projection_quantizer import (
    RandomRVQProjectionQuantizer,
)
from src.models.components.random_projection_quantizer import (
    StratifiedProjectionQuantizer,
)
from src.models.components.spectrogram import Spectrogram
from src.models.components.vit import ViT
from src.models.components.vit import vit_config_with_patch_geometry
from src.models.compile_utils import compile_named_modules_for_fit
from src.utils.optimizers import align_adamw_state_layout
from src.utils.lr_schedulers import LinearWarmupCosineDecay
from src.utils.lr_schedulers import LinearWarmupStable
from src.utils.lr_schedulers import LinearWarmupStableCosineDecay


def _hard_classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    vocab_size: int,
    z_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce_loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
    z_loss = logits.logsumexp(dim=-1).square().mean()
    return ce_loss + z_loss_weight * z_loss, ce_loss, z_loss


@functools.lru_cache(maxsize=1)
def _compiled_hard_classification_loss() -> Callable[
    ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]
]:
    # Keep the compiled function off the model: checkpoints/deepcopy stay eager
    # and never retain a closure bound to another LightningModule instance.
    return torch.compile(_hard_classification_loss, dynamic=False)


class BestRQ2Module(L.LightningModule):
    """
    Best-RQ 2 Lightning Module.

    Implements a 2-step (Encoder-Predictor) Masked Audio Modeling approach using
    Random Projection Quantization of spectrogram patches as targets.
    Equivalent to RQA-JEPA with lambda=0 and rq_input_type='spectrogram',
    but optimized to remove the Teacher model entirely.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer configuration.
        net (Dict[str, Any]): Configuration for sub-modules.
        warmup_pct (float): Percentage of total steps for warmup.
        final_lr_ratio (float): Ratio of final learning rate to initial learning rate.
        lr_scheduler (Optional[Dict[str, Any]]): Optional learning-rate schedule config.
        spectrogram_adjustment_mode (str): 'pad' or 'truncate' for spectrogram time dimension.
        codebook_dim (int): Codebook dimension for RandomProjectionQuantizer.
        vocab_size (int): Vocabulary size for RandomProjectionQuantizer.
        criterion (torch.nn.Module): Loss function (defaults to CrossEntropyLoss).
        ema (Optional[Dict[str, Any]]): Optional EMA callback config block.
        compile_modules (Optional[list[str]]): Child modules to compile; None selects
            the historical full set when compile is enabled. Dotted paths select
            submodules; a ModuleList such as `encoder.blocks` compiles per block.
        compile_loss (bool): Compile flat hard-target CE and z-loss during training.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        net: Dict[str, Any],
        warmup_pct: float = 0.1,
        final_lr_ratio: float = 0.001,
        lr_scheduler: Optional[Dict[str, Any]] = None,
        spectrogram_adjustment_mode: str = "pad",
        codebook_dim: int = 16,
        vocab_size: int = 8192,
        z_loss_weight: float = 0.0,
        criterion: Optional[torch.nn.Module] = None,
        ema: Optional[Dict[str, Any]] = None,
        compile: bool = False,
        quantizer: Optional[Dict[str, Any]] = None,
        rvq: Optional[Dict[str, Any]] = None,
        compile_modules: Optional[list[str]] = None,
        target_loss: Optional[Dict[str, Any]] = None,
        compile_options: Optional[Dict[str, Any]] = None,
        train_metric_interval: int = 0,
        compile_loss: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=["criterion", "net", "optimizer", "ema"]
        )

        self.warmup_pct = warmup_pct
        self.final_lr_ratio = final_lr_ratio
        self.lr_scheduler_config = dict(lr_scheduler or {})
        self.spectrogram_adjustment_mode = spectrogram_adjustment_mode
        self.vocab_size = vocab_size
        self.z_loss_weight = float(z_loss_weight)
        self.ema_config = ema or {}
        self._last_loss_terms: dict[str, torch.Tensor] = {}
        self.rvq_config = dict(rvq or {})
        self.rvq_enabled = bool(self.rvq_config.get("enabled", False))
        self._compiled_for_fit = False
        if train_metric_interval < 0:
            raise ValueError("train_metric_interval must be >= 0")
        self.train_metric_interval = train_metric_interval
        self._train_metric_sums: dict[str, torch.Tensor] = {}
        self._train_metric_counts: dict[str, int] = {}
        self._last_train_metric_step = 0
        # Host floats for the progress bar. Lightning converts every prog_bar
        # tensor to a number after each batch, which would sync every step.
        self.progress_bar_scalars: dict[str, float] = {}

        # Optimizer partial
        self.optimizer_config = optimizer

        # Loss
        if criterion is not None:
            self.criterion = (
                criterion()
                if isinstance(criterion, (type, functools.partial))
                or (callable(criterion) and not isinstance(criterion, nn.Module))
                else criterion
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.target_loss_config = dict(target_loss or {})
        self.target_loss_mode = str(self.target_loss_config.get("mode", "hard"))
        self.target_temperature = float(self.target_loss_config.get("tau", 0.1))
        self.target_alpha = float(self.target_loss_config.get("alpha", 0.5))
        self._target_metrics: dict[str, torch.Tensor] = {}
        if self.target_loss_mode not in {"hard", "soft", "hybrid"}:
            raise ValueError("target_loss.mode must be 'hard', 'soft', or 'hybrid'")
        if not math.isfinite(self.target_temperature) or self.target_temperature <= 0:
            raise ValueError("target_loss.tau must be finite and positive")
        if not math.isfinite(self.target_alpha) or not 0 <= self.target_alpha <= 1:
            raise ValueError("target_loss.alpha must be finite and in [0, 1]")
        if self.target_loss_mode != "hard":
            if not isinstance(self.criterion, nn.CrossEntropyLoss):
                raise TypeError("Soft/hybrid targets require torch.nn.CrossEntropyLoss")
            if self.criterion.ignore_index >= 0 or self.criterion.label_smoothing != 0:
                raise ValueError(
                    "Soft/hybrid targets require negative ignore_index and "
                    "label_smoothing=0; target_loss.alpha controls target mixing"
                )

        # Components
        self.spectrogram = Spectrogram(**net.get("spectrogram", {}))
        self.patch_embed = PatchEmbed(**net.get("patch_embed", {}))
        self.mask_generator = MaskingGenerator(**net.get("masking", {}))

        # Encoder
        encoder_config = vit_config_with_patch_geometry(
            net.get("encoder", {}),
            img_size=self.patch_embed.img_size,
            patch_size=self.patch_embed.patch_size,
        )
        self.encoder = ViT(**encoder_config)

        # Predictor
        predictor_config = vit_config_with_patch_geometry(
            net.get("predictor", {}),
            img_size=self.patch_embed.img_size,
            patch_size=self.patch_embed.patch_size,
        )
        self.predictor = ViT(**predictor_config)

        # Dimensions
        encoder_dim = net.get("encoder", {}).get("embed_dim", 768)
        predictor_embed_dim = predictor_config.get("embed_dim", 768)

        # Adapter: Encoder -> Predictor
        self.predictor_input_proj = nn.Linear(encoder_dim, predictor_embed_dim)

        # Mask Token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Input to quantizer is raw spectrogram patches.
        patch_size = self.patch_embed.patch_size
        in_chans = self.patch_embed.in_chans
        quantizer_input_dim = infer_patch_input_dim(patch_size, in_chans)

        if self.rvq_enabled:
            self.quantizer = self._build_rvq_quantizer(
                quantizer_input_dim=quantizer_input_dim,
                codebook_dim=codebook_dim,
            )
            self.rvq_num_stages = int(self.quantizer.num_stages)
            self.rvq_stage_vocab_sizes = [
                int(vocab_size)
                for vocab_size in getattr(
                    self.quantizer,
                    "stage_vocab_sizes",
                    [self.quantizer.stage_vocab_size] * self.rvq_num_stages,
                )
            ]
            if len(self.rvq_stage_vocab_sizes) != self.rvq_num_stages:
                raise ValueError(
                    "RVQ stage vocab size count must match num_stages: "
                    f"{len(self.rvq_stage_vocab_sizes)} vs {self.rvq_num_stages}"
                )
            self.rvq_stage_vocab_size = max(self.rvq_stage_vocab_sizes)
            self.rvq_loss_reduction = str(self.rvq_config.get("loss_reduction", "mean"))
            if self.rvq_loss_reduction not in {"mean", "sum"}:
                raise ValueError(
                    "rvq.loss_reduction must be 'mean' or 'sum', got "
                    f"{self.rvq_loss_reduction}"
                )
            self.rvq_heads = nn.ModuleList(
                [
                    nn.Linear(predictor_embed_dim, stage_vocab_size)
                    for stage_vocab_size in self.rvq_stage_vocab_sizes
                ]
            )
            self.muon_excluded_module_names = frozenset({"rvq_heads"})
        else:
            self.quantizer = self._build_flat_quantizer(
                quantizer_input_dim=quantizer_input_dim,
                codebook_dim=codebook_dim,
                vocab_size=vocab_size,
                quantizer_config=quantizer,
            )
            self.vocab_size = int(self.quantizer.cb_vocab)
            self.rq_proj = nn.Linear(predictor_embed_dim, self.vocab_size)
            self.muon_excluded_module_names = frozenset({"rq_proj"})
            init_codebook_usage(self, vocab_size=self.vocab_size)

        for parameter in self.quantizer.parameters():
            parameter.requires_grad = False

    def setup(self, stage: str | None = None) -> None:
        module_names = [
            "spectrogram",
            "patch_embed",
            "encoder",
            "predictor",
            "predictor_input_proj",
        ]
        if not self.rvq_enabled:
            module_names.append("rq_proj")
        selected_modules = self.hparams.compile_modules
        if selected_modules is not None:
            # Dotted paths select submodules, e.g. `encoder.blocks` per block.
            if isinstance(selected_modules, str) or any(
                name.split(".", 1)[0] not in module_names for name in selected_modules
            ):
                raise ValueError(
                    f"compile_modules must be a list drawn from {module_names}, "
                    f"got {selected_modules!r}"
                )
            module_names = list(dict.fromkeys(selected_modules))
        compile_named_modules_for_fit(self, stage=stage, module_names=module_names)

    def _build_flat_quantizer(
        self,
        *,
        quantizer_input_dim: int,
        codebook_dim: int,
        vocab_size: int,
        quantizer_config: Optional[Dict[str, Any]],
    ) -> nn.Module:
        config = dict(quantizer_config or {})
        quantizer_type = str(config.get("type", "random"))
        artifact_path = config.get("artifact_path")
        if quantizer_type == "random":
            return RandomProjectionQuantizer(
                input_dim=quantizer_input_dim,
                cb_dim=codebook_dim,
                cb_vocab=vocab_size,
            )
        if quantizer_type == "fitted":
            if artifact_path is None:
                raise ValueError("model.quantizer.artifact_path is required for fitted")
            return FittedProjectionQuantizer(
                artifact_path=artifact_path,
                expected_input_dim=quantizer_input_dim,
            )
        if quantizer_type == "stratified":
            if artifact_path is None:
                raise ValueError(
                    "model.quantizer.artifact_path is required for stratified"
                )
            return StratifiedProjectionQuantizer(
                artifact_path=artifact_path,
                expected_input_dim=quantizer_input_dim,
            )
        raise ValueError(f"Unsupported model.quantizer.type: {quantizer_type}")

    def _build_rvq_quantizer(
        self,
        *,
        quantizer_input_dim: int,
        codebook_dim: int,
    ) -> nn.Module:
        mode = str(self.rvq_config.get("mode", "random"))
        if mode == "random":
            return RandomRVQProjectionQuantizer(
                input_dim=quantizer_input_dim,
                cb_dim=codebook_dim,
                num_stages=int(self.rvq_config.get("num_stages", 4)),
                stage_vocab_size=int(self.rvq_config.get("stage_vocab_size", 512)),
            )
        if mode == "kmeans":
            artifact_path = self.rvq_config.get("artifact_path")
            if artifact_path is None:
                raise ValueError("model.rvq.artifact_path is required for kmeans RVQ")
            return FittedRVQProjectionQuantizer(
                artifact_path=artifact_path,
                expected_input_dim=quantizer_input_dim,
            )
        if mode == "kmeans_init":
            artifact_path = self.rvq_config.get("artifact_path")
            if artifact_path is None:
                raise ValueError(
                    "model.rvq.artifact_path is required for kmeans_init RVQ"
                )
            return KMeansInitRVQProjectionQuantizer(
                artifact_path=artifact_path,
                expected_input_dim=quantizer_input_dim,
                num_stages=int(self.rvq_config.get("num_stages", 4)),
                stage_vocab_size=int(self.rvq_config.get("stage_vocab_size", 512)),
            )
        raise ValueError(f"Unsupported model.rvq.mode: {mode}")

    def _cross_entropy_for_targets(
        self,
        logits: torch.Tensor,
        targets: QuantizerTargets,
        *,
        vocab_size: int,
        reduction: str | None = None,
    ) -> torch.Tensor:
        if isinstance(targets, SoftQuantizerTargets):
            probabilities = targets.probabilities[0]
            if probabilities.shape != logits.shape:
                raise ValueError(
                    f"Target probabilities/logits must match: {probabilities.shape} vs {logits.shape}"
                )
            return F.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                probabilities.reshape(-1, vocab_size),
                weight=self.criterion.weight,
                reduction=reduction or self.criterion.reduction,
            )
        if reduction is None:
            return self.criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        if not isinstance(self.criterion, nn.CrossEntropyLoss):
            raise TypeError("Per-token loss requires torch.nn.CrossEntropyLoss")
        return F.cross_entropy(
            logits.reshape(-1, vocab_size),
            targets.reshape(-1),
            weight=self.criterion.weight,
            ignore_index=self.criterion.ignore_index,
            reduction=reduction,
            label_smoothing=self.criterion.label_smoothing,
        )

    def _classification_loss(
        self,
        logits: torch.Tensor,
        targets: QuantizerTargets,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self.hparams.compile_loss
            and self.training
            and torch.is_grad_enabled()
            and isinstance(targets, torch.Tensor)
        ):
            loss, ce_loss, z_loss = _compiled_hard_classification_loss()(
                logits, targets, self.criterion, self.vocab_size, self.z_loss_weight
            )
        else:
            ce_loss = self._cross_entropy_for_targets(
                logits, targets, vocab_size=self.vocab_size
            )
            z_loss = logits.logsumexp(dim=-1).square().mean()
            loss = ce_loss + self.z_loss_weight * z_loss
        self._last_loss_terms = {
            "ce_loss": ce_loss.detach(),
            "z_loss": z_loss.detach(),
        }
        return loss, ce_loss, z_loss

    def _classification_loss_for_tokens(
        self,
        logits: torch.Tensor,
        targets: QuantizerTargets,
        *,
        mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> torch.Tensor:
        del mask, grid_size
        loss, _, _ = self._classification_loss(logits, targets)
        return loss

    def _rvq_classification_loss(
        self,
        logits_per_stage: list[torch.Tensor],
        targets: QuantizerTargets,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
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
            if logits.shape[-1] != stage_vocab_size:
                raise ValueError(
                    "RVQ logits vocab size does not match stage vocab size: "
                    f"{logits.shape[-1]} vs {stage_vocab_size}"
                )
            ce_loss = self._cross_entropy_for_targets(
                logits,
                stage_targets(targets, stage_idx),
                vocab_size=stage_vocab_size,
            )
            z_loss = logits.logsumexp(dim=-1).square().mean()
            stage_loss = ce_loss + self.z_loss_weight * z_loss
            stage_losses.append(stage_loss)
            loss_terms[f"rvq_loss_stage_{stage_idx}"] = ce_loss.detach()
            if self.z_loss_weight > 0.0:
                loss_terms[f"rvq_z_loss_stage_{stage_idx}"] = z_loss.detach()

        stacked = torch.stack(stage_losses)
        if self.rvq_loss_reduction == "mean":
            loss = stacked.mean()
        else:
            loss = stacked.sum()
        self._last_loss_terms = loss_terms
        return loss, stage_losses

    def _rvq_classification_loss_for_tokens(
        self,
        logits_per_stage: list[torch.Tensor],
        targets: QuantizerTargets,
        *,
        mask: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        del mask, grid_size
        return self._rvq_classification_loss(logits_per_stage, targets)

    def _log_optional_loss_terms(
        self,
        *,
        stage: str,
        batch_size: int,
    ) -> None:
        if self.z_loss_weight <= 0.0:
            for name, value in self._last_loss_terms.items():
                if not name.startswith("rvq_loss_stage_"):
                    continue
                self._log_stage_metric(
                    name,
                    value,
                    stage=stage,
                    batch_size=batch_size,
                )
            return

        for name, value in self._last_loss_terms.items():
            self._log_stage_metric(
                name,
                value,
                stage=stage,
                batch_size=batch_size,
            )

    def _log_stage_metric(
        self,
        name: str,
        value: torch.Tensor,
        *,
        stage: str,
        batch_size: int,
        prog_bar: bool = False,
    ) -> None:
        windowed = stage == "train" and self.train_metric_interval > 0
        self.log(
            f"{stage}/{name}" + ("_epoch" if windowed else ""),
            value,
            on_step=stage == "train" and not windowed,
            on_epoch=True,
            prog_bar=prog_bar and not windowed,
            batch_size=batch_size,
            sync_dist=True,
        )
        if windowed:
            weighted = value.detach().float() * batch_size
            if name in self._train_metric_sums:
                self._train_metric_sums[name].add_(weighted)
            else:
                self._train_metric_sums[name] = weighted.clone()
                self._train_metric_counts[name] = 0
            self._train_metric_counts[name] += batch_size

    def on_train_start(self) -> None:
        self._train_metric_sums.clear()
        self._train_metric_counts.clear()
        self._last_train_metric_step = self.global_step

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        if not self._train_metric_sums:
            return
        step = self.global_step
        final_batch = (
            self.trainer.is_last_batch
            or self.trainer.should_stop
            or (self.trainer.max_steps >= 0 and step >= self.trainer.max_steps)
        )
        if (
            step - self._last_train_metric_step < self.train_metric_interval
            and not final_batch
        ):
            return

        # One collective for all detached numerators and sample counts. Weight by
        # examples, including partial batches and gradient-accumulation batches.
        names = sorted(self._train_metric_sums)
        sums = torch.stack([self._train_metric_sums[name] for name in names])
        counts = sums.new_tensor([self._train_metric_counts[name] for name in names])
        totals = self.trainer.strategy.reduce(
            torch.cat([sums, counts]), reduce_op="sum"
        )
        means = totals[: len(names)] / totals[len(names) :]
        for name, mean in zip(names, means, strict=True):
            self.log(
                f"train/{name}_step",
                mean,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                sync_dist=False,
            )
            if name == "loss":
                # One host sync per metric window instead of one per step.
                self.progress_bar_scalars["train/loss_step"] = float(mean)
        self._train_metric_sums.clear()
        self._train_metric_counts.clear()
        self._last_train_metric_step = step

    @staticmethod
    def _usage_stats(targets: torch.Tensor, vocab_size: int) -> dict[str, torch.Tensor]:
        counts = torch.bincount(targets.reshape(-1), minlength=vocab_size).float()
        total = counts.sum().clamp_min(1.0)
        probs = counts / total
        nonzero = probs[probs > 0]
        entropy = -(nonzero * nonzero.log()).sum()
        perplexity = entropy.exp()
        utilization = (counts > 0).float().mean()
        return {
            "utilization": utilization,
            "perplexity": perplexity,
        }

    def _log_rvq_codebook_usage(
        self,
        targets: torch.Tensor,
        *,
        stage: str,
        batch_size: int,
    ) -> None:
        if stage != "val" or not self.rvq_enabled:
            return

        for stage_idx in range(self.rvq_num_stages):
            stats = self._usage_stats(
                targets[..., stage_idx],
                self.rvq_stage_vocab_sizes[stage_idx],
            )
            for name, value in stats.items():
                self.log(
                    f"val/rvq_stage_{stage_idx}_codebook_{name}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch_size,
                    sync_dist=True,
                )

    def _adjust_spectrogram(self, spec: torch.Tensor) -> torch.Tensor:
        patch_size = self.patch_embed.patch_embed.patch_size
        return adjust_spectrogram_to_patch_size(
            spec,
            patch_size=patch_size,
            mode=self.spectrogram_adjustment_mode,
        )

    def _process_audio(
        self, waveform: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, patches, grid_size = self._process_audio_with_spectrogram(waveform)
        return patches, grid_size

    def _process_audio_with_spectrogram(
        self, waveform: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        spec = self.spectrogram(waveform)  # [B, 1, F, T]
        spec = self._adjust_spectrogram(spec)
        patches = self.patch_embed(spec)  # [B, N, D]

        patch_size = self.patch_embed.patch_embed.patch_size
        F_pix = spec.shape[2]
        T_pix = spec.shape[3]
        H_grid = F_pix // patch_size[0]
        W_grid = T_pix // patch_size[1]
        grid_size = (H_grid, W_grid)

        return spec, patches, grid_size

    def _get_raw_patches(self, spec: torch.Tensor) -> torch.Tensor:
        """Extract raw key-value patches from spectrogram."""
        patch_size = self.patch_embed.patch_size  # (H, W)
        return extract_spectrogram_patches(spec, patch_size=patch_size)

    def _make_targets_from_spec(
        self,
        spec: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> QuantizerTargets:
        with torch.no_grad():
            raw_patches = self._get_raw_patches(spec)
            target_input = raw_patches[:, mask_indices, :]
            return self._quantize_targets(target_input)

    def _quantize_targets(self, patches: torch.Tensor) -> QuantizerTargets:
        self._target_metrics = {}
        if self.target_loss_mode == "hard":
            return self.quantizer(patches)
        targets = make_soft_targets(
            self.quantizer,
            patches,
            temperature=self.target_temperature,
            soft_weight=1.0 if self.target_loss_mode == "soft" else self.target_alpha,
        )
        self._target_metrics = {
            "target_entropy": torch.stack(
                [
                    -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1).mean()
                    for p in targets.probabilities
                ]
            ).mean(),
            "target_top1_probability": torch.stack(
                [p.amax(-1).mean() for p in targets.probabilities]
            ).mean(),
        }
        return targets

    def _log_target_metrics(self, stage: str, batch_size: int) -> None:
        for name, value in self._target_metrics.items():
            self._log_stage_metric(
                name,
                value,
                stage=stage,
                batch_size=batch_size,
            )

    def _make_targets(
        self,
        waveform: torch.Tensor,
        mask: torch.Tensor,
    ) -> QuantizerTargets:
        spec = self.spectrogram(waveform)
        spec = self._adjust_spectrogram(spec)
        raw_patches = self._get_raw_patches(spec)
        mask_indices = torch.nonzero(mask[0]).flatten()
        target_indices = self._prediction_target_indices(
            mask_indices,
            num_patches=raw_patches.shape[1],
        )
        with torch.no_grad():
            return self._quantize_targets(raw_patches[:, target_indices, :])

    def _prediction_target_indices(
        self,
        mask_indices: torch.Tensor,
        num_patches: int,
    ) -> torch.Tensor:
        del num_patches
        return mask_indices

    def _select_prediction_tokens(
        self,
        pred_out: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> torch.Tensor:
        return pred_out[:, mask_indices, :]

    def compute_encoder(
        self,
        patches: torch.Tensor,
        keep_indices: torch.Tensor,
        grid_size: Tuple[int, int],
    ) -> torch.Tensor:
        B = patches.shape[0]
        if keep_indices.dtype == torch.bool:
            keep_indices = torch.nonzero(~keep_indices[0]).flatten()

        context_patches = patches[:, keep_indices, :]  # [B, N_keep, D]
        context_pos_ids = keep_indices.unsqueeze(0).expand(B, -1)  # [B, N_keep]

        encoder_out = self.encoder(
            context_patches, pos_ids=context_pos_ids, grid_size=grid_size
        )
        return encoder_out

    def compute_predictor(
        self,
        encoder_out: torch.Tensor,
        keep_indices: torch.Tensor,
        mask_indices: torch.Tensor | Tuple[int, int] | None = None,
        grid_size: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if grid_size is None:
            if not isinstance(mask_indices, tuple):
                raise ValueError("grid_size is required when indices are precomputed")
            grid_size = mask_indices
            mask = keep_indices
            if mask.dtype != torch.bool:
                raise ValueError("Mask-based predictor call expects a boolean mask")
            keep_indices = torch.nonzero(~mask[0]).flatten()
            mask_indices = torch.nonzero(mask[0]).flatten()
        elif keep_indices.dtype == torch.bool:
            mask = keep_indices
            keep_indices = torch.nonzero(~mask[0]).flatten()
            mask_indices = torch.nonzero(mask[0]).flatten()
        elif not isinstance(mask_indices, torch.Tensor):
            raise ValueError("mask_indices must be a tensor")

        B = encoder_out.shape[0]
        num_mask = len(mask_indices)

        encoder_out_proj = self.predictor_input_proj(
            encoder_out
        )  # [B, N_keep, pred_dim]
        mask_tokens = self.mask_token.expand(B, num_mask, -1)

        if self.predictor.pos_embed_type != "rope":
            mask_pos_embed = self.predictor.pos_embed[:, mask_indices, :].expand(
                B, -1, -1
            )
            mask_tokens = mask_tokens + mask_pos_embed

        pred_input = torch.cat([encoder_out_proj, mask_tokens], dim=1)

        all_indices = torch.cat([keep_indices, mask_indices])
        sort_indices = torch.argsort(all_indices)
        pred_input = pred_input[:, sort_indices, :]

        if self.predictor.pos_embed_type == "rope":
            pred_out = self.predictor(pred_input, pos_ids=None, grid_size=grid_size)
        else:
            pred_out = self.predictor(pred_input, add_pos_embed=False)

        return self._select_prediction_tokens(pred_out, mask_indices)

    def profile_encoder_only(self, waveform: torch.Tensor) -> torch.Tensor:
        patches, current_grid_size = self._process_audio(waveform)
        return self.encoder(patches, grid_size=current_grid_size)

    def profile_train_forward_no_mask(self, waveform: torch.Tensor) -> torch.Tensor:
        patches, current_grid_size = self._process_audio(waveform)
        encoder_out = self.encoder(patches, grid_size=current_grid_size)
        predictor_input = self.predictor_input_proj(encoder_out)

        if self.predictor.pos_embed_type == "rope":
            pred_out = self.predictor(
                predictor_input,
                pos_ids=None,
                grid_size=current_grid_size,
            )
        else:
            pred_out = self.predictor(predictor_input, add_pos_embed=False)

        return pred_out.sum()

    def profile_train_loss(self, waveform: torch.Tensor) -> torch.Tensor:
        spec, patches, current_grid_size = self._process_audio_with_spectrogram(
            waveform
        )
        bsz = patches.shape[0]

        mask, keep_indices, mask_indices = self.mask_generator.generate_with_indices(
            device=self.device, grid_size=current_grid_size
        )
        mask = mask.unsqueeze(0).expand(bsz, -1)
        target_indices = self._prediction_target_indices(
            mask_indices,
            num_patches=patches.shape[1],
        )

        targets = self._make_targets_from_spec(spec, target_indices)

        encoder_out = self.compute_encoder(
            patches=patches,
            keep_indices=keep_indices,
            grid_size=current_grid_size,
        )
        predictions_raw = self.compute_predictor(
            encoder_out=encoder_out,
            keep_indices=keep_indices,
            mask_indices=mask_indices,
            grid_size=current_grid_size,
        )
        if self.rvq_enabled:
            logits_per_stage = [head(predictions_raw) for head in self.rvq_heads]
            loss, _ = self._rvq_classification_loss_for_tokens(
                logits_per_stage,
                targets,
                mask=mask,
                grid_size=current_grid_size,
            )
        else:
            logits = self.rq_proj(predictions_raw)
            loss = self._classification_loss_for_tokens(
                logits,
                targets,
                mask=mask,
                grid_size=current_grid_size,
            )
        return loss

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.profile_encoder_only(waveform)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        waveform = batch["waveform"]
        loss = self.profile_train_loss(waveform)
        bsz = waveform.shape[0]

        self._log_stage_metric(
            "loss",
            loss,
            stage="train",
            prog_bar=True,
            batch_size=bsz,
        )
        self._log_optional_loss_terms(stage="train", batch_size=bsz)
        self._log_target_metrics("train", bsz)
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        waveform = batch["waveform"]
        spec, patches, current_grid_size = self._process_audio_with_spectrogram(
            waveform
        )
        B = patches.shape[0]

        mask, keep_indices, mask_indices = self.mask_generator.generate_with_indices(
            device=self.device, grid_size=current_grid_size
        )
        mask = mask.unsqueeze(0).expand(B, -1)
        target_indices = self._prediction_target_indices(
            mask_indices,
            num_patches=patches.shape[1],
        )

        targets = self._make_targets_from_spec(spec, target_indices)

        encoder_out = self.compute_encoder(
            patches=patches,
            keep_indices=keep_indices,
            grid_size=current_grid_size,
        )
        predictions_raw = self.compute_predictor(
            encoder_out=encoder_out,
            keep_indices=keep_indices,
            mask_indices=mask_indices,
            grid_size=current_grid_size,
        )

        if self.rvq_enabled:
            logits_per_stage = [head(predictions_raw) for head in self.rvq_heads]
            loss, _ = self._rvq_classification_loss_for_tokens(
                logits_per_stage,
                targets,
                mask=mask,
                grid_size=current_grid_size,
            )
        else:
            logits = self.rq_proj(predictions_raw)
            loss = self._classification_loss_for_tokens(
                logits,
                targets,
                mask=mask,
                grid_size=current_grid_size,
            )
            update_validation_codebook_usage(self, hard_target_indices(targets))

        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=B,
            sync_dist=True,
        )
        log_validation_sigreg(self, encoder_out, batch_size=B)
        self._log_optional_loss_terms(stage="val", batch_size=B)
        self._log_target_metrics("val", B)
        self._log_rvq_codebook_usage(
            hard_target_indices(targets), stage="val", batch_size=B
        )
        return loss

    def on_validation_epoch_start(self) -> None:
        if not self.rvq_enabled:
            reset_validation_codebook_usage(self)

    def on_validation_epoch_end(self) -> None:
        if not self.rvq_enabled:
            log_validation_codebook_usage(self)

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer_signature = inspect.signature(self.optimizer_config)
        if "module" in optimizer_signature.parameters:
            optimizer = self.optimizer_config(module=self)
        else:
            optimizer = self.optimizer_config(params=self.parameters())
        if isinstance(optimizer, torch.optim.AdamW):
            optimizer.register_load_state_dict_post_hook(align_adamw_state_layout)

        if self.trainer.max_steps and self.trainer.max_steps > 0:
            total_steps = self.trainer.max_steps
        else:
            total_steps = self.trainer.estimated_stepping_batches

        schedule_type = (
            str(self.lr_scheduler_config.get("type", "cosine"))
            .strip()
            .lower()
            .replace("-", "_")
        )
        configured_warmup_steps = self.lr_scheduler_config.get("warmup_steps")
        warmup_pct = float(self.lr_scheduler_config.get("warmup_pct", self.warmup_pct))
        final_lr_ratio = float(
            self.lr_scheduler_config.get(
                "final_lr_ratio",
                self.final_lr_ratio,
            )
        )
        if not 0.0 <= warmup_pct < 1.0:
            raise ValueError(f"warmup_pct must be in [0, 1), got {warmup_pct}")

        if configured_warmup_steps is None:
            warmup_steps = int(total_steps * warmup_pct)
        else:
            warmup_steps = int(configured_warmup_steps)
            if warmup_steps < 0:
                raise ValueError(
                    f"lr_scheduler.warmup_steps must be non-negative, got {warmup_steps}"
                )
            if warmup_steps >= total_steps:
                raise ValueError(
                    "lr_scheduler.warmup_steps must be smaller than the trainer "
                    f"horizon, got {warmup_steps} >= {total_steps}"
                )
        if schedule_type == "cosine":
            lr_lambda = LinearWarmupCosineDecay(
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                final_lr_ratio=final_lr_ratio,
            )
        elif schedule_type == "warmup_stable":
            lr_lambda = LinearWarmupStable(warmup_steps=warmup_steps)
        elif schedule_type == "warmup_stable_decay":
            configured_decay_start_step = self.lr_scheduler_config.get(
                "decay_start_step"
            )
            if configured_decay_start_step is None:
                decay_start_pct = float(
                    self.lr_scheduler_config.get("decay_start_pct", 0.9)
                )
                decay_start_step = int(total_steps * decay_start_pct)
            else:
                decay_start_step = int(configured_decay_start_step)
            if not warmup_steps <= decay_start_step < total_steps:
                raise ValueError(
                    "decay_start_step must be at or after warmup and before the "
                    f"trainer horizon, got warmup={warmup_steps}, "
                    f"decay_start={decay_start_step}, total={total_steps}"
                )
            lr_lambda = LinearWarmupStableCosineDecay(
                warmup_steps=warmup_steps,
                decay_start_step=decay_start_step,
                total_steps=total_steps,
                final_lr_ratio=final_lr_ratio,
            )
        else:
            raise ValueError(
                "lr_scheduler.type must be 'cosine', 'warmup_stable', or "
                f"'warmup_stable_decay', got {schedule_type!r}"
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
