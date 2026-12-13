"""BEST-RQ-3 candidate: BEST-RQ-2.2 with configurable input channels and targets."""

from collections.abc import Callable
import copy
import functools
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import GradientAccumulationScheduler

from src.models.best_rq22_module import BestRQ22Module
from src.models.components.channel_group_quantizer import ChannelGroupQuantizer
from src.models.components.quantizer_targets import QuantizerTargets
from src.models.components.random_projection_quantizer import _load_artifact
from src.models.components.random_projection_quantizer import FittedProjectionQuantizer
from src.models.components.random_projection_quantizer import RandomProjectionQuantizer
from src.models.components.sigreg import sigreg_loss
from src.models.components.spectrogram import Spectrogram
from src.models.compile_utils import compile_named_modules_for_fit


def _grouped_hard_classification_loss(
    logits_per_group: list[torch.Tensor],
    targets: torch.Tensor,
    weights: tuple[float, ...],
    z_loss_weight: float,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Weighted mean of per-group CE (+ z-loss); targets [..., G] hold one code per group."""
    group_losses = []
    ce_losses = []
    for index, logits in enumerate(logits_per_group):
        ce_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets[..., index].reshape(-1)
        )
        z_loss = logits.logsumexp(dim=-1).square().mean()
        ce_losses.append(ce_loss)
        group_losses.append(ce_loss + z_loss_weight * z_loss)
    loss = sum(w * group for w, group in zip(weights, group_losses, strict=True))
    return loss / sum(weights), group_losses, ce_losses


@functools.lru_cache(maxsize=1)
def _compiled_grouped_hard_classification_loss() -> Callable[..., Any]:
    # Module-level so checkpoints/deepcopy never retain a compiled closure.
    return torch.compile(_grouped_hard_classification_loss, dynamic=False)


class BestRQ3CandidateModule(BestRQ22Module):
    """BEST-RQ-2.2 with configurable spectrogram channels and per-group targets.

    `net.spectrogram.channels` selects the input channels (see
    SPECTROGRAM_CHANNELS); `net.patch_embed.in_chans: null` derives the stem width
    from them. Without `targets`, one quantizer covers every input channel, as in
    BEST-RQ-2.2. With `targets`, each group of channels gets its own projection
    quantizer and linear output head on the shared encoder and predictor; the loss
    is the weighted mean of the group cross-entropies:

        targets:
          - name: magnitude
            channels: [complex_mel_magnitude]
            quantizer: {type: fitted, artifact_path: ...}
          - name: phase
            channels: [complex_mel_phase_delta]
            weight: 1.0
            quantizer: {type: random}   # vocab_size/codebook_dim default to the model's

    Optional SIGReg (LeJEPA) on the encoder embeddings, off by default:

        sigreg:
          weight: 0.02        # loss weight; 0 disables
          on: [tokens, clip]  # visible patch embeddings and/or their mean (the
                              # clip embedding used by mean-pooled probes)
          num_slices: 256

    SIGReg supports DDP but requires trainer.accumulate_grad_batches=1;
    statistics are not combined across accumulated microbatches.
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
        targets: Optional[list[Dict[str, Any]]] = None,
        sigreg: Optional[Dict[str, Any]] = None,
    ) -> None:
        net = copy.deepcopy(dict(net))
        patch_embed = dict(net.get("patch_embed", {}))
        spectrogram_channels = Spectrogram(**net.get("spectrogram", {})).output_channels
        if patch_embed.get("in_chans") is None:
            patch_embed["in_chans"] = spectrogram_channels
        elif int(patch_embed["in_chans"]) != spectrogram_channels:
            raise ValueError(
                "patch_embed.in_chans must match the spectrogram channels "
                f"({spectrogram_channels}); set it to null to derive it"
            )
        net["patch_embed"] = patch_embed

        groups = [dict(group) for group in targets or []]
        if groups:
            if rvq is not None and bool(dict(rvq).get("enabled", False)):
                raise ValueError("targets and rvq.enabled are mutually exclusive")
            if str(dict(target_loss or {}).get("mode", "hard")) != "hard":
                raise ValueError("Per-group targets support target_loss.mode=hard")
            # Groups reuse the multi-head (RVQ) target path: one code per group.
            rvq = {"enabled": True, "mode": "channel_groups", "groups": groups}

        super().__init__(
            optimizer=optimizer,
            net=net,
            warmup_pct=warmup_pct,
            final_lr_ratio=final_lr_ratio,
            lr_scheduler=lr_scheduler,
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
            compile_options=compile_options,
            train_metric_interval=train_metric_interval,
            compile_loss=compile_loss,
        )
        self.hparams["targets"] = groups or None
        self.target_group_names: tuple[str, ...] = ()
        self.target_group_weights: tuple[float, ...] = ()
        if groups:
            self.target_group_names = tuple(self.quantizer.names)
            self.target_group_weights = tuple(
                float(group.get("weight", 1.0)) for group in groups
            )
            if any(weight < 0 for weight in self.target_group_weights) or not sum(
                self.target_group_weights
            ):
                raise ValueError("Target weights must be non-negative, not all zero")
        self._auxiliary_loss_terms: dict[str, torch.Tensor] = {}
        self._configure_sigreg(dict(sigreg or {}))

    def _configure_sigreg(self, config: Dict[str, Any]) -> None:
        self.sigreg_weight = float(config.get("weight", 0.0))
        self.hparams["sigreg"] = config or None
        on = config.get("on", ["tokens"])
        self.sigreg_on = (on,) if isinstance(on, str) else tuple(str(x) for x in on)
        if self.sigreg_weight < 0:
            raise ValueError("sigreg.weight must be >= 0")
        if self.sigreg_weight and (
            not self.sigreg_on or set(self.sigreg_on) - {"tokens", "clip"}
        ):
            raise ValueError("sigreg.on must list 'tokens' and/or 'clip'")
        self.sigreg_num_slices = int(config.get("num_slices", 256))
        self._sigreg_generator: torch.Generator | None = None

    def _sigreg_generator_for(self, device: torch.device, seed: int) -> torch.Generator:
        # Same directions on every rank: seeded from the (shared) global step.
        if self._sigreg_generator is None or self._sigreg_generator.device != device:
            self._sigreg_generator = torch.Generator(device=device)
        return self._sigreg_generator.manual_seed(seed)

    def _validate_sigreg_accumulation(self) -> None:
        trainer = self._trainer
        if not self.sigreg_weight or trainer is None:
            return
        scheduled_accumulation = any(
            isinstance(callback, GradientAccumulationScheduler)
            and callback.going_to_accumulate_grad_batches()
            for callback in trainer.callbacks
        )
        if trainer.accumulate_grad_batches != 1 or scheduled_accumulation:
            raise ValueError(
                "SIGReg does not support gradient accumulation: its statistics "
                "are combined across DDP ranks, but not across microbatches. "
                "Set trainer.accumulate_grad_batches=1 and remove any accumulation "
                "schedule with factors greater than 1, or disable SIGReg with "
                "model.sigreg.weight=0. DDP without gradient accumulation is supported."
            )

    def on_train_batch_start(self, batch: Dict[str, Any], batch_idx: int) -> None:
        # Also catch custom callbacks that change accumulation after setup.
        self._validate_sigreg_accumulation()

    def _auxiliary_losses(self, encoder_out: torch.Tensor) -> torch.Tensor | float:
        """SIGReg terms on the encoder output [B, N_visible, D]."""
        terms: dict[str, torch.Tensor] = {}
        total: torch.Tensor | float = 0.0
        if self.sigreg_weight:
            step = int(self.global_step)
            for index, where in enumerate(self.sigreg_on):
                samples = (
                    encoder_out.reshape(-1, encoder_out.shape[-1])
                    if where == "tokens"
                    else encoder_out.mean(dim=1)
                )
                generator = self._sigreg_generator_for(
                    samples.device, step * len(self.sigreg_on) + index
                )
                value = sigreg_loss(
                    samples, num_slices=self.sigreg_num_slices, generator=generator
                )
                terms[f"sigreg_{where}"] = value.detach()
                total = total + self.sigreg_weight * value
        self._auxiliary_loss_terms = terms
        return total

    def profile_train_loss(self, waveform: torch.Tensor) -> torch.Tensor:
        spec, patches, grid_size = self._process_audio_with_spectrogram(waveform)
        bsz = patches.shape[0]
        mask, keep_indices, mask_indices = self.mask_generator.generate_with_indices(
            device=self.device, grid_size=grid_size
        )
        mask = mask.unsqueeze(0).expand(bsz, -1)
        target_indices = self._prediction_target_indices(
            mask_indices, num_patches=patches.shape[1]
        )
        targets = self._make_targets_from_spec(spec, target_indices)
        encoder_out = self.compute_encoder(
            patches=patches, keep_indices=keep_indices, grid_size=grid_size
        )
        predictions_raw = self.compute_predictor(
            encoder_out=encoder_out,
            keep_indices=keep_indices,
            mask_indices=mask_indices,
            grid_size=grid_size,
        )
        if self.rvq_enabled:
            logits_per_stage = [head(predictions_raw) for head in self.rvq_heads]
            loss, _ = self._rvq_classification_loss_for_tokens(
                logits_per_stage, targets, mask=mask, grid_size=grid_size
            )
        else:
            loss = self._classification_loss_for_tokens(
                self.rq_proj(predictions_raw), targets, mask=mask, grid_size=grid_size
            )
        return loss + self._auxiliary_losses(encoder_out)

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self._validate_sigreg_accumulation()
        if not self.target_group_names:
            super().setup(stage)
            return
        module_names = [
            "spectrogram",
            "patch_embed",
            "encoder",
            "predictor",
            "predictor_input_proj",
            "rvq_heads",
        ]
        selected = self.hparams.compile_modules
        if selected is not None:
            # Shared perf configs name the single head rq_proj; groups use rvq_heads.
            selected = ["rvq_heads" if name == "rq_proj" else name for name in selected]
            if any(name.split(".", 1)[0] not in module_names for name in selected):
                raise ValueError(
                    f"compile_modules must be a list drawn from {module_names}, "
                    f"got {selected!r}"
                )
            module_names = list(dict.fromkeys(selected))
        compile_named_modules_for_fit(self, stage=stage, module_names=module_names)

    def _build_rvq_quantizer(
        self,
        *,
        quantizer_input_dim: int,
        codebook_dim: int,
    ) -> nn.Module:
        if self.rvq_config.get("mode") != "channel_groups":
            return super()._build_rvq_quantizer(
                quantizer_input_dim=quantizer_input_dim, codebook_dim=codebook_dim
            )
        if self.spectrogram.channels is None:
            raise ValueError("targets require model.net.spectrogram.channels")
        patch_h, patch_w = self.patch_embed.patch_size
        patch_area = int(patch_h) * int(patch_w)
        names, indices, quantizers = [], [], []
        for group in self.rvq_config["groups"]:
            name = str(group.get("name", ""))
            channels = [str(channel) for channel in group.get("channels") or []]
            if not name or not channels:
                raise ValueError("Each target group needs a name and channels")
            channel_indices = self.spectrogram.channel_indices(channels)
            input_dim = patch_area * len(channel_indices)
            config = dict(group.get("quantizer") or {})
            quantizer_type = str(config.get("type", "random"))
            if quantizer_type == "random":
                quantizers.append(
                    RandomProjectionQuantizer(
                        input_dim=input_dim,
                        cb_dim=int(config.get("codebook_dim", codebook_dim)),
                        cb_vocab=int(config.get("vocab_size", self.vocab_size)),
                    )
                )
            elif quantizer_type == "fitted":
                artifact_path = config.get("artifact_path")
                if artifact_path is None:
                    raise ValueError(f"Target {name!r}: fitted needs artifact_path")
                fitted_channels = _load_artifact(artifact_path).get("channels")
                if fitted_channels is not None and list(fitted_channels) != channels:
                    raise ValueError(
                        f"Target {name!r}: codebook fitted on {list(fitted_channels)}, "
                        f"not {channels}"
                    )
                quantizers.append(
                    FittedProjectionQuantizer(
                        artifact_path=artifact_path, expected_input_dim=input_dim
                    )
                )
            else:
                raise ValueError(f"Target {name!r}: unsupported type {quantizer_type}")
            names.append(name)
            indices.append(channel_indices)
        if len(set(names)) != len(names):
            raise ValueError(f"Target names must be unique, got {names}")
        return ChannelGroupQuantizer(names, indices, quantizers, patch_area)

    def _rvq_classification_loss(
        self,
        logits_per_stage: list[torch.Tensor],
        targets: QuantizerTargets,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if not self.target_group_names:
            return super()._rvq_classification_loss(logits_per_stage, targets)
        if not isinstance(targets, torch.Tensor):
            raise TypeError("Per-group targets are hard code indices")
        loss_fn = (
            _compiled_grouped_hard_classification_loss()
            if self.hparams.compile_loss
            and self.training
            and torch.is_grad_enabled()
            and type(self.criterion) is nn.CrossEntropyLoss
            and self.criterion.weight is None
            and self.criterion.label_smoothing == 0.0
            and self.criterion.ignore_index == -100
            else self._eager_grouped_loss
        )
        loss, group_losses, ce_losses = loss_fn(
            logits_per_stage, targets, self.target_group_weights, self.z_loss_weight
        )
        self._last_loss_terms = {
            f"target_{name}_loss": ce_loss.detach()
            for name, ce_loss in zip(self.target_group_names, ce_losses, strict=True)
        }
        return loss, group_losses

    def _eager_grouped_loss(
        self,
        logits_per_group: list[torch.Tensor],
        targets: torch.Tensor,
        weights: tuple[float, ...],
        z_loss_weight: float,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        group_losses, ce_losses = [], []
        for index, logits in enumerate(logits_per_group):
            ce_loss = self._cross_entropy_for_targets(
                logits, targets[..., index], vocab_size=logits.shape[-1]
            )
            z_loss = logits.logsumexp(dim=-1).square().mean()
            ce_losses.append(ce_loss)
            group_losses.append(ce_loss + z_loss_weight * z_loss)
        loss = sum(w * group for w, group in zip(weights, group_losses, strict=True))
        return loss / sum(weights), group_losses, ce_losses

    def _log_optional_loss_terms(self, *, stage: str, batch_size: int) -> None:
        if stage == "train":
            for name, value in self._auxiliary_loss_terms.items():
                self._log_stage_metric(name, value, stage=stage, batch_size=batch_size)
        if not self.target_group_names:
            super()._log_optional_loss_terms(stage=stage, batch_size=batch_size)
            return
        for name, value in self._last_loss_terms.items():
            self._log_stage_metric(name, value, stage=stage, batch_size=batch_size)

    def _log_rvq_codebook_usage(
        self,
        targets: torch.Tensor,
        *,
        stage: str,
        batch_size: int,
    ) -> None:
        if not self.target_group_names:
            super()._log_rvq_codebook_usage(targets, stage=stage, batch_size=batch_size)
            return
        if stage != "val":
            return
        for index, name in enumerate(self.target_group_names):
            stats = self._usage_stats(
                targets[..., index], self.rvq_stage_vocab_sizes[index]
            )
            for stat, value in stats.items():
                self.log(
                    f"val/target_{name}_codebook_{stat}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch_size,
                    sync_dist=True,
                )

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
