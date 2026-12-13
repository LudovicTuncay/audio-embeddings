import math
from typing import Any
from typing import cast

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger


TARGET_GROUP_COLORS = ["#e53935", "#fb8c00", "#fdd835", "#ec407a"]


class VisualizationCallback(Callback):
    """
    Log visualizations to W&B for the first few train batches/epochs.

    - Spectrogram-based models (Audio-JEPA/BEST-RQ/BEST-RQ-2): spectrogram + mask views
    - Waveform-based models (BEST-RQ-3): waveform + context/target mask views
    """

    def __init__(
        self,
        num_samples: int = 4,
        max_batches_per_epoch: int = 2,
        max_epochs: int = 2,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.max_batches_per_epoch = max_batches_per_epoch
        self.max_epochs = max_epochs

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del outputs
        if trainer.current_epoch >= self.max_epochs:
            return
        if batch_idx >= self.max_batches_per_epoch:
            return
        if not isinstance(batch, dict) or "waveform" not in batch:
            return

        logger = self._get_wandb_logger(trainer)
        if logger is None:
            return

        if self._log_spectrogram_visualizations(
            logger=logger,
            trainer=trainer,
            pl_module=pl_module,
            batch=batch,
            batch_idx=batch_idx,
        ):
            return

        self._log_waveform_visualizations(
            logger=logger,
            trainer=trainer,
            pl_module=pl_module,
            batch=batch,
            batch_idx=batch_idx,
        )

    @staticmethod
    def _get_wandb_logger(trainer: L.Trainer) -> WandbLogger | None:
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                return logger
        return None

    def _log_spectrogram_visualizations(
        self,
        logger: WandbLogger,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> bool:
        if not hasattr(pl_module, "spectrogram") or not hasattr(
            pl_module, "mask_generator"
        ):
            return False
        if not hasattr(pl_module, "patch_embed"):
            return False

        module = cast(Any, pl_module)

        waveform = batch["waveform"][: self.num_samples]
        if not torch.is_tensor(waveform):
            return False

        sample_rate = self._resolve_sample_rate(trainer, pl_module)
        with torch.no_grad():
            spec = module.spectrogram(waveform.to(pl_module.device))
            if hasattr(module, "_adjust_spectrogram"):
                spec = module._adjust_spectrogram(spec)

            patch_size = tuple(module.patch_embed.patch_embed.patch_size)
            f_bins = spec.shape[2]
            t_bins = spec.shape[3]
            h_grid = f_bins // patch_size[0]
            w_grid = t_bins // patch_size[1]
            grid_size = (h_grid, w_grid)

            mask = module.mask_generator(
                1, device=pl_module.device, grid_size=grid_size
            )
            mask = mask.expand(spec.shape[0], -1)

        import wandb

        columns = [
            "Epoch",
            "Batch Idx",
            "Sample Idx",
            "Audio",
            "Spectrogram",
            "Masked Spectrogram (Context)",
            "Inverse Masked Spectrogram (Targets)",
        ]
        data = []

        for i in range(spec.shape[0]):
            audio_data = waveform[i].squeeze().detach().float().cpu().numpy()
            audio = wandb.Audio(
                audio_data,
                sample_rate=sample_rate,
                caption=f"E{trainer.current_epoch}_B{batch_idx}_S{i}",
            )

            spec_data, channel_labels = self._prepare_spectrogram_for_plotting(
                spec[i],
                module.spectrogram,
            )
            mask_data = mask[i].detach().cpu().numpy().astype(bool)

            fig_orig = self._plot_spectrogram(
                spec_data,
                patch_size,
                grid_size,
                channel_labels,
            )
            img_orig = wandb.Image(
                fig_orig, caption=f"Spec E{trainer.current_epoch} B{batch_idx} S{i}"
            )
            plt.close(fig_orig)

            fig_masked = self._plot_spectrogram_with_mask(
                spec_data,
                mask_data,
                patch_size,
                grid_size,
                invert_mask=False,
                channel_labels=channel_labels,
            )
            img_masked = wandb.Image(
                fig_masked,
                caption=f"Context E{trainer.current_epoch} B{batch_idx} S{i}",
            )
            plt.close(fig_masked)

            fig_inv = self._plot_spectrogram_with_mask(
                spec_data,
                mask_data,
                patch_size,
                grid_size,
                invert_mask=True,
                channel_labels=channel_labels,
            )
            img_inv = wandb.Image(
                fig_inv,
                caption=f"Targets E{trainer.current_epoch} B{batch_idx} S{i}",
            )
            plt.close(fig_inv)

            data.append(
                [
                    trainer.current_epoch,
                    batch_idx,
                    i,
                    audio,
                    img_orig,
                    img_masked,
                    img_inv,
                ]
            )

        table = wandb.Table(columns=columns, data=data)
        logger.experiment.log(
            {
                f"train/visualizations/epoch_{trainer.current_epoch}_batch_{batch_idx}": table
            }
        )
        return True

    def _log_waveform_visualizations(
        self,
        logger: WandbLogger,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> None:
        if not hasattr(pl_module, "_sample_masks") and not hasattr(pl_module, "masker"):
            return

        module = cast(Any, pl_module)

        waveform = batch["waveform"][: self.num_samples]
        if not torch.is_tensor(waveform):
            return

        import wandb

        sample_rate = self._resolve_sample_rate(trainer, pl_module)
        columns = [
            "Epoch",
            "Batch Idx",
            "Row Type",
            "Sample Idx",
            "Section Idx",
            "Audio",
            "Waveform + Masks",
            "Token Mask Space",
        ]
        data = []

        source_waveform = self._ensure_waveform_3d(waveform)
        data.extend(
            self._build_waveform_visualization_rows(
                trainer=trainer,
                batch_idx=batch_idx,
                module=module,
                waveform=source_waveform,
                row_type="source",
                sample_indices=list(range(source_waveform.shape[0])),
                section_indices=[None] * source_waveform.shape[0],
                sample_rate=sample_rate,
            )
        )

        cached_sections = self._get_cached_section_visualization_batch(
            module=module,
            source_batch_size=int(batch["waveform"].shape[0]),
            selected_source_count=int(source_waveform.shape[0]),
        )
        if cached_sections is not None:
            section_waveform, sample_indices, section_indices = cached_sections
            data.extend(
                self._build_waveform_visualization_rows(
                    trainer=trainer,
                    batch_idx=batch_idx,
                    module=module,
                    waveform=section_waveform,
                    row_type="section",
                    sample_indices=sample_indices,
                    section_indices=section_indices,
                    sample_rate=sample_rate,
                )
            )

        table = wandb.Table(columns=columns, data=data)
        logger.experiment.log(
            {
                f"train/visualizations/epoch_{trainer.current_epoch}_batch_{batch_idx}": table
            }
        )

    @staticmethod
    def _ensure_waveform_3d(waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            return waveform.unsqueeze(1)
        if waveform.ndim == 3:
            return waveform
        raise ValueError(
            f"Expected waveform shape [B, T] or [B, C, T], got {tuple(waveform.shape)}"
        )

    @staticmethod
    def _compute_waveform_masks(
        module: Any,
        pl_module: L.LightningModule,
        waveform: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            waveform_device = waveform.to(pl_module.device)

            if hasattr(module, "_process_waveform"):
                _, encoder_tokens, _ = module._process_waveform(waveform_device)
                n_tokens = int(encoder_tokens.shape[1])
            elif hasattr(module, "feature_encoder"):
                local_features = module.feature_encoder(waveform_device)
                n_tokens = int(local_features.shape[1])
            else:
                raise ValueError(
                    "Waveform visualization module is missing tokenization"
                )

            if hasattr(module, "_sample_masks"):
                context_mask, target_masks = module._sample_masks(
                    batch_size=waveform_device.shape[0],
                    n_tokens=n_tokens,
                    in_channels=waveform_device.shape[1],
                )
            else:
                context_mask, target_masks, _ = module.masker(
                    batch_size=waveform_device.shape[0],
                    n_tokens=n_tokens,
                    in_channels=waveform_device.shape[1],
                )

        return context_mask.detach().cpu(), target_masks.detach().cpu()

    def _build_waveform_visualization_rows(
        self,
        trainer: L.Trainer,
        batch_idx: int,
        module: Any,
        waveform: torch.Tensor,
        row_type: str,
        sample_indices: list[int],
        section_indices: list[int | None],
        sample_rate: int,
    ) -> list[list[Any]]:
        import wandb

        waveform = self._ensure_waveform_3d(waveform)
        context_mask, target_masks = self._compute_waveform_masks(
            module=module,
            pl_module=cast(L.LightningModule, module),
            waveform=waveform,
        )

        rows: list[list[Any]] = []
        context_visible = ~context_mask
        num_target_groups = int(target_masks.shape[1])
        waveform_np = waveform[:, 0].detach().float().cpu().numpy()

        for row_idx, audio_data in enumerate(waveform_np):
            sample_idx = sample_indices[row_idx]
            section_idx = section_indices[row_idx]
            caption_suffix = f"S{sample_idx}"
            if section_idx is not None:
                caption_suffix = f"{caption_suffix}_Sec{section_idx}"

            audio = wandb.Audio(
                audio_data,
                sample_rate=sample_rate,
                caption=f"E{trainer.current_epoch}_B{batch_idx}_{caption_suffix}",
            )

            context_sample_mask = self._token_mask_to_sample_mask(
                module=module,
                token_mask=context_visible[row_idx],
                num_samples=audio_data.shape[-1],
            )
            target_group_sample_masks: list[np.ndarray] = []
            for group_idx in range(num_target_groups):
                target_group_sample_masks.append(
                    self._token_mask_to_sample_mask(
                        module=module,
                        token_mask=target_masks[row_idx, group_idx],
                        num_samples=audio_data.shape[-1],
                    )
                )

            fig_overlay = self._plot_waveform_with_masks(
                audio_data,
                context_sample_mask,
                target_group_sample_masks,
                target_colors=TARGET_GROUP_COLORS,
                title="Waveform with Context/Target Masks",
            )
            img_overlay = wandb.Image(
                fig_overlay,
                caption=(
                    f"Overlay E{trainer.current_epoch} B{batch_idx} "
                    f"{caption_suffix} {row_type}"
                ),
            )
            plt.close(fig_overlay)

            context_token_mask = context_visible[row_idx].numpy().astype(bool)
            target_group_token_masks = target_masks[row_idx].numpy().astype(bool)
            fig_tokens = self._plot_token_mask_space(
                context_token_mask,
                target_group_token_masks,
                target_colors=TARGET_GROUP_COLORS,
                title="Token Mask Space",
            )
            img_tokens = wandb.Image(
                fig_tokens,
                caption=(
                    f"TokenMask E{trainer.current_epoch} B{batch_idx} "
                    f"{caption_suffix} {row_type}"
                ),
            )
            plt.close(fig_tokens)

            rows.append(
                [
                    trainer.current_epoch,
                    batch_idx,
                    row_type,
                    sample_idx,
                    section_idx,
                    audio,
                    img_overlay,
                    img_tokens,
                ]
            )

        return rows

    def _get_cached_section_visualization_batch(
        self,
        module: Any,
        source_batch_size: int,
        selected_source_count: int,
    ) -> tuple[torch.Tensor, list[int], list[int]] | None:
        cache_getter = getattr(module, "get_visualization_section_cache", None)
        cache = cache_getter() if callable(cache_getter) else None
        if not isinstance(cache, dict):
            return None

        cached_waveform = cache.get("waveform")
        cached_source_batch_size = cache.get("source_batch_size")
        source_indices = cache.get("source_sample_indices")
        section_indices = cache.get("section_indices")

        if not torch.is_tensor(cached_waveform):
            return None
        if cached_source_batch_size is None:
            return None
        if int(cached_source_batch_size) != source_batch_size:
            return None
        if not torch.is_tensor(source_indices) or not torch.is_tensor(section_indices):
            return None

        selected_mask = source_indices < selected_source_count
        if not torch.any(selected_mask):
            return None

        selected_waveform = cached_waveform[selected_mask]
        selected_source_indices = source_indices[selected_mask].tolist()
        selected_section_indices = section_indices[selected_mask].tolist()
        return (
            self._ensure_waveform_3d(selected_waveform),
            [int(idx) for idx in selected_source_indices],
            [int(idx) for idx in selected_section_indices],
        )

    @staticmethod
    def _token_mask_to_sample_mask(
        module: Any,
        token_mask: torch.Tensor,
        num_samples: int,
    ) -> np.ndarray:
        if hasattr(module, "token_mask_to_sample_mask"):
            sample_mask = module.token_mask_to_sample_mask(token_mask, num_samples)
            return sample_mask.detach().cpu().numpy().astype(bool)

        token_mask_np = token_mask.detach().cpu().numpy().astype(bool)
        repeats = int(np.ceil(num_samples / max(token_mask_np.size, 1)))
        sample_mask = np.repeat(token_mask_np.astype(np.uint8), repeats)
        return sample_mask[:num_samples].astype(bool)

    @staticmethod
    def _resolve_sample_rate(trainer: L.Trainer, pl_module: L.LightningModule) -> int:
        sample_rate = 32000

        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is not None:
            dm_sr = getattr(datamodule, "target_sample_rate", None)
            if dm_sr is None and hasattr(datamodule, "hparams"):
                hparams = datamodule.hparams
                if isinstance(hparams, dict):
                    dm_sr = hparams.get("target_sample_rate")
                else:
                    dm_sr = getattr(hparams, "target_sample_rate", None)

            if dm_sr is not None:
                return int(dm_sr)

        spectrogram = getattr(pl_module, "spectrogram", None)
        module_sr = getattr(spectrogram, "sample_rate", None)
        if module_sr is not None:
            return int(module_sr)

        return sample_rate

    @staticmethod
    def _plot_waveform_with_masks(
        waveform: np.ndarray,
        context_mask: np.ndarray,
        target_group_masks: list[np.ndarray],
        target_colors: list[str],
        title: str,
    ) -> Figure:
        fig, ax = plt.subplots(figsize=(10, 2.8))
        x = np.arange(waveform.shape[-1])
        (wave_handle,) = ax.plot(x, waveform, linewidth=0.8, color="tab:blue")
        legend_handles: list[Any] = [wave_handle]
        legend_labels = ["Waveform"]

        ymin = float(np.min(waveform))
        ymax = float(np.max(waveform))

        if context_mask.any():
            ctx_handle = ax.fill_between(
                x,
                ymin,
                ymax,
                where=context_mask.tolist(),
                color="tab:green",
                alpha=0.22,
                interpolate=True,
            )
            legend_handles.append(ctx_handle)
            legend_labels.append("Context")

        for group_idx, target_mask in enumerate(target_group_masks):
            if not target_mask.any():
                continue
            color = target_colors[group_idx % len(target_colors)]
            tgt_handle = ax.fill_between(
                x,
                ymin,
                ymax,
                where=target_mask.tolist(),
                color=color,
                alpha=0.22,
                interpolate=True,
            )
            legend_handles.append(tgt_handle)
            legend_labels.append(f"Target {group_idx + 1}")

        ax.set_title(title)
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Amplitude")
        ax.legend(legend_handles, legend_labels, loc="upper right")
        ax.grid(alpha=0.2)
        plt.tight_layout()
        return fig

    @staticmethod
    def _plot_token_mask_space(
        context_token_mask: np.ndarray,
        target_group_token_masks: np.ndarray,
        target_colors: list[str],
        title: str,
    ) -> Figure:
        n_tokens = int(context_token_mask.shape[0])
        fig, ax = plt.subplots(figsize=(10, 1.8))

        overlay = np.zeros((1, n_tokens, 4), dtype=np.float32)
        if context_token_mask.any():
            overlay[0, context_token_mask, 1] = 0.75
            overlay[0, context_token_mask, 3] = np.maximum(
                overlay[0, context_token_mask, 3], 0.35
            )
        for group_idx in range(target_group_token_masks.shape[0]):
            group_mask = target_group_token_masks[group_idx]
            if not group_mask.any():
                continue
            r, g, b = VisualizationCallback._hex_to_rgb01(
                target_colors[group_idx % len(target_colors)]
            )
            overlay[0, group_mask, 0] = r
            overlay[0, group_mask, 1] = g
            overlay[0, group_mask, 2] = b
            overlay[0, group_mask, 3] = np.maximum(overlay[0, group_mask, 3], 0.35)

        ax.imshow(
            overlay,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0, n_tokens, 0, 1),
        )

        ax.set_title(title)
        ax.set_xlabel("Token Index")
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.18)
        ax.set_xlim(0, n_tokens)
        ax.set_ylim(0, 1)
        legend_handles: list[Patch] = [
            Patch(facecolor="tab:green", alpha=0.35, label="Context")
        ]
        for group_idx in range(target_group_token_masks.shape[0]):
            legend_handles.append(
                Patch(
                    facecolor=target_colors[group_idx % len(target_colors)],
                    alpha=0.35,
                    label=f"Target {group_idx + 1}",
                )
            )
        ax.legend(handles=legend_handles, loc="upper right")
        plt.tight_layout()
        return fig

    @staticmethod
    def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
        value = hex_color.lstrip("#")
        if len(value) != 6:
            raise ValueError(f"Expected 6-digit hex color, got '{hex_color}'")
        r = int(value[0:2], 16) / 255.0
        g = int(value[2:4], 16) / 255.0
        b = int(value[4:6], 16) / 255.0
        return r, g, b

    def _plot_spectrogram(
        self,
        spec: np.ndarray,
        patch_size: tuple[int, int],
        grid_size: tuple[int, int],
        channel_labels: list[str] | None = None,
    ) -> Figure:
        return self._plot_spectrogram_with_mask(
            spec,
            None,
            patch_size,
            grid_size,
            channel_labels=channel_labels,
        )

    @staticmethod
    def _prepare_spectrogram_for_plotting(
        spec: torch.Tensor,
        spectrogram: Any,
    ) -> tuple[np.ndarray, list[str]]:
        if spec.ndim == 2:
            spec = spec.unsqueeze(0)
        if spec.ndim != 3:
            raise ValueError(
                "Expected a spectrogram sample with shape [C, F, T], "
                f"got {tuple(spec.shape)}"
            )

        if getattr(spectrogram, "channels", None) is not None:
            labels = list(spectrogram.channel_labels)
            if len(labels) != spec.shape[0]:
                labels = [f"Channel {index + 1}" for index in range(spec.shape[0])]
            return spec.detach().float().cpu().numpy(), labels

        representation = str(getattr(spectrogram, "representation", "log_mel"))
        base_channels = int(getattr(spectrogram, "base_output_channels", 1))
        add_delta = bool(getattr(spectrogram, "add_delta", False))
        add_delta_delta = bool(getattr(spectrogram, "add_delta_delta", False))

        if representation == "complex_mel" and base_channels == 2:
            base_labels = ["Real", "Imaginary"]
        elif base_channels == 1:
            base_labels = ["Log-mel"]
        else:
            base_labels = [
                f"Base channel {channel_idx + 1}"
                for channel_idx in range(base_channels)
            ]

        labels = list(base_labels)
        if add_delta:
            labels.extend(f"Δ {label}" for label in base_labels)
        if add_delta_delta:
            labels.extend(f"Δ² {label}" for label in base_labels)

        if len(labels) != spec.shape[0]:
            labels = [
                f"Channel {channel_idx + 1}" for channel_idx in range(spec.shape[0])
            ]

        display_channels = [spec]
        if representation == "complex_mel" and spec.shape[0] >= 2:
            magnitude = torch.linalg.vector_norm(spec[:2].float(), dim=0)
            magnitude_channels = [magnitude.unsqueeze(0)]
            magnitude_labels = ["Magnitude (log-compressed)"]
            if add_delta or add_delta_delta:
                delta_win_length = int(getattr(spectrogram, "delta_win_length", 5))
                magnitude_delta = torchaudio.functional.compute_deltas(
                    magnitude,
                    win_length=delta_win_length,
                    mode="replicate",
                )
                if add_delta:
                    magnitude_channels.append(magnitude_delta.unsqueeze(0))
                    magnitude_labels.append("Δ Magnitude")
                if add_delta_delta:
                    magnitude_channels.append(
                        torchaudio.functional.compute_deltas(
                            magnitude_delta,
                            win_length=delta_win_length,
                            mode="replicate",
                        ).unsqueeze(0)
                    )
                    magnitude_labels.append("Δ² Magnitude")

            display_channels.extend(magnitude_channels)
            labels.extend(magnitude_labels)

        display = torch.cat(display_channels, dim=0)
        return display.detach().float().cpu().numpy(), labels

    @staticmethod
    def _plot_spectrogram_with_mask(
        spec: np.ndarray,
        mask: np.ndarray | None,
        patch_size: tuple[int, int],
        grid_size: tuple[int, int],
        invert_mask: bool = False,
        channel_labels: list[str] | None = None,
    ) -> Figure:
        if spec.ndim == 2:
            spec = spec[np.newaxis, ...]
        if spec.ndim != 3:
            raise ValueError(
                f"Expected spectrogram visualization data [C, F, T], got {spec.shape}"
            )

        h_grid, w_grid = grid_size
        patch_h, patch_w = patch_size
        channels, h, w = spec.shape
        if channel_labels is None:
            channel_labels = [
                f"Channel {channel_idx + 1}" for channel_idx in range(channels)
            ]
        if len(channel_labels) != channels:
            raise ValueError(
                "The number of channel labels must match the spectrogram channels: "
                f"{len(channel_labels)} vs {channels}"
            )

        overlay = None
        if mask is not None:
            mask_grid = mask.reshape(h_grid, w_grid)
            if invert_mask:
                mask_grid = ~mask_grid

            overlay = np.zeros((h, w, 4), dtype=np.float32)
            for row in range(h_grid):
                for col in range(w_grid):
                    if mask_grid[row, col]:
                        y_start = row * patch_h
                        y_end = (row + 1) * patch_h
                        x_start = col * patch_w
                        x_end = (col + 1) * patch_w
                        overlay[y_start:y_end, x_start:x_end, 3] = 0.7

        num_columns = min(2, channels)
        num_rows = math.ceil(channels / num_columns)
        fig, axes = plt.subplots(
            num_rows,
            num_columns,
            figsize=(6 * num_columns, 3.5 * num_rows),
            squeeze=False,
        )

        for channel_idx, ax in enumerate(axes.flat):
            if channel_idx >= channels:
                ax.set_visible(False)
                continue

            channel = spec[channel_idx]
            label = channel_labels[channel_idx]
            is_signed = label.startswith(("Real", "Imaginary", "Δ"))
            if is_signed:
                limit = max(float(np.abs(channel).max()), np.finfo(np.float32).eps)
                ax.imshow(
                    channel,
                    origin="lower",
                    aspect="auto",
                    cmap="coolwarm",
                    vmin=-limit,
                    vmax=limit,
                )
            else:
                ax.imshow(channel, origin="lower", aspect="auto", cmap="viridis")

            for row in range(0, h + 1, patch_h):
                ax.axhline(
                    row - 0.5,
                    color="white",
                    linestyle="--",
                    linewidth=0.5,
                    alpha=0.5,
                )
            for col in range(0, w + 1, patch_w):
                ax.axvline(
                    col - 0.5,
                    color="white",
                    linestyle="--",
                    linewidth=0.5,
                    alpha=0.5,
                )

            if overlay is not None:
                ax.imshow(overlay, origin="lower", aspect="auto")

            ax.set_title(label)
            ax.set_xlabel("Time Frames")
            ax.set_ylabel("Frequency Bins")

        fig.suptitle("Spectrogram")
        plt.tight_layout()
        return fig
