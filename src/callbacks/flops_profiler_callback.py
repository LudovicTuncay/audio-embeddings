from __future__ import annotations

from collections.abc import Callable
from itertools import chain
from typing import Any
from typing import Protocol
from typing import runtime_checkable

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from torch.profiler import ProfilerActivity
from torch.profiler import profile

from src.models.components.rope import RoPEAttention
from src.utils import pylogger


log = pylogger.RankedLogger(__name__, rank_zero_only=True)


@runtime_checkable
class SupportsFlopsProfiling(Protocol):
    def profile_train_loss(self, waveform: torch.Tensor) -> torch.Tensor: ...

    def profile_train_forward_no_mask(self, waveform: torch.Tensor) -> torch.Tensor: ...

    def profile_encoder_only(self, waveform: torch.Tensor) -> torch.Tensor: ...


class FlopsProfilerCallback(Callback):
    SHAPE_WAVEFORM_KEY = "model/shapes/waveform"
    SHAPE_ENCODER_INPUT_KEY = "model/shapes/encoder_input"
    SHAPE_ENCODER_OUTPUT_KEY = "model/shapes/encoder_output"
    SHAPE_PREDICTOR_OUTPUT_KEY = "model/shapes/predictor_output"
    ATTENTION_API_KEY = "model/attention/api"
    ATTENTION_RUNTIME_BACKEND_KEY = "model/attention/runtime_backend"
    ATTENTION_BACKEND_STATE_KEY = "model/attention/backend_state"

    def __init__(
        self,
        duration_seconds: float = 10.0,
        batch_size: int = 1,
        include_backward: bool = True,
        fail_on_error: bool = False,
    ) -> None:
        super().__init__()
        self.duration_seconds = float(duration_seconds)
        self.batch_size = int(batch_size)
        self.include_backward = bool(include_backward)
        self.fail_on_error = bool(fail_on_error)
        self._has_profiled = False

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._has_profiled:
            return

        world_size = int(getattr(trainer, "world_size", 1))
        is_global_zero = bool(getattr(trainer, "is_global_zero", True))
        if world_size > 1:
            if is_global_zero:
                log.warning(
                    "Skipping FLOPs profiling because distributed training is active "
                    f"(world_size={world_size})."
                )
            return

        if not is_global_zero:
            return

        loggers = list(getattr(trainer, "loggers", []) or [])

        try:
            # Profile eagerly: compiled modules would otherwise be compiled (and,
            # with max-autotune, autotuned) for this batch-1 input that training
            # never uses, adding minutes to every cold start.
            with torch.compiler.set_stance("force_eager"):
                hparams = self._collect_flops_hparams(
                    trainer=trainer, pl_module=pl_module
                )
        except Exception as exc:
            if self.fail_on_error:
                raise
            log.warning(
                f"FLOPs profiling failed; continuing without logging. Error: {exc}"
            )
            return

        self._log_flops_summary(hparams)

        for logger in loggers:
            logger.log_hyperparams(hparams)

        self._has_profiled = True

    def _log_flops_summary(self, hparams: dict[str, Any]) -> None:
        train_forward_backward_gflops = (
            float(hparams["model/flops/train_forward_backward"]) / 1e9
        )
        train_forward_only_gflops = (
            float(hparams["model/flops/train_forward_only"]) / 1e9
        )
        train_forward_only_no_mask_gflops = (
            float(hparams["model/flops/train_forward_only_no_mask"]) / 1e9
        )
        inference_gflops = float(hparams["model/flops/inference"]) / 1e9
        duration_seconds = float(hparams["model/flops/input_seconds"])
        sample_rate = int(hparams["model/flops/input_sample_rate"])
        batch_size = int(hparams["model/flops/batch_size"])
        log.info(
            "Model GFLOPs\n"
            f"  train (fwd+bwd): {train_forward_backward_gflops:9.3f} GFLOPs\n"
            f"  train (fwd only): {train_forward_only_gflops:8.3f} GFLOPs\n"
            "  train (fwd only + no mask): "
            f"{train_forward_only_no_mask_gflops:8.3f} GFLOPs\n"
            f"  inference (encoder only): {inference_gflops:8.3f} GFLOPs\n"
            f"  input: {duration_seconds:.1f}s @ {sample_rate} Hz | batch_size: {batch_size}\n"
            "Model Shapes\n"
            f"  waveform: {hparams[self.SHAPE_WAVEFORM_KEY]}\n"
            f"  encoder input: {hparams[self.SHAPE_ENCODER_INPUT_KEY]}\n"
            f"  encoder output: {hparams[self.SHAPE_ENCODER_OUTPUT_KEY]}\n"
            f"  predictor output: {hparams[self.SHAPE_PREDICTOR_OUTPUT_KEY]}\n"
            "Model Attention\n"
            f"  api: {hparams[self.ATTENTION_API_KEY]}\n"
            f"  runtime backend: {hparams[self.ATTENTION_RUNTIME_BACKEND_KEY]}\n"
            f"  backend state: {hparams[self.ATTENTION_BACKEND_STATE_KEY]}"
        )

    def _collect_flops_hparams(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> dict[str, Any]:
        if not isinstance(pl_module, SupportsFlopsProfiling):
            raise TypeError(
                f"Model {type(pl_module).__name__} must implement the FLOPs profiling "
                "interface with `profile_train_loss()` and `profile_encoder_only()`."
            )

        sample_rate = self._resolve_sample_rate(trainer=trainer, pl_module=pl_module)
        waveform = self._build_synthetic_waveform(
            pl_module=pl_module, sample_rate=sample_rate
        )

        train_forward_backward_flops = self._profile_training_flops(
            pl_module=pl_module, waveform=waveform
        )
        train_forward_only_flops = self._profile_forward_only_training_flops(
            pl_module=pl_module,
            waveform=waveform,
        )
        (
            train_forward_only_no_mask_flops,
            model_summary_hparams,
        ) = self._profile_forward_only_no_mask_flops(
            pl_module=pl_module,
            waveform=waveform,
        )
        inference_flops = self._profile_inference_flops(
            pl_module=pl_module,
            waveform=waveform,
        )

        selected_train_flops = (
            train_forward_backward_flops
            if self.include_backward
            else train_forward_only_flops
        )

        return {
            "model/flops/train": selected_train_flops,
            "model/flops/train_forward_backward": train_forward_backward_flops,
            "model/flops/train_forward_only": train_forward_only_flops,
            "model/flops/train_forward_only_no_mask": train_forward_only_no_mask_flops,
            "model/flops/inference": inference_flops,
            "model/flops/input_seconds": self.duration_seconds,
            "model/flops/input_sample_rate": sample_rate,
            "model/flops/batch_size": self.batch_size,
            "model/flops/train_includes_backward": self.include_backward,
            **model_summary_hparams,
        }

    def _build_synthetic_waveform(
        self,
        pl_module: L.LightningModule,
        sample_rate: int,
        source_batch_size: int | None = None,
    ) -> torch.Tensor:
        num_samples = int(round(self.duration_seconds * sample_rate))
        if num_samples <= 0:
            raise ValueError(
                f"duration_seconds and sample_rate produced non-positive sample count: "
                f"{self.duration_seconds=} {sample_rate=}"
            )

        batch_size = (
            self.batch_size if source_batch_size is None else int(source_batch_size)
        )
        section_sampler = getattr(pl_module, "section_sampler", None)
        if section_sampler is not None and bool(
            getattr(section_sampler, "enabled", False)
        ):
            batch_size *= max(1, int(getattr(section_sampler, "num_sections", 1)))
            num_samples = int(getattr(section_sampler, "section_samples", num_samples))

        device = pl_module.device
        dtype = self._resolve_dtype(pl_module)
        return torch.randn(
            batch_size,
            1,
            num_samples,
            device=device,
            dtype=dtype,
        )

    def _profile_training_flops(
        self,
        pl_module: SupportsFlopsProfiling,
        waveform: torch.Tensor,
    ) -> int:
        was_training = pl_module.training
        pl_module.train()
        try:
            if hasattr(pl_module, "zero_grad"):
                pl_module.zero_grad(set_to_none=True)
            flops = self._run_profile(
                fn=lambda: pl_module.profile_train_loss(waveform),
                with_backward=self.include_backward,
                device=waveform.device,
            )
            if hasattr(pl_module, "zero_grad"):
                pl_module.zero_grad(set_to_none=True)
        finally:
            if was_training:
                pl_module.train()
            else:
                pl_module.eval()
        return flops

    def _profile_forward_only_training_flops(
        self,
        pl_module: SupportsFlopsProfiling,
        waveform: torch.Tensor,
    ) -> int:
        was_training = pl_module.training
        pl_module.train()
        try:
            return self._run_profile(
                fn=lambda: pl_module.profile_train_loss(waveform),
                with_backward=False,
                device=waveform.device,
            )
        finally:
            if was_training:
                pl_module.train()
            else:
                pl_module.eval()

    def _profile_forward_only_no_mask_flops(
        self,
        pl_module: SupportsFlopsProfiling,
        waveform: torch.Tensor,
    ) -> tuple[int, dict[str, str]]:
        was_training = pl_module.training
        pl_module.train()
        summary_hparams = self._make_default_summary_hparams(waveform=waveform)
        summary_hparams.update(
            self._collect_attention_hparams(
                pl_module=pl_module,
                device=waveform.device,
            )
        )
        handles = self._register_summary_hooks(
            pl_module=pl_module,
            summary_hparams=summary_hparams,
        )
        try:
            flops = self._run_profile(
                fn=lambda: pl_module.profile_train_forward_no_mask(waveform),
                with_backward=False,
                device=waveform.device,
            )
        finally:
            for handle in handles:
                handle.remove()
            if was_training:
                pl_module.train()
            else:
                pl_module.eval()
        return flops, summary_hparams

    def _profile_inference_flops(
        self,
        pl_module: SupportsFlopsProfiling,
        waveform: torch.Tensor,
    ) -> int:
        was_training = pl_module.training
        pl_module.eval()
        try:
            return self._run_profile(
                fn=lambda: pl_module.profile_encoder_only(waveform),
                with_backward=False,
                device=waveform.device,
            )
        finally:
            if was_training:
                pl_module.train()
            else:
                pl_module.eval()

    def _run_profile(
        self,
        fn: Callable[[], torch.Tensor],
        with_backward: bool,
        device: torch.device,
    ) -> int:
        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        with profile(
            activities=activities,
            record_shapes=True,
            with_flops=True,
        ) as prof:
            if with_backward:
                loss = fn()
                loss.backward()
            else:
                with torch.no_grad():
                    fn()

        total_flops = prof.key_averages().total_average().flops
        return int(total_flops)

    def _make_default_summary_hparams(
        self,
        waveform: torch.Tensor,
    ) -> dict[str, str]:
        return {
            self.SHAPE_WAVEFORM_KEY: self._format_shape_with_axes(
                tensor=waveform,
                axes=("B", "C", "T"),
            ),
            self.SHAPE_ENCODER_INPUT_KEY: "N/A",
            self.SHAPE_ENCODER_OUTPUT_KEY: "N/A",
            self.SHAPE_PREDICTOR_OUTPUT_KEY: "N/A",
        }

    def _register_summary_hooks(
        self,
        pl_module: L.LightningModule,
        summary_hparams: dict[str, str],
    ) -> list[Any]:
        handles: list[Any] = []

        encoder_module = self._resolve_encoder_module(pl_module)
        if encoder_module is not None:
            handles.append(
                encoder_module.register_forward_pre_hook(
                    self._build_forward_pre_hook(
                        summary_hparams=summary_hparams,
                        key=self.SHAPE_ENCODER_INPUT_KEY,
                    )
                )
            )
            handles.append(
                encoder_module.register_forward_hook(
                    self._build_forward_hook(
                        summary_hparams=summary_hparams,
                        key=self.SHAPE_ENCODER_OUTPUT_KEY,
                    )
                )
            )

        predictor_module = self._resolve_predictor_module(pl_module)
        if predictor_module is not None:
            handles.append(
                predictor_module.register_forward_hook(
                    self._build_forward_hook(
                        summary_hparams=summary_hparams,
                        key=self.SHAPE_PREDICTOR_OUTPUT_KEY,
                    )
                )
            )

        return handles

    def _build_forward_pre_hook(
        self,
        summary_hparams: dict[str, str],
        key: str,
    ) -> Callable[[torch.nn.Module, tuple[Any, ...]], None]:
        def _hook(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            del module
            tensor = self._extract_tensor(args)
            if tensor is not None:
                summary_hparams[key] = self._format_shape_with_axes(tensor=tensor)

        return _hook

    def _build_forward_hook(
        self,
        summary_hparams: dict[str, str],
        key: str,
    ) -> Callable[[torch.nn.Module, tuple[Any, ...], Any], None]:
        def _hook(
            module: torch.nn.Module,
            args: tuple[Any, ...],
            output: Any,
        ) -> None:
            del module, args
            tensor = self._extract_tensor(output)
            if tensor is not None:
                summary_hparams[key] = self._format_shape_with_axes(tensor=tensor)

        return _hook

    def _collect_attention_hparams(
        self,
        pl_module: L.LightningModule,
        device: torch.device,
    ) -> dict[str, str]:
        uses_sdpa = any(
            isinstance(module, RoPEAttention) for module in pl_module.modules()
        )
        if not uses_sdpa:
            return {
                self.ATTENTION_API_KEY: "unknown",
                self.ATTENTION_RUNTIME_BACKEND_KEY: "unknown",
                self.ATTENTION_BACKEND_STATE_KEY: (
                    "No RoPEAttention module detected for attention summary"
                ),
            }

        if device.type != "cuda":
            return {
                self.ATTENTION_API_KEY: (
                    "torch.nn.functional.scaled_dot_product_attention"
                ),
                self.ATTENTION_RUNTIME_BACKEND_KEY: f"{device.type}_sdpa",
                self.ATTENTION_BACKEND_STATE_KEY: (
                    f"device={device.type}; CUDA SDP backend selection not applicable"
                ),
            }

        backend_state_parts: list[str] = []
        cuda_backends = getattr(torch.backends, "cuda", None)
        if cuda_backends is not None:
            for name in (
                "flash_sdp_enabled",
                "mem_efficient_sdp_enabled",
                "math_sdp_enabled",
                "cudnn_sdp_enabled",
                "is_flash_attention_available",
            ):
                value = self._resolve_backend_attr(cuda_backends, name)
                if value is not None:
                    backend_state_parts.append(f"{name}={value}")

        if not backend_state_parts:
            backend_state_parts.append("CUDA SDP backend state unavailable")

        return {
            self.ATTENTION_API_KEY: (
                "torch.nn.functional.scaled_dot_product_attention"
            ),
            self.ATTENTION_RUNTIME_BACKEND_KEY: "cuda_sdpa",
            self.ATTENTION_BACKEND_STATE_KEY: ", ".join(backend_state_parts),
        }

    @staticmethod
    def _resolve_encoder_module(pl_module: L.LightningModule) -> torch.nn.Module | None:
        if isinstance(getattr(pl_module, "student", None), torch.nn.Module):
            return getattr(pl_module, "student")
        if isinstance(getattr(pl_module, "encoder", None), torch.nn.Module):
            return getattr(pl_module, "encoder")
        return None

    @staticmethod
    def _resolve_predictor_module(
        pl_module: L.LightningModule,
    ) -> torch.nn.Module | None:
        predictor = getattr(pl_module, "predictor", None)
        if isinstance(predictor, torch.nn.Module):
            return predictor
        return None

    @classmethod
    def _extract_shape(cls, value: Any) -> str | None:
        tensor = cls._extract_tensor(value)
        if tensor is None:
            return None
        return cls._format_shape_with_axes(tensor=tensor)

    @classmethod
    def _extract_tensor(cls, value: Any) -> torch.Tensor | None:
        if torch.is_tensor(value):
            return value
        if isinstance(value, (list, tuple)):
            for item in value:
                tensor = cls._extract_tensor(item)
                if tensor is not None:
                    return tensor
        if isinstance(value, dict):
            for item in value.values():
                tensor = cls._extract_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    @staticmethod
    def _format_shape(tensor: torch.Tensor) -> str:
        return str(tuple(int(dim) for dim in tensor.shape))

    @staticmethod
    def _tensor_bytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel() * tensor.element_size())

    @classmethod
    def _format_shape_with_axes(
        cls,
        tensor: torch.Tensor,
        axes: tuple[str, ...] | None = None,
    ) -> str:
        shape = cls._format_shape(tensor)
        labels = axes if axes is not None else cls._default_axis_labels(tensor.ndim)
        return f"{shape} ({', '.join(labels)})"

    @staticmethod
    def _default_axis_labels(ndim: int) -> tuple[str, ...]:
        if ndim == 2:
            return ("B", "D")
        if ndim == 3:
            return ("B", "N", "D")
        if ndim == 4:
            return ("B", "C", "F", "T")
        return tuple(f"dim{i}" for i in range(ndim))

    @staticmethod
    def _resolve_backend_attr(obj: Any, name: str) -> Any:
        value = getattr(obj, name, None)
        if value is None:
            return None
        if callable(value):
            try:
                return value()
            except TypeError:
                return None
        return value

    @staticmethod
    def _format_bytes(value: float | int) -> str:
        num_bytes = float(value)
        units = ("B", "KiB", "MiB", "GiB", "TiB")
        unit_idx = 0
        while num_bytes >= 1024.0 and unit_idx < len(units) - 1:
            num_bytes /= 1024.0
            unit_idx += 1
        return f"{num_bytes:.2f} {units[unit_idx]}"

    @staticmethod
    def _resolve_dtype(pl_module: L.LightningModule) -> torch.dtype:
        for tensor in chain(pl_module.parameters(), pl_module.buffers()):
            return tensor.dtype
        return torch.float32

    @staticmethod
    def _resolve_sample_rate(
        trainer: L.Trainer,
        pl_module: L.LightningModule,
    ) -> int:
        section_sampler = getattr(pl_module, "section_sampler", None)
        sample_rate = getattr(section_sampler, "sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)

        spectrogram = getattr(pl_module, "spectrogram", None)
        mel_spec = getattr(spectrogram, "mel_spec", None)
        sample_rate = getattr(mel_spec, "sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)

        datamodule = getattr(trainer, "datamodule", None)
        sample_rate = getattr(datamodule, "target_sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)

        hparams = getattr(datamodule, "hparams", None)
        sample_rate = getattr(hparams, "target_sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)
        if isinstance(hparams, dict) and "target_sample_rate" in hparams:
            return int(hparams["target_sample_rate"])

        raise ValueError("Unable to resolve input sample rate for FLOPs profiling.")
