from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch.optim._muon import _adjust_lr
from torch.optim._muon import _zeropower_via_newtonschulz
from torch.optim._muon import muon as _muon_update
from torch.optim.optimizer import _to_scalar

# Set on an nn.Linear whose weight stacks several matrices along its rows (the
# fused QKV projection); Muon then orthogonalizes each row block separately.
MUON_ROW_SPLITS_ATTR = "muon_row_splits"


@torch.no_grad()
def align_adamw_state_layout(optimizer: torch.optim.Optimizer) -> None:
    """Match restored convolution moments to parameter storage for fused AdamW.

    Optimizer.load_state_dict restores dtype/device, but not memory format.
    This permits resuming across NCHW/channels-last training configurations.
    """
    for parameter, state in optimizer.state.items():
        if parameter.ndim != 4:
            continue
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if (
                isinstance(value, torch.Tensor)
                and value.shape == parameter.shape
                and value.stride() != parameter.stride()
            ):
                state[key] = torch.empty_like(
                    parameter,
                    dtype=value.dtype,
                    device=value.device,
                    memory_format=torch.preserve_format,
                ).copy_(value)


def _config_to_kwargs(config: Mapping[str, Any] | DictConfig | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, DictConfig):
        resolved = OmegaConf.to_container(config, resolve=True)
        if not isinstance(resolved, dict):
            msg = f"Expected optimizer config to resolve to a dict, got {type(resolved)!r}"
            raise TypeError(msg)
        return resolved
    return dict(config)


def _inherit_optimizer_defaults(
    target_kwargs: dict[str, Any],
    base_kwargs: Mapping[str, Any],
    *,
    keys: tuple[str, ...] = ("lr", "weight_decay"),
) -> dict[str, Any]:
    merged_kwargs = dict(target_kwargs)
    for key in keys:
        if key not in merged_kwargs and key in base_kwargs:
            merged_kwargs[key] = base_kwargs[key]
    return merged_kwargs


def _trainable_params(
    params: Iterable[torch.nn.Parameter],
) -> list[torch.nn.Parameter]:
    return [param for param in params if param.requires_grad]


def _is_norm_module(module: nn.Module | None) -> bool:
    norm_types: list[type[nn.Module]] = [
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    ]
    rms_norm = getattr(nn, "RMSNorm", None)
    if rms_norm is not None:
        norm_types.append(rms_norm)
    return isinstance(module, tuple(norm_types))


def _is_excluded_module(module_name: str, excluded_module_names: set[str]) -> bool:
    return any(
        module_name == excluded_name or module_name.startswith(f"{excluded_name}.")
        for excluded_name in excluded_module_names
    )


def _partition_muon_params(
    module: nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    named_modules = dict(module.named_modules())
    excluded_module_names = set(getattr(module, "muon_excluded_module_names", ()))

    muon_params: list[torch.nn.Parameter] = []
    fallback_params: list[torch.nn.Parameter] = []

    for full_name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue

        owner_name, _, param_name = full_name.rpartition(".")
        owner = named_modules.get(owner_name, module if not owner_name else None)

        is_muon_eligible = (
            parameter.ndim == 2
            and param_name == "weight"
            and isinstance(owner, nn.Linear)
            and not isinstance(owner, nn.Embedding)
            and not _is_norm_module(owner)
            and not _is_excluded_module(owner_name, excluded_module_names)
        )

        if is_muon_eligible:
            muon_params.append(parameter)
        else:
            fallback_params.append(parameter)

    return muon_params, fallback_params


def _muon_row_splits(
    module: nn.Module, muon_params: Iterable[torch.nn.Parameter]
) -> dict[torch.nn.Parameter, int]:
    """Row-block counts of the Muon weights whose Linear sets ``muon_row_splits``."""
    selected = {id(parameter) for parameter in muon_params}
    row_splits: dict[torch.nn.Parameter, int] = {}
    for submodule in module.modules():
        splits = getattr(submodule, MUON_ROW_SPLITS_ATTR, None)
        if not isinstance(submodule, nn.Linear) or splits is None:
            continue
        if id(submodule.weight) in selected and int(splits) > 1:
            row_splits[submodule.weight] = int(splits)
    return row_splits


def _batched_newtonschulz(
    updates: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """``_zeropower_via_newtonschulz`` for a stack [N, rows, cols] of matrices.

    Same BF16 steps, with each matrix normalized by its own Frobenius norm, so
    one batched matmul replaces N small ones.
    """
    a, b, c = ns_coefficients
    ortho = updates.bfloat16()
    transposed = ortho.size(-2) > ortho.size(-1)
    if transposed:
        ortho = ortho.mT
    ortho = ortho / ortho.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(ns_steps):
        gram = ortho @ ortho.mT
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.baddbmm(ortho, gram_update, ortho, beta=a)
    return ortho.mT if transposed else ortho


def _muon_shape_update(
    grads: list[torch.Tensor],
    momentum_bufs: list[torch.Tensor],
    block_shape: tuple[int, int],
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """Momentum and orthogonalized update of weights sharing one block shape.

    Updates the momentum buffers in place and returns the FP32 values of the
    BF16 updates as one contiguous [blocks, rows, cols] stack in weight layout.
    Compiled, the momentum, Nesterov, stacking and BF16 cast become one pass.
    """
    torch._foreach_lerp_(momentum_bufs, grads, 1 - momentum)
    updates = (
        torch._foreach_lerp(grads, momentum_bufs, momentum)
        if nesterov
        else momentum_bufs
    )
    stacked = torch.cat([update.reshape(-1, *block_shape) for update in updates])
    ortho = _batched_newtonschulz(stacked, ns_coefficients, ns_steps, eps)
    return ortho.to(torch.float32, memory_format=torch.contiguous_format)


_compiled_muon_shape_update = None


def _get_muon_shape_update(compile_update: bool):
    global _compiled_muon_shape_update
    if not compile_update:
        return _muon_shape_update
    if _compiled_muon_shape_update is None:
        _compiled_muon_shape_update = torch.compile(
            _muon_shape_update, fullgraph=True, dynamic=False
        )
    return _compiled_muon_shape_update


class RowSplitMuon(torch.optim.Muon):
    """``torch.optim.Muon`` that orthogonalizes stacked row blocks separately.

    A fused QKV weight [3 * d, d] is three matrices: its gradient is the stacked
    Q, K and V gradients, so orthogonalizing each [d, d] block (and scaling the
    step by the block shape) gives the update separate Q, K and V Linears would
    get. Momentum and weight decay are elementwise and unchanged. The splits are
    not stored in the state dict, whose layout matches ``torch.optim.Muon``.

    With ``fused`` (the default), the step updates weights with multi-tensor
    ops and orthogonalizes all matrices of one block shape in one batched
    Newton-Schulz, instead of a Python loop launching small kernels per matrix
    (about 2,000 launches per step for ViT-B). ``compile_update`` compiles the
    momentum, stacking and Newton-Schulz of each shape into fused kernels. The
    values match the per-matrix step up to BF16 rounding. Without ``fused``,
    weights without splits go through PyTorch's own update, so with no splits
    this optimizer is ``torch.optim.Muon``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        row_splits: Mapping[torch.nn.Parameter, int] | None = None,
        fused: bool = True,
        compile_update: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, **kwargs)
        self.fused = fused
        self.compile_update = compile_update
        self._row_splits: dict[int, int] = {}
        for parameter, splits in (row_splits or {}).items():
            if splits < 1 or parameter.shape[0] % splits:
                raise ValueError(
                    f"Cannot split {tuple(parameter.shape)} rows into {splits} blocks"
                )
            if splits > 1:
                self._row_splits[id(parameter)] = int(splits)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        if not self._row_splits and not self.fused:
            return super().step(closure=closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            momentum_bufs: list[torch.Tensor] = []
            has_complex = self._init_group(group, params, grads, momentum_bufs)
            if self.fused:
                if params:
                    self._fused_group_step(group, params, grads, momentum_bufs)
                continue

            whole = [i for i, p in enumerate(params) if id(p) not in self._row_splits]
            if whole:
                _muon_update(
                    [params[i] for i in whole],
                    [grads[i] for i in whole],
                    [momentum_bufs[i] for i in whole],
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    momentum=group["momentum"],
                    nesterov=group["nesterov"],
                    ns_coefficients=group["ns_coefficients"],
                    eps=group["eps"],
                    ns_steps=group["ns_steps"],
                    adjust_lr_fn=group["adjust_lr_fn"],
                    has_complex=has_complex,
                )

            lr = _to_scalar(group["lr"])
            momentum = group["momentum"]
            for param, grad, buf in zip(params, grads, momentum_bufs):
                splits = self._row_splits.get(id(param))
                if splits is None:
                    continue
                # Same steps as torch.optim._muon._single_tensor_muon, per block.
                buf.lerp_(grad, 1 - momentum)
                update = grad.lerp(buf, momentum) if group["nesterov"] else buf
                blocks = update.reshape(splits, -1, update.shape[1]).unbind(0)
                update = torch.cat(
                    [
                        _zeropower_via_newtonschulz(
                            block,
                            group["ns_coefficients"],
                            group["ns_steps"],
                            group["eps"],
                        )
                        for block in blocks
                    ]
                )
                adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], blocks[0].shape)
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update, alpha=-adjusted_lr)
        return loss

    def _fused_group_step(
        self,
        group: Mapping[str, Any],
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        momentum_bufs: list[torch.Tensor],
    ) -> None:
        """The per-matrix steps of ``torch.optim._muon._single_tensor_muon``,
        batched over matrices of the same (block) shape."""
        lr = _to_scalar(group["lr"])

        # Block shape -> (params, grads, momentum buffers, blocks per param).
        by_shape: dict[tuple[int, int], tuple[list, list, list, list[int]]] = {}
        for param, grad, buf in zip(params, grads, momentum_bufs):
            splits = self._row_splits.get(id(param), 1)
            shape = (param.shape[0] // splits, param.shape[1])
            members = by_shape.setdefault(shape, ([], [], [], []))
            for member, value in zip(members, (param, grad, buf, splits)):
                member.append(value)

        torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        # Compiled for GPU training only; CPU steps (tests) stay eager.
        shape_update = _get_muon_shape_update(self.compile_update and params[0].is_cuda)
        for shape, (shape_params, shape_grads, bufs, splits) in by_shape.items():
            # FP32 values of the BF16 updates: adding them equals adding the
            # BF16 tensors, and keeps the multi-tensor add on its fast path.
            ortho = shape_update(
                shape_grads,
                bufs,
                shape,
                group["momentum"],
                group["nesterov"],
                group["ns_coefficients"],
                group["ns_steps"],
                group["eps"],
            )
            ortho_updates = [
                blocks.reshape(param.shape)
                for param, blocks in zip(shape_params, ortho.split(splits))
            ]
            torch._foreach_add_(
                shape_params,
                ortho_updates,
                alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape),
            )


class HybridMuonAdamW(torch.optim.Optimizer):
    """Wrap Muon and AdamW so Lightning can treat them as one optimizer."""

    def __init__(
        self,
        *,
        muon_optimizer: torch.optim.Optimizer | None,
        fallback_optimizer: torch.optim.Optimizer | None,
    ) -> None:
        if muon_optimizer is None and fallback_optimizer is None:
            raise ValueError("HybridMuonAdamW requires at least one inner optimizer")

        self.muon_optimizer = muon_optimizer
        self.fallback_optimizer = fallback_optimizer

        shared_param_groups: list[dict[str, Any]] = []
        if self.muon_optimizer is not None:
            shared_param_groups.extend(self.muon_optimizer.param_groups)
        if self.fallback_optimizer is not None:
            shared_param_groups.extend(self.fallback_optimizer.param_groups)

        super().__init__(shared_param_groups, defaults={})
        self.param_groups = shared_param_groups

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if self.muon_optimizer is not None:
            loss = self.muon_optimizer.step(closure=closure)
            closure = None
        if self.fallback_optimizer is not None:
            fallback_loss = self.fallback_optimizer.step(closure=closure)
            if loss is None:
                loss = fallback_loss
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        if self.muon_optimizer is not None:
            self.muon_optimizer.zero_grad(set_to_none=set_to_none)
        if self.fallback_optimizer is not None:
            self.fallback_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return {
            "muon_optimizer": (
                None
                if self.muon_optimizer is None
                else self.muon_optimizer.state_dict()
            ),
            "fallback_optimizer": (
                None
                if self.fallback_optimizer is None
                else self.fallback_optimizer.state_dict()
            ),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:  # type: ignore[override]
        muon_state = state_dict.get("muon_optimizer")
        fallback_state = state_dict.get("fallback_optimizer")

        if self.muon_optimizer is not None and muon_state is not None:
            self.muon_optimizer.load_state_dict(muon_state)
        if self.fallback_optimizer is not None and fallback_state is not None:
            self.fallback_optimizer.load_state_dict(fallback_state)

        shared_param_groups: list[dict[str, Any]] = []
        if self.muon_optimizer is not None:
            shared_param_groups.extend(self.muon_optimizer.param_groups)
        if self.fallback_optimizer is not None:
            shared_param_groups.extend(self.fallback_optimizer.param_groups)
        self.param_groups = shared_param_groups


def build_optimizer(
    *,
    name: str,
    module: nn.Module | None = None,
    params: Iterable[torch.nn.Parameter] | None = None,
    adamw: Mapping[str, Any] | DictConfig | None = None,
    muon: Mapping[str, Any] | DictConfig | None = None,
    fallback: Mapping[str, Any] | DictConfig | None = None,
    split_qkv: bool = True,
    **legacy_kwargs: Any,
) -> torch.optim.Optimizer:
    """Build AdamW, or Muon for hidden Linear weights with AdamW for the rest.

    With ``split_qkv`` (the default), Muon orthogonalizes the Q, K and V blocks
    of fused projections separately; ``False`` restores whole-matrix updates.
    """
    del legacy_kwargs
    optimizer_name = name.lower()
    adamw_kwargs = _config_to_kwargs(adamw)
    muon_kwargs = _inherit_optimizer_defaults(_config_to_kwargs(muon), adamw_kwargs)
    fallback_kwargs = _inherit_optimizer_defaults(
        _config_to_kwargs(fallback), adamw_kwargs
    )

    if optimizer_name == "adamw":
        if module is not None:
            optimizer_params = _trainable_params(module.parameters())
        elif params is not None:
            optimizer_params = _trainable_params(params)
        else:
            raise ValueError("AdamW optimizer requires either `module` or `params`")
        return torch.optim.AdamW(optimizer_params, **adamw_kwargs)

    if optimizer_name != "muon":
        raise ValueError(f"Unsupported optimizer name: {name}")

    if module is None:
        raise ValueError("Muon optimizer requires `module` for parameter routing")

    muon_params, fallback_params = _partition_muon_params(module)

    muon_optimizer = None
    if muon_params:
        row_splits = _muon_row_splits(module, muon_params) if split_qkv else None
        muon_optimizer = RowSplitMuon(muon_params, row_splits=row_splits, **muon_kwargs)

    fallback_optimizer = None
    if fallback_params:
        fallback_optimizer = torch.optim.AdamW(fallback_params, **fallback_kwargs)

    if muon_optimizer is None:
        return fallback_optimizer  # type: ignore[return-value]
    if fallback_optimizer is None:
        return muon_optimizer

    return HybridMuonAdamW(
        muon_optimizer=muon_optimizer,
        fallback_optimizer=fallback_optimizer,
    )
