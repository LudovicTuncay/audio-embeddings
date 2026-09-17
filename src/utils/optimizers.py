from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from omegaconf import OmegaConf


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
    **legacy_kwargs: Any,
) -> torch.optim.Optimizer:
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
        muon_optimizer = torch.optim.Muon(muon_params, **muon_kwargs)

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
