from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn


def _compile_training_calls(child: nn.Module) -> None:
    """Compile gradient-enabled training; keep evaluation out of Dynamo's cache."""
    child.compile(dynamic=True)
    compiled_call = child._compiled_call_impl

    def training_call(*args: Any, **kwargs: Any) -> Any:
        if child.training and torch.is_grad_enabled():
            return compiled_call(*args, **kwargs)
        return child._call_impl(*args, **kwargs)

    # Use the same dispatch slot as Module.compile rather than replacing forward.
    # Module.__getstate__ drops this slot, so deepcopy/EMA and serialization cannot
    # retain a closure bound to the original module. _call_impl preserves hooks.
    child._compiled_call_impl = training_call


def compile_named_modules_for_fit(
    module: nn.Module,
    *,
    stage: str | None,
    module_names: Iterable[str],
) -> None:
    """Compile training calls once, with dynamic batch and token dimensions."""
    if stage != "fit" or not bool(module.hparams.get("compile", False)):
        return

    if getattr(module, "_compiled_for_fit", False):
        return

    for module_name in module_names:
        child = getattr(module, module_name)
        # In-place compilation preserves module identity and checkpoint keys.
        # Wrapping the child with torch.compile adds `_orig_mod` to state_dict.
        _compile_training_calls(child)

    module._compiled_for_fit = True
