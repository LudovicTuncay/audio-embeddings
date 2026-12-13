from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn


def _compile_training_calls(child: nn.Module, options: dict[str, Any]) -> None:
    """Compile gradient-enabled training; keep evaluation out of Dynamo's cache."""
    child.compile(**options)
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
    """Compile training calls once, preserving eager evaluation and state keys."""
    if stage != "fit" or not bool(module.hparams.get("compile", False)):
        return

    if getattr(module, "_compiled_for_fit", False):
        return

    options = dict(module.hparams.get("compile_options") or {})
    options.setdefault("dynamic", True)
    if options["dynamic"] == "auto":
        masking = getattr(module, "mask_generator", None)
        ratio = getattr(masking, "mask_ratio", None)
        options["dynamic"] = ratio is None or ratio[0] != ratio[1]
    if options["dynamic"] is not None and not isinstance(options["dynamic"], bool):
        raise ValueError("compile_options.dynamic must be true, false, null, or 'auto'")

    for module_name in module_names:
        child = module.get_submodule(module_name)
        # A ModuleList (e.g. `encoder.blocks`) compiles block by block: identical
        # blocks reuse one compiled graph, and the container stays eager.
        children = list(child) if isinstance(child, nn.ModuleList) else [child]
        for target in children:
            # In-place compilation preserves module identity and checkpoint keys.
            # Wrapping the child with torch.compile adds `_orig_mod` to state_dict.
            _compile_training_calls(target, options)

    module._compiled_for_fit = True
