from __future__ import annotations

import hashlib
import re


def slugify_experiment_name(value: str, max_length: int = 120) -> str:
    normalized = re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower())
    normalized = re.sub(r"[-_.]{2,}", "-", normalized).strip("-_.")
    if not normalized:
        raise ValueError("Experiment name does not contain filename-safe characters")
    if len(normalized) <= max_length:
        return normalized
    suffix = hashlib.sha256(value.encode()).hexdigest()[:8]
    return f"{normalized[: max_length - 10].rstrip('-_.')}--{suffix}"


def build_result_identity(
    *,
    experiment_name: str,
    checkpoint_step: int | None,
    checkpoint_sha256: str,
    extraction_preset: str,
) -> str:
    if len(checkpoint_sha256) < 8:
        raise ValueError("checkpoint_sha256 must contain at least eight characters")
    experiment_slug = slugify_experiment_name(experiment_name)
    checkpoint_id = (
        f"step-{checkpoint_step}-{checkpoint_sha256[:8]}"
        if checkpoint_step is not None
        else f"sha-{checkpoint_sha256[:8]}"
    )
    preset_slug = slugify_experiment_name(extraction_preset, max_length=64)
    return f"{experiment_slug}__{checkpoint_id}__{preset_slug}"
