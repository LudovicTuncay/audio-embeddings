from typing import Any

import torch


def init_codebook_usage(module: Any, vocab_size: int) -> None:
    module.register_buffer(
        "_val_codebook_counts",
        torch.zeros(int(vocab_size), dtype=torch.long),
        persistent=False,
    )


def reset_validation_codebook_usage(module: Any) -> None:
    module._val_codebook_counts.zero_()


def update_validation_codebook_usage(module: Any, targets: torch.Tensor) -> None:
    flat_targets = (
        targets.detach()
        .reshape(-1)
        .to(
            device=module._val_codebook_counts.device,
            dtype=torch.long,
        )
    )
    if flat_targets.numel() == 0:
        return

    counts = torch.bincount(flat_targets, minlength=module.vocab_size)
    module._val_codebook_counts.add_(counts[: module.vocab_size])


def log_validation_codebook_usage(module: Any, stage: str = "val") -> None:
    counts = module._val_codebook_counts.detach().clone()
    counts = _sync_counts_across_ranks(counts)

    total = counts.sum()
    if total.item() <= 0:
        return

    trainer = _get_trainer(module)
    if trainer is not None and getattr(trainer, "sanity_checking", False):
        return

    used = (counts > 0).sum()
    frequencies = counts.float() / total.float()
    metrics = _compute_codebook_usage_metrics(
        counts=counts,
        frequencies=frequencies,
        used=used,
        total=total,
    )
    for name, value in metrics.items():
        module.log(
            f"{stage}/{name}",
            value,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
        )


def _compute_codebook_usage_metrics(
    *,
    counts: torch.Tensor,
    frequencies: torch.Tensor,
    used: torch.Tensor,
    total: torch.Tensor,
) -> dict[str, torch.Tensor]:
    vocab_size = counts.numel()
    vocab_size_tensor = counts.new_tensor(float(vocab_size), dtype=torch.float32)
    used_float = used.float()
    total_float = total.float()
    nonzero_frequencies = frequencies[frequencies > 0]

    entropy = -(nonzero_frequencies * nonzero_frequencies.log()).sum()
    perplexity = entropy.exp()
    log_vocab_size = vocab_size_tensor.log()
    if vocab_size > 1:
        normalized_entropy = entropy / log_vocab_size
        kl_to_uniform = log_vocab_size - entropy
    else:
        normalized_entropy = entropy.new_tensor(1.0)
        kl_to_uniform = entropy.new_tensor(0.0)

    sorted_frequencies, _ = torch.sort(frequencies, descending=True)
    top10_count = min(10, vocab_size)

    return {
        "codebook_utilization": used_float / vocab_size_tensor,
        "codebook_dead_code_fraction": 1.0 - (used_float / vocab_size_tensor),
        "codebook_perplexity": perplexity,
        "codebook_normalized_entropy_utilization": perplexity / vocab_size_tensor,
        "codebook_normalized_entropy": normalized_entropy,
        "codebook_kl_to_uniform": kl_to_uniform,
        "codebook_top1_usage": sorted_frequencies[0],
        "codebook_top10_usage": sorted_frequencies[:top10_count].sum(),
        "codebook_gini_coefficient": _gini_coefficient(frequencies),
        "codebook_used_words": used_float,
        "codebook_total_assignments": total_float,
    }


def _sync_counts_across_ranks(counts: torch.Tensor) -> torch.Tensor:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return counts
    synced = counts.clone()
    torch.distributed.all_reduce(synced, op=torch.distributed.ReduceOp.SUM)
    return synced


def _get_trainer(module: Any) -> Any | None:
    try:
        return getattr(module, "trainer", None)
    except RuntimeError:
        return None


def _gini_coefficient(frequencies: torch.Tensor) -> torch.Tensor:
    if frequencies.numel() <= 1:
        return frequencies.new_tensor(0.0)

    sorted_frequencies, _ = torch.sort(frequencies)
    ranks = torch.arange(
        1,
        sorted_frequencies.numel() + 1,
        device=frequencies.device,
        dtype=frequencies.dtype,
    )
    n = frequencies.new_tensor(float(frequencies.numel()))
    return ((2 * ranks - n - 1) * sorted_frequencies).sum() / n
