import torch

from src.models.components.waveform_masking import TimeInverseSpanMasker
from src.models.components.waveform_masking import compute_mask_indices


def test_compute_mask_indices_returns_bool_matrix() -> None:
    mask = compute_mask_indices(
        shape=(3, 32),
        padding_mask=None,
        mask_prob=0.25,
        mask_length=4,
    )

    assert mask.shape == (3, 32)
    assert mask.dtype == torch.bool
    assert mask.sum().item() > 0


def test_time_inverse_span_masker_shapes_and_balanced_counts() -> None:
    masker = TimeInverseSpanMasker(
        target_masks_per_context=4,
        context_mask_prob=0.5,
        context_mask_length=5,
        target_prob=0.2,
        target_length=4,
        ratio_cutoff=0.05,
    )
    context_mask, target_masks, combined_visible_masks = masker(
        batch_size=3,
        n_tokens=64,
        in_channels=1,
    )

    assert context_mask.shape == (3, 64)
    assert target_masks.shape == (3, 4, 64)
    assert combined_visible_masks.shape == (3, 4, 64)
    assert context_mask.dtype == torch.bool
    assert target_masks.dtype == torch.bool
    assert combined_visible_masks.dtype == torch.bool

    target_counts = target_masks.sum(dim=-1).reshape(-1)
    assert torch.all(target_counts == target_counts[0])
    assert int(target_counts[0].item()) > 0

    context_visible_counts = (~context_mask).sum(dim=-1)
    assert torch.all(context_visible_counts == context_visible_counts[0])
    assert int(context_visible_counts[0].item()) > 0

    any_target = torch.any(target_masks, dim=1)
    assert torch.logical_and(~context_mask, any_target).sum().item() == 0

    expected_combined = torch.logical_xor(context_mask.unsqueeze(1), target_masks)
    assert torch.equal(combined_visible_masks, expected_combined)
