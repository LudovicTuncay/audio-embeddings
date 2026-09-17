import numpy as np
import pytest
import torch

from src.models.components.masking import MaskingGenerator


@pytest.mark.parametrize("noise_type", sorted(MaskingGenerator.SUPPORTED_NOISE_TYPES))
@pytest.mark.parametrize("ratio", [0.0, 0.5, 0.8, 1.0])
def test_direct_indices_preserve_mask_and_partition_order(
    noise_type: str, ratio: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = MaskingGenerator(mask_ratio=(ratio, ratio), noise_type=noise_type)
    np.random.seed(42)
    torch.manual_seed(42)
    expected_mask = generator(1, grid_size=(3, 7))[0]
    expected_keep = torch.nonzero(~expected_mask).flatten()
    expected_masked = torch.nonzero(expected_mask).flatten()

    def unexpected_nonzero(*args: object, **kwargs: object) -> None:
        raise AssertionError("Direct mask indices must not call torch.nonzero")

    monkeypatch.setattr(torch, "nonzero", unexpected_nonzero)
    np.random.seed(42)
    torch.manual_seed(42)
    mask, keep, masked = generator.generate_with_indices(grid_size=(3, 7))

    assert torch.equal(mask, expected_mask)
    assert torch.equal(keep, expected_keep)
    assert torch.equal(masked, expected_masked)
    assert keep.numel() + masked.numel() == mask.numel()


@pytest.mark.parametrize(
    "noise_type",
    ["white", "blue", "red", "perlin", "clustered"],
)
def test_masking_generator_shape_dtype_device_and_exact_counts(
    noise_type: str,
) -> None:
    torch.manual_seed(0)
    generator = MaskingGenerator(
        input_size=(16, 16),
        patch_size=(4, 4),
        mask_ratio=(0.25, 0.25),
        noise_type=noise_type,
    )

    mask = generator(batch_size=3, device=torch.device("cpu"))

    assert mask.shape == (3, 16)
    assert mask.dtype == torch.bool
    assert mask.device.type == "cpu"
    assert mask.sum(dim=1).tolist() == [4, 4, 4]


@pytest.mark.parametrize("noise_type", ["red", "perlin", "clustered"])
def test_masking_generator_grid_size_override_for_structured_noise(
    noise_type: str,
) -> None:
    torch.manual_seed(0)
    generator = MaskingGenerator(
        input_size=(16, 16),
        patch_size=(4, 4),
        mask_ratio=(0.5, 0.5),
        noise_type=noise_type,
    )

    mask = generator(batch_size=2, grid_size=(2, 3))

    assert mask.shape == (2, 6)
    assert mask.sum(dim=1).tolist() == [3, 3]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"noise_type": "invalid"}, "Unsupported noise_type"),
        ({"mask_ratio": (0.7, 0.2)}, "mask_ratio must satisfy"),
        ({"blue_sigma": -1.0}, "blue_sigma must be >= 0"),
        ({"red_sigma": -1.0}, "red_sigma must be >= 0"),
        ({"perlin_scale": 0}, "perlin_scale must be >= 1"),
        ({"cluster_radius": -1}, "cluster_radius must be >= 0"),
        ({"cluster_keep_prob": 1.5}, "cluster_keep_prob must satisfy"),
        ({"cluster_count": 0}, "cluster_count must be >= 1"),
    ],
)
def test_masking_generator_rejects_invalid_parameters(
    kwargs: dict[str, object], message: str
) -> None:
    init_kwargs = {
        "input_size": (16, 16),
        "patch_size": (4, 4),
        "mask_ratio": (0.25, 0.25),
    }
    init_kwargs.update(kwargs)

    with pytest.raises(ValueError, match=message):
        MaskingGenerator(**init_kwargs)
