from __future__ import annotations

import math
from typing import Optional
from typing import Tuple

import numpy as np
import torch


class MaskingGenerator:
    """
    Generates structured masks for the input patch grid.

    Args:
        input_size: Input image size (H, W).
        patch_size: Patch size (H, W).
        mask_ratio: Range of mask ratio (min, max).
        noise_type: Structured noise family used to rank masked locations.
    """

    SUPPORTED_NOISE_TYPES = {
        "white",
        "blue",
        "red",
        "perlin",
        "clustered",
    }

    def __init__(
        self,
        input_size: Tuple[int, int] = (128, 256),
        patch_size: Tuple[int, int] = (16, 16),
        mask_ratio: Tuple[float, float] = (0.4, 0.6),
        noise_type: str = "white",
        blue_sigma: float = 1.5,
        red_sigma: float = 2.5,
        perlin_scale: int = 4,
        cluster_radius: int = 1,
        cluster_keep_prob: float = 0.7,
        cluster_count: Optional[int] = None,
        cluster_wrap: bool = True,
    ) -> None:
        self.height, self.width = input_size
        self.patch_h, self.patch_w = patch_size
        self.num_patches_h = self.height // self.patch_h
        self.num_patches_w = self.width // self.patch_w
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.mask_ratio = mask_ratio
        self.noise_type = noise_type.lower()
        self.blue_sigma = blue_sigma
        self.red_sigma = red_sigma
        self.perlin_scale = perlin_scale
        self.cluster_radius = cluster_radius
        self.cluster_keep_prob = cluster_keep_prob
        self.cluster_count = cluster_count
        self.cluster_wrap = cluster_wrap

        self._validate_params()

    def _validate_params(self) -> None:
        min_ratio, max_ratio = self.mask_ratio
        if not 0.0 <= min_ratio <= max_ratio <= 1.0:
            raise ValueError(
                f"mask_ratio must satisfy 0 <= min <= max <= 1, got {self.mask_ratio}"
            )
        if self.noise_type not in self.SUPPORTED_NOISE_TYPES:
            supported = ", ".join(sorted(self.SUPPORTED_NOISE_TYPES))
            raise ValueError(
                f"Unsupported noise_type={self.noise_type!r}. Supported values: "
                f"{supported}"
            )
        if self.blue_sigma < 0.0:
            raise ValueError(f"blue_sigma must be >= 0, got {self.blue_sigma}")
        if self.red_sigma < 0.0:
            raise ValueError(f"red_sigma must be >= 0, got {self.red_sigma}")
        if self.perlin_scale < 1:
            raise ValueError(f"perlin_scale must be >= 1, got {self.perlin_scale}")
        if self.cluster_radius < 0:
            raise ValueError(f"cluster_radius must be >= 0, got {self.cluster_radius}")
        if not 0.0 <= self.cluster_keep_prob <= 1.0:
            raise ValueError(
                "cluster_keep_prob must satisfy 0 <= p <= 1, got "
                f"{self.cluster_keep_prob}"
            )
        if self.cluster_count is not None and self.cluster_count < 1:
            raise ValueError(
                f"cluster_count must be >= 1 when set, got {self.cluster_count}"
            )

    def __call__(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        grid_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Generate masks for a batch.

        Args:
            batch_size: Batch size.
            device: Device to place the masks on.
            grid_size: Grid size (H, W) if different from init.

        Returns:
            Masks [B, N] (boolean, True=masked).
        """
        masks = []
        for _ in range(batch_size):
            mask = self._generate_mask(grid_size=grid_size, device=device)
            masks.append(mask)

        return torch.stack(masks)

    def _resolve_grid_size(
        self, grid_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[int, int]:
        if grid_size is not None:
            return grid_size
        return self.num_patches_h, self.num_patches_w

    def _generate_mask(
        self,
        grid_size: Optional[Tuple[int, int]] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        mask, _ = self._sample_mask(grid_size=grid_size, device=device)
        return mask

    def generate_with_indices(
        self,
        device: torch.device = torch.device("cpu"),
        grid_size: Optional[Tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return one mask [N] and ascending visible/masked indices.

        The selected count is known on the host. Fixed-size sorting avoids the
        CUDA synchronization required to recover indices with ``nonzero``.
        Callers can expand this shared mask across their batch.
        """
        mask, mask_indices = self._sample_mask(grid_size=grid_size, device=device)
        num_keep = mask.numel() - mask_indices.numel()
        positions = torch.arange(mask.numel(), device=device)
        keep_indices = (
            positions.masked_fill(mask, mask.numel()).sort().values[:num_keep]
        )
        return mask, keep_indices, mask_indices.sort().values

    def _sample_mask(
        self,
        grid_size: Optional[Tuple[int, int]],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a mask while retaining the indices already selected by topk."""
        num_patches_h, num_patches_w = self._resolve_grid_size(grid_size)
        num_patches = num_patches_h * num_patches_w

        sampled_ratio = float(np.random.uniform(*self.mask_ratio))
        target_masked = int(round(num_patches * sampled_ratio))
        target_masked = max(0, min(num_patches, target_masked))

        if target_masked == 0:
            return (
                torch.zeros(num_patches, dtype=torch.bool, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        if target_masked == num_patches:
            return (
                torch.ones(num_patches, dtype=torch.bool, device=device),
                torch.arange(num_patches, device=device),
            )

        effective_ratio = float(target_masked / num_patches)
        scores = self._generate_score_field(
            height=num_patches_h,
            width=num_patches_w,
            mask_ratio=effective_ratio,
            device=device,
        )

        flat_scores = scores.reshape(-1)
        flat_scores = flat_scores + torch.rand_like(flat_scores) * 1e-6
        mask_indices = torch.topk(flat_scores, k=target_masked, largest=True).indices

        mask = torch.zeros(num_patches, dtype=torch.bool, device=device)
        # index_fill_ takes a host scalar; `mask[idx] = True` copies a CPU tensor
        # to the device and synchronizes the stream every step.
        mask.index_fill_(0, mask_indices, True)
        return mask, mask_indices

    def _generate_score_field(
        self,
        height: int,
        width: int,
        mask_ratio: float,
        device: torch.device,
    ) -> torch.Tensor:
        if self.noise_type == "white":
            return torch.rand(height, width, device=device)
        if self.noise_type == "red":
            return self._red_noise(height=height, width=width, device=device)
        if self.noise_type == "blue":
            return self._blue_noise(height=height, width=width, device=device)
        if self.noise_type == "perlin":
            return self._perlin_noise(height=height, width=width, device=device)
        if self.noise_type == "clustered":
            return self._clustered_noise(
                height=height,
                width=width,
                mask_ratio=mask_ratio,
                device=device,
            )
        raise RuntimeError(f"Unhandled noise_type={self.noise_type!r}")

    @staticmethod
    def _fft_gaussian_kernel(
        height: int,
        width: int,
        sigma: float,
        device: torch.device,
    ) -> torch.Tensor:
        fy = torch.fft.fftfreq(height, device=device)[:, None]
        fx = torch.fft.fftfreq(width, device=device)[None, :]
        squared_freq = fy.square() + fx.square()
        return torch.exp(-2.0 * (math.pi * sigma) ** 2 * squared_freq)

    def _red_noise(
        self,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        field = torch.randn(height, width, device=device)
        if self.red_sigma == 0.0:
            return field

        kernel = self._fft_gaussian_kernel(
            height=height,
            width=width,
            sigma=self.red_sigma,
            device=device,
        )
        return torch.fft.ifft2(torch.fft.fft2(field) * kernel).real

    def _blue_noise(
        self,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        field = torch.randn(height, width, device=device)
        if self.blue_sigma == 0.0:
            return field

        kernel = self._fft_gaussian_kernel(
            height=height,
            width=width,
            sigma=self.blue_sigma,
            device=device,
        )
        smoothed = torch.fft.ifft2(torch.fft.fft2(field) * kernel).real
        return field - smoothed

    def _perlin_noise(
        self,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        scale = self.perlin_scale
        lattice_h = math.ceil(height / scale) + 2
        lattice_w = math.ceil(width / scale) + 2

        angles = torch.rand(lattice_h, lattice_w, device=device) * 2.0 * math.pi
        grad_x = torch.cos(angles)
        grad_y = torch.sin(angles)

        xs = torch.arange(width, device=device, dtype=torch.float32) / float(scale)
        ys = torch.arange(height, device=device, dtype=torch.float32) / float(scale)
        xi = torch.floor(xs).long().clamp(0, lattice_w - 2)
        yi = torch.floor(ys).long().clamp(0, lattice_h - 2)
        xf = xs - xi.to(dtype=torch.float32)
        yf = ys - yi.to(dtype=torch.float32)

        xi_grid = xi.unsqueeze(0).expand(height, -1)
        yi_grid = yi.unsqueeze(1).expand(-1, width)
        xf_grid = xf.unsqueeze(0).expand(height, -1)
        yf_grid = yf.unsqueeze(1).expand(-1, width)

        def fade(values: torch.Tensor) -> torch.Tensor:
            return values * values * (3.0 - 2.0 * values)

        u = fade(xf_grid)
        v = fade(yf_grid)

        def dot(
            ix: torch.Tensor, iy: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor
        ) -> torch.Tensor:
            return grad_x[iy, ix] * dx + grad_y[iy, ix] * dy

        n00 = dot(xi_grid, yi_grid, xf_grid, yf_grid)
        n10 = dot(xi_grid + 1, yi_grid, xf_grid - 1.0, yf_grid)
        n01 = dot(xi_grid, yi_grid + 1, xf_grid, yf_grid - 1.0)
        n11 = dot(xi_grid + 1, yi_grid + 1, xf_grid - 1.0, yf_grid - 1.0)

        x0 = n00 + u * (n10 - n00)
        x1 = n01 + u * (n11 - n01)
        return x0 + v * (x1 - x0)

    def _clustered_noise(
        self,
        height: int,
        width: int,
        mask_ratio: float,
        device: torch.device,
    ) -> torch.Tensor:
        radius = self.cluster_radius
        if self.cluster_count is None:
            if mask_ratio <= 0.0:
                cluster_count = 1
            else:
                cluster_count = max(1, int(height * width * mask_ratio / 6.0))
        else:
            cluster_count = self.cluster_count

        center_y = torch.randint(0, height, (cluster_count,), device=device)
        center_x = torch.randint(0, width, (cluster_count,), device=device)

        dy = torch.arange(-radius, radius + 1, device=device)
        dx = torch.arange(-radius, radius + 1, device=device)
        grid_y, grid_x = torch.meshgrid(dy, dx, indexing="ij")
        disk_mask = (grid_y.square() + grid_x.square()) <= radius**2

        offset_y = grid_y[disk_mask]
        offset_x = grid_x[disk_mask]
        if offset_y.numel() == 0:
            offset_y = torch.zeros(1, device=device, dtype=torch.long)
            offset_x = torch.zeros(1, device=device, dtype=torch.long)

        all_y = center_y[:, None] + offset_y[None, :]
        all_x = center_x[:, None] + offset_x[None, :]

        if self.cluster_keep_prob < 1.0:
            keep = torch.rand(all_y.shape, device=device) < self.cluster_keep_prob
        else:
            keep = torch.ones(all_y.shape, device=device, dtype=torch.bool)

        if self.cluster_wrap:
            all_y = all_y.remainder(height)
            all_x = all_x.remainder(width)
            valid = keep
        else:
            within_y = (all_y >= 0) & (all_y < height)
            within_x = (all_x >= 0) & (all_x < width)
            valid = keep & within_y & within_x

        valid_y = all_y[valid]
        valid_x = all_x[valid]

        scores = torch.zeros(height, width, device=device)
        if valid_y.numel() > 0:
            scores.index_put_(
                (valid_y, valid_x),
                torch.ones(valid_y.shape[0], device=device),
                accumulate=True,
            )
        return scores
