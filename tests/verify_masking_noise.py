from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.masking import MaskingGenerator  # noqa: E402


def verify_masking_noise() -> Path:
    output_path = Path("tests/artifacts/masking_noise_8x16.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    noise_types = ["white", "blue", "red", "perlin", "clustered"]
    num_examples = 5
    fig, axes = plt.subplots(
        len(noise_types),
        num_examples,
        figsize=(12, 10),
        constrained_layout=True,
    )

    for row_idx, noise_type in enumerate(noise_types):
        for col_idx in range(num_examples):
            ax = axes[row_idx, col_idx]
            torch.manual_seed(row_idx * num_examples + col_idx)
            generator = MaskingGenerator(
                input_size=(8, 16),
                patch_size=(1, 1),
                mask_ratio=(0.5, 0.5),
                noise_type=noise_type,
            )
            mask = generator(batch_size=1, device=torch.device("cpu"))[0]
            mask_grid = mask.reshape(8, 16).to(dtype=torch.float32).numpy()

            ax.imshow(
                mask_grid,
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])

            if row_idx == 0:
                ax.set_title(f"seed {col_idx}", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(noise_type, fontsize=10, rotation=0, labelpad=30)

    fig.suptitle("Masking Noise Types (8x16, 5 Samples Each)", fontsize=12)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved masking noise figure to {output_path}")
    return output_path


if __name__ == "__main__":
    verify_masking_noise()
