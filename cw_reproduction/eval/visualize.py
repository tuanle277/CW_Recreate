"""Save original / adversarial / perturbation grids."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def save_attack_grid(
    x: torch.Tensor,
    x_adv: torch.Tensor,
    out_path: Path | str,
    n: int = 10,
    titles: list[str] | None = None,
) -> None:
    """3-column grid: original | adversarial | scaled perturbation (first n samples)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(n, x.shape[0])
    pert = (x_adv - x)[:n]
    scale = pert.abs().max().clamp_min(1e-8)
    pert_vis = (pert / scale * 0.5 + 0.5).clamp(0, 1)

    fig, axes = plt.subplots(n, 3, figsize=(6, 2 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i in range(n):
        for j, img in enumerate(
            [x[i, 0], x_adv[i, 0], pert_vis[i, 0]]
        ):
            axes[i, j].imshow(img.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            axes[i, j].axis("off")
        if titles and i < len(titles):
            axes[i, 0].set_title(titles[i], fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
