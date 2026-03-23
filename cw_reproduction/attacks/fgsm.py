"""Fast Gradient Sign Method (targeted / untargeted)."""

from __future__ import annotations

import torch
import torch.nn as nn


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y_true: torch.Tensor,
    eps: float,
    targeted: bool = False,
    y_target: torch.Tensor | None = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> torch.Tensor:
    """One-step FGSM in [clip_min, clip_max]. Targeted: minimize CE toward y_target."""
    model.eval()
    x_in = x.detach().clone().requires_grad_(True)
    logits = model(x_in)
    if targeted:
        if y_target is None:
            raise ValueError("y_target required when targeted=True")
        loss = nn.functional.cross_entropy(logits, y_target)
        loss.backward()
        x_adv = x - eps * x_in.grad.sign()
    else:
        loss = nn.functional.cross_entropy(logits, y_true)
        loss.backward()
        x_adv = x + eps * x_in.grad.sign()

    return torch.clamp(x_adv.detach(), clip_min, clip_max)
