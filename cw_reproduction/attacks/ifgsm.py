"""Iterative FGSM (BIM / PGD-style without random start)."""

from __future__ import annotations

import torch
import torch.nn as nn


def ifgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y_true: torch.Tensor,
    eps: float,
    steps: int,
    alpha: float | None = None,
    targeted: bool = False,
    y_target: torch.Tensor | None = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> torch.Tensor:
    """
    Iterative FGSM. Default alpha = eps / max(steps, 1).
    """
    if alpha is None:
        alpha = eps / max(steps, 1)

    model.eval()
    x_orig = x.detach()
    x_adv = x_orig.clone()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logits = model(x_adv)
        if targeted:
            if y_target is None:
                raise ValueError("y_target required when targeted=True")
            loss = nn.functional.cross_entropy(logits, y_target)
        else:
            loss = nn.functional.cross_entropy(logits, y_true)
        loss.backward()
        grad = x_adv.grad.data

        if targeted:
            x_adv = x_adv - alpha * grad.sign()
        else:
            x_adv = x_adv + alpha * grad.sign()

        # Project to L_inf ball around x_orig
        delta = torch.clamp(x_adv - x_orig, -eps, eps)
        x_adv = torch.clamp(x_orig + delta, clip_min, clip_max).detach()

    return x_adv
