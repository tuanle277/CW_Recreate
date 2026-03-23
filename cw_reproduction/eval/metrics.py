"""Aggregate metrics for attack evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class AttackMetrics:
    success_rate: float
    mean_l2: float
    median_l2: float
    mean_linf: float


def l2_norm_batch(x: torch.Tensor, x_adv: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(((x_adv - x) ** 2).flatten(1).sum(dim=1))


def linf_norm_batch(x: torch.Tensor, x_adv: torch.Tensor) -> torch.Tensor:
    return (x_adv - x).abs().flatten(1).max(dim=1).values


def summarize(
    success: torch.Tensor | np.ndarray,
    l2: torch.Tensor | np.ndarray,
) -> AttackMetrics:
    s = torch.as_tensor(success, dtype=torch.bool).flatten()
    l2_t = torch.as_tensor(l2, dtype=torch.float32).flatten()
    if s.any():
        l2_succ = l2_t[s]
        return AttackMetrics(
            success_rate=float(s.float().mean().item()),
            mean_l2=float(l2_succ.mean().item()),
            median_l2=float(l2_succ.median().item()),
            mean_linf=float("nan"),
        )
    return AttackMetrics(
        success_rate=float(s.float().mean().item()),
        mean_l2=float("nan"),
        median_l2=float("nan"),
        mean_linf=float("nan"),
    )
