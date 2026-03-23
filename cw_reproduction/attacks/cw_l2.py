"""Carlini & Wagner L2 targeted attack (logit margin or softmax objective)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _inverse_tanh_space(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = torch.clamp(x, eps, 1.0 - eps)
    return torch.atanh(2.0 * x - 1.0)


def _tanh_space(w: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.tanh(w) + 1.0)


def _cw_margin_loss(
    logits: torch.Tensor, y_target: torch.Tensor, kappa: float
) -> torch.Tensor:
    """f(x') = max(max_{i!=t} Z_i - Z_t, -kappa), shape (batch,)."""
    batch = logits.shape[0]
    z_t = logits.gather(1, y_target.unsqueeze(1)).squeeze(1)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[torch.arange(batch, device=logits.device), y_target] = False
    z_other = logits.masked_fill(~mask, float("-inf"))
    max_other = z_other.max(dim=1).values
    margin = max_other - z_t
    return torch.clamp(margin, min=-kappa)


def cw_l2_attack(
    model: torch.nn.Module,
    x: torch.Tensor,
    y_target: torch.Tensor,
    kappa: float = 0.0,
    lr: float = 0.01,
    steps: int = 10000,
    binary_search_steps: int = 20,
    c_init: float = 10.0,
    objective: str = "logit",
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    tanh_eps: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """
    Targeted C&W L2. Minimizes sum_i ||x'-x||_2^2 + c * f(x') per sample (averaged for Adam).

    Returns:
        best adversarial x_adv, info dict, success mask (batch,).
    """
    model.eval()
    device = x.device
    dtype = x.dtype
    batch = x.shape[0]

    x = x.detach().to(device=device, dtype=dtype)
    y_target = y_target.detach().to(device=device, dtype=torch.long)

    best_x = x.clone()
    best_l2 = torch.full((batch,), float("inf"), device=device, dtype=dtype)
    success_mask = torch.zeros(batch, dtype=torch.bool, device=device)

    for b in range(batch):
        x_b = x[b : b + 1]
        y_b = y_target[b : b + 1]
        c = float(c_init)
        best_l2_b = float("inf")
        best_x_b = x_b.clone()

        for _ in range(binary_search_steps):
            w = _inverse_tanh_space(x_b, tanh_eps).clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=lr)

            for _ in range(steps):
                opt.zero_grad()
                x_hat = torch.clamp(_tanh_space(w), clip_min, clip_max)
                logits = model(x_hat)

                diff_sq = (x_hat - x_b) ** 2
                l2_sum = diff_sq.view(1, -1).sum(dim=1)

                if objective == "logit":
                    f = _cw_margin_loss(logits, y_b, kappa)
                elif objective == "softmax":
                    f = F.cross_entropy(logits, y_b, reduction="none")
                else:
                    raise ValueError("objective must be 'logit' or 'softmax'")

                loss = (l2_sum + c * f).mean()
                loss.backward()
                opt.step()

            with torch.no_grad():
                x_hat = torch.clamp(_tanh_space(w), clip_min, clip_max)
                logits = model(x_hat)
                pred = logits.argmax(dim=1)
                ok = (pred == y_b).item()
                l2 = torch.sqrt(((x_hat - x_b) ** 2).sum()).item()

            if ok:
                if l2 < best_l2_b:
                    best_l2_b = l2
                    best_x_b = x_hat.detach().clone()
                c = c / 2.0
            else:
                c = c * 2.0

        with torch.no_grad():
            pred = model(best_x_b).argmax(dim=1)
            if (pred == y_b).item():
                success_mask[b] = True
                best_l2[b] = torch.sqrt(((best_x_b - x_b) ** 2).sum())
                best_x[b : b + 1] = best_x_b

    mean_l2_succ = (
        best_l2[success_mask].mean().item() if success_mask.any() else float("nan")
    )
    info = {
        "mean_l2_success": mean_l2_succ,
        "success_rate": success_mask.float().mean().item(),
        "c_init": c_init,
    }
    return best_x.detach(), info, success_mask
