"""
Paper-style evaluation: only correctly classified test images; targeted attacks;
best / average / worst target selection (MNIST/CIFAR: all 9 wrong labels).

Distortion is L2 on [0,1] pixels (paper: distances in [0,1], not [0,255]).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Literal

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_reproduction.attacks.cw_l2 import cw_l2_attack
from cw_reproduction.attacks.fgsm import fgsm_attack
from cw_reproduction.attacks.ifgsm import ifgsm_attack
from cw_reproduction.eval.metrics import l2_norm_batch
from cw_reproduction.eval.visualize import save_attack_grid
from cw_reproduction.models.cifar_cnn import CifarCNN
from cw_reproduction.models.mnist_cnn import MnistCNN
from cw_reproduction.utils.repro import ensure_dir, set_seed

TargetMode = Literal["average", "best", "worst"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", choices=("mnist", "cifar"), default="mnist")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument(
        "--n",
        type=int,
        default=1000,
        help="first N correctly classified test images (paper uses 1000)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--data-dir", type=str, default=str(ROOT / "cw_reproduction" / "data"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "cw_reproduction" / "results"))
    p.add_argument(
        "--target-mode",
        choices=("average", "best", "worst"),
        default="average",
        help="average: random wrong target; best/worst: try all 9 wrong classes per image",
    )
    p.add_argument("--fgsm-eps", type=float, default=0.25)
    p.add_argument("--ifgsm-eps", type=float, default=0.25)
    p.add_argument("--ifgsm-steps", type=int, default=10)
    p.add_argument("--cw-steps", type=int, default=10000)
    p.add_argument("--cw-binary-search", type=int, default=20)
    p.add_argument("--cw-kappa", type=float, default=0.0)
    p.add_argument("--cw-lr", type=float, default=0.01)
    p.add_argument("--cw-c-init", type=float, default=10.0)
    p.add_argument(
        "--cw-objective",
        choices=("logit", "softmax"),
        default="logit",
        help="objective ablation (paper Section V: prefer logit margin)",
    )
    p.add_argument("--skip-cw", action="store_true", help="skip slow C&W run")
    return p.parse_args()


def wrong_labels(y: int, num_classes: int = 10) -> list[int]:
    return [t for t in range(num_classes) if t != y]


def pick_random_targets(
    y: torch.Tensor, num_classes: int, gen: torch.Generator
) -> torch.Tensor:
    out = torch.empty_like(y)
    for i in range(y.shape[0]):
        opts = wrong_labels(int(y[i].item()), num_classes)
        j = torch.randint(len(opts), (1,), generator=gen).item()
        out[i] = opts[j]
    return out


def collect_correct_first_n(
    model: torch.nn.Module,
    loader: DataLoader,
    n: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            m = pred == y
            if m.any():
                xs.append(x[m])
                ys.append(y[m])
            if sum(t.shape[0] for t in xs) >= n:
                break
    x_all = torch.cat(xs, dim=0)[:n]
    y_all = torch.cat(ys, dim=0)[:n]
    return x_all, y_all


def eval_fgsm_like(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    attack_fn: Callable[..., torch.Tensor],
    attack_kwargs: dict,
    target_mode: TargetMode,
    num_classes: int,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns per-image success, per-image L2 (nan if failed), adversarial batch (for viz).
    """
    n = x.shape[0]
    l2_out = torch.full((n,), float("nan"), device=device)
    succ = torch.zeros(n, dtype=torch.bool, device=device)
    x_adv_out = x.clone()

    if target_mode == "average":
        y_t = pick_random_targets(y, num_classes, gen)
        x_adv = attack_fn(
            model, x, y, targeted=True, y_target=y_t, **attack_kwargs
        )
        with torch.no_grad():
            ok = model(x_adv).argmax(dim=1) == y_t
        l2 = l2_norm_batch(x, x_adv)
        nan = torch.tensor(float("nan"), device=device)
        l2_out = torch.where(ok, l2, nan)
        succ = ok
        return succ, l2_out, x_adv

    for i in range(n):
        xi = x[i : i + 1]
        yi = int(y[i].item())
        targets = wrong_labels(yi, num_classes)
        best_l2 = float("inf")
        worst_l2 = float("-inf")
        best_x = xi.clone()
        worst_x = xi.clone()
        any_ok = False
        for t in targets:
            y_t = torch.tensor([t], device=device, dtype=torch.long)
            x_adv = attack_fn(
                model, xi, y[i : i + 1], targeted=True, y_target=y_t, **attack_kwargs
            )
            with torch.no_grad():
                ok = (model(x_adv).argmax(dim=1) == y_t).item()
            if not ok:
                continue
            any_ok = True
            l2 = l2_norm_batch(xi, x_adv).item()
            if l2 < best_l2:
                best_l2 = l2
                best_x = x_adv.detach()
            if l2 > worst_l2:
                worst_l2 = l2
                worst_x = x_adv.detach()
        if not any_ok:
            continue
        succ[i] = True
        if target_mode == "best":
            l2_out[i] = best_l2
            x_adv_out[i : i + 1] = best_x
        else:
            l2_out[i] = worst_l2
            x_adv_out[i : i + 1] = worst_x

    return succ, l2_out, x_adv_out


def eval_cw_l2(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    target_mode: TargetMode,
    num_classes: int,
    gen: torch.Generator,
    device: torch.device,
    cw_kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    l2_out = torch.full((n,), float("nan"), device=device)
    succ = torch.zeros(n, dtype=torch.bool, device=device)
    x_adv_out = x.clone()

    if target_mode == "average":
        y_t = pick_random_targets(y, num_classes, gen)
        x_adv, _, ok = cw_l2_attack(model, x, y_t, **cw_kwargs)
        l2 = l2_norm_batch(x, x_adv)
        nan = torch.tensor(float("nan"), device=device)
        l2_out = torch.where(ok, l2, nan)
        return ok, l2_out, x_adv

    for i in range(n):
        xi = x[i : i + 1]
        yi = int(y[i].item())
        targets = wrong_labels(yi, num_classes)
        best_l2 = float("inf")
        worst_l2 = float("-inf")
        best_x = xi.clone()
        worst_x = xi.clone()
        any_ok = False
        for t in targets:
            y_t = torch.tensor([t], device=device, dtype=torch.long)
            x_adv, _, ok_m = cw_l2_attack(model, xi, y_t, **cw_kwargs)
            ok = ok_m[0].item()
            if not ok:
                continue
            any_ok = True
            l2 = l2_norm_batch(xi, x_adv).item()
            if l2 < best_l2:
                best_l2 = l2
                best_x = x_adv.detach()
            if l2 > worst_l2:
                worst_l2 = l2
                worst_x = x_adv.detach()
        if not any_ok:
            continue
        succ[i] = True
        if target_mode == "best":
            l2_out[i] = best_l2
            x_adv_out[i : i + 1] = best_x
        else:
            l2_out[i] = worst_l2
            x_adv_out[i : i + 1] = worst_x

    return succ, l2_out, x_adv_out


def summarize_metrics(
    succ: torch.Tensor, l2: torch.Tensor
) -> dict[str, float | None]:
    s = succ.bool()
    if not s.any():
        return {
            "success_rate": float(s.float().mean().item()),
            "mean_l2": None,
            "median_l2": None,
        }
    l2s = l2[s]
    return {
        "success_rate": float(s.float().mean().item()),
        "mean_l2": float(l2s.mean().item()),
        "median_l2": float(l2s.median().item()),
    }


def _json_safe(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator()
    gen.manual_seed(args.seed)

    tf = transforms.ToTensor()
    if args.dataset == "mnist":
        test_set = datasets.MNIST(
            str(args.data_dir), train=False, download=True, transform=tf
        )
        model = MnistCNN().to(device)
    else:
        test_set = datasets.CIFAR10(
            str(args.data_dir), train=False, download=True, transform=tf
        )
        model = CifarCNN().to(device)

    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_all, y_all = collect_correct_first_n(
        model, loader, args.n, device
    )
    num_classes = 10

    results: dict = {
        "protocol": {
            "dataset": args.dataset,
            "n": args.n,
            "target_mode": args.target_mode,
            "correctly_classified_only": True,
            "distortion": "L2 on [0,1] pixels",
        }
    }

    t0 = time.perf_counter()
    s_f, l2_f, x_f = eval_fgsm_like(
        model,
        x_all,
        y_all,
        fgsm_attack,
        {"eps": args.fgsm_eps},
        args.target_mode,
        num_classes,
        gen,
        device,
    )
    t1 = time.perf_counter()
    results["fgsm"] = summarize_metrics(s_f, l2_f)
    results["fgsm"]["seconds"] = t1 - t0

    t0 = time.perf_counter()
    s_i, l2_i, x_i = eval_fgsm_like(
        model,
        x_all,
        y_all,
        ifgsm_attack,
        {"eps": args.ifgsm_eps, "steps": args.ifgsm_steps},
        args.target_mode,
        num_classes,
        gen,
        device,
    )
    t1 = time.perf_counter()
    results["ifgsm"] = summarize_metrics(s_i, l2_i)
    results["ifgsm"]["seconds"] = t1 - t0

    if not args.skip_cw:
        cw_kw = {
            "kappa": args.cw_kappa,
            "lr": args.cw_lr,
            "steps": args.cw_steps,
            "binary_search_steps": args.cw_binary_search,
            "c_init": args.cw_c_init,
            "objective": args.cw_objective,
        }
        t0 = time.perf_counter()
        s_c, l2_c, x_c = eval_cw_l2(
            model,
            x_all,
            y_all,
            args.target_mode,
            num_classes,
            gen,
            device,
            cw_kw,
        )
        t1 = time.perf_counter()
        results["cw_l2"] = summarize_metrics(s_c, l2_c)
        results["cw_l2"]["seconds"] = t1 - t0
        save_attack_grid(
            x_all,
            x_c,
            out_dir / "cw_l2_grid.png",
            n=min(10, x_all.shape[0]),
        )

    save_attack_grid(
        x_all,
        x_f,
        out_dir / "fgsm_grid.png",
        n=min(10, x_all.shape[0]),
    )

    with open(out_dir / "eval_attack.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(results), f, indent=2)

    print(json.dumps(_json_safe(results), indent=2))


if __name__ == "__main__":
    main()
