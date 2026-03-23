"""Train baseline MNIST CNN (Carlini & Wagner Table I / Table II); save checkpoint + JSON config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_reproduction.models.mnist_cnn import MnistCNN
from cw_reproduction.utils.repro import ensure_dir, save_run_config, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MNIST baseline: SGD + momentum (paper Table II defaults)."
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--data-dir", type=str, default=str(ROOT / "cw_reproduction" / "data"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "cw_reproduction" / "models" / "checkpoints"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(args.out_dir)

    tf = transforms.ToTensor()
    train_set = datasets.MNIST(
        str(data_dir), train=True, download=True, transform=tf
    )
    test_set = datasets.MNIST(
        str(data_dir), train=False, download=True, transform=tf
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MnistCNN(dropout=args.dropout).to(device)
    opt = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum
    )
    loss_fn = nn.CrossEntropyLoss()

    def run_epoch(train: bool) -> tuple[float, float]:
        model.train(train)
        total, correct, total_loss = 0, 0, 0.0
        loader = train_loader if train else test_loader
        for x, y in tqdm(loader, desc="train" if train else "test", leave=False):
            x, y = x.to(device), y.to(device)
            if train:
                opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                loss.backward()
                opt.step()
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
        return total_loss / total, correct / total

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        tr_loss, tr_acc = run_epoch(True)
        te_loss, te_acc = run_epoch(False)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "test_loss": te_loss,
                "test_acc": te_acc,
            }
        )
        print(
            f"epoch {epoch+1}/{args.epochs} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"test_loss={te_loss:.4f} test_acc={te_acc:.4f}"
        )

    ckpt_path = out_dir / "mnist_cnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epochs": args.epochs,
            "seed": args.seed,
            "paper": "CarliniWagner2017_TableI_II",
        },
        ckpt_path,
    )

    config = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "dropout": args.dropout,
        "optimizer": "SGD",
        "data_dir": str(data_dir),
        "checkpoint": str(ckpt_path),
        "history": history,
    }
    save_run_config(out_dir / "train_baseline_config.json", config)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
