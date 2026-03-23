"""
Defensive distillation (Carlini & Wagner): teacher at temperature T, student on soft labels, test at T=1.

Paper uses T=100 for distilled experiments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cw_reproduction.models.mnist_cnn import MnistCNN
from cw_reproduction.utils.repro import ensure_dir, save_run_config, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=100.0)
    p.add_argument("--teacher-checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, default=str(ROOT / "cw_reproduction" / "data"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "cw_reproduction" / "models" / "checkpoints"))
    return p.parse_args()


def train_student_kl(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    T: float,
    opt: torch.optim.Optimizer,
) -> tuple[float, float]:
    student.train()
    teacher.eval()
    total_loss, total, correct = 0.0, 0, 0
    for x, _ in tqdm(loader, desc="distill", leave=False):
        x = x.to(device)
        opt.zero_grad()
        with torch.no_grad():
            t_logits = teacher(x)
            p_teacher = F.softmax(t_logits / T, dim=1)
        s_logits = student(x)
        log_p_student = F.log_softmax(s_logits / T, dim=1)
        loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (T * T)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        with torch.no_grad():
            pred = s_logits.argmax(dim=1)
            pred_teacher = t_logits.argmax(dim=1)
            correct += (pred == pred_teacher).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def eval_hard(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, total, correct = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = args.temperature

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

    teacher = MnistCNN(dropout=args.dropout).to(device)
    ckpt = torch.load(args.teacher_checkpoint, map_location=device)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = MnistCNN(dropout=args.dropout).to(device)
    opt = torch.optim.SGD(
        student.parameters(), lr=args.lr, momentum=args.momentum
    )

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        tr_loss, tr_agree = train_student_kl(
            student, teacher, train_loader, device, T, opt
        )
        te_loss, te_acc = eval_hard(student, test_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_kl": tr_loss,
                "train_agree_teacher": tr_agree,
                "test_loss": te_loss,
                "test_acc": te_acc,
            }
        )
        print(
            f"epoch {epoch+1}/{args.epochs} train_kl={tr_loss:.4f} "
            f"agree_teacher={tr_agree:.4f} test_loss={te_loss:.4f} test_acc={te_acc:.4f}"
        )

    ckpt_path = out_dir / "mnist_distilled.pt"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "temperature": T,
            "epochs": args.epochs,
            "teacher": str(Path(args.teacher_checkpoint).resolve()),
        },
        ckpt_path,
    )
    config = {
        "temperature": T,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "checkpoint": str(ckpt_path),
        "history": history,
    }
    save_run_config(out_dir / "train_distilled_config.json", config)
    print(f"Saved {ckpt_path} (evaluate attacks at T=1, i.e. standard logits.)")


if __name__ == "__main__":
    main()
