# Carlini & Wagner (MNIST) — staged reproduction

Minimal PyTorch layout for **FGSM / I-FGSM / C&W L2** with a **paper-style** MNIST/CIFAR CNN (Table I), **SGD training** defaults (Table II), **best / average / worst** targeted evaluation, and JSON metrics + grids.

For a **paper-faithful** definition of done (threat model, training, attacks, eval, distillation, remaining baselines), use [`cw_reproduction/PAPER_FAITHFUL_TODO.md`](cw_reproduction/PAPER_FAITHFUL_TODO.md).

## Google Colab

1. Push this project to GitHub as repo **`CW_Recreate`** (or fork/clone and point the URL in the notebook).
2. Open **`notebooks/Carlini_Wagner_Colab.ipynb`** in Colab (**File → Upload notebook**).
3. **Runtime → Change runtime type → GPU** (recommended for C&W).
4. In the **clone** cell, set **`GITHUB_USER`** to your GitHub username (or set **`REPO_URL`** to `https://github.com/<user>/CW_Recreate.git`). Run cells in order; the repo is cloned to **`/content/CW_Recreate`**.

The notebook installs PyTorch, runs **`git clone`**, trains the MNIST baseline, and evaluates (FGSM/I-FGSM with `--skip-cw` by default; uncomment the C&W cell when ready). Private repos: use a token in `REPO_URL` or another auth method (see notebook markdown).

## Setup (local)

```bash
cd /path/to/CW
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train baseline (MNIST, Table II defaults: SGD lr=0.1, momentum=0.9, 50 epochs)

```bash
python cw_reproduction/training/train_baseline.py --epochs 50 --out-dir cw_reproduction/models/checkpoints
```

Checkpoint: `cw_reproduction/models/checkpoints/mnist_cnn.pt`, config: `train_baseline_config.json`.

**CIFAR-10** (Table I + II): `python cw_reproduction/training/train_cifar.py`

**Distilled MNIST (T=100)** after a teacher checkpoint exists:

```bash
python cw_reproduction/training/train_distilled.py --teacher-checkpoint cw_reproduction/models/checkpoints/mnist_cnn.pt
```

## Evaluate attacks

Paper-style defaults: **`--n 1000`**, **`--target-mode average`** (or `best` / `worst` over all 9 wrong labels). Distortion is **L2 in [0,1]**.

```bash
python cw_reproduction/eval/eval_attack.py \
  --checkpoint cw_reproduction/models/checkpoints/mnist_cnn.pt \
  --n 1000 \
  --target-mode average \
  --out-dir cw_reproduction/results
```

Add `--dataset cifar` and a CIFAR checkpoint for CIFAR-10.

Use `--skip-cw` for FGSM/I-FGSM-only. C&W defaults follow the paper (**20** binary-search steps, **10,000** inner steps); use smaller `--cw-steps` while debugging.

**Objective ablation:** `--cw-objective logit` vs `softmax`.

If C&W rarely succeeds, raise `--cw-c-init` and/or `--cw-steps`.

Outputs: `eval_attack.json`, `fgsm_grid.png`, `cw_l2_grid.png`.

## Layout

See `cw_reproduction/` for `attacks/`, `training/`, `eval/`, `models/`, `data/`, `results/`.
# CW_Recreate
