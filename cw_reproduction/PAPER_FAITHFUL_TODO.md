# Carlini & Wagner (2017) — paper-faithful reproduction checklist

Use this as the **definition of done** for matching *Towards Evaluating the Robustness of Neural Networks* (threat model, training, attacks, evaluation). Check items as you complete them.

---

## 1. Threat model

- [ ] **Input domain**: Images in **[0, 1]** (or discrete {0,…,255} with continuous optimization + optional rounding; distortion reported on **[0, 1]** for L2/L∞).
- [ ] **Targeted attacks only** for main tables (not only untargeted).
- [ ] **White-box** access to logits for attacks that need gradients.
- [ ] **Box constraints**: [0, 1] (C&W uses change-of-variables to tanh space).

---

## 2. Architectures (Table I)

- [x] **MNIST**: Two 3×3 conv blocks (32 then 64 channels), two MaxPools, two FC layers of **200** units, ReLU, dropout **0.5** on FC path, **10** logits (`models/mnist_cnn.py`).
- [x] **CIFAR-10**: Two 3×3 conv blocks (64 then 128), two MaxPools, two FC **256**, same dropout pattern (`models/cifar_cnn.py`).
- [ ] **Forward returns logits** (no softmax in `forward`); softmax only where needed for loss or soft labels.

---

## 3. Training (Table II)

- [x] **MNIST**: SGD, **lr = 0.1**, **momentum = 0.9**, **dropout = 0.5**, **batch = 128**, **epochs = 50** (`training/train_baseline.py` defaults).
- [x] **CIFAR-10**: SGD **lr = 0.01**, **momentum = 0.9**, **batch = 128**, **epochs = 50**, **lr decay ×0.5 every 10 epochs** (`training/train_cifar.py`).
- [ ] **Paper “momentum decay”** on CIFAR (if you interpret Table II literally): not yet mirrored; confirm against paper/supplement and add if required.
- [ ] **Do not** claim “exact” if classifiers are trained with Adam unless you run a separate SGD baseline.

---

## 4. Defensive distillation (T = 100)

- [x] **Student** trained on teacher **softmax at temperature T** via KL (`training/train_distilled.py`).
- [ ] **Teacher** trained with temperature **T** in the loss (current script assumes a **pretrained teacher checkpoint**; extend to train teacher from scratch with `CE(logits / T, y)` if you need full pipeline parity).
- [ ] **Test-time**: student evaluated at **temperature 1** (standard logits) for attack experiments.
- [ ] **CIFAR distilled** model (same recipe as MNIST).

---

## 5. Attacks — baselines

- [x] **FGSM**, **Iterative gradient sign** (I-FGSM / BIM-style).
- [ ] **JSMA-Z / JSMA-F** (logits vs probabilities).
- [ ] **DeepFool** (L2 baseline).
- [ ] **C&W L0** (iterative L2 on pixel subsets + pixel dropping + warm-start; `attacks/cw_l0.py` placeholder).
- [ ] **C&W L∞** (surrogate + τ schedule; not PGD under the same name; `attacks/cw_linf.py` placeholder).

---

## 6. Attacks — C&W L2 (paper defaults)

- [x] **Change of variables**: \(x' = \frac{1}{2}(\tanh(w)+1)\).
- [x] **Margin objective** on **logits**: \(f = \max(\max_{i\neq t} Z_i - Z_t,\,-\kappa)\), default **κ = 0**.
- [x] **Optimizer**: Adam on **w** (`attacks/cw_l2.py`).
- [x] Defaults aligned with paper: **20** binary-search steps on **c**, **10,000** inner steps per **c** (use `--cw-steps` / `--cw-binary-search` to scale down for debugging).
- [ ] **Binary search on c** (implemented as per-image halve/double schedule; verify against paper’s exact search bounds if you need bit-for-bit parity).
- [ ] **Objective ablation** \(f_1,\ldots,f_7\) + box-constraint ablation (Section V): run `eval_attack.py` with `--cw-objective logit|softmax` as a minimal stand-in; full table needs the paper’s full set.

---

## 7. Evaluation protocol

- [x] **Only correctly classified** test points (`eval/eval_attack.py`).
- [x] **First N** correct points in test order; default **N = 1000** (paper uses 1000 for MNIST/CIFAR).
- [x] **Target selection**:
  - [x] **Average**: random wrong class (uniform among the 9).
  - [x] **Best**: min distortion over **all 9** wrong targets.
  - [x] **Worst**: max distortion over **successful** attacks among the 9 wrong targets.
- [ ] **ImageNet-style** best/worst via **100 sampled targets** (not implemented; MNIST/CIFAR use all 9).
- [ ] **Discretization**: optimize continuous → **round to 256 levels** → optional greedy fix-up (not in `eval_attack.py` yet).
- [ ] **L0 convention**: for RGB, count a pixel changed if **any** channel changes; document for MNIST (1 channel) vs CIFAR.

---

## 8. Metrics and analyses

- [x] **Success rate** + **mean/median L2** on **[0, 1]** (per attack block in JSON).
- [ ] **Runtime** per image (optional; seconds already coarse-grained in JSON).
- [ ] **Distillation diagnostics**: ‖Z‖₁ or mean |Z|, softmax entropy/saturation, gradient norms (Section on gradient masking).
- [ ] **Transferability** (optional full paper): second model, vary κ, success on model B.

---

## 9. Deliverables (near-exact)

| Artifact | Status |
|----------|--------|
| Baseline MNIST checkpoint | Train `train_baseline.py` |
| Baseline CIFAR checkpoint | Train `train_cifar.py` |
| Distilled MNIST (T=100) | `train_distilled.py` + teacher ckpt |
| Distilled CIFAR (T=100) | Same pattern (extend script) |
| Tables: attack comparison + distillation | Run `eval_attack.py` on each checkpoint |
| Ablations Section V | Partial (`--cw-objective`) |

---

## 10. Quick “reduced but faithful” scope (from your notes)

If time is limited, prioritize: **exact MNIST architecture + SGD Table II + T=100 distillation + FGSM + I-FGSM + C&W L2 + 1000 images + best/avg/worst + logit vs softmax objective**.

---

*Last synced with repo: `cw_reproduction/` training + eval + attacks layout.*
