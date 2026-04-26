# RUL Distillation — Comparing Knowledge Distillation Methods for Turbofan Engine Prognostics

A group project comparing four knowledge distillation strategies for Remaining Useful Life (RUL) prediction on the NASA C-MAPSS turbofan engine dataset.

---

## Project Overview

### What is C-MAPSS?

The **Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset, published by NASA, simulates degradation in turbofan jet engines under varying operating conditions and fault modes. It contains four sub-datasets (FD001–FD004) with multivariate time-series sensor readings from hundreds of engines, each run to failure. The task is to predict the **Remaining Useful Life** — how many cycles an engine has left before failure — at each observed cycle.

### What is Knowledge Distillation?

**Knowledge distillation** trains a smaller *student* model to mimic a larger, pre-trained *teacher* model. Rather than training the student from scratch on the labels alone, the student also learns from the teacher's internal representations and outputs — effectively compressing the teacher's knowledge into a leaner architecture. This is valuable for deployment on edge hardware where the full teacher would be too large or slow.

### What This Project Compares

All four group members train students that distill the **same CNN-LSTM teacher** but use different distillation strategies and different student architectures:

| Member | Method | Student Architecture |
|--------|--------|---------------------|
| **Sophia** | Response-based KD — match teacher output logits | TBD |
| **Isak** | Feature Alignment KD — align intermediate feature maps | CNN student |
| **Samsul** | Self-distillation — student teaches itself across epochs | LSTM student |
| **Arefin** | Relational KD (Park et al. 2019) — match pairwise distances and angles in embedding space | Transformer encoder |

A shared teacher, shared preprocessing pipeline, and shared evaluation metrics ensure the four methods are compared on identical ground.

---

## Repository Structure

```
rul-distillation/
│
├── config/
│   └── default.yaml           # Shared group hyperparameters (seed, window, sensors…)
│
├── data/
│   ├── raw/                   # Place C-MAPSS .txt files here (git-ignored)
│   └── processed/             # Preprocessed artefacts (git-ignored)
│
├── checkpoints/               # Saved model weights — .pt files are git-ignored
│
├── shared/                    # *** DO NOT MODIFY without group agreement ***
│   ├── __init__.py
│   ├── dataset.py             # Data loading, windowing, normalisation (MinMaxScaler)
│   ├── metrics.py             # RMSE, MAE, R², NASA asymmetric score, evaluate_model()
│   ├── teacher.py             # TeacherCNNLSTM model + load_pretrained_teacher()
│   └── train_teacher.py       # Standalone script to train and save the teacher
│
├── arefin/                    # Arefin — Relational Knowledge Distillation
│   ├── __init__.py
│   ├── rkd_loss.py            # RKD distance loss, angle loss, RKDLoss module
│   ├── student.py             # TransformerStudentRUL + COMPRESSION_CONFIGS
│   └── train_student.py       # Train all 6 RKD experiments, save results CSV
│
├── isak/                      # Isak — Feature Alignment KD
│   └── __init__.py
│
├── samsul/                    # Samsul — Self-distillation
│   └── __init__.py
│
├── sophia/                    # Sophia — Response-based KD
│   └── __init__.py
│
├── notebooks/                 # Exploratory Jupyter notebooks (not tracked in git)
│
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignores data/, checkpoints/*.pt, caches
└── README.md                  # This file
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd rul-distillation
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Place the C-MAPSS dataset

Download the NASA C-MAPSS dataset from the [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and place all `.txt` files directly in `data/raw/`:

```
data/raw/
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
├── train_FD002.txt
├── ...
└── RUL_FD004.txt
```

> **Note:** `data/raw/` is git-ignored. Never commit raw data files.

---

## How to Run

All commands should be run from the **project root** (`rul-distillation/`).

### Step 1 — Train the shared teacher

```bash
python -m shared.train_teacher
```

This trains the CNN-LSTM teacher on `FD001` (configured in `config/default.yaml`),
evaluates every 10 epochs, and saves the best checkpoint to `checkpoints/teacher_fd001.pt`.
All group members must use the **same checkpoint** — do not retrain it individually.

### Step 2 — Train student models

**Arefin's Transformer + RKD student:**

```bash
# Run all 6 experiments (3 compression levels × RKD / MSE-only ablation):
python -m arefin.train_student

# Run a single experiment:
python -m arefin.train_student --compression compression_70pct --use_rkd

# Run MSE-only ablation for the same compression level:
python -m arefin.train_student --compression compression_70pct
```

Results and checkpoints are saved to `arefin/results/`.

**Other members** — see your own folder for instructions once your files are added.

### Evaluate a saved checkpoint

```python
import torch
from shared.teacher import TeacherCNNLSTM
from shared.dataset import get_dataloaders
from shared.metrics import evaluate_model

_, test_loader, _ = get_dataloaders()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Example: evaluate teacher
ckpt = torch.load("checkpoints/teacher_fd001.pt", map_location=device)
model = TeacherCNNLSTM(
    num_features=ckpt["model_config"]["num_features"]
).to(device)
model.load_state_dict(ckpt["model_state_dict"])

metrics = evaluate_model(model, test_loader, device)
print(metrics)  # {"RMSE": ..., "MAE": ..., "R2": ..., "NASA": ...}
```

---

## For Group Members

### Adding Your Own Distillation Method

Each member works in their own folder (`isak/`, `samsul/`, `sophia/`). The folder is already a Python package — just add your files inside it.

**Step 1 — Create your personal branch:**

```bash
git checkout -b <your-name>/your-method
# e.g.
git checkout -b sophia/response-kd
git checkout -b isak/feature-alignment
git checkout -b samsul/self-distillation
```

**Step 2 — Import from shared at the top of your scripts:**

```python
import os, sys
# Allow running as python <yourname>/train_student.py from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.dataset import get_dataloaders, load_config
from shared.teacher import load_pretrained_teacher
from shared.metrics import evaluate_model, compute_rmse, compute_nasa_score
```

**Step 3 — Load data and the frozen teacher:**

```python
# Load data — always use the shared function, never roll your own preprocessing
train_loader, test_loader, scaler = get_dataloaders("config/default.yaml")

# Load the frozen teacher — never retrain it
teacher = load_pretrained_teacher(
    checkpoint_path="checkpoints/teacher_fd001.pt",
    device=device,
)
# teacher is already in eval mode with requires_grad=False

# Peek at feature count from data (do not hardcode)
sample, _ = next(iter(train_loader))
num_features = sample.shape[2]   # typically 17 for FD001 with default config
window_size  = sample.shape[1]   # 30
```

**Step 4 — Evaluate using the shared functions:**

```python
# Always use shared metrics — never implement your own RMSE or NASA score
metrics = evaluate_model(your_student_model, test_loader, device)
# Returns {"RMSE": float, "MAE": float, "R2": float, "NASA": float}
```

### ⚠️ Shared Module Rules

- **Never modify `shared/`** without discussing it with all four group members first.
  A change in `dataset.py` or `metrics.py` affects everyone's numbers.
- If you find a bug in shared code, open a group discussion before pushing a fix.
- **Never modify `config/default.yaml`** for personal experiments — read from it, do not write to it.
- Keep your work on **your personal branch**; only merge to `main` after group review.

---

## Shared Conventions

All four experiments are bound by these agreed constants, defined in `config/default.yaml`
and enforced by the shared preprocessing pipeline:

| Setting | Value | Reason |
|---------|-------|--------|
| `random_seed` | `42` | Reproducibility across all members' machines |
| `window_size` | `30` | Sliding window length (time steps per sample) |
| `rul_cap` | `125` | Piecewise-linear RUL cap (community standard for C-MAPSS) |
| `batch_size` | `64` | Training batch size |
| `fd_dataset` | `FD001` | Single operating condition sub-dataset for all comparisons |
| `dropped_sensors` | `s1, s5, s6, s10, s16, s18, s19` | Near-zero variance sensors excluded by group EDA |
| Teacher checkpoint | `checkpoints/teacher_fd001.pt` | One shared teacher for all distillation methods |

### Evaluation metrics (all four members report these)

| Metric | Direction | Description |
|--------|-----------|-------------|
| **RMSE** | Lower is better | Root Mean Squared Error on test set |
| **MAE** | Lower is better | Mean Absolute Error on test set |
| **R²** | Higher is better | Coefficient of determination |
| **NASA Score** | Lower is better | Asymmetric penalty (late predictions cost more) |

---

## Dependencies

| Package | Version |
|---------|---------|
| torch | ≥ 2.0.0 |
| numpy | ≥ 1.24.0 |
| pandas | ≥ 2.0.0 |
| scikit-learn | ≥ 1.3.0 |
| matplotlib | ≥ 3.7.0 |
| seaborn | ≥ 0.12.0 |
| tqdm | ≥ 4.65.0 |
| pyyaml | ≥ 6.0 |
