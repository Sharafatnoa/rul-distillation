"""
Training script for Transformer student models via Relational Knowledge Distillation.

Supports three compression levels and two loss modes (RKD vs MSE-only ablation),
giving 6 experiments in total.  Results are saved to arefin/results/ as individual
checkpoints and a CSV summary table.

Run from the project root:

    # Run all 6 experiments (default):
    python -m arefin.train_student

    # Single experiment with RKD:
    python -m arefin.train_student --compression compression_70pct --use_rkd

    # MSE-only ablation for the same compression level:
    python -m arefin.train_student --compression compression_70pct
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow the script to be run directly (python arefin/train_student.py)
# without installing the project as a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from arefin.rkd_loss import RKDLoss
from arefin.student import COMPRESSION_CONFIGS, TransformerStudentRUL, count_parameters
from shared.dataset import CMAPSSDataset, load_config, preprocess_cmapss
from shared.metrics import evaluate_model
from shared.teacher import load_pretrained_teacher

# ---------------------------------------------------------------------------
# All numeric hyperparameters as named constants — never use magic numbers
# ---------------------------------------------------------------------------
LEARNING_RATE: float = 1e-3
SCHEDULER_STEP_SIZE: int = 20      # halve LR every this many epochs
SCHEDULER_GAMMA: float = 0.5
GRADIENT_CLIP_NORM: float = 1.0
DEFAULT_NUM_EPOCHS: int = 100
EVAL_EVERY_N_EPOCHS: int = 10

# RKD loss weights — task loss anchors regression; angle weight is 2× distance
# following Park et al. 2019's metric-learning defaults.  Tune for regression.
LAMBDA_TASK: float = 1.0
LAMBDA_DISTANCE: float = 1.0
LAMBDA_ANGLE: float = 2.0

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
CONFIG_PATH: str = "config/default.yaml"
RESULTS_DIR: str = "arefin/results"
TEACHER_CHECKPOINT_FILENAME: str = "teacher_fd001.pt"

# Fallback in case config YAML is missing the dropped_sensors key
DEFAULT_DROPPED_SENSORS: list[str] = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]


# ---------------------------------------------------------------------------
# Per-epoch training
# ---------------------------------------------------------------------------


def train_one_epoch(
    student_model: TransformerStudentRUL,
    teacher_model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: RKDLoss,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Run one full training epoch for the student model and return average losses.

    Teacher activations are computed inside ``torch.no_grad()`` for two reasons:
    (1) teacher parameters already have ``requires_grad=False``, but intermediate
    tensors would still be tracked without the context manager; (2) disabling the
    autograd engine for the teacher forward pass reduces GPU memory usage per batch.

    Args:
        student_model: ``TransformerStudentRUL`` instance — will be set to train mode.
        teacher_model: Frozen ``TeacherCNNLSTM`` — kept in eval mode throughout.
        data_loader:   DataLoader yielding ``(windows, labels)`` batches.
        optimizer:     Adam optimiser for the student's parameters only.
        criterion:     ``RKDLoss`` module (full RKD or MSE-only depending on lambdas).
        device:        Device both models and tensors should reside on.

    Returns:
        Tuple of:
            avg_total_loss: Average weighted total loss across all batches.
            avg_components: Dict mapping ``"task"``, ``"distance"``, ``"angle"``,
                            ``"total"`` to their per-batch averages (float).
    """
    student_model.train()
    teacher_model.eval()  # Guarantee eval mode even if called after evaluate_model

    total_loss_sum: float = 0.0
    component_sums: dict[str, float] = {
        "task": 0.0, "distance": 0.0, "angle": 0.0, "total": 0.0
    }
    num_batches: int = 0

    progress_bar = tqdm(
        data_loader,
        desc="    [batch]",
        leave=False,   # bar disappears after epoch so epoch-level prints stay clean
        unit="batch",
    )

    for windows, labels in progress_bar:
        windows = windows.to(device)
        labels = labels.to(device)

        # Teacher forward pass — no gradient graph needed at all
        with torch.no_grad():
            _, teacher_embeddings = teacher_model(windows)

        optimizer.zero_grad()
        student_predictions, student_embeddings = student_model(windows)

        total_loss, loss_components = criterion(
            predictions=student_predictions,
            true_rul=labels,
            student_embeddings=student_embeddings,
            teacher_embeddings=teacher_embeddings,
        )

        total_loss.backward()

        # Clip before stepping — Transformer attention gradients can spike on
        # short windows where a single timestep dominates the attention weights.
        nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=GRADIENT_CLIP_NORM)

        optimizer.step()

        batch_loss = total_loss.item()
        total_loss_sum += batch_loss
        for key in component_sums:
            component_sums[key] += loss_components[key]
        num_batches += 1
        progress_bar.set_postfix(loss=f"{batch_loss:.4f}")

    avg_total_loss = total_loss_sum / num_batches
    avg_components = {key: val / num_batches for key, val in component_sums.items()}
    return avg_total_loss, avg_components


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------


def run_experiment(
    compression_level: str,
    fd_dataset: str,
    num_epochs: int,
    use_rkd_loss: bool,
    data_dir: str,
    teacher_checkpoint_path: str,
) -> dict:
    """Train one student configuration and return its final evaluation metrics.

    A complete self-contained experiment: loads data, builds models, trains,
    saves the best checkpoint, and prints a results table.  Designed so that
    ``run_all_experiments`` can call this in a loop and aggregate the returned
    dicts into a pandas DataFrame.

    Args:
        compression_level:       One of the keys in ``COMPRESSION_CONFIGS``
                                 (e.g. ``"compression_70pct"``).
        fd_dataset:              C-MAPSS sub-dataset identifier (``"FD001"`` … ``"FD004"``).
        num_epochs:              Total training epochs for this run.
        use_rkd_loss:            If ``True``, train with full RKD (distance + angle).
                                 If ``False``, train with MSE only — the ablation baseline.
        data_dir:                Directory containing raw C-MAPSS text files.
        teacher_checkpoint_path: Path to the ``.pt`` file saved by ``train_teacher.py``.

    Returns:
        Dictionary with keys: ``compression_level``, ``compression_short``,
        ``use_rkd``, ``loss_mode``, ``fd_dataset``, ``num_parameters``,
        ``RMSE``, ``MAE``, ``R2``, ``NASA``, ``best_epoch``, ``checkpoint_path``.
    """
    loss_mode_label = "RKD" if use_rkd_loss else "MSE-only"
    compression_short = compression_level.replace("compression_", "")  # e.g. "70pct"

    print(f"\n{'=' * 65}")
    print(f"  EXPERIMENT  |  {compression_level}  |  {loss_mode_label}  |  {fd_dataset}")
    print(f"{'=' * 65}")

    # -----------------------------------------------------------------------
    # Configuration
    # -----------------------------------------------------------------------
    config = load_config(CONFIG_PATH)
    random_seed: int = config.get("random_seed", 42)
    window_size: int = config.get("window_size", 30)
    rul_cap: int = config.get("rul_cap", 125)
    batch_size: int = config.get("batch_size", 64)
    dropped_sensors: list[str] = config.get("dropped_sensors", DEFAULT_DROPPED_SENSORS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tqdm.write(f"  Device: {device}")

    # Fix all randomness sources so the experiment is reproducible
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    # -----------------------------------------------------------------------
    # Data loading — call preprocess_cmapss directly so we can override
    # fd_dataset without touching the config file.
    # -----------------------------------------------------------------------
    train_windows, train_labels, test_windows, test_labels, _scaler = preprocess_cmapss(
        data_dir=data_dir,
        fd_dataset=fd_dataset,
        dropped_sensors=dropped_sensors,
        window_size=window_size,
        rul_cap=rul_cap,
    )

    def seed_worker(worker_id: int) -> None:
        """Seed each DataLoader worker for reproducible multi-process loading."""
        np.random.seed(random_seed + worker_id)

    train_loader = DataLoader(
        CMAPSSDataset(train_windows, train_labels),
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        CMAPSSDataset(test_windows, test_labels),
        batch_size=batch_size,
        shuffle=False,  # Order must match the ground-truth RUL file
        worker_init_fn=seed_worker,
    )

    # Infer num_features from the data — avoids hardcoding and handles any
    # dropped-sensor config automatically.
    sample_windows, _ = next(iter(train_loader))
    num_features: int = sample_windows.shape[2]

    tqdm.write(
        f"  Features: {num_features}  |  "
        f"Train windows: {len(train_loader.dataset):,}  |  "
        f"Test units: {len(test_loader.dataset)}"
    )

    # -----------------------------------------------------------------------
    # Teacher — load frozen weights
    # -----------------------------------------------------------------------
    teacher_model = load_pretrained_teacher(
        checkpoint_path=teacher_checkpoint_path,
        device=device,
    )
    teacher_total_params = sum(p.numel() for p in teacher_model.parameters())

    # -----------------------------------------------------------------------
    # Student
    # -----------------------------------------------------------------------
    student_arch_config = COMPRESSION_CONFIGS[compression_level]
    student_model = TransformerStudentRUL(
        input_dim=num_features,
        window_size=window_size,
        **student_arch_config,
    ).to(device)

    num_student_params = count_parameters(student_model)
    compression_pct = (1 - num_student_params / teacher_total_params) * 100
    tqdm.write(
        f"  Student params: {num_student_params:,}  "
        f"({100 - compression_pct:.1f}% of teacher, {compression_pct:.1f}% compression)  "
        f"|  Arch: {student_arch_config}"
    )

    # -----------------------------------------------------------------------
    # Loss function
    # -----------------------------------------------------------------------
    if use_rkd_loss:
        criterion = RKDLoss(
            lambda_task=LAMBDA_TASK,
            lambda_distance=LAMBDA_DISTANCE,
            lambda_angle=LAMBDA_ANGLE,
        )
    else:
        # Ablation baseline: setting both relational lambdas to 0 makes
        # RKDLoss compute only MSE — exactly equivalent to plain supervision.
        # Using the same class preserves the loss_components dict structure
        # so logging code is identical for both modes.
        criterion = RKDLoss(
            lambda_task=LAMBDA_TASK,
            lambda_distance=0.0,
            lambda_angle=0.0,
        )

    # -----------------------------------------------------------------------
    # Optimizer and scheduler
    # -----------------------------------------------------------------------
    optimizer = Adam(student_model.parameters(), lr=LEARNING_RATE)
    # Halve LR every SCHEDULER_STEP_SIZE epochs — distillation loss landscapes
    # often have sharp minima that benefit from a decaying learning rate.
    scheduler = StepLR(optimizer, step_size=SCHEDULER_STEP_SIZE, gamma=SCHEDULER_GAMMA)

    # -----------------------------------------------------------------------
    # Checkpoint path
    # -----------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    loss_tag = "rkd" if use_rkd_loss else "mse"
    dataset_tag = fd_dataset.lower()
    checkpoint_filename = f"student_{compression_short}_{loss_tag}_{dataset_tag}.pt"
    checkpoint_path = os.path.join(RESULTS_DIR, checkpoint_filename)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    best_test_rmse: float = float("inf")
    best_epoch: int = 0

    epoch_bar = tqdm(
        range(1, num_epochs + 1),
        desc=f"  [{compression_short} {loss_tag}]",
        unit="epoch",
    )

    for epoch in epoch_bar:
        avg_total_loss, avg_components = train_one_epoch(
            student_model=student_model,
            teacher_model=teacher_model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_bar.set_postfix(loss=f"{avg_total_loss:.4f}", lr=f"{current_lr:.1e}")

        is_eval_epoch = (epoch % EVAL_EVERY_N_EPOCHS == 0) or (epoch == num_epochs)

        if is_eval_epoch:
            test_metrics = evaluate_model(student_model, test_loader, device)
            test_rmse = test_metrics["RMSE"]
            test_nasa = test_metrics["NASA"]

            tqdm.write(
                f"  Epoch {epoch:>3}/{num_epochs} | "
                f"Loss {avg_total_loss:.4f} "
                f"[task={avg_components['task']:.3f} "
                f"dist={avg_components['distance']:.3f} "
                f"ang={avg_components['angle']:.3f}] | "
                f"RMSE {test_rmse:.4f} | "
                f"NASA {test_nasa:.2f} | "
                f"LR {current_lr:.2e}"
            )

            if test_rmse < best_test_rmse:
                best_test_rmse = test_rmse
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": student_model.state_dict(),
                        "test_rmse": test_rmse,
                        # Save constructor args so the checkpoint is self-contained
                        # — anyone can reload without knowing the original config.
                        "student_config": {
                            "input_dim": num_features,
                            "window_size": window_size,
                            **student_arch_config,
                        },
                        "experiment_meta": {
                            "compression_level": compression_level,
                            "use_rkd_loss": use_rkd_loss,
                            "fd_dataset": fd_dataset,
                        },
                    },
                    checkpoint_path,
                )
                tqdm.write(
                    f"  --> Best saved: RMSE {best_test_rmse:.4f} (epoch {best_epoch})"
                )

    # -----------------------------------------------------------------------
    # Final evaluation using the best checkpoint
    # -----------------------------------------------------------------------
    tqdm.write(f"\n  Reloading best checkpoint (epoch {best_epoch}) ...")
    best_checkpoint = torch.load(checkpoint_path, map_location=device)
    student_model.load_state_dict(best_checkpoint["model_state_dict"])
    final_metrics = evaluate_model(student_model, test_loader, device)

    # -----------------------------------------------------------------------
    # Print final results table
    # -----------------------------------------------------------------------
    divider = "  " + "=" * 55
    tqdm.write("\n" + divider)
    tqdm.write(f"  FINAL  |  {compression_level}  |  {loss_mode_label}  |  {fd_dataset}")
    tqdm.write(divider)
    metric_display = {"RMSE": "RMSE", "MAE": "MAE", "R2": "R²", "NASA": "NASA Score"}
    for key, display_name in metric_display.items():
        tqdm.write(f"  {display_name:<16} {final_metrics[key]:>12.4f}")
    tqdm.write(f"  {'Parameters':<16} {num_student_params:>12,}")
    tqdm.write(f"  {'Best Epoch':<16} {best_epoch:>12}")
    tqdm.write(f"  {'Checkpoint':<16}  {checkpoint_path}")
    tqdm.write(divider + "\n")

    return {
        "compression_level": compression_level,
        "compression_short": compression_short,
        "use_rkd": use_rkd_loss,
        "loss_mode": loss_mode_label,
        "fd_dataset": fd_dataset,
        "num_parameters": num_student_params,
        "teacher_params": teacher_total_params,
        "compression_pct": compression_pct,
        "RMSE": final_metrics["RMSE"],
        "MAE": final_metrics["MAE"],
        "R2": final_metrics["R2"],
        "NASA": final_metrics["NASA"],
        "best_epoch": best_epoch,
        "checkpoint_path": checkpoint_path,
    }


# ---------------------------------------------------------------------------
# Full experiment suite
# ---------------------------------------------------------------------------


def run_all_experiments() -> pd.DataFrame:
    """Run all 6 experiments (3 compression levels × 2 loss modes) sequentially.

    Iterates over every entry in ``COMPRESSION_CONFIGS`` paired with
    ``use_rkd_loss=True`` and ``use_rkd_loss=False``.  Results from each call
    to ``run_experiment`` are collected, saved to a CSV, and printed as a
    formatted comparison table so the paper table can be assembled directly.

    Returns:
        pandas DataFrame with one row per experiment and columns for every
        metric, parameter count, and experiment identifier.
    """
    config = load_config(CONFIG_PATH)
    fd_dataset: str = config.get("fd_dataset", "FD001")
    data_dir: str = config.get("data_dir", "data/raw")
    checkpoint_dir: str = config.get("checkpoint_dir", "checkpoints")
    teacher_checkpoint_path = os.path.join(checkpoint_dir, TEACHER_CHECKPOINT_FILENAME)

    print("\n" + "=" * 65)
    print("  RUNNING ALL 6 STUDENT EXPERIMENTS")
    print(f"  Dataset:  {fd_dataset}")
    print(f"  Teacher:  {teacher_checkpoint_path}")
    print(f"  Epochs:   {DEFAULT_NUM_EPOCHS}  |  LR: {LEARNING_RATE}  |  Results: {RESULTS_DIR}/")
    print("=" * 65)

    all_results: list[dict] = []

    # Inner loop order: RKD first, then ablation — keeps related rows adjacent
    # in the CSV and makes the comparison table easier to read.
    for compression_level in COMPRESSION_CONFIGS:
        for use_rkd in [True, False]:
            result = run_experiment(
                compression_level=compression_level,
                fd_dataset=fd_dataset,
                num_epochs=DEFAULT_NUM_EPOCHS,
                use_rkd_loss=use_rkd,
                data_dir=data_dir,
                teacher_checkpoint_path=teacher_checkpoint_path,
            )
            all_results.append(result)

    # -----------------------------------------------------------------------
    # Teacher baseline evaluation
    # -----------------------------------------------------------------------
    print("\n  Evaluating teacher baseline ...")
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _config = load_config(CONFIG_PATH)
    _dropped = _config.get("dropped_sensors", DEFAULT_DROPPED_SENSORS)
    _window_size = _config.get("window_size", 30)
    _rul_cap = _config.get("rul_cap", 125)
    _batch_size = _config.get("batch_size", 64)

    from shared.dataset import CMAPSSDataset, preprocess_cmapss
    _, _, _test_windows, _test_labels, _ = preprocess_cmapss(
        data_dir=data_dir,
        fd_dataset=fd_dataset,
        dropped_sensors=_dropped,
        window_size=_window_size,
        rul_cap=_rul_cap,
    )
    from torch.utils.data import DataLoader as _DL
    _test_loader = _DL(
        CMAPSSDataset(_test_windows, _test_labels),
        batch_size=_batch_size,
        shuffle=False,
    )
    _teacher = load_pretrained_teacher(teacher_checkpoint_path, _device)
    _teacher_params = sum(p.numel() for p in _teacher.parameters())
    _teacher_metrics = evaluate_model(_teacher, _test_loader, _device)

    teacher_row = {
        "compression_level": "teacher",
        "compression_short": "Teacher",
        "use_rkd": False,
        "loss_mode": "CNN-LSTM",
        "fd_dataset": fd_dataset,
        "num_parameters": _teacher_params,
        "teacher_params": _teacher_params,
        "compression_pct": 0.0,
        "RMSE": _teacher_metrics["RMSE"],
        "MAE":  _teacher_metrics["MAE"],
        "R2":   _teacher_metrics["R2"],
        "NASA": _teacher_metrics["NASA"],
        "best_epoch": None,
        "checkpoint_path": teacher_checkpoint_path,
    }

    # -----------------------------------------------------------------------
    # Save CSV (teacher row first, then all students)
    # -----------------------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "results_summary_v2.csv")
    results_df = pd.DataFrame([teacher_row] + all_results)
    results_df.to_csv(csv_path, index=False)

    # -----------------------------------------------------------------------
    # Print comparison table
    # -----------------------------------------------------------------------
    cw = {
        "model":  14,
        "mode":   10,
        "params": 10,
        "compr":  12,
        "rmse":    8,
        "mae":     8,
        "r2":      8,
        "nasa":   11,
    }
    total_width = sum(cw.values()) + len(cw) + 2
    divider = "=" * total_width

    def _row(model, mode, params, compr, rmse, mae, r2, nasa):
        return (
            f"  {model:<{cw['model']}} "
            f"{mode:<{cw['mode']}} "
            f"{params:>{cw['params']}} "
            f"{compr:>{cw['compr']}} "
            f"{rmse:>{cw['rmse']}} "
            f"{mae:>{cw['mae']}} "
            f"{r2:>{cw['r2']}} "
            f"{nasa:>{cw['nasa']}}"
        )

    print("\n" + divider)
    print("  FINAL RESULTS: TEACHER BASELINE vs ALL 6 STUDENTS")
    print(divider)
    print(_row("Model", "Mode", "Params", "Compression", "RMSE", "MAE", "R²", "NASA Score"))
    print("  " + "-" * (total_width - 2))

    # Teacher row
    print(_row(
        "Teacher (CNN-LSTM)", "CNN-LSTM",
        f"{_teacher_params:,}", "0.0%  (ref)",
        f"{_teacher_metrics['RMSE']:.4f}",
        f"{_teacher_metrics['MAE']:.4f}",
        f"{_teacher_metrics['R2']:.4f}",
        f"{_teacher_metrics['NASA']:.2f}",
    ))
    print("  " + "-" * (total_width - 2))

    # Student rows
    for r in all_results:
        model_label = f"Student {r['compression_short']}"
        compr_label = f"{r['compression_pct']:.1f}%"
        print(_row(
            model_label, r["loss_mode"],
            f"{r['num_parameters']:,}", compr_label,
            f"{r['RMSE']:.4f}", f"{r['MAE']:.4f}",
            f"{r['R2']:.4f}", f"{r['NASA']:.2f}",
        ))

    print(divider)
    print(f"\n  Full results saved to: {csv_path}")

    return results_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train Transformer student via Relational Knowledge Distillation "
            "on C-MAPSS turbofan data."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  Run all 6 experiments (default):
    python -m arefin.train_student

  Single experiment with RKD loss:
    python -m arefin.train_student --compression compression_70pct --use_rkd

  MSE-only ablation for the same compression level:
    python -m arefin.train_student --compression compression_70pct
        """,
    )
    parser.add_argument(
        "--compression",
        type=str,
        default=None,
        choices=list(COMPRESSION_CONFIGS.keys()),
        metavar="LEVEL",
        help=(
            "Compression configuration to train. "
            f"Choices: {list(COMPRESSION_CONFIGS.keys())}. "
            "Omit to run all 6 experiments."
        ),
    )
    parser.add_argument(
        "--use_rkd",
        action="store_true",
        default=False,
        help=(
            "Enable RKD distance and angle losses on top of task MSE. "
            "Without this flag, trains with MSE only (ablation baseline)."
        ),
    )
    args = parser.parse_args()

    if args.compression is None:
        # No specific experiment requested — run the full suite
        run_all_experiments()
    else:
        config = load_config(CONFIG_PATH)
        run_experiment(
            compression_level=args.compression,
            fd_dataset=config.get("fd_dataset", "FD001"),
            num_epochs=DEFAULT_NUM_EPOCHS,
            use_rkd_loss=args.use_rkd,
            data_dir=config.get("data_dir", "data/raw"),
            teacher_checkpoint_path=os.path.join(
                config.get("checkpoint_dir", "checkpoints"),
                TEACHER_CHECKPOINT_FILENAME,
            ),
        )
