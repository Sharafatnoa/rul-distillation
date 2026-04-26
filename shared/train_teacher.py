"""
Standalone training script for the TeacherCNNLSTM model.

Run from the project root:
    python -m shared.train_teacher
    # or equivalently:
    python shared/train_teacher.py
"""

from __future__ import annotations

import os
import sys

# Make the project root importable when the script is run directly
# (i.e. python shared/train_teacher.py). Has no effect when run as a module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from shared.dataset import get_dataloaders, load_config
from shared.metrics import evaluate_model
from shared.teacher import TeacherCNNLSTM

# ---------------------------------------------------------------------------
# Training hyperparameters — all as named constants, never as magic numbers
# ---------------------------------------------------------------------------
DROPOUT_RATE: float = 0.2
LEARNING_RATE: float = 1e-3
NUM_EPOCHS: int = 100
SCHEDULER_STEP_SIZE: int = 30   # halve LR every this many epochs
SCHEDULER_GAMMA: float = 0.5
GRADIENT_CLIP_NORM: float = 1.0
EVAL_EVERY_N_EPOCHS: int = 10
CHECKPOINT_FILENAME: str = "teacher_fd001.pt"
CONFIG_PATH: str = "config/default.yaml"


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: TeacherCNNLSTM,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.MSELoss,
    device: torch.device,
    epoch_number: int,
) -> float:
    """Run one full pass over the training set and return the average MSE loss.

    Gradient clipping is applied before each optimiser step to prevent the
    exploding-gradient problem that commonly affects stacked LSTMs on long
    sequences.

    Args:
        model:               TeacherCNNLSTM instance to train.
        train_loader:        DataLoader yielding (window, rul_label) batches.
        optimizer:           Adam optimiser holding the model's parameters.
        loss_fn:             MSELoss criterion.
        device:              Device the model and data should live on.
        epoch_number:        Current epoch index, used only for the tqdm label.

    Returns:
        Average MSE loss across all batches in this epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch_number:>3}/{NUM_EPOCHS} [train]",
        leave=False,
        unit="batch",
    )

    for windows, labels in progress_bar:
        windows = windows.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        rul_predictions, _embedding = model(windows)

        # Squeeze (batch, 1) → (batch,) so shapes match the (batch,) labels
        loss = loss_fn(rul_predictions.squeeze(dim=-1), labels)
        loss.backward()

        # Clip before stepping to prevent LSTM gradient explosions
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)

        optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss
        num_batches += 1
        progress_bar.set_postfix(loss=f"{batch_loss:.4f}")

    return total_loss / num_batches


# ---------------------------------------------------------------------------
# Evaluation wrapper
# ---------------------------------------------------------------------------


def evaluate_epoch(
    model: TeacherCNNLSTM,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate the model on the full test set using the shared metric functions.

    Delegates entirely to ``shared.metrics.evaluate_model`` so that the numbers
    produced here are identical to those any other group member would compute.

    Args:
        model:       TeacherCNNLSTM to evaluate (will be set to eval mode internally).
        test_loader: DataLoader for the test split.
        device:      Device the model lives on.

    Returns:
        Dictionary with keys ``'RMSE'``, ``'MAE'``, ``'R2'``, ``'NASA'``.
    """
    return evaluate_model(model=model, data_loader=test_loader, device=device)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Load data, train the teacher for NUM_EPOCHS, and save the best checkpoint.

    Training flow:
      1. Parse config and resolve device.
      2. Build DataLoaders; infer num_features from the first batch.
      3. Instantiate model, optimiser, scheduler, and loss.
      4. Train for NUM_EPOCHS; evaluate every EVAL_EVERY_N_EPOCHS epochs.
      5. Save a checkpoint whenever test RMSE improves.
      6. Reload the best checkpoint and print a final summary table.
    """
    config = load_config(CONFIG_PATH)
    fd_dataset: str = config.get("fd_dataset", "FD001")
    checkpoint_dir: str = config.get("checkpoint_dir", "checkpoints")
    checkpoint_path: str = os.path.join(checkpoint_dir, CHECKPOINT_FILENAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device   : {device}")
    print(f"Dataset  : {fd_dataset}")
    print(f"Epochs   : {NUM_EPOCHS}  |  LR: {LEARNING_RATE}  |  Dropout: {DROPOUT_RATE}")
    print("-" * 60)

    train_loader, test_loader, _scaler = get_dataloaders(CONFIG_PATH)

    # Peek at one batch to learn the actual feature count from the data —
    # avoids hardcoding a number that would silently break on a different config.
    sample_windows, _sample_labels = next(iter(train_loader))
    num_features: int = sample_windows.shape[2]
    window_size: int = sample_windows.shape[1]

    print(f"Window size  : {window_size}")
    print(f"Num features : {num_features}")
    print(f"Train batches: {len(train_loader)}  |  Test units: {len(test_loader.dataset)}")
    print("-" * 60)

    model = TeacherCNNLSTM(
        num_features=num_features,
        dropout_rate=DROPOUT_RATE,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    # StepLR halves the learning rate every SCHEDULER_STEP_SIZE epochs.
    # Decaying LR helps the model settle into a sharp minimum after broad
    # exploration early in training.
    scheduler = StepLR(optimizer, step_size=SCHEDULER_STEP_SIZE, gamma=SCHEDULER_GAMMA)

    loss_fn = nn.MSELoss()

    os.makedirs(checkpoint_dir, exist_ok=True)

    best_test_rmse: float = float("inf")
    best_epoch: int = 0

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    for epoch in range(1, NUM_EPOCHS + 1):
        avg_train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch_number=epoch,
        )
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        is_eval_epoch = (epoch % EVAL_EVERY_N_EPOCHS == 0) or (epoch == NUM_EPOCHS)

        if is_eval_epoch:
            test_metrics = evaluate_epoch(model, test_loader, device)
            test_rmse = test_metrics["RMSE"]
            test_nasa = test_metrics["NASA"]

            print(
                f"Epoch {epoch:>3}/{NUM_EPOCHS} | "
                f"Train Loss: {avg_train_loss:>9.4f} | "
                f"Test RMSE: {test_rmse:>7.4f} | "
                f"Test NASA: {test_nasa:>10.2f} | "
                f"LR: {current_lr:.2e}"
            )

            if test_rmse < best_test_rmse:
                best_test_rmse = test_rmse
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "test_rmse": test_rmse,
                        # Save constructor args so load_pretrained_teacher can
                        # rebuild the model without any out-of-band information.
                        "model_config": {
                            "num_features": num_features,
                            "dropout_rate": DROPOUT_RATE,
                        },
                    },
                    checkpoint_path,
                )
                print(f"  --> Best model saved  (RMSE: {best_test_rmse:.4f}, epoch {best_epoch})")
        else:
            print(
                f"Epoch {epoch:>3}/{NUM_EPOCHS} | "
                f"Train Loss: {avg_train_loss:>9.4f} | "
                f"LR: {current_lr:.2e}"
            )

    # -----------------------------------------------------------------------
    # Final evaluation using the best saved checkpoint
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"Loading best checkpoint (epoch {best_epoch}, RMSE {best_test_rmse:.4f}) ...")
    best_checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    final_metrics = evaluate_epoch(model, test_loader, device)

    print("=" * 60)
    print("  FINAL EVALUATION  —  best checkpoint")
    print("=" * 60)
    metric_display_names = {"RMSE": "RMSE", "MAE": "MAE", "R2": "R²", "NASA": "NASA Score"}
    for key, display_name in metric_display_names.items():
        print(f"  {display_name:<14} {final_metrics[key]:>12.4f}")
    print(f"  {'Best Epoch':<14} {best_epoch:>12}")
    print(f"  {'Checkpoint':<14}  {checkpoint_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
