"""
CNN-LSTM teacher model for RUL prediction on the C-MAPSS dataset.

This model acts as the pre-trained teacher in the knowledge distillation pipeline.
Its forward() returns both a RUL prediction and an intermediate embedding so that
student models can learn from both the output and the internal representation.
"""

from __future__ import annotations

import os
from typing import Union

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Architecture constants — change only with group agreement, as any change
# invalidates existing checkpoints and requires retraining the teacher.
# ---------------------------------------------------------------------------
CNN_NUM_CHANNELS: int = 64
CNN_KERNEL_SIZE: int = 3
CNN_PADDING: int = 1

LSTM_HIDDEN_SIZE: int = 128
LSTM_NUM_LAYERS: int = 2

HEAD_HIDDEN_SIZE: int = 64


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------


class TeacherCNNLSTM(nn.Module):
    """CNN-LSTM teacher model for RUL regression on sliding-window sensor data.

    Architecture (in forward-pass order):
      1. CNN block — two Conv1d layers extract local temporal patterns.
         Operates along the time axis; features act as channels.
      2. LSTM block — two stacked LSTM layers capture long-range temporal
         dependencies across the full window.
      3. Embedding — the hidden state at the final timestep summarises the
         entire sequence into a fixed-length vector.
      4. Regression head — maps the embedding to a scalar RUL estimate.

    The forward pass returns ``(rul_prediction, embedding_vector)`` so that
    distillation students can align to both the output and the representation.

    Args:
        num_features: Number of sensor/setting features per time step.
            Inferred from the dataset at runtime; do not hardcode.
        dropout_rate: Dropout probability applied after CNN layers and inside
            the regression head. Also used as inter-layer LSTM dropout.
    """

    def __init__(self, num_features: int, dropout_rate: float = 0.2) -> None:
        """Build all sub-modules and store the embedding dimensionality.

        Args:
            num_features: Number of input features at each time step.
            dropout_rate: Dropout probability for regularisation.
        """
        super().__init__()

        # Expose embedding_dim as a public attribute so distillation code can
        # read the teacher's representation size without hardcoding 128.
        self.embedding_dim: int = LSTM_HIDDEN_SIZE

        # CNN block — Conv1d expects (batch, channels, length), so the caller
        # must permute from (batch, time, features) before passing to this block.
        self.cnn_block = nn.Sequential(
            nn.Conv1d(num_features, CNN_NUM_CHANNELS, kernel_size=CNN_KERNEL_SIZE, padding=CNN_PADDING),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(CNN_NUM_CHANNELS, CNN_NUM_CHANNELS, kernel_size=CNN_KERNEL_SIZE, padding=CNN_PADDING),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        # LSTM captures ordering and long-term trends that the CNN misses.
        # The internal dropout applies between LSTM layers (not after the last),
        # which is PyTorch's standard behaviour for num_layers > 1.
        self.lstm = nn.LSTM(
            input_size=CNN_NUM_CHANNELS,
            hidden_size=LSTM_HIDDEN_SIZE,
            num_layers=LSTM_NUM_LAYERS,
            batch_first=True,
            dropout=dropout_rate,
        )

        # Regression head projects the embedding to a scalar RUL estimate.
        self.regression_head = nn.Sequential(
            nn.Linear(LSTM_HIDDEN_SIZE, HEAD_HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(HEAD_HIDDEN_SIZE, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute RUL prediction and embedding for a batch of sensor windows.

        Args:
            x: Float tensor of shape (batch_size, window_size, num_features).

        Returns:
            Tuple of:
                rul_prediction:   Shape (batch_size, 1). Scalar RUL estimate
                                  per engine unit.
                embedding_vector: Shape (batch_size, embedding_dim). The LSTM
                                  hidden state at the final timestep — used by
                                  student models as a distillation target.
        """
        # Conv1d requires (batch, features, time) — swap the last two dims
        cnn_input = x.permute(0, 2, 1)                    # (B, F, T)
        cnn_output = self.cnn_block(cnn_input)             # (B, CNN_CHANNELS, T)

        # Restore to (batch, time, channels) for the LSTM
        lstm_input = cnn_output.permute(0, 2, 1)           # (B, T, CNN_CHANNELS)
        lstm_output, _hidden = self.lstm(lstm_input)       # (B, T, LSTM_HIDDEN_SIZE)

        # The last timestep aggregates information from the entire window and
        # represents the engine's most recent degradation state.
        embedding_vector = lstm_output[:, -1, :]           # (B, LSTM_HIDDEN_SIZE)

        rul_prediction = self.regression_head(embedding_vector)  # (B, 1)

        return rul_prediction, embedding_vector


# ---------------------------------------------------------------------------
# Checkpoint loading for distillation use
# ---------------------------------------------------------------------------


def load_pretrained_teacher(
    checkpoint_path: str,
    device: Union[torch.device, str],
) -> TeacherCNNLSTM:
    """Load a trained teacher from a checkpoint and freeze it for distillation.

    The checkpoint must have been saved by train_teacher.py and must contain:
      - ``model_state_dict``: trained weights
      - ``model_config``:     dict with ``num_features`` and ``dropout_rate``

    Args:
        checkpoint_path: Path to the saved ``.pt`` checkpoint file.
        device: Device to map the model onto (e.g. ``'cpu'``, ``'cuda'``).

    Returns:
        ``TeacherCNNLSTM`` with all parameters frozen, in eval mode, ready
        for use as a fixed reference during knowledge distillation.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Teacher checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint["model_config"]

    model = TeacherCNNLSTM(
        num_features=model_config["num_features"],
        dropout_rate=model_config.get("dropout_rate", 0.2),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Freeze all parameters so the teacher's weights cannot change during
    # distillation. The teacher is a fixed knowledge source — if its weights
    # drifted it would corrupt the soft targets being transferred to the student.
    for parameter in model.parameters():
        parameter.requires_grad = False

    model.eval()
    return model
