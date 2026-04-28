"""
Lightweight Transformer encoder student model for RUL regression with RKD.

Design rationale — why Transformer, why here
---------------------------------------------
The teacher (shared/teacher.py) uses a CNN → LSTM pipeline: convolutions
extract local feature interactions, the LSTM integrates them left-to-right
with recurrent hidden state.  This student uses a Transformer encoder instead,
which gives three complementary properties:

1.  **Non-local attention in one layer.**
    Self-attention connects every pair of timesteps directly, regardless of
    distance.  A sensor anomaly at window step 3 can influence the representation
    at step 28 inside a single encoder layer.  CNN and LSTM need multiple layers
    (or long sequence unrolling) to achieve the same receptive field.

2.  **Architecture diversity for the ablation.**
    Arefin's student, Isak's student, and Samsul's student are intentionally
    built on different inductive biases.  Comparing their post-distillation
    RMSE scores isolates the effect of architecture choice, not just the RKD
    loss itself.

3.  **Global average pooling (GAP) embedding.**
    Instead of taking the final hidden state (as the LSTM teacher does), we
    average all T timestep representations before the regression head.  GAP
    is less sensitive to the arbitrary right edge of a sliding window and
    aggregates degradation evidence from every observed cycle.  This is the
    vector passed to RKDLoss as the student embedding.

Model sizes are kept small (32–128 d_model) because C-MAPSS windows are
short (30 steps) and the output is a scalar.  Full-scale Transformers would
overfit without heavy regularisation on this dataset.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Student model
# ---------------------------------------------------------------------------


class TransformerStudentRUL(nn.Module):
    """Transformer encoder student model for RUL regression.

    A compact, attention-based alternative to the CNN-LSTM teacher.  The model
    projects raw sensor windows into a ``d_model``-dimensional space, adds
    learned positional encodings, passes the sequence through stacked
    Transformer encoder layers, then collapses the temporal dimension via
    global average pooling to produce a fixed-length embedding for regression.

    The ``forward`` method returns ``(rul_prediction, embedding_vector)``,
    matching the teacher's interface exactly so that :class:`RKDLoss`,
    ``evaluate_model``, and all shared utilities work without modification.

    Args:
        input_dim:          Number of sensor/setting features per timestep.
                            Inferred from the dataset at runtime; default 14
                            matches FD001 after dropping the 7 low-variance sensors
                            (but pass the actual value from the data loader).
        d_model:            Internal Transformer dimension.  All attention
                            projections, feedforward layers, and the final
                            embedding have this width.
        num_heads:          Number of parallel attention heads.  Must divide
                            ``d_model`` evenly so that each head has dimension
                            ``d_model // num_heads``.
        num_encoder_layers: Number of stacked TransformerEncoderLayer blocks.
        feedforward_dim:    Dimension of the feedforward sublayer inside each
                            encoder block.  Defaults to ``d_model * 4``, which
                            follows the original "Attention is All You Need"
                            ratio and is the PyTorch default.
        dropout:            Dropout probability used inside the encoder layers
                            (applied after attention and after feedforward).
        window_size:        Length of the input time-series window.  Required
                            to initialise the learned positional encoding
                            parameter; must match the ``window_size`` in
                            ``config/default.yaml`` (default 30).

    Raises:
        ValueError: If ``num_heads`` does not divide ``d_model`` evenly.
    """

    def __init__(
        self,
        input_dim: int = 14,
        d_model: int = 64,
        num_heads: int = 4,
        num_encoder_layers: int = 2,
        feedforward_dim: Optional[int] = None,
        dropout: float = 0.1,
        window_size: int = 30,
    ) -> None:
        """Instantiate all sub-modules and validate head/dimension compatibility.

        Args:
            input_dim:          Sensor feature count per timestep.
            d_model:            Transformer working dimension.
            num_heads:          Number of attention heads (must divide d_model).
            num_encoder_layers: Number of stacked encoder layers.
            feedforward_dim:    FFN inner dimension; defaults to d_model * 4.
            dropout:            Dropout probability inside encoder layers.
            window_size:        Input sequence length (for positional encoding).
        """
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads}). "
                f"Each attention head operates on d_model // num_heads = "
                f"{d_model} // {num_heads} dimensions, which must be a whole number."
            )

        # Resolve feedforward_dim default here because Python does not allow
        # default arguments that reference other parameters.
        actual_feedforward_dim: int = (
            feedforward_dim if feedforward_dim is not None else d_model * 4
        )

        # Expose embedding_dim so RKDLoss and distillation scripts can read
        # the student's representation size without importing d_model separately.
        self.embedding_dim: int = d_model

        # ------------------------------------------------------------------
        # Input projection — maps raw sensor features into the Transformer's
        # working dimension.  Sensors have heterogeneous physical units after
        # min-max normalisation; this linear layer learns a common embedding
        # space before attention is applied.
        # ------------------------------------------------------------------
        self.input_projection = nn.Linear(input_dim, d_model)

        # ------------------------------------------------------------------
        # Learned positional encoding — shape (1, window_size, d_model).
        #
        # WHY positional encoding matters for engine degradation:
        # Self-attention is permutation-invariant by design: shuffling the 30
        # timesteps produces identical attention weights.  But cycle 1 vs
        # cycle 30 in a window carry very different RUL signal — cycle 30 is
        # the most recent observation and closest to the ground-truth RUL.
        # Without positional information, the model cannot distinguish "early
        # in window" from "late in window".
        #
        # WHY learned (not sinusoidal):
        # Sinusoidal encodings were designed for arbitrarily long, variable-
        # length sequences.  Our windows are short and fixed (30 steps), so
        # the network can simply memorise a useful position representation for
        # each of the 30 slots.  Learned encodings also adapt to the non-uniform
        # information density of degradation signals (late cycles are noisier).
        # ------------------------------------------------------------------
        self.positional_encoding = nn.Parameter(
            torch.zeros(1, window_size, d_model)
        )
        # Initialise with small values so early training resembles a model
        # without positional bias; the encodings grow meaningful as training
        # provides gradient signal about which positions matter.
        nn.init.trunc_normal_(self.positional_encoding, std=0.02)

        # ------------------------------------------------------------------
        # Transformer encoder — stacked self-attention + feedforward blocks.
        # batch_first=True keeps shapes as (batch, time, features) throughout,
        # matching the (B, T, F) convention used by the rest of the codebase.
        # ------------------------------------------------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=actual_feedforward_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
        )

        # ------------------------------------------------------------------
        # Regression head — a single linear layer mapping the d_model-
        # dimensional GAP embedding to a scalar RUL estimate.  Deliberately
        # kept shallow: the encoder is responsible for learning representations;
        # the head only translates them to the output scale.
        # ------------------------------------------------------------------
        self.regression_head = nn.Linear(d_model, 1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the forward pass and return a (prediction, embedding) pair.

        Args:
            x: Float tensor of shape ``(batch_size, window_size, input_dim)``
               containing normalised sensor readings for one batch of windows.

        Returns:
            Tuple of:
                rul_prediction:   Shape ``(batch_size, 1)``.  Scalar RUL
                                  estimate for each engine window.
                embedding_vector: Shape ``(batch_size, d_model)``.  The global
                                  average-pooled Transformer output — this is
                                  the vector passed to :class:`RKDLoss` as the
                                  student embedding.
        """
        # Project from sensor-feature space into the Transformer's working dim
        projected = self.input_projection(x)              # (B, T, d_model)

        # Add positional encoding so attention heads know which timestep is which
        # inside the window.  The encoding broadcasts over the batch dimension.
        projected = projected + self.positional_encoding  # (B, T, d_model)

        # Run through all stacked self-attention + feedforward encoder blocks
        encoded = self.transformer_encoder(projected)     # (B, T, d_model)

        # Global average pooling over the time dimension.
        # This is the embedding used by RKDLoss to compute pairwise distances
        # and angles between engine sequences in the student's representation
        # space.  Averaging (rather than taking the final token) ensures every
        # observed cycle contributes to the sequence-level representation.
        embedding_vector = encoded.mean(dim=1)            # (B, d_model)

        rul_prediction = self.regression_head(embedding_vector)  # (B, 1)

        return rul_prediction, embedding_vector


# ---------------------------------------------------------------------------
# Pre-defined compression configurations
# ---------------------------------------------------------------------------

# d_model and num_encoder_layers are the two primary knobs for model size:
#
#   d_model — controls width.  Attention projections scale as O(d_model²)
#   (Q, K, V, and output matrices each have d_model × d_model weights).
#   The feedforward sublayer scales as O(d_model × feedforward_dim) = O(d_model²)
#   since feedforward_dim defaults to 4 × d_model.  Halving d_model therefore
#   reduces per-layer parameters by roughly 4×.
#
#   num_encoder_layers — controls depth.  Each layer adds approximately the
#   same parameter count (≈ 12 × d_model² for standard FFN ratio), so adding
#   or removing layers scales the total linearly.
#
# Together, a model with d_model=32 and 1 layer has ~4² × 3 ≈ 48× fewer
# parameters than a d_model=128, 3-layer model, giving a wide compression range.
# The exact ratio relative to the CNN-LSTM teacher can be measured with
# count_parameters(); these names are approximate design targets.
COMPRESSION_CONFIGS: dict[str, dict[str, int]] = {
    # ~50% of teacher parameters (d=72, 2 layers → ~50.8% of teacher).
    # Two-layer encoder retains enough depth for useful attention hierarchies
    # while staying at roughly half the teacher's parameter budget.
    "compression_50pct": {
        "d_model": 72,
        "num_heads": 4,
        "num_encoder_layers": 2,
    },
    # ~30% of teacher parameters (d=56, 2 layers → ~31.1% of teacher).
    # Narrower attention dimension, same depth as the 50pct config; tests
    # how much compression the RKD loss can absorb before accuracy degrades.
    "compression_70pct": {
        "d_model": 56,
        "num_heads": 4,
        "num_encoder_layers": 2,
    },
    # ~10% of teacher parameters (d=44, 1 layer → ~10.2% of teacher).
    # Single encoder layer at minimal width; extreme capacity constraint that
    # isolates whether RKD provides meaningful signal even for tiny students.
    "compression_90pct": {
        "d_model": 44,
        "num_heads": 4,
        "num_encoder_layers": 1,
    },
}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Count the total number of trainable parameters in a model.

    Used to compute and report the actual compression ratio between the
    teacher and any student configuration.  Only parameters with
    ``requires_grad=True`` are counted, so a frozen teacher will report 0
    after :func:`load_pretrained_teacher` has been called.

    Args:
        model: Any ``nn.Module`` instance.

    Returns:
        Integer count of trainable scalar parameter values.

    Example::

        teacher_params = count_parameters(teacher)
        student_params = count_parameters(student)
        compression_ratio = 1 - student_params / teacher_params
        print(f"Student is {compression_ratio:.1%} smaller than teacher")
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ---------------------------------------------------------------------------
# Parameter comparison: teacher vs student configs
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    _CHECKPOINT = os.path.join(
        os.path.dirname(__file__), "..", "checkpoints", "teacher_fd001.pt"
    )

    # Load teacher — count ALL parameters (frozen after load, so requires_grad=False).
    from shared.teacher import load_pretrained_teacher

    _device = "cpu"
    _teacher = load_pretrained_teacher(_CHECKPOINT, _device)
    _teacher_params = sum(p.numel() for p in _teacher.parameters())

    print(f"Teacher (CNN-LSTM): {_teacher_params:,} parameters")
    print()

    _ckpt = torch.load(_CHECKPOINT, map_location=_device)
    _input_dim: int = _ckpt["model_config"]["num_features"]

    _col = 24
    print(f"{'Config':<{_col}} {'Params':>10}  {'% of teacher':>13}  {'Actual compression':>19}")
    print("-" * 70)
    for _name, _kw in COMPRESSION_CONFIGS.items():
        _student = TransformerStudentRUL(input_dim=_input_dim, **_kw)
        _n = sum(p.numel() for p in _student.parameters())
        _pct = _n / _teacher_params * 100
        _comp = (1 - _n / _teacher_params) * 100
        print(f"{_name:<{_col}} {_n:>10,}  {_pct:>12.1f}%  {_comp:>18.1f}%")
