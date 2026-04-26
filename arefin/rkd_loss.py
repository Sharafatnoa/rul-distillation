"""
Relational Knowledge Distillation (RKD) loss functions for RUL regression.

Adapted from Park et al., "Relational Knowledge Distillation", CVPR 2019.
Original formulation targets metric learning; this file adapts RKD to
regression on time-series engine sensor data.

The core idea: rather than matching the student's output directly to the
teacher's output, RKD matches the *structure* of the embedding space —
which engine sequences are near each other, and at what angles they relate.
This allows the student to reproduce the teacher's internal representation
of degradation even when the two networks have different sizes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Small constant added to denominators to prevent division-by-zero
# when all embeddings in a batch collapse to the same point.
DISTANCE_EPSILON: float = 1e-8


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def compute_pairwise_distances(embeddings: torch.Tensor) -> torch.Tensor:
    """Compute normalised Euclidean distances between every pair of embeddings.

    Uses ``torch.pdist`` to compute the upper-triangular pairwise distance
    matrix efficiently (no redundant pairs, no self-distances), then divides
    every distance by the batch mean distance.

    Normalisation is critical here: the teacher and student live in different
    embedding spaces (potentially different scales), so raw distances are not
    comparable. Dividing by the mean makes the distance *distribution* scale-
    invariant, so the student is penalised for getting the *relative* spacing
    wrong rather than the absolute magnitude — which it cannot match anyway
    if its embedding dimension differs from the teacher's.

    Args:
        embeddings: Float tensor of shape ``(batch_size, embedding_dim)``.

    Returns:
        1-D float tensor of length ``batch_size * (batch_size - 1) / 2``
        containing the upper-triangular pairwise distances, normalised by
        the mean pairwise distance of this batch.

    Note:
        Park et al. 2019 (§3.1) introduce this distance-preserving criterion.
        The normalisation by mean distance follows their implementation to
        remove the scale dependency between teacher and student spaces.
    """
    # pdist returns upper-triangular distances: (N*(N-1)/2,) — no duplicates
    raw_distances = torch.pdist(embeddings, p=2)

    # Normalise so relative spacing is preserved regardless of embedding scale
    mean_distance = raw_distances.mean()
    normalised_distances = raw_distances / (mean_distance + DISTANCE_EPSILON)

    return normalised_distances


def rkd_distance_loss(
    teacher_embeddings: torch.Tensor,
    student_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Penalise the student for spacing engine sequences differently from the teacher.

    Computes normalised pairwise distances for both teacher and student, then
    returns the Huber (smooth-L1) loss between them.

    If the teacher places two engine units close together in embedding space
    (e.g. two engines with similar degradation trajectories), this loss forces
    the student to do the same — even if the student has a smaller network.
    The student learns *which* sequences are similar, not just the raw RUL value.

    Huber loss is preferred over MSE here because occasional outlier pairs
    (very different RUL values) would dominate an MSE gradient and destabilise
    early training.

    Args:
        teacher_embeddings: Float tensor ``(batch_size, teacher_embedding_dim)``.
            Treated as a fixed target — gradients are not propagated through it.
        student_embeddings: Float tensor ``(batch_size, student_embedding_dim)``.
            Must have the same ``batch_size`` as ``teacher_embeddings``.

    Returns:
        Scalar tensor — Huber loss between the two normalised distance vectors.

    Note:
        Park et al. 2019 (§3.1, Eq. 3): RKD-D loss.
        ``l_δ`` denotes the Huber / smooth-L1 loss.
    """
    # Stop gradients from flowing into the teacher — it is a fixed reference
    with torch.no_grad():
        teacher_distances = compute_pairwise_distances(teacher_embeddings)

    student_distances = compute_pairwise_distances(student_embeddings)

    return F.smooth_l1_loss(student_distances, teacher_distances)


def rkd_angle_loss(
    teacher_embeddings: torch.Tensor,
    student_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Penalise the student for arranging engine-sequence triplets at wrong angles.

    For every ordered triplet of examples (i, j, k) in the batch, computes the
    cosine of the angle at vertex j — i.e. the angle formed between the two
    rays that leave j toward i and toward k:

        e_ij = normalise(emb[i] - emb[j])   # unit vector from j toward i
        e_kj = normalise(emb[k] - emb[j])   # unit vector from j toward k
        angle_at_j(i, j, k) = dot(e_ij, e_kj)   ∈ [-1, 1]

    The loss is the Huber distance between teacher angles and student angles
    over all N³ ordered triplets simultaneously.

    WHY angles capture richer structure than pairwise distances:
    Distances tell the student "these two engines should be close". Angles
    additionally tell it *how* three engines are arranged relative to one
    another.  In the RUL context, picture three engine units in embedding
    space:
      • Engine A  — early degradation, healthy sensors
      • Engine B  — moderate degradation, acting as the vertex j
      • Engine C  — near failure, sensors showing steep wear

    The teacher might learn that A and C lie roughly on opposite sides of B
    along a degradation manifold (angle ≈ π, vectors roughly anti-parallel).
    If the student collapses A and C onto the same side (angle ≈ 0), it has
    lost the ordering information entirely, even if pairwise distances look
    acceptable.  The angle loss prevents this collapse.

    Implementation note — efficient vectorised computation:
    Rather than looping over triplets, we build a difference tensor
    ``diff[j, i] = emb[i] - emb[j]`` (shape N×N×D), normalise each row
    to a unit vector, then use a batched matrix multiplication to compute
    all N² dot products at each vertex j simultaneously, yielding an N×N×N
    angle cube that is flattened to a 1-D vector.

    Args:
        teacher_embeddings: Float tensor ``(batch_size, teacher_embedding_dim)``.
            Treated as a fixed target — no gradients flow through it.
        student_embeddings: Float tensor ``(batch_size, student_embedding_dim)``.

    Returns:
        Scalar tensor — Huber loss between teacher and student angle vectors.

    Note:
        Park et al. 2019 (§3.2, Eq. 4): RKD-A loss.
        The angle at the vertex is a second-order relational statistic that
        captures the global geometric structure of the embedding manifold.
    """
    with torch.no_grad():
        teacher_angles = _compute_angle_vector(teacher_embeddings)

    student_angles = _compute_angle_vector(student_embeddings)

    return F.smooth_l1_loss(student_angles, teacher_angles)


def _compute_angle_vector(embeddings: torch.Tensor) -> torch.Tensor:
    """Compute the flattened vector of all pairwise-angle cosines in a batch.

    For a batch of N embeddings, returns an N³-length vector of cosine values
    where entry [j, i, k] = cos(angle at vertex j between directions j→i and j→k).

    Args:
        embeddings: Float tensor ``(N, D)``.

    Returns:
        1-D float tensor of length ``N³`` containing all angle cosines.
    """
    batch_size = embeddings.size(0)

    # diff[j, i] = emb[i] - emb[j]  — vector pointing FROM j TOWARD i
    # unsqueeze(0): (1, N, D) — will broadcast over the "j" (row) dimension
    # unsqueeze(1): (N, 1, D) — will broadcast over the "i" (col) dimension
    diff = embeddings.unsqueeze(0) - embeddings.unsqueeze(1)   # (N, N, D)

    # Normalise each difference vector to unit length.
    # Zero vectors (when i == j) are mapped to the zero vector by F.normalize,
    # so self-angle terms contribute zero to the loss.
    unit_diff = F.normalize(diff, p=2, dim=2)                  # (N, N, D)

    # For each vertex j (first dimension), compute the N×N matrix of cosine
    # similarities between all pairs of unit vectors leaving j.
    # bmm treats dim-0 as the batch axis:
    #   unit_diff[j] is (N, D); unit_diff[j].T is (D, N)
    #   product[j][i][k] = dot(unit_diff[j,i], unit_diff[j,k])
    #                    = cos(angle at j between j→i and j→k)
    angle_cube = torch.bmm(
        unit_diff,                        # (N, N, D)
        unit_diff.transpose(1, 2),        # (N, D, N)
    )                                     # (N, N, N)

    return angle_cube.view(-1)            # (N³,)


# ---------------------------------------------------------------------------
# Combined loss module
# ---------------------------------------------------------------------------


class RKDLoss(nn.Module):
    """Combined task + Relational Knowledge Distillation loss for RUL regression.

    Computes three components and returns their weighted sum:

    1. **Task loss** (MSE) — supervise the student's RUL prediction directly
       against ground-truth labels.
    2. **Distance loss** (RKD-D) — match the relative spacing of engine
       sequences in the student's embedding space to the teacher's.
    3. **Angle loss** (RKD-A) — match the angular arrangement of every
       triplet of engine sequences.

    Ablation support: setting ``lambda_distance=0`` and ``lambda_angle=0``
    reduces this module to plain supervised MSE training, providing a
    natural baseline for ablation studies that isolate the contribution of
    each distillation term.

    Args:
        lambda_task:     Weight for the MSE regression loss.
        lambda_distance: Weight for the RKD-D pairwise distance loss.
            Set to 0 to ablate distance distillation entirely.
        lambda_angle:    Weight for the RKD-A angle loss.
            Set to 0 to ablate angle distillation entirely.

    Note:
        Park et al. 2019 found ``lambda_angle = 2 × lambda_distance`` optimal
        for metric learning tasks. These defaults are carried over as a starting
        point, but regression on time-series data is a different regime — treat
        them as initial values and tune via grid search or ablation.
    """

    def __init__(
        self,
        lambda_task: float = 1.0,
        lambda_distance: float = 1.0,
        lambda_angle: float = 2.0,
    ) -> None:
        """Store loss weights and instantiate the task loss criterion.

        Args:
            lambda_task:     Scalar weight for MSE task loss.
            lambda_distance: Scalar weight for RKD-D distance loss.
            lambda_angle:    Scalar weight for RKD-A angle loss.
        """
        super().__init__()
        self.lambda_task = lambda_task
        self.lambda_distance = lambda_distance
        self.lambda_angle = lambda_angle

        self.task_criterion = nn.MSELoss()

    def forward(
        self,
        predictions: torch.Tensor,
        true_rul: torch.Tensor,
        student_embeddings: torch.Tensor,
        teacher_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the total RKD loss and return a breakdown for logging.

        Args:
            predictions:        Student RUL predictions, shape ``(B,)`` or ``(B, 1)``.
            true_rul:           Ground-truth RUL labels, shape ``(B,)``.
            student_embeddings: Student's last-layer embeddings, shape ``(B, D_s)``.
            teacher_embeddings: Teacher's last-layer embeddings, shape ``(B, D_t)``.
                                Gradients are not propagated through these inside the
                                relational loss functions.

        Returns:
            Tuple of:
                total_loss:       Differentiable scalar tensor — pass to
                                  ``loss.backward()``.
                loss_components:  Dictionary with float values for each term:
                                  ``{"task", "distance", "angle", "total"}``.
                                  Use this for TensorBoard / print logging.
        """
        # Squeeze (B, 1) → (B,) so shape matches the label tensor
        task_loss = self.task_criterion(predictions.squeeze(dim=-1), true_rul)

        # Initialise relational terms as zero so the dict always has all keys,
        # even when a term is ablated (lambda = 0 skips the expensive computation)
        device = predictions.device
        distance_loss = torch.tensor(0.0, device=device)
        angle_loss = torch.tensor(0.0, device=device)

        if self.lambda_distance != 0.0:
            distance_loss = rkd_distance_loss(teacher_embeddings, student_embeddings)

        if self.lambda_angle != 0.0:
            angle_loss = rkd_angle_loss(teacher_embeddings, student_embeddings)

        total_loss = (
            self.lambda_task * task_loss
            + self.lambda_distance * distance_loss
            + self.lambda_angle * angle_loss
        )

        # Detach to plain Python floats for logging — do not log tensors directly
        # or they will accumulate computation graphs and exhaust GPU memory.
        loss_components: dict[str, float] = {
            "task":     task_loss.item(),
            "distance": distance_loss.item(),
            "angle":    angle_loss.item(),
            "total":    total_loss.item(),
        }

        return total_loss, loss_components
