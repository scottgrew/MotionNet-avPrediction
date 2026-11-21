"""Denoising loss on decoded positions with masked unobserved steps."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from womd import edm, layout, pca

# PCA whitening makes each coefficient unit variance; EDM sigma_data is 1.
SIGMA_DATA = 1.0


class TrajectoryBasis(NamedTuple):
    """PCA basis tensors for decode in position space."""

    mean: Tensor
    components: Tensor
    variances: Tensor


def trajectory_basis(basis: pca.FutureBasis, k: int) -> TrajectoryBasis:
    """float32 tensors of the leading k rows."""
    return TrajectoryBasis(
        torch.tensor(basis.mean, dtype=torch.float32),
        torch.tensor(basis.components[:k], dtype=torch.float32),
        torch.tensor(basis.variances[:k], dtype=torch.float32),
    )


def decode_positions(basis: TrajectoryBasis, coefficients: Tensor) -> Tensor:
    """Coefficients (..., K) to positions (..., 80, 2) in the agent frame."""
    scales = basis.variances.sqrt()
    centred = coefficients * scales @ basis.components
    flat = centred + basis.mean
    step_count = layout.FUTURE_STEPS
    return flat.reshape(*coefficients.shape[:-1], step_count, 2)


def trajectory_loss(
    denoised: Tensor,
    target_positions: Tensor,
    valid: Tensor,
    basis: TrajectoryBasis,
    sigma: Tensor,
) -> Tensor:
    """Weighted squared error on valid steps of decoded positions.

    The loss is in position space because unobserved steps are masked where
    they occur; a coefficient vector cannot express per-step missing data.
    """
    predicted = decode_positions(basis, denoised)
    truth = target_positions.unsqueeze(1)
    step_error = (predicted - truth).square().sum(dim=-1)
    mask = valid.unsqueeze(1).to(step_error.dtype)
    weight = edm.loss_weight(sigma, SIGMA_DATA).unsqueeze(-1)
    weighted = step_error * mask * weight
    valid_count = mask.sum(dim=-1).clamp_min(1.0)
    per_sample = weighted.sum(dim=-1) / valid_count
    return per_sample.mean()
