"""Denoising loss on decoded positions with masked unobserved steps."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from womd import edm, layout, pca

# PCA whitening makes each coefficient unit variance; EDM sigma_data is 1.
SIGMA_DATA = 1.0
OBSERVATION_SIGMA = 0.1  # m; prior-vs-data balance for partly observed futures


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


def map_coefficients(
    basis: TrajectoryBasis, positions: Tensor, mask: Tensor
) -> Tensor:
    """The MAP coefficients (..., K) of futures (..., 80, 2) observed where
    mask (..., 80) is true, under the whitened basis's unit Gaussian prior:
    (A^T M A + lambda I)^-1 A^T M (y - mu), with
    A = components^T diag(sqrt(variances)) and lambda = OBSERVATION_SIGMA^2.
    Fully observed, A^T A = diag(variances), so each coefficient is the
    projection times variance / (variance + lambda): shrunk only where a
    component's variance is near lambda. With no observed step it is 0, the
    prior mean."""
    step_count = layout.FUTURE_STEPS
    flat_dimension = step_count * 2
    scales = basis.variances.sqrt()
    design = basis.components.transpose(-2, -1) * scales
    flat = positions.reshape(*positions.shape[:-2], flat_dimension)
    centred = flat - basis.mean
    coordinate_mask = (
        mask.unsqueeze(-1)
        .expand(*mask.shape, 2)
        .reshape(*mask.shape[:-1], flat_dimension)
        .to(positions.dtype)
    )
    regularizer = OBSERVATION_SIGMA**2
    normal_matrix = torch.einsum(
        "dk,...d,dl->...kl", design, coordinate_mask, design
    )
    normal_matrix = normal_matrix + regularizer * torch.eye(
        design.shape[-1], dtype=design.dtype, device=design.device
    )
    normal_vector = torch.einsum(
        "dk,...d,...d->...k", design, coordinate_mask, centred
    )
    return torch.linalg.solve(
        normal_matrix, normal_vector.unsqueeze(-1)
    ).squeeze(-1)


def decode_positions(basis: TrajectoryBasis, coefficients: Tensor) -> Tensor:
    """Coefficients (..., K) to positions (..., 80, 2) in the agent frame."""
    scales = basis.variances.sqrt()
    centred = coefficients * scales @ basis.components
    flat = centred + basis.mean
    step_count = layout.FUTURE_STEPS
    return flat.reshape(*coefficients.shape[:-1], step_count, 2)


def per_sample_trajectory_loss(
    denoised: Tensor,
    target_positions: Tensor,
    valid: Tensor,
    basis: TrajectoryBasis,
    sigma: Tensor,
) -> Tensor:
    """Weighted squared error on valid steps of decoded positions, one value
    per (target, sample): denoised (B, S, K), target_positions (B, 80, 2),
    valid (B, 80), sigma (B, S) -> (B, S)."""
    predicted = decode_positions(basis, denoised)
    truth = target_positions.unsqueeze(1)
    step_error = (predicted - truth).square().sum(dim=-1)
    mask = valid.unsqueeze(1).to(step_error.dtype)
    weight = edm.loss_weight(sigma, SIGMA_DATA).unsqueeze(-1)
    weighted = step_error * mask * weight
    valid_count = mask.sum(dim=-1).clamp_min(1.0)
    return weighted.sum(dim=-1) / valid_count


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
    return per_sample_trajectory_loss(
        denoised, target_positions, valid, basis, sigma
    ).mean()
