"""The two loss terms: the Gaussian likelihood of the assigned anchor's path,
and cross-entropy over which anchor that was.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from womd.model import (
    ModePredictions,
    RoundPredictions,
    anchor_lines,
    zero_where_absent,
)
from womd.views import TargetInputs

# The constant in a Gaussian's negative log likelihood, per axis.
HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


class LossTerms(NamedTuple):
    total: Tensor
    regression: Tensor
    classification: Tensor


def mean_over_valid_steps(per_step: Tensor, mask: Tensor) -> Tensor:
    """Averages (batch, modes, steps) over each sample's valid steps; a sample
    with none averages to zero.
    """
    validity = mask.unsqueeze(1).to(per_step.dtype)
    valid_step_count = validity.sum(dim=-1).clamp_min(1.0)
    return (per_step * validity).sum(dim=-1) / valid_step_count


def observed_future(targets: TargetInputs) -> Tensor:
    """The logged future with zeros at invalid steps. Masking after the NLL
    would still leave 0 * inf in the gradient.
    """
    step_is_valid = targets.future_mask.unsqueeze(-1)
    return zero_where_absent(targets.future_positions, step_is_valid)


def anchor_assigned_mode(anchors: Tensor, targets: TargetInputs) -> Tensor:
    """The anchor whose constant-speed straight path is closest on average to
    each logged future.
    """
    future = observed_future(targets)
    anchor_paths = anchor_lines(anchors.to(future.dtype))
    step_distances = (anchor_paths - future.unsqueeze(1)).norm(dim=-1)
    mean_distance = mean_over_valid_steps(step_distances, targets.future_mask)
    return mean_distance.argmin(dim=1)


def assigned_nll(
    predicted: ModePredictions, future: Tensor, mask: Tensor, mode: Tensor
) -> Tensor:
    """The assigned mode's Gaussian NLL averaged over valid steps. Per axis it
    is log sigma + (error / sigma)^2 / 2 + log(2 pi) / 2.
    """
    rows = torch.arange(mode.shape[0], device=mode.device)
    log_sigma = predicted.log_standard_deviation[rows, mode]
    error = predicted.trajectories[rows, mode] - future
    standardised_error = error / log_sigma.exp()
    per_axis = log_sigma + 0.5 * standardised_error**2 + HALF_LOG_TWO_PI
    step_nll = per_axis.sum(dim=-1)
    return mean_over_valid_steps(step_nll.unsqueeze(1), mask).squeeze(1)


def loss_terms(
    predicted: ModePredictions,
    targets: TargetInputs,
    assigned_mode: Tensor | None = None,
) -> LossTerms:
    """Both terms averaged over the targets that have a valid future step."""
    if assigned_mode is None:
        assigned_mode = anchor_assigned_mode(predicted.anchors, targets)
    mask = targets.future_mask
    path_nll = assigned_nll(
        predicted, observed_future(targets), mask, assigned_mode
    )
    cross_entropy = torch.nn.functional.cross_entropy(
        predicted.confidence_logits, assigned_mode, reduction="none"
    )
    scoreable = mask.any(dim=-1).to(path_nll.dtype)
    count = scoreable.sum().clamp_min(1.0)
    regression = (path_nll * scoreable).sum() / count
    classification = (cross_entropy * scoreable).sum() / count
    return LossTerms(regression + classification, regression, classification)


def round_loss_terms(
    rounds: RoundPredictions, targets: TargetInputs
) -> LossTerms:
    """The loss averaged over the decoder rounds. They share their anchors, so
    the assignment is computed once.
    """
    assigned_mode = anchor_assigned_mode(rounds[-1].anchors, targets)
    per_round = [
        loss_terms(predicted, targets, assigned_mode) for predicted in rounds
    ]
    averaged = [
        torch.stack(terms).mean() for terms in zip(*per_round, strict=True)
    ]
    return LossTerms(*averaged)
