"""Collapse many diffusion samples into a few modes by greedy endpoint
non-maximum suppression."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

# A slot no cluster filled counts as half a sample, so its confidence stays
# positive and below any real cluster's.
LEFTOVER_WEIGHT = 0.5


class Predictions(NamedTuple):
    """k cluster centres (k, d) and their shares of the samples (k,),
    summing to 1, sorted by share, largest first."""

    centres: Tensor
    confidences: Tensor


def _validate_nms_inputs(samples: Tensor, k: int, radius_m: float) -> None:
    """Reject sample batches and hyperparameters NMS cannot use."""
    if samples.dim() != 2:
        raise ValueError(
            f"samples must have shape (n, d), got {tuple(samples.shape)}."
        )
    width = samples.shape[1]
    if width < 2 or width % 2:
        raise ValueError(
            f"each row must be flattened (x, y) pairs, got width {width}."
        )
    sample_count = samples.shape[0]
    if sample_count < k:
        raise ValueError(f"need at least k={k} samples, got n={sample_count}.")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError(
            f"radius_m must be finite and positive, got {radius_m}."
        )


def _greedy_modes(
    samples: Tensor, near: Tensor, k: int
) -> tuple[list[Tensor], list[float]]:
    """Take up to k modes: each is the free sample with the most free
    neighbours, its centre the mean of those neighbours and its weight their
    count. Claimed samples leave the pool for later modes."""
    free = torch.ones(samples.shape[0], dtype=torch.bool, device=samples.device)
    centres: list[Tensor] = []
    weights: list[float] = []
    for _ in range(k):
        if not free.any():
            break
        density = torch.where(free, (near & free).sum(dim=1), -1)
        pick = density.argmax()
        members = near[pick] & free
        centres.append(samples[members].mean(dim=0))
        weights.append(float(members.sum()))
        free = free & ~members
    return centres, weights


def nms_predictions(
    samples: Tensor, *, k: int = 6, radius_m: float = 3.5
) -> Predictions:
    """Greedy endpoint NMS over (n, d) flattened trajectories, whose endpoint
    is the last (x, y) pair. Modes are taken densest first within radius_m;
    any slot left unfilled takes a single sample at LEFTOVER_WEIGHT."""
    _validate_nms_inputs(samples, k, radius_m)
    sample_count = samples.shape[0]
    ends = samples.view(sample_count, -1, 2)[:, -1]
    near = torch.cdist(ends, ends) < radius_m
    centres, weights = _greedy_modes(samples, near, k)
    filler_count = k - len(centres)
    filler_order = torch.sort(
        near.sum(dim=1), descending=True, stable=True
    ).indices
    fillers = filler_order[:filler_count]
    all_centres = torch.cat([torch.stack(centres), samples[fillers]])
    all_weights = torch.tensor(
        weights + [LEFTOVER_WEIGHT] * filler_count,
        dtype=samples.dtype,
        device=samples.device,
    )
    confidences = all_weights / all_weights.sum()
    largest_first = torch.sort(
        confidences, descending=True, stable=True
    ).indices
    return Predictions(
        centres=all_centres[largest_first],
        confidences=confidences[largest_first],
    )
