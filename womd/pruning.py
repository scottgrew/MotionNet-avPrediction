"""Cuts the model's 54 futures to the 6 Waymo scores and moves the dropped
futures' probability onto the kept ones.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from numpy import ndarray
from torch import Tensor

from womd import layout

# Two kept futures may not end closer together than this; a chosen value.
PRUNE_DISTANCE_METRES = 2.5


class PrunedModes(NamedTuple):
    trajectories: Tensor  # (batch, 6, steps, 2), most confident first
    confidence_logits: Tensor  # (batch, 6)


class SubmittedModes(NamedTuple):
    trajectories: Tensor  # (batch, 6, 16, 2) metres, agent frame
    confidences: Tensor  # (batch, 6) summing to 1


def kept_modes(order: ndarray, too_close: ndarray) -> list[int]:
    """One sample's 6 mode indices. Going down order, most confident first, a
    mode is kept unless it ends too close to one already kept. Dropped modes
    fill the slots left over, then mode 0 when there are fewer than 6 modes.
    """
    kept = []
    dropped = []
    for mode in order.tolist():
        if too_close[mode, kept].any():
            dropped.append(mode)
        else:
            kept.append(mode)
    slots = layout.NUM_PREDICTED_MODES
    return (kept + dropped + [0] * slots)[:slots]


def prune_modes(trajectories: Tensor, logits: Tensor) -> PrunedModes:
    """Each sample's 6 most confident modes that end apart (kept_modes)."""
    order = torch.argsort(logits, dim=-1, descending=True, stable=True)
    endpoints = trajectories[:, :, -1]
    # Above 25 points cdist's default takes a faster, less exact route.
    distances = torch.cdist(
        endpoints, endpoints, compute_mode="donot_use_mm_for_euclid_dist"
    )
    too_close = (distances < PRUNE_DISTANCE_METRES).cpu().numpy()
    samples = zip(order.cpu().numpy(), too_close, strict=True)
    kept = torch.tensor(
        [kept_modes(*sample) for sample in samples], device=logits.device
    )
    rows = torch.arange(len(kept), device=logits.device)[:, None]
    return PrunedModes(trajectories[rows, kept], logits[rows, kept])


def kept_confidences(paths: Tensor, logits: Tensor, kept: Tensor) -> Tensor:
    """Moves every mode's softmax probability onto the kept mode whose
    endpoint is nearest.
    """
    probabilities = torch.softmax(logits, dim=-1)
    nearest_kept = torch.cdist(paths[:, :, -1], kept[:, :, -1]).argmin(dim=-1)
    totals = probabilities.new_zeros(kept.shape[:2])
    return totals.scatter_add(1, nearest_kept, probabilities)


def submitted_modes(trajectories: Tensor, logits: Tensor) -> SubmittedModes:
    """The model's 54 modes at 10 Hz cut to Waymo's 6 at 2 Hz."""
    kept = prune_modes(trajectories, logits).trajectories
    confidences = kept_confidences(trajectories, logits, kept)
    steps = list(layout.SUBMISSION_FUTURE_INDICES)
    return SubmittedModes(kept[:, :, steps], confidences)
