"""EpochProgress health and monitor fields for tasks with and without a mode
monitor."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from womd import metrics
from womd.metrics import OptimiserStep

NORMS = (3.0, 1.0, 2.0, math.inf, 4.0)  # the inf step was skipped


class TotalLoss(NamedTuple):
    """A loss with one term, the only field the progress record reads."""

    total: torch.Tensor


def recorded_progress() -> metrics.EpochProgress:
    progress = metrics.EpochProgress(torch.device("cpu"), TotalLoss._fields)
    for norm in NORMS:
        step = OptimiserStep(norm > 2.5, not math.isfinite(norm), norm)
        progress.record(TotalLoss(torch.tensor(1.0)), step, sample_count=8)
    return progress


def test_gradient_norms_are_percentiles_of_the_finite_steps():
    """p50 of {1, 2, 3, 4} is 2.5, p99 is 3 + 0.97 = 3.97, max 4."""
    scalars = recorded_progress().epoch_scalars()
    assert scalars["health/gradient_norm_p50"] == 2.5
    assert math.isclose(scalars["health/gradient_norm_p99"], 3.97)
    assert scalars["health/gradient_norm_max"] == 4.0
    assert scalars["health/clipped_steps"] == 3
    assert scalars["health/skipped_steps"] == 1


def test_task_without_mode_monitor_logs_no_monitor_fields():
    """A task that never calls monitor_batch logs no minADE, minFDE or
    never-win fields, and throughput counts every recorded sample (5 x 8 = 40).
    """
    progress = recorded_progress()
    logged = progress.log_scalars(learning_rate=1e-3)
    epoch = progress.epoch_scalars()
    assert not [key for key in logged if key.startswith("monitor/")]
    assert "epoch/ade_80step" not in epoch
    assert progress.sample_count == 40
    assert logged["throughput/samples_per_second"] > 0.0
