"""EpochProgress health and monitor fields."""

from __future__ import annotations

import math

import torch

from womd import metrics
from womd.loss import LossTerms
from womd.metrics import OptimiserStep

NORMS = (3.0, 1.0, 2.0, math.inf, 4.0)  # the inf step was skipped


def recorded_progress() -> metrics.EpochProgress:
    progress = metrics.EpochProgress(torch.device("cpu"))
    losses = LossTerms(*torch.tensor([3.0, 2.0, 1.0]))
    for norm in NORMS:
        step = OptimiserStep(norm > 2.5, not math.isfinite(norm), norm)
        progress.record(losses, step, sample_count=8)
    return progress


def test_gradient_norms_are_percentiles_of_the_finite_steps():
    """p50 of {1, 2, 3, 4} is 2.5, p99 is 3 + 0.97 = 3.97, max 4."""
    scalars = recorded_progress().epoch_scalars()
    assert scalars["health/gradient_norm_p50"] == 2.5
    assert math.isclose(scalars["health/gradient_norm_p99"], 3.97)
    assert scalars["health/gradient_norm_max"] == 4.0
    assert scalars["health/clipped_steps"] == 3
    assert scalars["health/skipped_steps"] == 1


def test_unmonitored_progress_logs_nan_errors_and_counts_samples():
    """Before any batch is monitored minADE and minFDE are NaN, and throughput
    counts every recorded sample (5 x 8 = 40).
    """
    progress = recorded_progress()
    logged = progress.log_scalars(learning_rate=1e-3)
    assert math.isnan(logged["monitor/ade_80step"])
    assert math.isnan(logged["monitor/fde_80step"])
    assert progress.sample_count == 40
    assert logged["throughput/samples_per_second"] > 0.0
    assert logged["loss/total"] == 3.0


def test_non_finite_loss_is_counted_and_left_out_of_the_mean():
    progress = recorded_progress()
    broken = LossTerms(*torch.tensor([math.nan, math.nan, 1.0]))
    assert not progress.record(broken, metrics.NO_OPTIMISER_STEP, 8)
    scalars = progress.epoch_scalars()
    assert scalars["epoch/loss_total"] == 3.0
    assert scalars["health/non_finite_losses"] == 1
