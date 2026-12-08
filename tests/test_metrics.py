"""Tests for the training monitor's errors, losses and optimiser health."""

import math

import pytest
import torch
from builders import future_targets, mode_predictions, synthetic_inputs

from womd import layout, metrics, model
from womd.loss import LossTerms


def recorded_progress():
    """Five steps of 8 samples; the one with an infinite norm was skipped."""
    progress = metrics.EpochProgress(torch.device("cpu"))
    losses = LossTerms(*torch.tensor([3.0, 2.0, 1.0]))
    for norm in (3.0, 1.0, 2.0, math.inf, 4.0):
        step = metrics.OptimiserStep(
            clipped=norm > 2.5, skipped=math.isinf(norm), gradient_norm=norm
        )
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


def test_invalid_future_steps_do_not_poison_mode_distances():
    """Replacing invalid logged steps with zeros before differencing keeps
    minADE finite when those steps hold NaN.
    """
    logged = torch.tensor([[[1.0, 0.0], [math.nan, 0.0]]])
    targets = future_targets(logged, torch.tensor([[True, False]]))
    one_mode = torch.tensor([2.0, 0.0]).expand(1, 1, 2, 2)
    distance = metrics.mode_distances(one_mode, targets)
    assert distance.item() == pytest.approx(1.0)


def test_unscoreable_target_does_not_increment_winner_counts():
    """The logged futures sit at x = 1, where only mode 3 is, so mode 3 is the
    one winner of the first target; the second has no valid step.
    """
    positions = torch.tensor([1.0, 0.0]).repeat(2, layout.FUTURE_STEPS, 1)
    mask = torch.ones(2, layout.FUTURE_STEPS, dtype=torch.bool)
    mask[1] = False
    trajectories = torch.zeros(2, model.QUERY_COUNT, layout.FUTURE_STEPS, 2)
    trajectories[:, 3, :, 0] = 1.0
    history_shape = (2, 1, layout.HISTORY_STEPS, layout.AGENT_FEATURE_DIM)
    targets = future_targets(positions, mask)._replace(
        agent_history=torch.zeros(history_shape)
    )
    progress = metrics.EpochProgress(torch.device("cpu"))
    progress.monitor_batch(mode_predictions(trajectories), targets)
    expected = torch.zeros(model.QUERY_COUNT, dtype=torch.long)
    expected[3] = 1
    assert torch.equal(progress.winner_counts, expected)


def test_errors_split_by_type_and_horizon():
    """A vehicle, a pedestrian and a cyclist whose best kept mode sits 1, 2 and
    3 m off their logged future score those errors at every horizon; the
    pedestrian's future ends after 3 s, so its 5 s and 8 s final errors are
    unmeasured and left out of the pooled one.
    """
    batch = synthetic_inputs(samples=3, agents=2, chunks=1, dots=2)
    batch.future_positions.zero_()
    batch.future_mask[1, 30:] = False
    path_shape = (layout.NUM_PREDICTED_MODES, layout.FUTURE_STEPS, 2)
    kept = torch.full((3, *path_shape), 50.0)
    kept[:, 0, :, 0] = torch.tensor([[1.0], [2.0], [3.0]])
    kept[:, 0, :, 1] = 0.0

    errors = metrics.ErrorTable()
    errors.add(kept, batch)

    nan = math.nan
    expected = {
        "vehicle": {"ade": [1.0, 1.0, 1.0], "fde": [1.0, 1.0, 1.0]},
        "pedestrian": {"ade": [2.0, 2.0, 2.0], "fde": [2.0, nan, nan]},
        "cyclist": {"ade": [3.0, 3.0, 3.0], "fde": [3.0, 3.0, 3.0]},
    }
    scalars = errors.by_type("holdout_")
    for name, by_metric in expected.items():
        assert scalars[f"holdout_{name}/targets"] == 1
        for metric, values in by_metric.items():
            measured = [
                scalars[f"holdout_{name}/{metric}_{horizon}"]
                for horizon in ("3s", "5s", "8s")
            ]
            assert measured == pytest.approx(values, nan_ok=True), name

    # Over the types together: (1 + 2 + 3) / 3, and (1 + 3) / 2 without the
    # pedestrian.
    pooled = errors.pooled("holdout/")
    assert pooled["holdout/ade_80step"] == pytest.approx(2.0)
    assert pooled["holdout/fde_80step"] == pytest.approx(2.0)
