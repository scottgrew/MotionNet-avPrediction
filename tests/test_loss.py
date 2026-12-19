"""Tests for anchor assignment and the two loss terms."""

import math

import pytest
import torch
from builders import (
    ANCHOR_DISTANCE_COUNT,
    future_targets,
    last_round,
    mode_predictions,
    predictor,
    synthetic_inputs,
    unit_anchor_offsets,
)

from womd import layout, loss, model

ANCHORS = unit_anchor_offsets() * 40.0


def assigned_anchors(positions, mask=None):
    """The anchor the loss assigns to each future."""
    anchors = ANCHORS.expand(len(positions), -1, -1)
    return ANCHORS[
        loss.anchor_assigned_mode(anchors, future_targets(positions, mask))
    ]


def test_opposite_endpoints_get_opposite_anchors():
    """A future ending ahead and one ending behind are assigned anchors on those
    sides.
    """
    positions = torch.zeros(2, layout.FUTURE_STEPS, 2)
    positions[0, :, 0] = torch.linspace(0.5, 40.0, layout.FUTURE_STEPS)
    positions[1] = -positions[0]
    ahead, behind = assigned_anchors(positions)
    assert ahead[0] > 0
    assert behind[0] < 0
    assert (ahead - behind).norm() > 20.0


def test_assignment_ignores_padded_steps():
    """Assignment scores the whole valid path, never the padded tail."""
    positions = torch.zeros(1, layout.FUTURE_STEPS, 2)
    positions[0, :10, 0] = 40.0
    mask = torch.zeros(1, layout.FUTURE_STEPS, dtype=torch.bool)
    mask[0, :10] = True
    (masked_tail,) = assigned_anchors(positions, mask)
    assert torch.allclose(masked_tail, torch.tensor([40.0, 0.0]), atol=1e-4)
    # Counted as valid, the zeros of the tail pull it to a shortest anchor.
    (counted_tail,) = assigned_anchors(positions)
    shortest = 40.0 / ANCHOR_DISTANCE_COUNT
    assert float(counted_tail.norm()) == pytest.approx(shortest)

    waits_then_arrives = torch.zeros(1, layout.FUTURE_STEPS, 2)
    waits_then_arrives[0, -1, 0] = 40.0
    (late,) = assigned_anchors(waits_then_arrives)
    assert float(late.norm()) < 40.0


def test_regression_term_is_gaussian_nll():
    """Checked against the closed form at the uncertainty the model states."""
    torch.manual_seed(53)
    positions = torch.randn(4, layout.FUTURE_STEPS, 2)
    anchors = unit_anchor_offsets().expand(4, -1, -1)

    def regression_at(log_sigma, error):
        """The regression loss when every mode misses by error at the given log
        standard deviation.
        """
        every_mode = positions[:, None].expand(-1, model.QUERY_COUNT, -1, -1)
        trajectories = every_mode + error
        predicted = mode_predictions(
            trajectories,
            log_sigma=torch.full_like(trajectories, log_sigma),
            anchors=anchors,
        )
        terms = loss.loss_terms(predicted, future_targets(positions))
        return float(terms.regression)

    miss = torch.tensor([0.3, -0.4])
    floor = model.MINIMUM_LOG_STANDARD_DEVIATION
    closed_form = (
        2.0 * floor
        + 2.0 * loss.HALF_LOG_TWO_PI
        + 0.5 * float((miss**2).sum()) / math.exp(floor) ** 2
    )
    assert regression_at(floor, miss) == pytest.approx(closed_form, rel=1e-5)
    for log_sigma in (floor, 0.0, model.MAXIMUM_LOG_STANDARD_DEVIATION):
        assert regression_at(log_sigma, 0.0) < regression_at(log_sigma, miss)


def test_classification_term_is_cross_entropy():
    """Taken over anchors, against the assigned mode."""
    positions = torch.zeros(3, layout.FUTURE_STEPS, 2)
    positions[:, -1, 0] = 1.0
    targets = future_targets(positions)
    anchors = torch.zeros(3, model.QUERY_COUNT, 2)
    anchors[:, 0, 0] = 1.0
    logits = torch.arange(float(model.QUERY_COUNT)).repeat(3, 1)
    trajectories = positions[:, None].expand(-1, model.QUERY_COUNT, -1, -1)
    predicted = mode_predictions(trajectories, logits=logits, anchors=anchors)
    classification = float(loss.loss_terms(predicted, targets).classification)

    samples = torch.arange(3)
    assigned = loss.anchor_assigned_mode(anchors, targets)
    log_probabilities = torch.log_softmax(logits, dim=-1)[samples, assigned]
    expected = -float(log_probabilities.mean())
    assert classification == pytest.approx(expected, rel=1e-5)

    less_sure = logits.clone()
    less_sure[samples, assigned] -= 10.0
    worse = predicted._replace(confidence_logits=less_sure)
    assert classification < loss.loss_terms(worse, targets).classification


def test_masked_steps_move_no_loss():
    """Values at masked future steps cannot change any loss component."""
    torch.manual_seed(103)
    mask = torch.ones(4, layout.FUTURE_STEPS, dtype=torch.bool)
    mask[1, layout.FUTURE_STEPS // 2 :] = False
    mask[2] = False
    positions = torch.randn(4, layout.FUTURE_STEPS, 2)
    trajectories = torch.randn(4, model.QUERY_COUNT, layout.FUTURE_STEPS, 2)
    predicted = mode_predictions(
        trajectories,
        log_sigma=torch.randn_like(trajectories),
        logits=torch.randn(4, model.QUERY_COUNT),
        anchors=ANCHORS.expand(4, -1, -1),
    )
    clean = loss.loss_terms(predicted, future_targets(positions, mask))

    masked = ~mask[..., None]
    poisoned_positions = positions.masked_fill(masked, math.nan)
    poisoned = predicted._replace(
        trajectories=trajectories.masked_fill(masked[:, None], 1e6)
    )
    assert clean == loss.loss_terms(
        poisoned, future_targets(poisoned_positions, mask)
    )


def test_every_model_output_moves_the_loss():
    """An output the loss ignored could drift freely, so each one is perturbed
    and the loss must change.
    """
    network = predictor(83)
    batch = synthetic_inputs(samples=3, agents=3, chunks=2, dots=10)
    emitted = last_round(network, batch)
    one_logit_raised = emitted.confidence_logits.clone()
    one_logit_raised[:, 0] += 1.0
    perturbed = model.ModePredictions(
        trajectories=emitted.trajectories + 1.0,
        log_standard_deviation=emitted.log_standard_deviation + 1.0,
        confidence_logits=one_logit_raised,
        anchors=-emitted.anchors,
    )
    unperturbed_total = loss.loss_terms(emitted, batch).total
    for name, value in perturbed._asdict().items():
        one_moved = emitted._replace(**{name: value})
        assert (
            loss.loss_terms(one_moved, batch).total != unperturbed_total
        ), name
