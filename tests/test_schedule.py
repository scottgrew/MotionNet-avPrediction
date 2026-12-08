"""Tests for the learning-rate schedule and the plateau rule."""

import itertools
import math

import pytest

import train
from womd.schedule import PlateauRule, PlateauState, Schedule

# Run 41's held-out minADE over its ten flat epochs at 2e-4.
# fmt: off
RUN_41_FLAT_ADE = [
    1.904, 1.674, 1.659, 1.523, 1.578, 1.503, 1.447, 1.438, 1.427, 1.430,
]
# fmt: on


def test_warmup_rises_then_holds():
    """The rate climbs through warm-up, then holds at the chosen rate."""
    warmup_steps = 20
    schedule = Schedule(train.LEARNING_RATE, warmup_steps, None, None)
    rates = [schedule.at(step) for step in range(200)]
    assert rates[0] < rates[warmup_steps - 1]
    rising = itertools.pairwise(rates[:warmup_steps])
    assert all(later >= earlier for earlier, later in rising)
    assert all(rate == train.LEARNING_RATE for rate in rates[warmup_steps:])
    lowered = Schedule(1e-4, warmup_steps, None, None)
    assert lowered.at(warmup_steps + 5) == 1e-4


def test_rate_holds_then_falls_to_zero():
    """Zero is reached only on the last step."""
    schedule = Schedule(1e-3, 20, 100, 200)
    rates = [schedule.at(step) for step in range(200)]
    assert all(rate == 1e-3 for rate in rates[20:100])
    falling = itertools.pairwise(rates[100:200])
    assert all(later < earlier for earlier, later in falling)
    assert rates[150] < 1e-3 / 2
    assert rates[198] > 0.0
    assert rates[199] == 0.0


def replay(ade_by_epoch):
    """The plateau state after each epoch of a sequence of held-out ADEs."""
    rule = PlateauRule(
        patience=2, min_improvement=0.01, min_flat_epochs=6, max_flat_epochs=14
    )
    state = PlateauState.fresh()
    states = []
    for epoch, ade in enumerate(ade_by_epoch, start=1):
        state = rule.after_epoch(state, epoch, ade)
        states.append(state)
    return states


def flat_epochs(ade_by_epoch):
    """The flat phase's length as known after each epoch, None while it runs."""
    return [state.flat_epochs for state in replay(ade_by_epoch)]


def test_plateau_survives_one_noisy_epoch_then_ends_the_flat_phase():
    """Replaying run 41: the bump at epoch 5 and the 9 mm step at epoch 8
    must not end the flat phase; two epochs without a 1 cm gain after epoch
    6 do. A stall before the minimum flat epochs is ignored, and the
    maximum ends the phase whatever the held-out numbers do.
    """
    assert flat_epochs(RUN_41_FLAT_ADE) == [None] * 10
    assert replay(RUN_41_FLAT_ADE)[-1].best_ade == pytest.approx(1.427)
    assert flat_epochs([*RUN_41_FLAT_ADE, 1.429])[-1] == 11

    assert flat_epochs([2.0] * 6) == [None] * 5 + [6]
    assert flat_epochs([2.0] * 5 + [math.nan])[-1] == 6

    improving = [2.0 - 0.05 * epoch for epoch in range(14)]
    assert flat_epochs(improving)[-2:] == [None, 14]
    # 6 mm an epoch is a counted 1 cm every second epoch, so a slow but
    # steady gain holds the rate until the maximum.
    slow = [2.0 - 0.006 * epoch for epoch in range(14)]
    assert flat_epochs(slow) == [None] * 13 + [14]
    # 4 mm an epoch leaves two epochs in a row without a counted gain.
    tiny = [2.0 - 0.004 * epoch for epoch in range(6)]
    assert flat_epochs(tiny) == [None] * 5 + [6]
