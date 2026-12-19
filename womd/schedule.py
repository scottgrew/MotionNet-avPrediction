"""The learning rate at every step, and the rule that ends its flat phase when
held-out minADE stalls. The schedule is drawn at the end of this file.
"""

from __future__ import annotations

import math
from typing import NamedTuple


class Schedule(NamedTuple):
    """The learning rate as a function of the step count alone: a linear
    warm-up, a hold, then an optional cosine fall to zero.
    """

    peak: float
    warmup_steps: int
    decay_start_step: int | None
    decay_end_step: int | None

    def at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak * (step + 1) / self.warmup_steps
        if self.decay_start_step is None or step < self.decay_start_step:
            return self.peak
        decay_length = max(self.decay_end_step - 1 - self.decay_start_step, 1)
        fraction = min((step - self.decay_start_step) / decay_length, 1.0)
        # The rate is peak * (1 + cos(pi f)) / 2 for fraction f through the
        # fall.
        return self.peak * 0.5 * (1.0 + math.cos(math.pi * fraction))


class PlateauState(NamedTuple):
    """Where the flat phase stands, stored in the checkpoint so a resumed
    session carries on the same count. flat_epochs is set when the phase
    ends, fall_epochs once the fall has begun, after which its length is
    fixed.
    """

    best_ade: float
    epochs_without_improvement: int
    flat_epochs: int | None
    fall_epochs: int | None

    @classmethod
    def fresh(cls) -> PlateauState:
        return cls(math.inf, 0, None, None)


class PlateauRule(NamedTuple):
    """Ends the flat phase after an epoch once held-out minADE has gone
    patience epochs without beating its best by min_improvement metres,
    never before min_flat_epochs and always at max_flat_epochs. The best
    moves only on a counted improvement, so neither a noisy bump nor a run
    of tiny gains restarts the wait.
    """

    patience: int
    min_improvement: float
    min_flat_epochs: int
    max_flat_epochs: int

    def after_epoch(
        self, state: PlateauState, epoch: int, ade: float
    ) -> PlateauState:
        """The state after 1-based epoch scored held-out minADE ade."""
        if state.flat_epochs is not None:
            return state
        # A NaN compares false, so an unmeasured epoch counts as no gain.
        improved = ade <= state.best_ade - self.min_improvement
        waiting = 0 if improved else state.epochs_without_improvement + 1
        stalled = waiting >= self.patience and epoch >= self.min_flat_epochs
        ends = stalled or epoch >= self.max_flat_epochs
        return state._replace(
            best_ade=ade if improved else state.best_ade,
            epochs_without_improvement=waiting,
            flat_epochs=epoch if ends else None,
        )


# ------------------------------------------------------------------
# THE LEARNING RATE, a function of the step count alone
#
#   peak |      ______________________
#        |     /                      `.
#        |    /                         `.
#        |   /                            `._
#      0 +--+---------------------------+-----+--> step
#         warm-up         hold          cosine fall, reaching
#                                       zero on the last step
#
#   The fall starts at --decay-from-epoch and is off without it. With
#   --decay-on-plateau the hold instead ends where held-out minADE stalls
#   (PlateauRule), the session stops there, and the resumed run falls
#   over --decay-epochs.
# ------------------------------------------------------------------
