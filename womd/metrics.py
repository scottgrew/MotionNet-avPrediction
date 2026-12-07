"""Training-time monitor: losses, minADE and minFDE on the kept modes, how many
anchors never win, and optimiser health.

It steers runs; reported numbers come only from Waymo's scorer.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from womd import layout
from womd.loss import LossTerms, mean_over_valid_steps, observed_future
from womd.model import QUERY_COUNT, ModePredictions, predicted_type_index
from womd.pruning import prune_modes
from womd.views import TargetInputs


class OptimiserStep(NamedTuple):
    """One optimiser step's health: whether the gradient was clipped, whether
    the step was skipped over a non-finite gradient, and the global gradient
    norm before clipping (inf or nan on a skipped step)."""

    clipped: bool
    skipped: bool
    gradient_norm: float


# What held-out passes record: no optimiser step was taken.
NO_OPTIMISER_STEP = OptimiserStep(
    clipped=False, skipped=False, gradient_norm=math.nan
)


# A log line is printed once per this many batches, and the pruned
# minADE and minFDE run on that batch only, because pruning is slow.
LOG_EVERY_BATCHES = 20

# Waymo's three scoring horizons, as counts of 10 Hz future steps, and the
# predicted types in their one-hot order (layout.PREDICTED_OBJECT_TYPES).
HORIZON_STEPS = (("3s", 30), ("5s", 50), ("8s", 80))
TYPE_NAMES = ("vehicle", "pedestrian", "cyclist")

Scalars = dict[str, float]


def mean_or_nan(total: float, count: float) -> float:
    """A running sum over its count, or nan when nothing was counted."""
    return float(total / count) if count else float("nan")


def mode_distances(trajectories: Tensor, targets: TargetInputs) -> Tensor:
    """Each mode's mean distance to the logged future over its valid steps."""
    logged = observed_future(targets).unsqueeze(1)
    step_distances = (trajectories - logged).norm(dim=-1)
    return mean_over_valid_steps(step_distances, targets.future_mask)


class ErrorTable:
    """minADE and minFDE over the 6 kept modes for each object type at Waymo's
    3, 5 and 8 s horizons, summed over a pass, so a type falling behind shows
    during training. Averages are over each horizon's valid steps.
    """

    def __init__(self) -> None:
        # Rows: minADE sum and count, minFDE sum and count.
        shape = (4, layout.NUM_OBJECT_TYPES, len(HORIZON_STEPS))
        self.totals = np.zeros(shape)
        self.target_count = np.zeros(layout.NUM_OBJECT_TYPES)

    def add(self, kept: Tensor, targets: TargetInputs) -> None:
        """Folds in one batch's kept modes (B, 6, 80, 2)."""
        type_index = predicted_type_index(targets.agent_history[:, 0])
        by_type = torch.nn.functional.one_hot(
            type_index, layout.NUM_OBJECT_TYPES
        ).double()
        self.target_count += by_type.sum(dim=0).cpu().numpy()
        gaps = (kept - observed_future(targets).unsqueeze(1)).norm(dim=-1)
        for column, (_, steps) in enumerate(HORIZON_STEPS):
            mask = targets.future_mask[:, :steps]
            average = mean_over_valid_steps(gaps[..., :steps], mask)
            has_valid_step = mask.any(dim=-1)
            final_valid = mask[:, -1]
            per_target = [
                average.min(dim=-1).values * has_valid_step,
                has_valid_step,
                gaps[:, :, steps - 1].min(dim=-1).values * final_valid,
                final_valid,
            ]
            for row, values in enumerate(per_target):
                total = values.double() @ by_type
                self.totals[row, :, column] += total.cpu().numpy()

    def pooled(self, prefix: str) -> Scalars:
        """minADE and minFDE at 8 s over every type together."""
        ade, ade_count, fde, fde_count = self.totals[:, :, -1].sum(axis=1)
        return {
            f"{prefix}ade_80step": mean_or_nan(ade, ade_count),
            f"{prefix}fde_80step": mean_or_nan(fde, fde_count),
        }

    def by_type(self, prefix: str) -> Scalars:
        """One table per type, e.g. prefix + "vehicle/ade_3s"."""
        table = {}
        for row, type_name in enumerate(TYPE_NAMES):
            group = f"{prefix}{type_name}/"
            table[group + "targets"] = int(self.target_count[row])
            for column, (label, _) in enumerate(HORIZON_STEPS):
                ade, ade_count, fde, fde_count = self.totals[:, row, column]
                table[f"{group}ade_{label}"] = mean_or_nan(ade, ade_count)
                table[f"{group}fde_{label}"] = mean_or_nan(fde, fde_count)
        return table


class EpochProgress:
    """Running totals for one epoch: losses, optimiser health, samples seen,
    minADE and minFDE over the 6 kept modes of every LOG_EVERY_BATCHES-th
    batch, and which anchors' modes came closest since the last log line, to
    spot anchors that never win.
    """

    def __init__(self, device: torch.device) -> None:
        self.start = time.perf_counter()
        self.batch_count = 0
        self.finite_batch_count = 0
        self.sample_count = 0
        self.skipped_count = 0
        self.clipped_count = 0
        self.data_wait_seconds = 0.0
        self.loss_sums = np.zeros(len(LossTerms._fields))
        # Pre-clip global gradient norms of this epoch's finite steps.
        self.gradient_norms: list[float] = []
        self.errors = ErrorTable()
        self.winner_counts = torch.zeros(
            QUERY_COUNT, dtype=torch.long, device=device
        )

    def record(
        self, losses: LossTerms, step: OptimiserStep, sample_count: int
    ) -> bool:
        """Folds one step's losses, optimiser health and sample count into the
        totals and returns whether every loss was finite.
        """
        values = [float(term.detach()) for term in losses]
        loss_is_finite = all(map(math.isfinite, values))
        if loss_is_finite:
            self.loss_sums += values
            self.finite_batch_count += 1
        if math.isfinite(step.gradient_norm):
            self.gradient_norms.append(step.gradient_norm)
        self.batch_count += 1
        self.sample_count += sample_count
        self.clipped_count += step.clipped
        self.skipped_count += step.skipped
        return loss_is_finite

    @torch.no_grad()
    def monitor_batch(
        self, predicted: ModePredictions, targets: TargetInputs
    ) -> None:
        """Counts the batch's closest modes, and on every LOG_EVERY_BATCHES-th
        batch adds it to the kept modes' minADE and minFDE.
        """
        # Mixed precision can hand over half-precision outputs.
        predicted = ModePredictions(*(tensor.float() for tensor in predicted))
        distances = mode_distances(predicted.trajectories, targets)
        has_valid_step = targets.future_mask.any(dim=-1)
        winners = distances.argmin(dim=1)[has_valid_step]
        self.winner_counts += torch.bincount(winners, minlength=QUERY_COUNT)
        if self.batch_count % LOG_EVERY_BATCHES == 0:
            self.add_kept_mode_errors(predicted, targets)

    def add_kept_mode_errors(
        self, predicted: ModePredictions, targets: TargetInputs
    ) -> None:
        """Adds the errors of the 6 modes pruning keeps."""
        pruned = prune_modes(
            predicted.trajectories, predicted.confidence_logits
        )
        self.errors.add(pruned.trajectories, targets)

    def loss_means(self, prefix: str) -> Scalars:
        """Mean losses over the finite steps; NaN when no step was finite.
        A skipped non-finite step changed no weight, so it is left out.
        """
        count = self.finite_batch_count
        return {
            prefix + name: mean_or_nan(total, count)
            for name, total in zip(
                LossTerms._fields, self.loss_sums, strict=True
            )
        }

    def health_scalars(self) -> Scalars:
        p50, p99, largest = (
            np.percentile(self.gradient_norms, (50, 99, 100))
            if self.gradient_norms
            else (math.nan,) * 3
        )
        return {
            "health/non_finite_losses": (
                self.batch_count - self.finite_batch_count
            ),
            "health/skipped_steps": self.skipped_count,
            "health/clipped_steps": self.clipped_count,
            "health/gradient_norm_p50": float(p50),
            "health/gradient_norm_p99": float(p99),
            "health/gradient_norm_max": float(largest),
        }

    def log_scalars(self, learning_rate: float) -> Scalars:
        """The table printed every LOG_EVERY_BATCHES, after which the
        never-win count starts again.
        """
        never_win_count = int((self.winner_counts == 0).sum())
        self.winner_counts.zero_()
        elapsed = time.perf_counter() - self.start
        return {
            **self.loss_means("loss/"),
            **self.errors.pooled("monitor/"),
            "monitor/never_win_anchors": never_win_count,
            **self.health_scalars(),
            "optimisation/learning_rate": learning_rate,
            "throughput/samples_per_second": self.sample_count / elapsed,
            "time_share/data_wait": self.data_wait_seconds / elapsed,
        }

    def epoch_scalars(self) -> Scalars:
        return {
            **self.loss_means("epoch/loss_"),
            **self.errors.pooled("epoch/"),
            **self.health_scalars(),
            "epoch/seconds": time.perf_counter() - self.start,
        }
