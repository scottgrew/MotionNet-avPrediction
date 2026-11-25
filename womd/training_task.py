"""Types and helpers shared by train.py's run machinery and MotionNet."""

from __future__ import annotations

from typing import Any, NamedTuple

from torch import nn

from womd.metrics import Scalars

# AdamW's own default weight decay, applied to weight matrices only.
WEIGHT_DECAY = 0.01


def weight_decay_groups(network: nn.Module) -> list[dict[str, Any]]:
    """Splits parameters so weight decay applies to matrices only, not to
    biases or norms.
    """
    parameters = list(network.parameters())
    decayed = [parameter for parameter in parameters if parameter.ndim >= 2]
    undecayed = [parameter for parameter in parameters if parameter.ndim < 2]
    return [
        {"params": decayed, "weight_decay": WEIGHT_DECAY},
        {"params": undecayed, "weight_decay": 0.0},
    ]


class HoldoutScores(NamedTuple):
    """The held-out pass's pooled table and its per-type, per-horizon one."""

    overall: Scalars
    by_type: Scalars


class BatchResult(NamedTuple):
    """One training batch's losses and what the per-batch monitor reads."""

    losses: Any  # the task's loss terms; .total is the scalar optimised
    output: Any  # the network's output, passed to monitor
