"""The interface between train.py's run machinery and the model it trains."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, Protocol

import torch
from torch import nn

from womd.metrics import EpochProgress, Scalars
from womd.pipeline import BatchSettings
from womd.views import TargetInputs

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


class TrainingTask(Protocol):
    """What train.py's run machinery needs from the model it trains."""

    network: nn.Module  # optimised, checkpointed, wrapped in DDP by the run
    holdout_metric: str  # the held-out scalar the plateau rule reads
    loss_names: tuple[str, ...]  # loss term field names; total first

    def parameter_groups(self) -> list[dict[str, Any]]:
        """The optimiser parameter groups for this task's network."""

    def checkpoint_extras(self) -> dict[str, Any]:
        """Extra fields merged into the saved checkpoint under key task."""

    def check_resume(self, checkpoint: dict, path: Path) -> None:
        """Refuses a checkpoint whose weights do not match this task."""

    def batch_result(
        self, trainer: nn.Module, batch: TargetInputs
    ) -> BatchResult:
        """Forward pass and loss terms for one training batch."""

    def monitor(
        self, progress: EpochProgress, result: BatchResult, batch: TargetInputs
    ) -> None:
        """Records per-batch monitor scalars for one training step."""

    def holdout(
        self, paths: list[Path], settings: BatchSettings, device: torch.device
    ) -> HoldoutScores:
        """Scores designated targets in paths without changing weights."""
