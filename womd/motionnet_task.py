"""MotionNet as a TrainingTask for train.py's run machinery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from womd import loss, pipeline
from womd.checkpoint import ANCHORS_KEY, check_model_state, load_anchor_file
from womd.metrics import (
    NO_OPTIMISER_STEP,
    EpochProgress,
    TypeHorizonErrors,
    mean_or_nan,
)
from womd.model import MotionPredictor
from womd.pipeline import BatchSettings
from womd.pruning import prune_modes
from womd.training_task import BatchResult, HoldoutScores, weight_decay_groups
from womd.views import TargetInputs


class MotionNetTask:
    """Trains MotionPredictor with round loss and 6-mode held-out minADE."""

    holdout_metric = "holdout/ade_80step"
    loss_names = loss.LossTerms._fields

    def __init__(self, anchors_path: Path, device: torch.device) -> None:
        self._anchors_path = anchors_path
        self.network = MotionPredictor(load_anchor_file(anchors_path)).to(
            device
        )

    def parameter_groups(self) -> list[dict[str, Any]]:
        """Weight decay on matrices only (weight_decay_groups)."""
        return weight_decay_groups(self.network)

    def checkpoint_extras(self) -> dict[str, Any]:
        """MotionNet checkpoints carry no task-specific fields."""
        return {}

    def check_resume(self, checkpoint: dict, path: Path) -> None:
        """Refuses weights from another code version or other anchors."""
        model_state = checkpoint["model_state"]
        check_model_state(self.network, model_state, path)
        given_anchors = self.network.state_dict()[ANCHORS_KEY]
        stored_anchors = model_state[ANCHORS_KEY].to(given_anchors.device)
        if not torch.equal(stored_anchors, given_anchors):
            raise ValueError(
                f"{path} was trained with other anchors than"
                f" {self._anchors_path}; resume with the anchors it holds"
            )

    def batch_result(
        self, trainer: nn.Module, batch: TargetInputs
    ) -> BatchResult:
        """Forward pass and round loss for one batch."""
        rounds = trainer(batch)
        losses = loss.round_loss_terms(rounds, batch)
        return BatchResult(losses, rounds[-1])

    def monitor(
        self, progress: EpochProgress, result: BatchResult, batch: TargetInputs
    ) -> None:
        """Records training-batch monitor scalars from the final round."""
        progress.monitor_batch(result.output, batch)

    def holdout(
        self, paths: list[Path], settings: BatchSettings, device: torch.device
    ) -> HoldoutScores:
        """Loss, and minADE and minFDE over the 6 kept modes, for every
        designated target in paths, scenes training never sees, pooled and
        then per object type at 3, 5 and 8 s. Runs in float32 and changes no
        weight.
        """
        progress = EpochProgress(device, self.loss_names)
        by_type = TypeHorizonErrors()
        self.network.eval()
        with torch.no_grad():
            for host_batch in pipeline.batches(paths, settings):
                batch = host_batch.each(lambda array: array.to(device))
                rounds = self.network(batch)
                progress.record(
                    loss.round_loss_terms(rounds, batch),
                    NO_OPTIMISER_STEP,
                    batch.agent_history.shape[0],
                )
                final = rounds[-1]
                kept = prune_modes(
                    final.trajectories, final.confidence_logits
                ).trajectories
                progress.add_pruned_errors(kept, batch)
                by_type.add(kept, batch)
        self.network.train()
        overall = {
            **progress.loss_means("holdout/loss_"),
            "holdout/ade_80step": mean_or_nan(
                progress.ade_sum, progress.ade_count
            ),
            "holdout/fde_80step": mean_or_nan(
                progress.fde_sum, progress.fde_count
            ),
            "holdout/targets": progress.sample_count,
        }
        return HoldoutScores(overall, by_type.scalars("holdout_"))
