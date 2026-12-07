"""Step 4 of 5.

Runs a trained model over staged scenarios and writes 6 world-frame futures per
designated target.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
import functools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor

from womd import formats, frames, layout, pruning, views
from womd.checkpoint import load_predictor
from womd.formats import StagedFile, Submission
from womd.model import MotionPredictor
from womd.pruning import SubmittedModes
from womd.views import TargetInputs

# Trajectories (targets, modes, 80, 2) and confidence logits (targets, modes).
Modes = tuple[Tensor, Tensor]
Predict = Callable[[TargetInputs], Modes]


def constant_velocity(batch: TargetInputs) -> Modes:
    """The control: each target carried on at its current velocity."""
    now = batch.agent_history[:, 0, layout.CURRENT_STEP_INDEX]
    steps = torch.arange(1, layout.FUTURE_STEPS + 1, dtype=now.dtype)
    elapsed = layout.TIMESTEP_SECONDS * steps
    travel = now[:, None, layout.AGENT_VELOCITY] * elapsed[:, None]
    trajectories = now[:, None, layout.AGENT_POSITION] + travel
    return trajectories[:, None], torch.zeros(len(now), 1)


def model_modes(predictor: MotionPredictor, batch: TargetInputs) -> Modes:
    predicted = predictor(batch)[-1]
    return predicted.trajectories, predicted.confidence_logits


def predict_scene(
    predict: Predict, scenario: StagedFile, tracks: ndarray
) -> SubmittedModes:
    """The tracks' 6 kept modes at Waymo's 2 Hz, each in its own frame. A
    non-finite mode is refused here, because pruning would turn it into
    confidences that still sum to 1.
    """
    scene = views.scene_inputs(scenario, tracks)
    batch = scene.each(torch.from_numpy)
    with torch.no_grad():
        trajectories, logits = predict(batch)
    finite = torch.isfinite(trajectories).all() & torch.isfinite(logits).all()
    if not finite:
        message = f"{scenario.scenario_id}: the model output is not finite"
        raise ValueError(message)
    return pruning.submitted_modes(trajectories, logits)


def submission(predict: Predict, staged: Path) -> Submission:
    """Every designated target's 6 futures in the world frame, one scene at a
    time.
    """
    scenario_ids = []
    track_ids = []
    world_trajectories = []
    confidences = []
    for path in sorted(staged.glob("*.npz")):
        scenario = formats.StagedFile.load(path)
        tracks = views.designated_tracks(scenario)
        if len(tracks) == 0:
            continue
        kept = predict_scene(predict, scenario, tracks)
        for track, paths in zip(tracks, kept.trajectories.numpy(), strict=True):
            frame = frames.agent_frame(scenario.track_rows[track])
            world = frames.to_world(paths, frame, scenario.scene_frame)
            world_trajectories.append(world)
            scenario_ids.append(scenario.scenario_id)
        track_ids.append(scenario.track_ids[tracks])
        confidences.append(kept.confidences.numpy())
    if not scenario_ids:
        raise ValueError(f"{staged}: no staged scene has a track to predict")
    return Submission(
        scenario_id=np.array(scenario_ids),
        track_id=np.concatenate(track_ids).astype(np.int64),
        world_trajectories=np.stack(world_trajectories),
        confidences=np.concatenate(confidences).astype(np.float64),
        provenance=formats.artifact_provenance("submit.py", staged),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constant-velocity", action="store_true")
    parser.add_argument("paths", nargs="+", type=Path)
    arguments = parser.parse_args()
    if arguments.constant_velocity:
        if len(arguments.paths) != 2:
            raise SystemExit(
                "usage: submit.py --constant-velocity STAGED OUTPUT"
            )
        staged, output = arguments.paths
        predict = constant_velocity
    else:
        if len(arguments.paths) != 3:
            raise SystemExit("usage: submit.py CHECKPOINT STAGED OUTPUT")
        checkpoint_path, staged, output = arguments.paths
        predictor = load_predictor(checkpoint_path)
        predict = functools.partial(model_modes, predictor)

    predicted = submission(predict, staged)
    predicted.save(output)
    size = output.stat().st_size
    print(
        f"{len(predicted.track_id)} tracks written to {output}"
        f" ({size} bytes)"
    )


if __name__ == "__main__":
    main()
