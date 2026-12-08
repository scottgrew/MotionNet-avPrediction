"""Setup shared by the tests: staged scenes, synthetic batches, models and
training runs.
"""

import sys
import unittest.mock
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

import train
from womd import formats, layout, model
from womd.model import ModePredictions, MotionPredictor
from womd.views import TargetInputs

REPOSITORY = Path(__file__).resolve().parents[1]
STAGED_DIRECTORY = REPOSITORY / "data" / "staged"
STAGED_SCENES = sorted(STAGED_DIRECTORY.glob("*.npz"))
ANCHOR_FILE = REPOSITORY / "data" / "training_anchors_54_8s.npz"

needs_scenes = pytest.mark.skipif(
    not STAGED_SCENES, reason=f"no staged scenarios under {STAGED_DIRECTORY}"
)

ANCHOR_DIRECTION_COUNT = 9
ANCHOR_DISTANCE_COUNT = 6
assert ANCHOR_DIRECTION_COUNT * ANCHOR_DISTANCE_COUNT == model.QUERY_COUNT

# train.py's options for a short run on CPU without workers.
TRAINING_OPTIONS = {
    "anchors": ANCHOR_FILE,
    "epochs": 2,
    "batch_size": 4,
    "workers": 0,
    "checkpoint_every_seconds": 300,
    "stop_after_seconds": 600,
    "warmup_steps": 3,
    "gradient_clip_norm": 250,
    "resume": True,
}


def unit_anchor_offsets() -> Tensor:
    """The 54 anchor endpoints as a grid of 9 directions by 6 distance
    fractions, the distance changing fastest.
    """
    directions = torch.arange(ANCHOR_DIRECTION_COUNT)
    angles = 2 * torch.pi * directions / ANCHOR_DIRECTION_COUNT
    fractions = (
        torch.arange(ANCHOR_DISTANCE_COUNT) + 1
    ) / ANCHOR_DISTANCE_COUNT
    headings = torch.stack([angles.cos(), angles.sin()], dim=-1)
    return (headings[:, None] * fractions[None, :, None]).reshape(-1, 2)


def unit_anchor_offsets_per_type() -> Tensor:
    """The same 54 anchors for each object type."""
    return unit_anchor_offsets().repeat(layout.NUM_OBJECT_TYPES, 1, 1)


def predictor(seed: int, anchors: Tensor | None = None) -> MotionPredictor:
    """An untrained model in eval mode, on the unit anchors unless given
    others. The seed also fixes the random inputs drawn after it.
    """
    torch.manual_seed(seed)
    if anchors is None:
        anchors = unit_anchor_offsets_per_type()
    return MotionPredictor(anchors).eval()


def last_round(
    network: MotionPredictor, inputs: TargetInputs
) -> ModePredictions:
    """The final decoder round's predictions, without gradients."""
    with torch.no_grad():
        return network(inputs)[-1]


def synthetic_inputs(
    samples: int, agents: int, chunks: int, dots: int
) -> TargetInputs:
    """A random batch of targets, each with its agents (the target first) and
    map chunks. Sample i has object type i % NUM_OBJECT_TYPES.
    """
    agent_shape = (samples, agents, layout.HISTORY_STEPS)
    agent_history = torch.randn(*agent_shape, layout.AGENT_FEATURE_DIM)
    agent_history[..., layout.AGENT_TYPE] = 0.0
    for sample in range(samples):
        object_type = sample % layout.NUM_OBJECT_TYPES
        agent_history[sample, ..., layout.AGENT_TYPE.start + object_type] = 1.0
    dot_shape = (samples, chunks, dots)
    chunk_rows = torch.randn(*dot_shape, layout.MAP_FEATURE_DIM)
    codes = torch.randint(0, layout.NUM_BOUNDARY_CROSSING_CODES, dot_shape)
    chunk_rows[..., layout.MAP_LEFT_BOUNDARY_CROSSING] = codes.float()
    chunk_rows[..., layout.MAP_RIGHT_BOUNDARY_CROSSING] = codes.float()
    return TargetInputs(
        agent_history=agent_history,
        agent_history_mask=torch.ones(agent_shape, dtype=torch.bool),
        chunk_rows=chunk_rows,
        chunk_dot_mask=torch.ones(dot_shape, dtype=torch.bool),
        chunk_signal_history=torch.rand(
            samples, chunks, *layout.SIGNAL_HISTORY_SHAPE
        ),
        future_positions=torch.randn(samples, layout.FUTURE_STEPS, 2),
        future_mask=torch.ones(samples, layout.FUTURE_STEPS, dtype=torch.bool),
    )


def future_targets(positions: Tensor, mask: Tensor | None = None):
    """A TargetInputs holding only a future, for the loss and monitor tests.
    Every step is valid unless a mask says otherwise.
    """
    if mask is None:
        mask = torch.ones(positions.shape[:2], dtype=torch.bool)
    blanks = [None] * (len(TargetInputs._fields) - 2)
    return TargetInputs(*blanks, positions, mask)


def mode_predictions(
    trajectories: Tensor,
    log_sigma: Tensor | None = None,
    logits: Tensor | None = None,
    anchors: Tensor | None = None,
) -> ModePredictions:
    """Predictions with the given trajectories; parts left out are zeros."""
    samples, modes = trajectories.shape[:2]
    if log_sigma is None:
        log_sigma = torch.zeros_like(trajectories)
    if logits is None:
        logits = torch.zeros(samples, modes)
    if anchors is None:
        anchors = torch.zeros(samples, modes, 2)
    return ModePredictions(trajectories, log_sigma, logits, anchors)


def write_anchor_file(path: Path, **stamp: str) -> Path:
    """Writes an all-zero anchor file; stamp is added to its provenance."""
    shape = (layout.NUM_OBJECT_TYPES, model.QUERY_COUNT, 2)
    provenance = formats.artifact_provenance("fit_anchors.py", "test", **stamp)
    np.savez(path, unit_anchors=np.zeros(shape, "f4"), provenance=provenance)
    return path


def lane_rows(dot_count: int, y: float) -> np.ndarray:
    """Map rows for a straight lane along x with one dot per metre."""
    rows = np.zeros((dot_count, layout.MAP_FEATURE_DIM), dtype=np.float32)
    rows[:, layout.MAP_POSITION.start] = np.arange(dot_count)
    rows[:, layout.MAP_POSITION.start + 1] = y
    rows[:, layout.MAP_DIRECTION] = [1.0, 0.0]
    lane_kind = layout.MAP_POLYLINE_KINDS.index("lane")
    rows[:, layout.MAP_KIND.start + lane_kind] = 1.0
    return rows


def two_lane_scene(
    track_count: int, light: np.ndarray | float = 0.0
) -> formats.StagedFile:
    """A staged scenario whose first lane carries the light history and runs
    under the first track; the second lane, without a light, is 40 m away
    under the second track. A third track is not valid at the current step.
    """
    lights = np.zeros((2, *layout.SIGNAL_HISTORY_SHAPE), dtype=np.float32)
    lights[0] = light
    track_shape = (track_count, layout.TOTAL_STEPS)
    track_rows = np.zeros((*track_shape, layout.AGENT_FEATURE_DIM), np.float32)
    track_rows[..., layout.AGENT_HEADING_COSINE] = 1.0
    track_rows[0, :, layout.AGENT_POSITION] = [5.0, 0.0]
    track_rows[1, :, layout.AGENT_POSITION] = [5.0, 40.0]
    track_valid = np.ones(track_shape, dtype=bool)
    if track_count > 2:
        track_rows[2, :, layout.AGENT_POSITION] = [7.0, 0.0]
        track_valid[2, layout.CURRENT_STEP_INDEX] = False
    return formats.StagedFile(
        track_rows=track_rows,
        track_valid=track_valid,
        track_ids=np.arange(track_count),
        is_designated_target=np.ones(track_count, dtype=bool),
        is_object_of_interest=np.zeros(track_count, dtype=bool),
        map_rows=np.concatenate([lane_rows(11, y=0.0), lane_rows(11, y=40.0)]),
        feature_lengths=np.array([11, 11], dtype=np.int64),
        feature_ids=np.array([101, 102], dtype=np.int64),
        feature_is_interpolating=np.zeros(2, dtype=bool),
        polyline_signal_histories=lights,
        frame_origin=np.zeros(2, dtype=np.float32),
        frame_heading=np.float32(0.0),
        scenario_id=np.array("two-lane"),
    )


def staged_copy(directory: Path, first: int, count: int) -> Path:
    """Copies count staged scenes into a new directory, or skips the test
    when this machine has none.
    """
    if not STAGED_SCENES:
        pytest.skip(f"no staged scenarios under {STAGED_DIRECTORY}")
    directory.mkdir()
    for path in STAGED_SCENES[first : first + count]:
        (directory / path.name).write_bytes(path.read_bytes())
    return directory


def training_run(
    staged: Path, checkpoint_path: Path, **options: object
) -> train.TrainingRun:
    """A TrainingRun built by train.py's own parser. Options are its flags:
    epochs=2 is --epochs 2, and resume=True is a bare --resume.
    """
    command_line = ["train.py", str(staged), str(checkpoint_path)]
    for name, value in (TRAINING_OPTIONS | options).items():
        command_line.append("--" + name.replace("_", "-"))
        if value is not True:
            command_line.append(str(value))
    with unittest.mock.patch.object(sys, "argv", command_line):
        return train.TrainingRun(train.parse_arguments())


def weights(network: MotionPredictor) -> list[Tensor]:
    """A copy of every parameter, to compare with after a step."""
    return [parameter.detach().clone() for parameter in network.parameters()]


def same_weights(before: list[Tensor], network: MotionPredictor) -> bool:
    """Whether no parameter changed since weights() copied them."""
    pairs = zip(before, network.parameters(), strict=True)
    return all(torch.equal(old, new) for old, new in pairs)
