"""Tests for submit.py and package_submission.py."""

import json
import tarfile

import numpy as np
import pytest
import torch
from builders import STAGED_SCENES, needs_scenes

import package_submission
import submit
from womd import formats, frames, layout, views
from womd.views import TargetInputs
from womd_protos import motion_submission_pb2

METADATA = {
    "account_name": "example@example.com",
    "submission_type": "MOTION_PREDICTION",
    "authors": ["Example Author"],
    "affiliation": "Example",
    "description": "Synthetic submission for unit tests.",
    "method_link": "https://example.com/method",
    "uses_lidar_data": False,
    "uses_camera_data": False,
    "uses_public_model_pretraining": False,
    "num_model_parameters": "1M",
}


def synthetic_submission(scenario_ids, track_ids):
    """A submission in which every target, mode and step has its own point."""
    target = np.arange(len(track_ids))[:, None, None]
    mode = np.arange(6)[:, None]
    step = np.arange(16)
    x = 100.0 * target + mode + step * 0.01
    y = -50.0 * target - mode - step * 0.02
    return formats.Submission(
        scenario_id=np.array(scenario_ids),
        track_id=np.array(track_ids, dtype=np.int64),
        world_trajectories=np.stack([x, y], axis=-1),
        confidences=np.full((len(track_ids), 6), 1.0 / 6.0),
        provenance=formats.artifact_provenance("test_submission.py", "test"),
    )


def packaged(
    directory,
    submission,
    metadata=METADATA,
    method="ExampleMethod",
    split="test",
):
    """Packages a submission under directory; returns the output directory."""
    directory.mkdir(exist_ok=True)
    predictions_path = directory / "predictions.npz"
    submission.save(predictions_path)
    metadata_path = directory / "metadata.json"
    metadata_path.write_text(json.dumps(metadata))
    output = directory / "out"
    package_submission.package(
        predictions_path, metadata_path, output, method, split
    )
    return output


def test_round_trip_orders_scenarios_and_values(tmp_path):
    """Targets are grouped by scenario in order of first appearance, and every
    point and confidence survives as float32.
    """
    source = synthetic_submission(
        ["scenario_b", "scenario_a", "scenario_b"], [101, 202, 303]
    )
    output = packaged(tmp_path, source)
    parsed = motion_submission_pb2.MotionChallengeSubmission.FromString(
        (output / "submission.binproto").read_bytes()
    )
    assert parsed.unique_method_name == "ExampleMethod"
    scenarios = parsed.scenario_predictions
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    assert scenario_ids == ["scenario_b", "scenario_a"]
    predictions = [
        prediction
        for scenario in scenarios
        for prediction in scenario.single_predictions.predictions
    ]
    object_ids = [prediction.object_id for prediction in predictions]
    assert object_ids == [101, 303, 202]
    for prediction, row in zip(predictions, (0, 2, 1), strict=True):
        modes = prediction.trajectories
        confidences = [mode.confidence for mode in modes]
        assert confidences == np.float32(source.confidences[row]).tolist()
        paths = [
            [mode.trajectory.center_x, mode.trajectory.center_y]
            for mode in modes
        ]
        expected = np.float32(source.world_trajectories[row])
        assert np.array_equal(paths, expected.transpose(0, 2, 1))


WITHOUT_ACCOUNT = {
    name: value for name, value in METADATA.items() if name != "account_name"
}


@pytest.mark.parametrize(
    ("metadata", "method", "message"),
    [
        (METADATA | {"unique_method_name": "taken"}, "M", "unique_method_name"),
        (METADATA | {"scenario_predictions": []}, "M", "scenario_predictions"),
        (WITHOUT_ACCOUNT, "M", "account_name"),
        (METADATA, "   ", "method name must not be blank"),
    ],
)
def test_metadata_and_method_name_refusals(tmp_path, metadata, method, message):
    submission = synthetic_submission(["s1"], [1])
    with pytest.raises(ValueError, match=message):
        packaged(tmp_path, submission, metadata, method)


def test_archive_is_deterministic_gnu_root_owned(tmp_path):
    submission = synthetic_submission(["s1", "s2"], [1, 2])
    first = packaged(tmp_path / "first", submission, split="validation")
    second = packaged(tmp_path / "second", submission, split="validation")
    archive_path = first / "validation_submission.tar.gz"
    second_archive_path = second / "validation_submission.tar.gz"
    assert archive_path.read_bytes() == second_archive_path.read_bytes()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        assert not archive.pax_headers
        (member,) = archive.getmembers()
        assert member.name == "submission.binproto"
        assert member.uid == member.gid == 0
        assert member.uname == member.gname == "root"
        assert member.mode == 0o644
        assert member.mtime == 0
        packed = archive.extractfile(member).read()
    assert packed == (first / "submission.binproto").read_bytes()


@needs_scenes
def test_submission_returns_to_the_world_frame():
    """The logged future, sent through the submission transform, must land where
    it was logged.
    """
    scenario = formats.StagedFile.load(STAGED_SCENES[0])
    track = views.eligible_tracks(scenario, designated_only=True)[0]
    targets = views.scene_inputs(scenario, np.array([track]))
    agent_future = targets.future_positions[0]
    agent_frame = frames.agent_frame(scenario.track_rows[track])
    scene_frame = scenario.scene_frame

    world_future = frames.to_world(agent_future, agent_frame, scene_frame)
    resolution = np.finfo(np.float32).eps * np.abs(world_future).max()

    scene_future = frames.positions_to_frame(world_future, scene_frame)
    recovered = frames.positions_to_frame(scene_future, agent_frame)
    assert np.allclose(recovered, agent_future, atol=resolution)

    future_steps = slice(layout.CURRENT_STEP_INDEX + 1, None)
    logged = scenario.track_valid[track, future_steps]
    assert logged.any()
    logged_world_future = frames.positions_from_frame(
        scenario.track_rows[track, future_steps, layout.AGENT_POSITION],
        scene_frame,
    )
    assert np.allclose(
        world_future[logged], logged_world_future[logged], atol=resolution
    )


def test_constant_velocity_null_keeps_the_logged_speed():
    """A straight-moving agent is carried at exactly its logged velocity, and a
    standing one stays where it is.
    """
    velocity = torch.tensor([[11.0, -4.0], [0.0, 0.0]])
    start = torch.tensor([3.0, 5.0])
    history_shape = (2, 1, layout.HISTORY_STEPS, layout.AGENT_FEATURE_DIM)
    history = torch.zeros(history_shape)
    history[..., layout.AGENT_HEADING_COSINE] = 1.0
    now = history[:, 0, layout.CURRENT_STEP_INDEX]
    now[:, layout.AGENT_VELOCITY] = velocity
    now[:, layout.AGENT_POSITION] = start

    batch = TargetInputs(history, None, None, None, None)
    trajectories, _ = submit.constant_velocity(batch)

    steps = torch.arange(1, layout.FUTURE_STEPS + 1)
    seconds = layout.TIMESTEP_SECONDS * steps[:, None]
    moving, standing = trajectories[:, 0]
    assert torch.allclose(moving, start + velocity[0] * seconds, atol=1e-4)
    step_lengths = moving.diff(dim=0).norm(dim=-1)
    expected_length = velocity[0].norm() * layout.TIMESTEP_SECONDS
    assert torch.allclose(step_lengths, expected_length, atol=1e-4)
    assert torch.allclose(standing, start, atol=1e-4)
