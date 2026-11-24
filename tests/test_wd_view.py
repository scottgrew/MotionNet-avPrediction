"""Tests for wd_pick's scene gaps and wd_view's recording, against hand-computed
oracles.
"""

from collections import Counter

import numpy as np
import pytest
import torch
from foxglove import messages as foxglove_messages
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from test_invariants import two_lane_signal_scenario
from test_rolling import go_signal_history, vehicle_track_rows

from wd_pick import gaps_and_skipped, scene_gaps
from wd_view import view_recording
from womd import formats, layout
from womd.pruning import SubmittedModes

MODE_COUNT = 6
LAST_STEP = layout.TOTAL_STEPS - 1
UNREACHED = 1000.0


def _scene_entity_class():
    schema = descriptor_pb2.FileDescriptorSet.FromString(
        foxglove_messages.SceneEntity.get_schema().data
    )
    pool = descriptor_pool.DescriptorPool()
    for file in schema.file:
        pool.Add(file)
    descriptor = pool.FindMessageTypeByName("foxglove.SceneEntity")
    return message_factory.GetMessageClass(descriptor)


SCENE_ENTITY = _scene_entity_class()


def decoded_entity(layer):
    """The layer's entity read back from its bytes, because foxglove's Python
    objects keep their primitives private.
    """
    return SCENE_ENTITY.FromString(layer.entities[0].foxglove.encode())


def staged_scene(scenario_id, positions, origin, heading, valid_at_end):
    """A two-lane scene whose tracks sit at positions (tracks, 2) in the scene
    frame at the last step; the frame's origin and heading place it in the
    world.
    """
    count = len(positions)
    scenario = two_lane_signal_scenario(count, go_signal_history())
    rows = vehicle_track_rows(count)
    rows[:, LAST_STEP, layout.AGENT_POSITION] = positions
    valid = scenario.track_valid.copy()
    valid[:, LAST_STEP] = valid_at_end
    provenance = formats.artifact_provenance("test_wd_view.py", "fixture")
    return scenario._replace(
        track_rows=rows,
        track_valid=valid,
        frame_origin=np.asarray(origin, dtype=np.float32),
        frame_heading=np.float32(heading),
        scenario_id=np.array(scenario_id),
        provenance=np.array(provenance),
    )


def modes_ending(endpoints):
    """Six world-frame modes whose 8 s endpoints are given. Step 14 is 1000 m
    away, so a metric that reads the wrong step is far off.
    """
    modes = np.full((MODE_COUNT, layout.SUBMISSION_STEPS, 2), UNREACHED)
    modes[:, -1] = endpoints
    return modes


def write_submission(path, rows):
    """rows: (scenario_id, track_id, modes) per target."""
    np.savez(
        path,
        scenario_id=np.array([scenario for scenario, _, _ in rows]),
        track_id=np.array([track for _, track, _ in rows], dtype=np.int64),
        world_trajectories=np.stack([modes for _, _, modes in rows]),
        confidences=np.full((len(rows), MODE_COUNT), 1.0 / MODE_COUNT),
    )


@pytest.fixture
def gap_files(tmp_path):
    """Scene A has two targets with a scene frame turned a quarter turn and
    moved; scene B has one valid target and one invalid at the endpoint.
    """
    staged = tmp_path / "staged"
    staged.mkdir()
    scene_a = staged_scene(
        "scene-a", [[10.0, 0.0], [20.0, 0.0]], [100.0, 50.0], np.pi / 2, True
    )
    scene_b = staged_scene(
        "scene-b", [[30.0, 40.0], [0.0, 0.0]], [0.0, 0.0], 0.0, [True, False]
    )
    scene_a.save(staged / "scene-a.npz")
    scene_b.save(staged / "scene-b.npz")
    # World endpoints: A's track 0 at (100, 60), track 1 at (100, 70);
    # B's track 0 at (30, 40).
    first_a0 = modes_ending(
        np.array(
            [[103, 64], [100, 40], [130, 60], [60, 60], [100, 100], [109, 72]],
            dtype=float,
        )
    )
    first_a1 = modes_ending(
        np.array(
            [[100, 72], [100, 50], [130, 70], [60, 70], [100, 110], [109, 82]],
            dtype=float,
        )
    )
    first_b0 = modes_ending(
        np.array(
            [[36, 48], [30, 20], [60, 40], [-10, 40], [30, 80], [39, 52]],
            dtype=float,
        )
    )
    first_b1 = modes_ending(np.array([[0, 1]] * MODE_COUNT, dtype=float))
    second_a0 = modes_ending(
        np.array(
            [[100, 67], [80, 40], [160, 40], [100, 10], [50, 40], [109, 52]],
            dtype=float,
        )
    )
    second_a1 = modes_ending(
        np.array(
            [[100, 75], [80, 50], [160, 40], [100, 10], [50, 60], [109, 82]],
            dtype=float,
        )
    )
    second_b0 = modes_ending(
        np.array(
            [[30, 37], [10, 20], [90, 40], [30, 10], [-20, 40], [39, 52]],
            dtype=float,
        )
    )
    second_b1 = modes_ending(np.array([[0, 2]] * MODE_COUNT, dtype=float))
    first_path = tmp_path / "first.npz"
    second_path = tmp_path / "second.npz"
    write_submission(
        first_path,
        [
            ("scene-a", 0, first_a0),
            ("scene-a", 1, first_a1),
            ("scene-b", 0, first_b0),
            ("scene-b", 1, first_b1),
        ],
    )
    write_submission(
        second_path,
        [
            ("scene-a", 0, second_a0),
            ("scene-a", 1, second_a1),
            ("scene-b", 0, second_b0),
            ("scene-b", 1, second_b1),
        ],
    )
    return first_path, second_path, staged


def test_scene_gaps_hand_computed_means_and_sign(gap_files):
    """Scene A: first min 5 and 2 (mean 3.5), second min 7 and 5 (mean 6).
    Scene B: first 10, second 3. Gap is second minus first.
    """
    first_path, second_path, staged = gap_files
    gaps = {
        gap.scenario_id: gap
        for gap in scene_gaps(first_path, second_path, staged)
    }
    assert gaps["scene-a"].targets == 2
    assert gaps["scene-a"].first_fde_m == pytest.approx(3.5)
    assert gaps["scene-a"].second_fde_m == pytest.approx(6.0)
    assert gaps["scene-a"].gap == pytest.approx(2.5)
    assert gaps["scene-b"].targets == 1
    assert gaps["scene-b"].first_fde_m == pytest.approx(10.0)
    assert gaps["scene-b"].second_fde_m == pytest.approx(3.0)
    assert gaps["scene-b"].gap < 0


def test_scene_gaps_skips_invalid_endpoint_target(gap_files):
    first_path, second_path, staged = gap_files
    gaps, skipped = gaps_and_skipped(first_path, second_path, staged)
    assert skipped == 1
    assert {gap.scenario_id for gap in gaps} == {"scene-a", "scene-b"}


def test_scene_gaps_refuses_target_in_one_file_only(tmp_path, gap_files):
    first_path, second_path, staged = gap_files
    partial = tmp_path / "partial.npz"
    with np.load(second_path) as stored:
        keep = np.array(
            [
                (scenario, track) != ("scene-b", 1)
                for scenario, track in zip(
                    stored["scenario_id"].tolist(),
                    stored["track_id"].tolist(),
                    strict=True,
                )
            ]
        )
        np.savez(
            partial,
            scenario_id=stored["scenario_id"][keep],
            track_id=stored["track_id"][keep],
            world_trajectories=stored["world_trajectories"][keep],
            confidences=stored["confidences"][keep],
        )
    with pytest.raises(ValueError, match="target 1 of scene-b"):
        scene_gaps(first_path, partial, staged)


def view_fixture():
    """Two designated targets, each with a regression and a diffusion arm."""
    scenario = two_lane_signal_scenario(2, go_signal_history())
    scenario = scenario._replace(track_rows=vehicle_track_rows(2))
    confidences = torch.tensor([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]] * 2)
    regression = SubmittedModes(
        torch.zeros(2, MODE_COUNT, layout.SUBMISSION_STEPS, 2, dtype=float),
        confidences.double(),
    )
    modes = SubmittedModes(
        torch.zeros(2, MODE_COUNT, layout.SUBMISSION_STEPS, 2, dtype=float),
        confidences.double(),
    )
    samples = np.zeros((2, 64, layout.FUTURE_STEPS, 2))
    return scenario, regression, samples, modes


def test_view_recording_topics_times_and_samples():
    scenario, regression, samples, modes = view_fixture()
    recording = list(view_recording(scenario, regression, samples, modes))
    topics = Counter(topic for topic, _time, _layer in recording)
    assert topics["/map"] == 1
    assert topics["/agents"] == layout.TOTAL_STEPS
    for topic in (
        "/truth",
        "/regression",
        "/diffusion/samples",
        "/diffusion/modes",
    ):
        assert topics[topic] == 2
    times = [log_time for _topic, log_time, _layer in recording]
    assert times == sorted(times)
    samples_layers = [
        layer
        for topic, _time, layer in recording
        if topic == "/diffusion/samples"
    ]
    for layer in samples_layers:
        assert len(decoded_entity(layer).lines) == 64 * 2


def test_view_recording_labels_and_confidence_width():
    scenario, regression, samples, modes = view_fixture()
    recording = view_recording(scenario, regression, samples, modes)
    arm = next(
        layer for topic, _time, layer in recording if topic == "/regression"
    )
    entity = decoded_entity(arm)
    assert len(entity.texts) == MODE_COUNT * 2
    assert [text.text for text in entity.texts[:MODE_COUNT]] == [
        "50%",
        "10%",
        "10%",
        "10%",
        "10%",
        "10%",
    ]
    assert entity.lines[0].thickness > entity.lines[1].thickness
