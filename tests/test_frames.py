"""Tests for the world, scene and agent frames."""

import numpy as np
import reference_implementations
from builders import lane_rows

from womd import frames, layout, store
from womd.frames import Frame
from womd_protos import scenario_pb2

AGENT_FRAME = Frame(np.array([13.5, -42.25]), 0.9137)


def test_agent_frame_transform_inverts():
    """Into an agent's frame and back out returns the same world positions."""
    world = np.random.default_rng(3).uniform(-120.0, 120.0, size=(64, 2))
    local = frames.positions_to_frame(world, AGENT_FRAME)
    recovered = frames.positions_from_frame(local, AGENT_FRAME)
    assert np.allclose(recovered, world, atol=1e-9)


def test_agent_frame_x_axis_points_ahead():
    """A point straight ahead of the agent lands on its forward axis, which the
    transposed rotation would not give.
    """
    origin, heading = AGENT_FRAME
    ahead = 17.0 * np.array([np.cos(heading), np.sin(heading)])
    left = 17.0 * np.array([-np.sin(heading), np.cos(heading)])
    local = frames.positions_to_frame(
        origin + np.stack([ahead, left]), AGENT_FRAME
    )
    assert np.allclose(local, [[17.0, 0.0], [0.0, 17.0]], atol=1e-9)
    transposed = ahead @ frames.rotation_matrix(heading).T
    assert not np.allclose(transposed, local[0], atol=1e-9)


def test_heading_wrap_stays_in_range():
    """Wrapped angles land in the half-open range from -pi to pi."""
    angles = np.array([-7.0, -np.pi, 0.0, np.pi, 7.0, 100.0])
    wrapped = frames.headings_to_frame(angles, 0.0)
    assert (wrapped >= -np.pi).all() and (wrapped < np.pi).all()


def test_frame_transforms_compose():
    """World to scene to agent must equal world to agent directly, for a
    vehicle driving an arc.
    """
    steps = np.arange(layout.TOTAL_STEPS)
    turn = 0.03 * steps
    x = 40.0 + 1.5 * steps * np.cos(turn)
    y = -25.0 + 1.5 * steps * np.sin(turn)
    headings = turn + 0.4
    velocities = 15.0 * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    track = scenario_pb2.Track(object_type=scenario_pb2.Track.TYPE_VEHICLE)
    for step in steps:
        track.states.add(
            center_x=x[step],
            center_y=y[step],
            heading=headings[step],
            velocity_x=velocities[step, 0],
            velocity_y=velocities[step, 1],
            length=4.5,
            width=2.0,
            valid=True,
        )
    scene_frame = Frame(np.array([-12.0, 31.0]), -1.2)
    scene_rows = store.track_rows(track, scene_frame, is_sdc=False)
    scene_rows = scene_rows.astype(np.float32)
    two_step = frames.rows_to_frame(scene_rows, frames.agent_frame(scene_rows))

    world = np.stack([x, y], axis=1)
    now = layout.CURRENT_STEP_INDEX
    relative_headings = headings - headings[now]
    direct = {
        layout.AGENT_POSITION: frames.positions_to_frame(
            world, Frame(world[now], headings[now])
        ),
        layout.AGENT_HEADING_COSINE: np.cos(relative_headings),
        layout.AGENT_HEADING_SINE: np.sin(relative_headings),
        layout.AGENT_VELOCITY: frames.directions_to_frame(
            velocities, headings[now]
        ),
    }
    for columns, expected in direct.items():
        assert np.allclose(two_step[:, columns], expected, atol=1e-3), columns


def test_lane_ahead_lands_ahead():
    """A target at (10, 5) facing +y sees a lane dot at (10, 15) 10 m straight
    ahead, at (10, 0) in its own frame.
    """
    lane = lane_rows(1, y=15.0)
    lane[0, layout.MAP_POSITION] = [10.0, 15.0]
    lane[0, layout.MAP_DIRECTION] = [0.0, 1.0]
    frame = Frame(np.array([10.0, 5.0]), np.pi / 2)
    moved = frames.map_rows_to_frame(lane, frame)
    assert np.allclose(moved[0, layout.MAP_POSITION], [10.0, 0.0])
    assert np.allclose(moved[0, layout.MAP_DIRECTION], [1.0, 0.0])
    assert np.all(moved[0, layout.MAP_STOP_POINT] == 0.0)


def test_moving_only_stop_points_matches_moving_every_dot():
    """map_rows_to_frame moves only the dots that carry a stop point; the
    rows must match moving every dot and zeroing the rest, byte for byte.
    """
    generator = np.random.default_rng(6)
    rows = generator.normal(0.0, 50.0, (64, 20, layout.MAP_FEATURE_DIM))
    rows = rows.astype(np.float32)
    has_stop_point = generator.random((64, 20)) < 0.05
    rows[~has_stop_point, layout.MAP_STOP_POINT] = 0.0
    rows[0, 1, layout.MAP_STOP_POINT] = [0.0, 3.0]
    frame = Frame(np.array([12.5, -40.0], np.float32), 2.3)
    moved = frames.map_rows_to_frame(rows, frame)
    expected = reference_implementations.map_rows_to_frame_every_dot(
        rows, frame
    )
    assert moved.dtype == expected.dtype
    assert moved.tobytes() == expected.tobytes()
