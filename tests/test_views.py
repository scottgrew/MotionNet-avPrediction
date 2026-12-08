"""Tests for the per-target views of a scene and the chunk search."""

from typing import NamedTuple

import numpy as np
import reference_implementations
from builders import STAGED_SCENES, needs_scenes

from womd import formats, layout, views


def rotated_scenario(scenario, angle, shift):
    """The same staged scenario with every position, direction and heading
    turned by angle about the origin and then moved by shift, computed with
    its own rotation matrix rather than womd/frames.py.
    """
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    tracks = scenario.track_rows.astype(np.float64)
    heading = slice(layout.AGENT_HEADING_COSINE, layout.AGENT_HEADING_SINE + 1)
    for columns in (layout.AGENT_POSITION, layout.AGENT_VELOCITY, heading):
        tracks[..., columns] = tracks[..., columns] @ rotation.T
    tracks[..., layout.AGENT_POSITION] += shift
    rows = scenario.map_rows.astype(np.float64)
    # Zeros mean no stop point, and stay zeros.
    has_stop = (rows[:, layout.MAP_STOP_POINT] != 0.0).any(axis=1)
    for columns in (
        layout.MAP_POSITION,
        layout.MAP_DIRECTION,
        layout.MAP_STOP_POINT,
    ):
        rows[:, columns] = rows[:, columns] @ rotation.T
    rows[:, layout.MAP_POSITION] += shift
    rows[has_stop, layout.MAP_STOP_POINT] += shift
    return scenario._replace(
        track_rows=tracks.astype(np.float32), map_rows=rows.astype(np.float32)
    )


@needs_scenes
def test_inputs_ignore_where_the_scene_sits():
    """Turning and moving a whole staged scene must leave every target's
    inputs unchanged, since they are all expressed in the target's frame.
    """
    scenario = formats.StagedFile.load(STAGED_SCENES[0])
    tracks = views.designated_tracks(scenario)
    moved = rotated_scenario(scenario, 2.1, np.array([-310.0, 75.5]))
    original = views.scene_inputs(scenario, tracks)._asdict()
    turned = views.scene_inputs(moved, tracks)._asdict()
    for name, before in original.items():
        assert np.allclose(before, turned[name], atol=2e-3), name


def test_path_distance_matches_dense_sampling():
    """The closed-form distance to the 8 s path equals the smallest distance
    to 2,001 points sampled along it.
    """
    points = np.random.default_rng(3).uniform(-60.0, 60.0, (200, 2))
    for path_end in (np.array([30.0, -8.0]), np.zeros(2)):
        samples = np.linspace(0.0, 1.0, 2001)[:, None] * path_end
        gaps = np.linalg.norm(points[:, None] - samples[None], axis=-1)
        closed_form = views.segment_distance(points, path_end)
        assert np.allclose(closed_form, gaps.min(axis=1), atol=0.02)


class SyntheticMap(NamedTuple):
    """The three map fields views.scene_chunks reads."""

    feature_lengths: np.ndarray
    map_rows: np.ndarray
    polyline_signal_histories: np.ndarray


def one_dot_chunks(positions):
    """One single-dot polyline, so one chunk, per position."""
    count = len(positions)
    rows = np.zeros((count, layout.MAP_FEATURE_DIM), np.float32)
    rows[:, layout.MAP_POSITION] = positions
    lights = np.zeros((count, *layout.SIGNAL_HISTORY_SHAPE))
    lengths = np.ones(count, dtype=np.int64)
    return views.scene_chunks(SyntheticMap(lengths, rows, lights))


def assert_nearest_like_a_full_sort(chunks, start, travel):
    expected = reference_implementations.nearest_chunks_full_sort(
        chunks, start, travel
    )
    chosen = views.nearest_chunks(chunks, start, travel)
    assert np.array_equal(chosen, expected)


@needs_scenes
def test_bounded_chunk_search_matches_a_full_sort():
    """Skipping chunks that cannot be among the nearest picks the same chunks
    in the same order as sorting them all: for every designated target of
    40 staged scenes, and for exact ties around a standing and a moving
    target, where the stable order by chunk index must survive.
    """
    for path in STAGED_SCENES[:40]:
        scenario = formats.StagedFile.load(path)
        chunks = views.scene_chunks(scenario)
        for target in views.designated_tracks(scenario):
            now = scenario.track_rows[target, layout.CURRENT_STEP_INDEX]
            travel = now[layout.AGENT_VELOCITY] * layout.FUTURE_HORIZON_SECONDS
            assert_nearest_like_a_full_sort(
                chunks, now[layout.AGENT_POSITION], travel
            )

    # 200 chunks on each of four points 10 m away, then 200 at 40 m: the
    # cut at 256 falls inside a run of exact ties.
    ring = [[10.0, 0.0], [0.0, 10.0], [-10.0, 0.0], [0.0, -10.0]]
    positions = np.array(ring * 200 + [[40.0, 0.0]] * 200, np.float32)
    chunks = one_dot_chunks(np.random.default_rng(4).permutation(positions))
    start = np.zeros(2, np.float32)
    for travel in ([0.0, 0.0], [0.0, 30.0]):
        assert_nearest_like_a_full_sort(
            chunks, start, np.array(travel, np.float32)
        )


def test_padding_matches_numpy_pad():
    """padded fills to the slot count with zeros of the same dtype, and hands
    back an array that already fills them unchanged.
    """
    history = np.arange(3 * 11 * 13, dtype=np.float32).reshape(3, 11, 13)
    mask = np.ones((3, 11), dtype=bool)
    for array in (history, mask):
        widths = [(0, 5)] + [(0, 0)] * (array.ndim - 1)
        padded = views.padded(array, 8)
        assert padded.dtype == array.dtype
        assert np.array_equal(padded, np.pad(array, widths))
    assert views.padded(history, 3) is history
