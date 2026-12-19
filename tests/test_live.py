"""live.py: the layers drawn in Rerun and the stream they go to. No viewer
is spawned."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from builders import lane_rows, two_lane_scene

import live
import submit
from womd import layout, views


def vehicle_scene(track_count: int):
    """two_lane_scene with every track a vehicle, so its targets can be
    predicted.
    """
    scene = two_lane_scene(track_count)
    scene.track_rows[..., layout.AGENT_TYPE.start] = 1.0
    return scene


def scene_with_stop_sign():
    scene = vehicle_scene(track_count=2)
    sign = np.zeros((1, layout.MAP_FEATURE_DIM), dtype=np.float32)
    sign[0, layout.MAP_POSITION] = [3.0, 4.0]
    stop_kind = layout.MAP_POLYLINE_KINDS.index("stop_sign")
    sign[0, layout.MAP_KIND.start + stop_kind] = 1.0
    return scene._replace(
        map_rows=np.concatenate([scene.map_rows, sign]),
        feature_lengths=np.array([11, 11, 1], dtype=np.int64),
        feature_ids=np.array([101, 102, 103], dtype=np.int64),
        feature_is_interpolating=np.zeros(3, dtype=bool),
        polyline_signal_histories=np.concatenate(
            [
                scene.polyline_signal_histories,
                scene.polyline_signal_histories[:1],
            ]
        ),
    )


def test_map_draws_lines_and_one_marker_per_single_dot_feature():
    layer = live.map_layer(scene_with_stop_sign())
    assert [len(strip) for strip in layer.strips] == [11, 11]
    np.testing.assert_array_equal(
        layer.strips[0][:, :2], lane_rows(11, 0.0)[:, :2]
    )
    np.testing.assert_array_equal(layer.strips[1][:, 2], 0.0)
    lane = layout.MAP_POLYLINE_KINDS.index("lane")
    np.testing.assert_array_equal(
        layer.strip_colors, [live.MAP_KIND_COLORS[lane]] * 2
    )
    np.testing.assert_array_equal(layer.markers, [[3.0, 4.0, 0.0]])
    stop = layout.MAP_POLYLINE_KINDS.index("stop_sign")
    np.testing.assert_array_equal(
        layer.marker_colors, [live.MAP_KIND_COLORS[stop]]
    )


def test_empty_map_draws_nothing():
    scene = two_lane_scene(track_count=2)
    empty = scene._replace(
        map_rows=np.zeros((0, layout.MAP_FEATURE_DIM), dtype=np.float32),
        feature_lengths=np.zeros(0, dtype=np.int64),
    )
    layer = live.map_layer(empty)
    assert layer.strips == []
    assert layer.markers.shape == (0, 3)


def test_agent_boxes_cover_valid_tracks_with_targets_in_orange():
    scene = vehicle_scene(track_count=3)
    scene.track_rows[1, :, layout.AGENT_HEADING_COSINE] = 0.0
    scene.track_rows[1, :, layout.AGENT_HEADING_SINE] = 1.0
    scene.track_rows[:, :, layout.AGENT_DIMENSIONS] = [4.0, 2.0]
    boxes = live.agent_boxes(scene, np.array([0]), layout.CURRENT_STEP_INDEX)
    # Track 2 is not valid at the current step.
    half = live.BOX_HEIGHT / 2
    np.testing.assert_allclose(
        boxes.centers, [[5.0, 0.0, half], [5.0, 40.0, half]]
    )
    np.testing.assert_allclose(boxes.half_sizes, [[2.0, 1.0, half]] * 2)
    np.testing.assert_allclose(boxes.yaws, [0.0, np.pi / 2], atol=1e-6)
    vehicle = live.AGENT_TYPE_COLORS[0]
    np.testing.assert_array_equal(boxes.colors, [live.TARGET_COLOR, vehicle])


def test_futures_start_at_the_target_and_fade_with_confidence():
    scene = vehicle_scene(track_count=2)
    tracks = views.designated_tracks(scene)
    kept = submit.predict_scene(submit.constant_velocity, scene, tracks)
    lines = live.future_lines(scene, tracks, kept)
    assert len(lines.strips) == 6 * len(tracks)
    origins = np.array([strip[0, :2] for strip in lines.strips])
    np.testing.assert_allclose(origins[:6], [[5.0, 0.0]] * 6)
    np.testing.assert_allclose(origins[6:], [[5.0, 40.0]] * 6)
    alphas = lines.colors[:, 3]
    assert alphas.max() == 255
    assert alphas.min() >= round(255 * live.FUTURE_OPACITY_FLOOR)


def test_play_writes_every_layer_to_a_recording(tmp_path: Path):
    path = tmp_path / "live.rrd"
    stream = live.open_stream(viewer=False, record=path)
    view = live.LiveView(submit.constant_velocity, stream, step_seconds=0.0)
    view.play(scene_with_stop_sign())
    stream.flush()
    assert path.stat().st_size > 0


def test_viewer_is_spawned_for_the_stream(tmp_path: Path, monkeypatch):
    # rr.spawn with no recording and no global one does nothing.
    calls = []
    monkeypatch.setattr(rr, "spawn", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(rr, "GrpcSink", lambda: rr.FileSink(tmp_path / "v.rrd"))
    stream = live.open_stream(viewer=True, record=None)
    assert calls == [
        {
            "connect": False,
            "recording": stream,
            "executable_path": str(live.VIEWER),
        }
    ]
    assert live.VIEWER.is_file()


def test_stream_needs_a_viewer_or_a_record():
    with pytest.raises(SystemExit):
        live.parse_args(["ckpt.pt", "staged"])
