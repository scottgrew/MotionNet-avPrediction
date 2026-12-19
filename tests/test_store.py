"""Tests for staging: map rows and their resampling, file naming, duplicate
scenario ids and the pinned layout of a staged file.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tensorflow

import stage
from womd import layout, store
from womd.frames import Frame
from womd_protos import map_pb2, scenario_pb2

STAGING_PIN_PATH = Path(__file__).parent / "staging_pinned.json"
WORLD_FRAME = Frame(np.zeros(2), 0.0)
SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


def points(*corners):
    """Map points as the protos take them."""
    return [{"x": x, "y": y} for x, y in corners]


def world_rows(stop_points=None, **feature):
    """The rows of one map feature, given as MapFeature's own fields, staged
    in the world frame.
    """
    proto = map_pb2.MapFeature(**feature)
    rows = store.map_rows(proto, WORLD_FRAME, stop_points or {})
    assert rows is not None
    return rows


def test_map_rows_layout_for_all_seven_kinds():
    """Every map kind fills its own one-hot column and only the detail columns
    that belong to it.
    """
    line = points((0.0, 0.0), (10.0, 0.0))
    square = {"polygon": points(*SQUARE)}
    lane = {"polyline": line, "type": 2, "speed_limit_mph": 45.0}
    features = {
        "lane": lane,
        "road_line": {"polyline": line, "type": 2},
        "road_edge": {"polyline": line, "type": 1},
        "stop_sign": {"position": {"x": 5.0, "y": 5.0}},
        "crosswalk": square,
        "speed_bump": square,
        "driveway": square,
    }
    assert tuple(features) == tuple(layout.MAP_POLYLINE_KINDS)
    stop_points = {7: np.array([9.0, 1.0])}
    boundary_types = layout.MAP_BOUNDARY_TYPE.start
    # The one-hot detail columns of the kinds that have any, besides the lane.
    detail_columns = {
        "road_line": [boundary_types + 2],
        "road_edge": [boundary_types + layout.NUM_ROAD_LINE_TYPES + 1],
    }
    for kind_index, (kind, fields) in enumerate(features.items()):
        feature_id = 7 if kind == "lane" else 1
        rows = world_rows(stop_points, id=feature_id, **{kind: fields})

        assert rows.shape[1] == layout.MAP_FEATURE_DIM
        assert np.all(np.isfinite(rows))
        kind_block = rows[:, layout.MAP_KIND]
        assert np.all(kind_block.sum(axis=1) == 1.0)
        assert np.all(kind_block[:, kind_index] == 1.0)
        if kind == "lane":
            assert np.all(rows[:, layout.MAP_LANE_TYPE.start + 2] == 1.0)
            assert np.all(rows[:, layout.MAP_SPEED_LIMIT] == 45.0)
            assert np.all(rows[:, layout.MAP_BOUNDARY_TYPE] == 0.0)
            assert np.all(rows[:, layout.MAP_STOP_POINT] == stop_points[7])
            continue
        details = rows[:, layout.MAP_KIND.stop :].any(axis=0)
        used = np.flatnonzero(details) + layout.MAP_KIND.stop
        assert used.tolist() == detail_columns.get(kind, []), kind
        if kind == "stop_sign":
            assert len(rows) == 1
            assert np.all(rows[:, layout.MAP_DIRECTION] == 0.0)


def test_fill_bridges_measured_worst_case_shapes():
    """A 159.8 m two-point road edge and a 62 m corners-only crosswalk are both
    filled so no gap exceeds the dot spacing.
    """
    spacing = layout.MAP_POINT_SPACING_METRES
    ends = points((0.0, 0.0), (159.8, 0.0))
    edge = world_rows(road_edge={"polyline": ends})
    corners = points((0.0, 0.0), (62.0, 0.0), (62.0, 62.0), (0.0, 62.0))
    ring = world_rows(crosswalk={"polygon": corners})
    for rows in (edge, ring):
        steps = np.diff(rows[:, layout.MAP_POSITION], axis=0)
        assert np.all(np.linalg.norm(steps, axis=1) <= spacing + 1e-9)

    assert len(edge) == int(np.ceil(159.8 / spacing)) + 1
    directions = edge[:, layout.MAP_DIRECTION]
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    ring_points = ring[:, layout.MAP_POSITION]
    assert np.allclose(ring_points[0], ring_points[-1])


def test_crop_keeps_polyline_crossing_the_boundary():
    """A polyline that crosses the staging radius keeps its inside part and
    drops the rest.
    """
    crossing = points((-500.0, 1.0), (300.0, 1.0))
    rows = world_rows(road_edge={"polyline": crossing})
    assert len(rows) > 600.0 / layout.MAP_POINT_SPACING_METRES * 0.9
    distances = np.linalg.norm(rows[:, layout.MAP_POSITION], axis=1)
    assert np.all(distances <= layout.STAGING_CROP_RADIUS_METRES)


def test_crossing_codes_survive_resampling():
    """Boundary ranges arrive as raw point indices and must map onto the
    resampled dots.
    """
    boundary = {
        "lane_start_index": 1,
        "lane_end_index": 2,
        "boundary_feature_id": 31,
        "boundary_type": 3,
    }
    line = points((0.0, 0.0), (10.0, 0.0), (30.0, 0.0), (60.0, 0.0))
    rows = world_rows(lane={"polyline": line, "left_boundaries": [boundary]})
    assert len(rows) == int(60.0 / layout.MAP_POINT_SPACING_METRES) + 1
    left_codes = rows[:, layout.MAP_LEFT_BOUNDARY_CROSSING]
    assert np.flatnonzero(left_codes).tolist() == list(range(10, 31))
    assert np.all(left_codes[10:31] == 1 + 3)
    assert np.all(rows[:, layout.MAP_RIGHT_BOUNDARY_CROSSING] == 0.0)


def test_zero_length_first_segment_uses_the_next_direction():
    """The first dot follows the next non-degenerate segment, not the last."""
    repeated_start = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    directions = store.polyline_directions(repeated_start)
    assert np.allclose(directions[0], [1.0, 0.0])


def test_duplicate_vertex_resamples_like_the_simplified_polyline():
    """Repeated vertices must not flatten arc length before interpolation."""
    clean = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    repeated = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    assert np.allclose(
        store.resample_polyline(clean), store.resample_polyline(repeated)
    )


def test_feature_row_layout_is_pinned():
    """The row widths the staged data was written with."""
    assert layout.MAP_FEATURE_DIM == 32
    assert layout.AGENT_FEATURE_DIM == 13


def fixture_track(track_id, object_type, start_x, y):
    """A fully valid track that moves 0.1 m per step along x."""
    state = {"center_y": y, "velocity_x": 1.0, "length": 4.0, "width": 2.0}
    states = [
        state | {"center_x": start_x + 0.1 * step, "valid": True}
        for step in range(layout.TOTAL_STEPS)
    ]
    return {"id": track_id, "object_type": object_type, "states": states}


def fixture_scenario(scenario_id):
    """A small scenario with three tracks, two neighbouring lanes, a road edge,
    a stop sign and one traffic signal.
    """
    lane_range = {"lane_start_index": 0, "lane_end_index": 1}
    boundary = lane_range | {"boundary_feature_id": 8}
    right_neighbour = {
        "feature_id": 9,
        "self_start_index": 0,
        "self_end_index": 1,
        "neighbor_start_index": 0,
        "neighbor_end_index": 1,
        "boundaries": [boundary | {"boundary_type": 1}],
    }
    signalled_lane = {
        "polyline": points((0.0, 1.0), (10.0, 1.0)),
        "type": 2,
        "speed_limit_mph": 45.0,
        "interpolating": True,
        "entry_lanes": [6],
        "exit_lanes": [9],
        "left_boundaries": [boundary | {"boundary_type": 2}],
        "right_neighbors": [right_neighbour],
    }
    other_lane = {"polyline": points((0.0, 4.0), (10.0, 4.0)), "type": 2}
    road_edge = {"polyline": points((0.0, -5.0), (50.0, -5.0)), "type": 1}
    stop_sign = {"position": {"x": 8.0, "y": 1.0}, "lane": [7]}
    signal = {
        "lane": 7,
        "state": map_pb2.TrafficSignalLaneState.LANE_STATE_GO,
        "stop_point": {"x": 9.0, "y": 1.0},
    }
    return scenario_pb2.Scenario(
        scenario_id=scenario_id,
        current_time_index=layout.CURRENT_STEP_INDEX,
        sdc_track_index=0,
        tracks=[
            fixture_track(100, scenario_pb2.Track.TYPE_VEHICLE, 0.0, 0.0),
            fixture_track(200, scenario_pb2.Track.TYPE_PEDESTRIAN, 5.0, 5.0),
            fixture_track(300, scenario_pb2.Track.TYPE_OTHER, -5.0, 2.0),
        ],
        tracks_to_predict=[{"track_index": 1}],
        objects_of_interest=[300],
        map_features=[
            {"id": 7, "lane": signalled_lane},
            {"id": 9, "lane": other_lane},
            {"id": 8, "road_edge": road_edge},
            {"id": 10, "stop_sign": stop_sign},
        ],
        dynamic_map_states=[{"lane_states": [signal]}],
    )


def staged_shards(directory, *shards):
    """Stages shards, each given as its scenario ids, through TFRecord files
    like Waymo's. Returns the staged files and the spacing deviations.
    """
    output_directory = directory / "staged"
    output_directory.mkdir()
    spacing_deviations = []
    for index, scenario_ids in enumerate(shards):
        shard_path = directory / f"training.tfrecord-{index:05d}-of-01000"
        with tensorflow.io.TFRecordWriter(str(shard_path)) as writer:
            for scenario_id in scenario_ids:
                writer.write(fixture_scenario(scenario_id).SerializeToString())
        deviations, _ = stage.stage_shard(
            shard_path, output_directory, skip_existing=False
        )
        spacing_deviations.extend(deviations)
    return sorted(output_directory.glob("*.npz")), spacing_deviations


def test_staging_names_files_by_scenario_id(tmp_path):
    """Each scenario becomes one file named by its id, across shards."""
    written, spacing_deviations = staged_shards(
        tmp_path, ["aaa111", "bbb222"], ["ccc333"]
    )
    assert [path.stem for path in written] == ["aaa111", "bbb222", "ccc333"]
    assert len(spacing_deviations) == 3


def test_duplicate_scenario_ids_are_refused(tmp_path):
    """Two scenarios with the same id would overwrite each other, so staging
    must stop.
    """
    with pytest.raises(FileExistsError):
        staged_shards(tmp_path, ["same0001"], ["same0001"])


def test_only_lanes_carry_a_light():
    """The signalled lane keeps its light history; a road edge with the same id
    and the neighbouring lane carry none.
    """
    scenario = fixture_scenario("light001")
    scenario.map_features[2].id = 7
    staged = store.staged_file(scenario)
    expected = np.zeros_like(staged.polyline_signal_histories)
    expected[0, 0, map_pb2.TrafficSignalLaneState.LANE_STATE_GO] = 1.0
    assert staged.feature_ids.tolist() == [7, 9, 7, 10]
    assert np.array_equal(staged.polyline_signal_histories, expected)


def test_scene_without_a_map_stages_empty_arrays():
    scenario = fixture_scenario("nomap001")
    del scenario.map_features[:]
    staged = store.staged_file(scenario)
    assert staged.map_rows.shape == (0, layout.MAP_FEATURE_DIM)
    no_signals = (0, *layout.SIGNAL_HISTORY_SHAPE)
    assert staged.polyline_signal_histories.shape == no_signals
    assert staged.feature_lengths.shape == (0,)


def staged_structure(directory):
    """The shape and dtype of every array in a staged file, as the pin file
    records them; any string width counts as str.
    """
    (path,), _ = staged_shards(directory, ["pin00001"])
    structure = {}
    with np.load(path) as arrays:
        for name in sorted(arrays.files):
            array = arrays[name]
            dtype = "str" if array.dtype.kind == "U" else str(array.dtype)
            structure[name] = {"shape": list(array.shape), "dtype": dtype}
    return structure


def write_staging_pin():
    """Rewrites the pin file from the current staging code. Run by hand after a
    deliberate layout change.
    """
    with tempfile.TemporaryDirectory() as directory:
        structure = staged_structure(Path(directory))
    STAGING_PIN_PATH.write_text(json.dumps(structure, indent=2) + "\n")


def test_staged_structure_matches_pin(tmp_path):
    """The staged layout must equal the pinned one, because the Kaggle datasets
    were staged with it.
    """
    pinned = json.loads(STAGING_PIN_PATH.read_text())
    assert staged_structure(tmp_path) == pinned
