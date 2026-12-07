"""Turns one Waymo Scenario proto into staged arrays of agent tracks, map dots
one metre apart and traffic-light histories, all in the scene frame.
"""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from womd import formats, frames, layout
from womd.formats import StagedFile
from womd.frames import Frame
from womd.layout import SIGNAL_HISTORY_SHAPE
from womd_protos import map_pb2, scenario_pb2

# Map feature kinds whose points form a closed polygon rather
# than an open polyline.
MAP_POLYGON_KINDS = ("crosswalk", "speed_bump", "driveway")

Track = scenario_pb2.Track
MapFeature = map_pb2.MapFeature


def scene_frame(scenario: scenario_pb2.Scenario) -> Frame:
    """The scene frame, the self-driving car's world position and heading at
    the current step.
    """
    sdc_track = scenario.tracks[scenario.sdc_track_index]
    sdc_state = sdc_track.states[layout.CURRENT_STEP_INDEX]
    if not sdc_state.valid:
        raise ValueError(f"invalid SDC at current step, {scenario.scenario_id}")
    origin = np.array([sdc_state.center_x, sdc_state.center_y])
    return Frame(origin, sdc_state.heading)


def track_rows(track: Track, frame: Frame, is_sdc: bool) -> ndarray:
    """One agent row per step for a track, in the scene frame; the row layout
    is drawn in womd/layout.py.
    """
    states = track.states
    positions = np.array([[state.center_x, state.center_y] for state in states])
    headings = np.array([state.heading for state in states])
    velocities = np.array([[s.velocity_x, s.velocity_y] for s in states])
    scene_headings = frames.headings_to_frame(headings, frame.heading)
    # The predicted types are proto values 1 to 3 and the first three columns;
    # every other type is the last column.
    type_column = track.object_type - 1
    if not 0 <= type_column < layout.NUM_OBJECT_TYPES:
        type_column = layout.NUM_OBJECT_TYPES

    rows = np.zeros((layout.TOTAL_STEPS, layout.AGENT_FEATURE_DIM))
    rows[:, layout.AGENT_POSITION] = frames.positions_to_frame(positions, frame)
    rows[:, layout.AGENT_HEADING_COSINE] = np.cos(scene_headings)
    rows[:, layout.AGENT_HEADING_SINE] = np.sin(scene_headings)
    rows[:, layout.AGENT_VELOCITY] = frames.directions_to_frame(
        velocities, frame.heading
    )
    rows[:, layout.AGENT_DIMENSIONS] = [[s.length, s.width] for s in states]
    rows[:, layout.AGENT_TYPE.start + type_column] = 1.0
    rows[:, layout.AGENT_IS_SDC] = float(is_sdc)
    return rows


def feature_points(feature: MapFeature) -> ndarray | None:
    """One map feature's raw world-frame points (N, 2), or None if the
    feature has no usable geometry.
    """
    kind_name = feature.WhichOneof("feature_data")
    if kind_name is None:
        return None
    if kind_name == "stop_sign":
        raw_points = [feature.stop_sign.position]
    elif kind_name in MAP_POLYGON_KINDS:
        corners = getattr(feature, kind_name).polygon
        if len(corners) < 2:
            return None
        # The polygon is closed by repeating its first corner.
        raw_points = list(corners) + [corners[0]]
    else:
        raw_points = getattr(feature, kind_name).polyline
    if len(raw_points) == 0:
        return None
    return np.array([[point.x, point.y] for point in raw_points])


def arc_lengths(points: ndarray) -> ndarray:
    """Cumulative arc length along a polyline, starting at 0."""
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(segment_lengths)])


def sample_distances(lengths: ndarray) -> ndarray:
    """Arc lengths to resample at, one per metre plus the final endpoint."""
    spacing = layout.MAP_POINT_SPACING_METRES
    return np.append(np.arange(0.0, lengths[-1], spacing), lengths[-1])


def resample_polyline(points: ndarray) -> ndarray:
    """The polyline's points one metre apart along its length, by linear
    interpolation of x and y against arc length.
    """
    # A repeated vertex adds no length and would leave np.interp two answers.
    is_new = (points[1:] != points[:-1]).any(axis=1)
    points = points[np.concatenate([[True], is_new])]
    lengths = arc_lengths(points)
    if lengths[-1] == 0.0:
        return points[:1]
    distances = sample_distances(lengths)
    resampled_x = np.interp(distances, lengths, points[:, 0])
    resampled_y = np.interp(distances, lengths, points[:, 1])
    return np.stack([resampled_x, resampled_y], axis=1)


def polyline_directions(points: ndarray) -> ndarray:
    """Unit direction per point along a polyline; the last point repeats the
    final segment's direction and a zero-length step repeats the one before.
    """
    if len(points) < 2:
        return np.zeros_like(points)
    steps = np.diff(points, axis=0)
    step_lengths = np.linalg.norm(steps, axis=1, keepdims=True)
    zero_steps = np.flatnonzero(step_lengths[:, 0] == 0.0)
    step_lengths[zero_steps] = 1.0
    directions = steps / step_lengths
    for zero_step in zero_steps:
        if zero_step + 1 < len(directions):
            directions[zero_step] = directions[zero_step + 1]
        elif zero_step > 0:
            directions[zero_step] = directions[zero_step - 1]
    return np.concatenate([directions, directions[-1:]])


def crossing_codes(feature: MapFeature, lengths: ndarray) -> ndarray:
    """Per-dot left and right boundary crossing codes for a lane feature, 0 for
    no boundary and otherwise 1 + the road line type. The raw points' arc
    lengths place each boundary segment on the resampled dots.
    """
    distances = sample_distances(lengths)
    codes = np.zeros((len(distances), 2))
    if feature.WhichOneof("feature_data") != "lane":
        return codes
    for side_index, side_name in enumerate(("left", "right")):
        for segment in getattr(feature.lane, f"{side_name}_boundaries"):
            if segment.boundary_type >= layout.NUM_ROAD_LINE_TYPES:
                raise ValueError(
                    f"lane {feature.id}: unknown boundary type"
                    f" {segment.boundary_type}"
                )
            start_length = lengths[segment.lane_start_index]
            end_length = lengths[segment.lane_end_index]
            first_dot = np.searchsorted(distances, start_length, side="left")
            last_dot = np.searchsorted(distances, end_length, side="right")
            codes[first_dot:last_dot, side_index] = 1.0 + segment.boundary_type
    return codes


def map_rows(
    feature: MapFeature, frame: Frame, stop_points: dict[int, ndarray]
) -> ndarray | None:
    """The feature's rows inside the staging radius, None when it has no usable
    geometry or no dot inside.
    """
    points = feature_points(feature)
    if points is None:
        return None
    spaced = resample_polyline(points)
    directions = polyline_directions(spaced)
    codes = crossing_codes(feature, arc_lengths(points))
    kind_name = feature.WhichOneof("feature_data")
    kind_index = layout.MAP_POLYLINE_KINDS.index(kind_name)
    rows = np.zeros((len(spaced), layout.MAP_FEATURE_DIM))
    rows[:, layout.MAP_POSITION] = frames.positions_to_frame(spaced, frame)
    rows[:, layout.MAP_DIRECTION] = frames.directions_to_frame(
        directions, frame.heading
    )
    rows[:, layout.MAP_KIND.start + kind_index] = 1.0
    rows[:, layout.MAP_LEFT_BOUNDARY_CROSSING] = codes[:, 0]
    rows[:, layout.MAP_RIGHT_BOUNDARY_CROSSING] = codes[:, 1]
    if kind_name == "lane":
        if feature.id in stop_points:
            rows[:, layout.MAP_STOP_POINT] = frames.positions_to_frame(
                stop_points[feature.id], frame
            )
        rows[:, layout.MAP_LANE_TYPE.start + feature.lane.type] = 1.0
        rows[:, layout.MAP_SPEED_LIMIT] = feature.lane.speed_limit_mph
    elif kind_name == "road_line":
        rows[:, layout.MAP_BOUNDARY_TYPE.start + feature.road_line.type] = 1.0
    elif kind_name == "road_edge":
        first_edge_column = (
            layout.MAP_BOUNDARY_TYPE.start + layout.NUM_ROAD_LINE_TYPES
        )
        rows[:, first_edge_column + feature.road_edge.type] = 1.0
    distances = np.linalg.norm(rows[:, layout.MAP_POSITION], axis=1)
    rows = rows[distances <= layout.STAGING_CROP_RADIUS_METRES]
    return rows if len(rows) else None


def traffic_signals(
    scenario: scenario_pb2.Scenario,
) -> tuple[dict[int, ndarray], dict[int, ndarray]]:
    """Lane id to one-hot history (11, 9), and lane id to its first stop point
    in world coordinates.
    """
    histories: dict[int, ndarray] = {}
    stop_points: dict[int, ndarray] = {}
    history_states = scenario.dynamic_map_states[: layout.HISTORY_STEPS]
    for step_index, dynamic_state in enumerate(history_states):
        for lane_state in dynamic_state.lane_states:
            history = histories.setdefault(
                lane_state.lane, np.zeros(SIGNAL_HISTORY_SHAPE)
            )
            history[step_index, lane_state.state] = 1.0
            stop_point = np.array(
                [lane_state.stop_point.x, lane_state.stop_point.y]
            )
            stop_points.setdefault(lane_state.lane, stop_point)
    return histories, stop_points


def worst_spacing_deviation(scenario: scenario_pb2.Scenario) -> float:
    """How far the logged timestamps stray from 10 Hz, in seconds."""
    gaps = np.diff(np.array(scenario.timestamps_seconds))
    if len(gaps) == 0:
        return 0.0
    return float(np.max(np.abs(gaps - layout.TIMESTEP_SECONDS)))


def staged_file(scenario: scenario_pb2.Scenario) -> StagedFile:
    """Everything the later steps read from one scenario."""
    if scenario.current_time_index != layout.CURRENT_STEP_INDEX:
        raise ValueError(
            f"current_time_index {scenario.current_time_index},"
            f" {scenario.scenario_id}"
        )
    frame = scene_frame(scenario)
    tracks = scenario.tracks
    agent_rows = [
        track_rows(track, frame, is_sdc=index == scenario.sdc_track_index)
        for index, track in enumerate(tracks)
    ]
    track_ids = np.array([track.id for track in tracks], dtype=np.int64)
    is_designated = np.zeros(len(tracks), dtype=bool)
    is_designated[[t.track_index for t in scenario.tracks_to_predict]] = True

    histories, stop_points = traffic_signals(scenario)
    no_light = np.zeros(SIGNAL_HISTORY_SHAPE)
    # The empty first block lets a scene with no map concatenate too.
    dots = [np.zeros((0, layout.MAP_FEATURE_DIM))]
    lights = []
    feature_ids = []
    is_interpolating = []
    for feature in scenario.map_features:
        rows = map_rows(feature, frame, stop_points)
        if rows is None:
            continue
        is_lane = feature.WhichOneof("feature_data") == "lane"
        dots.append(rows)
        lights.append(
            histories.get(feature.id, no_light) if is_lane else no_light
        )
        feature_ids.append(feature.id)
        is_interpolating.append(is_lane and feature.lane.interpolating)
    return StagedFile(
        track_rows=np.stack(agent_rows).astype(np.float32),
        track_valid=np.array([[s.valid for s in t.states] for t in tracks]),
        track_ids=track_ids,
        is_designated_target=is_designated,
        is_object_of_interest=np.isin(
            track_ids, np.array(scenario.objects_of_interest, dtype=np.int64)
        ),
        map_rows=np.concatenate(dots).astype(np.float32),
        feature_lengths=np.array([len(d) for d in dots[1:]], dtype=np.int64),
        feature_ids=np.array(feature_ids, dtype=np.int64),
        feature_is_interpolating=np.array(is_interpolating, dtype=bool),
        polyline_signal_histories=np.array(lights, dtype=np.float32).reshape(
            -1, *SIGNAL_HISTORY_SHAPE
        ),
        frame_origin=frame.origin.astype(np.float32),
        frame_heading=np.float32(frame.heading),
        scenario_id=scenario.scenario_id,
        provenance=formats.artifact_provenance(
            "stage.py", scenario.scenario_id
        ),
    )
