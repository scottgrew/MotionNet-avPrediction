"""Plays staged scenes into a Rerun viewer or .rrd at their own 10 Hz. At the
current step the model runs on the scene and each designated target's 6 kept
futures are drawn, then the logged future plays so the prediction and what
the agents did are on screen together.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
import functools
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from numpy import ndarray

import submit
from submit import Predict
from womd import frames, layout, views
from womd.checkpoint import load_predictor
from womd.formats import StagedFile
from womd.pruning import SubmittedModes as Kept

# The viewer installed with rerun-sdk; make does not put .venv/bin on PATH.
VIEWER = Path(sys.executable).with_name("rerun")
TIMELINE = "time"

# Drawing sizes in metres. Staged rows carry no height, so every box gets
# the same one.
BOX_HEIGHT = 1.5
MAP_LINE_WIDTH = 0.15
STOP_SIGN_MARKER_METRES = 0.4
FUTURE_LINE_WIDTH = 0.3
# A future's opacity is this floor plus the rest scaled by its confidence
# over the target's most confident future.
FUTURE_OPACITY_FLOOR = 0.2


def rgba(
    red: float, green: float, blue: float, alpha: float = 1.0
) -> tuple[int, int, int, int]:
    return tuple(round(255 * value) for value in (red, green, blue, alpha))


# One map colour per entry of layout.MAP_POLYLINE_KINDS, in its order.
MAP_KIND_COLORS = (
    rgba(0.35, 0.35, 0.35),
    rgba(0.85, 0.85, 0.85),
    rgba(0.6, 0.6, 0.6),
    rgba(0.9, 0.2, 0.2),
    rgba(0.5, 0.5, 0.8),
    rgba(0.8, 0.6, 0.2),
    rgba(0.4, 0.4, 0.3),
)
# Vehicle, pedestrian, cyclist and other, the order of the type one-hot.
AGENT_TYPE_COLORS = (
    rgba(0.3, 0.5, 0.9),
    rgba(0.3, 0.8, 0.4),
    rgba(0.9, 0.8, 0.3),
    rgba(0.6, 0.6, 0.6),
)
SELF_DRIVING_CAR_COLOR = rgba(0.9, 0.9, 0.9)
TARGET_RGB = (1.0, 0.5, 0.1)
TARGET_COLOR = rgba(*TARGET_RGB)


class MapLayer(NamedTuple):
    strips: list[ndarray]  # each (dots, 3) float32 metres, z 0
    strip_colors: ndarray  # (strips, 4) uint8
    markers: ndarray  # (single-dot features, 3) float32, z 0
    marker_colors: ndarray  # (single-dot features, 4) uint8


class Boxes(NamedTuple):
    centers: ndarray  # (boxes, 3) float32; z is BOX_HEIGHT / 2
    half_sizes: ndarray  # (boxes, 3) float32
    yaws: ndarray  # (boxes,) radians
    colors: ndarray  # (boxes, 4) uint8


class Lines(NamedTuple):
    strips: list[ndarray]  # each (points, 3) float32, z 0
    colors: ndarray  # (strips, 4) uint8


def on_ground(xy: ndarray) -> ndarray:
    """(n, 2) positions as (n, 3) float32 with z 0."""
    return np.pad(
        np.asarray(xy, dtype=np.float32).reshape(-1, 2), ((0, 0), (0, 1))
    )


def color_rows(colors: list[tuple[int, int, int, int]]) -> ndarray:
    return np.array(colors, dtype=np.uint8).reshape(-1, 4)


def kind_color(row: ndarray) -> tuple[int, int, int, int]:
    return MAP_KIND_COLORS[row[layout.MAP_KIND].argmax()]


def map_layer(scenario: StagedFile) -> MapLayer:
    """Every map feature as one line through its dots, or a marker when it has
    one dot, coloured by kind.
    """
    split_at = np.cumsum(scenario.feature_lengths)[:-1]
    has_map = len(scenario.feature_lengths) > 0
    features = np.split(scenario.map_rows, split_at) if has_map else []
    lines = [rows for rows in features if len(rows) > 1]
    dots = [rows[0] for rows in features if len(rows) == 1]
    return MapLayer(
        strips=[on_ground(rows[:, layout.MAP_POSITION]) for rows in lines],
        strip_colors=color_rows([kind_color(rows[0]) for rows in lines]),
        markers=on_ground([row[layout.MAP_POSITION] for row in dots]),
        marker_colors=color_rows([kind_color(row) for row in dots]),
    )


def agent_color(rows: ndarray, is_target: bool) -> tuple[int, int, int, int]:
    if is_target:
        return TARGET_COLOR
    if rows[layout.AGENT_IS_SDC] == 1.0:
        return SELF_DRIVING_CAR_COLOR
    return AGENT_TYPE_COLORS[rows[layout.AGENT_TYPE].argmax()]


def agent_boxes(scenario: StagedFile, tracks: ndarray, step: int) -> Boxes:
    """A box for every track valid at the step, the predicted ones in orange."""
    valid = np.flatnonzero(scenario.track_valid[:, step])
    rows = scenario.track_rows[valid, step]
    lift = np.full((len(valid), 1), 0.5 * BOX_HEIGHT, dtype=np.float32)
    is_target = np.isin(valid, tracks)
    return Boxes(
        centers=np.hstack([rows[:, layout.AGENT_POSITION], lift]),
        half_sizes=np.hstack([0.5 * rows[:, layout.AGENT_DIMENSIONS], lift]),
        yaws=np.arctan2(
            rows[:, layout.AGENT_HEADING_SINE],
            rows[:, layout.AGENT_HEADING_COSINE],
        ),
        colors=color_rows(list(map(agent_color, rows, is_target))),
    )


def future_lines(scenario: StagedFile, tracks: ndarray, kept: Kept) -> Lines:
    """Each predicted track's 6 futures in the scene frame, starting at its
    current position, more opaque the more confident.
    """
    floor = FUTURE_OPACITY_FLOOR
    strips, colors = [], []
    kept_rows = zip(
        tracks, kept.trajectories.numpy(), kept.confidences, strict=True
    )
    for track_index, paths, confidences in kept_rows:
        frame = frames.agent_frame(scenario.track_rows[track_index])
        scene_paths = frames.positions_from_frame(paths, frame)
        strips += [
            on_ground(np.concatenate([frame.origin[None], path]))
            for path in scene_paths
        ]
        relative = (confidences / confidences.max()).tolist()
        colors += [
            rgba(*TARGET_RGB, alpha=floor + (1.0 - floor) * confidence)
            for confidence in relative
        ]
    return Lines(strips, color_rows(colors))


def yaw_quaternions(yaws: ndarray) -> ndarray:
    half = 0.5 * yaws
    quaternions = np.zeros((len(yaws), 4), dtype=np.float32)
    quaternions[:, 2] = np.sin(half)
    quaternions[:, 3] = np.cos(half)
    return quaternions


def blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(rrb.Spatial3DView(origin="/world", name="scene"))


def open_stream(*, viewer: bool, record: Path | None) -> rr.RecordingStream:
    rec = rr.RecordingStream("waymo_live")
    sinks = []
    if viewer:
        # spawn() ignores the call unless given an enabled recording.
        rr.spawn(connect=False, recording=rec, executable_path=str(VIEWER))
        sinks.append(rr.GrpcSink())
    if record:
        record.parent.mkdir(parents=True, exist_ok=True)
        sinks.append(rr.FileSink(record))
    rec.set_sinks(*sinks, default_blueprint=blueprint())
    return rec


class LiveView:
    """Owns the recording stream and plays scenes through it at the logged
    pace.
    """

    def __init__(
        self,
        predict: Predict,
        stream: rr.RecordingStream,
        step_seconds: float = layout.TIMESTEP_SECONDS,
    ) -> None:
        self.predict = predict
        self.stream = stream
        self.step_seconds = step_seconds

    def predict_now(self, scenario: StagedFile, tracks: ndarray) -> None:
        start = time.perf_counter()
        kept = submit.predict_scene(self.predict, scenario, tracks)
        milliseconds = 1000 * (time.perf_counter() - start)
        lines = future_lines(scenario, tracks, kept)
        self.stream.log(
            "/world/futures",
            rr.LineStrips3D(
                lines.strips, colors=lines.colors, radii=FUTURE_LINE_WIDTH / 2
            ),
        )
        print(
            f"{scenario.scenario_id}: {len(tracks)} targets predicted in"
            f" {milliseconds:.0f} ms"
        )

    def play(self, scenario: StagedFile) -> None:
        """Sends the scene's steps, each due step_seconds after the last; a step
        that falls behind is sent at once. The model runs at the current step on
        the designated targets.
        """
        tracks = views.designated_tracks(scenario)
        self.stream.set_time(TIMELINE, timestamp=time.time())
        self.stream.log("/world/futures", rr.Clear(recursive=False))
        layer = map_layer(scenario)
        self.stream.log(
            "/world/map/lines",
            rr.LineStrips3D(
                layer.strips,
                colors=layer.strip_colors,
                radii=MAP_LINE_WIDTH / 2,
            ),
        )
        marker_half = STOP_SIGN_MARKER_METRES / 2
        self.stream.log(
            "/world/map/stop_signs",
            rr.Boxes3D(
                centers=layer.markers,
                half_sizes=[[marker_half] * 3] * len(layer.markers),
                colors=layer.marker_colors,
            ),
        )
        start = time.monotonic()
        step_count = scenario.track_valid.shape[1]
        for step in range(step_count):
            due = start + step * self.step_seconds
            time.sleep(max(0.0, due - time.monotonic()))
            self.stream.set_time(TIMELINE, timestamp=time.time())
            boxes = agent_boxes(scenario, tracks, step)
            self.stream.log(
                "/world/agents",
                rr.Boxes3D(
                    centers=boxes.centers,
                    half_sizes=boxes.half_sizes,
                    quaternions=yaw_quaternions(boxes.yaws),
                    colors=boxes.colors,
                ),
            )
            if step == layout.CURRENT_STEP_INDEX:
                self.predict_now(scenario, tracks)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("staged_directory", type=Path)
    parser.add_argument(
        "--viewer", action="store_true", help="stream to a spawned Rerun viewer"
    )
    parser.add_argument(
        "--record", type=Path, help="write the session to this .rrd"
    )
    arguments = parser.parse_args(argv)
    if not arguments.viewer and arguments.record is None:
        parser.error("--viewer or --record is needed")
    return arguments


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parse_args(argv)
    predictor = load_predictor(arguments.checkpoint)
    predict = functools.partial(submit.model_modes, predictor)
    stream = open_stream(viewer=arguments.viewer, record=arguments.record)
    view = LiveView(predict, stream)
    for path in sorted(arguments.staged_directory.glob("*.npz")):
        view.play(StagedFile.load(path))
    stream.flush()


if __name__ == "__main__":
    main()
