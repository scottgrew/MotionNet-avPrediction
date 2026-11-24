"""Records one scene at its current step for Lichtblick: each designated
target's logged future, the regression model's 6 modes, the diffusion
decoder's 64 sampled futures and its 6 endpoint-NMS modes. The agents play
every step, so the truth unrolls against predictions made at the current step
and held again at the last step. Import wd_layout.json in Lichtblick.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
import functools
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import foxglove
import numpy as np
import torch
from foxglove import messages
from foxglove.channels import SceneUpdateChannel
from numpy import ndarray

import submit
import wd_pick
from live import (
    LayerUpdate,
    agents_update,
    color,
    flat_pose,
    line_strip,
    map_update,
    scene_update,
)
from rolling import TIMESTEP_NANOSECONDS, log_timestamp, truth_paths
from womd import frames, layout, pruning, views
from womd.checkpoint import load_predictor
from womd.denoiser import encode_frozen
from womd.diffusion_task import (
    DiffusionModel,
    load_diffusion,
    log_shares,
    modes_from_samples,
    sample_futures,
)
from womd.formats import StagedFile
from womd.frames import Frame
from womd.pruning import SubmittedModes as Kept

MAP_TOPIC = "/map"
AGENTS_TOPIC = "/agents"
TRUTH_TOPIC = "/truth"
REGRESSION_TOPIC = "/regression"
SAMPLES_TOPIC = "/diffusion/samples"
MODES_TOPIC = "/diffusion/modes"
TOPICS = (
    MAP_TOPIC,
    AGENTS_TOPIC,
    TRUTH_TOPIC,
    REGRESSION_TOPIC,
    SAMPLES_TOPIC,
    MODES_TOPIC,
)
# The step the prediction is made at, and the last step, where the truth
# ends; both publish the same predictions so that seeking keeps them.
PREDICTION_STEP = layout.CURRENT_STEP_INDEX
SHOWN_STEPS = (PREDICTION_STEP, layout.TOTAL_STEPS - 1)

TRUTH_RGB = (0.2, 0.5, 1.0)
REGRESSION_RGB = (0.1, 0.8, 0.2)
DIFFUSION_RGB = (0.9, 0.1, 0.9)
TRUTH_LINE_WIDTH = 0.12
SAMPLE_LINE_WIDTH = 0.05
SAMPLE_COLOR = color(0.5, 0.5, 0.5, 0.25)
# A mode's line width and opacity grow with its confidence.
MODE_WIDTH_FLOOR = 0.1
MODE_WIDTH_PER_CONFIDENCE = 1.0
MODE_OPACITY_FLOOR = 0.3
LABEL_FONT_METRES = 1.5


def mode_width(confidence: float) -> float:
    return MODE_WIDTH_FLOOR + MODE_WIDTH_PER_CONFIDENCE * confidence


def mode_opacity(confidence: float) -> float:
    return MODE_OPACITY_FLOOR + (1.0 - MODE_OPACITY_FLOOR) * confidence


def mode_lines(paths: ndarray, confidences: ndarray, rgb) -> list:
    """One line per mode, wider and more opaque the more confident it is."""
    lines = []
    for path, confidence in zip(paths, confidences, strict=True):
        line_color = color(*rgb, mode_opacity(float(confidence)))
        lines.append(
            line_strip(path, mode_width(float(confidence)), line_color)
        )
    return lines


def mode_labels(endpoints: ndarray, confidences: ndarray, rgb) -> list:
    """One label per mode at its endpoint, with its confidence in percent."""
    labels = []
    for endpoint, confidence in zip(endpoints, confidences, strict=True):
        labels.append(
            messages.TextPrimitive(
                pose=flat_pose(endpoint, 0.0, 0.0),
                billboard=True,
                font_size=LABEL_FONT_METRES,
                scale_invariant=False,
                color=color(*rgb),
                text=f"{100 * float(confidence):.0f}%",
            )
        )
    return labels


def arm_update(name: str, stamp, kept: Kept, rgb) -> LayerUpdate:
    """One arm's modes for every target, in the scene frame."""
    lines = []
    texts = []
    target_modes = zip(
        kept.trajectories.numpy(), kept.confidences.numpy(), strict=True
    )
    for paths, confidences in target_modes:
        lines.extend(mode_lines(paths, confidences, rgb))
        texts.extend(mode_labels(paths[:, -1], confidences, rgb))
    return scene_update(name, stamp, lines=lines, texts=texts)


def sample_update(samples: ndarray, stamp) -> LayerUpdate:
    lines = [
        line_strip(path, SAMPLE_LINE_WIDTH, SAMPLE_COLOR)
        for target_samples in samples
        for path in target_samples
    ]
    return scene_update("diffusion_samples", stamp, lines=lines)


def truth_update(scenario, tracks: ndarray, stamp) -> LayerUpdate:
    paths = truth_paths(scenario, tracks, PREDICTION_STEP)
    truth_color = color(*TRUTH_RGB)
    lines = [line_strip(path, TRUTH_LINE_WIDTH, truth_color) for path in paths]
    return scene_update("truth", stamp, lines=lines)


class Arms(NamedTuple):
    """One scene's predictions, all in the scene frame."""

    regression: Kept  # 6 modes per target, 16 steps
    samples: ndarray  # (targets, 64, 80, 2)
    modes: Kept  # 6 endpoint-NMS modes per target, 16 steps


def prediction_layers(scenario, tracks, arms: Arms, stamp):
    """The four prediction topics at one shown step, in topic order."""
    regression_layer = arm_update(
        "regression", stamp, arms.regression, REGRESSION_RGB
    )
    modes_layer = arm_update(
        "diffusion_modes", stamp, arms.modes, DIFFUSION_RGB
    )
    return (
        (TRUTH_TOPIC, truth_update(scenario, tracks, stamp)),
        (REGRESSION_TOPIC, regression_layer),
        (SAMPLES_TOPIC, sample_update(arms.samples, stamp)),
        (MODES_TOPIC, modes_layer),
    )


def view_recording(
    scenario, regression: Kept, samples: ndarray, modes: Kept
) -> Iterator[tuple[str, int, LayerUpdate]]:
    """Yields (topic, log_time_ns, message) in non-decreasing log time."""
    tracks = views.designated_tracks(scenario)
    arms = Arms(regression, samples, modes)
    yield (MAP_TOPIC, 0, map_update(scenario, log_timestamp(0)))
    for step in range(layout.TOTAL_STEPS):
        log_time = step * TIMESTEP_NANOSECONDS
        stamp = log_timestamp(step)
        agents = agents_update(scenario, tracks, step, stamp)
        yield (AGENTS_TOPIC, log_time, agents)
        if step not in SHOWN_STEPS:
            continue
        layers = prediction_layers(scenario, tracks, arms, stamp)
        for topic, layer in layers:
            yield (topic, log_time, layer)


def to_scene_frame(paths: ndarray, target_frames: list[Frame]) -> ndarray:
    """Each target's paths, leading axis per target, moved from its own frame
    to the scene frame.
    """
    return np.stack(
        [
            frames.positions_from_frame(path, frame)
            for path, frame in zip(paths, target_frames, strict=True)
        ]
    )


def diffusion_arm(
    scenario, tracks: ndarray, diffusion: DiffusionModel
) -> tuple[ndarray, Kept]:
    """The decoder's sampled futures (targets, 64, 80, 2) and its 6 modes,
    each in its target's own frame.
    """
    batch = views.scene_inputs(scenario, tracks).each(torch.from_numpy)
    with torch.no_grad():
        memory = encode_frozen(diffusion.predictor, batch)
        positions = sample_futures(
            diffusion.network,
            diffusion.basis,
            memory,
            diffusion.schedule,
            diffusion.generator,
        )
        centres, shares = modes_from_samples(positions)
        modes = pruning.submitted_modes(centres, log_shares(shares))
    return positions.numpy(), modes


def scene_arms(
    scenario, tracks: ndarray, regression_predict, diffusion: DiffusionModel
) -> tuple[Kept, ndarray, Kept]:
    """Both arms of one scene, the regression modes and the diffusion samples
    and modes all moved into the scene frame.
    """
    regression = submit.predict_scene(regression_predict, scenario, tracks)
    samples, modes = diffusion_arm(scenario, tracks, diffusion)
    target_frames = [
        frames.agent_frame(scenario.track_rows[track]) for track in tracks
    ]
    regression_scene = to_scene_frame(
        regression.trajectories.numpy(), target_frames
    )
    modes_scene = to_scene_frame(modes.trajectories.numpy(), target_frames)
    return (
        regression._replace(trajectories=torch.from_numpy(regression_scene)),
        to_scene_frame(samples, target_frames),
        modes._replace(trajectories=torch.from_numpy(modes_scene)),
    )


def print_errors(scenario, tracks, regression: Kept, modes: Kept) -> None:
    """Each target's minFDE 8 s for both arms from this draw, in the scene
    frame, so that the sign can be compared with wd_pick's gap.
    """
    truth = scenario.track_rows[
        tracks, wd_pick.ENDPOINT_STEP, layout.AGENT_POSITION
    ]
    regression_fde = wd_pick.min_endpoint_error(
        regression.trajectories.numpy(), truth
    )
    diffusion_fde = wd_pick.min_endpoint_error(
        modes.trajectories.numpy(), truth
    )
    valid = scenario.track_valid[tracks, wd_pick.ENDPOINT_STEP]
    rows = zip(tracks, valid, regression_fde, diffusion_fde, strict=True)
    for track, truth_valid, regression_m, diffusion_m in rows:
        prefix = f"{scenario.scenario_id} track {track}:"
        if not truth_valid:
            print(f"{prefix} no logged position 8 s ahead")
            continue
        print(
            f"{prefix} minFDE 8 s regression {regression_m:.3f} m,"
            f" diffusion {diffusion_m:.3f} m"
        )


def write_scene(recording, output_path: Path) -> None:
    """Writes the recording's messages to one MCAP file."""
    context = foxglove.Context()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = foxglove.open_mcap(
        output_path, context=context, allow_overwrite=True
    )
    channels = {
        topic: SceneUpdateChannel(topic, context=context) for topic in TOPICS
    }
    for topic, log_time, layer in recording:
        channels[topic].log(layer.message, log_time=log_time)
    writer.close()


def main() -> None:
    """Writes OUT_DIR/<scene>.mcap for each scene id and prints each
    designated target's endpoint errors.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--regression", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--sampling-steps", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("scene_ids", nargs="+")
    arguments = parser.parse_args()
    regression_predict = functools.partial(
        submit.model_modes, load_predictor(arguments.regression)
    )
    diffusion = load_diffusion(
        arguments.diffusion,
        arguments.predictor,
        arguments.basis,
        arguments.sampling_steps,
        arguments.seed,
    )
    for scene_id in arguments.scene_ids:
        scenario = StagedFile.load(arguments.staged / f"{scene_id}.npz")
        tracks = views.designated_tracks(scenario)
        seeded = diffusion._replace(
            generator=torch.Generator().manual_seed(arguments.seed)
        )
        regression, samples, modes = scene_arms(
            scenario, tracks, regression_predict, seeded
        )
        output_path = arguments.output_directory / f"{scene_id}.mcap"
        write_scene(
            view_recording(scenario, regression, samples, modes), output_path
        )
        print_errors(scenario, tracks, regression, modes)
        print(f"{scene_id}: {output_path}")


if __name__ == "__main__":
    main()
