"""Finds the scenes where two submissions differ most in their 8 s endpoint
error. Per scene, each submission's error is the mean over the scene's paired
targets of the smallest of its 6 modes' distances from the logged position 8 s
after the current step; the gap is the second minus the first.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy import ndarray

from womd import frames, layout
from womd.formats import StagedFile

# The last of the 16 submitted points is the 8 s endpoint.
ENDPOINT_INDEX = layout.SUBMISSION_STEPS - 1
# The step 8 s after the current step.
ENDPOINT_STEP = layout.TOTAL_STEPS - 1


class SceneGap(NamedTuple):
    scenario_id: str
    targets: int
    first_fde_m: float
    second_fde_m: float

    @property
    def gap(self) -> float:
        return self.second_fde_m - self.first_fde_m


def min_endpoint_error(trajectories: ndarray, truth: ndarray) -> ndarray:
    """Each target's smallest distance from the truth over its modes: the
    modes (targets, modes, steps, 2) and the truth (targets, 2), in one frame.
    """
    endpoints = trajectories[:, :, ENDPOINT_INDEX]
    distances = np.linalg.norm(endpoints - truth[:, None], axis=-1)
    return distances.min(axis=1)


def load_submission(path: Path) -> dict[str, ndarray]:
    with np.load(path) as stored:
        return {
            name: stored[name]
            for name in ("scenario_id", "track_id", "world_trajectories")
        }


def paired_targets(
    first: dict[str, ndarray], second: dict[str, ndarray]
) -> dict[str, list[tuple[int, int, int]]]:
    """Each scene's targets as (track_id, first row, second row), in the
    first submission's order. A target missing from either file is refused.
    """
    first_rows = _rows_by_target(first)
    second_rows = _rows_by_target(second)
    unpaired = sorted(first_rows.keys() ^ second_rows.keys())
    if unpaired:
        scenario_id, track_id = unpaired[0]
        side = "first" if (scenario_id, track_id) in first_rows else "second"
        raise ValueError(
            f"target {track_id} of {scenario_id} is only in the {side}"
            " submission"
        )
    scenes: dict[str, list[tuple[int, int, int]]] = {}
    for (scenario_id, track_id), first_row in first_rows.items():
        second_row = second_rows[(scenario_id, track_id)]
        scenes.setdefault(scenario_id, []).append(
            (track_id, first_row, second_row)
        )
    return scenes


def _rows_by_target(arrays: dict[str, ndarray]) -> dict[tuple[str, int], int]:
    keys = zip(
        arrays["scenario_id"].tolist(), arrays["track_id"].tolist(), strict=True
    )
    return {key: row for row, key in enumerate(keys)}


def gaps_and_skipped(
    first: Path, second: Path, staged: Path
) -> tuple[list[SceneGap], int]:
    """Every scene with a valid target, and how many targets were skipped for
    an invalid truth 8 s after the current step.
    """
    first_arrays = load_submission(first)
    second_arrays = load_submission(second)
    scenes = paired_targets(first_arrays, second_arrays)
    gaps = []
    skipped = 0
    for scenario_id, targets in scenes.items():
        scene = StagedFile.load(staged / f"{scenario_id}.npz")
        track_index = {
            int(track): row for row, track in enumerate(scene.track_ids)
        }
        try:
            rows = np.array([track_index[track] for track, _, _ in targets])
        except KeyError as error:
            raise ValueError(
                f"{scenario_id}: track {error.args[0]} is not in the staged"
                " file"
            ) from error
        first_rows = np.array([row for _, row, _ in targets])
        second_rows = np.array([row for _, _, row in targets])
        valid = scene.track_valid[rows, ENDPOINT_STEP]
        skipped += int((~valid).sum())
        if not valid.any():
            continue
        truth = frames.positions_from_frame(
            scene.track_rows[rows, ENDPOINT_STEP, layout.AGENT_POSITION],
            scene.scene_frame,
        )
        first_fde = min_endpoint_error(
            first_arrays["world_trajectories"][first_rows[valid]], truth[valid]
        )
        second_fde = min_endpoint_error(
            second_arrays["world_trajectories"][second_rows[valid]],
            truth[valid],
        )
        gaps.append(
            SceneGap(
                scenario_id,
                int(valid.sum()),
                float(first_fde.mean()),
                float(second_fde.mean()),
            )
        )
    return gaps, skipped


def scene_gaps(first: Path, second: Path, staged: Path) -> list[SceneGap]:
    gaps, _ = gaps_and_skipped(first, second, staged)
    return gaps


def write_csv(path: Path, gaps: list[SceneGap]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["scenario_id", "targets", "first_fde_m", "second_fde_m", "gap_m"]
        )
        for gap in gaps:
            writer.writerow(
                [
                    gap.scenario_id,
                    gap.targets,
                    gap.first_fde_m,
                    gap.second_fde_m,
                    gap.gap,
                ]
            )


def print_gap(label: str, gap: SceneGap) -> None:
    print(f"{label} {gap.scenario_id} {gap.gap:+.3f} m")


def main() -> None:
    """Writes every scene's gap to a CSV and prints the scenes at each end."""
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("staged", type=Path)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    gaps, skipped = gaps_and_skipped(
        arguments.first, arguments.second, arguments.staged
    )
    gaps.sort(key=lambda gap: gap.gap)
    write_csv(arguments.out, gaps)
    print(f"{len(gaps)} scenes, {skipped} targets skipped")
    for gap in gaps[: arguments.count]:
        print_gap("second better", gap)
    for gap in gaps[::-1][: arguments.count]:
        print_gap("first better", gap)


if __name__ == "__main__":
    main()
