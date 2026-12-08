"""Tests for provenance stamps, staged files and submission files."""

import json
import re

import numpy as np
import pytest
from builders import STAGED_SCENES, needs_scenes

from womd import formats, layout


def test_artifact_provenance_round_trips():
    """A missing stamp, or one from another code version, is refused."""
    stamp = formats.artifact_provenance("test_formats.py", "unit-test-source")
    checked = formats.check_provenance(stamp, "in-memory", "Regenerate.")
    assert checked["code_version"] == layout.STAGING_CODE_VERSION
    assert checked["producer"] == "test_formats.py"

    other_version = {"code_version": "other", "producer": "x", "source": "y"}
    for refused in (None, json.dumps(other_version)):
        with pytest.raises(ValueError):
            formats.check_provenance(refused, "in-memory", "Regenerate.")


@needs_scenes
def test_unreadable_staged_file_names_itself(tmp_path):
    """One bad file among 122,352 must say which file it is."""
    file_bytes = STAGED_SCENES[0].read_bytes()
    truncated = tmp_path / "truncated.npz"
    truncated.write_bytes(file_bytes[: len(file_bytes) // 2])
    with np.load(STAGED_SCENES[0]) as staged:
        arrays = dict(staged)
    del arrays["map_rows"]
    missing = tmp_path / "missing.npz"
    np.savez_compressed(missing, **arrays)
    for path in (truncated, missing):
        with pytest.raises(ValueError, match=re.escape(str(path))):
            formats.StagedFile.load(path)
    with pytest.raises(ValueError, match=re.escape(str(truncated))):
        formats.TrackArrays.load(truncated)


def test_broken_submission_is_refused(tmp_path):
    """Negative confidences, confidences that do not sum to one, a repeated
    track and a non-finite point would all be misread by the scorer, so each
    must fail on save.
    """
    slots = layout.NUM_PREDICTED_MODES
    steps = len(layout.SUBMISSION_FUTURE_INDICES)
    confidences = np.zeros((2, slots))
    confidences[:, 0] = 1.0
    good = formats.Submission(
        scenario_id=np.array(["scene", "scene"]),
        track_id=np.array([1, 2], dtype=np.int64),
        world_trajectories=np.zeros((2, slots, steps, 2)),
        confidences=confidences,
        provenance=formats.artifact_provenance("test", tmp_path),
    )
    path = tmp_path / "submission.npz"
    good.save(path)
    assert len(formats.Submission.load(path).track_id) == 2

    negative = confidences.copy()
    negative[0, :2] = [1.5, -0.5]
    not_finite = good.world_trajectories.copy()
    not_finite[1, 0, 0, 0] = np.nan
    for broken in (
        good._replace(confidences=negative),
        good._replace(confidences=confidences * 0.5),
        good._replace(track_id=np.array([1, 1], dtype=np.int64)),
        good._replace(world_trajectories=not_finite),
    ):
        with pytest.raises(ValueError):
            broken.save(path)
