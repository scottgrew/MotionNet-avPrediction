"""Tests for package_submission.py."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

import package_submission
from womd import formats
from womd_protos import motion_submission_pb2

SYNTHETIC_METADATA = {
    "account_name": "example@example.com",
    "submission_type": "MOTION_PREDICTION",
    "authors": ["Example Author"],
    "affiliation": "Example",
    "description": "Synthetic submission for unit tests.",
    "method_link": "https://example.com/method",
    "uses_lidar_data": False,
    "uses_camera_data": False,
    "uses_public_model_pretraining": False,
    "num_model_parameters": "1M",
}


def write_metadata(path: Path, extra: dict | None = None) -> None:
    payload = dict(SYNTHETIC_METADATA)
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload))


def synthetic_submission(tmp: Path, scenarios: list[str], tracks: list[int]):
    target_count = len(tracks)
    trajectories = np.zeros((target_count, 6, 16, 2), dtype=np.float64)
    confidences = np.zeros((target_count, 6), dtype=np.float64)
    for row_index in range(target_count):
        for mode_index in range(6):
            trajectories[row_index, mode_index, :, 0] = (
                100.0 * row_index + mode_index + np.arange(16) * 0.01
            )
            trajectories[row_index, mode_index, :, 1] = (
                -50.0 * row_index - mode_index - np.arange(16) * 0.02
            )
            confidences[row_index, mode_index] = 1.0 / 6.0
    submission = formats.Submission(
        scenario_id=np.array(scenarios),
        track_id=np.array(tracks, dtype=np.int64),
        world_trajectories=trajectories,
        confidences=confidences,
        provenance=formats.artifact_provenance("tests/test_submission.py", tmp),
    )
    path = tmp / "predictions.npz"
    submission.save(path)
    return path, submission


def test_round_trip_orders_scenarios_and_values(tmp_path: Path) -> None:
    predictions_path, source = synthetic_submission(
        tmp_path, ["scenario_b", "scenario_a", "scenario_b"], [101, 202, 303]
    )
    metadata_path = tmp_path / "metadata.json"
    write_metadata(metadata_path)
    package_submission.package(
        predictions_path,
        metadata_path,
        tmp_path / "out",
        "ExampleMethod",
        "test",
    )
    parsed = motion_submission_pb2.MotionChallengeSubmission.FromString(
        (tmp_path / "out" / "submission.binproto").read_bytes()
    )
    assert parsed.unique_method_name == "ExampleMethod"
    assert [s.scenario_id for s in parsed.scenario_predictions] == [
        "scenario_b",
        "scenario_a",
    ]
    object_ids = [
        p.object_id
        for s in parsed.scenario_predictions
        for p in s.single_predictions.predictions
    ]
    assert object_ids == [101, 303, 202]
    row_by_object = {101: 0, 202: 1, 303: 2}
    for scenario in parsed.scenario_predictions:
        for prediction in scenario.single_predictions.predictions:
            row = row_by_object[prediction.object_id]
            for mode_index, scored in enumerate(prediction.trajectories):
                assert scored.confidence == float(
                    np.float32(source.confidences[row, mode_index])
                )
                points = source.world_trajectories[row, mode_index]
                assert (
                    list(scored.trajectory.center_x)
                    == np.float32(points[:, 0]).tolist()
                )
                assert (
                    list(scored.trajectory.center_y)
                    == np.float32(points[:, 1]).tolist()
                )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unique_method_name": "taken"}, "unique_method_name"),
        ({"scenario_predictions": []}, "scenario_predictions"),
        ({}, "account_name"),
    ],
)
def test_metadata_refusals(tmp_path: Path, extra: dict, message: str) -> None:
    predictions_path, _ = synthetic_submission(tmp_path, ["s1"], [1])
    payload = dict(SYNTHETIC_METADATA)
    payload.update(extra)
    if message == "account_name":
        del payload["account_name"]
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=message):
        package_submission.package(
            predictions_path,
            metadata_path,
            tmp_path / "out",
            "ExampleMethod",
            "validation",
        )


def test_blank_method_name_is_refused(tmp_path: Path) -> None:
    predictions_path, _ = synthetic_submission(tmp_path, ["s1"], [1])
    metadata_path = tmp_path / "metadata.json"
    write_metadata(metadata_path)
    with pytest.raises(ValueError, match="method name must not be blank"):
        package_submission.package(
            predictions_path, metadata_path, tmp_path / "out", "   ", "test"
        )


def test_archive_is_deterministic_gnu_root_owned(tmp_path: Path) -> None:
    predictions_path, _ = synthetic_submission(tmp_path, ["s1", "s2"], [1, 2])
    metadata_path = tmp_path / "metadata.json"
    write_metadata(metadata_path)
    first = tmp_path / "first"
    second = tmp_path / "second"
    package_submission.package(
        predictions_path, metadata_path, first, "ExampleMethod", "validation"
    )
    package_submission.package(
        predictions_path, metadata_path, second, "ExampleMethod", "validation"
    )
    binproto_bytes = (first / "submission.binproto").read_bytes()
    first_archive = first / "validation_submission.tar.gz"
    second_archive = second / "validation_submission.tar.gz"
    assert first_archive.read_bytes() == second_archive.read_bytes()
    with tarfile.open(first_archive, mode="r:gz") as archive:
        assert not archive.pax_headers
        members = archive.getmembers()
        assert [member.name for member in members] == ["submission.binproto"]
        member = members[0]
        assert member.uid == member.gid == 0
        assert member.uname == member.gname == "root"
        assert member.mode == 0o644
        assert member.mtime == 0
        assert archive.extractfile(member).read() == binproto_bytes
