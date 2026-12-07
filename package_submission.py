"""Step 5 of 5. Packages npz and JSON for Waymo's leaderboard upload.
The method name is a required flag so an upload never inherits an earlier name.
"""

import womd.runtime_env  # noqa: F401

import argparse
import io
import json
import tarfile
from gzip import GzipFile
from pathlib import Path

from google.protobuf import json_format

from womd import formats
from womd_protos import motion_submission_pb2

# The script fills these in itself.
FORBIDDEN = ("scenario_predictions", "unique_method_name")
REQUIRED = (
    "account_name",
    "num_model_parameters",
    "submission_type",
    "uses_camera_data",
    "uses_lidar_data",
    "uses_public_model_pretraining",
)
ARCHIVE_MEMBER = "submission.binproto"


def submission_message(
    submission: formats.Submission, metadata: dict, method_name: str
) -> motion_submission_pb2.MotionChallengeSubmission:
    """Waymo's upload message: the metadata, the method name and one entry per
    scenario holding its targets' scored futures.
    """
    stripped = method_name.strip()
    if not stripped:
        raise ValueError("method name must not be blank")
    for key in FORBIDDEN:
        if key in metadata:
            raise ValueError(f"metadata must not contain {key}")
    for key in REQUIRED:
        if key not in metadata:
            raise ValueError(f"metadata missing required key {key}")
    message = motion_submission_pb2.MotionChallengeSubmission()
    json_format.ParseDict(metadata, message)
    message.unique_method_name = stripped
    by_scenario = {}
    for row in range(len(submission.track_id)):
        scenario_id = str(submission.scenario_id[row])
        if scenario_id not in by_scenario:
            entry = message.scenario_predictions.add()
            entry.scenario_id = scenario_id
            by_scenario[scenario_id] = entry
        entry = by_scenario[scenario_id]
        prediction = entry.single_predictions.predictions.add()
        prediction.object_id = int(submission.track_id[row])
        for mode in range(submission.confidences.shape[1]):
            scored = prediction.trajectories.add()
            scored.confidence = float(submission.confidences[row, mode])
            points = submission.world_trajectories[row, mode]
            scored.trajectory.center_x.extend(points[:, 0].tolist())
            scored.trajectory.center_y.extend(points[:, 1].tolist())
    return message


def write_archive(path: Path, payload: bytes) -> None:
    """Writes the .tar.gz Waymo accepts and reads it back to check it."""
    # Python writes the archive, so macOS tar cannot add the hidden ._ member
    # that got run 41's first upload refused; mtime 0 makes it reproducible.
    with (
        path.open("wb") as out,
        GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        info = tarfile.TarInfo(name=ARCHIVE_MEMBER)
        info.size = len(payload)
        info.uid = info.gid = 0
        info.uname = info.gname = "root"
        info.mode = 0o644
        info.mtime = 0
        tar.addfile(info, io.BytesIO(payload))
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        if [member.name for member in members] != [
            ARCHIVE_MEMBER
        ] or tar.extractfile(members[0]).read() != payload:
            raise ValueError(f"{path}: archive does not round-trip binproto")


def package(
    npz: Path, meta: Path, out_dir: Path, method_name: str, split: str
) -> None:
    submission = formats.Submission.load(npz)
    metadata = json.loads(meta.read_text())
    message = submission_message(submission, metadata, method_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    binproto_path = out_dir / ARCHIVE_MEMBER
    payload = message.SerializeToString()
    binproto_path.write_bytes(payload)
    archive_path = out_dir / f"{split}_submission.tar.gz"
    write_archive(archive_path, payload)
    print(
        f"scenarios {len(message.scenario_predictions)} targets"
        f" {len(submission.track_id)} method {message.unique_method_name!r}"
        f" split {split} {binproto_path} {archive_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--method-name", required=True)
    parser.add_argument(
        "--split", required=True, choices=("validation", "test")
    )
    args = parser.parse_args()
    package(
        args.predictions,
        args.metadata,
        args.output_directory,
        args.method_name,
        args.split,
    )


if __name__ == "__main__":
    main()
