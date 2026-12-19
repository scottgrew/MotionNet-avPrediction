"""Step 1 of 5.

Reads raw Waymo shards and writes one .npz per scenario, in the scene frame, for
the later steps to read.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
from pathlib import Path

import tensorflow

from womd import store
from womd_protos import scenario_pb2

# A scenario whose logged timestamps stray this far from 10 Hz is
# counted as irregular in the staging report.
IRREGULAR_SPACING_SECONDS = 0.005


def stage_shard(
    shard_path: Path, output_directory: Path, skip_existing: bool
) -> tuple[list[float], int]:
    """Stages each scenario in one shard to its own .npz file and returns each
    one's worst timestamp deviation, and how many were already staged. An id
    seen twice is refused, since its file then already exists.
    """
    spacing_deviations: list[float] = []
    skipped_count = 0
    dataset = tensorflow.data.TFRecordDataset(str(shard_path))
    for record_bytes in dataset.as_numpy_iterator():
        scenario = scenario_pb2.Scenario.FromString(record_bytes)
        output_path = output_directory / f"{scenario.scenario_id}.npz"
        if output_path.exists():
            if not skip_existing:
                raise FileExistsError(
                    f"output file already exists: {output_path}"
                )
            skipped_count += 1
            continue
        store.staged_file(scenario).save(output_path)
        spacing_deviations.append(store.worst_spacing_deviation(scenario))
    return spacing_deviations, skipped_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("shard_paths", type=Path, nargs="+")
    parser.add_argument("--skip-existing", action="store_true")
    arguments = parser.parse_args()

    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    deviations = []
    skipped = 0
    for shard_path in arguments.shard_paths:
        shard_deviations, shard_skipped = stage_shard(
            shard_path, arguments.output_directory, arguments.skip_existing
        )
        deviations += shard_deviations
        skipped += shard_skipped
    if arguments.skip_existing:
        print(f"{skipped} scenarios already staged, skipped")
    print(
        f"{len(deviations)} scenarios staged into {arguments.output_directory}"
    )
    irregular = sum(gap >= IRREGULAR_SPACING_SECONDS for gap in deviations)
    print(
        f"{irregular} with irregular timestep spacing"
        f" (worst deviation {max(deviations, default=0.0):.4f} s)"
    )


if __name__ == "__main__":
    main()
