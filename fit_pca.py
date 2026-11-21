"""Fits the agent-frame PCA basis on training futures and picks k from held-out
reconstruction error.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
from pathlib import Path

import numpy as np

from womd import formats, layout, pca, views

K_CANDIDATES = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32)
ADE_P99_TARGET_METRES = 0.05


def stack_fitting_futures(paths: list[Path]) -> tuple[np.ndarray, int]:
    """Every fully observed designated future (n, 80, 2), and how many
    designated futures were skipped for a partial future.
    """
    pieces: list[np.ndarray] = []
    skipped = 0
    for path in paths:
        scenario = formats.StagedFile.load(path)
        for track in views.designated_tracks(scenario):
            if not scenario.track_valid[track, layout.FUTURE].all():
                skipped += 1
                continue
            futures, _ = pca.agent_frame_futures(scenario, np.array([track]))
            pieces.append(futures[0])
    if not pieces:
        directory = paths[0].parent if paths else "(no staged files)"
        raise ValueError(f"no fully observed designated future in {directory}")
    return np.stack(pieces), skipped


def report_k(basis: pca.FutureBasis, futures: np.ndarray, k: int) -> dict:
    """Held-out ADE and FDE percentiles and pooled coef std for one k."""
    ade, fde = pca.reconstruction_errors(basis, futures, k)
    coefficients = pca.encode(basis, futures, k)
    return {
        "ade_p50": float(np.percentile(ade, 50)),
        "ade_p99": float(np.percentile(ade, 99)),
        "fde_p50": float(np.percentile(fde, 50)),
        "fde_p99": float(np.percentile(fde, 99)),
        "coef_std": float(coefficients.std()),
    }


def choose_k(reports: dict[int, dict]) -> int:
    """Smallest k whose held-out p99 ADE is at most ADE_P99_TARGET_METRES."""
    for k in K_CANDIDATES:
        if reports[k]["ade_p99"] <= ADE_P99_TARGET_METRES:
            return k
    return K_CANDIDATES[-1]


def main() -> None:
    """Fit the agent-frame PCA basis on training; pick k on held-out."""
    parser = argparse.ArgumentParser()
    parser.add_argument("staged_directory", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument(
        "--held-out",
        type=Path,
        required=True,
        help="staged directory for reconstruction metrics",
    )
    arguments = parser.parse_args()

    train_paths = sorted(arguments.staged_directory.glob("*.npz"))
    futures, skipped = stack_fitting_futures(train_paths)
    print(
        f"fitting on {len(futures)} fully observed designated futures;"
        f" {skipped} designated futures with gaps skipped"
    )
    basis = pca.fit_basis(futures)

    held_paths = sorted(arguments.held_out.glob("*.npz"))
    evaluation, _ = stack_fitting_futures(held_paths)
    reports: dict[int, dict] = {}
    for k in K_CANDIDATES:
        numbers = report_k(basis, evaluation, k)
        reports[k] = numbers
        print(
            f"k={k:2d} | ADE p50 {numbers['ade_p50']:.4f} p99"
            f" {numbers['ade_p99']:.4f} | FDE p50"
            f" {numbers['fde_p50']:.4f} p99 {numbers['fde_p99']:.4f}"
            f" | coef std {numbers['coef_std']:.4f}"
        )

    chosen = choose_k(reports)
    # About 30x below run 41's 1.44 m vehicle minADE at 8 s; the basis costs
    # nothing measurable at this k.
    print(f"chosen k={chosen}")

    pca.save_basis(arguments.output_path, basis, arguments.staged_directory)
    print(f"wrote {arguments.output_path}")


if __name__ == "__main__":
    main()
