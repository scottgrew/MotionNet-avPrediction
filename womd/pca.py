"""Principal-component basis for 8 s futures in the agent frame.

A path is a whitened vector of coefficients on directions fitted from fully
observed training futures. Whitening divides each projection by the
component's standard deviation, so every coefficient has unit variance on
the fitting data and sigma_data stays 1 for EDM, the same as the toy stage.
Without whitening, one noise level would swamp the small-variance directions
before the large ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy import ndarray

from womd import formats, frames, layout

POSITIONS_PER_FUTURE = layout.FUTURE_STEPS * 2


class FutureBasis(NamedTuple):
    """PCA of agent-frame futures flattened as alternating x and y per step."""

    mean: np.ndarray  # (160,)
    components: np.ndarray  # (160, 160) rows, descending variance
    variances: np.ndarray  # (160,)
    count: int


def agent_frame_futures(scenario, tracks) -> tuple[np.ndarray, np.ndarray]:
    """Each track's future positions in its own frame at the current step."""
    track_count = len(tracks)
    rows = scenario.track_rows[tracks]
    valid = scenario.track_valid[tracks, layout.FUTURE]
    futures = np.empty((track_count, layout.FUTURE_STEPS, 2), dtype=np.float64)
    for index in range(track_count):
        frame = frames.agent_frame(rows[index])
        scene = rows[index, layout.FUTURE, layout.AGENT_POSITION]
        futures[index] = frames.positions_to_frame(scene, frame)
    return futures, valid


def flatten_futures(futures: ndarray) -> np.ndarray:
    """(n, 80, 2) futures as (n, 160) with [x0, y0, x1, y1, ...]."""
    array = np.asarray(futures, dtype=np.float64)
    return array.reshape(-1, POSITIONS_PER_FUTURE)


def unflatten_futures(flat: ndarray) -> ndarray:
    """The inverse of flatten_futures."""
    return flat.reshape(-1, layout.FUTURE_STEPS, 2)


def fit_basis(futures: np.ndarray) -> FutureBasis:
    """Fits PCA on (n, 80, 2) futures with every step valid."""
    matrix = flatten_futures(futures)
    count = len(matrix)
    if count < 2:
        raise ValueError(f"need at least two futures to fit, got {count}")
    mean = matrix.mean(axis=0)
    centred = matrix - mean
    _, singular, directions = np.linalg.svd(centred, full_matrices=False)
    components = np.array(directions, dtype=np.float64)
    # Population variance (/ n): whitened fitting data then has np.var = 1.
    variances = (singular.astype(np.float64) ** 2) / count
    # Largest-|entry| sign per row so the basis is deterministic across fits.
    peak = np.argmax(np.abs(components), axis=1)
    flip = components[np.arange(len(components)), peak] < 0.0
    components[flip] *= -1.0
    return FutureBasis(mean, components, variances, count)


def encode(basis: FutureBasis, futures: ndarray, k: int) -> ndarray:
    """Whitened coefficients (n, k) from futures (n, 80, 2)."""
    matrix = flatten_futures(futures)
    centred = matrix - basis.mean
    projected = centred @ basis.components[:k].T
    scales = np.sqrt(basis.variances[:k])
    return projected / scales


def decode(basis: FutureBasis, coefficients: ndarray) -> ndarray:
    """Futures (n, 80, 2) from whitened coefficients (n, k)."""
    coeffs = np.asarray(coefficients, dtype=np.float64)
    k = coeffs.shape[-1]
    scales = np.sqrt(basis.variances[:k])
    centred = coeffs * scales @ basis.components[:k]
    return unflatten_futures(centred + basis.mean)


def reconstruction_errors(basis, futures, k) -> tuple[ndarray, ndarray]:
    """Per-future ADE over 80 steps and FDE at step 80, in metres."""
    original = np.asarray(futures, dtype=np.float64)
    restored = decode(basis, encode(basis, futures, k))
    step_distances = np.linalg.norm(original - restored, axis=-1)
    return step_distances.mean(axis=1), step_distances[:, -1]


def save_basis(path: Path | str, basis: FutureBasis, source: Path | str):
    """Writes mean, components, variances, count and a provenance stamp."""
    provenance = formats.artifact_provenance("fit_pca.py", source)
    np.savez_compressed(
        path,
        mean=basis.mean,
        components=basis.components,
        variances=basis.variances,
        count=np.asarray(basis.count),
        provenance=provenance,
    )


def load_basis(path: Path | str) -> FutureBasis:
    """Loads a basis written by save_basis or fit_pca.py."""
    with np.load(path) as stored:
        hint = "Refit the basis with fit_pca.py."
        formats.check_provenance(stored.get("provenance"), path, hint)
        mean = np.asarray(stored["mean"], dtype=np.float64)
        components = np.asarray(stored["components"], dtype=np.float64)
        variances = np.asarray(stored["variances"], dtype=np.float64)
        count = int(stored["count"])
    return FutureBasis(mean, components, variances, count)
