"""Oracles for the agent-frame PCA basis: known subspaces, round-trips,
whitening, frames and fit exclusions.
"""

import womd.runtime_env  # noqa: F401

from pathlib import Path

import numpy as np

import fit_pca
from womd import formats, frames, layout, pca


def orthonormal_rows(rng: np.random.Generator, size: int) -> np.ndarray:
    """size rows in R^160, orthonormal, from a QR draw."""
    matrix = rng.standard_normal((pca.POSITIONS_PER_FUTURE, size))
    q, _ = np.linalg.qr(matrix)
    return q.T[:size]


def synthetic_subspace_futures(rng: np.random.Generator, count: int):
    """Futures from a fixed mean and three known directions and variances."""
    mean = rng.standard_normal(pca.POSITIONS_PER_FUTURE)
    directions = orthonormal_rows(rng, 3)
    scales = np.array([3.0, 2.0, 1.0])
    amplitudes = rng.standard_normal((count, 3)) * scales
    flat = mean + amplitudes @ directions
    futures = pca.unflatten_futures(flat)
    variances = scales**2
    return futures, mean, directions, variances


def test_fit_basis_recovers_known_subspace():
    """Fitted directions and variances match a 3-D Gaussian subspace."""
    rng = np.random.default_rng(19)
    futures, _, truth_dirs, truth_var = synthetic_subspace_futures(rng, 5000)
    basis = pca.fit_basis(futures)
    recovered = basis.variances[:3]
    assert np.allclose(recovered, truth_var, rtol=0.05)
    assert (basis.variances[3:] < 1e-20).all()
    dots = np.abs(basis.components[:3] @ truth_dirs.T)
    # Each recovered direction matches its own truth; off-diagonals are ~0.
    assert (np.diag(dots) > 0.999).all()


def test_encode_decode_round_trip_at_full_rank():
    """With k = 160, decode(encode(x)) matches x to numerical precision."""
    rng = np.random.default_rng(7)
    futures, _, _, _ = synthetic_subspace_futures(rng, 128)
    basis = pca.fit_basis(futures)
    restored = pca.decode(basis, pca.encode(basis, futures, 160))
    assert np.allclose(restored, futures, atol=1e-9)


def test_whitened_coefficients_have_unit_variance():
    """Each whitened component has variance 1 on the fitting futures."""
    rng = np.random.default_rng(11)
    futures, _, _, _ = synthetic_subspace_futures(rng, 2000)
    basis = pca.fit_basis(futures)
    # Only the 3 directions with variance can be whitened; the rest are null.
    coeffs = pca.encode(basis, futures, 3)
    assert np.allclose(coeffs.var(axis=0), 1.0, atol=1e-9)


def test_agent_frame_futures_heading_along_y():
    """A track at heading pi/2 moving +x in the scene lands on -y in frame."""
    track_shape = (1, layout.TOTAL_STEPS, layout.AGENT_FEATURE_DIM)
    track_rows = np.zeros(track_shape, dtype=np.float32)
    track_valid = np.ones((1, layout.TOTAL_STEPS), dtype=bool)
    origin_x = 5.0
    steps = np.arange(layout.FUTURE_STEPS, dtype=np.float64) + 1.0
    future_x = origin_x + steps
    track_rows[0, layout.CURRENT_STEP_INDEX, layout.AGENT_POSITION] = (
        origin_x,
        0.0,
    )
    track_rows[0, layout.CURRENT_STEP_INDEX, layout.AGENT_HEADING_COSINE] = 0.0
    track_rows[0, layout.CURRENT_STEP_INDEX, layout.AGENT_HEADING_SINE] = 1.0
    track_rows[0, layout.FUTURE, layout.AGENT_POSITION.start] = future_x
    track_rows[0, :, layout.AGENT_TYPE.start] = 1.0
    scenario = formats.StagedFile(
        track_rows=track_rows,
        track_valid=track_valid,
        track_ids=np.array([0], dtype=np.int64),
        is_designated_target=np.array([True]),
        is_object_of_interest=np.zeros(1, dtype=bool),
        map_rows=np.zeros((1, layout.MAP_FEATURE_DIM), dtype=np.float32),
        feature_lengths=np.array([1], dtype=np.int64),
        feature_ids=np.array([1], dtype=np.int64),
        feature_is_interpolating=np.zeros(1, dtype=bool),
        polyline_signal_histories=np.zeros(
            (1, layout.HISTORY_STEPS, layout.NUM_TRAFFIC_SIGNAL_STATES),
            dtype=np.float32,
        ),
        frame_origin=np.zeros(2, dtype=np.float32),
        frame_heading=np.float32(0.0),
        scenario_id=np.array("heading-y"),
    )
    futures, _ = pca.agent_frame_futures(scenario, np.array([0]))
    frame = frames.agent_frame(scenario.track_rows[0])
    oracle = frames.positions_to_frame(
        scenario.track_rows[0, layout.FUTURE, layout.AGENT_POSITION], frame
    )
    assert np.allclose(futures[0], oracle, atol=1e-9)
    expected_y = -steps
    assert np.allclose(futures[0, :, 0], 0.0, atol=1e-5)
    assert np.allclose(futures[0, :, 1], expected_y, atol=1e-9)


def _minimal_staged(*, track_valid, designated, scenario_id):
    track_count = len(designated)
    track_shape = (track_count, layout.TOTAL_STEPS, layout.AGENT_FEATURE_DIM)
    track_rows = np.zeros(track_shape, dtype=np.float32)
    vehicle = layout.AGENT_TYPE.start
    track_rows[:, :, vehicle] = 1.0
    track_rows[:, layout.CURRENT_STEP_INDEX, layout.AGENT_HEADING_COSINE] = 1.0
    track_rows[:, layout.FUTURE, layout.AGENT_POSITION.start] = 1.0
    return formats.StagedFile(
        track_rows=track_rows,
        track_valid=track_valid,
        track_ids=np.arange(track_count, dtype=np.int64),
        is_designated_target=designated,
        is_object_of_interest=np.zeros(track_count, dtype=bool),
        map_rows=np.zeros((1, layout.MAP_FEATURE_DIM), dtype=np.float32),
        feature_lengths=np.array([1], dtype=np.int64),
        feature_ids=np.array([1], dtype=np.int64),
        feature_is_interpolating=np.zeros(1, dtype=bool),
        polyline_signal_histories=np.zeros(
            (1, layout.HISTORY_STEPS, layout.NUM_TRAFFIC_SIGNAL_STATES),
            dtype=np.float32,
        ),
        frame_origin=np.zeros(2, dtype=np.float32),
        frame_heading=np.float32(0.0),
        scenario_id=np.array(scenario_id),
        # Staged files carry a stamp; None saves as an object array.
        provenance=np.array(
            formats.artifact_provenance("tests/test_pca.py", "fixture")
        ),
    )


def test_fit_pca_skips_gapped_futures(tmp_path: Path):
    """Designated futures with any invalid step stay out of the fit."""
    valid = np.ones((2, layout.TOTAL_STEPS), dtype=bool)
    valid[1, layout.FUTURE][-5:] = False
    complete = _minimal_staged(
        track_valid=valid, designated=np.ones(2, dtype=bool), scenario_id="a"
    )
    # Not designated: a gapped future must not change the skip count.
    partial_not_designated = _minimal_staged(
        track_valid=valid, designated=np.array([True, False]), scenario_id="b"
    )
    for scenario in (complete, partial_not_designated):
        path = tmp_path / f"{scenario.scenario_id}.npz"
        scenario.save(path)
    paths = sorted(tmp_path.glob("*.npz"))
    _, skipped = fit_pca.stack_fitting_futures(paths)
    assert skipped == 1


def test_basis_sign_is_deterministic_under_shuffle():
    """Two fits on the same futures in different orders give one basis."""
    rng = np.random.default_rng(23)
    futures, _, _, _ = synthetic_subspace_futures(rng, 300)
    first = pca.fit_basis(futures)
    second = pca.fit_basis(futures[rng.permutation(len(futures))])
    # Null directions (zero variance) are arbitrary; the 3 real ones are fixed.
    assert np.allclose(first.components[:3], second.components[:3], atol=1e-9)
    assert np.allclose(first.mean, second.mean, atol=1e-12)
    assert np.allclose(first.variances[:3], second.variances[:3], rtol=1e-9)
