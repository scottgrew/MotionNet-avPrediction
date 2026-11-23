"""MAP trajectory coefficients under a whitened PCA basis."""

import torch

from womd import layout
from womd.diffusion_loss import (
    OBSERVATION_SIGMA,
    TrajectoryBasis,
    decode_positions,
    map_coefficients,
)

MODE_COUNT = 4


def _orthonormal_test_basis() -> TrajectoryBasis:
    """Hand-built orthonormal basis with K = 4 and unit variances."""
    flat_dimension = layout.FUTURE_STEPS * 2
    generator = torch.Generator().manual_seed(0)
    raw = torch.randn(flat_dimension, MODE_COUNT, generator=generator)
    orthonormal_columns, _ = torch.linalg.qr(raw)
    components = orthonormal_columns.transpose(0, 1)
    mean = torch.zeros(flat_dimension, dtype=torch.float32)
    variances = torch.ones(MODE_COUNT, dtype=torch.float32)
    return TrajectoryBasis(mean, components, variances)


def test_fully_observed_futures_recover_coefficients() -> None:
    """Fully observed decode-from-c trajectories give the exact MAP
    shrinkage of c: with orthonormal components, AᵀA = diag(variances), so
    the estimate is c · variance / (variance + OBSERVATION_SIGMA²)."""
    basis = _orthonormal_test_basis()
    generator = torch.Generator().manual_seed(1)
    coefficients = torch.randn(
        MODE_COUNT, generator=generator, dtype=torch.float32
    )
    positions = decode_positions(basis, coefficients)
    mask = torch.ones(layout.FUTURE_STEPS, dtype=torch.bool)
    recovered = map_coefficients(basis, positions, mask)
    shrink = basis.variances / (basis.variances + OBSERVATION_SIGMA**2)
    assert torch.allclose(
        recovered, coefficients * shrink, atol=1e-5, rtol=1e-5
    )


def test_unobserved_futures_yield_zero_coefficients() -> None:
    """With no observed steps MAP coefficients are exactly zero."""
    basis = _orthonormal_test_basis()
    positions = torch.randn(layout.FUTURE_STEPS, 2, dtype=torch.float32)
    mask = torch.zeros(layout.FUTURE_STEPS, dtype=torch.bool)
    recovered = map_coefficients(basis, positions, mask)
    assert torch.equal(recovered, torch.zeros(MODE_COUNT, dtype=torch.float32))


def test_partly_observed_futures_improve_on_prior() -> None:
    """The first 40 steps observed: fit beats zero and stays within full fit."""
    basis = _orthonormal_test_basis()
    generator = torch.Generator().manual_seed(2)
    coefficients = torch.randn(
        MODE_COUNT, generator=generator, dtype=torch.float32
    )
    positions = decode_positions(basis, coefficients)
    partial_mask = torch.zeros(layout.FUTURE_STEPS, dtype=torch.bool)
    partial_mask[:40] = True
    full_mask = torch.ones(layout.FUTURE_STEPS, dtype=torch.bool)
    partial = map_coefficients(basis, positions, partial_mask)
    full = map_coefficients(basis, positions, full_mask)
    zero = torch.zeros(MODE_COUNT, dtype=torch.float32)
    partial_positions = decode_positions(basis, partial)
    zero_positions = decode_positions(basis, zero)
    observed = partial_mask
    partial_error = (
        (partial_positions[observed] - positions[observed]).square().sum()
    )
    zero_error = (zero_positions[observed] - positions[observed]).square().sum()
    assert partial_error < zero_error
    assert partial.norm() <= full.norm()


def test_map_coefficients_matches_per_element_batched() -> None:
    """Batched (2, 3, 80, 2) equals independent per-element MAP fits."""
    basis = _orthonormal_test_basis()
    generator = torch.Generator().manual_seed(3)
    batch_shape = (2, 3)
    coefficients = torch.randn(
        *batch_shape, MODE_COUNT, generator=generator, dtype=torch.float32
    )
    positions = decode_positions(basis, coefficients)
    mask = torch.ones(layout.FUTURE_STEPS, dtype=torch.bool)
    batched_mask = mask.expand(*batch_shape, layout.FUTURE_STEPS)
    batched = map_coefficients(basis, positions, batched_mask)
    elements = torch.stack(
        [
            map_coefficients(basis, positions[first, second], mask)
            for first in range(batch_shape[0])
            for second in range(batch_shape[1])
        ]
    ).reshape(*batch_shape, MODE_COUNT)
    # Batched and single solves sum in different orders: float32 tolerance.
    assert torch.allclose(batched, elements, atol=1e-6, rtol=1e-6)
