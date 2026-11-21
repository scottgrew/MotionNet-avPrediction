"""Known-answer tests for the trajectory denoiser and position-space loss."""

import womd.runtime_env  # noqa: F401

import numpy as np
import pytest
import torch
from reference_implementations import unit_anchor_offsets_per_type
from torch import nn

from womd import diffusion_loss, edm, layout, pca
from womd.denoiser import TrajectoryDenoiser, denoise, encode_frozen
from womd.model import HIDDEN_DIM, Memory, MotionPredictor
from womd.views import TargetInputs


def _hand_memory(targets: int) -> Memory:
    """Distinct tokens and masks per target for isolation checks."""
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(targets, 304, HIDDEN_DIM, generator=generator)
    present = torch.ones(targets, 304, dtype=torch.bool)
    present[:, 200:] = False
    return Memory(tokens, present)


def test_zero_head_denoise_equals_c_skip_times_x():
    """At init, denoise(x; sigma) is c_skip * x exactly."""
    coefficient_count = 6
    denoiser = TrajectoryDenoiser(coefficient_count)
    memory = _hand_memory(2)
    x = torch.randn(2, 3, coefficient_count)
    sigma = torch.full((2, 3), 0.4)
    output = denoise(denoiser, x, sigma, memory)
    expected = edm.coefficients(sigma, 1.0).c_skip.unsqueeze(-1) * x
    assert torch.equal(output, expected)


def test_forward_shapes_and_memory_isolation():
    """B=3, S=5, K=12; encode once; targets and samples stay independent."""
    targets, samples, coefficient_count = 3, 5, 12
    torch.manual_seed(4)
    denoiser = TrajectoryDenoiser(coefficient_count, layers=2)
    nn.init.normal_(denoiser.head.weight, std=0.02)
    memory = _hand_memory(targets)
    scaled = torch.randn(targets, samples, coefficient_count)
    noise_level = torch.randn(targets, samples)
    baseline = denoiser(scaled, noise_level, memory)
    assert baseline.shape == (targets, samples, coefficient_count)
    perturb_generator = torch.Generator().manual_seed(1)
    altered = memory.tokens.clone()
    altered[1] = altered[1] + torch.randn(
        304, HIDDEN_DIM, generator=perturb_generator
    )
    perturbed = denoiser(scaled, noise_level, Memory(altered, memory.present))
    assert torch.equal(baseline[0], perturbed[0])
    assert torch.equal(baseline[2], perturbed[2])
    assert not torch.equal(baseline[1], perturbed[1])
    scaled_perturbed = scaled.clone()
    scaled_perturbed[1, 0, :] = 1.0e6
    sample_split = denoiser(scaled_perturbed, noise_level, memory)
    assert torch.equal(baseline[1, 1:], sample_split[1, 1:])


def test_masked_memory_tokens_are_ignored():
    """Masked tokens set to 1e6 leave the output unchanged."""
    coefficient_count = 8
    denoiser = TrajectoryDenoiser(coefficient_count, layers=2)
    nn.init.normal_(denoiser.head.weight, std=0.02)
    memory = _hand_memory(1)
    scaled = torch.randn(1, 2, coefficient_count)
    noise_level = torch.tensor([[0.1, 0.2]])
    before = denoiser(scaled, noise_level, memory)
    tokens = memory.tokens.clone()
    tokens[~memory.present] = 1.0e6
    after = denoiser(scaled, noise_level, Memory(tokens, memory.present))
    assert torch.equal(before, after)


def _tiny_basis(count: int) -> diffusion_loss.TrajectoryBasis:
    """A k-dimensional subspace basis for hand loss cases."""
    rng = np.random.default_rng(5)
    mean = rng.standard_normal(pca.POSITIONS_PER_FUTURE)
    matrix = rng.standard_normal((pca.POSITIONS_PER_FUTURE, count))
    orthonormal, _ = np.linalg.qr(matrix)
    variances = np.linspace(3.0, 1.0, count)
    future = pca.FutureBasis(mean, orthonormal.T, variances, count)
    basis = diffusion_loss.trajectory_basis(future, count)
    return diffusion_loss.TrajectoryBasis(
        basis.mean.to(torch.float64),
        basis.components.to(torch.float64),
        basis.variances.to(torch.float64),
    )


def test_trajectory_loss_zero_on_perfect_coefficients():
    """Loss is zero when denoised equals truth in the basis span."""
    count = 4
    basis = _tiny_basis(count)
    torch.manual_seed(6)
    coefficients = torch.randn(1, 1, count, dtype=torch.float64)
    truth = diffusion_loss.decode_positions(basis, coefficients)
    valid = torch.ones(1, layout.FUTURE_STEPS, dtype=torch.bool)
    sigma = torch.full((1, 1), 0.3, dtype=torch.float64)
    loss = diffusion_loss.trajectory_loss(
        coefficients, truth, valid, basis, sigma
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-12)


def test_decode_positions_matches_pca_decode():
    """decode_positions agrees with pca.decode for k = 6."""
    count = 6
    basis = _tiny_basis(count)
    future = pca.FutureBasis(
        basis.mean.numpy(),
        basis.components.numpy(),
        basis.variances.numpy(),
        count,
    )
    rng = np.random.default_rng(8)
    coefficients = rng.standard_normal((2, count))
    expected = pca.decode(future, coefficients)
    actual = diffusion_loss.decode_positions(
        basis, torch.tensor(coefficients, dtype=torch.float64)
    )
    assert torch.allclose(
        actual, torch.tensor(expected, dtype=torch.float64), atol=1e-12, rtol=0
    )


def test_trajectory_loss_masks_invalid_steps():
    """Truth error on an invalid step does not change the loss."""
    basis = _tiny_basis(3)
    futures = np.zeros((1, layout.FUTURE_STEPS, 2), dtype=np.float64)
    futures[0, 9, 0] = 2.0
    basis_struct = pca.FutureBasis(
        basis.mean.numpy(), basis.components.numpy(), basis.variances.numpy(), 3
    )
    coefficients = pca.encode(basis_struct, futures, 3)
    denoised = torch.tensor(coefficients, dtype=torch.float64).view(1, 1, 3)
    truth = torch.tensor(futures, dtype=torch.float64)
    valid = torch.zeros(1, layout.FUTURE_STEPS, dtype=torch.bool)
    valid[0, 9] = True
    valid[0, 10] = False
    sigma = torch.full((1, 1), 0.5)
    baseline = diffusion_loss.trajectory_loss(
        denoised, truth, valid, basis, sigma
    )
    truth_altered = truth.clone()
    truth_altered[0, 10, :] = 1.0e3
    masked = diffusion_loss.trajectory_loss(
        denoised, truth_altered, valid, basis, sigma
    )
    assert torch.equal(baseline, masked)


def test_trajectory_loss_weight_matches_edm():
    """The position loss scales with edm.loss_weight(sigma)."""
    basis = _tiny_basis(2)
    denoised = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64)
    truth = torch.zeros(1, layout.FUTURE_STEPS, 2, dtype=torch.float64)
    valid = torch.zeros(1, layout.FUTURE_STEPS, dtype=torch.bool)
    valid[0, 0] = True
    sigma_low = torch.full((1, 1), 0.1, dtype=torch.float64)
    sigma_high = torch.full((1, 1), 2.0, dtype=torch.float64)
    low = diffusion_loss.trajectory_loss(
        denoised, truth, valid, basis, sigma_low
    )
    high = diffusion_loss.trajectory_loss(
        denoised, truth, valid, basis, sigma_high
    )
    ratio = low.item() / high.item()
    weight_ratio = (
        edm.loss_weight(sigma_low, 1.0) / edm.loss_weight(sigma_high, 1.0)
    ).item()
    assert ratio == pytest.approx(weight_ratio, abs=1e-12)


def _synthetic_inputs(batch: int) -> TargetInputs:
    history = layout.HISTORY_STEPS
    signals = layout.NUM_TRAFFIC_SIGNAL_STATES
    chunk_rows = torch.randn(batch, 2, 5, layout.MAP_FEATURE_DIM)
    codes = torch.randint(0, layout.NUM_BOUNDARY_CROSSING_CODES, (batch, 2, 5))
    chunk_rows[..., layout.MAP_LEFT_BOUNDARY_CROSSING] = codes.float()
    chunk_rows[..., layout.MAP_RIGHT_BOUNDARY_CROSSING] = codes.float()
    return TargetInputs(
        agent_history=torch.randn(batch, 3, history, layout.AGENT_FEATURE_DIM),
        agent_history_mask=torch.ones(batch, 3, history, dtype=torch.bool),
        chunk_rows=chunk_rows,
        chunk_dot_mask=torch.ones(batch, 2, 5, dtype=torch.bool),
        chunk_signal_history=torch.zeros(batch, 2, history, signals),
        future_positions=torch.randn(batch, layout.FUTURE_STEPS, 2),
        future_mask=torch.ones(batch, layout.FUTURE_STEPS, dtype=torch.bool),
    )


def test_encode_frozen_preserves_grad_flags_and_skips_grad():
    """encode_frozen does not flip requires_grad or attach a grad fn."""
    predictor = MotionPredictor(unit_anchor_offsets_per_type())
    for parameter in predictor.parameters():
        parameter.requires_grad_(True)
    flags_before = {
        name: parameter.requires_grad
        for name, parameter in predictor.named_parameters()
    }
    inputs = _synthetic_inputs(2)
    memory = encode_frozen(predictor, inputs)
    flags_after = {
        name: parameter.requires_grad
        for name, parameter in predictor.named_parameters()
    }
    assert flags_before == flags_after
    assert memory.tokens.grad is None
    assert not memory.tokens.requires_grad


def test_encode_frozen_restores_training_after_encode_error():
    """Training mode is restored if encode raises."""
    predictor = MotionPredictor(unit_anchor_offsets_per_type())
    predictor.train()
    inputs = _synthetic_inputs(1)
    original_encode = predictor.encode

    def failing_encode(_inputs):
        raise RuntimeError("forced failure")

    predictor.encode = failing_encode
    try:
        with pytest.raises(RuntimeError, match="forced failure"):
            encode_frozen(predictor, inputs)
    finally:
        predictor.encode = original_encode
    assert predictor.training
