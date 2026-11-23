"""EDM preconditioning: identities, unit variance, round trip, and oracles."""

import math

import pytest
import torch
from edm_oracle import (
    THREE_BLOBS,
    GaussianMixture,
    add_noise,
    denoising_loss,
    ideal_denoiser,
    posterior_covariance,
    sigma_data_of,
)

from womd import edm


def _mixture_clean_second_moment(mixture: GaussianMixture) -> float:
    """Oracle: E|x0|^2 from weights, means, and traces, not sigma_data_of."""
    component_traces = mixture.covariances.diagonal(dim1=-2, dim2=-1).sum(
        dim=-1
    )
    mean_squared_norm = (mixture.means**2).sum(dim=-1)
    return (
        (mixture.weights * (component_traces + mean_squared_norm)).sum().item()
    )


def test_loss_weight_times_c_out_squared_is_one_on_log_grid() -> None:
    """Weight identity: loss_weight * c_out^2 == 1 on a log grid 0.002..80."""
    sigma = torch.logspace(
        math.log10(0.002), math.log10(80.0), steps=200, dtype=torch.float64
    )
    sigma_data = sigma_data_of(THREE_BLOBS)
    coef = edm.coefficients(sigma, sigma_data)
    weight = edm.loss_weight(sigma, sigma_data)
    product = weight * coef.c_out.square()
    max_deviation = (product - 1.0).abs().max().item()
    assert max_deviation <= 1e-15


@pytest.mark.parametrize("noise_level", (0.002, 0.5, 80.0))
def test_network_target_unit_variance(noise_level: float):
    """Unit-variance target: mean |network_target|^2 is 2 within 5 SE."""
    generator = torch.Generator().manual_seed(0)
    sample_count = 400_000
    clean = THREE_BLOBS.sample(sample_count, generator)
    sigma_tensor = torch.full((sample_count,), noise_level, dtype=torch.float64)
    noisy = add_noise(clean, sigma_tensor, generator)
    sigma_data = sigma_data_of(THREE_BLOBS)
    target = edm.network_target(clean, noisy, sigma_tensor, sigma_data)
    mean_squared_norm = target.square().sum(dim=-1).mean().item()
    pointwise_sq = target.square().sum(dim=-1)
    sample_std = pointwise_sq.std(unbiased=True).item()
    standard_error = sample_std / math.sqrt(sample_count)
    assert abs(mean_squared_norm - 2.0) <= 5.0 * standard_error
    second_moment = _mixture_clean_second_moment(THREE_BLOBS)
    assert abs(second_moment - 2.0 * sigma_data * sigma_data) <= 1e-12


@pytest.mark.parametrize("noise_level", (0.002, 0.5, 80.0))
def test_scaled_input_unit_variance(noise_level: float):
    """Unit-variance input: mean |c_in x|^2 is 2 within 5 SE at each sigma."""
    generator = torch.Generator().manual_seed(0)
    sample_count = 400_000
    clean = THREE_BLOBS.sample(sample_count, generator)
    sigma_tensor = torch.full((sample_count,), noise_level, dtype=torch.float64)
    noisy = add_noise(clean, sigma_tensor, generator)
    sigma_data = sigma_data_of(THREE_BLOBS)
    coef = edm.coefficients(sigma_tensor, sigma_data)
    scaled = coef.c_in.unsqueeze(-1) * noisy
    pointwise_sq = scaled.square().sum(dim=-1)
    mean_squared_norm = pointwise_sq.mean().item()
    sample_std = pointwise_sq.std(unbiased=True).item()
    standard_error = sample_std / math.sqrt(sample_count)
    assert abs(mean_squared_norm - 2.0) <= 5.0 * standard_error
    expected_noisy_second_moment = 2.0 * (
        sigma_data * sigma_data + noise_level * noise_level
    )
    empirical = noisy.square().sum(dim=-1).mean().item()
    empirical_std = noisy.square().sum(dim=-1).std(unbiased=True).item()
    empirical_se = empirical_std / math.sqrt(sample_count)
    assert abs(empirical - expected_noisy_second_moment) <= 5.0 * empirical_se


@pytest.mark.parametrize("noise_level", (0.002, 0.5, 80.0))
def test_denoiser_round_trip_recovers_clean(noise_level: float):
    """Round trip: denoiser_from_network(network_target(...)) returns x0."""
    generator = torch.Generator().manual_seed(0)
    sample_count = 400
    clean = THREE_BLOBS.sample(sample_count, generator)
    sigma_tensor = torch.full((sample_count,), noise_level, dtype=torch.float64)
    noisy = add_noise(clean, sigma_tensor, generator)
    sigma_data = sigma_data_of(THREE_BLOBS)
    network_out = edm.network_target(clean, noisy, sigma_tensor, sigma_data)
    reconstructed = edm.denoiser_from_network(
        network_out, noisy, sigma_tensor, sigma_data
    )
    relative_error = (
        (
            (reconstructed - clean).norm(dim=-1)
            / clean.norm(dim=-1).clamp(min=1e-12)
        )
        .max()
        .item()
    )
    assert relative_error <= 1e-12


@pytest.mark.parametrize("noise_level", (0.002, 0.5, 80.0))
def test_ideal_loss_minus_trace_averages_zero(noise_level: float):
    """Ideal network: weighted loss minus weighted trace posterior mean is 0."""
    generator = torch.Generator().manual_seed(0)
    sample_count = 400_000
    clean = THREE_BLOBS.sample(sample_count, generator)
    sigma_tensor = torch.full((sample_count,), noise_level, dtype=torch.float64)
    noisy = add_noise(clean, sigma_tensor, generator)
    sigma_data = sigma_data_of(THREE_BLOBS)
    weight = edm.loss_weight(sigma_tensor, sigma_data)
    denoised = ideal_denoiser(THREE_BLOBS, noisy, sigma_tensor)
    per_point_loss = denoising_loss(denoised, clean)
    post_cov = posterior_covariance(THREE_BLOBS, noisy, sigma_tensor)
    trace_post = post_cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    residual = weight * per_point_loss - weight * trace_post
    sample_mean = residual.mean().item()
    sample_std = residual.std(unbiased=True).item()
    standard_error = sample_std / math.sqrt(sample_count)
    assert abs(sample_mean) <= 5.0 * standard_error


def test_sample_sigma_log_moments_match_edm_priors() -> None:
    """sample_sigma: log-mean -1.2 and log-sd 1.2 within 5 SE, all positive."""
    generator = torch.Generator().manual_seed(3)
    sample_count = 400_000
    sigmas = edm.sample_sigma(sample_count, generator)
    log_sigma = sigmas.log()
    log_mean = log_sigma.mean().item()
    log_std = log_sigma.std(unbiased=True).item()
    mean_se = 1.2 / math.sqrt(sample_count)
    std_se = 1.2 / math.sqrt(2.0 * sample_count)
    assert abs(log_mean - (-1.2)) <= 5.0 * mean_se
    assert abs(log_std - 1.2) <= 5.0 * std_se
    assert (sigmas > 0).all()


def test_sigma_data_of_matches_samples_and_closed_form() -> None:
    """sigma_data_of equals sampling oracle and 1.6224980739587953."""
    closed = sigma_data_of(THREE_BLOBS)
    reference = 1.6224980739587953
    assert abs(closed - reference) <= 1e-12
    generator = torch.Generator().manual_seed(0)
    sample_count = 400_000
    clean = THREE_BLOBS.sample(sample_count, generator)
    radius_sq_mean = clean.square().sum(dim=-1).mean().item() / 2.0
    sample_sd = math.sqrt(radius_sq_mean)
    pointwise = clean.square().sum(dim=-1) / 2.0
    sample_std = pointwise.std(unbiased=True).item()
    standard_error = sample_std / math.sqrt(sample_count)
    assert abs(sample_sd - closed) <= 5.0 * standard_error


def test_c_noise_equals_log_sigma_over_four() -> None:
    """c_noise matches log(sigma) / 4 within 1e-15 on a log grid."""
    sigma = torch.logspace(
        math.log10(0.002), math.log10(80.0), steps=100, dtype=torch.float64
    )
    sigma_data = sigma_data_of(THREE_BLOBS)
    coef = edm.coefficients(sigma, sigma_data)
    expected = sigma.log() / 4.0
    assert (coef.c_noise - expected).abs().max().item() <= 1e-15


def test_coefficients_shape_on_valid_sigma() -> None:
    """Decision table: finite positive sigma yields (n,) coefficient blocks."""
    sigma = torch.tensor([0.1, 0.5, 2.0], dtype=torch.float64)
    sigma_data = sigma_data_of(THREE_BLOBS)
    coef = edm.coefficients(sigma, sigma_data)
    assert isinstance(coef, edm.Coefficients)
    assert coef.c_skip.shape == (3,)
    assert coef.c_out.shape == (3,)
    assert coef.c_in.shape == (3,)
    assert coef.c_noise.shape == (3,)


def test_coefficients_raises_on_non_positive_sigma() -> None:
    """Decision table: non-positive sigma names first bad index and value."""
    sigma = torch.tensor([0.5, -0.1, 1.0], dtype=torch.float64)
    sigma_data = sigma_data_of(THREE_BLOBS)
    with pytest.raises(
        ValueError,
        match=r"sigma at index 1 must be finite and positive, got -0.1",
    ):
        edm.coefficients(sigma, sigma_data)


def test_coefficients_raises_on_inf_sigma() -> None:
    """Decision table: inf sigma names the first bad index and value."""
    sigma = torch.tensor([0.5, float("inf"), 1.0], dtype=torch.float64)
    sigma_data = sigma_data_of(THREE_BLOBS)
    with pytest.raises(
        ValueError,
        match=r"sigma at index 1 must be finite and positive, got inf",
    ):
        edm.coefficients(sigma, sigma_data)


def test_coefficients_raises_on_nan_sigma() -> None:
    """Decision table: NaN sigma names the first bad index."""
    sigma = torch.tensor([0.5, float("nan"), 1.0], dtype=torch.float64)
    sigma_data = sigma_data_of(THREE_BLOBS)
    with pytest.raises(
        ValueError,
        match=r"sigma at index 1 must be finite and positive, got nan",
    ):
        edm.coefficients(sigma, sigma_data)


def test_coefficients_raises_on_invalid_sigma_data() -> None:
    """Decision table: sigma_data must be finite and positive."""
    sigma = torch.tensor([0.5], dtype=torch.float64)
    with pytest.raises(
        ValueError, match=r"sigma_data must be finite and positive, got -1.0"
    ):
        edm.coefficients(sigma, -1.0)


def test_network_target_shape_mismatch_raises() -> None:
    """Decision table: network_target names both shapes on mismatch."""
    sigma = torch.tensor([0.5, 0.5], dtype=torch.float64)
    x0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    x = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.float64)
    sigma_data = sigma_data_of(THREE_BLOBS)
    with pytest.raises(
        ValueError, match=(r"x0 shape \(1, 2\) must match x shape \(2, 2\)")
    ):
        edm.network_target(x0, x, sigma, sigma_data)


def _mixture_total_covariance(mixture: GaussianMixture) -> torch.Tensor:
    """Oracle: Cov(x) from weights, means, and component covariances."""
    weighted_second = (
        mixture.weights[..., None, None]
        * (
            mixture.covariances
            + mixture.means[..., :, None] * mixture.means[..., None, :]
        )
    ).sum(dim=0)
    mixture_mean = (mixture.weights.unsqueeze(-1) * mixture.means).sum(dim=0)
    mean_outer = mixture_mean[:, None] * mixture_mean[None, :]
    return weighted_second - mean_outer


def _sample_moment_errors(
    samples: torch.Tensor, mixture: GaussianMixture
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absolute mean error and max covariance error vs the mixture."""
    sample_mean = samples.mean(dim=0)
    sample_covariance = torch.cov(samples.T)
    analytic_mean = (mixture.weights.unsqueeze(-1) * mixture.means).sum(dim=0)
    analytic_covariance = _mixture_total_covariance(mixture)
    mean_error = (sample_mean - analytic_mean).abs()
    covariance_error = (sample_covariance - analytic_covariance).abs().max()
    return mean_error, covariance_error


def _responsibility_shares(
    samples: torch.Tensor, mixture: GaussianMixture
) -> torch.Tensor:
    """Fraction of samples per blob by clean mixture responsibility."""
    component_count = mixture.weights.shape[0]
    log_density = torch.stack(
        [
            torch.distributions.MultivariateNormal(
                mixture.means[index], mixture.covariances[index]
            ).log_prob(samples)
            for index in range(component_count)
        ],
        dim=-1,
    )
    log_weights = mixture.weights.log()
    responsibility = torch.softmax(log_weights + log_density, dim=-1)
    assignments = responsibility.argmax(dim=-1)
    counts = torch.bincount(assignments, minlength=component_count)
    return counts.to(dtype=torch.float64) / samples.shape[0]


def _pf_closed_form(
    noisy: torch.Tensor,
    sigma_start: float,
    sigma_end: float,
    mean: torch.Tensor,
    covariance: torch.Tensor,
) -> torch.Tensor:
    """Oracle: one Gaussian blob along the probability-flow ODE."""
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

    def scale_matrix(noise_variance: float) -> torch.Tensor:
        scaled_roots = torch.sqrt(eigenvalues + noise_variance)
        return eigenvectors @ torch.diag(scaled_roots) @ eigenvectors.T

    def inv_scale_matrix(noise_variance: float) -> torch.Tensor:
        inverse_roots = 1.0 / torch.sqrt(eigenvalues + noise_variance)
        return eigenvectors @ torch.diag(inverse_roots) @ eigenvectors.T

    forward_factor = scale_matrix(sigma_end**2) @ inv_scale_matrix(
        sigma_start**2
    )
    centered = noisy - mean.unsqueeze(0)
    return mean.unsqueeze(0) + centered @ forward_factor.T


def _ideal_denoise_for(mixture: GaussianMixture) -> edm.Denoise:
    def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return ideal_denoiser(mixture, x, sigma)

    return denoise


def _echo_denoise(x: torch.Tensor, _sigma: torch.Tensor) -> torch.Tensor:
    return x


class _CountingDenoiser:
    """Wrap a denoiser and count how many times it is called."""

    def __init__(self, denoise: edm.Denoise) -> None:
        self._denoise = denoise
        self.call_count = 0

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        return self._denoise(x, sigma)


def test_karras_sigmas_schedule_reference() -> None:
    """Schedule length, endpoints, monotonicity, rho spacing (refs)."""
    schedule = edm.karras_sigmas(18)
    assert schedule.shape == (19,)
    assert abs(schedule[0].item() - 80.0) / 80.0 < 1e-12
    assert abs(schedule[17].item() - 0.002) / 0.002 < 1e-12
    assert schedule[18].item() == 0.0
    assert (schedule[1:] < schedule[:-1]).all()
    rho = 7.0
    roots = schedule[:18] ** (1.0 / rho)
    spacing = roots[1:] - roots[:-1]
    assert torch.allclose(
        spacing, spacing[0].expand_as(spacing), rtol=1e-12, atol=1e-12
    )


def test_heun_sample_matches_gaussian_probability_flow() -> None:
    """Single blob: Heun vs closed-form ODE; second order shrinks ~4x."""
    single_blob = GaussianMixture(
        weights=torch.tensor([1.0], dtype=torch.float64),
        means=torch.tensor([[1.0, -2.0]], dtype=torch.float64),
        covariances=torch.tensor(
            [[[0.5, 0.2], [0.2, 0.3]]], dtype=torch.float64
        ),
    )
    generator = torch.Generator().manual_seed(0)
    sigma_start = 80.0
    sigma_stop = 0.002
    noisy_cloud = sigma_start * torch.randn(
        1_000, 2, generator=generator, dtype=torch.float64
    )
    denoise = _ideal_denoise_for(single_blob)
    mean = single_blob.means[0]
    covariance = single_blob.covariances[0]
    oracle = _pf_closed_form(
        noisy_cloud, sigma_start, sigma_stop, mean, covariance
    )

    def max_error(step_count: int) -> float:
        sigmas = edm.karras_sigmas(step_count)[:-1]
        integrated = edm.heun_sample(denoise, noisy_cloud.clone(), sigmas)
        return (integrated - oracle).abs().max().item()

    error_forty = max_error(40)
    error_twenty = max_error(20)
    assert error_forty < 0.03
    ratio = error_twenty / error_forty
    assert 3.5 <= ratio <= 5.0


def test_heun_sample_reproduces_three_blobs_mixture() -> None:
    """Ideal denoiser plus Heun: moments and shares match THREE_BLOBS."""
    generator = torch.Generator().manual_seed(1)
    sample_count = 100_000
    sigma_max = 80.0
    started = edm.initial_noise(sample_count, sigma_max, generator)
    denoise = _ideal_denoise_for(THREE_BLOBS)
    sigmas = edm.karras_sigmas(64)
    samples = edm.heun_sample(denoise, started, sigmas)
    mean_error, covariance_error = _sample_moment_errors(samples, THREE_BLOBS)
    sample_std = samples.std(dim=0, unbiased=True)
    mean_threshold = 5.0 * (sample_std / (sample_count**0.5)).max()
    assert mean_error.max() <= mean_threshold
    assert covariance_error.item() < 0.03
    shares = _responsibility_shares(samples, THREE_BLOBS)
    for observed, expected in zip(
        shares.tolist(), THREE_BLOBS.weights.tolist(), strict=True
    ):
        standard_error = math.sqrt(expected * (1.0 - expected) / sample_count)
        assert abs(observed - expected) <= 5.0 * standard_error


def test_stochastic_sample_reproduces_three_blobs_mixture() -> None:
    """Stochastic Heun: moments match THREE_BLOBS within Monte Carlo limits."""
    generator = torch.Generator().manual_seed(2)
    sample_count = 100_000
    sigma_max = 80.0
    started = edm.initial_noise(sample_count, sigma_max, generator)
    denoise = _ideal_denoise_for(THREE_BLOBS)
    sigmas = edm.karras_sigmas(128)
    samples = edm.stochastic_sample(denoise, started, sigmas, generator)
    mean_error, covariance_error = _sample_moment_errors(samples, THREE_BLOBS)
    sample_std = samples.std(dim=0, unbiased=True)
    mean_threshold = 5.0 * (sample_std / (sample_count**0.5)).max()
    assert mean_error.max() <= mean_threshold
    assert covariance_error.item() < 0.05


def test_denoiser_call_counts_match_edm() -> None:
    """Each integrator: two denoiser evals per step except the last."""
    step_count = 32
    sigmas = edm.karras_sigmas(step_count)
    generator = torch.Generator().manual_seed(0)
    points = edm.initial_noise(8, 80.0, generator)
    expected_calls = 2 * step_count - 1

    counting = _CountingDenoiser(_echo_denoise)
    edm.heun_sample(counting, points.clone(), sigmas)
    assert counting.call_count == expected_calls

    counting.call_count = 0
    edm.stochastic_sample(counting, points.clone(), sigmas, generator)
    assert counting.call_count == expected_calls


@pytest.mark.parametrize(
    ("step_count", "keyword_arguments"),
    [
        (1, {}),
        (18, {"sigma_min": 0.0}),
        (18, {"sigma_max": 0.001}),
        (18, {"rho": 0.0}),
    ],
)
def test_karras_sigmas_rejects(step_count: int, keyword_arguments: dict):
    """Each karras_sigmas validation rule raises ValueError."""
    with pytest.raises(ValueError):
        edm.karras_sigmas(step_count, **keyword_arguments)


def test_sampler_validation_raises() -> None:
    """Strictly decreasing sigmas and a non-negative terminal are required."""
    generator = torch.Generator().manual_seed(0)
    points = torch.zeros(2, 2, dtype=torch.float64)
    increasing = torch.tensor([0.002, 1.0, 80.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="strictly decreasing"):
        edm.heun_sample(_echo_denoise, points, increasing)
    with pytest.raises(ValueError, match="strictly decreasing"):
        edm.stochastic_sample(_echo_denoise, points, increasing, generator)
    negative_end = torch.tensor([80.0, 0.002, -0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="end in 0"):
        edm.heun_sample(_echo_denoise, points, negative_end)
    with pytest.raises(ValueError, match="end in 0"):
        edm.stochastic_sample(_echo_denoise, points, negative_end, generator)
