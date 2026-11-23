"""EDM preconditioning (Karras et al., 2022, Elucidating the Design Space of
Diffusion-Based Generative Models): per-sigma coefficients, loss weights, and
network input scaling so training sees unit variance at every noise level.
EDM sampling: Karras noise schedules, Heun and stochastic integrators."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

Denoise = Callable[[Tensor, Tensor], Tensor]


class Coefficients(NamedTuple):
    """EDM's four per-sigma coefficients, each shaped like sigma."""

    c_skip: Tensor
    c_out: Tensor
    c_in: Tensor
    c_noise: Tensor


def _raise_if_sigma_or_sigma_data_invalid(
    sigma: Tensor, sigma_data: float
) -> None:
    """Reject non-finite or non-positive sigma entries and sigma_data."""
    # sigma_data must be positive because EDM's formulas divide by its scale.
    if not math.isfinite(sigma_data) or sigma_data <= 0:
        raise ValueError(
            f"sigma_data must be finite and positive, got {sigma_data}."
        )
    # Any bad level breaks the unit-variance preconditioning at that draw.
    bad_mask = (~torch.isfinite(sigma)) | (sigma <= 0)
    if bad_mask.any():
        # First bad index is named so callers can locate corrupt training data.
        bad_index = int(torch.where(bad_mask.reshape(-1))[0][0].item())
        flat = sigma.reshape(-1)
        raise ValueError(
            f"sigma at index {bad_index} must be finite and positive, "
            f"got {flat[bad_index].item()}."
        )


def coefficients(sigma: Tensor, sigma_data: float) -> Coefficients:
    """c_skip = sd^2 / (s^2 + sd^2); c_out = s sd / sqrt(s^2 + sd^2);
    c_in = 1 / sqrt(s^2 + sd^2); c_noise = log(s) / 4 (EDM table 1)."""
    _raise_if_sigma_or_sigma_data_invalid(sigma, sigma_data)
    sigma_data_squared = sigma_data * sigma_data
    # s^2 + sd^2 is shared by skip, out, and in; kept as (n,) only.
    variance_sum = sigma.square() + sigma_data_squared
    sqrt_variance_sum = variance_sum.sqrt()
    # Each coefficient is one elementwise pass over the n noise levels.
    c_skip = sigma_data_squared / variance_sum
    c_out = sigma * sigma_data / sqrt_variance_sum
    c_in = 1.0 / sqrt_variance_sum
    c_noise = sigma.log() / 4.0
    return Coefficients(c_skip=c_skip, c_out=c_out, c_in=c_in, c_noise=c_noise)


def loss_weight(sigma: Tensor, sigma_data: float) -> Tensor:
    """lambda = (s^2 + sd^2) / (s sd)^2, which equals 1 / c_out^2, so the
    weighted loss is the plain squared error of F against its target."""
    _raise_if_sigma_or_sigma_data_invalid(sigma, sigma_data)
    # Dividing by c_out^2 undoes the network's output scale, so the weighted
    # loss is the plain squared error of F against a unit-variance target.
    sigma_data_squared = sigma_data * sigma_data
    variance_sum = sigma.square() + sigma_data_squared
    return variance_sum / (sigma * sigma_data).square()


def network_target(
    x0: Tensor, x: Tensor, sigma: Tensor, sigma_data: float
) -> Tensor:
    """What F must output for D to return x0: (x0 - c_skip x) / c_out."""
    # Batched x0 and x must align before any per-sigma broadcast in training.
    if x0.shape != x.shape:
        raise ValueError(
            f"x0 shape {tuple(x0.shape)} must match x shape "
            f"{tuple(x.shape)}."
        )
    coef = coefficients(sigma, sigma_data)
    # (n,) coefficients widen to (n, 1) for broadcasting onto plane points.
    c_skip_column = coef.c_skip.unsqueeze(-1)
    c_out_column = coef.c_out.unsqueeze(-1)
    # The part of x0 the skip path cannot supply, rescaled to unit variance.
    return (x0 - c_skip_column * x) / c_out_column


def denoiser_from_network(
    network_output: Tensor, x: Tensor, sigma: Tensor, sigma_data: float
) -> Tensor:
    """D = c_skip x + c_out F."""
    coef = coefficients(sigma, sigma_data)
    # Same (n, 1) broadcast pattern as network_target for EDM's denoiser sum.
    c_skip_column = coef.c_skip.unsqueeze(-1)
    c_out_column = coef.c_out.unsqueeze(-1)
    # The skip path passes the noisy point through; the network adds the rest.
    return c_skip_column * x + c_out_column * network_output


def sample_sigma(
    count: int, generator: torch.Generator, *, p_mean=-1.2, p_std=1.2
) -> Tensor:
    """Training noise levels: log sigma ~ Normal(p_mean, p_std) (EDM table 1),
    shape (n,), float64."""
    # Log-normal noise levels concentrate training where denoising is hardest.
    log_sigma = p_mean + p_std * torch.randn(
        count, generator=generator, dtype=torch.float64, device=generator.device
    )
    # exp maps log sigma to strictly positive sigma, shape (n,) float64.
    return log_sigma.exp()


@dataclass(frozen=True)
class Churn:
    """EDM algorithm 2's settings (Karras et al. 2022, table 5 defaults
    for ImageNet-64): how much noise to add back, between which levels,
    and how much to inflate it."""

    amount: float = 40.0
    sigma_min: float = 0.05
    sigma_max: float = 50.0
    noise_inflation: float = 1.003


DEFAULT_CHURN = Churn()


def _validate_sigmas(sigmas: Tensor) -> int:
    """Reject schedules that cannot be integrated along sigma downward."""
    # Integration needs at least one segment between two noise levels.
    if sigmas.ndim != 1 or sigmas.numel() < 2:
        raise ValueError("sigmas must be a length at least 2 vector.")
    # Noise levels must fall strictly step to step along the reverse path.
    if not (sigmas[1:] < sigmas[:-1]).all():
        raise ValueError("sigmas must be strictly decreasing.")
    # The last entry says whether we end at clean data or keep sigma_min.
    terminal_sigma = sigmas[-1].item()
    # Truncated schedules may stop at sigma_min; a final 0 is optional.
    if terminal_sigma >= 0.0:
        return sigmas.numel() - 1
    # A negative terminal level is not a valid endpoint for sampling.
    raise ValueError("sigmas must end in 0.")


def karras_sigmas(
    step_count: int, *, sigma_min=0.002, sigma_max=80, rho=7
) -> Tensor:
    """EDM's noise levels: steps values from sigma_max down to sigma_min,
    evenly spaced in sigma^(1/rho), then a final 0; shape (steps + 1,)."""
    # We need at least two steps to walk from high noise toward clean data.
    if step_count < 2:
        raise ValueError(f"steps must be at least 2, got {step_count}.")
    # The smallest level must stay positive so log-variance stays finite.
    if sigma_min <= 0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    # The schedule must span a real interval of noise, not a single level.
    if sigma_max <= sigma_min:
        raise ValueError(
            f"sigma_max must exceed sigma_min, got {sigma_max} and "
            f"{sigma_min}."
        )
    # rho controls how tightly mid-range noise levels pack on the path.
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}.")
    # Even spacing in sigma^(1/rho) is EDM's time reparameterisation.
    ramp = torch.linspace(0.0, 1.0, step_count, dtype=torch.float64)
    min_root = sigma_min ** (1.0 / rho)
    max_root = sigma_max ** (1.0 / rho)
    sigmas = (max_root + ramp * (min_root - max_root)) ** rho
    # Sampling finishes at zero noise, the clean limit of the diffusion.
    terminal = torch.zeros(1, dtype=torch.float64)
    return torch.cat((sigmas, terminal))


def initial_noise(
    count: int, sigma_max: float, generator: torch.Generator
) -> Tensor:
    """sigma_max times standard normal, shape (n, 2), float64."""
    # The path starts from a wide Gaussian cloud at the largest noise level.
    return sigma_max * torch.randn(
        count,
        2,
        generator=generator,
        dtype=torch.float64,
        device=generator.device,
    )


def _sigma_level_tensor(
    sigma: float, count: int, device: torch.device
) -> Tensor:
    """One scalar noise level broadcast for every row of a batch."""
    # The denoiser expects one sigma per batch row at a shared noise level.
    return torch.full((count,), sigma, dtype=torch.float64, device=device)


def _probability_flow_slope(
    denoise: Denoise, x: Tensor, sigma: float
) -> Tensor:
    """Slope (x - D(x; sigma)) / sigma of the probability-flow ODE."""
    # Pack the scalar level so the denoiser sees a full batch at sigma.
    batch_size = x.shape[0]
    sigma_batch = _sigma_level_tensor(sigma, batch_size, x.device)
    denoised = denoise(x, sigma_batch)
    # (x - D) / sigma points from the clean guess back toward noise.
    return (x - denoised) / sigma


def _heun_step(
    denoise: Denoise, x: Tensor, sigma_now: float, sigma_next: float
) -> Tensor:
    """One Heun step along sigma from sigma_from down to sigma_to."""
    # Step size is negative because sigma falls along the generative path.
    step_size = sigma_next - sigma_now
    # Slope at the start of the segment sets the Euler direction in x-space.
    slope_at_start = _probability_flow_slope(denoise, x, sigma_now)
    # Euler step follows (x - D) / sigma, from the guess back toward noise.
    euler_point = x + step_size * slope_at_start
    # At sigma 0 the slope is undefined; the last step is Euler only.
    if sigma_next == 0.0:
        return euler_point
    # Slope at the trial point supplies the Heun correction at sigma_to.
    slope_at_end = _probability_flow_slope(denoise, euler_point, sigma_next)
    # Averaging both slopes cancels first-order error; halving steps cuts
    # error about four-fold, which is the Heun second-order gain.
    return x + step_size * (0.5 * slope_at_start + 0.5 * slope_at_end)


def heun_sample(denoise: Denoise, x: Tensor, sigmas: Tensor) -> Tensor:
    """EDM algorithm 1: one Euler step from sigma_i to sigma_{i+1}, then a
    trapezoidal correction using the slope at sigma_{i+1}, except on the last
    step to sigma 0 (Euler only, the slope there is undefined)."""
    # Validate the schedule before integrating along sigma.
    step_count = _validate_sigmas(sigmas)
    # Walk from high noise to clean data, one schedule segment per step.
    for step_index in range(step_count):
        # Read segment endpoints, then advance x one Heun step along sigma.
        sigma_current = sigmas[step_index].item()
        sigma_next = sigmas[step_index + 1].item()
        x = _heun_step(denoise, x, sigma_current, sigma_next)
    return x


def stochastic_sample(
    denoise: Denoise,
    x: Tensor,
    sigmas: Tensor,
    generator: torch.Generator,
    churn: Churn = DEFAULT_CHURN,
) -> Tensor:
    """EDM algorithm 2: at each step with sigma_min <= sigma_i <= sigma_max,
    raise the level to sigma_hat = sigma_i (1 + gamma) with gamma =
    min(amount / steps, sqrt(2) - 1) by adding noise of standard deviation
    noise_inflation * sqrt(sigma_hat^2 - sigma_i^2), then take the Heun step
    from sigma_hat to sigma_{i+1} (see churn for table 5 defaults)."""
    # Validate the schedule before integrating along sigma.
    step_count = _validate_sigmas(sigmas)
    # gamma never exceeds sqrt(2) - 1 so sigma_hat stays within EDM's bound.
    churn_cap = math.sqrt(2.0) - 1.0
    # Algorithm 1's Heun loop, with optional churn noise at each step.
    for step_index in range(step_count):
        # Segment endpoints in sigma set the Heun step and churn band.
        sigma_current = sigmas[step_index].item()
        sigma_next = sigmas[step_index + 1].item()
        working = x
        sigma_hat = sigma_current
        # Noise plus a higher level help the sampler forget earlier errors.
        if churn.sigma_min <= sigma_current <= churn.sigma_max:
            # gamma lifts sigma_hat above sigma_i before noise is added.
            gamma = min(churn.amount / step_count, churn_cap)
            sigma_hat = sigma_current * (1.0 + gamma)
            # Inflate noise to match variance of sigma_hat versus sigma_i.
            variance_gain = sigma_hat**2 - sigma_current**2
            noise_scale = churn.noise_inflation * math.sqrt(variance_gain)
            # Perturb x to the lifted level, then integrate down in sigma.
            standard_normal = torch.randn(
                x.shape, generator=generator, dtype=x.dtype, device=x.device
            )
            working = x + noise_scale * standard_normal
        # Heun step from sigma_hat (or sigma_i) down to sigma_{i+1}.
        x = _heun_step(denoise, working, sigma_hat, sigma_next)
    return x
