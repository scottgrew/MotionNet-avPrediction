"""Test-only oracles for EDM: a Gaussian mixture, its ideal denoiser, and
sigma_data from the mixture parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

PosteriorParts = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class GaussianMixture:
    """A weighted sum of two-dimensional Gaussian components."""

    weights: Tensor
    means: Tensor
    covariances: Tensor

    def __post_init__(self) -> None:
        """Reject parameters that cannot define a valid mixture density."""
        number_of_components = self.weights.shape[0]
        if self.means.shape != (number_of_components, 2):
            raise ValueError(
                "means must have shape (K, 2) matching weights length K="
                f"{number_of_components}, got {tuple(self.means.shape)}."
            )
        if self.covariances.shape != (number_of_components, 2, 2):
            raise ValueError(
                "covariances must have shape (K, 2, 2) matching weights "
                f"length K={number_of_components}, got "
                f"{tuple(self.covariances.shape)}."
            )
        if (self.weights <= 0).any():
            raise ValueError("every mixture weight must be strictly positive.")
        weight_sum = self.weights.sum().item()
        if abs(weight_sum - 1.0) > 1e-12:
            raise ValueError(
                "mixture weights must sum to 1 within 1e-12, "
                f"got sum {weight_sum}."
            )
        for index in range(number_of_components):
            covariance = self.covariances[index]
            if not torch.allclose(covariance, covariance.T):
                raise ValueError(
                    f"covariance at component {index} must be symmetric."
                )
            try:
                torch.linalg.cholesky(covariance)
            except RuntimeError as error:
                raise ValueError(
                    f"covariance at component {index} must be positive "
                    f"definite (Cholesky failed): {error}"
                ) from error

    def sample(self, count: int, generator: torch.Generator) -> Tensor:
        """Draw n points by picking a component then sampling that Gaussian."""
        component_index = torch.multinomial(
            self.weights, count, replacement=True, generator=generator
        )
        cholesky_factors = torch.linalg.cholesky(self.covariances)
        chosen_means = self.means[component_index]
        chol_factor = cholesky_factors[component_index]
        standard_normal = torch.randn(
            count, 2, generator=generator, dtype=torch.float64
        ).unsqueeze(-1)
        offset = (chol_factor @ standard_normal).squeeze(-1)
        return chosen_means + offset

    def noised(self, sigma: float) -> GaussianMixture:
        """Return the mixture after isotropic noise of scale sigma."""
        identity = torch.eye(2, dtype=torch.float64)
        widened_covariances = self.covariances + (sigma**2) * identity
        return GaussianMixture(
            weights=self.weights,
            means=self.means,
            covariances=widened_covariances,
        )


THREE_BLOBS = GaussianMixture(
    weights=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64),
    means=torch.tensor(
        [[-2.0, 0.0], [2.0, 1.0], [0.0, -2.5]], dtype=torch.float64
    ),
    covariances=torch.tensor(
        [
            [[0.3, 0.1], [0.1, 0.2]],
            [[0.15, 0.0], [0.0, 0.4]],
            [[0.25, -0.08], [-0.08, 0.25]],
        ],
        dtype=torch.float64,
    ),
)


def sigma_data_of(mixture: GaussianMixture) -> float:
    """Root mean square of one coordinate of a clean point:
    sqrt(E|x0|^2 / 2) = sqrt(sum_k w_k (trace S_k + |mu_k|^2) / 2), in closed
    form from the parameters. EDM's coefficients assume this scale."""
    component_traces = mixture.covariances.diagonal(dim1=-2, dim2=-1).sum(
        dim=-1
    )
    mean_squared_norm = (mixture.means**2).sum(dim=-1)
    expected_radius_squared = (
        mixture.weights * (component_traces + mean_squared_norm)
    ).sum()
    return math.sqrt((expected_radius_squared / 2.0).item())


def _noise_column(sigma: float | Tensor, count: int) -> Tensor:
    """Turn sigma into a float64 column for broadcasting onto plane points."""
    if isinstance(sigma, float):
        return torch.tensor([[sigma]], dtype=torch.float64)
    if sigma.dim() == 0:
        return sigma.to(dtype=torch.float64).reshape(1, 1)
    if sigma.dim() == 1:
        if sigma.shape[0] != count:
            raise ValueError(
                f"sigma length {sigma.shape[0]} must match batch size "
                f"count={count}."
            )
        return sigma.to(dtype=torch.float64).reshape(count, 1)
    raise ValueError("sigma must be a float or shape (n,) tensor.")


def _log_gaussian(offset: Tensor, chol_factor: Tensor) -> Tensor:
    """Log density at an offset from a Gaussian's centre, given the lower
    Cholesky factor of its covariance (the caller factors once and reuses it).
    """
    whitened_offset = torch.linalg.solve_triangular(
        chol_factor, offset, upper=False
    )
    squared_mahalanobis = (whitened_offset**2).sum(dim=(-2, -1))
    chol_diagonal = torch.diagonal(chol_factor, dim1=-2, dim2=-1)
    log_det = 2.0 * chol_diagonal.log().sum(dim=-1)
    plane_dimension = 2
    return -0.5 * (
        plane_dimension * math.log(2.0 * math.pi)
        + log_det
        + squared_mahalanobis
    )


def _posterior_parts(
    mixture: GaussianMixture, x: Tensor, sigma: float | Tensor
) -> PosteriorParts:
    """Per blob: responsibility, posterior mean and widened Cholesky factors."""
    batch_size = x.shape[0]
    noise_column = _noise_column(sigma, batch_size)
    noise_variance = (noise_column**2)[..., None, None]
    identity = torch.eye(2, dtype=torch.float64, device=x.device)
    widened_covariance = (
        mixture.covariances.unsqueeze(0) + noise_variance * identity
    )
    means_column = mixture.means.unsqueeze(0).unsqueeze(-1)
    offset_from_centre = x.unsqueeze(1).unsqueeze(-1) - means_column
    chol_factor = torch.linalg.cholesky(widened_covariance)
    log_blob_density = _log_gaussian(offset_from_centre, chol_factor)
    log_weights = mixture.weights.log().unsqueeze(0)
    responsibility = torch.softmax(log_weights + log_blob_density, dim=-1)
    solved_offset = torch.cholesky_solve(offset_from_centre, chol_factor)
    correction = torch.matmul(mixture.covariances.unsqueeze(0), solved_offset)
    posterior_mean = (means_column + correction).squeeze(-1)
    return responsibility, posterior_mean, chol_factor


def add_noise(
    x0: Tensor, sigma: float | Tensor, generator: torch.Generator
) -> Tensor:
    """Corrupt clean points with isotropic Gaussian noise of scale sigma."""
    batch_size = x0.shape[0]
    noise_scale = _noise_column(sigma, batch_size)
    standard_normal = torch.randn(
        x0.shape, generator=generator, dtype=x0.dtype, device=x0.device
    )
    return x0 + noise_scale * standard_normal


def ideal_denoiser(
    mixture: GaussianMixture, x: Tensor, sigma: float | Tensor
) -> Tensor:
    """Exact conditional mean of the clean point given a noisy observation."""
    responsibility, posterior_mean, _ = _posterior_parts(mixture, x, sigma)
    return (responsibility.unsqueeze(-1) * posterior_mean).sum(dim=1)


def posterior_covariance(
    mixture: GaussianMixture, x: Tensor, sigma: float | Tensor
) -> Tensor:
    """Cov(x0 | x) for each noisy point, shape (n, 2, 2)."""
    responsibility, posterior_mean, chol_factor = _posterior_parts(
        mixture, x, sigma
    )
    blob_covariance = mixture.covariances.unsqueeze(0)
    blob_posterior_covariance = blob_covariance - blob_covariance @ (
        torch.cholesky_solve(blob_covariance, chol_factor)
    )
    denoiser_mean = (responsibility.unsqueeze(-1) * posterior_mean).sum(dim=1)
    mean_outer = posterior_mean[..., :, None] * posterior_mean[..., None, :]
    weighted_second_moment = (
        responsibility[..., None, None]
        * (blob_posterior_covariance + mean_outer)
    ).sum(dim=1)
    denoiser_outer = denoiser_mean[:, :, None] * denoiser_mean[:, None, :]
    return weighted_second_moment - denoiser_outer


def denoising_loss(denoised: Tensor, x0: Tensor) -> Tensor:
    """Squared error per point, shape (n,)."""
    if denoised.shape != x0.shape:
        raise ValueError(
            f"denoised shape {tuple(denoised.shape)} must match "
            f"x0 shape {tuple(x0.shape)}."
        )
    return (denoised - x0).square().sum(dim=-1)
