"""Diffusion denoiser training on a frozen MotionNet scene encoding."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from womd import edm, pipeline
from womd import pca as pca_module
from womd.checkpoint import check_model_state, load_checkpoint, load_predictor
from womd.denoiser import TrajectoryDenoiser, denoise, encode_frozen
from womd.diffusion_loss import (
    TrajectoryBasis,
    decode_positions,
    map_coefficients,
    per_sample_trajectory_loss,
    trajectory_basis,
    trajectory_loss,
)
from womd.endpoint_nms import nms_predictions
from womd.loss import mean_over_valid_steps
from womd.metrics import EpochProgress, Scalars, mean_or_nan
from womd.model import Memory, MotionPredictor
from womd.pipeline import BatchSettings
from womd.training_task import BatchResult, HoldoutScores, weight_decay_groups
from womd.views import TargetInputs

# The held-out denoising loss is taken at these noise levels: the 5th, 25th,
# 50th, 75th and 95th percentiles of training's log-normal sigma
# (log sigma ~ N(-1.2, 1.2)), so epochs compare on the same levels.
HOLDOUT_SIGMAS = tuple(
    math.exp(-1.2 + 1.2 * z) for z in (-1.645, -0.674, 0.0, 0.674, 1.645)
)
SAMPLES_PER_TARGET = 64  # diffusion samples reduced to 6 modes
MODE_COUNT = 6
# Endpoint NMS radius; chosen on shard 0 (soft mAP 0.422/0.434 vs k-means
# 0.381/0.326).
MODE_RADIUS_M = 3.5


class DiffusionLoss(NamedTuple):
    """One batch's diffusion loss terms."""

    total: Tensor


class DiffusionSettings(NamedTuple):
    """Training and held-out settings of the diffusion task."""

    noise_draws: int  # noise levels drawn per target per batch
    sampling_steps: int  # Heun steps on the Karras schedule
    sampled_targets: int  # held-out targets scored by sampled minADE
    seed: int


class _HoldoutSample(NamedTuple):
    """One batch's memory, rows to score, and the corresponding targets."""

    batch: TargetInputs
    memory: Memory
    take: int


class SampledScores(NamedTuple):
    """Sums and counts of sampled minADE / minFDE over scored targets."""

    ade_sum: float
    fde_sum: float
    ade_count: int
    fde_count: int
    targets: int


class DiffusionModel(NamedTuple):
    """A trained denoiser with the predictor and basis it samples with."""

    network: TrajectoryDenoiser
    predictor: MotionPredictor
    basis: TrajectoryBasis
    schedule: Tensor
    generator: torch.Generator


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trajectory_basis_on(
    basis_path: Path, coefficient_count: int, device: torch.device
) -> TrajectoryBasis:
    """The leading coefficient_count PCA rows of basis_path, on device."""
    basis = trajectory_basis(
        pca_module.load_basis(basis_path), coefficient_count
    )
    return TrajectoryBasis(
        basis.mean.to(device),
        basis.components.to(device),
        basis.variances.to(device),
    )


def sample_futures(
    network: TrajectoryDenoiser,
    basis: TrajectoryBasis,
    memory: Memory,
    schedule: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """Each target's SAMPLES_PER_TARGET sampled futures, positions
    (targets, SAMPLES_PER_TARGET, 80, 2) in each target's own frame.
    """
    target_count = memory.tokens.shape[0]
    device = memory.tokens.device
    coefficient_count = basis.components.shape[0]
    initial = schedule[0] * torch.randn(
        target_count,
        SAMPLES_PER_TARGET,
        coefficient_count,
        generator=generator,
        device=device,
        dtype=basis.mean.dtype,
    )

    def integrate(state: Tensor, sigma: Tensor) -> Tensor:
        levels = (
            sigma.to(dtype=state.dtype)
            .unsqueeze(1)
            .expand(-1, SAMPLES_PER_TARGET)
        )
        return denoise(network, state, levels, memory)

    integrated = edm.heun_sample(integrate, initial, schedule)
    return decode_positions(basis, integrated)


def modes_from_samples(positions: Tensor) -> tuple[Tensor, Tensor]:
    """Each target's MODE_COUNT modes from its sampled futures (targets,
    SAMPLES_PER_TARGET, 80, 2): centres (targets, MODE_COUNT, 80, 2) in each
    target's own frame, and shares (targets, MODE_COUNT), largest first.
    """
    target_count = positions.shape[0]
    step_count = positions.shape[-2]
    centres = []
    shares = []
    for row in range(target_count):
        flat = positions[row].reshape(SAMPLES_PER_TARGET, -1)
        modes = nms_predictions(flat, k=MODE_COUNT, radius_m=MODE_RADIUS_M)
        centres.append(modes.centres.reshape(MODE_COUNT, step_count, 2))
        shares.append(modes.confidences)
    return torch.stack(centres), torch.stack(shares)


def log_shares(shares: Tensor) -> Tensor:
    """Mode shares as confidence logits. An empty mode counts as half a
    sample, so its log share stays finite.
    """
    return torch.log(shares.clamp_min(0.5 / SAMPLES_PER_TARGET))


def sample_modes(
    network: TrajectoryDenoiser,
    basis: TrajectoryBasis,
    memory: Memory,
    schedule: Tensor,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Each target's MODE_COUNT modes from SAMPLES_PER_TARGET sampled futures:
    centres (targets, MODE_COUNT, 80, 2) in each target's own frame, and
    shares (targets, MODE_COUNT), largest first.
    """
    positions = sample_futures(network, basis, memory, schedule, generator)
    return modes_from_samples(positions)


def _check_sha256(path: Path, recorded: str | None) -> None:
    if _file_sha256(path) != recorded:
        raise ValueError(
            f"{path} does not match the sha256 its checkpoint recorded;"
            " use the files it was trained on"
        )


def load_diffusion(
    checkpoint: Path,
    predictor_checkpoint: Path,
    basis_path: Path,
    sampling_steps: int,
    seed: int,
) -> DiffusionModel:
    """A trained denoiser for sampling, on CPU, with its basis and predictor
    checked against the hashes its checkpoint recorded. Its weights are the
    average when the checkpoint holds one, else the raw weights.
    """
    stored = load_checkpoint(checkpoint)
    task = stored.get("task") or {}
    _check_sha256(basis_path, task.get("basis_sha256"))
    _check_sha256(predictor_checkpoint, task.get("predictor_sha256"))
    coefficient_count = task["coefficient_count"]
    network = TrajectoryDenoiser(coefficient_count)
    state = stored.get("ema_model_state", stored["model_state"])
    check_model_state(network, state, checkpoint)
    network.load_state_dict(state)
    network.eval()
    return DiffusionModel(
        network=network,
        predictor=load_predictor(predictor_checkpoint),
        basis=_trajectory_basis_on(
            basis_path, coefficient_count, torch.device("cpu")
        ),
        schedule=edm.karras_sigmas(sampling_steps),
        generator=torch.Generator().manual_seed(seed),
    )


def _holdout_fixed_sigma_loss(
    task: DiffusionTask,
    batch: TargetInputs,
    target_start: int,
    memory: Memory,
    device: torch.device,
) -> Tensor:
    """Per-level loss summed over the batch's targets, shape (level_count,)."""
    level_count = len(HOLDOUT_SIGMAS)
    levels = torch.tensor(HOLDOUT_SIGMAS, device=device, dtype=torch.float32)
    x0 = map_coefficients(task.basis, batch.future_positions, batch.future_mask)
    batch_size = x0.shape[0]
    noise = torch.empty(
        batch_size,
        level_count,
        task._coefficient_count,
        device=device,
        dtype=x0.dtype,
    )
    for row in range(batch_size):
        generator = torch.Generator(device).manual_seed(
            task.settings.seed + target_start + row
        )
        noise[row] = torch.randn(
            level_count,
            task._coefficient_count,
            generator=generator,
            device=device,
            dtype=x0.dtype,
        )
    noisy = x0[:, None] + levels[None, :, None] * noise
    sigma = levels.expand(batch_size, level_count)
    denoised = denoise(task.network, noisy, sigma, memory)
    per_target = per_sample_trajectory_loss(
        denoised, batch.future_positions, batch.future_mask, task.basis, sigma
    )
    return per_target.sum(dim=0)


def _sample_target_modes(
    task: DiffusionTask,
    sample: _HoldoutSample,
    device: torch.device,
    sample_schedule: Tensor,
) -> SampledScores:
    """Sampled minADE and minFDE for up to take rows from batch."""
    batch = sample.batch
    memory = sample.memory
    take = sample.take
    ade_sum = 0.0
    fde_sum = 0.0
    ade_count = 0
    fde_count = 0
    generator = torch.Generator(device).manual_seed(task.settings.seed)
    target_memory = Memory(memory.tokens[:take], memory.present[:take])
    centres, _ = sample_modes(
        task.network, task.basis, target_memory, sample_schedule, generator
    )
    for row in range(take):
        truth = batch.future_positions[row]
        valid = batch.future_mask[row]
        ade, fde = _min_ade_fde(centres[row], truth, valid)
        if valid.any():
            ade_sum += float(ade)
            ade_count += 1
        if valid[-1]:
            fde_sum += float(fde)
            fde_count += 1
    return SampledScores(ade_sum, fde_sum, ade_count, fde_count, take)


def _min_ade_fde(
    centres: Tensor, positions: Tensor, valid: Tensor
) -> tuple[Tensor, Tensor]:
    """minADE and minFDE over mode rows (modes, steps, 2)."""
    kept = centres.unsqueeze(0)
    logged = positions.unsqueeze(0).unsqueeze(1)
    step_distances = (kept - logged).norm(dim=-1)
    average_distances = mean_over_valid_steps(
        step_distances, valid.unsqueeze(0)
    )
    best_ade = average_distances.min(dim=-1).values.squeeze(0)
    best_fde = step_distances[:, :, -1].min(dim=-1).values.squeeze(0)
    return best_ade, best_fde


class DiffusionTask:
    """Trains TrajectoryDenoiser on a frozen MotionNet scene encoding."""

    loss_names = DiffusionLoss._fields
    holdout_metric = "holdout/sampled_ade_80step"

    def __init__(
        self,
        predictor_checkpoint: Path,
        basis_path: Path,
        coefficient_count: int,
        settings: DiffusionSettings,
        device: torch.device,
    ) -> None:
        self._predictor_path = predictor_checkpoint
        self._basis_path = basis_path
        self._coefficient_count = coefficient_count
        self.settings = settings
        self.network = TrajectoryDenoiser(coefficient_count).to(device)
        self.predictor = load_predictor(predictor_checkpoint).to(device)
        self.predictor.eval()
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)
        self.basis = _trajectory_basis_on(basis_path, coefficient_count, device)
        self.generator = torch.Generator(device).manual_seed(settings.seed)
        self._basis_sha256 = _file_sha256(basis_path)
        self._predictor_sha256 = _file_sha256(predictor_checkpoint)

    def parameter_groups(self) -> list[dict[str, Any]]:
        return weight_decay_groups(self.network)

    def checkpoint_extras(self) -> dict[str, Any]:
        return {
            "basis_sha256": self._basis_sha256,
            "predictor_sha256": self._predictor_sha256,
            "coefficient_count": self._coefficient_count,
        }

    def check_resume(self, checkpoint: dict, path: Path) -> None:
        check_model_state(self.network, checkpoint["model_state"], path)
        stored = checkpoint.get("task") or {}
        current = self.checkpoint_extras()
        for field, value in current.items():
            if stored.get(field) != value:
                raise ValueError(
                    f"{path} was trained with another {field}; resume with"
                    f" the files it was trained on"
                )

    def batch_result(
        self, trainer: nn.Module, batch: TargetInputs
    ) -> BatchResult:
        memory = encode_frozen(self.predictor, batch)
        x0 = map_coefficients(
            self.basis, batch.future_positions, batch.future_mask
        )
        batch_size = x0.shape[0]
        draws = self.settings.noise_draws
        sigma = edm.sample_sigma(batch_size * draws, self.generator).reshape(
            batch_size, draws
        )
        sigma = sigma.to(device=x0.device, dtype=torch.float32)
        noise = torch.randn(
            batch_size,
            draws,
            self._coefficient_count,
            generator=self.generator,
            device=x0.device,
            dtype=x0.dtype,
        )
        noisy = x0[:, None] + sigma[..., None] * noise
        denoised = denoise(trainer, noisy, sigma, memory)
        total = trajectory_loss(
            denoised,
            batch.future_positions,
            batch.future_mask,
            self.basis,
            sigma,
        )
        return BatchResult(DiffusionLoss(total), output=None)

    def monitor(
        self, progress: EpochProgress, result: BatchResult, batch: TargetInputs
    ) -> None:
        """Diffusion has no per-batch mode monitor."""

    def holdout(
        self, paths: list[Path], settings: BatchSettings, device: torch.device
    ) -> HoldoutScores:
        """Fixed-sigma denoising loss and sampled minADE on held-out targets."""
        level_count = len(HOLDOUT_SIGMAS)
        level_sums = torch.zeros(level_count, dtype=torch.float64)
        level_totals = 0
        ade_sum = 0.0
        fde_sum = 0.0
        ade_count = 0
        fde_count = 0
        scored_targets = 0
        sample_schedule = edm.karras_sigmas(self.settings.sampling_steps)

        self.network.eval()
        with torch.no_grad():
            target_index = 0
            for host_batch in pipeline.batches(paths, settings):
                batch = host_batch.each(
                    lambda array: array.to(device, non_blocking=True)
                )
                memory = encode_frozen(self.predictor, batch)
                batch_size = batch.future_positions.shape[0]
                per_level = _holdout_fixed_sigma_loss(
                    self, batch, target_index, memory, device
                )
                level_sums += per_level.double().cpu()
                level_totals += batch_size
                target_index += batch_size

                remaining = self.settings.sampled_targets - scored_targets
                if remaining <= 0:
                    continue
                take = min(batch_size, remaining)
                scored_batch = _HoldoutSample(batch, memory, take)
                sampled = _sample_target_modes(
                    self, scored_batch, device, sample_schedule
                )
                ade_sum += sampled.ade_sum
                fde_sum += sampled.fde_sum
                ade_count += sampled.ade_count
                fde_count += sampled.fde_count
                scored_targets += sampled.targets

        self.network.train()

        overall: Scalars = {}
        if level_totals:
            means = level_sums / level_totals
            for index, level in enumerate(HOLDOUT_SIGMAS):
                overall[f"holdout/loss_sigma_{level:.3f}"] = float(means[index])
            overall["holdout/loss_total"] = float(means.mean())
        else:
            for level in HOLDOUT_SIGMAS:
                overall[f"holdout/loss_sigma_{level:.3f}"] = float("nan")
            overall["holdout/loss_total"] = float("nan")

        overall["holdout/sampled_ade_80step"] = mean_or_nan(ade_sum, ade_count)
        overall["holdout/sampled_fde_80step"] = mean_or_nan(fde_sum, fde_count)
        overall["holdout/targets"] = float(scored_targets)
        return HoldoutScores(overall, {})
