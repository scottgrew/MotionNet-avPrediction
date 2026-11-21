"""Transformer denoiser F in EDM's D = c_skip x + c_out F, cross-attending to
a frozen MotionNet scene encoding."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from womd import edm
from womd.diffusion_loss import SIGMA_DATA
from womd.model import (
    ATTENTION_HEAD_COUNT,
    FEEDFORWARD_DIM,
    HIDDEN_DIM,
    Memory,
    MotionPredictor,
    two_layer_mlp,
)
from womd.views import TargetInputs


def _sinusoidal_embedding(values: Tensor, width: int = 128) -> Tensor:
    """width sinusoidal features of scalar noise levels, shape (..., width)."""
    half = width // 2
    log_span = math.log(10_000.0) / max(half - 1, 1)
    ramp = torch.arange(half, device=values.device, dtype=values.dtype)
    frequencies = torch.exp(-log_span * ramp)
    angles = values.unsqueeze(-1) * frequencies
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention from sample queries to the scene, then a
    feedforward; no self-attention, so samples never see each other."""

    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN_DIM)
        self.attn = nn.MultiheadAttention(
            HIDDEN_DIM, ATTENTION_HEAD_COUNT, dropout=0.0, batch_first=True
        )
        self.norm2 = nn.LayerNorm(HIDDEN_DIM)
        self.feedforward = nn.Sequential(
            nn.Linear(HIDDEN_DIM, FEEDFORWARD_DIM),
            nn.ReLU(),
            nn.Linear(FEEDFORWARD_DIM, HIDDEN_DIM),
        )

    def forward(self, query: Tensor, scene: Tensor, padding: Tensor) -> Tensor:
        attended, _ = self.attn(
            self.norm1(query), scene, scene, key_padding_mask=padding
        )
        query = query + attended
        return query + self.feedforward(self.norm2(query))


class TrajectoryDenoiser(nn.Module):
    """F in EDM's D = c_skip x + c_out F(c_in x, c_noise): one query token per
    sample, built from the scaled noisy coefficients and the noise level,
    cross-attending to the target's encoded scene."""

    def __init__(self, coefficient_count: int, layers: int = 4) -> None:
        super().__init__()
        self.coeff_projection = nn.Linear(coefficient_count, HIDDEN_DIM)
        self.noise_embedding = two_layer_mlp(128)
        self.scene_norm = nn.LayerNorm(HIDDEN_DIM)
        self.layers = nn.ModuleList(
            CrossAttentionBlock() for _ in range(layers)
        )
        self.head_norm = nn.LayerNorm(HIDDEN_DIM)
        self.head = nn.Linear(HIDDEN_DIM, coefficient_count)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, scaled: Tensor, noise_level: Tensor, memory: Memory
    ) -> Tensor:
        query = self.coeff_projection(scaled) + self.noise_embedding(
            _sinusoidal_embedding(noise_level)
        )
        scene = self.scene_norm(memory.tokens)
        padding = ~memory.present
        for block in self.layers:
            query = block(query, scene, padding)
        return self.head(self.head_norm(query))


def encode_frozen(predictor: MotionPredictor, inputs: TargetInputs) -> Memory:
    """Encode inputs under no_grad in eval mode; predictor grads stay off."""
    with torch.no_grad():
        was_training = predictor.training
        predictor.eval()
        try:
            memory = predictor.encode(inputs)
        finally:
            if was_training:
                predictor.train()
    return memory


def denoise(
    denoiser: TrajectoryDenoiser, x: Tensor, sigma: Tensor, memory: Memory
) -> Tensor:
    """D(x; sigma) through edm.denoiser_from_network."""
    preconditioning = edm.coefficients(sigma, SIGMA_DATA)
    scaled = preconditioning.c_in.unsqueeze(-1) * x
    network_output = denoiser(scaled, preconditioning.c_noise, memory)
    return edm.denoiser_from_network(network_output, x, sigma, SIGMA_DATA)
