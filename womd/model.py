"""The network. Everything a predicted agent sees arrives in its own frame
(womd/views.py): each agent's history and each map chunk become one token, a
transformer encoder relates the tokens, and 54 anchor queries decode one
future each through a transformer decoder.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from womd import layout
from womd.views import TargetInputs

# Tokens, queries and attention layers share one width.
HIDDEN_DIM = 256
FEEDFORWARD_DIM = 4 * HIDDEN_DIM
ATTENTION_HEAD_COUNT = 4
SCENE_ATTENTION_ROUNDS = 6
DECODER_ROUNDS = 6

# One future per anchor; womd/pruning.py keeps the 6 that Waymo scores.
QUERY_COUNT = 54
# A chunk's dots are read from its centre in units of half its length.
CHUNK_HALF_LENGTH_METRES = (
    layout.MAP_CHUNK_DOTS * layout.MAP_POINT_SPACING_METRES / 2
)
# 0.2 m to 148 m. Without a floor the likelihood rewards ever-narrower
# Gaussians.
MINIMUM_LOG_STANDARD_DEVIATION = -1.609
MAXIMUM_LOG_STANDARD_DEVIATION = 5.0

# What each input column is divided by before it enters the network.
AGENT_SCALES = (
    (layout.AGENT_POSITION, layout.DISTANCE_NORMALISER_METRES),
    (layout.AGENT_VELOCITY, layout.VELOCITY_NORMALISER_METRES_PER_SECOND),
    (layout.AGENT_DIMENSIONS, layout.DIMENSION_NORMALISER_METRES),
)
MAP_SCALES = (
    (layout.MAP_POSITION, CHUNK_HALF_LENGTH_METRES),
    (layout.MAP_SPEED_LIMIT, layout.SPEED_LIMIT_NORMALISER_MILES_PER_HOUR),
    (layout.MAP_STOP_POINT, layout.DISTANCE_NORMALISER_METRES),
)

TRANSFORMER_LAYER_SETTINGS = {
    "d_model": HIDDEN_DIM,
    "nhead": ATTENTION_HEAD_COUNT,
    "dim_feedforward": FEEDFORWARD_DIM,
    "dropout": 0.0,
    "activation": "relu",
    "batch_first": True,
    "norm_first": True,
}


class ModePredictions(NamedTuple):
    """What the decoder predicts for each anchor, in metres."""

    trajectories: Tensor  # (batch, 54, 80, 2)
    log_standard_deviation: Tensor  # (batch, 54, 80, 2)
    confidence_logits: Tensor  # (batch, 54)
    anchors: Tensor  # (batch, 54, 2)


RoundPredictions = list[ModePredictions]


class Memory(NamedTuple):
    """Encoded scene tokens for each target and a mask of which are real."""

    tokens: Tensor  # (targets, 48 + 256, hidden)
    present: Tensor  # (targets, 48 + 256)


def column_divisors(width: int, scales: tuple) -> Tensor:
    """One divisor per input column, 1 for every column not in scales."""
    divisors = torch.ones(width)
    for columns, scale in scales:
        divisors[columns] = scale
    return divisors


def zero_where_absent(values: Tensor, present: Tensor) -> Tensor:
    """Replaces absent entries; multiplying by zero would keep a NaN."""
    return torch.where(present, values, torch.zeros_like(values))


def two_layer_mlp(input_width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_width, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
    )


def predicted_type_index(history: Tensor) -> Tensor:
    """Object type index from the one-hot at the current history step."""
    type_one_hot = history[:, layout.CURRENT_STEP_INDEX, layout.AGENT_TYPE]
    return type_one_hot[:, : layout.NUM_OBJECT_TYPES].argmax(dim=-1)


def agent_reachable_distance(history: Tensor) -> Tensor:
    """How far an agent could travel in 8 s at constant maximum acceleration
    from its current speed, v T + a T^2 / 2.
    """
    speed = history[:, layout.CURRENT_STEP_INDEX, layout.AGENT_VELOCITY].norm(
        dim=-1
    )
    horizon = layout.FUTURE_HORIZON_SECONDS
    acceleration = layout.MAXIMUM_ACCELERATION_METRES_PER_SECOND_SQUARED
    return speed * horizon + 0.5 * acceleration * horizon**2


def anchor_lines(anchors: Tensor) -> Tensor:
    """Each anchor endpoint (..., 2) as a constant-speed straight line from
    the agent (..., 80, 2). The decoder adds its offsets to these lines and
    the loss assigns each future to the nearest, so both use this rule.
    """
    steps = torch.arange(1, layout.FUTURE_STEPS + 1, device=anchors.device)
    ramp = steps.to(anchors.dtype) / layout.FUTURE_STEPS
    return anchors[..., None, :] * ramp[:, None]


def own_type_output(
    heads: nn.ModuleList, hidden: Tensor, type_index: Tensor
) -> Tensor:
    """Each sample's output from the head of its own object type."""
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    stacked = torch.stack([head(hidden) for head in heads])
    return stacked[type_index, rows]


class ModeDecoder(nn.Module):
    """Decodes one future and one confidence per anchor from the encoded
    scene. A query is an embedding of its anchor alone, so mode k always
    belongs to anchor k.
    """

    def __init__(self, unit_anchors: Tensor) -> None:
        super().__init__()
        expected_shape = (layout.NUM_OBJECT_TYPES, QUERY_COUNT, 2)
        if unit_anchors.shape != expected_shape:
            raise ValueError(
                f"unit_anchors has shape {tuple(unit_anchors.shape)},"
                f" not {expected_shape}"
            )
        # Endpoints in metres; the name is fixed for saved checkpoints.
        self.register_buffer(
            "unit_anchors", unit_anchors.detach().clone().float()
        )
        self.anchor_query = two_layer_mlp(2)
        self.scene_norm = nn.LayerNorm(HIDDEN_DIM)
        self.rounds = nn.ModuleList(
            nn.TransformerDecoderLayer(**TRANSFORMER_LAYER_SETTINGS)
            for _ in range(DECODER_ROUNDS)
        )
        self.head_norm = nn.LayerNorm(HIDDEN_DIM)
        # Every type shares the hidden layers and has its own output layer, so
        # a rare type (cyclists are about 2%) reuses what the others train.
        self.trajectory_hidden = nn.Sequential(
            nn.Linear(HIDDEN_DIM, FEEDFORWARD_DIM), nn.ReLU()
        )
        self.confidence_hidden = nn.Sequential(
            nn.Linear(HIDDEN_DIM, FEEDFORWARD_DIM), nn.ReLU()
        )
        # Per future step, an x, y offset and an x, y log sigma.
        self.trajectory_heads = nn.ModuleList(
            nn.Linear(FEEDFORWARD_DIM, 2 * layout.FUTURE_STEPS * 2)
            for _ in range(layout.NUM_OBJECT_TYPES)
        )
        # No bias: one shared by all modes cancels in the softmax.
        self.confidence_heads = nn.ModuleList(
            nn.Linear(FEEDFORWARD_DIM, 1, bias=False)
            for _ in range(layout.NUM_OBJECT_TYPES)
        )

    def decode(
        self,
        queries: Tensor,
        anchors: Tensor,
        lines: Tensor,
        type_index: Tensor,
    ) -> ModePredictions:
        """Reads one round's queries. A path is its anchor's straight line
        plus the running sum of the predicted per-step offsets.
        """
        queries = self.head_norm(queries)
        steps = own_type_output(
            self.trajectory_heads, self.trajectory_hidden(queries), type_index
        )
        # Cast up so the running sum is float32 even under mixed precision.
        steps = steps.float().unflatten(-1, (2, layout.FUTURE_STEPS, 2))
        offsets, log_sigma = steps.unbind(dim=2)
        trajectories = offsets.cumsum(dim=-2) + lines
        log_sigma = log_sigma.clamp(
            MINIMUM_LOG_STANDARD_DEVIATION, MAXIMUM_LOG_STANDARD_DEVIATION
        )
        logits = own_type_output(
            self.confidence_heads, self.confidence_hidden(queries), type_index
        )
        return ModePredictions(
            trajectories, log_sigma, logits.squeeze(-1), anchors
        )

    def forward(self, memory: Memory, type_index: Tensor) -> RoundPredictions:
        """Every round's modes; the last round is the model's answer, and
        training asks every round for a usable one.
        """
        anchors = self.unit_anchors[type_index]
        lines = anchor_lines(anchors)
        scaled_anchors = anchors / layout.DISTANCE_NORMALISER_METRES
        queries = self.anchor_query(scaled_anchors)
        normed_tokens = self.scene_norm(memory.tokens)
        padding = ~memory.present
        per_round = []
        for decoder_round in self.rounds:
            queries = decoder_round(
                queries, normed_tokens, memory_key_padding_mask=padding
            )
            per_round.append(self.decode(queries, anchors, lines, type_index))
        return per_round


class MotionPredictor(nn.Module):
    """The whole network: agents and map chunks become tokens, the encoder
    relates them and the decoder predicts from them.
    """

    def __init__(self, unit_anchors: Tensor) -> None:
        super().__init__()
        agent_divisors = column_divisors(layout.AGENT_FEATURE_DIM, AGENT_SCALES)
        self.register_buffer("agent_divisors", agent_divisors)
        map_divisors = column_divisors(layout.MAP_FEATURE_DIM, MAP_SCALES)
        self.register_buffer("map_divisors", map_divisors)
        crossing_codes = layout.NUM_BOUNDARY_CROSSING_CODES
        self.register_buffer("crossing_code_rows", torch.eye(crossing_codes))
        step_width = layout.AGENT_FEATURE_DIM + 1
        self.agent_network = two_layer_mlp(layout.HISTORY_STEPS * step_width)
        plain_columns = layout.MAP_LEFT_BOUNDARY_CROSSING
        self.dot_network = two_layer_mlp(plain_columns + 2 * crossing_codes)
        self.chunk_pose_projection = nn.Linear(4, HIDDEN_DIM)
        signal_width = layout.POLYLINE_SIGNAL_DIM
        self.signal_projection = nn.Linear(signal_width, HIDDEN_DIM, bias=False)
        layer = nn.TransformerEncoderLayer(**TRANSFORMER_LAYER_SETTINGS)
        self.encoder = nn.TransformerEncoder(
            layer, SCENE_ATTENTION_ROUNDS, enable_nested_tensor=False
        )
        self.mode_decoder = ModeDecoder(unit_anchors)

    def agent_tokens(self, inputs: TargetInputs) -> Tensor:
        """One token per agent slot, from its 11 history steps and a flag
        per step saying whether it was observed.
        """
        observed = inputs.agent_history_mask.unsqueeze(-1)
        history = zero_where_absent(inputs.agent_history, observed)
        scaled = history / self.agent_divisors
        with_validity = torch.cat([scaled, observed.to(scaled.dtype)], dim=-1)
        return self.agent_network(with_validity.flatten(start_dim=-2))

    def dot_tokens(self, map_rows: Tensor) -> Tensor:
        """One token per map dot. The two crossing codes are categories, not
        quantities, so each becomes a one-hot.
        """
        crossing = layout.MAP_LEFT_BOUNDARY_CROSSING
        scaled = map_rows / self.map_divisors
        plain = scaled[..., :crossing]
        crossing_codes = map_rows[..., crossing:].long()
        one_hot = self.crossing_code_rows[crossing_codes].flatten(start_dim=-2)
        features = torch.cat([plain, one_hot.to(scaled.dtype)], dim=-1)
        return self.dot_network(features)

    def chunk_tokens(self, inputs: TargetInputs) -> tuple[Tensor, Tensor]:
        """One token per map chunk and whether the chunk has any dot. A token
        is its dots relative to their centre, max-pooled, plus the centre,
        the mean direction and the lane's light history.
        """
        dot_mask = inputs.chunk_dot_mask
        rows = zero_where_absent(inputs.chunk_rows, dot_mask.unsqueeze(-1))
        present = dot_mask.any(dim=-1)
        signal_history = zero_where_absent(
            inputs.chunk_signal_history, present[..., None, None]
        )
        is_dot = dot_mask.unsqueeze(-1).to(rows.dtype)
        dot_count = is_dot.sum(dim=-2).clamp_min(1.0)
        positions = rows[..., layout.MAP_POSITION]
        directions = rows[..., layout.MAP_DIRECTION]
        centre = (positions * is_dot).sum(dim=-2) / dot_count
        mean_direction = (directions * is_dot).sum(dim=-2) / dot_count
        local = positions - centre.unsqueeze(-2)
        local_rows = torch.cat([local, rows[..., 2:]], dim=-1)

        dots = self.dot_tokens(local_rows)
        dots = dots.masked_fill(~dot_mask.unsqueeze(-1), float("-inf"))
        pooled = dots.max(dim=-2).values
        pooled = pooled.masked_fill(~present.unsqueeze(-1), 0.0)
        scaled_centre = centre / layout.DISTANCE_NORMALISER_METRES
        pose = torch.cat([scaled_centre, mean_direction], dim=-1)
        signals = signal_history.flatten(start_dim=-2)
        tokens = pooled + self.chunk_pose_projection(pose)
        return tokens + self.signal_projection(signals), present

    def encode(self, inputs: TargetInputs) -> Memory:
        """The agent and chunk tokens after self-attention."""
        agent_tokens = self.agent_tokens(inputs)
        agent_present = inputs.agent_history_mask.any(dim=-1)
        chunk_tokens, chunk_present = self.chunk_tokens(inputs)
        tokens = torch.cat([agent_tokens, chunk_tokens], dim=1)
        present = torch.cat([agent_present, chunk_present], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~present)
        return Memory(encoded, present)

    def forward(self, inputs: TargetInputs) -> RoundPredictions:
        """Every decoder round's modes, from the anchors of each target's own
        type (agent slot 0 is the target).
        """
        type_index = predicted_type_index(inputs.agent_history[:, 0])
        return self.mode_decoder(self.encode(inputs), type_index)


# ------------------------------------------------------------------
# DATA FLOW for B predicted agents, hidden width 256, all in each
# agent's own frame (womd/views.py)
#
#   48 agent histories --MLP over 11 steps-->     48 tokens  \
#                                                              > (B, 304, 256)
#   256 map chunks --MLP per dot, max-pool,                  /
#                    + centre, direction, lights--> 256 tokens
#                          |
#            6 x pre-norm self-attention layer
#                          |
#   54 queries, each an MLP of its anchor endpoint
#                          |
#            6 x [ self-attention over the 54 modes,
#                  cross-attention to the tokens,
#                  feedforward ]
#                          |
#            +-------------+--------------+
#            |                            |
#     trajectory head              confidence head
#     offsets and log sigma,       logits (B, 54)
#     (B, 54, 80, 2) each
#            |
#     path = the anchor's straight line + running sum of offsets
# ------------------------------------------------------------------
