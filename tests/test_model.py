"""Tests for the model: what a prediction may depend on, how steps become
paths, and the per-class output layers. The trajectory and confidence heads
share their hidden layer across object types, and a target only ever reads its
own type's output layers.
"""

import math

import numpy as np
import pytest
import torch
from builders import (
    future_targets,
    last_round,
    predictor,
    synthetic_inputs,
    two_lane_scene,
    unit_anchor_offsets_per_type,
)

from womd import layout, loss, model, views
from womd.views import TargetInputs
from womd_protos import map_pb2


def assert_same_predictions(first, second):
    """Equal up to the rounding of sums taken in another order."""
    assert torch.allclose(first.trajectories, second.trajectories, atol=1e-4)
    assert torch.allclose(
        first.confidence_logits, second.confidence_logits, atol=1e-5
    )


def randomise(layers):
    """Adds noise to every parameter of the given layers, in place."""
    with torch.no_grad():
        for parameter in layers.parameters():
            parameter.add_(torch.randn_like(parameter))


def changed_samples(before, after):
    """Which samples of the batch have any value that moved."""
    return (before != after).flatten(1).any(dim=1)


def test_each_object_type_has_its_own_linear_output_layers():
    decoder = predictor(11).mode_decoder
    for heads in (decoder.trajectory_heads, decoder.confidence_heads):
        assert len(heads) == layout.NUM_OBJECT_TYPES
        assert all(isinstance(head, torch.nn.Linear) for head in heads)


def test_output_shapes_are_unchanged():
    inputs = synthetic_inputs(samples=6, agents=3, chunks=4, dots=5)
    rounds = predictor(11)(inputs)
    assert len(rounds) == model.DECODER_ROUNDS
    for modes in rounds:
        path_shape = (6, 54, layout.FUTURE_STEPS, 2)
        assert modes.trajectories.shape == path_shape
        assert modes.log_standard_deviation.shape == path_shape
        assert modes.confidence_logits.shape == (6, 54)


@pytest.mark.parametrize(
    ("heads", "object_type", "moved", "unmoved"),
    [
        ("trajectory_heads", 1, "trajectories", "confidence_logits"),
        ("confidence_heads", 2, "confidence_logits", "trajectories"),
    ],
)
def test_head_of_one_type_moves_only_that_type(
    heads, object_type, moved, unmoved
):
    network = predictor(11)
    inputs = synthetic_inputs(samples=6, agents=3, chunks=4, dots=5)
    before = last_round(network, inputs)
    randomise(getattr(network.mode_decoder, heads)[object_type])
    after = last_round(network, inputs)
    types = model.predicted_type_index(inputs.agent_history[:, 0])
    changed = changed_samples(getattr(before, moved), getattr(after, moved))
    assert torch.equal(changed, types == object_type)
    assert torch.equal(getattr(before, unmoved), getattr(after, unmoved))


def test_shared_hidden_layers_move_every_type():
    network = predictor(11)
    inputs = synthetic_inputs(samples=6, agents=3, chunks=4, dots=5)
    before = last_round(network, inputs)
    randomise(network.mode_decoder.trajectory_hidden)
    randomise(network.mode_decoder.confidence_hidden)
    after = last_round(network, inputs)
    assert changed_samples(before.trajectories, after.trajectories).all()
    assert changed_samples(
        before.confidence_logits, after.confidence_logits
    ).all()


def with_empty_slots(array, count, fill):
    """The array with count more slots along dimension 1, holding fill."""
    shape = (array.shape[0], count, *array.shape[2:])
    empty = torch.full(shape, fill, dtype=array.dtype)
    return torch.cat([array, empty], dim=1)


def test_padded_slots_change_nothing():
    """Extra empty agent and chunk slots, and masked history steps and map
    dots, all holding NaN under their masks, must not move any prediction.
    """
    network = predictor(5)
    batch = synthetic_inputs(samples=3, agents=4, chunks=5, dots=8)
    seen = batch.agent_history_mask
    seen[:, 1:, :3] = False
    dots = batch.chunk_dot_mask
    dots[:, :, 6:] = False
    history = batch.agent_history.masked_fill(~seen[..., None], math.nan)
    rows = batch.chunk_rows.masked_fill(~dots[..., None], math.nan)
    lights = batch.chunk_signal_history
    padded = TargetInputs(
        agent_history=with_empty_slots(history, 3, math.nan),
        agent_history_mask=with_empty_slots(seen, 3, False),
        chunk_rows=with_empty_slots(rows, 4, math.nan),
        chunk_dot_mask=with_empty_slots(dots, 4, False),
        chunk_signal_history=with_empty_slots(lights, 4, math.nan),
    )
    assert_same_predictions(
        last_round(network, batch), last_round(network, padded)
    )


def test_input_order_does_not_change_predictions():
    """Other agents, map chunks and the dots inside each chunk are shuffled;
    trajectories must not move.
    """
    network = predictor(11)
    batch = synthetic_inputs(samples=2, agents=6, chunks=5, dots=16)
    batch.agent_history_mask[:, 5] = False
    # The target itself stays first.
    agents = torch.cat([torch.tensor([0]), 1 + torch.randperm(5)])
    chunks = torch.randperm(5)
    dots = torch.randperm(16)
    shuffled = TargetInputs(
        agent_history=batch.agent_history[:, agents],
        agent_history_mask=batch.agent_history_mask[:, agents],
        chunk_rows=batch.chunk_rows[:, chunks][:, :, dots],
        chunk_dot_mask=batch.chunk_dot_mask[:, chunks][:, :, dots],
        chunk_signal_history=batch.chunk_signal_history[:, chunks],
    )
    assert_same_predictions(
        last_round(network, batch), last_round(network, shuffled)
    )


def test_lane_chunks_carry_their_light():
    """The chunk of a signalled lane carries that lane's light history, the
    other lane's chunk carries none, and the prediction depends on it.
    """
    light = np.zeros(layout.SIGNAL_HISTORY_SHAPE, dtype=np.float32)
    light[:8, map_pb2.TrafficSignalLaneState.LANE_STATE_STOP] = 1.0
    light[8:, map_pb2.TrafficSignalLaneState.LANE_STATE_GO] = 1.0
    inputs = views.scene_inputs(two_lane_scene(3, light), np.array([0]))
    (lit_chunk,) = [
        chunk for chunk in inputs.chunk_signal_history[0] if chunk.any()
    ]
    assert np.array_equal(lit_chunk, light)

    network = predictor(47)
    batch = inputs.each(torch.from_numpy)
    dark = batch._replace(
        chunk_signal_history=torch.zeros_like(batch.chunk_signal_history)
    )
    lit_paths = last_round(network, batch).trajectories
    dark_paths = last_round(network, dark).trajectories
    assert not torch.allclose(lit_paths, dark_paths)


def test_target_prediction_ignores_batch_company():
    """A target predicted alone must equal the same target batched beside other
    targets from another scene.
    """
    network = predictor(53)
    scene = two_lane_scene(3)
    alone = views.scene_inputs(scene, np.array([1]))
    other_scene = views.scene_inputs(two_lane_scene(2), np.array([0]))
    both_targets = views.scene_inputs(scene, np.array([0, 1]))
    together = TargetInputs(
        *map(np.concatenate, zip(other_scene, both_targets, strict=True))
    )
    paths_alone, paths_together = (
        last_round(network, inputs.each(torch.from_numpy)).trajectories
        for inputs in (alone, together)
    )
    assert torch.allclose(paths_alone[0], paths_together[2], atol=1e-4)


def test_zero_head_output_lands_on_the_anchor():
    """With a zero head a mode ends at its anchor, and the loss assigns by that
    same anchor.
    """
    reach = torch.tensor([40.0, 24.0, 12.0])[:, None, None]
    anchors = unit_anchor_offsets_per_type() * reach
    network = predictor(37, anchors)
    with torch.no_grad():
        for parameter in network.mode_decoder.trajectory_heads.parameters():
            parameter.zero_()
    # One sample per object type, in type order, as the anchors are.
    predicted = last_round(
        network, synthetic_inputs(samples=3, agents=2, chunks=2, dots=10)
    )
    endpoints = predicted.trajectories[:, :, -1]
    assert torch.allclose(endpoints, anchors, atol=1e-4)
    assert torch.allclose(predicted.anchors, anchors)

    ramp = torch.arange(1, layout.FUTURE_STEPS + 1) / layout.FUTURE_STEPS
    straight_futures = anchors[0][:, None] * ramp[:, None]
    assigned = loss.anchor_assigned_mode(
        anchors[0].expand(model.QUERY_COUNT, -1, -1),
        future_targets(straight_futures),
    )
    assert torch.equal(assigned, torch.arange(model.QUERY_COUNT))


def test_no_step_uncertainty_starts_saturated():
    """Untrained modes must also start out distinct from one another."""
    network = predictor(97)
    predicted = last_round(
        network, synthetic_inputs(samples=3, agents=2, chunks=2, dots=10)
    )
    assert predicted.trajectories.isfinite().all()
    assert predicted.confidence_logits.isfinite().all()
    log_sigma = predicted.log_standard_deviation
    assert not (log_sigma == model.MINIMUM_LOG_STANDARD_DEVIATION).any()
    assert not (log_sigma == model.MAXIMUM_LOG_STANDARD_DEVIATION).any()
    for endpoints in predicted.trajectories[:, :, -1]:
        assert torch.pdist(endpoints).min() > 1e-4


def test_anchors_are_frozen_buffers():
    """They take no gradient and are saved inside the checkpoint."""
    network = predictor(0)
    assert "mode_decoder.unit_anchors" not in dict(network.named_parameters())
    assert "mode_decoder.unit_anchors" in network.state_dict()
    assert not network.mode_decoder.unit_anchors.requires_grad


def test_step_head_walks_a_line_or_an_arc():
    """Constant steps walk a straight line; steps that rotate walk an arc."""
    decoder = model.ModeDecoder(unit_anchor_offsets_per_type() * 0.0).eval()
    memory = model.Memory(
        torch.randn(1, 5, model.HIDDEN_DIM), torch.ones(1, 5, dtype=torch.bool)
    )
    vehicle = torch.zeros(1, dtype=torch.long)
    # type_index is 0, so only the first type's head is read.
    head = decoder.trajectory_heads[0]
    steps = layout.FUTURE_STEPS

    def walked(step_vectors):
        """The path when the head's bias alone sets every step."""
        head.weight.zero_()
        head.bias.zero_()
        head.bias.view(2, steps, 2)[0] = step_vectors
        return decoder(memory, vehicle)[-1].trajectories[0, 0]

    angles = 0.02 * torch.arange(steps)
    rotating = 0.5 * torch.stack([angles.cos(), angles.sin()], dim=-1)
    with torch.no_grad():
        straight = walked(torch.tensor([0.5, 0.0]))
        arc = walked(rotating)
    expected = torch.arange(1, steps + 1)[:, None] * torch.tensor([0.5, 0.0])
    assert torch.allclose(straight, expected, atol=1e-5)
    moves = arc.diff(dim=0)
    lengths = moves.norm(dim=-1)
    assert torch.allclose(lengths, torch.full_like(lengths, 0.5), atol=1e-5)
    turning = torch.atan2(moves[:, 1], moves[:, 0]).diff()
    assert torch.allclose(turning, torch.full_like(turning, 0.02), atol=1e-5)
