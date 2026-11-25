"""Per-class output layers: the trajectory and confidence heads share their
hidden layer across object types, and each type has its own output layer. A
target only ever reads its own type's output layers.
"""

import reference_implementations
import torch
from test_invariants import SyntheticSize, synthetic_inputs

from womd import layout, model


def predictor():
    torch.manual_seed(11)
    anchors = reference_implementations.unit_anchor_offsets_per_type()
    return model.MotionPredictor(anchors).eval()


def batch():
    # synthetic_inputs gives sample i the object type i % NUM_OBJECT_TYPES.
    size = SyntheticSize(samples=6, agents=3, polylines=4, dots_per_polyline=5)
    return synthetic_inputs(size)


def final_round(network, inputs):
    with torch.no_grad():
        return network(inputs)[-1]


def sample_types(inputs):
    return model.predicted_type_index(inputs.agent_history[:, 0])


def test_one_head_pair_per_object_type():
    decoder = predictor().mode_decoder
    assert len(decoder.trajectory_heads) == layout.NUM_OBJECT_TYPES
    assert len(decoder.confidence_heads) == layout.NUM_OBJECT_TYPES


def test_output_shapes_are_unchanged():
    inputs = batch()
    rounds = predictor()(inputs)
    assert len(rounds) == model.DECODER_ROUNDS
    for modes in rounds:
        samples = inputs.agent_history.shape[0]
        steps = layout.FUTURE_STEPS
        assert modes.trajectories.shape == (samples, 54, steps, 2)
        assert modes.log_standard_deviation.shape == (samples, 54, steps, 2)
        assert modes.confidence_logits.shape == (samples, 54)


def perturbed(network, heads_name, object_type):
    heads = getattr(network.mode_decoder, heads_name)
    with torch.no_grad():
        for parameter in heads[object_type].parameters():
            parameter.add_(torch.randn_like(parameter))
    return network


def test_trajectory_head_of_one_type_moves_only_that_type():
    inputs = batch()
    types = sample_types(inputs)
    network = predictor()
    before = final_round(network, inputs)
    after = final_round(perturbed(network, "trajectory_heads", 1), inputs)
    changed = (before.trajectories != after.trajectories).flatten(1).any(1)
    assert torch.equal(changed, types == 1)
    assert torch.equal(before.confidence_logits, after.confidence_logits)


def test_confidence_head_of_one_type_moves_only_that_type():
    inputs = batch()
    types = sample_types(inputs)
    network = predictor()
    before = final_round(network, inputs)
    after = final_round(perturbed(network, "confidence_heads", 2), inputs)
    changed = (before.confidence_logits != after.confidence_logits).any(1)
    assert torch.equal(changed, types == 2)
    assert torch.equal(before.trajectories, after.trajectories)


def test_shared_hidden_layers_move_every_type():
    inputs = batch()
    network = predictor()
    before = final_round(network, inputs)
    with torch.no_grad():
        decoder = network.mode_decoder
        for hidden in (decoder.trajectory_hidden, decoder.confidence_hidden):
            for parameter in hidden.parameters():
                parameter.add_(torch.randn_like(parameter))
    after = final_round(network, inputs)
    moved = (before.trajectories != after.trajectories).flatten(1).any(1)
    assert bool(moved.all())
    assert bool(
        (before.confidence_logits != after.confidence_logits).any(1).all()
    )


def test_output_layers_are_single_linear_layers():
    decoder = predictor().mode_decoder
    for heads in (decoder.trajectory_heads, decoder.confidence_heads):
        assert all(isinstance(head, torch.nn.Linear) for head in heads)
