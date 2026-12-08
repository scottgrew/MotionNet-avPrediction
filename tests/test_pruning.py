"""Tests for pruning 54 modes to 6 and for the confidences they carry."""

import pytest
import torch
from reference_implementations import prune_modes_single_sample

from womd import layout, model, pruning


def test_batched_pruning_matches_the_loop():
    """The plain single-sample loop is the reference."""
    torch.manual_seed(7)
    spread = 0.5 * pruning.PRUNE_DISTANCE_METRES
    path_shape = (model.QUERY_COUNT, layout.FUTURE_STEPS, 2)
    trajectories = spread * torch.randn(2, *path_shape)
    logits = torch.randn(2, model.QUERY_COUNT)
    trajectories[1] = trajectories[1, :1]

    pruned = pruning.prune_modes(trajectories, logits)
    most_confident = logits.topk(layout.NUM_PREDICTED_MODES).values
    # The first sample keeps 5 modes that end apart and fills its last slot
    # with a dropped one; the second's modes all end together, so one is kept
    # and the next most confident fill the rest.
    assert not torch.equal(pruned.confidence_logits[0], most_confident[0])
    assert torch.equal(pruned.confidence_logits[1], most_confident[1])
    for sample in range(2):
        kept_paths, kept_logits = prune_modes_single_sample(
            trajectories[sample], logits[sample]
        )
        assert torch.equal(kept_paths, pruned.trajectories[sample])
        assert torch.equal(kept_logits, pruned.confidence_logits[sample])


def test_pruning_conserves_probability_mass():
    """A dropped duplicate's share goes to the mode kept in its place."""
    trajectories = torch.zeros(1, model.QUERY_COUNT, layout.FUTURE_STEPS, 2)
    trajectories[0, :, -1, 0] = 10.0 * torch.arange(model.QUERY_COUNT)
    trajectories[0, 1, -1, 0] = 0.5
    logits = torch.zeros(1, model.QUERY_COUNT)
    logits[0, :2] = torch.tensor([3.0, 2.0])

    kept = pruning.prune_modes(trajectories, logits).trajectories
    (confidences,) = pruning.kept_confidences(trajectories, logits, kept)

    kept_ends = kept[0, :, -1, 0]
    assert kept_ends[0] == 0.0
    assert not (kept_ends == 0.5).any()
    merged = float(torch.softmax(logits, dim=-1)[0, :2].sum())
    assert float(confidences[0]) == pytest.approx(merged, rel=1e-6)
    assert float(confidences[1:].sum()) == pytest.approx(1 - merged, rel=1e-5)
    assert float(confidences.sum()) == pytest.approx(1.0, rel=1e-6)


def test_pruning_fills_six_slots_from_three_modes():
    """With fewer modes than slots, the kept modes match the plain loop and the
    backfilled slots carry no confidence.
    """
    endpoints = torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    ramp = torch.linspace(0.0, 1.0, layout.FUTURE_STEPS)[:, None]
    trajectories = (endpoints[:, None] * ramp)[None]
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    pruned = pruning.prune_modes(trajectories, logits)
    kept_paths, kept_logits = prune_modes_single_sample(
        trajectories[0], logits[0]
    )
    assert torch.equal(pruned.trajectories[0, :3], kept_paths)
    assert torch.equal(pruned.confidence_logits[0, :3], kept_logits)
    submitted = pruning.submitted_modes(trajectories, logits)
    assert torch.allclose(submitted.confidences.sum(dim=-1), torch.ones(1))
    assert torch.all(submitted.confidences[0, 3:] == 0.0)
