"""Tests for fitting the anchors."""

import numpy as np
import torch
from builders import two_lane_scene, unit_anchor_offsets

import fit_anchors
from womd import formats, layout, model


def test_anchor_fitting_recovers_separated_clusters():
    """No anchor may be left without endpoints."""
    generator = np.random.default_rng(17)
    jitter = generator.uniform(-0.08, 0.08, (model.QUERY_COUNT, 2))
    spread = generator.normal(0.0, 0.005, (model.QUERY_COUNT, 50, 2))
    centres = unit_anchor_offsets() * 10.0 + torch.tensor(jitter).float()
    endpoints = centres[:, None] + torch.tensor(spread).float()

    fitted, counts = fit_anchors.fit_type("vehicle", endpoints.reshape(-1, 2))

    assert fitted.shape == (model.QUERY_COUNT, 2)
    nearest = torch.cdist(fitted, centres).argmin(dim=1)
    assert sorted(nearest.tolist()) == list(range(model.QUERY_COUNT))
    assert torch.allclose(fitted, centres[nearest], atol=0.01)
    assert int(counts.min()) > 0


def test_anchor_endpoints_are_eight_second_positions(tmp_path):
    """A track that ends before 8 s gives no endpoint, since an anchor is
    where the agent is at 8 s; one that runs the full horizon gives its
    position at the last step.
    """
    scenario = two_lane_scene(2)
    # Both vehicles drive along x at 10 m/s, one metre per step.
    rows = scenario.track_rows
    rows[..., layout.AGENT_TYPE.start] = 1.0
    rows[..., layout.AGENT_POSITION.start] = np.arange(layout.TOTAL_STEPS)
    rows[..., layout.AGENT_VELOCITY.start] = 10.0
    scenario.track_valid[1, 50:] = False
    path = tmp_path / "scene.npz"
    stamp = formats.artifact_provenance("test", "endpoint test")
    scenario._replace(provenance=stamp).save(path)

    endpoints, type_index = fit_anchors.reachable_endpoints([path])

    eight_seconds = float(layout.FUTURE_STEPS)
    assert torch.allclose(endpoints, torch.tensor([[eight_seconds, 0.0]]))
    assert type_index.tolist() == [0]
