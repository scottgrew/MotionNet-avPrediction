"""Tests for what checkpoint and anchor loading refuse."""

import pytest
import torch
from builders import predictor, write_anchor_file

from womd import checkpoint, layout, model


def test_checkpoint_round_trips(tmp_path):
    """A checkpoint with a tampered version is rejected."""
    path = tmp_path / "checkpoint.pt"
    weight = torch.randn(1, 1)
    state = {
        "model_state": {"weight": weight},
        "code_version": layout.STAGING_CODE_VERSION,
    }
    torch.save(state, path)
    reloaded = checkpoint.load_checkpoint(path)
    assert reloaded["code_version"] == layout.STAGING_CODE_VERSION
    assert torch.equal(reloaded["model_state"]["weight"], weight)

    torch.save(state | {"code_version": "not-a-real-version"}, path)
    with pytest.raises(ValueError):
        checkpoint.load_checkpoint(path)


def test_anchor_file_from_an_older_fit_is_refused(tmp_path):
    """The staging code version cannot tell anchor fits apart, so an anchor
    file also carries the fit version; one without it is refused.
    """
    current = write_anchor_file(
        tmp_path / "current.npz", anchor_fit=layout.ANCHOR_FIT_VERSION
    )
    anchor_shape = (layout.NUM_OBJECT_TYPES, model.QUERY_COUNT, 2)
    assert checkpoint.load_anchor_file(current).shape == anchor_shape
    older = write_anchor_file(tmp_path / "older.npz")
    with pytest.raises(ValueError, match=layout.ANCHOR_FIT_VERSION):
        checkpoint.load_anchor_file(older)


def test_checkpoint_of_another_design_is_refused(tmp_path):
    """Weights from a different model design must be refused by name."""
    model_state = predictor(0).state_dict()
    renamed = {f"old.{name}": value for name, value in model_state.items()}
    renamed[checkpoint.ANCHORS_KEY] = model_state[checkpoint.ANCHORS_KEY]
    path = tmp_path / "other_design.pt"
    stored = {
        "code_version": layout.STAGING_CODE_VERSION,
        "model_state": renamed,
    }
    torch.save(stored, path)
    with pytest.raises(ValueError, match="different model design"):
        checkpoint.load_predictor(path)
