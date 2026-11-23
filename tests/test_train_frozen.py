"""Guardrail for the training-task refactor (D03a): MotionNet training on two
staged scenes must reproduce, bit for bit, the scalars train.py gave before
the refactor (frozen in tests/fixtures/train_frozen.json at diffusion-s1
6d16dd9). One epoch on CPU with no workers, then the held-out pass.
"""

import json
import math
from pathlib import Path

import torch
from test_train import ANCHOR_FILE, staged_copy, training_run

import train

FROZEN = Path(__file__).parent / "fixtures" / "train_frozen.json"


def frozen_run_scalars(tmp_path: Path) -> dict[str, dict[str, float]]:
    """Epoch and held-out scalars of one seeded epoch on scenes 0-1, held
    out on scenes 2-3."""
    torch.manual_seed(0)
    staged = staged_copy(tmp_path / "staged", 0, 2)
    holdout = staged_copy(tmp_path / "holdout", 2, 2)
    run = training_run(
        staged,
        tmp_path / "checkpoint.pt",
        ANCHOR_FILE,
        "--holdout-directory",
        str(holdout),
    )
    batches = train.pipeline.batches(run.paths, run.batch_settings(0))
    epoch = run.train_epoch(batches, 0)
    holdout_scalars, _ = run.evaluate_holdout()
    return {
        "epoch": deterministic(epoch),
        "holdout": deterministic(holdout_scalars),
    }


def deterministic(scalars: dict) -> dict[str, float | str]:
    """The scalars without wall-clock timings, with NaN written as "nan" so
    that equal runs compare equal."""
    return {
        name: "nan" if math.isnan(float(value)) else float(value)
        for name, value in scalars.items()
        if not name.endswith("seconds")
    }


def test_motionnet_training_is_unchanged(tmp_path):
    """Every frozen scalar is reproduced exactly."""
    assert frozen_run_scalars(tmp_path) == json.loads(FROZEN.read_text())
