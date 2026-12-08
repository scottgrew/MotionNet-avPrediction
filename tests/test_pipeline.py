"""Tests for the loader, on real staged scenes."""

import math
import subprocess
import sys

import numpy as np
import torch
from builders import (
    REPOSITORY,
    STAGED_SCENES,
    needs_scenes,
    unit_anchor_offsets_per_type,
)

import train
from womd import layout, loss, metrics, model, pipeline
from womd.pipeline import BatchSettings

TWO_STAGED_SCENARIOS = BatchSettings(
    batch_size=2,
    worker_count=0,
    prefetch_batches=0,
    seed=0,
    designated_only=True,
)

EXIT_PROBE = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from womd import formats, frames, layout, pipeline, views
from womd.pipeline import BatchSettings

if __name__ == "__main__":
    settings = BatchSettings(4, 1, 1, 0, True)
    for batch in pipeline.batches([Path(sys.argv[1])], settings):
        pass
"""


@needs_scenes
def test_training_step_runs_on_staged_scenarios(tmp_path):
    """One optimiser step on two real staged scenarios gives finite losses and
    gradients.
    """
    torch.manual_seed(0)
    network = model.MotionPredictor(unit_anchor_offsets_per_type())
    optimizer = torch.optim.AdamW(
        train.weight_decay_groups(network), lr=train.LEARNING_RATE
    )
    batch = next(
        iter(pipeline.batches(STAGED_SCENES[:2], TWO_STAGED_SCENARIOS))
    )
    predicted = network(batch)[-1]
    losses = loss.loss_terms(predicted, batch)
    assert torch.stack(list(losses)).isfinite().all()
    losses.total.backward()
    # Each object type has its own output heads; a type absent from the batch
    # leaves its heads without a gradient, and only those.
    types = model.predicted_type_index(batch.agent_history[:, 0]).tolist()
    unused_heads = tuple(
        f"mode_decoder.{heads}.{object_type}."
        for heads in ("trajectory_heads", "confidence_heads")
        for object_type in range(layout.NUM_OBJECT_TYPES)
        if object_type not in types
    )
    for name, parameter in network.named_parameters():
        if not name.startswith(unused_heads):
            assert parameter.grad is not None, name
            assert parameter.grad.abs().sum() > 0.0, name
    optimizer.step()

    progress = metrics.EpochProgress(torch.device("cpu"))
    detached = model.ModePredictions(*(part.detach() for part in predicted))
    progress.add_kept_mode_errors(detached, batch)
    scalars = progress.epoch_scalars()
    assert math.isfinite(scalars["epoch/ade_80step"])
    assert math.isfinite(scalars["epoch/fde_80step"])

    state_path = tmp_path / "predictor.pt"
    torch.save(network.state_dict(), state_path)
    reloaded = torch.load(state_path)
    for name, value in network.state_dict().items():
        assert torch.equal(reloaded[name], value), name


@needs_scenes
def test_step_count_matches_a_serial_count():
    """The threaded count must equal a serial count that re-derives each
    eligible track from the raw staged arrays.
    """
    settings = TWO_STAGED_SCENARIOS._replace(
        batch_size=8, worker_count=3, designated_only=False
    )
    now = layout.CURRENT_STEP_INDEX
    expected = 0
    for worker in range(3):
        targets = 0
        for path in STAGED_SCENES[worker::3]:
            with np.load(path) as staged:
                valid_now = staged["track_valid"][:, now]
                types = staged["track_rows"][:, now, layout.AGENT_TYPE]
            is_predicted = types[:, : layout.NUM_OBJECT_TYPES].any(axis=1)
            targets += int((valid_now & is_predicted).sum())
        expected += math.ceil(targets / 8)
    assert pipeline.steps_per_epoch(STAGED_SCENES, settings) == expected


@needs_scenes
def test_worker_run_exits(tmp_path):
    """A process that iterated a one-worker DataLoader must exit, which on
    macOS needs the resource-tracker pipe kept from torch_shm_manager.
    """
    script = tmp_path / "exit_probe.py"
    script.write_text(EXIT_PROBE)
    finished = subprocess.run(
        [sys.executable, script, STAGED_SCENES[0], REPOSITORY],
        timeout=60,
        capture_output=True,
        check=False,
    )
    assert finished.returncode == 0, finished.stderr.decode()[-2000:]
