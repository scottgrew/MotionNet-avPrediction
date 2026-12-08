"""Tests for the training loop, covering resuming, the plateau recipe, the
held-out pass and the Kaggle kernel's command line.
"""

import ast
import json
import math
import sys
import unittest.mock
from pathlib import Path

import numpy as np
import pytest
import torch
from builders import (
    ANCHOR_FILE,
    REPOSITORY,
    same_weights,
    staged_copy,
    synthetic_inputs,
    training_run,
    weights,
    write_anchor_file,
)

import train
from womd import checkpoint, layout, loss, model

KERNEL_PATH = REPOSITORY / "data" / "kaggle_upload" / "kernel" / "run.py"
FROZEN = Path(__file__).parent / "fixtures" / "train_frozen.json"

# Two flat epochs at least, one epoch of patience, then a two-epoch fall.
PLATEAU = {
    "epochs": 6,
    "decay_on_plateau": True,
    "decay_epochs": 2,
    "plateau_patience": 1,
    "plateau_min_improvement": 0.01,
    "min_flat_epochs": 2,
}


@pytest.fixture
def staged(tmp_path):
    return staged_copy(tmp_path / "staged", 0, 2)


@pytest.fixture
def holdout(tmp_path):
    return staged_copy(tmp_path / "holdout", 2, 2)


@pytest.fixture
def checkpoint_path(tmp_path):
    return tmp_path / "checkpoint.pt"


@pytest.fixture
def no_batches(monkeypatch):
    """Starts no loader, for tests that replace the epoch itself."""
    monkeypatch.setattr(train.pipeline, "batches", lambda *_: [])


def small_batch_loss(network):
    """The total loss on two targets with three agents and two chunks each."""
    batch = synthetic_inputs(samples=2, agents=3, chunks=2, dots=5)
    return loss.loss_terms(network(batch)[-1], batch).total


def test_one_training_step_runs_end_to_end():
    """Forward, loss, backward and optimiser step."""
    torch.manual_seed(0)
    network = model.MotionPredictor(checkpoint.load_anchor_file(ANCHOR_FILE))
    optimizer = torch.optim.AdamW(
        train.weight_decay_groups(network), lr=train.LEARNING_RATE
    )
    total = small_batch_loss(network)
    total.backward()
    optimizer.step()
    assert torch.isfinite(total)
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0.0
        for parameter in network.parameters()
    )


def kernel_train_command():
    """The command that starts train.py in the Kaggle kernel script, with None
    for each argument the script computes.
    """
    if not KERNEL_PATH.exists():
        pytest.skip(f"no Kaggle kernel script at {KERNEL_PATH}")
    for node in ast.walk(ast.parse(KERNEL_PATH.read_text())):
        if not isinstance(node, ast.List):
            continue
        command = [
            part.value if isinstance(part, ast.Constant) else None
            for part in node.elts
        ]
        if "train.py" in command:
            return command[command.index("train.py") :]
    raise AssertionError(f"no train.py invocation found in {KERNEL_PATH}")


def test_kernel_command_line_parses(tmp_path, checkpoint_path, monkeypatch):
    """train.py's own parser accepts the kernel's flags, and the run gets as
    far as counting its steps. Only the paths and the time limit are the
    test's own.
    """
    anchors = write_anchor_file(
        tmp_path / "anchors.npz", anchor_fit=layout.ANCHOR_FIT_VERSION
    )
    command = kernel_train_command()
    command[1:3] = [str(tmp_path), str(checkpoint_path)]
    own_values = {
        "--anchors": str(anchors),
        "--stop-after-seconds": "1.0",
        "--holdout-directory": str(tmp_path),
    }
    for flag, value in own_values.items():
        command[command.index(flag) + 1] = value
    monkeypatch.setattr(sys, "argv", command)
    counting = unittest.mock.Mock(side_effect=RuntimeError("counting steps"))
    monkeypatch.setattr(train.pipeline, "steps_per_epoch", counting)
    with pytest.raises(RuntimeError, match="counting steps"):
        train.TrainingRun(train.parse_arguments())


def test_non_finite_step_changes_no_weight(staged, checkpoint_path):
    """Without an enabled gradient scaler, a NaN loss must be skipped, not
    stepped into every weight.
    """
    run = training_run(staged, checkpoint_path)
    assert not run.scaler.is_enabled()
    before = weights(run.network)
    step = run.optimise(small_batch_loss(run.network) * math.nan, rate=1e-3)
    assert step.skipped and not step.clipped
    assert same_weights(before, run.network)


def test_skipped_infinite_gradient_is_not_counted_as_clipped(
    staged, checkpoint_path, monkeypatch
):
    """An infinite gradient norm exceeds the clip, but a step the scaler
    skips changed no weight and is not a clip.
    """
    run = training_run(staged, checkpoint_path)
    # Stands in for a CUDA gradient scaler, which disables itself on a machine
    # without CUDA: enabled, and a skip is a lowered scale with no step.
    run.scaler = unittest.mock.Mock()
    run.scaler.is_enabled.return_value = True
    run.scaler.scale.side_effect = lambda total: total
    run.scaler.get_scale.side_effect = [65536.0, 32768.0]
    infinite_norm = torch.tensor(math.inf)
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *_, **__: infinite_norm
    )
    before = weights(run.network)
    step = run.optimise(small_batch_loss(run.network), rate=1e-3)
    assert step.skipped and not step.clipped
    assert same_weights(before, run.network)


def test_resume_checks_what_it_resumes(tmp_path, checkpoint_path, capsys):
    """A resumed run refuses other anchors, recounts for other scenes and
    restores a checkpoint left only as its fallback.
    """
    first = staged_copy(tmp_path / "first", 0, 3)
    other = staged_copy(tmp_path / "other", 3, 3)
    training_run(first, checkpoint_path).save(1)

    with np.load(ANCHOR_FILE) as stored:
        doubled = dict(stored)
    doubled["unit_anchors"] = doubled["unit_anchors"] * 2.0
    other_anchors = tmp_path / "other_anchors.npz"
    np.savez(other_anchors, **doubled)
    with pytest.raises(ValueError, match="other anchors"):
        training_run(first, checkpoint_path, anchors=other_anchors)

    capsys.readouterr()
    recounted = training_run(other, checkpoint_path)
    assert "read from the checkpoint" not in capsys.readouterr().out
    expected_steps = train.pipeline.steps_per_epoch(
        recounted.paths, recounted.batch_settings(0)
    )
    assert recounted.plan.steps_per_epoch == expected_steps

    checkpoint_path.replace(checkpoint.suffixed(checkpoint_path, ".previous"))
    restored = training_run(first, checkpoint_path)
    assert checkpoint_path.exists() and restored.completed_epochs == 1


def test_changed_staged_file_recomputes_steps_per_epoch(
    staged, checkpoint_path
):
    """The cached step count must invalidate when file size or mtime changes."""
    first = training_run(staged, checkpoint_path)
    first.save(1)
    path = min(staged.glob("*.npz"))
    with np.load(path) as stored:
        arrays = dict(stored)
    arrays["is_designated_target"][:] = False
    np.savez_compressed(path, **arrays)
    second = training_run(staged, checkpoint_path)
    assert second.plan.steps_per_epoch != first.plan.steps_per_epoch


def test_periodic_save_leaves_the_finished_epoch(staged, checkpoint_path):
    """A save part way through an epoch goes to the sidecar, so the resume
    file keeps the last finished epoch's weights and count.
    """
    run = training_run(staged, checkpoint_path)
    run.save(1)
    finished_bytes = checkpoint_path.read_bytes()

    run.save(1, ".periodic")
    sidecar = checkpoint.suffixed(checkpoint_path, ".periodic")
    assert checkpoint_path.read_bytes() == finished_bytes
    assert run.saved_epochs == 1
    assert torch.load(sidecar)["completed_epochs"] == 1

    run.save(2)
    assert run.saved_epochs == 2
    assert torch.load(checkpoint_path)["completed_epochs"] == 2


def test_resume_refuses_weights_trained_on_every_agent(staged, checkpoint_path):
    """A checkpoint whose plan trained every eligible agent, most of them
    standing still, is not resumed into a designated-target run.
    """
    run = training_run(staged, checkpoint_path)
    run.plan = run.plan._replace(designated_only=False)
    run.save(1)
    with pytest.raises(ValueError, match="every eligible agent"):
        training_run(staged, checkpoint_path)


def test_decay_from_the_first_epoch_starts_after_warm_up(
    staged, checkpoint_path
):
    """The cosine fall may not start before warm-up ends, or the rate drops
    from the peak in one step.
    """
    run = training_run(staged, checkpoint_path, decay_from_epoch=1)
    peak = run.arguments.learning_rate
    end_of_warm_up = run.arguments.warmup_steps
    assert run.schedule.at(end_of_warm_up - 1) == pytest.approx(peak)
    assert run.schedule.at(end_of_warm_up) == pytest.approx(peak)


def test_every_epoch_is_a_full_pass(tmp_path, checkpoint_path, monkeypatch):
    """Each epoch trains on every one of the run's files."""
    run = training_run(staged_copy(tmp_path / "staged", 0, 3), checkpoint_path)
    batches = unittest.mock.Mock(return_value=[])
    monkeypatch.setattr(train.pipeline, "batches", batches)
    run.train_epoch = lambda *_: {"epoch/loss_total": 1.0}
    run.run()
    epoch_paths = [call.args[0] for call in batches.call_args_list]
    assert epoch_paths == [run.paths, run.paths]


@pytest.mark.usefixtures("no_batches")
def test_all_non_finite_epoch_leaves_counts_unchanged(staged, checkpoint_path):
    """An epoch whose mean loss is NaN keeps no weights: nothing is saved, so
    a resume starts from the same zero completed epochs.
    """
    run = training_run(staged, checkpoint_path, epochs=1)
    run.train_epoch = lambda *_: {"epoch/loss_total": math.nan}
    run.run()
    assert run.completed_epochs == 0
    assert not checkpoint_path.exists()


def test_holdout_scores_every_designated_target_and_trains_nothing(
    tmp_path, staged, holdout, checkpoint_path
):
    """The held-out pass sees each designated target in its directory once,
    changes no weight and leaves the model training; an empty directory is
    refused before any work starts.
    """
    run = training_run(staged, checkpoint_path, holdout_directory=holdout)
    before = weights(run.network)

    scalars, by_type = run.evaluate_holdout()

    expected_targets = sum(
        train.pipeline.eligible_count(path, True)
        for path in holdout.glob("*.npz")
    )
    assert scalars["holdout/targets"] == expected_targets
    assert np.isfinite(scalars["holdout/loss_total"])
    assert np.isfinite(scalars["holdout/ade_80step"])
    # Every target is counted under exactly one type, and the types'
    # 8 s minADE, weighted by their targets, is the pooled 80-step one.
    weighted = 0.0
    counted = 0
    for name in ("vehicle", "pedestrian", "cyclist"):
        count = by_type[f"holdout_{name}/targets"]
        counted += count
        if count:
            weighted += count * by_type[f"holdout_{name}/ade_8s"]
    assert counted == expected_targets
    assert weighted / counted == pytest.approx(
        scalars["holdout/ade_80step"], rel=1e-5
    )
    assert same_weights(before, run.network)
    assert run.network.training

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="held-out"):
        training_run(staged, checkpoint_path, holdout_directory=empty)


def scripted_run(run, ade_by_epoch):
    """Runs run with each epoch's training replaced by a finite loss and
    each held-out pass by the next scripted ADE; returns the epochs run.
    """
    finished = []
    scores = iter(ade_by_epoch)

    def train_epoch(_batches, epoch_index):
        finished.append(epoch_index + 1)
        return {"epoch/loss_total": 1.0}

    def evaluate_holdout():
        return train.HoldoutScores({"holdout/ade_80step": next(scores)}, {})

    run.train_epoch = train_epoch
    run.evaluate_holdout = evaluate_holdout
    run.run()
    return finished


@pytest.mark.usefixtures("no_batches")
def test_plateau_run_stops_at_the_trigger_and_resumes_into_the_fall(
    staged, holdout, checkpoint_path
):
    """A session ends when the flat phase does, leaving the checkpoint and a
    branch copy of it; the resumed session runs only the fall, whose rate
    holds at the peak through the flat epochs and reaches zero on its last
    step.
    """
    options = PLATEAU | {"holdout_directory": holdout}
    first = training_run(staged, checkpoint_path, **options)
    assert scripted_run(first, [2.0, 2.0, 2.0]) == [1, 2]
    stored = torch.load(checkpoint.suffixed(checkpoint_path, ".flat"))
    assert stored["completed_epochs"] == 2
    assert stored["plateau"]["flat_epochs"] == 2

    second = training_run(staged, checkpoint_path, **options)
    assert scripted_run(second, [1.9, 1.8]) == [3, 4]
    steps = second.plan.steps_per_epoch
    peak = second.arguments.learning_rate
    assert second.schedule.at(2 * steps - 1) == pytest.approx(peak)
    assert second.schedule.at(4 * steps - 1) == pytest.approx(0.0)
    assert torch.load(checkpoint_path)["completed_epochs"] == 4


@pytest.mark.usefixtures("no_batches")
def test_plateau_recipe_is_checked(tmp_path, staged, holdout, checkpoint_path):
    """The plateau needs a held-out directory and excludes a fixed decay
    epoch; a resumed fall may not change its length, while a branch copy
    resumed before the fall may.
    """
    options = PLATEAU | {"holdout_directory": holdout}
    with pytest.raises(ValueError, match="holdout"):
        training_run(staged, checkpoint_path, **PLATEAU)
    with pytest.raises(ValueError, match="decay-from-epoch"):
        training_run(staged, checkpoint_path, decay_from_epoch=3, **options)

    flat = training_run(staged, checkpoint_path, **options)
    scripted_run(flat, [2.0, 2.0])
    # One epoch into a two-epoch fall, its length is fixed.
    branch = checkpoint.suffixed(checkpoint_path, ".flat")
    mid_fall = torch.load(branch)
    mid_fall["completed_epochs"] = 3
    mid_fall["plateau"]["fall_epochs"] = 2
    mid_fall_path = tmp_path / "mid_fall.pt"
    torch.save(mid_fall, mid_fall_path)
    with pytest.raises(ValueError, match="decay-epochs"):
        training_run(staged, mid_fall_path, **options | {"decay_epochs": 4})

    longer = training_run(staged, branch, **options | {"decay_epochs": 3})
    assert scripted_run(longer, [1.9, 1.8, 1.7]) == [3, 4, 5]
    steps = longer.plan.steps_per_epoch
    assert longer.schedule.at(5 * steps - 1) == pytest.approx(0.0)


@pytest.mark.usefixtures("no_batches")
def test_begin_fall_writes_fall_epochs_before_epoch_ends(
    staged, holdout, checkpoint_path
):
    """fall_epochs must survive a crash between begin_fall and epoch save."""
    options = PLATEAU | {"holdout_directory": holdout}
    flat = training_run(staged, checkpoint_path, **options)
    scripted_run(flat, [2.0, 2.0, 2.0])
    branch = checkpoint.suffixed(checkpoint_path, ".flat")
    resumed = training_run(staged, branch, **options)
    resumed.train_epoch = unittest.mock.Mock(side_effect=RuntimeError("crash"))
    with pytest.raises(RuntimeError, match="crash"):
        resumed.run()
    assert torch.load(branch)["plateau"]["fall_epochs"] == 2


def deterministic(scalars):
    """The scalars without wall-clock timings, with NaN written as "nan" so
    that equal runs compare equal.
    """
    return {
        name: "nan" if math.isnan(value) else float(value)
        for name, value in scalars.items()
        if not name.endswith("seconds")
    }


def test_motionnet_training_is_unchanged(staged, holdout, checkpoint_path):
    """One seeded epoch on two staged scenes and the held-out pass on two more
    must reproduce every scalar in tests/fixtures/train_frozen.json bit for
    bit. Re-freeze only when a change is meant to alter training.
    """
    torch.manual_seed(0)
    run = training_run(staged, checkpoint_path, holdout_directory=holdout)
    batches = train.pipeline.batches(run.paths, run.batch_settings(0))
    epoch = run.train_epoch(batches, 0)
    overall, _ = run.evaluate_holdout()
    scalars = {"epoch": deterministic(epoch), "holdout": deterministic(overall)}
    assert scalars == json.loads(FROZEN.read_text())
