"""Tests for DiffusionTask and train.py's diffusion command line."""

import hashlib
import unittest.mock
from pathlib import Path

import numpy as np
import pytest
import torch
from test_train import ANCHOR_FILE, REPOSITORY, staged_copy

import submit
import train
from womd import edm, layout, pca, pipeline
from womd.checkpoint import load_anchor_file, save_checkpoint
from womd.denoiser import TrajectoryDenoiser
from womd.diffusion_loss import trajectory_basis
from womd.diffusion_task import (
    HOLDOUT_SIGMAS,
    MODE_COUNT,
    DiffusionModel,
    DiffusionSettings,
    DiffusionTask,
    load_diffusion,
    modes_from_samples,
    sample_futures,
    sample_modes,
)
from womd.model import HIDDEN_DIM, Memory, MotionPredictor
from womd.pipeline import BatchSettings

STAGED_DIRECTORY = REPOSITORY / "data" / "staged"


def _smooth_futures(count: int) -> np.ndarray:
    steps = np.arange(layout.FUTURE_STEPS, dtype=np.float64)
    futures = []
    for phase in np.linspace(0.0, 2.0 * np.pi, count, endpoint=False):
        x = np.sin(steps * 0.08 + phase)
        y = np.cos(steps * 0.06 + 0.5 * phase)
        futures.append(np.stack([x, y], axis=-1))
    return np.stack(futures, axis=0)


@pytest.fixture
def diffusion_files(tmp_path: Path) -> dict[str, Path]:
    """K = 8 PCA basis and a predictor checkpoint from ANCHOR_FILE."""
    basis_path = tmp_path / "basis.npz"
    futures = _smooth_futures(64)
    pca.save_basis(basis_path, pca.fit_basis(futures), tmp_path)

    predictor_path = tmp_path / "predictor.pt"
    anchors = load_anchor_file(ANCHOR_FILE)
    predictor = MotionPredictor(anchors)
    save_checkpoint(
        predictor_path,
        {
            "model_state": predictor.state_dict(),
            "code_version": layout.STAGING_CODE_VERSION,
        },
    )
    return {"basis": basis_path, "predictor": predictor_path}


def diffusion_task(
    diffusion_files: dict[str, Path],
    device: torch.device,
    settings: DiffusionSettings | None = None,
) -> DiffusionTask:
    if settings is None:
        settings = DiffusionSettings(4, 18, 256, 0)
    return DiffusionTask(
        diffusion_files["predictor"],
        diffusion_files["basis"],
        8,
        settings,
        device,
    )


def _skip_without_staged_data() -> None:
    if not any(STAGED_DIRECTORY.glob("*.npz")):
        pytest.skip(f"no staged scenarios under {STAGED_DIRECTORY}")


def test_batch_result_trains_denoiser_only(diffusion_files, tmp_path) -> None:
    """Finite loss; denoiser gradients; frozen predictor unchanged."""
    _skip_without_staged_data()
    device = torch.device("cpu")
    task = diffusion_task(diffusion_files, device)
    staged = staged_copy(tmp_path / "staged", 0, 2)
    settings = BatchSettings(4, 0, 0, 0, True)
    batches = pipeline.batches(list(staged.glob("*.npz")), settings)
    batch = next(iter(batches)).each(lambda array: array.to(device))
    predictor_before = [
        parameter.detach().clone() for parameter in task.predictor.parameters()
    ]
    result = task.batch_result(task.network, batch)
    assert torch.isfinite(result.losses.total)
    optimizer = torch.optim.AdamW(task.parameter_groups(), lr=1e-3)
    optimizer.zero_grad()
    result.losses.total.backward()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0.0
        for parameter in task.network.parameters()
    )
    assert all(
        parameter.grad is None for parameter in task.predictor.parameters()
    )
    optimizer.step()
    predictor_after = list(task.predictor.parameters())
    assert all(
        torch.equal(before, after)
        for before, after in zip(predictor_before, predictor_after, strict=True)
    )


def test_checkpoint_extras_and_resume_refuses_other_basis(
    diffusion_files, tmp_path
) -> None:
    """Task hashes survive save and resume; a different basis is refused."""
    _skip_without_staged_data()
    device = torch.device("cpu")
    task = diffusion_task(diffusion_files, device)
    staged = staged_copy(tmp_path / "staged", 0, 2)
    checkpoint_path = tmp_path / "checkpoint.pt"
    diffusion_training_run(
        staged, checkpoint_path, diffusion_files, epochs="1"
    ).run()
    stored = torch.load(checkpoint_path, weights_only=False)
    extras = stored["task"]
    assert extras == task.checkpoint_extras()

    resumed = diffusion_training_run(
        staged, checkpoint_path, diffusion_files, resume="yes"
    )
    assert resumed.task._basis_sha256 == extras["basis_sha256"]

    other_basis = tmp_path / "other_basis.npz"
    other_futures = _smooth_futures(64)
    generator = np.random.default_rng(99)
    other_futures = other_futures + 0.01 * generator.standard_normal(
        other_futures.shape
    )
    pca.save_basis(other_basis, pca.fit_basis(other_futures), tmp_path)
    other_task = diffusion_task(
        {**diffusion_files, "basis": other_basis}, device
    )
    with pytest.raises(ValueError, match="basis_sha256"):
        other_task.check_resume(stored, checkpoint_path)


def test_holdout_loss_same_at_batch_size_one_and_four(
    diffusion_files, tmp_path
) -> None:
    """Held-out loss averages do not depend on batch size."""
    _skip_without_staged_data()
    device = torch.device("cpu")
    holdout_settings = DiffusionSettings(4, 4, 256, 0)
    task = diffusion_task(diffusion_files, device, holdout_settings)
    staged = staged_copy(tmp_path / "staged", 0, 2)
    paths = sorted(staged.glob("*.npz"))[:2]
    one = task.holdout(paths, BatchSettings(1, 0, 0, 0, True), device)
    four = task.holdout(paths, BatchSettings(4, 0, 0, 0, True), device)
    keys = ["holdout/loss_total"] + [
        f"holdout/loss_sigma_{level:.3f}" for level in HOLDOUT_SIGMAS
    ]
    rtol, atol = torch.finfo(torch.float32).eps, torch.finfo(torch.float32).eps
    for key in keys:
        torch.testing.assert_close(
            one.overall[key], four.overall[key], rtol=rtol, atol=atol
        )


def test_holdout_is_deterministic_and_frozen(diffusion_files, tmp_path) -> None:
    """Two holdout passes match; weights unchanged; sampled metrics finite."""
    _skip_without_staged_data()
    device = torch.device("cpu")
    holdout_settings = DiffusionSettings(4, 4, 4, 0)
    task = diffusion_task(diffusion_files, device, holdout_settings)
    staged = staged_copy(tmp_path / "staged", 0, 2)
    paths = sorted(staged.glob("*.npz"))
    settings = BatchSettings(4, 0, 0, 0, True)
    before = [
        parameter.detach().clone() for parameter in task.network.parameters()
    ]
    first = task.holdout(paths, settings, device)
    second = task.holdout(paths, settings, device)
    assert first.overall == second.overall
    after = list(task.network.parameters())
    assert all(
        torch.equal(old, new) for old, new in zip(before, after, strict=True)
    )
    assert np.isfinite(first.overall["holdout/sampled_ade_80step"])
    expected = sum(pipeline.eligible_count(path, True) for path in paths)
    assert first.overall["holdout/targets"] == min(4, expected)


def diffusion_training_run(
    staged: Path,
    checkpoint_path: Path,
    diffusion_files: dict[str, Path],
    **flags: str,
) -> train.TrainingRun:
    command = [
        "train.py",
        str(staged),
        str(checkpoint_path),
        "--task",
        "diffusion",
        "--predictor-checkpoint",
        str(diffusion_files["predictor"]),
        "--basis",
        str(diffusion_files["basis"]),
        "--coefficients",
        "8",
        "--epochs",
        flags.get("epochs", "2"),
        "--batch-size",
        "4",
        "--workers",
        "0",
        "--checkpoint-every-seconds",
        "300",
        "--stop-after-seconds",
        "600",
        "--warmup-steps",
        "3",
        "--gradient-clip-norm",
        "250",
    ]
    if flags.get("resume"):
        command.append("--resume")
    if extra := flags.get("extra"):
        command.extend(extra.split())
    with unittest.mock.patch("sys.argv", command):
        return train.TrainingRun(train.parse_arguments())


def test_train_py_diffusion_completes_with_task_hashes(
    diffusion_files, tmp_path
) -> None:
    """One epoch via train.py leaves task extras in the checkpoint."""
    _skip_without_staged_data()
    staged = staged_copy(tmp_path / "staged", 0, 2)
    checkpoint_path = tmp_path / "checkpoint.pt"
    diffusion_training_run(
        staged, checkpoint_path, diffusion_files, epochs="1"
    ).run()
    stored = torch.load(checkpoint_path, weights_only=False)
    task = stored["task"]
    assert "basis_sha256" in task and "predictor_sha256" in task


def test_motionnet_without_anchors_is_refused(tmp_path) -> None:
    """The parser rejects --task motionnet with no --anchors."""
    staged = tmp_path / "staged"
    staged.mkdir()
    argv = [
        "train.py",
        str(staged),
        str(tmp_path / "checkpoint.pt"),
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--workers",
        "0",
        "--checkpoint-every-seconds",
        "300",
        "--stop-after-seconds",
        "600",
        "--warmup-steps",
        "3",
        "--gradient-clip-norm",
        "250",
        "--task",
        "motionnet",
    ]
    with unittest.mock.patch("sys.argv", argv), pytest.raises(SystemExit):
        train.parse_arguments()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sample_modes_shapes_sorted_and_seeded(diffusion_files) -> None:
    """Shapes; shares sum to 1, largest first; same seed, same output."""
    network = TrajectoryDenoiser(8).eval()
    basis = trajectory_basis(pca.load_basis(diffusion_files["basis"]), 8)
    schedule = edm.karras_sigmas(3)
    memory = Memory(
        torch.randn(
            2, 8, HIDDEN_DIM, generator=torch.Generator().manual_seed(1)
        ),
        torch.ones(2, 8, dtype=torch.bool),
    )

    def run(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(seed)
        return sample_modes(network, basis, memory, schedule, generator)

    centres, confidences = run(0)
    assert centres.shape == (2, MODE_COUNT, layout.FUTURE_STEPS, 2)
    assert confidences.shape == (2, MODE_COUNT)
    assert torch.allclose(confidences.sum(dim=1), torch.ones(2))
    assert bool((confidences[:, :-1] >= confidences[:, 1:]).all())
    again_centres, again_confidences = run(0)
    assert torch.equal(centres, again_centres)
    assert torch.equal(confidences, again_confidences)


def test_split_sampling_matches_sample_modes(diffusion_files) -> None:
    """Same seed: sample_modes equals modes_from_samples of sample_futures."""
    network = TrajectoryDenoiser(8).eval()
    basis = trajectory_basis(pca.load_basis(diffusion_files["basis"]), 8)
    schedule = edm.karras_sigmas(3)
    memory = Memory(
        torch.randn(
            2, 8, HIDDEN_DIM, generator=torch.Generator().manual_seed(1)
        ),
        torch.ones(2, 8, dtype=torch.bool),
    )
    whole = sample_modes(
        network, basis, memory, schedule, torch.Generator().manual_seed(0)
    )
    positions = sample_futures(
        network, basis, memory, schedule, torch.Generator().manual_seed(0)
    )
    split = modes_from_samples(positions)
    assert torch.equal(whole[0], split[0])
    assert torch.equal(whole[1], split[1])


def test_diffusion_modes_finite_logits_with_an_empty_cluster(
    monkeypatch,
) -> None:
    """A zero share is clamped, so its log-share is finite."""
    centres = torch.zeros(1, MODE_COUNT, layout.FUTURE_STEPS, 2)
    shares = torch.tensor([[0.0, 0.5, 0.5, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(
        submit, "encode_frozen", lambda _predictor, _batch: None
    )
    monkeypatch.setattr(
        submit, "sample_modes", lambda *_args: (centres, shares)
    )
    model = DiffusionModel(None, None, None, None, None)
    _, logits = submit.diffusion_modes(model, None)
    assert torch.isfinite(logits).all()


def test_load_diffusion_refuses_a_changed_basis(diffusion_files, tmp_path):
    """A basis whose sha256 differs from the checkpoint's is refused by name."""
    checkpoint_path = tmp_path / "diffusion.pt"
    save_checkpoint(
        checkpoint_path,
        {
            "model_state": TrajectoryDenoiser(8).state_dict(),
            "code_version": layout.STAGING_CODE_VERSION,
            "task": {
                "coefficient_count": 8,
                "basis_sha256": "0" * 64,
                "predictor_sha256": _sha256(diffusion_files["predictor"]),
            },
        },
    )
    with pytest.raises(ValueError, match=r"basis\.npz"):
        load_diffusion(
            checkpoint_path,
            diffusion_files["predictor"],
            diffusion_files["basis"],
            3,
            0,
        )


def _shifted_floats(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The state with 1.0 added to every float tensor."""
    return {
        key: value + 1.0 if value.is_floating_point() else value
        for key, value in state.items()
    }


def test_average_saved_and_resumed(diffusion_files, tmp_path) -> None:
    """The average is saved with the checkpoint, and a resumed run gets the
    saved average and its update count.
    """
    _skip_without_staged_data()
    staged = staged_copy(tmp_path / "staged", 0, 2)
    checkpoint_path = tmp_path / "checkpoint.pt"
    run = diffusion_training_run(
        staged, checkpoint_path, diffusion_files, extra="--ema-decay 0.5"
    )
    averaged = _shifted_floats(run.task.network.state_dict())
    run.ema.module.load_state_dict(averaged)
    run.ema.n_averaged.fill_(7)
    run.save(1)

    resumed = diffusion_training_run(
        staged,
        checkpoint_path,
        diffusion_files,
        resume="yes",
        extra="--ema-decay 0.5",
    )
    resumed_average = resumed.ema.module.state_dict()
    for key, value in averaged.items():
        torch.testing.assert_close(resumed_average[key], value)
    assert int(resumed.ema.n_averaged) == 7


def test_sampler_prefers_averaged_weights(diffusion_files, tmp_path) -> None:
    """load_diffusion returns the averaged weights when the checkpoint holds
    them, not the raw ones.
    """
    model_state = TrajectoryDenoiser(8).state_dict()
    averaged = _shifted_floats(model_state)
    checkpoint_path = tmp_path / "diffusion.pt"
    save_checkpoint(
        checkpoint_path,
        {
            "model_state": model_state,
            "ema_model_state": averaged,
            "code_version": layout.STAGING_CODE_VERSION,
            "task": {
                "coefficient_count": 8,
                "basis_sha256": _sha256(diffusion_files["basis"]),
                "predictor_sha256": _sha256(diffusion_files["predictor"]),
            },
        },
    )
    loaded = load_diffusion(
        checkpoint_path,
        diffusion_files["predictor"],
        diffusion_files["basis"],
        3,
        0,
    )
    loaded_state = loaded.network.state_dict()
    for key, value in averaged.items():
        torch.testing.assert_close(loaded_state[key], value)
