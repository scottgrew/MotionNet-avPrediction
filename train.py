"""Step 3 of 5.

Trains the model on staged scenarios, on one device or, launched by torchrun,
one process per GPU; resumable, with a time budget so a Kaggle session stops
cleanly before it is cut off.
"""

from __future__ import annotations

import womd.runtime_env  # noqa: F401

import argparse
import contextlib
import faulthandler
import hashlib
import math
import os
import signal
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor, distributed, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from womd import layout, loss, pipeline
from womd.checkpoint import (
    ANCHORS_KEY,
    Checkpoint,
    check_model_state,
    load_anchor_file,
    load_checkpoint,
    save_checkpoint,
    suffixed,
)
from womd.metrics import (
    LOG_EVERY_BATCHES,
    NO_OPTIMISER_STEP,
    EpochProgress,
    OptimiserStep,
    Scalars,
)
from womd.model import MotionPredictor
from womd.pipeline import BatchSettings
from womd.schedule import PlateauRule, PlateauState, Schedule
from womd.views import TargetInputs

# The peak learning rate unless --learning-rate sets another.
LEARNING_RATE = 1e-3
SECONDS_PER_HOUR = 3600
STACK_DUMP_SECONDS = 1800

# AdamW's own default weight decay, applied to weight matrices only.
WEIGHT_DECAY = 0.01

# Older torch versions only have the CUDA scaler.
GradScaler = getattr(torch.amp, "GradScaler", torch.cuda.amp.GradScaler)


def weight_decay_groups(network: nn.Module) -> list[dict[str, Any]]:
    """Splits parameters so weight decay applies to matrices only, not to
    biases or norms.
    """
    parameters = list(network.parameters())
    decayed = [parameter for parameter in parameters if parameter.ndim >= 2]
    undecayed = [parameter for parameter in parameters if parameter.ndim < 2]
    return [
        {"params": decayed, "weight_decay": WEIGHT_DECAY},
        {"params": undecayed, "weight_decay": 0.0},
    ]


class HoldoutScores(NamedTuple):
    """The held-out pass's pooled table and its per-type, per-horizon one."""

    overall: Scalars
    by_type: Scalars


class EpochPlan(NamedTuple):
    """The optimiser steps in one epoch and the settings that fix it. Counting
    opens every staged file, so a checkpoint stores the plan and a resumed run
    with the same settings reuses it.
    """

    scenario_names_digest: str
    process_count: int
    worker_count: int
    batch_size: int
    designated_only: bool
    steps_per_epoch: int


def parse_arguments() -> argparse.Namespace:
    """The command line. Everything that shapes a run is required, so a launch
    script states its recipe in full.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("staged_directory", type=Path)
    parser.add_argument("checkpoint_path", type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--checkpoint-every-seconds", type=int, required=True)
    parser.add_argument("--stop-after-seconds", type=float, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--gradient-clip-norm", type=float, required=True)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--decay-from-epoch", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--holdout-directory", type=Path)
    # Instead of --decay-from-epoch: hold the rate until held-out minADE
    # stalls (PlateauRule), end the session there, and fall over
    # --decay-epochs when resumed. --epochs is then the most the run takes.
    parser.add_argument("--decay-on-plateau", action="store_true")
    parser.add_argument("--decay-epochs", type=int)
    parser.add_argument("--plateau-patience", type=int)
    parser.add_argument("--plateau-min-improvement", type=float)
    parser.add_argument("--min-flat-epochs", type=int)
    return parser.parse_args()


PLATEAU_OPTIONS = (
    "decay_epochs",
    "plateau_patience",
    "plateau_min_improvement",
    "min_flat_epochs",
)


def plateau_rule(arguments: argparse.Namespace) -> PlateauRule | None:
    """The rule --decay-on-plateau asks for, every one of its settings
    stated; None without it.
    """
    if not arguments.decay_on_plateau:
        return None
    if arguments.holdout_directory is None:
        raise ValueError(
            "--decay-on-plateau reads held-out minADE: give"
            " --holdout-directory"
        )
    if arguments.decay_from_epoch is not None:
        raise ValueError(
            "--decay-on-plateau decides where the fall starts; drop"
            " --decay-from-epoch"
        )
    missing = [
        "--" + name.replace("_", "-")
        for name in PLATEAU_OPTIONS
        if getattr(arguments, name) is None
    ]
    if missing:
        raise ValueError(f"--decay-on-plateau needs {', '.join(missing)}")
    max_flat_epochs = arguments.epochs - arguments.decay_epochs
    if max_flat_epochs < arguments.min_flat_epochs:
        raise ValueError(
            f"--epochs {arguments.epochs} leaves {max_flat_epochs} flat"
            f" epochs before a {arguments.decay_epochs}-epoch fall, fewer"
            f" than --min-flat-epochs {arguments.min_flat_epochs}"
        )
    return PlateauRule(
        patience=arguments.plateau_patience,
        min_improvement=arguments.plateau_min_improvement,
        min_flat_epochs=arguments.min_flat_epochs,
        max_flat_epochs=max_flat_epochs,
    )


def scenes_in(directory: Path, kind: str) -> list[Path]:
    """The staged files in a directory, refused when there are none."""
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz {kind} in {directory}")
    return paths


class TrainingRun:
    """One launch of train.py, set up in full before the first batch: the
    model with its optimiser and scaler restored from any checkpoint, the
    epoch plan and the learning-rate schedule. run() is the epoch loop.
    """

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.launch_time = time.perf_counter()
        self.arguments = arguments
        self.join_processes()

        torch.manual_seed(arguments.seed)
        anchors = load_anchor_file(arguments.anchors)
        self.network = MotionPredictor(anchors).to(self.device)
        # DDP averages every gradient across the processes; with one
        # process the model is trained directly.
        self.trainer = self.network
        on_gpu = self.device.type == "cuda"
        if self.process_count > 1:
            self.trainer = DistributedDataParallel(
                self.network, device_ids=[self.device] if on_gpu else None
            )
        groups = weight_decay_groups(self.network)
        self.optimizer = torch.optim.AdamW(groups, lr=arguments.learning_rate)
        self.scaler = GradScaler(enabled=arguments.mixed_precision and on_gpu)
        self.rule = plateau_rule(arguments)
        if self.rule is not None and self.process_count > 1:
            raise ValueError(
                "--decay-on-plateau reads held-out scores, which only the"
                " main process computes; train on one process"
            )

        checkpoint = self.resume()
        self.completed_epochs = checkpoint.get("completed_epochs", 0)
        self.saved_epochs = self.completed_epochs
        self.plateau = self.restore_plateau(checkpoint.get("plateau"))

        self.all_paths = scenes_in(arguments.staged_directory, "scenarios")
        self.paths = self.all_paths[self.rank :: self.process_count]
        self.holdout_paths = []
        if arguments.holdout_directory is not None:
            self.holdout_paths = scenes_in(
                arguments.holdout_directory, "held-out scenes"
            )
        self.plan = self.plan_epochs(checkpoint.get("epoch_plan"))
        self.schedule = self.learning_rate_schedule()
        tensorboard = arguments.checkpoint_path.parent / "tensorboard"
        self.writer = SummaryWriter(tensorboard) if self.is_main else None

    def join_processes(self) -> None:
        """Finds this process's place and device. torchrun sets the three
        variables; a plain launch is one process.
        """
        self.process_count = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.is_main = self.rank == 0
        if self.arguments.batch_size % self.process_count:
            raise ValueError(
                f"--batch-size {self.arguments.batch_size} does not split over"
                f" {self.process_count} processes"
            )
        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            self.device = torch.device("cuda", local_rank)
            torch.cuda.set_device(self.device)
        if self.process_count > 1:
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            distributed.init_process_group(backend)

    def evaluate_holdout(self) -> HoldoutScores:
        """Loss, and minADE and minFDE over the 6 kept modes, for every
        designated target in --holdout-directory, scenes training never
        sees, pooled and then per object type at 3, 5 and 8 s. Runs in
        float32 and changes no weight.
        """
        settings = BatchSettings(
            batch_size=self.arguments.batch_size,
            worker_count=0,
            prefetch_batches=0,
            seed=0,
            designated_only=True,
        )
        progress = EpochProgress(self.device)
        self.network.eval()
        with torch.no_grad():
            for host_batch in pipeline.batches(self.holdout_paths, settings):
                batch = host_batch.each(lambda array: array.to(self.device))
                rounds = self.network(batch)
                losses = loss.round_loss_terms(rounds, batch)
                progress.record(losses, NO_OPTIMISER_STEP, len(batch[0]))
                progress.add_kept_mode_errors(rounds[-1], batch)
        self.network.train()
        overall = {
            **progress.loss_means("holdout/loss_"),
            **progress.errors.pooled("holdout/"),
            "holdout/targets": progress.sample_count,
        }
        return HoldoutScores(overall, progress.errors.by_type("holdout_"))

    def main_decides(self, decision: bool) -> bool:
        """The main process's decision, sent to every process, so all of them
        stop or go together.
        """
        if self.process_count == 1:
            return decision
        shared = torch.tensor(int(decision), device=self.device)
        distributed.broadcast(shared, src=0)
        return bool(shared.item())

    def smallest(self, value: int) -> int:
        """The smallest value across the processes."""
        if self.process_count == 1:
            return value
        shared = torch.tensor(value, device=self.device)
        distributed.all_reduce(shared, op=distributed.ReduceOp.MIN)
        return int(shared.item())

    def report(self, heading: str, scalars: Scalars, step: int) -> None:
        """Writes a table of scalars to TensorBoard and prints it as the log
        line, so the console and the board never drift. Only the main
        process reports.
        """
        if not self.is_main:
            return
        for name, value in scalars.items():
            self.writer.add_scalar(name, value, step)
        printed = [f"{name} {value:.4g}" for name, value in scalars.items()]
        print(" | ".join([heading] + printed))
        self.writer.flush()

    def resume(self) -> Checkpoint:
        """Restores the model, optimiser and scaler when --resume is set and
        there is a checkpoint, and returns it; empty for a fresh start.
        """
        if not self.arguments.resume:
            return {}
        path = self.arguments.checkpoint_path
        fallback = suffixed(path, ".previous")
        if self.is_main and not path.exists() and fallback.exists():
            # A crash between save_checkpoint's two renames leaves only the
            # fallback, which is moved back so the checkpoint path holds it.
            fallback.replace(path)
            print(f"checkpoint missing, restored it from {fallback}")
        if self.process_count > 1:
            distributed.barrier()
        if not path.exists():
            return {}
        checkpoint = load_checkpoint(path, self.device)
        plan_record = checkpoint.get("epoch_plan") or {}
        if not plan_record.get("designated_only", True):
            raise ValueError(
                f"{path} was trained on every eligible agent, not on the"
                " designated targets; start a fresh run instead"
            )
        model_state = checkpoint["model_state"]
        check_model_state(self.network, model_state, path)
        given_anchors = self.network.state_dict()[ANCHORS_KEY]
        stored_anchors = model_state[ANCHORS_KEY].to(given_anchors.device)
        if not torch.equal(stored_anchors, given_anchors):
            raise ValueError(
                f"{path} was trained with other anchors than"
                f" {self.arguments.anchors}; resume with the anchors it holds"
            )
        self.network.load_state_dict(model_state)
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scaler.load_state_dict(checkpoint["gradient_scaler_state"])
        completed = checkpoint["completed_epochs"]
        print(f"resuming {path}: {completed} epochs complete")
        return checkpoint

    def restore_plateau(self, record: dict | None) -> PlateauState | None:
        """The plateau state a resumed run carries on from, checked against
        this command line: a run trained one way is not resumed the other,
        and a fall already under way keeps its length. A branch copy saved
        as the flat phase ended takes any --decay-epochs.
        """
        path = self.arguments.checkpoint_path
        if self.rule is None and record is not None:
            raise ValueError(
                f"{path} was trained with --decay-on-plateau; resume it"
                " with the same plateau settings"
            )
        if self.rule is None:
            return None
        if record is None and self.completed_epochs:
            raise ValueError(
                f"{path} was trained without --decay-on-plateau; start"
                " a fresh run instead"
            )
        if record is None:
            return PlateauState.fresh()
        state = PlateauState(**record)
        fall = self.arguments.decay_epochs
        if state.fall_epochs is not None and state.fall_epochs != fall:
            raise ValueError(
                f"{path} is part way through a {state.fall_epochs}-epoch"
                f" fall; resume with --decay-epochs {state.fall_epochs}"
            )
        flat = state.flat_epochs
        if flat is not None and flat + fall > self.arguments.epochs:
            raise ValueError(
                f"{flat} flat epochs and a {fall}-epoch"
                f" fall need --epochs {flat + fall} or more"
            )
        return state

    @property
    def flat_epochs(self) -> int | None:
        """How long the flat phase lasted; None while it runs and in a run
        without a plateau rule.
        """
        return None if self.plateau is None else self.plateau.flat_epochs

    def planned_epochs(self) -> int:
        """The epochs this run trains in all: --epochs, or once the flat
        phase has ended, its length plus the fall.
        """
        if self.flat_epochs is None:
            return self.arguments.epochs
        return self.flat_epochs + self.arguments.decay_epochs

    def batch_settings(self, epoch_index: int) -> BatchSettings:
        arguments = self.arguments
        return BatchSettings(
            batch_size=arguments.batch_size // self.process_count,
            worker_count=arguments.workers,
            prefetch_batches=arguments.prefetch,
            seed=arguments.seed + epoch_index,
            # Waymo scores only its designated targets; most of the other
            # agents stand still, so they would swamp the loss.
            designated_only=True,
        )

    def plan_epochs(self, stored: dict[str, Any] | None) -> EpochPlan:
        """The optimiser steps in one epoch, which the learning-rate schedule is
        measured in, read from the checkpoint when the settings match.
        """
        settings = self.batch_settings(0)
        file_lines = []
        for path in self.all_paths:
            stat = path.stat()
            file_lines.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
        digest = hashlib.sha256("\n".join(file_lines).encode()).hexdigest()
        plan = EpochPlan(
            scenario_names_digest=digest,
            process_count=self.process_count,
            worker_count=settings.worker_count,
            batch_size=settings.batch_size,
            designated_only=settings.designated_only,
            steps_per_epoch=(stored or {}).get("steps_per_epoch"),
        )
        if plan._asdict() == stored:
            print("optimiser step count read from the checkpoint")
            return plan
        # Each process counts its own share of the files; every process
        # then stops at the smallest count, so none waits on another.
        count = self.smallest(pipeline.steps_per_epoch(self.paths, settings))
        epochs = self.arguments.epochs
        print(
            f"{count} optimiser steps per epoch,"
            f" {count * epochs} over {epochs} epochs"
        )
        return plan._replace(steps_per_epoch=count)

    def learning_rate_schedule(self) -> Schedule:
        """Warm-up and hold, then a fall after the flat phase or from
        --decay-from-epoch to the last planned epoch.
        """
        peak = self.arguments.learning_rate
        warmup_steps = self.arguments.warmup_steps
        epochs_before_fall = self.flat_epochs
        if self.arguments.decay_from_epoch is not None:
            epochs_before_fall = self.arguments.decay_from_epoch - 1
        if epochs_before_fall is None:
            return Schedule(peak, warmup_steps, None, None)
        steps = self.plan.steps_per_epoch
        # The fall starts no earlier than the end of warm-up, so the rate
        # never drops from the peak in one step.
        fall_start = max(epochs_before_fall * steps, warmup_steps)
        fall_end = self.planned_epochs() * steps
        return Schedule(peak, warmup_steps, fall_start, fall_end)

    def save(self, completed_epochs: int, suffix: str = "") -> None:
        """Writes the checkpoint, or with a suffix a copy beside it, so a save
        inside an epoch cannot replace the last finished one.
        """
        if not self.is_main:
            return
        state = {
            "model_state": self.network.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "gradient_scaler_state": self.scaler.state_dict(),
            "completed_epochs": completed_epochs,
            "code_version": layout.STAGING_CODE_VERSION,
            "epoch_plan": self.plan._asdict(),
        }
        if self.plateau is not None:
            state["plateau"] = self.plateau._asdict()
        path = self.arguments.checkpoint_path
        save_checkpoint(suffixed(path, suffix), state)
        if not suffix:
            self.saved_epochs = completed_epochs

    def optimise(self, total: Tensor, rate: float) -> OptimiserStep:
        """Sets this step's rate, then backward pass, gradient clip and
        optimiser step. A step with a non-finite gradient changes no weight.
        """
        clip = self.arguments.gradient_clip_norm
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.zero_grad()
        self.scaler.scale(total).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = self.network.parameters()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip))
        # A disabled scaler steps on any gradient, so a non-finite one is
        # skipped here instead.
        if not self.scaler.is_enabled() and not math.isfinite(norm):
            self.optimizer.zero_grad()
            return OptimiserStep(
                clipped=False, skipped=True, gradient_norm=norm
            )
        self.scaler.step(self.optimizer)
        # The scaler lowers its scale only when it skipped a step over
        # non-finite gradients, which is how skips are detected.
        scale_before = self.scaler.get_scale()
        self.scaler.update()
        skipped = self.scaler.get_scale() < scale_before
        # An infinite norm is larger than every clip; that step was skipped.
        clipped = math.isfinite(norm) and norm > clip
        return OptimiserStep(clipped, skipped, norm)

    def train_epoch(
        self, batches: Iterable[TargetInputs], epoch_index: int
    ) -> Scalars:
        """One pass over the data: forward and loss, the optimiser step and
        the monitor for each batch, then a log line every LOG_EVERY_BATCHES
        and a checkpoint every --checkpoint-every-seconds.
        """
        progress = EpochProgress(self.device)
        steps_before = epoch_index * self.plan.steps_per_epoch
        mixed_precision = self.scaler.is_enabled()
        last_checkpoint = time.perf_counter()
        wait_start = time.perf_counter()
        for host_batch in batches:
            progress.data_wait_seconds += time.perf_counter() - wait_start
            batch = host_batch.each(
                lambda array: array.to(self.device, non_blocking=True)
            )
            with torch.amp.autocast(self.device.type, enabled=mixed_precision):
                rounds = self.trainer(batch)
                losses = loss.round_loss_terms(rounds, batch)
            global_step = steps_before + progress.finite_batch_count
            rate = self.schedule.at(global_step)
            step = self.optimise(losses.total, rate)
            loss_is_finite = progress.record(losses, step, len(batch[0]))
            progress.monitor_batch(rounds[-1], batch)

            if progress.batch_count % LOG_EVERY_BATCHES == 0:
                scalars = progress.log_scalars(rate)
                heading = f"  batch {progress.batch_count}"
                self.report(heading, scalars, global_step + 1)

            seconds = time.perf_counter() - last_checkpoint
            if seconds >= self.arguments.checkpoint_every_seconds:
                if loss_is_finite:
                    self.save(epoch_index, ".periodic")
                last_checkpoint = time.perf_counter()
            # Every process stops at the same step count, so no process
            # waits for a gradient the others will never send.
            if progress.batch_count == self.plan.steps_per_epoch:
                break
            wait_start = time.perf_counter()
        return progress.epoch_scalars()

    def out_of_time(
        self, heading: str, completed: int, seconds_needed: float = 0.0
    ) -> bool:
        """Whether the session must end because seconds_needed more would not
        fit in --stop-after-seconds; says so when it must.
        """
        budget = self.arguments.stop_after_seconds
        elapsed = time.perf_counter() - self.launch_time
        if not self.main_decides(elapsed + seconds_needed >= budget):
            return False
        print(
            f"{heading}: {elapsed / SECONDS_PER_HOUR:.2f} h elapsed against a"
            " --stop-after-seconds budget of"
            f" {budget / SECONDS_PER_HOUR:.2f} h."
            f" {completed} of {self.planned_epochs()} epochs are complete and"
            f" {self.arguments.checkpoint_path} holds {self.saved_epochs}."
        )
        return True

    def begin_fall(self) -> None:
        """Fixes the fall's length in the checkpoint before its first epoch,
        so a later session cannot change it part way.
        """
        if self.flat_epochs is None or self.plateau.fall_epochs is not None:
            return
        fall_epochs = self.arguments.decay_epochs
        self.plateau = self.plateau._replace(fall_epochs=fall_epochs)
        self.save(self.completed_epochs)

    def finish_epoch(self, epoch: int, scalars: Scalars) -> bool:
        """Reports and scores finished epoch number epoch (from 1) and saves
        it. Returns whether the flat phase ended with it.
        """
        self.report(f"epoch {epoch}/{self.planned_epochs()}", scalars, epoch)
        holdout_ade = math.nan
        if self.holdout_paths and self.is_main:
            overall, by_type = self.evaluate_holdout()
            holdout_ade = overall["holdout/ade_80step"]
            self.report(f"held-out after epoch {epoch}", overall, epoch)
            self.report(f"held-out by type after epoch {epoch}", by_type, epoch)

        # Only an epoch whose weights are kept moves the plateau.
        total = scalars["epoch/loss_total"]
        if not math.isfinite(total):
            print(
                f"epoch {epoch} mean total loss {total},"
                f" checkpoint left as it was"
            )
            return False
        was_flat = self.plateau is not None and self.flat_epochs is None
        if was_flat:
            self.plateau = self.rule.after_epoch(
                self.plateau, epoch, holdout_ade
            )
        self.save(epoch)
        if not was_flat or self.flat_epochs is None:
            return False
        # Falls of other lengths can be resumed from this copy.
        self.save(epoch, ".flat")
        branch = suffixed(self.arguments.checkpoint_path, ".flat")
        print(
            f"flat phase ended after epoch {epoch}; {branch} keeps it."
            f" Resume to run the {self.arguments.decay_epochs}-epoch fall."
        )
        return True

    def run(self) -> None:
        """Trains the remaining epochs inside the time budget, checkpointing
        after each finished epoch. With --decay-on-plateau the session also
        ends where the flat phase does.
        """
        epoch_seconds = 0.0
        for epoch_index in range(self.completed_epochs, self.planned_epochs()):
            # Stop before an epoch that would not fit in the time budget,
            # since Kaggle ends a session without warning.
            epoch = epoch_index + 1
            heading = f"STOPPING BEFORE EPOCH {epoch}"
            if self.out_of_time(heading, epoch_index, epoch_seconds):
                return
            self.begin_fall()
            epoch_start = time.perf_counter()
            settings = self.batch_settings(epoch_index)
            batches = pipeline.batches(self.paths, settings)
            scalars = self.train_epoch(batches, epoch_index)
            epoch_seconds = time.perf_counter() - epoch_start
            if self.finish_epoch(epoch, scalars):
                return
            if self.out_of_time("STOPPING EARLY", epoch):
                return
        print(
            f"done: {self.arguments.checkpoint_path} holds"
            f" {self.saved_epochs} epochs"
        )


if __name__ == "__main__":
    faulthandler.dump_traceback_later(
        STACK_DUMP_SECONDS, repeat=True, file=sys.stderr
    )
    # The Kaggle launcher sends SIGUSR1 before it kills a run that passed
    # its deadline, so the log shows where the run was.
    faulthandler.register(signal.SIGUSR1, file=sys.stderr)
    # Kaggle pipes stdout to its log, so each line is flushed as printed.
    sys.stdout.reconfigure(line_buffering=True)
    # Only the main process prints; the others would repeat every line,
    # and print() writes nothing while sys.stdout is None.
    printing = contextlib.nullcontext()
    if os.environ.get("RANK", "0") != "0":
        printing = contextlib.redirect_stdout(None)
    with printing:
        TrainingRun(parse_arguments()).run()
    if distributed.is_initialized():
        distributed.destroy_process_group()
