"""One full-trajectory REINFORCE update for all arms. Rank zero owns persistence."""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import json
import math
import os
import signal
import time

import numpy as np
import torch
from accelerate import Accelerator, PartialState
from accelerate.utils import broadcast_object_list, gather_object, reduce

from rb_diffusion_rl.evaluation.evaluator import EvaluationInterrupted, evaluate
from rb_diffusion_rl.models.lora import load_lora_weights
from rb_diffusion_rl.policy.estimators import reset_quadrature_stats, get_quadrature_stats
from rb_diffusion_rl.rewards.scoring import rloo_advantages
from rb_diffusion_rl.rollout import generate_completions, group_to_dict, gap_counts
from rb_diffusion_rl.runtime import append_row, save_json, restore_rng, save_rng, derive_seed, wait_for_gpu, json_hash
from rb_diffusion_rl.training.checkpoint import (
    lora_hash, load_checkpoint, truncate_logs, resume_key, out_paths,
    save_checkpoint, save_milestone, check_out_dir,
)
from rb_diffusion_rl.training.policy_gradient import accumulate_grads
from rb_diffusion_rl.training.tracking import Tracker, open_tracker, preserve_rng


def train(model, args, train_tasks, eval_tasks, data_dir, output_dir, resume=False):
    """One optimizer step per global group, independent of the number of replay batches."""
    run = TrainingSession(model, args, eval_tasks, data_dir, output_dir, resume)
    with run.session(resume):
        run.maybe_evaluate()
        while run.has_budget():
            step_start = time.perf_counter()
            step_rng = save_rng()
            reset_quadrature_stats()

            groups = generate_groups(model, args, train_tasks, run.global_step)
            if run.stop_requested():
                restore_rng(step_rng)
                break

            metrics = compute_gradients(model, args, groups)
            if run.stop_requested():
                restore_rng(step_rng)
                break

            optimizer_step(model, run.optimizer, metrics)
            run.global_step += 1
            run.log_and_save(groups, metrics, step_start)
            if run.stop_requested():
                break
            run.maybe_evaluate()

        return run.finish()


def generate_groups(model, args, train_tasks, global_step):
    """Select each prompt once globally. Shard answers using their original indices."""
    rank = PartialState().process_index
    world_size = PartialState().num_processes
    num_generations = args.num_generations_at(global_step)
    first = num_generations * rank // world_size
    last = num_generations * (rank + 1) // world_size
    groups = []
    for j in range(args.prompts_per_update):
        task = train_tasks[derive_seed("train-prompt", args.seed, global_step, j) % len(train_tasks)]
        group = generate_completions(
            model, task, args, derive_seed("train-rollout", args.seed, global_step, j),
            num_generations=last - first, rollout_start=first if world_size > 1 else None,
        )
        if world_size > 1:
            # Each rank writes disjoint slots. Only the small global reward vector is needed here.
            rewards = torch.zeros(num_generations, dtype=torch.float64)
            rewards[first:last] = torch.tensor(
                [t.reward_info["reward"] for t in group.trajectories], dtype=torch.float64
            )
            rewards = reduce(rewards.to(model.device), reduction="sum")
            group.advantages = rloo_advantages(rewards.cpu().numpy())[first:last]
            group.num_generations = num_generations
        groups.append(group)
    return groups


def compute_gradients(model, args, groups):
    _, metrics = accumulate_grads(model, groups, args)
    metrics.update(get_quadrature_stats())
    if not metrics["decisions"]:
        metrics["zero_coefficient_backward_skipped"] = True
    return metrics


def optimizer_step(model, optimizer, metrics):
    wait_for_gpu(model.device)
    started = time.perf_counter()
    optimizer.step()
    wait_for_gpu(model.device)
    metrics["optimizer_seconds"] = time.perf_counter() - started
    model.model_version += 1


class TrainingSession:
    """One process's run state. Only rank zero evaluates and commits files."""

    def __init__(self, model, args, eval_tasks, data_dir, output_dir, resume):
        self.accelerator = Accelerator(mixed_precision="no", gradient_accumulation_steps=1)
        self.rank = self.accelerator.process_index
        self.world_size = self.accelerator.num_processes
        self.model, self.args = model, args
        self.paths = paths = out_paths(output_dir)
        self.eval_seed = args.seed if args.eval_seed is None else args.eval_seed
        if not self.rank:
            check_out_dir(output_dir, args, resume)
        self.eval_tasks = eval_tasks[:args.num_eval_tasks]
        if len(self.eval_tasks) != args.num_eval_tasks:
            raise ValueError(f"Need exactly {args.num_eval_tasks} validation questions")
        self.run_id = resume_key(model, args, data_dir)
        self.run_id["validation"] = json_hash(self.eval_tasks)
        # No DDP: accumulate_grads already sums one packed gradient over all workers.
        optimizer = torch.optim.AdamW(
            [p for _, p in model.lora_params], lr=args.learning_rate, betas=tuple(args.adam_betas), weight_decay=0.0
        )
        self.optimizer = self.accelerator.prepare_optimizer(optimizer, device_placement=False)
        self.global_step, self.previous_seconds, self.state = _initialize(
            model, self.optimizer, args, paths, self.run_id, resume, self.rank, self.world_size
        )
        if not self.rank:
            save_json(paths["root"] / "resolved_config.json", args.dict())
            if not resume:
                save_json(paths["root"] / "identity.json", self.run_id)
        self.start = time.perf_counter()
        self.deadline, self.stop_flag = _deadline(args), StopFlag()

    def elapsed_seconds(self):
        return self.previous_seconds + time.perf_counter() - self.start

    def has_budget(self):
        if self.stop_requested(self.state["last_update_seconds"]):
            return False
        if self.args.mode == "steps":
            return self.global_step < self.args.max_steps
        done = self.elapsed_seconds() >= self.args.time_budget_seconds
        return not broadcast_object_list([done])[0]

    def stop_requested(self, next_work=0.0, *, local=False):
        if self.deadline is not None and time.time() + self.args.shutdown_margin_seconds + next_work >= self.deadline:
            self.stop_flag.stop = True
        if local or self.world_size == 1:
            return self.stop_flag.stop
        if self.stop_flag.stop:
            self.accelerator.set_trigger()
        # A signal received during this collective is observed on the next check.
        agreed = self.accelerator.check_trigger()
        if agreed:
            self.stop_flag.stop = True
        return agreed

    @contextmanager
    def session(self, resume):
        handlers = {sig: signal.signal(sig, self.stop_flag.handle) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        self.tracker = Tracker()
        self.pending_logs = []
        try:
            if not self.rank:
                self.save_latest()
                if not resume:
                    save_milestone(self.paths, self.global_step)
                self.tracker = open_tracker(self.args, self.paths["root"])
            yield
        except BaseException:
            if not self.rank:
                self.tracker.finish("failed")
                # The CLI records the traceback. Only elapsed time survives a failed update.
                save_json(self.paths["logs"] / "interrupted.json", {
                    "failed": True, "training_seconds": self.elapsed_seconds(),
                })
            raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def save_latest(self):
        save_checkpoint(self.paths["latest"], self.model, self.optimizer, self.run_id,
                        self.global_step, self.elapsed_seconds(), self.state)
        # Never publish a step that could roll back on resume. At most 100 scalar rows.
        for row in self.pending_logs:
            self.tracker.log_step(row)
        self.pending_logs.clear()

    def append(self, name, **row):
        self.state["log_offsets"][name] = append_row(
            self.paths["logs"] / name, {"global_step": self.global_step, **row}
        )

    def log_and_save(self, groups, metrics, step_start):
        records, positive, zero = _update_records(groups, metrics, self.state, self.world_size)
        if self.rank:
            return
        row = _update_metrics(self.model, records, metrics, positive, zero)
        row.update(global_step=self.global_step, seconds=time.perf_counter() - step_start,
                   training_seconds=self.elapsed_seconds())
        self.state["last_update_seconds"] = row["seconds"]
        self.append("updates.jsonl", **row)
        self.append("training_answers.jsonl", groups=records)
        self.pending_logs.append(row)
        self.state["pending_eval"] = self.global_step % self.args.eval_steps == 0
        if (self.state["pending_eval"] or self.global_step % self.args.save_steps == 0
                or self.global_step % 100 == 0):
            self.save_latest()
            save_milestone(self.paths, self.global_step)

    def maybe_evaluate(self):
        if self.rank or not self.state["pending_eval"] or self.stop_requested(local=True):
            return
        try:
            with preserve_rng():
                report = evaluate(
                    self.model, self.eval_tasks, self.args, self.paths["evaluation"] / f"update_{self.global_step:04d}",
                    self.args.reward_function, seed=self.eval_seed, resume=True, training_step=self.global_step,
                    stop_requested=partial(self.stop_requested, local=True),
                )
        except EvaluationInterrupted:
            self.stop_flag.stop = True
            return
        self.state["last_eval"] = self.global_step
        self.state["pending_eval"] = False
        seconds = self.elapsed_seconds()
        self.append("learning_curves.jsonl", seconds=seconds, report=report)
        self.save_latest()
        self.tracker.log_eval(self.global_step, report, seconds)

    def finish(self):
        result = None
        if not self.rank:
            if not self.stop_flag.stop and self.state["last_eval"] != self.global_step:
                self.state["pending_eval"] = True
                self.save_latest()
                self.maybe_evaluate()
            if self.stop_flag.stop:
                self.save_latest()
                self.tracker.finish("interrupted")
                result = {"interrupted": True, "global_step": self.global_step}
                save_json(self.paths["logs"] / "interrupted.json", {**result, "training_seconds": self.elapsed_seconds()})
            else:
                self.tracker.finish("completed")
                summary = self.paths["evaluation"] / f"update_{self.global_step:04d}" / "summary.json"
                result = _completed(self.model, self.args, self.state, self.global_step, self.elapsed_seconds(), summary)
                save_json(self.paths["root"] / "completed.json", result)
        return broadcast_object_list([result])[0]


def _update_records(groups, metrics, state, world_size):
    """Collect only log rows, gap counts and per-rank RNG, never full replay states."""
    records = [group_to_dict(g) for g in groups]
    counts = [gap_counts(g) for g in groups]
    positive, zero = map(sum, zip(*counts))
    if world_size == 1:
        return records, positive, zero

    parts = gather_object([(records, positive, zero, metrics, save_rng())])
    state["rank_rng"] = [p[4] for p in parts]
    for j, row in enumerate(records):
        shards = [p[0][j] for p in parts]
        for key in ("answers", "advantages"):
            row[key] = [item for shard in shards for item in shard[key]]
        row["seconds"] = max(shard["seconds"] for shard in shards)
    # Times are the slowest rank per phase. Gradients have already been summed.
    for key in ("surrogate", "decisions", "quadrature_recovery_calls"):
        metrics[key] = sum(p[3].get(key, 0) for p in parts)
    for key in metrics:
        if key.startswith("max_") or key.endswith("seconds"):
            metrics[key] = max(p[3][key] for p in parts)
    metrics["zero_coefficient_backward_skipped"] = not metrics["decisions"]
    return records, sum(p[1] for p in parts), sum(p[2] for p in parts)


def _update_metrics(model, records, metrics, positive, zero):
    results = [t for group in records for t in group["answers"]]
    eligible = positive + zero
    return {
        "metrics": metrics,
        "reward": float(np.mean([r["reward"] for r in results])),
        "accuracy": float(np.mean([r["correct"] for r in results])),
        "rollout_count": len(results),
        "nonzero_advantage_group_rate": float(np.mean([
            np.any(np.abs(group["advantages"]) > 1e-12) for group in records
        ])),
        "rollout_seconds": sum(group["seconds"] for group in records),
        "topk_eligible_positions": eligible,
        "topk_nonzero_gap_fraction": positive / eligible if eligible else None,
        "topk_zero_gap_fraction": zero / eligible if eligible else None,
        "lora_A_norm": float(sum(
            p.detach().float().square().sum() for n, p in model.lora_params if n.endswith("lora_A")
        ).sqrt()),
        "lora_B_norm": float(sum(
            p.detach().float().square().sum() for n, p in model.lora_params if n.endswith("lora_B")
        ).sqrt()),
    }


def _initialize(model, optimizer, args, paths, run_id, resume, rank, world_size):
    """All replicas read the same committed checkpoint before rank zero can replace it."""
    global_step, previous_seconds = 0, 0.0
    output_dir = paths["root"]
    state = {
        "pending_eval": True,
        "last_eval": None,
        "last_update_seconds": 0.0,
        "elapsed_is_lower_bound": False,
        "log_offsets": dict.fromkeys(("updates.jsonl", "training_answers.jsonl", "learning_curves.jsonl"), 0),
    }
    if resume:
        checkpoint = load_checkpoint(paths["latest"])
        if checkpoint.get("format_version") != 4 or checkpoint["identity"] != run_id:
            raise RuntimeError("Resume requires this version's checkpoint and matching config/model/data")
        previous_limit = json.loads((output_dir / "resolved_config.json").read_text())["max_steps"]
        if args.mode == "steps" and args.max_steps < max(previous_limit, checkpoint["global_step"]):
            raise ValueError("Resume cannot reduce max_steps. Use the original or a larger budget.")
        state = checkpoint["lifecycle"]
        rank_rng = checkpoint["rng"]
        if world_size != len(rank_rng):
            raise ValueError("Resume requires the same world size for per-rank RNG restoration")
        load_lora_weights(model.lora_params, checkpoint["adapter"])
        model.model_version = checkpoint["model_version"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(rank_rng[rank])
        global_step, previous_seconds = checkpoint["global_step"], checkpoint["elapsed_training_seconds"]
    elif model.model_version != 0:
        raise RuntimeError("Fresh training requires a fresh model")

    if world_size > 1:
        parts = gather_object([(run_id, global_step, args.max_steps, save_rng())])
        if any(p[:3] != parts[0][:3] for p in parts):
            raise RuntimeError("Distributed workers loaded different runs")
        state["rank_rng"] = [p[3] for p in parts]

    if resume and rank == 0:
        truncate_logs(paths, state["log_offsets"])
        save_milestone(paths, global_step)  # Recover the original bytes before replacing latest.pt.
        # A hard kill leaves no terminal time, so lost work cannot be charged.
        status_file = output_dir / "completed.json"
        if not status_file.exists():
            status_file = paths["logs"] / "interrupted.json"
        if status_file.exists():
            previous_seconds = max(previous_seconds, json.loads(status_file.read_text())["training_seconds"])
            status_file.unlink()
        else:
            state["elapsed_is_lower_bound"] = True
    return global_step, previous_seconds, state


def _completed(model, args, state, global_step, total, summary):
    world_size = PartialState().num_processes
    return {
        "completed": True,
        "world_size": world_size,
        "allocated_gpu_hours": total * world_size / 3600 if model.device.type == "cuda" else None,
        "global_step": global_step,
        "training_seconds": total,
        "elapsed_is_lower_bound": state["elapsed_is_lower_bound"],
        "final_validation": json.loads(summary.read_text()),
        "final_adapter_sha256": lora_hash(model.lora_params),
        "mode": args.mode,
        "budget_overrun_seconds": (
            max(0.0, total - args.time_budget_seconds) if args.mode == "time" else None
        ),
        "strict_time_match_within_5pct": (
            total <= 1.05 * args.time_budget_seconds if args.mode == "time" else None
        ),
    }


class StopFlag:
    def __init__(self):
        self.stop = False

    def handle(self, *_):
        self.stop = True


def _deadline(args):
    deadlines = []
    if args.session_walltime_seconds:
        job_start = float(os.environ.get("RB_JOB_START_TIME", time.time()))
        deadlines.append(job_start + args.session_walltime_seconds)
    slurm_end = os.environ.get("SLURM_JOB_END_TIME")
    if slurm_end:
        try:
            if math.isfinite(float(slurm_end)):
                deadlines.append(float(slurm_end))
        except ValueError:
            pass
    return min(deadlines) if deadlines else None
