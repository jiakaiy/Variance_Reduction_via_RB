from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np
import torch
from rb_diffusion_rl.runtime import derive_seed, wait_for_gpu
from rb_diffusion_rl.policy.sampling import sample_action, topk_candidates
from rb_diffusion_rl.rewards.scoring import (
    REWARD_FUNCTIONS, rewards_per_func, grade_completions, rloo_advantages,
)


@dataclass
class Step:
    input_ids: torch.Tensor
    positions: torch.Tensor
    cand_ids: torch.Tensor
    cand_logits: torch.Tensor
    sampled_idx: list
    selected: list
    topk_mass: list
    topk_gap: list


@dataclass
class Trajectory:
    steps: list
    completion_ids: list
    completion: str
    reward_info: dict


@dataclass
class Group:
    task: dict
    model_version: int
    sampler: str
    seed: int
    trajectories: list
    advantages: np.ndarray
    seconds: float
    num_generations: int | None = None  # Global group size for distributed training.


@torch.no_grad()
def generate_completions(
    model, task, args, seed, sampler=None, num_generations=None, reward_function=None,
    *, rollout_start=None,
):
    """Generate independent answers to one prompt and retain each pre-action state.

    An explicit rollout_start denotes a shard. Use global rollout indices for
    seeding and let the trainer compute RLOO after gathering all rewards.
    """
    start = time.perf_counter()
    sampler = args.sampler if sampler is None else sampler
    num_generations = args.num_generations if num_generations is None else num_generations
    reward_function = args.reward_function if reward_function is None else reward_function
    if num_generations < 0 or (num_generations == 0 and rollout_start is None):
        raise ValueError("Only a distributed shard may be empty")

    prompt_ids = model.tokenize_prompt(task, args)
    prompt_length = len(prompt_ids)
    gen_length = args.max_completion_length
    initial = torch.tensor(prompt_ids + [model.mask_id] * gen_length, dtype=torch.long)
    trajectories = []
    for first in range(0, num_generations, args.generation_batch_size):
        batch_size = min(args.generation_batch_size, num_generations - first)
        input_ids = initial.repeat(batch_size, 1)
        steps = [[] for _ in range(batch_size)]
        step_idx = 0
        for block_start in range(0, gen_length, args.block_length):
            left = prompt_length + block_start
            positions = torch.arange(left, left + args.block_length).repeat(batch_size, 1)
            while positions.shape[1]:
                # Active counts agree across rows, but their absolute positions can differ.
                logits = model.get_logits(input_ids, positions)
                cand_logits, cand_ids, mass, gap = topk_candidates(logits, args, model.mask_id)
                del logits
                before = input_ids.clone()
                remaining = torch.ones_like(positions, dtype=torch.bool)
                for row in range(batch_size):
                    i = (rollout_start or 0) + first + row
                    rng = torch.Generator().manual_seed(derive_seed("action", seed, i, step_idx))
                    sampled_idx, selected = sample_action(
                        cand_logits[row], args.num_transfer_tokens, rng,
                        args.temperature, args.selection_temperature, sampler == "state_only",
                    )
                    steps[row].append(Step(
                        before[row], positions[row], cand_ids[row], cand_logits[row],
                        sampled_idx, selected, mass[row].tolist(), gap[row].tolist(),
                    ))
                    for j in selected:
                        input_ids[row, positions[row, j]] = cand_ids[row, j, sampled_idx[j]]
                        remaining[row, j] = False
                positions = positions[remaining].view(batch_size, -1)
                step_idx += 1

        for row, completion_ids in enumerate(input_ids[:, prompt_length:].tolist()):
            if model.mask_id in completion_ids:
                raise RuntimeError("Incomplete answer")
            completion = model.decode(completion_ids)
            reward = grade_completions(completion, task, reward_function, args.shaping_weight)
            trajectories.append(Trajectory(steps[row], completion_ids, completion, reward))

    advantages = (
        rloo_advantages([t.reward_info["reward"] for t in trajectories])
        if rollout_start is None and len(trajectories) > 1
        else np.empty(0, dtype=np.float64)
    )
    wait_for_gpu(model.device)
    return Group(
        task, model.model_version, sampler, seed, trajectories, advantages,
        time.perf_counter() - start,
    )


def _cutoff_gaps(gaps):
    """Preserve positions in action logs. None means no usable K-to-(K+1) gap."""
    if gaps is not None:
        for gap in gaps:
            yield float(gap) if gap is not None and math.isfinite(gap) and gap >= 0 else None


def gap_counts(group):
    """Count eligible positions, preserving exact ties and excluding unavailable cutoffs."""
    positive = zero = 0
    for trajectory in group.trajectories:
        for step in trajectory.steps:
            for gap in _cutoff_gaps(getattr(step, "topk_gap", None)):
                if gap is None:
                    continue
                if gap > 0:
                    positive += 1
                else:
                    zero += 1
    return positive, zero


def group_to_dict(group, actions=False):
    rows = []
    for t in group.trajectories:
        row = {"completion_ids": t.completion_ids, "text": t.completion, **t.reward_info}
        if actions:
            row["actions"] = [
                {
                    "positions": s.positions.tolist(),
                    "sampled_idx": s.sampled_idx,
                    "selected": s.selected,
                    "committed": [int(s.cand_ids[j, s.sampled_idx[j]]) for j in s.selected],
                    "topk_mass": s.topk_mass,
                    "topk_gap": list(_cutoff_gaps(getattr(s, "topk_gap", None))),
                }
                for s in t.steps
            ]
        rows.append(row)
    return {
        "task_id": group.task["id"],
        "difficulty_proxy": group.task.get("difficulty_proxy"),
        "model_version": group.model_version,
        "sampler": group.sampler,
        "seed": group.seed,
        "answers": rows,
        "advantages": group.advantages.tolist(),
        "seconds": group.seconds,
    }


def sampler_diagnostics(group, args):
    topk_mass = []
    topk_gap = []
    entropy = []
    steps = []
    for trajectory in group.trajectories:
        steps.append(len(trajectory.steps))
        for step in trajectory.steps:
            topk_mass.extend(step.topk_mass)
            gaps = _cutoff_gaps(getattr(step, "topk_gap", None))
            topk_gap.extend(g for g in gaps if g is not None)
            probs = torch.softmax(step.cand_logits.double() / args.temperature, -1)
            entropy.extend((-(probs * probs.clamp_min(1e-300).log()).sum(-1)).tolist())
    return {
        "steps_per_trajectory": steps,
        "topk_mass_mean": float(np.mean(topk_mass)) if topk_mass else None,
        "support_mass_min": float(np.min(topk_mass)) if topk_mass else None,
        "topk_cutoff_gap_min": float(np.min(topk_gap)) if topk_gap else None,
        "proposal_entropy_mean_nats": float(np.mean(entropy)) if entropy else None,
    }


def rescore_group(group, args):
    out = {}
    reward_functions = REWARD_FUNCTIONS if group.task["dataset"] == "countdown" else REWARD_FUNCTIONS[:2]
    scores = [rewards_per_func(t.completion, group.task, args.shaping_weight) for t in group.trajectories]
    base = group_to_dict(group)
    for name in reward_functions:
        row = dict(base)
        row["answers"] = [
            {
                "completion_ids": t.completion_ids,
                "text": t.completion,
                **results[name],
            }
            for t, results in zip(group.trajectories, scores)
        ]
        row["advantages"] = rloo_advantages([v["reward"] for v in row["answers"]]).tolist()
        row["reward_function"] = name
        out[name] = row
    return out


def generate_greedy(model, task, args, draws=1):
    """EVAL ONLY. Full-vocabulary greedy tokens + deterministic confidence positions.
    No log-probs/gradients. Not an RL estimator. This is a paper-inspired control,
    not a claim of exact AGRPO reproduction (same independent R4 math grader).
    """
    start = time.perf_counter()
    prompt_ids = model.tokenize_prompt(task, args)
    prompt_length = len(prompt_ids)
    trajectories = []
    with torch.no_grad():
        for _ in range(draws):
            input_ids = torch.tensor(
                prompt_ids + [model.mask_id] * args.max_completion_length, dtype=torch.long
            )
            for block_start in range(0, args.max_completion_length, args.block_length):
                masked = list(range(prompt_length + block_start, prompt_length + block_start + args.block_length))
                while masked:
                    positions = torch.tensor(masked)
                    logits = model.get_logits(input_ids, positions).double()
                    logits[:, model.mask_id] = -torch.inf
                    logq = torch.log_softmax(logits, -1)
                    x0 = logq.argmax(-1)
                    confidence = logq.gather(-1, x0[:, None]).squeeze(-1)
                    selected = torch.topk(
                        confidence, min(args.num_transfer_tokens, len(masked))
                    ).indices.tolist()
                    for j in selected:
                        input_ids[masked[j]] = int(x0[j])
                    masked = [p for j, p in enumerate(masked) if j not in selected]
            completion_ids = input_ids[prompt_length:].tolist()
            completion = model.decode(completion_ids)
            trajectories.append(
                Trajectory(
                    [], completion_ids, completion, grade_completions(completion, task, "outcome", args.shaping_weight)
                )
            )
    wait_for_gpu(model.device)
    return Group(
        task,
        model.model_version,
        "greedy_confidence_eval_only",
        0,
        trajectories,
        np.zeros(draws, dtype=np.float64),
        time.perf_counter() - start,
    )
