"""Fresh on-policy denoising states from one unchanged checkpoint."""

import hashlib
import json
import time
from pathlib import Path

import torch

from rb_diffusion_rl import ALGORITHM_VERSION

from rb_diffusion_rl.rollout import generate_completions, group_to_dict, Step, _cutoff_gaps
from rb_diffusion_rl.policy.sampling import topk_candidates
from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.runtime import (
    save_torch,
    save_json,
    json_hash,
    restore_rng,
    save_rng,
    derive_seed,
    file_hash,
)


def default_stages(args):
    """Prespecified early/middle/final stages; never select by observed reward."""
    k = args.num_transfer_tokens
    middle = max(k, (args.block_length // (2 * k)) * k)
    return sorted({args.block_length, middle, args.num_transfer_tokens}, reverse=True)


def default_blocks(args):
    count = args.max_completion_length // args.block_length
    return sorted({0, (count - 1) // 2, count - 1})


def select_tasks(tasks, count, seed):
    """A fixed hash subset, chosen before any rollout/reward/gradient is observed."""
    if count < 1 or count > len(tasks):
        raise ValueError("--tasks must be between 1 and the number of training tasks")
    ids = [str(t["id"]) for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training task IDs")
    return sorted(
        tasks, key=lambda t: (derive_seed("diagnostic-task", seed, str(t["id"])), str(t["id"]))
    )[:count]


def state_digest(step, checkpoint_hash, sampler, args):
    h = hashlib.sha256()
    h.update(
        json_hash(
            {
                "checkpoint": checkpoint_hash,
                "sampler": sampler,
                "temperature": args.temperature,
                "selection_temperature": args.selection_temperature,
                "num_transfer_tokens": args.num_transfer_tokens,
            }
        ).encode()
    )
    for tensor in (step.input_ids, step.positions, step.cand_ids, step.cand_logits):
        x = tensor.detach().cpu().contiguous()
        h.update(str((str(x.dtype), tuple(x.shape))).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def states_from_group(group, args, metadata, blocks, active_counts, trajectory_indices, origin):
    states = []
    steps_per_block = args.block_length // args.num_transfer_tokens
    total_steps = args.max_completion_length // args.num_transfer_tokens
    for ti in trajectory_indices:
        if ti < 0 or ti >= len(group.trajectories):
            raise ValueError("Requested trajectory index is outside this rollout group")
        trajectory = group.trajectories[ti]
        if len(trajectory.steps) != total_steps:
            raise RuntimeError("Unexpected number of steps in unchanged sampler")
        for si, step in enumerate(trajectory.steps):
            block = si // steps_per_block
            count = len(step.positions)
            if block not in blocks or count not in active_counts:
                continue
            states.append(
                {
                    "state_id": state_digest(
                        step, metadata.get("adapter_sha256"), group.sampler, args
                    ),
                    "visit_id": f"{group.task['id']}:{group.seed}:{ti}:{si}",
                    "task_id": str(group.task["id"]),
                    "source_group": group.seed,
                    "trajectory_index": ti,
                    "step_index": si,
                    "block_index": block,
                    "active_count": count,
                    "stage_fraction": si / max(1, total_steps - 1),
                    "within_block_fraction": (args.block_length - count)
                    / max(1, args.block_length - args.num_transfer_tokens),
                    "input_ids": step.input_ids.clone().cpu(),
                    "positions": step.positions.clone().cpu(),
                    "cand_ids": step.cand_ids.clone().cpu(),
                    "cand_logits": step.cand_logits.clone().cpu(),
                    "topk_mass": list(step.topk_mass),
                    "topk_gap": list(_cutoff_gaps(step.topk_gap)),
                    "original_proposals": list(step.sampled_idx),
                    "original_order": list(step.selected),
                    "original_advantage": float(group.advantages[ti]),
                    "original_reward": float(trajectory.reward_info["reward"]),
                    "origin": origin,
                }
            )
    return states


def initial_state(model, task, args, metadata, visit_seed):
    """One forward at the exact first input of the unchanged full-length sampler.

    All max_completion_length masks remain present. Reducing completion length to
    save work would change a bidirectional model's state and is not done here.
    No terminal reward or advantage is fabricated for this prefix-only capture.
    """
    prompt_ids = model.tokenize_prompt(task, args)
    input_ids = torch.tensor(prompt_ids + [model.mask_id] * args.max_completion_length, dtype=torch.long)
    positions = torch.arange(len(prompt_ids), len(prompt_ids) + args.block_length, dtype=torch.long)
    with torch.no_grad():
        logits = model.get_logits(input_ids, positions)
        values, ids, mass, gap = topk_candidates(logits, args, model.mask_id)
        del logits
    step = Step(input_ids, positions, ids, values, [], [], mass.tolist(), gap.tolist())
    return {
        "state_id": state_digest(step, metadata.get("adapter_sha256"), args.sampler, args),
        "visit_id": f"{task['id']}:{visit_seed}:initial",
        "task_id": str(task["id"]),
        "source_group": None,
        "trajectory_index": None,
        "step_index": 0,
        "block_index": 0,
        "active_count": args.block_length,
        "stage_fraction": 0.0,
        "within_block_fraction": 0.0,
        "input_ids": input_ids,
        "positions": positions,
        "cand_ids": ids,
        "cand_logits": values,
        "topk_mass": mass.tolist(),
        "topk_gap": list(_cutoff_gaps(step.topk_gap)),
        "original_proposals": None,
        "original_order": None,
        "original_advantage": None,
        "original_reward": None,
        "origin": "fresh_initial_training_input_only_no_terminal_rollout",
    }


def capture_states(
    model,
    tasks,
    args,
    output_dir,
    metadata,
    *,
    task_count=2,
    groups_per_task=1,
    blocks=None,
    active_counts=None,
    trajectory_indices=(0,),
    seed=20261128,
    resume=False,
    initial_only=False,
):
    """Capture prespecified visits at complete on-policy rollout-group boundaries."""
    args.validate()
    if model.model.training:
        raise ValueError("Diagnostics require the model in eval mode")
    if not tasks or any(task.get("dataset") != args.dataset for task in tasks):
        raise ValueError("Capture requires nonempty, matching prepared train tasks")
    if groups_per_task < 1:
        raise ValueError("groups_per_task must be positive")
    if initial_only:
        if (
            groups_per_task != 1
            or list(trajectory_indices) != [0]
            or blocks not in (None, [0], (0,))
            or active_counts not in (None, [args.block_length], (args.block_length,))
        ):
            raise ValueError(
                "initial_only does not accept other stage/group/trajectory overrides"
            )
        blocks, active_counts = [0], [args.block_length]
    blocks = default_blocks(args) if blocks is None else sorted(set(blocks))
    active_counts = (
        default_stages(args) if active_counts is None else sorted(set(active_counts), reverse=True)
    )
    trajectory_indices = sorted(set(trajectory_indices))
    if not blocks or any(b < 0 or b >= args.max_completion_length // args.block_length for b in blocks):
        raise ValueError("Invalid block selection")
    if not active_counts or any(
        n < args.num_transfer_tokens or n > args.block_length or n % args.num_transfer_tokens for n in active_counts
    ):
        raise ValueError("active_counts must be reachable by the original num_transfer_tokens/block schedule")
    if not trajectory_indices or any(i < 0 or i >= args.num_generations for i in trajectory_indices):
        raise ValueError("Invalid trajectory selection")
    chosen = select_tasks(tasks, task_count, seed)
    requests = [
        (task, derive_seed("state-capture", seed, str(task["id"]), j))
        for task in chosen
        for j in range(groups_per_task)
    ]
    origin = (
        "fresh_initial_training_input_only_no_terminal_rollout"
        if initial_only
        else "fresh_on_policy_training_distribution_not_historical"
    )
    initial = lora_hash(model.lora_params)
    if metadata.get("adapter_sha256") != initial:
        raise RuntimeError("Capture metadata does not identify the loaded LoRA parameters")
    spec = {
        "schema": 1,
        "config": args.dict(),
        "sampler": args.sampler,
        "metadata": metadata,
        "origin": origin,
        "capture_settings": {
            "blocks": blocks,
            "active_counts": active_counts,
            "trajectory_indices": trajectory_indices,
            "seed": seed,
            "task_count": task_count,
            "groups_per_task": groups_per_task,
            "initial_only": initial_only,
        },
        "requests": [{"task_id": str(task["id"]), "seed": group_seed} for task, group_seed in requests],
        "algorithm_version": ALGORITHM_VERSION,
    }
    spec = json.loads(json.dumps(spec))
    run_id = json_hash(spec)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    ip = root / "capture_identity.json"
    if ip.exists():
        if not resume:
            raise FileExistsError("Capture exists; use --resume with the identical invocation")
        if json.loads(ip.read_text()) != spec:
            raise RuntimeError("Capture identity changed; use a new diagnostic directory")
    else:
        if any(root.glob("group_*.pt")):
            raise RuntimeError("Orphan capture records without identity")
        save_json(ip, spec)
    original_rng = save_rng()
    start = time.perf_counter()
    try:
        states = []
        for index, (task, group_seed) in enumerate(requests):
            path = root / f"group_{index:04d}.pt"
            if not path.exists():
                group = None
                if initial_only:
                    group_states = [initial_state(model, task, args, metadata, group_seed)]
                else:
                    group = generate_completions(
                        model, task, args, group_seed, reward_function=args.reward_function
                    )
                    group_states = states_from_group(
                        group, args, metadata, blocks, active_counts, trajectory_indices, origin
                    )
                if not group_states:
                    raise RuntimeError("Prespecified state selection is empty")
                save_torch(path, {
                    "identity": run_id,
                    "states": group_states,
                    "rollout": group_to_dict(group, actions=True) if group is not None else None,
                })
            states.extend(torch.load(path, map_location="cpu", weights_only=False)["states"])
        cache = {
            "schema": 1,
            "identity": spec,
            "states": states,
        }
        save_torch(root / "states.pt", cache)
        summary = {
            "schema": 1,
            "completed": True,
            "state_count": len(states),
            "distinct_state_count": len({s["state_id"] for s in states}),
            "state_cache": "states.pt",
            "cache_sha256": file_hash(root / "states.pt"),
            "identity_sha256": run_id,
            "origin": origin,
            "elapsed_this_session_seconds": time.perf_counter() - start,
            "group_count": 0 if initial_only else len(requests),
            "initial_forward_count": len(requests) if initial_only else 0,
            "capture_settings": spec["capture_settings"],
            "sampling_measure": "Prespecified stratified visits; summaries are not an occupancy-weighted population estimate.",
            "all_states_retained_including_zero_advantage": True,
            "training_parameters_unchanged": lora_hash(model.lora_params) == initial,
        }
        save_json(root / "capture_summary.json", summary)
        return summary
    finally:
        restore_rng(original_rng)


def load_cache(path):
    path = Path(path)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    if cache.get("schema") != 1 or not cache.get("states"):
        raise ValueError("Unsupported or empty state cache")
    cache["cache_sha256"] = file_hash(path)
    return cache
