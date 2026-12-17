"""Full-trajectory REINFORCE with RLOO-weighted score gradients."""

from __future__ import annotations

from itertools import groupby
import time

import torch
import torch.distributed as dist

from rb_diffusion_rl.policy.estimators import score_gradient
from rb_diffusion_rl.runtime import flat_grad, wait_for_gpu


def accumulate_grads(model, groups, args, method=None, return_vector=False):
    """Replay frozen supports. The optimizer commits once after the entire update."""
    method = method or args.estimator
    for _, p in model.lora_params:
        p.grad = None
    # Shards carry the original global count, including every zero coefficient.
    N = sum(g.num_generations or len(g.trajectories) for g in groups)
    if not N:
        raise ValueError("No trajectories")
    stats = {
        "forward_seconds": 0.0,
        "score_cpu_seconds": 0.0,
        "backward_seconds": 0.0,
        "max_replay_logq_error": 0.0,
        "max_quad_logp_error": 0.0,
        "max_quad_score_relative_error": 0.0,
        "max_nodes": 0,
        "surrogate": 0.0,
        "decisions": 0,
    }
    start = time.perf_counter()
    settings = args.dict()
    states = []
    for g in groups:
        if g.model_version != model.model_version:
            raise RuntimeError("Stale/off-policy rollout forbidden")
        for trajectory, advantage in zip(g.trajectories, g.advantages, strict=True):
            if args.skip_all_zero_backward and advantage == 0:
                continue
            states.extend((step, advantage, g.sampler) for step in trajectory.steps)

    # Contiguous equal-length states need no padding or extra attention mask.
    # Different active counts only affect the indices into the output logits.
    events = []
    cuda = model.device.type == "cuda"
    for _, rows in groupby(states, key=lambda row: len(row[0].input_ids)):
        rows = list(rows)
        for i in range(0, len(rows), args.gradient_batch_size):
            batch = rows[i:i + args.gradient_batch_size]
            steps = [row[0] for row in batch]
            sizes = [len(step.positions) for step in steps]
            t0 = time.perf_counter()
            if cuda:
                before, after, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                before.record()
            if len(steps) == 1:
                step = steps[0]
                cand_logits = model.get_candidate_logits(step.input_ids, step.positions, step.cand_ids)
            else:
                input_ids = torch.stack([step.input_ids for step in steps])
                positions = torch.cat([step.positions for step in steps])
                ids = torch.cat([step.cand_ids for step in steps])
                index = torch.arange(len(steps)).repeat_interleave(torch.tensor(sizes))
                cand_logits = model.get_candidate_logits(input_ids, (index, positions), ids)
            # One transfer per batch. No model graph is retained by the CPU scores.
            cand_logits_cpu = cand_logits.detach().to(device="cpu", dtype=torch.float64)
            if cuda:
                after.record()
            else:
                stats["forward_seconds"] += time.perf_counter() - t0

            grad_logits = torch.empty_like(cand_logits_cpu)
            offset = 0
            for (step, advantage, sampler), size in zip(batch, sizes):
                active = slice(offset, offset + size)
                offset += size
                logp = torch.log_softmax(cand_logits_cpu[active] / args.temperature, -1)
                old_logp = torch.log_softmax(step.cand_logits / args.temperature, -1)
                error = float((logp - old_logp).abs().max())
                stats["max_replay_logq_error"] = max(error, stats["max_replay_logq_error"])
                if not error <= args.replay_logq_tolerance:
                    raise RuntimeError(f"Replay mismatch {error}. Refusing a different policy.")
                t0 = time.perf_counter()
                action_logp, score, quad_info = score_gradient(
                    cand_logits_cpu[active], step.sampled_idx, step.selected, method, sampler, settings
                )
                stats["score_cpu_seconds"] += time.perf_counter() - t0
                grad_logits[active] = (-float(advantage) / N) * score
                stats["surrogate"] -= float(advantage) * action_logp / N
                stats["max_nodes"] = max(stats["max_nodes"], quad_info["nodes"])
                stats["max_quad_logp_error"] = max(
                    stats["max_quad_logp_error"], quad_info["logp_difference"]
                )
                stats["max_quad_score_relative_error"] = max(
                    stats["max_quad_score_relative_error"], quad_info["score_relative_l2_difference"]
                )
                stats["decisions"] += 1

            t0 = time.perf_counter()
            if cuda:
                backward = torch.cuda.Event(enable_timing=True)
                backward.record()
            torch.autograd.backward(cand_logits, grad_logits.to(cand_logits))
            if cuda:
                end.record()
                events.append((before, after, backward, end))
            else:
                stats["backward_seconds"] += time.perf_counter() - t0

    if not states:
        # AdamW must still update both moments and the step counter.
        for _, p in model.lora_params:
            p.grad = torch.zeros_like(p)

    for name, p in model.lora_params:
        if p.grad is None:
            raise FloatingPointError("Missing/nonfinite gradient: " + name)

    # The loss already includes 1/N. Sum once after local accumulation, never average again.
    if any(g.num_generations is not None for g in groups) and dist.is_initialized():
        buffer = torch.nn.utils.parameters_to_vector([p.grad for _, p in model.lora_params])
        dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
        sizes = [p.numel() for _, p in model.lora_params]
        for (_, p), part in zip(model.lora_params, buffer.split(sizes)):
            p.grad = part.view_as(p)

    norms = torch.stack([torch.linalg.vector_norm(p.grad.detach().float()) for _, p in model.lora_params])
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Missing/nonfinite gradient")
    vector = flat_grad(model.lora_params) if return_vector else None
    stats["gradient_norm"] = float(vector.norm() if return_vector else torch.linalg.vector_norm(norms))
    # Retain the original FP32 summation order for historical diagnostic snapshots.
    for key in ("lora_A", "lora_B"):
        stats[key + "_gradient_norm"] = float(torch.sqrt(sum(
            p.grad.detach().float().square().sum() for n, p in model.lora_params if n.endswith(key)
        )))
    if events:
        wait_for_gpu(model.device)
        stats["forward_seconds"] = sum(a.elapsed_time(b) for a, b, _, _ in events) / 1000
        stats["backward_seconds"] = sum(c.elapsed_time(d) for _, _, c, d in events) / 1000
    stats["seconds"] = time.perf_counter() - start
    return vector, stats
