"""Read-only, fixed-state collision and paired score-variance diagnostics.

The cached visitation states are conditioned on, never pooled into a collision
histogram. A and B use the unchanged R5 policy and quadrature implementations.
Local scores are NOT reward-gradient samples: resampling an action changes its
continuation reward. Full reward-gradient efficiency is measured separately.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from rb_diffusion_rl import ALGORITHM_VERSION

from rb_diffusion_rl.policy.sampling import token_logp_and_rates, sample_action
from rb_diffusion_rl.policy.estimators import score_gradient
from rb_diffusion_rl.rollout import _cutoff_gaps
from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.runtime import (
    save_json,
    json_hash,
    save_rng,
    restore_rng,
    derive_seed,
    file_hash,
    wait_for_gpu,
    flat_grad,
)


_COMPONENTS = {
    "order_only": np.array([1.0, 0.0, 0.0, 0.0]),
    "retained": np.array([0.0, 1.0, 0.0, 0.0]),
    "residual": np.array([1.0, -1.0, 0.0, 0.0]),
    "discarded_proposal": np.array([0.0, 0.0, 1.0, 0.0]),
    "selection_correction": np.array([1.0, -1.0, -1.0, 0.0]),
    "all_proposal": np.array([0.0, 0.0, 0.0, 1.0]),
    "retained_proposal": np.array([0.0, 0.0, -1.0, 1.0]),
    "selection": np.array([1.0, 0.0, 0.0, -1.0]),
    "marginal_selection": np.array([0.0, 1.0, 1.0, -1.0]),
}


def canonical_action(positions, vocab_ids, proposals, order):
    return tuple(sorted((int(positions[i]), int(vocab_ids[i, proposals[i]])) for i in order))


def collision_statistics(keys, alpha=0.05):
    """Unbiased collision U-statistic; overlapping pairs are not iid trials.

    The reported finite-sample coverage guarantee uses only disjoint, prechosen
    pairs. The all-pairs variance estimate uses unbiased factorial moments and
    can be negative in a finite sample; no negative estimate is hidden/clipped.
    """
    n = len(keys)
    if n < 4 or not 0 < alpha < 1:
        raise ValueError("Collision diagnostics require at least four iid draws")
    counts = Counter(keys)
    f2 = sum(c * (c - 1) for c in counts.values())
    f3 = sum(c * (c - 1) * (c - 2) for c in counts.values())
    f4 = sum(c * (c - 1) * (c - 2) * (c - 3) for c in counts.values())
    square_f2 = sum((c * (c - 1)) ** 2 for c in counts.values())
    rho = f2 / (n * (n - 1))
    tau = f3 / (n * (n - 1) * (n - 2))
    rho2 = (f2 * f2 - square_f2 + f4) / (n * (n - 1) * (n - 2) * (n - 3))
    variance = (2 * (rho - rho2) + 4 * (n - 2) * (tau - rho2)) / (n * (n - 1))
    pairs = n // 2
    hits = sum(keys[2 * j] == keys[2 * j + 1] for j in range(pairs))
    radius = math.sqrt(math.log(2 / alpha) / (2 * pairs))
    interval = [max(0.0, hits / pairs - radius), min(1.0, hits / pairs + radius)]
    # Each one-sided procedure below is separately uniformly valid: use the
    # exact endpoint bound at its endpoint, otherwise the vacuous bound. Do not
    # adaptively replace the two-sided interval or claim simultaneous coverage.
    zero_hit_upper = float(-math.expm1(math.log(alpha) / pairs)) if hits == 0 else 1.0
    all_hit_lower = float(math.exp(math.log(alpha) / pairs)) if hits == pairs else 0.0
    return {
        "draws": n,
        "unique_actions": len(counts),
        "colliding_unordered_pairs": f2 // 2,
        "all_unordered_pairs": n * (n - 1) // 2,
        "collision_probability_U_statistic": rho,
        "collision_probability_squared_unbiased_estimate": rho2,
        "third_probability_moment_unbiased_estimate": tau,
        "U_statistic_variance_unbiased_estimate": variance,
        "U_statistic_standard_error_estimate": math.sqrt(variance) if variance >= 0 else None,
        "U_statistic_variance_formula": "[2(rho-rho^2)+4(n-2)(tau-rho^2)]/[n(n-1)]",
        "variance_estimate_note": "The unbiased finite-sample variance estimate can be negative; no standard error is reported in that case. Guaranteed uncertainty comes from the separate disjoint-pair interval.",
        "independent_disjoint_pairs": pairs,
        "independent_disjoint_pair_hits": hits,
        "coverage_at_least": 1 - alpha,
        "conservative_confidence_interval": interval,
        "confidence_interval_method": "two_sided_Hoeffding_bound_on_independent_disjoint_pairs_for_all_outcomes",
        "separate_one_sided_zero_hit_upper_bound": zero_hit_upper,
        "separate_one_sided_all_hit_lower_bound": all_hit_lower,
        "separate_one_sided_bound_coverage": 1 - alpha,
        "separate_bounds_note": "Each one-sided procedure has its own coverage guarantee; not simultaneous coverage for both plus the two-sided interval.",
        "uncertainty_note": "All-pairs indicators overlap. Zero observed collisions do not imply zero probability. The guaranteed interval uses fewer independent pairs and may be wide.",
    }


def proposal_components(values, proposals, order, args, sampler):
    z = values.detach().double().clone().requires_grad_(True)
    lq, _ = token_logp_and_rates(z, args.temperature, args.selection_temperature, sampler == "state_only")
    token_logp = lq[torch.arange(len(proposals)), proposals]
    all_score = torch.autograd.grad(token_logp.sum(), z)[0].detach()
    disc_score = all_score.clone()
    disc_score[list(order)] = 0
    return disc_score, all_score


def _grams(vectors, chunk=65536):
    """Accumulate 4 x 4 Gram blocks without materializing large LoRA arrays."""
    q, n, d = vectors.shape
    answer = np.zeros((q, q, n, n), dtype=np.float64)
    for start in range(0, d, chunk):
        x = np.asarray(vectors[:, :, start : start + chunk], dtype=np.float64)
        for i in range(q):
            blocks = x[i] @ x[i:].swapaxes(-1, -2)
            answer[i, i:] += blocks
            answer[i + 1 :, i] += blocks[1:].swapaxes(-1, -2)
    return answer


def _moments(gram):
    n = gram.shape[-1]
    trace = np.trace(gram, axis1=2, axis2=3)
    covariance = (trace - gram.sum(axis=(2, 3)) / n) / (n - 1)
    return covariance, trace / n


def attribution_statistics(gram, bootstrap=1000, seed=17, mean_check=False):
    """Paired, whole-action bootstrap; signed cross terms are retained."""
    gram = np.asarray(gram, dtype=np.float64)
    if (
        gram.ndim != 4
        or gram.shape[:2] != (4, 4)
        or gram.shape[2] != gram.shape[3]
        or gram.shape[2] < 2
    ):
        raise ValueError("Expected four paired vector bases and at least two actions")
    if not np.isfinite(gram).all() or bootstrap < 0:
        raise ValueError("Nonfinite Gram or invalid bootstrap count")
    covariance, second = _moments(gram)
    c = _COMPONENTS
    quadratic = lambda mat, name: float(c[name] @ mat @ c[name])
    traces = {name: quadratic(covariance, name) for name in c}
    energy = {name: quadratic(second, name) for name in c}
    cross = float(2 * c["retained"] @ covariance @ c["residual"])
    energy_cross = float(2 * c["discarded_proposal"] @ second @ c["selection_correction"])
    va, vb, vd = (traces[k] for k in ("order_only", "retained", "residual"))
    reduction = 1 - vb / va if va > 1e-24 else None
    result = {
        "independent_action_count": gram.shape[-1],
        "covariance_trace": traces,
        "fractional_variance_reduction": reduction,
        "residual_fraction_of_A_variance": vd / va if va > 1e-24 else None,
        "twice_signed_retained_residual_covariance": cross,
        "variance_decomposition_closure_error": float(va - vb - vd - cross),
        "component_second_moments": energy,
        "twice_signed_discarded_selection_correction_second_moment": energy_cross,
        "residual_energy_closure_error": float(
            energy["residual"]
            - energy["discarded_proposal"]
            - energy["selection_correction"]
            - energy_cross
        ),
        "attribution_equations": {
            "A": "all_proposal + selection",
            "B": "retained_proposal + marginal_selection",
            "D=A-B": "discarded_proposal + selection_correction",
            "selection_correction": "selection - marginal_selection",
            "finite_sample_variance_identity": "V_A = V_B + V_D + 2 Cov(B,D)",
        },
        "interpretation": "B is retained-action score variation; D estimates discarded-latent residual variation only to the accuracy of numerical B. Components need not individually have zero mean. Their second moments are energies, not independent causal variances. Cross terms may be negative.",
    }
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    invalid = 0
    for _ in range(bootstrap):
        ix = rng.integers(gram.shape[-1], size=gram.shape[-1])
        v, e = _moments(gram[:, :, ix, :][:, :, :, ix])
        for name in ("order_only", "retained", "residual"):
            draws[name + "_covariance_trace"].append(quadratic(v, name))
        draws["twice_signed_retained_residual_covariance"].append(
            float(2 * c["retained"] @ v @ c["residual"])
        )
        for name in ("discarded_proposal", "selection_correction"):
            draws[name + "_second_moment"].append(quadratic(e, name))
        draws["twice_signed_component_second_moment"].append(
            float(2 * c["discarded_proposal"] @ e @ c["selection_correction"])
        )
        a, b = draws["order_only_covariance_trace"][-1], draws["retained_covariance_trace"][-1]
        if a > 1e-24:
            draws["fractional_variance_reduction"].append(1 - b / a)
        else:
            invalid += 1
    intervals = {
        key: np.quantile(items, [0.025, 0.975]).tolist() for key, items in draws.items() if items
    }
    if bootstrap and invalid / bootstrap > 0.1:
        intervals["fractional_variance_reduction"] = None
    result["paired_action_bootstrap95_descriptive"] = intervals
    result["bootstrap_replicates"] = bootstrap
    result["bootstrap_invalid_ratio_count"] = invalid
    result["uncertainty_scope"] = (
        "Conditional on this fixed state/checkpoint; whole paired actions resampled. Percentile intervals are descriptive, not finite-sample certificates or across-state uncertainty."
    )
    if mean_check:
        dg = np.einsum("i,ijab,j->ab", c["residual"], gram, c["residual"])
        result["optional_mean_check"] = {
            "paired_mean_difference_norm": float(math.sqrt(max(0.0, dg.mean()))),
            "sampling_noise_rms_estimate": math.sqrt(max(0.0, vd) / gram.shape[-1]),
            "note": "Finite-sample implementation check; not a hypothesis test or proof of unbiasedness.",
        }
    return result


def _state_hash(state):
    digest = hashlib.sha256()
    for key in ("input_ids", "positions", "cand_ids", "cand_logits"):
        tensor = torch.as_tensor(state[key]).detach().cpu().contiguous()
        digest.update(str((key, tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _validate_state(state, args):
    values = torch.as_tensor(state["cand_logits"]).detach().double().cpu()
    positions = torch.as_tensor(state["positions"]).detach().long().cpu()
    ids = torch.as_tensor(state["cand_ids"]).detach().long().cpu()
    input_ids = torch.as_tensor(state["input_ids"]).detach().long().cpu()
    if values.ndim != 2 or ids.shape != values.shape or positions.shape != (len(values),):
        raise ValueError("Malformed supported state tensors")
    if len(values) < args.num_transfer_tokens or not torch.isfinite(values).all() or input_ids.ndim != 1:
        raise ValueError("Invalid active count or nonfinite state")
    if (
        len(torch.unique(positions)) != len(positions)
        or positions.min() < 0
        or positions.max() >= len(input_ids)
    ):
        raise ValueError("State positions must be distinct token indices")
    if any(len(torch.unique(row)) != len(row) for row in ids) or ids.min() < 0:
        raise ValueError("Support vocabulary IDs must be unique within each position")
    if int(state.get("active_count", len(values))) != len(values):
        raise ValueError("Cached active count mismatch")
    return values, positions, ids, input_ids


@contextmanager
def _read_only_lora(model):
    if model is None:
        yield
        return
    if model.model.training:
        raise RuntimeError("Frozen diagnostic requires eval mode; refusing to change model mode")
    before = lora_hash(model.lora_params)
    version = model.model_version
    grads = [p.grad for _, p in model.lora_params]
    saved_rng = save_rng()
    try:
        yield
    finally:
        for (_, p), old in zip(model.lora_params, grads):
            p.grad = old
        restore_rng(saved_rng)
        if lora_hash(model.lora_params) != before or model.model_version != version:
            raise RuntimeError("Diagnostic mutated the frozen LoRA weights")


def _replay(model, input_ids, positions, ids, values, args):
    wait_for_gpu(model.device)
    t = time.perf_counter()
    z = model.get_candidate_logits(input_ids, positions, ids)
    wait_for_gpu(model.device)
    current = z.detach().double().cpu()
    if current.shape != values.shape or not torch.isfinite(current).all():
        raise RuntimeError("Frozen-state replay shape or finiteness mismatch")
    drift = float(
        (
            torch.log_softmax(current / args.temperature, -1)
            - torch.log_softmax(values / args.temperature, -1)
        )
        .abs()
        .max()
    )
    if drift > args.replay_logq_tolerance:
        raise RuntimeError(f"Frozen-state replay mismatch {drift}; no diagnostic samples accepted")
    return z, drift, time.perf_counter() - t


def _vjp(model, z, score):
    for _, p in model.lora_params:
        p.grad = None
    wait_for_gpu(model.device)
    start = time.perf_counter()
    # Repeated backwards reuse one graph; this supports reentrant LLaDA activation
    # checkpointing, unlike autograd.grad in some checkpoint configurations.
    torch.autograd.backward(z, score.to(z), retain_graph=True)
    wait_for_gpu(model.device)
    elapsed = time.perf_counter() - start
    for name, parameter in model.lora_params:
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError("Missing/nonfinite LoRA gradient: " + name)
    return flat_grad(model.lora_params).numpy(), elapsed


def _atomic_npz(path, **arrays):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def _pair_distance_partition(gram, keys):
    """Split pair distances by action equality; shared draws are not independent."""
    ga, gb = gram[0, 0], gram[1, 1]
    gd = ga + gb - gram[0, 1] - gram[1, 0]
    i, j = np.triu_indices(len(keys), 1)
    distances = np.stack([(g[i, i] + g[j, j] - g[i, j] - g[j, i]) / 2 for g in (ga, gb, gd)], axis=1)
    distances = np.column_stack((distances, distances[:, 0] - distances[:, 1] - distances[:, 2]))
    equal = np.array([keys[a] == keys[b] for a, b in zip(i, j)])
    fields = (
        "mean_half_squared_A_distance",
        "mean_half_squared_B_distance",
        "mean_half_squared_residual_distance",
        "mean_signed_B_residual_difference_inner_product",
    )
    answer = {}
    for label, mask in (("identical_retained_actions", equal), ("different_retained_actions", ~equal)):
        entries = distances[mask]
        means = entries.mean(axis=0).tolist() if len(entries) else [None] * 4
        answer[label] = {"unordered_pair_count": len(entries), **dict(zip(fields, means))}
    answer["interpretation"] = (
        "Pair-distance identity, not independent-pair inference. Overall mean half-squared distance equals sample covariance trace. Different-retained pairs can contain substantial discarded residual energy; duplicates are not required."
    )
    return answer


def _one_state(
    state, args, sampler, output_dir, action_draws, score_draws, seed, bootstrap, model, space, mean_check
):
    started = time.perf_counter()
    values, positions, ids, input_ids = _validate_state(state, args)
    k = args.num_transfer_tokens
    settings = args.dict()
    gen = torch.Generator().manual_seed(seed)
    retained_keys, position_keys, actions = [], [], []
    selected = np.zeros(len(values), dtype=np.int64)
    cost = {
        "sampling_cpu_seconds": 0.0,
        "A_score_cpu_seconds": 0.0,
        "B_score_cpu_seconds": 0.0,
        "component_cpu_seconds": 0.0,
        "replay_forward_seconds": 0.0,
        "vjp_backward_seconds": 0.0,
    }
    z = None
    drift = 0.0
    if space == "lora":
        z, drift, cost["replay_forward_seconds"] = _replay(
            model, input_ids, positions, ids, values, args
        )
        # Match the training backward path: score the current replayed logits,
        # after checking cached-policy agreement, and apply their actual VJP.
        values = z.detach().double().cpu()
        dimension = sum(p.numel() for _, p in model.lora_params)
    else:
        dimension = values.numel()
    start = time.perf_counter()
    for draw in range(action_draws):
        y, order = sample_action(
            values,
            k,
            gen,
            args.temperature,
            args.selection_temperature,
            sampler == "state_only",
        )
        retained_keys.append(canonical_action(positions, ids, y, order))
        position_keys.append(tuple(sorted(int(positions[i]) for i in order)))
        selected[order] += 1
        if draw < score_draws:
            actions.append((y, order))
    cost["sampling_cpu_seconds"] = time.perf_counter() - start
    cost["disk_backed_vector_bytes"] = 4 * score_draws * dimension * (4 if space == "lora" else 8)
    logps, audits, negative_control_error = [], [], 0.0
    with tempfile.TemporaryDirectory(prefix="local_vectors_", dir=output_dir) as temp:
        # Disk backing prevents four N x LoRA-dimension vectors exhausting RAM.
        vectors = np.memmap(
            Path(temp) / "vectors.bin",
            mode="w+",
            dtype=(np.float32 if space == "lora" else np.float64),
            shape=(4, score_draws, dimension),
        )
        for draw, (y, order) in enumerate(actions):
            scores = []
            for method, label in (("order_only", "A"), ("retained", "B")):
                start = time.perf_counter()
                logp, score, audit = score_gradient(
                    values,
                    y,
                    order,
                    method,
                    sampler,
                    settings,
                )
                cost[label + "_score_cpu_seconds"] += time.perf_counter() - start
                scores.append(score)
                if label == "B":
                    logps.append(logp)
                    audits.append(audit)
            start = time.perf_counter()
            scores.extend(proposal_components(values, y, order, args, sampler))
            cost["component_cpu_seconds"] += time.perf_counter() - start
            if len(values) == k:
                err = float((scores[0] - scores[1]).abs().max())
                negative_control_error = max(negative_control_error, err)
                if err > 1e-9:
                    raise RuntimeError("All-commit negative control failed: A and B scores differ")
            for component, score in enumerate(scores):
                if space == "lora":
                    vector, elapsed = _vjp(model, z, score)
                    cost["vjp_backward_seconds"] += elapsed
                    vectors[component, draw] = vector
                else:
                    vectors[component, draw] = score.numpy().reshape(-1)
        gram = _grams(vectors)
        logit_position_stats = None
        if space == "logit":
            logit_position_stats = []
            width = values.shape[1]
            for i, pos in enumerate(positions):
                a = np.asarray(vectors[0, :, i * width : (i + 1) * width])
                b = np.asarray(vectors[1, :, i * width : (i + 1) * width])
                tr = lambda x: float(np.square(x - x.mean(0)).sum() / (score_draws - 1))
                logit_position_stats.append(
                    {
                        "position": int(pos),
                        "selection_frequency": float(selected[i] / action_draws),
                        "A_covariance_trace": tr(a),
                        "B_covariance_trace": tr(b),
                        "residual_covariance_trace": tr(a - b),
                    }
                )
        vectors.flush()
        del vectors
    del z
    logps = np.asarray(logps)
    p = np.exp(logps)
    maximum = float(max(logps))
    log_mean = maximum + math.log(float(np.exp(logps - maximum).mean()))
    lq, _ = token_logp_and_rates(
        values, args.temperature, args.selection_temperature, sampler == "state_only"
    )
    entropy = -(lq.exp() * lq).sum(-1)
    effective_support = torch.exp(entropy)
    result = {
        "state_id": str(state["state_id"]),
        "visit_id": str(state.get("visit_id", state["state_id"])),
        "task_id": state.get("task_id"),
        "source_group": state.get("source_group"),
        "trajectory_index": state.get("trajectory_index"),
        "step_index": state.get("step_index"),
        "block_index": state.get("block_index"),
        "active_count": len(values),
        "commit_count": k,
        "stage_fraction": state.get("stage_fraction"),
        "within_block_fraction": (args.block_length - len(values)) / max(1, args.block_length - k),
        "space": space,
        "gradient_dimension": dimension,
        "retained_action_repetition": collision_statistics(retained_keys),
        "positions_only_repetition": collision_statistics(position_keys),
        "probability_identity_check": {
            "identity": "collision_probability = E_{Z~K}[K(Z)]",
            "scored_action_count": score_draws,
            "mean_retained_probability": float(p.mean()),
            "log_mean_retained_probability": log_mean,
            "standard_error": float(p.std(ddof=1) / math.sqrt(score_draws)),
            "underflow_count": int(np.count_nonzero(p == 0)),
            "status": "Numerical B probabilities; not an exact or certified replacement for the collision U-statistic. Same prefix actions, so these estimates are correlated.",
        },
        "variance_attribution": attribution_statistics(
            gram, bootstrap, derive_seed(seed, "bootstrap"), mean_check
        ),
        "scored_pair_distance_partition": _pair_distance_partition(
            gram, retained_keys[:score_draws]
        ),
        "per_position_logit_variance": logit_position_stats,
        "proposal_concentration": {
            "positions": positions.tolist(),
            "supported_entropy_nats": entropy.tolist(),
            "effective_support_exp_entropy": effective_support.tolist(),
            "cached_support_probability_mass": torch.as_tensor(
                state.get("topk_mass", [])
            ).tolist(),
            # Older captures store +inf when K exhausts the non-MASK vocabulary.
            "cached_cutoff_logit_gap": list(_cutoff_gaps(state.get("topk_gap"))),
            "selection_frequency": (selected / action_draws).tolist(),
            "note": "Descriptive mechanism covariates, not a theorem that entropy or discarded count alone determines LoRA gradient variance.",
        },
        "all_commit_negative_control": {
            "applicable": len(values) == k,
            "max_A_B_score_difference": negative_control_error if len(values) == k else None,
        },
        "quadrature": {
            "implementation": "adaptive_gauss_legendre_with_logtime_recovery",
            "all_B_action_audits": audits,
            "scope": "Original tolerances and failure behavior retained; quadrature refinement agreement is not an exactness or general bias certificate.",
        },
        "replay_logq_max_error": drift,
        "cached_original_advantage": state.get("original_advantage"),
        "estimand": "Fixed-state local score covariance, conditional on cached visitation state and checkpoint. Not expected-reward gradient covariance; cached advantage is NOT reused on newly sampled actions.",
        "cost": cost,
    }
    cost["total_state_wall_seconds"] = time.perf_counter() - started
    cost["timing_scope"] = (
        "Local diagnostic implementation, including four-component VJPs and shared fixed-state forward. Not independent A/B training throughput or full expected-reward-gradient efficiency."
    )
    return result, gram


def _stage_summary(results):
    groups = defaultdict(list)
    for row in results:
        fraction = row["within_block_fraction"]
        stage = "early" if fraction < 1 / 3 else "middle" if fraction < 2 / 3 else "late"
        groups[("within_block_stage", stage)].append(row)
        groups[("active_count", str(row["active_count"]))].append(row)
        groups[("block_index", str(row["block_index"]))].append(row)
    summary = []
    for (dimension, value), rows in sorted(groups.items()):
        means = {
            name: float(np.mean([r["variance_attribution"]["covariance_trace"][name] for r in rows]))
            for name in ("order_only", "retained", "residual")
        }
        a, b = means["order_only"], means["retained"]
        summary.append(
            {
                "grouping": dimension,
                "stage": value,
                "cached_states": len(rows),
                "mean_within_state_collision_probability": float(
                    np.mean(
                        [
                            r["retained_action_repetition"]["collision_probability_U_statistic"]
                            for r in rows
                        ]
                    )
                ),
                "mean_within_state_A_covariance_trace": a,
                "mean_within_state_B_covariance_trace": b,
                "mean_within_state_residual_covariance_trace": means["residual"],
                "ratio_of_mean_variance_reduction": 1 - b / a if a > 1e-24 else None,
                "weighting": "Equal cached visits within stratum, including repeated states; descriptive conditional cache summary, not an occupancy estimate, iid-state inference, or total rollout variance.",
            }
        )
    return summary


def run_local(
    cache,
    args,
    output_dir,
    action_draws=4096,
    score_draws=32,
    seed=20261102,
    bootstrap=1000,
    model=None,
    space="logit",
    mean_check=False,
    resume=False,
):
    """Run unchanged-policy diagnostics with identity-bound per-state resume.

    On a numerical failure the state is not accepted, and the exception stops the
    run. Resume reproduces its same iid action stream; it never replaces a failed
    trajectory with another one. Completed state files can be reused verbatim.
    """
    if action_draws < 4 or score_draws < 2 or score_draws > action_draws or bootstrap < 0:
        raise ValueError("Require action_draws >= score_draws >= 2 and action_draws >= 4")
    if space not in ("logit", "lora") or (space == "lora" and model is None):
        raise ValueError("LoRA diagnostics require the same frozen LoRA weights")
    sampler = cache["identity"]["sampler"]
    if sampler not in ("candidate", "state_only"):
        raise ValueError("Unknown cached sampler")
    if not cache.get("states"):
        raise ValueError("No cached visitation states")
    ids = [str(state.get("visit_id", state["state_id"])) for state in cache["states"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate state visit IDs")
    # Capture records a config when available. The policy-defining numerical
    # fields must agree; non-policy capture/output settings can differ.
    stored_cfg = cache.get("config", cache["identity"].get("config", {}))
    if isinstance(stored_cfg, dict):
        for key in (
            "temperature",
            "selection_temperature",
            "num_transfer_tokens",
            "top_k",
            "quadrature_nodes",
            "max_quadrature_nodes",
            "quadrature_logp_tolerance",
            "quadrature_score_abs_tolerance",
            "quadrature_score_rel_tolerance",
        ):
            if key in stored_cfg and stored_cfg[key] != args.dict()[key]:
                raise RuntimeError("Cache/config mismatch for " + key)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_lora_hash = cache["identity"].get("metadata", {}).get("adapter_sha256")
    if space == "lora" and expected_lora_hash and lora_hash(model.lora_params) != expected_lora_hash:
        raise RuntimeError("Cached checkpoint lora_hash mismatch")
    spec = {
        "schema": 1,
        "cache_identity": cache["identity"],
        "cache_sha256": cache.get("cache_sha256"),
        "config": args.dict(),
        "state_hashes": [_state_hash(state) for state in cache["states"]],
        "visit_ids": ids,
        "action_draws": action_draws,
        "score_draws": score_draws,
        "seed": seed,
        "bootstrap": bootstrap,
        "space": space,
        "mean_check": mean_check,
        "adapter_hash": lora_hash(model.lora_params) if space == "lora" else None,
        "algorithm_version": ALGORITHM_VERSION,
    }
    key = json_hash(spec)
    manifest = output_dir / "local_identity.json"
    results = []
    if manifest.exists():
        if not resume:
            raise FileExistsError("Diagnostic output exists; use resume with identical inputs")
        if json.loads(manifest.read_text())["identity"] != key:
            raise RuntimeError("Local diagnostic identity mismatch; refusing mixed results")
    else:
        save_json(manifest, {"identity": key, "specification": spec})
    with _read_only_lora(model if space == "lora" else None):
        for index, state in enumerate(cache["states"]):
            stem = f"state_{index:05d}"
            result_path, gram_path = output_dir / (stem + ".json"), output_dir / (stem + "_grams.npz")
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if (
                    result.get("run_identity") != key
                    or not gram_path.exists()
                    or file_hash(gram_path) != result.get("grams_sha256")
                ):
                    raise RuntimeError("Incomplete or incompatible cached state result")
                results.append(result)
                continue
            result, gram = _one_state(
                state,
                args,
                sampler,
                output_dir,
                action_draws,
                score_draws,
                derive_seed(seed, "local", str(state.get("visit_id", state["state_id"]))),
                bootstrap,
                model,
                space,
                mean_check,
            )
            result["run_identity"] = key
            result["origin"] = state.get(
                "origin", cache["identity"].get("origin", "unspecified_cache_origin")
            )
            result["grams_file"] = gram_path.name
            _atomic_npz(gram_path, basis_grams=gram)
            result["grams_sha256"] = file_hash(gram_path)
            save_json(result_path, result)
            results.append(result)
    summary = {
        "run_identity": key,
        "completed": True,
        "space": space,
        "sampler": sampler,
        "state_count": len(results),
        "state_results": [f"state_{i:05d}.json" for i in range(len(results))],
        "stage_summary": _stage_summary(results),
        "provenance": cache["identity"],
        "mean_check_enabled": mean_check,
        "scope": "Conditional fixed-state diagnostics. Do not pool distinct states, compare different checkpoints, or interpret local-score variance as full RLOO variance.",
        "stage_definition": "within_block_fraction = (block_length-active_count)/max(1,block_length-num_transfer_tokens); early <1/3, middle <2/3, late otherwise. Earliest=0 and final=1 for multi-step blocks; a one-step block has fraction 0. Blocks are also reported separately.",
    }
    save_json(output_dir / "local_summary.json", summary)
    return summary
