"""Full-RLOO gradients at one frozen checkpoint.

The independent unit is a uniformly drawn prompt and its rollout group, shared by
A/B. Fixed counts use a disjoint pilot; completed-prefix budget replay may incur
stopping bias. Independent order-only reference halves yield signed MSE estimates;
negative estimates are retained, and numerical B is not exact ground truth.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.diagnostics.statistics import trace_from_gram

from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.training.policy_gradient import accumulate_grads
from rb_diffusion_rl.rollout import generate_completions, group_to_dict
from rb_diffusion_rl.runtime import (
    save_torch,
    save_json,
    json_hash,
    restore_rng,
    save_rng,
    derive_seed,
    file_hash,
    wait_for_gpu,
    flat_grad,
)

METHODS = ("order_only", "retained")


def _interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None


def plan_budgets(pilot_costs, budgets, groups):
    """Freeze counts using ONLY the disjoint pilot; never optimize on gradients."""
    costs = np.asarray(pilot_costs, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[1] != 2 or len(costs) < 2:
        raise ValueError("Need >=2 timing pilot pairs with two method costs")
    if not np.isfinite(costs).all() or np.any(costs <= 0) or groups < 2:
        raise ValueError("Finite positive costs and >=2 pool groups required")
    means = costs.mean(axis=0)
    if budgets is None:
        # Interior pool targets leave room to observe the first overrun group.
        units = sorted(set((1, max(1, groups // 2))))
        budgets = [float(means.max() * u * 1.05) for u in units]
    budgets = sorted(set(float(x) for x in budgets))
    if not budgets or any(not math.isfinite(x) or x <= 0 for x in budgets):
        raise ValueError("Budgets must be finite positive seconds")
    plans = []
    for budget in budgets:
        counts = {m: int(math.floor(budget / means[j])) for j, m in enumerate(METHODS)}
        status = (
            "infeasible_zero_groups"
            if min(counts.values()) < 1
            else "censored_by_group_cap" if max(counts.values()) > groups else "available"
        )
        plans.append({"budget_seconds": budget, "counts": counts, "status": status})
    return {
        "pilot_mean_seconds": dict(zip(METHODS, means.tolist())),
        "budgets": plans,
        "has_usable_fixed_count_budget": any(p["status"] == "available" for p in plans),
        "suggested_minimum_pool_cap_from_mean_cost_ratio": int(
            math.ceil(means.max() / means.min()) + 1
        ),
        "pool_cap_note": "A cap below the method cost ratio may yield no usable budget. Suggested cap leaves one mean-cost crossing group; variable costs can still censor replay. Change a predeclared cap only in a new output identity.",
    }


def efficiency_statistics(
    K,
    production_rows,
    reference_rows,
    standalone_seconds,
    plan,
    *,
    bootstrap=1000,
    seed=17,
    mean_check=False,
):
    """Analyze exact dot products of full parameter vectors, not random sketches.

    ``production_rows`` has shape (replicates, pool_groups, 2) and indexes K;
    ``reference_rows`` are independent order-only samples, split into two halves.
    All replicate clusters and both reference halves are resampled jointly across
    budget comparisons.  A shared noisy reference is not treated as fixed truth.
    """
    K = np.asarray(K, dtype=np.float64)
    rows = np.asarray(production_rows, dtype=np.int64)
    refs = np.asarray(reference_rows, dtype=np.int64)
    costs = np.asarray(standalone_seconds, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or not np.isfinite(K).all():
        raise ValueError("Finite square Gram matrix required")
    if not np.allclose(K, K.T, rtol=1e-9, atol=1e-9):
        raise ValueError("Symmetric Gram matrix required")
    if rows.ndim != 3 or rows.shape[2] != 2 or rows.shape[0] < 2 or rows.shape[1] < 2:
        raise ValueError("Need >=2 independent replicate pools with >=2 paired groups")
    if len(refs) < 4 or len(refs) % 2:
        raise ValueError("Reference needs an even count >=4")
    if costs.shape != rows.shape or not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError("Positive per-method standalone costs must match production rows")
    all_rows = np.r_[rows.reshape(-1), refs]
    if (all_rows < 0).any() or (all_rows >= len(K)).any() or len(set(all_rows)) != len(all_rows):
        raise ValueError("Production and reference records must be distinct")
    if bootstrap < 1:
        raise ValueError("Positive bootstrap count required")
    R, G, _ = rows.shape
    A, B = rows[:, :, 0].ravel(), rows[:, :, 1].ravel()
    KA, KB, CAB = K[np.ix_(A, A)], K[np.ix_(B, B)], K[np.ix_(A, B)]
    VA, VB = trace_from_gram(KA), trace_from_gram(KB)
    KD = KA + KB - CAB - CAB.T
    VD = trace_from_gram(KD)
    N = len(A)
    KBD = CAB.T - KB
    cov_bd = float((np.trace(KBD) - KBD.sum() / N) / (N - 1))
    average_cost = costs.mean(axis=(0, 1))
    nonzero_groups = int(np.count_nonzero(np.maximum(np.diag(KA), np.diag(KB)) > 1e-24))
    covariance = {
        "independent_group_count": N,
        "order_only_covariance_trace": VA,
        "retained_covariance_trace": VB,
        "paired_residual_covariance_trace": VD,
        "retained_residual_cross_covariance_trace": cov_bd,
        "sample_covariance_identity_roundoff": float(VA - VB - VD - 2 * cov_bd),
        "sample_identity": "V_A = V_B + V_(A-B) + 2 trace Cov(B,A-B)",
        "fractional_variance_reduction": 1 - VB / VA if VA > 0 else None,
        "zero_gradient_groups_retained": N - nonzero_groups,
        "groups_with_nonzero_parameter_gradient": nonzero_groups,
        "interpretation": "Full RLOO LoRA loss gradients, uniform supplied-prompt distribution, one unchanged checkpoint. Residual/cross terms are measured, not assumed zero.",
    }
    rng = np.random.default_rng(derive_seed("efficiency-covariance", seed))
    v_samples = []
    cost_ratios, variance_cost_ratios = [], []
    reductions = []
    paired_costs = costs.reshape(-1, 2)
    for _ in range(bootstrap):
        ix = rng.integers(N, size=N)
        va, vb = trace_from_gram(KA[np.ix_(ix, ix)]), trace_from_gram(KB[np.ix_(ix, ix)])
        v_samples.append((va, vb))
        sampled_cost = paired_costs[ix].mean(axis=0)
        cost_ratios.append(float(sampled_cost[1] / sampled_cost[0]))
        if va > 1e-24:
            reductions.append(1 - vb / va)
            variance_cost_ratios.append(float(vb * sampled_cost[1] / (va * sampled_cost[0])))
    v_samples = np.asarray(v_samples)
    covariance["trace_bootstrap95_exploratory"] = {
        m: _interval(v_samples[:, j]) for j, m in enumerate(METHODS)
    }
    covariance["variance_reduction_bootstrap95_exploratory"] = (
        _interval(reductions) if len(reductions) >= 0.9 * bootstrap else None
    )
    covariance["invalid_ratio_bootstrap_count"] = bootstrap - len(reductions)
    if mean_check:
        covariance["optional_mean_check"] = {
            "paired_mean_difference_norm": math.sqrt(max(0.0, float(KD.mean()))),
            "paired_mean_difference_sampling_noise_rms": math.sqrt(VD / N),
            "note": "Optional implementation check; not a test proving unbiasedness or bias.",
        }
    cost_variance = {
        "mean_standalone_seconds": dict(zip(METHODS, average_cost.tolist())),
        "covariance_trace_times_seconds": {
            "order_only": VA * average_cost[0],
            "retained": VB * average_cost[1],
        },
        "retained_to_order_cost_ratio": float(average_cost[1] / average_cost[0]),
        "maximum_cost_ratio_for_lower_asymptotic_variance": VA / VB if VB > 0 else None,
        "retained_to_order_variance_cost_ratio": (
            float(VB * average_cost[1] / (VA * average_cost[0])) if VA > 0 else None
        ),
        "cost_ratio_paired_group_bootstrap95_exploratory": _interval(cost_ratios),
        "variance_cost_ratio_paired_group_bootstrap95_exploratory": (
            _interval(variance_cost_ratios)
            if len(variance_cost_ratios) >= 0.9 * bootstrap
            else None
        ),
        "uncertainty": "Whole paired groups resampled with their observed gradient vectors AND costs; exploratory, conditional on this hardware/workload. Warmup/cache/thermal drift is not removed by this bootstrap.",
        "scope": "Asymptotic screening under fixed-count IID groups. Does not include numerical B bias and is NOT the finite-budget MSE result.",
    }

    h = len(refs) // 2
    KR = K[np.ix_(refs, refs)]
    ar = np.r_[np.full(h, 1 / h), np.zeros(h)]
    br = np.r_[np.zeros(h), np.full(h, 1 / h)]
    pooled = np.full(len(refs), 1 / len(refs))
    reference_floor = trace_from_gram(KR) / len(refs)
    reference_nonzero = int(np.count_nonzero(np.diag(KR) > 1e-24))
    cumulative = costs.cumsum(axis=1)
    comparisons, sample_rows = [], []
    for mode in ("pilot_planned_fixed_count", "measured_cost_budget_replay"):
        for bp in plan["budgets"]:
            budget = bp["budget_seconds"]
            item = {"mode": mode, "budget_seconds": budget, "replicates": R}
            counts = np.zeros((R, 2), dtype=np.int64)
            if mode == "pilot_planned_fixed_count":
                item["status"] = bp["status"]
                if bp["status"] == "available":
                    counts[:] = [bp["counts"][m] for m in METHODS]
                item["claim"] = (
                    "Fixed counts chosen using independent pilot; equal planned expected time, not guaranteed equal realized time."
                )
            else:
                counts = np.sum(cumulative <= budget, axis=1)
                spans = cumulative[:, -1, :] > budget
                item["pool_spans_budget"] = spans.tolist()
                item["status"] = (
                    "infeasible_zero_groups"
                    if (counts == 0).any()
                    else "censored_by_group_cap" if not spans.all() else "available"
                )
                item["claim"] = (
                    "Counterfactual completed-prefix replay of measured standalone charged costs, not an independently interrupted GPU run. Unbiasedness of the replay estimator is not established under the observed timing process."
                )
                item["next_group_seconds"] = [
                    [
                        float(costs[r, counts[r, j], j]) if counts[r, j] < G else None
                        for j in range(2)
                    ]
                    for r in range(R)
                ]
            item["counts"] = counts.tolist()
            item["sample_count_stopping_bias_possible"] = mode == "measured_cost_budget_replay"
            if item["status"] != "available":
                item["mse"] = None
                item["reason"] = (
                    "No aggregate over a selected subset of successful/covered replicates; increase budget or predeclared pool cap in a new run."
                )
                comparisons.append(item)
                continue
            elapsed = np.asarray(
                [[costs[r, : counts[r, j], j].sum() for j in range(2)] for r in range(R)]
            )
            item["realized_standalone_seconds"] = elapsed.tolist()
            item["budget_overrun_seconds"] = np.maximum(elapsed - budget, 0).tolist()
            item["unused_budget_seconds"] = np.maximum(budget - elapsed, 0).tolist()
            item["weight_indices"] = np.arange(
                len(sample_rows), len(sample_rows) + 2 * R
            ).reshape(2, R)
            sample_rows.extend(
                rows[r, : counts[r, j], j] for j in range(2) for r in range(R)
            )
            comparisons.append(item)

    if sample_rows:
        norms = np.array([K[np.ix_(ix, ix)].mean() for ix in sample_rows])
        projections = np.array([K[np.ix_(ix, refs)].mean(axis=0) for ix in sample_rows])

        def errors(a, b):
            return norms - projections @ (a + b) + float(a @ KR @ b)

        central = errors(ar, br)
        raw = norms - 2 * projections @ pooled + float(pooled @ KR @ pooled)
        bs_errors = np.empty((bootstrap, len(sample_rows)), dtype=np.float64)
        bs_replicates = np.empty((bootstrap, R), dtype=np.int64)
        rng = np.random.default_rng(derive_seed("efficiency-mse-bootstrap", seed))
        for b in range(bootstrap):
            ra = np.zeros(len(refs))
            rb = np.zeros(len(refs))
            np.add.at(ra, rng.integers(h, size=h), 1 / h)
            np.add.at(rb, h + rng.integers(h, size=h), 1 / h)
            bs_errors[b] = errors(ra, rb)
            bs_replicates[b] = rng.integers(R, size=R)
        for item in comparisons:
            if item["status"] != "available":
                continue
            ix = item.pop("weight_indices")
            estimates, bootstrap_means = {}, []
            for j, m in enumerate(METHODS):
                v = central[ix[j]]
                sampled = np.take_along_axis(bs_errors, ix[j, bs_replicates], axis=1).mean(axis=1)
                bootstrap_means.append(sampled)
                raw_mean = float(raw[ix[j]].mean())
                estimates[m] = {
                    "signed_reference_corrected_mse": float(v.mean()),
                    "signed_mse_by_independent_replicate": v.tolist(),
                    "joint_reference_and_replicate_bootstrap95_exploratory": _interval(sampled),
                    "raw_error_to_pooled_reference": raw_mean,
                    "pooled_reference_floor_corrected_mse": raw_mean - reference_floor,
                }
            difference = bootstrap_means[1] - bootstrap_means[0]
            item["mse"] = estimates
            item["retained_minus_order_mse"] = float(central[ix[1]].mean() - central[ix[0]].mean())
            item["paired_mse_difference_bootstrap95_exploratory"] = _interval(difference)
            item["interpretation"] = (
                "Negative signed MSE estimates are valid sampling outcomes; never clipped or converted into a performance guarantee. Small-n intervals are exploratory."
            )
    return {
        "covariance": covariance,
        "cost_variance_screen": cost_variance,
        "reference": {
            "method": "order_only",
            "independent_group_count": len(refs),
            "two_half_sizes": [h, h],
            "pooled_reference_noise_floor_estimate": reference_floor,
            "groups_with_nonzero_parameter_gradient": reference_nonzero,
            "information_status": (
                "insufficient_nonzero_reference_groups"
                if reference_nonzero < 2
                else (
                    "exploratory_small_reference_pool"
                    if len(refs) < 30
                    else "empirical_reference_uncertainty_not_a_ground_truth_certificate"
                )
            ),
            "rare_signal_warning": "An all-zero or one-informative-group reference cannot resolve an unobserved rare gradient tail. Empirical bootstrap intervals then are not dependable evidence of accurate target estimation; the signed point estimator's unconditional identity does not certify a small realized reference error.",
            "mse_identity": "E[(g_hat-r_1) dot (g_hat-r_2)] = E||g_hat-mu||^2 for independent unbiased A reference halves; g_hat itself may be biased.",
            "uncertainty": "Resample independent A-reference halves and whole paired production replicate pools jointly. Shared reference uncertainty is included; timing-pilot uncertainty is conditioned upon.",
        },
        "budget_comparisons": comparisons,
        "dependence": "Replicate pools are independent. A/B share groups; budget prefixes within a replicate overlap. They are not additional independent replicates.",
        "gradient_sign": "Existing accumulate_grads loss gradient = negative expected-reward ascent gradient; all arms/reference share this sign.",
    }


def _gram_from_files(paths):
    vectors = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in paths]
    if not vectors or any(v.ndim != 1 or v.numel() != vectors[0].numel() for v in vectors):
        raise RuntimeError("Gradient vector shape changed")
    K = np.zeros((len(vectors), len(vectors)), dtype=np.float64)
    for start in range(0, vectors[0].numel(), 32768):
        block = torch.stack([v[start : start + 32768].double() for v in vectors]).numpy()
        if not np.isfinite(block).all():
            raise FloatingPointError("Nonfinite saved gradient")
        K += block @ block.T
    return K


def run_efficiency(
    model,
    tasks,
    args,
    output_dir,
    metadata,
    groups=8,
    pilot_groups=2,
    reference_groups=4,
    budgets=None,
    replicates=4,
    seed=20261128,
    bootstrap=1000,
    mean_check=False,
    resume=False,
    pilot_only=False,
):
    """``groups`` is a predeclared production pool cap PER replicate, not a training
    update count. ``pilot_only=True`` performs only the timing pilot and persists
    the proposed full workload; resume=True continues that identical design.
    """
    tasks = list(tasks)
    if not tasks or groups < 2 or pilot_groups < 2 or replicates < 2:
        raise ValueError("Need tasks, >=2 pilot groups, >=2 production groups and >=2 replicates")
    if reference_groups < 4 or reference_groups % 2 or bootstrap < 1:
        raise ValueError("Need even reference_groups>=4 and bootstrap>=1")
    if len({str(t["id"]) for t in tasks}) != len(tasks):
        raise ValueError("Task identifiers must be unique")
    if args.sampler != "candidate":
        raise ValueError(
            "A/B efficiency requires the SAME candidate sampler; C is a different policy"
        )
    if getattr(model.model, "training", False):
        raise ValueError("Frozen-checkpoint diagnostics require model.eval()")
    if budgets is not None:
        budgets = list(budgets)
        if not budgets or any(not math.isfinite(float(t)) or float(t) <= 0 for t in budgets):
            raise ValueError("Budgets must be positive finite seconds")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    initial_hash = lora_hash(model.lora_params)
    initial_version = model.model_version
    if metadata.get("adapter_sha256") not in (None, initial_hash):
        raise RuntimeError("Supplied checkpoint metadata does not match current LoRA weights")
    spec = {
        "schema": 1,
        "metadata": metadata,
        "checkpoint_adapter_sha256": initial_hash,
        "base_model_identity": model.model_id,
        "model_version": initial_version,
        "config": args.dict(),
        "task_pool": tasks,
        "prompt_distribution": "uniform_with_replacement_from_supplied_tasks",
        "groups_per_replicate": groups,
        "pilot_groups": pilot_groups,
        "reference_groups": reference_groups,
        "budgets_requested": budgets,
        "replicates": replicates,
        "seed": seed,
        "bootstrap": bootstrap,
        "mean_check": mean_check,
        "algorithm_version": ALGORITHM_VERSION,
        "torch_version": str(torch.__version__),
    }
    spec = json.loads(json.dumps(spec))
    run_id = json_hash(spec)
    identity_path = root / "efficiency_identity.json"
    if identity_path.exists():
        if not resume:
            raise FileExistsError(
                "Diagnostic exists; use explicit resume or a new output directory"
            )
        if json.loads(identity_path.read_text()) != spec:
            raise RuntimeError(
                "Efficiency identity/checkpoint/config/task pool changed; use new output"
            )
    else:
        if any(p.name != "run.lock" for p in root.iterdir()):
            raise FileExistsError("Refuse nonempty output without matching diagnostic identity")
        save_json(identity_path, spec)
    timing_path = root / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    unknown_elapsed_count = timing.get("unknown_elapsed_sessions", 0) + int(timing.get("active", False))
    previous_elapsed = timing.get("elapsed_seconds", 0.0)
    start = time.perf_counter()
    save_json(timing_path, {
        "active": True,
        "elapsed_seconds": previous_elapsed,
        "unknown_elapsed_sessions": unknown_elapsed_count,
    })
    original_rng = save_rng()
    original_grads = [None if p.grad is None else p.grad.detach().clone() for _, p in model.lora_params]
    parameters = sum(p.numel() for _, p in model.lora_params)

    def unchanged():
        if model.model_version != initial_version or lora_hash(model.lora_params) != initial_hash:
            raise RuntimeError("Frozen checkpoint changed during diagnostic")

    def record(namespace, replicate, index, methods):
        d = root / "records" / namespace / f"rep_{replicate:03d}" / f"group_{index:05d}"
        task_index = int(
            np.random.default_rng(
                derive_seed("efficiency-task", seed, namespace, replicate, index)
            ).integers(len(tasks))
        )
        task = tasks[task_index]
        group_seed = derive_seed("efficiency-rollout", seed, namespace, replicate, index)
        key = {
            "run_id": run_id,
            "namespace": namespace,
            "replicate": replicate,
            "index": index,
            "task_id": task["id"],
            "rollout_seed": group_seed,
            "methods": list(methods),
        }
        if (d / "record.json").exists():
            meta = json.loads((d / "record.json").read_text())
            if meta["key"] != key:
                raise RuntimeError("Cached group identity mismatch")
            for m in methods:
                if file_hash(d / f"{m}.pt") != meta["gradient_sha256"][m]:
                    raise RuntimeError("Cached gradient checksum mismatch")
            return d, meta
        d.mkdir(parents=True, exist_ok=True)
        wait_for_gpu(model.device)
        begin = time.perf_counter()
        g = generate_completions(
            model, task, args, group_seed, "candidate", reward_function=args.reward_function
        )
        wait_for_gpu(model.device)
        generation_seconds = time.perf_counter() - begin
        common_start = time.perf_counter()
        roll = group_to_dict(g)
        save_json(d / "rollout.json", roll)
        common_seconds = time.perf_counter() - common_start
        order = methods if (replicate * groups + index) % 2 == 0 else tuple(reversed(methods))
        method_costs, hashes = {}, {}
        for m in order:
            if torch.device(model.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(model.device)
            wait_for_gpu(model.device)
            begin = time.perf_counter()
            zero_shortcut = bool(
                args.skip_all_zero_backward and not np.any(np.abs(g.advantages) > 0)
            )
            if zero_shortcut:
                # EXACT existing training optimization. Keep the complete group
                # (including its zero vector) in every statistical denominator.
                for _, parameter in model.lora_params:
                    parameter.grad = torch.zeros_like(parameter)
                vector = flat_grad(model.lora_params)
                cost = {
                    "forward_seconds": 0.0,
                    "score_cpu_seconds": 0.0,
                    "backward_seconds": 0.0,
                    "max_replay_logq_error": 0.0,
                    "max_quad_logp_error": 0.0,
                    "max_quad_score_relative_error": 0.0,
                    "max_nodes": 0,
                    "surrogate": 0.0,
                    "decisions": 0,
                    "gradient_norm": 0.0,
                    "lora_A_gradient_norm": 0.0,
                    "lora_B_gradient_norm": 0.0,
                    "zero_coefficient_backward_skipped": True,
                }
            else:
                vector, cost = accumulate_grads(model, [g], args, m, True)
            wait_for_gpu(model.device)
            elapsed = time.perf_counter() - begin
            cost.setdefault("seconds", elapsed)
            io_start = time.perf_counter()
            save_torch(d / f"{m}.pt", vector)
            hashes[m] = file_hash(d / f"{m}.pt")
            io_seconds = time.perf_counter() - io_start
            method_costs[m] = {
                "forward_integration_backward_seconds": elapsed,
                "gradient_serialization_checksum_seconds": io_seconds,
                "peak_allocated_gpu_bytes": (
                    torch.cuda.max_memory_allocated(model.device)
                    if torch.device(model.device).type == "cuda"
                    else None
                ),
                "components": cost,
            }
            del vector
        audit_start = time.perf_counter()
        unchanged()
        audit_seconds = time.perf_counter() - audit_start
        for m in methods:
            method_costs[m]["standalone_charged_seconds"] = (
                generation_seconds
                + common_seconds
                + audit_seconds
                + method_costs[m]["forward_integration_backward_seconds"]
                + method_costs[m]["gradient_serialization_checksum_seconds"]
            )
        meta = {
            "key": key,
            "method_order": list(order),
            "gradient_sha256": hashes,
            "generation_reward_seconds": generation_seconds,
            "common_transcript_write_seconds": common_seconds,
            "checkpoint_audit_seconds": audit_seconds,
            "costs": method_costs,
            "nonzero_advantage_group": bool(np.any(np.abs(g.advantages) > 1e-12)),
            "rollout_group_size": len(g.trajectories),
            "gradient_parameter_count": parameters,
            "cost_scope": "Synchronized generation/reward + one score/backward + one vector write/checksum + transcript/audit. Final record commit and analysis are separately included in diagnostic wall time.",
        }
        save_json(d / "record.json", meta)
        return d, meta

    try:
        pilots = [record("pilot", 0, j, METHODS) for j in range(pilot_groups)]
        pilot_costs = [
            [z[1]["costs"][m]["standalone_charged_seconds"] for m in METHODS] for z in pilots
        ]
        plan_path = root / "budget_plan.json"
        expected_plan = plan_budgets(pilot_costs, budgets, groups)
        expected_plan["frozen_before_production"] = True
        expected_plan["pilot_record_run_id"] = run_id
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan != expected_plan:
                raise RuntimeError("Frozen timing allocation was changed; use a new diagnostic")
        else:
            plan = expected_plan
            save_json(plan_path, plan)
        pair_cost = np.mean(
            [
                z[1]["generation_reward_seconds"]
                + z[1]["common_transcript_write_seconds"]
                + z[1]["checkpoint_audit_seconds"]
                + sum(
                    v["forward_integration_backward_seconds"]
                    + v["gradient_serialization_checksum_seconds"]
                    for v in z[1]["costs"].values()
                )
                for z in pilots
            ]
        )
        workload = {
            "production_pairs": groups * replicates,
            "reference_A_only_groups": reference_groups,
            "estimated_remaining_compute_seconds": float(
                groups * replicates * pair_cost
                + reference_groups * np.mean(np.asarray(pilot_costs)[:, 0])
            ),
            "estimated_vector_bytes_all_phases": int(
                parameters * 4 * (2 * pilot_groups + 2 * groups * replicates + reference_groups)
            ),
            "parameter_count": parameters,
            "budget_plan": plan,
            "pilot_nonzero_advantage_groups": sum(z[1]["nonzero_advantage_group"] for z in pilots),
            "pilot_total_groups": pilot_groups,
            "warning": "Pilot estimates are uncertain; no hard resource guarantee. Actual diagnostic total includes A+B paired work plus reference/pilot/analysis, unlike each hypothetical standalone arm.",
        }
        save_json(root / "workload_plan.json", workload)
        if pilot_only:
            result = {
                "completed": False,
                "pilot_completed": True,
                "workload": workload,
                "adapter_unchanged": True,
                "resume_to_continue": True,
                "cumulative_elapsed_is_lower_bound": bool(unknown_elapsed_count),
                "unknown_elapsed_session_count": unknown_elapsed_count,
            }
            save_json(root / "pilot_summary.json", result)
            return result
        references = [record("reference", 0, j, ("order_only",)) for j in range(reference_groups)]
        production = [
            [record("production", r, j, METHODS) for j in range(groups)] for r in range(replicates)
        ]
        records = [record for pool in production for record in pool]
        paths = [d / f"{m}.pt" for d, _ in records for m in METHODS]
        rows = np.arange(len(paths)).reshape(replicates, groups, len(METHODS))
        costs = np.array([
            [meta["costs"][m]["standalone_charged_seconds"] for m in METHODS]
            for _, meta in records
        ]).reshape(rows.shape)
        ref_rows = np.arange(len(paths), len(paths) + len(references))
        paths.extend(d / "order_only.pt" for d, _ in references)
        K = _gram_from_files(paths)
        summary = efficiency_statistics(
            K, rows, ref_rows, costs, plan, bootstrap=bootstrap, seed=seed, mean_check=mean_check
        )
        flat_records = [meta for _, meta in records]
        breakdown = {}
        generation_mean = float(np.mean([z["generation_reward_seconds"] for z in flat_records]))
        for m in METHODS:
            measured = [z["costs"][m] for z in flat_records]
            components = [cost["components"] for cost in measured]
            breakdown[m] = {
                "mean_generation_reward_seconds": generation_mean,
                "mean_total_score_backward_seconds": float(np.mean([
                    cost["forward_integration_backward_seconds"] for cost in measured
                ])),
                "mean_serialization_checksum_seconds": float(np.mean([
                    cost["gradient_serialization_checksum_seconds"] for cost in measured
                ])),
                "mean_components_seconds": {
                    key: float(np.mean([cost[key] for cost in components]))
                    for key in ("forward_seconds", "score_cpu_seconds", "backward_seconds")
                },
                "max_quadrature_nodes": max(cost["max_nodes"] for cost in components),
                "max_quad_logp_error": max(cost["max_quad_logp_error"] for cost in components),
                "max_quad_score_relative_error": max(
                    cost["max_quad_score_relative_error"] for cost in components
                ),
            }
        compute_only = {
            m: breakdown[m]["mean_generation_reward_seconds"]
            + breakdown[m]["mean_total_score_backward_seconds"]
            for m in METHODS
        }
        va = summary["covariance"]["order_only_covariance_trace"]
        vb = summary["covariance"]["retained_covariance_trace"]
        summary.update(
            {
                "completed": True,
                "run_id": run_id,
                "metadata": metadata,
                "parameter_count": parameters,
                "checkpoint_adapter_sha256": initial_hash,
                "cumulative_elapsed_is_lower_bound": bool(unknown_elapsed_count),
                "unknown_elapsed_session_count": unknown_elapsed_count,
                "production_cost_breakdown": breakdown,
                "compute_only_cost_variance_screen": {
                    "mean_generation_reward_and_estimator_seconds": compute_only,
                    "order_only_variance_times_compute_seconds": va * compute_only["order_only"],
                    "retained_variance_times_compute_seconds": vb * compute_only["retained"],
                    "retained_to_order_variance_cost_ratio": (
                        vb * compute_only["retained"] / (va * compute_only["order_only"])
                        if va > 0
                        else None
                    ),
                    "scope": "Additional asymptotic screen excluding diagnostic vector I/O/checksum/checkpoint audits. Primary budget comparisons INCLUDE these costs. Neither includes optimizer/validation, and one IID RLOO group is not a literal prompts_per_update training update.",
                },
                "budget_plan": plan,
                "prompt_distribution": spec["prompt_distribution"],
                "prompt_count": len(tasks),
                "reward_function": args.reward_function,
                "zero_advantage_groups_retained": sum(
                    not z["nonzero_advantage_group"] for z in flat_records
                ),
                "all_zero_group_handling": "All groups/zero vectors remain in every statistical denominator. The existing configured skip_all_zero_backward optimization is honored iff all advantages are exactly zero; otherwise accumulate_grads is unchanged. No optimizer/momentum update occurs in this gradient diagnostic.",
                "zero_coefficient_backward_shortcut_enabled": bool(args.skip_all_zero_backward),
                "zero_coefficient_backward_shortcut_group_count": sum(
                    bool(
                        z["costs"]["order_only"]["components"].get(
                            "zero_coefficient_backward_skipped", False
                        )
                    )
                    for z in flat_records
                ),
                "adapter_unchanged": True,
                "optimizer_updates": 0,
                "numerical_B": "Existing configured quadrature and tolerance failures are unchanged. A reference MSE includes B numerical error but no deterministic certificate of that bias is assumed.",
                "cost_limitations": "Paired method order alternates. Cache/thermal/order effects can remain. Standalone charged times reconstruct one-arm work; measured-cost replay is not an actual standalone interrupted run. Checkpoint/model loading and final scientific analysis are common diagnostic overhead, not per-estimator sample costs.",
            }
        )
        unchanged()
        np.savez_compressed(
            root / "efficiency_grams.npz",
            gram=K,
            production_rows=rows,
            reference_rows=ref_rows,
            standalone_seconds=costs,
        )
        A, B = rows[:, :, 0].ravel(), rows[:, :, 1].ravel()
        np.savez_compressed(
            root / "production_paired_grams.npz",
            order_only=K[np.ix_(A, A)],
            retained=K[np.ix_(B, B)],
            cross=K[np.ix_(A, B)],
        )
        summary["paired_group_gram_file"] = "production_paired_grams.npz"
        summary["paired_group_gram_independent_group_count"] = len(A)
        summary["diagnostic_elapsed_seconds_this_invocation"] = time.perf_counter() - start
        summary["diagnostic_elapsed_seconds_all_invocations_through_analysis"] = (
            previous_elapsed + summary["diagnostic_elapsed_seconds_this_invocation"]
        )
        summary["diagnostic_total_cost_note"] = (
            "Completed and caught-failure invocations include pilot, reference, both estimators, I/O, analysis and replayed work. A killed session has unknown elapsed time, so the accumulated time is a lower bound. Model/checkpoint loading occurs before this function."
        )
        save_json(root / "summary.json", summary)
        return summary
    finally:
        for (_, p), previous in zip(model.lora_params, original_grads):
            p.grad = previous
        restore_rng(original_rng)
        save_json(timing_path, {
            "active": False,
            "elapsed_seconds": previous_elapsed + time.perf_counter() - start,
            "unknown_elapsed_sessions": unknown_elapsed_count,
        })
