"""Finite-budget diagnostics: mathematical identities and actual CPU LoRA replay."""

import fcntl
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.helpers import tiny_model, config, task, data
from rb_diffusion_rl.diagnostics.gradient_efficiency import (
    METHODS, efficiency_statistics, plan_budgets, run_efficiency,
)
from rb_diffusion_rl.training.checkpoint import lora_hash


def statistics(A, B, refs, costs=None, pilot=None, budgets=(2.5,), bootstrap=10, mean_check=False):
    A, B = np.asarray(A, float), np.asarray(B, float)
    R, G, P = A.shape
    assert B.shape == A.shape
    vectors = np.stack([A, B], axis=2).reshape(-1, P)
    rows = np.arange(len(vectors)).reshape(R, G, 2)
    ref_rows = np.arange(len(vectors), len(vectors) + len(refs))
    vectors = np.concatenate([vectors, np.asarray(refs, float)])
    costs = np.ones((R, G, 2)) if costs is None else costs
    pilot = np.ones((2, 2)) if pilot is None else pilot
    plan = plan_budgets(pilot, budgets, G)
    result = efficiency_statistics(vectors @ vectors.T, rows, ref_rows, costs, plan,
                                   bootstrap=bootstrap, seed=120, mean_check=mean_check)
    return result


def comparison(result, mode, budget=2.5):
    return next(x for x in result["budget_comparisons"] if x["mode"] == mode and x["budget_seconds"] == budget)


def test_reference_cross_mse_is_unbiased_even_for_biased_estimator():
    # True mean=2; estimator is identically3 and has MSE1. Enumerate all
    # equiprobable independent A-reference Rademacher outcomes, not a simulation.
    estimates = []
    for signs in itertools.product((-1, 1), repeat=4):
        result = statistics(np.full((2, 3, 1), 3), np.full((2, 3, 1), 3),
                            (2 + np.asarray(signs))[:, None], bootstrap=1)
        item = comparison(result, "pilot_planned_fixed_count")
        estimates.append(item["mse"]["retained"]["signed_reference_corrected_mse"])
    assert np.mean(estimates) == pytest.approx(1.0)


def test_signed_mse_is_not_clipped_and_zero_groups_are_retained():
    zeros = np.zeros((2, 4, 1))
    result = statistics(zeros, zeros, [[1], [1], [-1], [-1]])
    item = comparison(result, "measured_cost_budget_replay")
    assert item["status"] == "available"
    assert item["mse"]["order_only"]["signed_reference_corrected_mse"] == -1.0
    assert result["covariance"]["zero_gradient_groups_retained"] == 8
    assert result["covariance"]["fractional_variance_reduction"] is None
    assert result["covariance"]["variance_reduction_bootstrap95_exploratory"] is None
    assert "optional_mean_check" not in result["covariance"]


def test_covariance_attribution_and_cost_break_even_use_full_vectors():
    A = np.arange(24, dtype=float).reshape(2, 4, 3)
    B = 0.25 * A
    costs = np.ones((2, 4, 2)); costs[:, :, 1] = 2
    result = statistics(A, B, np.zeros((4, 3)), costs)
    s = result["covariance"]
    va = np.var(A.reshape(-1, 3), axis=0, ddof=1).sum()
    assert s["order_only_covariance_trace"] == pytest.approx(va)
    assert s["retained_covariance_trace"] == pytest.approx(va / 16)
    assert s["paired_residual_covariance_trace"] == pytest.approx(va * 0.75**2)
    assert s["order_only_covariance_trace"] == pytest.approx(
        s["retained_covariance_trace"] + s["paired_residual_covariance_trace"]
        + 2 * s["retained_residual_cross_covariance_trace"])
    assert result["cost_variance_screen"]["maximum_cost_ratio_for_lower_asymptotic_variance"] == pytest.approx(16)
    assert result["cost_variance_screen"]["retained_to_order_variance_cost_ratio"] == pytest.approx(1 / 8)


def test_pilot_counts_are_not_retroactively_changed_to_hide_overrun():
    values = np.arange(8.).reshape(2, 4, 1)
    costs = np.full((2, 4, 2), 2.0)
    result = statistics(values, values, np.zeros((4, 1)), costs, budgets=(3.0,))
    planned = comparison(result, "pilot_planned_fixed_count", 3.0)
    replay = comparison(result, "measured_cost_budget_replay", 3.0)
    assert planned["counts"] == [[3, 3], [3, 3]]
    assert planned["realized_standalone_seconds"] == [[6, 6], [6, 6]]
    assert planned["budget_overrun_seconds"] == [[3, 3], [3, 3]]
    assert replay["counts"] == [[1, 1], [1, 1]]
    assert replay["realized_standalone_seconds"] == [[2, 2], [2, 2]]
    assert replay["sample_count_stopping_bias_possible"] is True


def test_censored_or_zero_group_replicates_are_not_selectively_dropped():
    values = np.ones((3, 4, 1))
    costs = np.ones((3, 4, 2)); costs[0] = 0.1
    result = statistics(values, values, np.zeros((4, 1)), costs)
    replay = comparison(result, "measured_cost_budget_replay")
    assert replay["status"] == "censored_by_group_cap"
    assert replay["mse"] is None
    costs[0] = 100
    result = statistics(values, values, np.zeros((4, 1)), costs)
    replay = comparison(result, "measured_cost_budget_replay")
    assert replay["status"] == "infeasible_zero_groups"
    assert replay["mse"] is None


def test_mean_check_is_opt_in_and_reference_overlap_is_rejected():
    x = np.ones((2, 3, 1))
    result = statistics(x, x, np.zeros((4, 1)), mean_check=True)
    assert "optional_mean_check" in result["covariance"]
    rows = np.arange(12).reshape(2, 3, 2)
    with pytest.raises(ValueError, match="distinct"):
        efficiency_statistics(np.eye(16), rows, [0, 13, 14, 15], np.ones_like(rows, float),
                              plan_budgets(np.ones((2, 2)), [2.5], 3), bootstrap=1)


@pytest.mark.parametrize("bad", ([0], [-1], [float("nan")], [float("inf")]))
def test_bad_budgets_fail_early(bad):
    with pytest.raises(ValueError):
        plan_budgets([[1, 1], [1, 1]], bad, 3)


def test_pilot_reports_insufficient_pool_cap_without_capping_samples():
    plan = plan_budgets([[1, 100], [1, 100]], None, 8)
    assert not plan["has_usable_fixed_count_budget"]
    assert plan["suggested_minimum_pool_cap_from_mean_cost_ratio"] == 101
    assert all(p["status"] == "censored_by_group_cap" for p in plan["budgets"])


def test_actual_cpu_backward_pilot_resume_and_full_budget_analysis(tmp_path):
    cfg = config()
    model = tiny_model(cfg)
    original = lora_hash(model.lora_params)
    for _, p in model.lora_params:
        p.grad = torch.full_like(p, 0.125)
    gradients = [p.grad.clone() for _, p in model.lora_params]
    rng = torch.get_rng_state().clone()
    options = dict(groups=2, pilot_groups=2, reference_groups=4, replicates=2,
                   bootstrap=5, seed=9123)
    pilot = run_efficiency(model, [task(0), task(1)], cfg, tmp_path, {"fixture": "synthetic"},
                           pilot_only=True, **options)
    assert pilot["pilot_completed"] is True
    assert len(list(tmp_path.glob("records/pilot/rep_*/group_*/record.json"))) == 2
    assert not (tmp_path / "records/production").exists()
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(g, p.grad) for g, (_, p) in zip(gradients, model.lora_params))
    first = next(tmp_path.glob("records/pilot/rep_*/group_*/order_only.pt"))
    timestamp = first.stat().st_mtime_ns
    result = run_efficiency(model, [task(0), task(1)], cfg, tmp_path, {"fixture": "synthetic"},
                            resume=True, **options)
    assert result["completed"] is True
    assert result["optimizer_updates"] == 0
    assert first.stat().st_mtime_ns == timestamp
    assert lora_hash(model.lora_params) == original
    assert all(torch.equal(g, p.grad) for g, (_, p) in zip(gradients, model.lora_params))
    assert torch.equal(rng, torch.get_rng_state())
    assert result["covariance"]["independent_group_count"] == 4
    assert (tmp_path / "efficiency_grams.npz").is_file()
    paired = np.load(tmp_path / "production_paired_grams.npz")
    assert set(paired.files) == {"order_only", "retained", "cross"}
    assert paired["order_only"].shape == (4, 4)
    assert result["paired_group_gram_independent_group_count"] == 4
    assert not result["cumulative_elapsed_is_lower_bound"]
    all_records = [json.loads(p.read_text()) for p in tmp_path.glob("records/*/rep_*/group_*/record.json")]
    assert len({r["key"]["rollout_seed"] for r in all_records}) == 10
    assert all(r["key"]["methods"] == ["order_only"] for r in all_records if r["key"]["namespace"] == "reference")
    assert all(set(r["key"]["methods"]) == set(METHODS) for r in all_records if r["key"]["namespace"] != "reference")
    with pytest.raises(FileExistsError):
        run_efficiency(model, [task(0), task(1)], cfg, tmp_path, {"fixture": "synthetic"}, **options)
    with pytest.raises(RuntimeError, match="identity"):
        run_efficiency(model, [task(0), task(1)], cfg, tmp_path, {"fixture": "changed"}, resume=True, **options)
    plan_path = tmp_path / "budget_plan.json"
    plan = json.loads(plan_path.read_text())
    plan["budgets"][0]["counts"]["retained"] += 1
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="allocation was changed"):
        run_efficiency(model, [task(0), task(1)], cfg, tmp_path, {"fixture": "synthetic"}, resume=True, **options)


def test_failed_quadrature_never_commits_half_pair_or_skips_group(tmp_path):
    cfg = config()
    model = tiny_model(cfg)
    original = lora_hash(model.lora_params)
    from rb_diffusion_rl.diagnostics import gradient_efficiency as efficiency
    actual = efficiency.accumulate_grads

    def fail_B(adapter_, groups_, cfg_, method, return_vector):
        if method == "retained":
            raise RuntimeError("Quadrature failed tolerance synthetic injected failure")
        return actual(adapter_, groups_, cfg_, method, return_vector)

    with patch.object(efficiency, "accumulate_grads", fail_B):
        with pytest.raises(RuntimeError, match="Quadrature failed"):
            run_efficiency(model, [task()], cfg, tmp_path, {}, groups=2, pilot_groups=2,
                           reference_groups=4, replicates=2, bootstrap=2)
    assert not list(tmp_path.glob("records/pilot/rep_*/group_*/record.json"))
    assert list(tmp_path.glob("records/pilot/rep_*/group_*/order_only.pt"))
    assert not json.loads((tmp_path / "timing.json").read_text())["active"]
    assert lora_hash(model.lora_params) == original








def test_same_checkpoint_and_candidate_policy_required(tmp_path):
    cfg = config(arm="C")
    model = tiny_model(cfg)
    with pytest.raises(ValueError, match="candidate"):
        run_efficiency(model, [task()], cfg, tmp_path, {})
    cfg = config()
    model = tiny_model(cfg)
    with pytest.raises(RuntimeError, match="metadata does not match"):
        run_efficiency(model, [task()], cfg, tmp_path, {"adapter_sha256": "wrong-checkpoint"})
    model.model.train()
    with pytest.raises(ValueError, match="eval"):
        run_efficiency(model, [task()], cfg, tmp_path, {})


@pytest.mark.parametrize("skip", [False, True])
def test_configured_zero_coefficient_shortcut_is_exact_and_never_drops_group(tmp_path, skip):
    from rb_diffusion_rl.diagnostics import gradient_efficiency as efficiency
    cfg = config(skip_all_zero_backward=skip)
    model = tiny_model(cfg)
    t = task(); t["answer"] = "99"  # Tiny decoder can only return1 or2.
    with patch.object(efficiency, "accumulate_grads", wraps=efficiency.accumulate_grads) as backward:
        result = run_efficiency(model, [t], cfg, tmp_path, {}, groups=2, pilot_groups=2,
                                reference_groups=4, replicates=2, bootstrap=2, pilot_only=True)
    assert result["pilot_completed"]
    assert backward.call_count == (0 if skip else 4)
    records = list(tmp_path.glob("records/pilot/rep_*/group_*/record.json"))
    assert len(records) == 2
    for path in records:
        rec = json.loads(path.read_text())
        assert not rec["nonzero_advantage_group"]
        for m in METHODS:
            vector = torch.load(path.parent / f"{m}.pt", weights_only=True)
            assert torch.count_nonzero(vector) == 0
            assert rec["costs"][m]["standalone_charged_seconds"] > 0
            assert rec["costs"][m]["components"].get("zero_coefficient_backward_skipped", False) == skip


def test_cli_efficiency_dispatch_with_existing_output_lock(tmp_path):
    # Exercise the real parser/output-lock/runner chain. Only loading
    # external model/checkpoint files is replaced by the actual tiny LoRA model.
    import rb_diffusion_rl.diagnostics.diagnose as cli
    cfg = config()
    conf = tmp_path / "config.json"
    conf.write_text(json.dumps(cfg.dict()))
    dataset = tmp_path / "data"
    data(dataset)
    model_dir = tmp_path / "model"; model_dir.mkdir()
    checkpoint = tmp_path / "checkpoint.pt"; checkpoint.write_bytes(b"synthetic-loader-fixture")
    model = tiny_model(cfg)

    def load(args, loaded_cfg):
        return model, {"synthetic": True}

    with patch.object(cli, "_load_model", load):
        result = cli.main([
            "efficiency", "--config", str(conf), "--data-dir", str(dataset),
            "--model-dir", str(model_dir), "--checkpoint", str(checkpoint),
            "--out", str(tmp_path / "diagnostic"), "--pilot-only", "--tasks", "1",
            "--groups", "2", "--replicates", "2", "--bootstrap", "2",
        ])
    assert result["pilot_completed"]
    assert (tmp_path / "diagnostic" / "run.lock").exists()


def test_killed_session_time_remains_unknown_on_resume(tmp_path):
    cfg = config()
    model = tiny_model(cfg)
    options = dict(groups=2, pilot_groups=2, reference_groups=4, replicates=2,
                   bootstrap=2, seed=771, pilot_only=True)
    run_efficiency(model, [task()], cfg, tmp_path, {}, **options)
    path = tmp_path / "timing.json"
    timing = json.loads(path.read_text())
    timing["active"] = True
    path.write_text(json.dumps(timing))
    for _ in range(2):
        result = run_efficiency(model, [task()], cfg, tmp_path, {}, resume=True, **options)
        assert result["cumulative_elapsed_is_lower_bound"]
        assert result["unknown_elapsed_session_count"] == 1
        assert not json.loads(path.read_text())["active"]
