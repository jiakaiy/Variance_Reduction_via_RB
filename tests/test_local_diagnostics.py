"""Finite-state mathematics and synthetic real-backward tests (no LLaDA claim)."""
from collections import Counter
import itertools
import json
import math

import numpy as np
import pytest
import torch

from rb_diffusion_rl.diagnostics import local_variance as local
from rb_diffusion_rl.diagnostics.state_capture import capture_states, load_cache
from rb_diffusion_rl.policy.sampling import topk_candidates
from rb_diffusion_rl.policy.estimators import selection_order_marginalized_logp
from rb_diffusion_rl.training.checkpoint import lora_hash
from tests.helpers import tiny_model, config, task


def fixture_cache(cfg=None, real=None, all_commit=False):
    cfg = cfg or config(top_k=3, num_transfer_tokens=1)
    real = real or tiny_model(cfg)
    positions = torch.tensor([3, 4] if all_commit else [3, 4, 5])
    input_ids = torch.tensor([1, 2, 3, 16, 16, 16, 16])
    with torch.no_grad():
        values, ids, mass, gap = topk_candidates(real.get_logits(input_ids, positions), cfg, real.mask_id)
    state = dict(state_id="fixture0", task_id="synthetic", source_group=0,
                 trajectory_index=0, step_index=0, block_index=0,
                 active_count=len(positions), stage_fraction=0., input_ids=input_ids,
                 positions=positions, cand_ids=ids, cand_logits=values,
                 topk_mass=mass, topk_gap=gap, original_advantage=0.75)
    return {"schema": 1, "identity": {"sampler": "candidate", "config": cfg.dict(),
            "provenance": "synthetic_test_only"}, "states": [state]}, cfg, real


def test_canonical_action_forgets_order_and_discarded_tokens():
    positions = torch.tensor([12, 8, 15])
    vocab = torch.tensor([[101, 102], [201, 202], [301, 302]])
    a = local.canonical_action(positions, vocab, [1, 0, 1], [0, 1])
    b = local.canonical_action(positions, vocab, [1, 0, 0], [1, 0])
    assert a == b == ((8, 201), (12, 102))


@pytest.mark.parametrize("initial_only", [True, False])
def test_full_non_mask_support_preserves_positions_without_fabricating_gap(tmp_path, initial_only):
    cfg = config(top_k=16)  # The fixture has 17 tokens including MASK.
    model = tiny_model(cfg)
    metadata = {"adapter_sha256": lora_hash(model.lora_params)}
    capture_states(model, [task()], cfg, tmp_path, metadata, task_count=1, initial_only=initial_only)
    cache = load_cache(tmp_path / "states.pt")
    out = tmp_path / "local"
    report = local.run_local(cache, cfg, out, action_draws=4, score_draws=2, bootstrap=0)
    for state, filename in zip(cache["states"], report["state_results"], strict=True):
        unavailable = [None] * state["active_count"]
        assert state["topk_gap"] == unavailable
        assert not (state["cand_ids"] == model.mask_id).any()
        result = json.loads((out / filename).read_text())
        assert result["proposal_concentration"]["cached_cutoff_logit_gap"] == unavailable


@pytest.mark.parametrize("gaps,expected", [
    (torch.tensor([math.inf, math.nan, -math.inf]), [None, None, None]),
    ([1e-300, 0.0, None], [1e-300, 0.0, None]),
    (None, []),
])
def test_cached_gaps_accept_legacy_nonfinite_values_and_preserve_ties(tmp_path, gaps, expected):
    cache, cfg, _ = fixture_cache()
    cache["states"][0]["topk_gap"] = gaps
    report = local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2, bootstrap=0)
    result = json.loads((tmp_path / report["state_results"][0]).read_text())
    assert result["proposal_concentration"]["cached_cutoff_logit_gap"] == expected


def test_collision_moments_exhaustive_unbiased_and_dependence_correct():
    probabilities = (.2, .8)
    n = 5
    mean = variance_estimate = second = 0.
    for sequence in itertools.product(range(2), repeat=n):
        weight = math.prod(probabilities[x] for x in sequence)
        stats = local.collision_statistics(sequence)
        estimate = stats["collision_probability_U_statistic"]
        mean += weight * estimate
        second += weight * estimate ** 2
        variance_estimate += weight * stats["U_statistic_variance_unbiased_estimate"]
    rho, tau = sum(p*p for p in probabilities), sum(p**3 for p in probabilities)
    exact_variance = (2*(rho-rho*rho) + 4*(n-2)*(tau-rho*rho))/(n*(n-1))
    assert mean == pytest.approx(rho, abs=1e-13)
    assert second - mean**2 == pytest.approx(exact_variance, abs=1e-13)
    assert variance_estimate == pytest.approx(exact_variance, abs=1e-13)
    zero = local.collision_statistics(list(range(20)))
    assert zero["collision_probability_U_statistic"] == 0
    assert 0 < zero["conservative_confidence_interval"][1] < 1
    assert zero["independent_disjoint_pairs"] == 10


def test_component_identity_and_exact_conditional_score_finite_enumeration():
    cfg = config(top_k=2, num_transfer_tokens=1)
    values = torch.tensor([[.3, -.8], [-.1, .6]], dtype=torch.double)
    records = []
    for y in itertools.product(range(2), repeat=2):
        for selected in range(2):
            z = values.clone().requires_grad_()
            logp = selection_order_marginalized_logp(z, list(y), [selected], cfg.temperature, cfg.selection_temperature)
            score = torch.autograd.grad(logp, z)[0].detach().numpy()
            probability = float(logp.detach().exp())
            records.append((y, selected, probability, score))
    assert sum(item[2] for item in records) == pytest.approx(1.)
    expected_a = np.zeros_like(values.numpy())
    expected_b = np.zeros_like(values.numpy())
    variance_a = variance_b = residual_energy = 0.
    for y, selected, probability, a in records:
        compatible = [r for r in records if r[1] == selected and r[0][selected] == y[selected]]
        marginal = sum(r[2] for r in compatible)
        exact_b = sum(r[2] * r[3] for r in compatible) / marginal
        logp_b, b, audit = local.score_gradient(values, list(y), [selected], "retained", "candidate", cfg.dict())
        assert math.exp(logp_b) == pytest.approx(marginal, abs=1e-10)
        np.testing.assert_allclose(b, exact_b, atol=1e-9)
        discarded, proposals = local.proposal_components(values, list(y), [selected], cfg, "candidate")
        selection = a - proposals.numpy()
        marginal_selection = b.numpy() - (proposals - discarded).numpy()
        np.testing.assert_allclose(a - b.numpy(), discarded.numpy() + selection - marginal_selection, atol=1e-14)
        expected_a += probability * a
        expected_b += probability * exact_b
        variance_a += probability * np.square(a).sum()
        variance_b += probability * np.square(exact_b).sum()
        residual_energy += probability * np.square(a-exact_b).sum()
    np.testing.assert_allclose(expected_a, 0., atol=1e-14)
    np.testing.assert_allclose(expected_b, 0., atol=1e-14)
    assert variance_a - variance_b == pytest.approx(residual_energy, abs=1e-13)
    assert residual_energy > 0


def test_attribution_direct_vectors_signed_cross_and_optional_mean():
    rng = np.random.default_rng(492)
    vectors = rng.normal(size=(4, 7, 11))
    grams = local._grams(vectors, chunk=3)
    answer = local.attribution_statistics(grams, bootstrap=40, seed=19)
    a, b, token, proposal = vectors
    d, correction = a-b, a-b-token
    covariance = lambda x: float(np.square(x-x.mean(0)).sum()/(len(x)-1))
    traces = answer["covariance_trace"]
    assert traces["order_only"] == pytest.approx(covariance(a))
    assert traces["retained"] == pytest.approx(covariance(b))
    assert traces["residual"] == pytest.approx(covariance(d))
    expected_cross = 2 * np.sum((b-b.mean(0)) * (d-d.mean(0))) / (len(a)-1)
    assert answer["twice_signed_retained_residual_covariance"] == pytest.approx(expected_cross)
    assert abs(answer["variance_decomposition_closure_error"]) < 1e-12
    assert abs(answer["residual_energy_closure_error"]) < 1e-12
    assert answer["component_second_moments"]["selection_correction"] == pytest.approx(np.square(correction).sum()/len(a))
    assert "optional_mean_check" not in answer
    checked = local.attribution_statistics(grams, bootstrap=0, mean_check=True)
    assert checked["optional_mean_check"]["paired_mean_difference_norm"] == pytest.approx(np.linalg.norm(d.mean(0)))
    # All actions differ: residual energy remains measurable without repeats.
    partition = local._pair_distance_partition(grams, list(range(len(a))))
    different = partition["different_retained_actions"]
    assert partition["identical_retained_actions"]["unordered_pair_count"] == 0
    assert different["mean_half_squared_A_distance"] == pytest.approx(covariance(a))
    assert different["mean_half_squared_residual_distance"] == pytest.approx(covariance(d))
    assert different["mean_signed_B_residual_difference_inner_product"] == pytest.approx(expected_cross)


@pytest.mark.parametrize("kind", ["ordinary", "constant", "near_constant", "tiny"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_grams_preserve_degenerate_variance_decisions(kind, dtype):
    vectors = np.random.default_rng(82).normal(size=(4, 7, 131)).astype(dtype)
    if kind == "constant":
        vectors[:] = vectors[:, :1]
    elif kind == "near_constant":
        vectors[:] = vectors[:, :1] + 1e-12 * vectors
    elif kind == "tiny":
        vectors *= 1e-12
    expected = np.zeros((4, 4, 7, 7))
    for start in range(0, vectors.shape[-1], 16):
        x = np.asarray(vectors[:, :, start : start + 16], dtype=np.float64)
        for i in range(4):
            for j in range(i, 4):
                block = x[i] @ x[j].T
                expected[i, j] += block
                if i != j:
                    expected[j, i] += block.T
    actual = local._grams(vectors, chunk=16)
    np.testing.assert_array_equal(actual, expected)
    assert local.attribution_statistics(actual, bootstrap=23, seed=91, mean_check=True) == (
        local.attribution_statistics(expected, bootstrap=23, seed=91, mean_check=True)
    )


def test_local_logit_resume_identity_and_no_reward_reweighting(tmp_path):
    cache, cfg, real = fixture_cache()
    out = tmp_path / "local"
    result = local.run_local(cache, cfg, out, action_draws=20, score_draws=4, bootstrap=20)
    state = json.loads((out / result["state_results"][0]).read_text())
    assert result["completed"]
    assert state["retained_action_repetition"]["draws"] == 20
    assert state["cached_original_advantage"] == .75
    assert "NOT reused" in state["estimand"]
    before = (out / "state_00000.json").read_bytes()
    again = local.run_local(cache, cfg, out, action_draws=20, score_draws=4, bootstrap=20, resume=True)
    assert result == again
    assert (out / "state_00000.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        local.run_local(cache, cfg, out, action_draws=20, score_draws=4, bootstrap=20)
    cache["states"][0]["cand_logits"][0, 0] += .1
    with pytest.raises(RuntimeError, match="identity mismatch"):
        local.run_local(cache, cfg, out, action_draws=20, score_draws=4, bootstrap=20, resume=True)


def test_lora_real_backward_all_commit_preserves_parameters_grads_rng(tmp_path):
    cfg = config(top_k=3, num_transfer_tokens=2)
    cache, cfg, real = fixture_cache(cfg=cfg, all_commit=True)
    before = lora_hash(real.lora_params)
    old_grads = []
    for _, p in real.lora_params:
        p.grad = torch.ones_like(p)
        old_grads.append(p.grad)
    random_before = torch.get_rng_state().clone()
    result = local.run_local(cache, cfg, tmp_path, action_draws=8, score_draws=3,
                             bootstrap=10, model=real, space="lora")
    assert lora_hash(real.lora_params) == before
    assert torch.equal(torch.get_rng_state(), random_before)
    assert all(p.grad is g for (_, p), g in zip(real.lora_params, old_grads))
    state = json.loads((tmp_path / result["state_results"][0]).read_text())
    assert state["gradient_dimension"] == sum(p.numel() for _, p in real.lora_params)
    assert state["all_commit_negative_control"]["applicable"]
    assert state["within_block_fraction"] == 1.
    assert any(row["grouping"] == "within_block_stage" and row["stage"] == "late" for row in result["stage_summary"])
    assert "origin" in state
    assert len(state["proposal_concentration"]["supported_entropy_nats"]) == 2
    assert state["all_commit_negative_control"]["max_A_B_score_difference"] < 1e-10
    assert abs(state["variance_attribution"]["covariance_trace"]["residual"]) < 1e-9


def test_lora_replay_mismatch_is_fail_closed_and_restores_grads(tmp_path):
    cache, cfg, real = fixture_cache()
    cache["states"][0]["cand_logits"][0, 0] += 3
    before = lora_hash(real.lora_params)
    with pytest.raises(RuntimeError, match="replay mismatch"):
        local.run_local(cache, cfg, tmp_path, action_draws=8, score_draws=3,
                        bootstrap=5, model=real, space="lora")
    assert lora_hash(real.lora_params) == before
    assert not (tmp_path / "local_summary.json").exists()


def test_lora_vjp_matches_direct_joint_log_probability_backward():
    cache, cfg, real = fixture_cache()
    state = cache["states"][0]
    y, order = [0, 1, 2], [1]
    with local._read_only_lora(real):
        z, drift, _ = local._replay(real, state["input_ids"], state["positions"], state["cand_ids"], state["cand_logits"], cfg)
        value = selection_order_marginalized_logp(z.double(), y, order, cfg.temperature, cfg.selection_temperature)
        expected = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(value, [p for _, p in real.lora_params], retain_graph=True)]).numpy()
        _, score, _ = local.score_gradient(z.detach().double(), y, order, "order_only", "candidate", cfg.dict())
        measured, seconds = local._vjp(real, z, score)
        np.testing.assert_allclose(measured, expected, atol=2e-7, rtol=2e-6)
        assert drift == 0 and seconds >= 0


def test_lora_vjp_rejects_disconnected_parameter():
    cache, cfg, real = fixture_cache()
    state = cache["states"][0]
    real.lora_params.append(("disconnected_lora", torch.nn.Parameter(torch.ones(1))))
    z = real.get_candidate_logits(state["input_ids"], state["positions"], state["cand_ids"])
    with pytest.raises(RuntimeError, match="Missing/nonfinite LoRA gradient: disconnected_lora"):
        local._vjp(real, z, torch.ones_like(z))


def test_quadrature_failure_not_dropped(tmp_path, monkeypatch):
    cache, cfg, _ = fixture_cache()
    original = local.score_gradient
    def fail(values, y, order, method, *args, **kwargs):
        if method == "retained":
            raise RuntimeError("Quadrature failed tolerance. Stop; do not selectively drop this trajectory.")
        return original(values, y, order, method, *args, **kwargs)
    monkeypatch.setattr(local, "score_gradient", fail)
    with pytest.raises(RuntimeError, match="Quadrature failed tolerance"):
        local.run_local(cache, cfg, tmp_path, action_draws=8, score_draws=3, bootstrap=5)
    assert not (tmp_path / "state_00000.json").exists()
    assert not (tmp_path / "local_summary.json").exists()


def test_cache_policy_mismatch_and_duplicate_states_rejected(tmp_path):
    cache, cfg, _ = fixture_cache()
    cache["identity"]["config"]["temperature"] = .15
    with pytest.raises(RuntimeError, match="Cache/config mismatch"):
        local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2)
    cache["states"] *= 2
    with pytest.raises(ValueError, match="Duplicate state visit IDs"):
        local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2)


def test_repeated_state_visits_allowed_but_subset_resume_conflicts(tmp_path):
    cache, cfg, _ = fixture_cache()
    first = dict(cache["states"][0], visit_id="visit0")
    second = dict(cache["states"][0], visit_id="visit1")
    cache["states"] = [first, second]
    summary = local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2, bootstrap=0)
    assert summary["state_count"] == 2
    cache["states"] = [second]
    with pytest.raises(RuntimeError, match="identity mismatch"):
        local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2, bootstrap=0, resume=True)


def test_resume_detects_modified_gram_artifact(tmp_path):
    cache, cfg, _ = fixture_cache()
    local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2, bootstrap=0)
    with (tmp_path / "state_00000_grams.npz").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(RuntimeError, match="Incomplete or incompatible"):
        local.run_local(cache, cfg, tmp_path, action_draws=4, score_draws=2, bootstrap=0, resume=True)


def test_state_only_residual_is_discarded_token_score(tmp_path):
    cache, cfg, _ = fixture_cache()
    cache["identity"]["sampler"] = "state_only"
    summary = local.run_local(cache, cfg, tmp_path, action_draws=8, score_draws=4, bootstrap=0)
    state = json.loads((tmp_path / summary["state_results"][0]).read_text())
    moments = state["variance_attribution"]["component_second_moments"]
    assert abs(moments["selection_correction"]) < 1e-12
    assert moments["residual"] == pytest.approx(moments["discarded_proposal"], abs=1e-12)
    assert all(audit["nodes"] == 0 for audit in state["quadrature"]["all_B_action_audits"])


