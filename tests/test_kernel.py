"""Finite-support mathematical regressions; these do not claim LLaDA/GPU validation."""

import itertools
import json

import numpy as np
import pytest
import torch

from rb_diffusion_rl.policy import estimators as q
from rb_diffusion_rl.policy.estimators import latent_logp, retained_logp, selection_order_marginalized_logp
from rb_diffusion_rl.policy.sampling import token_logp_and_rates, sample_action


def settings(**overrides):
    result = {
        "temperature": 0.7,
        "selection_temperature": 0.7,
        "quadrature_nodes": 64,
        "max_quadrature_nodes": 512,
        "quadrature_logp_tolerance": 2e-5,
        "quadrature_score_abs_tolerance": 2e-5,
        "quadrature_score_rel_tolerance": 2e-4,
    }
    result.update(overrides)
    return result


def exhaustive_retained(values, proposals, selected, cfg):
    z = torch.as_tensor(values, dtype=torch.float64).detach().clone().requires_grad_(True)
    outside = [j for j in range(len(proposals)) if j not in selected]
    terms = []
    for discarded in itertools.product(range(z.shape[1]), repeat=len(outside)):
        y = list(proposals)
        for j, token in zip(outside, discarded):
            y[j] = token
        terms.append(
            selection_order_marginalized_logp(
                z,
                y,
                selected,
                temperature=cfg["temperature"],
                select_temp=cfg["selection_temperature"],
            )
        )
    value = torch.logsumexp(torch.stack(terms), 0)
    score = torch.autograd.grad(value, z)[0]
    return float(value.detach()), score


def test_retained_kernel_normalizes_and_has_exact_small_support_gradient():
    z = torch.tensor(
        [[0.3, -0.3], [-0.6, 0.6], [1.1, -1.1]], dtype=torch.float64, requires_grad=True
    )
    marginals = {}
    for y in itertools.product(range(2), repeat=3):
        for order in itertools.permutations(range(3), 2):
            probability = latent_logp(z, list(y), list(order), temperature=0.9, select_temp=0.7).exp()
            key = tuple(sorted((i, y[i]) for i in order))
            marginals[key] = marginals.get(key, 0) + probability
    assert abs(float(sum(marginals.values()).detach()) - 1) < 1e-12
    for key, exact in marginals.items():
        proposals, selected = [0] * 3, []
        for i, token in key:
            proposals[i] = token
            selected.append(i)
        approximation = retained_logp(z, proposals, selected, nodes=256, temperature=0.9, select_temp=0.7)
        assert abs(float((exact - approximation.exp()).detach())) < 1e-9
        expected = torch.autograd.grad(exact.log(), z, retain_graph=True)[0]
        actual = torch.autograd.grad(approximation, z, retain_graph=True)[0]
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


def test_full_trajectory_rloo_mean_equals_reward_derivative():
    # The next predictor depends on retained values only, never on discarded ones.
    theta = torch.tensor(
        [[0.2, -0.1], [-0.4, 0.3], [0.7, -0.2]], dtype=torch.float64, requires_grad=True
    )
    probabilities, rewards, order_scores, retained_scores = [], [], [], []
    targets = [1, 0, 1]
    for y in itertools.product(range(2), repeat=3):
        for order in itertools.permutations(range(3), 2):
            first = latent_logp(theta, list(y), list(order), temperature=0.9, select_temp=0.7)
            score_a = selection_order_marginalized_logp(theta, list(y), list(order), temperature=0.9, select_temp=0.7)
            score_b = retained_logp(theta, list(y), list(order), nodes=128, temperature=0.9, select_temp=0.7)
            left = next(i for i in range(3) if i not in order)
            context = sum((i + 1) * (2 * y[i] - 1) for i in order)
            next_logits = theta[left : left + 1] + torch.tensor(
                [[-0.07 * context, 0.07 * context]], dtype=torch.float64
            )
            for token in range(2):
                last = latent_logp(next_logits, [token], [0], temperature=0.9, select_temp=0.7)
                final = {i: y[i] for i in order}
                final[left] = token
                probabilities.append((first + last).exp())
                rewards.append(sum(int(final[i] == targets[i]) for i in range(3)) / 3)
                order_scores.append(score_a + last)
                retained_scores.append(score_b + last)
    probability = torch.stack(probabilities)
    reward = torch.tensor(rewards, dtype=torch.float64)
    expected_reward = (probability * reward).sum()
    target = torch.autograd.grad(expected_reward, theta, retain_graph=True)[0]
    assert abs(float(probability.sum().detach()) - 1) < 1e-12
    # Independent other-trajectory baseline has conditional mean E[R].
    for log_scores in (order_scores, retained_scores):
        objective = (
            probability.detach() * (reward - expected_reward.detach()) * torch.stack(log_scores)
        ).sum()
        actual = torch.autograd.grad(objective, theta, retain_graph=True)[0]
        torch.testing.assert_close(actual, target, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize("state_only", [False, True])
def test_sampler_consumes_only_explicit_generator(state_only):
    z = torch.tensor([[0.1, -0.2], [0.3, 1.0], [1.1, -0.3]], dtype=torch.float64)
    before = torch.get_rng_state().clone()
    first = sample_action(z, 2, torch.Generator().manual_seed(291), state_only=state_only, temperature=0.9, select_temp=0.7)
    second = sample_action(z, 2, torch.Generator().manual_seed(291), state_only=state_only, temperature=0.9, select_temp=0.7)
    assert first == second
    assert torch.equal(before, torch.get_rng_state())


def test_state_only_retains_selection_derivative_but_not_discarded_values():
    z = torch.tensor(
        [[0.2, -0.3], [0.4, 0.1], [-0.3, 0.7]], dtype=torch.float64, requires_grad=True
    )
    first = retained_logp(z, [0, 0, 1], [0, 2], state_only=True, nodes=128, temperature=0.9, select_temp=0.7)
    second = retained_logp(z, [0, 1, 1], [2, 0], state_only=True, nodes=128, temperature=0.9, select_temp=0.7)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    gradient = torch.autograd.grad(first, z)[0]
    assert gradient[1].norm() > 1e-5


def test_all_selected_methods_coincide():
    z = torch.tensor([[0.3, 0.5], [0.6, -0.1]], dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(retained_logp(z, [0, 1], [1, 0], nodes=128, temperature=0.9, select_temp=0.7), selection_order_marginalized_logp(z, [0, 1], [1, 0], temperature=0.9, select_temp=0.7))
    result = q.score_gradient(
        z.detach(),
        [0, 1],
        [1, 0],
        "retained",
        "candidate",
        settings(),
    )
    assert result[2]["nodes"] == 0


def rescue_logits(gap=8.0):
    return torch.tensor([[0.0, -gap], [0.0, -2.0], [0.0, -1.0]], dtype=torch.float64)


def test_unified_path_recovers_after_adaptive_rule_reaches_cap():
    values = rescue_logits()
    q.reset_quadrature_stats()
    _, _, audit = q.score_gradient(values, [1, 0, 0], [0, 1], "retained", "candidate", settings())
    assert audit["rescued"]
    assert audit["primary_last_comparison"]["nodes"] == 512
    assert audit["primary_last_comparison"]["checks"] == 3
    assert q.get_quadrature_stats()["quadrature_recovery_calls"] == 1
    assert q.get_quadrature_stats()["quadrature_recovery_seconds"] > 0


@pytest.mark.parametrize("gap", [6.0, 8.0, 12.0, 24.0, 40.0, 80.0])
def test_fallback_agrees_with_exhaustive_marginal_and_preserves_tolerances(gap):
    values = rescue_logits(gap)
    cfg = settings()
    before = json.dumps(cfg, sort_keys=True)
    value, score, audit = q.score_gradient(values, [1, 0, 0], [0, 1], "retained", "candidate", cfg)
    expected_value, expected_score = exhaustive_retained(values, [1, 0, 0], [0, 1], cfg)
    assert abs(value - expected_value) < 2e-8
    torch.testing.assert_close(score, expected_score, atol=2e-8, rtol=2e-8)
    assert audit["rescued"] and audit["tolerances_unchanged"]
    assert audit["checks"] >= 3
    assert json.dumps(cfg, sort_keys=True) == before
    assert (
        audit["tail_bounds"]["tail_score_abs_upper_bound"]
        < cfg["quadrature_score_abs_tolerance"] / 16
    )
    assert audit["logp_difference"] <= cfg["quadrature_logp_tolerance"] / 4
    assert score.sum(-1).abs().max() < 1e-7


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_fallback_commit_counts_against_enumeration(k):
    values = np.array([[0.2, -0.3], [0.6, -0.9], [1.0, -0.1], [-0.4, 0.7], [0.1, 0.1]])
    proposals, selected, cfg = [0, 1, 0, 1, 0], list(range(k)), settings()
    value, score, _ = q.rescue(values, proposals, selected, cfg)
    expected_value, expected_score = exhaustive_retained(values, proposals, selected, cfg)
    assert abs(value - expected_value) < 1e-8
    torch.testing.assert_close(score, expected_score, atol=2e-8, rtol=2e-8)


def test_fallback_deterministic_and_invariant_to_dropped_proposal_and_internal_order():
    values = rescue_logits()
    torch_state, numpy_state = torch.get_rng_state().clone(), np.random.get_state()
    first = q.rescue(values, [1, 0, 0], [0, 1], settings())
    second = q.rescue(values, [1, 0, 1], [1, 0], settings())
    assert first[0] == second[0] and torch.equal(first[1], second[1])
    assert torch.equal(torch_state, torch.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])


def test_logit_shift_and_finite_difference():
    values = rescue_logits()
    value, score, _ = q.rescue(values, [1, 0, 0], [0, 1], settings())
    shifted = values + torch.tensor([[0.2], [0.5], [-0.7]], dtype=torch.float64)
    value2, score2, _ = q.rescue(shifted, [1, 0, 0], [0, 1], settings())
    assert abs(value - value2) < 1e-9
    torch.testing.assert_close(score, score2, atol=1e-9, rtol=1e-9)
    eps = 1e-5
    for coordinate in [(0, 1), (2, 0)]:
        plus, minus = values.clone(), values.clone()
        plus[coordinate] += eps
        minus[coordinate] -= eps
        high = q.rescue(plus, [1, 0, 0], [0, 1], settings())[0]
        low = q.rescue(minus, [1, 0, 0], [0, 1], settings())[0]
        assert abs((high - low) / (2 * eps) - float(score[coordinate])) < 1e-7


def test_full_block_support_shape_stays_finite():
    values = np.random.default_rng(182).normal(0, 2, (32, 64))
    proposals = values.argmax(1).tolist()
    proposals[0] = int(values[0].argmin())
    _, score, _ = q.rescue(values, proposals, [0, 1], settings())
    assert score.shape == (32, 64) and torch.isfinite(score).all()


def test_unrelated_probability_failure_is_not_recovered(monkeypatch):
    def unrelated(*args, **kwargs):
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(q, "retained_logp", unrelated)
    with pytest.raises(RuntimeError, match="^unrelated failure$"):
        q.score_gradient(torch.zeros((3, 2), dtype=torch.float64), [0, 0, 0], [0, 1], "retained", "candidate", settings())


def test_failed_recovery_stops_without_counting_a_success(monkeypatch):
    values = rescue_logits()

    def fail(*args, **kwargs):
        raise q.QuadratureRecoveryError("forced computation cap")

    monkeypatch.setattr(q, "rescue", fail)
    q.reset_quadrature_stats()
    with pytest.raises(q.QuadratureRecoveryError, match="no update or sample skip"):
        q.score_gradient(values, [1, 0, 0], [0, 1], "retained", "candidate", settings())
    assert q.get_quadrature_stats()["quadrature_recovery_calls"] == 0


def test_adaptive_refinement_uses_doubled_nodes(monkeypatch):
    calls = []
    original = q.retained_logp

    def observed(*args, **kwargs):
        calls.append(kwargs["nodes"])
        return original(*args, **kwargs)

    monkeypatch.setattr(q, "retained_logp", observed)
    values = torch.tensor([[0.3, -0.3], [-0.6, 0.6], [1.1, -1.1]], dtype=torch.float64)
    _, _, audit = q.score_gradient(
        values, [0, 1, 0], [0, 2], "retained", "candidate", settings(quadrature_nodes=8)
    )
    assert len(calls) >= 2
    assert calls == [8 * 2**i for i in range(len(calls))]
    assert audit["nodes"] == calls[-1]
    assert not audit.get("rescued", False)


def test_node_cap_still_fails_closed():
    with pytest.raises(q.QuadratureRecoveryError, match="cap"):
        q.rescue(
            rescue_logits(),
            [1, 0, 0],
            [0, 1],
            settings(),
            q.RescueLimits(max_nodes_per_evaluation=100),
        )


def test_candidate_rate_definition():
    z = torch.tensor([[0.3, -0.4], [0.5, -0.8]], dtype=torch.float64)
    logq, logr = token_logp_and_rates(z, 0.7, 0.6)
    expected = torch.log_softmax(z / 0.7, -1)
    torch.testing.assert_close(logq, expected, atol=0, rtol=0)
    torch.testing.assert_close(logr, expected / 0.6 - (expected / 0.6).max(), atol=0, rtol=0)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("sampler", ["candidate", "state_only"])
def test_all_selected_logp_and_score_match_closed_form(monkeypatch, k, sampler):
    def unexpected(*args, **kwargs):
        pytest.fail("A certain selected set needs no quadrature or numerical recovery")

    monkeypatch.setattr(q, "_quad", unexpected)
    monkeypatch.setattr(q, "rescue", unexpected)
    values = torch.randn(k, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(732))
    y, order = [1, 63, 2, 0][:k], list(reversed(range(k)))
    cfg = settings()
    lq = torch.log_softmax(values / cfg["temperature"], dim=-1)
    expected_value = float(lq[torch.arange(k), y].sum())
    expected_score = (torch.nn.functional.one_hot(torch.tensor(y), 64) - lq.exp()) / cfg["temperature"]
    for method in ("order_only", "retained"):
        value, score, audit = q.score_gradient(values, y, order, method, sampler, cfg)
        assert value == pytest.approx(expected_value, abs=2e-13, rel=0)
        torch.testing.assert_close(score, expected_score, atol=2e-13, rtol=0)
        assert audit["nodes"] == audit["checks"] == 0


@pytest.mark.parametrize("method,sampler,gap", [
    ("order_only", "candidate", 0.5),
    ("retained", "candidate", 0.5),
    ("retained", "state_only", 0.5),
    ("retained", "candidate", 8.0),
])
def test_score_preserves_model_graph_and_input(method, sampler, gap):
    leaf = torch.tensor([[0, 0, 0], [-gap, -2, -1]], dtype=torch.float64, requires_grad=True)
    values = (leaf * 1.0).T  # A non-contiguous view connected to another graph.
    before = values.detach().clone()
    value, score, audit = q.score_gradient(values, [1, 0, 0], [0, 1], method, sampler, settings())
    assert torch.isfinite(score).all() and np.isfinite(value)
    assert score.dtype == torch.float64 and score.device.type == "cpu"
    assert not score.requires_grad and leaf.grad is None
    assert audit.get("rescued", False) == (gap == 8.0)
    torch.testing.assert_close(values, before, atol=0, rtol=0)
    values.backward(score)
    torch.testing.assert_close(leaf.grad, score.T, atol=0, rtol=0)


@pytest.mark.parametrize("values", [
    np.zeros((2, 2)),
    torch.zeros(2, 2, dtype=torch.float32),
    torch.empty(2, 2, dtype=torch.float64, device="meta"),
])
def test_score_rejects_implicit_array_dtype_or_device_conversion(values):
    with pytest.raises(TypeError, match="CPU float64 Tensor"):
        q.score_gradient(values, [1, 0], [0], "retained", "candidate", settings())


@pytest.mark.parametrize("m", [34, 35])
def test_outside_survival_at_and_above_cpu_batch_limit(m):
    # (m - 2) * K * nodes is exactly the vectorization limit, then one row above.
    K, nodes = 64, 512
    z = torch.zeros((m, K), dtype=torch.float64, requires_grad=True)
    y, selected = [0] * m, [m - 1, 0]
    value = retained_logp(z, y, selected, nodes, temperature=0.9, select_temp=0.7)
    score = torch.autograd.grad(value, z)[0]
    # Uniform tokens and rates give P(set) = 2/(m*(m-1)). For each selected
    # position, average its PL log-rate derivative over being first and second.
    expected = -2 * np.log(K) - np.log(m * (m - 1) / 2)
    rate_score = 1 - 1 / m - 0.5 / (m - 1)
    target = torch.zeros_like(z)
    target[selected, :] = -1.0 / K
    target[selected, 0] += 1.0
    target *= (1.0 + rate_score / 0.7) / 0.9
    assert float(value.detach()) == pytest.approx(expected, abs=1e-10, rel=0)
    torch.testing.assert_close(score, target, atol=1e-10, rtol=0)
