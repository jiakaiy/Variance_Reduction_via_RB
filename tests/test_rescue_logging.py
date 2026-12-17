import json
import logging

import pytest
import torch

from rb_diffusion_rl.policy import estimators as q
from rb_diffusion_rl.runtime import save_rng
from tests.helpers import compare_exact, scientific
from tests.test_kernel import exhaustive_retained, rescue_logits, settings


@pytest.mark.parametrize("gap", [6.0, 12.0, 40.0])
def test_rescue_log_reports_actual_values_without_changing_results_or_rng(caplog, monkeypatch, gap):
    values = rescue_logits(gap)
    cfg = settings()
    before = save_rng()
    caplog.set_level(logging.WARNING, logger=q.logger.name)
    logged = q.score_gradient(values, [1, 0, 0], [0, 1], "retained", "candidate", cfg)
    compare_exact(before, save_rng())
    records = [record for record in caplog.records if record.name == q.logger.name]
    assert len(records) == 1
    event = json.loads(records[0].getMessage().removeprefix("quadrature_rescue "))
    assert event["status"] == "recovered"
    assert event["shape"] == [3, 2]
    assert event["selected_positions"] == [0, 1]
    assert event["selected_tokens"] == [1, 0]
    assert event["logit_min"] == -gap and event["logit_max"] == 0.0
    assert event["logp"] == logged[0]
    assert event["score_l2"] == float(logged[1].norm())
    assert event["primary"] == logged[2]["primary_last_comparison"]
    assert event["correction"]["logp_difference"] == abs(
        logged[0] - event["primary"]["upper_logp"]
    )
    for key in ("history", "tail_bounds", "limits", "total_integrand_nodes"):
        assert event["rescue"][key] == logged[2][key]
    assert event["rescue"]["history"][-1]["check"] == "expanded-window"

    monkeypatch.setattr(q.logger, "disabled", True)
    silent = q.score_gradient(values, [1, 0, 0], [0, 1], "retained", "candidate", cfg)
    compare_exact(scientific(logged), scientific(silent))
    compare_exact(before, save_rng())
    exact_value, exact_score = exhaustive_retained(values, [1, 0, 0], [0, 1], cfg)
    assert abs(logged[0] - exact_value) < 2e-8
    torch.testing.assert_close(logged[1], exact_score, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize("method,sampler,order", [
    ("order_only", "candidate", [0, 2]),
    ("retained", "candidate", [0, 2]),
    ("retained", "state_only", [0, 2]),
    ("retained", "candidate", [0, 1, 2]),
])
def test_nonrescue_paths_emit_no_detailed_logs(caplog, method, sampler, order):
    caplog.set_level(logging.DEBUG, logger=q.logger.name)
    values = torch.tensor([[0.3, -0.3], [-0.6, 0.6], [1.1, -1.1]], dtype=torch.float64)
    before = save_rng()
    _, _, audit = q.score_gradient(values, [0, 1, 0], order, method, sampler, settings())
    assert not audit.get("rescued", False)
    assert not [record for record in caplog.records if record.name == q.logger.name]
    compare_exact(before, save_rng())


def test_failed_rescue_logs_trigger_and_preserves_failure_rng_and_counters(caplog, monkeypatch):
    original = q.rescue

    def capped(*args, **kwargs):
        return original(*args, **kwargs, limits=q.RescueLimits(max_nodes_per_evaluation=100))

    monkeypatch.setattr(q, "rescue", capped)
    caplog.set_level(logging.ERROR, logger=q.logger.name)
    q.reset_quadrature_stats()
    before = save_rng()
    with pytest.raises(q.QuadratureRecoveryError, match="no update or sample skip"):
        q.score_gradient(
            rescue_logits(),
            [1, 0, 0], [0, 1], "retained", "candidate", settings(),
        )
    compare_exact(before, save_rng())
    assert q.get_quadrature_stats()["quadrature_recovery_calls"] == 0
    records = [record for record in caplog.records if record.name == q.logger.name]
    assert len(records) == 1
    event = json.loads(records[0].getMessage().removeprefix("quadrature_rescue "))
    assert event["status"] == "failed"
    assert "cap reached" in event["error"]
    assert event["primary"]["nodes"] == 512
    assert event["primary"]["checks"] == 3
