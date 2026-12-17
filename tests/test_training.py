"""Real CPU autograd/Adam lifecycle tests with an explicitly synthetic network."""

import json
import signal
from dataclasses import replace

import pytest
import torch
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from rb_diffusion_rl.data.datasets import load_split
from rb_diffusion_rl.training import trainer as mod
from rb_diffusion_rl.training.trainer import train
from tests.helpers import config, data, jsonl, tiny_model


def numerical_equal(left, right):
    for key in left["adapter"]:
        torch.testing.assert_close(left["adapter"][key], right["adapter"][key], atol=0, rtol=0)
    assert left["global_step"] == right["global_step"]
    assert left["model_version"] == right["model_version"]
    assert left["optimizer"]["param_groups"] == right["optimizer"]["param_groups"]
    for k in left["optimizer"]["state"]:
        for field, value in left["optimizer"]["state"][k].items():
            torch.testing.assert_close(value, right["optimizer"]["state"][k][field], atol=0, rtol=0)
    assert torch.equal(left["rng"][0]["torch"], right["rng"][0]["torch"])


def setup(tmp, **kw):
    cfg = config(
        num_generations=2,
        top_k=4,
        max_steps=4,
        eval_steps=2,
        arm="B",
        **kw,
    )
    d = tmp / "data"
    data(d)
    return cfg, d, load_split(d, "train"), load_split(d, "validation")


@pytest.mark.parametrize("where", ["backward", "validation", "rollout"])
def test_fail_resume_matches_uninterrupted(tmp_path, monkeypatch, where):
    cfg, d, tr, va = setup(tmp_path)
    target = {"backward": "accumulate_grads", "validation": "evaluate", "rollout": "generate_completions"}[
        where
    ]
    original = getattr(mod, target)
    count = [0]

    def fail(*args, **kwargs):
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError("injected " + where)
        return original(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mod, target, fail)
        with pytest.raises(RuntimeError, match="injected"):
            train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run")
    status = tmp_path / "run/logs/interrupted.json"
    failure = json.loads(status.read_text())
    assert failure["failed"] and failure["training_seconds"] > 0
    if where == "validation":
        ck = load_checkpoint(tmp_path / "run/checkpoints/latest.pt")
        assert ck["global_step"] == 2 and ck["lifecycle"]["pending_eval"] is True
    train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run", resume=True)
    train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "reference")
    numerical_equal(
        load_checkpoint(tmp_path / "run/checkpoints/latest.pt"),
        load_checkpoint(tmp_path / "reference/checkpoints/latest.pt"),
    )
    rows = [row["global_step"] for row in jsonl(tmp_path / "run/logs/learning_curves.jsonl")]
    assert rows == [0, 2, 4]
    assert not status.exists() and not (tmp_path / "run/logs/failure.json").exists()


@pytest.mark.parametrize("mutation", ["config", "algorithm", "adapter", "manifest", "panel_order"])
def test_bad_resume_fails_before_optimizer(tmp_path, monkeypatch, mutation):
    cfg, d, tr, va = setup(tmp_path)

    class Stopped:
        stop = True

        def handle(self, *args):
            self.stop = True

    with monkeypatch.context() as m:
        m.setattr(mod, "StopFlag", Stopped)
        train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run")
    if mutation == "config":
        cfg = replace(cfg, learning_rate=cfg.learning_rate * 2)
    elif mutation == "manifest":
        path = d / "manifest.json"
        path.write_text(path.read_text() + "\n")
    elif mutation == "panel_order":
        va.reverse()
    else:
        ck = load_checkpoint(tmp_path / "run/checkpoints/latest.pt")
        if mutation == "algorithm":
            ck["identity"]["algorithm_version"] = "changed"
        else:
            ck["adapter"].pop(next(iter(ck["adapter"])))
        torch.save(ck, tmp_path / "run/checkpoints/latest.pt")
    with pytest.raises(RuntimeError):
        train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run", resume=True)
    assert not (tmp_path / "run/logs/updates.jsonl").exists()


def test_final_config_records_single_config_choices(tmp_path):
    cfg, d, tr, va = setup(tmp_path)
    with pytest.raises(ValueError, match="validation questions"):
        train(tiny_model(cfg), cfg, tr, va[:1], d, tmp_path / "run")
    assert not (tmp_path / "run/checkpoints/latest.pt").exists()
    train(
        tiny_model(cfg),
        replace(cfg, reward_function="r4_shaped", skip_all_zero_backward=True),
        tr,
        va,
        d,
        tmp_path / "run",
    )
    saved = json.loads((tmp_path / "run/resolved_config.json").read_text())
    assert saved["reward_function"] == "r4_shaped" and saved["skip_all_zero_backward"]
    assert cfg.reward_function == "outcome" and not cfg.skip_all_zero_backward


def test_zero_advantage_keeps_adam_momentum(tmp_path, monkeypatch):
    cfg, d, tr, va = setup(tmp_path)
    base = mod.generate_completions

    def zero_after_first(*args, **kwargs):
        g = base(*args, **kwargs)
        if g.model_version >= 1:
            g.advantages[:] = 0
        return g

    with monkeypatch.context() as m:
        m.setattr(mod, "generate_completions", zero_after_first)
        for skip in (False, True):
            train(
                tiny_model(cfg),
                replace(cfg, skip_all_zero_backward=skip),
                tr,
                va,
                d,
                tmp_path / str(skip),
            )
    numerical_equal(
        load_checkpoint(tmp_path / "False/checkpoints/latest.pt"),
        load_checkpoint(tmp_path / "True/checkpoints/latest.pt"),
    )


def test_replay_error_never_steps_or_drops_trajectory(tmp_path, monkeypatch):
    cfg, d, tr, va = setup(tmp_path)
    model = tiny_model(cfg)
    original = model.get_candidate_logits

    def corrupted(*args, **kwargs):
        x = original(*args, **kwargs)
        delta = torch.zeros_like(x)
        delta[:, 0] = 0.2
        return x + delta

    monkeypatch.setattr(model, "get_candidate_logits", corrupted)
    with pytest.raises(RuntimeError, match="Replay mismatch"):
        train(model, cfg, tr, va, d, tmp_path / "run")
    assert load_checkpoint(tmp_path / "run/checkpoints/latest.pt")["global_step"] == 0
    assert load_checkpoint(tmp_path / "run/checkpoints/latest.pt")["optimizer"]["state"] == {}


def test_fallback_failure_never_steps_or_drops(tmp_path, monkeypatch):
    cfg, d, tr, va = setup(tmp_path)
    import rb_diffusion_rl.policy.estimators as q

    from rb_diffusion_rl.training import policy_gradient

    monkeypatch.setattr(
        policy_gradient,
        "score_gradient",
        lambda *a, **k: (_ for _ in ()).throw(
            q.QuadratureRecoveryError("injected tolerance failure")
        ),
    )
    with pytest.raises(RuntimeError):
        train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run")
    assert load_checkpoint(tmp_path / "run/checkpoints/latest.pt")["global_step"] == 0
    assert not (tmp_path / "run/logs/updates.jsonl").exists()


def test_actual_wandb_offline_training_is_numerically_identical(tmp_path):
    pytest.importorskip("wandb")
    cfg, d, tr, va = setup(tmp_path)
    train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "disabled")
    tracked = replace(cfg, wandb_mode="offline", wandb_project="idea1-cpu-verification")
    train(tiny_model(tracked), tracked, tr, va, d, tmp_path / "offline")
    numerical_equal(
        load_checkpoint(tmp_path / "disabled/checkpoints/latest.pt"),
        load_checkpoint(tmp_path / "offline/checkpoints/latest.pt"),
    )
    assert list((tmp_path / "offline/tracking").rglob("*.wandb"))
    assert not (tmp_path / "disabled/tracking").exists()


@pytest.mark.parametrize("failure", ["init", "log"])
def test_tracking_sdk_failure_is_nonfatal_and_numerically_observational(
    tmp_path, monkeypatch, failure
):
    import sys
    from tests.test_tracking import FakeSDK

    cfg, d, tr, va = setup(tmp_path)
    sdk = FakeSDK()
    sdk.failure = failure
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tracked = replace(cfg, wandb_mode="online")
    with pytest.warns(RuntimeWarning, match="W&B"):
        result = train(tiny_model(tracked), tracked, tr, va, d, tmp_path / "run")
    assert result["completed"] is True
    assert load_checkpoint(tmp_path / "run")["global_step"] == cfg.max_steps
    train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "reference")
    numerical_equal(load_checkpoint(tmp_path / "run"), load_checkpoint(tmp_path / "reference"))


def test_no_overwrite_complete_or_implicit_resume(tmp_path):
    cfg, d, tr, va = setup(tmp_path)
    train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run")
    before = (tmp_path / "run/checkpoints/latest.pt").read_bytes()
    with pytest.raises(RuntimeError, match="completed"):
        train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run")
    with pytest.raises(RuntimeError):
        train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "run", resume=True)
    assert before == (tmp_path / "run/checkpoints/latest.pt").read_bytes()


def timed_training(monkeypatch, pause):
    """Advance the elapsed time by 0.1 s per optimizer step and 0.04 s per evaluation."""
    clock = [0.0]
    step_count = [0]
    stop_first = [pause]
    original_step = torch.optim.AdamW.step
    original_evaluate = mod.evaluate

    def step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        clock[0] += 0.1
        step_count[0] += 1
        if stop_first[0] and step_count[0] == 1:
            signal.raise_signal(signal.SIGUSR1)
        return result

    def validation(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        clock[0] += 0.04
        return result

    monkeypatch.setattr(mod.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(mod, "evaluate", validation)
    return clock, stop_first


def test_time_budget_and_resume_include_validation_cost(tmp_path, monkeypatch):
    from rb_diffusion_rl.runtime import set_random_seed
    from tests.test_crash_recovery import _same

    cfg, d, tr, va = setup(tmp_path, mode="time", time_budget_seconds=0.25)
    clock, pause = timed_training(monkeypatch, True)
    set_random_seed(cfg.seed)
    stopped = train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "resumed")
    assert stopped == {"interrupted": True, "global_step": 1}
    assert load_checkpoint(tmp_path / "resumed")["elapsed_training_seconds"] == pytest.approx(0.14)
    clock[0] = 0.0
    pause[0] = False
    result = train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "resumed", resume=True)
    assert result["global_step"] == 2
    assert result["training_seconds"] == pytest.approx(0.28)
    assert result["budget_overrun_seconds"] == pytest.approx(0.03)
    clock[0] = 0.0
    set_random_seed(cfg.seed)
    whole = train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "whole")
    assert whole["global_step"] == 2 and whole["training_seconds"] == pytest.approx(0.28)
    numerical_equal(load_checkpoint(tmp_path / "resumed"), load_checkpoint(tmp_path / "whole"))
    _same(load_checkpoint(tmp_path / "resumed")["rng"], load_checkpoint(tmp_path / "whole")["rng"])


@pytest.mark.parametrize("pause", [False, True])
def test_resume_counts_terminal_checkpoint_write_time(tmp_path, monkeypatch, pause):
    cfg, d, tr, va = setup(tmp_path)
    cfg = replace(cfg, max_steps=1, mode="time" if pause else "steps", time_budget_seconds=0.25)
    clock, stop_first = timed_training(monkeypatch, pause)
    saves = []
    original_save = mod.save_checkpoint

    def save(*args, **kwargs):
        saves.append(args[5])
        result = original_save(*args, **kwargs)
        clock[0] += 0.01
        return result

    monkeypatch.setattr(mod, "save_checkpoint", save)
    run = tmp_path / "run"
    first = train(tiny_model(cfg), cfg, tr, va, d, run)
    status_path = run / ("logs/interrupted.json" if pause else "completed.json")
    status = json.loads(status_path.read_text())
    checkpoint = load_checkpoint(run)
    assert first["global_step"] == 1
    assert status["training_seconds"] == pytest.approx(checkpoint["elapsed_training_seconds"] + 0.01)
    elapsed = status["training_seconds"]
    before = len(saves)
    clock[0] = 0.0
    stop_first[0] = False
    cfg = replace(cfg, max_steps=2)
    result = train(tiny_model(cfg), cfg, tr, va, d, run, resume=True)
    assert saves[before] == pytest.approx(elapsed)
    assert result["global_step"] == 2
    assert result["training_seconds"] == pytest.approx(elapsed + clock[0])
    assert not (run / "logs/interrupted.json").exists()
    assert result["training_seconds"] > elapsed


def test_interrupted_resume_cannot_reduce_planned_update_budget(tmp_path, monkeypatch):
    cfg, d, tr, va = setup(tmp_path)
    original_step = torch.optim.AdamW.step

    def step_then_stop(*args, **kwargs):
        result = original_step(*args, **kwargs)
        signal.raise_signal(signal.SIGUSR1)
        return result

    run = tmp_path / "run"
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", step_then_stop)
        result = train(tiny_model(cfg), cfg, tr, va, d, run)
    assert result == {"interrupted": True, "global_step": 1}
    checkpoint_before = (run / "checkpoints/latest.pt").read_bytes()
    config_before = (run / "resolved_config.json").read_bytes()
    with pytest.raises(ValueError, match="cannot reduce max_steps"):
        train(tiny_model(cfg), replace(cfg, max_steps=3), tr, va, d, run, resume=True)
    assert (run / "checkpoints/latest.pt").read_bytes() == checkpoint_before
    assert (run / "resolved_config.json").read_bytes() == config_before
    extended = replace(cfg, max_steps=5)
    result = train(tiny_model(extended), extended, tr, va, d, run, resume=True)
    assert result["completed"] and result["global_step"] == 5
