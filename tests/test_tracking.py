import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rb_diffusion_rl.runtime import save_rng
from rb_diffusion_rl.training.tracking import open_tracker, check_connection, preserve_rng
from tests.helpers import config
from tests.test_crash_recovery import _same


class FakeSDK:
    __version__ = "fake"
    Settings = SimpleNamespace

    def __init__(self):
        self.calls = []
        self.history = {}
        self.metrics = []
        self.failure = None

    def init(self, **kwargs):
        self.calls.append(kwargs)
        random.random()
        np.random.random()
        torch.rand(1)
        if self.failure == "init":
            raise RuntimeError("offline network")
        sdk, run_id = self, kwargs["id"]
        rows = self.history.setdefault(run_id, [])

        class Run:
            def define_metric(self, name, **kw):
                sdk.metrics.append((name, kw))

            def log(self, values, step):
                random.random()
                np.random.random()
                torch.rand(1)
                if sdk.failure == "log":
                    raise RuntimeError("network lost")
                assert not rows or step > rows[-1]["_step"]
                rows.append({**values, "_step": step})

            def finish(self, exit_code=0):
                random.random()
                if sdk.failure == "finish":
                    raise RuntimeError("upload failed")

        return Run()

    def Api(self, **kwargs):
        return SimpleNamespace(project=lambda *args, **kw: object())


@pytest.fixture
def sdk(monkeypatch):
    sdk = FakeSDK()
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    return sdk


def update(n):
    return {
        "global_step": n, "reward": 0.5, "accuracy": 0.25,
        "training_seconds": n * 2.0, "cost": {"surrogate": 0.1, "gradient_norm": 0.2},
    }


def test_disabled_has_no_sdk_import_or_side_effect(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    before = save_rng()
    tracker = open_tracker(config(wandb_mode="disabled"), tmp_path / "run")
    tracker.log_step(update(1))
    tracker.finish()
    assert not (tmp_path / "run").exists()
    _same(before, save_rng())


def test_three_jobs_use_one_sdk_run_and_global_update_axis(tmp_path, sdk):
    cfg = config(wandb_mode="online")
    before = save_rng()
    for job in range(3):
        tracker = open_tracker(cfg, tmp_path)
        for n in range(2 * job + 1, 2 * job + 3):
            tracker.log_step(update(n))
        tracker.log_eval(2 * job + 2, {"candidate": {"sampled_pass_at_1": 0.5}}, 5.0)
        tracker.finish("interrupted" if job < 2 else "completed")
    assert len({call["id"] for call in sdk.calls}) == 1
    assert all(call["resume"] == "allow" for call in sdk.calls)
    rows = next(iter(sdk.history.values()))
    assert [r["trainer/global_step"] for r in rows if "train/reward" in r] == list(range(1, 7))
    assert [r["_step"] for r in rows] == [2, 4, 5, 6, 8, 9, 10, 12, 13]
    assert all(r["train/policy_gradient_surrogate"] == 0.1 for r in rows if "train/reward" in r)
    assert ("validation/*", {"step_metric": "trainer/global_step"}) in sdk.metrics
    _same(before, save_rng())


@pytest.mark.parametrize("failure", ["init", "log", "finish"])
def test_sdk_errors_are_observational(tmp_path, sdk, failure):
    sdk.failure = failure
    before = save_rng()
    with pytest.warns(RuntimeWarning, match=f"W&B {failure}"):
        tracker = open_tracker(config(wandb_mode="online"), tmp_path)
        tracker.log_step(update(1))
        tracker.finish()
    assert tracker.run is None
    _same(before, save_rng())


def test_rng_restored_without_hiding_evaluation_errors():
    before = save_rng()
    with pytest.raises(ValueError, match="evaluation failed"), preserve_rng():
        torch.rand(1)
        raise ValueError("evaluation failed")
    _same(before, save_rng())


def test_tracking_identity_cannot_switch_projects(tmp_path, sdk):
    tracker = open_tracker(config(wandb_mode="online", wandb_project="one"), tmp_path)
    tracker.finish()
    original = (tmp_path / "tracking/run.json").read_bytes()
    with pytest.warns(RuntimeWarning, match="project/entity changed"):
        tracker = open_tracker(config(wandb_mode="online", wandb_project="two"), tmp_path)
    assert tracker.run is None
    assert original == (tmp_path / "tracking/run.json").read_bytes()
    assert len(sdk.calls) == 1


def test_readonly_connection_check(sdk):
    result = check_connection(config(wandb_mode="online"))
    assert result["ok"] and not result["created_run"]
    assert not sdk.calls


def test_real_sdk_offline_two_sessions(tmp_path):
    pytest.importorskip("wandb")
    cfg = config(wandb_mode="offline", wandb_project="idea1-local-test")
    for n in (1, 2):
        tracker = open_tracker(cfg, tmp_path)
        assert tracker.run is not None
        tracker.log_step(update(n))
        tracker.finish()
    run_id = json.loads((tmp_path / "tracking/run.json").read_text())["run_id"]
    files = list((tmp_path / "tracking").rglob(f"run-{run_id}.wandb"))
    assert len(files) == 2


def test_three_training_jobs_equal_continuous_optimizer_and_rng(tmp_path, sdk):
    from dataclasses import replace
    from rb_diffusion_rl.data.datasets import load_split
    from rb_diffusion_rl.training.checkpoint import load_checkpoint
    from rb_diffusion_rl.training.trainer import train
    from tests.helpers import tiny_model, data
    from tests.test_training import numerical_equal

    cfg = config(arm="B", num_generations=2, top_k=4, eval_steps=2, wandb_mode="online")
    d = tmp_path / "data"
    data(d)
    tr, va = load_split(d, "train"), load_split(d, "validation")
    for count in (2, 4, 6):
        current = replace(cfg, max_steps=count)
        train(tiny_model(current), current, tr, va, d, tmp_path / "jobs", resume=count > 2)
    reference = replace(cfg, max_steps=6, wandb_mode="disabled")
    train(tiny_model(reference), reference, tr, va, d, tmp_path / "continuous")
    numerical_equal(load_checkpoint(tmp_path / "jobs"), load_checkpoint(tmp_path / "continuous"))
    _same(load_checkpoint(tmp_path / "jobs")["rng"], load_checkpoint(tmp_path / "continuous")["rng"])
    assert len({call["id"] for call in sdk.calls}) == 1
    rows = next(iter(sdk.history.values()))
    assert [r["trainer/global_step"] for r in rows if "train/reward" in r] == list(range(1, 7))
