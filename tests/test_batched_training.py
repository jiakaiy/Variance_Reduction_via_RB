"""Synthetic boundary checkpoints, ragged replay, zero-weight updates and gap telemetry."""

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_training_data
from rb_diffusion_rl.rewards.scoring import rloo_advantages
from rb_diffusion_rl.rollout import generate_completions
from rb_diffusion_rl.runtime import set_random_seed
from rb_diffusion_rl.training import trainer, tracking
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from rb_diffusion_rl.training.policy_gradient import accumulate_grads
from tests.helpers import compare_exact, config, data, jsonl, rank128_config, task, tiny_model
from tools.analyze import collect


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_formal_settings_and_rank128_updates(arm):
    cfg = Config.load(Path(__file__).resolve().parents[1] / "configs/countdown.json", [f"arm={arm}"])
    assert [cfg.num_generations_at(s) for s in (0, 4999, 5000, 5001)] == [16, 16, 8, 8]
    assert (cfg.lora_r, cfg.lora_alpha, cfg.prompts_per_update, cfg.max_steps) == (128, 256.0, 1, 6000)
    assert cfg.skip_all_zero_backward
    small = config(
        arm=arm,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        generation_batch_size=4,
        gradient_batch_size=3,
        num_generations=16,
    )
    model = tiny_model(small)
    assert model.model.q_proj.scale == model.model.v_proj.scale == 2.0
    assert sum(p.numel() for _, p in model.lora_params) == 4096
    optimizer = torch.optim.AdamW([p for _, p in model.lora_params], weight_decay=0.0)
    for step in (4999, 5000):
        groups = trainer.generate_groups(model, small, [task()], step)
        assert len(groups) == 1
        g = groups[0]
        n = small.num_generations_at(step)
        assert len(g.trajectories) == n
        values = np.array([t.reward_info["reward"] for t in g.trajectories])
        np.testing.assert_array_equal(g.advantages, values - (sum(values) - values) / (n - 1))
        assert np.count_nonzero(g.advantages)
        # Together, gradients divided by N equal the sum of individual VJPs divided by N.
        v, _ = accumulate_grads(model, groups, small, return_vector=True)
        parts = []
        for trajectory, advantage in zip(g.trajectories, g.advantages, strict=True):
            one = replace(g, trajectories=[trajectory], advantages=np.array([advantage]))
            part, _ = accumulate_grads(
                model, [one], replace(small, gradient_batch_size=1), return_vector=True
            )
            parts.append(part)
        torch.testing.assert_close(v, torch.stack(parts).sum(0) / n, rtol=2e-5, atol=3e-6)
        metrics = trainer.compute_gradients(model, small, groups)
        A, B = model.model.q_proj.lora_A, model.model.q_proj.lora_B
        if step == 4999:
            assert torch.count_nonzero(B) == torch.count_nonzero(A.grad) == 0
        else:
            assert A.grad.abs().sum() > 0
        assert B.grad.abs().sum() > 0
        trainer.optimizer_step(model, optimizer, metrics)
        assert B.abs().sum() > 0
    assert all(o["step"] == 2 for o in optimizer.state.values())


@pytest.mark.parametrize(
    "kw",
    [
        {"num_generations_after": 1},
        {"num_generations_switch_step": -1},
        {"num_generations_switch_step": True},
        {"gradient_batch_size": 0},
        {"generation_batch_size": 0},
        {"generation_batch_size": False},
    ],
)
def test_new_config_bounds(kw):
    with pytest.raises(ValueError):
        Config(**kw).validate()


def test_config_scientific_identity_and_single_question_cli(tmp_path):
    import train

    c = Config()
    for key, value in (
        ("num_generations", 10),
        ("num_generations_after", 9),
        ("num_generations_switch_step", 20),
        ("lora_alpha", 16),
    ):
        assert c.scientific_dict() != replace(c, **{key: value}).scientific_dict()
    assert (
        c.scientific_dict()
        == replace(c, generation_batch_size=1, gradient_batch_size=2).scientific_dict()
    )
    path = tmp_path / "cfg.json"
    path.write_text('{"prompts_per_update":2}')
    with pytest.raises(ValueError, match="prompts_per_update=1"):
        train.main(["--config", str(path), "--data-dir", ".", "--out", ".", "--model-dir", "."])


def test_resume_4999_and_5000_against_continuous_segment(tmp_path):
    cfg = rank128_config(arm="B", max_steps=1, num_eval_generations=1)
    d = tmp_path / "data"
    data(d)
    tasks, val = load_training_data(d, cfg)

    def run(path, limit, resume):
        set_random_seed(cfg.seed)
        args = replace(cfg, max_steps=limit)
        return trainer.train(tiny_model(args), args, tasks, val, d, path, resume=resume)

    paths = (tmp_path / "staged", tmp_path / "direct")
    for out in paths:
        run(out, 1, False)
        # Inject only the completed update counter, model version and Adam clock.
        ckpt = load_checkpoint(out)
        ckpt["global_step"] = ckpt["model_version"] = 4999
        for item in ckpt["optimizer"]["state"].values():
            item["step"].fill_(4999)
        torch.save(ckpt, out / "checkpoints/latest.pt")
    run(paths[0], 5000, True)
    assert load_checkpoint(paths[0])["global_step"] == 5000
    assert (paths[0] / "checkpoints/update_5000.pt").is_file()
    run(paths[0], 5001, True)
    run(paths[1], 5001, True)
    a, b = map(load_checkpoint, paths)
    for name in ("adapter", "optimizer", "global_step", "model_version", "rng"):
        compare_exact(a[name], b[name])
    assert all(item["step"] == 5001 for item in a["optimizer"]["state"].values())
    for out in paths:
        rows = jsonl(out / "logs/updates.jsonl")
        assert [(r["global_step"], r["rollout_count"]) for r in rows[-2:]] == [(5000, 16), (5001, 8)]
        assert [r["topk_eligible_positions"] for r in rows[-2:]] == [96, 48]
        answers = jsonl(out / "logs/training_answers.jsonl")
        for row in answers[-2:]:
            (group,) = row["groups"]
            expected = rloo_advantages([t["reward"] for t in group["answers"]])
            np.testing.assert_array_equal(group["advantages"], expected)
    curves = collect(paths[0].parent / "staged", bootstrap=20)["training_curves"]
    assert curves[-1]["topk_eligible_positions"] == 48
    assert curves[-1]["topk_nonzero_gap_fraction"] + curves[-1]["topk_zero_gap_fraction"] == 1.0
    assert "cost_gradient_norm" in curves[-1]
    with pytest.raises(RuntimeError, match="matching config"):
        bad = replace(cfg, max_steps=5002, num_generations_after=4)
        trainer.train(tiny_model(bad), bad, tasks, val, d, paths[0], resume=True)


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_mixed_lengths_partial_and_all_zero_preserve_optimizer(arm):
    cfg = config(arm=arm, num_generations=4, gradient_batch_size=3)
    m = tiny_model(cfg)
    groups = [generate_completions(m, task(), cfg, 42)]
    m.tokenizer.apply_chat_template = lambda *a, **k: [1, 2, 3, 4, 5]
    groups.append(generate_completions(m, task(1), cfg, 43))
    for g in groups:
        g.advantages[:] = [-1.0, 0.0, 1.0, 0.0]
    for skip in (False, True):
        model = tiny_model(cfg)
        opt = torch.optim.AdamW([p for _, p in model.lora_params], lr=3e-6, weight_decay=0.0)
        live = [replace(g, advantages=g.advantages.copy()) for g in groups]
        c = replace(cfg, skip_all_zero_backward=skip)
        observed = []
        hook = model.model.register_forward_pre_hook(
            lambda _, a, kw: observed.append(tuple(kw["input_ids"].shape)), with_kwargs=True
        )
        metrics = trainer.compute_gradients(model, c, live)
        assert metrics["decisions"] == (8 if skip else 16)
        per_group = [3, 1] if skip else [3, 3, 2]
        assert observed == [(bs, L) for L in (7, 9) for bs in per_group]
        vector = torch.cat([p.grad.flatten() for _, p in model.lora_params])
        trainer.optimizer_step(model, opt, metrics)
        before = [p.clone() for _, p in model.lora_params]
        live = [generate_completions(model, task(i), c, seed) for i, seed in enumerate((51, 52))]
        for g in live:
            g.advantages.fill(0.0)
        observed.clear()
        metrics = trainer.compute_gradients(model, c, live)
        assert bool(observed) == (not skip)
        assert all(
            p.grad is not None and torch.count_nonzero(p.grad) == 0 for _, p in model.lora_params
        )
        trainer.optimizer_step(model, opt, metrics)
        assert all(item["step"] == 2 for item in opt.state.values())
        assert any(not torch.equal(x, p) for x, (_, p) in zip(before, model.lora_params))
        hook.remove()
        final = [p.detach() for _, p in model.lora_params]
        if not skip:
            expected, parameters, state = vector, final, opt.state_dict()
        else:
            torch.testing.assert_close(vector, expected, rtol=2e-5, atol=1e-6)
            torch.testing.assert_close(final, parameters, rtol=2e-5, atol=1e-7)
            torch.testing.assert_close(opt.state_dict(), state, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("no_gap", [False, True])
def test_pooled_gap_fractions_and_wandb(no_gap):
    cfg = config(num_generations=2)
    model = tiny_model(cfg)
    groups = [generate_completions(model, task(i), cfg, 17 + i) for i in range(2)]
    for g in groups:
        for t in g.trajectories:
            t.steps[0].topk_gap = [float("nan"), None, float("inf"), -1.0]
            t.steps[1].topk_gap = [None, None]
    if not no_gap:
        groups[0].trajectories[0].steps[0].topk_gap = [0.0, 1e-300, 0.0, 0.0]
        groups[0].trajectories[1].steps[1].topk_gap = [2.0, 0.0]
        groups[1].trajectories[0].steps[0].topk_gap = [None, 1.0, 0.0, 0.0]
        groups[1].trajectories[1].steps[1].topk_gap = [0.0, 1.0]
    with patch.object(model, "get_logits", side_effect=AssertionError("unnecessary forward")):
        records, positive, zero = trainer._update_records(groups, {}, {}, 1)
        row = trainer._update_metrics(model, records, {}, positive, zero)
        row["global_step"] = 1
        live = tracking._step_metrics(row)
    assert row["topk_eligible_positions"] == (0 if no_gap else 11)
    for key, n in (("topk_nonzero_gap_fraction", 4), ("topk_zero_gap_fraction", 7)):
        assert row[key] == live["train/" + key] == (None if no_gap else n / 11)
    json.dumps(row, allow_nan=False)
