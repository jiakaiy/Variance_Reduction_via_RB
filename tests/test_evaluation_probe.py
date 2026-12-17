"""Real CPU backward, evaluation, and paired-group diagnostic checks."""

import json

import numpy as np
import pytest
import torch

from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.evaluation.evaluator import evaluate, summarize_accuracy
from rb_diffusion_rl.evaluation.screening import screen
from rb_diffusion_rl.diagnostics.gradient_variance import gram, probe
from rb_diffusion_rl.evaluation.screening import SCREEN_SETTINGS, screen_config
from rb_diffusion_rl.rollout import rescore_group, generate_completions, generate_greedy
from rb_diffusion_rl.diagnostics.statistics import directional, paired, trace_from_gram
from tests.helpers import tiny_model, config, task


class MathTokenizer:
    eos_token_id = None

    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, 3]

    def decode(self, ids, **kwargs):
        sign = "-" if sum(ids) % 2 else "+"
        return "<answer>68-41" + sign + "5=22</answer>"


def countdown_task(i=0):
    return dict(
        dataset="countdown", id=str(i), numbers=[5, 41, 68], target=22, difficulty_proxy="fixture"
    )


def test_rescore_three_rewards_reuses_identical_answers():
    cfg = config(dataset="countdown")
    model = tiny_model(cfg)
    model.tokenizer = MathTokenizer()
    group = generate_completions(model, countdown_task(), cfg, 71, reward_function="outcome")
    rows = rescore_group(group, cfg)
    assert set(rows) == {"outcome", "r4_shaped", "agrpo_style_safe"}
    for row in rows.values():
        assert [x["completion_ids"] for x in row["answers"]] == [
            x.completion_ids for x in group.trajectories
        ]
        assert abs(sum(row["advantages"])) < 1e-12


def test_unified_reward_config_reaches_rollout_and_probe(tmp_path):
    cfg = config(dataset="countdown", reward_function="agrpo_style_safe")
    model = tiny_model(cfg)
    model.tokenizer = MathTokenizer()
    group = generate_completions(model, countdown_task(), cfg, 71)
    assert all(t.reward_info["r5_reward_profile"] == "agrpo_style_safe" for t in group.trajectories)
    probe(model, [countdown_task()], cfg, tmp_path, {}, groups=2, directions=1, bootstrap=20)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["contexts"][0]["reward_function"] == "agrpo_style_safe"


def test_direct_prompt_and_single_factor_profiles():
    model = tiny_model()
    assert model.tokenize_prompt(task(), model.args) == model.tokenize_prompt(task())
    first = screen_config(config(), "length256_b16_t09")
    second = screen_config(config(), "length256_b32_t09")
    assert [key for key in first.dict() if first.dict()[key] != second.dict()[key]] == [
        "block_length"
    ]


def test_greedy_control_is_evaluation_only():
    model = tiny_model()
    group = generate_greedy(model, task(), model.args)
    assert len(group.trajectories) == 1 and group.trajectories[0].steps == []
    assert group.sampler == "greedy_confidence_eval_only"


def test_screen_is_read_only_resumable_and_rescores_all_profiles(tmp_path, monkeypatch):
    monkeypatch.setitem(
        SCREEN_SETTINGS,
        "r4_128_b16_t09",
        dict(max_completion_length=4, block_length=4, temperature=0.9, prompt_template="original_r4"),
    )
    cfg = config(dataset="countdown", eval_samplers=("candidate", "state_only"))
    model = tiny_model(cfg)
    model.tokenizer = MathTokenizer()
    before = lora_hash(model.lora_params)
    result = screen(model, [countdown_task()], cfg, tmp_path, ["r4_128_b16_t09"], draws=2, greedy=True)
    assert len(result["r4_128_b16_t09"]) == 3
    assert lora_hash(model.lora_params) == before
    files = list(tmp_path.glob("*/*/problem_*.json"))
    times = {p: p.stat().st_mtime_ns for p in files}
    screen(
        model, [countdown_task()], cfg, tmp_path, ["r4_128_b16_t09"], draws=2, greedy=True, resume=True
    )
    assert times == {p: p.stat().st_mtime_ns for p in files}
    with torch.no_grad():
        model.lora_params[0][1].view(-1)[0].add_(0.01)
    with pytest.raises(RuntimeError, match="identity"):
        screen(
            model,
            [countdown_task()],
            cfg,
            tmp_path,
            ["r4_128_b16_t09"],
            draws=2,
            greedy=True,
            resume=True,
        )


def test_evaluate_outputs_and_degenerate_interval(tmp_path):
    cfg = config(eval_samplers=("candidate", "state_only"))
    result = evaluate(tiny_model(cfg), [task(0), task(1)], cfg, tmp_path, "outcome", draws=2)
    for sampler in ("candidate", "state_only"):
        assert result[sampler]["problem_count"] == 2
        assert result[sampler]["answer_count"] == 4
        assert (tmp_path / (sampler + "_answers.json")).is_file()
    rows = [
        {
            "answers": [{"correct": 0.0, "valid": 0.0, "formatted": 0.0, "reward": 0.0}],
            "advantages": [0.0],
        }
    ] * 2
    assert summarize_accuracy(rows, 20)["problem_bootstrap_ci95_descriptive"] is None


@pytest.mark.parametrize(
    "arm,sampler", [("A", "candidate"), ("B", "candidate"), ("C", "state_only")]
)
def test_probe_complete_lora_backward_is_paired_and_read_only(tmp_path, arm, sampler):
    cfg = config(arm=arm)
    model = tiny_model(cfg)
    before = lora_hash(model.lora_params)
    result = probe(
        model,
        [task()],
        cfg,
        tmp_path,
        {"fixture": "CPU synthetic only"},
        groups=3,
        directions=2,
        bootstrap=30,
    )
    assert result["completed"]
    summary = json.loads((tmp_path / "summary.json").read_text())["contexts"][0]
    assert summary["sampler"] == sampler and summary["independent_group_count"] == 3
    assert summary["parameter_count"] == sum(p.numel() for _, p in model.lora_params)
    assert len(summary["directions"]) == 2 and lora_hash(model.lora_params) == before
    for path in tmp_path.glob("task_*/group_*.pt"):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert set(saved["gradients"]) == {"order_only", "retained"}
        assert saved["gradients"]["order_only"].shape == saved["gradients"]["retained"].shape


def test_probe_resume_uses_whole_pairs_and_checks_identity(tmp_path):
    cfg = config()
    model = tiny_model(cfg)
    probe(model, [task()], cfg, tmp_path, {}, groups=2, directions=1, bootstrap=20)
    files = list(tmp_path.glob("task_*/group_*.pt"))
    times = {p: p.stat().st_mtime_ns for p in files}
    probe(model, [task()], cfg, tmp_path, {}, groups=2, directions=1, bootstrap=20, resume=True)
    assert times == {p: p.stat().st_mtime_ns for p in files}
    with pytest.raises(RuntimeError, match="identity"):
        probe(model, [task()], cfg, tmp_path, {}, groups=3, directions=1, bootstrap=20, resume=True)


def test_group_statistics_retain_zeros_and_gram_matches_direct():
    x = np.zeros((8, 3))
    x[2, 0] = 1.0
    y = x * 0.5
    stats = paired(x @ x.T, y @ y.T, x @ y.T, 100, 12)
    assert stats["fractional_variance_reduction"] == 0.75
    assert stats["paired_bootstrap_percentile_interval_95_exploratory"] is None
    assert stats["zero_gradient_groups_retained"] == 7
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    np.testing.assert_array_equal(gram(tx, ty), x @ y.T)
    assert trace_from_gram(x @ x.T) == pytest.approx(np.var(x, axis=0, ddof=1).sum())
    directional_stats = directional(x[:, 0], y[:, 0], 100, 12)
    assert directional_stats["order_variance"] == pytest.approx(x[:, 0].var(ddof=1))
