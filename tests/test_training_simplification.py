"""Observed reductions in startup work and gradient telemetry overhead."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from rb_diffusion_rl.data.datasets import write_data, load_training_data
from rb_diffusion_rl.diagnostics.preflight import preflight
from rb_diffusion_rl.rollout import generate_completions
from rb_diffusion_rl.runtime import derive_seed
from rb_diffusion_rl.training import policy_gradient
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from tests.helpers import Tok, cli_arguments, tiny_model, config, task


def test_regular_backward_does_not_build_cpu_full_gradient_vector(monkeypatch):
    cfg = config(arm="B")
    model = tiny_model(cfg)
    group = generate_completions(model, task(), cfg, 20261129)
    vector, diagnostic_cost = policy_gradient.accumulate_grads(model, [group], cfg, return_vector=True)
    expected = {name: p.grad.detach().clone() for name, p in model.lora_params}
    rng = torch.get_rng_state().clone()

    def forbidden(*args, **kwargs):
        raise AssertionError("Ordinary training assembled a full CPU gradient vector")

    with monkeypatch.context() as m:
        m.setattr(policy_gradient, "flat_grad", forbidden)
        m.setattr(torch, "cat", forbidden)
        result, normal_cost = policy_gradient.accumulate_grads(model, [group], cfg)
    assert result is None
    assert torch.equal(torch.get_rng_state(), rng)
    for name, p in model.lora_params:
        torch.testing.assert_close(p.grad, expected[name], atol=0, rtol=0)
    assert diagnostic_cost["gradient_norm"] == float(vector.norm())
    x, y = diagnostic_cost["gradient_norm"], normal_cost["gradient_norm"]
    assert abs(x - y) <= 8 * torch.finfo(torch.float32).eps * max(abs(x), abs(y))
    for key in diagnostic_cost.keys() - {"gradient_norm"}:
        if not key.endswith("seconds"):
            assert diagnostic_cost[key] == normal_cost[key]


def test_nonfinite_gradient_rejected_before_optimizer_update(monkeypatch):
    cfg = config(arm="B")
    model = tiny_model(cfg)
    group = generate_completions(model, task(), cfg, 19)
    original = policy_gradient.score_gradient

    def nonfinite(*args, **kwargs):
        value, score, audit = original(*args, **kwargs)
        return value, score * float("nan"), audit

    monkeypatch.setattr(policy_gradient, "score_gradient", nonfinite)
    with pytest.raises(FloatingPointError, match="Missing/nonfinite gradient"):
        policy_gradient.accumulate_grads(model, [group], cfg)
    assert model.model_version == 0


def test_training_resume_reads_train_validation_once_and_tokenizes_only_used_prompts(
    tmp_path, monkeypatch
):
    import train as entry
    from rb_diffusion_rl.models import llada

    cfg = config(
        arm="B",
        max_steps=1,
        eval_steps=1,
        num_eval_generations=1,
        eval_samplers=("candidate",),
    )
    training = [task(i) for i in range(100)]
    used = {derive_seed("train-prompt", cfg.seed, update, 0) % len(training) for update in (0, 1)}
    unused = next(i for i in range(len(training)) if i not in used)
    training[unused]["question"] = "Oversized unused prompt for startup audit"
    d = tmp_path / "data"
    write_data(
        d,
        {"train": training, "validation": [task(1000), task(1001)], "test": [task(2000)]},
        {"type": "SYNTHETIC_LAZY_PROMPT_TEST"},
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg.dict()))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "fixture.safetensors").write_bytes(b"synthetic")
    files = {
        d / name for name in ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl")
    }
    reads = {p: 0 for p in files}
    prompt_calls = []
    real_read = Path.read_bytes

    def counted_read(path):
        if path in reads:
            reads[path] += 1
        return real_read(path)

    class AuditTok(Tok):
        def apply_chat_template(self, messages, **kwargs):
            if "Oversized unused prompt" in str(messages):
                return [1] * (cfg.max_prompt_length + 1)
            return super().apply_chat_template(messages, **kwargs)

    def load(path, loaded_cfg, **kwargs):
        current = tiny_model(loaded_cfg)
        current.tokenizer = AuditTok()
        tokenize_prompt = current.tokenize_prompt

        def count(task, cfg=None):
            prompt_calls.append(task["id"])
            return tokenize_prompt(task, cfg)

        current.tokenize_prompt = count
        return current

    monkeypatch.setattr(Path, "read_bytes", counted_read)
    monkeypatch.setattr(llada, "load_model_and_tokenizer", load)
    argv = cli_arguments(cfg_path, model, d, tmp_path / "run")
    entry.main(argv)
    assert reads == {path: int(path.name != "test.jsonl") for path in files}
    assert len(prompt_calls) == 5  # 2 initial + 1 actual training + 2 final questions.
    assert str(unused) not in prompt_calls
    entry.main(argv + ["--resume", "--set", "max_steps=2"])
    assert reads == {path: 2 * int(path.name != "test.jsonl") for path in files}
    assert len(prompt_calls) == 8  # 1 actual training + 2 new validation questions.
    assert str(unused) not in prompt_calls
    assert load_checkpoint(tmp_path / "run")["global_step"] == 2

    # The explicit preflight catches the unused oversized question that startup
    # intentionally did not tokenize; training still checks each sampled prompt.
    tr, _ = load_training_data(d, cfg)
    with pytest.raises(ValueError, match="cannot be truncated"):
        preflight(load(model, cfg), cfg, d, tmp_path / "preflight", tasks=tr)
