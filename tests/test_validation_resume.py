"""Fixed single-answer validation and durable row-level recovery."""

from dataclasses import replace
import json
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rb_diffusion_rl.data.datasets import dedup_key, load_training_data, split_dataset, write_data
from rb_diffusion_rl.evaluation.evaluator import EvaluationInterrupted, evaluate
from rb_diffusion_rl.rollout import generate_completions, group_to_dict
from rb_diffusion_rl.rewards.scoring import rloo_advantages
from rb_diffusion_rl.runtime import derive_seed, json_hash
from tests.helpers import tiny_model, config, task


def without_seconds(value):
    if isinstance(value, dict):
        return {k: without_seconds(v) for k, v in value.items() if k != "seconds"}
    if isinstance(value, list):
        return [without_seconds(v) for v in value]
    return value


@pytest.mark.parametrize("sampler", ["candidate", "state_only"])
@pytest.mark.parametrize("reward", ["outcome", "r4_shaped"])
def test_single_draw_exactly_matches_first_original_draw(sampler, reward):
    cfg = config(num_generations=8)
    model = tiny_model(cfg)
    single = generate_completions(model, task(), cfg, 745, sampler, 1, reward)
    multiple = generate_completions(model, task(), cfg, 745, sampler, 2, reward)
    assert group_to_dict(single)["answers"] == group_to_dict(multiple)["answers"][:1]
    assert single.advantages.dtype == np.float64
    assert single.advantages.shape == (0,)
    np.testing.assert_array_equal(
        multiple.advantages, rloo_advantages([t.reward_info["reward"] for t in multiple.trajectories])
    )
    assert cfg.num_generations == 8


def test_single_answer_has_no_fake_rloo_statistics(tmp_path):
    cfg = config(num_eval_generations=1)
    result = evaluate(tiny_model(cfg), [task(0), task(1)], cfg, tmp_path, "outcome", ("candidate",))
    assert result["candidate"]["problem_count"] == 2
    assert result["candidate"]["answer_count"] == 2
    assert result["candidate"]["nonzero_advantage_group_rate"] is None
    assert result["candidate"]["informative_groups"] is None
    rows = json.loads((tmp_path / "candidate_answers.json").read_text())
    assert all(row["advantages"] == [] and len(row["answers"]) == 1 for row in rows)
    with pytest.raises(ValueError, match="RLOO"):
        config(num_generations=1)
    with pytest.raises(ValueError, match="at least two"):
        rloo_advantages([0.0])


def test_single_answer_agrpo_safe_uses_original_grader(tmp_path):
    from tests.test_evaluation_probe import MathTokenizer, countdown_task

    cfg = config(
        dataset="countdown", num_eval_generations=1, reward_function="agrpo_style_safe", num_generations=8
    )
    model = tiny_model(cfg)
    model.tokenizer = MathTokenizer()
    evaluate(model, [countdown_task()], cfg, tmp_path, "agrpo_style_safe", ("candidate",))
    row = json.loads((tmp_path / "candidate_answers.json").read_text())[0]
    assert len(row["answers"]) == 1 and row["advantages"] == []
    assert row["answers"][0]["r5_reward_profile"] == "agrpo_style_safe"


def panel_fixture(tmp_path, n=128):
    cfg = config(num_eval_tasks=n, num_eval_generations=1, num_generations=8)
    data_dir = tmp_path / "data"
    splits = {
        "train": [task(i) for i in range(5)],
        "validation": [task(1000 + i) for i in range(n + 2)],
        "test": [task(2000 + i) for i in range(3)],
    }
    write_data(data_dir, splits, {"fixture": "synthetic questions, no model"})
    return cfg, data_dir, splits


def fake_adapter():
    return SimpleNamespace(model_id="SYNTHETIC_VALIDATION", model_version=0, lora_params=[])


def fake_generator(calls, fail_at=None, interrupted=None):
    def generate(model, t, cfg, seed, sampler, draws, reward_function):
        calls.append((t["id"], seed, sampler, draws, model.model_version))
        if fail_at is not None and len(calls) == fail_at:
            raise RuntimeError("injected validation generation failure")
        if interrupted is not None:
            interrupted[0] = True
        value = float(seed % 2)
        tr = SimpleNamespace(
            completion_ids=[int(value)],
            completion="synthetic",
            reward_info={
                "correct": value,
                "valid": 1.0,
                "formatted": 1.0,
                "reward": value,
                "failure_reason": None if value else "wrong",
            },
            steps=[],
        )
        return SimpleNamespace(
            task=t,
            model_version=model.model_version,
            sampler=sampler,
            seed=seed,
            trajectories=[tr for _ in range(draws)],
            advantages=np.empty(0) if draws == 1 else np.zeros(draws),
            seconds=0.01,
        )

    return generate


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "rb_diffusion_rl.evaluation.evaluator.generate_completions", fake_generator(calls)
    )
    return calls


def test_frozen_128_panel_one_answer_and_same_seeds_all_updates(tmp_path, calls):
    cfg, data_dir, splits = panel_fixture(tmp_path)
    _, panel = load_training_data(data_dir, cfg)
    assert len(panel) == 128
    assert panel == splits["validation"][:128]
    assert cfg.num_eval_generations == 1
    assert cfg.num_generations == 8
    model = fake_adapter()
    for update in (0, 100, 200, 1000):
        model.model_version = update
        report = evaluate(
            model,
            panel,
            cfg,
            tmp_path / f"evaluation/{update}",
            "outcome",
            ("candidate",),
            seed=cfg.seed,
            resume=True,
            training_step=update,
        )
        assert report["candidate"]["problem_count"] == report["candidate"]["answer_count"] == 128
    expected = [
        (t["id"], derive_seed("r5-eval", cfg.seed, t["id"]), "candidate", 1)
        for t in splits["validation"][:128]
    ]
    assert [c[:4] for c in calls] == expected * 4
    assert not (tmp_path / "evaluation/panel.json").exists()
    assert load_training_data(data_dir, cfg)[1] == panel
    with pytest.raises(RuntimeError, match="identity mismatch"):
        evaluate(model, panel, cfg, tmp_path / "evaluation/1000", "outcome",
                 ("candidate",), seed=cfg.seed + 1, resume=True, training_step=1000)
    assert len(calls) == 512


@pytest.mark.parametrize("change", [
    "seed", "task", "order", "text", "draws", "checkpoint", "adapter", "policy",
])
def test_cached_evaluation_rejects_changed_identity(tmp_path, calls, change):
    cfg = config(num_eval_generations=1)
    model, tasks = tiny_model(cfg), [task(1), task(2)]
    kwargs = dict(samplers=("candidate",), seed=53, resume=True, checkpoint_identity={"global_step": 0})
    evaluate(model, tasks, cfg, tmp_path, "outcome", **kwargs)
    if change == "seed":
        kwargs["seed"] += 1
    elif change == "task":
        tasks[0] = task(5)
    elif change == "order":
        tasks.reverse()
    elif change == "text":
        tasks[0]["question"] = "Different question, same ID"
    elif change == "adapter":
        with torch.no_grad():
            model.lora_params[0][1].add_(1)
    elif change == "draws":
        kwargs["draws"] = 2
    elif change == "checkpoint":
        kwargs["checkpoint_identity"] = {"global_step": 1}
    else:
        model.model_version += 1
    with pytest.raises(RuntimeError, match="identity mismatch"):
        evaluate(model, tasks, cfg, tmp_path, "outcome", **kwargs)
    assert len(calls) == 2


def test_partial_validation_reuses_durable_rows_and_committed_report(tmp_path, monkeypatch):
    cfg = config(num_eval_generations=1)
    model, tasks, calls = fake_adapter(), [task(i) for i in range(5)], []
    kwargs = dict(
        samplers=("candidate",), seed=53, resume=True, checkpoint_identity={"global_step": 100}
    )
    monkeypatch.setattr(
        "rb_diffusion_rl.evaluation.evaluator.generate_completions", fake_generator(calls, fail_at=3)
    )
    with pytest.raises(RuntimeError, match="injected"):
        evaluate(model, tasks, cfg, tmp_path / "run", "outcome", **kwargs)
    saved = list((tmp_path / "run/records/candidate").glob("*.json"))
    assert len(saved) == 2
    original_bytes = {p: p.read_bytes() for p in saved}
    resumed_calls = []
    monkeypatch.setattr(
        "rb_diffusion_rl.evaluation.evaluator.generate_completions", fake_generator(resumed_calls)
    )
    recovered = evaluate(model, tasks, cfg, tmp_path / "run", "outcome", **kwargs)
    assert [c[0] for c in resumed_calls] == [t["id"] for t in tasks[2:]]
    assert all(p.read_bytes() == value for p, value in original_bytes.items())
    repeated = evaluate(model, tasks, cfg, tmp_path / "run", "outcome", **kwargs)
    assert repeated == recovered  # includes exact original seconds for durable telemetry replay
    assert len(resumed_calls) == 3
    complete = evaluate(model, tasks, cfg, tmp_path / "reference", "outcome", **kwargs)
    assert without_seconds(complete) == without_seconds(recovered)


def test_signal_stops_at_committed_question_boundary(tmp_path, monkeypatch):
    cfg = config(num_eval_generations=1)
    interrupted, calls = [False], []
    monkeypatch.setattr(
        "rb_diffusion_rl.evaluation.evaluator.generate_completions",
        fake_generator(calls, interrupted=interrupted),
    )
    kwargs = dict(samplers=("candidate",), resume=True, checkpoint_identity={"global_step": 0})
    with pytest.raises(EvaluationInterrupted):
        evaluate(
            fake_adapter(),
            [task(1), task(2)],
            cfg,
            tmp_path,
            "outcome",
            stop_requested=lambda: interrupted[0],
            **kwargs,
        )
    assert len(list((tmp_path / "records/candidate").glob("*.json"))) == 1
    monkeypatch.setattr(
        "rb_diffusion_rl.evaluation.evaluator.generate_completions", fake_generator(calls)
    )
    evaluate(fake_adapter(), [task(1), task(2)], cfg, tmp_path, "outcome", **kwargs)
    assert [c[0] for c in calls] == ["1", "2"]


@pytest.mark.skipif(
    not hasattr(signal, "SIGKILL"), reason="Requires POSIX forced process termination"
)
def test_sigkill_preserves_completed_questions(tmp_path, calls):
    code = r"""
import os, signal, sys
from pathlib import Path
import rb_diffusion_rl.evaluation.evaluator as runner
from tests.test_validation_resume import fake_adapter, fake_generator
from tests.helpers import config, task
calls=[]
base=fake_generator(calls)
def killed(*args, **kwargs):
    if len(calls)==2:
        os.kill(os.getpid(), signal.SIGKILL)
    return base(*args, **kwargs)
runner.generate_completions=killed
runner.evaluate(fake_adapter(),[task(i) for i in range(5)],config(num_eval_generations=1),
                Path(sys.argv[1]),'outcome',('candidate',),seed=53,resume=True,
                checkpoint_identity={'global_step':100})
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr.decode()
    assert len(list((tmp_path / "records/candidate").glob("*.json"))) == 2
    result = evaluate(
        fake_adapter(),
        [task(i) for i in range(5)],
        config(num_eval_generations=1),
        tmp_path,
        "outcome",
        ("candidate",),
        seed=53,
        resume=True,
        checkpoint_identity={"global_step": 100},
    )
    assert result["candidate"]["answer_count"] == 5
    assert [c[0] for c in calls] == ["2", "3", "4"]


@pytest.mark.parametrize("other", ["train", "test"])
def test_preparation_removes_semantic_overlap_with_different_source_ids(other):
    train = [{"id": str(i), "question": f"Question {i}", "answer": "#### 1"} for i in range(20)]
    test = [{"id": "held-out", "question": "Held out question", "answer": "#### 1"}]
    repeated = {"id": "different-id", "question": "  QUESTION   3 ", "answer": "#### 1"}
    (train if other == "train" else test).append(repeated)
    splits, metadata = split_dataset(train, test, "gsm8k")
    count = "duplicate_train_rows" if other == "train" else "train_test_overlap_removed"
    assert metadata[count] == 1
    keys = [{dedup_key(row["question"]) for row in splits[name]}
            for name in ("train", "validation", "test")]
    assert all(len(keys[index]) == len(splits[name])
               for index, name in enumerate(("train", "validation", "test")))
    assert all(not keys[i] & keys[j] for i in range(3) for j in range(i))
    for rows in splits.values():
        assert all(row["id"] == json_hash(dedup_key(row["question"])) for row in rows)


def test_panel_does_not_silently_shrink_or_change_questions(tmp_path):
    cfg, data_dir, splits = panel_fixture(tmp_path, n=2)
    with pytest.raises(ValueError, match="Need exactly 5 validation questions"):
        load_training_data(data_dir, replace(cfg, num_eval_tasks=5))
    path = data_dir / "validation.jsonl"
    path.write_bytes(b"".join(reversed(path.read_bytes().splitlines(keepends=True))))
    with pytest.raises(RuntimeError, match="Dataset checksum mismatch: validation"):
        load_training_data(data_dir, cfg)


def test_existing_panel_with_old_audit_metadata_resumes_without_rewriting(tmp_path, calls):
    cfg, data_dir, splits = panel_fixture(tmp_path, n=2)
    path = tmp_path / "evaluation/panel.json"
    path.parent.mkdir()
    expected = splits["validation"][:2]
    saved = {"tasks": expected, "tasks_sha256": json_hash(expected)}
    manifest = json.loads((data_dir / "manifest.json").read_text())
    saved.update(
        split_checksums={name: entry["sha256"] for name, entry in manifest["splits"].items()},
        cross_split_question_overlap=0,
        test_use="checksum and question-key leakage audit only; no generation or scoring",
    )
    path.write_text(json.dumps(saved, indent=2) + "\n")
    original = path.read_bytes()
    for _ in range(2):
        _, panel = load_training_data(data_dir, cfg)
        assert panel == expected
        evaluate(fake_adapter(), panel, cfg, path.parent / "update_0000",
                 "outcome", resume=True, training_step=0)
    assert len(calls) == len(expected)
    assert path.read_bytes() == original


@pytest.mark.parametrize("field,value", [
    ("num_eval_tasks", 3),
    ("num_eval_generations", 2),
    ("eval_bootstrap", 100),
    ("eval_seed", 1234),
    ("eval_samplers", ("state_only",)),
    ("max_completion_length", 8),
    ("block_length", 2),
    ("num_transfer_tokens", 1),
    ("top_k", 4),
    ("max_prompt_length", 10),
    ("temperature", 0.6),
    ("selection_temperature", 0.5),
    ("prompt_template", "agrpo_adapted"),
    ("reward_function", "r4_shaped"),
])
def test_existing_panel_rejects_changed_required_field(tmp_path, field, value, calls):
    cfg, data_dir, _ = panel_fixture(tmp_path, n=2)
    output_dir = tmp_path / "evaluation/update_0000"
    path = output_dir / "evaluation_identity.json"
    model = fake_adapter()
    _, panel = load_training_data(data_dir, cfg)
    evaluate(model, panel, cfg, output_dir, cfg.reward_function, seed=cfg.seed,
             resume=True, training_step=0)
    original = path.read_bytes()
    cfg = replace(cfg, **{field: value}).validate()
    _, panel = load_training_data(data_dir, cfg)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        evaluate(model, panel, cfg, output_dir, cfg.reward_function,
                 seed=cfg.seed if cfg.eval_seed is None else cfg.eval_seed,
                 resume=True, training_step=0)
    assert path.read_bytes() == original
    assert len(calls) == 2


def test_evaluation_recovers_only_unpublished_identity(tmp_path, calls):
    cfg, model = config(num_eval_generations=1), fake_adapter()
    path = tmp_path / "evaluation_identity.json"
    path.with_suffix(".json.tmp").write_text("{")
    evaluate(model, [task()], cfg, tmp_path, "outcome", resume=True, training_step=0)
    with pytest.raises(FileExistsError, match="explicit resume"):
        evaluate(model, [task()], cfg, tmp_path, "outcome", training_step=0)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        evaluate(model, [task()], cfg, tmp_path, "outcome", resume=True, training_step=1)
    path.write_text(json.dumps("wrong digest"))
    with pytest.raises(RuntimeError, match="identity mismatch"):
        evaluate(model, [task()], cfg, tmp_path, "outcome", resume=True, training_step=0)
    path.unlink()
    with pytest.raises(FileExistsError, match="unverified"):
        evaluate(model, [task()], cfg, tmp_path, "outcome", resume=True, training_step=0)
    assert len(calls) == 1
