"""Infrequent saves may replay work after a crash, never silently commit that work."""

from dataclasses import replace
import signal

import pytest

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_training_data
from rb_diffusion_rl.runtime import set_random_seed
from rb_diffusion_rl.training import trainer
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from tests.helpers import compare_exact, config, data, jsonl, scientific, tiny_model


def test_save_steps_is_operational(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}")
    assert Config().save_steps == 1 and "save_steps" not in Config().dict()
    cfg = Config.load(path, ["save_steps=3"])
    assert cfg.save_steps == cfg.dict()["save_steps"] == 3
    assert cfg.scientific_dict() == Config().scientific_dict()
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="save_steps"):
            replace(cfg, save_steps=invalid).validate()


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "data"
    data(d)
    cfg = config(
        arm="A", num_generations=2, top_k=4, max_completion_length=2, block_length=2,
        num_eval_generations=1, max_steps=7, eval_steps=10, save_steps=3,
    )
    tasks, val = load_training_data(d, cfg)

    def train(path, *, resume=False, **kw):
        args = replace(cfg, **kw)
        set_random_seed(args.seed)
        return trainer.train(tiny_model(args), args, tasks, val, d, path, resume=resume)

    return train


@pytest.mark.parametrize("save_steps,max_steps", [(3, 7), (5, 7), (3, 101)])
def test_save_schedule_includes_evaluation_milestones_and_final(
    run, tmp_path, monkeypatch, save_steps, max_steps
):
    saved = set()
    original = trainer.save_checkpoint

    def save(path, model, optimizer, run_id, global_step, elapsed, lifecycle):
        saved.add(global_step)
        return original(path, model, optimizer, run_id, global_step, elapsed, lifecycle)

    monkeypatch.setattr(trainer, "save_checkpoint", save)
    path = tmp_path / "run"
    # Evaluation on step 4 is off both schedules. Keep the 100th step off-cycle too.
    eval_steps = 4 if max_steps == 7 else 150
    run(path, save_steps=save_steps, max_steps=max_steps, eval_steps=eval_steps)
    expected = set(range(0, max_steps + 1, save_steps))
    expected.update(range(eval_steps, max_steps + 1, eval_steps))
    assert saved == expected | {max_steps} | set(range(100, max_steps + 1, 100))
    assert load_checkpoint(path)["global_step"] == max_steps
    if max_steps > 100:
        assert load_checkpoint(path / "checkpoints/update_0100.pt")["global_step"] == 100


@pytest.mark.parametrize("stop", ["signal", "failure"])
def test_resume_between_saves_restores_exact_update_and_log_offsets(run, tmp_path, monkeypatch, stop):
    path, whole = tmp_path / "run", tmp_path / "continuous"
    run(whole, save_steps=1)
    original = trainer.generate_groups

    def pause(model, args, train_tasks, global_step):
        groups = original(model, args, train_tasks, global_step)
        if global_step == 5:
            if stop == "failure":
                raise RuntimeError("interrupted before step six")
            signal.raise_signal(signal.SIGTERM)
        return groups

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "generate_groups", pause)
        if stop == "failure":
            with pytest.raises(RuntimeError, match="interrupted before step six"):
                run(path)
        else:
            assert run(path) == {"interrupted": True, "global_step": 5}
    checkpoint = load_checkpoint(path)
    assert checkpoint["global_step"] == (5 if stop == "signal" else 3)
    for name in ("updates.jsonl", "training_answers.jsonl"):
        size = (path / "logs" / name).stat().st_size
        offset = checkpoint["lifecycle"]["log_offsets"][name]
        if stop == "signal":
            assert size == offset
        else:
            assert size > offset
    run(path, resume=True, save_steps=5)
    left, right = load_checkpoint(path), load_checkpoint(whole)
    for key in ("adapter", "optimizer", "global_step", "model_version", "rng"):
        compare_exact(left[key], right[key])
    for name, offset in left["lifecycle"]["log_offsets"].items():
        log = path / "logs" / name
        assert log.stat().st_size == offset
        compare_exact(scientific(jsonl(log)), scientific(jsonl(whole / "logs" / name)), name)


def test_final_validation_resumes_off_schedule_without_repeating_answers(run, tmp_path, monkeypatch, capsys):
    import json
    from rb_diffusion_rl.evaluation import evaluator
    from tools import manage

    path = tmp_path / "run"
    calls = []
    generate = evaluator.generate_completions

    def pause(model, task, *args):
        if model.model_version == 7:
            calls.append(task["id"])
            if len(calls) == 1:
                signal.raise_signal(signal.SIGUSR1)
        return generate(model, task, *args)

    monkeypatch.setattr(evaluator, "generate_completions", pause)
    assert run(path) == {"interrupted": True, "global_step": 7}
    manage.main(["status", "--run-dir", str(path)])
    status = json.loads(capsys.readouterr().out)
    assert status["pending_eval"] is True and status["global_step"] == 7
    result = run(path, resume=True)
    assert len(set(calls)) == len(calls) == result["final_validation"]["candidate"]["answer_count"] == 2
    assert [row["global_step"] for row in jsonl(path / "logs/learning_curves.jsonl")] == [0, 7]
    ck = load_checkpoint(path)
    assert ck["format_version"] == 4 and len(ck["rng"]) == 1
    assert ck["lifecycle"]["last_eval"] == 7 and ck["lifecycle"]["pending_eval"] is False
    assert not {"clean_shutdown", "rank_rng"} & ck["lifecycle"].keys()
    assert not {"prompt_template", "reward_profile", "torch"} & ck["identity"].keys()
