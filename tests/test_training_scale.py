from dataclasses import replace
import json
import signal
import time

import pytest

from rb_diffusion_rl.data.datasets import load_training_data, write_data
from rb_diffusion_rl.runtime import set_random_seed, file_hash
from rb_diffusion_rl.training import trainer
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from tests.helpers import tiny_model, config, jsonl, task
from tests.test_crash_recovery import _same


def answers(path):
    rows = jsonl(path)
    for row in rows:
        for group in row["groups"]:
            group.pop("seconds", None)
    return rows


@pytest.mark.slow
def test_6000_updates_match_completed_extension_and_signal_resume(tmp_path, monkeypatch):
    cfg = config(
        arm="B", num_generations=8, top_k=4, max_completion_length=2, block_length=2,
        num_transfer_tokens=2, max_steps=1000, num_eval_tasks=128, num_eval_generations=1,
        eval_steps=100, eval_samplers=("candidate",),
        reward_function="outcome", prompt_template="original_r4",
        session_walltime_seconds=0, wandb_mode="disabled",
    )
    dataset = tmp_path / "data"
    write_data(dataset, {
        "train": [task(i) for i in range(5)],
        "validation": [task(1000 + i) for i in range(128)],
        "test": [task(2000 + i) for i in range(3)],
    }, {"type": "SYNTHETIC_6000_UPDATE_LIFECYCLE_ONLY"})
    tasks, valid = load_training_data(dataset, cfg)
    extended, continuous = tmp_path / "extended", tmp_path / "continuous"
    started = time.perf_counter()
    set_random_seed(cfg.seed)
    first = trainer.train(tiny_model(cfg), cfg, tasks, valid, dataset, extended)
    assert first["completed"] and first["global_step"] == 1000
    identity = (extended / "identity.json").read_bytes()
    panel = (extended / "evaluation/update_0000/candidate_answers.json").read_bytes()
    assert not (extended / "evaluation/panel.json").exists()
    initial = file_hash(extended / "checkpoints/update_0000.pt")
    saved_milestones = {
        path.name: file_hash(path) for path in (extended / "checkpoints").glob("update_*.pt")
    }
    assert sorted(saved_milestones) == [f"update_{n:04d}.pt" for n in range(0, 1001, 100)]
    cfg = replace(cfg, max_steps=6000)
    original_save = trainer.save_checkpoint
    sent = []

    def save_then_signal(*args, **kwargs):
        result = original_save(*args, **kwargs)
        if args[4] == 2977 and not sent:
            sent.append(2977)
            signal.raise_signal(signal.SIGUSR1)
        return result

    set_random_seed(cfg.seed)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_checkpoint", save_then_signal)
        second = trainer.train(tiny_model(cfg), cfg, tasks, valid, dataset, extended,
                               resume=True)
    assert second == {"interrupted": True, "global_step": 2977}
    assert json.loads((extended / "logs/interrupted.json").read_text())["global_step"] == 2977
    set_random_seed(cfg.seed)
    final = trainer.train(tiny_model(cfg), cfg, tasks, valid, dataset, extended,
                          resume=True)
    assert final["completed"] and final["global_step"] == 6000
    assert (extended / "identity.json").read_bytes() == identity
    assert (extended / "evaluation/update_0000/candidate_answers.json").read_bytes() == panel
    assert not (extended / "evaluation/panel.json").exists()
    assert file_hash(extended / "checkpoints/update_0000.pt") == initial
    for name, checksum in saved_milestones.items():
        assert file_hash(extended / "checkpoints" / name) == checksum
    assert sorted(path.name for path in (extended / "checkpoints").glob("update_*.pt")) == [
        f"update_{n:04d}.pt" for n in range(0, 6001, 100)
    ]
    assert not (extended / "tracking").exists()
    extended_seconds = time.perf_counter() - started
    print(f"6000-update resumed run: {extended_seconds:.2f} seconds", flush=True)

    started = time.perf_counter()
    set_random_seed(cfg.seed)
    result = trainer.train(tiny_model(cfg), cfg, tasks, valid, dataset, continuous)
    assert result["completed"] and result["global_step"] == 6000
    left, right = load_checkpoint(extended), load_checkpoint(continuous)
    for key in ("adapter", "optimizer", "rng", "global_step", "model_version"):
        _same(left[key], right[key])
    actual = answers(extended / "logs/training_answers.jsonl")
    assert actual == answers(continuous / "logs/training_answers.jsonl")
    assert [row["global_step"] for row in actual] == list(range(1, 6001))
    assert all(len(row["groups"]) == 1 and len(row["groups"][0]["answers"]) == 8
               for row in actual)
    first_keys = None
    for update in range(0, 6001, 100):
        old_checkpoint = load_checkpoint(extended / f"checkpoints/update_{update:04d}.pt")
        new_checkpoint = load_checkpoint(continuous / f"checkpoints/update_{update:04d}.pt")
        for key in ("adapter", "optimizer", "rng", "global_step", "model_version"):
            _same(old_checkpoint[key], new_checkpoint[key])
        name = f"evaluation/update_{update:04d}/candidate_answers.json"
        old_rows, new_rows = [json.loads((out / name).read_text())
                              for out in (extended, continuous)]
        for rows in (old_rows, new_rows):
            for row in rows:
                row.pop("seconds", None)
        assert old_rows == new_rows and len(old_rows) == 128
        assert all(len(row["answers"]) == 1 and row["advantages"] == [] for row in old_rows)
        keys = [(row["task_id"], row["seed"], row["sampler"]) for row in old_rows]
        if first_keys is None:
            first_keys = keys
        assert keys == first_keys
    curves = jsonl(extended / "logs/learning_curves.jsonl")
    assert [row["global_step"] for row in curves] == list(range(0, 6001, 100))
    assert all(row["report"]["candidate"]["answer_count"] == 128 for row in curves)
    for out in (extended, continuous):
        offsets = load_checkpoint(out)["lifecycle"]["log_offsets"]
        for name, offset in offsets.items():
            assert (out / "logs" / name).stat().st_size == offset
    print(f"6000-update continuous run: {time.perf_counter() - started:.2f} seconds; "
          "48000 training answers/RLOO and 61 x 128 validation answers matched exactly",
          flush=True)
