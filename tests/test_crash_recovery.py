"""Real process-death tests for the structured, per-update commit lifecycle.

These tests use the original tiny CPU LoRA model and real Adam updates. A child
is killed with SIGKILL, so neither Python exception handlers nor finally blocks
can repair its state. They do not emulate a GPU or claim CUDA determinism.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from rb_diffusion_rl.training.checkpoint import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]

WORKER = r"""
import importlib, os, signal, sys
from pathlib import Path
import torch
from tests.helpers import tiny_model, config, data
from rb_diffusion_rl.data.datasets import load_split
from rb_diffusion_rl.runtime import lock_out_dir
from rb_diffusion_rl.runtime import set_random_seed

torch.set_num_threads(1)
base, mode = Path(sys.argv[1]), sys.argv[2]
d = base / 'data'
if not d.exists():
    data(d)
cfg = config(arm='B', num_generations=2, top_k=4, max_steps=4,
    eval_steps=2, num_eval_generations=1, eval_samplers=('candidate',),
    session_walltime_seconds=0,
    wandb_mode='disabled')
set_random_seed(cfg.seed)
loop = importlib.import_module('rb_diffusion_rl.training.trainer')
out = base / 'run'
save_checkpoint = loop.save_checkpoint

def killed():
    os.kill(os.getpid(), signal.SIGKILL)

if mode in ('before_checkpoint', 'after_checkpoint'):
    def checkpoint(*args, **kwargs):
        path = Path(args[0] if args else kwargs['path'])
        update = args[4] if len(args) > 4 else kwargs['global_step']
        target = path.name == 'latest.pt' and update == 2
        if target and mode == 'before_checkpoint':
            killed()
        result = save_checkpoint(*args, **kwargs)
        if target and mode == 'after_checkpoint':
            killed()
        return result
    loop.save_checkpoint = checkpoint
elif mode in ('after_optimizer', 'graceful_signal'):
    step = torch.optim.AdamW.step
    calls = [0]
    def optimizer_step(*args, **kwargs):
        result = step(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:
            if mode == 'graceful_signal':
                os.kill(os.getpid(), signal.SIGUSR1)
            else:
                killed()
        return result
    torch.optim.AdamW.step = optimizer_step

if mode in ('after_update_log', 'partial_answers_log', 'after_validation_log', 'partial_validation_log'):
    append_row = loop.append_row
    def log_then_kill(path, row):
        path = Path(path)
        if row['global_step'] == 2:
            partial = (mode == 'partial_answers_log' and path.name == 'training_answers.jsonl') or (
                mode == 'partial_validation_log' and path.name == 'learning_curves.jsonl')
            if partial:
                with path.open('ab') as stream:
                    stream.write(b'{"global_step":2,"partial":"\xe5\xb0')
                    stream.flush()
                    os.fsync(stream.fileno())
                killed()
        result = append_row(path, row)
        if row['global_step'] == 2 and (
            (mode == 'after_update_log' and path.name == 'updates.jsonl') or
            (mode == 'after_validation_log' and path.name == 'learning_curves.jsonl')
        ):
            killed()
        return result
    loop.append_row = log_then_kill

if mode == 'graceful_after_validation':
    evaluate = loop.evaluate
    def evaluate_then_signal(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        if args[0].model_version == 2:
            signal.raise_signal(signal.SIGUSR1)
        return result
    loop.evaluate = evaluate_then_signal
elif mode == 'resume_killed':
    loop.generate_completions = lambda *args, **kwargs: killed()

with lock_out_dir(out):
    result = loop.train(tiny_model(cfg), cfg, load_split(d, 'train'),
        load_split(d, 'validation'), d, out, resume=mode in ('resume', 'resume_killed'))
print(result)
"""


def _run(base, mode):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("SLURM_JOB_END_TIME", None)
    env.pop("RB_JOB_END_TIME", None)
    return subprocess.run(
        [sys.executable, "-c", WORKER, str(base), mode],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )


def _same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for one, other in zip(left, right):
            _same(one, other)
    else:
        assert left == right


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX crash test")
@pytest.mark.parametrize(
    "boundary,durable_update",
    [
        ("after_optimizer", 1),
        ("after_update_log", 1),
        ("partial_answers_log", 1),
        ("before_checkpoint", 1),
        ("after_checkpoint", 2),
        ("after_validation_log", 2),
        ("partial_validation_log", 2),
    ],
)
def test_actual_sigkill_recovers_exact_optimizer_and_unique_updates(
    tmp_path, boundary, durable_update
):
    interrupted, reference = tmp_path / "interrupted", tmp_path / "reference"
    first = _run(interrupted, boundary)
    assert first.returncode == -signal.SIGKILL, first.stdout + first.stderr
    run = interrupted / "run"
    checkpoint = load_checkpoint(run / "checkpoints/latest.pt")
    assert checkpoint["global_step"] == durable_update
    assert checkpoint["model_version"] == durable_update
    assert checkpoint["optimizer"] is not None
    initial = (run / "checkpoints/update_0000.pt").read_bytes()

    resumed = _run(interrupted, "resume")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    whole = _run(reference, "reference")
    assert whole.returncode == 0, whole.stdout + whole.stderr
    got = load_checkpoint(run / "checkpoints/latest.pt")
    expected = load_checkpoint(reference / "run/checkpoints/latest.pt")
    for key in ("adapter", "optimizer", "global_step", "model_version", "rng"):
        _same(got[key], expected[key])
    assert got["global_step"] == 4

    assert (run / "checkpoints/update_0000.pt").read_bytes() == initial
    logged = [1, 2, 3, 4]
    for filename in ("updates.jsonl", "training_answers.jsonl"):
        assert [row["global_step"] for row in _jsonl(run / "logs" / filename)] == logged
    assert [row["global_step"] for row in _jsonl(run / "logs/learning_curves.jsonl")] == [0, 2, 4]
    assert json.loads((run / "completed.json").read_text())["global_step"] == 4
    assert got["lifecycle"]["elapsed_is_lower_bound"]


@pytest.mark.skipif(os.name != "posix", reason="Slurm USR1 forwarding is POSIX")
def test_actual_usr1_after_optimizer_commits_before_safe_exit(tmp_path):
    first = _run(tmp_path, "graceful_signal")
    assert first.returncode == 0, first.stdout + first.stderr
    run = tmp_path / "run"
    checkpoint = load_checkpoint(run / "checkpoints/latest.pt")
    assert checkpoint["global_step"] == 2
    assert checkpoint["lifecycle"]["pending_eval"] is True
    assert [row["global_step"] for row in _jsonl(run / "logs/updates.jsonl")] == [1, 2]
    assert [row["global_step"] for row in _jsonl(run / "logs/learning_curves.jsonl")] == [0]
    assert json.loads((run / "logs/interrupted.json").read_text())["global_step"] == 2
    resumed = _run(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert load_checkpoint(run / "checkpoints/latest.pt")["global_step"] == 4
    assert [row["global_step"] for row in _jsonl(run / "logs/learning_curves.jsonl")] == [0, 2, 4]


def test_slurm_deadline_saves_initial_checkpoint_and_resumes_pending_validation(
    tmp_path, monkeypatch
):
    import importlib
    from rb_diffusion_rl.data.datasets import load_split
    from tests.helpers import tiny_model, config, data

    loop = importlib.import_module("rb_diffusion_rl.training.trainer")
    cfg = config(
        arm="B",
        num_generations=2,
        top_k=4,
        max_steps=2,
        eval_steps=2,
        num_eval_generations=1,
        eval_samplers=("candidate",),
    )
    d, out = tmp_path / "data", tmp_path / "run"
    data(d)
    tr, va = load_split(d, "train"), load_split(d, "validation")
    with monkeypatch.context() as patch:
        patch.setenv("SLURM_JOB_END_TIME", "1")
        stopped = loop.train(tiny_model(cfg), cfg, tr, va, d, out)
    assert stopped["interrupted"] is True and stopped["global_step"] == 0
    ck = load_checkpoint(out / "checkpoints/latest.pt")
    assert ck["lifecycle"]["pending_eval"] is True
    assert not list((out / "evaluation/update_0000").glob("records/*/*.json"))
    resumed = loop.train(tiny_model(cfg), cfg, tr, va, d, out, resume=True)
    assert resumed["completed"] and resumed["global_step"] == 2
    assert [row["global_step"] for row in _jsonl(out / "logs/learning_curves.jsonl")] == [0, 2]








@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX crash test")
def test_resumed_session_records_unclean_time_before_first_rollout(tmp_path):
    stopped = _run(tmp_path, "graceful_after_validation")
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    checkpoint = load_checkpoint(tmp_path / "run")
    assert checkpoint["global_step"] == 2
    status = tmp_path / "run/logs/interrupted.json"
    assert json.loads(status.read_text())["global_step"] == 2
    assert checkpoint["lifecycle"]["pending_eval"] is False
    killed = _run(tmp_path, "resume_killed")
    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    started = load_checkpoint(tmp_path / "run")
    assert started["global_step"] == 2
    assert not status.exists() and not (tmp_path / "run/completed.json").exists()
    for key in ("adapter", "optimizer", "rng"):
        _same(started[key], checkpoint[key])
    resumed = _run(tmp_path, "resume")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    final = load_checkpoint(tmp_path / "run")
    assert final["global_step"] == 4
    assert json.loads((tmp_path / "run/completed.json").read_text())["global_step"] == 4
    assert final["lifecycle"]["elapsed_is_lower_bound"]


def test_log_offsets_are_utf8_bytes_and_repair_only_uncommitted_tails(tmp_path):
    from rb_diffusion_rl.runtime import append_row
    from rb_diffusion_rl.training.checkpoint import truncate_logs, out_paths

    paths = out_paths(tmp_path)
    path = paths["logs"] / "updates.jsonl"
    first = {"global_step": 1, "answer": "小鱼"}
    offset = append_row(path, first)
    committed = path.read_bytes()
    assert offset == len(committed)
    assert offset > len(committed.decode("utf8"))
    with path.open("ab") as stream:
        stream.write(b'{"global_step":2}\n{"partial":"\xe5\xb0')
    truncate_logs(paths, {"updates.jsonl": offset})
    assert path.read_bytes() == committed
    append_row(path, {"global_step": 2})
    assert [r["global_step"] for r in _jsonl(path)] == [1, 2]
    with pytest.raises(RuntimeError, match="Committed log bytes are missing"):
        truncate_logs(paths, {"updates.jsonl": path.stat().st_size + 1})
    with pytest.raises(RuntimeError, match="Committed log bytes are missing"):
        truncate_logs(paths, {"missing.jsonl": 10})


@pytest.mark.parametrize("boundary", ["before_copy", "during_copy"])
def test_independent_100_step_milestone_recovers_from_latest(tmp_path, monkeypatch, boundary):
    from rb_diffusion_rl.data.datasets import load_split
    from rb_diffusion_rl.runtime import set_random_seed
    from rb_diffusion_rl.training import checkpoint as checkpoints
    from rb_diffusion_rl.training import trainer
    from tests.helpers import tiny_model, config, data

    cfg = config(
        arm="B", num_generations=2, top_k=4, max_completion_length=2, block_length=2,
        max_steps=101, eval_steps=100, num_eval_generations=1,
        eval_samplers=("candidate",), eval_bootstrap=4,
    )
    d, run = tmp_path / "data", tmp_path / "run"
    data(d)
    tr, va = load_split(d, "train"), load_split(d, "validation")
    original_milestone = trainer.save_milestone
    original_copy = checkpoints.shutil.copyfileobj
    observed = []

    def milestone(paths, global_step):
        if global_step == 100 and boundary == "before_copy":
            raise RuntimeError("injected milestone failure")
        original_milestone(paths, global_step)
        if global_step % 100 == 0:
            target = paths["checkpoints"] / f"update_{global_step:04d}.pt"
            observed.append(target.stat().st_ino != paths["latest"].stat().st_ino)

    def copy(source, destination):
        if destination.name.endswith("update_0100.tmp"):
            destination.write(source.read(64))
            raise RuntimeError("injected milestone failure")
        return original_copy(source, destination)

    set_random_seed(cfg.seed)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_milestone", milestone)
        if boundary == "during_copy":
            patch.setattr(checkpoints.shutil, "copyfileobj", copy)
        with pytest.raises(RuntimeError, match="injected milestone"):
            trainer.train(tiny_model(cfg), cfg, tr, va, d, run)
    saved = load_checkpoint(run)
    assert saved["global_step"] == 100
    assert not (run / "checkpoints/update_0100.pt").exists()
    checkpoint_bytes = (run / "checkpoints/latest.pt").read_bytes()
    initial_bytes = (run / "checkpoints/update_0000.pt").read_bytes()

    def recovered_milestone(paths, global_step):
        original_milestone(paths, global_step)
        if global_step == 100:
            target = paths["checkpoints"] / "update_0100.pt"
            assert target.read_bytes() == checkpoint_bytes
            observed.append(target.stat().st_ino != paths["latest"].stat().st_ino)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_milestone", recovered_milestone)
        trainer.train(tiny_model(cfg), cfg, tr, va, d, run, resume=True)
    assert observed and all(observed)
    assert (run / "checkpoints/update_0000.pt").read_bytes() == initial_bytes
    assert load_checkpoint(run / "checkpoints/update_0100.pt")["global_step"] == 100
    assert load_checkpoint(run)["global_step"] == 101
    assert not (run / "checkpoints/update_0100.tmp").exists()
    assert [r["global_step"] for r in _jsonl(run / "logs/updates.jsonl")] == list(range(1, 102))
    assert [r["global_step"] for r in _jsonl(run / "logs/learning_curves.jsonl")] == [0, 100, 101]
    set_random_seed(cfg.seed)
    trainer.train(tiny_model(cfg), cfg, tr, va, d, tmp_path / "reference")
    expected = load_checkpoint(tmp_path / "reference")
    for key in ("adapter", "optimizer", "rng"):
        _same(load_checkpoint(run)[key], expected[key])
