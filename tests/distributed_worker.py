"""Run with torchrun --standalone --nproc-per-node=4 tests/distributed_worker.py NEW_DIR [--cuda].

This integration test uses the real generation, scoring, optimizer, CLI and persistence
paths. Only the model, tokenizer, dataset and W&B endpoint are synthetic.
"""

import argparse
from dataclasses import replace
import json
import os
import random
from pathlib import Path
import signal
import sys
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from rb_diffusion_rl.models.llada import LLaDA
from rb_diffusion_rl.rollout import generate_completions, group_to_dict
from rb_diffusion_rl.runtime import derive_seed
from rb_diffusion_rl.training import trainer
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from rb_diffusion_rl.training.tracking import Tracker
from tests.helpers import Tiny, Tok, compare_exact, data, jsonl, rank128_config, scientific, task


def model_for(cfg):
    return LLaDA(Tiny().to(device), Tok(), cfg, "SYNTHETIC_ONLY", 16)


def optimizer_for(model, cfg):
    return torch.optim.AdamW(
        [p for _, p in model.lora_params], lr=cfg.learning_rate, betas=cfg.adam_betas, weight_decay=0.0
    )


def check_update(arm, count, step):
    cfg = rank128_config(arm=arm, num_generations=count)
    serial_cfg = replace(cfg, generation_batch_size=1, gradient_batch_size=1)
    local, serial = model_for(cfg), model_for(serial_cfg)
    local_opt, serial_opt = optimizer_for(local, cfg), optimizer_for(serial, cfg)
    (group,) = trainer.generate_groups(local, cfg, [task()], step)
    n = cfg.num_generations_at(step)
    first, last = n * rank // world, n * (rank + 1) // world
    reference = generate_completions(
        serial, task(), serial_cfg, derive_seed("train-rollout", cfg.seed, step, 0), num_generations=n
    )
    assert group.num_generations == n and len(group.trajectories) == last - first
    assert group.seed == reference.seed
    np.testing.assert_array_equal(group.advantages, reference.advantages[first:last])
    assert group_to_dict(group)["answers"] == group_to_dict(reference)["answers"][first:last]
    for trajectory, original in zip(
        group.trajectories, reference.trajectories[first:last], strict=True
    ):
        for a, b in zip(trajectory.steps, original.steps, strict=True):
            assert a.sampled_idx == b.sampled_idx and a.selected == b.selected
            assert torch.equal(a.input_ids, b.input_ids) and torch.equal(a.cand_ids, b.cand_ids)
    # Include a rank with zero local coefficients even in a globally nonzero group.
    if count == 7:
        reference.advantages[:] = [0, 0, -1, 0, 1, 0, 0]
        group.advantages = reference.advantages[first:last].copy()
    if count == 2:
        reference.advantages[:] = [-1, 1]
        group.advantages = reference.advantages[first:last].copy()
    # Deliberately unequal valid gap counts per rank exercise pooled diagnostics.
    for i, trajectory in enumerate(group.trajectories, first):
        trajectory.steps[0].topk_gap = [0.0, 1e-300, float("nan"), None]
        trajectory.steps[1].topk_gap = [0.0 if i == 0 else float("inf"), -0.1]
    metrics = trainer.compute_gradients(local, cfg, [group])
    ref_metrics = trainer.compute_gradients(serial, serial_cfg, [reference])
    state = {}
    records, positive, zero = trainer._update_records([group], metrics, state, world)
    assert len(state["rank_rng"]) == world
    assert (
        metrics["decisions"] == ref_metrics["decisions"] == 2 * np.count_nonzero(reference.advantages)
    )
    assert records[0]["answers"] == group_to_dict(reference)["answers"]
    assert records[0]["advantages"] == reference.advantages.tolist()
    assert (positive, zero) == (n, n + 1)
    row = trainer._update_metrics(local, records, metrics, positive, zero)
    assert row["topk_nonzero_gap_fraction"] == n / (2 * n + 1)
    assert row["topk_zero_gap_fraction"] == (n + 1) / (2 * n + 1)
    errors = {}

    def compare(kind, xs, ys, atol):
        a = torch.cat([v.detach().flatten() for v in xs])
        b = torch.cat([v.detach().flatten() for v in ys])
        errors[kind] = float((a - b).abs().max())
        torch.testing.assert_close(a, b, rtol=2e-5, atol=atol)
        return a

    a = [p for _, p in local.lora_params]
    b = [p for _, p in serial.lora_params]
    grad = compare("gradient", [p.grad for p in a], [p.grad for p in b], 3e-6)
    if count >= 7:
        assert grad.norm() > 0
    trainer.optimizer_step(local, local_opt, metrics)
    trainer.optimizer_step(serial, serial_opt, ref_metrics)
    first_update = compare("parameters", a, b, 2e-7)
    # Replay-free update with non-empty momentum must advance the optimizer.
    for model, optimizer, batch, args in (
        (local, local_opt, group, cfg),
        (serial, serial_opt, reference, serial_cfg),
    ):
        if model is local:
            (batch,) = trainer.generate_groups(model, args, [task()], step)
        else:
            batch = generate_completions(model, task(), args, reference.seed, num_generations=n)
        batch.advantages.fill(0.0)
        with patch.object(model, "get_candidate_logits", side_effect=AssertionError("replayed zero")):
            empty = trainer.compute_gradients(model, args, [batch])
        assert empty["decisions"] == 0 and all(
            torch.count_nonzero(p.grad) == 0 for _, p in model.lora_params
        )
        trainer.optimizer_step(model, optimizer, empty)
        assert all(float(s["step"]) == 2 for s in optimizer.state.values())
    second = compare("parameters_after_zero", a, b, 3e-7)
    if grad.norm() > 0:
        assert not torch.equal(first_update, second)
    for key, atol in (("exp_avg", 5e-7), ("exp_avg_sq", 2e-7)):
        compare(key, [local_opt.state[p][key] for p in a], [serial_opt.state[p][key] for p in b], atol)
    if not rank:
        print(
            f"arm={arm} step={step} G={n} global actions/rewards/RLOO exact. Max abs {errors}",
            flush=True,
        )


def check_cli(root):
    cfg = rank128_config(
        arm="B", num_generations_switch_step=2, max_steps=3, num_eval_generations=1
    )
    if not rank:
        root.mkdir(parents=True, exist_ok=False)
        data(root / "data")
        (root / "model").mkdir()
        (root / "model/config.json").write_text("{}")
        (root / "model/model.bin").write_bytes(b"SYNTHETIC_TEST_ONLY")
        (root / "config.json").write_text(json.dumps(cfg.dict()))
    dist.barrier()

    def launch(run, limit, *, resume=False, stop=False):
        sdk = Mock()
        outputs = root / run
        argv = [
            "--model-dir",
            str(root / "model"),
            "--data-dir",
            str(root / "data"),
            "--config",
            str(root / "config.json"),
            "--out",
            str(outputs),
            "--set",
            f"max_steps={limit}",
        ]
        if resume:
            argv.append("--resume")
        original_generate = trainer.generate_groups

        def generate(*args):
            # Training actions have private generators. Exercise all global RNGs as well.
            for _ in range(rank + 1):
                random.random()
            np.random.random(rank + 1)
            torch.rand(rank + 1)
            if device.type == "cuda":
                torch.rand(rank + 1, device=device)
            result = original_generate(*args)
            if stop and rank == world - 1:
                signal.raise_signal(signal.SIGUSR1)
            return result

        with (
            patch.object(
                train.llada,
                "load_model_and_tokenizer",
                side_effect=lambda path, cfg, **kw: model_for(cfg),
            ),
            patch.object(trainer, "generate_groups", side_effect=generate),
            patch.object(trainer, "open_tracker", return_value=Tracker(sdk)) as opened,
            patch.object(trainer, "evaluate", wraps=trainer.evaluate) as evaluated,
            patch.object(trainer, "save_checkpoint", wraps=trainer.save_checkpoint) as saved,
        ):
            result = train.main(argv)
        assert bool(opened.call_count) == (rank == 0)
        if rank:
            assert not (evaluated.called or saved.called or sdk.log.called)
        else:
            assert saved.called
            for call in sdk.log.call_args_list:
                row = call.args[0]
                if "train/reward" in row:
                    assert (
                        row["train/topk_nonzero_gap_fraction"] + row["train/topk_zero_gap_fraction"]
                        == 1.0
                    )
        dist.barrier()
        return result

    assert launch("continuous", 3)["global_step"] == 3
    assert launch("split", 1)["global_step"] == 1
    assert launch("split", 3, resume=True, stop=True) == {"interrupted": True, "global_step": 1}
    assert launch("split", 3, resume=True)["global_step"] == 3
    left, right = [load_checkpoint(root / run) for run in ("continuous", "split")]
    for key in ("adapter", "optimizer", "global_step", "model_version", "rng"):
        compare_exact(left[key], right[key])
    states = left["rng"]
    for key in ["torch"] + (["cuda"] if device.type == "cuda" else []):
        assert len({s[key].cpu().numpy().tobytes() for s in states}) == world
    assert len({repr(s["python"]) for s in states}) == world
    assert len({s["numpy"][2] for s in states}) == world

    def rows(run, name):
        return jsonl(root / run / "logs" / (name + ".jsonl"))

    for name in ("training_answers", "learning_curves", "updates"):
        a, b = [rows(run, name) for run in ("continuous", "split")]
        assert [r["global_step"] for r in a] == list(range(0 if name == "learning_curves" else 1, 4))
        compare_exact(scientific(a), scientific(b))
    assert [r["rollout_count"] for r in rows("split", "updates")] == [16, 16, 8]
    assert all(len(r["groups"]) == 1 for r in rows("split", "training_answers"))
    assert json.loads((root / "split/logs/invocation.json").read_text())["world_size"] == world
    print(
        f"PASS rank={rank}/{world}, CLI, rank-only writers, worker signal, resume, RNG, [16,16,8]",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda" if args.cuda else "cpu")
    if not dist.is_initialized():
        dist.init_process_group("nccl" if args.cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world >= 2
    if not rank:
        print(
            f"backend={dist.get_backend()} world={world} device={device} torch={torch.__version__}",
            flush=True,
        )
    for arm in "ABC":
        for count, step in ((16, 4999), (16, 5000), (7, 0), (2, 0)):
            check_update(arm, count, step)
    check_cli(args.root)
    dist.destroy_process_group()
