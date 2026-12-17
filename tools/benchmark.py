"""Time disposable training updates from one checkout. See docs/BENCHMARK.md."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, help="Default: SOURCE/configs/countdown.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Use tests.helpers.Tiny on CPU")
    parser.add_argument("--out", required=True, type=Path, help="New benchmark directory")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--start-step", type=int, default=0, help="Initial schedule index")
    parser.add_argument("--compute-only", action="store_true", help="Omit checkpoint writes")
    cmd = parser.parse_args()
    if cmd.warmup < 1 or cmd.updates < 1 or cmd.start_step < 0:
        parser.error("Use positive warmup and update counts, and nonnegative start-step")
    if cmd.synthetic and any((cmd.model_dir, cmd.data_dir, cmd.config)):
        parser.error("--synthetic uses its own model, data and config. Use --set for overrides.")
    if not cmd.synthetic and not (cmd.model_dir and cmd.data_dir):
        parser.error("Provide --model-dir and --data-dir, or --synthetic")
    return cmd


def timed(function, samples, cuda):
    """Keep per-call CUDA events on the current stream until the stage finishes."""
    def run(*args, **kwargs):
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = function(*args, **kwargs)
            end.record()
            samples.append((start, end))
        else:
            start = perf_counter()
            result = function(*args, **kwargs)
            samples.append(perf_counter() - start)
        return result

    return run


def sample_utilization(device, stop, samples):
    while not stop.wait(0.5):
        try:
            samples.append((perf_counter(), torch.cuda.utilization(device)))
        except Exception as exc:
            print(f"GPU utilization unavailable for {device}: {exc}", file=sys.stderr)
            break


def summarize(ranks, warmup, runtime):
    rows = []
    for index, shards in enumerate(zip(*ranks, strict=True)):
        # Each prompt has a contiguous slice of answers on every rank.
        groups = zip(*(shard["answers"] for shard in shards), strict=True)
        answers = [item for group in groups for part in group for item in part]
        util = [s["gpu_utilization_pct"] for s in shards if s["gpu_utilization_pct"] is not None]
        row = {
            "step": shards[0]["step"],
            "warmup": index < warmup,
            "answer_hash": runtime.json_hash(answers),
            "gpu_utilization_pct": statistics.mean(util) if util else None,
            "rollouts": len(answers),
        }
        for key in shards[0]:
            if key.endswith("_calls") or key == "nonzero_advantages":
                row[key] = sum(s[key] for s in shards)
            if key.endswith(("_seconds", "_bytes")) or key.startswith("max_"):
                row[key] = max((s[key] for s in shards if s[key] is not None), default=None)
        rows.append(row)
    measured = rows[warmup:]
    total = sum(row["update_seconds"] for row in measured)
    summary = {
        "updates_per_hour": 3600 * len(measured) / total,
        "rollouts_per_second": sum(row["rollouts"] for row in measured) / total,
    }
    for key in measured[0]:
        if key not in {"step", "warmup", "answer_hash"}:
            values = [row[key] for row in measured if row[key] is not None]
            reduce = max if key.endswith("_bytes") or key.startswith("max_") else statistics.median
            summary[key] = reduce(values) if values else None
    return summary, rows


def benchmark(cmd, rank, world, scratch):
    # Run one source per interpreter to avoid mixing Python modules from the two trees.
    source = cmd.source.resolve()
    sys.path.insert(0, str(source))
    from rb_diffusion_rl import runtime
    from rb_diffusion_rl.config import Config
    from rb_diffusion_rl.data.datasets import load_training_data
    from rb_diffusion_rl.models.llada import load_model_and_tokenizer
    from rb_diffusion_rl.training import checkpoint, trainer

    if not Path(trainer.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Check --source and launch with a fresh Python process")
    if world > 1 and not hasattr(Config, "generation_batch_size"):
        raise ValueError("The sequential reference supports only one process")

    if cmd.synthetic:
        from tests.helpers import task, tiny_model
        torch.set_num_threads(1)
        cmd.config = scratch / "synthetic.json"
        runtime.save_json(cmd.config, dict(
            dataset="gsm8k", top_k=8, num_generations=8, block_length=8, max_completion_length=8,
            lora_r=8, lora_alpha=16.0, lora_target_modules=["q_proj", "v_proj"],
            gradient_checkpointing=False, skip_all_zero_backward=False,
        ))
    args = Config.load(cmd.config or source / "configs/countdown.json", cmd.set)
    runtime.set_random_seed(args.seed)
    if cmd.synthetic:
        model = tiny_model(args)
        train_tasks = [task(i) for i in range(5)]
    else:
        train_tasks, _ = load_training_data(cmd.data_dir, args)
        model = load_model_and_tokenizer(cmd.model_dir, args)

    cuda = model.device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [p for _, p in model.lora_params],
        lr=args.learning_rate, betas=args.adam_betas, weight_decay=0.0,
    )
    gpu, stop = [], threading.Event()
    device = model.device
    monitor = threading.Thread(target=sample_utilization, args=(device, stop, gpu), daemon=True)
    if cuda:
        monitor.start()
    local = []

    def now():
        runtime.wait_for_gpu(model.device)
        return perf_counter()

    def seconds(events):
        if not cuda:
            return sum(events)
        return sum(a.elapsed_time(b) for a, b in events) / 1000

    try:
        for i in range(cmd.warmup + cmd.updates):
            step = cmd.start_step + i
            trainer.reset_quadrature_stats()
            forward, backward = [], []
            if cuda:
                torch.cuda.reset_peak_memory_stats(model.device)
            if world > 1:
                dist.barrier()
            with (
                patch.object(model.model, "forward", timed(model.model.forward, forward, cuda)),
                patch.object(
                    torch.autograd, "backward", timed(torch.autograd.backward, backward, cuda)
                ),
            ):
                start = now()
                groups = trainer.generate_groups(model, args, train_tasks, step)
                generated = now()
                rollout_calls = len(forward)
                metrics = trainer.compute_gradients(model, args, groups)
                replayed = now()
                trainer.optimizer_step(model, optimizer, metrics)
                updated = now()
            save_started = now()
            write = not cmd.compute_only and (step + 1) % getattr(args, "save_steps", 1) == 0
            if rank == 0 and write:
                checkpoint.save_checkpoint(
                    scratch / "latest.pt", model, optimizer, {"benchmark": True},
                    step + 1, updated - start,
                )
            checkpoint_seconds = now() - save_started if rank == 0 and write else 0.0
            if world > 1:
                dist.barrier()
            end = now()
            samples = [value for timestamp, value in gpu if start <= timestamp < end]
            local.append(dict(
                step=step + 1,
                rollout_seconds=generated - start, gradient_seconds=replayed - generated,
                optimizer_seconds=updated - replayed, compute_seconds=updated - start,
                checkpoint_seconds=None if cmd.compute_only else checkpoint_seconds,
                update_seconds=end - start, score_cpu_seconds=metrics["score_cpu_seconds"],
                model_forward_seconds=seconds(forward), model_backward_seconds=seconds(backward),
                rollout_forward_seconds=seconds(forward[:rollout_calls]),
                replay_forward_seconds=seconds(forward[rollout_calls:]),
                model_forward_calls=len(forward), rollout_forward_calls=rollout_calls,
                replay_forward_calls=len(forward) - rollout_calls, backward_calls=len(backward),
                score_calls=metrics["decisions"],
                nonzero_advantages=sum(int((g.advantages != 0).sum()) for g in groups),
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
                gpu_utilization_pct=statistics.mean(samples) if samples else None,
                gpu_samples=len(samples), gradient_norm=metrics["gradient_norm"],
                max_replay_logq_error=metrics["max_replay_logq_error"] if metrics["decisions"] else None,
                answers=[
                    [runtime.json_hash([g.task["id"], t.completion_ids, t.reward_info["reward"]])
                     for t in g.trajectories]
                    for g in groups
                ],
            ))
            del groups
    finally:
        stop.set()
        if cuda:
            monitor.join()

    ranks = [local]
    if world > 1:
        ranks = [None] * world
        dist.all_gather_object(ranks, local)
    if rank == 0:
        summary, rows = summarize(ranks, cmd.warmup, runtime)
        package = source / "rb_diffusion_rl"
        files = sorted(package.rglob("*.py"))
        manifest = cmd.data_dir / "manifest.json" if cmd.data_dir else None
        result = dict(
            synthetic=cmd.synthetic, world_size=world, torch=torch.__version__,
            device=torch.cuda.get_device_name(model.device) if cuda else "CPU",
            cuda=torch.version.cuda, config=args.dict(), warmup=cmd.warmup,
            checkpoint_writes=not cmd.compute_only, start_step=cmd.start_step,
            source_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
            model_id=model.model_id,
            dataset_sha256=runtime.file_hash(manifest) if manifest else None,
            lora_parameters=sum(p.numel() for _, p in model.lora_params),
            summary=summary, updates=rows, ranks=ranks,
        )
        runtime.save_json(cmd.out / "benchmark.json", result)
        print(json.dumps(summary, indent=2))


def main():
    cmd = parse_args()
    if not cmd.synthetic:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for LLaDA. Use --synthetic for the CPU fixture.")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized():
        dist.init_process_group("gloo" if cmd.synthetic else "nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    try:
        if rank == 0:
            cmd.out.mkdir(parents=True, exist_ok=False)
        if world > 1:
            dist.barrier()
        with TemporaryDirectory(dir=cmd.out) as scratch:
            benchmark(cmd, rank, world, Path(scratch))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
