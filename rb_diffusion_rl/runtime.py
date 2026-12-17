"""Run bookkeeping: deterministic seeds, durable files, content identity, and output locks.

Scientific computations live in policy/, rollout.py, rewards/, and training/.
These helpers keep their operating-system and persistence details out of that path.
"""

from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib, json, os, random, time
import traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from datetime import timedelta


def derive_seed(*parts):
    return int.from_bytes(
        hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:8], "big"
    ) % (2**63 - 1)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@contextmanager
def atomic_write(path):
    """Flush the temporary file before publishing it, then flush the directory."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp" if p.suffix == ".pt" else p.suffix + ".tmp")
    with tmp.open("wb") as handle:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, p)
    fsync_directory(p.parent)


def save_json(path, obj):
    with atomic_write(path) as handle:
        payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write((payload + "\n").encode("utf8"))


def save_torch(path, obj):
    with atomic_write(path) as handle:
        torch.save(obj, handle)


def append_row(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")
    with open(path, "ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        offset = stream.tell()
    fsync_directory(Path(path).parent)
    return offset


def fsync_directory(path):
    """Make a completed rename durable on POSIX filesystems (including Slurm nodes)."""
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def wait_for_gpu(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)  # Seeds the CPU and CUDA generators.


@contextmanager
def distributed_training():
    """torchrun supplies one local CUDA device per process. The plain CLI needs no group."""
    from accelerate import PartialState

    launch = not dist.is_initialized()
    state = PartialState(timeout=timedelta(hours=8))
    try:
        yield state.is_main_process
    finally:
        if launch and state.num_processes > 1:
            state.destroy_process_group()


def save_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        # Querying every visible GPU in every torchrun process creates extra CUDA contexts.
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"])


def flat_grad(named):
    return torch.nn.utils.parameters_to_vector(
        (p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().cpu().contiguous()
        for _, p in named
    )


@contextmanager
def lock_out_dir(output_dir):
    """Prevent two local/Slurm workers from writing the same run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another worker owns this output directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def record_errors(output_dir):
    """Write a traceback only after the caller owns the output lock."""
    try:
        yield
    except BaseException:
        logs = Path(output_dir)
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "error_traceback.txt").write_text(traceback.format_exc())
        raise


def record_invocation(args, model, metadata, result, start, loaded):
    """Record execution provenance and timing after an entry point finishes its work."""
    elapsed = time.perf_counter() - start
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    invocation = {
        "args": vars(args),
        "metadata": metadata,
        "model_load_seconds": loaded - start,
        "wall_seconds": elapsed,
        "world_size": world_size,
        "allocated_gpu_hours": world_size * elapsed / 3600 if model.device.type == "cuda" else None,
        "real_GPU_forward_executed": model.device.type == "cuda",
    }
    logs = Path(args.output_dir) / "logs" if args.command == "train" else Path(args.output_dir)
    save_json(logs / "invocation.json", invocation)
    print(json.dumps({
        "command": args.command, "out": args.output_dir,
        "completed": not (isinstance(result, dict) and result.get("interrupted")),
    }))
