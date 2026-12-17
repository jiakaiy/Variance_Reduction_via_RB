from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.models.lora import get_lora_weights, load_lora_weights
from rb_diffusion_rl.runtime import save_torch, atomic_write, json_hash, save_rng, file_hash


def lora_hash(named):
    h = hashlib.sha256()
    for name, parameter in named:
        h.update(name.encode())
        h.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def out_paths(output_dir):
    output_dir = Path(output_dir)
    return {
        "root": output_dir,
        "logs": output_dir / "logs",
        "checkpoints": output_dir / "checkpoints",
        "evaluation": output_dir / "evaluation",
        "latest": output_dir / "checkpoints/latest.pt",
    }


def find_checkpoint(path, kind="latest"):
    path = Path(path)
    if not path.is_dir():
        return path
    filename = "update_0000.pt" if kind == "initial" else "latest.pt"
    target = path / "checkpoints" / filename
    if not target.is_file():
        raise FileNotFoundError(f"No {kind} checkpoint in {path}")
    if kind == "final":
        completed = json.loads((path / "completed.json").read_text())
        if load_checkpoint(target)["global_step"] != completed["global_step"]:
            raise RuntimeError("Final checkpoint does not match the completed update")
    return target


def load_checkpoint(path):
    """Only read locally created, trusted checkpoints: PyTorch pickle is executable."""
    return torch.load(find_checkpoint(path), map_location="cpu", weights_only=False)


def check_out_dir(output_dir, args, resume):
    paths = out_paths(output_dir)
    completed = paths["root"] / "completed.json"
    if completed.exists():
        global_step = json.loads(completed.read_text())["global_step"]
        if not resume or args.mode != "steps" or args.max_steps <= global_step:
            raise RuntimeError("Run already completed; resume requires a larger max_steps")
    if resume and not paths["latest"].is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {paths['latest']}")
    if not resume and any((paths["root"] / name).exists() for name in (
        "resolved_config.json", "identity.json", "checkpoints/latest.pt", "logs/interrupted.json"
    )):
        raise FileExistsError("Output already contains a run; use explicit resume or a new directory")


def resume_key(model, args, data_dir):
    """Scientific identity is stable across documentation edits and larger budgets."""
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "config": json_hash(args.scientific_dict()),
        "base_model": model.model_id,
        "dataset": file_hash(Path(data_dir) / "manifest.json"),
    }


def save_checkpoint(path, model, optimizer, run_id, global_step, elapsed, lifecycle=None):
    lifecycle = dict(lifecycle or {})
    rank_rng = lifecycle.pop("rank_rng", None) or [save_rng()]
    save_torch(path, {
        "format_version": 4,
        "identity": run_id,
        "adapter": get_lora_weights(model.lora_params),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "global_step": global_step,
        "model_version": model.model_version,
        "elapsed_training_seconds": elapsed,
        "rng": rank_rng,
        "lifecycle": lifecycle,
    })


def truncate_logs(paths, offsets):
    for name, offset in offsets.items():
        path = paths["logs"] / name
        if not path.exists() and offset == 0:
            continue
        if not path.is_file() or path.stat().st_size < offset:
            raise RuntimeError(f"Committed log bytes are missing: {path}")
        with path.open("r+b") as stream:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())


def save_milestone(paths, global_step):
    if global_step % 100:
        return
    target = paths["checkpoints"] / f"update_{global_step:04d}.pt"
    if target.exists():
        return
    with paths["latest"].open("rb") as source, atomic_write(target) as destination:
        shutil.copyfileobj(source, destination)


def load_trained_lora(path, model, args, data_dir):
    path = find_checkpoint(path)
    checkpoint = load_checkpoint(path)
    expected = resume_key(model, args, data_dir)
    for key, value in expected.items():
        if checkpoint["identity"].get(key) != value:
            raise RuntimeError(f"Checkpoint {key} mismatch; use its matching config/model/data")
    load_lora_weights(model.lora_params, checkpoint["adapter"])
    model.model_version = checkpoint["model_version"]
    return checkpoint, {
        "checkpoint_sha256": file_hash(path),
        "checkpoint_update": checkpoint["global_step"],
        "original_identity": checkpoint["identity"],
        "adapter_sha256": lora_hash(model.lora_params),
    }
