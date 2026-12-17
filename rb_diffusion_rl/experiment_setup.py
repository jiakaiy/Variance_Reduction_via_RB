"""Shared inputs and checkpoint interpretation for the command-line programs."""

from __future__ import annotations

import json
from pathlib import Path

from rb_diffusion_rl.data.datasets import load_split
from rb_diffusion_rl.runtime import file_hash
from rb_diffusion_rl.training.checkpoint import (
    lora_hash,
    load_trained_lora,
    find_checkpoint,
)


def add_common_arguments(parser):
    """The common local model/data/config inputs, with no task-specific switches."""
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one config field; repeat as needed",
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check files and protocol without loading the model or starting a run",
    )


def resolve_input_paths(args):
    for key in (
        "config",
        "model_dir",
        "data_dir",
        "output_dir",
        "checkpoint",
        "selection_lock",
    ):
        value = getattr(args, key, None)
        if value:
            setattr(args, key, str(Path(value).expanduser().resolve()))
    if getattr(args, "checkpoint", None):
        args.checkpoint = str(find_checkpoint(args.checkpoint))


def validate_local_inputs(args):
    """Check local inputs without loading or hashing weights."""
    if getattr(args, "tasks", None) is not None and args.tasks < 1:
        raise ValueError("tasks must be positive")
    if getattr(args, "checkpoint", None) and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    data = Path(args.data_dir)
    if not (data / "manifest.json").is_file():
        raise FileNotFoundError(data / "manifest.json")
    model = Path(args.model_dir)
    if not (model / "config.json").is_file() or not any(
        path.is_file() and path.suffix in (".safetensors", ".bin") for path in model.rglob("*")
    ):
        raise FileNotFoundError(
            "Model snapshot needs config.json and local weight files; --check-only does not load them"
        )


def validate_dataset(data_dir, grpo_config, split="train", limit=None):
    rows = load_split(data_dir, split, limit)
    if not rows or any(row.get("dataset") != grpo_config.dataset for row in rows):
        raise ValueError("Prepared task dataset does not match config.dataset")
    return rows


def validate_evaluation_request(args, grpo_config):
    if args.draws < 1:
        raise ValueError(
            "Evaluation requires at least one draw; RLOO is not computed for a singleton"
        )
    validate_local_inputs(args)
    final_test = args.split == "test"
    if final_test:
        if not args.selection_lock or not args.checkpoint:
            raise PermissionError(
                "TEST SEALED: only selection-locked final evaluate with a checkpoint is allowed"
            )
        lock = json.loads(Path(args.selection_lock).read_text())
        if (
            file_hash(args.checkpoint) not in lock["checkpoint_hashes"]
            or file_hash(Path(args.data_dir) / "manifest.json") != lock["dataset_manifest_sha256"]
        ):
            raise PermissionError("Checkpoint/data not in final selection lock")
    if (Path(args.output_dir) / "summary.json").exists():
        raise FileExistsError("Evaluation already exists; use a new output directory")
    return final_test


def validate_probe_request(args, grpo_config):
    if args.groups is not None and args.groups < 2:
        raise ValueError("Probe needs >=2 independent groups")
    if args.directions is not None and args.directions < 1:
        raise ValueError("Probe needs >=1 direction")
    if args.bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    validate_local_inputs(args)
    if not args.checkpoint:
        raise ValueError("Probe requires a saved checkpoint; never quietly use base weights")


def validate_screen_request(args, grpo_config):
    if args.draws < 2:
        raise ValueError("Reward/RLOO screening requires at least two draws")
    validate_local_inputs(args)
    if args.split != "train":
        raise PermissionError("Training/protocol screening/preflight use train split only")


def check_only_report(args, grpo_config, final_test=False):
    print(json.dumps({
        "checked": True,
        "model_loaded": False,
        "out": args.output_dir,
        "config": grpo_config.dict(),
        "test_unsealed": final_test,
    }, indent=2))


def load_inference_checkpoint(args, model, grpo_config):
    """Scientific config, model and dataset must match the frozen checkpoint."""
    if args.checkpoint:
        _, metadata = load_trained_lora(args.checkpoint, model, grpo_config, args.data_dir)
    else:
        metadata = {
            "base_model": model.model_id,
            "adapter_sha256": lora_hash(model.lora_params),
            "checkpoint": None,
        }
    if args.command in ("evaluate", "probe"):
        # Both settings are covered by the checkpoint's scientific config digest.
        metadata.update(
            evaluation_prompt=grpo_config.prompt_template,
            evaluation_reward=grpo_config.reward_function,
            original_training_prompt=grpo_config.prompt_template,
            original_training_reward=grpo_config.reward_function,
        )
    return metadata
