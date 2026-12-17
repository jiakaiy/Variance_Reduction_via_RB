"""Import a trusted R5 checkpoint for evaluation and diagnostics, never training resume."""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_training_data
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.models.lora import get_lora_weights, load_lora_weights
from rb_diffusion_rl.runtime import save_torch, save_json, json_hash, file_hash
from rb_diffusion_rl.training.checkpoint import resume_key
from tools.manage import fingerprint_model


R5_FIELDS = frozenset("""
    dataset arm reward_mode countdown_protocol seed group_size prompts_per_update
    completion_length block_length keep max_prompt_tokens support token_temperature
    selection_temperature lora_rank lora_alpha lora_targets activation_checkpointing
    learning_rate adam_betas mode max_updates time_budget_seconds validation_every
    validation_tasks validation_draws save_every reward_survey_prompts probe_groups
    probe_tasks probe_directions bootstrap shaping_weight quadrature_nodes
    max_quadrature_nodes quadrature_logp_tolerance quadrature_score_abs_tolerance
    quadrature_score_rel_tolerance replay_logq_tolerance require_gates
""".split())
R5_EXPERIMENT_FIELDS = frozenset("""
    prompt_profile reward_profile quadrature_backend persistence skip_all_zero_backward
    wandb_mode wandb_project wandb_entity wandb_name wandb_tags output_layout
    session_walltime_seconds shutdown_margin_seconds validation_seed validation_samplers
""".split())
RENAMED_FIELDS = {
    "group_size": "num_generations",
    "completion_length": "max_completion_length",
    "keep": "num_transfer_tokens",
    "max_prompt_tokens": "max_prompt_length",
    "support": "top_k",
    "max_updates": "max_steps",
    "bootstrap": "eval_bootstrap",
    "lora_rank": "lora_r",
    "lora_targets": "lora_target_modules",
    "activation_checkpointing": "gradient_checkpointing",
    "token_temperature": "temperature",
    "prompt_profile": "prompt_template",
    "validation_every": "eval_steps",
    "validation_tasks": "num_eval_tasks",
    "validation_draws": "num_eval_generations",
    "validation_seed": "eval_seed",
    "validation_samplers": "eval_samplers",
}


def convert_config(raw, saved):
    known = R5_FIELDS | R5_EXPERIMENT_FIELDS
    scientific = {key for key in known if not key.startswith("wandb_") and key not in (
        "session_walltime_seconds", "shutdown_margin_seconds"
    )}
    required = scientific if "experiment_config" in saved else R5_FIELDS
    if set(raw) - known or required - set(raw):
        raise ValueError(
            "Need complete original R5 resolved_config.json; "
            f"missing={sorted(required - set(raw))}, unknown={sorted(set(raw) - known)}"
        )
    for key, names in (("config", R5_FIELDS), ("experiment_config", scientific)):
        if key == "config" or key in saved:
            if saved.get(key) != json_hash({name: raw[name] for name in names}):
                raise ValueError(f"Original {key} hash does not match resolved_config.json")
    prompt = saved.get("prompt_profile", "original_r4")
    reward = saved.get("reward_profile", "r4_shaped" if raw["reward_mode"] == "shaped" else "outcome")
    backend = saved.get("quadrature_backend") or (
        "r5_fresh" if saved.get("fresh_training") or saved.get("numerical_recovery") else "legacy"
    )
    skip = saved.get("skip_all_zero_backward", False)
    if backend not in ("legacy", "r5_fresh") or not isinstance(skip, bool):
        raise ValueError("Unsupported R5 quadrature/skip metadata")
    for key, value in (("prompt_profile", prompt), ("reward_profile", reward),
                       ("quadrature_backend", backend), ("skip_all_zero_backward", skip)):
        if key in raw and raw[key] is not None and raw[key] != value:
            raise ValueError(f"Original {key} conflicts with checkpoint metadata")
    allowed = {field.name for field in fields(Config)}
    values = {RENAMED_FIELDS.get(key, key): value for key, value in raw.items()
              if RENAMED_FIELDS.get(key, key) in allowed}
    values.setdefault("eval_seed", None)
    values.setdefault("eval_samplers", ("candidate", "state_only"))
    if values["mode"] == "updates":
        values["mode"] = "steps"
    values.update(prompt_template=prompt, reward_function=reward, skip_all_zero_backward=skip,
                  num_generations_after=values["num_generations"],
                  generation_batch_size=1, gradient_batch_size=1, wandb_mode="disabled")
    return Config(**values).validate()


def import_checkpoint(checkpoint, config, model_dir, data_dir, output_dir):
    source, config, model_dir, data_dir, output_dir = (
        Path(path).expanduser().resolve() for path in (checkpoint, config, model_dir, data_dir, output_dir)
    )
    if source.is_dir():
        candidates = [path for path in (source / "checkpoints/latest.pt", source / "checkpoint.pt")
                      if path.is_file()]
        if len(candidates) != 1:
            raise ValueError("Supply an explicit R5 checkpoint file; latest is not unique")
        source = candidates[0]
    source_run = source.parent.parent if source.parent.name == "checkpoints" else source.parent
    if any(output_dir.is_relative_to(root) for root in (source_run, config.parent, model_dir, data_dir)):
        raise ValueError("Import output must be outside every source input directory")
    if output_dir.exists():
        raise FileExistsError("Import output already exists; choose a new directory")
    checkpoint_bytes = source.read_bytes()
    original = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    saved = original["identity"]
    if "algorithm_version" in saved:
        raise ValueError("Expected an R5 checkpoint, not a Readable-version checkpoint")
    config_bytes = config.read_bytes()
    raw = json.loads(config_bytes)
    grpo_config = convert_config(raw, saved)
    for key in ("updates", "policy_version"):
        if type(original[key]) is not int or original[key] < 0:
            raise ValueError(f"Invalid R5 {key}")
    load_training_data(data_dir, grpo_config)
    dataset = file_hash(data_dir / "manifest.json")
    if saved.get("dataset") != dataset:
        raise ValueError("Original dataset hash does not match the supplied dataset")
    if saved.get("base_model") != fingerprint_model(model_dir)["sha256"]:
        raise ValueError("Original base_model hash does not match the supplied model")
    model = llada.load_model_and_tokenizer(model_dir, grpo_config)
    if model.model_id not in (llada.MODEL_ID, saved["base_model"]):
        raise ValueError("Model label does not match the verified R5 model")
    parameters = original["adapter"]
    expected = dict(model.lora_params)
    if parameters.keys() != expected.keys():
        raise ValueError(
            f"LoRA parameters differ: missing={sorted(expected.keys() - parameters.keys())}, "
            f"unexpected={sorted(parameters.keys() - expected.keys())}"
        )
    for name, parameter in expected.items():
        value = parameters[name]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise ValueError(f"LoRA tensor shape mismatch: {name}")
        if value.dtype != parameter.dtype or not torch.isfinite(value).all():
            raise ValueError(f"LoRA tensor dtype/nonfinite mismatch: {name}")
    load_lora_weights(model.lora_params, parameters)
    model.model_version = original["policy_version"]
    provenance = {
        "checkpoint": str(source),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "identity": saved,
        "config": raw,
    }
    exported = {
        "purpose": "evaluation_and_diagnostics_only",
        "training_resume_supported": False,
        "identity": resume_key(model, grpo_config, data_dir),
        "adapter": get_lora_weights(model.lora_params),
        "global_step": original["updates"],
        "model_version": model.model_version,
        "source_r5": provenance,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    save_torch(output_dir / "inference.pt", exported)
    save_json(output_dir / "resolved_config.json", grpo_config.dict())
    summary = {
        "purpose": exported["purpose"],
        "global_step": exported["global_step"],
        "parameter_count": sum(value.numel() for value in parameters.values()),
        "source_checkpoint_sha256": provenance["checkpoint_sha256"],
        "prompt_template": grpo_config.prompt_template,
        "reward_function": grpo_config.reward_function,
        "checkpoint": str(output_dir / "inference.pt"),
    }
    save_json(output_dir / "import_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Trusted R5 .pt file or run directory")
    parser.add_argument("--config", required=True, help="Original unedited R5 resolved_config.json")
    parser.add_argument("--model-dir", required=True, help="Original local base model snapshot")
    parser.add_argument("--data-dir", required=True, help="Original prepared dataset")
    parser.add_argument("--out", dest="output_dir", required=True, help="New directory outside all source inputs")
    args = parser.parse_args(argv)
    result = import_checkpoint(args.checkpoint, args.config, args.model_dir, args.data_dir, args.output_dir)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
