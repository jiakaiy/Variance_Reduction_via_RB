"""Train-only configuration screens with unchanged rewards and an optional greedy control."""

from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
from rb_diffusion_rl.runtime import save_json, json_hash, derive_seed
from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.rollout import (
    group_to_dict,
    generate_completions,
    rescore_group,
    sampler_diagnostics,
    generate_greedy,
)
from rb_diffusion_rl.evaluation.evaluator import summarize_accuracy


# Changes are adjacent, one factor at a time (temperature .5 compared against .7/.9).
SCREEN_SETTINGS = {
    "r4_128_b16_t09": dict(
        max_completion_length=128, block_length=16, temperature=0.9, prompt_template="original_r4"
    ),
    "length256_b16_t09": dict(
        max_completion_length=256, block_length=16, temperature=0.9, prompt_template="original_r4"
    ),
    "length256_b32_t09": dict(
        max_completion_length=256, block_length=32, temperature=0.9, prompt_template="original_r4"
    ),
    "reasoning256_b32_t09": dict(
        max_completion_length=256, block_length=32, temperature=0.9, prompt_template="agrpo_adapted"
    ),
    "reasoning256_b32_t07": dict(
        max_completion_length=256, block_length=32, temperature=0.7, prompt_template="agrpo_adapted"
    ),
    "reasoning256_b32_t05": dict(
        max_completion_length=256, block_length=32, temperature=0.5, prompt_template="agrpo_adapted"
    ),
    "reasoning512_b32_t07": dict(
        max_completion_length=512, block_length=32, temperature=0.7, prompt_template="agrpo_adapted"
    ),
}


def screen_config(args, name):
    if name not in SCREEN_SETTINGS:
        raise ValueError(name)
    return replace(args, **SCREEN_SETTINGS[name]).validate()


def screen(
    model,
    tasks,
    args,
    output_dir,
    setting_names,
    samplers=None,
    draws=8,
    seed=20261105,
    resume=False,
    greedy=False,
):
    if draws < 2:
        raise ValueError("Use >=2 stochastic draws for reward-group diagnostics")
    samplers = args.eval_samplers if samplers is None else samplers
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    spec = {
        "task_ids": [t["id"] for t in tasks],
        "base_config": args.dict(),
        "profiles": list(setting_names),
        "samplers": list(samplers),
        "draws": draws,
        "seed": seed,
        "model": model.model_id,
        "adapter_sha256": lora_hash(model.lora_params),
        "algorithm_version": ALGORITHM_VERSION,
        "greedy_eval": greedy,
    }
    p = root / "screen_identity.json"
    if p.exists():
        if not resume:
            raise FileExistsError("Screen output exists; --resume required")
        if json.loads(p.read_text()) != json.loads(json.dumps(spec)):
            raise RuntimeError("Screen identity changed")
    else:
        save_json(p, spec)
    summary = {}
    for name in setting_names:
        pcfg = screen_config(args, name)
        per_setting = {}
        targets = list(samplers) + (["greedy_confidence_eval_only"] if greedy else [])
        for sampler in targets:
            rows_by_reward = {}
            times = []
            for index, task in enumerate(tasks):
                dest = root / name / sampler / f"problem_{index:04d}.json"
                if dest.exists():
                    saved = json.loads(dest.read_text())
                else:
                    if sampler == "greedy_confidence_eval_only":
                        g = generate_greedy(model, task, pcfg, 1)
                        rows = {"outcome": group_to_dict(g)}
                        diag = {
                            "meaning": "one deterministic greedy output per question; not 8 independent identical draws"
                        }
                    else:
                        g = generate_completions(
                            model,
                            task,
                            pcfg,
                            derive_seed("r5-screen", seed, task["id"]),
                            sampler,
                            draws,
                            "outcome",
                        )
                        rows = rescore_group(g, pcfg)
                        diag = sampler_diagnostics(g, pcfg)
                    saved = {
                        "identity": json_hash(spec),
                        "task": task,
                        "prompt_tokens": len(model.tokenize_prompt(task, pcfg)),
                        "rows": rows,
                        "sampler_diagnostics": diag,
                        "generation_seconds": g.seconds,
                    }
                    save_json(dest, saved)
                if saved["identity"] != json_hash(spec):
                    raise RuntimeError("Wrong cached screen row")
                times.append(saved["generation_seconds"])
                for key, value in saved["rows"].items():
                    rows_by_reward.setdefault(key, []).append(value)
            reports = {
                key: summarize_accuracy(value, pcfg.eval_bootstrap, seed)
                for key, value in rows_by_reward.items()
            }
            per_setting[sampler] = {"scores": reports, "generation_seconds": sum(times)}
        summary[name] = per_setting
        save_json(root / "summary.json", summary)
    save_json(
        root / "interpretation.json",
        {
            "split": "train-only fixed panel",
            "no_optimizer_steps": True,
            "purpose": "Select/freeze settings BEFORE validation/test comparison, not claim method efficacy.",
            "bounds": "candidate/state-only keep positive token/selection temperature; greedy control is eval-only; top-64 differs from full-vocab literature.",
        },
    )
    return summary
