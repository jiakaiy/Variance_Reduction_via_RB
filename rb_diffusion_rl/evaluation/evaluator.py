"""Prompt-cluster evaluation and TRAIN-ONLY protocol screening."""

from __future__ import annotations
import json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rb_diffusion_rl.runtime import save_json, json_hash, derive_seed
from rb_diffusion_rl.rollout import group_to_dict
from rb_diffusion_rl.rollout import generate_completions, sampler_diagnostics
from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.training.checkpoint import lora_hash


class EvaluationInterrupted(RuntimeError):
    """A safe validation boundary was reached; committed rows can be resumed."""


def summarize_accuracy(rows, bootstrap=2000, seed=17):
    if not rows:
        raise ValueError("Empty evaluation")
    per = np.asarray([np.mean([a["correct"] for a in row["answers"]]) for row in rows])
    rng = np.random.default_rng(seed)
    ci = (
        np.quantile(
            [rng.choice(per, len(per), replace=True).mean() for _ in range(bootstrap)],
            [0.025, 0.975],
        ).tolist()
        if len(set(per)) > 1
        else None
    )
    answers = [a for row in rows for a in row["answers"]]
    difficulty = defaultdict(list)
    for row, score in zip(rows, per):
        difficulty[row.get("difficulty_proxy", "unspecified")].append(float(score))
    has_rloo = all(
        len(row["answers"]) >= 2 and len(row["advantages"]) == len(row["answers"])
        for row in rows
    )
    informative = [np.any(np.abs(row["advantages"]) > 1e-12) for row in rows]
    result = {
        "problem_count": len(rows),
        "answer_count": len(answers),
        "sampled_pass_at_1": float(per.mean()),
        "problem_bootstrap_ci95_descriptive": ci,
        "valid_answer_rate": float(np.mean([a["valid"] for a in answers])),
        "formatted_rate": float(np.mean([a["formatted"] for a in answers])),
        "mean_reward": float(np.mean([a["reward"] for a in answers])),
        "nonzero_advantage_group_rate": float(np.mean(informative)) if has_rloo else None,
        "difficulty_proxy_accuracy": {k: float(np.mean(v)) for k, v in difficulty.items()},
        "protocol": "mean accuracy of independent single draws per fixed prompt; NOT best-of-G/pass@G",
        "uncertainty_note": (
            "Prompt-cluster bootstrap; not independent answer-token inference; one seed does not establish generalization."
            if ci is not None else
            "All prompt scores identical; empirical bootstrap would be degenerate, NOT certainty about population accuracy."
        ),
        "failure_counts": dict(Counter(a.get("failure_reason") or "correct" for a in answers)),
        "correct_answer_count": sum(int(a["correct"]) for a in answers),
        "informative_groups": int(sum(informative)) if has_rloo else None,
    }
    if not has_rloo:
        result["advantage_statistics_note"] = (
            "Not applicable: single-answer evaluation has no leave-one-out baseline."
        )
    return result


def evaluate(
    model,
    eval_dataset,
    args,
    output_dir,
    reward_function,
    samplers=None,
    draws=None,
    seed=20261105,
    *,
    resume=False,
    checkpoint_identity=None,
    training_step=None,
    stop_requested=None,
    bootstrap=None,
):
    begin = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samplers = args.eval_samplers if samplers is None else samplers
    draws = args.num_eval_generations if draws is None else draws
    bootstrap = args.eval_bootstrap if bootstrap is None else bootstrap
    if not isinstance(draws, int) or isinstance(draws, bool) or draws < 1:
        raise ValueError("Evaluation draws must be a positive integer")
    if not eval_dataset or len({task["id"] for task in eval_dataset}) != len(eval_dataset):
        raise ValueError("Evaluation requires nonempty distinct task IDs")
    if (
        not samplers
        or len(set(samplers)) != len(samplers)
        or any(s not in ("candidate", "state_only") for s in samplers)
    ):
        raise ValueError("Unknown or repeated evaluation sampler")
    resumable = resume or checkpoint_identity is not None or training_step is not None or stop_requested is not None
    if resumable:
        # Training commits this step before validation. Standalone evaluations
        # have no such guarantee, so bind those rows to the actual adapter.
        adapter_sha256 = lora_hash(model.lora_params) if training_step is None else None
        spec = json_hash([
            ALGORITHM_VERSION, model.model_id, model.model_version, training_step,
            checkpoint_identity, adapter_sha256, eval_dataset, args.scientific_dict(),
            reward_function, samplers, draws, seed, bootstrap,
        ])
        identity_path = output_dir / "evaluation_identity.json"
        if identity_path.exists():
            if not resume:
                raise FileExistsError("Evaluation output exists; explicit resume required")
            if json.loads(identity_path.read_text()) != spec:
                raise RuntimeError("Evaluation checkpoint/panel/protocol identity mismatch")
        elif any(p.name != "evaluation_identity.json.tmp" for p in output_dir.iterdir()):
            raise FileExistsError("Evaluation output contains unverified files")
        else:
            save_json(identity_path, spec)
    summary_path = output_dir / "summary.json"
    if resumable and summary_path.exists():
        return json.loads(summary_path.read_text())
    report = {}
    for sampler in samplers:
        rows = []
        for index, task in enumerate(eval_dataset):
            dest = output_dir / "records" / sampler / f"problem_{index:04d}.json"
            if resumable and dest.exists():
                row = json.loads(dest.read_text())
            else:
                if stop_requested is not None and stop_requested():
                    raise EvaluationInterrupted("Validation paused at a saved question boundary")
                action_seed = derive_seed("r5-eval", seed, task["id"])
                group = generate_completions(model, task, args, action_seed, sampler, draws, reward_function)
                row = group_to_dict(group)
                row["sampler_diagnostics"] = sampler_diagnostics(group, args)
                if resumable:
                    save_json(dest, row)
            rows.append(row)
        report[sampler] = summarize_accuracy(rows, bootstrap, seed)
        save_json(output_dir / f"{sampler}_answers.json", rows)
    report["seconds"] = time.perf_counter() - begin
    save_json(summary_path, report)
    return report
