#!/usr/bin/env python3
"""Collect completed runs without changing their prompt-level statistical units.

Never merges differently configured protocols, chooses duplicate seeds, or calls one seed a
multi-seed confidence interval. No model or checkpoint tensors are loaded.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rb_diffusion_rl.config import Config
from rb_diffusion_rl.runtime import json_hash


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def jsonl(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if path.is_file()
        else []
    )


def metadata(root, args):
    saved = read_json(root / "identity.json", {})
    scientific = args.scientific_dict()
    for key in ("arm", "seed", "reward_function"):
        del scientific[key]  # These are explicit comparison axes below.
    # Missing identity must not make unrelated model/data runs appear matched.
    missing = "missing_identity:" + str(root)
    model = saved.get("base_model", missing)
    dataset = saved.get("dataset", missing)
    algorithm = saved.get("algorithm_version", missing)
    fingerprint = json_hash(
        {
            "config": scientific,
            "base_model": model,
            "dataset": dataset,
            "algorithm_version": algorithm,
        }
    )
    return {
        "reward_function": args.reward_function,
        "prompt_template": args.prompt_template,
        "algorithm_version": algorithm,
        "protocol_fingerprint": fingerprint,
        "base_model": model,
        "dataset_manifest_sha256": dataset,
    }


def prompt_scores(run, sampler):
    global_step = run["global_step"]
    if type(global_step) is not int or global_step < 0:
        raise ValueError("Completed update must be a nonnegative integer")
    path = Path(run["run"]) / "evaluation" / f"update_{global_step:04d}" / (sampler + "_answers.json")
    if not path.is_file():
        return None
    rows = read_json(path)
    if not rows:
        raise ValueError("Empty final evaluation: " + str(path))
    scores = {}
    for row in rows:
        if row["task_id"] in scores:
            raise ValueError("Duplicate prompt ID in final evaluation: " + str(path))
        if not row["answers"]:
            raise ValueError("Empty answer group: " + str(path))
        scores[row["task_id"]] = float(np.mean([answer["correct"] for answer in row["answers"]]))
    return scores


def collect(runs_root, bootstrap=2000):
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    rows, train_curves, validation_curves = [], [], []
    conditions = defaultdict(dict)
    for path in sorted(Path(runs_root).rglob("completed.json")):
        root = path.parent.resolve()
        completed = read_json(path)
        if not completed.get("completed"):
            continue
        args = Config.load(root / "resolved_config.json")
        meta = metadata(root, args)
        mode = args.mode
        budget = args.max_steps if mode == "steps" else args.time_budget_seconds
        context = {
            "dataset": args.dataset,
            "arm": args.arm,
            "seed": args.seed,
            "mode": mode,
            "budget": budget,
            **meta,
            "run": str(root),
        }
        for sampler in ("candidate", "state_only"):
            summary = completed["final_validation"].get(sampler)
            if summary is None:
                continue
            condition = (
                args.dataset,
                args.reward_function,
                mode,
                budget,
                sampler,
                meta["protocol_fingerprint"],
            )
            key = (args.seed, args.arm)
            if key in conditions[condition]:
                raise ValueError(
                    "Duplicate seed/method/condition; choose a run root without duplicates: "
                    + str(root)
                )
            row = {
                **context,
                "evaluation_sampler": sampler,
                "pass_at_1": summary["sampled_pass_at_1"],
                "global_step": completed["global_step"],
                "training_seconds": completed["training_seconds"],
                "world_size": completed.get("world_size", 1),
                "allocated_gpu_hours": completed.get("allocated_gpu_hours"),
                "gpu_hours_training_only_if_one_gpu": completed["training_seconds"] / 3600,
                "strict_time_match": completed.get("strict_time_match_within_5pct"),
            }
            rows.append(row)
            conditions[condition][key] = row
        for row in jsonl(root / "logs" / "updates.jsonl"):
            metrics = row.get("metrics", row.get("cost", {}))
            train_curves.append(
                {
                    **context,
                    "global_step": row["global_step"],
                    **{
                        k: row.get(k)
                        for k in (
                            "training_seconds",
                            "seconds",
                            "reward",
                            "accuracy",
                            "rollout_count",
                            "nonzero_advantage_group_rate",
                            "rollout_seconds",
                            "topk_eligible_positions",
                            "topk_nonzero_gap_fraction",
                            "topk_zero_gap_fraction",
                            "lora_A_norm",
                            "lora_B_norm",
                        )
                    },
                    **{
                        "cost_" + k: v for k, v in metrics.items() if isinstance(v, (int, float, bool))
                    },
                }
            )
        for row in jsonl(root / "logs" / "learning_curves.jsonl"):
            for sampler in ("candidate", "state_only"):
                summary = row["report"].get(sampler)
                if summary is not None:
                    validation_curves.append(
                        {
                            **context,
                            "global_step": row["global_step"],
                            "training_seconds": row["seconds"],
                            "evaluation_sampler": sampler,
                            **{
                                k: v
                                for k, v in summary.items()
                                if isinstance(v, (int, float, bool))
                            },
                        }
                    )

    by_arm, pairs = [], []
    for condition, grid in sorted(conditions.items()):
        for arm in sorted({arm for _, arm in grid}):
            values = [row["pass_at_1"] for (_, a), row in grid.items() if a == arm]
            by_arm.append(
                {
                    "condition": condition,
                    "arm": arm,
                    "seed_count": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                }
            )
        for left, right in (("A", "B"), ("B", "C")):
            seeds = sorted({seed for seed, arm in grid if arm in (left, right)})
            if not seeds:
                continue
            pair = {
                "condition": condition,
                "contrast": right + "-" + left,
                "seeds": seeds,
                "paired_seed_question_bootstrap_95_descriptive": None,
                "warning": "C is a different sampling policy. Few-seed intervals are exploratory, not evidence of general superiority.",
            }
            missing = [
                seed for seed in seeds if (seed, left) not in grid or (seed, right) not in grid
            ]
            if missing:
                pairs.append({**pair, "status": "incomplete_seed_grid", "missing": missing})
                continue
            differences, ids0 = [], None
            for seed in seeds:
                x = prompt_scores(grid[(seed, left)], condition[4])
                y = prompt_scores(grid[(seed, right)], condition[4])
                if x is None or y is None:
                    break
                if set(x) != set(y):
                    raise ValueError("Unmatched final evaluation prompt IDs between methods")
                ids = sorted(x)
                if ids0 is not None and ids != ids0:
                    raise ValueError("Different final evaluation prompt IDs across seeds")
                ids0 = ids
                differences.append([y[i] - x[i] for i in ids])
            if len(differences) != len(seeds):
                pairs.append({**pair, "status": "missing_final_answer_files"})
                continue
            matrix = np.asarray(differences)
            pair.update(mean_difference=float(matrix.mean()), questions=len(ids0), status="matched")
            if len(seeds) < 2:
                pair["uncertainty_status"] = "one_seed_no_across_seed_interval"
            elif len(ids0) < 2 or np.ptp(matrix) == 0:
                pair["uncertainty_status"] = "degenerate_resampling_interval_withheld"
            else:
                # Same paired seed/prompt bootstrap as the original analyzer.
                rng = np.random.default_rng(33)
                boot = []
                for _ in range(bootstrap):
                    ss = rng.integers(len(seeds), size=len(seeds))
                    pp = rng.integers(len(ids0), size=len(ids0))
                    boot.append(matrix[np.ix_(ss, pp)].mean())
                pair["paired_seed_question_bootstrap_95_descriptive"] = np.quantile(
                    boot, [0.025, 0.975]
                ).tolist()
                pair["uncertainty_status"] = "descriptive_paired_seed_prompt_bootstrap"
            pairs.append(pair)
    return {
        "runs": rows,
        "by_arm": by_arm,
        "paired_comparisons": pairs,
        "training_curves": train_curves,
        "validation_curves": validation_curves,
        "notes": [
            "Only completed runs are collected; no model or result file is changed.",
            "Matching retains algorithm version, model/data identity, quadrature settings, validation cadence and every other scientific configuration field.",
            "The resolved reward_function is the only reward choice; AGRPO-style is a reward, not a GRPO optimizer.",
            "Allocated GPU-hours assume one GPU per rank throughout training, excluding setup and queue time. Older runs default to one rank.",
            "No cross-seed confidence interval is emitted for one seed.",
        ],
    }


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        if keys:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    report = collect(args.runs_root, args.bootstrap)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key in ("runs", "training_curves", "validation_curves"):
        write_csv(output_dir / (key + ".csv"), report[key])
    print(output_dir / "summary.json")


if __name__ == "__main__":
    main()
