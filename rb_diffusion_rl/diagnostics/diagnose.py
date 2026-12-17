"""Frozen-checkpoint repetition, variance attribution, gradient MSE, and reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_split
from rb_diffusion_rl.experiment_setup import resolve_input_paths
from rb_diffusion_rl.runtime import lock_out_dir, file_hash, json_hash, set_random_seed


def parser():
    parser = argparse.ArgumentParser(
        description="Frozen-checkpoint repetition, variance attribution and cost diagnostics"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def model_options(command, required=True):
        command.add_argument(
            "--config", required=required, help="Original training resolved_config.json"
        )
        command.add_argument("--model-dir", required=required)
        command.add_argument(
            "--data-dir",
            required=required,
            help="Prepared data; diagnostic prompts come ONLY from train",
        )
        command.add_argument(
            "--checkpoint",
            required=required,
            help="Trusted frozen checkpoint; never optimizer resume",
        )

    def output_options(command):
        command.add_argument(
            "--out", dest="output_dir", required=True, help="New diagnostic directory, distinct from training output"
        )
        command.add_argument("--resume", action="store_true")
        command.add_argument(
            "--check-only",
            action="store_true",
            help="Validate inputs without model loading or computation",
        )
        command.add_argument("--seed", type=int, default=20261128)

    capture = sub.add_parser(
        "capture", help="Cache predeclared denoising states using the unchanged sampler"
    )
    model_options(capture)
    output_options(capture)
    capture.add_argument(
        "--initial-only",
        action="store_true",
        help="Low-cost first pass: one full-length initial-state forward per train prompt; no complete rollouts",
    )
    capture.add_argument("--tasks", type=int, default=2)
    capture.add_argument("--groups-per-task", type=int, default=1)
    capture.add_argument(
        "--blocks", type=int, nargs="+", help="Zero-based block indices; default first/middle/last"
    )
    capture.add_argument(
        "--active-counts", type=int, nargs="+", help="Default early/middle/final active counts"
    )
    capture.add_argument(
        "--trajectories",
        type=int,
        nargs="+",
        default=[0],
        help="Predeclared trajectory indices within each group",
    )

    local = sub.add_parser(
        "local", help="CPU collisions and paired state scores; optional full LoRA VJPs"
    )
    output_options(local)
    model_options(local, required=False)
    local.add_argument("--cache", required=True, help="Completed capture/states.pt")
    local.add_argument("--space", choices=("logit", "lora"), default="logit")
    local.add_argument(
        "--state-indices",
        type=int,
        nargs="+",
        help="Predeclare a small subset, e.g. for expensive LoRA VJPs",
    )
    local.add_argument("--action-draws", type=int, default=4096)
    local.add_argument("--score-draws", type=int, default=32)
    local.add_argument("--bootstrap", type=int, default=1000)
    local.add_argument(
        "--mean-check", action="store_true", help="Optional mean-matching implementation check"
    )

    efficiency = sub.add_parser(
        "efficiency", help="Full RLOO LoRA gradients, independent reference and measured costs"
    )
    model_options(efficiency)
    output_options(efficiency)
    efficiency.add_argument(
        "--tasks", type=int, default=2, help="Hash-selected train-prompt pool; uniform target"
    )
    efficiency.add_argument(
        "--groups", type=int, default=8, help="Complete paired groups per production replicate"
    )
    efficiency.add_argument("--pilot-groups", type=int, default=2)
    efficiency.add_argument("--reference-groups", type=int, default=4)
    efficiency.add_argument("--replicates", type=int, default=4)
    efficiency.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        help="Seconds; omitted means targets selected from independent pilot",
    )
    efficiency.add_argument("--bootstrap", type=int, default=1000)
    efficiency.add_argument("--mean-check", action="store_true")
    efficiency.add_argument(
        "--pilot-only",
        action="store_true",
        help="Measure costs and save plan; no reference/production yet",
    )
    report = sub.add_parser(
        "report", help="Readable CSV tables and optional plots; no model loading"
    )
    report.add_argument("--local-dir", help="Completed local diagnostic directory")
    report.add_argument("--efficiency-dir", help="Completed efficiency diagnostic directory")
    report.add_argument("--out", dest="output_dir", required=True, help="New report directory")
    report.add_argument(
        "--plots", action="store_true", help="Optional PNG/SVG plots (matplotlib required)"
    )
    return parser


def _paths(args):
    resolve_input_paths(args)
    for key in ("cache", "local_dir", "efficiency_dir"):
        value = getattr(args, key, None)
        if value:
            setattr(args, key, str(Path(value).expanduser().resolve()))
    output_dir = Path(args.output_dir)
    if getattr(args, "checkpoint", None) and output_dir == Path(args.checkpoint).parent:
        raise ValueError("Diagnostic output must differ from the training checkpoint directory")
    if (output_dir / "checkpoints/latest.pt").exists():
        raise ValueError(
            "Output appears to be a training run; choose a fresh diagnostics subdirectory"
        )


def _load_model(args, grpo_config):
    from rb_diffusion_rl.models.llada import load_model_and_tokenizer
    from rb_diffusion_rl.training.checkpoint import load_trained_lora

    model = load_model_and_tokenizer(args.model_dir, grpo_config)
    _, metadata = load_trained_lora(args.checkpoint, model, grpo_config, args.data_dir)
    metadata.update(
        base_model=model.model_id,
        dataset_manifest_sha256=file_hash(Path(args.data_dir) / "manifest.json"),
        evaluation_prompt=grpo_config.prompt_template,
        evaluation_reward=grpo_config.reward_function,
        resolved_skip_all_zero_backward=grpo_config.skip_all_zero_backward,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
    )
    return model, metadata


def _check_model_paths(args):
    if not all((args.config, args.model_dir, args.data_dir, args.checkpoint)):
        raise ValueError("Need original --config --model-dir --data-dir --checkpoint")
    for value in (args.config, args.checkpoint, str(Path(args.data_dir) / "manifest.json")):
        if not Path(value).is_file():
            raise FileNotFoundError(value)
    if not Path(args.model_dir).is_dir():
        raise FileNotFoundError(args.model_dir)


def main(argv=None):
    args = parser().parse_args(argv)
    _paths(args)
    if args.command == "report":
        from rb_diffusion_rl.diagnostics.reporting import make_report

        with lock_out_dir(args.output_dir):
            result = make_report(args.output_dir, args.local_dir, args.efficiency_dir, args.plots)
        print(json.dumps(result, indent=2, allow_nan=False))
        return result

    cache = None
    tasks = None
    if args.command == "local":
        from rb_diffusion_rl.diagnostics.state_capture import load_cache

        cache = load_cache(args.cache)
        grpo_config = Config(**cache["identity"]["config"]).validate()
        if args.state_indices is not None:
            if len(set(args.state_indices)) != len(args.state_indices) or any(
                i < 0 or i >= len(cache["states"]) for i in args.state_indices
            ):
                raise ValueError("Invalid or repeated --state-indices")
            cache["states"] = [cache["states"][i] for i in args.state_indices]
        if args.space == "lora":
            _check_model_paths(args)
            loaded_cfg = Config.load(args.config)
            # Capture stores JSON lists. Config.load restores tuples. Compare as in resume_key.
            if json_hash(loaded_cfg.scientific_dict()) != json_hash(grpo_config.scientific_dict()):
                raise RuntimeError("Model configuration differs from cached state configuration")
        elif any((args.config, args.model_dir, args.data_dir, args.checkpoint)):
            raise ValueError("Logit-space analysis uses only the frozen cache; omit model arguments")
    else:
        _check_model_paths(args)
        grpo_config = Config.load(args.config)
        tasks = load_split(args.data_dir, "train")
        if not tasks or any(task["dataset"] != grpo_config.dataset for task in tasks):
            raise ValueError("Prepared training data must match the configuration")
    if args.check_only:
        result = {
            "checked": True,
            "model_loaded": False,
            "command": args.command,
            "out": args.output_dir,
            "state_count": len(cache["states"]) if cache else None,
            "checks": "Required input paths, configuration and cache. Design bounds and model compatibility are checked when executing the diagnostic.",
        }
        print(json.dumps(result, indent=2))
        return result

    set_random_seed(args.seed)
    with lock_out_dir(args.output_dir):
        model = metadata = None
        if args.command != "local" or args.space == "lora":
            model, metadata = _load_model(args, grpo_config)
            if cache is not None:
                expected = cache["identity"]["metadata"]
                for key in ("checkpoint_sha256", "adapter_sha256", "base_model"):
                    if metadata.get(key) != expected.get(key):
                        raise RuntimeError(f"LoRA VJP checkpoint/cache mismatch: {key}")
        if args.command == "capture":
            from rb_diffusion_rl.diagnostics.state_capture import capture_states

            result = capture_states(
                model, tasks, grpo_config, args.output_dir, metadata,
                task_count=args.tasks,
                groups_per_task=args.groups_per_task,
                blocks=args.blocks,
                active_counts=args.active_counts,
                trajectory_indices=args.trajectories,
                seed=args.seed,
                resume=args.resume,
                initial_only=args.initial_only,
            )
        elif args.command == "local":
            from rb_diffusion_rl.diagnostics.local_variance import run_local

            result = run_local(
                cache, grpo_config, args.output_dir,
                action_draws=args.action_draws,
                score_draws=args.score_draws,
                seed=args.seed,
                bootstrap=args.bootstrap,
                model=model,
                space=args.space,
                mean_check=args.mean_check,
                resume=args.resume,
            )
        else:
            from rb_diffusion_rl.diagnostics.state_capture import select_tasks
            from rb_diffusion_rl.diagnostics.gradient_efficiency import run_efficiency

            chosen = select_tasks(tasks, args.tasks, args.seed)
            result = run_efficiency(
                model, chosen, grpo_config, args.output_dir, metadata,
                groups=args.groups,
                pilot_groups=args.pilot_groups,
                reference_groups=args.reference_groups,
                budgets=args.budgets,
                replicates=args.replicates,
                seed=args.seed,
                bootstrap=args.bootstrap,
                mean_check=args.mean_check,
                resume=args.resume,
                pilot_only=args.pilot_only,
            )
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
