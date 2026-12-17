"""Evaluate a base model or verified LoRA checkpoint with the fixed prompt-cluster protocol."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.evaluation.evaluator import evaluate
from rb_diffusion_rl.experiment_setup import (
    add_common_arguments,
    check_only_report,
    load_inference_checkpoint,
    validate_dataset,
    resolve_input_paths,
    validate_evaluation_request,
)
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.runtime import (
    lock_out_dir,
    record_errors,
    record_invocation,
    set_random_seed,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(command="evaluate")
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", help="Trusted local LoRA checkpoint or run directory")
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument(
        "--sampler",
        choices=("own", "candidate", "state_only"),
        default="own",
        help="own uses the configured eval_samplers",
    )
    parser.add_argument("--diagnostic-seed", type=int, default=20261105)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--selection-lock", help="Required for sealed final-test evaluation")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_input_paths(args)
    grpo_config = Config.load(args.config, args.set)
    final_test = validate_evaluation_request(args, grpo_config)
    if args.check_only:
        eval_dataset = validate_dataset(
            args.data_dir, grpo_config, args.split, None if final_test else args.tasks
        )
        check_only_report(args, grpo_config, final_test)
        return
    set_random_seed(grpo_config.seed)
    output_dir = Path(args.output_dir)
    start = time.perf_counter()
    with lock_out_dir(output_dir), record_errors(output_dir):
        if (output_dir / "summary.json").exists():
            raise FileExistsError("Evaluation already exists; use a new output directory")
        eval_dataset = validate_dataset(
            args.data_dir, grpo_config, args.split, None if final_test else args.tasks
        )
        model = llada.load_model_and_tokenizer(args.model_dir, grpo_config)
        loaded = time.perf_counter()
        metadata = load_inference_checkpoint(args, model, grpo_config)
        samplers = grpo_config.eval_samplers if args.sampler == "own" else (args.sampler,)
        result = evaluate(
            model, eval_dataset, grpo_config, output_dir, grpo_config.reward_function, samplers, args.draws, args.diagnostic_seed
        )
        record_invocation(args, model, metadata, result, start, loaded)
        return result


if __name__ == "__main__":
    main()
