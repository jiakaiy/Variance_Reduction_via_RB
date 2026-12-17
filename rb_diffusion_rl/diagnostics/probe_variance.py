"""Measure paired full-trajectory gradient variance at a verified frozen checkpoint."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.diagnostics.gradient_variance import probe
from rb_diffusion_rl.experiment_setup import (
    add_common_arguments,
    check_only_report,
    load_inference_checkpoint,
    validate_dataset,
    resolve_input_paths,
    validate_probe_request,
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
    parser.set_defaults(command="probe")
    add_common_arguments(parser)
    parser.add_argument(
        "--checkpoint", help="Required trusted frozen LoRA checkpoint or run directory"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed probe rows under the same identity"
    )
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--diagnostic-seed", type=int, default=20261105)
    parser.add_argument("--sampler", choices=("own", "candidate", "state_only"), default="own")
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_input_paths(args)
    grpo_config = Config.load(args.config, args.set)
    validate_probe_request(args, grpo_config)
    if args.check_only:
        tasks = validate_dataset(args.data_dir, grpo_config, args.split, args.tasks)
        check_only_report(args, grpo_config)
        return
    set_random_seed(grpo_config.seed)
    output_dir = Path(args.output_dir)
    start = time.perf_counter()
    with lock_out_dir(output_dir), record_errors(output_dir):
        tasks = validate_dataset(args.data_dir, grpo_config, args.split, args.tasks)
        model = llada.load_model_and_tokenizer(args.model_dir, grpo_config)
        loaded = time.perf_counter()
        metadata = load_inference_checkpoint(args, model, grpo_config)
        result = probe(
            model,
            tasks,
            grpo_config,
            output_dir,
            metadata,
            args.groups,
            args.directions,
            args.bootstrap,
            args.diagnostic_seed,
            args.sampler,
            grpo_config.reward_function,
            args.resume,
        )
        record_invocation(args, model, metadata, result, start, loaded)
        return result


if __name__ == "__main__":
    main()
