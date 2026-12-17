"""Preflight: verify local inputs and stress-test model forward/backward and quadrature.

Uses the configured worst prompt width and both sampling policies/estimators.
The synthetic test advantages check computation; they are not accuracy evidence.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.diagnostics.preflight import preflight
from rb_diffusion_rl.experiment_setup import (
    add_common_arguments,
    check_only_report,
    resolve_input_paths,
    validate_local_inputs,
    validate_dataset,
)
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.runtime import (
    lock_out_dir,
    record_errors,
    record_invocation,
    set_random_seed,
)
from rb_diffusion_rl.training.checkpoint import lora_hash


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(command="preflight")
    add_common_arguments(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_input_paths(args)
    grpo_config = Config.load(args.config, args.set)
    validate_local_inputs(args)
    if args.check_only:
        validate_dataset(args.data_dir, grpo_config)
        check_only_report(args, grpo_config)
        return
    set_random_seed(grpo_config.seed)
    output_dir = Path(args.output_dir)
    start = time.perf_counter()
    with lock_out_dir(output_dir), record_errors(output_dir):
        tasks = validate_dataset(args.data_dir, grpo_config)
        model = llada.load_model_and_tokenizer(args.model_dir, grpo_config)
        loaded = time.perf_counter()
        metadata = {
            "base_model": model.model_id,
            "adapter_sha256": lora_hash(model.lora_params),
            "checkpoint": None,
        }
        result = preflight(
            model, grpo_config, args.data_dir, output_dir, tasks=tasks
        )
        record_invocation(args, model, metadata, result, start, loaded)
        return result


if __name__ == "__main__":
    main()
