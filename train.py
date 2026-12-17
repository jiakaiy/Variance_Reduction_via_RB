"""Train one on-policy A/B/C experiment. Start reading the training code here."""

from __future__ import annotations
import argparse
import os
from contextlib import ExitStack
from pathlib import Path
import time

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_training_data
from rb_diffusion_rl.experiment_setup import (
    add_common_arguments,
    check_only_report,
    resolve_input_paths,
    validate_local_inputs,
)
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.runtime import (
    distributed_training,
    lock_out_dir,
    record_errors,
    record_invocation,
    set_random_seed,
)
from rb_diffusion_rl.training import trainer
from rb_diffusion_rl.training.checkpoint import check_out_dir


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(command="train")
    add_common_arguments(parser)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume this run under the same scientific identity; max_steps may increase",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_input_paths(args)
    grpo_config = Config.load(args.config, args.set)
    if grpo_config.prompts_per_update != 1:
        raise ValueError("This training protocol requires prompts_per_update=1 globally")
    if args.check_only:
        if int(os.environ.get("RANK", "0")) != 0:
            return
        validate_local_inputs(args)
        check_out_dir(args.output_dir, grpo_config, args.resume)
        load_training_data(args.data_dir, grpo_config)
        check_only_report(args, grpo_config)
        return

    output_dir = Path(args.output_dir)
    start = time.perf_counter()
    with distributed_training() as main_process, ExitStack() as stack:
        if main_process:
            stack.enter_context(lock_out_dir(output_dir))
            stack.enter_context(record_errors(output_dir / "logs"))
        set_random_seed(grpo_config.seed)
        train_tasks, eval_tasks = load_training_data(args.data_dir, grpo_config)

        model = llada.load_model_and_tokenizer(args.model_dir, grpo_config)
        loaded = time.perf_counter()

        result = trainer.train(
            model,
            grpo_config,
            train_tasks,
            eval_tasks,
            args.data_dir,
            output_dir,
            resume=args.resume,
        )

        if main_process:
            metadata = {"base_model": model.model_id}
            record_invocation(args, model, metadata, result, start, loaded)
        return result


if __name__ == "__main__":
    main()
