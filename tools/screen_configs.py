"""Screen predeclared decoding configurations on the training split only."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import signal
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.evaluation.screening import SCREEN_SETTINGS, screen
from rb_diffusion_rl.experiment_setup import (
    add_common_arguments,
    check_only_report,
    load_inference_checkpoint,
    validate_dataset,
    resolve_input_paths,
    validate_screen_request,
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
    parser.set_defaults(command="screen")
    add_common_arguments(parser)
    parser.add_argument(
        "--checkpoint", help="Optional verified LoRA checkpoint; otherwise screen the common base"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument(
        "--settings", nargs="+", choices=SCREEN_SETTINGS, default=["r4_128_b16_t09"]
    )
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--greedy-control", action="store_true")
    parser.add_argument("--sampler", choices=("own", "candidate", "state_only"), default="own")
    parser.add_argument("--diagnostic-seed", type=int, default=20261105)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="train",
        help="Only train is allowed; validation/test screening is rejected",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_input_paths(args)
    grpo_config = Config.load(args.config, args.set)
    validate_screen_request(args, grpo_config)
    if args.check_only:
        tasks = validate_dataset(args.data_dir, grpo_config, "train", args.tasks)
        check_only_report(args, grpo_config)
        return
    set_random_seed(grpo_config.seed)
    output_dir = Path(args.output_dir)
    start = time.perf_counter()
    with lock_out_dir(output_dir), record_errors(output_dir):
        tasks = validate_dataset(args.data_dir, grpo_config, "train", args.tasks)
        model = llada.load_model_and_tokenizer(args.model_dir, grpo_config)
        loaded = time.perf_counter()
        metadata = load_inference_checkpoint(args, model, grpo_config)
        samplers = grpo_config.eval_samplers if args.sampler == "own" else (args.sampler,)
        handlers = {}

        def interrupted(*_):
            raise KeyboardInterrupt("Preemption: completed screen rows are durable; rerun --resume")

        try:
            for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGTERM)):
                if sig not in handlers:
                    handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, interrupted)
            result = screen(
                model,
                tasks,
                grpo_config,
                output_dir,
                args.settings,
                samplers,
                args.draws,
                args.diagnostic_seed,
                args.resume,
                args.greedy_control,
            )
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        record_invocation(args, model, metadata, result, start, loaded)
        return result


if __name__ == "__main__":
    main()
