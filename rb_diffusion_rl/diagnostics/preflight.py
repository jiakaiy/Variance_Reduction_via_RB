from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import torch
from rb_diffusion_rl.data.datasets import load_split
from rb_diffusion_rl.runtime import file_hash, save_json, derive_seed, wait_for_gpu
from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.rollout import generate_completions
from rb_diffusion_rl.training.policy_gradient import accumulate_grads


def preflight(model, args, data_dir, output_dir, *, tasks=None):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = load_split(data_dir, "train") if tasks is None else tasks
    eval_tasks = load_split(data_dir, "validation", args.num_eval_tasks)
    if len(eval_tasks) != args.num_eval_tasks:
        raise ValueError(f"Need exactly {args.num_eval_tasks} validation questions; refusing silent shrink")
    # Full prompt-length audit belongs here, never in a training/resume startup.
    for split in (tasks, eval_tasks):
        for task in split:
            model.tokenize_prompt(task, args)
    task = tasks[0]
    start = time.perf_counter()
    tests = {}
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    # Worst configured prompt width, not a real scored mathematics example.
    original_prompt = model.tokenize_prompt

    def worst_prompt(t, active_cfg=None):
        prompt_ids = original_prompt(t, active_cfg)
        return (prompt_ids * ((args.max_prompt_length + len(prompt_ids) - 1) // len(prompt_ids)))[: args.max_prompt_length]

    model.tokenize_prompt = worst_prompt
    try:
        for sampler in ("candidate", "state_only"):
            g = generate_completions(model, task, args, derive_seed("hardware", args.seed), sampler, 2)
            actual = g.advantages.copy()
            g.advantages = np.array(
                [1.0, -1.0]
            )  # hardware-only test coefficient, NOT reward evidence
            for method in ("order_only", "retained"):
                _, cost = accumulate_grads(model, [g], args, method)
                tests[sampler + "_" + method] = cost
            g.advantages = actual
        wait_for_gpu(model.device)
        report = {
            "passed": True,
            "algorithm_version": ALGORITHM_VERSION,
            "config": args.scientific_dict(),
            "base_model": model.model_id,
            "dataset_manifest_sha256": file_hash(Path(data_dir) / "manifest.json"),
            "training_prompts_checked": len(tasks),
            "validation_prompts_checked": args.num_eval_tasks,
            "synthetic_test_coefficients_used": True,
            "not_an_initial_accuracy_result": True,
            "max_prompt_length_tested": args.max_prompt_length,
            "max_completion_length_tested": args.max_completion_length,
            "device": str(model.device),
            "gpu": (
                torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "CPU_TEST_ONLY"
            ),
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "capability": (
                list(torch.cuda.get_device_capability(model.device))
                if model.device.type == "cuda"
                else None
            ),
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(model.device) if model.device.type == "cuda" else 0
            ),
            "peak_reserved_bytes": (
                torch.cuda.max_memory_reserved(model.device) if model.device.type == "cuda" else 0
            ),
            "seconds": time.perf_counter() - start,
            "tests": tests,
            "lora_target_modules": model.target_modules,
            "lora_parameter_count": sum(p.numel() for _, p in model.lora_params),
        }
        save_json(root / "hardware.json", report)
        return report
    except Exception as e:
        save_json(
            root / "hardware.json",
            {"passed": False, "error": repr(e), "seconds": time.perf_counter() - start},
        )
        raise
    finally:
        model.tokenize_prompt = original_prompt
        for _, p in model.lora_params:
            p.grad = None
