"""Read-only full-trajectory paired LoRA probes at EACH saved checkpoint.

Same checkpoint/state/actions/reward/LOO for both estimators; resumable by group.
C defaults to state_only, NOT candidate. Cross-sampler probes require explicit flag.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from rb_diffusion_rl.runtime import derive_seed, save_json, json_hash, save_torch
from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.training.policy_gradient import accumulate_grads
from rb_diffusion_rl.rollout import group_to_dict
from rb_diffusion_rl.rollout import generate_completions, sampler_diagnostics
from rb_diffusion_rl.diagnostics.statistics import paired, directional
from rb_diffusion_rl.training.checkpoint import lora_hash


def gram(X, Y):
    # Avoid NxP float64 copies on multi-million parameter LoRA probes.
    out = np.zeros((len(X), len(Y)), dtype=np.float64)
    for b in range(0, X.shape[1], 32768):
        out += X[:, b : b + 32768].double().numpy() @ Y[:, b : b + 32768].double().numpy().T
    return out


def probe(
    model,
    tasks,
    args,
    output_dir,
    metadata,
    groups=8,
    directions=8,
    bootstrap=2000,
    probe_seed=20261105,
    sampler="own",
    reward_function=None,
    resume=False,
):
    if groups < 2 or directions < 1:
        raise ValueError("Need >=2 groups and >=1 direction")
    sampler = args.sampler if sampler == "own" else sampler
    if sampler not in ("candidate", "state_only"):
        raise ValueError(sampler)
    reward_function = reward_function or args.reward_function
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    spec = {
        "metadata": metadata,
        "group_count": groups,
        "directions": directions,
        "bootstrap": bootstrap,
        "probe_seed": probe_seed,
        "sampler": sampler,
        "reward_function": reward_function,
        "task_ids": [t["id"] for t in tasks],
        "original_config": args.dict(),
        "algorithm_version": ALGORITHM_VERSION,
    }
    path = root / "probe_identity.json"
    if path.exists():
        if not resume:
            raise FileExistsError("Probe exists; use explicit --resume")
        if json.loads(path.read_text()) != json.loads(json.dumps(spec)):
            raise RuntimeError("Probe identity changed; new output directory required")
    else:
        save_json(path, spec)
    initial = lora_hash(model.lora_params)
    begin = time.perf_counter()
    summaries = []
    for ti, task in enumerate(tasks):
        d = root / f"task_{ti:03d}_{task['id'][:12]}"
        d.mkdir(exist_ok=True)
        for j in range(groups):
            f = d / f"group_{j:04d}.pt"
            if f.exists():
                continue
            g = generate_completions(
                model,
                task,
                args,
                derive_seed("r5-probe", probe_seed, task["id"], j),
                sampler,
                reward_function=reward_function,
            )
            vals = {}
            costs = {}
            for method in (
                ("order_only", "retained") if j % 2 == 0 else ("retained", "order_only")
            ):
                if model.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(model.device)
                v, c = accumulate_grads(model, [g], args, method, True)
                c["peak_allocated_bytes"] = (
                    torch.cuda.max_memory_allocated(model.device)
                    if model.device.type == "cuda"
                    else None
                )
                vals[method] = v
                costs[method] = c
            if lora_hash(model.lora_params) != initial:
                raise RuntimeError("Parameters changed during read-only probe")
            record = {
                "group_index": j,
                "identity": json_hash(spec),
                "gradients": vals,
                "costs": costs,
                "rollout": group_to_dict(g),
                "sampler_diagnostics": sampler_diagnostics(g, args),
            }
            save_torch(
                f, record
            )  # durable only after BOTH gradients; never re-use stale half-pair
            del vals, record, g
        records = [
            torch.load(d / f"group_{j:04d}.pt", map_location="cpu", weights_only=False)
            for j in range(groups)
        ]
        if any(z["identity"] != json_hash(spec) for z in records):
            raise RuntimeError("Wrong cached group identity")
        X = torch.stack([z["gradients"]["order_only"] for z in records])
        Y = torch.stack([z["gradients"]["retained"] for z in records])
        K, L, C = gram(X, X), gram(Y, Y), gram(X, Y)
        result = paired(K, L, C, bootstrap, probe_seed)
        result.update(
            task_id=task["id"],
            sampler=sampler,
            reward_function=reward_function,
            parameter_count=X.shape[1],
            costs=[z["costs"] for z in records],
            reward_nonzero_advantage_group_count=int(
                sum(bool(np.any(np.abs(z["rollout"]["advantages"]) > 1e-12)) for z in records)
            ),
        )
        rng = torch.Generator().manual_seed(derive_seed("r5-directions", probe_seed, task["id"]))
        ds = []
        for k in range(directions):
            v = (torch.randint(0, 2, (X.shape[1],), generator=rng) * 2 - 1).float() / np.sqrt(
                X.shape[1]
            )
            ds.append(
                directional(
                    (X @ v).numpy(), (Y @ v).numpy(), bootstrap, derive_seed(probe_seed, k)
                )
            )
        result["directions"] = ds
        result["scope"] = (
            "One fixed prompt/checkpoint; complete-trajectory RLOO group gradients. Intermediate states and sampled actions vary across groups."
        )
        save_json(d / "statistics.json", result)
        save_json(d / "rollouts.json", [z["rollout"] for z in records])
        np.savez_compressed(d / "grams.npz", order_only=K, retained=L, cross=C)
        summaries.append(result)
        del records, X, Y
    save_json(
        root / "summary.json",
        {
            "contexts": summaries,
            "diagnostic_seconds_this_invocation": time.perf_counter() - begin,
            "adapter_unchanged": lora_hash(model.lora_params) == initial,
            "warning": "Fresh diagnostic rollouts, no training update. Small-n bootstrap exploratory; no automatic success flag.",
        },
    )
    return {"completed": True, "context_count": len(summaries)}
