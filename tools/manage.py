#!/usr/bin/env python3
"""Preparation and bookkeeping; never starts a GPU job automatically."""

from __future__ import annotations
import argparse
import json
from itertools import product
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rb_diffusion_rl.runtime import save_json, lock_out_dir, file_hash, json_hash, atomic_write
from rb_diffusion_rl.models.llada import MODEL_ID
from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import get_questions, load_split
from rb_diffusion_rl.rewards.scoring import REWARD_FUNCTIONS
from rb_diffusion_rl.training.checkpoint import out_paths, find_checkpoint


def config_args(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p0 = sub.add_parser("prepare-data")
    p0.add_argument("--dataset", choices=("countdown", "gsm8k"), required=True)
    p0.add_argument("--out", dest="output_dir", required=True)
    p0 = sub.add_parser("check-data")
    p0.add_argument("--data-dir", required=True)
    for name in ("download-model", "fingerprint-model"):
        p0 = sub.add_parser(name)
        p0.add_argument("--model-dir", required=True)
        p0.add_argument("--expected-sha256", help="Require the trusted aggregate model digest")
        p0.add_argument("--write-id", action="store_true", help="Record model.sha256 on success")
    p0 = sub.add_parser("freeze-selection")
    p0.add_argument("--data-dir", required=True)
    p0.add_argument("--checkpoints", nargs="+", required=True)
    p0.add_argument("--selection-rule", required=True)
    p0.add_argument("--out", required=True)
    p0 = sub.add_parser("make-plan")
    config_args(p0)
    p0.add_argument("--model-dir", required=True)
    p0.add_argument("--data-dir", required=True)
    p0.add_argument("--run-root", required=True)
    p0.add_argument("--arms", nargs="+", choices=("A", "B", "C"), default=["A", "B"])
    p0.add_argument(
        "--rewards",
        nargs="+",
        choices=REWARD_FUNCTIONS,
        default=["outcome", "r4_shaped", "agrpo_style_safe"],
    )
    p0.add_argument("--seeds", nargs="+", type=int)
    p0.add_argument("--out", required=True)
    p0 = sub.add_parser("run-plan")
    p0.add_argument("--plan", required=True)
    p0.add_argument("--index", type=int, default=0)
    p0.add_argument("--resume", action="store_true")
    p0.add_argument("--check-only", action="store_true")
    p0 = sub.add_parser("package")
    p0.add_argument("--run-dir", required=True)
    p0.add_argument("--out", required=True)
    p0 = sub.add_parser(
        "tracking-check",
        help="Read-only authenticated W&B connection/project check; no run created",
    )
    config_args(p0)
    p0 = sub.add_parser("status", help="Read-only checkpoint, evaluation and accounting status")
    p0.add_argument("--run-dir", required=True)
    return parser


def write_new(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    save_json(path, value)


def package(run_dir, output):
    root, output = Path(run_dir).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output.exists():
        raise FileExistsError(output)
    if root == output or root in output.parents:
        raise ValueError("Write the archive outside the run directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    with lock_out_dir(root), zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix not in (".pt", ".tmp", ".lock"):
                archive.write(path, root.name + "/" + str(path.relative_to(root)))
    temporary.replace(output)
    return {"out": str(output), "sha256": file_hash(output)}


def fingerprint_model(path):
    """Read the model once for explicit verification or R5 import, never for training."""
    root = Path(path).resolve()
    hashes = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".cache" in relative.parts or path.suffix not in (
            ".json", ".py", ".safetensors", ".bin", ".model", ".txt"
        ) or not path.is_file():
            continue
        before = path.stat().st_ctime_ns
        hashes[str(relative)] = file_hash(path)
        if before != path.stat().st_ctime_ns:
            raise RuntimeError(f"{relative} changed during hash verification")
    if "config.json" not in hashes or not any(k.endswith((".safetensors", ".bin")) for k in hashes):
        raise FileNotFoundError("Incomplete local model snapshot")
    return {"sha256": json_hash(hashes), "files": hashes, "verification": "content_sha256"}


def main(argv=None):
    a = make_parser().parse_args(argv)
    if a.command == "tracking-check":
        from rb_diffusion_rl.training.tracking import check_connection

        result = check_connection(Config.load(a.config, a.set))
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
        return result
    if a.command == "status":
        from rb_diffusion_rl.training.checkpoint import load_checkpoint

        root = Path(a.run_dir)
        paths = out_paths(root)
        path = find_checkpoint(root)
        checkpoint = load_checkpoint(path)
        print(json.dumps({
            "global_step": checkpoint["global_step"],
            "model_version": checkpoint["model_version"],
            "completed": (root / "completed.json").exists(),
            "pending_eval": (checkpoint.get("lifecycle") or {}).get("pending_eval"),
            "checkpoint": str(path),
            "training_seconds": checkpoint["elapsed_training_seconds"],
            "checkpoints": [p.name for p in sorted(paths["checkpoints"].glob("update_*.pt"))],
        }, indent=2))
        return
    if a.command == "prepare-data":
        get_questions(a.dataset, a.output_dir)
        return
    if a.command == "check-data":
        root = Path(a.data_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        splits = ["train", "validation"]
        for split in splits:
            load_split(root, split, manifest=manifest)
        print(json.dumps({
            "verified": True,
            "verified_splits": splits,
            "splits": manifest["splits"],
            "source": manifest["source"],
            "manifest_sha256": file_hash(root / "manifest.json"),
        }, indent=2))
        return
    if a.command in ("download-model", "fingerprint-model"):
        root = Path(a.model_dir)
        if a.command == "download-model":
            from huggingface_hub import HfApi, snapshot_download

            revision = HfApi().model_info(MODEL_ID).sha
            snapshot_download(
                repo_id=MODEL_ID,
                revision=revision,
                local_dir=a.model_dir,
                allow_patterns=["*.json", "*.py", "*.safetensors", "*.bin", "*.model", "*.txt"],
            )
        fp = fingerprint_model(root)
        if a.expected_sha256 is not None and fp["sha256"] != a.expected_sha256:
            raise ValueError(f"Model SHA256 mismatch, got {fp['sha256']}")
        fp["matched_expected_sha256"] = a.expected_sha256 is not None
        if a.command == "download-model":
            save_json(
                root / "stage4_provenance.record", {"repo": MODEL_ID, "revision": revision, **fp}
            )
        if a.write_id or a.command == "download-model":
            with atomic_write(root / "model.sha256") as handle:
                handle.write((fp["sha256"] + "\n").encode())
        print(json.dumps(fp, indent=2))
        return
    if a.command == "freeze-selection":
        write_new(
            a.out,
            {
                "dataset_manifest_sha256": file_hash(Path(a.data_dir) / "manifest.json"),
                "checkpoint_hashes": [file_hash(p) for p in a.checkpoints],
                "selection_rule": a.selection_rule,
                "warning": "Freeze before reading final test outcomes.",
            },
        )
        return
    if a.command == "make-plan":
        grpo_config = Config.load(a.config, a.set)
        config_sha256 = file_hash(a.config)
        root = Path(a.run_root).resolve()
        common = [
            "train",
            "--config", str(Path(a.config).resolve()),
            "--model-dir", str(Path(a.model_dir).resolve()),
            "--data-dir", str(Path(a.data_dir).resolve()),
        ]
        rows = []
        for seed, reward, arm in product(a.seeds or [grpo_config.seed], a.rewards, a.arms):
            name = f"{grpo_config.dataset}_{grpo_config.mode}_{reward}_{arm}_s{seed}"
            output_dir = str(root / name)
            overrides = [*a.set, f"arm={arm}", f"seed={seed}", f"reward_function={reward}"]
            args = [*common, "--out", output_dir]
            for override in overrides:
                args += ["--set", override]
            rows.append({
                "name": name,
                "out": output_dir,
                "argv": args,
                "config_sha256": config_sha256,
            })
        dest = Path(a.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        print(json.dumps({
            "jobs": len(rows),
            "submitted": False,
            "single_gpu_concurrency": 1,
            "time_budget_gpu_hours": (
                len(rows) * grpo_config.time_budget_seconds / 3600
                if grpo_config.mode == "time" else None
            ),
        }))
        return
    if a.command == "run-plan":
        rows = [json.loads(x) for x in Path(a.plan).read_text().splitlines() if x.strip()]
        if not 0 <= a.index < len(rows):
            raise IndexError(a.index)
        row = rows[a.index]
        args = list(row["argv"])
        if args[0] != "train":
            raise ValueError("Unknown plan command: " + args[0])
        if file_hash(args[args.index("--config") + 1]) != row["config_sha256"]:
            raise RuntimeError("Plan input changed: --config")
        if Path(args[args.index("--out") + 1]).resolve() != Path(row["out"]).resolve():
            raise RuntimeError("Plan output mismatch")
        if a.resume:
            args += ["--resume"]
        if a.check_only:
            args += ["--check-only"]
        from train import main as train

        return train(args[1:])

    if a.command == "package":
        print(json.dumps(package(a.run_dir, a.out), indent=2))


if __name__ == "__main__":
    main()
