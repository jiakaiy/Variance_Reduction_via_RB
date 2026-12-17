"""Run all entry points with a small CPU model; no LLaDA weights or GPU required."""

import argparse
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from rb_diffusion_rl.evaluation.screening import SCREEN_SETTINGS
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.runtime import save_json
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from tests.helpers import tiny_model, config, data
from tests.test_crash_recovery import _same


def invoke(module, args):
    print(f"Running {module}", flush=True)
    return importlib.import_module(module).main(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", dest="output_dir", required=True)
    root = Path(parser.parse_args(argv).output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    grpo_config = config(
        arm="B", num_generations=2, top_k=4, max_steps=2,
        eval_steps=2, num_eval_generations=1, eval_samplers=("candidate",),
    )
    conf, dataset, model = root / "config.json", root / "data", root / "model"
    save_json(conf, grpo_config.dict())
    data(dataset)
    model.mkdir()
    save_json(model / "config.json", {})
    (model / "synthetic.safetensors").write_bytes(b"CPU test placeholder")
    common = ["--config", str(conf), "--model-dir", str(model), "--data-dir", str(dataset)]
    run = root / "train"
    tiny_settings = {
        "max_completion_length": 4, "block_length": 4,
        "temperature": 0.9, "prompt_template": "original_r4",
    }
    with (
        patch.object(llada, "load_model_and_tokenizer", lambda path, args, **kwargs: tiny_model(args)),
        patch.dict(SCREEN_SETTINGS, {"cpu": tiny_settings}),
    ):
        invoke("train", common + ["--out", str(run), "--set", "max_steps=1"])
        invoke("train", common + ["--out", str(run), "--resume"])
        invoke("train", common + ["--out", str(root / "continuous")])
        actual, expected = load_checkpoint(run), load_checkpoint(root / "continuous")
        for key in ("adapter", "optimizer", "rng", "global_step", "model_version"):
            _same(actual[key], expected[key])
        inference = common + ["--checkpoint", str(run / "checkpoints/latest.pt")]
        invoke("evaluate", inference + ["--out", str(root / "evaluation"), "--draws", "2"])
        invoke("rb_diffusion_rl.diagnostics.probe_variance", inference + [
            "--out", str(root / "probe"), "--tasks", "1", "--groups", "3",
            "--directions", "2", "--bootstrap", "20",
        ])
        invoke("tools.screen_configs", inference + [
            "--out", str(root / "screen"), "--settings", "cpu",
            "--tasks", "1", "--draws", "2", "--greedy-control",
        ])
        invoke("tools.check_hardware", common + ["--out", str(root / "preflight")])
        invoke("rb_diffusion_rl.diagnostics.diagnose", ["capture"] + inference + [
            "--out", str(root / "capture"), "--tasks", "1", "--initial-only",
        ])
        invoke("rb_diffusion_rl.diagnostics.diagnose", [
            "local", "--cache", str(root / "capture/states.pt"),
            "--out", str(root / "local"), "--action-draws", "8",
            "--score-draws", "4", "--bootstrap", "20",
        ])
        invoke("rb_diffusion_rl.diagnostics.diagnose", ["efficiency"] + inference + [
            "--out", str(root / "efficiency"), "--tasks", "1", "--groups", "2",
            "--pilot-groups", "2", "--reference-groups", "4",
            "--replicates", "2", "--bootstrap", "20",
        ])
        invoke("rb_diffusion_rl.diagnostics.diagnose", [
            "report", "--local-dir", str(root / "local"),
            "--efficiency-dir", str(root / "efficiency"), "--out", str(root / "report"),
        ])
    print("PASS: CPU training, optimizer/RNG resume, evaluation and diagnostics.")


if __name__ == "__main__":
    main()
