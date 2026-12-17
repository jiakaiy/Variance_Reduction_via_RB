"""Release configuration, initialization recovery, and actual Slurm wrapper routing."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_split, write_data
from rb_diffusion_rl.training.checkpoint import load_checkpoint
from rb_diffusion_rl.training.trainer import train
from rb_diffusion_rl.runtime import set_random_seed, file_hash
from tests.helpers import tiny_model, config, data

ROOT = Path(__file__).resolve().parents[1]


def test_formal_configuration_matches_requested_protocol():
    c = Config.load(ROOT / "configs/countdown.json")
    assert (c.arm, c.reward_function, c.max_steps, c.num_generations) == (
        "B",
        "agrpo_style_safe",
        6000,
        16,
    )
    assert c.num_generations_at(4999) == 16 and c.num_generations_at(5000) == 8
    assert c.lora_r == 128 and c.lora_alpha / c.lora_r == 2
    assert (c.max_completion_length, c.block_length, c.num_transfer_tokens, c.learning_rate) == (256, 32, 2, 3e-6)
    assert (c.num_eval_tasks, c.num_eval_generations, c.eval_steps, c.eval_samplers) == (
        128,
        1,
        100,
        ("candidate",),
    )
    assert c.session_walltime_seconds == 28800 and c.shutdown_margin_seconds == 600
    assert c.temperature == 0.7 and c.prompt_template == "agrpo_adapted"
    assert c.wandb_entity == "jiakaiy" and c.wandb_project == "Variance_Reduction_via_RB"
    assert c.wandb_name == "B_AGRPO_6000_simplified" and c.wandb_mode == "online"
    assert "save_every" not in c.dict()


def test_resume_requires_first_complete_atomic_checkpoint(tmp_path, monkeypatch):
    import rb_diffusion_rl.training.trainer as trainer

    c = config(
        arm="B",
        num_eval_generations=1,
        eval_samplers=("candidate",),
        max_steps=2,
    )
    d = tmp_path / "data"
    data(d)
    tr, va = load_split(d, "train"), load_split(d, "validation")
    out = tmp_path / "run"

    def fail_first(*args, **kwargs):
        raise RuntimeError("interrupted before initial checkpoint rename")

    set_random_seed(c.seed)
    with monkeypatch.context() as m:
        m.setattr(trainer, "save_checkpoint", fail_first)
        with pytest.raises(RuntimeError, match="interrupted before"):
            train(tiny_model(c), c, tr, va, d, out)
    assert not (out / "checkpoints/latest.pt").exists()
    with pytest.raises(FileNotFoundError, match="No latest checkpoint"):
        load_checkpoint(out)
    with pytest.raises(FileExistsError, match="explicit resume"):
        train(tiny_model(c), c, tr, va, d, out)
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        train(tiny_model(c), c, tr, va, d, out, resume=True)


def test_slurm_direct_wrappers_preserve_formal_and_smoke_separation(tmp_path):
    c = Config.load(ROOT / "configs/countdown.json")
    d = tmp_path / "data"

    def task(i):
        return dict(
            dataset="countdown",
            id=str(i),
            numbers=[1, 2, 3],
            target=i,
            difficulty_proxy="synthetic",
        )

    write_data(
        d,
        {"train": [task(0)], "validation": [task(i) for i in range(1, 129)], "test": [task(129)]},
        {"synthetic": True},
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "x.safetensors").write_bytes(b"not_loaded")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    record = tmp_path / "sbatch_args.json"
    stub = bindir / "sbatch"
    stub.write_text(
        "#!"
        + sys.executable
        + '\nimport json,os,sys\nopen(os.environ["STUB_ARGS"],"w").write(json.dumps(sys.argv[1:]))\n'
    )
    stub.chmod(0o755)
    base = dict(
        os.environ,
        MODEL_DIR=str(model),
        DATA_DIR=str(d),
        DEPENDENCY="afterok:12345",
        RB_PYTHON=sys.executable,
        STUB_ARGS=str(record),
        PATH=str(bindir) + os.pathsep + os.environ["PATH"],
    )
    for target, wall in [("fresh", "08:00:00"), ("smoke", "01:00:00")]:
        out = tmp_path / target
        env = dict(base, OUT_DIR=str(out))
        result = subprocess.run(
            ["bash", "slurm/submit.sh", target, "--test-only"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        args = json.loads(record.read_text())
        assert "--test-only" in args and "--time=" + wall in args
        assert "--output=" + str(out / "logs/slurm_%j.out") in args
        assert "--dependency=afterok:12345" in args
        assert (out / "logs").is_dir() and not (out / "resolved_config.json").exists()
    assert "runs/" in (ROOT / ".gitignore").read_text().splitlines()
    batch = (ROOT / "slurm/train.sbatch").read_text()
    assert "#SBATCH --signal=B:USR1@600" in batch and "#SBATCH --time=08:00:00" in batch
    # No invocation of a real scheduler occurred: sbatch was a local argument recorder.


def test_final_checkpoint_resolution_at_nonmilestone_update(tmp_path):
    from rb_diffusion_rl.training.checkpoint import find_checkpoint

    cp = tmp_path / "checkpoints/latest.pt"
    cp.parent.mkdir()
    torch.save({"global_step": 3}, cp)
    (tmp_path / "completed.json").write_text(json.dumps({"global_step": 3, "completed": True}))
    assert find_checkpoint(tmp_path, "final") == cp
    (tmp_path / "completed.json").write_text(json.dumps({"global_step": 4, "completed": True}))
    with pytest.raises(RuntimeError, match="Final checkpoint"):
        find_checkpoint(tmp_path, "final")


@pytest.mark.parametrize("mode", ["plan", "fresh", "smoke"])
def test_slurm_batch_executes_expected_entrypoint(tmp_path, mode):
    """Execute the batch shell with a recorder instead of a scheduler or trainer."""
    record = tmp_path / "batch_argv.json"
    recorder = tmp_path / "python_recorder"
    recorder.write_text(
        "#!" + sys.executable + "\n"
        "import json,os,sys\n"
        "open(os.environ['BATCH_RECORD'],'w').write(json.dumps(sys.argv[1:]))\n"
    )
    recorder.chmod(0o755)
    env = dict(
        os.environ,
        RB_ROOT=str(ROOT),
        RB_PYTHON=str(recorder),
        BATCH_RECORD=str(record),
        RB_RESUME="1",
    )
    env.pop("RB_PLAN", None)
    env.pop("RB_SMOKE", None)
    if mode == "plan":
        env.update(RB_PLAN=str(tmp_path / "plan.jsonl"), SLURM_ARRAY_TASK_ID="3")
    else:
        env.update(
            RB_CONFIG="config.json",
            MODEL_DIR="model",
            DATA_DIR="data",
            RB_OUT="run",
            RB_SMOKE="1" if mode == "smoke" else "0",
        )
    result = subprocess.run(
        ["bash", str(ROOT / "slurm/train.sbatch")], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(record.read_text())
    assert args[-1] == "--resume"
    if mode == "plan":
        assert args == [
            "tools/manage.py",
            "run-plan",
            "--plan",
            env["RB_PLAN"],
            "--index",
            "3",
            "--resume",
        ]
    else:
        assert args[:3] == ["train.py", "--config", "config.json"]
        assert ("max_steps=2" in args) == (mode == "smoke")
        if mode == "smoke":
            assert "wandb_name=B_AGRPO_6000_smoke" in args
            assert "wandb_mode=disabled" in args
