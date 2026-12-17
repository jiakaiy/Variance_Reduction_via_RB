"""Public entry points, sealed test, plans, and Slurm submission dry-runs."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
from rb_diffusion_rl.runtime import lock_out_dir, file_hash
from tests.helpers import cli_arguments, cli_inputs, jsonl, tiny_model

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rb_manage", ROOT / "tools/manage.py")
manage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manage)


def main(argv, **kwargs):
    """Exercise each independent public main using the original test scenarios."""
    entrypoints = {
        "train": "train",
        "evaluate": "evaluate",
        "probe": "rb_diffusion_rl.diagnostics.probe_variance",
        "preflight": "tools.check_hardware",
        "screen": "tools.screen_configs",
    }
    return importlib.import_module(entrypoints[argv[0]]).main(argv[1:], **kwargs)


@pytest.fixture
def fixture(tmp_path):
    tmp = tmp_path
    cfg, conf, d, model = cli_inputs(tmp, b"SYNTHETIC_FIXTURE_NOT_REAL_WEIGHTS")
    args = ["train", *cli_arguments(conf, model, d, tmp / "run")]
    return cfg, conf, d, model, args


@pytest.fixture
def use_tiny(monkeypatch):
    import rb_diffusion_rl.models.llada

    monkeypatch.setattr(
        rb_diffusion_rl.models.llada, "load_model_and_tokenizer", lambda path, cfg, **kwargs: tiny_model(cfg)
    )


@pytest.fixture
def forbid_model_load(monkeypatch):
    import rb_diffusion_rl.models.llada

    def fail(*args, **kwargs):
        raise AssertionError("GPU loaded")

    monkeypatch.setattr(rb_diffusion_rl.models.llada, "load_model_and_tokenizer", fail)


def make_plan(plan, conf, model, d, *arms):
    args = [
        "make-plan",
        "--config", str(conf),
        "--model-dir", str(model),
        "--data-dir", str(d),
        "--run-root", str(plan.parent / "runs"),
    ]
    if arms:
        args.extend(["--arms", *arms])
    manage.main([*args, "--rewards", "outcome", "--out", str(plan)])


def test_cli_check_only_never_loads_model(tmp_path, fixture, forbid_model_load, capsys):
    cfg, conf, d, model, args = fixture
    main(args + ["--check-only"])
    assert not (tmp_path / "run").exists()
    assert json.loads(capsys.readouterr().out)["model_loaded"] is False


def test_cli_train_probe_validate_and_locked_test(tmp_path, fixture, use_tiny):
    cfg, conf, d, model, args = fixture
    main(args)
    ck = tmp_path / "run/checkpoints/latest.pt"
    base = [
        "--config",
        str(tmp_path / "run/resolved_config.json"),
        "--model-dir",
        str(model),
        "--data-dir",
        str(d),
        "--checkpoint",
        str(ck),
    ]
    main(
        ["probe"]
        + base
        + [
            "--out",
            str(tmp_path / "probe"),
            "--tasks",
            "1",
            "--groups",
            "3",
            "--directions",
            "2",
            "--bootstrap",
            "20",
        ]
    )
    assert (tmp_path / "probe/summary.json").exists()
    main(
        ["evaluate"]
        + base
        + ["--out", str(tmp_path / "val"), "--split", "validation", "--tasks", "2", "--draws", "2"]
    )
    with pytest.raises(PermissionError, match="SEALED"):
        main(["evaluate"] + base + ["--out", str(tmp_path / "test"), "--split", "test"])
    lock = tmp_path / "selection.json"
    manage.main(
        [
            "freeze-selection",
            "--data-dir",
            str(d),
            "--checkpoints",
            str(ck),
            "--selection-rule",
            "synthetic fixed final checkpoint",
            "--out",
            str(lock),
        ]
    )
    main(
        ["evaluate"]
        + base
        + [
            "--out",
            str(tmp_path / "test"),
            "--split",
            "test",
            "--selection-lock",
            str(lock),
            "--tasks",
            "1",
            "--draws",
            "2",
        ]
    )
    report = json.loads((tmp_path / "test/summary.json").read_text())
    assert "state_only" not in report
    assert report["candidate"]["problem_count"] == 2
    assert report["candidate"]["answer_count"] == 4
    assert (
        json.loads((tmp_path / "test/invocation.json").read_text())["real_GPU_forward_executed"]
        is False
    )


@pytest.mark.parametrize("lock_error", ["missing", "checkpoint", "dataset"])
def test_final_test_lock_is_checked_before_reading_test_rows(tmp_path, fixture, monkeypatch, lock_error):
    cfg, conf, d, model, args = fixture
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"Not loaded by check-only")
    lock = tmp_path / "selection.json"
    lock.write_text(json.dumps({
        "checkpoint_hashes": ["wrong" if lock_error == "checkpoint" else file_hash(checkpoint)],
        "dataset_manifest_sha256": "wrong" if lock_error == "dataset" else file_hash(d / "manifest.json"),
    }))
    original_open = Path.open

    def forbid_test_read(path, *positional, **keywords):
        assert path != d / "test.jsonl", "Test rows read before selection lock validation"
        return original_open(path, *positional, **keywords)

    monkeypatch.setattr(Path, "open", forbid_test_read)
    argv = ["evaluate", *args[1:], "--split", "test", "--checkpoint", str(checkpoint), "--check-only"]
    if lock_error != "missing":
        argv += ["--selection-lock", str(lock)]
    with pytest.raises(PermissionError, match="SEALED|selection lock"):
        main(argv)
    assert not (tmp_path / "run").exists()


def test_single_reward_config_reaches_training_and_evaluation(tmp_path, fixture, use_tiny):
    cfg, conf, d, model, args = fixture
    main(args + ["--set", "reward_function=r4_shaped"])
    resolved = tmp_path / "run/resolved_config.json"
    assert json.loads(resolved.read_text())["reward_function"] == "r4_shaped"
    main(
        [
            "evaluate",
            *cli_arguments(resolved, model, d, tmp_path / "eval"),
            "--checkpoint",
            str(tmp_path / "run/checkpoints/latest.pt"),
            "--split",
            "validation",
            "--draws",
            "2",
        ]
    )
    metadata = json.loads((tmp_path / "eval/invocation.json").read_text())["metadata"]
    assert metadata["evaluation_reward"] == metadata["original_training_reward"] == "r4_shaped"


def test_duplicate_legacy_reward_override_and_protocol_lock_are_rejected(tmp_path, fixture, use_tiny):
    _, _, _, _, args = fixture
    for option in ("--reward-profile", "--prompt-profile", "--protocol-lock"):
        with pytest.raises(SystemExit):
            main(args + [option, "obsolete"])
    assert not (tmp_path / "run").exists()


def test_plan_check_run_and_explicit_result_archive(tmp_path, fixture, use_tiny):
    cfg, conf, d, model, args = fixture
    plan = tmp_path / "plan.jsonl"
    make_plan(plan, conf, model, d, "B")
    row = json.loads(plan.read_text())
    manage.main(["run-plan", "--plan", str(plan), "--check-only"])
    assert not Path(row["out"]).exists()
    manage.main(["run-plan", "--plan", str(plan)])
    archive = tmp_path / "results.zip"
    manage.main(["package", "--run-dir", row["out"], "--out", str(archive)])
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(x.endswith(".pt") for x in z.namelist())
        assert any(x.endswith("completed.json") for x in z.namelist())
    # Frozen-plan input tampering is rejected before calling a GPU loader.
    original_config = conf.read_bytes()
    conf.write_text("{}")
    with pytest.raises(RuntimeError, match="input changed"):
        manage.main(["run-plan", "--plan", str(plan), "--check-only"])
    conf.write_bytes(original_config)
    row["argv"][row["argv"].index("--out") + 1] = str(tmp_path / "changed-output")
    plan.write_text(json.dumps(row) + "\n")
    with pytest.raises(RuntimeError, match="output mismatch"):
        manage.main(["run-plan", "--plan", str(plan), "--check-only"])


def test_default_plan_contains_only_a_and_b(tmp_path, fixture):
    _, conf, data_dir, model_dir, _ = fixture
    plan = tmp_path / "ab_plan.jsonl"
    make_plan(plan, conf, model_dir, data_dir)
    rows = jsonl(plan)
    assert len(rows) == 2
    assert "arm=A" in rows[0]["argv"] and "arm=B" in rows[1]["argv"]
    assert all("arm=C" not in row["argv"] for row in rows)


def test_conflicting_workers_cannot_run(tmp_path):
    with lock_out_dir(tmp_path / "run"):
        with pytest.raises(RuntimeError, match="Another worker"):
            with lock_out_dir(tmp_path / "run"):
                pass


def test_slurm_single_gpu_array_check_and_no_submit(tmp_path, fixture):
    cfg, conf, d, model, args = fixture
    plan = tmp_path / "plan.jsonl"
    make_plan(plan, conf, model, d, "A", "B", "C")
    binary = tmp_path / "bin"
    binary.mkdir()
    fake = binary / "sbatch"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(binary) + ":" + os.environ["PATH"],
        ACCOUNT="TEST_ACCOUNT",
        PARTITION="TEST_PARTITION",
        TIME_LIMIT="07:30:00",
    )
    env.pop("RB_RESUME", None)
    env.pop("INDEX", None)
    r = subprocess.run(
        ["bash", str(ROOT / "slurm/submit.sh"), str(plan), "--test-only"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "--array=0-2%1" in r.stdout and "--test-only" in r.stdout
    assert "--time=07:30:00" in r.stdout and "--account=TEST_ACCOUNT" in r.stdout
    assert "--gres=gpu:1" in (ROOT / "slurm/train.sbatch").read_text()
    assert not list((tmp_path / "runs").glob("*/checkpoint.pt"))


def test_check_data_reports_counts_without_answers(tmp_path, fixture, capsys):
    cfg, conf, d, model, args = fixture
    (d / "test.jsonl").write_bytes(b"Not read by check-data")
    manage.main(["check-data", "--data-dir", str(d)])
    record = json.loads(capsys.readouterr().out)
    assert record["verified_splits"] == ["train", "validation"]
    assert record["splits"]["test"]["count"] == 2
    assert "Synthetic fixture" not in json.dumps(record)
    with (d / "train.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(RuntimeError, match="checksum"):
        manage.main(["check-data", "--data-dir", str(d)])


def test_cli_preflight_cpu_uses_no_optimizer_update(tmp_path, fixture, use_tiny):
    cfg, conf, d, model, args = fixture
    report = main(["preflight", *cli_arguments(conf, model, d, tmp_path / "preflight")])
    assert report["passed"] and report["synthetic_test_coefficients_used"]
    assert report["not_an_initial_accuracy_result"]


def test_preflight_requires_full_fixed_validation_panel(tmp_path, fixture, use_tiny):
    cfg, conf, d, model, args = fixture
    with pytest.raises(ValueError, match="exactly 3 validation questions"):
        main(["preflight", *args[1:], "--set", "num_eval_tasks=3"])
    assert not (tmp_path / "run/hardware.json").exists()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--tasks", "0"),
        ("--tasks", "-1"),
        ("--groups", "1"),
        ("--directions", "0"),
        ("--bootstrap", "0"),
    ],
)
def test_invalid_diagnostic_arguments_rejected_before_gpu(tmp_path, fixture, forbid_model_load, option, value):
    cfg, conf, d, model, args = fixture
    checkpoint = tmp_path / "trusted-placeholder.pt"
    checkpoint.write_bytes(b"not loaded by validation")
    with pytest.raises(ValueError):
        main(
            [
                "probe",
                "--config",
                str(conf),
                "--model-dir",
                str(model),
                "--data-dir",
                str(d),
                "--checkpoint",
                str(checkpoint),
                "--out",
                str(tmp_path / "probe"),
                option,
                value,
                "--check-only",
            ]
        )
    assert not (tmp_path / "probe").exists()


def test_audited_training_data_and_inference_checks_before_gpu(tmp_path, fixture, forbid_model_load):
    cfg, conf, d, model, args = fixture
    main(args + ["--set", "dataset=countdown", "--check-only"])
    assert not (tmp_path / "run").exists()
    with pytest.raises(ValueError, match="[Dd]ataset"):
        main(["evaluate", *args[1:], "--set", "dataset=countdown", "--check-only"])
    with pytest.raises(FileNotFoundError):
        main(
            [
                "probe",
                "--config",
                str(conf),
                "--model-dir",
                str(model),
                "--data-dir",
                str(d),
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--out",
                str(tmp_path / "probe"),
                "--check-only",
            ]
        )


def test_plan_never_writes_to_competing_run(tmp_path, fixture):
    cfg, conf, d, model, args = fixture
    plan = tmp_path / "plan.jsonl"
    make_plan(plan, conf, model, d, "B")
    row = json.loads(plan.read_text())
    out = Path(row["out"])
    with lock_out_dir(out):
        before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
        with pytest.raises(RuntimeError, match="Another worker"):
            manage.main(["run-plan", "--plan", str(plan)])
        after = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
        assert before == after
    assert not (out.parent / "archives").exists()


@pytest.mark.parametrize(
    "entrypoint",
    [
        ["train.py"],
        ["evaluate.py"],
        ["-m", "rb_diffusion_rl.diagnostics.probe_variance"],
        ["tools/check_hardware.py"],
        ["tools/screen_configs.py"],
        ["-m", "rb_diffusion_rl.diagnostics.diagnose"],
    ],
)
def test_independent_entrypoint_help(entrypoint):
    result = subprocess.run(
        [sys.executable, *entrypoint, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_unknown_plan_command_is_rejected_before_import(tmp_path, fixture):
    _, conf, _, _, args = fixture
    args[0] = "os"
    out = tmp_path / "run"
    row = {
        "argv": args,
        "out": str(out),
        "config_sha256": file_hash(conf),
    }
    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Unknown plan command"):
        manage.main(["run-plan", "--plan", str(plan), "--check-only"])
    assert not out.exists()
