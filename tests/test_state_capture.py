import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.helpers import tiny_model, config, task, data
from rb_diffusion_rl.rollout import generate_completions, group_to_dict
from rb_diffusion_rl.diagnostics.state_capture import (
    capture_states,
    default_stages,
    default_blocks,
    load_cache,
    select_tasks,
)
from rb_diffusion_rl.training.checkpoint import lora_hash
from rb_diffusion_rl.runtime import derive_seed


def meta(model, update=0):
    return {
        "adapter_sha256": lora_hash(model.lora_params),
        "checkpoint_update": update,
        "checkpoint_sha256": "synthetic-checkpoint",
        "base_model": model.model_id,
    }


def test_fresh_capture_has_exact_sampler_states_and_preserves_rng_parameters(tmp_path):
    cfg = config(max_completion_length=8)
    model = tiny_model(cfg)
    before = meta(model)
    torch.manual_seed(149)
    np.random.seed(149)
    trng, nrng = torch.get_rng_state().clone(), np.random.get_state()
    result = capture_states(model, [task(0)], cfg, tmp_path, before, task_count=1)
    cache = load_cache(tmp_path / "states.pt")
    assert result["state_count"] == 4
    assert result["training_parameters_unchanged"]
    assert "not_historical" in cache["identity"]["origin"]
    assert torch.equal(torch.get_rng_state(), trng)
    assert np.array_equal(np.random.get_state()[1], nrng[1])
    assert meta(model) == before
    seed = derive_seed("state-capture", 20261128, "0", 0)
    g = generate_completions(model, task(0), cfg, seed)
    for cached, step in zip(cache["states"], g.trajectories[0].steps):
        for field in ("input_ids", "positions", "cand_ids", "cand_logits"):
            assert torch.equal(cached[field], getattr(step, field))
        assert cached["original_order"] == step.selected
        assert cached["original_proposals"] == step.sampled_idx
    assert {r["active_count"] for r in cache["states"]} == {2, 4}


def test_capture_resume_is_identity_checked_and_reuses_complete_groups(tmp_path, monkeypatch):
    cfg = config()
    model = tiny_model(cfg)
    first = capture_states(model, [task(0)], cfg, tmp_path, meta(model), task_count=1)
    with pytest.raises(FileExistsError):
        capture_states(model, [task(0)], cfg, tmp_path, meta(model), task_count=1)
    monkeypatch.setattr(
        "rb_diffusion_rl.diagnostics.state_capture.generate_completions",
        lambda *_a, **_kw: pytest.fail("regenerated"),
    )
    resumed = capture_states(model, [task(0)], cfg, tmp_path, meta(model), task_count=1, resume=True)
    assert resumed["completed"]
    assert resumed["cache_sha256"] == first["cache_sha256"]
    with pytest.raises(RuntimeError, match="identity changed"):
        capture_states(model, [task(0)], cfg, tmp_path, meta(model), task_count=1, seed=1, resume=True)


def test_low_cost_initial_capture_is_exact_full_length_sampler_input(tmp_path, monkeypatch):
    cfg = config(max_completion_length=8)
    model = tiny_model(cfg)
    expected = generate_completions(model, task(), cfg, 123).trajectories[0].steps[0]
    monkeypatch.setattr(
        "rb_diffusion_rl.diagnostics.state_capture.generate_completions",
        lambda *_a, **_k: pytest.fail("Unexpected full rollout"),
    )
    result = capture_states(model, [task()], cfg, tmp_path, meta(model), task_count=1, initial_only=True)
    assert result["group_count"] == 0 and result["initial_forward_count"] == 1
    cache = load_cache(tmp_path / "states.pt")
    actual = cache["states"][0]
    for key in ("input_ids", "positions", "cand_ids", "cand_logits"):
        assert torch.equal(actual[key], getattr(expected, key))
    assert actual["original_advantage"] is None and actual["original_reward"] is None
    assert len(actual["input_ids"]) == 3 + cfg.max_completion_length
    with pytest.raises(ValueError, match="initial_only"):
        capture_states(
            model, [task()], cfg, tmp_path / "bad", meta(model), task_count=1, initial_only=True, blocks=[1]
        )








def test_capture_rejects_unreachable_stages_and_wrong_checkpoint_metadata(tmp_path):
    cfg = config()
    model = tiny_model(cfg)
    with pytest.raises(ValueError, match="active_counts"):
        capture_states(model, [task()], cfg, tmp_path, meta(model), active_counts=[3], task_count=1)
    m = meta(model)
    m["adapter_sha256"] = "wrong"
    with pytest.raises(RuntimeError, match="metadata"):
        capture_states(model, [task()], cfg, tmp_path, m, task_count=1)
    assert not list(tmp_path.iterdir())


def test_prespecified_state_and_task_selection():
    cfg = config(block_length=32, max_completion_length=256)
    assert default_stages(cfg) == [32, 16, 2]
    assert default_blocks(cfg) == [0, 3, 7]
    rows = [task(i) for i in range(20)]
    assert select_tasks(rows, 4, 91) == select_tasks(rows[::-1], 4, 91)
    with pytest.raises(ValueError, match="Duplicate"):
        select_tasks([task(), task()], 1, 3)


def test_diagnostic_cli_check_only_and_training_output_guard(tmp_path, capsys):
    from rb_diffusion_rl.diagnostics.diagnose import main

    cfg = config()
    model = tiny_model(cfg)
    capture_states(model, [task()], cfg, tmp_path / "capture", meta(model), task_count=1)
    main(
        [
            "local",
            "--cache",
            str(tmp_path / "capture/states.pt"),
            "--out",
            str(tmp_path / "local"),
            "--check-only",
            "--action-draws",
            "8",
            "--score-draws",
            "2",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["checked"] and not result["model_loaded"]
    assert not (tmp_path / "local").exists()
    protected = tmp_path / "training"
    protected.mkdir()
    (protected / "checkpoints").mkdir()
    (protected / "checkpoints/latest.pt").write_bytes(b"unchanged")
    with pytest.raises(ValueError, match="training run"):
        main(["local", "--cache", str(tmp_path / "capture/states.pt"), "--out", str(protected)])
    assert (protected / "checkpoints/latest.pt").read_bytes() == b"unchanged"


def test_capture_to_local_lora_matches_json_config_and_rejects_changed_fields(tmp_path, monkeypatch):
    from rb_diffusion_rl.diagnostics.diagnose import main
    from rb_diffusion_rl.training.checkpoint import resume_key, save_checkpoint

    cfg = config(arm="B")
    conf = tmp_path / "resolved_config.json"
    conf.write_text(json.dumps(cfg.dict()))
    data_dir, model_dir = tmp_path / "data", tmp_path / "model"
    data(data_dir)
    model_dir.mkdir()
    model = tiny_model(cfg)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, model, None, resume_key(model, cfg, data_dir), 0, 0.0)
    monkeypatch.setattr(
        "rb_diffusion_rl.models.llada.load_model_and_tokenizer",
        lambda path, args: tiny_model(args),
    )
    common = [
        "--config", str(conf), "--model-dir", str(model_dir),
        "--data-dir", str(data_dir), "--checkpoint", str(checkpoint),
    ]
    capture = tmp_path / "capture"
    main(["capture", *common, "--tasks", "1", "--out", str(capture)])
    local = [
        "local", *common, "--cache", str(capture / "states.pt"), "--space", "lora",
        "--state-indices", "0", "--action-draws", "8", "--score-draws", "2",
        "--bootstrap", "8", "--out", str(tmp_path / "local"),
    ]
    assert main(local)["completed"]
    for field, value in (("temperature", 0.5), ("lora_target_modules", ["q_proj"])):
        conf.write_text(json.dumps({**cfg.dict(), field: value}))
        with pytest.raises(RuntimeError, match="Model configuration differs from cached"):
            main([*local, "--check-only"])


@pytest.mark.parametrize(
    "extra",
    [
        ["--reference-groups", "2"],
        ["--reference-groups", "5"],
        ["--budgets", "nan"],
        ["--tasks", "999"],
        ["--replicates", "1"],
    ],
)
def test_efficiency_bad_design_rejected_before_recording(tmp_path, monkeypatch, extra):
    import rb_diffusion_rl.diagnostics.diagnose as cli

    cfg = config()
    conf = tmp_path / "config.json"
    conf.write_text(json.dumps(cfg.dict()))
    data(tmp_path / "data")
    (tmp_path / "model").mkdir()
    (tmp_path / "checkpoint.pt").write_bytes(b"fixture-not-loaded")
    monkeypatch.setattr(
        cli, "_load_model", lambda *_a: (tiny_model(cfg), {})
    )
    with pytest.raises(ValueError):
        cli.main(
            [
                "efficiency",
                "--config",
                str(conf),
                "--data-dir",
                str(tmp_path / "data"),
                "--model-dir",
                str(tmp_path / "model"),
                "--checkpoint",
                str(tmp_path / "checkpoint.pt"),
                "--out",
                str(tmp_path / "diag"),
                *extra,
            ]
        )
    assert not (tmp_path / "diag" / "efficiency_identity.json").exists()


@pytest.mark.parametrize(
    "changed_field,value", [("skip_all_zero_backward", False)]
)
def test_diagnostic_checkpoint_backend_and_zero_skip_are_explicit_and_checked(
    tmp_path,
    monkeypatch,
    changed_field,
    value,
):
    from dataclasses import replace
    from types import SimpleNamespace
    from rb_diffusion_rl.diagnostics.diagnose import _load_model
    from rb_diffusion_rl.training.checkpoint import save_checkpoint, resume_key

    cfg = config(arm="B", skip_all_zero_backward=True)
    model = tiny_model(cfg)
    data_dir = tmp_path / "data"
    data(data_dir)
    checkpoint = tmp_path / "trusted_adapter.pt"
    save_checkpoint(checkpoint, model, None, resume_key(model, cfg, data_dir), 0, 0.0)
    before = checkpoint.read_bytes()
    conf = tmp_path / "resolved_config.json"
    conf.write_text(json.dumps(cfg.dict()))
    args = SimpleNamespace(
        config=str(conf),
        model_dir="mocked-synthetic-model",
        checkpoint=str(checkpoint),
        data_dir=str(data_dir),
    )
    monkeypatch.setattr(
        "rb_diffusion_rl.models.llada.load_model_and_tokenizer",
        lambda _path, loaded_cfg, **kwargs: tiny_model(loaded_cfg),
    )
    view, metadata = _load_model(args, type(cfg).load(conf))
    assert view.args.skip_all_zero_backward is True
    assert checkpoint.read_bytes() == before
    changed = replace(cfg, **{changed_field: value})
    conf.write_text(json.dumps(changed.dict()))
    with pytest.raises(RuntimeError, match="[Cc]onfig|[Ii]dentity"):
        _load_model(args, changed)
