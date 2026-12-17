"""Safety boundaries introduced by splitting the public programs.

Model loading uses the CPU Tiny model with LoRA weights from the test fixtures. The
prompt template and reward function tests stop at algorithm dispatch: their subject is which immutable input
interpretation reaches that algorithm, not another numerical training test.
"""

from contextlib import contextmanager
from dataclasses import replace
import importlib
import json
from unittest.mock import Mock

import pytest

from rb_diffusion_rl.runtime import lock_out_dir, file_hash
from rb_diffusion_rl.training.checkpoint import lora_hash, resume_key, save_checkpoint
from tests.helpers import cli_arguments, cli_inputs, tiny_model


ENTRYPOINTS = (
    "train",
    "evaluate",
    "rb_diffusion_rl.diagnostics.probe_variance",
    "tools.check_hardware",
    "tools.screen_configs",
)
INFERENCE_ENTRIES = ("evaluate", "rb_diffusion_rl.diagnostics.probe_variance", "tools.screen_configs")


@pytest.fixture
def inputs(tmp_path):
    cfg, config_path, data_dir, model_dir = cli_inputs(tmp_path, b"SYNTHETIC_TEST_ONLY")
    saved_cfg = cfg
    saved_adapter = tiny_model(saved_cfg)
    checkpoint = tmp_path / "trusted_frozen_adapter.pt"
    saved_identity = resume_key(saved_adapter, saved_cfg, data_dir)
    save_checkpoint(checkpoint, saved_adapter, None, saved_identity, 0, 0.0)
    return {
        "cfg": cfg,
        "config": config_path,
        "data": data_dir,
        "model": model_dir,
        "checkpoint": checkpoint,
        "out": tmp_path / "run",
        "saved_adapter_hash": lora_hash(saved_adapter.lora_params),
    }


def arguments(inputs, entrypoint):
    argv = cli_arguments(inputs["config"], inputs["model"], inputs["data"], inputs["out"])
    if entrypoint in INFERENCE_ENTRIES:
        argv += ["--checkpoint", str(inputs["checkpoint"]), "--tasks", "1"]
    return argv


@pytest.mark.parametrize("entrypoint", INFERENCE_ENTRIES)
@pytest.mark.parametrize("disk_edit", ["profiles", "missing_profiles", "legacy_profile"])
def test_config_interpretation_fixed_before_slow_model_loading(
    inputs, monkeypatch, entrypoint, disk_edit
):
    module = importlib.import_module(entrypoint)
    replacement = inputs["cfg"].dict()
    if disk_edit == "profiles":
        replacement.update(prompt_template="agrpo_adapted", reward_function="r4_shaped")
    elif disk_edit == "missing_profiles":
        replacement.pop("prompt_template")
        replacement.pop("reward_function")
    else:
        replacement["reward_profile"] = "r4_shaped"

    def load_with_concurrent_config_edit(path, cfg, **kwargs):
        loaded = tiny_model(cfg)
        inputs["config"].write_text(json.dumps(replacement))
        return loaded

    monkeypatch.setattr(module.llada, "load_model_and_tokenizer", load_with_concurrent_config_edit)
    observed = {}

    def observe_dispatch(loaded, tasks, cfg, *args, **kwargs):
        observed.update(
            prompt=cfg.prompt_template,
            reward=cfg.reward_function,
            adapter_sha256=lora_hash(loaded.lora_params),
            task_ids=[t["id"] for t in tasks],
        )
        return {"dispatch_checked": True}

    target = {"evaluate": "evaluate", "rb_diffusion_rl.diagnostics.probe_variance": "probe", "tools.screen_configs": "screen"}
    monkeypatch.setattr(module, target[entrypoint], observe_dispatch)
    result = module.main(arguments(inputs, entrypoint))
    assert observed == {
        "prompt": inputs["cfg"].prompt_template,
        "reward": inputs["cfg"].reward_function,
        "adapter_sha256": inputs["saved_adapter_hash"],
        "task_ids": ["0"],
    }
    assert result == {"dispatch_checked": True}


@pytest.mark.parametrize("entrypoint", INFERENCE_ENTRIES)
@pytest.mark.parametrize(
    "field,value",
    [
        ("reward_function", "r4_shaped"),
        ("prompt_template", "agrpo_adapted"),
        ("learning_rate", 0.02),
    ],
)
def test_inference_rejects_scientific_checkpoint_config_mismatch(
    inputs, monkeypatch, entrypoint, field, value
):
    module = importlib.import_module(entrypoint)
    changed = inputs["cfg"].dict()
    changed[field] = value
    inputs["config"].write_text(json.dumps(changed))
    monkeypatch.setattr(module.llada, "load_model_and_tokenizer", lambda path, cfg, **kwargs: tiny_model(cfg))
    with pytest.raises(RuntimeError, match="[Cc]onfig|[Ii]dentity"):
        module.main(arguments(inputs, entrypoint))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_changed_inputs_are_rejected_after_lock_before_model_loading(
    inputs,
    monkeypatch,
    entrypoint,
):
    module = importlib.import_module(entrypoint)
    model_loader = Mock(side_effect=AssertionError("Model loaded before locked revalidation"))
    monkeypatch.setattr(module.llada, "load_model_and_tokenizer", model_loader)

    @contextmanager
    def lock_after_another_writer_changed_data(out):
        with lock_out_dir(out):
            path = inputs["data"] / "train.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            yield

    monkeypatch.setattr(module, "lock_out_dir", lock_after_another_writer_changed_data)
    with pytest.raises(RuntimeError, match="Dataset checksum mismatch"):
        module.main(arguments(inputs, entrypoint))
    model_loader.assert_not_called()
    traceback_file = "logs/error_traceback.txt" if entrypoint == "train" else "error_traceback.txt"
    assert (inputs["out"] / traceback_file).is_file()
    assert not (inputs["out"] / "invocation.json").exists()


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_competing_writer_cannot_change_locked_run(inputs, monkeypatch, entrypoint):
    module = importlib.import_module(entrypoint)
    model_loader = Mock(side_effect=AssertionError("Competing worker loaded a model"))
    monkeypatch.setattr(module.llada, "load_model_and_tokenizer", model_loader)
    with lock_out_dir(inputs["out"]):
        (inputs["out"] / "sentinel.json").write_text('{"owner":"first worker"}\n')
        (inputs["out"] / "error_traceback.txt").write_text("Owner's earlier traceback\n")
        before = {p.name: p.read_bytes() for p in inputs["out"].iterdir()}
        with pytest.raises(RuntimeError, match="Another worker owns this output directory"):
            module.main(arguments(inputs, entrypoint))
        after = {p.name: p.read_bytes() for p in inputs["out"].iterdir()}
    assert after == before
    model_loader.assert_not_called()
