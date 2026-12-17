"""Single reward setting and scientific identity independent of run budgets."""

from dataclasses import replace
import json

import pytest
from rb_diffusion_rl.config import Config
from rb_diffusion_rl.runtime import json_hash


@pytest.mark.parametrize(
    "setting",
    [
        dict(dataset="gsm8k", reward_function="agrpo_style_safe"),
        dict(max_completion_length=0),
        dict(block_length=0),
        dict(quadrature_nodes=0),
        dict(lora_r=0),
        dict(eval_bootstrap=0),
        dict(learning_rate=-1),
        dict(temperature=float("nan")),
        dict(selection_temperature=float("inf")),
        dict(adam_betas=(0.9, 1.0)),
        dict(mode="time", time_budget_seconds=0),
        dict(skip_all_zero_backward="false"),
        dict(gradient_checkpointing="false"),
    ],
)
def test_invalid_config_rejected(setting):
    with pytest.raises(ValueError):
        Config(**setting).validate()


@pytest.mark.parametrize(
    "field", ["dataset", "arm", "mode", "prompt_template", "reward_function", "wandb_mode"]
)
def test_invalid_choice_rejected(field):
    with pytest.raises(ValueError, match=field):
        Config(**{field: "unknown"}).validate()


@pytest.mark.parametrize("field", ["session_walltime_seconds", "shutdown_margin_seconds"])
def test_session_duration_is_not_a_boolean(field):
    with pytest.raises(ValueError, match=field):
        Config(**{field: True}).validate()


def test_config_roundtrip_single_reward_and_unknown_override(tmp_path):
    base = Config()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(base.dict()))
    got = Config.load(path, ["arm=B", "reward_function=agrpo_style_safe", "wandb_mode=offline"])
    assert got.estimator == "retained" and got.sampler == "candidate"
    assert got.reward_function == "agrpo_style_safe"
    assert "reward_profile" not in got.dict() and "reward_mode" not in got.dict()
    path.write_text(json.dumps(got.dict()))
    assert Config.load(path) == got
    with pytest.raises(ValueError, match="known_key"):
        Config.load(path, ["unknown=1"])


@pytest.mark.parametrize(
    "field",
    [
        "countdown_protocol",
        "quadrature_backend",
        "reward_mode",
        "reward_profile",
        "persistence",
        "output_layout",
        "save_every",
        "require_gates",
        "probe_tasks",
        "probe_groups",
        "probe_directions",
        "reward_survey_prompts",
        "bootstrap",
        "group_size",
        "prompts_per_step",
        "completion_length",
        "keep",
        "max_prompt_tokens",
        "support",
        "max_updates",
    ],
)
def test_obsolete_settings_are_explicitly_rejected(tmp_path, field):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({field: 1}))
    with pytest.raises(ValueError, match="Unknown configuration fields"):
        Config.load(path)


def test_only_operational_changes_preserve_scientific_config():
    base = Config()
    changed = replace(
        base,
        max_steps=6000,
        time_budget_seconds=36000,
        session_walltime_seconds=28800,
        shutdown_margin_seconds=600,
        wandb_mode="offline",
        wandb_project="cpu-test-only",
    )
    assert json_hash(base.scientific_dict()) == json_hash(changed.scientific_dict())
    for name, value in [
        ("learning_rate", 6e-6),
        ("num_generations", 4),
        ("reward_function", "r4_shaped"),
        ("num_eval_generations", 1),
        ("quadrature_logp_tolerance", 1e-5),
    ]:
        assert json_hash(replace(base, **{name: value}).scientific_dict()) != json_hash(
            base.scientific_dict()
        )


def test_json_configs_only_specify_explicit_overrides():
    from pathlib import Path

    defaults = json.loads(json.dumps(Config().dict()))
    for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.json"):
        values = json.loads(path.read_text())
        assert all(key == "dataset" or value != defaults[key] for key, value in values.items())
        assert Config.load(path).dict()["dataset"] == values["dataset"]


def test_default_experiments_use_candidate_and_c_remains_available():
    from pathlib import Path

    assert Config().eval_samplers == ("candidate",)
    for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.json"):
        cfg = Config.load(path)
        assert cfg.arm in ("A", "B")
        assert cfg.eval_samplers == ("candidate",)
    cfg = Config(arm="C", eval_samplers=("state_only",)).validate()
    assert cfg.sampler == "state_only" and cfg.estimator == "retained"
