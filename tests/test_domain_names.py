import copy
import json

import numpy as np
import pytest

from rb_diffusion_rl.config import Config
from rb_diffusion_rl import rollout
from rb_diffusion_rl.rewards.scoring import REWARD_FUNCTIONS, grade_completions, rloo_advantages
from rb_diffusion_rl.runtime import save_rng
from tests.helpers import compare_exact, config, tiny_model


@pytest.mark.parametrize("old,new,value", [
    ("lora_rank", "lora_r", 3),
    ("lora_targets", "lora_target_modules", ["q_proj", "v_proj"]),
    ("activation_checkpointing", "gradient_checkpointing", False),
    ("token_temperature", "temperature", 0.73),
])
def test_config_has_one_current_name(tmp_path, old, new, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({new: value}))
    resolved = Config.load(path)
    assert getattr(resolved, new) == (tuple(value) if isinstance(value, list) else value)
    assert old not in resolved.dict()
    with pytest.raises(ValueError, match="known_key"):
        Config.load(path, [f"{old}=1"])
    path.write_text(json.dumps({old: value}))
    with pytest.raises(ValueError, match="Unknown configuration fields"):
        Config.load(path)


def test_serialization_and_profile_scoring_reuse_existing_completions(monkeypatch):
    args = config(dataset="countdown", num_generations=2)
    model = tiny_model(args)
    task = {"dataset": "countdown", "id": "0", "numbers": [5, 41, 68], "target": 22}
    group = rollout.generate_completions(model, task, args, 415)
    for trajectory, completion in zip(group.trajectories, (
        "<answer>68-41-5=22</answer>", "<answer>68-41+5=22</answer>"
    )):
        trajectory.completion = completion
        trajectory.reward_info = grade_completions(completion, group.task, "outcome", args.shaping_weight)
    group.advantages = rloo_advantages([t.reward_info["reward"] for t in group.trajectories])
    expected = copy.deepcopy(rollout.group_to_dict(group, actions=True))
    before_rng = save_rng()

    def unexpected(*args, **kwargs):
        pytest.fail("Serializing/scoring existing completions must not generate or decode")

    monkeypatch.setattr(rollout, "generate_completions", unexpected)
    monkeypatch.setattr(model, "get_logits", unexpected)
    monkeypatch.setattr(model, "decode", unexpected)
    rows = rollout.rescore_group(group, args)
    assert tuple(rows) == REWARD_FUNCTIONS
    for profile, row in rows.items():
        scores = [grade_completions(t.completion, group.task, profile, args.shaping_weight)
                  for t in group.trajectories]
        for answer, trajectory, score in zip(row["answers"], group.trajectories, scores):
            assert answer == {"completion_ids": trajectory.completion_ids,
                              "text": trajectory.completion, **score}
        np.testing.assert_array_equal(row["advantages"], rloo_advantages([s["reward"] for s in scores]))
        assert row["reward_function"] == profile
    assert rollout.group_to_dict(group, actions=True) == expected
    compare_exact(save_rng(), before_rng)
