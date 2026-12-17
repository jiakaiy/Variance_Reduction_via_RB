"""CPU checks of batch boundaries, independent actions and frozen supports."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from rb_diffusion_rl.data.prompts import SYSTEM_PROMPT, create_prompt
from rb_diffusion_rl.policy.sampling import sample_action, topk_candidates
from rb_diffusion_rl.rollout import (
    generate_completions, gap_counts, group_to_dict, sampler_diagnostics,
)
from rb_diffusion_rl.runtime import derive_seed
from tests.helpers import config, task, tiny_model


def test_prompt_template_options_tokens_and_length_are_preserved():
    cfg = config(dataset="countdown", prompt_template="agrpo_adapted")
    model = tiny_model(cfg)
    model.tokenizer.apply_chat_template = Mock(return_value=(3, 6, 2))
    problem = {"dataset": "countdown", "id": "q", "target": 22, "numbers": [5, 41, 68]}
    assert model.tokenize_prompt(problem) == [3, 6, 2]
    model.tokenizer.apply_chat_template.assert_called_once_with(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Target: 22\nNumbers: [5, 41, 68]"},
        ],
        add_generation_prompt=True, tokenize=True,
    )
    with pytest.raises(ValueError, match="cannot be truncated"):
        model.tokenize_prompt(problem, replace(cfg, max_prompt_length=2))
    assert create_prompt(problem, "original_r4") == [{
        "role": "user",
        "content": (
            "Use each of these numbers exactly once: [5, 41, 68]. Use +, -, *, / and parentheses "
            "to reach 22. You may show brief reasoning to solve the problem. At the end, provide "
            "exactly one arithmetic expression using each given number once, enclosed in <answer> "
            "and </answer>. Do not include any text after the closing tag."
        ),
    }]
    message = "Q\nExplain briefly and put the final numeric answer inside <answer>...</answer>."
    for example in (task(), problem):
        assert create_prompt({**example, "question": "Q"}, "original_r4") == [
            {"role": "user", "content": message}
        ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_topk_preserves_input_and_handles_exact_tie(dtype):
    cfg = config(top_k=2)
    logits = torch.tensor(
        [[[7, 3, 99, 3, 2], [8, 5, 99, 4, 1]], [[1, 2, 99, 5, 8], [3, 3, 99, 3, 1]]],
        dtype=dtype, requires_grad=True,
    )
    before = logits.detach().clone()
    values, ids, mass, gap = topk_candidates(logits, cfg, 2)
    assert torch.equal(logits, before) and not (ids == 2).any()
    assert all(not t.requires_grad and t.device.type == "cpu" for t in (values, ids, mass, gap))
    assert values.shape == ids.shape == (2, 2, 2)
    assert gap.tolist() == [[0, 1], [3, 0]]
    full = before.double()
    full[..., 2] = -torch.inf
    expected = torch.softmax(full / cfg.temperature, -1).gather(-1, ids).sum(-1)
    torch.testing.assert_close(mass, expected)
    torch.testing.assert_close(values, full.gather(-1, ids))
    for row in range(2):
        one = topk_candidates(logits[row], cfg, 2)
        for actual, batched in zip(one, (values, ids, mass, gap)):
            torch.testing.assert_close(actual, batched[row])


@pytest.mark.parametrize("sampler", ["candidate", "state_only"])
@pytest.mark.parametrize("batch_size", [2, 3, 16])
def test_independent_global_seeds_multiblock_overrides_and_ragged_batches(sampler, batch_size):
    cfg = config(
        generation_batch_size=batch_size, arm="C" if sampler == "candidate" else "A",
        max_completion_length=8, num_generations=8,
    )
    model = tiny_model(cfg)
    rng = torch.get_rng_state().clone()
    sequential = generate_completions(
        model, task(), replace(cfg, generation_batch_size=1), 123, sampler, 5, "r4_shaped"
    )
    shapes = []
    hook = model.model.register_forward_pre_hook(
        lambda _, args, kwargs: shapes.append(tuple(kwargs["input_ids"].shape)), with_kwargs=True
    )
    group = generate_completions(model, task(), cfg, 123, sampler, 5, "r4_shaped")
    hook.remove()
    assert shapes == [
        (min(5 - offset, batch_size), 11) for offset in range(0, 5, batch_size) for _ in range(4)
    ]
    assert group.sampler == sampler != cfg.sampler
    assert cfg.num_generations == 8 and len(group.trajectories) == 5
    assert torch.equal(torch.get_rng_state(), rng)
    np.testing.assert_array_equal(group.advantages, sequential.advantages)
    assert group_to_dict(group)["answers"] == group_to_dict(sequential)["answers"]
    for i, trajectory in enumerate(group.trajectories):
        assert trajectory.reward_info["r5_reward_profile"] == "r4_shaped"
        state = torch.tensor([1, 2, 3] + [model.mask_id] * 8)
        for step_idx, step in enumerate(trajectory.steps):
            assert torch.equal(step.input_ids, state)
            left = 3 + 4 * (step_idx // 2)
            assert step.positions.tolist() == [
                p for p in range(left, left + 4) if state[p] == model.mask_id
            ]
            generator = torch.Generator().manual_seed(derive_seed("action", 123, i, step_idx))
            expected = sample_action(
                step.cand_logits, 2, generator, cfg.temperature, cfg.selection_temperature,
                sampler == "state_only",
            )
            assert (step.sampled_idx, step.selected) == expected
            for j in step.selected:
                state[step.positions[j]] = step.cand_ids[j, step.sampled_idx[j]]
        assert state[3:].tolist() == trajectory.completion_ids


def test_shards_use_global_indices_and_defer_rloo_even_on_rank_zero():
    cfg = config(num_generations=5, generation_batch_size=3)
    model = tiny_model(cfg)
    full = generate_completions(model, task(), cfg, 124)
    answers = []
    for first, count in [(0, 2), (2, 3), (5, 0)]:
        shard = generate_completions(
            model, task(), cfg, 124, num_generations=count, rollout_start=first
        )
        assert shard.advantages.size == 0
        answers.extend(group_to_dict(shard)["answers"])
    assert answers == group_to_dict(full)["answers"]
    with pytest.raises(ValueError, match="shard"):
        generate_completions(model, task(), cfg, 124, num_generations=0)


def test_replay_mixed_active_counts_matches_single_state_logits_and_backward():
    cfg = config(lora_r=128, lora_alpha=256)
    model = tiny_model(cfg)
    assert all(model.model.get_submodule(n).scale == 2 for n in model.target_modules)
    first, second = generate_completions(model, task(), cfg, 21).trajectories[:2]
    steps = [first.steps[0], second.steps[1]]
    states = torch.stack([s.input_ids for s in steps])
    rows = torch.tensor([0, 0, 0, 0, 1, 1])
    columns = torch.cat([s.positions for s in steps])
    ids = torch.cat([s.cand_ids for s in steps])
    packed = model.get_candidate_logits(states, (rows, columns), ids)
    single = torch.cat([
        model.get_candidate_logits(s.input_ids, s.positions, s.cand_ids) for s in steps
    ])
    assert packed.shape == (6, cfg.top_k)
    torch.testing.assert_close(packed, single)
    params = [p for _, p in model.lora_params]
    expected = torch.autograd.grad(single.sum(), params)
    actual = torch.autograd.grad(packed.sum(), params)
    torch.testing.assert_close(actual, expected)
    assert any(g.count_nonzero() for g in actual)


def test_gap_counts_include_all_positions_and_ignore_invalid_cutoffs():
    with pytest.raises(ValueError, match="non-MASK"):
        tiny_model(config(top_k=17))
    cfg = config(top_k=16, num_generations=2)
    group = generate_completions(tiny_model(cfg), task(), cfg, 55)
    # Full non-MASK support has no eligible (K+1)-st alternative.
    assert gap_counts(group) == (0, 0)
    assert sampler_diagnostics(group, cfg)["topk_cutoff_gap_min"] is None
    first, second = group.trajectories
    first.steps[0].topk_gap = [0.0, 0, 0, 1e-300]
    first.steps[1].topk_gap = [None, -1]
    second.steps[0].topk_gap = [float("nan"), float("-inf"), 4, 1]
    second.steps[1].topk_gap = [3, 4]
    assert gap_counts(group) == (5, 3)
    assert sampler_diagnostics(group, cfg)["topk_cutoff_gap_min"] == 0
    data = group_to_dict(group, actions=True)
    assert data["answers"][0]["actions"][1]["topk_gap"] == [None, None]
    json.dumps(data, allow_nan=False)
    del first.steps[0].topk_gap
    second.steps[1].topk_gap = None
    assert gap_counts(group) == (2, 0)
    assert sampler_diagnostics(group, cfg)["topk_cutoff_gap_min"] == 1
