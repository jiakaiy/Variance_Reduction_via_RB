"""Data/reward regressions for the actual uploaded R5 behavior."""

import json
from pathlib import Path

import pytest

from rb_diffusion_rl.data.datasets import load_split, load_training_data, split_dataset, write_data
from rb_diffusion_rl.rewards.scoring import rewards_per_func, agrpo_format_score, grade_completions
from rb_diffusion_rl.rewards.numeric import parse_number
from rb_diffusion_rl.rewards.countdown import extract_answer

COUNTDOWN = {
    "dataset": "countdown",
    "id": "fixture",
    "numbers": [5, 41, 68],
    "target": 22,
}


@pytest.mark.parametrize(
    "text,correct",
    [
        ("<answer>68-41-5=22</answer>", 1),
        ("<answer>68-41-5=99</answer>", 0),
        ("<answer>68-41-5</answer>", 1),
        ("<answer>22=68-41-5</answer>", 1),
        ("Reasoning.\n```\n68-41-5=22\n```", 1),
        ("Reasoning.\n68-41-5=22", 1),
        ("<Answer>68 − 41 − 5 = 22</Answer>", 1),
        ("<answer>68-41-5</answer>\nExplanation.", 1),
        ("<answer>68-41-5=22=22</answer>", 0),
        ("<answer>22</answer>", 0),
        ("<answer>68-41-5+0=22</answer>", 0),
        ("<answer>68-41-5=22</answer><answer>1</answer>", 0),
        ("<answer>__import__('os').system('x')=22</answer>", 0),
        ("Earlier correct: 68-41-5=22\n<answer>68+41+5</answer>", 0),
        ("Earlier correct: 68-41-5=22\nI am not sure.", 0),
        ("<answer>68**41-5</answer>", 0),
        ("<answer>68//41-5</answer>", 0),
        ("<answer>68.0-41-5</answer>", 0),
    ],
)
def test_all_rewards_share_independent_math_accuracy(text, correct):
    for result in rewards_per_func(text, COUNTDOWN, shaping_weight=0.05).values():
        assert result["correct"] == correct


def test_agrpo_safe_scale_and_training_correctness_are_preserved():
    good = grade_completions("<answer>68-41-5=22</answer>", COUNTDOWN, "agrpo_style_safe", shaping_weight=0.05)
    assert good["agrpo_native_scale_reward"] == 4
    assert good["reward"] == 4 / 3
    without_equation = grade_completions("<answer>68-41-5</answer>", COUNTDOWN, "agrpo_style_safe", shaping_weight=0.05)
    assert without_equation["correct"] == 1
    assert without_equation["reward"] == 0
    bad = grade_completions("<answer>68+41+5=22</answer>", COUNTDOWN, "agrpo_style_safe", shaping_weight=0.05)
    assert bad["correct"] == 0 and bad["reward"] == pytest.approx(1 / 3)
    false_rhs = "<answer>68-41-5=99</answer>"
    assert agrpo_format_score(false_rhs, COUNTDOWN)["raw_correctness"] == 3
    assert grade_completions(false_rhs, COUNTDOWN, "agrpo_style_safe", shaping_weight=0.05)["training_reward_correctness"] == 0


def test_exact_fraction_and_operand_multisets():
    task = {**COUNTDOWN, "numbers": [3, 6, 10], "target": 5}
    assert grade_completions("<answer>3/6*10=5</answer>", task, reward_function="outcome", shaping_weight=0.05)["correct"] == 1
    assert grade_completions("<answer>3/6*10=5.00001</answer>", task, reward_function="outcome", shaping_weight=0.05)["correct"] == 0
    repeated = {**COUNTDOWN, "numbers": [2, 2, 3], "target": 7}
    assert grade_completions("<answer>2+2+3=7</answer>", repeated, reward_function="outcome", shaping_weight=0.05)["correct"] == 1
    assert grade_completions("<answer>2+3=7</answer>", repeated, reward_function="outcome", shaping_weight=0.05)["correct"] == 0


def test_r4_shaping_cap_and_target_blind_extraction():
    for text in [
        "<answer>68-41+5=22</answer>",
        "<answer>1+21=22</answer>",
        "<answer></answer>",
        "<answer>22</answer>",
    ]:
        result = grade_completions(text, COUNTDOWN, "r4_shaped", shaping_weight=0.05)
        assert 0 <= result["reward"] - result["correct"] <= 0.05 + 1e-12
    text = "<answer>68-41-5=22</answer>"
    a, b = grade_completions(text, COUNTDOWN, reward_function="outcome", shaping_weight=0.05), grade_completions(text, {**COUNTDOWN, "target": 23}, reward_function="outcome", shaping_weight=0.05)
    assert a["extracted"] == b["extracted"] == extract_answer(text)["field"]
    assert a["correct"] == 1 and b["correct"] == 0


def test_gsm_numeric_path_and_profile_restriction():
    task = {"dataset": "gsm8k", "answer": "1,200.00"}
    assert grade_completions("Reasoning\n<answer>1200</answer>", task, reward_function="outcome", shaping_weight=0.05)["correct"] == 1
    assert parse_number("1/2") == parse_number(".5")
    assert grade_completions("Earlier 1200\n<answer>1</answer>", task, reward_function="outcome", shaping_weight=0.05)["correct"] == 0
    with pytest.raises(ValueError):
        grade_completions("<answer>1200</answer>", task, "agrpo_style_safe", shaping_weight=0.05)


def test_countdown_split_matches_uploaded_80_10_10_protocol():
    rows = [{"nums": [i + 1, 2, 3], "target": i + 5} for i in range(30)]
    rows.append({"nums": [3, 2, 1], "target": 5})
    splits, meta = split_dataset(rows, [], "countdown")
    assert {k: len(v) for k, v in splits.items()} == {"train": 24, "validation": 3, "test": 3}
    assert meta["duplicate_train_rows"] == 1
    assert splits == split_dataset(list(reversed(rows)), [], "countdown")[0]
    keys = {k: {x["id"] for x in v} for k, v in splits.items()}
    assert not (
        keys["train"] & keys["validation"]
        or keys["train"] & keys["test"]
        or keys["validation"] & keys["test"]
    )


def test_gsm_duplicate_and_official_test_overlap_removed():
    train = [{"question": f"Question {i}", "answer": "reason\n#### 1"} for i in range(20)]
    train.append({"question": "  question  1 ", "answer": "#### 1"})
    test = [
        {"question": "Question 1", "answer": "#### 1"},
        {"question": "Never train", "answer": "#### 2"},
    ]
    splits, meta = split_dataset(train, test, "gsm8k")
    assert meta["duplicate_train_rows"] == 1 and meta["train_test_overlap_removed"] == 1
    assert len(splits["test"]) == 2
    assert not {r["id"] for r in splits["train"]} & {r["id"] for r in splits["test"]}
    with pytest.raises(ValueError):
        split_dataset(
            [{"question": "Q", "answer": "#### 1"}, {"question": "q", "answer": "#### 2"}],
            test,
            "gsm8k",
        )


def test_data_integrity_and_fixed_validation_count(tmp_path):
    from tests.helpers import config

    rows = [{"nums": [i + 1, 2, 3], "target": i + 5} for i in range(30)]
    splits, meta = split_dataset(rows, [], "countdown")
    write_data(tmp_path, splits, meta)
    assert load_split(tmp_path, "train") == splits["train"]
    assert load_split(tmp_path, "test") == splits["test"]
    assert load_split(tmp_path, "validation", 30) == splits["validation"]
    with pytest.raises(ValueError, match="exactly 30 validation"):
        load_training_data(tmp_path, config(dataset="countdown", num_eval_tasks=30))
    with pytest.raises(FileExistsError):
        write_data(tmp_path, splits, meta)
    with (tmp_path / "train.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError):
        load_split(tmp_path, "train")


def test_reward_dictionaries_equal_frozen_original_outputs():
    fixture = Path(__file__).parent / "fixtures" / "r5_reward_outputs.json"
    cases = json.loads(fixture.read_text())["cases"]
    for case in cases:
        actual = grade_completions(case["text"], case["task"], case["profile"], case["weight"])
        assert actual == case["expected"]
