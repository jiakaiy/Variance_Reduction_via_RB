"""Versioned reward functions. All headline correctness uses unchanged R4 verifier.

AGRPO source inspected: probablyabot/agrpo rewards.py (retrieved 2026-11-04).
Its correctness checks the LHS only, even for a false written RHS. The
agrpo_style_safe reward function is a declared SAFE ADAPTATION, not an exact reproduction.
Original-format components are reported offline for audit. Never execute eval.
"""

from __future__ import annotations
from collections import Counter
from fractions import Fraction
import re
import numpy as np
from rb_diffusion_rl.rewards.countdown import evaluate_equation

from rb_diffusion_rl.rewards.numeric import verify_gsm8k
from rb_diffusion_rl.rewards.countdown import compute_score


REWARD_FUNCTIONS = ("outcome", "r4_shaped", "agrpo_style_safe")
TAG = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
EXPR = re.compile(r"^[\d\s+\-*/()]+$")


def agrpo_format_score(completion, task):
    """Auditable finite arithmetic-domain reimplementation, NOT math_verify.

    Reproduces AGRPO's first-tag, first-LHS/last-RHS format logic and its
    ignored-RHS correctness behavior. This is a reporting diagnostic only.
    Accepted arithmetic is restricted to R4's safe integer-literal AST domain;
    e.g. unsupported symbolic syntax is not claimed equivalent to math_verify.
    """
    m = TAG.search(completion)
    out = {
        "raw_correctness": 0.0,
        "raw_format": 0.0,
        "rhs_is_target": False,
        "lhs_characters_valid": False,
        "lhs_number_multiset_valid": False,
        "has_equality": False,
        "multiple_equalities": False,
        "semantics": "AGRPO source logic within safe arithmetic domain; ignores RHS for correctness",
    }
    if not m or "=" not in m.group(1):
        return out
    chunks = m.group(1).split("=")
    lhs = chunks[0].strip()
    rhs = chunks[-1].strip()
    out["has_equality"] = True
    out["multiple_equalities"] = len(chunks) > 2
    rhs_ok = rhs.isdigit() and int(rhs) == task["target"]
    syntax = EXPR.fullmatch(lhs) is not None
    digits = [int(v) for v in re.findall(r"\d+", lhs)]
    nums = Counter(digits) == Counter(task["numbers"])
    out.update(
        rhs_is_target=bool(rhs_ok), lhs_characters_valid=syntax, lhs_number_multiset_valid=nums
    )
    out["raw_format"] = sum((rhs_ok, syntax, nums)) / 3.0 - (0.5 if len(chunks) > 2 else 0.0)
    detail = evaluate_equation(lhs)
    if nums and detail["value"] is not None and detail["value"] == Fraction(task["target"]):
        out["raw_correctness"] = 3.0
    return out


def _apply_reward_function(completion, task, base, reward_function, weight):
    if reward_function not in REWARD_FUNCTIONS or not 0 <= weight <= 0.05:
        raise ValueError("Invalid reward setting")
    if reward_function == "agrpo_style_safe" and task["dataset"] != "countdown":
        raise ValueError("AGRPO-style Countdown reward requires Countdown")
    result = dict(base)
    result["r5_reward_profile"] = reward_function
    if task["dataset"] == "countdown":
        components = dict(base["reward_components"])
        result["reward_components"] = components
        result["reward_profile"] = "shaped" if reward_function == "r4_shaped" else "outcome"
        if reward_function == "r4_shaped" and "normalized_expression" in base:
            components.update(
                syntax=weight * 0.2 * base["syntax_valid"],
                numbers=weight * 0.3 * base["numbers_valid"],
                validity=weight * 0.4 * base["valid"],
                format=weight * 0.1 * float(base["syntax_valid"] and base["formatted"]),
            )
            result["reward"] = sum(components.values())
    elif reward_function == "r4_shaped":
        result["reward"] += weight * (
            0.5 * base["valid"] + 0.5 * float(base["valid"] and base["formatted"])
        )
    if reward_function == "agrpo_style_safe":
        reference = agrpo_format_score(completion, task)
        tagged = base["extraction_source"] == "answer_tag"
        usable = tagged and reference["has_equality"] and not reference["multiple_equalities"]
        full = bool(usable and base["correct"])
        format_score = max(0.0, reference["raw_format"]) if usable else 0.0
        reward = 3.0 * float(full) + format_score
        result.update(
            reward=reward / 3.0,
            agrpo_native_scale_reward=reward,
            reward_normalization="divide by 3: outcome coefficient = 1; format cap = 1/3",
            training_reward_correctness=float(full),
            reward_components={"outcome": float(full), "format_validity": format_score / 3.0},
            agrpo_reference_diagnostic=reference,
        )
    return result


def grade_completions(completion, task, reward_function, shaping_weight):
    score_function = compute_score if task["dataset"] == "countdown" else verify_gsm8k
    return _apply_reward_function(completion, task, score_function(completion, task), reward_function, shaping_weight)


def rewards_per_func(completion, task, shaping_weight):
    score_function = compute_score if task["dataset"] == "countdown" else verify_gsm8k
    base = score_function(completion, task)
    reward_functions = REWARD_FUNCTIONS if task["dataset"] == "countdown" else REWARD_FUNCTIONS[:2]
    return {name: _apply_reward_function(completion, task, base, name, shaping_weight) for name in reward_functions}


def rloo_advantages(rewards):
    """Subtract the mean reward of the other trajectories in the same prompt group."""
    rewards = np.asarray(rewards, dtype=np.float64)
    if len(rewards) < 2 or not np.isfinite(rewards).all():
        raise ValueError("Need at least two finite rewards")
    return rewards - (rewards.sum() - rewards) / (len(rewards) - 1)
