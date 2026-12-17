"""Prompt templates for training and evaluation."""

from __future__ import annotations

PROMPT_TEMPLATES = ("original_r4", "agrpo_adapted")
# Faithful mathematical content, explicitly not byte-identical AGRPO prompting.
SYSTEM_PROMPT = (
    "Solve the Countdown problem using each provided number exactly once. "
    "Allowed operators are +, -, *, / and parentheses. Think systematically and "
    "check the arithmetic. Put your reasoning in <think> and </think>. "
    "Then output one final equation in <answer> and </answer>, with no text after it.\n"
    "Example:\nTarget: 67\nNumbers: [17, 18, 5]\n"
    "<think>17 * 5 = 85, and 85 - 18 = 67. Each number is used once.</think>\n"
    "<answer>17 * 5 - 18 = 67</answer>"
)


def create_prompt(task, prompt_template):
    if task["dataset"] == "countdown" and prompt_template == "agrpo_adapted":
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Target: {task['target']}\nNumbers: {task['numbers']}"},
        ]

    if task["dataset"] == "countdown" and "question" not in task:
        # Historical original_r4 wording for the prepared numbers/target schema.
        message = (
            f"Use each of these numbers exactly once: {task['numbers']}. "
            f"Use +, -, *, / and parentheses to reach {task['target']}. "
            "You may show brief reasoning to solve the problem. At the end, provide exactly "
            "one arithmetic expression using each given number once, enclosed in <answer> "
            "and </answer>. Do not include any text after the closing tag."
        )
    else:
        message = (
            task["question"]
            + "\nExplain briefly and put the final numeric answer inside <answer>...</answer>."
        )
    return [{"role": "user", "content": message}]
