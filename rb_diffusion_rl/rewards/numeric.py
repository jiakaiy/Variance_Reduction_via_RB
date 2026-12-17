"""No eval, no symbolic execution, no scanning reasoning for the expected answer."""

from __future__ import annotations
import re
from fractions import Fraction

_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/[+-]?\d+)?"


def parse_number(text):
    t = text.strip()
    if len(t) > 100 or not re.fullmatch(_NUMBER, t):
        raise ValueError("Not a bounded scalar number")
    t = t.replace(",", "")
    if "/" in t:
        a, b = t.split("/")
        return Fraction(a) / Fraction(b)
    return Fraction(t)


def extract_answer(text):
    if len(text) > 100000:
        return None, False
    opens = len(re.findall(r"<answer>", text, re.I))
    closes = len(re.findall(r"</answer>", text, re.I))
    if opens or closes:
        if opens != 1 or closes != 1:
            return None, False
        m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.I | re.S)
        if not m or text[m.end() :].strip():
            return None, False
        return m.group(1).strip(), True
    m = re.search(r"(?:^|\n)####\s*([^\n]+)\s*$", text)
    if m:
        return m.group(1).strip(), False
    m = re.search(r"\\boxed\{([^{}]+)\}\s*[.!]?\s*$", text)
    if m:
        return m.group(1).strip(), False
    t = text.strip()
    if re.fullmatch(_NUMBER, t):
        return t, False
    return None, False


def verify_gsm8k(text, task):
    field, formatted = extract_answer(text)
    valid = False
    correct = False
    if field is not None:
        try:
            correct = parse_number(field) == parse_number(str(task["answer"]))
            valid = True
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            pass
    return {
        "correct": float(correct),
        "valid": float(valid),
        "formatted": float(formatted),
        "reward": float(correct),
        "extracted": field,
    }
