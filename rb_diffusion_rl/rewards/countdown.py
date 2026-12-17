"""Countdown answer_v4: target-blind extraction, bounded AST/Fraction verification.

Versioned protocol, not a search for any correct equation in the reasoning.
One explicit <answer> field has precedence, even when it is wrong. No repairs of
missing tags, operands, or parentheses. Strict formatting is a separate metric.
The untagged fallback inspects ONLY the final complete line/block.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from fractions import Fraction

from rb_diffusion_rl.rewards.numeric import parse_number

PROTOCOL = "answer_v4"
_PAIR = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
_MARKER = re.compile(r"<\s*/?\s*answer\b", re.I)
_SCALAR = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:/[+-]?[0-9]+)?")
_ALLOWED = re.compile(r"[0-9+*/()\-\s]+")


class InvalidExpression(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _unwrap(raw):
    """Remove display syntax only. Never insert/change arithmetic tokens."""
    s = raw.strip()
    for _ in range(4):
        previous = s
        if s.endswith("."):
            s = s[:-1].rstrip()  # Countdown literals are integers; prose terminator.
        if s.startswith("```"):
            m = re.fullmatch(r"```(?:[A-Za-z][A-Za-z0-9_-]*)?\s*\n(.*?)\n?```", s, re.S)
            if not m:
                m = re.fullmatch(r"```\s+([0-9\s+*/()=.,\-]+)\s*```", s, re.S)
            if not m:
                raise InvalidExpression("malformed_code_wrapper")
            s = m.group(1).strip()
        elif s.startswith("`") and s.endswith("`") and s.count("`") == 2:
            s = s[1:-1].strip()
        elif s.startswith("\\[") and s.endswith("\\]"):
            s = s[2:-2].strip()
        elif s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2].strip()
        elif s.startswith("$$") and s.endswith("$$") and s.count("$") == 4:
            s = s[2:-2].strip()
        elif s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            s = s[1:-1].strip()
        elif s.startswith("\\boxed{") and s.endswith("}") and s.count("{") == s.count("}") == 1:
            s = s[7:-1].strip()
        if s == previous:
            break
    s = s.translate(str.maketrans({"−": "-", "–": "-", "×": "*", "·": "*", "÷": "/"}))
    for a, b in [
        ("\\left", ""),
        ("\\right", ""),
        ("\\times", "*"),
        ("\\cdot", "*"),
        ("\\div", "/"),
        ("\\,", " "),
        ("\\!", ""),
    ]:
        s = s.replace(a, b)
    return s.strip()


def extract_answer(text):
    """No target/numbers arguments: final answer selection cannot use correctness."""
    result = {
        "field": None,
        "source": "none",
        "tagged": False,
        "strict_formatted": False,
        "trailing_text": False,
        "extraction_error": None,
    }
    if not isinstance(text, str) or len(text) > 100000:
        result["extraction_error"] = "text_limit"
        return result
    s = text.strip()
    markers = _MARKER.findall(s)
    if markers:
        # One complete pair uses both markers. Reject extra or malformed tags.
        p = _PAIR.search(s) if len(markers) == 2 else None
        if p is None:
            result["extraction_error"] = "ambiguous_or_malformed_answer_tags"
            return result
        field = p.group(1).strip()
        if not field:
            result["extraction_error"] = "empty_answer"
            return result
        trailing_text = p.end() < len(s)  # s already has trailing whitespace stripped.
        result.update(
            field=field,
            source="answer_tag",
            tagged=True,
            strict_formatted=not trailing_text,
            trailing_text=trailing_text,
        )
        return result
    # A complete terminal fenced block, never a correctly-scored block selected from the middle.
    if s.endswith("```"):
        blocks = list(re.finditer(r"```[^\n]*\n(.*?)```", s, re.S))
        if s.count("```") != 2 or len(blocks) != 1 or blocks[0].end() != len(s):
            result["extraction_error"] = "ambiguous_or_malformed_code_blocks"
            return result
        result.update(field=blocks[0].group(1).strip(), source="terminal_code_block")
        return result
    if s.endswith("\\]"):
        i = s.rfind("\\[")
        if i >= 0 and s.count("\\[") == s.count("\\]") == 1:
            result.update(field=s[i:], source="terminal_display_math")
            return result
    # Only the last non-empty line. Do not inspect an earlier line if this fails.
    last = s.splitlines()[-1].strip() if s else ""
    last = re.sub(r"^(?:####\s*|(?:Final\s+answer|Answer)\s*:\s*)", "", last, flags=re.I)
    try:
        normalized = _unwrap(last)
        if len(normalized) <= 256 and re.fullmatch(r"[0-9+*/()=.,\-\s]+", normalized):
            result.update(field=last, source="terminal_line")
            return result
    except InvalidExpression:
        pass
    result["extraction_error"] = "no_unambiguous_final_field"
    return result


def _outer_parentheses(s):
    if not (s.startswith("(") and s.endswith(")")):
        return False
    depth = 0
    for i, c in enumerate(s):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if depth < 0 or (depth == 0 and i < len(s) - 1):
            return False
    return depth == 0


def split_equation(raw):
    s = _unwrap(raw)
    if not s or len(s) > 256:
        raise InvalidExpression("answer_length_limit")
    if "=" not in s:
        return s, None
    while _outer_parentheses(s):
        s = s[1:-1].strip()
    if s.count("=") != 1:
        raise InvalidExpression("multiple_equalities")
    left, right = (x.strip() for x in s.split("="))
    ls = bool(_SCALAR.fullmatch(left))
    rs = bool(_SCALAR.fullmatch(right))
    if rs and not ls:
        expr, number = left, right
    elif ls and not rs:
        expr, number = right, left
    else:
        raise InvalidExpression("equation_requires_one_expression_and_one_scalar")
    if len(number) > 32:
        raise InvalidExpression("rhs_limit")
    try:
        declared = parse_number(number)
    except (ValueError, ZeroDivisionError):
        raise InvalidExpression("invalid_declared_result")
    return expr, declared


def evaluate_equation(expr):
    """Return syntax, integer leaves and exact value; never execute generated code."""
    d = {"syntax_valid": False, "used_numbers": [], "value": None, "arithmetic_error": None}
    if len(expr) > 256 or not _ALLOWED.fullmatch(expr):
        d["arithmetic_error"] = "forbidden_characters"
        return d
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError):
        d["arithmetic_error"] = "syntax_error"
        return d
    if len(list(ast.walk(tree))) > 64:
        d["arithmetic_error"] = "expression_too_big"
        return d
    used = []
    binary = [0]

    def check(n, depth=0):
        if depth > 12:
            raise InvalidExpression("expression_too_deep")
        if isinstance(n, ast.Constant) and type(n.value) is int:
            if not 0 <= n.value <= 1000000:
                raise InvalidExpression("literal_limit")
            used.append(n.value)
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            check(n.operand, depth + 1)
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            binary[0] += 1
            check(n.left, depth + 1)
            check(n.right, depth + 1)
            return
        raise InvalidExpression("unsupported_operator_or_node")

    try:
        check(tree.body)
        if not binary[0]:
            raise InvalidExpression("scalar_is_not_a_countdown_expression")
    except InvalidExpression as e:
        d["arithmetic_error"] = e.reason
        return d
    d.update(syntax_valid=True, used_numbers=used)

    def calc(n):
        if isinstance(n, ast.Constant):
            v = Fraction(n.value)
        elif isinstance(n, ast.UnaryOp):
            v = calc(n.operand)
            v = -v if isinstance(n.op, ast.USub) else v
        else:
            a, b = calc(n.left), calc(n.right)
            if isinstance(n.op, ast.Add):
                v = a + b
            elif isinstance(n.op, ast.Sub):
                v = a - b
            elif isinstance(n.op, ast.Mult):
                v = a * b
            else:
                if not b:
                    raise InvalidExpression("division_by_zero")
                v = a / b
        if v.numerator.bit_length() > 128 or v.denominator.bit_length() > 128:
            raise InvalidExpression("arithmetic_limit")
        return v

    try:
        d["value"] = calc(tree.body)
    except InvalidExpression as e:
        d["arithmetic_error"] = e.reason
    return d


def compute_score(text, task):
    numbers = task["numbers"]
    if not numbers or any(type(n) is not int or n <= 0 or n > 1000000 for n in numbers):
        raise ValueError("Invalid Countdown task operands")
    target = Fraction(task["target"])
    field = extract_answer(text)
    r = {
        "correct": 0.0,
        "valid": 0.0,
        "formatted": float(field["strict_formatted"]),
        "answer_tagged": float(field["tagged"]),
        "reward": 0.0,
        "extracted": field["field"],
        "extraction_source": field["source"],
        "trailing_text": field["trailing_text"],
        "parser_version": PROTOCOL,
        "reward_profile": "outcome",
        "syntax_valid": 0.0,
        "numbers_valid": 0.0,
        "evaluated_value": None,
        "declared_value": None,
        "equality_consistent": None,
        "failure_reason": field["extraction_error"],
        "reward_components": {
            "outcome": 0.0,
            "syntax": 0.0,
            "numbers": 0.0,
            "validity": 0.0,
            "format": 0.0,
        },
    }
    if field["field"] is None:
        return r
    try:
        expr, declared = split_equation(field["field"])
    except InvalidExpression as e:
        r["failure_reason"] = e.reason
        return r
    r["normalized_expression"] = expr
    r["declared_value"] = str(declared) if declared is not None else None
    detail = evaluate_equation(expr)
    syntax = detail["syntax_valid"]
    multiset = syntax and Counter(detail["used_numbers"]) == Counter(numbers)
    value = detail["value"]
    finite = value is not None
    consistent = (
        (value == declared)
        if declared is not None and finite
        else (None if declared is None else False)
    )
    valid = syntax and multiset and finite
    correct = valid and value == target and (declared is None or consistent)
    r.update(
        syntax_valid=float(syntax),
        numbers_valid=float(multiset),
        valid=float(valid),
        correct=float(correct),
        used_numbers=detail["used_numbers"],
        evaluated_value=str(value) if finite else None,
        equality_consistent=consistent,
    )
    if not syntax:
        r["failure_reason"] = detail["arithmetic_error"]
    elif not multiset:
        r["failure_reason"] = "wrong_number_multiset"
    elif not finite:
        r["failure_reason"] = detail["arithmetic_error"]
    elif declared is not None and not consistent:
        r["failure_reason"] = "false_equality"
    elif value != target:
        r["failure_reason"] = "wrong_target_value"
    else:
        r["failure_reason"] = None
    r["reward_components"]["outcome"] = float(correct)
    r["reward"] = float(correct)
    return r
