"""Deterministic verifiers. success = programmatic assertion, never an LLM.

The only checker type used by tasks_v1 is `exact` (normalized string match), but
the dispatcher is extensible (numeric-tolerance, regex) so the suite can grow
without changing the harness.
"""

from __future__ import annotations

import re


def _normalize(s: str) -> str:
    s = s.strip()
    # Strip a trailing period, surrounding quotes/backticks, and collapse space.
    s = s.strip("`\"' ")
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_final(answer: str) -> str:
    """Take the last non-empty line as the model's final answer.

    The task prompts instruct 'reply with only X', but models sometimes add a
    sentence. Using the last line is a lenient-but-deterministic convention,
    documented so it can't be mistaken for cherry-picking.
    """
    lines = [l for l in answer.splitlines() if l.strip()]
    return lines[-1] if lines else answer


def check(task: dict, answer: str) -> bool:
    spec = task["checker"]
    kind = spec["type"]
    final = _extract_final(answer)

    if kind == "exact":
        want = _normalize(str(spec["answer"]))
        got = _normalize(final)
        if got == want:
            return True
        # Also accept the answer appearing as a standalone token in the last line
        # (handles 'The answer is 5.' style completions deterministically).
        tokens = re.findall(r"[A-Za-z0-9@._+\-]+", final)
        return any(_normalize(t) == want for t in tokens)

    if kind == "numeric":
        try:
            return abs(float(_extract_number(final)) - float(spec["answer"])) <= spec.get("tol", 0)
        except (ValueError, TypeError):
            return False

    if kind == "regex":
        return re.search(spec["pattern"], answer) is not None

    raise ValueError(f"unknown checker type {kind!r}")


def _extract_number(s: str) -> str:
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return m.group(0) if m else ""
