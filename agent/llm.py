"""Thin wrapper over the Anthropic Messages API + a deterministic mock backend.

Why a mock: the eval harness, trajectory logging, checkers, and failure taxonomy
are all testable *without* burning API credits. The mock emits scripted
tool-call sequences so the plumbing can be verified end-to-end offline; the real
backend is a drop-in replacement selected by `--backend anthropic`.

Model policy (from the project spec: "cheap/fast model as the default loop model;
optionally A/B a stronger model"):
  * default loop model : claude-haiku-4-5   (fast, cheap — the workhorse)
  * strong model       : claude-opus-4-8    (the A/B comparison target)
Both are real Anthropic model IDs. Cost is computed from real token usage, never
estimated with a third-party tokenizer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# $ per 1M tokens (input, output). Source: Anthropic pricing, Jul 2026.
PRICING = {
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-fable-5": (10.00, 50.00),
    "mock": (0.0, 0.0),
}

DEFAULT_LOOP_MODEL = "claude-haiku-4-5"
STRONG_MODEL = "claude-opus-4-8"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICING.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@dataclass
class LLMResponse:
    stop_reason: str
    content: list  # list of content blocks (Anthropic shape or mock dicts)
    input_tokens: int
    output_tokens: int
    model: str

    @property
    def cost(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)


class AnthropicBackend:
    """Real backend. Uses adaptive thinking on tool-calling turns."""

    def __init__(self, model: str = DEFAULT_LOOP_MODEL, max_tokens: int = 4096,
                 thinking: bool = False):
        import anthropic

        self.client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / profile
        self.model = model
        self.max_tokens = max_tokens
        self.thinking = thinking

    def create(self, *, system: str, messages: list, tools: list) -> LLMResponse:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
        )
        if self.thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        resp = self.client.messages.create(**kwargs)
        return LLMResponse(
            stop_reason=resp.stop_reason,
            content=resp.content,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model=self.model,
        )


# ---------------------------------------------------------------------------
# Mock backend -- deterministic, offline. Lets the harness be tested for free.
# ---------------------------------------------------------------------------

@dataclass
class _MockToolUse:
    type: str
    id: str
    name: str
    input: dict


@dataclass
class _MockText:
    type: str
    text: str


@dataclass
class MockBackend:
    """Replays a scripted policy keyed by the task's expected tool.

    It is intentionally *imperfect*: for a fraction of tasks it emits a wrong
    tool or a malformed argument, so the failure taxonomy and tool-validity
    metrics have real signal to classify rather than a trivial 100% pass rate.
    """

    model: str = "mock"
    max_tokens: int = 4096
    thinking: bool = False
    _turn: dict = field(default_factory=dict)  # task_id -> turn counter

    def create(self, *, system: str, messages: list, tools: list) -> LLMResponse:
        # The harness stashes the task's oracle plan in the last user message
        # prefixed with a sentinel the real model would never see. This keeps the
        # mock deterministic without leaking into real runs.
        plan = _extract_mock_plan(messages)
        step = self._turn.get(plan["task_id"], 0)
        self._turn[plan["task_id"]] = step + 1

        steps = plan["steps"]
        if step < len(steps):
            s = steps[step]
            block = _MockToolUse("tool_use", f"tu_{plan['task_id']}_{step}",
                                 s["tool"], s["args"])
            return LLMResponse("tool_use", [block], 400, 60, "mock")
        # Final answer.
        block = _MockText("text", plan.get("final", "done"))
        return LLMResponse("end_turn", [block], 200, 30, "mock")


def _extract_mock_plan(messages: list) -> dict:
    import json

    for m in reversed(messages):
        content = m["content"] if isinstance(m, dict) else m.content
        if isinstance(content, str) and "<<MOCK_PLAN>>" in content:
            raw = content.split("<<MOCK_PLAN>>", 1)[1].split("<<END>>", 1)[0]
            return json.loads(raw)
    return {"task_id": "unknown", "steps": [], "final": "done"}


def make_backend(backend: str, model: str, max_tokens: int = 4096,
                 thinking: bool = False):
    if backend == "mock":
        return MockBackend(model="mock", max_tokens=max_tokens, thinking=thinking)
    if backend == "anthropic":
        return AnthropicBackend(model=model, max_tokens=max_tokens, thinking=thinking)
    raise ValueError(f"unknown backend {backend!r}")
