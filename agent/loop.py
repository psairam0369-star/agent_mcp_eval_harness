"""Hand-rolled ReAct / tool-calling loop.

Written manually (not via the SDK tool runner) deliberately — the spec asks for
a from-scratch loop to demonstrate understanding of the control flow: the
request → tool_use → execute → tool_result → repeat cycle, plus the guardrails a
production loop needs.

Guardrails enforced in code:
  * max-step cap        -- prevents runaway loops
  * max-cost cap        -- hard ceiling on $ per task (agent loops with no
                           ceiling silently burn money)
  * full trajectory log -- every prompt, tool call, tool result, token count and
                           cost is written to a JSONL record BEFORE any
                           summarization, so nothing is re-derived or rounded.

Works against either backend (real Anthropic or the offline mock).
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field

from agent.tools import TOOL_SCHEMAS, ToolRegistry

SYSTEM_PROMPT = (
    "You are a precise data/ops agent. Solve the user's task by calling tools. "
    "Think step by step. When you have the final answer, respond with ONLY the "
    "answer as instructed — no preamble. If the task cannot be answered from the "
    "available database or documents, reply with exactly NOT_AVAILABLE. Never "
    "invent data you did not retrieve with a tool."
)


@dataclass
class Trajectory:
    task_id: str
    model: str
    steps: list = field(default_factory=list)   # per-turn records
    tool_calls: list = field(default_factory=list)
    final_answer: str = ""
    stop_reason: str = ""            # end_turn | step_cap | cost_cap | error
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    wall_seconds: float = 0.0
    n_steps: int = 0
    n_tool_calls: int = 0
    n_invalid_tool_calls: int = 0    # schema-invalid arguments
    error: str = ""

    def to_dict(self) -> dict:
        return self.__dict__


def _valid_args(name: str, args: dict) -> bool:
    schema = next((t for t in TOOL_SCHEMAS if t["name"] == name), None)
    if schema is None:
        return False
    required = schema["input_schema"].get("required", [])
    return isinstance(args, dict) and all(k in args for k in required)


def run_task(backend, task: dict, *, max_steps: int = 8,
             max_cost: float = 0.05, mcp_dispatch=None,
             mock: bool = False) -> Trajectory:
    """Run one task to completion (or a cap). Returns a full Trajectory."""
    traj = Trajectory(task_id=task["id"], model=backend.model)
    workdir = tempfile.mkdtemp(prefix=f"task_{task['id']}_")
    registry = ToolRegistry(workdir, mcp_dispatch=mcp_dispatch)

    user_content = task["prompt"]
    if mock:
        # The mock backend reads its scripted plan from a sentinel the real
        # model would never be shown. Real runs never include this.
        import json
        user_content += ("\n<<MOCK_PLAN>>" + json.dumps(task["oracle"]) + "<<END>>")

    messages = [{"role": "user", "content": user_content}]
    t0 = time.perf_counter()

    for step in range(max_steps):
        try:
            resp = backend.create(system=SYSTEM_PROMPT, messages=messages,
                                  tools=TOOL_SCHEMAS)
        except Exception as e:
            traj.stop_reason = "error"
            traj.error = f"{type(e).__name__}: {e}"
            break

        traj.n_steps += 1
        traj.total_input_tokens += resp.input_tokens
        traj.total_output_tokens += resp.output_tokens
        traj.total_cost += resp.cost

        # Serialize assistant content for the transcript and for the next turn.
        assistant_blocks = _blocks_to_params(resp.content)
        messages.append({"role": "assistant", "content": assistant_blocks})

        tool_uses = [b for b in _iter_blocks(resp.content) if _btype(b) == "tool_use"]
        texts = [_btext(b) for b in _iter_blocks(resp.content) if _btype(b) == "text"]

        traj.steps.append({
            "step": step, "stop_reason": resp.stop_reason,
            "text": " ".join(t for t in texts if t)[:2000],
            "tool_calls": [{"name": _bname(b), "input": _binput(b)} for b in tool_uses],
            "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
            "cost": resp.cost,
        })

        # Cost cap -- checked after each model call, before executing more tools.
        if traj.total_cost > max_cost:
            traj.stop_reason = "cost_cap"
            traj.final_answer = " ".join(t for t in texts if t)
            break

        if resp.stop_reason != "tool_use" or not tool_uses:
            traj.stop_reason = "end_turn"
            traj.final_answer = " ".join(t for t in texts if t).strip()
            break

        # Execute every tool call in this turn; return all results in one
        # user message (parallel-tool-use contract).
        results = []
        for tu in tool_uses:
            name, args, tid = _bname(tu), _binput(tu), _bid(tu)
            traj.n_tool_calls += 1
            if not _valid_args(name, args):
                traj.n_invalid_tool_calls += 1
                results.append({"type": "tool_result", "tool_use_id": tid,
                                "content": "ERROR: invalid or missing arguments "
                                           "for this tool.", "is_error": True})
                traj.tool_calls.append({"name": name, "args": args, "valid": False})
                continue
            out, is_err = registry.call(name, args)
            traj.tool_calls.append({"name": name, "args": args, "valid": True,
                                    "is_error": is_err, "result": out[:1000]})
            results.append({"type": "tool_result", "tool_use_id": tid,
                            "content": out[:6000], "is_error": is_err})
        messages.append({"role": "user", "content": results})
    else:
        traj.stop_reason = "step_cap"
        # Best-effort final answer from the last assistant text.
        traj.final_answer = next((s["text"] for s in reversed(traj.steps)
                                  if s["text"]), "")

    traj.wall_seconds = time.perf_counter() - t0
    traj.n_tool_calls = len(traj.tool_calls)
    return traj


# ---- content-block accessors (work for both real SDK objects and mock) -----

def _iter_blocks(content):
    return content if isinstance(content, list) else [content]


def _btype(b):
    return b["type"] if isinstance(b, dict) else b.type


def _bname(b):
    return b["name"] if isinstance(b, dict) else b.name


def _binput(b):
    return b["input"] if isinstance(b, dict) else b.input


def _bid(b):
    return b["id"] if isinstance(b, dict) else b.id


def _btext(b):
    if isinstance(b, dict):
        return b.get("text", "")
    return getattr(b, "text", "")


def _blocks_to_params(content):
    """Convert response content blocks to message-param dicts for the next turn."""
    out = []
    for b in _iter_blocks(content):
        t = _btype(b)
        if t == "text":
            out.append({"type": "text", "text": _btext(b)})
        elif t == "tool_use":
            out.append({"type": "tool_use", "id": _bid(b), "name": _bname(b),
                        "input": _binput(b)})
        elif t == "thinking":
            # Preserve thinking blocks unchanged when present (same-model replay).
            thinking = b.thinking if not isinstance(b, dict) else b.get("thinking", "")
            sig = getattr(b, "signature", None) if not isinstance(b, dict) else b.get("signature")
            blk = {"type": "thinking", "thinking": thinking}
            if sig:
                blk["signature"] = sig
            out.append(blk)
    return out or [{"type": "text", "text": ""}]
