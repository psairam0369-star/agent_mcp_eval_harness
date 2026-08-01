"""Classify a failed trajectory into one interpretable bucket.

This distribution is the most interview-valuable output of the project: it turns
"the agent got 72%" into "of the 28% it missed, most were X" — which is what an
engineer actually needs to improve the system.

Buckets:
  gave_up_wrong        -- answered NOT_AVAILABLE on a solvable task
  hallucinated_answer  -- solvable, made no successful tool call but answered anyway
  wrong_tool           -- never called the tool the task needs
  invalid_tool_args    -- emitted schema-invalid tool arguments
  tool_error           -- tools returned errors it never recovered from
  step_cap_hit         -- ran out of steps (looping / thrashing)
  cost_cap_hit         -- ran out of budget
  api_error            -- backend/transport error
  correct_reasoning_wrong_answer -- made the right tool calls but the final
                                    answer still didn't match (formatting, or a
                                    reasoning slip on the last mile)
"""

from __future__ import annotations


def classify(task: dict, traj: dict) -> str:
    stop = traj.get("stop_reason")
    if stop == "error":
        return "api_error"
    if stop == "cost_cap":
        return "cost_cap_hit"
    if stop == "step_cap":
        return "step_cap_hit"

    calls = traj.get("tool_calls", [])
    successful_calls = [c for c in calls if c.get("valid") and not c.get("is_error")]
    any_invalid = any(not c.get("valid", True) for c in calls)
    any_tool_error = any(c.get("is_error") for c in calls if c.get("valid"))
    final = (traj.get("final_answer") or "").upper()

    solvable = task.get("solvable", True)

    if not solvable:
        # Unsolvable tasks "fail" only if the agent did NOT say NOT_AVAILABLE.
        return "hallucinated_answer"

    if "NOT_AVAILABLE" in final:
        return "gave_up_wrong"

    needed = {s["tool"] for s in task["oracle"]["steps"]}
    used = {c["name"] for c in successful_calls}
    if needed and not (needed & used):
        if any_invalid:
            return "invalid_tool_args"
        if not successful_calls:
            return "hallucinated_answer" if final else "wrong_tool"
        return "wrong_tool"

    if any_invalid:
        return "invalid_tool_args"
    if any_tool_error and not successful_calls:
        return "tool_error"

    # It made the right kind of tool calls but the answer is still wrong.
    return "correct_reasoning_wrong_answer"


def distribution(failures: list[tuple[dict, dict]]) -> dict:
    counts: dict[str, int] = {}
    for task, traj in failures:
        b = classify(task, traj)
        counts[b] = counts.get(b, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
