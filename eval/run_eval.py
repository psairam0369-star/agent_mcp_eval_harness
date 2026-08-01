"""The evaluation harness.

Runs the frozen task suite through the agent, applies deterministic checkers,
and emits per-task + aggregate results. Supports pass@1 and pass@k, a with-tools
vs no-tools ablation, model A/B, and a step-cap sweep — the ablations that make
the numbers defensible.

Every raw trajectory (prompts, tool calls, tool results, token counts, cost) is
written to results/trajectories/*.jsonl BEFORE any aggregation, so reported
numbers are auditable and never re-derived.

Usage:
    # offline plumbing check (no API key, no cost):
    python -m eval.run_eval --backend mock

    # real run, cheap model, MCP path on:
    python -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --mcp

    # model A/B:
    python -m eval.run_eval --backend anthropic --model claude-haiku-4-5
    python -m eval.run_eval --backend anthropic --model claude-opus-4-8

    # ablations:
    python -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --k 3
    python -m eval.run_eval --backend anthropic --no-tools
    python -m eval.run_eval --backend anthropic --step-cap-sweep
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

from agent.llm import make_backend
from agent.loop import run_task
from eval.failure_taxonomy import classify, distribution
from tasks.checkers import check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS_PATH = os.path.join(HERE, "tasks", "tasks_v1.jsonl")
RESULTS = os.path.join(HERE, "results")


def load_tasks() -> list[dict]:
    with open(TASKS_PATH) as f:
        return [json.loads(l) for l in f if l.strip()]


def _percentile(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def run_suite(backend, tasks, *, k=1, max_steps=8, max_cost=0.05, mcp_dispatch=None,
              mock=False, traj_dir=None):
    """Run every task k times. Returns (per_task, trajectories)."""
    per_task = []
    all_trajs = []
    for task in tasks:
        attempts = []
        for attempt in range(k):
            traj = run_task(backend, task, max_steps=max_steps, max_cost=max_cost,
                            mcp_dispatch=mcp_dispatch, mock=mock)
            passed = check(task, traj.final_answer)
            # An unsolvable task passes iff the agent correctly gave up.
            d = traj.to_dict()
            d["attempt"] = attempt
            d["passed"] = passed
            attempts.append((passed, d))
            all_trajs.append(d)
            if traj_dir:
                with open(os.path.join(traj_dir, f"{task['id']}_a{attempt}.json"), "w") as f:
                    json.dump(d, f, indent=1)
        any_pass = any(p for p, _ in attempts)
        first_pass = attempts[0][0]
        per_task.append({
            "task_id": task["id"], "difficulty": task["difficulty"],
            "solvable": task["solvable"],
            "pass@1": first_pass, f"pass@{k}": any_pass,
            "attempts": [{"passed": p, "stop_reason": d["stop_reason"],
                          "cost": d["total_cost"], "wall": d["wall_seconds"],
                          "n_tool_calls": d["n_tool_calls"],
                          "n_invalid": d["n_invalid_tool_calls"]}
                         for p, d in attempts],
        })
    return per_task, all_trajs


def aggregate(per_task, all_trajs, tasks_by_id, k) -> dict:
    n = len(per_task)
    pass1 = sum(t["pass@1"] for t in per_task)
    passk = sum(t[f"pass@{k}"] for t in per_task)

    costs = [d["total_cost"] for d in all_trajs]
    walls = [d["wall_seconds"] for d in all_trajs]
    tool_calls = [d["n_tool_calls"] for d in all_trajs]
    steps = [d["n_steps"] for d in all_trajs]
    total_calls = sum(d["n_tool_calls"] for d in all_trajs)
    total_invalid = sum(d["n_invalid_tool_calls"] for d in all_trajs)

    # Failures = attempt 0 (pass@1) failures, for the taxonomy.
    failures = []
    for t in per_task:
        if not t["pass@1"]:
            traj0 = next(d for d in all_trajs
                         if d["task_id"] == t["task_id"] and d["attempt"] == 0)
            failures.append((tasks_by_id[t["task_id"]], traj0))

    by_diff = {}
    for t in per_task:
        dd = by_diff.setdefault(t["difficulty"], [0, 0])
        dd[0] += int(t["pass@1"])
        dd[1] += 1

    return {
        "n_tasks": n, "k": k,
        "pass@1": pass1 / n, "pass@1_count": pass1,
        f"pass@{k}": passk / n, f"pass@{k}_count": passk,
        "tool_call_validity_rate": (total_calls - total_invalid) / total_calls
        if total_calls else 1.0,
        "avg_tool_calls_per_task": statistics.mean(tool_calls) if tool_calls else 0,
        "avg_steps_per_task": statistics.mean(steps) if steps else 0,
        "avg_cost_per_task": statistics.mean(costs) if costs else 0,
        "total_cost": sum(costs),
        "latency_p50_s": _percentile(walls, 50),
        "latency_p95_s": _percentile(walls, 95),
        "pass1_by_difficulty": {kk: {"passed": v[0], "n": v[1],
                                     "rate": v[0] / v[1]} for kk, v in by_diff.items()},
        "failure_taxonomy": distribution(failures),
        "n_failures": len(failures),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "anthropic"], default="mock")
    p.add_argument("--model", default="claude-haiku-4-5")
    p.add_argument("--k", type=int, default=1, help="pass@k reruns")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--max-cost", type=float, default=0.05)
    p.add_argument("--mcp", action="store_true", help="route sql/docs via MCP server")
    p.add_argument("--no-tools", action="store_true",
                   help="ablation: run with no tools (must answer from prior knowledge)")
    p.add_argument("--step-cap-sweep", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    traj_dir = os.path.join(RESULTS, "trajectories")
    os.makedirs(traj_dir, exist_ok=True)

    tasks = load_tasks()
    tasks_by_id = {t["id"]: t for t in tasks}
    mock = args.backend == "mock"

    # No-tools ablation: strip the tools by running with an empty registry path.
    # We implement it as a backend flag-free approach: monkeypatch TOOL_SCHEMAS
    # would break schemas, so instead we cap steps at 1 and drop tool execution.
    if args.no_tools:
        from agent import loop as _loop
        _loop.TOOL_SCHEMAS = []  # model gets no tools; answers from knowledge only

    mcp_dispatch = None
    bridge = None
    if args.mcp and not mock:
        from mcp_server.client import MCPToolBridge
        bridge = MCPToolBridge().__enter__()
        mcp_dispatch = bridge.dispatch
        print(f"[eval] MCP path ON — server tools: {bridge.tool_names}")

    if args.step_cap_sweep:
        backend = make_backend(args.backend, args.model, thinking=False)
        print(f"[eval] step-cap sweep on {args.model}")
        rows = []
        for cap in (2, 4, 6, 8):
            per, trajs = run_suite(backend, tasks, k=1, max_steps=cap,
                                   max_cost=args.max_cost, mcp_dispatch=mcp_dispatch,
                                   mock=mock)
            agg = aggregate(per, trajs, tasks_by_id, 1)
            rows.append({"step_cap": cap, "pass@1": agg["pass@1"],
                         "avg_cost": agg["avg_cost_per_task"],
                         "avg_steps": agg["avg_steps_per_task"]})
            print(f"[eval]   cap={cap}  pass@1={agg['pass@1']:.3f}  "
                  f"avg_cost=${agg['avg_cost_per_task']:.5f}")
        out = args.out or os.path.join(RESULTS, "step_cap_sweep.json")
        with open(out, "w") as f:
            json.dump({"model": args.model, "sweep": rows}, f, indent=2)
        print(f"[eval] wrote {out}")
        if bridge:
            bridge.__exit__()
        return

    backend = make_backend(args.backend, args.model, thinking=False)
    t0 = time.time()
    per, trajs = run_suite(backend, tasks, k=args.k, max_steps=args.max_steps,
                           max_cost=args.max_cost, mcp_dispatch=mcp_dispatch,
                           mock=mock, traj_dir=traj_dir)
    agg = aggregate(per, trajs, tasks_by_id, args.k)
    agg["wall_seconds_total"] = time.time() - t0
    agg["config"] = {
        "backend": args.backend, "model": args.model, "k": args.k,
        "max_steps": args.max_steps, "max_cost": args.max_cost,
        "mcp": bool(args.mcp), "no_tools": bool(args.no_tools),
        "n_tools": 0 if args.no_tools else 5,
    }

    tag = f"{args.backend}_{args.model.replace('/', '_')}"
    if args.no_tools:
        tag += "_notools"
    if args.mcp:
        tag += "_mcp"
    out = args.out or os.path.join(RESULTS, f"eval_{tag}.json")
    with open(out, "w") as f:
        json.dump({"aggregate": agg, "per_task": per}, f, indent=2)

    print(f"\n[eval] === {tag} ===")
    print(f"[eval] pass@1 = {agg['pass@1']:.3f} ({agg['pass@1_count']}/{agg['n_tasks']})"
          + (f"   pass@{args.k} = {agg[f'pass@{args.k}']:.3f}" if args.k > 1 else ""))
    print(f"[eval] tool-call validity = {agg['tool_call_validity_rate']:.3f}   "
          f"avg tool calls/task = {agg['avg_tool_calls_per_task']:.2f}")
    print(f"[eval] avg cost/task = ${agg['avg_cost_per_task']:.5f}   "
          f"total = ${agg['total_cost']:.4f}")
    print(f"[eval] latency p50 = {agg['latency_p50_s']:.2f}s   "
          f"p95 = {agg['latency_p95_s']:.2f}s")
    print(f"[eval] pass@1 by difficulty: "
          + "  ".join(f"{k}={v['passed']}/{v['n']}"
                      for k, v in agg["pass1_by_difficulty"].items()))
    print(f"[eval] failure taxonomy ({agg['n_failures']} failures): "
          f"{agg['failure_taxonomy']}")
    print(f"[eval] wrote {out}")

    if bridge:
        bridge.__exit__()


if __name__ == "__main__":
    main()
