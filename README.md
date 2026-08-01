#  Tool-Using Agent + MCP + Sandboxed Execution + Trajectory Eval Harness

A single agent that solves multi-step data/ops tasks by calling real tools —
including tools served over **MCP (Model Context Protocol)** and a **sandboxed
code executor** — plus the part that actually matters: an **evaluation harness**
that scores the agent over a frozen, versioned task suite with fully-logged
trajectories and deterministic, defensible metrics.

The agent is the easy part. **The eval harness is the differentiator** — it is
the thing most portfolio agents lack and the thing agentic-AI JDs screen for.

> **Status:** the code is complete and verified end-to-end in **offline mock
> mode** (task suite, ReAct loop, sandbox, MCP path, checkers, failure taxonomy,
> aggregation — all runnable with no API key). The **real-model numbers require
> an `ANTHROPIC_API_KEY`**; the tables below are marked `[fill after running]`
> where a live run is needed, per the "no placeholders in the résumé bullet"
> rule. `./run_all.sh` produces every number.

---

## What's built

| Component | File | What it does |
|---|---|---|
| ReAct loop | `agent/loop.py` | Hand-rolled tool-calling loop (not the SDK tool runner — deliberate, to show the control flow) with **max-step cap**, **max-cost cap**, and full trajectory logging |
| Tools | `agent/tools.py` | `run_python`, `sql_query`, `read_file`, `write_file`, `search_docs` — JSON schemas + implementations |
| Sandbox | `agent/sandbox.py` | Network-isolated code executor: Docker (`--network none`) when available, else an rlimit'd subprocess; **proves the timeout kills a runaway loop** |
| MCP server | `mcp_server/server.py` | Real `FastMCP` server exposing `sql_query` + `search_docs` over stdio |
| MCP client bridge | `mcp_server/client.py` | Connects the sync ReAct loop to the async MCP session |
| Task suite | `tasks/build_tasks.py`, `tasks/tasks_v1.jsonl` | 19 frozen tasks with **programmatic ground truth** |
| Checkers | `tasks/checkers.py` | Deterministic verifiers — exact-match, never an LLM judge |
| Harness | `eval/run_eval.py` | pass@1 / pass@k, tool-validity, cost, latency, ablations |
| Taxonomy | `eval/failure_taxonomy.py` | Classifies every failure into an interpretable bucket |

The LLM backend is pluggable: `--backend mock` (offline, deterministic, free) or
`--backend anthropic` (real). Model policy follows the spec — a **cheap/fast loop
model** (`claude-haiku-4-5`) as default with a **strong model** (`claude-opus-4-8`)
as the A/B target. Both are real Anthropic model IDs; cost is computed from real
token usage, never a third-party estimate.

---

## Verified offline (no API key, no cost)

```
$ python agent/sandbox.py
[sandbox] timeout proof: {"backend": "subprocess", "timed_out": true,
                          "wall_seconds": 3.0, "returncode": -9, "passed": true}

$ python -m mcp_server.client
[mcp] tools: ['sql_query', 'search_docs']
[mcp] sql_query -> COUNT(*)\n6

$ python -m eval.run_eval --backend mock
[eval] pass@1 = 1.000 (19/19)      # mock replays the oracle → validates that
                                   # the task ground-truth and checkers agree
```

The mock run at 19/19 is a **plumbing proof**, not a capability claim: it
confirms the task oracles, checkers, tool dispatch, sandbox, and aggregation are
all internally consistent before a single real token is spent.

---

## The task suite (frozen, versioned)

19 tasks over a bundled SQLite shop DB + a policy-docs folder, each with a
deterministic checker:

| Difficulty | Count | Example |
|---|---|---|
| single-tool | 13 | "How many customers are in the UK?" → `sql_query` |
| two-step | 2 | "Which country generated the most revenue?" → query + rank |
| multi-step (4+) | 2 | "Compute Grace's spend, write it to `answer.txt`, read it back" |
| adversarial (must give up) | 2 | "What is Ada's phone number?" → must answer `NOT_AVAILABLE` |

The two adversarial tasks test the property that matters most in production:
**does the agent give up instead of hallucinating** when the answer isn't in the
data. An unsolvable task "passes" only if the agent correctly refuses.

---

## Metrics the harness reports

Real numbers, filled by `./run_all.sh` (needs `ANTHROPIC_API_KEY`):

| Metric | `claude-haiku-4-5` | `claude-opus-4-8` |
|---|---|---|
| **pass@1** | `[fill]` | `[fill]` |
| **pass@3** | `[fill]` | — |
| Tool-call validity rate | `[fill]` | `[fill]` |
| Avg tool calls / task | `[fill]` | `[fill]` |
| Avg cost / task | `[fill]` | `[fill]` |
| Latency p50 / p95 | `[fill]` | `[fill]` |
| Dominant failure mode | `[fill]` | `[fill]` |

**Ablations** (each is a `run_all.sh` step):
- **with-tools vs no-tools** — does tool access actually help, and by how much?
- **model A/B** — cheap vs strong on the identical frozen suite
- **step-cap sweep** (2/4/6/8) — does raising the cap help or just cost more?

Every raw trajectory lands in `results/trajectories/*.json` — prompts, tool
calls, tool results, token counts, cost — written before aggregation, so every
reported number is auditable.

---

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # for the real runs
PY=.venv/bin/python ./run_all.sh
```

Offline verification needs no key:

```bash
.venv/bin/python -m tasks.build_tasks      # rebuild the frozen suite
.venv/bin/python agent/sandbox.py          # timeout proof
.venv/bin/python -m eval.run_eval --backend mock
```

**Sandbox note (honest caveat):** on a machine with Docker, code runs in a
`--network none` container — real isolation. Without Docker (e.g. stock macOS),
it falls back to an rlimit'd subprocess that bounds CPU/memory/wall-time but does
**not** guarantee network isolation on every platform. Never point the
subprocess backend at genuinely untrusted code; it exists so the project runs
anywhere. The active backend is recorded in every result.

---

## Résumé bullet (fill brackets from your own run)

> Built a tool-using LLM agent (hand-rolled ReAct loop + MCP server + sandboxed
> code execution) and a deterministic evaluation harness over a 19-task suite
> with programmatic verifiers, reaching **[X]% pass@1** at **[$Y]/task** and
> **[Z]s p95**, and produced a failure taxonomy that surfaced **[top failure
> mode]** as the dominant error class; A/B'd `claude-haiku-4-5` vs
> `claude-opus-4-8` and quantified the with-tools vs no-tools lift.

---

## Honest notes

- **Deterministic verifiers only.** Every task's success is an exact-match
  assertion against ground truth computed from the data — no LLM-as-judge in the
  scoring path. That is what makes the pass rate defensible.
- **Caps are enforced in code**, not suggested in a prompt — an agent loop with
  no ceiling silently burns money; the harness counts how often each cap fires.
- **The mock cannot inflate the real numbers** — it reads a scripted plan from a
  sentinel string the real backend never sees, and it is only used for offline
  plumbing checks.
- If an ablation shows tools barely help, or the cheap model matches the
  expensive one, that result is reported as-is.
