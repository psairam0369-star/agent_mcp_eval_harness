#!/usr/bin/env bash
# Project 11 reproduction. Needs ANTHROPIC_API_KEY for the real runs.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

echo "=== 0/6 build frozen task suite ==="
$PY -m tasks.build_tasks

echo "=== 1/6 sandbox timeout proof ==="
$PY agent/sandbox.py

echo "=== 2/6 offline plumbing check (no API key) ==="
$PY -m eval.run_eval --backend mock

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "ANTHROPIC_API_KEY not set — skipping real runs. Set it to produce real numbers."
  exit 0
fi

echo "=== 3/6 real run: cheap model (haiku) + MCP path ==="
$PY -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --mcp

echo "=== 4/6 model A/B: strong model (opus) ==="
$PY -m eval.run_eval --backend anthropic --model claude-opus-4-8

echo "=== 5/6 pass@k (k=3) on the cheap model ==="
$PY -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --k 3

echo "=== 6/6 ablations: no-tools + step-cap sweep ==="
$PY -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --no-tools
$PY -m eval.run_eval --backend anthropic --model claude-haiku-4-5 --step-cap-sweep

echo "Done. See results/*.json"
