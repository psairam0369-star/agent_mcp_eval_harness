"""Tool implementations + JSON schemas.

Five tools:
  run_python   -- sandboxed code execution (agent/sandbox.py)
  sql_query    -- READ-ONLY query against the bundled SQLite DB
  read_file    -- read a file scoped to the working dir
  write_file   -- write a file scoped to the working dir
  search_docs  -- keyword retrieval over the bundled local docs

Two of these (sql_query, search_docs) are ALSO exposed over MCP by
mcp_server/server.py to demonstrate MCP end-to-end; the implementations there
import from this module so there is a single source of truth.

Every tool returns a string (the tool_result content). Errors are returned as
strings prefixed with "ERROR:" and reported with is_error=True by the loop, so
the model can recover rather than crashing the trajectory.
"""

from __future__ import annotations

import os
import re
import sqlite3

from agent.sandbox import Sandbox

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(HERE, "data", "shop.sqlite")
DOCS_DIR = os.path.join(HERE, "data", "docs")


TOOL_SCHEMAS = [
    {
        "name": "run_python",
        "description": "Execute a short Python 3 snippet in a network-isolated "
                       "sandbox and return its stdout. Use for arithmetic, data "
                       "processing, or algorithmic computation. No internet access.",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string",
                                    "description": "Python source to execute."}},
            "required": ["code"],
        },
    },
    {
        "name": "sql_query",
        "description": "Run a read-only SQL SELECT against the shop database "
                       "(tables: customers(id,name,email,country), "
                       "products(id,name,price), orders(id,customer_id,product_id,qty)). "
                       "Returns rows as text. Only SELECT/PRAGMA are permitted.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a text file from the agent's scoped working directory.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write text to a file in the agent's scoped working directory.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "search_docs",
        "description": "Keyword search over the bundled policy documents "
                       "(shipping, returns, warranty). Returns the most relevant "
                       "passages.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

MCP_TOOL_NAMES = {"sql_query", "search_docs"}  # subset exposed over MCP


# ---- implementations -------------------------------------------------------

_READONLY = re.compile(r"^\s*(select|pragma|with)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|"
                        r"replace|vacuum)\b", re.IGNORECASE)


def sql_query(query: str) -> str:
    if not _READONLY.match(query) or _FORBIDDEN.search(query):
        return "ERROR: only read-only SELECT/PRAGMA queries are permitted."
    try:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        cur = con.execute(query)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        con.close()
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"
    if not rows:
        return "(no rows)"
    header = " | ".join(cols)
    body = "\n".join(" | ".join(str(c) for c in r) for r in rows[:50])
    return f"{header}\n{body}"


def search_docs(query: str) -> str:
    terms = [t.lower() for t in re.findall(r"[a-z0-9]+", query.lower())]
    best = []
    for fn in sorted(os.listdir(DOCS_DIR)):
        if not fn.endswith(".md"):
            continue
        text = open(os.path.join(DOCS_DIR, fn)).read()
        for para in re.split(r"\n\s*\n", text):
            score = sum(para.lower().count(t) for t in terms)
            if score:
                best.append((score, fn, para.strip()))
    best.sort(reverse=True)
    if not best:
        return "(no matching passages)"
    return "\n\n".join(f"[{fn}] {para}" for _, fn, para in best[:3])


def make_file_tools(workdir: str):
    """read_file / write_file scoped to `workdir` (per-task, prevents leakage)."""

    def _safe(path: str) -> str | None:
        full = os.path.realpath(os.path.join(workdir, path))
        if not full.startswith(os.path.realpath(workdir) + os.sep):
            return None
        return full

    def read_file(path: str) -> str:
        full = _safe(path)
        if full is None:
            return "ERROR: path escapes the working directory."
        if not os.path.exists(full):
            return f"ERROR: file not found: {path}"
        return open(full).read()[:8000]

    def write_file(path: str, content: str) -> str:
        full = _safe(path)
        if full is None:
            return "ERROR: path escapes the working directory."
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        return f"wrote {len(content)} bytes to {path}"

    return read_file, write_file


class ToolRegistry:
    """Dispatches tool calls. `mcp_session`, when provided, routes MCP-exposed
    tools (sql_query, search_docs) through the real MCP server instead of the
    local functions — proving the MCP path end-to-end."""

    def __init__(self, workdir: str, sandbox: Sandbox | None = None,
                 mcp_dispatch=None):
        self.workdir = workdir
        self.sandbox = sandbox or Sandbox()
        self.read_file, self.write_file = make_file_tools(workdir)
        self.mcp_dispatch = mcp_dispatch  # callable(name, args) -> str, or None

    def call(self, name: str, args: dict) -> tuple[str, bool]:
        """Return (result_text, is_error)."""
        try:
            if self.mcp_dispatch and name in MCP_TOOL_NAMES:
                out = self.mcp_dispatch(name, args)
            elif name == "run_python":
                res = self.sandbox.run(args.get("code", ""))
                out = (res.stdout if res.stdout else "") + \
                      (f"\n[stderr] {res.stderr}" if res.stderr else "")
                if res.timed_out:
                    out = "ERROR: code timed out (possible infinite loop)."
            elif name == "sql_query":
                out = sql_query(args.get("query", ""))
            elif name == "search_docs":
                out = search_docs(args.get("query", ""))
            elif name == "read_file":
                out = self.read_file(args.get("path", ""))
            elif name == "write_file":
                out = self.write_file(args.get("path", ""), args.get("content", ""))
            else:
                return f"ERROR: unknown tool {name!r}", True
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}", True
        return (out or "(empty)"), out.startswith("ERROR:")
