"""MCP client bridge: connect to mcp_server/server.py over stdio, expose a
synchronous dispatch(name, args) -> str that the ReAct loop can call.

The loop is synchronous; MCP is async. This wraps a persistent background event
loop so `dispatch` blocks until the MCP tool returns, keeping the agent code
simple. Use as a context manager:

    with MCPToolBridge() as bridge:
        traj = run_task(backend, task, mcp_dispatch=bridge.dispatch)

If the MCP server can't be launched, the caller should fall back to the local
tool implementations (the harness does this and records which path was used).
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MCPToolBridge:
    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._session: ClientSession | None = None
        self._cm = None
        self._session_cm = None
        self.tool_names: list[str] = []

    def __enter__(self):
        self._thread.start()
        fut = asyncio.run_coroutine_threadsafe(self._connect(), self._loop)
        fut.result(timeout=30)
        return self

    async def _connect(self):
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            env={**os.environ, "PYTHONPATH": HERE},
            cwd=HERE,
        )
        self._cm = stdio_client(params)
        read, write = await self._cm.__aenter__()
        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()
        tools = await self._session.list_tools()
        self.tool_names = [t.name for t in tools.tools]

    def dispatch(self, name: str, args: dict) -> str:
        fut = asyncio.run_coroutine_threadsafe(self._call(name, args), self._loop)
        return fut.result(timeout=30)

    async def _call(self, name: str, args: dict) -> str:
        result = await self._session.call_tool(name, args)
        parts = []
        for block in result.content:
            parts.append(getattr(block, "text", str(block)))
        return "\n".join(parts) if parts else "(empty)"

    def __exit__(self, *exc):
        async def _close():
            try:
                await self._session_cm.__aexit__(None, None, None)
            except Exception:
                pass
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                pass
        try:
            asyncio.run_coroutine_threadsafe(_close(), self._loop).result(timeout=10)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)


if __name__ == "__main__":
    # Smoke test: connect, list tools, run one query through MCP.
    with MCPToolBridge() as bridge:
        print("[mcp] tools:", bridge.tool_names)
        print("[mcp] sql_query ->",
              bridge.dispatch("sql_query",
                              {"query": "SELECT COUNT(*) FROM customers"}))
        print("[mcp] search_docs ->",
              bridge.dispatch("search_docs", {"query": "restocking fee"})[:120])
