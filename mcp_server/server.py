"""A real MCP server exposing 2 of the agent's tools over the Model Context
Protocol, using the official `mcp` Python SDK (FastMCP).

Run standalone (stdio transport):
    python -m mcp_server.server

The agent connects to this as an MCP *client* (see mcp_server/client.py), lists
the tools, converts them to Anthropic tool schemas, and dispatches the model's
tool calls here. That is the end-to-end MCP demonstration the spec asks for:
tools defined once, served over MCP, consumed by the agent loop.

Tool implementations are imported from agent.tools so there is a single source
of truth (no divergence between the local and MCP code paths).
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP

from agent.tools import search_docs as _search_docs
from agent.tools import sql_query as _sql_query

mcp = FastMCP("shop-tools")


@mcp.tool()
def sql_query(query: str) -> str:
    """Run a read-only SQL SELECT against the shop database
    (customers, products, orders). Only SELECT/PRAGMA permitted."""
    return _sql_query(query)


@mcp.tool()
def search_docs(query: str) -> str:
    """Keyword search over the bundled policy documents
    (shipping, returns, warranty)."""
    return _search_docs(query)


if __name__ == "__main__":
    mcp.run()  # stdio transport
