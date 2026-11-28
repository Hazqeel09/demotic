"""Agentic-ready interface for Demotic: stateful workspace, multi-LLM toolbox, and MCP server."""

from .mcp_server import MCP_PROTOCOL_VERSION, DemoticMCPServer
from .toolbox import AgentToolbox, ToolResponse, ToolSpec
from .workspace import AgentWorkspace, LedgerEntry

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "AgentToolbox",
    "AgentWorkspace",
    "DemoticMCPServer",
    "LedgerEntry",
    "ToolResponse",
    "ToolSpec",
]
