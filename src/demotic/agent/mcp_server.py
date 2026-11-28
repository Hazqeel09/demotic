"""Zero-dependency, standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 server for Demotic.

Enables Claude Desktop, Claude Code, Cursor, Antigravity, Codex, and any MCP-compliant
AI agent to invoke Demotic's Glass-Box diagnostics, GPU relaxation, interface analysis,
ligand profiling, mutational scanning, and Pareto campaign ranking over stdio.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any, TextIO

from demotic.agent.toolbox import AgentToolbox
from demotic.agent.workspace import AgentWorkspace

MCP_PROTOCOL_VERSION = "2025-03-26"


def _package_version() -> str:
    try:
        return version("demotic")
    except PackageNotFoundError:
        return "0.3.0"


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _dumps_strict(payload: dict[str, Any]) -> str:
    return json.dumps(_sanitize_json(payload), allow_nan=False)


class DemoticMCPServer:
    """JSON-RPC 2.0 MCP server exposing Demotic's ``AgentToolbox`` and workspace resources."""

    def __init__(self, toolbox: AgentToolbox | None = None) -> None:
        self.toolbox = toolbox if toolbox is not None else AgentToolbox(AgentWorkspace())

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
        if not isinstance(message, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected a JSON object."},
            }

        req_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing string 'method'."},
            }

        raw_params = message.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected a JSON object."},
            }

        # Notifications have no `id` and expect no reply
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "demotic",
                        "version": _package_version(),
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.toolbox.mcp_tools()}
            elif method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string."},
                    }
                arguments = params.get("arguments")
                if arguments is None:
                    arguments = {}
                elif not isinstance(arguments, dict):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid params: 'arguments' must be a JSON object."},
                    }
                resp = self.toolbox.call(tool_name, arguments)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(_sanitize_json(resp.to_dict()), indent=2, allow_nan=False),
                        }
                    ],
                    "isError": not resp.ok,
                }
            elif method == "resources/list":
                result = {
                    "resources": [
                        {
                            "uri": "demotic://workspace/poses",
                            "name": "Active Pose Handles",
                            "description": "Summary of all macromolecular poses currently loaded in the Demotic agent workspace.",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "demotic://workspace/ledger",
                            "name": "Experiment Provenance Ledger",
                            "description": "Complete SHA-256 parent-child provenance DAG of all modeling operations in this session.",
                            "mimeType": "application/json",
                        },
                    ]
                }
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                if uri == "demotic://workspace/poses":
                    payload = self.toolbox.workspace.list_poses()
                elif uri == "demotic://workspace/ledger":
                    payload = self.toolbox.workspace.ledger()
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown resource URI: {uri!r}"},
                    }
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(_sanitize_json(payload), indent=2, allow_nan=False),
                        }
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method!r}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP requests over stdio until EOF.

        Redirects any stray ``sys.stdout`` prints from third-party libraries to
        ``sys.stderr`` so the MCP JSON-RPC transport stream is never corrupted.
        """
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout

        with contextlib.redirect_stdout(sys.stderr):
            for raw_line in reader:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError as exc:
                    err = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    writer.write(_dumps_strict(err) + "\n")
                    writer.flush()
                    continue

                reply = self.handle_message(msg)
                if reply is not None:
                    writer.write(_dumps_strict(reply) + "\n")
                    writer.flush()
