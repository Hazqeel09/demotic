"""Zero-dependency, standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 server for Demotic.

Enables Claude Desktop, Claude Code, Cursor, Antigravity, Codex, and any MCP-compliant
AI agent to invoke Demotic's Glass-Box diagnostics, GPU relaxation, interface analysis,
ligand profiling, mutational scanning, and Pareto campaign ranking over stdio.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from typing import Any, TextIO

from demotic.agent.toolbox import AgentToolbox
from demotic.agent.workspace import AgentWorkspace
from demotic.core.provenance import _package_version
from demotic.core.utils import sanitize_json_value

MCP_PROTOCOL_VERSION = "2025-03-26"
MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB stdin line cap (anti-DoS)
MAX_MCP_RESPONSE_BYTES = 64 * 1024  # 64 KiB default outbound tool-response cap (~16K tokens)


def _serialize_tool_text(obj: object) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


def _json_size_bytes(obj: object, *, formatted: bool = True) -> int:
    text = _serialize_tool_text(obj) if formatted else json.dumps(obj, allow_nan=False)
    return len(text.encode("utf-8"))


def _make_elision_stub(val: object, *, path: str) -> dict[str, object]:
    raw_bytes = json.dumps(val, sort_keys=True, allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    stub: dict[str, object] = {
        "_elided": True,
        "path": path,
        "original_type": type(val).__name__,
        "original_bytes": len(raw_bytes),
        "sha256": digest,
        "hint": (
            "Field elided to stay within MCP max_response_bytes; pass detail='summary' "
            "or query workspace artifacts for full tables."
        ),
    }
    if isinstance(val, dict):
        stub["n_items"] = len(val)
        stub["sample_keys"] = [str(k) for k in list(val.keys())[:6]]
    elif isinstance(val, list):
        stub["n_items"] = len(val)
    elif isinstance(val, str):
        stub["n_chars"] = len(val)
        stub["preview"] = val[:200]
    return stub


def _elide_tool_payload_to_budget(
    payload: dict[str, object],
    max_bytes: int,
) -> tuple[dict[str, object], list[str]]:
    """Structurally elide the largest nested fields in ``payload['data']`` until JSON fits ``max_bytes``.

    Preserves RFC 8259 JSON validity and never elides top-level control fields (``ok``, ``tool``,
    ``summary``, ``pose_id``, ``error_type``, ``recovery_hint``, ``guardrails``).
    """
    sanitized: dict[str, object] = _sanitize_json(payload)
    limit = max(2048, int(max_bytes))
    if _json_size_bytes(sanitized, formatted=True) <= limit:
        return sanitized, []

    elided_paths: list[str] = []
    data_obj = sanitized.get("data")
    if isinstance(data_obj, dict):
        data_work: dict[str, object] = json.loads(json.dumps(data_obj, allow_nan=False))
        sanitized["data"] = data_work

        def _largest_candidate(
            node: dict[str, object], prefix: str
        ) -> tuple[int, dict[str, object], str, str] | None:
            best: tuple[int, dict[str, object], str, str] | None = None
            for k, v in node.items():
                if isinstance(v, dict) and v.get("_elided") is True:
                    continue
                if isinstance(v, (dict, list, str)):
                    sz = _json_size_bytes(v, formatted=True)
                    if sz < 512:
                        continue
                    full_path = f"{prefix}.{k}" if prefix else str(k)
                    # Prefer eliding oversized child containers before collapsing a parent dict
                    if isinstance(v, dict):
                        child_best = _largest_candidate(v, full_path)
                        if child_best is not None and child_best[0] >= sz * 0.45:
                            if best is None or child_best[0] > best[0]:
                                best = child_best
                            continue
                    if best is None or sz > best[0]:
                        best = (sz, node, str(k), full_path)
            return best

        for _ in range(32):
            if elided_paths:
                sanitized["_elided"] = {
                    "max_response_bytes": limit,
                    "fields": list(elided_paths),
                }
            if _json_size_bytes(sanitized, formatted=True) <= limit:
                break
            cand = _largest_candidate(data_work, "data")
            if cand is None:
                break
            _, parent_dict, key, fpath = cand
            parent_dict[key] = _make_elision_stub(parent_dict[key], path=fpath)
            elided_paths.append(fpath)

        if elided_paths:
            sanitized["_elided"] = {
                "max_response_bytes": limit,
                "fields": list(elided_paths),
            }
        if _json_size_bytes(sanitized, formatted=True) > limit:
            sanitized["data"] = _make_elision_stub(data_work, path="data")
            elided_paths.append("data")
            sanitized["_elided"] = {
                "max_response_bytes": limit,
                "fields": list(elided_paths),
            }

    return sanitized, elided_paths


def _sanitize_json(obj: Any) -> Any:
    """Delegate to Layer-1 RFC 8259 JSON sanitizer (replaces NaN/Inf with None)."""
    return sanitize_json_value(obj)


def _reject_nonfinite_json_constant(token: str) -> Any:
    """Reject non-RFC-8259 JSON constants (NaN, Infinity, -Infinity) at parse time."""
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden (RFC 8259).")


def _dumps_strict(payload: dict[str, Any]) -> str:
    return json.dumps(_sanitize_json(payload), allow_nan=False)


class DemoticMCPServer:
    """JSON-RPC 2.0 MCP server exposing Demotic's ``AgentToolbox`` and workspace resources."""

    def __init__(
        self,
        toolbox: AgentToolbox | None = None,
        *,
        max_response_bytes: int = MAX_MCP_RESPONSE_BYTES,
    ) -> None:
        self.toolbox = toolbox if toolbox is not None else AgentToolbox(AgentWorkspace())
        self.max_response_bytes = max(2048, int(max_response_bytes))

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
                        "version": _package_version("demotic"),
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
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: 'name' must be a non-empty string.",
                        },
                    }
                arguments = params.get("arguments")
                if arguments is None:
                    arguments = {}
                elif not isinstance(arguments, dict):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32602,
                            "message": "Invalid params: 'arguments' must be a JSON object.",
                        },
                    }
                resp = self.toolbox.call(tool_name, arguments)
                bounded_dict, _ = _elide_tool_payload_to_budget(
                    resp.to_dict(), self.max_response_bytes
                )
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": _serialize_tool_text(bounded_dict),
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
                        {
                            "uri": "demotic://workspace/artifacts",
                            "name": "Workspace Diagnostic Artifacts",
                            "description": "Index of offloaded large per-residue tables and diagnostic artifacts stored in the workspace.",
                            "mimeType": "application/json",
                        },
                    ]
                }
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                if uri == "demotic://workspace/poses":
                    payload: object = self.toolbox.workspace.list_poses()
                elif uri == "demotic://workspace/ledger":
                    payload = self.toolbox.workspace.ledger()
                elif uri == "demotic://workspace/artifacts":
                    payload = self.toolbox.workspace.list_artifacts()
                elif uri.startswith("demotic://workspace/artifacts/"):
                    art_id = uri.removeprefix("demotic://workspace/artifacts/")
                    payload = self.toolbox.workspace.get_artifact(art_id)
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
        *,
        max_message_bytes: int = MAX_MCP_MESSAGE_BYTES,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP requests over stdio until EOF.

        Enforces ``max_message_bytes`` per JSON-RPC message line (preventing unbounded
        memory buffering DoS) and redirects stray third-party stdout to stderr.
        """
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout
        limit = max(1024, int(max_message_bytes))

        with contextlib.redirect_stdout(sys.stderr):
            while True:
                raw_line = reader.readline(limit + 1)
                if not raw_line:
                    break
                if len(raw_line.encode("utf-8")) > limit:
                    # Drain the remainder of the oversized line without buffering it in memory
                    if not raw_line.endswith("\n"):
                        while True:
                            chunk = reader.readline(limit)
                            if not chunk or chunk.endswith("\n"):
                                break
                    err = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: message exceeds max_message_bytes ({limit}).",
                        },
                    }
                    writer.write(_dumps_strict(err) + "\n")
                    writer.flush()
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line, parse_constant=_reject_nonfinite_json_constant)
                except (json.JSONDecodeError, RecursionError, ValueError) as exc:
                    err = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32700,
                            "message": f"Parse error ({type(exc).__name__}): {exc}",
                        },
                    }
                    writer.write(_dumps_strict(err) + "\n")
                    writer.flush()
                    continue

                reply = self.handle_message(msg)
                if reply is not None:
                    writer.write(_dumps_strict(reply) + "\n")
                    writer.flush()
