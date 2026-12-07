"""Zero-dependency, standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 server for Demotic.

Enables Claude Desktop, Claude Code, Cursor, Antigravity, Codex, and any MCP-compliant
AI agent to invoke Demotic's Glass-Box diagnostics, GPU relaxation, interface analysis,
ligand profiling, mutational scanning, and Pareto campaign ranking over stdio.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import sys
from typing import Any, TextIO

from demotic.agent.toolbox import AgentToolbox
from demotic.agent.workspace import AgentWorkspace
from demotic.core.provenance import _package_version
from demotic.core.utils import sanitize_json_value

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_MCP_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-06-18", "2025-03-26")
DEFAULT_MCP_TOOLS_PAGE_SIZE = 25
MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB stdin line cap (anti-DoS)
MAX_MCP_RESPONSE_BYTES = 64 * 1024  # 64 KiB default outbound tool-response cap (~16K tokens)


def _encode_tools_cursor(offset: int, page_size: int) -> str:
    raw = json.dumps({"o": int(offset), "n": int(page_size)}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_tools_cursor(cursor: object, *, total: int, default_page_size: int) -> tuple[int, int]:
    """Decode an opaque base64url pagination cursor (or non-negative integer offset string)."""
    if not isinstance(cursor, str) or not cursor:
        raise ValueError("Invalid pagination cursor: must be a non-empty string.")
    if cursor.isdigit():
        offset = int(cursor)
        page_size = default_page_size
    else:
        pad = "=" * ((4 - (len(cursor) % 4)) % 4)
        try:
            decoded = base64.urlsafe_b64decode((cursor + pad).encode("ascii"))
            obj = json.loads(decoded.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid pagination cursor {cursor!r}.") from exc
        if not isinstance(obj, dict) or "o" not in obj:
            raise ValueError(f"Malformed pagination cursor {cursor!r}.")
        raw_o = obj.get("o")
        raw_n = obj.get("n", default_page_size)
        if (
            isinstance(raw_o, bool)
            or not isinstance(raw_o, int)
            or isinstance(raw_n, bool)
            or not isinstance(raw_n, int)
        ):
            raise ValueError(f"Malformed pagination cursor fields in {cursor!r}.")
        offset = raw_o
        page_size = raw_n
    if offset < 0 or (total > 0 and offset >= total) or (total == 0 and offset > 0):
        raise ValueError(f"Pagination cursor offset {offset} is out of range for {total} tools.")
    if page_size <= 0:
        raise ValueError(f"Invalid cursor page_size {page_size}: must be positive.")
    return offset, page_size


def _serialize_tool_text(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def _json_size_bytes(obj: object, *, formatted: bool = True) -> int:
    text = _serialize_tool_text(obj) if formatted else json.dumps(obj, allow_nan=False)
    return len(text.encode("utf-8"))


def _make_elision_stub(val: object, *, path: str) -> dict[str, object]:
    raw_bytes = json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    stub: dict[str, object] = {
        "_elided": True,
        "path": path,
        "original_type": type(val).__name__,
        "original_bytes": len(raw_bytes),
        "sha256": digest,
        "hint": "Elided to fit max_response_bytes; follow resource_link or read artifact_uri.",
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


def _combined_result_fits(sanitized: dict[str, object], limit: int, n_elided: int) -> bool:
    """Check both single-payload text size and combined text + structuredContent wire size."""
    # Reserve space for artifact_id / artifact_uri stamped onto each elision stub
    stub_reserve = 220 * n_elided
    text_str = _serialize_tool_text(sanitized)
    if len(text_str.encode("utf-8")) + stub_reserve > limit:
        return False
    # Combined JSON-RPC envelope (content[0].text + structuredContent + resource_links) <= 2 * limit
    envelope_reserve = 512 + 320 * n_elided + 2 * stub_reserve
    wire_bytes = len(
        json.dumps(
            {
                "content": [{"type": "text", "text": text_str}],
                "structuredContent": sanitized,
            },
            allow_nan=False,
        ).encode("utf-8")
    )
    return wire_bytes + envelope_reserve <= 2 * limit


def _elide_tool_payload_to_budget(
    payload: dict[str, object],
    max_bytes: int,
) -> tuple[dict[str, object], list[tuple[str, object, dict[str, object]]]]:
    """Structurally elide the largest nested fields in ``payload['data']`` until JSON fits ``max_bytes``.

    Preserves RFC 8259 JSON validity, never elides top-level control fields (``ok``, ``tool``,
    ``summary``, ``pose_id``, ``error_type``, ``recovery_hint``, ``guardrails``), and returns
    ``(bounded_payload, [(field_path, original_value, stub_dict_ref), ...])`` so callers can
    persist every elided field in the workspace artifact store and emit MCP ``resource_link`` blocks.
    """
    sanitized: dict[str, object] = _sanitize_json(payload)
    limit = max(2048, int(max_bytes))
    if _combined_result_fits(sanitized, limit, 0):
        return sanitized, []

    elided_entries: list[tuple[str, object, dict[str, object]]] = []
    elided_paths: list[str] = []
    data_obj = sanitized.get("data")
    if isinstance(data_obj, dict):
        orig_data_copy: dict[str, object] = json.loads(json.dumps(data_obj, allow_nan=False))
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
            if _combined_result_fits(sanitized, limit, len(elided_entries)):
                break
            cand = _largest_candidate(data_work, "data")
            if cand is None:
                break
            _, parent_dict, key, fpath = cand
            orig_val = parent_dict[key]
            stub = _make_elision_stub(orig_val, path=fpath)
            parent_dict[key] = stub
            elided_paths.append(fpath)
            elided_entries.append((fpath, orig_val, stub))

        if elided_paths:
            sanitized["_elided"] = {
                "max_response_bytes": limit,
                "fields": list(elided_paths),
            }
        if not _combined_result_fits(sanitized, limit, len(elided_entries)):
            stub = _make_elision_stub(orig_data_copy, path="data")
            sanitized["data"] = stub
            elided_paths = ["data"]
            elided_entries = [("data", orig_data_copy, stub)]
            sanitized["_elided"] = {
                "max_response_bytes": limit,
                "fields": list(elided_paths),
            }

    return sanitized, elided_entries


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
        default_page_size: int | None = None,
    ) -> None:
        self.toolbox = toolbox if toolbox is not None else AgentToolbox(AgentWorkspace())
        self.max_response_bytes = max(2048, int(max_response_bytes))
        if default_page_size is not None and (
            isinstance(default_page_size, bool) or int(default_page_size) <= 0
        ):
            raise ValueError(
                f"default_page_size must be a positive integer or None, got {default_page_size!r}."
            )
        self.default_page_size: int | None = (
            int(default_page_size) if default_page_size is not None else None
        )
        self._elision_seq: int = 0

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
                req_ver = params.get("protocolVersion")
                negotiated_ver = (
                    req_ver
                    if isinstance(req_ver, str) and req_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS
                    else MCP_PROTOCOL_VERSION
                )
                result: Any = {
                    "protocolVersion": negotiated_ver,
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
                all_tools = self.toolbox.mcp_tools()
                has_cursor = "cursor" in params and params["cursor"] is not None
                has_page_size = "page_size" in params and params["page_size"] is not None
                if not has_cursor and not has_page_size and self.default_page_size is None:
                    result = {"tools": all_tools}
                else:
                    eff_default_ps = (
                        self.default_page_size
                        if self.default_page_size is not None
                        else DEFAULT_MCP_TOOLS_PAGE_SIZE
                    )
                    if has_page_size:
                        raw_ps = params["page_size"]
                        if isinstance(raw_ps, bool) or not isinstance(raw_ps, int) or raw_ps <= 0:
                            return {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {
                                    "code": -32602,
                                    "message": "Invalid params: 'page_size' must be a positive integer.",
                                },
                            }
                        req_ps: int | None = raw_ps
                    else:
                        req_ps = None

                    if has_cursor:
                        try:
                            offset, cur_ps = _decode_tools_cursor(
                                params["cursor"],
                                total=len(all_tools),
                                default_page_size=eff_default_ps,
                            )
                        except ValueError as exc:
                            return {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": -32602, "message": str(exc)},
                            }
                        page_size = req_ps if req_ps is not None else cur_ps
                    else:
                        offset = 0
                        page_size = req_ps if req_ps is not None else eff_default_ps

                    page = all_tools[offset : offset + page_size]
                    tools_res: dict[str, object] = {"tools": page}
                    next_offset = offset + page_size
                    if next_offset < len(all_tools):
                        tools_res["nextCursor"] = _encode_tools_cursor(next_offset, page_size)
                    result = tools_res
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
                bounded_dict, elided_entries = _elide_tool_payload_to_budget(
                    resp.to_dict(), self.max_response_bytes
                )
                resource_links: list[dict[str, object]] = []
                if elided_entries:
                    elided_artifacts: dict[str, str] = {}
                    for fpath, orig_val, stub_ref in elided_entries:
                        self._elision_seq += 1
                        art_id = f"elided:{tool_name}:{self._elision_seq}:{fpath}"
                        self.toolbox.workspace.store_artifact(
                            art_id,
                            {"tool": tool_name, "path": fpath, "value": orig_val},
                            kind="mcp_elided_field",
                        )
                        art_uri = f"demotic://workspace/artifacts/{art_id}"
                        stub_ref["artifact_id"] = art_id
                        stub_ref["artifact_uri"] = art_uri
                        elided_artifacts[fpath] = art_uri
                        resource_links.append(
                            {
                                "type": "resource_link",
                                "uri": art_uri,
                                "name": fpath,
                                "description": (
                                    f"Full unelided value for {fpath!r} from {tool_name}."
                                ),
                                "mimeType": "application/json",
                            }
                        )
                    elided_meta = bounded_dict.get("_elided")
                    if isinstance(elided_meta, dict):
                        elided_meta["artifacts"] = elided_artifacts

                data_obj = bounded_dict.get("data")
                if isinstance(data_obj, dict):
                    ft_art = data_obj.get("full_tables_artifact")
                    if isinstance(ft_art, dict) and isinstance(ft_art.get("artifact_id"), str):
                        ft_id = str(ft_art["artifact_id"])
                        resource_links.append(
                            {
                                "type": "resource_link",
                                "uri": f"demotic://workspace/artifacts/{ft_id}",
                                "name": ft_id,
                                "description": (
                                    f"Offloaded full diagnostic tables for {tool_name}."
                                ),
                                "mimeType": "application/json",
                            }
                        )

                content_blocks: list[dict[str, object]] = [
                    {
                        "type": "text",
                        "text": _serialize_tool_text(bounded_dict),
                    },
                    *resource_links,
                ]
                result = {
                    "content": content_blocks,
                    "structuredContent": bounded_dict,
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
            elif method == "resources/templates/list":
                result = {
                    "resourceTemplates": [
                        {
                            "uriTemplate": "demotic://workspace/artifacts/{artifact_id}",
                            "name": "Workspace Diagnostic Artifact",
                            "description": "Retrieve an offloaded per-residue table or elided MCP tool field stored in the Demotic workspace.",
                            "mimeType": "application/json",
                        }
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
