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
from collections.abc import Mapping
from typing import Any, Literal, TextIO

from demotic.agent.toolbox import AgentToolbox
from demotic.agent.workspace import AgentWorkspace
from demotic.core.provenance import _package_version, hash_pose
from demotic.core.utils import sanitize_json_value
from demotic.scoring.determinism import (
    cuda_interface_noise_floor_reu,
    cuda_score_noise_floor_reu,
)

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_MCP_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-06-18", "2025-03-26", "2024-11-05")
_V2025_06_18_VERSIONS: frozenset[str] = frozenset({"2025-06-18"})
DEFAULT_MCP_TOOLS_PAGE_SIZE = 25
MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB stdin line cap (anti-DoS)
MAX_MCP_RESPONSE_BYTES = 64 * 1024  # 64 KiB default full JSON-RPC outbound wire cap (~16K tokens)
MAX_ELISION_CALL_CACHE = 4096  # Bounded LRU cap on CUDA noise-dedup call index entries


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


def _make_elision_stub(
    val: object, *, path: str, use_resource_links: bool = True
) -> dict[str, object]:
    raw_bytes = json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    hint = (
        "Elided to fit max_response_bytes; follow resource_link or read artifact_uri."
        if use_resource_links
        else "Elided to fit max_response_bytes; read artifact_uri via resources/read with offset/limit."
    )
    stub: dict[str, object] = {
        "_elided": True,
        "path": path,
        "original_type": type(val).__name__,
        "original_value_bytes": len(raw_bytes),
        "sha256": digest,
        "hint": hint,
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


def _slice_utf8_bytes(raw_bytes: bytes, offset: int, limit: int) -> tuple[str, int]:
    """Slice ``raw_bytes[offset : offset + limit]`` on a valid UTF-8 code-point boundary."""
    n_total = len(raw_bytes)
    if offset >= n_total:
        return "", 0
    end = min(n_total, offset + limit)
    # Trim trailing incomplete UTF-8 continuation bytes so chunk decodes cleanly
    while end > offset:
        try:
            text = raw_bytes[offset:end].decode("utf-8")
            return text, end - offset
        except UnicodeDecodeError:
            end -= 1
    return "", 0


def _combined_result_fits(
    sanitized: dict[str, object],
    limit: int,
    n_elided: int,
    *,
    include_structured: bool = True,
) -> bool:
    """Budget the ACTUAL full JSON-RPC wire response <= limit (2x on 2025-06-18, 1x on legacy)."""
    # Reserve space for content-addressed artifact_id / artifact_uri / noise-dedup markers on each stub
    stub_reserve = 420 * n_elided
    # Reserve space for resource_link / text-pointer blocks + JSON-RPC wrapper
    if include_structured:
        envelope_reserve = 512 + 640 * n_elided + 2 * stub_reserve
    else:
        envelope_reserve = 512 + 400 * n_elided + stub_reserve
    text_str = _serialize_tool_text(sanitized)
    result_obj: dict[str, object] = {
        "content": [{"type": "text", "text": text_str}],
        "isError": False,
    }
    if include_structured:
        result_obj["structuredContent"] = sanitized
    wire_bytes = len(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "result": result_obj,
            },
            allow_nan=False,
        ).encode("utf-8")
    )
    return wire_bytes + envelope_reserve <= limit


def _elide_tool_payload_to_budget(
    payload: dict[str, object],
    max_bytes: int,
    *,
    include_structured: bool = True,
) -> tuple[dict[str, object], list[tuple[str, object, dict[str, object]]]]:
    """Structurally elide the largest nested fields in ``payload['data']`` until JSON fits ``max_bytes``.

    Preserves RFC 8259 JSON validity, never elides top-level control fields (``ok``, ``tool``,
    ``summary``, ``pose_id``, ``error_type``, ``recovery_hint``, ``guardrails``), and returns
    ``(bounded_payload, [(field_path, original_value, stub_dict_ref), ...])`` so callers can
    persist every elided field in the workspace artifact store and emit MCP ``resource_link``
    blocks (on 2025-06-18) or ``text`` pointers (on legacy revisions).
    """
    sanitized: dict[str, object] = _sanitize_json(payload)
    limit = max(2048, int(max_bytes))
    if _combined_result_fits(sanitized, limit, 0, include_structured=include_structured):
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
            if _combined_result_fits(
                sanitized, limit, len(elided_entries), include_structured=include_structured
            ):
                break
            cand = _largest_candidate(data_work, "data")
            if cand is None:
                break
            _, parent_dict, key, fpath = cand
            orig_val = parent_dict[key]
            stub = _make_elision_stub(orig_val, path=fpath, use_resource_links=include_structured)
            parent_dict[key] = stub
            elided_paths.append(fpath)
            elided_entries.append((fpath, orig_val, stub))

        if elided_paths:
            sanitized["_elided"] = {
                "max_response_bytes": limit,
                "fields": list(elided_paths),
            }
        if not _combined_result_fits(
            sanitized, limit, len(elided_entries), include_structured=include_structured
        ):
            stub = _make_elision_stub(
                orig_data_copy, path="data", use_resource_links=include_structured
            )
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


def _strip_volatile_timestamps(obj: object) -> object:
    """Strip wall-clock ``timestamp_utc`` fields when computing content-addressed elision keys."""
    if isinstance(obj, dict):
        return {k: _strip_volatile_timestamps(v) for k, v in obj.items() if k != "timestamp_utc"}
    if isinstance(obj, list):
        return [_strip_volatile_timestamps(v) for v in obj]
    return obj


def _payloads_equivalent_within_noise(a: object, b: object, *, abs_tol: float) -> bool:
    """Return True iff two JSON-sanitized payloads match structurally and numerically within ``abs_tol``.

    Ignores wall-clock ``timestamp_utc`` fields and uses the published CUDA beta2016 noise floor
    so identical GPU calls deduplicate without rounding-boundary cliffs, while genuinely distinct
    or stochastic payloads (exceeding ``abs_tol``) still get separate content-addressed artifacts.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a = {k for k in a if k != "timestamp_utc"}
        keys_b = {k for k in b if k != "timestamp_utc"}
        if keys_a != keys_b:
            return False
        return all(_payloads_equivalent_within_noise(a[k], b[k], abs_tol=abs_tol) for k in keys_a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(
            _payloads_equivalent_within_noise(x, y, abs_tol=abs_tol)
            for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= abs_tol
    return type(a) is type(b) and a == b


def _collect_referenced_pose_context(
    workspace: AgentWorkspace, arguments: Mapping[str, object]
) -> tuple[tuple[tuple[str, str], ...], int, bool, bool]:
    """Collect ``(((pose_id, hash_pose), ...), max_atoms, any_gpu, any_multichain)`` for referenced poses."""
    seen: dict[str, tuple[str, int, bool, bool]] = {}

    def _visit(val: object) -> None:
        if isinstance(val, str):
            if val not in seen and val in workspace._poses:
                pose = workspace._poses[val]
                seen[val] = (
                    hash_pose(pose),
                    int(pose.n_atoms),
                    str(pose.device).strip().lower() != "cpu",
                    len(pose.chains) >= 2,
                )
        elif isinstance(val, list):
            for item in val:
                _visit(item)
        elif isinstance(val, dict):
            for sub in val.values():
                _visit(sub)

    for v in arguments.values():
        _visit(v)
    if not seen:
        return (), 0, False, False
    hashes = tuple((pid, seen[pid][0]) for pid in sorted(seen))
    max_atoms = max(info[1] for info in seen.values())
    any_gpu = any(info[2] for info in seen.values())
    any_multichain = any(info[3] for info in seen.values())
    return hashes, max_atoms, any_gpu, any_multichain


def _stamp_elision_and_build_link(
    *,
    stub_ref: dict[str, object],
    art_id: str,
    art_meta: Mapping[str, object],
    tool_name: str,
    fpath: str,
    reused_within_noise: bool,
    use_resource_link: bool = True,
) -> tuple[str, dict[str, object]]:
    """Stamp artifact metadata onto an elision stub and build its protocol-appropriate pointer block."""
    raw_art_bytes = art_meta.get("record_bytes", art_meta.get("n_bytes"))
    art_bytes = raw_art_bytes if isinstance(raw_art_bytes, int) else 0
    art_uri = f"demotic://workspace/artifacts/{art_id}"
    stub_ref["artifact_id"] = art_id
    stub_ref["artifact_uri"] = art_uri
    if reused_within_noise:
        stub_ref["deduplicated_within_noise"] = True
        stub_ref["hint"] = (
            "Elided to fit max_response_bytes; reused earlier identical-call artifact within "
            "the published CUDA noise floor."
        )
    if use_resource_link:
        desc = (
            f"Full unelided value for {fpath!r} from {tool_name} "
            f"({art_bytes:,} B UTF-8; supports offset/limit ranged read"
            + (
                "; reused from an earlier identical call within the published CUDA noise floor)."
                if reused_within_noise
                else ")."
            )
        )
        block: dict[str, object] = {
            "type": "resource_link",
            "uri": art_uri,
            "name": fpath,
            "size": art_bytes,
            "description": desc,
            "mimeType": "application/json",
        }
        return art_uri, block
    noise_note = (
        " (reused from an earlier identical call within the published CUDA noise floor)"
        if reused_within_noise
        else ""
    )
    text_block: dict[str, object] = {
        "type": "text",
        "text": (
            f"Elided field {fpath!r} from {tool_name} ({art_bytes:,} B UTF-8): "
            f"read {art_uri} via resources/read with offset/limit{noise_note}."
        ),
    }
    return art_uri, text_block


def _dumps_strict(payload: dict[str, Any]) -> str:
    return json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False)


class DemoticMCPServer:
    """JSON-RPC 2.0 MCP server exposing Demotic's ``AgentToolbox`` and workspace resources."""

    def __init__(
        self,
        toolbox: AgentToolbox | None = None,
        *,
        max_response_bytes: int = MAX_MCP_RESPONSE_BYTES,
        default_page_size: int | None | Literal["auto"] = "auto",
        max_elision_call_cache: int = MAX_ELISION_CALL_CACHE,
    ) -> None:
        self.toolbox = toolbox if toolbox is not None else AgentToolbox(AgentWorkspace())
        self.max_response_bytes = max(2048, int(max_response_bytes))
        if (
            isinstance(max_elision_call_cache, bool)
            or not isinstance(max_elision_call_cache, int)
            or max_elision_call_cache <= 0
        ):
            raise ValueError(
                "max_elision_call_cache must be a positive integer, "
                f"got {max_elision_call_cache!r}."
            )
        self.max_elision_call_cache: int = max_elision_call_cache
        if default_page_size == "auto":
            self.default_page_size: int | None | Literal["auto"] = "auto"
        elif default_page_size is None:
            self.default_page_size = None
        else:
            if isinstance(default_page_size, bool) or int(default_page_size) <= 0:
                raise ValueError(
                    "default_page_size must be a positive integer, None, or 'auto', "
                    f"got {default_page_size!r}."
                )
            self.default_page_size = int(default_page_size)
        self._client_requested_version: str | None = None
        self._negotiated_protocol_version: str | None = None
        self._elision_call_cache: dict[str, str] = {}
        self._last_artifact_eviction_count: int = self.toolbox.workspace.artifact_eviction_count

    def _supports_v2025_06_18(self) -> bool:
        """True iff this session uses MCP 2025-06-18 (or is uninitialized, defaulting to MCP_PROTOCOL_VERSION).

        Gating ``Tool.outputSchema``, ``Tool._meta``, ``CallToolResult.structuredContent``,
        ``resource_link`` content blocks, and ``TextResourceContents._meta`` on this predicate
        keeps ``2024-11-05`` and ``2025-03-26`` sessions strictly compliant with their schemas.
        """
        effective = self._negotiated_protocol_version or MCP_PROTOCOL_VERSION
        return effective in _V2025_06_18_VERSIONS

    def _prune_elision_call_cache(self) -> None:
        """Keep ``_elision_call_cache`` synchronized with workspace evictions and bounded by LRU cap."""
        ws = self.toolbox.workspace
        evictions = ws.artifact_eviction_count
        if evictions != self._last_artifact_eviction_count:
            stale_keys = [
                k for k, aid in self._elision_call_cache.items() if not ws.has_artifact(aid)
            ]
            for k in stale_keys:
                self._elision_call_cache.pop(k, None)
            self._last_artifact_eviction_count = evictions
        while len(self._elision_call_cache) > self.max_elision_call_cache:
            self._elision_call_cache.pop(next(iter(self._elision_call_cache)), None)

    def _store_or_dedup_elided_artifact(
        self,
        *,
        tool_name: str,
        fpath: str,
        orig_val: object,
        arguments: Mapping[str, object],
    ) -> tuple[str, dict[str, object], bool]:
        """Persist an elided MCP field with exact content-addressing plus noise-bounded CUDA dedup.

        Returns ``(artifact_id, artifact_meta, reused_within_noise)``.
        """
        self._prune_elision_call_cache()
        elided_payload: dict[str, object] = {
            "tool": tool_name,
            "path": fpath,
            "value": orig_val,
        }
        sanitized_payload = _sanitize_json(elided_payload)
        canonical_bytes = json.dumps(
            _strip_volatile_timestamps(sanitized_payload),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        digest16 = hashlib.sha256(canonical_bytes).hexdigest()[:16]
        art_id = f"elided:{tool_name}:{digest16}:{fpath}"

        # Fast path: exact byte-for-byte content match (always hit on CPU and deterministic GPU tools)
        existing_meta = self.toolbox.workspace.get_artifact_meta(art_id)
        if existing_meta is not None:
            return art_id, existing_meta, False

        # Device-aware noise-bounded dedup: identical GPU call + identical poses within published CUDA noise floor
        pose_hashes, max_atoms, any_gpu, any_multichain = _collect_referenced_pose_context(
            self.toolbox.workspace, arguments
        )
        call_key: str | None = None
        if any_gpu and max_atoms > 0 and pose_hashes:
            if any_multichain:
                half_a = max(1, max_atoms // 2)
                half_b = max(1, max_atoms - half_a)
                noise_tol = cuda_interface_noise_floor_reu(max_atoms, half_a, half_b, device="cuda")
            else:
                noise_tol = cuda_score_noise_floor_reu(max_atoms, device="cuda")
            call_key = hashlib.sha256(
                json.dumps(
                    {
                        "t": tool_name,
                        "p": fpath,
                        "a": _sanitize_json(dict(arguments)),
                        "h": [list(pair) for pair in pose_hashes],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            prev_id = self._elision_call_cache.get(call_key)
            if prev_id is not None:
                prev_meta = self.toolbox.workspace.get_artifact_meta(prev_id)
                if prev_meta is not None:
                    prev_rec = self.toolbox.workspace.get_artifact(prev_id)
                    prev_payload = prev_rec.get("payload")
                    if isinstance(prev_payload, dict) and _payloads_equivalent_within_noise(
                        prev_payload.get("value"),
                        sanitized_payload["value"],
                        abs_tol=noise_tol,
                    ):
                        # Refresh LRU position in bounded call cache
                        self._elision_call_cache.pop(call_key, None)
                        self._elision_call_cache[call_key] = prev_id
                        return prev_id, prev_meta, True
                else:
                    self._elision_call_cache.pop(call_key, None)

        art_meta = self.toolbox.workspace.store_artifact(
            art_id,
            elided_payload,
            kind="mcp_elided_field",
        )
        self._prune_elision_call_cache()
        if call_key is not None:
            self._elision_call_cache.pop(call_key, None)
            self._elision_call_cache[call_key] = art_id
            while len(self._elision_call_cache) > self.max_elision_call_cache:
                self._elision_call_cache.pop(next(iter(self._elision_call_cache)), None)
        return art_id, art_meta, False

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
                self._client_requested_version = req_ver if isinstance(req_ver, str) else None
                negotiated_ver = (
                    req_ver
                    if isinstance(req_ver, str) and req_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS
                    else MCP_PROTOCOL_VERSION
                )
                self._negotiated_protocol_version = negotiated_ver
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
                supports_2506 = self._supports_v2025_06_18()
                all_tools = self.toolbox.mcp_tools()
                if not supports_2506:
                    all_tools = [
                        {k: v for k, v in t.items() if k not in ("outputSchema", "_meta")}
                        for t in all_tools
                    ]
                has_cursor = "cursor" in params and params["cursor"] is not None
                has_page_size = "page_size" in params and params["page_size"] is not None
                resolved_default_ps: int | None
                if self.default_page_size == "auto":
                    resolved_default_ps = (
                        DEFAULT_MCP_TOOLS_PAGE_SIZE
                        if self._client_requested_version == "2025-06-18"
                        else None
                    )
                else:
                    resolved_default_ps = self.default_page_size
                if not has_cursor and not has_page_size and resolved_default_ps is None:
                    result = {"tools": all_tools}
                else:
                    eff_default_ps = (
                        resolved_default_ps
                        if resolved_default_ps is not None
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
                supports_2506 = self._supports_v2025_06_18()
                resp = self.toolbox.call(tool_name, arguments)
                bounded_dict, elided_entries = _elide_tool_payload_to_budget(
                    resp.to_dict(),
                    self.max_response_bytes,
                    include_structured=supports_2506,
                )
                extra_blocks: list[dict[str, object]] = []
                if elided_entries:
                    elided_artifacts: dict[str, str] = {}
                    for fpath, orig_val, stub_ref in elided_entries:
                        art_id, art_meta, reused_within_noise = (
                            self._store_or_dedup_elided_artifact(
                                tool_name=tool_name,
                                fpath=fpath,
                                orig_val=orig_val,
                                arguments=arguments,
                            )
                        )
                        art_uri, pointer_block = _stamp_elision_and_build_link(
                            stub_ref=stub_ref,
                            art_id=art_id,
                            art_meta=art_meta,
                            tool_name=tool_name,
                            fpath=fpath,
                            reused_within_noise=reused_within_noise,
                            use_resource_link=supports_2506,
                        )
                        elided_artifacts[fpath] = art_uri
                        extra_blocks.append(pointer_block)
                    elided_meta = bounded_dict.get("_elided")
                    if isinstance(elided_meta, dict):
                        elided_meta["artifacts"] = elided_artifacts

                data_obj = bounded_dict.get("data")
                if isinstance(data_obj, dict):
                    ft_art = data_obj.get("full_tables_artifact")
                    if isinstance(ft_art, dict) and isinstance(ft_art.get("artifact_id"), str):
                        ft_id = str(ft_art["artifact_id"])
                        raw_ft_bytes = ft_art.get("record_bytes", ft_art.get("n_bytes"))
                        ft_bytes = raw_ft_bytes if isinstance(raw_ft_bytes, int) else 0
                        ft_uri = f"demotic://workspace/artifacts/{ft_id}"
                        if supports_2506:
                            extra_blocks.append(
                                {
                                    "type": "resource_link",
                                    "uri": ft_uri,
                                    "name": ft_id,
                                    "size": ft_bytes,
                                    "description": (
                                        f"Offloaded full diagnostic tables for {tool_name} "
                                        f"({ft_bytes:,} B UTF-8; supports offset/limit ranged read)."
                                    ),
                                    "mimeType": "application/json",
                                }
                            )
                        else:
                            extra_blocks.append(
                                {
                                    "type": "text",
                                    "text": (
                                        f"Offloaded full diagnostic tables for {tool_name} "
                                        f"({ft_bytes:,} B UTF-8): read {ft_uri} via "
                                        "resources/read with offset/limit."
                                    ),
                                }
                            )

                content_blocks: list[dict[str, object]] = [
                    {
                        "type": "text",
                        "text": _serialize_tool_text(bounded_dict),
                    },
                    *extra_blocks,
                ]
                call_result: dict[str, object] = {
                    "content": content_blocks,
                    "isError": not resp.ok,
                }
                if supports_2506:
                    call_result["structuredContent"] = bounded_dict
                # Final post-stamp wire guard: guarantee actual JSON-RPC wire bytes never exceed max_response_bytes
                raw_resp_dict = resp.to_dict()
                final_wire = len(
                    json.dumps(
                        {"jsonrpc": "2.0", "id": req_id, "result": call_result}, allow_nan=False
                    ).encode("utf-8")
                )
                if final_wire > self.max_response_bytes and isinstance(
                    raw_resp_dict.get("data"), dict
                ):
                    orig_data_full = _sanitize_json(raw_resp_dict["data"])
                    full_stub = _make_elision_stub(
                        orig_data_full, path="data", use_resource_links=supports_2506
                    )
                    art_id_all, meta_all, reused_all = self._store_or_dedup_elided_artifact(
                        tool_name=tool_name,
                        fpath="data",
                        orig_val=orig_data_full,
                        arguments=arguments,
                    )
                    uri_all, link_all = _stamp_elision_and_build_link(
                        stub_ref=full_stub,
                        art_id=art_id_all,
                        art_meta=meta_all,
                        tool_name=tool_name,
                        fpath="data",
                        reused_within_noise=reused_all,
                        use_resource_link=supports_2506,
                    )
                    collapsed = _sanitize_json(raw_resp_dict)
                    collapsed["data"] = full_stub
                    collapsed["_elided"] = {
                        "max_response_bytes": self.max_response_bytes,
                        "fields": ["data"],
                        "artifacts": {"data": uri_all},
                    }
                    call_result = {
                        "content": [
                            {"type": "text", "text": _serialize_tool_text(collapsed)},
                            link_all,
                        ],
                        "isError": not resp.ok,
                    }
                    if supports_2506:
                        call_result["structuredContent"] = collapsed
                    # Ultra-tight cap guard (e.g. max_response_bytes=2048 on 2025-06-18 2x wire):
                    # drop optional non-required envelope extras while keeping valid JSON + outputSchema
                    collapsed_wire = len(
                        json.dumps(
                            {"jsonrpc": "2.0", "id": req_id, "result": call_result},
                            allow_nan=False,
                        ).encode("utf-8")
                    )
                    if collapsed_wire > self.max_response_bytes:
                        for opt_key in ("guardrails", "next_suggested_tools"):
                            collapsed.pop(opt_key, None)
                        for opt_stub_key in ("sample_keys", "preview", "hint", "sha256"):
                            full_stub.pop(opt_stub_key, None)
                        raw_sum = collapsed.get("summary")
                        if isinstance(raw_sum, str) and len(raw_sum) > 120:
                            collapsed["summary"] = raw_sum[:117] + "..."
                        call_result["content"] = [
                            {"type": "text", "text": _serialize_tool_text(collapsed)},
                            link_all,
                        ]
                        if supports_2506:
                            call_result["structuredContent"] = collapsed
                result = call_result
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
                is_artifact_read = uri.startswith("demotic://workspace/artifacts/")
                if uri == "demotic://workspace/poses":
                    payload: object = self.toolbox.workspace.list_poses()
                elif uri == "demotic://workspace/ledger":
                    payload = self.toolbox.workspace.ledger()
                elif uri == "demotic://workspace/artifacts":
                    payload = self.toolbox.workspace.list_artifacts()
                elif is_artifact_read:
                    art_id = uri.removeprefix("demotic://workspace/artifacts/")
                    payload = self.toolbox.workspace.get_artifact(art_id)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown resource URI: {uri!r}"},
                    }

                has_offset = "offset" in params and params["offset"] is not None
                has_limit = "limit" in params and params["limit"] is not None
                full_text = json.dumps(
                    _sanitize_json(payload), separators=(",", ":"), allow_nan=False
                )
                full_bytes = full_text.encode("utf-8")
                total_bytes = len(full_bytes)

                supports_2506 = self._supports_v2025_06_18()
                if not has_offset and not has_limit:
                    if total_bytes > self.max_response_bytes:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": (
                                    f"Resource {uri!r} is {total_bytes:,} UTF-8 bytes, exceeding "
                                    f"max_response_bytes={self.max_response_bytes:,}. Re-read with "
                                    f"explicit ranged parameters, e.g. "
                                    f'{{"uri": "{uri}", "offset": 0, "limit": {self.max_response_bytes}}} '
                                    f"(totalBytes={total_bytes})."
                                ),
                                "data": {
                                    "uri": uri,
                                    "totalBytes": total_bytes,
                                    "maxResponseBytes": self.max_response_bytes,
                                    "suggestedParams": {
                                        "uri": uri,
                                        "offset": 0,
                                        "limit": self.max_response_bytes,
                                    },
                                },
                            },
                        }
                    range_meta: dict[str, object] = {
                        "io.demotic/offset": 0,
                        "io.demotic/returnedBytes": total_bytes,
                        "io.demotic/totalBytes": total_bytes,
                        "io.demotic/nextOffset": None,
                        "io.demotic/truncated": False,
                        "io.demotic/encoding": "utf-8",
                    }
                    content_block: dict[str, object] = {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": full_text,
                    }
                    read_res: dict[str, object] = {
                        "contents": [content_block],
                        "offset": 0,
                        "limit": self.max_response_bytes,
                        "returnedBytes": total_bytes,
                        "totalBytes": total_bytes,
                        "nextOffset": None,
                    }
                    if supports_2506:
                        content_block["_meta"] = range_meta
                    else:
                        read_res["_meta"] = range_meta
                    result = read_res
                else:
                    raw_off = params.get("offset", 0)
                    if isinstance(raw_off, bool) or not isinstance(raw_off, int) or raw_off < 0:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": "Invalid params: 'offset' must be a non-negative integer.",
                            },
                        }
                    if has_limit:
                        raw_lim = params["limit"]
                        if (
                            isinstance(raw_lim, bool)
                            or not isinstance(raw_lim, int)
                            or raw_lim <= 0
                        ):
                            return {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {
                                    "code": -32602,
                                    "message": "Invalid params: 'limit' must be a positive integer.",
                                },
                            }
                        eff_limit = min(raw_lim, self.max_response_bytes)
                    else:
                        eff_limit = self.max_response_bytes

                    if raw_off > total_bytes:
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": (
                                    f"Invalid params: offset {raw_off} exceeds totalBytes ({total_bytes})."
                                ),
                            },
                        }
                    chunk_text, returned_bytes = _slice_utf8_bytes(full_bytes, raw_off, eff_limit)
                    next_off: int | None = (
                        (raw_off + returned_bytes)
                        if (raw_off + returned_bytes) < total_bytes
                        else None
                    )
                    ranged_meta: dict[str, object] = {
                        "io.demotic/offset": raw_off,
                        "io.demotic/returnedBytes": returned_bytes,
                        "io.demotic/totalBytes": total_bytes,
                        "io.demotic/nextOffset": next_off,
                        "io.demotic/truncated": next_off is not None,
                        "io.demotic/encoding": "utf-8",
                    }
                    ranged_block: dict[str, object] = {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": chunk_text,
                    }
                    ranged_res: dict[str, object] = {
                        "contents": [ranged_block],
                        "offset": raw_off,
                        "limit": eff_limit,
                        "returnedBytes": returned_bytes,
                        "totalBytes": total_bytes,
                        "nextOffset": next_off,
                    }
                    if supports_2506:
                        ranged_block["_meta"] = ranged_meta
                    else:
                        ranged_res["_meta"] = ranged_meta
                    result = ranged_res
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
