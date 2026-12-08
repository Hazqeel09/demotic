"""Cross-Audit Property & Adversarial Falsification Guard Suite (Parts IV–X).

Distills every structural bug class discovered across Parts IV, VI, VII, VIII, IX, and X into
fast, falsifiable property tests modeled on external adversarial review:

1. **Atom-order canonicalization of `Pose` construction** across all 8 fixtures (replacing the
   vacuous within-residue `atom_order_permutation` relation with the strictly stronger property).
2. **MS-14 vacuity guard + canary falsification + full 14/14 metric coverage (37 live checks)**
   proving every `InvarianceKind` rejects a non-invariant canary AND exercises all 14 metrics
   (including the 5 confidence/selectivity ranking metrics via deterministic synthetic PAE/pLDDT
   and an `A_D` off-target decoy), plus bounded recorded tolerances (`0 <= rtol <= 0.25`,
   `0 <= atol <= 1.0`) and strict bare-string / unknown-metric validation.
3. **Observed-device provenance**: `capture_provenance()` never guesses `cuda.is_available()`,
   CPU-canonicalized oracles and pure-CPU analytics record `"cpu"`, arbitrary-callable
   orchestrators (`BatchRunner`, `StagePipeline`) record `"unknown"`, and CellGemma observes real
   model/pose devices.
4. **Discriminating & complete per-tool MCP `outputSchema`**: `>= 85` distinct `data` schemas
   across 98 tools, Draft 2020-12 `oneOf` success/error recovery branches with 0 undeclared
   top-level keys across all 98/98 tools, `2025-06-18` page-1 `<= 48 KB` compact / legacy
   unpaginated `<= 215 KB` compact, `2024-11-05` compatibility, AND live Draft 2020-12 structural
   validation of real `tools/call` `structuredContent` responses (plus negative falsification).
5. **Honest wire-level MCP byte budgets, fail-loud unranged reads & bounded artifact lifecycle**:
   full JSON-RPC wire bytes `<= max_response_bytes` across `(65536, 32768, 8192, 4096)`,
   oversized unranged `resources/read` refuses `-32602` (never truncated JSON), exact UTF-8 byte
   `size == totalBytes` on `resource_link`, lossless bounded chunk reassembly, content-addressed
   elision deduplication (6 identical calls -> 1 stable URI), and bounded LRU eviction of elided
   artifacts only (`MAX_WORKSPACE_ARTIFACT_BYTES`).
6. **Veto boundary inclusivity (`veto_inclusive`)**: exact boundary pinning at `dBUNS == 3.0` and
   `sc_value == 0.55` for both `veto_inclusive=True` and `False`, plus live `1BRS A_D` BindCraft
   filter boundary check.
7. **Upstream `PoseStack` drift guard & thread-safe `_BUILD_LOCK`** concurrency determinism.
8. **Historical audit property matrix** (Parts IV–VIII): 5-state crypto fail-closed, MS-13
   tampered-certificate refusal, RFC 6962 Merkle consistency proofs across all `1 <= m <= n <= 8`,
   random `SO(3)` invariance of surface/H-bond metrics, and `poses_equivalent` metric axioms.
"""

from __future__ import annotations

import json
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import torch

import demotic as dm
from demotic.agent.mcp_server import (
    MAX_MCP_RESPONSE_BYTES,
    SUPPORTED_MCP_PROTOCOL_VERSIONS,
    DemoticMCPServer,
)
from demotic.core.crypto import (
    compute_verification_status,
    generate_ed25519_keypair,
    verify_sealed_bytes,
)
from demotic.core.pose import _move_pose_stack_to_device
from demotic.interop.oracles import run_domain_oracle
from demotic.validation.exposure_ledger import (
    MerkleExposureLedger,
    verify_merkle_consistency_proof,
)
from demotic.validation.metrics_registry import (
    METRIC_REGISTRY,
    InvarianceKind,
    MetricRegistry,
    MetricSpec,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BRS = FIXTURES / "1BRS.pdb"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"
MEL = FIXTURES / "1MEL.pdb"


def _reverse_within_each_residue(arr: Any) -> np.ndarray:
    """Return a non-identity index permutation reversing atom order within each residue block."""
    keys = list(zip(arr.chain_id, arr.res_id, arr.ins_code, strict=True))
    blocks: list[np.ndarray] = []
    start = 0
    while start < len(keys):
        end = start + 1
        while end < len(keys) and keys[end] == keys[start]:
            end += 1
        blocks.append(np.arange(end - 1, start - 1, -1, dtype=np.int64))
        start = end
    return np.concatenate(blocks) if blocks else np.arange(0, dtype=np.int64)


def _with_synthetic_confidence_and_offtarget(pose: dm.Pose, *, seed: int = 42) -> dm.Pose:
    """Attach deterministic PAE/pLDDT arrays and an A_D off-target decoy for 14/14 MS-14 coverage."""
    rng = np.random.default_rng(seed)
    arr = pose.to_atom_array()
    n_res = pose.n_residues
    ca_xyz = np.asarray(arr.coord[arr.atom_name == "CA"], dtype=np.float64)
    assert ca_xyz.shape == (n_res, 3)
    d = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    pae = np.clip(0.8 * d + rng.normal(0.0, 0.5, (n_res, n_res)), 0.5, 31.0)
    pae = 0.5 * (pae + pae.T)
    np.fill_diagonal(pae, 0.5)
    plddt = np.clip(95.0 - 0.5 * d.mean(axis=1), 50.0, 99.0)

    off_coords = pose.coords_numpy().copy()
    off_coords[arr.chain_id == "D"] += np.array([1.5, 0.0, 0.0], dtype=np.float64)
    off_pose = pose.with_coords(off_coords)

    out = pose.clone()
    out.metadata = {
        **dict(pose.metadata),
        "pae": pae,
        "plddt": plddt,
        "off_target_poses": {"shifted_decoy": off_pose},
    }
    return out


def _matches_json_type(val: Any, jtype: str) -> bool:
    if jtype == "null":
        return val is None
    if jtype == "boolean":
        return isinstance(val, bool)
    if jtype == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if jtype == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if jtype == "string":
        return isinstance(val, str)
    if jtype == "array":
        return isinstance(val, list)
    if jtype == "object":
        return isinstance(val, dict)
    return False


def _validate_json_schema(val: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Strict Draft 2020-12 structural validator (type, const, required, properties, oneOf)."""
    if "const" in schema and val != schema["const"]:
        raise AssertionError(
            f"JSON Schema const mismatch at {path}: expected {schema['const']!r}, got {val!r}"
        )
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_matches_json_type(val, a) for a in allowed):
            raise AssertionError(
                f"JSON Schema type mismatch at {path}: expected {allowed}, got {type(val).__name__}={val!r}"
            )
    for req in schema.get("required", []):
        if not isinstance(val, dict) or req not in val:
            raise AssertionError(f"Missing required property {req!r} at {path}")
    if isinstance(val, dict) and isinstance(schema.get("properties"), dict):
        for k, sub in schema["properties"].items():
            if k in val:
                _validate_json_schema(val[k], sub, f"{path}.{k}")
    one_of = schema.get("oneOf")
    if isinstance(one_of, list):
        n_match = 0
        for branch in one_of:
            try:
                _validate_json_schema(val, branch, f"{path}.<oneOf>")
                n_match += 1
            except AssertionError:
                pass
        if n_match != 1:
            raise AssertionError(
                f"JSON Schema oneOf failure at {path}: expected exactly 1 matching branch, got {n_match}"
            )


class TestPartIXPropertyAndFalsificationGuards:
    def test_pose_construction_is_atom_order_canonical(self) -> None:
        """Loading the same atoms in reversed within-residue order yields a bit-identical Pose across all fixtures."""
        fixtures = sorted(FIXTURES.glob("*.pdb")) + sorted(FIXTURES.glob("*.cif"))
        assert len(fixtures) >= 8
        for path in fixtures:
            p = dm.Pose.from_file(path, device="cpu")
            arr = p.to_atom_array()
            perm = _reverse_within_each_residue(arr)
            assert not np.array_equal(perm, np.arange(len(arr))), (
                f"{path.name}: permutation was trivial"
            )
            q = dm.Pose.from_atom_array(
                arr[perm],
                device="cpu",
                strip_hydrogens="never",
                no_opt_h=True,
                name=f"{p.name}_perm",
            )
            assert np.array_equal(arr.atom_name, q.to_atom_array().atom_name), path.name
            assert float(np.abs(p.coords_numpy() - q.coords_numpy()).max()) == 0.0, path.name
            assert (
                float(
                    np.abs(
                        p.pose_stack.coords[0].detach().cpu().numpy()
                        - q.pose_stack.coords[0].detach().cpu().numpy()
                    ).max()
                )
                == 0.0
            ), path.name
            assert dm.hash_pose(p) == dm.hash_pose(q), path.name

    def test_ms14_vacuity_guard_canary_falsification_and_all_14_of_14_metrics(self) -> None:
        """Every InvarianceKind catches a non-invariant canary, identity perturbations fail loud, and 14/14 metrics pass 37/37 checks."""
        brs = dm.Pose.from_file(BRS, device="cpu")

        # 1. Vacuity guard: identity perturbation (spectator_shift_A=0.0) MUST become an unexpected_skip, never a pass
        vac = dm.run_metamorphic_suite(
            brs, interface="A_D", metrics=["sc_value"], spectator_shift_A=0.0
        )
        assert vac.all_passed is False
        assert vac.n_unexpected_skips == 1
        assert "perturbation is the identity" in vac.unexpected_skips[0]

        # 2. Canary falsification: every declared InvarianceKind MUST reject a deliberately non-invariant metric
        canary_reg = MetricRegistry()
        canary_reg.register(
            MetricSpec(
                name="canary_se3_max_x",
                tier="binding",
                role="diagnostic",
                higher_is_better=True,
                fn=lambda p, _=None: float(p.coords_numpy()[:, 0].max()),
                invariant_under=("se3_rigid",),
                scope="whole_pose",
            )
        )

        def _index_weighted_dist(p: dm.Pose, _iface: str | None = None) -> float:
            c = p.coords_numpy()
            d = np.linalg.norm(c - c.mean(axis=0), axis=1)
            w = np.arange(1, len(d) + 1, dtype=np.float64)
            return float((w * d).sum() / w.sum())

        canary_reg.register(
            MetricSpec(
                name="canary_chain_perm_weighted",
                tier="binding",
                role="diagnostic",
                higher_is_better=True,
                fn=_index_weighted_dist,
                invariant_under=("se3_rigid", "chain_permutation"),
                scope="whole_pose",
            )
        )

        def _whole_pose_rg(p: dm.Pose, _iface: str | None = None) -> float:
            c = p.coords_numpy()
            return float(np.sqrt(np.mean(np.sum((c - c.mean(axis=0)) ** 2, axis=1))))

        canary_reg.register(
            MetricSpec(
                name="canary_spectator_rg",
                tier="binding",
                role="diagnostic",
                higher_is_better=True,
                fn=_whole_pose_rg,
                invariant_under=("se3_rigid", "spectator_chain_shift"),
                scope="declared_interface_only",
            )
        )

        canary_suite = dm.run_metamorphic_suite(brs, interface="A_D", registry=canary_reg)
        by_key = {(r.metric_name, r.invariance): r for r in canary_suite.results}
        expected_canary_fails = {
            "se3_rigid": "canary_se3_max_x",
            "chain_permutation": "canary_chain_perm_weighted",
            "spectator_chain_shift": "canary_spectator_rg",
        }
        assert set(expected_canary_fails.keys()) == set(get_args(InvarianceKind))
        for kind, cname in expected_canary_fails.items():
            res = by_key[(cname, kind)]
            assert res.passed is False and res.abs_diff > 1.0, (
                f"InvarianceKind {kind!r} failed to falsify canary {cname!r} (diff={res.abs_diff})"
            )

        # 3. Full 14/14 shipped metric coverage with deterministic synthetic PAE/pLDDT + off-target decoy
        brs_full = _with_synthetic_confidence_and_offtarget(brs, seed=42)
        suite = dm.run_metamorphic_suite(brs_full, interface="A_D")
        assert suite.all_passed is True
        assert suite.n_failed == 0
        assert suite.skipped == ()
        assert suite.unexpected_skips == ()
        # 5 whole-pose * 2 + 9 interface-scoped * 3 = 37 live non-vacuous checks across all 14 metrics
        assert suite.n_checks == 37
        covered_metrics = {r.metric_name for r in suite.results}
        assert covered_metrics == {s.name for s in METRIC_REGISTRY.list()}
        by_kind = Counter(r.invariance for r in suite.results)
        for kind in get_args(InvarianceKind):
            assert by_kind[kind] >= 9, (kind, by_kind[kind])

    def test_provenance_device_is_observed_never_guessed_across_artifacts(self) -> None:
        """capture_provenance() returns 'unknown' when unspecified and real observed device on oracles/analytics."""
        assert dm.capture_provenance().device == "unknown"
        brs_cpu = dm.Pose.from_file(BRS, device="cpu")

        # CPU-canonicalized oracles MUST record device="cpu" even on CUDA workstations
        for oid, cfg in (
            ("bindcraft_filters", {"interface": "A_D"}),
            ("backbone_kinematics", None),
        ):
            bundle = run_domain_oracle(oid, pose=brs_cpu, config=cfg)
            assert bundle.provenance.device == "cpu", (oid, bundle.provenance.device)

        # Pure-CPU analytics explicitly record device="cpu"
        elec = dm.analyze_electrostatics(brs_cpu, interface="A_D")
        assert elec.provenance is not None and elec.provenance.device == "cpu"
        agg = dm.compute_aggregation_propensity(brs_cpu)
        assert agg.provenance is not None and agg.provenance.device == "cpu"
        claim_rep = dm.audit_manuscript_claims(
            explicit_claims={"sc_value": 0.768}, artifacts={"sc_value": 0.768}
        )
        assert claim_rep.provenance is not None and claim_rep.provenance.device == "cpu"

    def test_mcp_per_tool_output_schemas_discriminate_and_validate_live_structured_content(
        self,
    ) -> None:
        """Per-tool outputSchemas discriminate (>=85 distinct), declare error+success oneOf, and leave 0 undeclared fields."""
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        srv = DemoticMCPServer(tb, default_page_size=None)
        tl = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert tl is not None
        tl_compact_bytes = len(json.dumps(tl, separators=(",", ":"), default=str).encode("utf-8"))
        assert tl_compact_bytes <= 235_000, (
            f"Unpaginated compact tools/list grew to {tl_compact_bytes:,} B"
        )
        # 2025-06-18 auto-paginated page 1 stays well under 48 KB compact (~12K tokens)
        srv_auto = DemoticMCPServer(tb)
        srv_auto.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        tl_p1 = srv_auto.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        assert tl_p1 is not None
        assert len(tl_p1["result"]["tools"]) == 25 and "nextCursor" in tl_p1["result"]
        assert len(json.dumps(tl_p1, separators=(",", ":"), default=str).encode("utf-8")) <= 48_000

        tools = tl["result"]["tools"]
        assert len(tools) == len(tb.tool_names)
        by_name = {t["name"]: t for t in tools}

        distinct_data = {
            json.dumps(t["outputSchema"]["properties"]["data"], sort_keys=True) for t in tools
        }
        assert len(distinct_data) >= 85, (
            f"Expected >=85 distinct per-tool data schemas, got {len(distinct_data)}"
        )

        # ALL 98/98 tools on {}: ZERO undeclared top-level keys + strict Draft 2020-12 oneOf validation!
        for idx_empty, tname in enumerate(tb.tool_names, start=100):
            r_empty = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx_empty,
                    "method": "tools/call",
                    "params": {"name": tname, "arguments": {}},
                }
            )
            assert r_empty is not None
            sc_empty = r_empty["result"]["structuredContent"]
            declared = set(by_name[tname]["outputSchema"]["properties"].keys())
            undeclared = set(sc_empty.keys()) - declared
            assert not undeclared, (
                f"{tname} returned undeclared top-level fields: {sorted(undeclared)}"
            )
            _validate_json_schema(sc_empty, by_name[tname]["outputSchema"], f"{tname}[empty]")

        # Report metadata fields (provenance, method_provenance) are explicitly declared inside data.properties
        elec_data_props = by_name["analyze_electrostatics"]["outputSchema"]["properties"]["data"][
            "properties"
        ]
        assert "provenance" in elec_data_props and "method_provenance" in elec_data_props

        # Live validation across 23 diverse tools (summary, elided full, multi-branch reports, isError)
        live_calls: list[tuple[str, dict[str, object]]] = [
            ("load_pose", {"path": str(BRS), "pose_id": "brs"}),
            ("load_pose", {"path": str(UBQ), "pose_id": "ubq"}),
            ("list_poses", {}),
            ("inspect_pose", {"pose_id": "brs"}),
            ("score_pose", {"pose_id": "brs"}),
            ("analyze_interface", {"pose_id": "brs", "interface": "A_D"}),
            ("diagnose_pose", {"pose_id": "brs", "interface": "A_D"}),
            ("diagnose_pose", {"pose_id": "brs", "interface": "A_D", "detail": "full"}),
            ("developability", {"pose_id": "ubq"}),
            ("aggregation_propensity", {"pose_id": "ubq"}),
            ("analyze_stability", {"pose_id": "ubq"}),
            ("analyze_stability", {"pose_id": "brs", "interface": "A_D"}),
            ("score_mlip", {"pose_id": "ubq"}),
            ("analyze_electrostatics", {"pose_id": "brs", "interface": "A_D"}),
            ("evaluate_bindcraft_filters", {"pose_id": "brs", "interface": "A_D"}),
            ("guided_triage", {"pose_id": "brs", "interface": "A_D"}),
            ("discover_predictors", {}),
            ("openbox_autopilot_brief", {"pose_id": "brs", "interface": "A_D"}),
            ("get_capability_manifest", {}),
            ("run_domain_oracle", {"oracle_id": "backbone_kinematics", "pose_id": "ubq"}),
            ("check_glycan_shield", {"pose_id": "brs", "interface": "A_D"}),
            (
                "predict_virtual_cell_shift",
                {
                    "expression_tpm": {"EGFR": 120.0, "MET": 40.0},
                    "perturbation_name": "osi",
                    "target_genes": ["EGFR"],
                },
            ),
            ("score_pose", {"pose_id": "missing_pose_is_error"}),
        ]
        for idx, (tname, args) in enumerate(live_calls, start=10):
            reply = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": tname, "arguments": args},
                }
            )
            assert reply is not None
            sc = reply["result"]["structuredContent"]
            os_ = by_name[tname]["outputSchema"]
            undeclared = set(sc.keys()) - set(os_["properties"].keys())
            assert not undeclared, (
                f"{tname} returned undeclared top-level fields: {sorted(undeclared)}"
            )
            if sc.get("ok") and isinstance(sc.get("data"), dict) and not sc["data"].get("_elided"):
                decl_data = set(os_["properties"]["data"].get("properties", {}).keys())
                undec_data = set(sc["data"].keys()) - decl_data
                assert not undec_data, (
                    f"{tname} returned undeclared data fields: {sorted(undec_data)}"
                )
            _validate_json_schema(sc, os_, f"{tname}")

        # Negative falsification: wrong field type inside data AND broken error branch without recovery_hint MUST fail!
        bad_payload = {
            "ok": True,
            "tool": "analyze_interface",
            "summary": "bad",
            "data": {"sc_value": "not-a-number"},
        }
        with pytest.raises(AssertionError, match="type mismatch"):
            _validate_json_schema(
                bad_payload, by_name["analyze_interface"]["outputSchema"], "analyze_interface"
            )
        bad_error = {
            "ok": False,
            "tool": "analyze_interface",
            "summary": "failed",
            "error_type": "ValueError",
        }
        with pytest.raises(AssertionError, match="oneOf"):
            _validate_json_schema(
                bad_error, by_name["analyze_interface"]["outputSchema"], "analyze_interface"
            )

    @pytest.mark.parametrize("cap", [MAX_MCP_RESPONSE_BYTES, 32768, 8192, 4096])
    def test_mcp_wire_budget_and_ranged_artifact_reads_property(self, cap: int) -> None:
        """Full wire response <= cap; unranged oversized reads refuse -32602 (never invalid JSON); ranged reads reassemble bit-for-bit."""
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        tb.call("load_pose", {"path": str(MEL), "pose_id": "1MEL"})
        srv = DemoticMCPServer(tb, max_response_bytes=cap)

        big = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "diagnose_pose",
                    "arguments": {"pose_id": "1MEL", "detail": "full"},
                },
            }
        )
        assert big is not None
        wire = len(json.dumps(big, default=str).encode("utf-8"))
        assert wire <= cap, f"Wire size {wire:,} B exceeded configured max_response_bytes={cap:,} B"
        links = [b for b in big["result"]["content"] if b.get("type") == "resource_link"]
        assert len(links) >= 1
        assert isinstance(links[0]["size"], int) and links[0]["size"] > 0
        assert f"{links[0]['size']:,} B" in links[0]["description"]

        # Unranged read of oversized artifact MUST refuse with -32602 naming offset & exact totalBytes (NEVER truncated JSON!)
        unranged = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "resources/read",
                "params": {"uri": links[0]["uri"]},
            }
        )
        assert unranged is not None and "error" in unranged
        assert unranged["error"]["code"] == -32602
        assert "offset" in unranged["error"]["message"]
        assert unranged["error"]["data"]["totalBytes"] == links[0]["size"]
        assert unranged["error"]["data"]["maxResponseBytes"] == cap

        # Unranged read of a small fitting resource returns complete valid JSON with _meta
        poses_rd = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/poses"},
            }
        )
        assert poses_rd is not None and "result" in poses_rd
        parsed_poses = json.loads(poses_rd["result"]["contents"][0]["text"])
        assert isinstance(parsed_poses, list) and len(parsed_poses) == 1
        assert poses_rd["result"]["contents"][0]["_meta"]["io.demotic/truncated"] is False

        # Ranged chunk reassembly respects cap on every read, matches link.size bit-for-bit, and parses cleanly
        chunks: list[str] = []
        off = 0
        while True:
            rr = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "resources/read",
                    "params": {"uri": links[0]["uri"], "offset": off, "limit": cap * 4},
                }
            )
            assert rr is not None
            rres = rr["result"]
            assert rres["returnedBytes"] <= cap
            assert rres["offset"] == off
            assert rres["totalBytes"] == links[0]["size"]
            meta = rres["contents"][0]["_meta"]
            assert meta["io.demotic/totalBytes"] == links[0]["size"]
            assert meta["io.demotic/encoding"] == "utf-8"
            chunks.append(rres["contents"][0]["text"])
            if rres["nextOffset"] is None:
                assert meta["io.demotic/truncated"] is False
                break
            assert meta["io.demotic/truncated"] is True
            off = int(rres["nextOffset"])
        reassembled = "".join(chunks)
        assert len(reassembled.encode("utf-8")) == links[0]["size"]
        doc = json.loads(reassembled)
        assert doc["kind"] == "mcp_elided_field" and doc["payload"]["tool"] == "diagnose_pose"

        # Invalid offset/limit must return JSON-RPC -32602
        for bad_params in (
            {"uri": links[0]["uri"], "offset": -1},
            {"uri": links[0]["uri"], "limit": 0},
            {"uri": links[0]["uri"], "offset": 10_000_000},
        ):
            err = srv.handle_message(
                {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": bad_params}
            )
            assert err is not None and err["error"]["code"] == -32602

        assert "2024-11-05" in SUPPORTED_MCP_PROTOCOL_VERSIONS

    def test_veto_boundary_inclusivity_property(self) -> None:
        """Exact veto threshold boundary inclusivity is declared on MetricSpec/VetoGate and enforced consistently."""
        dg_spec = METRIC_REGISTRY.get("dG_separated")
        dbuns_spec = METRIC_REGISTRY.get("delta_unsat_hbonds")
        sc_spec = METRIC_REGISTRY.get("sc_value")
        assert dbuns_spec.veto_inclusive is True and dbuns_spec.default_veto_threshold == 3.0
        assert sc_spec.veto_inclusive is True and sc_spec.default_veto_threshold == 0.55

        # Role-conflict guard: placing a metric in BOTH rank_weights and vetoes raises EpistemicTypeError
        with pytest.raises(dm.EpistemicTypeError):
            dm.compile_design_objective(
                rank_weights={"sc_value": 1.0},
                vetoes={"sc_value": 0.55},
            )

        # Inclusive (default): exact boundary passes, strict outside fails
        obj_inc = dm.compile_design_objective(
            rank_weights={"dG_separated": 1.0},
            vetoes={"delta_unsat_hbonds": 3.0, "sc_value": 0.55},
        )
        assert (
            obj_inc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.55, "delta_unsat_hbonds": 3.0}
            ).feasible
            is True
        )
        assert (
            obj_inc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.55, "delta_unsat_hbonds": 3.01}
            ).feasible
            is False
        )
        assert (
            obj_inc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.549, "delta_unsat_hbonds": 3.0}
            ).feasible
            is False
        )

        # Exclusive (veto_inclusive=False): exact boundary fails, strict interior passes
        reg_exc = MetricRegistry()
        reg_exc.register(dg_spec)
        reg_exc.register(replace(sc_spec, veto_inclusive=False))
        reg_exc.register(replace(dbuns_spec, veto_inclusive=False))
        obj_exc = dm.compile_design_objective(
            rank_weights={"dG_separated": 1.0},
            vetoes={"delta_unsat_hbonds": 3.0, "sc_value": 0.55},
            registry=reg_exc,
        )
        assert (
            obj_exc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.55, "delta_unsat_hbonds": 2.9}
            ).feasible
            is False
        )
        assert (
            obj_exc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.56, "delta_unsat_hbonds": 3.0}
            ).feasible
            is False
        )
        assert (
            obj_exc.evaluate(
                {"dG_separated": -25.0, "sc_value": 0.56, "delta_unsat_hbonds": 2.9}
            ).feasible
            is True
        )

        # certify_metric() honors veto_inclusive on VetoCertificationReport exact-boundary controls
        vrep_inc = dm.certify_metric(
            replace(dbuns_spec, fn=lambda x, **_: float(x)),
            controls=[3.0, 3.0, 3.0, 3.0, 3.0],
            decoys=[4.0, 5.0, 6.0, 5.0, 4.0],
        )
        assert isinstance(vrep_inc, dm.VetoCertificationReport)
        assert vrep_inc.control_pass_rate == pytest.approx(1.0)
        assert vrep_inc.verdict == "certified_veto"
        vrep_exc = dm.certify_metric(
            replace(dbuns_spec, veto_inclusive=False, fn=lambda x, **_: float(x)),
            controls=[3.0, 3.0, 3.0, 3.0, 3.0],
            decoys=[4.0, 5.0, 6.0, 5.0, 4.0],
        )
        assert isinstance(vrep_exc, dm.VetoCertificationReport)
        assert vrep_exc.control_pass_rate == pytest.approx(0.0)
        assert vrep_exc.verdict != "certified_veto"

        # Live 1BRS A_D sits exactly at delta_unsat_hbonds == 3.0 -> passes inclusive gate
        brs = dm.Pose.from_file(BRS, device="cpu")
        assert dbuns_spec.fn(brs, interface="A_D") == pytest.approx(3.0)
        bc = dm.evaluate_bindcraft_filters(pose=brs, interface="A_D")
        dbuns_gate = [g for g in bc.gates if g.metric == "delta_unsat_hbonds"]
        assert len(dbuns_gate) == 1
        assert dbuns_gate[0].observed == pytest.approx(3.0)
        assert dbuns_gate[0].status == "passed"

    def test_pose_stack_upstream_drift_guard_and_concurrent_build_property(self) -> None:
        """_move_pose_stack_to_device fails loud on unknown PoseStack attrs, and _BUILD_LOCK serializes concurrent loads."""
        p = dm.Pose.from_file(UBQ, device="cpu")
        fake_ps: Any = types.SimpleNamespace(**vars(p.pose_stack), future_tmol_field=99)
        with pytest.raises(RuntimeError, match="future_tmol_field"):
            _move_pose_stack_to_device(fake_ps, torch.device("cpu"))

        prev_threads = torch.get_num_threads()
        with ThreadPoolExecutor(max_workers=4) as ex:
            poses = list(ex.map(lambda _: dm.Pose.from_file(UBQ, device="cpu"), range(4)))
        assert torch.get_num_threads() == prev_threads
        assert len({dm.hash_pose(q) for q in poses}) == 1
        for q in poses[1:]:
            assert float(np.abs(poses[0].coords_numpy() - q.coords_numpy()).max()) == 0.0

    def test_historical_audit_bug_classes_property_matrix(self) -> None:
        """Property matrix covering Parts IV–VIII historical bug classes (crypto, Merkle, SO(3), equivalence)."""
        # 1. Part IV/VI: 5-state crypto fails closed on unrecognized integrity modes
        assert compute_verification_status(True, "future_v9_mode") == "unknown_integrity_mode"
        ok, status, _ = verify_sealed_bytes(
            b"payload", expected_sha256="0" * 64, declared_integrity_mode="future_v9_mode"
        )
        assert ok is False and status == "unknown_integrity_mode"

        # 2. Part VI/VII: RFC 6962 Merkle consistency proofs hold for EVERY pair 1 <= m <= n <= 8
        priv, _pub = generate_ed25519_keypair()
        ledger = MerkleExposureLedger(ledger_id="prop_matrix")
        sths = []
        for i in range(1, 9):
            ledger.record_exposure(panel_name="p", query_id=f"q{i}", observed_delta=0.05 * i)
            sths.append(ledger.signed_tree_head(ed25519_private_key=priv))
        for m in range(1, 9):
            for n in range(m, 9):
                cp = ledger.consistency_proof(m, n)
                assert verify_merkle_consistency_proof(cp) is True, (m, n)
        bad_cp = replace(ledger.consistency_proof(2, 6), old_root_sha256="f" * 64)
        assert verify_merkle_consistency_proof(bad_cp) is False

        # 3. Part VII: Random SO(3) invariance property on 2PTC (Sc, void packing, dBUNS)
        ptc = dm.Pose.from_file(PTC, device="cpu")
        base_sc = dm.compute_shape_complementarity(ptc, ("E",), ("I",)).sc
        base_vp = dm.compute_void_packing_score(ptc).packstat
        rng = np.random.default_rng(2026)
        coords0 = ptc.coords_numpy()
        for _ in range(3):
            q_mat, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
            q_mat = q_mat @ np.diag(np.sign(np.diag(r_mat)))
            if np.linalg.det(q_mat) < 0:
                q_mat[:, 0] *= -1.0
            shift = rng.uniform(-50.0, 50.0, size=(1, 3))
            rot_pose = ptc.with_coords(coords0 @ q_mat.T + shift)
            assert (
                abs(dm.compute_shape_complementarity(rot_pose, ("E",), ("I",)).sc - base_sc) < 1e-4
            )
            assert abs(dm.compute_void_packing_score(rot_pose).packstat - base_vp) < 1e-4

        # 4. Part VIII: poses_equivalent reflexivity, symmetry, and tolerance monotonicity
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        assert dm.poses_equivalent(ubq, ubq, atol=0.0) is True
        c0 = ubq.coords_numpy()
        for amp in (2e-4, 8e-4, 2e-3, 1e-2):
            delta = rng.uniform(-amp, amp, size=c0.shape)
            max_e = float(np.max(np.abs(delta)))
            pert = ubq.with_coords(c0 + delta)
            assert dm.poses_equivalent(ubq, pert, atol=max_e + 1e-4) is True
            assert dm.poses_equivalent(pert, ubq, atol=max_e + 1e-4) is True
            assert dm.poses_equivalent(ubq, pert, atol=max(0.0, max_e - 1e-4)) is False

    @pytest.mark.parametrize("default_device", ["cpu", "auto"])
    def test_mcp_content_addressed_elision_dedup_and_bounded_lru_artifact_lifecycle(
        self, default_device: str
    ) -> None:
        """Six identical elided calls deduplicate to 1 stable artifact URI on BOTH cpu and auto (CUDA); LRU evicts elided-only."""
        from demotic.agent.mcp_server import _payloads_equivalent_within_noise

        ws = dm.AgentWorkspace(default_device=default_device)
        tb = dm.AgentToolbox(ws)
        tb.call("load_pose", {"path": str(UBQ), "pose_id": "U"})
        srv = DemoticMCPServer(tb, max_response_bytes=4096)

        uris: list[str] = []
        for idx in range(6):
            r = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {
                        "name": "diagnose_pose",
                        "arguments": {"pose_id": "U", "detail": "full"},
                    },
                }
            )
            assert r is not None
            # Verify clean original_value_bytes rename (no legacy original_bytes key) on every stub
            sc_data = r["result"]["structuredContent"]["data"]
            stubs: list[dict[str, object]] = []
            stack: list[object] = [sc_data]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if node.get("_elided") is True:
                        stubs.append(node)
                    else:
                        stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
            assert stubs, "Expected at least one elision stub"
            for st in stubs:
                assert isinstance(st.get("original_value_bytes"), int)
                assert st["original_value_bytes"] > 0
                assert "original_bytes" not in st
            links = [b for b in r["result"]["content"] if b.get("type") == "resource_link"]
            assert len(links) == 1
            if any(st.get("deduplicated_within_noise") is True for st in stubs):
                assert "published CUDA noise floor" in str(links[0]["description"])
            uris.append(str(links[0]["uri"]))
        assert len(set(uris)) == 1, f"{default_device}: expected 1 stable URI, got {uris}"
        assert len(ws.list_artifacts()) == 1, ws.list_artifacts()

        # Negative falsification: a genuinely distinct pose (shifted by 0.5 A on one atom) MUST NOT collide!
        p_orig = ws.get("U")
        c_mod = p_orig.coords_numpy().copy()
        c_mod[0, 0] += 0.5
        ws.register(p_orig.with_coords(c_mod), pose_id="U_pert", operation="perturb")
        r_pert = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 90,
                "method": "tools/call",
                "params": {
                    "name": "diagnose_pose",
                    "arguments": {"pose_id": "U_pert", "detail": "full"},
                },
            }
        )
        assert r_pert is not None
        pert_uri = str(
            [b for b in r_pert["result"]["content"] if b.get("type") == "resource_link"][0]["uri"]
        )
        assert pert_uri != uris[0]
        assert len(ws.list_artifacts()) == 2
        assert _payloads_equivalent_within_noise({"e": 1.0}, {"e": 1.5}, abs_tol=1e-3) is False

        if default_device != "cpu":
            # Live CUDA noise-dedup disclosure + bounded/synchronized _elision_call_cache invariants
            if torch.cuda.is_available():
                from demotic.agent.mcp_server import (
                    _make_elision_stub,
                    _stamp_elision_and_build_link,
                )

                ws_gpu = dm.AgentWorkspace(default_device="cuda", max_artifact_bytes=2000)
                ws_gpu.register(
                    dm.Pose.from_file(UBQ, device="cuda"), pose_id="G", operation="load"
                )
                srv_gpu = DemoticMCPServer(
                    dm.AgentToolbox(ws_gpu), max_response_bytes=4096, max_elision_call_cache=3
                )
                # 1. Guaranteed noise-dedup disclosure test (+1e-5 REU drift within CUDA floor)
                a1, m1, r1 = srv_gpu._store_or_dedup_elided_artifact(
                    tool_name="score_pose",
                    fpath="data.energy",
                    orig_val={"total_energy": -100.00000},
                    arguments={"pose_id": "G"},
                )
                assert r1 is False
                a2, m2, r2 = srv_gpu._store_or_dedup_elided_artifact(
                    tool_name="score_pose",
                    fpath="data.energy",
                    orig_val={"total_energy": -100.00001},
                    arguments={"pose_id": "G"},
                )
                assert a2 == a1 and r2 is True
                stub2 = _make_elision_stub({"total_energy": -100.00001}, path="data.energy")
                _, link2 = _stamp_elision_and_build_link(
                    stub_ref=stub2,
                    art_id=a2,
                    art_meta=m2,
                    tool_name="score_pose",
                    fpath="data.energy",
                    reused_within_noise=r2,
                )
                assert "original_value_bytes" in stub2 and "original_bytes" not in stub2
                assert stub2.get("deduplicated_within_noise") is True
                assert "published CUDA noise floor" in str(link2["description"])

                # 2. Workspace eviction immediately prunes stale _elision_call_cache entries
                for idx in range(5):
                    srv_gpu._store_or_dedup_elided_artifact(
                        tool_name=f"evict_{idx}",
                        fpath="data.blob",
                        orig_val={"v": "a" * 500, "i": idx},
                        arguments={"pose_id": "G", "k": idx},
                    )
                assert ws_gpu.artifact_eviction_count > 0
                assert len(srv_gpu._elision_call_cache) <= 3
                assert len(srv_gpu._elision_call_cache) <= len(ws_gpu.list_artifacts())
                for aid in srv_gpu._elision_call_cache.values():
                    assert ws_gpu.has_artifact(aid)

                # 3. Hard LRU cap on _elision_call_cache even without workspace eviction
                ws_big = dm.AgentWorkspace(default_device="cuda")
                ws_big.register(
                    dm.Pose.from_file(UBQ, device="cuda"), pose_id="G", operation="load"
                )
                srv_lru = DemoticMCPServer(dm.AgentToolbox(ws_big), max_elision_call_cache=2)
                k1_art, _, _ = srv_lru._store_or_dedup_elided_artifact(
                    tool_name="c1", fpath="data.x", orig_val={"e": 1.0}, arguments={"pose_id": "G"}
                )
                k2_art, _, _ = srv_lru._store_or_dedup_elided_artifact(
                    tool_name="c2", fpath="data.x", orig_val={"e": 2.0}, arguments={"pose_id": "G"}
                )
                # Touch c1 via noise-dedup hit to refresh its LRU position before inserting c3
                hit_art, _, hit_reused = srv_lru._store_or_dedup_elided_artifact(
                    tool_name="c1",
                    fpath="data.x",
                    orig_val={"e": 1.0 + 1e-5},
                    arguments={"pose_id": "G"},
                )
                assert hit_art == k1_art and hit_reused is True
                k3_art, _, _ = srv_lru._store_or_dedup_elided_artifact(
                    tool_name="c3", fpath="data.x", orig_val={"e": 3.0}, arguments={"pose_id": "G"}
                )
                assert len(srv_lru._elision_call_cache) == 2
                cached_ids = set(srv_lru._elision_call_cache.values())
                assert cached_ids == {k1_art, k3_art} and k2_art not in cached_ids
            return

        # Invalid max_elision_call_cache fails loud
        for bad_cap in (0, -3, True):
            with pytest.raises(ValueError, match="max_elision_call_cache"):
                DemoticMCPServer(tb, max_elision_call_cache=bad_cap)  # type: ignore[arg-type]

        # Bounded workspace lifecycle: LRU evicts elided artifacts only, never user artifacts, fails loud on single huge payload
        with pytest.raises(ValueError, match="max_artifact_bytes"):
            dm.AgentWorkspace(default_device="cpu", max_artifact_bytes=0)

        ws_cap = dm.AgentWorkspace(default_device="cpu", max_artifact_bytes=1500)
        ws_cap.store_artifact("user:keep", {"v": "x" * 200}, kind="diagnostic_table")
        ws_cap.store_artifact("elided:t:1:data", {"v": "a" * 300}, kind="mcp_elided_field")
        ws_cap.store_artifact("elided:t:2:data", {"v": "b" * 300}, kind="mcp_elided_field")
        # Reading t:1 refreshes its LRU rank so t:2 is evicted when t:3 arrives
        _ = ws_cap.get_artifact("elided:t:1:data")
        ws_cap.store_artifact("elided:t:3:data", {"v": "c" * 300}, kind="mcp_elided_field")
        ids = {str(a["artifact_id"]) for a in ws_cap.list_artifacts()}
        assert {"user:keep", "elided:t:1:data", "elided:t:3:data"} == ids
        assert "elided:t:2:data" not in ids
        assert ws_cap.artifact_total_bytes <= 1500
        with pytest.raises(RuntimeError, match="max_artifact_bytes"):
            ws_cap.store_artifact("elided:huge:data", {"v": "z" * 2000}, kind="mcp_elided_field")

        # Sibling resource (demotic://workspace/ledger) also refuses unranged read when oversized
        srv_tiny = DemoticMCPServer(dm.AgentToolbox(ws), max_response_bytes=2048)
        for i in range(15):
            ws.register(dm.Pose.from_file(UBQ, device="cpu"), pose_id=f"u_{i}", operation="test")
        led_unr = srv_tiny.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/ledger"},
            }
        )
        assert led_unr is not None and "error" in led_unr and led_unr["error"]["code"] == -32602
        assert "offset" in led_unr["error"]["message"]

    def test_metamorphic_tolerance_bounds_and_registry_input_validation_property(self) -> None:
        """Loosened/invalid tolerances raise ValueError; bare strings raise TypeError; unknown metrics raise ValueError with hints."""
        brs = dm.Pose.from_file(BRS, device="cpu")
        canary_reg = MetricRegistry()
        canary_reg.register(
            MetricSpec(
                name="max_x_canary",
                tier="binding",
                role="diagnostic",
                higher_is_better=True,
                unit="A",
                invariant_under=("se3_rigid",),
                scope="whole_pose",
                fn=lambda p, *_: float(p.coords_numpy()[:, 0].max()),
            )
        )

        # Every out-of-range / non-finite / bool tolerance or shift or bad seed MUST raise ValueError
        for bad_kw in (
            {"rtol": 1e9},
            {"rtol": float("inf")},
            {"rtol": -1.0},
            {"rtol": float("nan")},
            {"rtol": 0.5},
            {"rtol": True},
            {"atol": 1e12},
            {"atol": float("inf")},
            {"atol": -1.0},
            {"atol": float("nan")},
            {"atol": 2.0},
            {"atol": False},
            {"spectator_shift_A": float("nan")},
            {"spectator_shift_A": float("inf")},
            {"spectator_shift_A": True},
            {"seed": "x"},
            {"seed": True},
        ):
            with pytest.raises(ValueError):
                dm.run_metamorphic_suite(brs, interface="A_D", registry=canary_reg, **bad_kw)

        # Default tolerances fail the canary and are recorded on report, summary, and to_dict()
        rep = dm.run_metamorphic_suite(brs, interface="A_D", registry=canary_reg)
        assert rep.all_passed is False
        assert rep.rtol == pytest.approx(1e-3) and rep.atol == pytest.approx(1e-4)
        assert "rtol=0.001" in rep.summary and "atol=0.0001" in rep.summary
        rep_d = rep.to_dict()
        assert rep_d["rtol"] == pytest.approx(1e-3) and rep_d["atol"] == pytest.approx(1e-4)

        # Negative finite spectator_shift_A remains legal
        rep_neg = dm.run_metamorphic_suite(
            brs, interface="A_D", metrics=["sc_value"], spectator_shift_A=-50.0
        )
        assert rep_neg.all_passed is True

        # Bare string metrics/vetoes/diagnostics/invariant_under raise TypeError with did-you-mean
        with pytest.raises(TypeError, match="metrics="):
            dm.run_metamorphic_suite(brs, interface="A_D", metrics="sc_value")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="vetoes="):
            dm.compile_design_objective(
                rank_weights={"dG_separated": 1.0},
                vetoes="delta_unsat_hbonds",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="diagnostics="):
            dm.compile_design_objective(
                rank_weights={"dG_separated": 1.0},
                diagnostics="dSASA",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="invariant_under"):
            MetricSpec(
                name="bad_str",
                tier="binding",
                role="diagnostic",
                higher_is_better=True,
                invariant_under="se3_rigid",  # type: ignore[arg-type]
            )

        # Unknown metrics raise ValueError (NOT bare KeyError) with did-you-mean hints
        with pytest.raises(ValueError, match="sc_value"):
            dm.run_metamorphic_suite(brs, interface="A_D", metrics=["sc_valu"])
        with pytest.raises(ValueError, match="dG_separated"):
            dm.compile_design_objective(rank_weights={"dG_separate": 1.0})
        with pytest.raises(ValueError, match="sc_value"):
            dm.certify_metric("sc_valu", controls=[0.7] * 5, decoys=[0.3] * 5)

        # Empty metrics list raises clean ValueError without trailing "Reasons: "
        with pytest.raises(ValueError) as exc_info:
            dm.run_metamorphic_suite(brs, interface="A_D", metrics=[])
        assert not str(exc_info.value).endswith("Reasons: ")

    def test_pipeline_and_cellgemma_observed_device_property(self, tmp_path: Path) -> None:
        """Orchestrators running arbitrary callables stamp device='unknown'; CellGemma observes real model/pose device."""
        from demotic.design.cellgemma import (
            PerturbationSpec,
            _assemble_shift_report,
            encode_cell_sentence,
        )
        from demotic.pipeline.runner import BatchRunner
        from demotic.pipeline.stages import StagePipeline

        runner = BatchRunner(fn=lambda x: x * 2, isolation="inprocess")
        bres = runner.run({"a": 1, "b": 2})
        assert bres.provenance is not None and bres.provenance.device == "unknown"

        pipe = StagePipeline(tmp_path / "staged", tag="t1")
        pipe.run_stage("s1", lambda: {"ok": True})
        cprov = pipe.commit(note="done")
        assert cprov.device == "unknown"

        cell = encode_cell_sentence(
            {"EGFR": 120.0, "MET": 40.0},
            cell_type="tumor",
            tissue="lung",
        )
        pert = PerturbationSpec(
            name="osi", perturbation_class="small_molecule", target_genes=("EGFR",)
        )
        shift_gpu = _assemble_shift_report(
            cell=cell,
            perturbation=pert,
            backend_name="hf_cellgemma",
            residual_lfc={"MET": 0.9},
            baseline_mean_shift={},
            device="cuda:0",
        )
        assert shift_gpu.provenance is not None and shift_gpu.provenance.device == "cuda:0"

    def test_cuda_scoring_noise_floor_and_4state_reproducibility_verdict(self) -> None:
        """CPU beta2016 is bit_exact (0.0); CUDA drift <= published >=6-sigma single-pose & interface floors."""
        # 1. Single-pose & interface noise-floor API validation
        assert dm.CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS >= 1.0e-3
        assert dm.cuda_score_noise_floor_reu(1231, device="cpu") == 0.0
        assert dm.cuda_score_noise_floor_reu(1231, device="cuda") == pytest.approx(
            dm.CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS * 1.231
        )
        assert dm.cuda_score_noise_floor_reu(500, device="cuda") == pytest.approx(
            dm.CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS
        )
        for bad_n in (0, -10, True):
            with pytest.raises(ValueError, match="n_atoms"):
                dm.cuda_score_noise_floor_reu(bad_n)  # type: ignore[arg-type]

        assert dm.cuda_interface_noise_floor_reu(4112, 3220, 892, device="cpu") == 0.0
        assert dm.cuda_interface_noise_floor_reu(4112, 3220, 892, device="cuda") == pytest.approx(
            dm.cuda_score_noise_floor_reu(4112, device="cuda")
            + dm.cuda_score_noise_floor_reu(3220, device="cuda")
            + dm.cuda_score_noise_floor_reu(892, device="cuda")
        )
        for bad_args in ((0, 100, 100), (100, -1, 100), (100, 100, False)):
            with pytest.raises(ValueError, match="n_atoms"):
                dm.cuda_interface_noise_floor_reu(*bad_args)  # type: ignore[arg-type]

        # InterfaceAnalyzer.noise_floor_reu counts ONLY active partners (excludes spectator chains on 1BRS)
        brs_cpu = dm.Pose.from_file(BRS, device="cpu")
        ia_brs = dm.InterfaceAnalyzer("A_D", pack_separated=False, pack_input=False)
        assert ia_brs.noise_floor_reu(brs_cpu) == 0.0
        ptc_cpu = dm.Pose.from_file(PTC, device="cpu")
        ia_ptc = dm.InterfaceAnalyzer(
            "E_I",
            pack_separated=False,
            pack_input=False,
            compute_sc=False,
            compute_packstat_metric=False,
        )
        assert ia_ptc.noise_floor_reu(ptc_cpu) == 0.0
        cpu_dg_draws = [ia_ptc.analyze(ptc_cpu).dG_separated for _ in range(3)]
        assert max(cpu_dg_draws) - min(cpu_dg_draws) == 0.0

        # 2. All 4 states of ReproducibilityVerdict behave strictly as named
        r_exact = dm.check_reproducibility(lambda x: float(x) * 2.0, [1.0, 2.0], n_repeats=4)
        assert r_exact.verdict == "bit_exact" and r_exact.deterministic is True
        assert r_exact.provenance is not None and r_exact.provenance.device == "unknown"

        step_iter = iter([10.0000, 10.0001, 10.0002, 10.0000])
        r_tol = dm.check_reproducibility(
            lambda _: next(step_iter), [0], n_repeats=4, atol=1e-3, rtol=0.0
        )
        assert r_tol.deterministic is False and r_tol.within_tolerance is True
        assert r_tol.verdict == "reproducible_within_tol"

        rng = np.random.default_rng(7)
        r_rel = dm.check_reproducibility(
            lambda x: float(x) + float(rng.normal(0.0, 0.02)),
            [0.0, 1.0, 2.0, 3.0, 4.0],
            n_repeats=5,
            atol=1e-6,
            rtol=0.0,
        )
        assert r_rel.verdict == "stochastic_reliable"

        r_noisy = dm.check_reproducibility(
            lambda x: float(x) + float(rng.normal(0.0, 5.0)),
            [0.0, 0.1, 0.2, 0.3],
            n_repeats=5,
            atol=1e-6,
            rtol=0.0,
        )
        assert r_noisy.verdict == "stochastic_noisy"

        # 3. Real ScoreFunction determinism ratchet across ("cpu", "cuda") including tightest 2PTC & 1MEL (>=64 draws)
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for dev in devices:
            sf = dm.ScoreFunction(device=dev)
            fixture_specs = (
                [(UBQ, 8), (BRS, 8), (PTC, 64), (MEL, 64)]
                if dev == "cuda"
                else [(UBQ, 8), (PTC, 8), (BRS, 8)]
            )
            for path, n_rep in fixture_specs:
                pose = dm.Pose.from_file(path, device=dev)
                bound = sf.noise_floor_reu(pose)
                rep = dm.check_reproducibility(
                    lambda p, sf_cur=sf: float(sf_cur(p)),
                    [pose],
                    n_repeats=n_rep,
                    atol=max(1e-6, bound),
                    rtol=0.0,
                )
                assert rep.max_abs_delta <= bound, (dev, path.name, n_rep, rep.max_abs_delta, bound)
                assert rep.provenance is not None and rep.provenance.device == str(pose.device)
                if dev == "cpu":
                    assert rep.verdict == "bit_exact"
                    assert rep.deterministic is True and rep.identical_pair_fraction == 1.0
                else:
                    assert rep.verdict in ("bit_exact", "reproducible_within_tol")
                    if not rep.deterministic:
                        assert rep.verdict == "reproducible_within_tol"

        # 4. CUDA rigid dG_separated floor ratchet on 2PTC E_I (100 rigid draws + end-to-end InterfaceAnalyzer),
        #    spectator-chain exclusion check on 1BRS A_D, multi-pose ICC(1,1), and 7-veto + MLIP/OpenMM exactness
        if torch.cuda.is_available():
            sf_gpu = dm.ScoreFunction(device="cuda")
            panel = [dm.Pose.from_file(p, device="cuda") for p in (UBQ, PTC, MEL, BRS)]
            ubq_gpu, ptc_gpu, _, brs_gpu = panel

            # Spectator-chain exclusion on 6-chain 1BRS A_D: floor reflects A+D (3,103 atoms), not full 9,343-atom AU
            brs_a = brs_gpu.extract_chains(["A"], no_opt_h=True)
            brs_d = brs_gpu.extract_chains(["D"], no_opt_h=True)
            assert ia_brs.noise_floor_reu(brs_gpu) == pytest.approx(
                dm.cuda_interface_noise_floor_reu(
                    brs_a.n_atoms + brs_d.n_atoms, brs_a.n_atoms, brs_d.n_atoms, device="cuda"
                )
            )
            assert ia_brs.noise_floor_reu(brs_gpu) < dm.cuda_score_noise_floor_reu(
                brs_gpu.n_atoms, device="cuda"
            )

            # 2PTC E_I rigid dG_separated ratchet: 100 draws of E(AB)-E(A)-E(B) + end-to-end InterfaceAnalyzer
            ptc_e = ptc_gpu.extract_chains(["E"], no_opt_h=True)
            ptc_i = ptc_gpu.extract_chains(["I"], no_opt_h=True)
            iface_bound = ia_ptc.noise_floor_reu(ptc_gpu)
            assert iface_bound == pytest.approx(
                dm.cuda_interface_noise_floor_reu(
                    ptc_gpu.n_atoms, ptc_e.n_atoms, ptc_i.n_atoms, device="cuda"
                )
            )
            dg_100 = [
                sf_gpu.score(ptc_gpu) - (sf_gpu.score(ptc_e) + sf_gpu.score(ptc_i))
                for _ in range(100)
            ]
            dg_range_100 = max(dg_100) - min(dg_100)
            assert dg_range_100 <= iface_bound, (dg_range_100, iface_bound)
            ia_draws = [ia_ptc.analyze(ptc_gpu).dG_separated for _ in range(6)]
            assert max(ia_draws) - min(ia_draws) <= iface_bound

            # Same-seed packed dG_separated also stays bit-exact on CPU and inside noise_floor_reu on CUDA
            ia_packed = dm.InterfaceAnalyzer(
                "E_I",
                pack_separated=True,
                pack_input=True,
                n_pack_replicates=1,
                compute_sc=False,
                compute_packstat_metric=False,
                seed=42,
            )
            cpu_packed_draws = [ia_packed.analyze(ptc_cpu).dG_separated for _ in range(2)]
            assert max(cpu_packed_draws) - min(cpu_packed_draws) == 0.0
            gpu_packed_draws = [ia_packed.analyze(ptc_gpu).dG_separated for _ in range(3)]
            assert max(gpu_packed_draws) - min(gpu_packed_draws) <= ia_packed.noise_floor_reu(
                ptc_gpu
            )

            r_panel = dm.check_reproducibility(
                lambda p: float(sf_gpu(p)), panel, n_repeats=5, atol=1e-2, rtol=0.0
            )
            assert r_panel.icc_1_1 is not None and r_panel.icc_1_1 >= 0.999999

            for metric_name in (
                "clashscore",
                "delta_unsat_hbonds",
                "exposed_high_risk_liabilities",
                "packstat",
                "rama_favored_pct",
                "sap_positive_sum_5a",
                "sc_value",
            ):
                spec = METRIC_REGISTRY.get(metric_name)
                m_rep = dm.check_reproducibility(
                    lambda p, s=spec: (
                        float(s.fn(p, "A_D"))
                        if s.scope == "declared_interface_only"
                        else float(s.fn(p))
                    ),
                    [brs_gpu],
                    n_repeats=4,
                    atol=0.0,
                    rtol=0.0,
                )
                assert m_rep.verdict == "bit_exact" and m_rep.max_abs_delta == 0.0, (
                    metric_name,
                    m_rep.max_abs_delta,
                )

            mlip_sf = dm.MLIPScoreFunction()
            assert (
                dm.check_reproducibility(
                    lambda p: float(mlip_sf.score_pose(p).energy.value),
                    [ubq_gpu],
                    n_repeats=4,
                    atol=0.0,
                    rtol=0.0,
                ).verdict
                == "bit_exact"
            )
            omm_sf = dm.OpenMMScoreFunction()
            assert (
                dm.check_reproducibility(
                    lambda p: float(omm_sf.score(p)),
                    [ubq_gpu],
                    n_repeats=4,
                    atol=0.0,
                    rtol=0.0,
                ).verdict
                == "bit_exact"
            )

    def test_mcp_protocol_version_shaping_and_legacy_wire_budget_property(self) -> None:
        """Negotiated MCP revision strictly shapes tools/list, tools/call, resources/read, and 1x vs 2x wire budgeting."""
        from demotic.agent.mcp_server import _make_elision_stub, _stamp_elision_and_build_link

        ws = dm.AgentWorkspace(default_device="cpu")
        ws.register(dm.Pose.from_file(MEL, device="cpu"), pose_id="M", operation="load")
        tb = dm.AgentToolbox(ws)

        allowed_content_by_rev = {
            "2024-11-05": {"text", "image", "resource"},
            "2025-03-26": {"text", "image", "audio", "resource"},
            "2025-06-18": {"text", "image", "audio", "resource", "resource_link"},
        }

        for rev, allowed_types in allowed_content_by_rev.items():
            is_legacy = rev != "2025-06-18"
            srv = DemoticMCPServer(tb, max_response_bytes=4096)
            init = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": rev},
                }
            )
            assert init is not None and init["result"]["protocolVersion"] == rev

            # 1. tools/list revision compliance + tight <=100 KB legacy ceiling
            tl = srv.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
            )
            assert tl is not None
            tl_bytes = len(json.dumps(tl, separators=(",", ":"), allow_nan=False).encode("utf-8"))
            if is_legacy:
                assert "nextCursor" not in tl["result"]
                assert len(tl["result"]["tools"]) == len(tb.tool_names)
                assert tl_bytes <= 100_000, f"{rev} tools/list bloated to {tl_bytes:,} B"
                for tool in tl["result"]["tools"]:
                    assert "outputSchema" not in tool and "_meta" not in tool
                    assert set(tool.keys()) <= {"name", "description", "inputSchema"}
            else:
                assert len(tl["result"]["tools"]) == 25 and "nextCursor" in tl["result"]
                assert tl_bytes <= 48_000
                assert all("outputSchema" in tool for tool in tl["result"]["tools"])

            # 2. tools/call across summary (full_tables_artifact), oversized elision, AND tight 2048 B post-stamp guard
            for req_id, max_cap, args in (
                (10, 64 * 1024, {"pose_id": "M"}),
                (11, 4096, {"pose_id": "M", "detail": "full"}),
                (12, 2048, {"pose_id": "M", "detail": "full"}),
            ):
                srv_cap = DemoticMCPServer(tb, max_response_bytes=max_cap)
                srv_cap.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {"protocolVersion": rev},
                    }
                )
                resp = srv_cap.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": "diagnose_pose", "arguments": args},
                    }
                )
                assert resp is not None
                wire = len(json.dumps(resp, allow_nan=False).encode("utf-8"))
                assert wire <= max_cap, (rev, max_cap, wire)
                res = resp["result"]
                content_types = {str(b["type"]) for b in res["content"]}
                assert content_types <= allowed_types, (rev, req_id, content_types)
                if is_legacy:
                    assert "structuredContent" not in res
                    assert "resource_link" not in content_types
                    if max_cap <= 4096:
                        parsed = json.loads(res["content"][0]["text"])
                        assert "_elided" in parsed
                        assert "resource_link" not in str(parsed["data"].get("hint", ""))
                        assert any(
                            "demotic://workspace/artifacts/" in str(b.get("text", ""))
                            for b in res["content"][1:]
                        )
                else:
                    assert "structuredContent" in res
                    assert "resource_link" in content_types

            # 3. resources/read revision compliance (unranged small resource + ranged artifact read)
            rd_poses = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "resources/read",
                    "params": {"uri": "demotic://workspace/poses"},
                }
            )
            assert rd_poses is not None
            rres = rd_poses["result"]
            if is_legacy:
                assert set(rres["contents"][0].keys()) == {"uri", "mimeType", "text"}
                assert rres["_meta"]["io.demotic/offset"] == 0
                assert rres["_meta"]["io.demotic/truncated"] is False
            else:
                assert "_meta" in rres["contents"][0]
                assert rres["contents"][0]["_meta"]["io.demotic/truncated"] is False

            art_id = str(ws.list_artifacts()[0]["artifact_id"])
            rd_chunk = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "resources/read",
                    "params": {
                        "uri": f"demotic://workspace/artifacts/{art_id}",
                        "offset": 0,
                        "limit": 512,
                    },
                }
            )
            assert rd_chunk is not None
            cres = rd_chunk["result"]
            if is_legacy:
                assert set(cres["contents"][0].keys()) == {"uri", "mimeType", "text"}
                assert cres["_meta"]["io.demotic/returnedBytes"] == cres["returnedBytes"]
            else:
                assert (
                    cres["contents"][0]["_meta"]["io.demotic/returnedBytes"]
                    == (cres["returnedBytes"])
                )

        # 4. Non-vacuous 1x legacy vs 2x 2025-06-18 wire budgeting check on ~26 KB summary at 35 KB cap
        for leg_rev in ("2024-11-05", "2025-03-26"):
            srv_1x = DemoticMCPServer(tb, max_response_bytes=35_000)
            srv_1x.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": leg_rev},
                }
            )
            r_1x = srv_1x.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "diagnose_pose", "arguments": {"pose_id": "M"}},
                }
            )
            assert r_1x is not None
            assert len(json.dumps(r_1x, allow_nan=False).encode("utf-8")) <= 35_000
            assert "_elided" not in json.loads(r_1x["result"]["content"][0]["text"])

        srv_2x = DemoticMCPServer(tb, max_response_bytes=35_000)
        srv_2x.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        r_2x = srv_2x.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "diagnose_pose", "arguments": {"pose_id": "M"}},
            }
        )
        assert r_2x is not None
        assert len(json.dumps(r_2x, allow_nan=False).encode("utf-8")) <= 35_000
        assert "_elided" in r_2x["result"]["structuredContent"]

        # 5. Legacy noise-dedup pointer still emits TextContent and discloses CUDA noise-floor reuse
        stub_leg = _make_elision_stub({"e": -100.0}, path="data.energy", use_resource_links=False)
        assert "resource_link" not in str(stub_leg["hint"])
        _, ptr_leg = _stamp_elision_and_build_link(
            stub_ref=stub_leg,
            art_id="elided:score_pose:abc:data.energy",
            art_meta={"record_bytes": 128},
            tool_name="score_pose",
            fpath="data.energy",
            reused_within_noise=True,
            use_resource_link=False,
        )
        assert ptr_leg["type"] == "text"
        assert "published CUDA noise floor" in str(ptr_leg["text"])
        assert stub_leg.get("deduplicated_within_noise") is True
