"""Comprehensive tests for Demotic's Agentic Interface: AgentWorkspace, AgentToolbox, MCP server, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import demotic as dm
from demotic.agent.mcp_server import MCP_PROTOCOL_VERSION, DemoticMCPServer, _sanitize_json
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"
BRS = FIXTURES / "1BRS.pdb"
STP = FIXTURES / "1STP.cif"


def test_workspace_handle_allocation_and_provenance_dag(tmp_path: Path) -> None:
    ws = dm.AgentWorkspace(default_device="cpu")
    p1 = dm.Pose.from_file(UBQ, device="cpu")
    e1 = ws.register(p1, pose_id="ubq_wt", operation="load_file", params={"path": str(UBQ)})
    assert e1.pose_id == "ubq_wt"
    assert e1.step == 1
    assert len(e1.sha256) == 16

    # Duplicate preferred pose_id gets disambiguated cleanly
    e2 = ws.register(p1, pose_id="ubq_wt", parent_id=e1.pose_id, operation="clone")
    assert e2.pose_id == "ubq_wt_2"
    assert e2.parent_id == "ubq_wt"
    assert e2.sha256 == e1.sha256

    # Mutating a residue produces a distinct SHA-256 fingerprint
    mut = dm.MutateResidueMover("A:42", "A", repack_radius=0.0).apply(p1)
    e3 = ws.register(mut, pose_id="ubq_r42a", parent_id="ubq_wt", operation="mutate")
    assert e3.sha256 != e1.sha256

    # Unnamed pose allocates p1, etc.
    p_seq = dm.Pose.from_sequence("ACDEF", device="cpu", name="")
    e4 = ws.register(p_seq, operation="from_sequence")
    assert e4.pose_id == "p1"

    assert len(ws.list_poses()) == 4
    assert ws.drop("ubq_wt_2") is True
    assert ws.drop("nonexistent") is False
    assert len(ws.list_poses()) == 3
    # Ledger remains immutable (still has all 4 provenance entries)
    assert len(ws.ledger()) == 4

    ledger_file = ws.export_ledger(tmp_path / "provenance.json")
    loaded = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert len(loaded) == 4
    assert loaded[2]["parent_id"] == "ubq_wt"

    with pytest.raises(KeyError, match="Unknown pose_id"):
        ws.get("ubq_wt_2")


def test_toolbox_schema_exporters_all_providers() -> None:
    tb = dm.AgentToolbox()
    names = tb.tool_names
    assert len(names) == 106
    assert {
        "load_pose",
        "diagnose_pose",
        "repair_pose",
        "explain_diff",
        "campaign_rank",
        "make_decoys",
        "certify_descriptor",
        "score_interface_ensemble",
        "shortlist_diverse",
        "analyze_antibody",
        "analyze_stability",
        "check_specificity",
        "dbtl_advise",
        "analyze_solvation",
        "steer_pose",
        "analyze_ph_switch",
        "score_mlip",
        "plan_next_action",
        "route_to_assay",
        "accept_improvement",
        "save_workspace",
        "load_workspace",
        "drop_pose",
        "select_hit_portfolio",
        "plan_funnel",
        "check_ranking_fragility",
        "guided_triage",
        "run_md_stability",
        "aggregation_propensity",
        "self_similarity_screen",
        "inverse_fold",
        "discover_predictors",
        "audit_design_spec",
        "screen_and_confirm",
        "analyze_epitope_usage",
        "run_reference_validation",
        "build_candidate_evidence_report",
        "preview_experimental_import",
        "verify_reproduction_package",
    }.issubset(set(names))

    mcp = tb.mcp_tools()
    openai = tb.openai_tools()
    anthropic = tb.anthropic_tools()
    gemini = tb.gemini_tools()

    assert [t["name"] for t in mcp] == names
    assert [t["function"]["name"] for t in openai] == names
    assert [t["name"] for t in anthropic] == names
    assert [t["name"] for t in gemini] == names

    for t in mcp:
        assert t["inputSchema"]["type"] == "object"
        assert "properties" in t["inputSchema"]
    for t in openai:
        assert t["type"] == "function"
        assert t["function"]["parameters"]["type"] == "object"
    for t in anthropic:
        assert t["input_schema"]["type"] == "object"
    for t in gemini:
        assert t["parameters"]["type"] == "object"


def test_toolbox_multi_turn_glass_box_agent_workflow(tmp_path: Path) -> None:
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="auto"))

    # 1. Load 1UBQ + synthetic peptide
    r_load = tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"})
    assert r_load.ok and r_load.pose_id == "ubq"
    assert "diagnose_pose" in r_load.next_suggested_tools

    r_seq = tb.call("load_pose", {"sequence": "ACDEFGHIK", "pose_id": "pep"})
    assert r_seq.ok and r_seq.pose_id == "pep"

    # 2. List & Inspect
    r_list = tb.call("list_poses")
    assert r_list.ok and len(r_list.data["poses"]) == 2
    r_insp = tb.call("inspect_pose", {"pose_id": "ubq"})
    assert r_insp.ok and r_insp.data["n_residues"] == 76 and r_insp.data["chains"] == ["A"]

    # 3. Score + Diagnose
    r_score = tb.call("score_pose", {"pose_id": "ubq"})
    assert r_score.ok and "beta2016" in r_score.data

    r_diag = tb.call("diagnose_pose", {"pose_id": "ubq"})
    assert r_diag.ok
    assert r_diag.data["overall_status"] in {"pass", "warn", "fail"}
    assert len(r_diag.data["gates"]) >= 4

    # 4. Mutate -> Explain Diff
    r_mut = tb.call(
        "mutate_pose",
        {
            "pose_id": "ubq",
            "target": "A:42",
            "new_aa": "A",
            "repack_radius": 5.0,
            "output_pose_id": "ubq_r42a",
        },
    )
    assert r_mut.ok and r_mut.pose_id == "ubq_r42a"

    r_diff = tb.call("explain_diff", {"before_pose_id": "ubq", "after_pose_id": "ubq_r42a"})
    assert r_diff.ok
    assert any("A:42" in m for m in r_diff.data["mutated_residues"])

    # 5. Repair (monomer) + Developability + Campaign Pareto ranking
    r_rep = tb.call(
        "repair_pose",
        {"pose_id": "ubq", "max_sites": 2, "max_mutations": 1, "output_pose_id": "ubq_fixed"},
    )
    assert r_rep.ok and r_rep.pose_id == "ubq_fixed"

    r_dev = tb.call("developability", {"pose_id": "ubq", "ph": 7.4})
    assert r_dev.ok and 6.0 < r_dev.data["isoelectric_point"] < 8.5

    r_camp = tb.call("campaign_rank", {"pose_ids": ["ubq", "ubq_r42a", "ubq_fixed"]})
    assert r_camp.ok
    assert r_camp.data["n_designs"] == 3
    assert len(r_camp.data["pareto_front_names"]) >= 1

    # 6. Interface analysis on 2PTC
    r_ptc = tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})
    assert r_ptc.ok
    r_iface = tb.call(
        "analyze_interface", {"pose_id": "ptc", "interface": "E_I", "pack_separated": False}
    )
    assert r_iface.ok
    assert r_iface.data["sc_value"] > 0.70

    # 7. Save pose & verify round-trip
    out_pdb = tmp_path / "ubq_fixed.pdb"
    r_save = tb.call("save_pose", {"pose_id": "ubq_fixed", "output_path": str(out_pdb)})
    assert r_save.ok and out_pdb.exists() and out_pdb.stat().st_size > 1000


def test_toolbox_ligand_and_alanine_scan() -> None:
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="auto"))

    # Protein-ligand (1STP + Biotin)
    r_stp = tb.call("load_pose", {"path": str(STP), "pose_id": "stp", "prepare_ligands": True})
    assert r_stp.ok and any("BTN" in lig for lig in r_stp.data["ligands"])

    r_lig = tb.call("analyze_ligand", {"pose_id": "stp", "compute_strain": True})
    assert r_lig.ok
    assert r_lig.data["ligand_resname"] == "BTN"
    assert r_lig.data["dG_cross"] < -15.0
    assert r_lig.data["sc_value"] > 0.65

    # Interface alanine scan (1BRS A_D)
    r_brs = tb.call("load_pose", {"path": str(BRS), "chains": ["A", "D"], "pose_id": "brs"})
    assert r_brs.ok
    r_scan = tb.call(
        "alanine_scan", {"pose_id": "brs", "interface": "A_D", "replicates": 1, "top_k": 5}
    )
    assert r_scan.ok
    assert r_scan.data["n_scanned"] >= 20
    assert r_scan.data["n_hotspots"] >= 3


def test_toolbox_structured_errors_and_recovery_hints() -> None:
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))

    # Unknown tool
    r1 = tb.call("not_a_real_tool", {})
    assert not r1.ok and r1.error_type == "UnknownToolError" and r1.recovery_hint

    # Missing pose_id caught upfront by MS-19 pre-dispatch precondition check
    r2 = tb.call("score_pose", {"pose_id": "does_not_exist"})
    assert not r2.ok and r2.error_type == "PreconditionViolation"
    assert r2.recovery_hint and "list_poses" in r2.recovery_hint

    # Pydantic validation error
    r3 = tb.call("repair_pose", {"pose_id": "x", "max_sites": 0})
    assert not r3.ok and r3.error_type == "ValidationError"
    assert r3.recovery_hint and "schema" in r3.recovery_hint.lower()

    # Neither path nor sequence provided
    r4 = tb.call("load_pose", {})
    assert not r4.ok and r4.error_type == "ValueError"

    # Missing file on disk
    r5 = tb.call("load_pose", {"path": "/nonexistent/does_not_exist_12345.pdb"})
    assert not r5.ok and r5.error_type == "FileNotFoundError"
    assert r5.recovery_hint and "path" in r5.recovery_hint.lower()

    # Invalid interface chain
    tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"})
    r6 = tb.call("analyze_interface", {"pose_id": "ubq", "interface": "A_Z"})
    assert not r6.ok and r6.recovery_hint


def test_mcp_server_protocol_and_stdio_roundtrip() -> None:
    server = DemoticMCPServer(dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu")))

    # Verify NaN/Inf sanitizer guarantees strict RFC 8259 JSON
    sanitized = _sanitize_json({"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]})
    assert sanitized == {"a": None, "b": None, "c": [1.0, None]}

    # Build a full multi-message stdio session including notifications and protocol edge cases
    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        ),  # must produce NO reply
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "load_pose",
                    "arguments": {"path": str(UBQ), "pose_id": "ubq_mcp"},
                },
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "score_pose", "arguments": {"pose_id": "ubq_mcp"}},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "score_pose", "arguments": {"pose_id": "missing_id"}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 7, "method": "resources/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/poses"},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/ledger"},
            }
        ),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/unknown"},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "no/such/method"}),
        "{not valid json",
        json.dumps([1, 2, 3]),
        json.dumps({"jsonrpc": "2.0", "id": 12, "method": "ping", "params": ["bad"]}),
    ]

    in_buf = io.StringIO("\n".join(requests) + "\n")
    out_buf = io.StringIO()
    server.serve_stdio(in_buf, out_buf)

    replies = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    # 15 lines sent, 1 was a notification -> exactly 14 responses
    assert len(replies) == 14

    by_id = {r["id"]: r for r in replies if r["id"] is not None}

    # initialize
    init_res = by_id[1]["result"]
    assert init_res["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert init_res["serverInfo"]["name"] == "demotic"
    assert init_res["serverInfo"]["version"] == dm.__version__

    # ping & tools/list
    assert by_id[2]["result"] == {}
    assert len(by_id[3]["result"]["tools"]) == len(dm.AgentToolbox().tool_names)

    # tools/call success & error
    load_res = by_id[4]["result"]
    assert load_res["isError"] is False
    load_payload = json.loads(load_res["content"][0]["text"])
    assert load_payload["ok"] is True and load_payload["pose_id"] == "ubq_mcp"

    score_res = by_id[5]["result"]
    assert score_res["isError"] is False

    err_tool = by_id[6]["result"]
    assert err_tool["isError"] is True
    err_payload = json.loads(err_tool["content"][0]["text"])
    assert err_payload["ok"] is False and err_payload["recovery_hint"]

    # resources/list & resources/read
    uris = [r["uri"] for r in by_id[7]["result"]["resources"]]
    assert "demotic://workspace/poses" in uris
    assert "demotic://workspace/ledger" in uris

    poses_data = json.loads(by_id[8]["result"]["contents"][0]["text"])
    assert len(poses_data) == 1 and poses_data[0]["pose_id"] == "ubq_mcp"

    ledger_data = json.loads(by_id[9]["result"]["contents"][0]["text"])
    assert len(ledger_data) == 1 and ledger_data[0]["operation"] == "load_file"

    # Protocol error codes
    assert by_id[10]["error"]["code"] == -32602
    assert by_id[11]["error"]["code"] == -32601
    assert by_id[12]["error"]["code"] == -32602

    null_id_errors = [r["error"]["code"] for r in replies if r["id"] is None]
    assert -32700 in null_id_errors  # parse error
    assert -32600 in null_id_errors  # invalid request (JSON array)


def test_cli_tools_schema_and_diagnose() -> None:
    runner = CliRunner()
    for provider in ("mcp", "openai", "anthropic", "gemini"):
        res = runner.invoke(app, ["tools-schema", "--provider", provider])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert isinstance(data, list) and len(data) == len(dm.AgentToolbox().tool_names)

    bad = runner.invoke(app, ["tools-schema", "--provider", "unknown"])
    assert bad.exit_code != 0

    diag_res = runner.invoke(app, ["diagnose", str(UBQ), "--device", "cpu", "--json"])
    assert diag_res.exit_code == 0, diag_res.output
    diag_data = json.loads(diag_res.output)
    assert diag_data["overall_status"] in {"pass", "warn", "fail"}
    assert len(diag_data["gates"]) >= 4
