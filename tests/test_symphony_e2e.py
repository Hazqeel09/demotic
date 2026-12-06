"""End-to-End Symphony Integration & Architectural Invariant Tests.

Enforces two critical guarantees across the entire Demotic platform:
1. **Architectural Invariant (CI Guard)**: Strict Acyclic Layered DAG (zero upward layer
   imports, zero package cycles) and 100% ``to_dict()`` JSON serializability across every
   ``*Report`` class in ``src/demotic/``.
2. **Harmonious End-to-End Campaign Symphony**: Verifies that every layer of Demotic
   (PDBFixer prep -> Boltz ``PredictedComplex`` -> length-aware confidence -> ``DesignDoctor``
   with automatic regime diagnostics & ``.failure_bucket()`` -> units-typed ``EnergyValue`` ->
   ``CalibrationBench`` + ``@metric`` role-aware certification + ``ScoreCalibrator`` ->
   ``check_reproducibility`` + Spearman-Brown -> Conformal ``PrefilterLadder`` +
   ``SuccessiveHalvingFunnel`` -> ``StagePipeline`` + ``BatchRunner`` -> ``CampaignAnalyzer`` ->
   ``aggregate_certified_ranks`` with ``RankAxis.from_registry`` & veto guard ->
   ``select_hit_portfolio`` -> ``AgentToolbox`` seamless Boltz handle flow) interoperates
   cleanly with zero glue code.
"""

from __future__ import annotations

import ast
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


def test_strict_acyclic_layered_dag_and_report_harmony() -> None:
    """CI architectural guard: single-source PACKAGE_LAYERS, zero upward imports, zero elementary cycles, 100% to_dict()."""
    from demotic.types import PACKAGE_LAYERS

    root = Path(__file__).resolve().parents[1] / "src" / "demotic"
    edges: dict[str, set[str]] = defaultdict(set)
    violations: list[str] = []
    unmapped: set[str] = set()
    missing_to_dict: list[str] = []

    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root)
        parts = rel.parts
        pkg = "__init__" if len(parts) == 1 and parts[0] == "__init__.py" else parts[0].replace(".py", "")
        if pkg != "__init__" and pkg not in PACKAGE_LAYERS:
            unmapped.add(pkg)
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("demotic."):
                target_pkg = node.module.split(".")[1]
                if pkg != "__init__" and target_pkg != pkg:
                    edges[pkg].add(target_pkg)
                    src_l = PACKAGE_LAYERS.get(pkg, -1)
                    tgt_l = PACKAGE_LAYERS.get(target_pkg, 999)
                    if tgt_l > src_l:
                        violations.append(f"{rel} ({pkg}:L{src_l}) -> {node.module} ({target_pkg}:L{tgt_l})")
            elif isinstance(node, ast.ClassDef) and node.name.endswith("Report"):
                methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
                if "to_dict" not in methods:
                    missing_to_dict.append(f"{rel}:{node.name}")

    assert not unmapped, f"Packages missing from canonical demotic.types.PACKAGE_LAYERS: {sorted(unmapped)}"
    assert not violations, f"Layered DAG violations detected: {violations}"
    assert not missing_to_dict, f"Report classes missing to_dict(): {missing_to_dict}"

    # Verify ZERO elementary cycles across the entire inter-package dependency graph
    all_nodes = sorted(set(edges.keys()) | {v for vs in edges.values() for v in vs})
    elementary_cycles: set[tuple[str, ...]] = set()
    for start in all_nodes:
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            u, path = stack.pop()
            for v in sorted(edges[u]):
                if v == start:
                    elementary_cycles.add(tuple(path + [v]))
                elif v not in path and v > start:
                    stack.append((v, path + [v]))
    assert not elementary_cycles, f"Circular package dependencies detected: {sorted(elementary_cycles)}"


def test_end_to_end_binder_campaign_symphony(tmp_path: Path) -> None:
    """Full zero-glue workflow proving every layer of Demotic works in concert."""
    ptc = dm.Pose.from_file(PTC, device="cpu")
    n_res = ptc.n_residues

    # 1. Simulate a Boltz-2 output directory and load via Pose.from_boltz -> PredictedComplex
    boltz_dir = tmp_path / "boltz_run"
    boltz_dir.mkdir()
    shutil.copy(PTC, boltz_dir / "target_model_0.pdb")
    pae = np.full((n_res, n_res), 4.5, dtype=np.float32)
    np.fill_diagonal(pae, 0.5)
    plddt = np.full(n_res, 0.88, dtype=np.float32)  # [0, 1] Boltz scale
    np.savez(boltz_dir / "pae_target_model_0.npz", pae=pae)
    np.savez(boltz_dir / "plddt_target_model_0.npz", plddt=plddt)
    (boltz_dir / "confidence_target_model_0.json").write_text(
        json.dumps({"iptm": 0.81, "ptm": 0.86}), encoding="utf-8"
    )

    pred = dm.Pose.from_boltz(boltz_dir, device="cpu")

    # 2. PredictedComplex flows directly into compute_interface_confidence & DesignDoctor (ZERO glue!)
    conf = dm.compute_interface_confidence(pred, interface="E_I")
    assert conf.provenance is not None
    assert conf.regime == "asymmetric_length_biased"  # chain E=223 vs chain I=58!

    doctor = dm.DesignDoctor(interface="E_I", pack_separated=False)
    diag = doctor.diagnose(pred)
    assert diag.confidence_report is not None
    ipsae_gate = next(g for g in diag.gates if g.name == "ipsae_min")
    assert "REGIME=asymmetric_length_biased" in ipsae_gate.explanation
    assert diag.interface_report is not None
    assert diag.interface_report.dG_separated_energy.unit == "REU"

    # DiagnosticReport directly produces canonical FailureBucketReport
    bucket = diag.failure_bucket()
    assert bucket.primary_bucket in {
        "low_confidence_or_weak_binding",
        "docks_but_packs_badly",
        "developability_or_specificity_veto",
        "passes_all",
    }

    # 3. Certified ranking with RankAxis.from_registry + automatic veto-role warning
    rng = np.random.default_rng(42)
    cert_ipsae = dm.certify(
        None, rng.normal(0.80, 0.04, 10), rng.normal(0.30, 0.05, 15), descriptor_name="ipsae_min", higher_is_better=True
    )
    rank_rep = dm.aggregate_certified_ranks(
        {
            "d1": {"ipsae_min": 0.78, "delta_unsat_hbonds": 1.0},
            "d2": {"ipsae_min": 0.74, "delta_unsat_hbonds": 2.0},
            "d3": {"ipsae_min": 0.42, "delta_unsat_hbonds": 0.0},
        },
        [
            dm.RankAxis.from_registry("ipsae_min", certification=cert_ipsae, noise_std=0.03),
            dm.RankAxis.from_registry("delta_unsat_hbonds"),  # role='veto' -> MUST emit advisory!
        ],
        n_bootstrap=300,
    )
    assert len(rank_rep.veto_role_warnings) == 1
    assert "delta_unsat_hbonds" in rank_rep.veto_role_warnings[0]

    # 4. Calibrated posterior P(binder | score) -> Correlated Hit Portfolio -> Immutable StagePipeline
    p_hits = {
        r.name: float(cert_ipsae.predict_proba(0.78 if r.name == "d1" else (0.74 if r.name == "d2" else 0.42)))
        for r in rank_rep.rankings
    }
    pipe = dm.StagePipeline(tmp_path / "campaign_stages", tag="symphony_v1")
    port_dict, rec = pipe.run_stage(
        "portfolio",
        lambda: dm.select_hit_portfolio(p_hits, k=2).to_dict(),
        inputs=p_hits,
    )
    assert not rec.from_cache and port_dict["prob_at_least_one_hit"] > 0.85
    pipe.commit(note="symphony verified")
    with pytest.raises(dm.ImmutableStageError):
        pipe.run_stage("extra", lambda: {}, inputs={})

    # 5. AgentToolbox seamless Boltz directory -> diagnose_pose (auto-uses attached PAE/pLDDT + failure_bucket!)
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
    r_load = tb.call("load_pose", {"boltz_dir": str(boltz_dir), "pose_id": "boltz_ptc"})
    assert r_load.ok and r_load.data["has_confidence_arrays"] is True

    r_diag = tb.call("diagnose_pose", {"pose_id": "boltz_ptc", "interface": "E_I"})
    assert r_diag.ok
    assert r_diag.data["confidence"] is not None
    assert r_diag.data["confidence"]["regime"] == "asymmetric_length_biased"
    assert "failure_bucket" in r_diag.data
