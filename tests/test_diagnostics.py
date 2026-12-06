"""Comprehensive tests for Glass-Box DesignDoctor, explain_diff, GPU DesignRepairer, and NSGA-II CampaignAnalyzer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


class TestGlassBoxDiagnostics:
    def test_design_doctor_on_2ptc_identifies_anchors_defects_and_renders_reports(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device=dev)

        doctor = dm.DesignDoctor(
            interface="E_I",
            designable_chains=["I"],
            pack_separated=False,
            seed=42,
        )
        rep = doctor.diagnose(ptc)

        # Must protect canonical BPTI P1 Lys15 anchor from mutation
        assert "I:15" in rep.protected_anchors
        assert len(rep.gates) >= 12
        assert len(rep.strengths) >= 2
        assert len(rep.defects) >= 1
        assert rep.interface_report is not None

        # Verify Markdown & JSON serialization cleanly capture glass-box sections
        md = rep.to_markdown()
        assert "Protected Anchor Residues" in md
        assert "Root-Cause Defects" in md
        assert "Prioritized Engineering Actions" in md
        d = rep.to_dict()
        assert d["pose_name"] == "2PTC"
        assert "I:15" in d["protected_anchors"]

    def test_design_doctor_on_ligand_complex_and_with_confidence(self):
        stp = dm.Pose.from_file(FIXTURES / "1STP.cif", device="cpu", prepare_ligands=True)
        rep_lig = dm.DesignDoctor().diagnose(stp)
        gate_names = {g.name for g in rep_lig.gates}
        assert {"ligand_dG_cross", "ligand_sc_value", "ligand_buried_fraction"} <= gate_names
        assert rep_lig.ligand_report is not None
        assert len(rep_lig.protected_anchors) >= 1

        # With AF3/Boltz PAE confidence matrix on 2PTC
        ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        n = ptc.n_residues
        pae = np.full((n, n), 2.5, dtype=np.float64)
        plddt = np.full(n, 92.0, dtype=np.float64)
        rep_conf = dm.DesignDoctor(interface="E_I", pack_separated=False).diagnose(
            ptc, pae=pae, plddt=plddt
        )
        assert rep_conf.confidence_report is not None
        assert any(g.name == "ipsae_min" for g in rep_conf.gates)

    def test_explain_diff_on_relax_and_hotspot_knockout(self):
        ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu", name="ubq_raw")
        ubq_rel = dm.FastRelaxMover(num_repeats=1, constrain_ca=True).apply(ubq)
        ubq_rel.name = "ubq_relaxed"

        diff_rel = dm.explain_diff(ubq, ubq_rel)
        assert diff_rel.delta_total_score < -100.0
        assert diff_rel.delta_terms["fa_ljrep"] < -50.0
        assert diff_rel.ca_rmsd_A is not None and diff_rel.ca_rmsd_A < 1.0
        assert len(diff_rel.top_improved_residues) >= 3
        assert "Top Energy Term Drivers" in diff_rel.to_markdown()

        # Hotspot knockout on Barnase-Barstar: A:102 (H->A)
        brs = dm.Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device="cpu", name="wt")
        mut = dm.MutateResidueMover("A:102", "A", repack_radius=0.0, seed=42).apply(brs)
        mut.name = "H102A"
        diff_mut = dm.explain_diff(brs, mut)
        assert "A:102:H->A" in diff_mut.mutated_residues
        assert any(lbl == "A:102" for lbl, _, _ in diff_mut.top_degraded_residues)


class TestPhysicsGuidedRepair:
    def test_design_repairer_fixes_exposed_liabilities_and_improves_sabotaged_pose(self):
        # Construct a peptide containing exposed liabilities (NG/DG) and high-SAP Trp patch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bad_pose = dm.Pose.from_sequence("AAWWWNGAADGAA", device=dev, name="liability_pep")
        repairer = dm.DesignRepairer(
            max_sites=3,
            max_mutations_to_apply=2,
            min_ddg_improvement=-0.05,
            n_replicates=2,
            relax_after=True,
            seed=42,
        )
        rep = repairer.repair(bad_pose)
        assert len(rep.tested_candidates) >= 1
        assert rep.delta_total_score < 0.0
        assert (
            rep.after_diagnosis.clash_report.clashscore
            <= rep.before_diagnosis.clash_report.clashscore + 1.0
        )

    def test_design_repairer_protects_binding_anchors_on_2ptc(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device=dev)
        repairer = dm.DesignRepairer(
            interface="E_I",
            designable_chains=["I"],
            max_sites=2,
            max_mutations_to_apply=1,
            n_replicates=2,
            relax_after=False,
            seed=42,
        )
        rep = repairer.repair(ptc)
        # Canonical anchor I:15 (Lys15) MUST NEVER be mutated by the repairer!
        assert "I:15" in rep.before_diagnosis.protected_anchors
        assert all(ar.pdb_label != "I:15" for ar in rep.applied_repairs)
        assert rep.repaired_pose.residues[ptc.residue_index("I", 15)].aa1 == "K"


class TestParetoAndCampaignAnalyzer:
    def test_exact_nsga2_pareto_ranks_and_crowding_distance(self):
        # 5 points, 2 objectives (both minimize):
        # Front 1: (1, 5), (2, 3), (4, 1)  -> non-dominated!
        # Front 2: (3, 4)                  -> dominated by (2, 3)
        # Front 3: (5, 5)                  -> dominated by all above
        vals = np.array(
            [
                [1.0, 5.0],  # idx 0: boundary of front 1 -> rank 1, crowding = inf
                [2.0, 3.0],  # idx 1: interior of front 1 -> rank 1, finite crowding
                [4.0, 1.0],  # idx 2: boundary of front 1 -> rank 1, crowding = inf
                [3.0, 4.0],  # idx 3: rank 2
                [5.0, 5.0],  # idx 4: rank 3
            ],
            dtype=np.float64,
        )
        ranks, crowding = dm.compute_pareto_ranks_and_crowding(vals, ["min", "min"])
        assert ranks.tolist() == [1, 1, 1, 2, 3]
        assert np.isinf(crowding[0]) and np.isinf(crowding[2])
        # Interior point (2,3) crowding: (4-1)/(4-1) + (5-1)/(5-1) = 1.0 + 1.0 = 2.0
        assert np.isclose(crowding[1], 2.0, atol=1e-6)

    def test_campaign_analyzer_ranks_variants_and_identifies_bottlenecks(self):
        ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu", name="raw_crystal")
        rel = dm.FastRelaxMover(num_repeats=1, constrain_ca=True).apply(ubq)
        rel.name = "fastrelax_clean"
        center = ubq.coords.mean(dim=0, keepdim=True)
        expanded = ubq.with_coords(center + 1.2 * (ubq.coords - center))
        expanded.name = "expanded_voids"
        crushed = ubq.with_coords(center + 0.8 * (ubq.coords - center))
        crushed.name = "crushed_clashes"

        camp = dm.CampaignAnalyzer().analyze_poses([ubq, rel, expanded, crushed])
        assert camp.n_designs == 4
        # Clean relaxed structure MUST sit on Pareto Front Rank 1
        front_names = {e.name for e in camp.pareto_front}
        assert "fastrelax_clean" in front_names
        # Crushed structure must be dominated (rank > 1) and fail clashscore
        crushed_entry = next(e for e in camp.entries if e.name == "crushed_clashes")
        assert "clashscore" in crushed_entry.failed_gates
        assert len(camp.bottlenecks) >= 5
        df = camp.to_dataframe()
        assert len(df) == 4
        assert "pareto_rank" in df.columns
        assert "Failure-Mode Bottlenecks" in camp.to_markdown()


class TestDiagnosticsCLI:
    def test_cli_diagnose_diff_and_campaign(self, tmp_path: Path):
        res_diag = runner.invoke(
            app, ["diagnose", str(FIXTURES / "1UBQ.pdb"), "--device", "cpu", "--json"]
        )
        assert res_diag.exit_code == 0
        payload = json.loads(res_diag.stdout)
        assert payload["pose_name"] == "1UBQ"
        assert "gates" in payload and "defects" in payload

        res_diff = runner.invoke(
            app,
            [
                "diff",
                str(FIXTURES / "1UBQ.pdb"),
                str(FIXTURES / "1UBQ.pdb"),
                "--device",
                "cpu",
                "--json",
            ],
        )
        assert res_diff.exit_code == 0
        d_pay = json.loads(res_diff.stdout)
        assert abs(d_pay["delta_total_score"]) < 1e-3

        res_camp = runner.invoke(
            app,
            [
                "campaign",
                str(FIXTURES / "1UBQ.pdb"),
                str(FIXTURES / "1UBQ.cif"),
                "--device",
                "cpu",
                "--json",
            ],
        )
        assert res_camp.exit_code == 0
        c_pay = json.loads(res_camp.stdout)
        assert c_pay["n_designs"] == 2
        assert len(c_pay["pareto_front_names"]) >= 1
