"""Tests for biologics developability (3D SAP, patches, pI, liabilities) and GPU OpenMM MD stability."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from demotic.core import Pose
from demotic.design.developability import (
    compute_developability,
    compute_isoelectric_point,
    compute_net_charge,
)
from demotic.dynamics import DynamicsRunner

FIXTURES = Path(__file__).parent / "fixtures"


class TestBiologicsDevelopability:
    def test_net_charge_and_pi_biochemistry(self):
        # Ubiquitin (1UBQ) has experimental pI ~ 6.56-6.80
        ubq = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        seq = ubq.sequence("A")
        pi_ubq = compute_isoelectric_point([seq])
        assert 6.0 <= pi_ubq <= 7.5
        # Net charge at pH == pI must be ~0
        assert abs(compute_net_charge([seq], ph=pi_ubq)) < 1e-3

        # Poly-Arg must be strongly basic (pI > 11), poly-Asp strongly acidic (pI < 3.5)
        assert compute_isoelectric_point(["RRRRRRRRRR"]) > 11.0
        assert compute_isoelectric_point(["DDDDDDDDDD"]) < 3.5

    def test_3d_sap_distinguishes_hydrophobic_vs_charged_surface_and_flags_liabilities(self):
        # Extended poly-Trp vs poly-Asp: poly-Trp MUST have massively higher 3D SAP
        trp = Pose.from_sequence("WWWWWWWW", device="cpu")
        asp = Pose.from_sequence("DDDDDDDD", device="cpu")
        dev_trp = compute_developability(trp)
        dev_asp = compute_developability(asp)

        assert dev_trp.sap_max_5a > 0.30
        assert dev_trp.sap_positive_sum_5a > dev_asp.sap_positive_sum_5a + 1.0
        assert dev_asp.sap_positive_sum_5a == 0.0
        assert dev_asp.max_negative_patch_10a > dev_trp.max_negative_patch_10a

        # Sequence containing canonical high-risk exposed liabilities:
        # N-glyc (NVS), deamidation (NG), isomerization (DG), unpaired Cys (C)
        liab_pose = Pose.from_sequence("AANVSAANGAADGAACAA", device="cpu")
        rep = compute_developability(liab_pose)
        types = {lb.liability_type for lb in rep.liabilities}
        assert "n_glycosylation" in types
        assert "deamidation" in types
        assert "isomerization" in types
        assert "unpaired_cysteine" in types
        assert rep.n_exposed_high_risk_liabilities >= 3

        # Real Ubiquitin crystal structure: known hydrophobic Ile44 patch (I44/L8/V70) has positive SAP
        ubq = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        dev_ubq = compute_developability(ubq)
        assert dev_ubq.sap_positive_sum_5a > 0.5
        assert len(dev_ubq.top_aggregation_hotspots) >= 1


class TestOpenMMDynamics:
    def test_ubq_short_md_thermal_stability_metrics(self):
        ubq = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        runner = DynamicsRunner(
            solvent="gbn2",
            temperature_k=300.0,
            n_steps=400,
            report_interval=100,
            minimize_max_iter=150,
            platform="CPU",
            seed=42,
        )
        rep = runner.run(ubq)
        assert rep.n_frames == 4
        assert np.isclose(rep.total_time_ps, 0.8, atol=1e-6)
        assert rep.ca_rmsd_mean_A < 2.5
        assert rep.per_residue_rmsf_A.shape == (ubq.n_residues,)
        assert np.all(np.isfinite(rep.per_residue_rmsf_A))
        # Ubiquitin native Rg is ~11.5-12.5 A
        assert 10.5 <= rep.rg_mean_A <= 13.5
        assert rep.final_pose.n_residues == ubq.n_residues

    def test_1brs_complex_md_interface_persistence_and_ensemble_mmgbsa(self):
        brs = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device="cpu")
        runner = DynamicsRunner(
            solvent="gbn2",
            temperature_k=300.0,
            n_steps=200,
            report_interval=100,
            minimize_max_iter=100,
            interface="A_D",
            compute_ensemble_mmgbsa=True,
            platform="auto",
            seed=42,
        )
        rep = runner.run(brs)
        assert rep.n_frames == 2
        assert rep.interface_contact_persistence is not None
        assert rep.interface_contact_persistence > 0.70
        assert rep.ensemble_mmgbsa_dG_mean_kcal_mol is not None
        assert rep.ensemble_mmgbsa_dG_mean_kcal_mol < -10.0
