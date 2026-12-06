"""Scientific validation tests for InterfaceAnalyzer, surface/interaction metrics, and batched GPU mutational scanning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from demotic.analysis import (
    InterfaceAnalyzer,
    compute_sasa,
    compute_void_packing_score,
    find_disulfides,
    find_hbonds,
    find_salt_bridges,
)
from demotic.core import Pose
from demotic.design import AlanineScanner, SiteSaturationScanner
from demotic.movers import TranslateMover
from demotic.selectors import ResidueIndexSelector

FIXTURES = Path(__file__).parent / "fixtures"


class TestSurfaceAndInteractions:
    def test_sasa_hbonds_disulfides_and_packstat_on_crystal_structures(self):
        ubq = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        sasa = compute_sasa(ubq)
        # Ubiquitin (76 aa) standard SASA is ~4,500-5,200 A^2
        assert 4000.0 <= sasa.total <= 5800.0
        assert np.isclose(sasa.polar + sasa.apolar, sasa.total, atol=1e-6)
        assert np.isclose(sasa.per_residue.sum(), sasa.total, atol=1e-3)

        hbs = find_hbonds(ubq)
        # Ubiquitin has ~50-80 backbone + sidechain H-bonds
        assert len(hbs) >= 35

        # PackStat: native Ubiquitin crystal core vs radially expanded decoy
        ps_native = compute_void_packing_score(ubq)
        assert 0.50 <= ps_native.packstat <= 0.95
        assert ps_native.n_buried_atoms > 50

        center = ubq.coords.mean(dim=0, keepdim=True)
        expanded = ubq.with_coords(center + 1.25 * (ubq.coords - center))
        ps_expanded = compute_void_packing_score(expanded)
        assert ps_expanded.packstat < ps_native.packstat - 0.15

        # BPTI in 2PTC has 3 classic conserved disulfide bridges (5-55, 14-38, 30-51)
        # and Trypsin has 6 disulfide bridges -> total 9 disulfides
        ptc = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        disulf = find_disulfides(ptc)
        assert len(disulf) >= 8

        # Barnase-Barstar has famous electrostatic salt bridges (e.g., K27-D39, R87-D39, R59-E76)
        brs = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device="cpu")
        sbs = find_salt_bridges(brs)
        assert len(sbs) >= 4


class TestInterfaceAnalyzer:
    def test_2ptc_full_interface_report_and_separation_control(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ptc = Pose.from_file(FIXTURES / "2PTC.pdb", device=dev)

        analyzer = InterfaceAnalyzer(
            "E_I",
            pack_separated=True,
            n_pack_replicates=2,
            compute_sc=True,
            compute_packstat_metric=True,
            compute_openmm_mmgbsa=False,
            seed=42,
        )
        rep = analyzer.analyze(ptc)

        # Classic Trypsin-BPTI (2PTC) biophysical ground truth:
        # - Buried surface area dSASA ~ 1,350-1,600 A^2
        # - High Lawrence & Colman shape complementarity Sc ~ 0.70-0.78
        # - Favorable negative cross-interface & separated binding energy
        # - Strong interface H-bonds & BPTI Lys15 major contributor
        assert 1100.0 <= rep.dSASA_int <= 1900.0
        assert 0.65 <= rep.sc_value <= 0.80
        assert rep.dG_cross < -15.0
        assert rep.dG_separated < -10.0
        assert rep.dG_per_dSASA < -0.5
        assert rep.interface_hbonds >= 5
        assert 0.45 <= rep.interface_packstat <= 0.95
        assert rep.interface_nres_a >= 15 and rep.interface_nres_b >= 10
        assert "I:15" in rep.per_residue_dG
        assert rep.per_residue_dG["I:15"] < -2.0  # BPTI P1 Lys15 is the canonical anchor!

        # Negative control: translate chain I 40 A away -> zero binding, zero dSASA, zero SC
        far = TranslateMover(
            [40.0, 0.0, 0.0],
            selector=ResidueIndexSelector([r.index for r in ptc.residues if r.chain_id == "I"]),
        ).apply(ptc)
        rep_far = InterfaceAnalyzer("E_I", pack_separated=False, compute_sc=True).analyze(far)
        assert rep_far.dSASA_int < 1e-3
        assert rep_far.sc_value == 0.0
        assert abs(rep_far.dG_cross) < 1e-3
        assert rep_far.interface_hbonds == 0

    def test_1brs_dual_physics_openmm_mmgbsa_cross_validation(self):
        """Cross-validate Barnase-Barstar binding with BOTH Rosetta beta2016 and OpenMM AMBER/GBn2."""
        brs = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device="cpu")
        rep = InterfaceAnalyzer(
            "A_D",
            pack_separated=False,
            compute_sc=True,
            compute_packstat_metric=True,
            compute_openmm_mmgbsa=True,
            openmm_platform="CPU",
        ).analyze(brs)

        assert 1200.0 <= rep.dSASA_int <= 2100.0
        assert 0.60 <= rep.sc_value <= 0.80
        assert rep.interface_salt_bridges >= 2
        assert rep.openmm_dG_mmgbsa_kcal_mol is not None
        # Barnase-Barstar is one of the strongest protein-protein complexes known (Kd ~ 10^-14 M)
        assert rep.openmm_dG_mmgbsa_kcal_mol < -10.0


class TestBatchedMutationalScanning:
    def test_1brs_alanine_scan_identifies_known_experimental_hotspots(self):
        """Barnase-Barstar (1BRS) experimental hotspots: A:K27, A:R59, A:R87, A:H102, D:D35, D:D39, D:E76."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        brs = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device=dev)

        # Scan canonical experimental hotspot sites + a non-hotspot surface control
        test_sites = ResidueIndexSelector(["A:27", "A:87", "A:102", "D:39", "D:76", "A:5"])
        scanner = AlanineScanner(
            interface="A_D",
            selector=test_sites,
            mode="binding",
            shell_radius=6.0,
            n_replicates=2,
            seed=42,
        )
        results = scanner.scan(brs)
        by_label = {r.pdb_label: r for r in results}

        # Surface control A:5 (far from interface) must have ~0 ddG_bind
        assert abs(by_label["A:5"].ddg_mean) < 0.5
        # Canonical electrostatic/packing hotspots must show strongly destabilizing positive ddG_bind
        hotspot_hits = sum(
            1 for lbl in ("A:27", "A:87", "A:102", "D:39", "D:76") if by_label[lbl].ddg_mean > 1.0
        )
        assert hotspot_hits >= 3, f"Expected >=3/5 canonical hotspots; got {by_label}"

    def test_site_saturation_scan_batched(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ubq = Pose.from_file(FIXTURES / "1UBQ.pdb", device=dev)
        scanner = SiteSaturationScanner(
            sites=["A:2"],
            allowed_aas=["A", "Q", "L", "W"],
            mode="stability",
            n_replicates=2,
            seed=42,
        )
        res = scanner.scan(ubq)
        assert len(res) == 4
        # WT residue at A:2 is GLN ('Q') -> WT-to-WT ddG should be near 0
        wt_entry = next(r for r in res if r.mut_aa == "Q")
        assert abs(wt_entry.ddg_mean) < 1.5
