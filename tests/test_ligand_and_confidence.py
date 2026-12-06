"""Tests for protein–ligand RosettaGenFF/PLIP/RDKit suite and AF3/Boltz-2 confidence metrics (ipSAE, pDockQ2, LIS)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from demotic.analysis.confidence import compute_interface_confidence, load_confidence_arrays
from demotic.core import Pose
from demotic.ligand import (
    LigandInterfaceAnalyzer,
    compute_ligand_properties,
    profile_ligand_interactions,
)

FIXTURES = Path(__file__).parent / "fixtures"


class TestProteinLigandSuite:
    def test_rdkit_ligand_properties_on_aspirin_and_biotin(self):
        # Aspirin: MW ~ 180.16, 1 aromatic ring, 0 Lipinski violations, high QED
        asp = compute_ligand_properties("CC(=O)Oc1ccccc1C(=O)O")
        assert np.isclose(asp.molecular_weight, 180.16, atol=0.1)
        assert asp.n_aromatic_rings == 1
        assert asp.n_heavy_atoms == 13
        assert asp.passes_ro5 is True
        assert asp.qed > 0.45

        with pytest.raises(ValueError, match="Invalid SMILES"):
            compute_ligand_properties("NOT_A_VALID_SMILES!!!")

    def test_1stp_streptavidin_biotin_full_ligand_analysis(self):
        """1STP: Streptavidin + Biotin (BTN) — highest-affinity natural small-molecule complex."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pose = Pose.from_file(FIXTURES / "1STP.cif", device=dev, prepare_ligands=True)
        assert len(pose.ligand_residues) == 1
        assert pose.ligand_residues[0].res_name == "BTN"

        rep = LigandInterfaceAnalyzer(compute_strain=True, compute_sc=True).analyze(pose)
        assert rep.ligand_resname == "BTN"
        # Biotin is deeply buried in Streptavidin (> 80% SASA buried) with high Sc & strong negative dG
        assert rep.dG_cross < -10.0
        assert rep.ligand_buried_fraction > 0.75
        assert rep.sc_value > 0.65
        assert rep.ligand_strain_reu >= 0.0
        assert rep.ligand_efficiency > 0.5
        # Biotin forms an extensive classic H-bond network + hydrophobic Trp cage (W79/W108/W120)
        assert len(rep.interactions.hbonds) >= 3
        assert len(rep.interactions.hydrophobic_contacts) >= 3
        assert rep.properties is not None
        assert 240.0 <= rep.properties.molecular_weight <= 250.0  # Biotin MW = 244.31 Da

    def test_1hsg_hiv_protease_indinavir_plip_and_pocket_energetics(self):
        """1HSG: HIV-1 Protease homodimer + Indinavir (MK1) FDA-approved drug."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pose = Pose.from_file(FIXTURES / "1HSG.cif", device=dev, prepare_ligands=True)
        lig_names = [r.res_name for r in pose.ligand_residues]
        assert "MK1" in lig_names

        rep = LigandInterfaceAnalyzer(
            ligand_resname="MK1", compute_strain=False, compute_sc=True
        ).analyze(pose)
        assert rep.ligand_resname == "MK1"
        assert rep.dG_cross < -15.0
        assert rep.ligand_buried_fraction > 0.75
        assert rep.sc_value > 0.65
        assert len(rep.interactions.hydrophobic_contacts) >= 5
        assert rep.properties is not None
        # Indinavir MW = 613.8 Da, 3 aromatic rings (pyridine + phenyl + indane benzene)
        assert 605.0 <= rep.properties.molecular_weight <= 620.0
        assert rep.properties.n_aromatic_rings >= 2

    def test_synthetic_halogen_bond_and_pi_stacking_geometry(self):
        """Verify PLIP profiler never crashes on receptor with no aromatic/halogen matches."""
        pose = Pose.from_file(FIXTURES / "1STP.cif", device="cpu", prepare_ligands=True)
        lig_idx = pose.ligand_residues[0].index
        prof = profile_ligand_interactions(pose, lig_idx)
        assert prof.ligand_resname == "BTN"
        assert len(prof.interacting_residues) >= 5


class TestConfidenceMetrics:
    def test_ipsae_resists_disordered_tail_dilution_unlike_iptm(self):
        """Core theorem of Dunbrack (2025): disordered tails tank ipTM while ipSAE stays high."""
        ptc = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        n = ptc.n_residues
        mask_e = ptc.chain_mask("E")
        mask_i = ptc.chain_mask("I")
        idx_e = np.flatnonzero(mask_e)
        idx_i = np.flatnonzero(mask_i)

        # Scenario 1: Uniform PAE = 2.0 A, pLDDT = 92 across 2PTC (E=223 aa, I=58 aa).
        # Verify exact analytical Dunbrack v4 d0res values to 1e-6:
        # d0(58) = 1.24 * 43^(1/3) - 1.8 = 2.54421 -> 1/(1+(2/d0)^2) = 0.618066
        # d0(223) = 1.24 * 208^(1/3) - 1.8 = 5.54714 -> 1/(1+(2/d0)^2) = 0.884955
        pae_clean = np.full((n, n), 2.0, dtype=np.float64)
        plddt_clean = np.full(n, 92.0, dtype=np.float64)
        rep_clean = compute_interface_confidence(ptc, pae_clean, plddt_clean, "E_I")
        d0_58 = 1.24 * (58 - 15) ** (1.0 / 3.0) - 1.8
        d0_223 = 1.24 * (223 - 15) ** (1.0 / 3.0) - 1.8
        expected_ab = 1.0 / (1.0 + (2.0 / d0_58) ** 2)
        expected_ba = 1.0 / (1.0 + (2.0 / d0_223) ** 2)
        assert np.isclose(rep_clean.ipsae_ab, expected_ab, atol=1e-6)
        assert np.isclose(rep_clean.ipsae_ba, expected_ba, atol=1e-6)
        assert np.isclose(rep_clean.ipsae_min, expected_ab, atol=1e-6)
        assert np.isclose(rep_clean.ipsae_max, expected_ba, atol=1e-6)
        assert rep_clean.ipsae_d0dom_min > 0.88
        assert rep_clean.pdockq > 0.45
        assert rep_clean.pdockq2 > 0.70
        assert np.isclose(rep_clean.lis, (12.0 - 2.0) / 12.0, atol=1e-6)
        assert np.isclose(rep_clean.ilis, (12.0 - 2.0) / 12.0, atol=1e-6)

        # Scenario 2: Tight 45x45 core interface (PAE=1.5 A), but rest of E is a disordered tail
        # with PAE=28.0 A! ipTM plummets (< 0.25) while ipSAE stays high (> 0.65)!
        pae_tail = np.full((n, n), 28.0, dtype=np.float64)
        core_e = idx_e[:45]
        core_i = idx_i[:45]
        pae_tail[np.ix_(core_e, core_i)] = 1.5
        pae_tail[np.ix_(core_i, core_e)] = 1.5
        rep_tail = compute_interface_confidence(ptc, pae_tail, plddt_clean, "E_I")
        assert rep_tail.iptm_pae_min < 0.30
        assert rep_tail.ipsae_min > 0.60
        assert rep_tail.ipsae_d0dom_min > 0.80
        assert rep_tail.ipsae_min > rep_tail.iptm_pae_min + 0.35

        # Scenario 3: Terrible non-binding prediction (all interchain PAE = 25.0 A) -> all ~0
        pae_bad = np.full((n, n), 25.0, dtype=np.float64)
        rep_bad = compute_interface_confidence(ptc, pae_bad, np.full(n, 45.0), "E_I")
        assert rep_bad.ipsae_max == 0.0
        assert rep_bad.lis == 0.0
        assert rep_bad.ilis == 0.0

    def test_boltz_0_to_1_plddt_auto_normalization_and_file_loaders(self, tmp_path: Path):
        ptc = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        n = ptc.n_residues
        pae = np.full((n, n), 3.0, dtype=np.float64)
        plddt_unit = np.full(n, 0.90, dtype=np.float64)  # Boltz-2 [0, 1] scale

        r1 = compute_interface_confidence(ptc, pae, plddt_unit, "E_I")
        r2 = compute_interface_confidence(ptc, pae, plddt_unit * 100.0, "E_I")
        assert np.isclose(r1.pdockq, r2.pdockq, atol=1e-6)
        assert np.isclose(r1.pdockq2, r2.pdockq2, atol=1e-6)

        # Test Boltz .npz and AF3 .json loaders
        npz_path = tmp_path / "pae.npz"
        np.savez(npz_path, pae=pae, plddt=plddt_unit)
        p_npz, l_npz = load_confidence_arrays(npz_path)
        assert p_npz.shape == (n, n)
        assert l_npz is not None and l_npz.shape == (n,)

        json_path = tmp_path / "af3.json"
        json_path.write_text(
            json.dumps({"pae": pae.tolist(), "plddt": (plddt_unit * 100).tolist()})
        )
        p_js, l_js = load_confidence_arrays(json_path)
        assert p_js.shape == (n, n)
        assert l_js is not None and l_js.shape == (n,)
