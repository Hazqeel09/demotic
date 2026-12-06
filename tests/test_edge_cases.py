"""Adversarial edge-case, invariance, determinism, and immutability tests across all of Demotic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"


class TestAdversarialEdgeCases:
    def test_interface_spec_validation_fails_loud(self):
        ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        with pytest.raises(ValueError, match="_"):
            dm.InterfaceAnalyzer("EI").analyze(ptc)
        with pytest.raises(ValueError, match="disjoint"):
            dm.InterfaceAnalyzer("E_E").analyze(ptc)
        with pytest.raises(ValueError, match="not found"):
            dm.InterfaceAnalyzer("E_Z").analyze(ptc)

    def test_multichain_spectator_and_grouped_partners_1brs(self):
        """Load 3 chains (A, B, D) from 1BRS and analyze A_D (spectator B ignored) and AB_D (grouped)."""
        brs3 = dm.Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "B", "D"], device="cpu")
        assert brs3.chains == ["A", "B", "D"]

        rep_ad = dm.InterfaceAnalyzer("A_D", pack_separated=False, compute_sc=True).analyze(brs3)
        assert rep_ad.partner_a == ("A",)
        assert rep_ad.partner_b == ("D",)
        assert rep_ad.dSASA_int > 1000.0
        assert 0.60 <= rep_ad.sc_value <= 0.80

        rep_abd = dm.InterfaceAnalyzer("AB_D", pack_separated=False, compute_sc=True).analyze(brs3)
        assert rep_abd.partner_a == ("A", "B")
        assert rep_abd.partner_b == ("D",)
        assert rep_abd.dSASA_int >= rep_ad.dSASA_int - 5.0

    def test_insertion_code_mutation_and_scanning_on_2ptc(self):
        ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        ins_res = [r for r in ptc.residues if r.ins_code]
        target = ins_res[0]
        assert target.pdb_label.endswith(target.ins_code)

        # Mutate insertion-code residue by PDB label
        new_aa = "A" if target.aa1 != "A" else "V"
        mut = dm.MutateResidueMover(target.pdb_label, new_aa, seed=42).apply(ptc)
        assert mut.residues[target.index].aa1 == new_aa
        assert ptc.residues[target.index].aa1 == target.aa1  # immutable input!

        # Scan insertion-code residue in AlanineScanner
        res = dm.AlanineScanner(
            interface="E_I",
            selector=dm.ResidueIndexSelector([target.pdb_label]),
            skip_gly_pro_ala=False,
            n_replicates=2,
            seed=42,
        ).scan(ptc)
        if target.aa1 != "A":
            assert len(res) == 1
            assert res[0].pdb_label == target.pdb_label

    def test_negative_indexing_and_empty_selectors(self):
        pep = dm.Pose.from_sequence("ACDEFGH", device="cpu")
        last_sel = dm.ResidueIndexSelector([-1])
        assert last_sel.indices(pep) == [6]

        mut_last = dm.MutateResidueMover(-1, "W", seed=42).apply(pep)
        assert mut_last.sequence("A") == "ACDEFGW"

        # Empty selector must be handled cleanly (no-op, no crash)
        empty = dm.NoneSelector()
        assert empty.count(pep) == 0
        out_opt = dm.DifferentiableOptimizeMover(
            mobile_selector=empty, optimizer="adam", steps=5
        ).apply(pep)
        assert torch.allclose(out_opt.coords, pep.coords, atol=1e-6)
        out_rb = dm.RigidBodyPerturbMover(selector=empty, seed=42).apply(pep)
        assert torch.allclose(out_rb.coords, pep.coords, atol=1e-6)
        assert dm.AlanineScanner(selector=empty, mode="stability").scan(pep) == []

    def test_poly_glycine_and_poly_proline_edge_cases(self):
        gly5 = dm.Pose.from_sequence("GGGGG", device="cpu")
        pro5 = dm.Pose.from_sequence("PPPPP", device="cpu")
        sfxn = dm.get_fa_scorefxn(device="cpu")

        for p in (gly5, pro5):
            assert np.isfinite(sfxn.score(p))
            q = dm.validate_structure(p)
            assert np.isfinite(q.clashscore)
            assert np.isfinite(dm.compute_sasa(p).total)
            assert 0.0 <= dm.compute_void_packing_score(p).packstat <= 1.0
            buns = dm.find_buried_unsatisfied_hbonds(p)
            assert buns.n_unsat >= 0

    def test_se3_rigid_body_invariance_across_all_biophysical_evaluators(self):
        """Every physical evaluator must be strictly invariant under 3D rigid rotation + translation."""
        ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        rng = np.random.default_rng(999)
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        rot_t = torch.as_tensor(q_mat, dtype=ubq.coords.dtype)
        shift_t = torch.tensor([-31.4, 52.8, 19.2], dtype=ubq.coords.dtype)
        ubq_rot = ubq.with_coords(ubq.coords @ rot_t.T + shift_t)

        sfxn = dm.get_fa_scorefxn(device="cpu")
        assert np.isclose(sfxn.score(ubq), sfxn.score(ubq_rot), atol=1e-2)

        sasa1 = dm.compute_sasa(ubq)
        sasa2 = dm.compute_sasa(ubq_rot)
        assert np.isclose(sasa1.total, sasa2.total, rtol=1e-2)

        cl1 = dm.compute_clashscore(ubq)
        cl2 = dm.compute_clashscore(ubq_rot)
        assert cl1.n_clashes == cl2.n_clashes

        hb1 = dm.find_hbonds(ubq)
        hb2 = dm.find_hbonds(ubq_rot)
        assert len(hb1) == len(hb2)

        rama1 = dm.compute_ramachandran(ubq)
        rama2 = dm.compute_ramachandran(ubq_rot)
        assert np.isclose(rama1.favored_pct, rama2.favored_pct, atol=1e-6)

        ps1 = dm.compute_void_packing_score(ubq)
        ps2 = dm.compute_void_packing_score(ubq_rot)
        assert abs(ps1.packstat - ps2.packstat) < 0.02

    def test_determinism_and_mover_immutability(self):
        pep = dm.Pose.from_sequence("ACDEFGHIK", device="cpu")
        orig_coords = pep.coords.detach().clone()
        orig_seq = pep.sequence()
        sfxn = dm.get_fa_scorefxn(device="cpu")

        p1 = dm.PackRotamersMover(sfxn, seed=1337).apply(pep)
        p2 = dm.PackRotamersMover(sfxn, seed=1337).apply(pep)
        assert np.isclose(sfxn.score(p1), sfxn.score(p2), atol=1e-4)

        # Input pose must never be mutated
        assert torch.allclose(pep.coords, orig_coords)
        assert pep.sequence() == orig_seq

        # All-heavy-atom RMSD & lDDT (atom_names=None)
        assert dm.compute_rmsd(pep, pep, atom_names=None) < 1e-6
        lddt_all, _ = dm.compute_lddt(pep, pep, atom_names=None)
        assert lddt_all > 0.9999
