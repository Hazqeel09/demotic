"""Tests for dual-physics scoring (tmol beta2016 + OpenMM AMBER/GBn2) and differentiable restraints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from demotic.core import Pose, PoseBatch
from demotic.scoring import (
    DihedralRestraint,
    FlatBottomDistanceRestraint,
    HarmonicCoordinateRestraint,
    HarmonicDistanceRestraint,
    OpenMMScoreFunction,
    RestraintSet,
    ScoreFunction,
    get_fa_scorefxn,
)

FIXTURES = Path(__file__).parent / "fixtures"


class TestTmolScoreFunction:
    def test_score_breakdown_sums_to_total_and_residue_sum_matches(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        sfxn = get_fa_scorefxn(device="cpu")

        total = sfxn.score(pose)
        bd = sfxn.score_breakdown(pose)
        assert np.isclose(total, bd.total, atol=1e-3)
        assert np.isclose(sum(bd.terms.values()), bd.total, atol=1e-3)
        assert "fa_ljatr" in bd.terms and "hbond" in bd.terms and "dunbrack_rot" in bd.terms

        # Residue energies must sum accurately to total pose score
        res_e = sfxn.residue_energies(pose)
        assert res_e.shape == (pose.n_residues,)
        assert np.isclose(res_e.sum(), total, atol=1e-2)

        # Pair matrix must be symmetric
        pair_e = sfxn.residue_pair_energies(pose)
        assert pair_e.shape == (pose.n_residues, pose.n_residues)
        assert np.allclose(pair_e, pair_e.T, atol=1e-5)

    def test_weight_editing_and_aliases_do_not_leak_globally(self):
        pose = Pose.from_sequence("ACDEFGH", device="cpu")
        s1 = ScoreFunction.beta2016(device="cpu")
        s2 = ScoreFunction.beta2016(device="cpu")

        e1_before = s1.score(pose)
        s1.set_weight("fa_rep", 0.0)
        assert s1.get_weight("fa_ljrep") == 0.0
        assert s2.get_weight("fa_ljrep") > 0.5  # s2 untouched!
        assert s1.score(pose) != e1_before

    def test_unknown_score_term_fails_loud(self):
        sfxn = ScoreFunction.beta2016(device="cpu")
        with pytest.raises(KeyError, match="Unknown score term"):
            sfxn.set_weight("not_a_real_term", 1.0)

    def test_batched_scoring_matches_individual(self):
        p1 = Pose.from_sequence("ACDEFGH", device="cpu", name="p1")
        p2 = Pose.from_sequence("IKLMNPQRST", device="cpu", name="p2")
        batch = PoseBatch.from_poses([p1, p2], device="cpu")
        sfxn = ScoreFunction.beta2016(device="cpu")

        batch_scores = sfxn.score_batch(batch)
        assert np.isclose(batch_scores[0], sfxn.score(p1), atol=1e-3)
        assert np.isclose(batch_scores[1], sfxn.score(p2), atol=1e-3)

        bds = sfxn.score_batch_breakdown(batch)
        assert len(bds) == 2
        assert np.isclose(bds[0].total, batch_scores[0], atol=1e-3)

    def test_autograd_gradient_matches_central_finite_difference(self):
        """Verify PyTorch autograd gradients against numerical central finite differences."""
        pose = Pose.from_sequence("ACDEF", device="cpu")
        sfxn = ScoreFunction.beta2016(device="cpu")
        restraint = RestraintSet(
            [
                HarmonicCoordinateRestraint([0, 1, 2], pose.coords[:3] + 0.5, k=2.0),
                HarmonicDistanceRestraint(0, 10, target_distance=5.0, k=3.0),
                FlatBottomDistanceRestraint(0, 15, lower=2.0, upper=4.0, k=2.0),
                DihedralRestraint(0, 1, 2, 3, target_rad=1.0, k=1.5),
            ]
        )

        _, grad = sfxn.score_and_grad(pose, restraint=restraint)
        assert grad.shape == pose.coords.shape
        assert torch.all(torch.isfinite(grad))

        mod = sfxn.differentiable_module(pose, restraint=restraint)
        eps = 1e-3
        # Check several coordinates (atom 0 x/y/z and atom 10 x)
        for atom_idx, dim in [(0, 0), (0, 1), (1, 2), (10, 0)]:
            c_plus = pose.coords_batched.detach().clone()
            c_minus = pose.coords_batched.detach().clone()
            c_plus[0, atom_idx, dim] += eps
            c_minus[0, atom_idx, dim] -= eps
            with torch.no_grad():
                num_grad = float((mod(c_plus) - mod(c_minus)).item()) / (2.0 * eps)
            ana_grad = float(grad[atom_idx, dim].item())
            assert np.isclose(ana_grad, num_grad, rtol=2e-2, atol=5e-2), (
                f"Grad mismatch at ({atom_idx}, {dim}): ana={ana_grad}, num={num_grad}"
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_scoring_matches_cpu(self):
        p_cpu = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        p_gpu = p_cpu.to("cuda")
        s_cpu = ScoreFunction.beta2016(device="cpu")
        s_gpu = ScoreFunction.beta2016(device="cuda")
        assert np.isclose(s_cpu.score(p_cpu), s_gpu.score(p_gpu), atol=1e-1)


class TestOpenMMScoreFunction:
    def test_openmm_ff14sb_gbn2_energy_decomposition(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        omm = OpenMMScoreFunction(solvent="gbn2", platform="CPU")
        bd = omm.score_breakdown(pose)
        assert np.isfinite(bd.total_kcal_mol)
        assert np.isclose(
            bd.bonded_kcal_mol
            + bd.nonbonded_kcal_mol
            + bd.gb_solvation_kcal_mol
            + bd.restraint_kcal_mol,
            bd.total_kcal_mol,
            atol=1e-2,
        )
        # GBn2 solvation energy of a soluble folded protein (Ubiquitin) MUST be strongly negative
        assert bd.gb_solvation_kcal_mol < -500.0
