"""Comprehensive tests for ResidueSelectors and all Movers (packing, mutations, FastRelax, OpenMM, Autograd, MC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from demotic.core import Pose, PoseBatch
from demotic.movers import (
    AlignMover,
    CartesianMinMover,
    DifferentiableOptimizeMover,
    FastRelaxMover,
    KinematicMinMover,
    MonteCarloMover,
    MutateResidueMover,
    MutateSequenceMover,
    OpenMMRelaxMover,
    PackRotamersMover,
    RigidBodyPerturbMover,
    TaskSpec,
    TranslateMover,
)
from demotic.scoring import HarmonicCoordinateRestraint, ScoreFunction
from demotic.selectors import (
    AllSelector,
    BuriedSelector,
    ChainSelector,
    InterfaceSelector,
    NeighborhoodSelector,
    ResidueIndexSelector,
    ResidueNameSelector,
    SecondaryStructureSelector,
    SurfaceSelector,
)

FIXTURES = Path(__file__).parent / "fixtures"


class TestSelectors:
    def test_boolean_algebra_and_interface_selectors(self):
        pose = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        sel_e = ChainSelector("E")
        sel_i = ChainSelector("I")
        assert sel_e.count(pose) == 223
        assert sel_i.count(pose) == 58
        assert (sel_e | sel_i).count(pose) == 281
        assert (sel_e & sel_i).count(pose) == 0
        assert (~sel_e).count(pose) == 58
        assert (AllSelector() - sel_i).count(pose) == 223

        iface = InterfaceSelector("E", "I", cutoff=8.0)
        iface_e = InterfaceSelector("E", "I", cutoff=8.0, side="a")
        iface_i = InterfaceSelector("E", "I", cutoff=8.0, side="b")
        assert iface.count(pose) > 30
        assert iface.count(pose) == iface_e.count(pose) + iface_i.count(pose)
        assert (iface_e & sel_i).count(pose) == 0

        # Neighborhood around BPTI active-site Lys15 (chain I res 15)
        k15 = ResidueIndexSelector(["I:15"])
        assert k15.count(pose) == 1
        nbr = NeighborhoodSelector(k15, radius=6.0, include_focus=False)
        assert nbr.count(pose) >= 5
        assert not (nbr & k15).apply(pose).any()

    def test_residue_name_burial_and_ss_selectors(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        lys_sel = ResidueNameSelector("K")
        assert lys_sel.count(pose) == pose.sequence("A").count("K")

        buried = BuriedSelector(sasa_cutoff=20.0)
        surface = SurfaceSelector(sasa_cutoff=20.0)
        assert buried.count(pose) + surface.count(pose) == pose.n_residues
        assert buried.count(pose) > 10 and surface.count(pose) > 30

        helix = SecondaryStructureSelector("H")
        sheet = SecondaryStructureSelector("E")
        # Ubiquitin has well-known alpha-helix (~12 aa) and beta-sheet (~24 aa)
        assert helix.count(pose) >= 8
        assert sheet.count(pose) >= 15


class TestMovers:
    def test_mutate_residue_and_sequence(self):
        pose = Pose.from_sequence("ACDEFGH", device="cpu")
        mut = MutateResidueMover(2, "W", repack_radius=5.0, seed=42).apply(pose)
        assert mut.sequence("A") == "ACWEFGH"
        assert pose.sequence("A") == "ACDEFGH"  # original unchanged

        # Mutate by PDB label
        mut2 = MutateResidueMover("A:1", "L", seed=42).apply(pose)
        assert mut2.sequence("A") == "LCDEFGH"

        # Thread complete sequence
        threaded = MutateSequenceMover("AAAAAAA", seed=42).apply(pose)
        assert threaded.sequence("A") == "AAAAAAA"

    def test_pack_rotamers_and_fixed_backbone_design(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        sfxn = ScoreFunction.beta2016(device="cpu")
        e_before = sfxn.score(pose)

        packed = PackRotamersMover(sfxn, seed=42).apply(pose)
        e_after = sfxn.score(packed)
        assert packed.sequence() == pose.sequence()
        assert (
            e_after <= e_before + 1.0
        )  # with IncludeCurrentSampler, should never worsen significantly

        # Design 2 residues restricted to {ALA, VAL}
        design_task = TaskSpec(
            repack_only=False,
            design_selector=ResidueIndexSelector([0, 1]),
            fixed_selector=~ResidueIndexSelector([0, 1]),
            allowed_aas={0: ["A", "V"], 1: ["A", "V"]},
        )
        designed = PackRotamersMover(sfxn, task_spec=design_task, seed=42).apply(pose)
        assert designed.sequence("A")[0] in {"A", "V"}
        assert designed.sequence("A")[1] in {"A", "V"}
        assert designed.sequence("A")[2:] == pose.sequence("A")[2:]

    def test_cartesian_and_kinematic_minimization_lower_energy(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        sfxn = ScoreFunction.beta2016(device="cpu")
        e0 = sfxn.score(pose)

        cart = CartesianMinMover(sfxn, max_iter=100).apply(pose)
        assert sfxn.score(cart) < e0 - 50.0

        kin = KinematicMinMover(sfxn, bb=True, chi=True, max_iter=80).apply(pose)
        assert sfxn.score(kin) < e0 - 10.0

    def test_fast_relax_single_and_batched_gpu_or_cpu(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device=dev)
        sfxn = ScoreFunction.beta2016(device=dev)
        e0 = sfxn.score(pose)

        relaxed = FastRelaxMover(sfxn, num_repeats=1, cartesian=True, constrain_ca=True).apply(pose)
        e_rel = sfxn.score(relaxed)
        # Relaxed Ubiquitin energy drops dramatically below raw unrelaxed crystal score
        assert e_rel < e0 - 100.0
        assert e_rel < -100.0

        # Batched FastRelax on 2 copies simultaneously
        batch = PoseBatch.repeat(pose, 2)
        rel_batch = FastRelaxMover(sfxn, num_repeats=1, cartesian=True).apply_batch(batch)
        scores = sfxn.score_batch(rel_batch)
        assert len(scores) == 2
        assert np.all(scores < -100.0)

    def test_differentiable_autograd_optimizer_with_mobile_mask_and_restraint(self):
        pose = Pose.from_sequence("ACDEFGH", device="cpu")
        sfxn = ScoreFunction.beta2016(device="cpu")
        e0 = sfxn.score(pose)

        mobile = ResidueIndexSelector([2, 3, 4])
        restraint = HarmonicCoordinateRestraint([0, 1], pose.coords[:2], k=5.0)
        opt = DifferentiableOptimizeMover(
            sfxn,
            restraint=restraint,
            mobile_selector=mobile,
            optimizer="adam",
            steps=25,
            lr=0.02,
        )
        out = opt.apply(pose)
        assert len(opt.last_trajectory) == 25
        assert sfxn.score(out) < e0
        # Frozen residue 0 atoms must NOT move
        assert torch.allclose(pose.coords[:4], out.coords[:4], atol=1e-6)

    def test_openmm_relax_mover_lowers_energy_and_keeps_backbone_close(self):
        pose = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        mover = OpenMMRelaxMover(
            solvent="gbn2",
            max_iterations=250,
            restraint_k_kcal_mol_a2=10.0,
            restraint_atoms="ca",
            platform="CPU",
        )
        relaxed = mover.apply(pose)
        assert relaxed.n_residues == pose.n_residues
        assert "openmm_kcal_mol" in relaxed.scores
        assert relaxed.scores["openmm_kcal_mol"] < -1500.0

        # CA coordinates stayed tethered near starting crystal structure (< 0.5 A RMSD)
        ca_before = pose.to_atom_array()
        ca_after = relaxed.to_atom_array()
        c0 = ca_before[ca_before.atom_name == "CA"].coord
        c1 = ca_after[ca_after.atom_name == "CA"].coord
        rmsd = float(np.sqrt(np.mean(np.sum((c0 - c1) ** 2, axis=1))))
        assert rmsd < 0.5

    def test_geometry_movers_and_sequence_pipeline_and_monte_carlo(self):
        pose = Pose.from_sequence("ACDEFGH", device="cpu")
        shifted = TranslateMover([10.0, -5.0, 3.0]).apply(pose)
        assert np.allclose(
            (shifted.coords - pose.coords).mean(dim=0).numpy(),
            [10.0, -5.0, 3.0],
            atol=1e-4,
        )

        # AlignMover recovers original pose to ~0 RMSD
        aligned = AlignMover(pose).apply(shifted)
        assert torch.allclose(aligned.coords, pose.coords, atol=1e-3)

        # Pipeline composition operator (>>) + MonteCarloMover
        sfxn = ScoreFunction.beta2016(device="cpu")
        perturb = RigidBodyPerturbMover(translation_std=0.2, rotation_deg=2.0, seed=7)
        pipe = perturb >> CartesianMinMover(sfxn, max_iter=20)
        mc = MonteCarloMover(pipe, sfxn, n_steps=3, temperature=1.0, seed=42)
        best = mc.apply(pose)
        assert len(mc.last_history) == 3
        assert sfxn.score(best) <= sfxn.score(pose) + 1e-3
