"""Tests for local GPU DockingRefiner and symmetric homo-oligomer design."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from demotic.core import Pose
from demotic.design.docking import DockingRefiner
from demotic.design.symmetry import (
    SymmetricAlanineScanner,
    SymmetricMutateMover,
    SymmetrySpec,
)

FIXTURES = Path(__file__).parent / "fixtures"


class TestDockingRefiner:
    def test_local_docking_refinement_on_1brs(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        brs = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device=dev)

        refiner = DockingRefiner(
            "A_D",
            n_decoys=2,
            init_translation_std=0.5,
            init_rotation_deg=3.0,
            mc_steps=2,
            min_max_iter=30,
            seed=42,
        )
        res = refiner.run(brs)
        assert len(res.decoys) == 2
        assert res.decoys[0].dG_separated <= res.decoys[1].dG_separated
        assert res.best.dG_separated < -10.0
        assert res.best.sc_value > 0.50
        assert res.best.dockq_to_ref > 0.45
        assert res.best.irmsd_to_ref < 3.0


class TestSymmetricDesign:
    def test_1hsg_hiv_protease_homodimer_tied_mutations_and_alanine_scan(self):
        """1HSG chains A and B form a canonical C2 homodimer (99 aa per subunit)."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dimer = Pose.from_file(FIXTURES / "1HSG.cif", chains=["A", "B"], device=dev)
        sym = SymmetrySpec.from_pose(dimer, chains=["A", "B"])
        assert sym.n_subunits == 2
        assert sym.subunit_length == 99

        # Tied mutation at catalytic Asp25 (0-based index 24) -> ASN on BOTH subunits simultaneously
        assert dimer.sequence("A")[24] == "D"
        assert dimer.sequence("B")[24] == "D"
        mut_dimer = SymmetricMutateMover(sym, 24, "N", repack_radius=5.0, seed=42).apply(dimer)
        assert mut_dimer.sequence("A")[24] == "N"
        assert mut_dimer.sequence("B")[24] == "N"
        assert mut_dimer.sequence("A") == mut_dimer.sequence("B")
        # Original pose immutable
        assert dimer.sequence("A")[24] == "D"

        # Batched GPU symmetric alanine scan:
        # Index 50 is flap Gly51 (skipped by default), while 4 (L5), 24 (D25), 49 (I50), 95 (T96) are scanned.
        assert dimer.sequence("A")[50] == "G"
        scan = SymmetricAlanineScanner(
            sym,
            subunit_positions=[4, 24, 49, 50, 95],
            n_replicates=2,
            seed=42,
        ).scan(dimer)
        assert len(scan) == 4
        assert all(r.n_subunits == 2 and len(r.pdb_labels) == 2 for r in scan)
        assert all(r.subunit_position != 50 for r in scan)
        # Dimer-interface core Leu5 -> Ala must be strongly destabilizing
        by_pos = {r.subunit_position: r for r in scan}
        assert by_pos[4].ddg_total_mean > 5.0

    def test_asymmetric_chains_fail_loud(self):
        ptc = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        with pytest.raises(ValueError, match="equal polymer lengths"):
            SymmetrySpec.from_pose(ptc, chains=["E", "I"])
