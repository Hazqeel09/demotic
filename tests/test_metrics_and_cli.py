"""Tests for structural quality metrics (clashscore, Ramachandran, RMSD, TM-score, lDDT, DockQ v2) and CLI."""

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


class TestStructuralMetrics:
    def test_clashscore_and_ramachandran_on_relaxed_1ubq(self):
        ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        q_raw = dm.validate_structure(ubq)
        # 1UBQ is a 1.8 A high-resolution crystal structure -> >90% Rama favored, 0 cis non-Pro
        assert q_raw.rama_favored_pct >= 90.0
        assert q_raw.rama_outlier_pct <= 5.0
        assert q_raw.n_cis_nonpro == 0
        assert q_raw.helix_pct >= 10.0 and q_raw.sheet_pct >= 20.0

        # FastRelax should drive all-atom clashscore very low (< 5 clashes / 1000 atoms)
        relaxed = dm.FastRelaxMover(num_repeats=1, constrain_ca=True).apply(ubq)
        clash_rel = dm.compute_clashscore(relaxed)
        assert clash_rel.clashscore < 8.0

        # Deliberately compressing all coordinates by 0.7x creates severe clashes
        center = relaxed.coords.mean(dim=0, keepdim=True)
        crushed = relaxed.with_coords(center + 0.7 * (relaxed.coords - center))
        clash_crushed = dm.compute_clashscore(crushed)
        assert clash_crushed.clashscore > 100.0
        assert clash_crushed.max_overlap > 0.6

    def test_rmsd_tm_score_lddt_invariance_and_perturbation(self):
        ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")

        # Rigid body rotation + translation -> RMSD = 0, TM-score = 1, lDDT = 1
        rng = np.random.default_rng(123)
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        rot_t = torch.as_tensor(q_mat, dtype=ubq.coords.dtype)
        shift_t = torch.tensor([25.0, -14.0, 9.0], dtype=ubq.coords.dtype)
        moved = ubq.with_coords(ubq.coords @ rot_t.T + shift_t)

        assert dm.compute_rmsd(moved, ubq, superimpose=True) < 1e-4
        assert dm.compute_rmsd(moved, ubq, superimpose=False) > 20.0
        assert dm.compute_tm_score(moved, ubq) > 0.9999
        lddt_same, per_atom = dm.compute_lddt(moved, ubq)
        assert lddt_same > 0.9999
        assert len(per_atom) == ubq.n_residues

        # Moderate Gaussian coordinate noise (~1.5 A) -> RMSD ~ 1.5-2.5, TM < 1, lDDT < 1
        noise = torch.as_tensor(rng.normal(0.0, 1.5, size=ubq.coords.shape), dtype=ubq.coords.dtype)
        noisy = ubq.with_coords(ubq.coords + noise)
        rmsd_noisy = dm.compute_rmsd(noisy, ubq)
        tm_noisy = dm.compute_tm_score(noisy, ubq)
        lddt_noisy, _ = dm.compute_lddt(noisy, ubq)
        assert 1.5 <= rmsd_noisy <= 3.5
        assert 0.50 <= tm_noisy <= 0.95
        assert 0.25 <= lddt_noisy <= 0.90

    def test_dockq_v2_exact_capri_tiers(self):
        native = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")

        # 1. Exact self-comparison -> DockQ = 1.0 (High)
        dq_self = dm.compute_dockq(native, native, "E_I")
        assert np.isclose(dq_self.dockq, 1.0, atol=1e-5)
        assert dq_self.capri_class == "High"
        assert dq_self.fnat == 1.0
        assert dq_self.irmsd < 1e-5
        assert dq_self.lrmsd < 1e-5

        # 2. Small shift (2.0 A on chain I) -> intermediate DockQ
        sel_i = dm.ChainSelector("I")
        shifted_small = dm.TranslateMover([2.0, 0.0, 0.0], selector=sel_i).apply(native)
        dq_mid = dm.compute_dockq(shifted_small, native, "E_I")
        assert 0.30 <= dq_mid.dockq <= 0.85
        assert np.isclose(dq_mid.lrmsd, 2.0, atol=0.1)

        # 3. Large shift (30.0 A on chain I) -> Incorrect (DockQ < 0.23, fnat = 0)
        shifted_far = dm.TranslateMover([30.0, 0.0, 0.0], selector=sel_i).apply(native)
        dq_bad = dm.compute_dockq(shifted_far, native, "E_I")
        assert dq_bad.fnat == 0.0
        assert dq_bad.capri_class == "Incorrect"
        assert dq_bad.dockq < 0.23


class TestCLI:
    def test_cli_info_score_validate_and_dockq(self):
        res_info = runner.invoke(app, ["info"])
        assert res_info.exit_code == 0
        assert "Demotic" in res_info.stdout

        res_score = runner.invoke(
            app, ["score", str(FIXTURES / "1UBQ.pdb"), "--device", "cpu", "--json"]
        )
        assert res_score.exit_code == 0
        payload = json.loads(res_score.stdout)
        assert payload["n_residues"] == 76
        assert "total" in payload["beta2016"]

        res_val = runner.invoke(app, ["validate", str(FIXTURES / "1UBQ.pdb"), "--json"])
        assert res_val.exit_code == 0
        q = json.loads(res_val.stdout)
        assert q["rama_favored_pct"] >= 90.0

        res_dq = runner.invoke(
            app,
            [
                "dockq",
                str(FIXTURES / "2PTC.pdb"),
                str(FIXTURES / "2PTC.pdb"),
                "-i",
                "E_I",
                "--json",
            ],
        )
        assert res_dq.exit_code == 0
        dq = json.loads(res_dq.stdout)
        assert dq["capri_class"] == "High"
        assert abs(dq["dockq"] - 1.0) < 1e-4

        res_dev = runner.invoke(app, ["developability", str(FIXTURES / "1UBQ.pdb"), "--json"])
        assert res_dev.exit_code == 0
        dev_d = json.loads(res_dev.stdout)
        assert 6.0 <= dev_d["isoelectric_point"] <= 7.5
        assert dev_d["sap_positive_sum_5a"] > 0.0

        res_lig = runner.invoke(
            app, ["ligand", str(FIXTURES / "1STP.cif"), "--no-strain", "--device", "cpu", "--json"]
        )
        assert res_lig.exit_code == 0
        lig_d = json.loads(res_lig.stdout)
        assert lig_d["ligand_resname"] == "BTN"
        assert lig_d["sc_value"] > 0.65
