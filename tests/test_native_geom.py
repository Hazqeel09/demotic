"""Tests for Demotic C++17+OpenMP native geometry kernels (Connolly SC, multi-probe SASA, clashscore)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from demotic.core import load_atom_array
from demotic.native import (
    assign_connolly_sc_radii,
    compute_connolly_sc,
    compute_multiprobe_sasa_fractions,
    compute_native_clashscore,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _heavy_partner_arrays(pdb_path: Path, chain_a: str, chain_b: str):
    arr = load_atom_array(pdb_path, chains=[chain_a, chain_b], remove_hydrogens=True)
    radii = assign_connolly_sc_radii(arr.res_name, arr.atom_name, arr.element)
    mol_ids = np.where(arr.chain_id == chain_a, 0, 1).astype(np.int32)
    return arr.coord.astype(np.float64), radii, mol_ids


class TestConnollyShapeComplementarity:
    def test_2ptc_trypsin_bpti_matches_lawrence_colman_1993(self):
        """Lawrence & Colman (1993) Table 1 benchmark: 2PTC (E vs I) has Sc ~ 0.70-0.76."""
        coords, radii, mol_ids = _heavy_partner_arrays(FIXTURES / "2PTC.pdb", "E", "I")
        t0 = time.perf_counter()
        res = compute_connolly_sc(coords, radii, mol_ids)
        elapsed = time.perf_counter() - t0

        assert 0.65 <= res.sc <= 0.80, f"Unexpected 2PTC Sc={res.sc:.4f} (expected ~0.70-0.76)"
        assert 0.40 <= res.median_distance <= 1.10
        assert res.trimmed_area > 500.0
        assert res.n_trimmed_a > 1000 and res.n_trimmed_b > 1000
        assert elapsed < 5.0, f"Native Connolly SC too slow: {elapsed:.2f}s"

    def test_1brs_barnase_barstar_high_sc(self):
        """Barnase-Barstar (1BRS chains A vs D) is a classic tight complex (Sc ~ 0.65-0.76)."""
        coords, radii, mol_ids = _heavy_partner_arrays(FIXTURES / "1BRS.pdb", "A", "D")
        res = compute_connolly_sc(coords, radii, mol_ids)
        assert 0.60 <= res.sc <= 0.80, f"Unexpected 1BRS Sc={res.sc:.4f}"
        assert res.trimmed_area > 500.0

    def test_symmetry_and_se3_invariance(self):
        coords, radii, mol_ids = _heavy_partner_arrays(FIXTURES / "2PTC.pdb", "E", "I")
        res1 = compute_connolly_sc(coords, radii, mol_ids)
        # Swap partner IDs: Sc must be symmetric
        res_swap = compute_connolly_sc(coords, radii, 1 - mol_ids)
        assert np.isclose(res1.sc, res_swap.sc, atol=1e-4)
        assert np.isclose(res1.sc_ab, res_swap.sc_ba, atol=1e-4)

        # Random rigid rotation + translation
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        t = np.array([17.3, -42.1, 8.9])
        coords_rot = coords @ q.T + t
        res_rot = compute_connolly_sc(coords_rot, radii, mol_ids)
        # Discretization grid on sphere axes is slightly orientation-dependent (~0.01)
        assert abs(res1.sc - res_rot.sc) < 0.02

    def test_separated_partners_collapse_sc(self):
        coords, radii, mol_ids = _heavy_partner_arrays(FIXTURES / "2PTC.pdb", "E", "I")
        coords_far = coords.copy()
        coords_far[mol_ids == 1] += np.array([50.0, 0.0, 0.0])
        res = compute_connolly_sc(coords_far, radii, mol_ids)
        assert res.sc == 0.0
        assert res.trimmed_area == 0.0

    def test_coincident_atoms_fail_loud(self):
        coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.5, 0.0, 0.0]], dtype=np.float64)
        radii = np.array([1.7, 1.7, 1.7], dtype=np.float64)
        mol_ids = np.array([0, 0, 1], dtype=np.int32)
        with pytest.raises(ValueError, match="Coincident"):
            compute_connolly_sc(coords, radii, mol_ids)


class TestMultiProbeSASAAndClash:
    def test_multiprobe_sasa_monotonicity_and_expansion(self):
        arr = load_atom_array(FIXTURES / "1UBQ.pdb", remove_hydrogens=True)
        radii = assign_connolly_sc_radii(arr.res_name, arr.atom_name, arr.element)
        probes = np.array([0.1, 0.5, 1.0, 1.4, 2.5], dtype=np.float64)

        frac_native = compute_multiprobe_sasa_fractions(arr.coord, radii, probes, n_sphere_pts=162)
        assert frac_native.shape == (len(arr), len(probes))
        assert np.all((frac_native >= 0.0) & (frac_native <= 1.0))

        # Mean accessible fraction must strictly decrease as probe radius increases
        means = frac_native.mean(axis=0)
        assert np.all(np.diff(means) <= 0.01)

        # Expanding the protein radially by 25% creates internal voids -> higher small-probe exposure
        center = arr.coord.mean(axis=0)
        expanded = center + 1.25 * (arr.coord - center)
        frac_expanded = compute_multiprobe_sasa_fractions(expanded, radii, probes, n_sphere_pts=162)
        assert frac_expanded[:, 1].mean() > frac_native[:, 1].mean() + 0.10

    def test_native_clashscore_synthetic_and_hbond_allowance(self):
        # Two non-bonded carbons overlapping by 0.8 A -> serious clash
        coords = np.array([[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]], dtype=np.float64)
        radii = np.array(
            [1.70, 1.70], dtype=np.float64
        )  # sum = 3.4, dist = 2.6, overlap = 0.8 >= 0.4
        is_ph = np.array([0, 0], dtype=np.uint8)
        is_acc = np.array([0, 0], dtype=np.uint8)
        indptr = np.array([0, 0, 0], dtype=np.int32)
        indices = np.array([], dtype=np.int32)

        res = compute_native_clashscore(coords, radii, is_ph, is_acc, indptr, indices)
        assert res.n_clashes == 1
        assert np.isclose(res.max_overlap, 0.8, atol=1e-6)
        assert np.isclose(res.clashscore, 500.0, atol=1e-6)

        # Same distance for polar H (1.00) + O acceptor (1.40) at 1.9 A (overlap 0.50 < 0.4 + 0.6 = 1.0) -> NOT a clash!
        coords_hb = np.array([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=np.float64)
        radii_hb = np.array([1.00, 1.40], dtype=np.float64)
        is_ph_hb = np.array([1, 0], dtype=np.uint8)
        is_acc_hb = np.array([0, 1], dtype=np.uint8)
        res_hb = compute_native_clashscore(
            coords_hb, radii_hb, is_ph_hb, is_acc_hb, indptr, indices
        )
        assert res_hb.n_clashes == 0

        # Excluded covalently bonded pair must not be reported as clash
        indptr_ex = np.array([0, 1, 2], dtype=np.int32)
        indices_ex = np.array([1, 0], dtype=np.int32)
        res_ex = compute_native_clashscore(coords, radii, is_ph, is_acc, indptr_ex, indices_ex)
        assert res_ex.n_clashes == 0
