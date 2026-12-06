"""Structural validation & benchmarking metrics: MolProbity clashscore, Ramachandran, RMSD, TM-score, lDDT, DockQ v2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import biotite.structure as struc
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from demotic.analysis.interface import _parse_interface_spec
from demotic.core.evidence import DemoticReport, Evidence, evidence_from_method
from demotic.core.pose import Pose
from demotic.core.utils import parse_epitope_spec
from demotic.movers.geometry import kabsch_transform
from demotic.native import assign_molprobity_radii, compute_native_clashscore
from demotic.selectors.selectors import ChainSelector, ResidueSelector

CapriClass = Literal["Incorrect", "Acceptable", "Medium", "High"]
SiteClearanceVerdict = Literal["clear", "clash", "physically_impossible"]
GeometrySource = Literal["raw", "relaxed", "crystal"]

# Bondi (1964) / MolProbity heavy-atom van der Waals radii (Angstroms)
BONDI_VDW_RADII_A: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
}


@dataclass(frozen=True)
class ClashReport(DemoticReport):
    """MolProbity-style non-bonded steric clash report (Word et al. 1999; Williams et al. 2018)."""

    n_clashes: int
    clashscore: float
    max_overlap: float
    n_atoms: int
    worst_clashes: list[tuple[str, str, float]]  # (atom_i_desc, atom_j_desc, overlap_A)
    heavy_atoms_only: bool = False
    n_heavy_heavy_clashes: int = 0
    n_hydrogen_involved_clashes: int = 0

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["clashscore"] = round(self.clashscore, 3)
        d["max_overlap"] = round(self.max_overlap, 4)
        d["worst_clashes"] = [
            {"atom_i": a, "atom_j": b, "overlap_A": round(ov, 4)}
            for a, b, ov in self.worst_clashes[:20]
        ]
        return d


@dataclass(frozen=True)
class RamachandranReport(DemoticReport):
    """Backbone phi/psi/omega torsion validation report."""

    n_evaluated: int
    n_favored: int
    n_allowed: int
    n_outliers: int
    favored_pct: float
    allowed_pct: float
    outlier_pct: float
    n_cis_peptides: int
    n_cis_nonpro: int
    outlier_residues: list[str]
    phi_deg: np.ndarray
    psi_deg: np.ndarray
    omega_deg: np.ndarray

    @property
    def favored_evidence(self) -> Evidence[float]:
        """Typed epistemic evidence for Ramachandran favored percentage."""
        return evidence_from_method(
            float(self.favored_pct),
            "ramachandran_lovell_approx",
            unit="percent",
        )


@dataclass(frozen=True)
class DockQReport:
    """Exact Basu & Wallner (2016) / Mirabello & Wallner (2024) DockQ v2 interface accuracy."""

    dockq: float
    fnat: float
    irmsd: float
    lrmsd: float
    capri_class: CapriClass
    n_native_contacts: int
    n_recovered_contacts: int
    n_interface_backbone_atoms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "dockq": round(self.dockq, 4),
            "fnat": round(self.fnat, 4),
            "irmsd": round(self.irmsd, 4),
            "lrmsd": round(self.lrmsd, 4),
            "capri_class": self.capri_class,
            "n_native_contacts": self.n_native_contacts,
            "n_recovered_contacts": self.n_recovered_contacts,
            "n_interface_backbone_atoms": self.n_interface_backbone_atoms,
        }


@dataclass(frozen=True)
class QualityReport:
    """Consolidated structural quality report for a single Pose."""

    n_residues: int
    n_atoms: int
    clashscore: float
    n_clashes: int
    max_clash_overlap: float
    rama_favored_pct: float
    rama_allowed_pct: float
    rama_outlier_pct: float
    n_cis_nonpro: int
    helix_pct: float
    sheet_pct: float
    coil_pct: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_residues": self.n_residues,
            "n_atoms": self.n_atoms,
            "clashscore": self.clashscore,
            "n_clashes": self.n_clashes,
            "max_clash_overlap": self.max_clash_overlap,
            "rama_favored_pct": self.rama_favored_pct,
            "rama_allowed_pct": self.rama_allowed_pct,
            "rama_outlier_pct": self.rama_outlier_pct,
            "n_cis_nonpro": self.n_cis_nonpro,
            "helix_pct": self.helix_pct,
            "sheet_pct": self.sheet_pct,
            "coil_pct": self.coil_pct,
        }


_COVALENT_RADII_A: dict[str, float] = {
    "H": 0.31,
    "D": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "S": 1.05,
    "P": 1.07,
    "SE": 1.20,
    "F": 0.57,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
}


def _build_covalent_exclusion_csr(
    arr: struc.AtomArray,
    max_hops: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted CSR exclusion graph for all 1-2, 1-3, 1-4 covalent pairs (up to ``max_hops``).

    Vectorized via ``cKDTree.query_pairs`` + sparse CSR adjacency powers ``A + A^2 + ... + A^k``,
    eliminating Python per-atom BFS overhead while remaining bit-identical to explicit BFS.
    Also returns ``is_polar_h`` boolean mask identifying hydrogens covalently bonded to N, O, or S.
    """
    n = len(arr)
    if n == 0:
        return np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=bool)
    coords = np.asarray(arr.coord, dtype=np.float64)
    elems_list = [str(e).strip().upper() for e in arr.element]
    radii = np.fromiter(
        (_COVALENT_RADII_A.get(e, 0.80) for e in elems_list), dtype=np.float64, count=n
    )
    is_h = np.fromiter((e in {"H", "D"} for e in elems_list), dtype=bool, count=n)
    is_nos = np.fromiter((e in {"N", "O", "S"} for e in elems_list), dtype=bool, count=n)

    search_r = max(2.60, float(np.max(radii) * 2.0 + 0.45))
    pairs = cKDTree(coords).query_pairs(r=search_r, output_type="ndarray")
    is_polar_h = np.zeros(n, dtype=bool)
    if len(pairs) == 0:
        return np.zeros(n + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), is_polar_h

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]
    not_hh = ~(is_h[i_idx] & is_h[j_idx])
    i_idx = i_idx[not_hh]
    j_idx = j_idx[not_hh]
    if i_idx.size == 0:
        return np.zeros(n + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), is_polar_h

    diff = coords[i_idx] - coords[j_idx]
    d2 = np.einsum("ij,ij->i", diff, diff)
    tol = np.where(is_h[i_idx] | is_h[j_idx], 0.35, 0.45)
    cut = radii[i_idx] + radii[j_idx] + tol
    bonded = d2 <= cut * cut
    bi = i_idx[bonded]
    bj = j_idx[bonded]
    if bi.size == 0:
        return np.zeros(n + 1, dtype=np.int32), np.zeros(0, dtype=np.int32), is_polar_h

    is_polar_h[bi[is_h[bi] & is_nos[bj]]] = True
    is_polar_h[bj[is_h[bj] & is_nos[bi]]] = True

    rows = np.concatenate([bi, bj])
    cols = np.concatenate([bj, bi])
    adj = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    reach = adj.copy()
    cur = adj
    for _ in range(max_hops - 1):
        cur = cur @ adj
        cur.data[:] = 1
        reach = reach + cur

    # Drop self-loops cleanly in COO/CSR without LIL conversion
    coo = reach.tocoo()
    off_diag = coo.row != coo.col
    clean = csr_matrix(
        (
            np.ones(int(np.count_nonzero(off_diag)), dtype=np.int8),
            (coo.row[off_diag], coo.col[off_diag]),
        ),
        shape=(n, n),
    )
    clean.sum_duplicates()
    clean.sort_indices()
    return (
        clean.indptr.astype(np.int32, copy=False),
        clean.indices.astype(np.int32, copy=False),
        is_polar_h,
    )


def compute_clashscore(
    pose: Pose,
    *,
    clash_cutoff: float = 0.40,
    hbond_allowance: float = 0.60,
    max_report_pairs: int = 50,
    heavy_atoms_only: bool = False,
) -> ClashReport:
    """Compute MolProbity-style clashscore via our C++17+OpenMP kernel.

    Counts non-bonded steric overlaps >= 0.40 A per 1,000 atoms (excluding 1-2,
    1-3, and 1-4 covalently bonded pairs, and applying MolProbity's 0.60 A
    hydrogen-bond overlap allowance for polar H...N/O/S pairs). Set
    ``heavy_atoms_only=True`` to evaluate backbone/sidechain heavy-atom geometry
    without sensitivity to unrelaxed/built hydrogen placement.
    """
    arr = pose._atom_array_readonly()
    if heavy_atoms_only:
        el_raw = arr.element
        arr = arr[~np.isin(el_raw, ["H", "D", "h", "d"])]
    indptr, indices, is_polar_h = _build_covalent_exclusion_csr(arr, max_hops=3)
    vdw = assign_molprobity_radii(arr.res_name, arr.atom_name, arr.element, is_polar_h=is_polar_h)
    is_acc = np.isin(arr.element, ["N", "O", "S", "n", "o", "s"]).astype(np.uint8)

    res = compute_native_clashscore(
        arr.coord,
        vdw,
        is_polar_h.astype(np.uint8),
        is_acc,
        indptr,
        indices,
        clash_cutoff=clash_cutoff,
        hbond_allowance=hbond_allowance,
        max_report_pairs=max_report_pairs,
    )

    def _desc(idx: int) -> str:
        ch = str(arr.chain_id[idx]).strip() or "A"
        ic = str(arr.ins_code[idx]).strip()
        return f"{ch}:{int(arr.res_id[idx])}{ic}:{str(arr.res_name[idx]).strip()}:{str(arr.atom_name[idx]).strip()}"

    el_upper = np.array([str(e).strip().upper() for e in arr.element])
    is_h_atom = np.isin(el_upper, ["H", "D"])
    # Report heavy-vs-hydrogen clash breakdown across reported pairs (or full exact count via second pass when truncated)
    if heavy_atoms_only:
        n_hh = int(res.n_clashes)
        n_hi = 0
    elif len(res.clashing_pairs) >= res.n_clashes:
        n_hi = sum(1 for i, j, _ov in res.clashing_pairs if bool(is_h_atom[i] or is_h_atom[j]))
        n_hh = int(res.n_clashes) - n_hi
    else:
        # Exact heavy-heavy clash count on heavy-atom slice so breakdown is exact even when > max_report_pairs
        hvy_mask = ~is_h_atom
        hvy_arr = arr[hvy_mask]
        h_indptr, h_indices, h_pol = _build_covalent_exclusion_csr(hvy_arr, max_hops=3)
        h_vdw = assign_molprobity_radii(
            hvy_arr.res_name, hvy_arr.atom_name, hvy_arr.element, is_polar_h=h_pol
        )
        h_acc = np.isin(hvy_arr.element, ["N", "O", "S", "n", "o", "s"]).astype(np.uint8)
        h_res = compute_native_clashscore(
            hvy_arr.coord,
            h_vdw,
            h_pol.astype(np.uint8),
            h_acc,
            h_indptr,
            h_indices,
            clash_cutoff=clash_cutoff,
            hbond_allowance=hbond_allowance,
            max_report_pairs=1,
        )
        n_hh = int(h_res.n_clashes)
        n_hi = max(0, int(res.n_clashes) - n_hh)

    worst = [(_desc(i), _desc(j), ov) for i, j, ov in res.clashing_pairs]
    return ClashReport(
        n_clashes=res.n_clashes,
        clashscore=res.clashscore,
        max_overlap=res.max_overlap,
        n_atoms=len(arr),
        worst_clashes=worst,
        heavy_atoms_only=bool(heavy_atoms_only),
        n_heavy_heavy_clashes=n_hh,
        n_hydrogen_involved_clashes=n_hi,
    )


def _in_box(phi: float, psi: float, boxes: Sequence[tuple[float, float, float, float]]) -> bool:
    return any(pmin <= phi <= pmax and qmin <= psi <= qmax for pmin, pmax, qmin, qmax in boxes)


# Rectangular approximation basins inspired by Richardson Top8000 / Lovell et al. (2003) (degrees).
# Note: uses axis-aligned rectangular bounds across 5 residue classes (general, Ile/Val, pre-Pro, Pro, Gly)
# rather than kernel-density Top8000 probability contours; see METHOD_PROVENANCE_REGISTRY['ramachandran_lovell_approx'].
_GEN_FAVORED = (
    (-180.0, -45.0, 90.0, 180.0),  # beta-sheet & PPII
    (-180.0, -45.0, -180.0, -150.0),  # beta wraparound
    (-135.0, -35.0, -65.0, 45.0),  # right-handed alpha & 3_10 helix
    (45.0, 75.0, 15.0, 65.0),  # tight Lovell left-handed alpha favored core only
)
_GEN_ALLOWED = (
    (-180.0, -30.0, 50.0, 180.0),
    (-180.0, -30.0, -180.0, -120.0),
    (-180.0, -20.0, -90.0, 60.0),
    (15.0, 130.0, -60.0, 110.0),
)
# Beta-branched Ile/Val have tighter steric boundaries around alpha/beta basins (Lovell 2003)
_ILE_VAL_FAVORED = (
    (-175.0, -50.0, 100.0, 180.0),
    (-175.0, -50.0, -180.0, -160.0),
    (-115.0, -45.0, -60.0, 20.0),
)
_ILE_VAL_ALLOWED = (
    (-180.0, -35.0, 70.0, 180.0),
    (-180.0, -35.0, -180.0, -140.0),
    (-150.0, -30.0, -80.0, 50.0),
    (35.0, 95.0, 0.0, 75.0),
)
# Pre-Proline residues experience severe C_delta steric restriction in the right-handed alpha region
_PREPRO_FAVORED = (
    (-175.0, -50.0, 95.0, 180.0),
    (-175.0, -50.0, -180.0, -155.0),
    (-110.0, -50.0, -55.0, 5.0),
)
_PREPRO_ALLOWED = (
    (-180.0, -35.0, 55.0, 180.0),
    (-180.0, -35.0, -180.0, -135.0),
    (-150.0, -35.0, -80.0, 35.0),
    (40.0, 90.0, 15.0, 75.0),
)
_PRO_FAVORED = (
    (-95.0, -40.0, 105.0, 180.0),
    (-95.0, -40.0, -55.0, 25.0),
)
_PRO_ALLOWED = (
    (-115.0, -25.0, 75.0, 180.0),
    (-115.0, -25.0, -75.0, 45.0),
    (-115.0, -25.0, -180.0, -155.0),
)
_GLY_FAVORED = (
    (-180.0, -40.0, 90.0, 180.0),
    (40.0, 180.0, -180.0, -90.0),
    (-180.0, -40.0, -180.0, -90.0),
    (40.0, 180.0, 90.0, 180.0),
    (-120.0, -35.0, -75.0, 60.0),
    (35.0, 120.0, -60.0, 75.0),
)
_GLY_ALLOWED = (
    (-180.0, 180.0, 60.0, 180.0),
    (-180.0, 180.0, -180.0, -60.0),
    (-150.0, -15.0, -90.0, 90.0),
    (15.0, 150.0, -90.0, 90.0),
)


def compute_ramachandran(pose: Pose) -> RamachandranReport:
    """Compute backbone (phi, psi, omega) angles and 5-class rectangular Lovell-inspired Ramachandran basins.

    Classifies amino-acid polymer residues into Gly, Pro, pre-Pro, Ile/Val, and general basins using
    rectangular approximations inspired by Lovell et al. (2003) (distinct from full kernel-density
    Top8000 contours). Strictly filters to polymer amino acids before calling Biotite
    ``dihedral_backbone`` so bound ligands/ions/nucleic acids never shift residue alignment.
    """
    from demotic.core.io import CANONICAL_AA3

    _aa_names = CANONICAL_AA3 | {"CYX", "CYD", "HID", "HIE", "HIP", "HSP", "ASH", "GLH", "LYN"}
    arr = pose.to_atom_array()
    aa_mask = (~arr.hetero) & np.isin(arr.res_name, list(_aa_names))
    aa_arr = arr[aa_mask]
    if len(aa_arr) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return RamachandranReport(
            n_evaluated=0,
            n_favored=0,
            n_allowed=0,
            n_outliers=0,
            favored_pct=0.0,
            allowed_pct=0.0,
            outlier_pct=0.0,
            n_cis_peptides=0,
            n_cis_nonpro=0,
            outlier_residues=[],
            phi_deg=empty,
            psi_deg=empty.copy(),
            omega_deg=empty.copy(),
        )

    phi_rad, psi_rad, omega_rad = struc.dihedral_backbone(aa_arr)
    phi_deg = np.rad2deg(phi_rad)
    psi_deg = np.rad2deg(psi_rad)
    omega_deg = np.rad2deg(omega_rad)

    # Extract aligned per-residue metadata directly from aa_arr starts (1-to-1 with dihedral_backbone!)
    starts = struc.get_residue_starts(aa_arr, add_exclusive_stop=False)
    aa_res_meta: list[tuple[str, str, str]] = []
    for s0 in starts:
        ch = str(aa_arr.chain_id[int(s0)]).strip() or "A"
        rnum = int(aa_arr.res_id[int(s0)])
        ic = str(aa_arr.ins_code[int(s0)]).strip()
        rname = str(aa_arr.res_name[int(s0)]).strip().upper()
        aa_res_meta.append((ch, f"{ch}:{rnum}{ic}", rname))

    n_eval = 0
    n_fav = 0
    n_all = 0
    n_out = 0
    n_cis = 0
    n_cis_nonpro = 0
    outliers: list[str] = []

    limit = min(len(aa_res_meta), len(phi_deg))
    for i in range(limit):
        ch_i, lbl_i, rname_i = aa_res_meta[i]
        w = float(omega_deg[i])
        if np.isfinite(w) and abs(w) < 30.0:
            n_cis += 1
            # Biotite's omega[i] is the peptide bond between residue i and residue i+1 (CA_i-C_i-N_{i+1}-CA_{i+1});
            # a cis X-Pro peptide bond is therefore indexed by aa_res_meta[i + 1].res_name == "PRO"!
            next_is_pro = (
                (i + 1) < len(aa_res_meta)
                and aa_res_meta[i + 1][0] == ch_i
                and aa_res_meta[i + 1][2] == "PRO"
            )
            if not next_is_pro:
                n_cis_nonpro += 1

        ph = float(phi_deg[i])
        ps = float(psi_deg[i])
        if not (np.isfinite(ph) and np.isfinite(ps)):
            continue
        n_eval += 1

        next_is_pro_same_chain = (
            (i + 1) < len(aa_res_meta)
            and aa_res_meta[i + 1][0] == ch_i
            and aa_res_meta[i + 1][2] == "PRO"
        )
        if rname_i == "GLY":
            fav_boxes, all_boxes = _GLY_FAVORED, _GLY_ALLOWED
        elif rname_i == "PRO":
            fav_boxes, all_boxes = _PRO_FAVORED, _PRO_ALLOWED
        elif next_is_pro_same_chain:
            fav_boxes, all_boxes = _PREPRO_FAVORED, _PREPRO_ALLOWED
        elif rname_i in ("ILE", "VAL"):
            fav_boxes, all_boxes = _ILE_VAL_FAVORED, _ILE_VAL_ALLOWED
        else:
            fav_boxes, all_boxes = _GEN_FAVORED, _GEN_ALLOWED

        if _in_box(ph, ps, fav_boxes):
            n_fav += 1
        elif _in_box(ph, ps, all_boxes):
            n_all += 1
        else:
            n_out += 1
            outliers.append(f"{lbl_i}:{rname_i}({ph:.1f},{ps:.1f})")

    denom = max(n_eval, 1)
    return RamachandranReport(
        n_evaluated=n_eval,
        n_favored=n_fav,
        n_allowed=n_all,
        n_outliers=n_out,
        favored_pct=100.0 * n_fav / denom,
        allowed_pct=100.0 * n_all / denom,
        outlier_pct=100.0 * n_out / denom,
        n_cis_peptides=n_cis,
        n_cis_nonpro=n_cis_nonpro,
        outlier_residues=outliers,
        phi_deg=phi_deg,
        psi_deg=psi_deg,
        omega_deg=omega_deg,
    )


def _extract_atoms(
    pose: Pose,
    selector: ResidueSelector | None,
    atom_names: Sequence[str] | None,
) -> np.ndarray:
    arr = pose._atom_array_readonly()
    if atom_names is not None:
        allowed_list = [a.strip().upper() for a in atom_names]
        atom_mask = np.isin(arr.atom_name, allowed_list)
        # Prevent HETATM metal ions (e.g. calcium ion `CA`) from contaminating polymer backbone atom extraction!
        if set(allowed_list) <= {"N", "CA", "C", "O", "CB"}:
            atom_mask = atom_mask & (~arr.hetero)
    else:
        atom_mask = ~np.isin(arr.element, ["H", "D"])

    if selector is None:
        return np.asarray(arr.coord[atom_mask], dtype=np.float64).reshape(-1, 3)

    res_mask = selector.apply(pose)
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    starts = struc.get_residue_starts(arr, add_exclusive_stop=True)
    sel_atom_mask = np.zeros(len(arr), dtype=bool)
    ch_arr = arr.chain_id
    rid_arr = arr.res_id
    ic_arr = arr.ins_code
    for k in range(len(starts) - 1):
        s0, s1 = int(starts[k]), int(starts[k + 1])
        idx = res_lookup.get(
            (str(ch_arr[s0]).strip() or "A", int(rid_arr[s0]), str(ic_arr[s0]).strip())
        )
        if idx is not None and res_mask[idx]:
            sel_atom_mask[s0:s1] = True
    return np.asarray(arr.coord[atom_mask & sel_atom_mask], dtype=np.float64).reshape(-1, 3)


def compute_rmsd(
    mobile: Pose,
    reference: Pose,
    *,
    atom_names: Sequence[str] | None = ("CA",),
    mobile_selector: ResidueSelector | None = None,
    reference_selector: ResidueSelector | None = None,
    superimpose: bool = True,
) -> float:
    """Compute exact Kabsch-aligned (or unaligned) RMSD in Angstroms."""
    p = _extract_atoms(mobile, mobile_selector, atom_names)
    q = _extract_atoms(reference, reference_selector, atom_names)
    if len(p) != len(q):
        raise ValueError(
            f"RMSD atom count mismatch: mobile={len(p)}, reference={len(q)} (atom_names={atom_names})."
        )
    if len(p) == 0:
        raise ValueError("No atoms selected for RMSD computation.")
    if superimpose and len(p) >= 3:
        r_mat, t_vec = kabsch_transform(p, q)
        p = p @ r_mat.T + t_vec
    return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))


def _weighted_kabsch_transform(
    mobile: np.ndarray,
    reference: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted Kabsch SVD superposition minimizing ``sum_i w_i ||R p_i + t - q_i||^2``."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-15:
        return kabsch_transform(mobile, reference)
    wn = w / w_sum
    c_p = np.sum(mobile * wn[:, None], axis=0)
    c_q = np.sum(reference * wn[:, None], axis=0)
    p_c = mobile - c_p
    q_c = reference - c_q
    cov = (p_c * wn[:, None]).T @ q_c
    u, _, vt = np.linalg.svd(cov)
    d = float(np.linalg.det(vt.T @ u.T))
    sign = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    r_mat = vt.T @ sign @ u.T
    t_vec = c_q - c_p @ r_mat.T
    return r_mat, t_vec


def compute_tm_score(
    mobile: Pose,
    reference: Pose,
    *,
    mobile_selector: ResidueSelector | None = None,
    reference_selector: ResidueSelector | None = None,
) -> float:
    """Compute index-matched TM-score (Zhang & Skolnick 2004) in ``[0, 1]`` via multi-window & TM-weighted Kabsch.

    Uses multi-window fragment seeding and iterative TM-weighted Kabsch refinement normalized by
    reference length ``L_target`` over pre-aligned 1-to-1 residue indices (distinct from
    sequence-independent structural alignment in TM-align).
    """
    p = _extract_atoms(mobile, mobile_selector, ("CA",))
    q = _extract_atoms(reference, reference_selector, ("CA",))
    if len(p) != len(q):
        raise ValueError(f"TM-score requires equal CA counts; got mobile={len(p)}, ref={len(q)}.")
    n = len(p)
    if n < 3:
        raise ValueError(f"TM-score requires >= 3 residues, got {n}.")

    d0 = 1.24 * float(np.cbrt(max(n - 15, 1))) - 1.8 if n > 21 else 0.5
    d0 = max(d0, 0.5)
    d0_sq = d0 * d0

    def _score_from_rt(r_mat: np.ndarray, t_vec: np.ndarray) -> tuple[float, np.ndarray]:
        aligned = p @ r_mat.T + t_vec
        d2 = np.sum((aligned - q) ** 2, axis=1)
        tm = float(np.sum(1.0 / (1.0 + d2 / d0_sq)) / n)
        return tm, d2

    best_tm = 0.0
    # Seed alignments from full structure + half-length + quarter-length windows
    seeds: list[tuple[int, int]] = [(0, n)]
    for frac in (0.5, 0.25):
        win = max(4, int(round(n * frac)))
        step = max(1, win // 2)
        for start in range(0, max(1, n - win + 1), step):
            seeds.append((start, min(n, start + win)))

    for start, end in seeds:
        r_mat, t_vec = kabsch_transform(p[start:end], q[start:end])
        tm, d2 = _score_from_rt(r_mat, t_vec)
        if tm > best_tm:
            best_tm = tm

        # Iterative TM-weighted Kabsch refinement using weights w_i = 1 / (1 + d_i^2 / d0^2)
        for _ in range(5):
            tm_weights = 1.0 / (1.0 + d2 / d0_sq)
            r_mat, t_vec = _weighted_kabsch_transform(p, q, tm_weights)
            tm_new, d2 = _score_from_rt(r_mat, t_vec)
            if tm_new > best_tm:
                best_tm = tm_new
            if abs(tm_new - tm) < 1e-5:
                break
            tm = tm_new

    return float(np.clip(best_tm, 0.0, 1.0))


def compute_lddt(
    mobile: Pose,
    reference: Pose,
    *,
    atom_names: Sequence[str] | None = ("CA",),
    inclusion_radius: float = 15.0,
    thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
) -> tuple[float, np.ndarray]:
    """Compute exact superposition-free lDDT (Mariani et al. 2013) in ``[0, 1]``.

    Returns ``(global_lddt, per_atom_lddt)``.
    """
    p = _extract_atoms(mobile, None, atom_names)
    q = _extract_atoms(reference, None, atom_names)
    if len(p) != len(q):
        raise ValueError(f"lDDT atom count mismatch: mobile={len(p)}, reference={len(q)}.")
    n = len(p)
    if n < 2:
        raise ValueError(f"lDDT requires >= 2 atoms, got {n}.")

    # Sparse cKDTree pair evaluation (O(N log N) time & O(N) memory instead of O(N^2) 3D tensors!)
    pairs = cKDTree(q).query_pairs(r=float(inclusion_radius), output_type="ndarray")
    if len(pairs) == 0:
        return 0.0, np.ones(n, dtype=np.float64)

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]
    dq_v = np.linalg.norm(q[i_idx] - q[j_idx], axis=-1)
    valid_p = dq_v > 1e-6
    if not np.any(valid_p):
        return 0.0, np.ones(n, dtype=np.float64)
    i_idx = i_idx[valid_p]
    j_idx = j_idx[valid_p]
    dq_v = dq_v[valid_p]
    dp_v = np.linalg.norm(p[i_idx] - p[j_idx], axis=-1)
    diff_v = np.abs(dp_v - dq_v)

    thr_arr = np.asarray(thresholds, dtype=np.float64)
    pres_v = np.mean(diff_v[:, None] < thr_arr[None, :], axis=1)

    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n, dtype=np.float64)
    np.add.at(counts, i_idx, 1)
    np.add.at(counts, j_idx, 1)
    np.add.at(sums, i_idx, pres_v)
    np.add.at(sums, j_idx, pres_v)

    per_atom = np.ones(n, dtype=np.float64)
    has_nbr = counts > 0
    per_atom[has_nbr] = sums[has_nbr] / counts[has_nbr]
    global_lddt = float(pres_v.mean())
    return global_lddt, per_atom


def compute_dockq(
    model: Pose,
    native: Pose,
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    contact_cutoff: float = 5.0,
    interface_cutoff: float = 10.0,
) -> DockQReport:
    """Compute exact Basu & Wallner (2016) / Mirabello & Wallner (2024) DockQ v2 score.

    Formula:
        DockQ = (fnat + 1 / (1 + (iRMSD / 1.5)^2) + 1 / (1 + (LRMSD / 8.5)^2)) / 3

    CAPRI classes:
        Incorrect (< 0.23), Acceptable [0.23, 0.49), Medium [0.49, 0.80), High (>= 0.80).
    """
    pa, pb = _parse_interface_spec(native, interface)
    _parse_interface_spec(model, interface)

    # Fast spatial-tree extraction for heavy atoms grouped by integer residue-key index
    # (builds keys ONCE per residue via get_residue_starts instead of per-atom!)
    def _partner_heavy_atoms(
        pose: Pose, chains: tuple[str, ...]
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, str]]]:
        arr = pose._atom_array_readonly()
        heavy = arr[(~np.isin(arr.element, ["H", "D"])) & np.isin(arr.chain_id, list(chains))]
        if len(heavy) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64), []
        coords_h = np.asarray(heavy.coord, dtype=np.float64)
        starts = struc.get_residue_starts(heavy, add_exclusive_stop=True)
        n_res_h = len(starts) - 1
        ch_h = heavy.chain_id
        rid_h = heavy.res_id
        ic_h = heavy.ins_code
        uniq_keys: list[tuple[str, int, str]] = [
            (
                str(ch_h[int(starts[k])]).strip() or "A",
                int(rid_h[int(starts[k])]),
                str(ic_h[int(starts[k])]).strip(),
            )
            for k in range(n_res_h)
        ]
        counts = np.diff(starts)
        atom_res_id = np.repeat(np.arange(n_res_h, dtype=np.int64), counts)
        return coords_h, atom_res_id, uniq_keys

    def _backbone_by_key(
        pose: Pose, chains: tuple[str, ...]
    ) -> dict[tuple[str, int, str, str], np.ndarray]:
        arr = pose._atom_array_readonly()
        bb = arr[
            np.isin(arr.chain_id, list(chains)) & np.isin(arr.atom_name, ["N", "CA", "C", "O"])
        ]
        out: dict[tuple[str, int, str, str], np.ndarray] = {}
        for ch, rnum, ic, aname, xyz in zip(
            bb.chain_id, bb.res_id, bb.ins_code, bb.atom_name, bb.coord, strict=True
        ):
            out[(str(ch).strip() or "A", int(rnum), str(ic).strip(), str(aname).strip())] = (
                xyz.astype(np.float64)
            )
        return out

    nat_a_xyz, nat_a_rid, nat_a_keys = _partner_heavy_atoms(native, pa)
    nat_b_xyz, nat_b_rid, nat_b_keys = _partner_heavy_atoms(native, pb)
    mod_a_xyz, mod_a_rid, mod_a_keys = _partner_heavy_atoms(model, pa)
    mod_b_xyz, mod_b_rid, mod_b_keys = _partner_heavy_atoms(model, pb)

    # 1. Native contacts (heavy atom <= 5.0 A) & native interface residues (<= 10.0 A) via cKDTree
    native_contacts: set[tuple[tuple[str, int, str], tuple[str, int, str]]] = set()
    native_iface_a: set[tuple[str, int, str]] = set()
    native_iface_b: set[tuple[str, int, str]] = set()

    if len(nat_a_xyz) > 0 and len(nat_b_xyz) > 0:
        tree_na = cKDTree(nat_a_xyz)
        tree_nb = cKDTree(nat_b_xyz)
        if_hits = tree_na.query_ball_tree(tree_nb, r=float(interface_cutoff))
        if_a_ids: set[int] = set()
        if_b_ids: set[int] = set()
        for ia, nbrs in enumerate(if_hits):
            if nbrs:
                if_a_ids.add(int(nat_a_rid[ia]))
                for ib in nbrs:
                    if_b_ids.add(int(nat_b_rid[ib]))
        native_iface_a = {nat_a_keys[i] for i in if_a_ids}
        native_iface_b = {nat_b_keys[j] for j in if_b_ids}

        c_hits = tree_na.query_ball_tree(tree_nb, r=float(contact_cutoff))
        c_pair_ids: set[tuple[int, int]] = set()
        for ia, nbrs in enumerate(c_hits):
            if nbrs:
                ra = int(nat_a_rid[ia])
                for ib in nbrs:
                    c_pair_ids.add((ra, int(nat_b_rid[ib])))
        native_contacts = {(nat_a_keys[ra], nat_b_keys[rb]) for ra, rb in c_pair_ids}

    if not native_contacts:
        raise ValueError(
            f"Native structure has zero interface contacts within {contact_cutoff} A for {interface}."
        )

    # Model contacts within contact_cutoff via cKDTree
    model_contacts: set[tuple[tuple[str, int, str], tuple[str, int, str]]] = set()
    if len(mod_a_xyz) > 0 and len(mod_b_xyz) > 0:
        m_hits = cKDTree(mod_a_xyz).query_ball_tree(cKDTree(mod_b_xyz), r=float(contact_cutoff))
        m_pair_ids: set[tuple[int, int]] = set()
        for ia, nbrs in enumerate(m_hits):
            if nbrs:
                ra = int(mod_a_rid[ia])
                for ib in nbrs:
                    m_pair_ids.add((ra, int(mod_b_rid[ib])))
        model_contacts = {(mod_a_keys[ra], mod_b_keys[rb]) for ra, rb in m_pair_ids}
    recovered = len(native_contacts & model_contacts)
    fnat = recovered / len(native_contacts)

    # 2. Interface RMSD (iRMSD) over shared backbone atoms (N, CA, C, O) of native interface residues
    nat_bb_a = _backbone_by_key(native, pa)
    nat_bb_b = _backbone_by_key(native, pb)
    mod_bb_a = _backbone_by_key(model, pa)
    mod_bb_b = _backbone_by_key(model, pb)

    iface_keys = [k for k in sorted(nat_bb_a) if k[:3] in native_iface_a and k in mod_bb_a] + [
        k for k in sorted(nat_bb_b) if k[:3] in native_iface_b and k in mod_bb_b
    ]
    if len(iface_keys) < 3:
        raise ValueError("Insufficient shared interface backbone atoms to compute iRMSD.")

    nat_iface_pts = np.array(
        [nat_bb_a[k] if k in nat_bb_a else nat_bb_b[k] for k in iface_keys], dtype=np.float64
    )
    mod_iface_pts = np.array(
        [mod_bb_a[k] if k in mod_bb_a else mod_bb_b[k] for k in iface_keys], dtype=np.float64
    )
    r_if, t_if = kabsch_transform(mod_iface_pts, nat_iface_pts)
    irmsd = float(
        np.sqrt(np.mean(np.sum((mod_iface_pts @ r_if.T + t_if - nat_iface_pts) ** 2, axis=1)))
    )

    # 3. Ligand RMSD (LRMSD): superimpose larger chain (receptor), measure RMSD on smaller chain (ligand)
    n_res_a = int(ChainSelector(pa).count(native))
    n_res_b = int(ChainSelector(pb).count(native))
    if n_res_a >= n_res_b:
        rec_nat, rec_mod = nat_bb_a, mod_bb_a
        lig_nat, lig_mod = nat_bb_b, mod_bb_b
    else:
        rec_nat, rec_mod = nat_bb_b, mod_bb_b
        lig_nat, lig_mod = nat_bb_a, mod_bb_a

    rec_keys = [k for k in sorted(rec_nat) if k in rec_mod]
    lig_keys = [k for k in sorted(lig_nat) if k in lig_mod]
    if len(rec_keys) < 3 or len(lig_keys) < 1:
        raise ValueError("Insufficient shared backbone atoms to compute LRMSD.")

    rec_nat_pts = np.array([rec_nat[k] for k in rec_keys], dtype=np.float64)
    rec_mod_pts = np.array([rec_mod[k] for k in rec_keys], dtype=np.float64)
    lig_nat_pts = np.array([lig_nat[k] for k in lig_keys], dtype=np.float64)
    lig_mod_pts = np.array([lig_mod[k] for k in lig_keys], dtype=np.float64)

    r_rec, t_rec = kabsch_transform(rec_mod_pts, rec_nat_pts)
    lig_aligned = lig_mod_pts @ r_rec.T + t_rec
    lrmsd = float(np.sqrt(np.mean(np.sum((lig_aligned - lig_nat_pts) ** 2, axis=1))))

    # 4. DockQ formula (Basu & Wallner 2016)
    s_irmsd = 1.0 / (1.0 + (irmsd / 1.5) ** 2)
    s_lrmsd = 1.0 / (1.0 + (lrmsd / 8.5) ** 2)
    dockq = float((fnat + s_irmsd + s_lrmsd) / 3.0)

    if dockq >= 0.80:
        capri: CapriClass = "High"
    elif dockq >= 0.49:
        capri = "Medium"
    elif dockq >= 0.23:
        capri = "Acceptable"
    else:
        capri = "Incorrect"

    return DockQReport(
        dockq=dockq,
        fnat=fnat,
        irmsd=irmsd,
        lrmsd=lrmsd,
        capri_class=capri,
        n_native_contacts=len(native_contacts),
        n_recovered_contacts=recovered,
        n_interface_backbone_atoms=len(iface_keys),
    )


def compute_per_residue_secondary_structure(pose: Pose) -> list[str]:
    """Compute per-residue secondary structure codes (``'H'``, ``'E'``, ``'C'``) aligned to ``pose.residues``.

    Uses Biotite P-SEA (CA geometry) mapped cleanly onto ``pose.residues`` indices, returning ``'C'``
    for ligands or non-polymer residues lacking CA atoms.
    """
    arr = pose.to_atom_array()
    sse_raw = struc.annotate_sse(arr)
    code_map: dict[object, str] = {1: "H", 2: "E", 0: "C", -1: "C", "a": "H", "b": "E", "c": "C"}
    raw_codes = [code_map.get(x.item() if hasattr(x, "item") else x, "C") for x in sse_raw]
    # Biotite annotate_sse returns one code per amino-acid residue (in atom-array residue order).
    aa_mask = struc.filter_amino_acids(arr)
    aa_arr = arr[aa_mask]
    if len(aa_arr) == 0 or len(raw_codes) == 0:
        return ["C"] * pose.n_residues
    starts = struc.get_residue_starts(aa_arr)
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    out = ["C"] * pose.n_residues
    for start, code in zip(starts, raw_codes, strict=False):
        key = (
            str(aa_arr.chain_id[start]).strip() or "A",
            int(aa_arr.res_id[start]),
            str(aa_arr.ins_code[start]).strip(),
        )
        idx = res_lookup.get(key)
        if idx is not None:
            out[idx] = code
    return out


def compute_secondary_structure(pose: Pose) -> dict[str, float]:
    """Compute secondary structure percentages (H=helix, E=sheet, C=coil) via Biotite P-SEA."""
    codes = compute_per_residue_secondary_structure(pose)
    n = max(len(codes), 1)
    return {
        "helix_pct": 100.0 * sum(1 for c in codes if c == "H") / n,
        "sheet_pct": 100.0 * sum(1 for c in codes if c == "E") / n,
        "coil_pct": 100.0 * sum(1 for c in codes if c == "C") / n,
    }


def validate_structure(pose: Pose) -> QualityReport:
    """Run comprehensive all-atom structural quality validation (clashscore, Ramachandran, SS)."""
    clash = compute_clashscore(pose)
    rama = compute_ramachandran(pose)
    ss = compute_secondary_structure(pose)
    return QualityReport(
        n_residues=pose.n_residues,
        n_atoms=pose.n_atoms,
        clashscore=clash.clashscore,
        n_clashes=clash.n_clashes,
        max_clash_overlap=clash.max_overlap,
        rama_favored_pct=rama.favored_pct,
        rama_allowed_pct=rama.allowed_pct,
        rama_outlier_pct=rama.outlier_pct,
        n_cis_nonpro=rama.n_cis_nonpro,
        helix_pct=ss["helix_pct"],
        sheet_pct=ss["sheet_pct"],
        coil_pct=ss["coil_pct"],
    )


@dataclass(frozen=True)
class SiteStericClearanceReport:
    """Element-aware Bondi (1964) / MolProbity site steric clearance & forbidden-contact report.

    Distinguishes physically valid polar H-bonds (e.g. O...N at 2.80 A, interpenetration 0.27 A <= 0.40 A)
    from genuine hydrophobic/steric clashes (e.g. C...C at 2.90 A, interpenetration 0.50 A > 0.40 A)
    and non-bonded nuclear overlaps (< 2.20 A, ``physically_impossible``), while optionally auditing
    heavy-atom contacts against protected/forbidden target patches.
    """

    target_chains: tuple[str, ...]
    binder_chains: tuple[str, ...]
    site_residues: tuple[str, ...]
    forbidden_residues: tuple[str, ...]
    geometry_source: GeometrySource
    vdw_tolerance_A: float
    hard_overlap_A: float
    contact_cutoff_A: float
    min_distance_A: float
    max_interpenetration_A: float
    n_vdw_clashes: int
    n_hard_overlaps: int
    clash: bool
    physically_impossible: bool
    n_forbidden_contacts: int
    n_contacted_forbidden_residues: int
    contacted_forbidden_residues: tuple[str, ...]
    min_forbidden_distance_A: float | None
    worst_clashes: tuple[
        tuple[str, str, float, float], ...
    ]  # (target_atom, binder_atom, dist_A, interpen_A)
    verdict: SiteClearanceVerdict
    warnings: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "target_chains": list(self.target_chains),
            "binder_chains": list(self.binder_chains),
            "site_residues": list(self.site_residues),
            "forbidden_residues": list(self.forbidden_residues),
            "geometry_source": self.geometry_source,
            "vdw_tolerance_A": round(self.vdw_tolerance_A, 4),
            "hard_overlap_A": round(self.hard_overlap_A, 4),
            "contact_cutoff_A": round(self.contact_cutoff_A, 4),
            "min_distance_A": round(self.min_distance_A, 4)
            if np.isfinite(self.min_distance_A)
            else None,
            "max_interpenetration_A": round(self.max_interpenetration_A, 4),
            "n_vdw_clashes": self.n_vdw_clashes,
            "n_hard_overlaps": self.n_hard_overlaps,
            "clash": self.clash,
            "physically_impossible": self.physically_impossible,
            "n_forbidden_contacts": self.n_forbidden_contacts,
            "n_contacted_forbidden_residues": self.n_contacted_forbidden_residues,
            "contacted_forbidden_residues": list(self.contacted_forbidden_residues),
            "min_forbidden_distance_A": (
                round(self.min_forbidden_distance_A, 4)
                if self.min_forbidden_distance_A is not None
                else None
            ),
            "worst_clashes": [
                {
                    "target_atom": ta,
                    "binder_atom": ba,
                    "distance_A": round(d, 4),
                    "interpenetration_A": round(ov, 4),
                }
                for ta, ba, d, ov in self.worst_clashes
            ],
            "verdict": self.verdict,
            "warnings": list(self.warnings),
            "summary": self.summary,
        }

    def to_markdown(self) -> str:
        lines = [
            f"### Site Steric Clearance — `{self.verdict.upper()}`",
            "",
            self.summary,
            "",
            f"- **Target chains:** {', '.join(self.target_chains)} | **Binder chains:** {', '.join(self.binder_chains)}",
            f"- **Min site heavy-atom distance:** {self.min_distance_A:.3f} A | "
            f"**Max VDW interpenetration:** {self.max_interpenetration_A:.3f} A "
            f"(tolerance {self.vdw_tolerance_A:.2f} A, hard floor {self.hard_overlap_A:.2f} A)",
            f"- **VDW clashes:** {self.n_vdw_clashes} | **Hard overlaps (<{self.hard_overlap_A:.2f} A):** {self.n_hard_overlaps}",
        ]
        if self.forbidden_residues:
            lines.append(
                f"- **Forbidden-patch contacts (<{self.contact_cutoff_A:.2f} A):** "
                f"{self.n_forbidden_contacts} atom pairs across "
                f"{self.n_contacted_forbidden_residues}/{len(self.forbidden_residues)} residue(s) "
                + (
                    f"({', '.join(self.contacted_forbidden_residues[:10])})"
                    if self.contacted_forbidden_residues
                    else "(none)"
                )
            )
        if self.warnings:
            lines.append("")
            for w in self.warnings:
                lines.append(f"- **Warning:** {w}")
        return "\n".join(lines)


def check_site_steric_clearance(
    complex_pose: Pose,
    target_chains: Sequence[str] | str,
    binder_chains: Sequence[str] | str,
    *,
    site_residues: Sequence[str] = (),
    forbidden_residues: Sequence[str] = (),
    vdw_tolerance_A: float = 0.40,
    hard_overlap_A: float = 2.20,
    contact_cutoff_A: float = 4.50,
    geometry_source: GeometrySource = "raw",
    max_report_pairs: int = 20,
) -> SiteStericClearanceReport:
    """Audit element-aware Bondi (1964) VDW steric clearance & forbidden-patch contacts on a complex.

    Evaluates heavy-atom interpenetration ``(r_vdw(a) + r_vdw(b) - d)`` between the binder chains
    and the specified target site (or full target chains when ``site_residues`` is empty):

    - ``interpenetration > vdw_tolerance_A`` (default ``0.40 A``) flags a steric VDW ``clash``
      while keeping genuine polar H-bonds (e.g. O...N at 2.80 A -> interpenetration 0.27 A) clear.
    - ``d < hard_overlap_A`` (default ``2.20 A``) flags ``physically_impossible`` nuclear overlap.
    - When ``forbidden_residues`` is provided, also reports all heavy-atom contacts within
      ``contact_cutoff_A`` (default ``4.50 A``) against those forbidden/protected residues.

    Parameters
    ----------
    complex_pose : Pose
        Predicted or experimental complex containing both target and binder chains.
    target_chains, binder_chains : Sequence[str] | str
        Disjoint chain IDs present in ``complex_pose``.
    site_residues : Sequence[str]
        Optional epitope/site residue specs (e.g. ``["A:45", "A:48-55"]``). Defaults to all
        residues in ``target_chains``.
    forbidden_residues : Sequence[str]
        Optional off-target/catalytic/glycan-anchor/autoimmune residue specs to check for
        heavy-atom contacts within ``contact_cutoff_A``.
    vdw_tolerance_A : float
        Allowed Bondi VDW interpenetration (A) before flagging a clash (MolProbity standard 0.40 A).
    hard_overlap_A : float
        Hard heavy-atom distance floor (A) below which geometry is physically impossible (2.20 A).
    contact_cutoff_A : float
        Heavy-atom distance cutoff (A) for forbidden-residue contact auditing (4.50 A).
    geometry_source : {"raw", "relaxed", "crystal"}
        Provenance of coordinates; ``"raw"`` attaches a guardrail warning that minor VDW overlaps
        on unrelaxed predictions should be verified after ``FastRelax``/``OpenMMRelax``.
    """
    if vdw_tolerance_A < 0.0 or not np.isfinite(vdw_tolerance_A):
        raise ValueError(f"vdw_tolerance_A must be finite and >= 0; got {vdw_tolerance_A}.")
    if hard_overlap_A <= 0.0 or not np.isfinite(hard_overlap_A):
        raise ValueError(f"hard_overlap_A must be finite and > 0; got {hard_overlap_A}.")
    if contact_cutoff_A <= 0.0 or not np.isfinite(contact_cutoff_A):
        raise ValueError(f"contact_cutoff_A must be finite and > 0; got {contact_cutoff_A}.")
    if geometry_source not in {"raw", "relaxed", "crystal"}:
        raise ValueError(
            f"geometry_source must be 'raw', 'relaxed', or 'crystal'; got {geometry_source!r}."
        )
    if max_report_pairs < 1:
        raise ValueError(f"max_report_pairs must be >= 1; got {max_report_pairs}.")

    t_chains = (
        (target_chains.strip(),)
        if isinstance(target_chains, str)
        else tuple(dict.fromkeys(str(c).strip() for c in target_chains if str(c).strip()))
    )
    b_chains = (
        (binder_chains.strip(),)
        if isinstance(binder_chains, str)
        else tuple(dict.fromkeys(str(c).strip() for c in binder_chains if str(c).strip()))
    )
    if not t_chains or not b_chains:
        raise ValueError(
            f"target_chains and binder_chains must be non-empty; got {t_chains} vs {b_chains}."
        )
    overlap_chains = set(t_chains) & set(b_chains)
    if overlap_chains:
        raise ValueError(
            f"target_chains and binder_chains must be disjoint; overlap: {sorted(overlap_chains)}."
        )
    present = set(complex_pose.chains)
    missing = (set(t_chains) | set(b_chains)) - present
    if missing:
        raise ValueError(
            f"Chain(s) {sorted(missing)} not found in Pose {complex_pose.name!r} (available: {complex_pose.chains})."
        )

    residues = complex_pose.residues
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}

    if site_residues:
        site_mask = parse_epitope_spec(complex_pose, site_residues)
        # Ensure selected site residues belong to target_chains
        target_chain_set = set(t_chains)
        bad_site = [
            residues[i].pdb_label
            for i in np.flatnonzero(site_mask)
            if residues[i].chain_id not in target_chain_set
        ]
        if bad_site:
            raise ValueError(
                f"site_residues {bad_site[:5]} do not belong to target_chains {list(t_chains)}."
            )
    else:
        site_mask = ChainSelector(t_chains).apply(complex_pose)

    if forbidden_residues:
        forb_mask = parse_epitope_spec(complex_pose, forbidden_residues)
    else:
        forb_mask = np.zeros(len(residues), dtype=bool)

    binder_mask = ChainSelector(b_chains).apply(complex_pose)

    arr = complex_pose.to_atom_array()
    is_heavy = ~np.isin(np.char.upper(np.char.strip(arr.element.astype(str))), ["H", "D"])

    def _collect_heavy_atoms(
        res_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        coords_list: list[np.ndarray] = []
        radii_list: list[float] = []
        atom_descs: list[str] = []
        res_labels: list[str] = []
        for idx_atom in np.flatnonzero(is_heavy):
            ch = str(arr.chain_id[idx_atom]).strip() or "A"
            rnum = int(arr.res_id[idx_atom])
            ic = str(arr.ins_code[idx_atom]).strip()
            ridx = res_lookup.get((ch, rnum, ic))
            if ridx is None or not res_mask[ridx]:
                continue
            elem = str(arr.element[idx_atom]).strip().upper()
            r_vdw = BONDI_VDW_RADII_A.get(elem, 1.70)
            coords_list.append(arr.coord[idx_atom].astype(np.float64))
            radii_list.append(r_vdw)
            lbl = residues[ridx].pdb_label
            res_labels.append(lbl)
            atom_descs.append(
                f"{lbl}:{str(arr.res_name[idx_atom]).strip()}:{str(arr.atom_name[idx_atom]).strip()}"
            )
        if not coords_list:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), [], []
        return (
            np.asarray(coords_list, dtype=np.float64),
            np.asarray(radii_list, dtype=np.float64),
            atom_descs,
            res_labels,
        )

    site_xyz, site_r, site_desc, _ = _collect_heavy_atoms(site_mask)
    bind_xyz, bind_r, bind_desc, _ = _collect_heavy_atoms(binder_mask)
    if len(site_xyz) == 0:
        raise ValueError("Selected target site contains zero heavy atoms.")
    if len(bind_xyz) == 0:
        raise ValueError(f"Binder chains {list(b_chains)} contain zero heavy atoms.")

    tree_bind = cKDTree(bind_xyz)

    # Exact minimum heavy-atom distance between site and binder
    nn_dists, nn_idx = tree_bind.query(site_xyz, k=1)
    min_dist = float(np.min(nn_dists))

    # Candidate pairs for VDW overlap check: max possible sum of radii is 2 * max(BONDI_VDW_RADII_A) = 3.96 A
    max_search_r = max(float(np.max(site_r) + np.max(bind_r)), hard_overlap_A) + 0.05
    tree_site = cKDTree(site_xyz)
    pair_lists = tree_site.query_ball_tree(tree_bind, r=max_search_r)

    max_interpen = 0.0
    n_vdw_clashes = 0
    n_hard_overlaps = 0
    clash_records: list[tuple[str, str, float, float]] = []

    for i_s, b_indices in enumerate(pair_lists):
        if not b_indices:
            continue
        p_s = site_xyz[i_s]
        r_s = float(site_r[i_s])
        for i_b in b_indices:
            d = float(np.linalg.norm(p_s - bind_xyz[i_b]))
            interpen = (r_s + float(bind_r[i_b])) - d
            if interpen > max_interpen:
                max_interpen = interpen
            is_hard = d < hard_overlap_A
            is_vdw = interpen > vdw_tolerance_A
            if is_hard:
                n_hard_overlaps += 1
            if is_vdw:
                n_vdw_clashes += 1
            if is_hard or is_vdw:
                clash_records.append((site_desc[i_s], bind_desc[i_b], d, interpen))

    # Also compute max_interpenetration even when no pair is within max_search_r? It is <= 0.0 -> clamped to 0.0
    clash_records.sort(key=lambda rec: (-rec[3], rec[2]))
    worst_clashes = tuple(clash_records[:max_report_pairs])

    phys_impossible = n_hard_overlaps > 0
    has_clash = phys_impossible or (n_vdw_clashes > 0)
    if phys_impossible:
        verdict: SiteClearanceVerdict = "physically_impossible"
    elif has_clash:
        verdict = "clash"
    else:
        verdict = "clear"

    # Optional forbidden-residue contact audit
    n_forb_contacts = 0
    contacted_forb_set: set[str] = set()
    min_forb_dist: float | None = None
    forb_labels = tuple(residues[i].pdb_label for i in np.flatnonzero(forb_mask))
    if forb_labels:
        forb_xyz, _, _, forb_res_labels = _collect_heavy_atoms(forb_mask)
        if len(forb_xyz) > 0:
            forb_nn, _ = tree_bind.query(forb_xyz, k=1)
            min_forb_dist = float(np.min(forb_nn))
            tree_forb = cKDTree(forb_xyz)
            forb_pairs = tree_forb.query_ball_tree(tree_bind, r=contact_cutoff_A)
            for i_f, b_indices in enumerate(forb_pairs):
                if b_indices:
                    n_forb_contacts += len(b_indices)
                    contacted_forb_set.add(forb_res_labels[i_f])

    contacted_forb = tuple(sorted(contacted_forb_set))

    warnings_list: list[str] = []
    if geometry_source == "raw" and verdict == "clash":
        warnings_list.append(
            "Evaluated on raw unrelaxed coordinates: minor side-chain VDW overlaps (0.40-0.65 A) "
            "from diffusion/folding predictors often resolve cleanly under FastRelax/OpenMMRelax. "
            "Relax before hard-rejecting unless physically_impossible (<2.20 A) is triggered."
        )
    elif geometry_source == "raw" and verdict == "physically_impossible":
        warnings_list.append(
            f"Hard nuclear overlap (<{hard_overlap_A:.2f} A; min_distance={min_dist:.3f} A) on raw "
            "coordinates indicates severe backbone/sidechain interpenetration that routine relaxation "
            "is unlikely to repair without distorting the complex."
        )
    if contacted_forb:
        warnings_list.append(
            f"Binder contacts {len(contacted_forb)} forbidden residue(s) within {contact_cutoff_A:.2f} A "
            f"({n_forb_contacts} heavy-atom pairs; min_dist={min_forb_dist:.2f} A): "
            f"{', '.join(contacted_forb[:8])}."
        )

    site_labels = tuple(residues[i].pdb_label for i in np.flatnonzero(site_mask))
    summary = (
        f"Site steric clearance is {verdict.upper()} ({geometry_source} geometry): "
        f"min_dist={min_dist:.3f} A, max_VDW_interpen={max_interpen:.3f} A, "
        f"vdw_clashes={n_vdw_clashes}, hard_overlaps={n_hard_overlaps}"
        + (
            f", forbidden_contacts={n_forb_contacts} ({len(contacted_forb)}/{len(forb_labels)} residues)"
            if forb_labels
            else ""
        )
        + "."
    )

    return SiteStericClearanceReport(
        target_chains=t_chains,
        binder_chains=b_chains,
        site_residues=site_labels,
        forbidden_residues=forb_labels,
        geometry_source=geometry_source,
        vdw_tolerance_A=float(vdw_tolerance_A),
        hard_overlap_A=float(hard_overlap_A),
        contact_cutoff_A=float(contact_cutoff_A),
        min_distance_A=min_dist,
        max_interpenetration_A=float(max_interpen),
        n_vdw_clashes=n_vdw_clashes,
        n_hard_overlaps=n_hard_overlaps,
        clash=has_clash,
        physically_impossible=phys_impossible,
        n_forbidden_contacts=n_forb_contacts,
        n_contacted_forbidden_residues=len(contacted_forb),
        contacted_forbidden_residues=contacted_forb,
        min_forbidden_distance_A=min_forb_dist,
        worst_clashes=worst_clashes,
        verdict=verdict,
        warnings=tuple(warnings_list),
        summary=summary,
    )
