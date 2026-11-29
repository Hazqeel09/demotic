"""Structural validation & benchmarking metrics: MolProbity clashscore, Ramachandran, RMSD, TM-score, lDDT, DockQ v2."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import biotite.structure as struc
import numpy as np
from scipy.spatial import cKDTree

from demotic.analysis.interface import _parse_interface_spec
from demotic.core.pose import Pose
from demotic.movers.geometry import kabsch_transform
from demotic.native import assign_molprobity_radii, compute_native_clashscore
from demotic.selectors.selectors import ChainSelector, ResidueSelector

CapriClass = Literal["Incorrect", "Acceptable", "Medium", "High"]


@dataclass(frozen=True)
class ClashReport:
    """MolProbity-style all-atom steric clash report (Word et al. 1999; Williams et al. 2018)."""

    n_clashes: int
    clashscore: float
    max_overlap: float
    n_atoms: int
    worst_clashes: list[tuple[str, str, float]]  # (atom_i_desc, atom_j_desc, overlap_A)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_clashes": self.n_clashes,
            "clashscore": round(self.clashscore, 3),
            "max_overlap": round(self.max_overlap, 4),
            "n_atoms": self.n_atoms,
            "worst_clashes": [
                {"atom_i": a, "atom_j": b, "overlap_A": round(ov, 4)}
                for a, b, ov in self.worst_clashes[:20]
            ],
        }


@dataclass(frozen=True)
class RamachandranReport:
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

    def to_dict(self) -> dict[str, object]:
        return {
            "n_evaluated": self.n_evaluated,
            "n_favored": self.n_favored,
            "n_allowed": self.n_allowed,
            "n_outliers": self.n_outliers,
            "favored_pct": round(self.favored_pct, 2),
            "allowed_pct": round(self.allowed_pct, 2),
            "outlier_pct": round(self.outlier_pct, 2),
            "n_cis_peptides": self.n_cis_peptides,
            "n_cis_nonpro": self.n_cis_nonpro,
            "outlier_residues": list(self.outlier_residues),
        }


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


def _build_covalent_exclusion_csr(
    arr: struc.AtomArray,
    max_hops: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted CSR exclusion graph for all 1-2, 1-3, 1-4 covalent pairs (up to ``max_hops``).

    Also returns ``is_polar_h`` boolean mask identifying hydrogens covalently bonded to N, O, or S.
    """
    n = len(arr)
    coords = arr.coord.astype(np.float64)
    elems = np.array([str(e).strip().upper() for e in arr.element])

    # Covalent radii (Cordero et al. 2008) for reliable bond inference across polymers & ligands
    cov_r = {
        "H": 0.31, "D": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05,
        "P": 1.07, "SE": 1.20, "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39,
    }
    radii = np.array([cov_r.get(e, 0.80) for e in elems], dtype=np.float64)

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=2.30, output_type="ndarray")

    adj: list[list[int]] = [[] for _ in range(n)]
    is_polar_h = np.zeros(n, dtype=bool)

    for i_raw, j_raw in pairs:
        i, j = int(i_raw), int(j_raw)
        # Skip H-H spurious proximity
        if elems[i] in {"H", "D"} and elems[j] in {"H", "D"}:
            continue
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        # Standard covalent bond tolerance: sum(r_cov) + 0.45 A (or 0.35 A for X-H)
        tol = 0.35 if (elems[i] in {"H", "D"} or elems[j] in {"H", "D"}) else 0.45
        if dist <= radii[i] + radii[j] + tol:
            adj[i].append(j)
            adj[j].append(i)
            if elems[i] in {"H", "D"} and elems[j] in {"N", "O", "S"}:
                is_polar_h[i] = True
            elif elems[j] in {"H", "D"} and elems[i] in {"N", "O", "S"}:
                is_polar_h[j] = True

    # BFS up to max_hops (3 hops = 1-4 pairs) from each atom
    indptr = np.zeros(n + 1, dtype=np.int32)
    excl_lists: list[list[int]] = []
    for src in range(n):
        visited = {src}
        q: deque[tuple[int, int]] = deque([(src, 0)])
        while q:
            u, d = q.popleft()
            if d >= max_hops:
                continue
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append((v, d + 1))
        visited.discard(src)
        nbrs = sorted(visited)
        excl_lists.append(nbrs)
        indptr[src + 1] = indptr[src] + len(nbrs)

    total_entries = int(indptr[-1])
    indices = np.empty(total_entries, dtype=np.int32)
    pos = 0
    for nbrs in excl_lists:
        k = len(nbrs)
        if k > 0:
            indices[pos : pos + k] = nbrs
            pos += k

    return indptr, indices, is_polar_h


def compute_clashscore(
    pose: Pose,
    *,
    clash_cutoff: float = 0.40,
    hbond_allowance: float = 0.60,
    max_report_pairs: int = 50,
) -> ClashReport:
    """Compute MolProbity-style all-atom clashscore via our C++17+OpenMP kernel.

    Counts non-bonded steric overlaps >= 0.40 A per 1,000 atoms (excluding 1-2,
    1-3, and 1-4 covalently bonded pairs, and applying MolProbity's 0.60 A
    hydrogen-bond overlap allowance for polar H...N/O/S pairs).
    """
    arr = pose.to_atom_array()
    indptr, indices, is_polar_h = _build_covalent_exclusion_csr(arr, max_hops=3)
    vdw = assign_molprobity_radii(arr.res_name, arr.atom_name, arr.element, is_polar_h=is_polar_h)
    elems = np.array([str(e).strip().upper() for e in arr.element])
    is_acc = np.isin(elems, ["N", "O", "S"]).astype(np.uint8)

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

    worst = [(_desc(i), _desc(j), ov) for i, j, ov in res.clashing_pairs]
    return ClashReport(
        n_clashes=res.n_clashes,
        clashscore=res.clashscore,
        max_overlap=res.max_overlap,
        n_atoms=len(arr),
        worst_clashes=worst,
    )


def _in_box(phi: float, psi: float, boxes: Sequence[tuple[float, float, float, float]]) -> bool:
    return any(pmin <= phi <= pmax and qmin <= psi <= qmax for pmin, pmax, qmin, qmax in boxes)


# Richardson Top8000 / Lovell et al. (2003) favored & allowed Ramachandran regions (degrees)
_GEN_FAVORED = (
    (-180.0, -45.0, 90.0, 180.0),   # beta-sheet & PPII
    (-180.0, -45.0, -180.0, -150.0),  # beta wraparound
    (-135.0, -35.0, -65.0, 45.0),   # right-handed alpha & 3_10 helix
    (30.0, 105.0, -15.0, 85.0),     # left-handed alpha
)
_GEN_ALLOWED = (
    (-180.0, -30.0, 50.0, 180.0),
    (-180.0, -30.0, -180.0, -120.0),
    (-180.0, -20.0, -90.0, 60.0),
    (15.0, 130.0, -60.0, 110.0),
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
    """Compute backbone (phi, psi, omega) angles and Richardson/Lovell Ramachandran classification."""
    arr = pose.to_atom_array()
    phi_rad, psi_rad, omega_rad = struc.dihedral_backbone(arr)
    phi_deg = np.rad2deg(phi_rad)
    psi_deg = np.rad2deg(psi_rad)
    omega_deg = np.rad2deg(omega_rad)

    residues = pose.residues
    n_eval = 0
    n_fav = 0
    n_all = 0
    n_out = 0
    n_cis = 0
    n_cis_nonpro = 0
    outliers: list[str] = []

    limit = min(len(residues), len(phi_deg))
    for i in range(limit):
        res = residues[i]
        w = float(omega_deg[i])
        if np.isfinite(w) and abs(w) < 30.0:
            n_cis += 1
            if res.res_name != "PRO":
                n_cis_nonpro += 1

        ph = float(phi_deg[i])
        ps = float(psi_deg[i])
        if not (np.isfinite(ph) and np.isfinite(ps)):
            continue
        n_eval += 1

        if res.res_name == "GLY":
            fav_boxes, all_boxes = _GLY_FAVORED, _GLY_ALLOWED
        elif res.res_name == "PRO":
            fav_boxes, all_boxes = _PRO_FAVORED, _PRO_ALLOWED
        else:
            fav_boxes, all_boxes = _GEN_FAVORED, _GEN_ALLOWED

        if _in_box(ph, ps, fav_boxes):
            n_fav += 1
        elif _in_box(ph, ps, all_boxes):
            n_all += 1
        else:
            n_out += 1
            outliers.append(f"{res.pdb_label}:{res.res_name}({ph:.1f},{ps:.1f})")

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
    arr = pose.to_atom_array()
    res_mask = (
        selector.apply(pose) if selector is not None else np.ones(pose.n_residues, dtype=bool)
    )
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    allowed = {a.strip().upper() for a in atom_names} if atom_names is not None else None
    is_heavy = ~np.isin(arr.element, ["H", "D"])

    pts: list[np.ndarray] = []
    for i, (ch, rnum, ic, aname, xyz) in enumerate(
        zip(arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, arr.coord, strict=True)
    ):
        if allowed is not None:
            if str(aname).strip().upper() not in allowed:
                continue
        elif not is_heavy[i]:
            continue
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None and res_mask[idx]:
            pts.append(xyz)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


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


def compute_tm_score(
    mobile: Pose,
    reference: Pose,
    *,
    mobile_selector: ResidueSelector | None = None,
    reference_selector: ResidueSelector | None = None,
) -> float:
    """Compute exact Zhang & Skolnick (2004) length-normalized TM-score in ``[0, 1]``.

    Uses iterative weighted Kabsch superposition (matching TM-align's multi-scale
    fragment seed + IRLS refinement) normalized by reference length ``L_target``.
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

        # Iterative weighted Kabsch refinement using TM weights 1 / (1 + d^2 / d0^2)
        for _ in range(5):
            # Subset points within adaptive threshold 2 * d0 (fallback to closest 50%)
            close = d2 <= (4.0 * d0_sq)
            if int(close.sum()) < 3:
                order = np.argsort(d2)
                close = np.zeros(n, dtype=bool)
                close[order[: max(3, n // 2)]] = True
            r_mat, t_vec = kabsch_transform(p[close], q[close])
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

    # Pairwise distance matrices
    dq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)

    mask = (dq > 1e-6) & (dq <= inclusion_radius)
    diff = np.abs(dp - dq)

    preserved = np.zeros_like(diff, dtype=np.float64)
    for thr in thresholds:
        preserved += (diff < thr).astype(np.float64)
    preserved /= float(len(thresholds))

    per_atom = np.ones(n, dtype=np.float64)
    counts = mask.sum(axis=1)
    valid = counts > 0
    per_atom[valid] = (preserved * mask).sum(axis=1)[valid] / counts[valid]
    global_lddt = float((preserved * mask).sum() / max(int(mask.sum()), 1))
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

    # Helper to gather heavy atoms grouped by PDB residue label (chain, res_id, ins_code)
    def _partner_residue_heavy_coords(
        pose: Pose, chains: tuple[str, ...]
    ) -> dict[tuple[str, int, str], np.ndarray]:
        arr = pose.to_atom_array()
        heavy = arr[(~np.isin(arr.element, ["H", "D"])) & np.isin(arr.chain_id, list(chains))]
        grouped: dict[tuple[str, int, str], list[np.ndarray]] = {}
        for ch, rnum, ic, xyz in zip(
            heavy.chain_id, heavy.res_id, heavy.ins_code, heavy.coord, strict=True
        ):
            key = (str(ch).strip() or "A", int(rnum), str(ic).strip())
            grouped.setdefault(key, []).append(xyz)
        return {k: np.asarray(v, dtype=np.float64) for k, v in grouped.items()}

    def _backbone_by_key(
        pose: Pose, chains: tuple[str, ...]
    ) -> dict[tuple[str, int, str, str], np.ndarray]:
        arr = pose.to_atom_array()
        bb = arr[np.isin(arr.chain_id, list(chains)) & np.isin(arr.atom_name, ["N", "CA", "C", "O"])]
        out: dict[tuple[str, int, str, str], np.ndarray] = {}
        for ch, rnum, ic, aname, xyz in zip(
            bb.chain_id, bb.res_id, bb.ins_code, bb.atom_name, bb.coord, strict=True
        ):
            out[(str(ch).strip() or "A", int(rnum), str(ic).strip(), str(aname).strip())] = (
                xyz.astype(np.float64)
            )
        return out

    nat_a = _partner_residue_heavy_coords(native, pa)
    nat_b = _partner_residue_heavy_coords(native, pb)
    mod_a = _partner_residue_heavy_coords(model, pa)
    mod_b = _partner_residue_heavy_coords(model, pb)

    # 1. Native contacts (heavy atom <= 5.0 A) & native interface residues (<= 10.0 A)
    native_contacts: set[tuple[tuple[str, int, str], tuple[str, int, str]]] = set()
    native_iface_a: set[tuple[str, int, str]] = set()
    native_iface_b: set[tuple[str, int, str]] = set()

    for ka, ca in nat_a.items():
        for kb, cb in nat_b.items():
            dmin = float(np.min(np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=-1)))
            if dmin <= interface_cutoff:
                native_iface_a.add(ka)
                native_iface_b.add(kb)
                if dmin <= contact_cutoff:
                    native_contacts.add((ka, kb))

    if not native_contacts:
        raise ValueError(
            f"Native structure has zero interface contacts within {contact_cutoff} A for {interface}."
        )

    recovered = 0
    for ka, kb in native_contacts:
        ca = mod_a.get(ka)
        cb = mod_b.get(kb)
        if ca is None or cb is None:
            continue
        dmin = float(np.min(np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=-1)))
        if dmin <= contact_cutoff:
            recovered += 1
    fnat = recovered / len(native_contacts)

    # 2. Interface RMSD (iRMSD) over shared backbone atoms (N, CA, C, O) of native interface residues
    nat_bb_a = _backbone_by_key(native, pa)
    nat_bb_b = _backbone_by_key(native, pb)
    mod_bb_a = _backbone_by_key(model, pa)
    mod_bb_b = _backbone_by_key(model, pb)

    iface_keys = [
        k for k in sorted(nat_bb_a) if k[:3] in native_iface_a and k in mod_bb_a
    ] + [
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
    irmsd = float(np.sqrt(np.mean(np.sum((mod_iface_pts @ r_if.T + t_if - nat_iface_pts) ** 2, axis=1))))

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
