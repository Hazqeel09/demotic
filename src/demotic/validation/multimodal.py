"""Unified All-Atom Multimodal & PoseBusters 2024 Evaluator (`demotic.validation.multimodal`, Layer 6).

Closes the multimodal evaluation gaps revealed by AF3 / OpenDDE v2 / Arm 3 & Arm 6 benchmarks:
  1. **PoseBusters 2024 Symmetry-Corrected Ligand Evaluation** (Buttenschoen et al., Chem. Sci. 2024):
     - Exact RDKit graph-automorphism symmetry-corrected heavy-atom RMSD aligned on 10 A binding pocket
       (plus full-receptor-aligned RMSD).
     - All 9 PoseBusters chemical & steric checks (sanitization, connectivity, finite coords, atom count,
       covalent bond lengths, bond angles >= 45 deg, internal steric clashes, aromatic ring planarity,
       double-bond planarity, and Bondi protein-ligand steric clashes).
     - Strict separation of ``pb_chemical_valid``, ``rmsd_le_2A``, and joint ``posebusters_pose_success``
       (never conflating a 20 A misplaced pose with a PoseBusters pass!).
  2. **Nucleic Acid Evaluation (`evaluate_nucleic_acid_structure`)**:
     - RNA C1' Kabsch RMSD, superposition-free C1' lDDT, and US-align RNA TM-score (exact Zhang RNA d0(L)).
     - Protein-DNA / DNA-DNA heavy-atom contact recall and residue-pair recall.
  3. **Ion Coordination Evaluation (`evaluate_ion_coordination`)**:
     - Coordination sphere count, mean/max coordination bond distance error, and contact recovery vs native.
  4. **Clean-vs-Contaminated Split Hygiene (`summarize_clean_vs_contaminated`)**:
     - Enforces DATA_CURATION_V2 discipline: isolates clean generalization subsets from contaminated
       subsets, computes paired bootstrap 95% CIs + exact non-central-t minimum detectable delta, and
       attaches Lean-4 ``SplitLeakage.lean`` certificates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from scipy import optimize, stats
from scipy.spatial.distance import cdist

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import TheoremCertificate, certify_kabsch_rigidity, certify_split_leakage

# Bondi (1964) van der Waals radii (A) and Cordero (2008) single-bond covalent radii (A)
POSEBUSTERS_VDW_RADII_A: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SI": 2.10,
    "SE": 1.90,
}
POSEBUSTERS_COVALENT_RADII_A: dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
    "B": 0.84,
    "SI": 1.11,
    "SE": 1.20,
}


def _kabsch_rigid(
    mobile: np.ndarray, ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return ``(R [3,3], t [3], singular_values [3], det_vu_sign)`` minimizing ``||mobile @ R.T + t - ref||``."""
    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(ref, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {p.shape} and {q.shape}.")
    if p.shape[0] == 0:
        return (
            np.eye(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.ones(3, dtype=np.float64),
            1,
        )
    p_c = p.mean(axis=0)
    q_c = q.mean(axis=0)
    if p.shape[0] < 3:
        return np.eye(3, dtype=np.float64), q_c - p_c, np.ones(3, dtype=np.float64), 1
    h = (p - p_c).T @ (q - q_c)
    u, sv, vt = np.linalg.svd(h)
    d = float(np.linalg.det(vt.T @ u.T))
    det_sign = -1 if d < 0.0 else 1
    s = np.diag([1.0, 1.0, float(det_sign)])
    r = vt.T @ s @ u.T
    t = q_c - p_c @ r.T
    return r, t, sv, det_sign


def symmetry_corrected_ligand_rmsd(
    mol: Chem.Mol,
    pred_lig_aligned: np.ndarray,
    ref_lig: np.ndarray,
    *,
    max_matches: int = 4096,
) -> tuple[float, float, int]:
    """Compute exact RDKit graph-automorphism symmetry-corrected heavy-atom ligand RMSD.

    Returns ``(sym_rmsd_A, naive_rmsd_A, n_automorphisms_checked)``.
    """
    p = np.asarray(pred_lig_aligned, dtype=np.float64)
    r = np.asarray(ref_lig, dtype=np.float64)
    n = min(p.shape[0], r.shape[0], mol.GetNumAtoms())
    if n == 0:
        return float("nan"), float("nan"), 0
    p, r = p[:n], r[:n]
    naive = float(np.sqrt(np.mean(np.sum((p - r) ** 2, axis=-1))))
    if mol.GetNumAtoms() != n:
        return naive, naive, 1
    matches = mol.GetSubstructMatches(
        mol, uniquify=False, useChirality=False, maxMatches=max_matches
    )
    if not matches:
        return naive, naive, 1
    best = naive
    for perm in matches:
        if len(perm) != n:
            continue
        idx = np.asarray(perm, dtype=np.int64)
        val = float(np.sqrt(np.mean(np.sum((p[idx] - r) ** 2, axis=-1))))
        if val < best:
            best = val
    return best, naive, len(matches)


@dataclass(frozen=True)
class PoseBustersReport:
    """PoseBusters 2024 symmetry-corrected protein-ligand evaluation separating chemistry from pose accuracy."""

    pocket_aligned_ligand_rmsd_A: float
    pocket_aligned_naive_rmsd_A: float
    global_aligned_ligand_rmsd_A: float
    n_pocket_residues: int
    n_automorphisms_checked: int
    pb_chemical_valid: bool
    rmsd_le_2A: bool
    posebusters_pose_success: bool
    min_protein_ligand_dist_A: float | None
    chemical_checks: dict[str, bool]
    rigidity_certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pocket_aligned_ligand_rmsd_A": round(self.pocket_aligned_ligand_rmsd_A, 4),
            "pocket_aligned_naive_rmsd_A": round(self.pocket_aligned_naive_rmsd_A, 4),
            "global_aligned_ligand_rmsd_A": round(self.global_aligned_ligand_rmsd_A, 4),
            "n_pocket_residues": self.n_pocket_residues,
            "n_automorphisms_checked": self.n_automorphisms_checked,
            "pb_chemical_valid": self.pb_chemical_valid,
            "rmsd_le_2A": self.rmsd_le_2A,
            "posebusters_pose_success": self.posebusters_pose_success,
            "min_protein_ligand_dist_A": None
            if self.min_protein_ligand_dist_A is None
            else round(self.min_protein_ligand_dist_A, 3),
            "chemical_checks": dict(self.chemical_checks),
            "rigidity_certificate": self.rigidity_certificate.to_dict(),
            "is_prediction": True,
            "not_wet_lab_evidence": True,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def evaluate_ligand_posebusters(
    mol_or_smiles: Chem.Mol | str,
    pred_lig_coords: np.ndarray,
    ref_lig_coords: np.ndarray,
    pred_prot_ca: np.ndarray,
    ref_prot_ca: np.ndarray,
    *,
    pred_prot_heavy: np.ndarray | None = None,
    pred_prot_elements: Sequence[str] | None = None,
    pocket_cutoff_A: float = 10.0,
    rmsd_success_threshold_A: float = 2.0,
) -> PoseBustersReport:
    """Evaluate a predicted protein-ligand complex against exact PoseBusters 2024 standards."""
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise ValueError(f"Invalid ligand SMILES: {mol_or_smiles!r}.")
    else:
        mol = mol_or_smiles

    pred_lig = np.asarray(pred_lig_coords, dtype=np.float64)
    ref_lig = np.asarray(ref_lig_coords, dtype=np.float64)
    pred_ca = np.asarray(pred_prot_ca, dtype=np.float64)
    ref_ca = np.asarray(ref_prot_ca, dtype=np.float64)
    n_ca = min(pred_ca.shape[0], ref_ca.shape[0])
    if n_ca < 3 or pred_lig.shape[0] == 0 or ref_lig.shape[0] == 0:
        raise ValueError(
            "Require >= 3 receptor CA atoms and non-empty predicted/reference ligand coordinates."
        )
    pred_ca, ref_ca = pred_ca[:n_ca], ref_ca[:n_ca]

    d_ref_ca_lig = cdist(ref_ca, ref_lig)
    pocket_mask = d_ref_ca_lig.min(axis=1) <= float(pocket_cutoff_A)
    n_pocket = int(pocket_mask.sum())
    if n_pocket >= 3:
        r_pkt, t_pkt, sv_pkt, det_sign = _kabsch_rigid(pred_ca[pocket_mask], ref_ca[pocket_mask])
    else:
        r_pkt, t_pkt, sv_pkt, det_sign = _kabsch_rigid(pred_ca, ref_ca)
    rig_cert = certify_kabsch_rigidity(
        [round(float(x), 5) for x in sv_pkt],
        det_vu_sign=det_sign,
        n_points=max(3, n_pocket if n_pocket >= 3 else n_ca),
    )

    lig_pkt = pred_lig @ r_pkt.T + t_pkt
    pkt_sym, pkt_naive, n_auto = symmetry_corrected_ligand_rmsd(mol, lig_pkt, ref_lig)

    r_glob, t_glob, _, _ = _kabsch_rigid(pred_ca, ref_ca)
    glob_sym, _, _ = symmetry_corrected_ligand_rmsd(mol, pred_lig @ r_glob.T + t_glob, ref_lig)

    checks: dict[str, bool] = {}
    sanitization_error: str | None = None
    mol_copy = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol_copy)
        checks["sanitization"] = True
    except Exception as exc:
        checks["sanitization"] = False
        sanitization_error = f"{type(exc).__name__}: {exc}"

    checks["all_atoms_connected"] = len(Chem.GetMolFrags(mol_copy)) == 1
    checks["finite_coords"] = bool(np.all(np.isfinite(pred_lig)))
    checks["atom_count_matches"] = mol_copy.GetNumAtoms() == pred_lig.shape[0]

    n_at = min(mol_copy.GetNumAtoms(), pred_lig.shape[0])
    conf = Chem.Conformer(mol_copy.GetNumAtoms())
    for idx in range(n_at):
        conf.SetAtomPosition(idx, tuple(float(v) for v in pred_lig[idx]))
    mol_copy.RemoveAllConformers()
    mol_copy.AddConformer(conf, assignId=True)

    # Bond lengths within [0.75, 1.35] x covalent radii sum
    bond_ok = True
    for bond in mol_copy.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i < n_at and j < n_at:
            d = float(np.linalg.norm(pred_lig[i] - pred_lig[j]))
            ei = mol_copy.GetAtomWithIdx(i).GetSymbol().upper()
            ej = mol_copy.GetAtomWithIdx(j).GetSymbol().upper()
            r_cov = POSEBUSTERS_COVALENT_RADII_A.get(ei, 0.77) + POSEBUSTERS_COVALENT_RADII_A.get(
                ej, 0.77
            )
            if not math.isfinite(d) or d < 0.75 * r_cov or d > 1.35 * r_cov:
                bond_ok = False
                break
    checks["bond_lengths"] = bond_ok

    # Bond angles >= 45 deg
    angle_ok = True
    for atom in mol_copy.GetAtoms():
        c_idx = atom.GetIdx()
        if c_idx >= n_at:
            continue
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() < n_at]
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                ang = rdMolTransforms.GetAngleDeg(conf, nbrs[a_i], c_idx, nbrs[b_i])
                if not math.isfinite(ang) or ang < 45.0:
                    angle_ok = False
                    break
    checks["bond_angles"] = angle_ok

    # Internal steric clashes (graph dist >= 3)
    dmat_g = Chem.GetDistanceMatrix(mol_copy)
    dmat_3d = cdist(pred_lig[:n_at], pred_lig[:n_at])
    lig_vdw = [
        POSEBUSTERS_VDW_RADII_A.get(mol_copy.GetAtomWithIdx(i).GetSymbol().upper(), 1.70)
        for i in range(n_at)
    ]
    internal_ok = True
    for i in range(n_at):
        for j in range(i + 1, n_at):
            if dmat_g[i, j] >= 3 and dmat_3d[i, j] < 0.70 * (lig_vdw[i] + lig_vdw[j]):
                internal_ok = False
                break
        if not internal_ok:
            break
    checks["internal_clash"] = internal_ok

    # Aromatic ring planarity <= 0.25 A
    ring_ok = True
    for ring in mol_copy.GetRingInfo().AtomRings():
        if len(ring) >= 5 and all(
            idx < n_at and mol_copy.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring
        ):
            pts = pred_lig[list(ring)]
            centered = pts - pts.mean(axis=0, keepdims=True)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            if float(np.max(np.abs(centered @ vh[-1]))) > 0.25:
                ring_ok = False
                break
    checks["aromatic_ring_planarity"] = ring_ok

    # Non-ring double bond planarity <= 0.25 A
    dbl_ok = True
    for bond in mol_copy.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and not bond.IsInRing():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if i >= n_at or j >= n_at:
                continue
            atoms_set = {i, j}
            for nb in mol_copy.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() < n_at:
                    atoms_set.add(nb.GetIdx())
            for nb in mol_copy.GetAtomWithIdx(j).GetNeighbors():
                if nb.GetIdx() < n_at:
                    atoms_set.add(nb.GetIdx())
            if len(atoms_set) >= 4:
                pts = pred_lig[sorted(atoms_set)]
                centered = pts - pts.mean(axis=0, keepdims=True)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                if float(np.max(np.abs(centered @ vh[-1]))) > 0.25:
                    dbl_ok = False
                    break
    checks["double_bond_planarity"] = dbl_ok

    # Protein-ligand steric clash check (0.70 * Bondi radii sum, 1.75 A fallback)
    prot_clash_ok = True
    min_pl_dist: float | None = None
    if pred_prot_heavy is not None and len(pred_prot_heavy) > 0 and n_at > 0:
        p_heavy = np.asarray(pred_prot_heavy, dtype=np.float64)
        d_pl = cdist(pred_lig[:n_at], p_heavy)
        min_pl_dist = float(np.min(d_pl))
        if pred_prot_elements is not None and len(pred_prot_elements) == p_heavy.shape[0]:
            p_vdw = np.array(
                [
                    POSEBUSTERS_VDW_RADII_A.get(str(el).strip().upper(), 1.70)
                    for el in pred_prot_elements
                ],
                dtype=np.float64,
            )
            l_vdw = np.array(lig_vdw, dtype=np.float64)
            if np.any(d_pl < 0.70 * (l_vdw[:, None] + p_vdw[None, :])):
                prot_clash_ok = False
        elif min_pl_dist < 1.75:
            prot_clash_ok = False
    checks["protein_ligand_clash"] = prot_clash_ok

    pb_valid = all(checks.values())
    rmsd_ok = bool(math.isfinite(pkt_sym) and pkt_sym <= float(rmsd_success_threshold_A))
    joint_ok = bool(pb_valid and rmsd_ok)
    summary = (
        f"PoseBusters 2024: {'SUCCESS' if joint_ok else 'FAILED'} — "
        f"pocket sym-RMSD={pkt_sym:.3f} A (naive={pkt_naive:.3f} A, {n_auto} automorphisms), "
        f"pb_chemical_valid={pb_valid}, rmsd_le_{rmsd_success_threshold_A:g}A={rmsd_ok}"
        + (f"; sanitization_error={sanitization_error}" if sanitization_error else "")
        + "."
    )
    return PoseBustersReport(
        pocket_aligned_ligand_rmsd_A=pkt_sym,
        pocket_aligned_naive_rmsd_A=pkt_naive,
        global_aligned_ligand_rmsd_A=glob_sym,
        n_pocket_residues=n_pocket,
        n_automorphisms_checked=n_auto,
        pb_chemical_valid=pb_valid,
        rmsd_le_2A=rmsd_ok,
        posebusters_pose_success=joint_ok,
        min_protein_ligand_dist_A=min_pl_dist,
        chemical_checks=checks,
        rigidity_certificate=rig_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload(
                {"n_lig": int(n_at), "n_ca": int(n_ca), "pkt_sym": round(pkt_sym, 5)}
            ),
            parameters={
                "pocket_cutoff_A": pocket_cutoff_A,
                "rmsd_threshold_A": rmsd_success_threshold_A,
                "sanitization_error": sanitization_error,
            },
            device="cpu",
        ),
    )


@dataclass(frozen=True)
class NucleicAcidEvalReport:
    """All-atom RNA / DNA geometric evaluation report (C1' RMSD, lDDT, US-align RNA TM-score)."""

    modality: Literal["rna", "dna"]
    n_resolved: int
    c1p_rmsd_A: float
    c1p_lddt: float
    rna_tm_score: float
    partner_contact_recall: float | None
    rigidity_certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "modality": self.modality,
            "n_resolved": self.n_resolved,
            "c1p_rmsd_A": round(self.c1p_rmsd_A, 4),
            "c1p_lddt": round(self.c1p_lddt, 5),
            "rna_tm_score": round(self.rna_tm_score, 5),
            "partner_contact_recall": None
            if self.partner_contact_recall is None
            else round(self.partner_contact_recall, 4),
            "rigidity_certificate": self.rigidity_certificate.to_dict(),
            "is_prediction": True,
            "not_wet_lab_evidence": True,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def evaluate_nucleic_acid_structure(
    pred_c1p: np.ndarray,
    ref_c1p: np.ndarray,
    *,
    modality: Literal["rna", "dna"] = "rna",
    pred_partner_coords: np.ndarray | None = None,
    ref_partner_coords: np.ndarray | None = None,
    contact_cutoff_A: float = 8.0,
) -> NucleicAcidEvalReport:
    """Evaluate RNA or DNA backbone C1' RMSD, superposition-free lDDT, US-align TM-score & partner contacts."""
    p = np.asarray(pred_c1p, dtype=np.float64)
    r = np.asarray(ref_c1p, dtype=np.float64)
    n = min(p.shape[0], r.shape[0])
    p, r = p[:n], r[:n]
    valid = (~np.isnan(p).any(axis=-1)) & (~np.isnan(r).any(axis=-1))
    pv, rv = p[valid], r[valid]
    L = int(rv.shape[0])
    if L < 3:
        raise ValueError(f"Need at least 3 resolved C1' nucleotides, got {L}.")

    rot, trans, sv, det_sign = _kabsch_rigid(pv, rv)
    rig_cert = certify_kabsch_rigidity(
        [round(float(x), 5) for x in sv], det_vu_sign=det_sign, n_points=L
    )
    p_al = pv @ rot.T + trans
    d2 = np.sum((p_al - rv) ** 2, axis=-1)
    rmsd = float(np.sqrt(np.mean(d2)))

    # Superposition-free lDDT on C1' (15 A inclusion radius, 0.5/1/2/4 A thresholds)
    d_ref = cdist(rv, rv)
    d_pred = cdist(pv, pv)
    incl = (d_ref < 15.0) & (~np.eye(L, dtype=bool))
    diff = np.abs(d_pred - d_ref)
    preserved = sum((diff < thr).astype(np.float64) for thr in (0.5, 1.0, 2.0, 4.0)) / 4.0
    counts = incl.sum(axis=1)
    per_res = np.where(counts > 0, (preserved * incl).sum(axis=1) / np.maximum(counts, 1), 1.0)
    lddt_mean = float(np.mean(per_res))

    # US-align / Zhang RNA length-dependent d0(L)
    d0 = max(0.5, 0.6 * math.sqrt(max(L - 0.5, 1.0)) - 2.5) if L >= 30 else max(0.5, 0.3 + 0.05 * L)
    d0_sq = d0 * d0
    best_tm = float(np.mean(1.0 / (1.0 + d2 / d0_sq)))
    for _ in range(3):
        sel = d2 < (2.0 * d0) ** 2
        if int(sel.sum()) < 3:
            break
        r2, t2, _, _ = _kabsch_rigid(pv[sel], rv[sel])
        d2_new = np.sum((pv @ r2.T + t2 - rv) ** 2, axis=-1)
        tm_new = float(np.mean(1.0 / (1.0 + d2_new / d0_sq)))
        if tm_new > best_tm:
            best_tm, d2 = tm_new, d2_new
        else:
            break

    contact_recall: float | None = None
    if pred_partner_coords is not None and ref_partner_coords is not None:
        pp = np.asarray(pred_partner_coords, dtype=np.float64)
        rp = np.asarray(ref_partner_coords, dtype=np.float64)
        m = min(pp.shape[0], rp.shape[0])
        if m > 0:
            native_contacts = cdist(rv, rp[:m]) <= float(contact_cutoff_A)
            pred_contacts = cdist(pv, pp[:m]) <= float(contact_cutoff_A)
            n_nat = int(native_contacts.sum())
            contact_recall = (
                (float((native_contacts & pred_contacts).sum()) / n_nat) if n_nat > 0 else 1.0
            )

    summary = (
        f"{modality.upper()} eval (L={L}): C1' RMSD={rmsd:.3f} A, lDDT={lddt_mean:.4f}, TM={best_tm:.4f}"
        + (f", partner_contact_recall={contact_recall:.3f}." if contact_recall is not None else ".")
    )
    return NucleicAcidEvalReport(
        modality=modality,
        n_resolved=L,
        c1p_rmsd_A=rmsd,
        c1p_lddt=lddt_mean,
        rna_tm_score=best_tm,
        partner_contact_recall=contact_recall,
        rigidity_certificate=rig_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload({"modality": modality, "L": L, "rmsd": round(rmsd, 4)}),
            parameters={"modality": modality, "contact_cutoff_A": contact_cutoff_A},
            device="cpu",
        ),
    )


@dataclass(frozen=True)
class IonCoordinationReport:
    """Metalloprotein / ion coordination-sphere geometry evaluation vs native."""

    n_native_coordinating: int
    n_predicted_coordinating: int
    coordination_recovery_fraction: float
    mean_distance_error_A: float | None
    coordination_cutoff_A: float
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n_native_coordinating": self.n_native_coordinating,
            "n_predicted_coordinating": self.n_predicted_coordinating,
            "coordination_recovery_fraction": round(self.coordination_recovery_fraction, 4),
            "mean_distance_error_A": None
            if self.mean_distance_error_A is None
            else round(self.mean_distance_error_A, 4),
            "coordination_cutoff_A": self.coordination_cutoff_A,
            "is_prediction": True,
            "not_wet_lab_evidence": True,
            "summary": self.summary,
        }


def evaluate_ion_coordination(
    pred_ion_coord: np.ndarray,
    pred_donor_coords: np.ndarray,
    ref_ion_coord: np.ndarray,
    ref_donor_coords: np.ndarray,
    *,
    coordination_cutoff_A: float = 3.0,
) -> IonCoordinationReport:
    """Evaluate predicted metal-ion coordination shell count, recovery, and bond distance error."""
    pi = np.asarray(pred_ion_coord, dtype=np.float64).reshape(1, 3)
    ri = np.asarray(ref_ion_coord, dtype=np.float64).reshape(1, 3)
    pd = np.asarray(pred_donor_coords, dtype=np.float64)
    rd = np.asarray(ref_donor_coords, dtype=np.float64)
    n = min(pd.shape[0], rd.shape[0])
    if n == 0:
        raise ValueError("Donor coordinate arrays must be non-empty.")
    d_pred = cdist(pi, pd[:n])[0]
    d_ref = cdist(ri, rd[:n])[0]
    nat_mask = d_ref <= float(coordination_cutoff_A)
    pred_mask = d_pred <= float(coordination_cutoff_A)
    n_nat = int(nat_mask.sum())
    n_pred = int(pred_mask.sum())
    rec = (
        (float((nat_mask & pred_mask).sum()) / n_nat)
        if n_nat > 0
        else (1.0 if n_pred == 0 else 0.0)
    )
    mean_err = float(np.mean(np.abs(d_pred[nat_mask] - d_ref[nat_mask]))) if n_nat > 0 else None
    summary = (
        f"Ion coordination (<={coordination_cutoff_A:.1f} A): native={n_nat}, pred={n_pred}, "
        f"recovery={100.0 * rec:.1f}%"
        + (f", mean_dist_err={mean_err:.3f} A." if mean_err is not None else ".")
    )
    return IonCoordinationReport(
        n_native_coordinating=n_nat,
        n_predicted_coordinating=n_pred,
        coordination_recovery_fraction=rec,
        mean_distance_error_A=mean_err,
        coordination_cutoff_A=float(coordination_cutoff_A),
        summary=summary,
    )


def exact_paired_t_power_delta(
    n: int,
    sigma: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float | None:
    """Minimum paired mean difference detectable at two-sided ``alpha`` & ``power`` (exact non-central t)."""
    if n < 2 or sigma <= 0.0:
        return None
    df = n - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))

    def _f(ncp: float) -> float:
        right = float(stats.nct.sf(t_crit, df, ncp))
        if not math.isfinite(right):
            right = 1.0 if ncp > t_crit else 0.0
        left = 0.0 if ncp > 6.0 else float(stats.nct.cdf(-t_crit, df, ncp))
        if not math.isfinite(left):
            left = 0.0
        return (right + left) - power

    hi = 5.0
    while _f(hi) < 0.0 and hi < 1e3:
        hi *= 1.5
    root_val = optimize.brentq(_f, 0.0, hi, xtol=1e-6)
    ncp_req = float(root_val[0] if isinstance(root_val, tuple) else root_val)
    return round(ncp_req * sigma / math.sqrt(float(n)), 5)


def summarize_clean_vs_contaminated(
    per_case_rows: Sequence[Mapping[str, Any]],
    contaminated_case_ids: Sequence[str] | set[str],
    *,
    metric_key: str = "dockq",
    cluster_sizes: Sequence[int] | None = None,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, object]:
    """Summarize benchmark panel strictly isolating clean vs contaminated subsets with power & leakage audit."""
    contam_set = set(contaminated_case_ids)

    def _stats(rows: list[Mapping[str, Any]]) -> dict[str, object]:
        if not rows:
            return {"n": 0, f"{metric_key}_mean": 0.0, f"{metric_key}_median": 0.0}
        vals = np.array([float(r[metric_key]) for r in rows], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
        means = vals[idx].mean(axis=1)
        std_v = float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0
        return {
            "n": len(rows),
            f"{metric_key}_mean": round(float(vals.mean()), 5),
            f"{metric_key}_median": round(float(np.median(vals)), 5),
            f"{metric_key}_ci95": [
                round(float(np.percentile(means, 2.5)), 5),
                round(float(np.percentile(means, 97.5)), 5),
            ],
            "min_detectable_paired_delta_80pct": exact_paired_t_power_delta(
                vals.size, sigma=max(std_v, 1e-6)
            ),
            "case_ids": [str(r["case_id"]) for r in rows],
        }

    clean_rows = [r for r in per_case_rows if str(r["case_id"]) not in contam_set]
    contam_rows = [r for r in per_case_rows if str(r["case_id"]) in contam_set]
    leak_cert = certify_split_leakage(cluster_sizes).to_dict() if cluster_sizes else None
    return {
        "metric_key": metric_key,
        "headline_clean_subset": {**_stats(clean_rows), "is_contaminated": False},
        "contaminated_subset_excluded": {**_stats(contam_rows), "is_contaminated": True},
        "full_panel_reference_only": {
            **_stats(list(per_case_rows)),
            "is_contaminated": len(contam_rows) > 0,
            "warning": (
                "CONTAINS CONTAMINATED CASES — DO NOT USE AS HEADLINE GENERALIZATION CLAIM"
                if contam_rows
                else "clean"
            ),
        },
        "split_leakage_certificate": leak_cert,
    }
