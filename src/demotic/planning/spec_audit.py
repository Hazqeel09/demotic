"""Pre-Flight 3D Physical & Objective Design Specification Auditor (`demotic.planning.spec_audit`).

Prevents wasted GPU campaigns caused by physically impossible, contradictory, or unreachable
design specifications BEFORE spending a single GPU-second on generation or co-folding:

1. **Direct Contradictions**: Detects residues simultaneously present in ``required_epitope``
   and ``forbidden_patches``.
2. **3D Steric Footprint Collisions**: Computes exact heavy-atom minimum distances between every
   required and forbidden residue. A binder domain has finite steric width (~8–12 A): requiring
   contact with residue ``i`` while forbidding contact with residue ``j`` < ``min_sep_A`` away is
   physically unsatisfiable.
3. **Solvent Accessibility (FreeSASA RSA)**: Flags buried required residues (``RSA < 0.15`` using
   Tien et al. 2013 theoretical maximum SASA) that a protein binder cannot physically reach.
4. **Paratope Span Feasibility**: Computes the exact 3D spatial diameter of ``required_epitope``;
   if the span exceeds ``max_paratope_span_A`` (default ``32.0 A`` for standard antibody/VHH/
   minibinder footprints), warns that a single monomer binder cannot bridge both ends simultaneously.
5. **N-Glycosylation Sequon Masking**: Scans target chains for canonical ``N-X-[S/T]`` (``X != P``)
   exposed sequons within ``8.0 A`` of the required epitope (common wet-lab epitope-masking failure).
6. **Objective / BehavioralRequirement Consistency**: Detects mutually exclusive scalar bounds
   across ``BehavioralRequirement`` specs (e.g., ``metric >= 0.80`` AND ``metric <= 0.60``).
7. **Auto-Reconciliation**: Emits a clean, physically reachable ``reconciled_required`` subset
   alongside ``dropped_required`` and exact conflict explanations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.surface import compute_sasa
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.utils import parse_epitope_spec
from demotic.planning.requirements import BehavioralRequirement
from demotic.theorems import TheoremCertificate, certify_spherical_separation
from demotic.types import AA3_TO_AA1

# Tien et al. (2013) PLoS ONE theoretical max Gly-X-Gly total SASA (A^2)
_TIEN_MAX_SASA: dict[str, float] = {
    "ALA": 129.0,
    "ARG": 274.0,
    "ASN": 195.0,
    "ASP": 193.0,
    "CYS": 167.0,
    "GLN": 225.0,
    "GLU": 223.0,
    "GLY": 104.0,
    "HIS": 224.0,
    "ILE": 197.0,
    "LEU": 201.0,
    "LYS": 236.0,
    "MET": 224.0,
    "PHE": 240.0,
    "PRO": 159.0,
    "SER": 155.0,
    "THR": 172.0,
    "TRP": 285.0,
    "TYR": 263.0,
    "VAL": 174.0,
}

ConflictKind = Literal[
    "direct_overlap",
    "steric_footprint_collision",
    "buried_required_residue",
    "paratope_span_exceeded",
    "glycan_sequon_masking",
    "disulfide_epitope_site",
    "objective_bound_contradiction",
    "generative_attractor_overlap",
]
ConflictSeverity = Literal["critical", "high", "medium", "low"]
SpecVerdict = Literal[
    "satisfiable",
    "satisfiable_after_reconciliation",
    "satisfiable_with_warnings",
    "unsatisfiable",
]


@dataclass(frozen=True)
class SpecConflict:
    """Single physical, geometric, biochemical, or logical specification conflict."""

    kind: ConflictKind
    severity: ConflictSeverity
    required_residue: str | None
    conflicting_entity: str
    distance_A: float | None
    detail: str
    recommended_fix: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "required_residue": self.required_residue,
            "conflicting_entity": self.conflicting_entity,
            "distance_A": None if self.distance_A is None else round(self.distance_A, 3),
            "detail": self.detail,
            "recommended_fix": self.recommended_fix,
        }


@dataclass(frozen=True)
class GlycanConeSite:
    """Directional N-glycan exclusion cone anchored on an exposed N-X-[S/T] Asn (GlycoSHIELD geometry)."""

    asn_label: str
    motif: str
    asn_rsa: float
    anchor_coord: tuple[float, float, float]
    axis_unit: tuple[float, float, float]
    core_radius_A: float
    cone_length_A: float
    cone_half_angle_deg: float
    masked_target_residues: tuple[str, ...]
    axis_source: Literal["cg_nd2", "fallback", "missing"] = "cg_nd2"

    def to_dict(self) -> dict[str, object]:
        return {
            "asn_label": self.asn_label,
            "motif": self.motif,
            "asn_rsa": round(self.asn_rsa, 4),
            "anchor_coord": [round(x, 3) for x in self.anchor_coord],
            "axis_unit": [round(x, 4) for x in self.axis_unit],
            "axis_source": self.axis_source,
            "core_radius_A": self.core_radius_A,
            "cone_length_A": self.cone_length_A,
            "cone_half_angle_deg": self.cone_half_angle_deg,
            "n_masked_target_residues": len(self.masked_target_residues),
            "masked_target_residues": list(self.masked_target_residues),
        }


@dataclass(frozen=True)
class GlycanShieldReport:
    """Full target-surface GlycoSHIELD cone mask identifying all glycan-occluded target residues."""

    target_name: str
    sites: tuple[GlycanConeSite, ...]
    masked_target_residues: tuple[str, ...]
    core_radius_A: float
    cone_length_A: float
    cone_half_angle_deg: float
    summary: str
    provenance: ProvenanceStamp | None = None
    indeterminate_sites: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "n_glycan_sites": len(self.sites),
            "n_masked_target_residues": len(self.masked_target_residues),
            "masked_target_residues": list(self.masked_target_residues),
            "indeterminate_sites": list(self.indeterminate_sites),
            "core_radius_A": self.core_radius_A,
            "cone_length_A": self.cone_length_A,
            "cone_half_angle_deg": self.cone_half_angle_deg,
            "sites": [s.to_dict() for s in self.sites],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Directional N-Glycan Shield Report (`{self.target_name}`)",
            "",
            f"- **Detected Glycan Sites:** `{len(self.sites)}` | **Masked Target Residues:** `{len(self.masked_target_residues)}`",
            f"- **Cone Geometry:** core sphere `{self.core_radius_A:.1f} A` + forward cone `{self.cone_length_A:.1f} A` (`+/-{self.cone_half_angle_deg:.0f} deg` along `CG->ND2`)",
            f"- **Summary:** {self.summary}",
        ]
        if self.sites:
            lines.extend(
                [
                    "",
                    "| Asn Site | Motif | RSA | Axis | Masked Residues |",
                    "| :--- | :--- | ---: | :--- | ---: |",
                ]
            )
            for s in self.sites:
                lines.append(
                    f"| `{s.asn_label}` | `{s.motif}` | {s.asn_rsa:.2f} | `{s.axis_source}` | {len(s.masked_target_residues)} |"
                )
        return "\n".join(lines)


@dataclass(frozen=True)
class BinderGlycanClashReport:
    """3D steric clash check of a docked/co-folded binder against target N-glycan cones."""

    complex_name: str
    n_glycan_sites: int
    n_clashing_binder_residues: int
    clashing_binder_residues: tuple[str, ...]
    clashes_by_site: dict[str, tuple[str, ...]]
    min_clearance_A: float | None
    verdict: Literal["clear", "marginal", "clashing", "indeterminate"]
    summary: str
    provenance: ProvenanceStamp | None = None
    indeterminate_sites: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "complex_name": self.complex_name,
            "n_glycan_sites": self.n_glycan_sites,
            "n_clashing_binder_residues": self.n_clashing_binder_residues,
            "clashing_binder_residues": list(self.clashing_binder_residues),
            "clashes_by_site": {k: list(v) for k, v in self.clashes_by_site.items()},
            "indeterminate_sites": list(self.indeterminate_sites),
            "min_clearance_A": None
            if self.min_clearance_A is None
            else round(self.min_clearance_A, 3),
            "verdict": self.verdict,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class DesignSpecAuditReport:
    """Pre-flight physical & logical satisfiability audit of a design specification."""

    target_name: str
    satisfiable: bool
    verdict: SpecVerdict
    min_sep_A: float
    max_paratope_span_A: float
    required_resolved: tuple[str, ...]
    forbidden_resolved: tuple[str, ...]
    reconciled_required: tuple[str, ...]
    dropped_required: tuple[str, ...]
    min_req_forb_distance_A: float | None
    required_span_A: float
    conflicts: tuple[SpecConflict, ...]
    warnings: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None
    hard_forbidden_resolved: tuple[str, ...] = ()
    spherical_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "satisfiable": self.satisfiable,
            "verdict": self.verdict,
            "min_sep_A": self.min_sep_A,
            "max_paratope_span_A": self.max_paratope_span_A,
            "required_resolved": list(self.required_resolved),
            "forbidden_resolved": list(self.forbidden_resolved),
            "hard_forbidden_resolved": list(self.hard_forbidden_resolved),
            "reconciled_required": list(self.reconciled_required),
            "dropped_required": list(self.dropped_required),
            "min_req_forb_distance_A": (
                None
                if self.min_req_forb_distance_A is None
                else round(self.min_req_forb_distance_A, 3)
            ),
            "required_span_A": round(self.required_span_A, 3),
            "n_conflicts": len(self.conflicts),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "warnings": list(self.warnings),
            "summary": self.summary,
            "spherical_certificate": (
                self.spherical_certificate.to_dict()
                if self.spherical_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Pre-Flight Design Spec Audit (`{self.target_name}`)",
            "",
            f"- **Satisfiable:** `{self.satisfiable}` | **Verdict:** `{self.verdict}`",
            f"- **Required Residues:** `{len(self.required_resolved)}` -> "
            f"**Reconciled:** `{len(self.reconciled_required)}` | **Dropped:** `{len(self.dropped_required)}`",
            f"- **Required Epitope Span:** `{self.required_span_A:.1f} A` "
            f"(limit `{self.max_paratope_span_A:.1f} A`)",
        ]
        if self.min_req_forb_distance_A is not None:
            lines.append(
                f"- **Min Required-to-Forbidden Distance:** `{self.min_req_forb_distance_A:.2f} A` "
                f"(steric floor `{self.min_sep_A:.1f} A`)"
            )
        lines.append(f"- **Summary:** {self.summary}")
        if self.conflicts:
            lines.extend(
                [
                    "",
                    "## Detected Conflicts",
                    "",
                    "| Severity | Kind | Required | Conflicting | Dist (A) | Detail |",
                    "| :--- | :--- | :--- | :--- | ---: | :--- |",
                ]
            )
            for c in self.conflicts:
                d_s = f"{c.distance_A:.2f}" if c.distance_A is not None else "n/a"
                lines.append(
                    f"| **{c.severity.upper()}** | `{c.kind}` | `{c.required_residue or '-'}` | "
                    f"`{c.conflicting_entity}` | {d_s} | {c.detail} |"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _residue_heavy_coords(pose: Pose) -> dict[int, np.ndarray]:
    """Return map from pose polymer residue index -> (M, 3) heavy-atom Cartesian coordinates."""
    arr = pose.to_atom_array()
    elem = np.char.upper(arr.element.astype(str))
    heavy = ~np.isin(elem, ["H", "D"])
    hetero = (
        np.asarray(arr.hetero, dtype=bool)
        if hasattr(arr, "hetero")
        else np.zeros(len(arr), dtype=bool)
    )
    coords = np.asarray(arr.coord, dtype=np.float64)
    chains = arr.chain_id.astype(str)
    res_ids = arr.res_id
    ins_arr = arr.ins_code.astype(str) if hasattr(arr, "ins_code") else np.full(len(res_ids), "")

    # Prefer polymer residues so heterogens/waters sharing chain:res_id never overwrite polymer indices
    lbl_to_idx: dict[str, int] = {}
    for r in pose.residues:
        if r.is_polymer:
            lbl_to_idx[r.pdb_label] = r.index
    for r in pose.residues:
        if r.pdb_label not in lbl_to_idx:
            lbl_to_idx[r.pdb_label] = r.index

    grouped: dict[int, list[int]] = defaultdict(list)
    for ai in range(len(arr)):
        if not heavy[ai]:
            continue
        lbl = f"{chains[ai]}:{int(res_ids[ai])}{ins_arr[ai].strip()}"
        ri = lbl_to_idx.get(lbl)
        if ri is not None and (not pose.residues[ri].is_polymer or not hetero[ai]):
            grouped[ri].append(ai)

    return {ri: coords[ais] for ri, ais in grouped.items()}


def _min_heavy_dist(c1: np.ndarray, c2: np.ndarray) -> float:
    diff = c1[:, None, :] - c2[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def _residue_named_atoms(pose: Pose) -> dict[int, dict[str, np.ndarray]]:
    """Map residue index -> ``{atom_name: (3,) coord}`` for heavy atoms (single pass, polymer-safe)."""
    arr = pose.to_atom_array()
    elem = np.char.upper(arr.element.astype(str))
    heavy = ~np.isin(elem, ["H", "D"])
    hetero = (
        np.asarray(arr.hetero, dtype=bool)
        if hasattr(arr, "hetero")
        else np.zeros(len(arr), dtype=bool)
    )
    coords = np.asarray(arr.coord, dtype=np.float64)
    chains = arr.chain_id.astype(str)
    res_ids = arr.res_id
    atom_names = np.char.strip(arr.atom_name.astype(str))
    ins_arr = arr.ins_code.astype(str) if hasattr(arr, "ins_code") else np.full(len(res_ids), "")

    lbl_to_idx: dict[str, int] = {}
    for r in pose.residues:
        if r.is_polymer:
            lbl_to_idx[r.pdb_label] = r.index
    for r in pose.residues:
        if r.pdb_label not in lbl_to_idx:
            lbl_to_idx[r.pdb_label] = r.index

    out: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    for ai in range(len(arr)):
        if not heavy[ai]:
            continue
        lbl = f"{chains[ai]}:{int(res_ids[ai])}{ins_arr[ai].strip()}"
        ri = lbl_to_idx.get(lbl)
        if ri is not None and (not pose.residues[ri].is_polymer or not hetero[ai]):
            aname = str(atom_names[ai]).upper()
            if aname not in out[ri]:
                out[ri][aname] = coords[ai]
    return out


def _are_peptide_bonded(
    i_prev: int,
    i_next: int,
    named_atoms: dict[int, dict[str, np.ndarray]],
) -> bool:
    """Verify physical peptide-bond connectivity C(i) -> N(i+1) <= 2.0 A (fallback CA-CA <= 4.2 A)."""
    a_prev = named_atoms.get(i_prev, {})
    a_next = named_atoms.get(i_next, {})
    if "C" in a_prev and "N" in a_next:
        return float(np.linalg.norm(a_prev["C"] - a_next["N"])) <= 2.0
    if "CA" in a_prev and "CA" in a_next:
        return float(np.linalg.norm(a_prev["CA"] - a_next["CA"])) <= 4.2
    return False


def _find_exposed_glycan_sequons(
    pose: Pose,
    named_atoms: dict[int, dict[str, np.ndarray]],
    rsa_map: dict[int, float],
    *,
    min_asn_rsa: float = 0.20,
) -> list[tuple[int, str]]:
    """Single canonical detector for exposed peptide-bonded ``N-X-[S/T]`` (``X != P``) sequons."""
    by_chain: dict[str, list[int]] = defaultdict(list)
    for res in pose.residues:
        if res.is_polymer:
            by_chain[res.chain_id].append(res.index)
    out: list[tuple[int, str]] = []
    for _ch, idxs in by_chain.items():
        for k in range(len(idxs) - 2):
            i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
            r0, r1, r2 = pose.residues[i0], pose.residues[i1], pose.residues[i2]
            a0 = AA3_TO_AA1.get(r0.res_name.split(":", 1)[0].upper(), "")
            a1 = AA3_TO_AA1.get(r1.res_name.split(":", 1)[0].upper(), "")
            a2 = AA3_TO_AA1.get(r2.res_name.split(":", 1)[0].upper(), "")
            if a0 != "N" or not a1 or a1 == "P" or a2 not in ("S", "T"):
                continue
            if not (
                _are_peptide_bonded(i0, i1, named_atoms)
                and _are_peptide_bonded(i1, i2, named_atoms)
            ):
                continue
            if rsa_map.get(i0, 0.0) >= float(min_asn_rsa):
                out.append((i0, f"{a0}{a1}{a2}"))
    return out


def _glycan_anchor_and_axis(
    ri: int,
    named_atoms: dict[int, dict[str, np.ndarray]],
    heavy_by_idx: dict[int, np.ndarray],
    chain_centroid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Literal["cg_nd2", "fallback", "missing"]]:
    """Compute physiological Asn glycan anchor (ND2) and outward unit axis (CG -> ND2) with provenance."""
    amap = named_atoms.get(ri, {})
    heavy = heavy_by_idx.get(ri)
    if "ND2" in amap:
        anchor = amap["ND2"]
    elif "CG" in amap:
        anchor = amap["CG"]
    elif "CA" in amap:
        anchor = amap["CA"]
    elif heavy is not None and len(heavy) > 0:
        anchor = np.mean(heavy, axis=0)
    else:
        return np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64), "missing"

    if "ND2" in amap and "CG" in amap:
        cand = amap["ND2"] - amap["CG"]
        norm = float(np.linalg.norm(cand))
        if norm > 0.1:
            return anchor, cand / norm, "cg_nd2"

    vec: np.ndarray | None = None
    if "ND2" in amap and "CA" in amap:
        cand = amap["ND2"] - amap["CA"]
        if float(np.linalg.norm(cand)) > 0.1:
            vec = cand
    if vec is None and heavy is not None and len(heavy) > 0 and "CA" in amap:
        cand = np.mean(heavy, axis=0) - amap["CA"]
        if float(np.linalg.norm(cand)) > 0.1:
            vec = cand
    if vec is None:
        cand = anchor - chain_centroid
        if float(np.linalg.norm(cand)) > 0.1:
            vec = cand
    if vec is None:
        return anchor, np.array([0.0, 0.0, 1.0], dtype=np.float64), "missing"
    return anchor, vec / float(np.linalg.norm(vec)), "fallback"


def _glycan_volume_clearance(
    pts: np.ndarray,
    anchor: np.ndarray,
    axis: np.ndarray,
    core_radius_A: float,
    cone_length_A: float,
    half_angle_rad: float,
) -> tuple[bool, float, float]:
    """Exact 3D clearance from atom array ``pts`` to ``Ball(anchor, core_r) U Cone(anchor, axis, L, theta)``.

    Returns ``(penetrates_volume, min_clearance_to_boundary_A, min_dist_to_anchor_A)``.
    """
    v = pts - anchor[None, :]
    d_sq = np.sum(v * v, axis=-1)
    d = np.sqrt(np.maximum(d_sq, 0.0))
    d_safe = np.maximum(d, 1e-12)
    z = v @ axis
    r = np.sqrt(np.maximum(d_sq - z * z, 0.0))
    cos_theta = math.cos(half_angle_rad)
    sin_theta = math.sin(half_angle_rad)
    cos_ang = z / d_safe

    in_core = d <= core_radius_A
    in_cone = (d <= cone_length_A) & (z >= 0.0) & (cos_ang >= cos_theta)
    inside = in_core | in_cone

    if bool(np.any(inside)):
        return True, 0.0, float(np.min(d))

    # Distance to core sphere surface
    d_core = np.maximum(0.0, d - core_radius_A)

    # Exact distance to truncated spherical cone {||v|| <= L, angle(v, axis) <= theta}
    t_lat = np.clip(z * cos_theta + r * sin_theta, 0.0, cone_length_A)
    dz_lat = z - t_lat * cos_theta
    dr_lat = r - t_lat * sin_theta
    d_lat = np.sqrt(dz_lat * dz_lat + dr_lat * dr_lat)
    d_cap = np.where(
        (z >= 0.0) & (cos_ang >= cos_theta), np.maximum(0.0, d - cone_length_A), np.inf
    )
    d_cone = np.minimum(d_lat, d_cap)

    clearance = float(np.min(np.minimum(d_core, d_cone)))
    return False, clearance, float(np.min(d))


def compute_glycan_cone_mask(
    target_pose: Pose,
    *,
    target_chains: Sequence[str] | None = None,
    explicit_sites: Sequence[str] = (),
    min_asn_rsa: float = 0.20,
    core_radius_A: float = 10.0,
    cone_length_A: float = 16.0,
    cone_half_angle_deg: float = 55.0,
    strict_asn_atoms: bool = False,
) -> GlycanShieldReport:
    """Compute directional GlycoSHIELD N-glycan occlusion cones along exposed ``N-X-[S/T]`` sequons.

    Models each exposed N-glycosylation site as a physical exclusion volume combining:
    - a ``core_radius_A`` (default ``10.0 A``) proximal sphere around Asn ``ND2``, plus
    - a ``cone_length_A`` (default ``16.0 A``) forward cone of half-angle ``cone_half_angle_deg``
      (default ``55 deg``) directed along the outward ``CG -> ND2`` covalent glycan axis.

    Unlike isotropic 8 A spheres, this directional model captures downstream target residues
    swept by mobile mammalian N-glycans (Tsai et al. 2024 / GlycoSHIELD).
    """
    if not math.isfinite(float(core_radius_A)) or float(core_radius_A) <= 0.0:
        raise ValueError(f"core_radius_A must be finite and > 0, got {core_radius_A}.")
    if not math.isfinite(float(cone_length_A)) or float(cone_length_A) < float(core_radius_A):
        raise ValueError(
            f"cone_length_A ({cone_length_A}) must be finite and >= core_radius_A ({core_radius_A})."
        )
    if not math.isfinite(float(cone_half_angle_deg)) or not (
        0.0 < float(cone_half_angle_deg) < 90.0
    ):
        raise ValueError(f"cone_half_angle_deg must be in (0, 90), got {cone_half_angle_deg}.")
    if not math.isfinite(float(min_asn_rsa)) or not (0.0 <= float(min_asn_rsa) <= 1.0):
        raise ValueError(f"min_asn_rsa must be in [0, 1], got {min_asn_rsa}.")

    all_chains = list(target_pose.chains)
    if target_chains is not None:
        t_chains = [str(c) for c in target_chains]
        missing = [c for c in t_chains if c not in all_chains]
        if missing:
            raise ValueError(f"target_chains {missing} not found in pose chains {all_chains}.")
        work_pose = (
            target_pose.extract_chains(t_chains)
            if set(t_chains) != set(all_chains)
            else target_pose
        )
    else:
        work_pose = target_pose

    heavy_by_idx = _residue_heavy_coords(work_pose)
    named_atoms = _residue_named_atoms(work_pose)
    per_res_sasa = compute_sasa(work_pose).per_residue
    rsa_map = _compute_rsa_map(work_pose, per_res_sasa)

    # Per-chain heavy centroid for fallback outward axis
    chain_centroids: dict[str, np.ndarray] = {}
    by_chain: dict[str, list[int]] = defaultdict(list)
    for res in work_pose.residues:
        if res.is_polymer:
            by_chain[res.chain_id].append(res.index)
    for ch, idxs in by_chain.items():
        pts = [heavy_by_idx[i] for i in idxs if i in heavy_by_idx]
        chain_centroids[ch] = np.mean(np.concatenate(pts, axis=0), axis=0) if pts else np.zeros(3)

    # Detect canonical exposed peptide-bonded N-X-[S/T] (X != P) sequons + explicit user-supplied sites
    site_motifs: dict[int, str] = dict(
        _find_exposed_glycan_sequons(
            work_pose, named_atoms, rsa_map, min_asn_rsa=float(min_asn_rsa)
        )
    )

    if explicit_sites:
        exp_indices = np.flatnonzero(parse_epitope_spec(work_pose, explicit_sites)).tolist()
        for ei in exp_indices:
            if ei not in site_motifs:
                r0 = work_pose.residues[ei]
                a0 = AA3_TO_AA1.get(r0.res_name.split(":", 1)[0].upper(), "X")
                site_motifs[ei] = f"{a0}*(explicit)"

    half_rad = math.radians(float(cone_half_angle_deg))
    sites: list[GlycanConeSite] = []
    all_masked_idx: set[int] = set()
    indet_sites: list[str] = []

    for si in sorted(site_motifs):
        res_n = work_pose.residues[si]
        anchor, axis, axis_src = _glycan_anchor_and_axis(
            si, named_atoms, heavy_by_idx, chain_centroids.get(res_n.chain_id, np.zeros(3))
        )
        if strict_asn_atoms and axis_src != "cg_nd2":
            indet_sites.append(res_n.pdb_label)
            continue
        masked_here: list[int] = []
        for res in work_pose.residues:
            if not res.is_polymer:
                continue
            pts = heavy_by_idx.get(res.index)
            if pts is None or len(pts) == 0:
                continue
            inside, _clr, _d = _glycan_volume_clearance(
                pts, anchor, axis, float(core_radius_A), float(cone_length_A), half_rad
            )
            if inside:
                masked_here.append(res.index)
                all_masked_idx.add(res.index)

        sites.append(
            GlycanConeSite(
                asn_label=res_n.pdb_label,
                motif=site_motifs[si],
                asn_rsa=rsa_map.get(si, 0.0),
                anchor_coord=(float(anchor[0]), float(anchor[1]), float(anchor[2])),
                axis_unit=(float(axis[0]), float(axis[1]), float(axis[2])),
                core_radius_A=float(core_radius_A),
                cone_length_A=float(cone_length_A),
                cone_half_angle_deg=float(cone_half_angle_deg),
                masked_target_residues=tuple(work_pose.residues[i].pdb_label for i in masked_here),
                axis_source=axis_src,
            )
        )

    masked_lbls = tuple(work_pose.residues[i].pdb_label for i in sorted(all_masked_idx))
    if indet_sites:
        summary = (
            f"INDETERMINATE glycan cone axis at {indet_sites} (missing Asn CG/ND2 atoms under strict_asn_atoms=True); "
            f"evaluated {len(sites)} valid site(s) masking {len(masked_lbls)} target residue(s)."
        )
    elif sites:
        summary = (
            f"Detected {len(sites)} exposed N-glycan cone site(s) masking {len(masked_lbls)} target residue(s) "
            f"(core={core_radius_A:.1f} A, cone={cone_length_A:.1f} A @ +/-{cone_half_angle_deg:.0f} deg). "
            "Pass `masked_target_residues` as `hard_forbidden` in `audit_design_spec`/`repair_design_spec`."
        )
    else:
        summary = "No exposed N-glycosylation sequons detected on target chains."

    prov = capture_provenance(
        input_sha256=hash_pose(work_pose),
        parameters={
            "n_sites": len(sites),
            "n_indeterminate": len(indet_sites),
            "core_radius_A": float(core_radius_A),
            "cone_length_A": float(cone_length_A),
            "cone_half_angle_deg": float(cone_half_angle_deg),
            "strict_asn_atoms": bool(strict_asn_atoms),
        },
        device="cpu",
    )
    return GlycanShieldReport(
        target_name=work_pose.name,
        sites=tuple(sites),
        masked_target_residues=masked_lbls,
        core_radius_A=float(core_radius_A),
        cone_length_A=float(cone_length_A),
        cone_half_angle_deg=float(cone_half_angle_deg),
        summary=summary,
        provenance=prov,
        indeterminate_sites=tuple(indet_sites),
    )


def check_binder_glycan_clash(
    complex_pose: Pose,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
    *,
    explicit_sites: Sequence[str] = (),
    min_asn_rsa: float = 0.20,
    core_radius_A: float = 10.0,
    cone_length_A: float = 16.0,
    cone_half_angle_deg: float = 55.0,
    marginal_buffer_A: float = 2.0,
    strict_asn_atoms: bool = False,
) -> BinderGlycanClashReport:
    """Check whether any binder residue penetrates target N-glycan cones (unbound target SASA)."""
    t_chains = [str(c) for c in target_chains]
    b_chains = [str(c) for c in binder_chains]
    if not t_chains or not b_chains:
        raise ValueError("Both target_chains and binder_chains must be non-empty.")
    overlap = set(t_chains) & set(b_chains)
    if overlap:
        raise ValueError(f"target_chains and binder_chains overlap on {sorted(overlap)}.")
    missing = [c for c in (t_chains + b_chains) if c not in set(complex_pose.chains)]
    if missing:
        raise ValueError(
            f"Chains {missing} not found in complex pose chains {list(complex_pose.chains)}."
        )

    # Compute glycan sites on UNBOUND target chains so binder occlusion cannot hide exposed Asns!
    shield = compute_glycan_cone_mask(
        complex_pose,
        target_chains=t_chains,
        explicit_sites=explicit_sites,
        min_asn_rsa=min_asn_rsa,
        core_radius_A=core_radius_A,
        cone_length_A=cone_length_A,
        cone_half_angle_deg=cone_half_angle_deg,
        strict_asn_atoms=strict_asn_atoms,
    )
    if shield.indeterminate_sites and not shield.sites:
        return BinderGlycanClashReport(
            complex_name=complex_pose.name,
            n_glycan_sites=len(shield.indeterminate_sites),
            n_clashing_binder_residues=0,
            clashing_binder_residues=(),
            clashes_by_site={},
            min_clearance_A=None,
            verdict="indeterminate",
            summary=(
                f"INDETERMINATE: glycan site(s) {list(shield.indeterminate_sites)} lack Asn CG/ND2 atoms "
                "required to define a physical directional glycan cone (strict_asn_atoms=True)."
            ),
            provenance=capture_provenance(
                input_sha256=hash_pose(complex_pose),
                parameters={"n_indeterminate": len(shield.indeterminate_sites)},
                device="cpu",
            ),
            indeterminate_sites=shield.indeterminate_sites,
        )
    if not shield.sites:
        return BinderGlycanClashReport(
            complex_name=complex_pose.name,
            n_glycan_sites=0,
            n_clashing_binder_residues=0,
            clashing_binder_residues=(),
            clashes_by_site={},
            min_clearance_A=None,
            verdict="clear",
            summary="Target has zero exposed N-glycan sites; binder is glycan-clear.",
            provenance=capture_provenance(
                input_sha256=hash_pose(complex_pose), parameters={"n_sites": 0}, device="cpu"
            ),
        )

    heavy_by_idx = _residue_heavy_coords(complex_pose)
    b_set = set(b_chains)
    binder_res = [r for r in complex_pose.residues if r.chain_id in b_set and r.is_polymer]
    half_rad = math.radians(float(cone_half_angle_deg))

    clashing_indices: set[int] = set()
    clashes_by_site: dict[str, tuple[str, ...]] = {}
    min_clr: float | None = None

    for site in shield.sites:
        anchor = np.asarray(site.anchor_coord, dtype=np.float64)
        axis = np.asarray(site.axis_unit, dtype=np.float64)
        site_clashes: list[str] = []
        for res in binder_res:
            pts = heavy_by_idx.get(res.index)
            if pts is None or len(pts) == 0:
                continue
            inside, clr, _d = _glycan_volume_clearance(
                pts, anchor, axis, float(core_radius_A), float(cone_length_A), half_rad
            )
            min_clr = clr if min_clr is None else min(min_clr, clr)
            if inside:
                clashing_indices.add(res.index)
                site_clashes.append(res.pdb_label)
        if site_clashes:
            clashes_by_site[site.asn_label] = tuple(site_clashes)

    clashing_lbls = tuple(complex_pose.residues[i].pdb_label for i in sorted(clashing_indices))
    if clashing_lbls:
        verdict: Literal["clear", "marginal", "clashing", "indeterminate"] = "clashing"
        summary = (
            f"GLYCAN CLASH: {len(clashing_lbls)} binder residue(s) penetrate target N-glycan exclusion volume "
            f"across {len(clashes_by_site)} site(s) ({list(clashes_by_site.keys())}); binding is sterically blocked "
            "on glycosylated native target."
        )
    elif shield.indeterminate_sites:
        verdict = "indeterminate"
        summary = (
            f"INDETERMINATE: no clash on {len(shield.sites)} resolved site(s), but {list(shield.indeterminate_sites)} "
            "lack Asn CG/ND2 atoms under strict_asn_atoms=True."
        )
    elif min_clr is not None and min_clr <= float(marginal_buffer_A):
        verdict = "marginal"
        summary = (
            f"Binder avoids direct N-glycan cone penetration but passes within {min_clr:.2f} A "
            f"(<= {marginal_buffer_A:.1f} A buffer) of a target glycan envelope."
        )
    else:
        verdict = "clear"
        clr_s = f"{min_clr:.2f} A" if min_clr is not None else "n/a"
        summary = f"Binder clears all {len(shield.sites)} target N-glycan cone(s) (min clearance={clr_s})."

    return BinderGlycanClashReport(
        complex_name=complex_pose.name,
        n_glycan_sites=len(shield.sites),
        n_clashing_binder_residues=len(clashing_lbls),
        clashing_binder_residues=clashing_lbls,
        clashes_by_site=clashes_by_site,
        min_clearance_A=min_clr,
        verdict=verdict,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(complex_pose),
            parameters={
                "target_chains": t_chains,
                "binder_chains": b_chains,
                "n_clashing": len(clashing_lbls),
                "strict_asn_atoms": bool(strict_asn_atoms),
                "verdict": verdict,
            },
            device="cpu",
        ),
        indeterminate_sites=shield.indeterminate_sites,
    )


def _check_requirement_bounds(requirements: Sequence[BehavioralRequirement]) -> list[SpecConflict]:
    """Detect mutually exclusive scalar bounds across BehavioralRequirements sharing state, observable, unit & condition."""
    by_key: dict[tuple[str, str, str, str], list[BehavioralRequirement]] = defaultdict(list)
    conflicts: list[SpecConflict] = []
    for req in requirements:
        if not math.isfinite(float(req.threshold)):
            conflicts.append(
                SpecConflict(
                    kind="objective_bound_contradiction",
                    severity="critical",
                    required_residue=None,
                    conflicting_entity=f"{req.state_id}:{req.observable} ({req.req_id})",
                    distance_A=None,
                    detail=f"Requirement `{req.req_id}` has non-finite threshold {req.threshold!r}.",
                    recommended_fix="Supply a finite numeric threshold.",
                )
            )
            continue
        by_key[
            (req.state_id, req.observable, req.unit.strip(), req.condition_summary.strip())
        ].append(req)

    for (st, obs, unit, cond), group in by_key.items():
        lo_val, lo_strict, lo_id = -math.inf, False, ""
        hi_val, hi_strict, hi_id = math.inf, False, ""
        for r in group:
            t = float(r.threshold)
            if r.op in (">=", ">"):
                is_s = r.op == ">"
                if t > lo_val or (t == lo_val and is_s and not lo_strict):
                    lo_val, lo_strict, lo_id = t, is_s, r.req_id
            elif r.op in ("<=", "<"):
                is_s = r.op == "<"
                if t < hi_val or (t == hi_val and is_s and not hi_strict):
                    hi_val, hi_strict, hi_id = t, is_s, r.req_id

        if lo_val > hi_val or (lo_val == hi_val and (lo_strict or hi_strict)):
            lo_op = ">" if lo_strict else ">="
            hi_op = "<" if hi_strict else "<="
            conflicts.append(
                SpecConflict(
                    kind="objective_bound_contradiction",
                    severity="critical",
                    required_residue=None,
                    conflicting_entity=f"{st}:{obs} [{unit}, {cond}] ({lo_id} vs {hi_id})",
                    distance_A=None,
                    detail=(
                        f"Mutually exclusive scalar requirements on `{st}:{obs}` ({unit}, {cond}): "
                        f"`{lo_id}` requires {lo_op} {lo_val} while `{hi_id}` requires {hi_op} {hi_val}."
                    ),
                    recommended_fix="Reconcile conflicting lower/upper bounds before running optimization.",
                )
            )
    return conflicts


def audit_design_spec(
    target_pose: Pose,
    *,
    required_epitope: Sequence[str] = (),
    forbidden_patches: Sequence[str] = (),
    hard_forbidden: Sequence[str] = (),
    min_sep_A: float = 10.0,
    min_required_rsa: float = 0.15,
    max_paratope_span_A: float = 32.0,
    glycan_proximity_A: float = 8.0,
    use_glycan_cone: bool = True,
    glycan_cone_length_A: float = 16.0,
    glycan_cone_half_angle_deg: float = 55.0,
    requirements: Sequence[BehavioralRequirement] = (),
    binder_length_range: tuple[int, int] | None = None,
    strict: bool = False,
) -> DesignSpecAuditReport:
    """Audit a target + epitope/forbidden/objective spec for 3D physical & logical satisfiability.

    Enforces strict physical constraint precedence ``hard_forbidden > required_epitope >
    forbidden_patches`` (soft): covalent glycan shields and catalytic/essential hard-forbidden
    patches are never relaxed; conflicting required residues yield first. Also attaches a
    Lean-4-derived ``spherical_certificate`` (``Formal/Geometry/SphericalSeparation.lean``).
    """
    if not math.isfinite(float(min_sep_A)) or float(min_sep_A) < 0.0:
        raise ValueError(f"min_sep_A must be finite and >= 0, got {min_sep_A}.")
    if not math.isfinite(float(max_paratope_span_A)) or float(max_paratope_span_A) <= 0.0:
        raise ValueError(f"max_paratope_span_A must be finite and > 0, got {max_paratope_span_A}.")
    if not math.isfinite(float(min_required_rsa)) or not (0.0 <= float(min_required_rsa) <= 1.0):
        raise ValueError(f"min_required_rsa must be finite in [0, 1], got {min_required_rsa}.")

    req_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, required_epitope)).tolist()
        if required_epitope
        else []
    )
    soft_forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, forbidden_patches)).tolist()
        if forbidden_patches
        else []
    )
    hard_forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, hard_forbidden)).tolist()
        if hard_forbidden
        else []
    )
    hard_forb_set = set(hard_forb_indices)
    forb_indices = list(dict.fromkeys([*hard_forb_indices, *soft_forb_indices]))

    req_labels = tuple(target_pose.residues[i].pdb_label for i in req_indices)
    forb_labels = tuple(target_pose.residues[i].pdb_label for i in forb_indices)
    hard_forb_labels = tuple(target_pose.residues[i].pdb_label for i in hard_forb_indices)

    heavy_by_idx = _residue_heavy_coords(target_pose)
    conflicts: list[SpecConflict] = []
    warnings: list[str] = []
    dropped_set: set[int] = set()

    # 1 & 2. Direct overlap & 3D steric footprint collision (hard_forbidden > required > soft_forbidden)
    forb_set = set(forb_indices)
    min_rf_dist: float | None = None
    for ri in req_indices:
        r_lbl = target_pose.residues[ri].pdb_label
        if ri in forb_set:
            dropped_set.add(ri)
            min_rf_dist = 0.0
            is_hard = ri in hard_forb_set
            conflicts.append(
                SpecConflict(
                    kind="direct_overlap",
                    severity="critical",
                    required_residue=r_lbl,
                    conflicting_entity=f"{r_lbl} [HARD_FORBIDDEN]" if is_hard else r_lbl,
                    distance_A=0.0,
                    detail=(
                        f"Residue {r_lbl} is in both `required_epitope` and `hard_forbidden` "
                        "(precedence: hard_forbidden > required; required residue MUST be dropped)."
                        if is_hard
                        else f"Residue {r_lbl} is simultaneously in `required_epitope` and `forbidden_patches`."
                    ),
                    recommended_fix=(
                        f"Drop {r_lbl} from required_epitope (`hard_forbidden` cannot be relaxed)."
                        if is_hard
                        else f"Remove {r_lbl} from either required_epitope or forbidden_patches."
                    ),
                )
            )
            continue

        c_req = heavy_by_idx.get(ri)
        if c_req is None or not forb_indices:
            continue
        # Check hard_forbidden FIRST so a hard-forbidden steric collision is NEVER masked by a closer soft-forbidden site!
        nearest_hard_d = math.inf
        nearest_hard_fi = -1
        for fi in hard_forb_indices:
            c_forb = heavy_by_idx.get(fi)
            if c_forb is None:
                continue
            d = _min_heavy_dist(c_req, c_forb)
            if d < nearest_hard_d:
                nearest_hard_d = d
                nearest_hard_fi = fi

        nearest_soft_d = math.inf
        nearest_soft_fi = -1
        for fi in soft_forb_indices:
            c_forb = heavy_by_idx.get(fi)
            if c_forb is None:
                continue
            d = _min_heavy_dist(c_req, c_forb)
            if d < nearest_soft_d:
                nearest_soft_d = d
                nearest_soft_fi = fi

        nearest_any_d = min(nearest_hard_d, nearest_soft_d)
        if math.isfinite(nearest_any_d):
            min_rf_dist = nearest_any_d if min_rf_dist is None else min(min_rf_dist, nearest_any_d)

        if (
            math.isfinite(nearest_hard_d)
            and nearest_hard_d < float(min_sep_A)
            and nearest_hard_fi >= 0
        ):
            dropped_set.add(ri)
            nearest_lbl = target_pose.residues[nearest_hard_fi].pdb_label
            conflicts.append(
                SpecConflict(
                    kind="steric_footprint_collision",
                    severity="critical",
                    required_residue=r_lbl,
                    conflicting_entity=f"{nearest_lbl} [HARD_FORBIDDEN]",
                    distance_A=nearest_hard_d,
                    detail=(
                        f"Required residue {r_lbl} is only {nearest_hard_d:.2f} A from HARD_FORBIDDEN residue "
                        f"{nearest_lbl} (< min_sep_A={min_sep_A:.1f} A steric footprint floor)."
                    ),
                    recommended_fix=(
                        f"Drop {r_lbl} from required_epitope (hard_forbidden {nearest_lbl} cannot be relaxed)."
                    ),
                )
            )
        elif (
            math.isfinite(nearest_soft_d)
            and nearest_soft_d < float(min_sep_A)
            and nearest_soft_fi >= 0
        ):
            dropped_set.add(ri)
            nearest_lbl = target_pose.residues[nearest_soft_fi].pdb_label
            conflicts.append(
                SpecConflict(
                    kind="steric_footprint_collision",
                    severity="critical",
                    required_residue=r_lbl,
                    conflicting_entity=nearest_lbl,
                    distance_A=nearest_soft_d,
                    detail=(
                        f"Required residue {r_lbl} is only {nearest_soft_d:.2f} A from forbidden residue "
                        f"{nearest_lbl} (< min_sep_A={min_sep_A:.1f} A steric footprint floor)."
                    ),
                    recommended_fix=(
                        f"Drop {r_lbl} from required_epitope or relax forbidden patch around {nearest_lbl}."
                    ),
                )
            )

    # 3. Solvent accessibility (FreeSASA RSA) check on required residues
    sasa_res = compute_sasa(target_pose)
    per_res_sasa = sasa_res.per_residue
    for ri in req_indices:
        res_obj = target_pose.residues[ri]
        base_name = res_obj.res_name.split(":", 1)[0].upper()
        max_sasa = _TIEN_MAX_SASA.get(base_name, 200.0)
        rsa = float(per_res_sasa[ri]) / max_sasa if ri < len(per_res_sasa) else 0.0
        if rsa < float(min_required_rsa):
            if rsa < 0.05:
                dropped_set.add(ri)
            sev: ConflictSeverity = "critical" if rsa < 0.05 else "high"
            conflicts.append(
                SpecConflict(
                    kind="buried_required_residue",
                    severity=sev,
                    required_residue=res_obj.pdb_label,
                    conflicting_entity=f"RSA={rsa:.3f}",
                    distance_A=None,
                    detail=(
                        f"Required residue {res_obj.pdb_label} ({base_name}) is solvent-buried "
                        f"(RSA={rsa:.2f} < {min_required_rsa:.2f}); a binder cannot directly contact it."
                    ),
                    recommended_fix=(
                        f"Replace {res_obj.pdb_label} with an adjacent surface-exposed neighbor (RSA >= 0.25)."
                    ),
                )
            )

    # 4. 3D spatial span check across required epitope residues (using aligned filtered index list!)
    valid_req_indices = [ri for ri in req_indices if ri in heavy_by_idx]
    req_centroids = [np.mean(heavy_by_idx[ri], axis=0) for ri in valid_req_indices]
    req_span = 0.0
    if len(req_centroids) >= 2:
        pts = np.stack(req_centroids, axis=0)
        dmat = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1))
        i_max, j_max = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
        req_span = float(dmat[i_max, j_max])
        if req_span > float(max_paratope_span_A):
            r_a = target_pose.residues[valid_req_indices[int(i_max)]].pdb_label
            r_b = target_pose.residues[valid_req_indices[int(j_max)]].pdb_label
            conflicts.append(
                SpecConflict(
                    kind="paratope_span_exceeded",
                    severity="high",
                    required_residue=r_a,
                    conflicting_entity=r_b,
                    distance_A=req_span,
                    detail=(
                        f"Required epitope spans {req_span:.1f} A ({r_a} <-> {r_b}), exceeding single-binder "
                        f"paratope limit ({max_paratope_span_A:.1f} A)."
                    ),
                    recommended_fix=(
                        "Split required_epitope into a single contiguous patch (<= 28 A) or use a biparatopic format."
                    ),
                )
            )

    # 5. Exposed N-linked glycosylation sequon masking (directional GlycoSHIELD cone + core sphere)
    if req_indices:
        named_atoms = _residue_named_atoms(target_pose)
        rsa_map_audit = _compute_rsa_map(target_pose, per_res_sasa)
        by_chain: dict[str, list[int]] = defaultdict(list)
        for r in target_pose.residues:
            if r.is_polymer:
                by_chain[r.chain_id].append(r.index)
        chain_centroids: dict[str, np.ndarray] = {}
        for ch, ch_idxs in by_chain.items():
            pts_c = [heavy_by_idx[i] for i in ch_idxs if i in heavy_by_idx]
            chain_centroids[ch] = (
                np.mean(np.concatenate(pts_c, axis=0), axis=0) if pts_c else np.zeros(3)
            )
        sequon_indices = _find_exposed_glycan_sequons(
            target_pose, named_atoms, rsa_map_audit, min_asn_rsa=0.20
        )
        cone_len = max(float(glycan_proximity_A), float(glycan_cone_length_A))
        half_rad = math.radians(float(glycan_cone_half_angle_deg))
        for si, motif in sequon_indices:
            c_seq = heavy_by_idx.get(si)
            if c_seq is None:
                continue
            s_res = target_pose.residues[si]
            s_lbl = s_res.pdb_label
            anchor, axis, _axis_src = (
                _glycan_anchor_and_axis(
                    si, named_atoms, heavy_by_idx, chain_centroids.get(s_res.chain_id, np.zeros(3))
                )
                if use_glycan_cone
                else (np.mean(c_seq, axis=0), np.array([0.0, 0.0, 1.0]), "fallback")
            )
            best_d = math.inf
            best_r = ""
            cone_hit = False
            for ri in req_indices:
                c_req = heavy_by_idx.get(ri)
                if c_req is None:
                    continue
                d_sph = _min_heavy_dist(c_seq, c_req)
                in_vol = d_sph <= float(glycan_proximity_A)
                if not in_vol and use_glycan_cone:
                    in_cone, _clr, d_anc = _glycan_volume_clearance(
                        c_req, anchor, axis, float(glycan_proximity_A), cone_len, half_rad
                    )
                    if in_cone:
                        in_vol = True
                        d_sph = min(d_sph, d_anc)
                if in_vol and d_sph < best_d:
                    best_d = d_sph
                    best_r = target_pose.residues[ri].pdb_label
                    cone_hit = True
            if cone_hit:
                conflicts.append(
                    SpecConflict(
                        kind="glycan_sequon_masking",
                        severity="medium",
                        required_residue=best_r,
                        conflicting_entity=f"{s_lbl} ({motif})",
                        distance_A=best_d,
                        detail=(
                            f"Exposed N-glycosylation sequon `{motif}` at {s_lbl} shields required residue "
                            f"{best_r} (dist={best_d:.1f} A, "
                            f"{'directional cone' if use_glycan_cone else 'core sphere'}): "
                            "bulky N-glycans in mammalian expression may block binder access."
                        ),
                        recommended_fix=(
                            "Run `compute_glycan_cone_mask` and pass masked residues as `hard_forbidden`, "
                            "or verify target glycosylation state (PNGaseF / UniProt)."
                        ),
                    )
                )

    # 6. Disulfide check on required epitope sites (single call!)
    if req_indices:
        ds_bonds = find_disulfides(target_pose)
        ds_idxs = {b.res_i for b in ds_bonds} | {b.res_j for b in ds_bonds}
        for ri in req_indices:
            if ri in ds_idxs:
                lbl = target_pose.residues[ri].pdb_label
                conflicts.append(
                    SpecConflict(
                        kind="disulfide_epitope_site",
                        severity="low",
                        required_residue=lbl,
                        conflicting_entity="disulfide_bond",
                        distance_A=0.0,
                        detail=f"Required epitope residue {lbl} participates in a structural target disulfide bond.",
                        recommended_fix="Expect low backbone plasticity at this site during docking/co-folding.",
                    )
                )
                warnings.append(
                    f"Required epitope residue {lbl} is part of a structural target disulfide bond "
                    "(rigid backbone; expect low induced-fit plasticity)."
                )

    # 7. Scalar BehavioralRequirement bound consistency
    obj_conflicts = _check_requirement_bounds(requirements)
    conflicts.extend(obj_conflicts)

    # 7b. Generative binder-length attractor check (e.g. BoltzGen 73-76 aa human ubiquitin attractor)
    if binder_length_range is not None:
        lo_len, hi_len = int(binder_length_range[0]), int(binder_length_range[1])
        if lo_len <= 0 or hi_len < lo_len:
            raise ValueError(
                f"binder_length_range must satisfy 0 < min <= max, got {binder_length_range!r}."
            )
        if lo_len <= 76 and hi_len >= 73:
            conflicts.append(
                SpecConflict(
                    kind="generative_attractor_overlap",
                    severity="medium",
                    required_residue=None,
                    conflicting_entity=f"binder_length={lo_len}..{hi_len} aa (ubiquitin 73..76 aa)",
                    distance_A=None,
                    detail=(
                        f"Requested binder length range {lo_len}..{hi_len} aa overlaps the 73..76 aa "
                        "human ubiquitin generative memorization attractor (observed in diffusion/BoltzGen runs)."
                    ),
                    recommended_fix=(
                        "Shift binder length window off 73..76 aa (e.g., 50..64 aa miniprotein or 110..130 aa VHH) "
                        "and run `screen_self_similarity` against the human proteome."
                    ),
                )
            )
            warnings.append(
                f"Binder length window {lo_len}..{hi_len} aa overlaps the 73..76 aa ubiquitin memorization attractor."
            )

    reconciled_idx = [ri for ri in req_indices if ri not in dropped_set]
    reconciled_lbls = tuple(target_pose.residues[ri].pdb_label for ri in reconciled_idx)
    dropped_lbls = tuple(
        target_pose.residues[ri].pdb_label for ri in req_indices if ri in dropped_set
    )

    has_obj_contradiction = len(obj_conflicts) > 0
    has_blocking = any(c.severity in ("critical", "high") for c in conflicts)
    has_non_critical = any(c.severity in ("high", "medium") for c in conflicts)

    if has_obj_contradiction:
        satisfiable = False
        verdict: SpecVerdict = "unsatisfiable"
    elif req_indices and not reconciled_idx or strict and has_blocking:
        satisfiable = False
        verdict = "unsatisfiable"
    elif dropped_lbls:
        satisfiable = True
        verdict = "satisfiable_after_reconciliation"
        warnings.append(
            f"Dropped {len(dropped_lbls)}/{len(req_labels)} conflicting/buried required residue(s) "
            f"({list(dropped_lbls[:5])}); use `reconciled_required` ({len(reconciled_lbls)} residues) "
            "before launching GPU generation."
        )
    elif has_non_critical:
        satisfiable = True
        verdict = "satisfiable_with_warnings"
    else:
        satisfiable = True
        verdict = "satisfiable"

    if not satisfiable:
        summary = (
            f"UNSATISFIABLE specification ({len(conflicts)} conflict(s)): DO NOT launch GPU generation "
            "until conflicting epitope/forbidden patches or contradictory objective bounds are resolved."
        )
    elif verdict == "satisfiable_after_reconciliation":
        summary = (
            f"Original specification had {len(dropped_lbls)} physically impossible required residue(s); "
            f"reconciled subset retains {len(reconciled_lbls)}/{len(req_labels)} reachable residue(s)."
        )
    elif verdict == "satisfiable_with_warnings":
        summary = (
            f"Specification is physically satisfiable with {len(conflicts)} warning(s) "
            "(check accessibility, paratope span, or glycan shielding)."
        )
    else:
        summary = (
            f"Specification passed all pre-flight checks ({len(req_labels)} required, "
            f"{len(forb_labels)} forbidden, span={req_span:.1f} A)."
        )

    # 8. Lean-4 Spherical Separation Certificate (Formal/Geometry/SphericalSeparation.lean)
    # By triangle inequality, a binder ball of radius rho covering R and keeping clearance >= min_sep_A
    # outside its steric boundary from forbidden sites F requires ||f - center|| >= rho + min_sep_A!
    spherical_cert: TheoremCertificate | None = None
    if req_centroids:
        binder_r = float(max_paratope_span_A) / 2.0
        forb_centroids = [
            np.mean(heavy_by_idx[fi], axis=0).tolist() for fi in forb_indices if fi in heavy_by_idx
        ]
        spherical_cert = certify_spherical_separation(
            [c.tolist() for c in req_centroids],
            forb_centroids,
            binder_radius_A=binder_r,
            exclusion_radius_A=binder_r + float(min_sep_A),
        )

    prov = capture_provenance(
        input_sha256=hash_pose(target_pose),
        parameters={
            "n_required": len(req_labels),
            "n_forbidden": len(forb_labels),
            "n_hard_forbidden": len(hard_forb_labels),
            "min_sep_A": min_sep_A,
            "satisfiable": satisfiable,
        },
        device="cpu",
    )
    return DesignSpecAuditReport(
        target_name=target_pose.name,
        satisfiable=satisfiable,
        verdict=verdict,
        min_sep_A=float(min_sep_A),
        max_paratope_span_A=float(max_paratope_span_A),
        required_resolved=req_labels,
        forbidden_resolved=forb_labels,
        reconciled_required=reconciled_lbls,
        dropped_required=dropped_lbls,
        min_req_forb_distance_A=min_rf_dist,
        required_span_A=req_span,
        conflicts=tuple(conflicts),
        warnings=tuple(warnings),
        summary=summary,
        provenance=prov,
        hard_forbidden_resolved=hard_forb_labels,
        spherical_certificate=spherical_cert,
    )


SpecChangeKind = Literal[
    "dropped_direct_overlap",
    "dropped_steric_collision",
    "dropped_soft_forbidden_conflict",
    "replaced_buried_residue",
    "dropped_buried_residue",
    "trimmed_paratope_span",
    "dropped_glycan_masked",
    "reconciled_requirement_bound",
    "dropped_non_finite_requirement",
]


@dataclass(frozen=True)
class SpecChange:
    """Single auditable modification made by ``repair_design_spec``."""

    change_kind: SpecChangeKind
    target: str
    replacement: str | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "change_kind": self.change_kind,
            "target": self.target,
            "replacement": self.replacement,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RepairedDesignSpec:
    """Canonical, SHA-256-fingerprinted design specification produced by ``repair_design_spec``."""

    target_name: str
    required_epitope: tuple[str, ...]
    forbidden_patches: tuple[str, ...]
    requirements: tuple[BehavioralRequirement, ...]
    min_sep_A: float
    max_paratope_span_A: float
    spec_sha256: str
    hard_forbidden: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "required_epitope": list(self.required_epitope),
            "forbidden_patches": list(self.forbidden_patches),
            "hard_forbidden": list(self.hard_forbidden),
            "requirements": [r.to_dict() for r in self.requirements],
            "min_sep_A": self.min_sep_A,
            "max_paratope_span_A": self.max_paratope_span_A,
            "spec_sha256": self.spec_sha256,
        }

    def to_yaml(self) -> str:
        """Render the repaired design specification as valid YAML 1.2 (all scalars safely quoted)."""
        import json as _json

        def _q(val: object) -> str:
            return _json.dumps(str(val))

        lines = [
            f"target_name: {_q(self.target_name)}",
            f"spec_sha256: {_q(self.spec_sha256)}",
            f"min_sep_A: {self.min_sep_A}",
            f"max_paratope_span_A: {self.max_paratope_span_A}",
            "required_epitope:",
        ]
        if self.required_epitope:
            for r in self.required_epitope:
                lines.append(f"  - {_q(r)}")
        else:
            lines[-1] = "required_epitope: []"
        lines.append("forbidden_patches:")
        if self.forbidden_patches:
            for f in self.forbidden_patches:
                lines.append(f"  - {_q(f)}")
        else:
            lines[-1] = "forbidden_patches: []"
        lines.append("hard_forbidden:")
        if self.hard_forbidden:
            for hf in self.hard_forbidden:
                lines.append(f"  - {_q(hf)}")
        else:
            lines[-1] = "hard_forbidden: []"
        lines.append("requirements:")
        if self.requirements:
            for req in self.requirements:
                lines.extend(
                    [
                        f"  - req_id: {_q(req.req_id)}",
                        f"    description: {_q(req.description)}",
                        f"    state_id: {_q(req.state_id)}",
                        f"    observable: {_q(req.observable)}",
                        f"    op: {_q(req.op)}",
                        f"    threshold: {req.threshold}",
                        f"    unit: {_q(req.unit)}",
                        f"    condition_summary: {_q(req.condition_summary)}",
                        f"    priority: {_q(req.priority)}",
                        f"    evaluable_in_silico: {'true' if req.evaluable_in_silico else 'false'}",
                    ]
                )
        else:
            lines[-1] = "requirements: []"
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SpecRepairReport:
    """Result of ``repair_design_spec`` with repaired spec, itemized changelog, and re-audit verification."""

    spec: RepairedDesignSpec
    changelog: tuple[SpecChange, ...]
    satisfiable: bool
    changed: bool
    before_audit: DesignSpecAuditReport
    after_audit: DesignSpecAuditReport
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "satisfiable": self.satisfiable,
            "changed": self.changed,
            "n_changes": len(self.changelog),
            "spec": self.spec.to_dict(),
            "changelog": [c.to_dict() for c in self.changelog],
            "before_verdict": self.before_audit.verdict,
            "after_verdict": self.after_audit.verdict,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Design Specification Repair (`{self.spec.target_name}`)",
            "",
            f"- **Satisfiable After Repair:** `{self.satisfiable}` "
            f"(`{self.before_audit.verdict}` -> `{self.after_audit.verdict}`)",
            f"- **Spec SHA-256:** `{self.spec.spec_sha256[:16]}...` | **Changes:** `{len(self.changelog)}`",
            f"- **Summary:** {self.summary}",
        ]
        if self.changelog:
            lines.extend(
                [
                    "",
                    "## Repair Changelog",
                    "",
                    "| Change | Target | Replacement | Reason |",
                    "| :--- | :--- | :--- | :--- |",
                ]
            )
            for ch in self.changelog:
                lines.append(
                    f"| `{ch.change_kind}` | `{ch.target}` | `{ch.replacement or '-'}` | {ch.reason} |"
                )
        return "\n".join(lines)


def _max_clique_within_diameter(
    indices: Sequence[int],
    centroids: dict[int, np.ndarray],
    rsa_scores: dict[int, float],
    max_diam_A: float,
) -> list[int]:
    """Select the largest mutually within-``max_diam_A`` subset of residue indices (ties -> higher RSA)."""
    pts = [ri for ri in indices if ri in centroids]
    if len(pts) <= 1:
        return list(indices)

    mat = np.array([centroids[ri] for ri in pts], dtype=np.float64)
    dmat = np.sqrt(np.sum((mat[:, None, :] - mat[None, :, :]) ** 2, axis=-1))
    if float(np.max(dmat)) <= max_diam_A:
        return list(indices)

    # For each anchor i, greedily grow a diameter-bounded clique prioritizing high-RSA close neighbors
    best_clique: list[int] = []
    best_score: tuple[int, float] = (-1, -1.0)
    n = len(pts)
    for seed_i in range(n):
        candidates = [j for j in range(n) if j != seed_i and float(dmat[seed_i, j]) <= max_diam_A]
        candidates.sort(key=lambda j: (-rsa_scores.get(pts[j], 0.0), float(dmat[seed_i, j]), j))
        clique = [seed_i]
        for j in candidates:
            if all(float(dmat[j, k]) <= max_diam_A for k in clique):
                clique.append(j)
        score = (len(clique), float(sum(rsa_scores.get(pts[k], 0.0) for k in clique)))
        if score > best_score:
            best_score = score
            best_clique = clique

    keep_set = {pts[k] for k in best_clique}
    return [ri for ri in indices if ri in keep_set]


def _reconcile_requirements(
    requirements: Sequence[BehavioralRequirement],
) -> tuple[list[BehavioralRequirement], list[SpecChange]]:
    """Drop non-finite/bool thresholds and resolve lower/upper contradictions prioritizing hard gates."""
    changes: list[SpecChange] = []
    valid: list[tuple[int, BehavioralRequirement]] = []
    for idx, req in enumerate(requirements):
        if isinstance(req.threshold, bool) or not math.isfinite(float(req.threshold)):
            changes.append(
                SpecChange(
                    change_kind="dropped_non_finite_requirement",
                    target=req.req_id,
                    replacement=None,
                    reason=f"Dropped requirement `{req.req_id}` with invalid/non-finite threshold {req.threshold!r}.",
                )
            )
            continue
        valid.append((idx, req))

    by_key: dict[tuple[str, str, str, str], list[tuple[int, BehavioralRequirement]]] = defaultdict(
        list
    )
    for idx, req in valid:
        by_key[
            (req.state_id, req.observable, req.unit.strip(), req.condition_summary.strip())
        ].append((idx, req))

    dropped_indices: set[int] = set()
    for (_st, _obs, _unit, _cond), group in by_key.items():
        # Order by priority: hard_gate first, then original declaration order
        ordered = sorted(
            group,
            key=lambda pair: (0 if pair[1].priority == "hard_gate" else 1, pair[0]),
        )
        lo_val, lo_strict, lo_id = -math.inf, False, ""
        hi_val, hi_strict, hi_id = math.inf, False, ""
        for orig_idx, r in ordered:
            t = float(r.threshold)
            new_lo, new_lo_s = lo_val, lo_strict
            new_hi, new_hi_s = hi_val, hi_strict
            if r.op in (">=", ">"):
                is_s = r.op == ">"
                if t > new_lo or (t == new_lo and is_s and not new_lo_s):
                    new_lo, new_lo_s = t, is_s
            elif r.op in ("<=", "<"):
                is_s = r.op == "<"
                if t < new_hi or (t == new_hi and is_s and not new_hi_s):
                    new_hi, new_hi_s = t, is_s
            if new_lo > new_hi or (new_lo == new_hi and (new_lo_s or new_hi_s)):
                dropped_indices.add(orig_idx)
                keeper = lo_id if r.op in ("<=", "<") else hi_id
                changes.append(
                    SpecChange(
                        change_kind="reconciled_requirement_bound",
                        target=r.req_id,
                        replacement=keeper or None,
                        reason=(
                            f"Dropped contradictory `{r.priority}` requirement `{r.req_id}` "
                            f"({r.observable} {r.op} {r.threshold}) conflicting with higher-priority `{keeper}`."
                        ),
                    )
                )
            else:
                if (new_lo, new_lo_s) != (lo_val, lo_strict):
                    lo_val, lo_strict, lo_id = new_lo, new_lo_s, r.req_id
                if (new_hi, new_hi_s) != (hi_val, hi_strict):
                    hi_val, hi_strict, hi_id = new_hi, new_hi_s, r.req_id

    repaired_reqs = [r for idx, r in valid if idx not in dropped_indices]
    return repaired_reqs, changes


def _compute_rsa_map(pose: Pose, per_res_sasa: np.ndarray) -> dict[int, float]:
    """Compute consistent Tien-2013 RSA per residue index (stripping :nterm/:cterm/:disulfide tags)."""
    rsa_by_idx: dict[int, float] = {}
    for res in pose.residues:
        base_res = res.res_name.split(":", 1)[0].upper()
        max_s = _TIEN_MAX_SASA.get(base_res, 200.0)
        raw_s = float(per_res_sasa[res.index]) if res.index < len(per_res_sasa) else 0.0
        rsa_by_idx[res.index] = raw_s / max(max_s, 1.0)
    return rsa_by_idx


def _find_exposed_glycan_sequon_indices(
    pose: Pose,
    heavy_by_idx: dict[int, np.ndarray],
    per_res_sasa: np.ndarray,
) -> list[int]:
    """Return residue indices of solvent-exposed (RSA >= 0.20) peptide-bonded N-X-[S/T] (X!=P) sequon Asns."""
    del heavy_by_idx
    named_atoms = _residue_named_atoms(pose)
    rsa_map = _compute_rsa_map(pose, per_res_sasa)
    return [
        idx
        for idx, _motif in _find_exposed_glycan_sequons(
            pose, named_atoms, rsa_map, min_asn_rsa=0.20
        )
    ]


def repair_design_spec(
    target_pose: Pose,
    required_epitope: str | Sequence[str] = (),
    forbidden_patches: str | Sequence[str] = (),
    *,
    hard_forbidden: str | Sequence[str] = (),
    requirements: Sequence[BehavioralRequirement] = (),
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    min_rsa: float = 0.15,
    suggest_surface_substitutes: bool = True,
    max_substitute_dist_A: float = 8.0,
    avoid_glycan_masked: bool = False,
    glycan_proximity_A: float = 8.0,
    use_glycan_cone: bool = True,
    glycan_cone_length_A: float = 16.0,
    glycan_cone_half_angle_deg: float = 55.0,
    reconcile_soft_forbidden: bool = False,
    strict: bool = True,
) -> SpecRepairReport:
    """Automatically repair physical, geometric, and logical conflicts in a design specification.

    Precedence modes:
    - ``reconcile_soft_forbidden=True``: enforces strict 3-tier precedence
      ``hard_forbidden > required_epitope > forbidden_patches`` (soft). ``hard_forbidden``
      residues (e.g., covalent glycan shields or catalytic triads) NEVER yield (conflicting
      required residues are dropped); ``required_epitope`` beats soft ``forbidden_patches``
      (conflicting soft-forbidden residues within ``min_sep_A`` are dropped so the epitope stays
      intact).
    - ``reconcile_soft_forbidden=False`` (default, backward-compatible): treats all
      ``forbidden_patches`` and ``hard_forbidden`` as immutable and drops conflicting required
      residues.
    """
    req_list_arg = (
        [required_epitope] if isinstance(required_epitope, str) else list(required_epitope)
    )
    forb_list_arg = (
        [forbidden_patches] if isinstance(forbidden_patches, str) else list(forbidden_patches)
    )
    hard_forb_list_arg = (
        [hard_forbidden] if isinstance(hard_forbidden, str) else list(hard_forbidden)
    )

    before = audit_design_spec(
        target_pose,
        required_epitope=req_list_arg,
        forbidden_patches=forb_list_arg,
        hard_forbidden=hard_forb_list_arg,
        requirements=requirements,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_rsa,
        glycan_proximity_A=glycan_proximity_A,
        use_glycan_cone=use_glycan_cone,
        glycan_cone_length_A=glycan_cone_length_A,
        glycan_cone_half_angle_deg=glycan_cone_half_angle_deg,
        strict=strict,
    )

    req_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, req_list_arg)).tolist()
        if req_list_arg
        else []
    )
    soft_forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, forb_list_arg)).tolist()
        if forb_list_arg
        else []
    )
    hard_forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, hard_forb_list_arg)).tolist()
        if hard_forb_list_arg
        else []
    )
    hard_forb_set = set(hard_forb_indices)
    # Remove any soft_forbidden entries that are already in hard_forbidden
    soft_forb_indices = [fi for fi in soft_forb_indices if fi not in hard_forb_set]
    immutable_forb_indices = (
        list(hard_forb_indices)
        if reconcile_soft_forbidden
        else list(dict.fromkeys([*hard_forb_indices, *soft_forb_indices]))
    )
    forb_indices = list(immutable_forb_indices)
    forb_set = set(forb_indices)
    hard_forb_labels = tuple(target_pose.residues[i].pdb_label for i in hard_forb_indices)

    heavy_by_idx = _residue_heavy_coords(target_pose)
    per_res_sasa = compute_sasa(target_pose).per_residue
    ds_bonds = find_disulfides(target_pose)
    ds_idxs = {b.res_i for b in ds_bonds} | {b.res_j for b in ds_bonds}

    rsa_by_idx = _compute_rsa_map(target_pose, per_res_sasa)
    glycan_seq_indices = (
        _find_exposed_glycan_sequon_indices(target_pose, heavy_by_idx, per_res_sasa)
        if avoid_glycan_masked
        else []
    )
    glycan_cone_masked_set: set[int] = set()
    if avoid_glycan_masked and use_glycan_cone and glycan_seq_indices:
        shield = compute_glycan_cone_mask(
            target_pose,
            core_radius_A=float(glycan_proximity_A),
            cone_length_A=max(float(glycan_proximity_A), float(glycan_cone_length_A)),
            cone_half_angle_deg=float(glycan_cone_half_angle_deg),
        )
        lbl_to_i = {r.pdb_label: r.index for r in target_pose.residues}
        glycan_cone_masked_set = {
            lbl_to_i[m] for m in shield.masked_target_residues if m in lbl_to_i
        }

    def _is_glycan_masked(ri: int) -> bool:
        if ri in glycan_cone_masked_set:
            return True
        if not glycan_seq_indices or ri not in heavy_by_idx:
            return False
        c_r = heavy_by_idx[ri]
        return any(
            si in heavy_by_idx
            and _min_heavy_dist(c_r, heavy_by_idx[si]) <= float(glycan_proximity_A)
            for si in glycan_seq_indices
        )

    def _min_dist_to_forb(ri: int) -> float:
        if not forb_indices or ri not in heavy_by_idx:
            return math.inf
        c_r = heavy_by_idx[ri]
        best = math.inf
        for fi in forb_indices:
            c_f = heavy_by_idx.get(fi)
            if c_f is not None:
                d = _min_heavy_dist(c_r, c_f)
                if d < best:
                    best = d
        return best

    changes: list[SpecChange] = []
    kept: list[int] = []
    kept_set: set[int] = set()

    # Pass 1 & 2: Direct overlap, 3D steric collision, and buried-residue repair/substitution
    for ri in req_indices:
        lbl = target_pose.residues[ri].pdb_label
        if ri in forb_set:
            changes.append(
                SpecChange(
                    change_kind="dropped_direct_overlap",
                    target=lbl,
                    replacement=None,
                    reason=f"Residue {lbl} was simultaneously required and forbidden.",
                )
            )
            continue

        d_forb = _min_dist_to_forb(ri)
        if d_forb < float(min_sep_A):
            changes.append(
                SpecChange(
                    change_kind="dropped_steric_collision",
                    target=lbl,
                    replacement=None,
                    reason=f"Residue {lbl} lies {d_forb:.2f} A from forbidden patch (< min_sep_A={min_sep_A:.1f} A).",
                )
            )
            continue

        rsa = rsa_by_idx.get(ri, 0.0)
        if rsa < float(min_rsa):
            sub_ri: int | None = None
            if suggest_surface_substitutes and ri in heavy_by_idx:
                ch_id = target_pose.residues[ri].chain_id
                c_orig = heavy_by_idx[ri]
                best_sub: tuple[float, float, int] | None = None
                for cand in target_pose.residues:
                    ci = cand.index
                    if (
                        not cand.is_polymer
                        or cand.chain_id != ch_id
                        or ci == ri
                        or ci in forb_set
                        or ci in kept_set
                        or ci in req_indices
                        or ci in ds_idxs
                        or ci not in heavy_by_idx
                    ):
                        continue
                    c_rsa = rsa_by_idx.get(ci, 0.0)
                    if c_rsa < float(min_rsa):
                        continue
                    d_to_orig = _min_heavy_dist(c_orig, heavy_by_idx[ci])
                    if d_to_orig > float(max_substitute_dist_A):
                        continue
                    if _min_dist_to_forb(ci) < float(min_sep_A):
                        continue
                    if avoid_glycan_masked and _is_glycan_masked(ci):
                        continue
                    rank_key = (d_to_orig, -c_rsa, ci)
                    if best_sub is None or rank_key < best_sub:
                        best_sub = rank_key
                if best_sub is not None:
                    sub_ri = best_sub[2]

            if sub_ri is not None:
                sub_lbl = target_pose.residues[sub_ri].pdb_label
                kept.append(sub_ri)
                kept_set.add(sub_ri)
                changes.append(
                    SpecChange(
                        change_kind="replaced_buried_residue",
                        target=lbl,
                        replacement=sub_lbl,
                        reason=(
                            f"Replaced buried residue {lbl} (RSA={rsa:.2f} < {min_rsa:.2f}) with nearest "
                            f"exposed non-colliding surface neighbor {sub_lbl} (RSA={rsa_by_idx[sub_ri]:.2f})."
                        ),
                    )
                )
            else:
                changes.append(
                    SpecChange(
                        change_kind="dropped_buried_residue",
                        target=lbl,
                        replacement=None,
                        reason=f"Dropped buried residue {lbl} (RSA={rsa:.2f} < {min_rsa:.2f}); no safe exposed neighbor within {max_substitute_dist_A:.1f} A.",
                    )
                )
            continue

        if ri not in kept_set:
            kept.append(ri)
            kept_set.add(ri)

    # Pass 3: Optional N-glycosylation sequon avoidance (checks ALL kept residues directly!)
    if avoid_glycan_masked and kept and glycan_seq_indices:
        next_kept: list[int] = []
        mask_desc = (
            f"directional glycan cone (core={glycan_proximity_A:.1f} A, cone={glycan_cone_length_A:.1f} A)"
            if use_glycan_cone
            else f"<= {glycan_proximity_A:.1f} A"
        )
        for ri in kept:
            lbl = target_pose.residues[ri].pdb_label
            if _is_glycan_masked(ri):
                changes.append(
                    SpecChange(
                        change_kind="dropped_glycan_masked",
                        target=lbl,
                        replacement=None,
                        reason=f"Dropped residue {lbl} due to exposed N-glycosylation shield ({mask_desc}).",
                    )
                )
            else:
                next_kept.append(ri)
        kept = next_kept

    # Pass 4: Paratope span trimming (exact diameter-bounded densest surface patch)
    if len(kept) >= 2:
        centroids = {ri: np.mean(heavy_by_idx[ri], axis=0) for ri in kept if ri in heavy_by_idx}
        trimmed = _max_clique_within_diameter(
            kept, centroids, rsa_by_idx, float(max_paratope_span_A)
        )
        trimmed_set = set(trimmed)
        for ri in kept:
            if ri not in trimmed_set:
                lbl = target_pose.residues[ri].pdb_label
                changes.append(
                    SpecChange(
                        change_kind="trimmed_paratope_span",
                        target=lbl,
                        replacement=None,
                        reason=(
                            f"Trimmed outlier residue {lbl} so required epitope fits within "
                            f"max_paratope_span_A={max_paratope_span_A:.1f} A."
                        ),
                    )
                )
        kept = trimmed

    # Pass 4b: When reconcile_soft_forbidden=True, drop soft forbidden residues conflicting with kept required sites
    kept_soft_forb_indices = list(soft_forb_indices)
    if reconcile_soft_forbidden and kept and soft_forb_indices:
        kept_soft_forb_indices = []
        kept_set_final = set(kept)
        for fi in soft_forb_indices:
            f_lbl = target_pose.residues[fi].pdb_label
            if fi in kept_set_final:
                changes.append(
                    SpecChange(
                        change_kind="dropped_soft_forbidden_conflict",
                        target=f_lbl,
                        replacement=None,
                        reason=(
                            f"Dropped soft forbidden residue {f_lbl} directly overlapping required epitope "
                            "(precedence: hard_forbidden > required_epitope > soft_forbidden)."
                        ),
                    )
                )
                continue
            c_f = heavy_by_idx.get(fi)
            if c_f is not None:
                min_d = min(
                    (_min_heavy_dist(c_f, heavy_by_idx[ri]) for ri in kept if ri in heavy_by_idx),
                    default=math.inf,
                )
                if min_d < float(min_sep_A):
                    changes.append(
                        SpecChange(
                            change_kind="dropped_soft_forbidden_conflict",
                            target=f_lbl,
                            replacement=None,
                            reason=(
                                f"Dropped soft forbidden residue {f_lbl} lying {min_d:.2f} A from required epitope "
                                f"(< min_sep_A={min_sep_A:.1f} A; precedence: hard > required > soft)."
                            ),
                        )
                    )
                    continue
            kept_soft_forb_indices.append(fi)
    soft_forb_labels = tuple(target_pose.residues[i].pdb_label for i in kept_soft_forb_indices)

    # Pass 5: Reconcile contradictory BehavioralRequirement bounds
    repaired_reqs, req_changes = _reconcile_requirements(requirements)
    changes.extend(req_changes)

    repaired_req_lbls = tuple(target_pose.residues[ri].pdb_label for ri in kept)
    had_required_but_emptied = bool(req_indices) and not repaired_req_lbls

    after = audit_design_spec(
        target_pose,
        required_epitope=repaired_req_lbls,
        forbidden_patches=soft_forb_labels,
        hard_forbidden=hard_forb_labels,
        requirements=repaired_reqs,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_rsa,
        glycan_proximity_A=glycan_proximity_A,
        use_glycan_cone=use_glycan_cone,
        glycan_cone_length_A=glycan_cone_length_A,
        glycan_cone_half_angle_deg=glycan_cone_half_angle_deg,
        strict=strict,
    )
    satisfiable = bool(after.satisfiable and not had_required_but_emptied)

    spec_payload = {
        "target_name": target_pose.name,
        "required_epitope": list(repaired_req_lbls),
        "forbidden_patches": list(soft_forb_labels),
        "hard_forbidden": list(hard_forb_labels),
        "requirements": [r.to_dict() for r in repaired_reqs],
        "min_sep_A": float(min_sep_A),
        "max_paratope_span_A": float(max_paratope_span_A),
    }
    repaired_spec = RepairedDesignSpec(
        target_name=target_pose.name,
        required_epitope=repaired_req_lbls,
        forbidden_patches=soft_forb_labels,
        requirements=tuple(repaired_reqs),
        min_sep_A=float(min_sep_A),
        max_paratope_span_A=float(max_paratope_span_A),
        spec_sha256=hash_payload(spec_payload, length=None),
        hard_forbidden=hard_forb_labels,
    )

    if had_required_but_emptied:
        summary = (
            "Repair FAILED to produce a non-empty satisfiable epitope: all required residues conflicted "
            "with forbidden patches or lacked exposed surface substitutes. Relax forbidden patches or choose a new epitope."
        )
    elif not changes and satisfiable:
        summary = f"Specification was already satisfiable ({len(repaired_req_lbls)} required residues); zero changes needed."
    elif satisfiable:
        summary = (
            f"Repaired {len(changes)} conflict(s) (`{before.verdict}` -> `{after.verdict}`): "
            f"repaired spec retains {len(repaired_req_lbls)} reachable residue(s) and {len(repaired_reqs)} requirement(s)."
        )
    else:
        summary = (
            f"Applied {len(changes)} repair(s) but specification remains `{after.verdict}`; "
            "manual intervention required."
        )

    prov = capture_provenance(
        input_sha256=hash_pose(target_pose),
        parameters={
            "n_changes": len(changes),
            "satisfiable": satisfiable,
            "spec_sha256": repaired_spec.spec_sha256,
        },
        device="cpu",
    )
    return SpecRepairReport(
        spec=repaired_spec,
        changelog=tuple(changes),
        satisfiable=satisfiable,
        changed=len(changes) > 0,
        before_audit=before,
        after_audit=after,
        summary=summary,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# 9. Multi-Radius Glycan Sensitivity Sweep, 6 A Fibonacci-Sphere Reachability,
#    and Sequence-Aligned Chain / Mature-Domain Residue Reconciliation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlycanSensitivityReport:
    """Multi-radius sensitivity sweep of binder-vs-glycan-cone clash verdicts."""

    complex_name: str
    radii_A: tuple[float, ...]
    per_radius: dict[float, BinderGlycanClashReport]
    robust_clashing: bool
    robust_clear: bool
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "complex_name": self.complex_name,
            "radii_A": list(self.radii_A),
            "robust_clashing": self.robust_clashing,
            "robust_clear": self.robust_clear,
            "per_radius": {str(r): rep.to_dict() for r, rep in self.per_radius.items()},
            "summary": self.summary,
        }


def sweep_glycan_cone_sensitivity(
    complex_pose: Pose,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
    *,
    core_radii_A: Sequence[float] = (5.0, 7.0, 10.0),
    cone_length_A: float = 16.0,
    cone_half_angle_deg: float = 55.0,
    explicit_sites: Sequence[str] = (),
    min_asn_rsa: float = 0.20,
    strict_asn_atoms: bool = False,
) -> GlycanSensitivityReport:
    """Evaluate binder-vs-glycan-cone clash across multiple core radii to rule out radius artifacts."""
    if not core_radii_A:
        raise ValueError("core_radii_A must be non-empty.")
    radii = tuple(sorted({float(r) for r in core_radii_A}))
    per_r: dict[float, BinderGlycanClashReport] = {}
    for r in radii:
        per_r[r] = check_binder_glycan_clash(
            complex_pose,
            target_chains=target_chains,
            binder_chains=binder_chains,
            explicit_sites=explicit_sites,
            min_asn_rsa=min_asn_rsa,
            core_radius_A=r,
            cone_length_A=max(r, float(cone_length_A)),
            cone_half_angle_deg=cone_half_angle_deg,
            strict_asn_atoms=strict_asn_atoms,
        )
    robust_clash = all(rep.verdict == "clashing" for rep in per_r.values())
    robust_clear = all(rep.verdict == "clear" for rep in per_r.values())
    if robust_clash:
        summary = f"ROBUST GLYCAN CLASH across all tested core radii {list(radii)} A (not a radius artifact)."
    elif robust_clear:
        summary = f"ROBUST GLYCAN CLEAR across all tested core radii {list(radii)} A."
    else:
        verdicts = {r: rep.verdict for r, rep in per_r.items()}
        summary = f"Radius-sensitive glycan clearance across {list(radii)} A: {verdicts}."
    return GlycanSensitivityReport(
        complex_name=complex_pose.name,
        radii_A=radii,
        per_radius=per_r,
        robust_clashing=robust_clash,
        robust_clear=robust_clear,
        summary=summary,
    )


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Deterministic uniform unit vectors on S^2 via golden-angle Fibonacci spiral."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1)


@dataclass(frozen=True)
class ResidueReachability:
    """Directional Fibonacci-sphere approach reachability for a single target epitope residue."""

    pdb_label: str
    n_directions: int
    n_steric_free: int
    n_glycan_free: int
    reachable_fraction: float
    reachable: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "pdb_label": self.pdb_label,
            "n_directions": self.n_directions,
            "n_steric_free": self.n_steric_free,
            "n_glycan_free": self.n_glycan_free,
            "reachable_fraction": round(self.reachable_fraction, 4),
            "reachable": self.reachable,
        }


@dataclass(frozen=True)
class EpitopeReachabilityReport:
    """Directional contact-shell reachability audit verifying glycan-free binder approach corridors."""

    target_name: str
    contact_shell_A: float
    probe_clash_A: float
    n_directions: int
    n_required: int
    n_reachable: int
    reachable_residues: tuple[str, ...]
    blocked_residues: tuple[str, ...]
    per_residue: tuple[ResidueReachability, ...]
    verdict: Literal["feasible", "partially_occluded", "infeasible"]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "contact_shell_A": self.contact_shell_A,
            "probe_clash_A": self.probe_clash_A,
            "n_directions": self.n_directions,
            "n_required": self.n_required,
            "n_reachable": self.n_reachable,
            "reachable_residues": list(self.reachable_residues),
            "blocked_residues": list(self.blocked_residues),
            "per_residue": [r.to_dict() for r in self.per_residue],
            "verdict": self.verdict,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def check_epitope_reachability(
    target_pose: Pose,
    required_epitope: str | Sequence[str],
    *,
    target_chains: Sequence[str] | None = None,
    explicit_glycan_sites: Sequence[str] = (),
    contact_shell_A: float = 6.0,
    probe_clash_A: float = 2.5,
    n_directions: int = 64,
    min_reachable_fraction: float = 0.05,
    core_radius_A: float = 10.0,
    cone_length_A: float = 16.0,
    cone_half_angle_deg: float = 55.0,
    min_asn_rsa: float = 0.20,
) -> EpitopeReachabilityReport:
    """Sample Fibonacci-sphere approach corridors around required residues to check glycan-free reachability.

    Geometry-only pre-flight audit answering: *can a binder contact each required residue from at
    least one exterior direction at ``contact_shell_A`` (default 6.0 A) without colliding with
    target heavy atoms or entering any directional GlycoSHIELD N-glycan cone?*
    """
    if not math.isfinite(float(contact_shell_A)) or float(contact_shell_A) <= 0.0:
        raise ValueError(f"contact_shell_A must be > 0, got {contact_shell_A}.")
    if not math.isfinite(float(probe_clash_A)) or float(probe_clash_A) <= 0.0:
        raise ValueError(f"probe_clash_A must be > 0, got {probe_clash_A}.")
    if int(n_directions) < 8:
        raise ValueError(f"n_directions must be >= 8, got {n_directions}.")

    req_list = [required_epitope] if isinstance(required_epitope, str) else list(required_epitope)
    req_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, req_list)).tolist() if req_list else []
    )
    if not req_indices:
        raise ValueError(
            "check_epitope_reachability requires at least one resolved required_epitope residue."
        )

    shield = compute_glycan_cone_mask(
        target_pose,
        target_chains=target_chains,
        explicit_sites=explicit_glycan_sites,
        min_asn_rsa=min_asn_rsa,
        core_radius_A=core_radius_A,
        cone_length_A=cone_length_A,
        cone_half_angle_deg=cone_half_angle_deg,
    )
    heavy_by_idx = _residue_heavy_coords(target_pose)
    named_atoms = _residue_named_atoms(target_pose)
    all_target_pts = (
        np.concatenate(list(heavy_by_idx.values()), axis=0)
        if heavy_by_idx
        else np.zeros((0, 3), dtype=np.float64)
    )
    dirs = _fibonacci_sphere(int(n_directions))
    half_rad = math.radians(float(cone_half_angle_deg))
    cone_params = [
        (np.asarray(s.anchor_coord, dtype=np.float64), np.asarray(s.axis_unit, dtype=np.float64))
        for s in shield.sites
    ]

    per_res: list[ResidueReachability] = []
    reachable_lbls: list[str] = []
    blocked_lbls: list[str] = []
    clash_sq = float(probe_clash_A) ** 2

    for ri in req_indices:
        res = target_pose.residues[ri]
        amap = named_atoms.get(ri, {})
        if "CB" in amap:
            origin = amap["CB"]
        elif "CA" in amap:
            origin = amap["CA"]
        elif ri in heavy_by_idx:
            origin = np.mean(heavy_by_idx[ri], axis=0)
        else:
            per_res.append(ResidueReachability(res.pdb_label, int(n_directions), 0, 0, 0.0, False))
            blocked_lbls.append(res.pdb_label)
            continue

        probes = origin[None, :] + float(contact_shell_A) * dirs  # (K, 3)
        if len(all_target_pts) > 0:
            # Exclude self residue heavy atoms from steric clash check? No: probes are at 6 A from CB/CA
            # so any self/neighbor heavy atom within probe_clash_A=2.5 A truly blocks that direction.
            d2 = np.sum((probes[:, None, :] - all_target_pts[None, :, :]) ** 2, axis=-1)
            steric_ok = np.min(d2, axis=1) >= clash_sq
        else:
            steric_ok = np.ones(len(probes), dtype=bool)

        glycan_ok = steric_ok.copy()
        if cone_params and np.any(glycan_ok):
            for anchor, axis in cone_params:
                v = probes - anchor[None, :]
                dist = np.sqrt(np.maximum(np.sum(v * v, axis=-1), 0.0))
                z = v @ axis
                cos_ang = z / np.maximum(dist, 1e-12)
                in_vol = (dist <= float(core_radius_A)) | (
                    (dist <= float(cone_length_A)) & (z >= 0.0) & (cos_ang >= math.cos(half_rad))
                )
                glycan_ok &= ~in_vol

        n_ster = int(np.sum(steric_ok))
        n_gly = int(np.sum(glycan_ok))
        frac = n_gly / float(n_directions)
        is_reach = frac >= float(min_reachable_fraction) and n_gly >= 1
        per_res.append(
            ResidueReachability(res.pdb_label, int(n_directions), n_ster, n_gly, frac, is_reach)
        )
        if is_reach:
            reachable_lbls.append(res.pdb_label)
        else:
            blocked_lbls.append(res.pdb_label)

    n_req = len(req_indices)
    n_reach = len(reachable_lbls)
    if n_reach == n_req:
        verdict: Literal["feasible", "partially_occluded", "infeasible"] = "feasible"
        summary = (
            f"FEASIBLE: {n_reach}/{n_req} required residue(s) have open glycan-free approach corridors "
            f"at {contact_shell_A:.1f} A (geometry-only; does not guarantee generative yield)."
        )
    elif n_reach == 0:
        verdict = "infeasible"
        summary = (
            f"INFEASIBLE: 0/{n_req} required residue(s) are reachable without steric or GlycoSHIELD "
            f"occlusion at {contact_shell_A:.1f} A; re-target epitope before spending GPU compute."
        )
    else:
        verdict = "partially_occluded"
        summary = (
            f"PARTIALLY OCCLUDED: {n_reach}/{n_req} required residue(s) reachable; "
            f"blocked residues: {blocked_lbls}."
        )

    return EpitopeReachabilityReport(
        target_name=target_pose.name,
        contact_shell_A=float(contact_shell_A),
        probe_clash_A=float(probe_clash_A),
        n_directions=int(n_directions),
        n_required=n_req,
        n_reachable=n_reach,
        reachable_residues=tuple(reachable_lbls),
        blocked_residues=tuple(blocked_lbls),
        per_residue=tuple(per_res),
        verdict=verdict,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(target_pose),
            parameters={"n_required": n_req, "n_reachable": n_reach, "verdict": verdict},
            device="cpu",
        ),
    )


@dataclass(frozen=True)
class ChainReconciliationReport(DemoticReport):
    """Exact sequence-aligned mapping between full-length reference numbering and cropped/renumbered chains."""

    ref_chain: str
    query_chain: str
    alignment_identity: float
    n_mapped_residues: int
    residue_offset: int | None
    ref_to_query: dict[str, str]
    query_to_ref: dict[str, str]
    remapped_labels: tuple[str, ...]
    unmapped_labels: tuple[str, ...]
    summary: str


def reconcile_chain_residue_numbering(
    reference_pose: Pose,
    query_pose: Pose,
    *,
    ref_chain: str | None = None,
    query_chain: str | None = None,
    labels_to_map: Sequence[str] = (),
    min_identity: float = 0.85,
) -> ChainReconciliationReport:
    """Sequence-align a reference target chain against a cropped/renumbered query complex chain.

    Prevents silent residue-index shifts (e.g., full-length AlphaFold chain ``A:190..391`` vs
    Boltz-2 renumbered complex chain ``B:1..202``) when transferring epitope specs, glycan sites,
    or active-site annotations onto predicted complexes.
    """
    from difflib import SequenceMatcher

    ref_chains = [str(ref_chain)] if ref_chain is not None else list(reference_pose.chains)
    qry_chains = [str(query_chain)] if query_chain is not None else list(query_pose.chains)
    for c in ref_chains:
        if c not in set(reference_pose.chains):
            raise ValueError(
                f"ref_chain {c!r} not in reference_pose chains {list(reference_pose.chains)}."
            )
    for c in qry_chains:
        if c not in set(query_pose.chains):
            raise ValueError(
                f"query_chain {c!r} not in query_pose chains {list(query_pose.chains)}."
            )

    best_match: tuple[float, int, str, str, list[tuple[int, int]]] | None = None
    for rc in ref_chains:
        r_res = [r for r in reference_pose.residues if r.chain_id == rc and r.is_polymer]
        r_seq = "".join(r.aa1 for r in r_res)
        if not r_seq:
            continue
        for qc in qry_chains:
            q_res = [r for r in query_pose.residues if r.chain_id == qc and r.is_polymer]
            q_seq = "".join(r.aa1 for r in q_res)
            if not q_seq:
                continue
            # Fast exact substring check first (covers mature-domain slicing with zero ambiguity!)
            pairs: list[tuple[int, int]] = []
            if q_seq in r_seq:
                pos = r_seq.index(q_seq)
                pairs = [(pos + k, k) for k in range(len(q_seq))]
                ident = 1.0
            elif r_seq in q_seq:
                pos = q_seq.index(r_seq)
                pairs = [(k, pos + k) for k in range(len(r_seq))]
                ident = 1.0
            else:
                sm = SequenceMatcher(None, r_seq, q_seq, autojunk=False)
                for block in sm.get_matching_blocks():
                    for k in range(block.size):
                        pairs.append((block.a + k, block.b + k))
                denom = max(1, min(len(r_seq), len(q_seq)))
                ident = len(pairs) / float(denom)
            cand = (ident, len(pairs), rc, qc, pairs)
            if best_match is None or (cand[0], cand[1]) > (best_match[0], best_match[1]):
                best_match = cand

    if best_match is None or best_match[0] < float(min_identity) or best_match[1] == 0:
        best_id = 0.0 if best_match is None else best_match[0]
        raise ValueError(
            f"Could not sequence-align reference chain(s) {ref_chains} to query chain(s) {qry_chains} "
            f"(best identity={best_id:.3f} < min_identity={min_identity:.3f})."
        )

    ident, _n_map, rc, qc, pairs = best_match
    r_res = [r for r in reference_pose.residues if r.chain_id == rc and r.is_polymer]
    q_res = [r for r in query_pose.residues if r.chain_id == qc and r.is_polymer]
    r2q: dict[str, str] = {}
    q2r: dict[str, str] = {}
    offsets: set[int] = set()
    for ri, qi in pairs:
        rl = r_res[ri].pdb_label
        ql = q_res[qi].pdb_label
        r2q[rl] = ql
        q2r[ql] = rl
        offsets.add(int(r_res[ri].res_id) - int(q_res[qi].res_id))

    const_offset = next(iter(offsets)) if len(offsets) == 1 else None
    remapped: list[str] = []
    unmapped: list[str] = []
    for raw_lbl in labels_to_map:
        s = str(raw_lbl).strip()
        if s in r2q:
            remapped.append(r2q[s])
        else:
            unmapped.append(s)

    summary = (
        f"Aligned reference chain `{rc}` -> query chain `{qc}` "
        f"({len(r2q)} residues, identity={ident:.1%}, offset={const_offset})"
        + (f"; unmapped={unmapped}" if unmapped else ".")
    )
    return ChainReconciliationReport(
        ref_chain=rc,
        query_chain=qc,
        alignment_identity=ident,
        n_mapped_residues=len(r2q),
        residue_offset=const_offset,
        ref_to_query=r2q,
        query_to_ref=q2r,
        remapped_labels=tuple(remapped),
        unmapped_labels=tuple(unmapped),
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 10. Volumetric-vs-Contact Spec Rescue (Separating Glycan Cones from Footprints)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecRescueReport:
    """Result of separating volumetric glycan masks from per-residue contact prohibitions."""

    target_name: str
    rescued: bool
    blanket_glycan_mask_detected: bool
    dropped_blanket_forbidden: tuple[str, ...]
    before_audit: DesignSpecAuditReport
    after_audit: DesignSpecAuditReport
    reachability: EpitopeReachabilityReport | None
    reconciled_required: tuple[str, ...]
    retained_forbidden: tuple[str, ...]
    retained_hard_forbidden: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "rescued": self.rescued,
            "blanket_glycan_mask_detected": self.blanket_glycan_mask_detected,
            "dropped_blanket_forbidden": list(self.dropped_blanket_forbidden),
            "before_verdict": self.before_audit.verdict,
            "after_verdict": self.after_audit.verdict,
            "reconciled_required": list(self.reconciled_required),
            "retained_forbidden": list(self.retained_forbidden),
            "retained_hard_forbidden": list(self.retained_hard_forbidden),
            "reachability": self.reachability.to_dict() if self.reachability is not None else None,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
        }


def rescue_design_spec(
    target_pose: Pose,
    required_epitope: str | Sequence[str],
    forbidden_patches: str | Sequence[str] = (),
    *,
    hard_forbidden: str | Sequence[str] = (),
    explicit_glycan_sites: Sequence[str] = (),
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    min_required_rsa: float = 0.15,
    strict: bool = False,
) -> SpecRescueReport:
    """Rescue an unsatisfiable spec caused by conflating volumetric glycan cones with contact prohibitions.

    Directional N-glycan exclusion cones already sweep ~16 A of 3D space. Listing every residue
    under a glycan cone in per-residue ``forbidden_patches`` adds a second ``min_sep_A`` (10 A)
    steric halo (~26 A total), collapsing reachable epitopes to empty. ``rescue_design_spec``:
    1. Audits the original spec,
    2. Identifies forbidden residues that belong to the target's directional GlycoSHIELD cone mask,
    3. Moves those volumetric glycan constraints to pre-flight 6 A Fibonacci reachability +
       post-fold ``check_binder_glycan_clash`` while preserving non-glycan contact prohibitions,
    4. Re-audits satisfiability and directional reachability with full provenance.
    """
    req_list = [required_epitope] if isinstance(required_epitope, str) else list(required_epitope)
    forb_list = (
        [forbidden_patches] if isinstance(forbidden_patches, str) else list(forbidden_patches)
    )
    hard_list = [hard_forbidden] if isinstance(hard_forbidden, str) else list(hard_forbidden)

    before = audit_design_spec(
        target_pose,
        required_epitope=req_list,
        forbidden_patches=forb_list,
        hard_forbidden=hard_list,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_required_rsa,
        strict=strict,
    )
    shield = compute_glycan_cone_mask(target_pose, explicit_sites=explicit_glycan_sites)
    glycan_set = set(shield.masked_target_residues)

    forb_resolved = (
        [
            target_pose.residues[i].pdb_label
            for i in np.flatnonzero(parse_epitope_spec(target_pose, forb_list))
        ]
        if forb_list
        else []
    )
    hard_resolved = (
        [
            target_pose.residues[i].pdb_label
            for i in np.flatnonzero(parse_epitope_spec(target_pose, hard_list))
        ]
        if hard_list
        else []
    )

    dropped_blanket = tuple(lbl for lbl in forb_resolved if lbl in glycan_set)
    retained_forb = tuple(lbl for lbl in forb_resolved if lbl not in glycan_set)
    blanket_detected = len(dropped_blanket) > 0

    after = audit_design_spec(
        target_pose,
        required_epitope=req_list,
        forbidden_patches=retained_forb,
        hard_forbidden=hard_resolved,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_required_rsa,
        strict=strict,
    )
    reach: EpitopeReachabilityReport | None = None
    if after.reconciled_required:
        reach = check_epitope_reachability(
            target_pose,
            required_epitope=after.reconciled_required,
            explicit_glycan_sites=explicit_glycan_sites,
        )

    rescued = bool(
        after.satisfiable
        and len(after.reconciled_required) > 0
        and (reach is None or reach.verdict != "infeasible")
    )
    if rescued and blanket_detected and not before.satisfiable:
        summary = (
            f"RESCUED SPEC: removed {len(dropped_blanket)} volumetric glycan-cone residue(s) from "
            f"per-residue forbidden_patches (`{before.verdict}` -> `{after.verdict}`, "
            f"{len(after.reconciled_required)} reconciled required; enforce glycan safety via "
            "`check_epitope_reachability` + post-fold `check_binder_glycan_clash`)."
        )
    elif rescued:
        summary = (
            f"Spec is satisfiable (`{after.verdict}`, {len(after.reconciled_required)} reconciled required"
            + (
                f", reachability={reach.verdict} {reach.n_reachable}/{reach.n_required}"
                if reach
                else ""
            )
            + ")."
        )
    else:
        summary = (
            f"Spec could NOT be rescued (`{after.verdict}`): conflicts are genuine non-glycan geometric "
            "or burial obstructions; run `discover_designable_epitopes` to pick a viable patch."
        )

    prov = capture_provenance(
        input_sha256=hash_pose(target_pose),
        parameters={
            "rescued": rescued,
            "n_dropped_blanket_glycan": len(dropped_blanket),
            "before_verdict": before.verdict,
            "after_verdict": after.verdict,
        },
        device="cpu",
    )
    return SpecRescueReport(
        target_name=target_pose.name,
        rescued=rescued,
        blanket_glycan_mask_detected=blanket_detected,
        dropped_blanket_forbidden=dropped_blanket,
        before_audit=before,
        after_audit=after,
        reachability=reach,
        reconciled_required=after.reconciled_required,
        retained_forbidden=retained_forb,
        retained_hard_forbidden=tuple(hard_resolved),
        summary=summary,
        provenance=prov,
    )
