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
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_epitope_spec
from demotic.planning.requirements import BehavioralRequirement
from demotic.types import AA3_TO_AA1

# Tien et al. (2013) PLoS ONE theoretical max Gly-X-Gly total SASA (A^2)
_TIEN_MAX_SASA: dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

ConflictKind = Literal[
    "direct_overlap",
    "steric_footprint_collision",
    "buried_required_residue",
    "paratope_span_exceeded",
    "glycan_sequon_masking",
    "disulfide_epitope_site",
    "objective_bound_contradiction",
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

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "satisfiable": self.satisfiable,
            "verdict": self.verdict,
            "min_sep_A": self.min_sep_A,
            "max_paratope_span_A": self.max_paratope_span_A,
            "required_resolved": list(self.required_resolved),
            "forbidden_resolved": list(self.forbidden_resolved),
            "reconciled_required": list(self.reconciled_required),
            "dropped_required": list(self.dropped_required),
            "min_req_forb_distance_A": (
                None if self.min_req_forb_distance_A is None else round(self.min_req_forb_distance_A, 3)
            ),
            "required_span_A": round(self.required_span_A, 3),
            "n_conflicts": len(self.conflicts),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "warnings": list(self.warnings),
            "summary": self.summary,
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
    """Return map from pose residue index -> (M, 3) heavy-atom Cartesian coordinates."""
    arr = pose.to_atom_array()
    elem = np.char.upper(arr.element.astype(str))
    heavy = ~np.isin(elem, ["H", "D"])
    coords = np.asarray(arr.coord, dtype=np.float64)
    chains = arr.chain_id.astype(str)
    res_ids = arr.res_id
    ins_arr = arr.ins_code.astype(str) if hasattr(arr, "ins_code") else np.full(len(res_ids), "")

    lbl_to_idx = {r.pdb_label: r.index for r in pose.residues}
    grouped: dict[int, list[int]] = defaultdict(list)
    for ai in range(len(arr)):
        if not heavy[ai]:
            continue
        lbl = f"{chains[ai]}:{int(res_ids[ai])}{ins_arr[ai].strip()}"
        ri = lbl_to_idx.get(lbl)
        if ri is not None:
            grouped[ri].append(ai)

    return {ri: coords[ais] for ri, ais in grouped.items()}


def _min_heavy_dist(c1: np.ndarray, c2: np.ndarray) -> float:
    diff = c1[:, None, :] - c2[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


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
        by_key[(req.state_id, req.observable, req.unit.strip(), req.condition_summary.strip())].append(req)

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
    min_sep_A: float = 10.0,
    min_required_rsa: float = 0.15,
    max_paratope_span_A: float = 32.0,
    glycan_proximity_A: float = 8.0,
    requirements: Sequence[BehavioralRequirement] = (),
    strict: bool = False,
) -> DesignSpecAuditReport:
    """Audit a target + epitope/forbidden/objective spec for 3D physical & logical satisfiability.

    Parameters
    ----------
    target_pose : Pose
        Experimental or predicted structure of the target antigen/receptor.
    required_epitope : Sequence[str]
        Target residues that the binder MUST contact (e.g. ``["A:45-52", "A:78"]``).
    forbidden_patches : Sequence[str]
        Target residues that the binder MUST NOT contact (e.g. off-target/homolog/active-site patches).
    min_sep_A : float
        Minimum 3D heavy-atom separation (A) between required and forbidden residues to account for
        finite binder steric footprint (default ``10.0 A``).
    min_required_rsa : float
        Minimum relative solvent accessibility (Tien 2013) for a required residue to be reachable
        (default ``0.15``; residues with ``RSA < 0.05`` are dropped as deeply buried).
    max_paratope_span_A : float
        Maximum 3D span (A) across required epitope residues for a single monomer binder (default ``32.0 A``).
    requirements : Sequence[BehavioralRequirement]
        Optional behavioral requirements audited for logical scalar bound contradictions.
    strict : bool
        If ``True``, ANY critical conflict marks ``satisfiable=False`` even if a reconciled subset
        remains non-empty.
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
    forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, forbidden_patches)).tolist()
        if forbidden_patches
        else []
    )

    req_labels = tuple(target_pose.residues[i].pdb_label for i in req_indices)
    forb_labels = tuple(target_pose.residues[i].pdb_label for i in forb_indices)

    heavy_by_idx = _residue_heavy_coords(target_pose)
    conflicts: list[SpecConflict] = []
    warnings: list[str] = []
    dropped_set: set[int] = set()

    # 1 & 2. Direct overlap & 3D steric footprint collision between required and forbidden patches
    forb_set = set(forb_indices)
    min_rf_dist: float | None = None
    for ri in req_indices:
        r_lbl = target_pose.residues[ri].pdb_label
        if ri in forb_set:
            dropped_set.add(ri)
            min_rf_dist = 0.0
            conflicts.append(
                SpecConflict(
                    kind="direct_overlap",
                    severity="critical",
                    required_residue=r_lbl,
                    conflicting_entity=r_lbl,
                    distance_A=0.0,
                    detail=f"Residue {r_lbl} is simultaneously in `required_epitope` and `forbidden_patches`.",
                    recommended_fix=f"Remove {r_lbl} from either required_epitope or forbidden_patches.",
                )
            )
            continue

        c_req = heavy_by_idx.get(ri)
        if c_req is None or not forb_indices:
            continue
        nearest_d = math.inf
        nearest_lbl = ""
        for fi in forb_indices:
            c_forb = heavy_by_idx.get(fi)
            if c_forb is None:
                continue
            d = _min_heavy_dist(c_req, c_forb)
            if d < nearest_d:
                nearest_d = d
                nearest_lbl = target_pose.residues[fi].pdb_label
        if math.isfinite(nearest_d):
            min_rf_dist = nearest_d if min_rf_dist is None else min(min_rf_dist, nearest_d)
            if nearest_d < float(min_sep_A):
                dropped_set.add(ri)
                conflicts.append(
                    SpecConflict(
                        kind="steric_footprint_collision",
                        severity="critical",
                        required_residue=r_lbl,
                        conflicting_entity=nearest_lbl,
                        distance_A=nearest_d,
                        detail=(
                            f"Required residue {r_lbl} is only {nearest_d:.2f} A from forbidden residue "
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

    # 5. Exposed N-linked glycosylation sequon masking near required epitope (N-X-[S/T], X != P)
    if req_indices:
        by_chain: dict[str, list[int]] = defaultdict(list)
        for r in target_pose.residues:
            if r.is_polymer:
                by_chain[r.chain_id].append(r.index)
        sequon_indices: list[tuple[int, str]] = []
        for ch_idxs in by_chain.values():
            for pos in range(len(ch_idxs) - 2):
                i0, i1, i2 = ch_idxs[pos], ch_idxs[pos + 1], ch_idxs[pos + 2]
                r0, r1, r2 = target_pose.residues[i0], target_pose.residues[i1], target_pose.residues[i2]
                if (r1.res_id - r0.res_id) > 1 or (r2.res_id - r1.res_id) > 1:
                    c0, c1, c2 = heavy_by_idx.get(i0), heavy_by_idx.get(i1), heavy_by_idx.get(i2)
                    if c0 is None or c1 is None or c2 is None:
                        continue
                    if _min_heavy_dist(c0, c1) > 2.2 or _min_heavy_dist(c1, c2) > 2.2:
                        continue
                a0 = AA3_TO_AA1.get(r0.res_name.split(":", 1)[0].upper(), "")
                a1 = AA3_TO_AA1.get(r1.res_name.split(":", 1)[0].upper(), "")
                a2 = AA3_TO_AA1.get(r2.res_name.split(":", 1)[0].upper(), "")
                if a0 == "N" and a1 and a1 != "P" and a2 in ("S", "T"):
                    rsa_n = float(per_res_sasa[i0]) / _TIEN_MAX_SASA["ASN"] if i0 < len(per_res_sasa) else 0.0
                    if rsa_n >= 0.20:
                        sequon_indices.append((i0, f"{a0}{a1}{a2}"))
        for si, motif in sequon_indices:
            c_seq = heavy_by_idx.get(si)
            if c_seq is None:
                continue
            s_lbl = target_pose.residues[si].pdb_label
            best_d = math.inf
            best_r = ""
            for ri in req_indices:
                c_req = heavy_by_idx.get(ri)
                if c_req is None:
                    continue
                d = _min_heavy_dist(c_seq, c_req)
                if d < best_d:
                    best_d = d
                    best_r = target_pose.residues[ri].pdb_label
            if best_d <= float(glycan_proximity_A):
                conflicts.append(
                    SpecConflict(
                        kind="glycan_sequon_masking",
                        severity="medium",
                        required_residue=best_r,
                        conflicting_entity=f"{s_lbl} ({motif})",
                        distance_A=best_d,
                        detail=(
                            f"Exposed N-glycosylation sequon `{motif}` at {s_lbl} lies {best_d:.1f} A from "
                            f"required residue {best_r}: bulky N-glycans in mammalian expression may shield this epitope."
                        ),
                        recommended_fix=(
                            "Verify target glycosylation state (e.g., PNGaseF / UniProt) or shift epitope away from sequon."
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

    reconciled_idx = [ri for ri in req_indices if ri not in dropped_set]
    reconciled_lbls = tuple(target_pose.residues[ri].pdb_label for ri in reconciled_idx)
    dropped_lbls = tuple(target_pose.residues[ri].pdb_label for ri in req_indices if ri in dropped_set)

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

    prov = capture_provenance(
        input_sha256=hash_pose(target_pose),
        parameters={
            "n_required": len(req_labels),
            "n_forbidden": len(forb_labels),
            "min_sep_A": min_sep_A,
            "satisfiable": satisfiable,
        },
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
    )
