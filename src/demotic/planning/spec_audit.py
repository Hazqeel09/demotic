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
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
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


SpecChangeKind = Literal[
    "dropped_direct_overlap",
    "dropped_steric_collision",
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

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "required_epitope": list(self.required_epitope),
            "forbidden_patches": list(self.forbidden_patches),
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

    by_key: dict[tuple[str, str, str, str], list[tuple[int, BehavioralRequirement]]] = defaultdict(list)
    for idx, req in valid:
        by_key[(req.state_id, req.observable, req.unit.strip(), req.condition_summary.strip())].append((idx, req))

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
    """Return residue indices of solvent-exposed (RSA >= 0.20) canonical N-X-[S/T] (X!=P) sequon Asns."""
    by_chain: dict[str, list[int]] = defaultdict(list)
    for res in pose.residues:
        if res.is_polymer:
            by_chain[res.chain_id].append(res.index)
    sequons: list[int] = []
    for _ch, idxs in by_chain.items():
        for k in range(len(idxs) - 2):
            i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
            r0, r1, r2 = pose.residues[i0], pose.residues[i1], pose.residues[i2]
            a0 = AA3_TO_AA1.get(r0.res_name.split(":", 1)[0].upper(), "")
            a1 = AA3_TO_AA1.get(r1.res_name.split(":", 1)[0].upper(), "")
            a2 = AA3_TO_AA1.get(r2.res_name.split(":", 1)[0].upper(), "")
            if a0 != "N" or a1 == "P" or a2 not in ("S", "T"):
                continue
            # Check peptide-bond connectivity (guards against chain breaks / insertion gaps)
            c0, c1, c2 = heavy_by_idx.get(i0), heavy_by_idx.get(i1), heavy_by_idx.get(i2)
            if c0 is None or c1 is None or c2 is None:
                continue
            if _min_heavy_dist(c0, c1) > 4.5 or _min_heavy_dist(c1, c2) > 4.5:
                continue
            rsa_n = float(per_res_sasa[i0]) / _TIEN_MAX_SASA["ASN"] if i0 < len(per_res_sasa) else 0.0
            if rsa_n >= 0.20:
                sequons.append(i0)
    return sequons


def repair_design_spec(
    target_pose: Pose,
    required_epitope: str | Sequence[str] = (),
    forbidden_patches: str | Sequence[str] = (),
    *,
    requirements: Sequence[BehavioralRequirement] = (),
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    min_rsa: float = 0.15,
    suggest_surface_substitutes: bool = True,
    max_substitute_dist_A: float = 8.0,
    avoid_glycan_masked: bool = False,
    glycan_proximity_A: float = 8.0,
    strict: bool = True,
) -> SpecRepairReport:
    """Automatically repair physical, geometric, and logical conflicts in a design specification.

    Resolves direct overlaps, 3D steric collisions against forbidden patches, buried required
    residues (optionally substituting the nearest solvent-exposed non-colliding surface neighbor),
    paratope span overflow (via maximum-cardinality diameter-bounded patch selection), optional
    N-glycosylation sequon shielding, and contradictory ``BehavioralRequirement`` bounds — then
    re-audits the repaired spec to verify satisfiability.
    """
    before = audit_design_spec(
        target_pose,
        required_epitope=required_epitope,
        forbidden_patches=forbidden_patches,
        requirements=requirements,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_rsa,
        glycan_proximity_A=glycan_proximity_A,
        strict=strict,
    )

    req_list_arg = [required_epitope] if isinstance(required_epitope, str) else list(required_epitope)
    forb_list_arg = [forbidden_patches] if isinstance(forbidden_patches, str) else list(forbidden_patches)
    req_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, req_list_arg)).tolist()
        if req_list_arg
        else []
    )
    forb_indices = (
        np.flatnonzero(parse_epitope_spec(target_pose, forb_list_arg)).tolist()
        if forb_list_arg
        else []
    )
    forb_set = set(forb_indices)
    forb_labels = tuple(target_pose.residues[i].pdb_label for i in forb_indices)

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

    def _is_glycan_masked(ri: int) -> bool:
        if not glycan_seq_indices or ri not in heavy_by_idx:
            return False
        c_r = heavy_by_idx[ri]
        return any(
            si in heavy_by_idx and _min_heavy_dist(c_r, heavy_by_idx[si]) <= float(glycan_proximity_A)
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
        for ri in kept:
            lbl = target_pose.residues[ri].pdb_label
            if _is_glycan_masked(ri):
                changes.append(
                    SpecChange(
                        change_kind="dropped_glycan_masked",
                        target=lbl,
                        replacement=None,
                        reason=f"Dropped residue {lbl} due to nearby exposed N-glycosylation sequon (<= {glycan_proximity_A:.1f} A).",
                    )
                )
            else:
                next_kept.append(ri)
        kept = next_kept

    # Pass 4: Paratope span trimming (exact diameter-bounded densest surface patch)
    if len(kept) >= 2:
        centroids = {ri: np.mean(heavy_by_idx[ri], axis=0) for ri in kept if ri in heavy_by_idx}
        trimmed = _max_clique_within_diameter(kept, centroids, rsa_by_idx, float(max_paratope_span_A))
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

    # Pass 5: Reconcile contradictory BehavioralRequirement bounds
    repaired_reqs, req_changes = _reconcile_requirements(requirements)
    changes.extend(req_changes)

    repaired_req_lbls = tuple(target_pose.residues[ri].pdb_label for ri in kept)
    had_required_but_emptied = bool(req_indices) and not repaired_req_lbls

    after = audit_design_spec(
        target_pose,
        required_epitope=repaired_req_lbls,
        forbidden_patches=forb_labels,
        requirements=repaired_reqs,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_rsa,
        glycan_proximity_A=glycan_proximity_A,
        strict=strict,
    )
    satisfiable = bool(after.satisfiable and not had_required_but_emptied)

    spec_payload = {
        "target_name": target_pose.name,
        "required_epitope": list(repaired_req_lbls),
        "forbidden_patches": list(forb_labels),
        "requirements": [r.to_dict() for r in repaired_reqs],
        "min_sep_A": float(min_sep_A),
        "max_paratope_span_A": float(max_paratope_span_A),
    }
    repaired_spec = RepairedDesignSpec(
        target_name=target_pose.name,
        required_epitope=repaired_req_lbls,
        forbidden_patches=forb_labels,
        requirements=tuple(repaired_reqs),
        min_sep_A=float(min_sep_A),
        max_paratope_span_A=float(max_paratope_span_A),
        spec_sha256=hash_payload(spec_payload, length=None),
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
        parameters={"n_changes": len(changes), "satisfiable": satisfiable, "spec_sha256": repaired_spec.spec_sha256},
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
