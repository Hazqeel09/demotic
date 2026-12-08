"""MS-34: Cross-Family Structural Disagreement as Kinematic Path-Infeasibility (`demotic.predict.geodesic`, Layer 61).

Replaces naive RMSD-only comparison and geometry-destroying coordinate averaging between
independent structure predictors (e.g. Boltz vs. Chai vs. AlphaFold3) with **geodesic
continuation on the kinematic feasibility manifold**:

- Aligns ``pose_b`` onto ``pose_a`` via right-handed Kabsch SVD (``det(R) = +1``).
- Constructs a ``K``-step continuation path where every waypoint ``Y_k`` is projected onto
  exact cis-Proline-aware CA-CA bond intervals and non-adjacent CA steric clearance via MS-31's
  float64 Active-Set Augmented Lagrangian projector, checking segment-midpoint steric barriers
  and global chirality consistency.
- Classifies disagreement into three actionable physical regimes:
  1. ``conformational_continuous``: feasible low-detour path with zero steric barriers -> safe
     to interpret as a soft conformational mode and emit a valid ``consensus_midpoint_pose``.
  2. ``strained_transition``: feasible waypoints exist, but only with high geodesic detour or
     intermediate steric/bond barrier -> distinct conformational basins; do NOT linearly average.
  3. ``topologically_incompatible``: infeasible waypoint(s), opposite chirality, or severe
     topological wall -> at most one prediction can be correct; consensus refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from scipy.spatial import KDTree

from demotic.analysis.metrics import compute_tm_score
from demotic.analysis.minimal_intervention import (
    MinimalConstraintSpec,
    _count_d_chirality_violations,
    project_minimal_intervention,
)
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose

PathDisagreementVerdict = Literal[
    "conformational_continuous",
    "strained_transition",
    "topologically_incompatible",
]


@dataclass(frozen=True)
class GeodesicWaypoint:
    """Feasibility & detour telemetry for one intermediate waypoint along the continuation path."""

    step_index: int
    fraction_t: float
    feasible: bool
    n_violations_after: int
    projection_detour_rmsd_A: float
    lean_displacement_floor_A2: float
    step_rmsd_from_prev_A: float
    midpoint_steric_clashes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "fraction_t": round(self.fraction_t, 4),
            "feasible": self.feasible,
            "n_violations_after": self.n_violations_after,
            "projection_detour_rmsd_A": round(self.projection_detour_rmsd_A, 5),
            "lean_displacement_floor_A2": round(self.lean_displacement_floor_A2, 5),
            "step_rmsd_from_prev_A": round(self.step_rmsd_from_prev_A, 5),
            "midpoint_steric_clashes": self.midpoint_steric_clashes,
        }


@dataclass(frozen=True)
class KinematicPathDisagreementReport(DemoticReport):
    """MS-34 cross-family disagreement classification via kinematic manifold path-feasibility."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"consensus_midpoint_pose"})

    pose_a_name: str
    pose_b_name: str
    pose_a_sha256: str
    pose_b_sha256: str
    n_ca_aligned: int
    n_waypoints: int
    endpoint_ca_rmsd_A: float
    endpoint_tm_score: float
    chord_length_A: float
    path_length_A: float
    path_detour_ratio: float
    max_projection_detour_rmsd_A: float
    max_step_rmsd_A: float
    n_infeasible_waypoints: int
    n_midpoint_clash_barriers: int
    chirality_conflict: bool
    verdict: PathDisagreementVerdict
    consensus_safe: bool
    consensus_midpoint_pose: Pose | None
    waypoints: tuple[GeodesicWaypoint, ...]
    recommendation: str
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_a_name": self.pose_a_name,
            "pose_b_name": self.pose_b_name,
            "pose_a_sha256": self.pose_a_sha256,
            "pose_b_sha256": self.pose_b_sha256,
            "n_ca_aligned": self.n_ca_aligned,
            "n_waypoints": self.n_waypoints,
            "endpoint_ca_rmsd_A": round(self.endpoint_ca_rmsd_A, 4),
            "endpoint_tm_score": round(self.endpoint_tm_score, 4),
            "chord_length_A": round(self.chord_length_A, 4),
            "path_length_A": round(self.path_length_A, 4),
            "path_detour_ratio": round(self.path_detour_ratio, 4),
            "max_projection_detour_rmsd_A": round(self.max_projection_detour_rmsd_A, 4),
            "max_step_rmsd_A": round(self.max_step_rmsd_A, 4),
            "n_infeasible_waypoints": self.n_infeasible_waypoints,
            "n_midpoint_clash_barriers": self.n_midpoint_clash_barriers,
            "chirality_conflict": self.chirality_conflict,
            "verdict": self.verdict,
            "consensus_safe": self.consensus_safe,
            "has_consensus_midpoint_pose": self.consensus_midpoint_pose is not None,
            "waypoints": [w.to_dict() for w in self.waypoints],
            "recommendation": self.recommendation,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def _kabsch_align_coords(
    mobile_ca: np.ndarray, ref_ca: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute right-handed Kabsch alignment ``(R, c_mob, c_ref)`` mapping ``mobile_ca -> ref_ca``."""
    c_mob = np.mean(mobile_ca, axis=0)
    c_ref = np.mean(ref_ca, axis=0)
    p = mobile_ca - c_mob
    q = ref_ca - c_ref
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d_sign = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    diag = np.diag([1.0, 1.0, d_sign])
    rot = vt.T @ diag @ u.T
    return rot, c_mob, c_ref


def _extract_ca(pose: Pose) -> tuple[np.ndarray, np.ndarray, frozenset[tuple[int, int]]]:
    arr = pose._atom_array_readonly()
    ca_idx = np.flatnonzero((~arr.hetero) & (arr.atom_name == "CA"))
    ca_coords = pose.coords_numpy()[ca_idx].astype(np.float64)
    chains = [str(arr.chain_id[i]) for i in ca_idx]
    adj: set[tuple[int, int]] = set()
    for i in range(len(ca_idx) - 1):
        if (
            chains[i] == chains[i + 1]
            and float(np.linalg.norm(ca_coords[i + 1] - ca_coords[i])) <= 4.5
        ):
            adj.add((i, i + 1))
    return ca_idx, ca_coords, frozenset(adj)


def _count_ca_steric_clashes(
    ca_coords: np.ndarray, adj_set: frozenset[tuple[int, int]], steric_min_A: float
) -> int:
    if len(ca_coords) < 2:
        return 0
    tree = KDTree(ca_coords)
    count = 0
    for i, j in tree.query_pairs(r=max(1e-9, steric_min_A - 1e-3)):
        if (i, j) not in adj_set:
            count += 1
    return count


def _rigid_shift_pose_to_ca(base_pose: Pose, target_ca: np.ndarray, base_ca: np.ndarray) -> Pose:
    """Shift each residue of ``base_pose`` rigidly so its CA matches ``target_ca``."""
    arr = base_pose._atom_array_readonly()
    ca_idx = np.flatnonzero((~arr.hetero) & (arr.atom_name == "CA"))
    new_coords = base_pose.coords_numpy().astype(np.float64).copy()
    shift_by_res: dict[tuple[str, int], np.ndarray] = {}
    for loc_i, ai in enumerate(ca_idx):
        shift_by_res[(str(arr.chain_id[ai]), int(arr.res_id[ai]))] = (
            target_ca[loc_i] - base_ca[loc_i]
        )
    for ai in range(len(arr)):
        if arr.hetero[ai]:
            continue
        sh = shift_by_res.get((str(arr.chain_id[ai]), int(arr.res_id[ai])))
        if sh is not None:
            new_coords[ai] += sh
    return base_pose.with_coords(new_coords)


def assess_kinematic_path_disagreement(
    pose_a: Pose,
    pose_b: Pose,
    *,
    n_waypoints: int = 7,
    constraints: MinimalConstraintSpec | None = None,
    max_detour_ratio: float = 1.50,
    max_projection_detour_rmsd_A: float = 0.75,
    max_infeasible_detour_rmsd_A: float = 2.00,
) -> KinematicPathDisagreementReport:
    """Assess whether two predictions are connected by a feasible path on the kinematic manifold."""
    if n_waypoints < 1 or n_waypoints > 64:
        raise ValueError(f"n_waypoints must lie in [1, 64], got {n_waypoints}.")
    if max_detour_ratio < 1.0 or not math.isfinite(max_detour_ratio):
        raise ValueError(f"max_detour_ratio must be finite and >= 1.0, got {max_detour_ratio!r}.")

    spec = constraints or MinimalConstraintSpec(scope="ca_backbone", check_chirality=False)
    ca_idx_a, ca_a, adj_a = _extract_ca(pose_a)
    ca_idx_b, ca_b_raw, _ = _extract_ca(pose_b)
    if len(ca_idx_a) == 0 or len(ca_idx_a) != len(ca_idx_b):
        raise ValueError(
            f"pose_a and pose_b must have identical non-zero CA counts; "
            f"got {len(ca_idx_a)} vs {len(ca_idx_b)}."
        )

    rot, c_mob, c_ref = _kabsch_align_coords(ca_b_raw, ca_a)
    ca_b = (ca_b_raw - c_mob) @ rot.T + c_ref
    n_ca = len(ca_a)

    diff_end = ca_b - ca_a
    chord_len = float(np.linalg.norm(diff_end))
    endpoint_rmsd = float(math.sqrt(float(np.mean(np.sum(diff_end * diff_end, axis=-1)))))
    tm_val = float(compute_tm_score(pose_a, pose_b))

    # Detect chirality discrepancy between endpoints (e.g. mirror-image / D-flip fold!)
    d_a = _count_d_chirality_violations(pose_a)
    d_b = _count_d_chirality_violations(pose_b)
    chirality_conflict = abs(d_a - d_b) > 0

    waypoints: list[GeodesicWaypoint] = []
    prev_ca = ca_a.copy()
    path_len = 0.0
    max_proj_detour = 0.0
    max_step_rmsd = 0.0
    n_infeasible = 0
    n_mid_barriers = 0
    midpoint_pose: Pose | None = None
    mid_idx = (n_waypoints + 1) // 2

    for step_k in range(1, n_waypoints + 1):
        frac_t = float(step_k) / float(n_waypoints + 1)
        alpha = 1.0 / float(n_waypoints + 2 - step_k)
        guess_ca = (1.0 - alpha) * prev_ca + alpha * ca_b
        guess_pose = _rigid_shift_pose_to_ca(pose_a, guess_ca, ca_a)

        proj_pose, cert = project_minimal_intervention(
            guess_pose, constraints=spec, max_outer_iters=6
        )
        _, proj_ca, _ = _extract_ca(proj_pose)

        proj_detour = float(math.sqrt(float(np.mean(np.sum((proj_ca - guess_ca) ** 2, axis=-1)))))
        step_vec = proj_ca - prev_ca
        step_len = float(np.linalg.norm(step_vec))
        step_rmsd = float(math.sqrt(float(np.mean(np.sum(step_vec * step_vec, axis=-1)))))
        mid_ca = 0.5 * (prev_ca + proj_ca)
        mid_clashes = _count_ca_steric_clashes(mid_ca, adj_a, spec.steric_min_A)

        path_len += step_len
        max_proj_detour = max(max_proj_detour, proj_detour)
        max_step_rmsd = max(max_step_rmsd, step_rmsd)
        if not cert.feasible:
            n_infeasible += 1
        if mid_clashes > 0:
            n_mid_barriers += 1
        if step_k == mid_idx:
            midpoint_pose = proj_pose

        waypoints.append(
            GeodesicWaypoint(
                step_index=step_k,
                fraction_t=frac_t,
                feasible=cert.feasible,
                n_violations_after=cert.n_violations_after,
                projection_detour_rmsd_A=proj_detour,
                lean_displacement_floor_A2=cert.displacement_sq_lower_bound_A2,
                step_rmsd_from_prev_A=step_rmsd,
                midpoint_steric_clashes=mid_clashes,
            )
        )
        prev_ca = proj_ca

    # Final segment from last waypoint to aligned pose_b
    final_vec = ca_b - prev_ca
    final_len = float(np.linalg.norm(final_vec))
    final_rmsd = float(math.sqrt(float(np.mean(np.sum(final_vec * final_vec, axis=-1)))))
    path_len += final_len
    max_step_rmsd = max(max_step_rmsd, final_rmsd)
    if _count_ca_steric_clashes(0.5 * (prev_ca + ca_b), adj_a, spec.steric_min_A) > 0:
        n_mid_barriers += 1

    detour_ratio = 1.0 if chord_len <= 1e-8 else max(1.0, path_len / chord_len)

    # Actionable physical classification
    if (
        chirality_conflict
        or n_infeasible > 0
        or max_proj_detour > float(max_infeasible_detour_rmsd_A)
    ):
        verdict: PathDisagreementVerdict = "topologically_incompatible"
        consensus_safe = False
        midpoint_pose = None
        recommendation = (
            "REFUSE consensus averaging: predictions are separated by a topological/chirality "
            "or infeasible steric wall (at most one fold can be physically right). Acquire "
            "independent physics/experimental discrimination."
        )
    elif (
        detour_ratio > float(max_detour_ratio)
        or max_proj_detour > float(max_projection_detour_rmsd_A)
        or n_mid_barriers > 0
    ):
        verdict = "strained_transition"
        consensus_safe = False
        recommendation = (
            "Predictions occupy distinct conformational basins separated by a kinematic detour "
            "or steric barrier. Do NOT linearly average; score both states independently."
        )
    else:
        verdict = "conformational_continuous"
        consensus_safe = True
        recommendation = (
            "Low-detour feasible kinematic path connects both predictions; disagreement is a "
            "continuous conformational mode and `consensus_midpoint_pose` is geometrically valid."
        )

    prov = capture_provenance(
        poses=[pose_a, pose_b],
        parameters={
            "method": "assess_kinematic_path_disagreement",
            "n_waypoints": n_waypoints,
            "verdict": verdict,
            "detour_ratio": round(detour_ratio, 4),
        },
    )
    summary = (
        f"KinematicPathDisagreement `{pose_a.name}` vs `{pose_b.name}`: verdict={verdict}, "
        f"RMSD={endpoint_rmsd:.2f} A, TM={tm_val:.3f}, detour_ratio={detour_ratio:.3f}, "
        f"max_proj_detour={max_proj_detour:.3f} A, infeasible_pts={n_infeasible}, "
        f"mid_barriers={n_mid_barriers}."
    )
    return KinematicPathDisagreementReport(
        pose_a_name=pose_a.name,
        pose_b_name=pose_b.name,
        pose_a_sha256=hash_pose(pose_a),
        pose_b_sha256=hash_pose(pose_b),
        n_ca_aligned=n_ca,
        n_waypoints=n_waypoints,
        endpoint_ca_rmsd_A=endpoint_rmsd,
        endpoint_tm_score=tm_val,
        chord_length_A=chord_len,
        path_length_A=path_len,
        path_detour_ratio=detour_ratio,
        max_projection_detour_rmsd_A=max_proj_detour,
        max_step_rmsd_A=max_step_rmsd,
        n_infeasible_waypoints=n_infeasible,
        n_midpoint_clash_barriers=n_mid_barriers,
        chirality_conflict=chirality_conflict,
        verdict=verdict,
        consensus_safe=consensus_safe,
        consensus_midpoint_pose=midpoint_pose,
        waypoints=tuple(waypoints),
        recommendation=recommendation,
        provenance=prov,
        summary=summary,
    )


__all__ = [
    "GeodesicWaypoint",
    "KinematicPathDisagreementReport",
    "PathDisagreementVerdict",
    "assess_kinematic_path_disagreement",
]
