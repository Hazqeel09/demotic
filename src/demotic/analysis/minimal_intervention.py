"""MS-31 / MS-32 / MS-35: Minimal-Intervention Certificate, Coordinate Blame CatCIF & Certified Irreparability (`demotic.analysis.minimal_intervention`, Layer 5).

Reformulates macromolecular structure repair from score minimization (vulnerable to Goodharting)
to **certified-minimal feasibility projection**:

1. **MS-31 Primal-Dual Minimal-Intervention Certificate (`certify_minimal_intervention`,
   `project_minimal_intervention`)**:
   - **Primal upper bound `U`**: achieved squared displacement ``||Y - X||_F^2`` on the feasible
     repair ``Y`` produced by a cis-Proline-aware Active-Set Float64 Augmented Lagrangian L-BFGS-B
     projector seeded from Lean's exact pairwise optimum (`StericPack.clash_repair_attained`).
   - **Dual lower bound `L`**: exact maximum of (a) Edmonds' Blossom maximum-weight matching
     (`StericPack.clash_repair_displacement`) and (b) our concave Lagrangian QP dual
     ``D(lam) = 2 * sum(lam_e * delta_e) - sum_i (sum_{e ni i} lam_e)^2`` evaluated in exact
     ``fractions.Fraction`` arithmetic (`DemoticInvariants.lagrangian_square_completion` &
     `dual_coordinate_ascent_optimal_gain`, strictly >= matching on stars/triangles/cliques and
     emitting exact dual shadow prices ``lam_e``).
   - **Optimality ratio `rho = U / L`**: immune to score-function gaming because ``L`` depends
     purely on Lean-certified Euclidean geometry, never on ``beta2016``.
2. **MS-32 Coordinate Blame Provenance (`AtomBlame`, `seal_minimal_intervention_catcif`,
   `verify_minimal_intervention_catcif`)**:
   - Every displaced atom/residue carries its exact causal recipe (`forced_by`, `licensed_by`,
     `dual_load_A`, `was_seeded_optimal`) sealed alongside `before` and `after` structures into
     an Ed25519 DSSE / RFC 6962 Merkle CatCIF archive + tamper-evident `.blame.json` manifest.
3. **MS-35 Certified Irreparability (Refutation Gap)**:
   - Whenever the Lean-certified lower bound ``L`` exceeds the user's declared squared-displacement
     budget ``budget_A2``, no projector or force field can fix the structure within budget
     (`DemoticInvariants.minimal_repair_irreparability_wall`), returning an immediate machine-checked
     refutation with zero wasted optimization compute.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import KDTree

from demotic.analysis.metrics import BONDI_VDW_RADII_A
from demotic.core.catcif import (
    CatCIFArchive,
    verify_catcif_archive,
    write_catcif_archive,
)
from demotic.core.crypto import (
    VerificationStatus,
    build_in_toto_statement,
    canonical_json_bytes,
    compute_hmac_sha256,
    compute_verification_status,
    sign_dsse_envelope,
    verify_dsse_envelope,
    verify_hmac_sha256,
)
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import atomic_write_text
from demotic.theorems import (
    TheoremCertificate,
    certify_backbone_kinematics,
    certify_steric_packing,
)

BLAME_CATCIF_CRYPTO_DOMAIN: str = "demotic.minimal_intervention.blame.v1"
ConstraintScope = Literal["ca_backbone", "heavy_atoms"]
StopReason = Literal[
    "already_feasible",
    "feasible",
    "fixed_point_infeasible",
    "max_iters_infeasible",
    "irreparable_within_budget",
]
ViolationKind = Literal[
    "ca_steric_clash",
    "ca_bond_short",
    "ca_bond_long",
    "two_link_short",
    "two_link_long",
    "heavy_vdw_clash",
    "chirality_d_isomer",
]


def _frac_floor(val: float, denom: int = 1_000_000_000) -> Fraction:
    """Return an exact rational ``<= val`` (rounding downward so lower bounds never overestimate)."""
    if val <= 0.0:
        return Fraction(0)
    return Fraction(math.floor(val * denom), denom)


def _frac_exact(val: float, denom: int = 1_000_000_000) -> Fraction:
    """Quantize a non-negative dual multiplier to an exact rational (any lam >= 0 is sound!)."""
    if val <= 0.0:
        return Fraction(0)
    return Fraction(round(val * denom), denom)


@dataclass(frozen=True)
class MinimalConstraintSpec:
    """Declarative geometric feasibility constraints for MS-31 Minimal-Intervention repair."""

    scope: ConstraintScope = "ca_backbone"
    steric_min_A: float = 3.70
    bond_min_A: float = 3.65
    bond_max_A: float = 3.95
    cis_pro_bond_min_A: float = 2.80
    cis_pro_bond_max_A: float = 3.15
    two_link_min_A: float = 4.50
    two_link_max_A: float = 7.35
    chain_break_cutoff_A: float = 4.50
    check_two_link: bool = False
    check_chirality: bool = True
    vdw_overlap_tol_A: float = 0.60
    feasibility_tol_A: float = 1e-4

    def __post_init__(self) -> None:
        if self.scope not in ("ca_backbone", "heavy_atoms"):
            raise ValueError(
                f"Unsupported scope={self.scope!r}; expected 'ca_backbone' or 'heavy_atoms'."
            )
        for name, v in (
            ("steric_min_A", self.steric_min_A),
            ("bond_min_A", self.bond_min_A),
            ("bond_max_A", self.bond_max_A),
            ("cis_pro_bond_min_A", self.cis_pro_bond_min_A),
            ("cis_pro_bond_max_A", self.cis_pro_bond_max_A),
            ("two_link_min_A", self.two_link_min_A),
            ("two_link_max_A", self.two_link_max_A),
            ("chain_break_cutoff_A", self.chain_break_cutoff_A),
            ("feasibility_tol_A", self.feasibility_tol_A),
        ):
            if isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0.0:
                raise ValueError(f"{name} must be a finite positive float, got {v!r}.")
        if self.bond_min_A >= self.bond_max_A:
            raise ValueError(
                f"Require bond_min_A < bond_max_A, got [{self.bond_min_A}, {self.bond_max_A}]."
            )
        if self.cis_pro_bond_min_A >= self.cis_pro_bond_max_A:
            raise ValueError(
                f"Require cis_pro_bond_min_A < cis_pro_bond_max_A, got "
                f"[{self.cis_pro_bond_min_A}, {self.cis_pro_bond_max_A}]."
            )
        if self.two_link_min_A >= self.two_link_max_A:
            raise ValueError(
                f"Require two_link_min_A < two_link_max_A, got "
                f"[{self.two_link_min_A}, {self.two_link_max_A}]."
            )
        if (
            isinstance(self.vdw_overlap_tol_A, bool)
            or not math.isfinite(float(self.vdw_overlap_tol_A))
            or float(self.vdw_overlap_tol_A) < 0.0
        ):
            raise ValueError(
                f"vdw_overlap_tol_A must be finite and >= 0, got {self.vdw_overlap_tol_A!r}."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "scope": self.scope,
            "steric_min_A": self.steric_min_A,
            "bond_min_A": self.bond_min_A,
            "bond_max_A": self.bond_max_A,
            "cis_pro_bond_min_A": self.cis_pro_bond_min_A,
            "cis_pro_bond_max_A": self.cis_pro_bond_max_A,
            "two_link_min_A": self.two_link_min_A,
            "two_link_max_A": self.two_link_max_A,
            "chain_break_cutoff_A": self.chain_break_cutoff_A,
            "check_two_link": self.check_two_link,
            "check_chirality": self.check_chirality,
            "vdw_overlap_tol_A": self.vdw_overlap_tol_A,
            "feasibility_tol_A": self.feasibility_tol_A,
        }


@dataclass(frozen=True)
class DistanceViolation:
    """One pairwise distance constraint violation with exact Euclidean shortfall ``delta_A``."""

    atom_i: int
    atom_j: int
    kind: ViolationKind
    label: str
    observed_A: float
    target_A: float
    delta_A: float

    def to_dict(self) -> dict[str, object]:
        return {
            "atom_i": self.atom_i,
            "atom_j": self.atom_j,
            "kind": self.kind,
            "label": self.label,
            "observed_A": round(self.observed_A, 5),
            "target_A": round(self.target_A, 5),
            "delta_A": round(self.delta_A, 5),
        }


@dataclass(frozen=True)
class DualShadowPrice:
    """Lagrangian QP dual shadow price ``lambda_A`` for a violated constraint edge."""

    atom_i: int
    atom_j: int
    kind: ViolationKind
    label: str
    delta_A: float
    lambda_A: float

    def to_dict(self) -> dict[str, object]:
        return {
            "atom_i": self.atom_i,
            "atom_j": self.atom_j,
            "kind": self.kind,
            "label": self.label,
            "delta_A": round(self.delta_A, 5),
            "lambda_A": round(self.lambda_A, 6),
        }


@dataclass(frozen=True)
class AtomBlame:
    """MS-32 per-atom causal provenance answering 'why did this atom move here?'."""

    atom_index: int
    chain_id: str
    res_id: int
    res_name: str
    atom_name: str
    displacement_A: float
    displacement_sq_A2: float
    forced_by: tuple[str, ...]
    licensed_by: str
    dual_load_A: float
    was_seeded_optimal: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "atom_index": self.atom_index,
            "chain_id": self.chain_id,
            "res_id": self.res_id,
            "res_name": self.res_name,
            "atom_name": self.atom_name,
            "displacement_A": round(self.displacement_A, 5),
            "displacement_sq_A2": round(self.displacement_sq_A2, 6),
            "forced_by": list(self.forced_by),
            "licensed_by": self.licensed_by,
            "dual_load_A": round(self.dual_load_A, 5),
            "was_seeded_optimal": self.was_seeded_optimal,
        }


@dataclass(frozen=True)
class DisplacementFloorResult:
    """Exact rational-verified Lean-4 primal-dual lower bound ``L <= OPT`` on squared displacement."""

    lower_bound_A2: float
    matching_lower_bound_A2: float
    lagrangian_dual_lower_bound_A2: float
    chiral_lower_bound_A2: float
    lower_bound_exact_fraction: str
    n_distance_violations: int
    n_chiral_violations: int
    n_uncovered_violations: int
    bound_coverage_fraction: float | None
    matching_pairs: tuple[tuple[int, int, float], ...]
    shadow_prices: tuple[DualShadowPrice, ...]
    dual_loads_by_atom: dict[int, float]
    violations: tuple[DistanceViolation, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "lower_bound_A2": round(self.lower_bound_A2, 6),
            "matching_lower_bound_A2": round(self.matching_lower_bound_A2, 6),
            "lagrangian_dual_lower_bound_A2": round(self.lagrangian_dual_lower_bound_A2, 6),
            "chiral_lower_bound_A2": round(self.chiral_lower_bound_A2, 6),
            "lower_bound_exact_fraction": self.lower_bound_exact_fraction,
            "n_distance_violations": self.n_distance_violations,
            "n_chiral_violations": self.n_chiral_violations,
            "n_uncovered_violations": self.n_uncovered_violations,
            "bound_coverage_fraction": (
                None
                if self.bound_coverage_fraction is None
                else round(self.bound_coverage_fraction, 4)
            ),
            "matching_pairs": [
                [int(i), int(j), round(float(d), 5)] for i, j, d in self.matching_pairs
            ],
            "shadow_prices": [sp.to_dict() for sp in self.shadow_prices[:32]],
            "dual_loads_by_atom": {
                str(k): round(float(v), 5) for k, v in sorted(self.dual_loads_by_atom.items())[:64]
            },
            "violations": [v.to_dict() for v in self.violations[:64]],
        }


@dataclass(frozen=True)
class MinimalInterventionCertificate(DemoticReport):
    """MS-31 / MS-32 / MS-35 primal-dual Minimal-Intervention Certificate (no score in accept gate)."""

    pose_name: str
    before_pose_sha256: str
    after_pose_sha256: str
    scope: ConstraintScope
    feasible: bool
    irreparable_within_budget: bool
    budget_A2: float | None
    displacement_sq_achieved_A2: float
    displacement_sq_lower_bound_A2: float
    matching_lower_bound_A2: float
    lagrangian_dual_lower_bound_A2: float
    chiral_lower_bound_A2: float
    lower_bound_exact_fraction: str
    optimality_ratio: float | None
    exactly_minimal: bool | None
    bound_coverage_fraction: float | None
    converged: bool
    n_outer_iters_used: int
    stop_reason: StopReason
    residual_violation_classes: tuple[str, ...]
    residual_violation_counts: dict[str, int]
    n_violations_before: int
    n_violations_after: int
    n_displaced_atoms: int
    max_atom_displacement_A: float
    binding_constraints: tuple[str, ...]
    matching_pairs: tuple[tuple[int, int, float], ...]
    shadow_prices: tuple[DualShadowPrice, ...]
    per_atom_blame: tuple[AtomBlame, ...]
    lean_certificates: tuple[TheoremCertificate, ...]
    certifies_accuracy: bool
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "before_pose_sha256": self.before_pose_sha256,
            "after_pose_sha256": self.after_pose_sha256,
            "scope": self.scope,
            "feasible": self.feasible,
            "irreparable_within_budget": self.irreparable_within_budget,
            "budget_A2": self.budget_A2,
            "displacement_sq_achieved_A2": round(self.displacement_sq_achieved_A2, 6),
            "displacement_sq_lower_bound_A2": round(self.displacement_sq_lower_bound_A2, 6),
            "matching_lower_bound_A2": round(self.matching_lower_bound_A2, 6),
            "lagrangian_dual_lower_bound_A2": round(self.lagrangian_dual_lower_bound_A2, 6),
            "chiral_lower_bound_A2": round(self.chiral_lower_bound_A2, 6),
            "lower_bound_exact_fraction": self.lower_bound_exact_fraction,
            "optimality_ratio": (
                None
                if self.optimality_ratio is None or not math.isfinite(self.optimality_ratio)
                else round(self.optimality_ratio, 6)
            ),
            "exactly_minimal": self.exactly_minimal,
            "bound_coverage_fraction": (
                None
                if self.bound_coverage_fraction is None
                else round(self.bound_coverage_fraction, 4)
            ),
            "converged": self.converged,
            "n_outer_iters_used": self.n_outer_iters_used,
            "stop_reason": self.stop_reason,
            "residual_violation_classes": list(self.residual_violation_classes),
            "residual_violation_counts": dict(self.residual_violation_counts),
            "n_violations_before": self.n_violations_before,
            "n_violations_after": self.n_violations_after,
            "n_displaced_atoms": self.n_displaced_atoms,
            "max_atom_displacement_A": round(self.max_atom_displacement_A, 5),
            "binding_constraints": list(self.binding_constraints[:64]),
            "matching_pairs": [
                [int(i), int(j), round(float(d), 5)] for i, j, d in self.matching_pairs
            ],
            "shadow_prices": [sp.to_dict() for sp in self.shadow_prices[:32]],
            "per_atom_blame": [b.to_dict() for b in self.per_atom_blame[:128]],
            "lean_certificates": [c.to_dict() for c in self.lean_certificates],
            "certifies_accuracy": self.certifies_accuracy,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class BlameCatCIFVerificationReport(DemoticReport):
    """Fail-closed 5-state verification report for a sealed MS-32 Coordinate-Blame CatCIF bundle."""

    archive_path: str
    blame_manifest_path: str
    verified: bool
    verification_status: VerificationStatus
    integrity_mode: str
    catcif_merkle_root_sha256: str
    before_pose_sha256: str
    after_pose_sha256: str
    n_blame_entries: int
    issues: tuple[str, ...]
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "archive_path": self.archive_path,
            "blame_manifest_path": self.blame_manifest_path,
            "verified": self.verified,
            "verification_status": self.verification_status,
            "integrity_mode": self.integrity_mode,
            "catcif_merkle_root_sha256": self.catcif_merkle_root_sha256,
            "before_pose_sha256": self.before_pose_sha256,
            "after_pose_sha256": self.after_pose_sha256,
            "n_blame_entries": self.n_blame_entries,
            "issues": list(self.issues),
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


# ---------------------------------------------------------------------------
# Internal Topology & Violation Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScopedGeometry:
    atom_indices: np.ndarray  # global AtomArray indices
    coords: np.ndarray  # [M, 3] float64
    labels: tuple[str, ...]
    chains: tuple[str, ...]
    res_ids: tuple[int, ...]
    res_names: tuple[str, ...]
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    adj_bonds: tuple[tuple[int, int, float, float], ...]  # (i, j, bmin, bmax) in local indices
    adj_set: frozenset[tuple[int, int]]
    two_links: tuple[tuple[int, int], ...]
    same_res_pairs: frozenset[tuple[int, int]]


def _extract_scoped_geometry(
    pose: Pose,
    spec: MinimalConstraintSpec,
    *,
    reference_pose: Pose | None = None,
) -> _ScopedGeometry:
    """Extract constrained atom coordinates, covalent trans/cis-Pro bonds, and labels."""
    arr = pose._atom_array_readonly()
    coords_all = pose.coords_numpy().astype(np.float64)
    ref_coords_all = (
        reference_pose.coords_numpy().astype(np.float64)
        if reference_pose is not None
        else coords_all
    )

    if spec.scope == "ca_backbone":
        mask = (~arr.hetero) & (arr.atom_name == "CA")
    else:
        elems_up = np.char.upper(np.char.strip(arr.element.astype(str)))
        mask = (~arr.hetero) & (elems_up != "H") & (elems_up != "D")

    atom_indices = np.flatnonzero(mask)
    coords = coords_all[atom_indices]
    ref_coords = ref_coords_all[atom_indices]
    chains = tuple(str(arr.chain_id[i]) for i in atom_indices)
    res_ids = tuple(int(arr.res_id[i]) for i in atom_indices)
    res_names = tuple(str(arr.res_name[i]).strip().upper() for i in atom_indices)
    atom_names = tuple(str(arr.atom_name[i]).strip() for i in atom_indices)
    elements = tuple(str(arr.element[i]).strip().upper() for i in atom_indices)
    labels = tuple(f"{c}:{r}:{an}" for c, r, an in zip(chains, res_ids, atom_names, strict=True))

    adj_bonds: list[tuple[int, int, float, float]] = []
    adj_set_mut: set[tuple[int, int]] = set()
    two_links: list[tuple[int, int]] = []
    same_res_mut: set[tuple[int, int]] = set()

    ca_local_indices = [i for i, an in enumerate(atom_names) if an == "CA"]
    m_ca = len(ca_local_indices)
    has_bond = [False] * max(0, m_ca - 1)
    for k in range(m_ca - 1):
        i = ca_local_indices[k]
        j = ca_local_indices[k + 1]
        if chains[i] == chains[j]:
            d_ref = float(np.linalg.norm(ref_coords[j] - ref_coords[i]))
            if d_ref <= spec.chain_break_cutoff_A:
                is_cis_pro = res_names[j] == "PRO" and 2.5 <= d_ref <= 3.35
                bmin = spec.cis_pro_bond_min_A if is_cis_pro else spec.bond_min_A
                bmax = spec.cis_pro_bond_max_A if is_cis_pro else spec.bond_max_A
                adj_bonds.append((i, j, bmin, bmax))
                adj_set_mut.add((i, j))
                has_bond[k] = True
    if spec.check_two_link:
        for k in range(m_ca - 2):
            if has_bond[k] and has_bond[k + 1]:
                two_links.append((ca_local_indices[k], ca_local_indices[k + 2]))

    if spec.scope == "heavy_atoms":
        # Heavy-atom scope: exclude intra-residue and sequential peptide-neighbor pairs from VDW clash
        res_keys = [(c, r) for c, r in zip(chains, res_ids, strict=True)]
        by_res: dict[tuple[str, int], list[int]] = {}
        for idx_loc, rk in enumerate(res_keys):
            by_res.setdefault(rk, []).append(idx_loc)
        ordered_keys = list(by_res.keys())
        for k_pos, rk in enumerate(ordered_keys):
            idxs = by_res[rk]
            for a_p in range(len(idxs)):
                for b_p in range(a_p + 1, len(idxs)):
                    same_res_mut.add((idxs[a_p], idxs[b_p]))
            if k_pos + 1 < len(ordered_keys):
                nxt = ordered_keys[k_pos + 1]
                if nxt[0] == rk[0] and abs(nxt[1] - rk[1]) <= 1:
                    for ia in idxs:
                        for ib in by_res[nxt]:
                            lo, hi = (ia, ib) if ia < ib else (ib, ia)
                            same_res_mut.add((lo, hi))

    return _ScopedGeometry(
        atom_indices=atom_indices,
        coords=coords,
        labels=labels,
        chains=chains,
        res_ids=res_ids,
        res_names=res_names,
        atom_names=atom_names,
        elements=elements,
        adj_bonds=tuple(adj_bonds),
        adj_set=frozenset(adj_set_mut),
        two_links=tuple(two_links),
        same_res_pairs=frozenset(same_res_mut),
    )


def _count_d_chirality_violations(pose: Pose) -> int:
    """Count non-GLY protein residues whose tetrahedral N-CA-C-CB signed volume is D-chiral."""
    arr = pose._atom_array_readonly()
    coords = pose.coords_numpy().astype(np.float64)
    res_atoms: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    res_names: dict[tuple[str, int, str], str] = {}
    for idx in range(len(arr)):
        if arr.hetero[idx]:
            continue
        an = str(arr.atom_name[idx]).strip()
        if an not in ("N", "CA", "C", "CB"):
            continue
        rk = (str(arr.chain_id[idx]), int(arr.res_id[idx]), str(arr.ins_code[idx]))
        res_atoms.setdefault(rk, {})[an] = coords[idx]
        res_names[rk] = str(arr.res_name[idx]).strip().upper()

    n_d = 0
    for rk, amap in res_atoms.items():
        if res_names.get(rk) == "GLY":
            continue
        if all(k in amap for k in ("N", "CA", "C", "CB")):
            v_n = amap["N"] - amap["CA"]
            v_c = amap["C"] - amap["CA"]
            v_cb = amap["CB"] - amap["CA"]
            vol = float(np.dot(np.cross(v_n, v_c), v_cb))
            if vol < -0.25:
                n_d += 1
    return n_d


def _find_distance_violations(
    geom: _ScopedGeometry,
    coords: np.ndarray,
    spec: MinimalConstraintSpec,
    *,
    tol_A: float = 0.0,
) -> list[DistanceViolation]:
    """Identify every violated pairwise distance constraint in ``coords``."""
    violations: list[DistanceViolation] = []
    m = len(coords)
    if m < 2:
        return violations

    # 1. Covalent CA-CA bond intervals (enforced in BOTH ca_backbone & heavy_atoms scopes)
    for i, j, bmin, bmax in geom.adj_bonds:
        d = float(np.linalg.norm(coords[j] - coords[i]))
        if d < bmin - tol_A:
            violations.append(
                DistanceViolation(
                    atom_i=i,
                    atom_j=j,
                    kind="ca_bond_short",
                    label=f"bond_short:{geom.labels[i]}-{geom.labels[j]}",
                    observed_A=d,
                    target_A=bmin,
                    delta_A=bmin - d,
                )
            )
        elif d > bmax + tol_A:
            violations.append(
                DistanceViolation(
                    atom_i=i,
                    atom_j=j,
                    kind="ca_bond_long",
                    label=f"bond_long:{geom.labels[i]}-{geom.labels[j]}",
                    observed_A=d,
                    target_A=bmax,
                    delta_A=d - bmax,
                )
            )
    # 2. Optional two-link spans
    for i, j in geom.two_links:
        d = float(np.linalg.norm(coords[j] - coords[i]))
        if d < spec.two_link_min_A - tol_A:
            violations.append(
                DistanceViolation(
                    atom_i=i,
                    atom_j=j,
                    kind="two_link_short",
                    label=f"two_link_short:{geom.labels[i]}-{geom.labels[j]}",
                    observed_A=d,
                    target_A=spec.two_link_min_A,
                    delta_A=spec.two_link_min_A - d,
                )
            )
        elif d > spec.two_link_max_A + tol_A:
            violations.append(
                DistanceViolation(
                    atom_i=i,
                    atom_j=j,
                    kind="two_link_long",
                    label=f"two_link_long:{geom.labels[i]}-{geom.labels[j]}",
                    observed_A=d,
                    target_A=spec.two_link_max_A,
                    delta_A=d - spec.two_link_max_A,
                )
            )

    if spec.scope == "ca_backbone":
        # 3. Non-adjacent CA steric clashes via KDTree (O(M log M))
        tree = KDTree(coords)
        for i, j in sorted(tree.query_pairs(r=max(1e-9, spec.steric_min_A - tol_A))):
            if (i, j) in geom.adj_set:
                continue
            d = float(np.linalg.norm(coords[j] - coords[i]))
            if d < spec.steric_min_A - tol_A:
                violations.append(
                    DistanceViolation(
                        atom_i=i,
                        atom_j=j,
                        kind="ca_steric_clash",
                        label=f"clash:{geom.labels[i]}<->{geom.labels[j]}",
                        observed_A=d,
                        target_A=spec.steric_min_A,
                        delta_A=spec.steric_min_A - d,
                    )
                )
    else:
        # 3. Heavy-atom Bondi VDW steric clashes via KDTree
        max_rad = max(BONDI_VDW_RADII_A.get(el, 1.70) for el in geom.elements)
        query_r = max(1e-6, 2.0 * max_rad - spec.vdw_overlap_tol_A - tol_A)
        tree = KDTree(coords)
        for i, j in sorted(tree.query_pairs(r=query_r)):
            if (i, j) in geom.same_res_pairs:
                continue
            ri = BONDI_VDW_RADII_A.get(geom.elements[i], 1.70)
            rj = BONDI_VDW_RADII_A.get(geom.elements[j], 1.70)
            d_min = max(1.2, ri + rj - spec.vdw_overlap_tol_A)
            d = float(np.linalg.norm(coords[j] - coords[i]))
            if d < d_min - tol_A:
                violations.append(
                    DistanceViolation(
                        atom_i=i,
                        atom_j=j,
                        kind="heavy_vdw_clash",
                        label=f"vdw_clash:{geom.labels[i]}<->{geom.labels[j]}",
                        observed_A=d,
                        target_A=d_min,
                        delta_A=d_min - d,
                    )
                )

    return violations


# ---------------------------------------------------------------------------
# MS-31 Exact Lean-Certified Primal-Dual Displacement Floor
# ---------------------------------------------------------------------------


def _find_d_chirality_quads(
    geom: _ScopedGeometry,
    coords: np.ndarray,
    *,
    vol_threshold: float = -0.25,
) -> list[tuple[str, int, int, int, int, float]]:
    """Locate D-chiral ``(N, CA, C, CB)`` local-index quads in ``heavy_atoms`` scoped geometry."""
    res_atoms: dict[tuple[str, int], dict[str, int]] = {}
    res_names: dict[tuple[str, int], str] = {}
    for loc_i in range(len(geom.atom_indices)):
        an = geom.atom_names[loc_i]
        if an not in ("N", "CA", "C", "CB"):
            continue
        rk = (geom.chains[loc_i], geom.res_ids[loc_i])
        res_atoms.setdefault(rk, {})[an] = loc_i
        res_names[rk] = geom.res_names[loc_i]

    quads: list[tuple[str, int, int, int, int, float]] = []
    for rk in sorted(res_atoms):
        if res_names.get(rk) == "GLY":
            continue
        amap = res_atoms[rk]
        if not all(k in amap for k in ("N", "CA", "C", "CB")):
            continue
        i_n, i_ca, i_c, i_cb = amap["N"], amap["CA"], amap["C"], amap["CB"]
        v_n = coords[i_n] - coords[i_ca]
        v_c = coords[i_c] - coords[i_ca]
        v_cb = coords[i_cb] - coords[i_ca]
        vol = float(np.dot(np.cross(v_n, v_c), v_cb))
        if vol < vol_threshold:
            quads.append((f"chirality_d_isomer:{rk[0]}:{rk[1]}", i_n, i_ca, i_c, i_cb, vol))
    return quads


def _solve_lagrangian_dual_exact(
    violations: Sequence[DistanceViolation],
    n_atoms: int,
    *,
    max_dual_iters: int = 400,
) -> tuple[Fraction, list[DualShadowPrice], dict[int, float]]:
    """Solve concave Lagrangian QP dual and evaluate ``D(lambda)`` in exact rational arithmetic."""
    if not violations:
        return Fraction(0), [], {}
    m_v = len(violations)
    lam = np.zeros(m_v, dtype=np.float64)
    g = np.zeros(n_atoms, dtype=np.float64)
    for _ in range(max(1, int(max_dual_iters))):
        max_chg = 0.0
        for idx, v in enumerate(violations):
            old = lam[idx]
            gi = g[v.atom_i] - old
            gj = g[v.atom_j] - old
            new = max(0.0, 0.5 * (v.delta_A - gi - gj))
            if new != old:
                diff = new - old
                lam[idx] = new
                g[v.atom_i] += diff
                g[v.atom_j] += diff
                if abs(diff) > max_chg:
                    max_chg = abs(diff)
        if max_chg < 1e-12:
            break

    g_frac: dict[int, Fraction] = {}
    lin_frac = Fraction(0)
    shadow_list: list[DualShadowPrice] = []
    for idx, v in enumerate(violations):
        lam_f = float(lam[idx])
        if lam_f > 1e-12:
            lam_q = _frac_exact(lam_f)
            d_q = _frac_floor(v.delta_A)
            lin_frac += 2 * lam_q * d_q
            g_frac[v.atom_i] = g_frac.get(v.atom_i, Fraction(0)) + lam_q
            g_frac[v.atom_j] = g_frac.get(v.atom_j, Fraction(0)) + lam_q
            shadow_list.append(
                DualShadowPrice(
                    atom_i=v.atom_i,
                    atom_j=v.atom_j,
                    kind=v.kind,
                    label=v.label,
                    delta_A=v.delta_A,
                    lambda_A=lam_f,
                )
            )
    quad_frac = sum((gv * gv for gv in g_frac.values()), Fraction(0))
    dual_frac = max(Fraction(0), lin_frac - quad_frac)
    shadow_list.sort(key=lambda sp: (-sp.lambda_A, sp.atom_i, sp.atom_j))
    dual_loads = {int(k): float(v) for k, v in g_frac.items() if v > 0}
    return dual_frac, shadow_list, dual_loads


def _chiral_eckart_young_floor_exact(
    coords: np.ndarray,
    d_quads: Sequence[tuple[str, int, int, int, int, float]],
) -> tuple[Fraction, set[int]]:
    """Compute exact-rational Eckart-Young chirality lower bound sum(sigma_3(M_r)^2).

    Backed by ``DemoticInvariants.coplanar_projection_lower_bound`` (Theorem 25): any repair
    crossing the coplanar manifold from D-chirality to L-chirality must displace the 4 centered
    atoms ``(N, CA, C, CB)`` by at least ``sigma_3(M_r)^2``. Floored downward by ``1e-9`` so
    floating-point rounding can never overestimate ``L``.
    """
    chiral_frac = Fraction(0)
    chiral_atoms: set[int] = set()
    for _, i_n, i_ca, i_c, i_cb, _ in d_quads:
        x4 = coords[[i_n, i_ca, i_c, i_cb]]
        m4 = x4 - np.mean(x4, axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(m4, full_matrices=False)
        s3_sq = float(svals[2] * svals[2]) if len(svals) >= 3 else 0.0
        chiral_frac += _frac_floor(max(0.0, s3_sq - 1e-9))
        chiral_atoms.update((i_n, i_ca, i_c, i_cb))
    return chiral_frac, chiral_atoms


def compute_lean_displacement_floor(
    pose: Pose,
    *,
    constraints: MinimalConstraintSpec | None = None,
    max_dual_iters: int = 400,
) -> DisplacementFloorResult:
    """Compute the Lean-4-certified lower bound ``L <= OPT`` on squared repair displacement.

    Combines Edmonds' Blossom exact maximum-weight matching (``StericPack.clash_repair_displacement``),
    exact-rational Lagrangian QP duality (``DemoticInvariants.lagrangian_square_completion`` &
    ``dual_coordinate_ascent_optimal_gain``), and — in ``heavy_atoms`` scope — the exact
    Eckart-Young coplanar chirality floor (``DemoticInvariants.coplanar_projection_lower_bound`` &
    ``disjoint_block_lower_bound_sum``). Returns ``bound_coverage_fraction=None`` when the input
    has zero violations (refusing vacuous 100% coverage over an empty violation set).
    """
    spec = constraints or MinimalConstraintSpec()
    geom = _extract_scoped_geometry(pose, spec)
    violations = _find_distance_violations(geom, geom.coords, spec, tol_A=0.0)

    if spec.check_chirality:
        if spec.scope == "heavy_atoms":
            d_quads = _find_d_chirality_quads(geom, geom.coords)
            n_chiral = len(d_quads)
            chiral_frac, chiral_atoms = _chiral_eckart_young_floor_exact(geom.coords, d_quads)
            n_uncovered = 0  # Every D-chiral quad is covered by the Eckart-Young floor!
        else:
            d_quads = []
            n_chiral = _count_d_chirality_violations(pose)
            chiral_frac = Fraction(0)
            chiral_atoms = set()
            n_uncovered = n_chiral  # ca_backbone rigid shifts cannot alter intra-residue chirality
    else:
        d_quads = []
        n_chiral = 0
        chiral_frac = Fraction(0)
        chiral_atoms = set()
        n_uncovered = 0

    total_v = len(violations) + n_chiral
    covered_v = total_v - n_uncovered
    coverage: float | None = None if total_v == 0 else float(covered_v) / float(total_v)

    if not violations and chiral_frac == 0:
        return DisplacementFloorResult(
            lower_bound_A2=0.0,
            matching_lower_bound_A2=0.0,
            lagrangian_dual_lower_bound_A2=0.0,
            chiral_lower_bound_A2=0.0,
            lower_bound_exact_fraction="0",
            n_distance_violations=0,
            n_chiral_violations=n_chiral,
            n_uncovered_violations=n_uncovered,
            bound_coverage_fraction=coverage,
            matching_pairs=(),
            shadow_prices=(),
            dual_loads_by_atom={},
            violations=(),
        )

    n_atoms = len(geom.coords)
    # 1. Exact Edmonds' Blossom maximum-weight matching (StericPack.clash_repair_displacement)
    graph = nx.Graph()
    edge_delta: dict[tuple[int, int], float] = {}
    for v in violations:
        lo, hi = (v.atom_i, v.atom_j) if v.atom_i < v.atom_j else (v.atom_j, v.atom_i)
        if v.delta_A > edge_delta.get((lo, hi), 0.0):
            edge_delta[(lo, hi)] = v.delta_A
            graph.add_edge(lo, hi, weight=0.5 * v.delta_A * v.delta_A)

    raw_matching = nx.max_weight_matching(graph, maxcardinality=False)
    matching_pairs_list: list[tuple[int, int, float]] = []
    match_frac = Fraction(0)
    for u, w in raw_matching:
        lo, hi = (u, w) if u < w else (w, u)
        d_val = edge_delta[(lo, hi)]
        matching_pairs_list.append((lo, hi, d_val))
        d_q = _frac_floor(d_val)
        match_frac += (d_q * d_q) / 2
    matching_pairs_list.sort(key=lambda t: (-t[2], t[0], t[1]))

    # 2. Concave Lagrangian QP Dual over all distance violations
    dual_frac, shadow_list, dual_loads = _solve_lagrangian_dual_exact(
        violations, n_atoms, max_dual_iters=max_dual_iters
    )

    # 3. Disjoint composition with Eckart-Young chirality floor (Lean Theorem 26)
    disjoint_combined_frac = chiral_frac
    if chiral_frac > 0 and violations:
        disjoint_viols = [
            v for v in violations if v.atom_i not in chiral_atoms and v.atom_j not in chiral_atoms
        ]
        if disjoint_viols:
            disjoint_dual, _, _ = _solve_lagrangian_dual_exact(
                disjoint_viols, n_atoms, max_dual_iters=max_dual_iters
            )
            disjoint_combined_frac = chiral_frac + disjoint_dual

    best_frac = max(match_frac, dual_frac, disjoint_combined_frac)

    return DisplacementFloorResult(
        lower_bound_A2=float(best_frac),
        matching_lower_bound_A2=float(match_frac),
        lagrangian_dual_lower_bound_A2=float(dual_frac),
        chiral_lower_bound_A2=float(chiral_frac),
        lower_bound_exact_fraction=f"{best_frac.numerator}/{best_frac.denominator}",
        n_distance_violations=len(violations),
        n_chiral_violations=n_chiral,
        n_uncovered_violations=n_uncovered,
        bound_coverage_fraction=coverage,
        matching_pairs=tuple(matching_pairs_list),
        shadow_prices=tuple(shadow_list),
        dual_loads_by_atom=dual_loads,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# MS-31 / MS-32 / MS-35 Primal Active-Set Minimal-Intervention Projector & Certifier
# ---------------------------------------------------------------------------


def _build_lean_certificates(
    pose_after: Pose,
    geom_after: _ScopedGeometry,
    floor: DisplacementFloorResult,
    spec: MinimalConstraintSpec,
) -> tuple[TheoremCertificate, ...]:
    """Attach genuine Lean-4 TheoremCertificates for steric clash repair & backbone kinematics."""
    certs: list[TheoremCertificate] = []
    if floor.violations:
        worst = max(floor.violations, key=lambda v: v.delta_A)
        certs.append(
            certify_steric_packing(
                n_points=max(2, len(geom_after.coords)),
                d_min_A=worst.target_A,
                max_overlap_delta_A=worst.delta_A,
            )
        )
    else:
        certs.append(
            certify_steric_packing(
                n_points=max(2, len(geom_after.coords)),
                d_min_A=spec.steric_min_A,
                max_overlap_delta_A=0.0,
            )
        )
    if spec.scope == "ca_backbone" and len(geom_after.adj_bonds) >= 2:
        b0 = geom_after.adj_bonds[0]
        b1 = geom_after.adj_bonds[1]
        l1 = float(np.linalg.norm(geom_after.coords[b0[1]] - geom_after.coords[b0[0]]))
        l2 = float(np.linalg.norm(geom_after.coords[b1[1]] - geom_after.coords[b1[0]]))
        span = float(np.linalg.norm(geom_after.coords[b1[1]] - geom_after.coords[b0[0]]))
        certs.append(
            certify_backbone_kinematics(
                bond_lengths_A=[l1, l2],
                target_end_to_end_A=span,
            )
        )
    del pose_after
    return tuple(certs)


def _compute_atom_blame(
    geom_before: _ScopedGeometry,
    coords_after: np.ndarray,
    floor: DisplacementFloorResult,
    seeded_atoms: frozenset[int],
    *,
    chiral_labels_by_atom: Mapping[int, str] | None = None,
    tol_disp_A: float = 1e-6,
) -> tuple[AtomBlame, ...]:
    """Construct MS-32 per-atom causal displacement blame entries."""
    incident: dict[int, list[str]] = {}
    for v in floor.violations:
        incident.setdefault(v.atom_i, []).append(v.label)
        incident.setdefault(v.atom_j, []).append(v.label)
    if chiral_labels_by_atom:
        for loc_i, clbl in chiral_labels_by_atom.items():
            incident.setdefault(loc_i, []).append(clbl)

    blames: list[AtomBlame] = []
    for loc_i in range(len(geom_before.coords)):
        dx = coords_after[loc_i] - geom_before.coords[loc_i]
        disp_sq = float(np.dot(dx, dx))
        disp = math.sqrt(disp_sq)
        if disp <= tol_disp_A:
            continue
        forced = tuple(sorted(set(incident.get(loc_i, ())))) or ("coupled_constraint_propagation",)
        has_bond = any(lbl.startswith(("bond_", "two_link_")) for lbl in forced)
        has_clash = any("clash" in lbl for lbl in forced)
        has_chiral = any(lbl.startswith("chirality_") for lbl in forced)
        if has_chiral and (has_clash or has_bond):
            licensed = "DemoticInvariants.coplanar_projection_lower_bound+DemoticInvariants.disjoint_block_lower_bound_sum"
        elif has_chiral:
            licensed = "DemoticInvariants.coplanar_projection_lower_bound"
        elif has_clash and has_bond:
            licensed = "StericPack.clash_repair_displacement+DemoticInvariants.lagrangian_square_completion"
        elif has_clash:
            licensed = "StericPack.clash_repair_displacement"
        elif has_bond:
            licensed = "BackboneKin.chain_reachability_bounds+DemoticInvariants.lagrangian_square_completion"
        else:
            licensed = "DemoticInvariants.lagrangian_square_completion"
        blames.append(
            AtomBlame(
                atom_index=int(geom_before.atom_indices[loc_i]),
                chain_id=geom_before.chains[loc_i],
                res_id=geom_before.res_ids[loc_i],
                res_name=geom_before.res_names[loc_i],
                atom_name=geom_before.atom_names[loc_i],
                displacement_A=disp,
                displacement_sq_A2=disp_sq,
                forced_by=forced,
                licensed_by=licensed,
                dual_load_A=floor.dual_loads_by_atom.get(loc_i, 0.0),
                was_seeded_optimal=loc_i in seeded_atoms,
            )
        )
    blames.sort(key=lambda b: (-b.displacement_sq_A2, b.atom_index))
    return tuple(blames)


def certify_minimal_intervention(
    before: Pose,
    after: Pose,
    *,
    constraints: MinimalConstraintSpec | None = None,
    budget_A2: float | None = None,
    seeded_atoms: frozenset[int] = frozenset(),
    converged: bool | None = None,
    n_outer_iters_used: int = 0,
    stop_reason: StopReason | None = None,
) -> MinimalInterventionCertificate:
    """Certify a repaired structure ``after`` relative to ``before`` via primal-dual Lean bounds.

    Computes achieved squared displacement ``U = ||Y - X||^2`` and Lean-certified lower bound
    ``L <= OPT`` purely from Euclidean geometry (no ``beta2016`` score enters the gate).
    When ``before`` has zero violations and was not displaced, refuses to make a vacuous
    optimality claim (``optimality_ratio=None``, ``exactly_minimal=None``,
    ``bound_coverage_fraction=None``, ``stop_reason="already_feasible"``).
    """
    if budget_A2 is not None and (
        isinstance(budget_A2, bool) or not math.isfinite(float(budget_A2)) or float(budget_A2) < 0.0
    ):
        raise ValueError(f"budget_A2 must be finite and >= 0 or None, got {budget_A2!r}.")
    if before.n_atoms != after.n_atoms:
        raise ValueError(
            f"before and after must have identical atom counts; got {before.n_atoms} vs {after.n_atoms}."
        )

    spec = constraints or MinimalConstraintSpec()
    geom_before = _extract_scoped_geometry(before, spec)
    geom_after = _extract_scoped_geometry(after, spec, reference_pose=before)
    if len(geom_before.coords) != len(geom_after.coords):
        raise ValueError("before and after scoped atom selections do not match.")

    floor = compute_lean_displacement_floor(before, constraints=spec)
    viol_after = _find_distance_violations(
        geom_after, geom_after.coords, spec, tol_A=spec.feasibility_tol_A
    )
    n_d_after = _count_d_chirality_violations(after) if spec.check_chirality else 0
    n_viol_before = floor.n_distance_violations + floor.n_chiral_violations
    n_viol_after = len(viol_after) + n_d_after
    feasible = n_viol_after == 0

    res_counts: dict[str, int] = {}
    for va in viol_after:
        res_counts[va.kind] = res_counts.get(va.kind, 0) + 1
    if n_d_after > 0:
        res_counts["chirality_d_isomer"] = n_d_after
    res_classes = tuple(sorted(res_counts))

    diffs = geom_after.coords - geom_before.coords
    disp_sq_vec = np.sum(diffs * diffs, axis=-1)
    u_achieved = float(np.sum(disp_sq_vec))
    max_disp = float(np.sqrt(np.max(disp_sq_vec))) if len(disp_sq_vec) > 0 else 0.0
    n_displaced = int(np.count_nonzero(disp_sq_vec > 1e-12))

    l_bound = floor.lower_bound_A2
    irreparable = budget_A2 is not None and l_bound > float(budget_A2) + 1e-12

    opt_ratio: float | None
    exactly_minimal: bool | None
    if not feasible:
        opt_ratio = None
        exactly_minimal = None
    elif n_viol_before == 0:
        if u_achieved <= 1e-10:
            # Refuse vacuous optimality claim when the input was already feasible and unmoved!
            opt_ratio = None
            exactly_minimal = None
        else:
            # Pointless displacement of an already-feasible pose is provably non-minimal (rho=inf).
            opt_ratio = float("inf")
            exactly_minimal = False
    elif l_bound <= 1e-12:
        opt_ratio = None
        exactly_minimal = None
    else:
        opt_ratio = max(1.0, u_achieved / l_bound)
        exactly_minimal = bool(math.isfinite(opt_ratio) and abs(opt_ratio - 1.0) <= 1e-3)

    resolved_stop: StopReason
    if stop_reason is not None:
        resolved_stop = stop_reason
    elif irreparable:
        resolved_stop = "irreparable_within_budget"
    elif n_viol_before == 0 and feasible:
        resolved_stop = "already_feasible"
    elif feasible:
        resolved_stop = "feasible"
    else:
        resolved_stop = "fixed_point_infeasible"

    resolved_converged = (
        converged
        if converged is not None
        else (feasible or resolved_stop == "fixed_point_infeasible")
    )

    # Binding constraints in `after` (within 1e-2 A of the constraint boundary)
    binding: list[str] = []
    for v in floor.violations:
        d_now = float(np.linalg.norm(geom_after.coords[v.atom_j] - geom_after.coords[v.atom_i]))
        if abs(d_now - v.target_A) <= 1e-2:
            binding.append(v.label)

    chiral_labels_by_atom: dict[int, str] = {}
    if spec.scope == "heavy_atoms" and spec.check_chirality:
        for clbl, i_n, i_ca, i_c, i_cb, _ in _find_d_chirality_quads(
            geom_before, geom_before.coords
        ):
            for idx_a in (i_n, i_ca, i_c, i_cb):
                chiral_labels_by_atom[idx_a] = clbl

    blames = _compute_atom_blame(
        geom_before,
        geom_after.coords,
        floor,
        seeded_atoms,
        chiral_labels_by_atom=chiral_labels_by_atom,
    )
    lean_certs = _build_lean_certificates(after, geom_after, floor, spec)

    prov = capture_provenance(
        pose=after,
        parameters={
            "method": "certify_minimal_intervention",
            "scope": spec.scope,
            "feasible": feasible,
            "irreparable_within_budget": irreparable,
            "stop_reason": resolved_stop,
            "budget_A2": budget_A2,
            "U_A2": round(u_achieved, 6),
            "L_A2": round(l_bound, 6),
        },
    )
    cov_txt = (
        "n/a"
        if floor.bound_coverage_fraction is None
        else f"{100.0 * floor.bound_coverage_fraction:.1f}%"
    )
    if irreparable:
        summary = (
            f"IRREPARABLE within budget={budget_A2} A^2: Lean-certified floor "
            f"L={l_bound:.4f} A^2 > budget (U={u_achieved:.4f} A^2, "
            f"violations={floor.n_distance_violations}+{floor.n_chiral_violations})."
        )
    elif n_viol_before == 0 and feasible and u_achieved <= 1e-10:
        summary = (
            f"MinimalInterventionCertificate ({spec.scope}): input already feasible "
            "(0 violations); no intervention required and no optimality claim is made."
        )
    elif n_viol_before == 0 and feasible:
        summary = (
            f"MinimalInterventionCertificate ({spec.scope}): input already feasible "
            f"(0 violations) but displaced by U={u_achieved:.4f} A^2 (rho=inf, non-minimal)."
        )
    elif not feasible:
        res_txt = ", ".join(f"{k}={v}" for k, v in sorted(res_counts.items()))
        hint = ""
        if spec.scope == "ca_backbone" and list(res_counts.keys()) == ["chirality_d_isomer"]:
            hint = (
                " — scope='ca_backbone' applies rigid per-residue shifts and cannot invert "
                "intra-residue D-chirality; rerun with scope='heavy_atoms'."
            )
        summary = (
            f"MinimalInterventionCertificate ({spec.scope}): INFEASIBLE after "
            f"{n_outer_iters_used} outer iter(s) ({resolved_stop}; residual: {res_txt}; "
            f"U={u_achieved:.4f} A^2, L={l_bound:.4f} A^2, coverage={cov_txt}){hint}"
        )
    else:
        rho_txt = (
            "n/a"
            if opt_ratio is None
            else ("inf" if not math.isfinite(opt_ratio) else f"{opt_ratio:.3f}x")
        )
        summary = (
            f"MinimalInterventionCertificate ({spec.scope}): feasible=True, "
            f"U={u_achieved:.4f} A^2, L={l_bound:.4f} A^2 (matching={floor.matching_lower_bound_A2:.4f}, "
            f"dual={floor.lagrangian_dual_lower_bound_A2:.4f}, chiral={floor.chiral_lower_bound_A2:.4f}), "
            f"rho={rho_txt}, coverage={cov_txt}, displaced={n_displaced} atom(s)."
        )
    return MinimalInterventionCertificate(
        pose_name=before.name,
        before_pose_sha256=hash_pose(before),
        after_pose_sha256=hash_pose(after),
        scope=spec.scope,
        feasible=feasible,
        irreparable_within_budget=irreparable,
        budget_A2=budget_A2,
        displacement_sq_achieved_A2=u_achieved,
        displacement_sq_lower_bound_A2=l_bound,
        matching_lower_bound_A2=floor.matching_lower_bound_A2,
        lagrangian_dual_lower_bound_A2=floor.lagrangian_dual_lower_bound_A2,
        chiral_lower_bound_A2=floor.chiral_lower_bound_A2,
        lower_bound_exact_fraction=floor.lower_bound_exact_fraction,
        optimality_ratio=opt_ratio,
        exactly_minimal=exactly_minimal,
        bound_coverage_fraction=floor.bound_coverage_fraction,
        converged=resolved_converged,
        n_outer_iters_used=n_outer_iters_used,
        stop_reason=resolved_stop,
        residual_violation_classes=res_classes,
        residual_violation_counts=res_counts,
        n_violations_before=n_viol_before,
        n_violations_after=n_viol_after,
        n_displaced_atoms=n_displaced,
        max_atom_displacement_A=max_disp,
        binding_constraints=tuple(sorted(set(binding))),
        matching_pairs=floor.matching_pairs,
        shadow_prices=floor.shadow_prices,
        per_atom_blame=blames,
        lean_certificates=lean_certs,
        certifies_accuracy=False,
        provenance=prov,
        summary=summary,
    )


def _al_objective_and_grad(
    flat: np.ndarray,
    x0_sub: np.ndarray,
    c_loc: list[tuple[int, int, float, tuple[str, int, int]]],
    b_loc: list[tuple[int, int, float, float, tuple[str, int, int]]],
    t_loc: list[tuple[int, int, tuple[str, int, int]]],
    chiral_loc: list[tuple[int, int, int, int, tuple[str, int, int]]],
    nu: dict[tuple[str, int, int], float],
    mu: float,
    two_link_min_A: float,
    two_link_max_A: float,
    chiral_target_vol: float,
) -> tuple[float, np.ndarray]:
    ys = flat.reshape(-1, 3)
    dx = ys - x0_sub
    val = 0.5 * float(np.sum(dx * dx))
    grad = dx.copy()
    for ia, ja, dmin, key in c_loc:
        v = ys[ia] - ys[ja]
        d = float(np.linalg.norm(v))
        viol = dmin - d
        if viol > 0.0:
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            u = v / d if d > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            gvec = -(lam_v + mu * viol) * u
            grad[ia] += gvec
            grad[ja] -= gvec
    for ia, ja, bmin, bmax, key in b_loc:
        v = ys[ia] - ys[ja]
        d = float(np.linalg.norm(v))
        if d < bmin:
            viol = bmin - d
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            u = v / d if d > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            gvec = -(lam_v + mu * viol) * u
            grad[ia] += gvec
            grad[ja] -= gvec
        elif d > bmax:
            viol = d - bmax
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            u = v / d
            gvec = (lam_v + mu * viol) * u
            grad[ia] += gvec
            grad[ja] -= gvec
    for ia, ja, key in t_loc:
        v = ys[ia] - ys[ja]
        d = float(np.linalg.norm(v))
        if d < two_link_min_A:
            viol = two_link_min_A - d
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            u = v / d if d > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            gvec = -(lam_v + mu * viol) * u
            grad[ia] += gvec
            grad[ja] -= gvec
        elif d > two_link_max_A:
            viol = d - two_link_max_A
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            u = v / d
            gvec = (lam_v + mu * viol) * u
            grad[ia] += gvec
            grad[ja] -= gvec
    for i_n, i_ca, i_c, i_cb, key in chiral_loc:
        v_n = ys[i_n] - ys[i_ca]
        v_c = ys[i_c] - ys[i_ca]
        v_cb = ys[i_cb] - ys[i_ca]
        vol = float(np.dot(np.cross(v_n, v_c), v_cb))
        viol = chiral_target_vol - vol
        if viol > 0.0:
            lam_v = nu.get(key, 0.0)
            val += lam_v * viol + 0.5 * mu * viol * viol
            coeff = -(lam_v + mu * viol)
            g_cb = np.cross(v_n, v_c)
            g_n = np.cross(v_c, v_cb)
            g_c = np.cross(v_cb, v_n)
            g_ca = -(g_n + g_c + g_cb)
            grad[i_n] += coeff * g_n
            grad[i_ca] += coeff * g_ca
            grad[i_c] += coeff * g_c
            grad[i_cb] += coeff * g_cb
    return val, grad.reshape(-1)


def project_minimal_intervention(
    pose: Pose,
    *,
    constraints: MinimalConstraintSpec | None = None,
    budget_A2: float | None = None,
    max_outer_iters: int = 10,
) -> tuple[Pose, MinimalInterventionCertificate]:
    """Project ``pose`` onto geometric feasibility at near-minimal squared displacement ``||Y - X||^2``.

    1. Evaluates the Lean-4 dual lower bound ``L`` first; if ``budget_A2`` is given and
       ``L > budget_A2``, refuses immediately (MS-35 Certified Irreparability) with zero
       wasted optimization compute.
    2. Seeds disjoint matching clashes with Lean's exact ``StericPack.clash_repair_attained``
       symmetric half-delta move — and in ``heavy_atoms`` scope seeds D-chiral residues along
       their exact Eckart-Young minimum-norm singular mode — then runs Active-Set Float64
       Augmented Lagrangian L-BFGS-B strictly over the active violation neighborhood
       (preserving exact ``0.0000 A`` displacement on all uninvolved atoms).
    3. Propagates residue CA displacements rigidly to sidechain atoms (for ``scope="ca_backbone"``)
       or updates heavy atoms directly, and emits a verified ``MinimalInterventionCertificate``
       with explicit convergence & residual diagnostics.
    """
    if budget_A2 is not None and (
        isinstance(budget_A2, bool) or not math.isfinite(float(budget_A2)) or float(budget_A2) < 0.0
    ):
        raise ValueError(f"budget_A2 must be finite and >= 0 or None, got {budget_A2!r}.")
    if max_outer_iters < 1:
        raise ValueError(f"max_outer_iters must be >= 1, got {max_outer_iters}.")

    spec = constraints or MinimalConstraintSpec()
    floor = compute_lean_displacement_floor(pose, constraints=spec)

    # MS-35 Certified Irreparability pre-flight wall: refuse immediately if L > budget_A2!
    if budget_A2 is not None and floor.lower_bound_A2 > float(budget_A2) + 1e-12:
        cert = certify_minimal_intervention(
            pose,
            pose,
            constraints=spec,
            budget_A2=budget_A2,
            converged=True,
            n_outer_iters_used=0,
            stop_reason="irreparable_within_budget",
        )
        return pose, cert

    geom = _extract_scoped_geometry(pose, spec)
    initial_d_quads = (
        _find_d_chirality_quads(geom, geom.coords)
        if (spec.scope == "heavy_atoms" and spec.check_chirality)
        else []
    )
    if not floor.violations and not initial_d_quads:
        stop_r: StopReason = (
            "fixed_point_infeasible" if floor.n_chiral_violations > 0 else "already_feasible"
        )
        cert = certify_minimal_intervention(
            pose,
            pose,
            constraints=spec,
            budget_A2=budget_A2,
            converged=True,
            n_outer_iters_used=0,
            stop_reason=stop_r,
        )
        return pose, cert

    x0 = geom.coords.copy()
    y = x0.copy()

    # Seed disjoint matching violations with Lean's exact StericPack.clash_repair_attained move!
    viol_by_pair: dict[tuple[int, int], DistanceViolation] = {}
    for v in floor.violations:
        lo, hi = (v.atom_i, v.atom_j) if v.atom_i < v.atom_j else (v.atom_j, v.atom_i)
        if (lo, hi) not in viol_by_pair or v.delta_A > viol_by_pair[(lo, hi)].delta_A:
            viol_by_pair[(lo, hi)] = v

    seeded_set: set[int] = set()
    for lo, hi, d_val in floor.matching_pairs:
        v_rec = viol_by_pair.get((lo, hi))
        if v_rec is None:
            continue
        vec = y[lo] - y[hi]
        dist = float(np.linalg.norm(vec))
        u = vec / dist if dist > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sign = -1.0 if v_rec.kind in ("ca_bond_long", "two_link_long") else 1.0
        step = 0.5 * sign * d_val * u
        y[lo] = y[lo] + step
        y[hi] = y[hi] - step
        seeded_set.add(lo)
        seeded_set.add(hi)

    # Seed D-chiral quads in heavy_atoms scope along their exact Eckart-Young singular mode!
    chiral_target_vol = 0.05
    for _, i_n, i_ca, i_c, i_cb, _ in initial_d_quads:
        x4 = y[[i_n, i_ca, i_c, i_cb]]
        m4 = x4 - np.mean(x4, axis=0, keepdims=True)
        u_svd, svals, vt = np.linalg.svd(m4, full_matrices=False)
        if len(svals) >= 3 and svals[2] > 1e-12:
            step_dir = -float(svals[2]) * np.outer(u_svd[:, 2], vt[2, :])
            y_cand = x4 + 1.15 * step_dir
            v_test = float(
                np.dot(
                    np.cross(y_cand[0] - y_cand[1], y_cand[2] - y_cand[1]), y_cand[3] - y_cand[1]
                )
            )
            if v_test <= 0.0:
                y_cand = x4 - 1.15 * step_dir
            y[[i_n, i_ca, i_c, i_cb]] = y_cand
            seeded_set.update((i_n, i_ca, i_c, i_cb))

    # Active-Set Float64 Augmented Lagrangian L-BFGS-B minimizing 0.5*||Y - X0||^2
    mu = 50.0
    nu: dict[tuple[str, int, int], float] = {}
    iters_used = 0
    converged_flag = False
    fixed_point_plateau = False
    prev_max_viol: float | None = None
    for outer_idx in range(int(max_outer_iters)):
        iters_used = outer_idx + 1
        active_c: list[tuple[int, int, float]] = []
        active_b: list[tuple[int, int, float, float]] = []
        active_two: list[tuple[int, int]] = []
        active_chiral: list[tuple[int, int, int, int]] = []

        for i, j, bmin, bmax in geom.adj_bonds:
            d = float(np.linalg.norm(y[j] - y[i]))
            if d < bmin + 0.15 or d > bmax - 0.15:
                active_b.append((i, j, bmin, bmax))
        for i, j in geom.two_links:
            d = float(np.linalg.norm(y[j] - y[i]))
            if d < spec.two_link_min_A + 0.2 or d > spec.two_link_max_A - 0.2:
                active_two.append((i, j))

        if spec.scope == "ca_backbone":
            tree = KDTree(y)
            for i, j in sorted(tree.query_pairs(r=spec.steric_min_A + 0.45)):
                if (i, j) not in geom.adj_set:
                    active_c.append((i, j, spec.steric_min_A))
        else:
            max_rad = max(BONDI_VDW_RADII_A.get(el, 1.70) for el in geom.elements)
            query_r = max(1e-6, 2.0 * max_rad - spec.vdw_overlap_tol_A + 0.35)
            tree = KDTree(y)
            for i, j in sorted(tree.query_pairs(r=query_r)):
                if (i, j) in geom.same_res_pairs:
                    continue
                ri = BONDI_VDW_RADII_A.get(geom.elements[i], 1.70)
                rj = BONDI_VDW_RADII_A.get(geom.elements[j], 1.70)
                d_min = max(1.2, ri + rj - spec.vdw_overlap_tol_A)
                if float(np.linalg.norm(y[j] - y[i])) < d_min + 0.35:
                    active_c.append((i, j, d_min))
            if spec.check_chirality:
                seen_chiral: set[tuple[int, int, int, int]] = set()
                for _, i_n, i_ca, i_c, i_cb, _ in initial_d_quads:
                    q_tup = (i_n, i_ca, i_c, i_cb)
                    seen_chiral.add(q_tup)
                    active_chiral.append(q_tup)
                for _, i_n, i_ca, i_c, i_cb, _ in _find_d_chirality_quads(
                    geom, y, vol_threshold=chiral_target_vol + 0.25
                ):
                    q_tup = (i_n, i_ca, i_c, i_cb)
                    if q_tup not in seen_chiral:
                        seen_chiral.add(q_tup)
                        active_chiral.append(q_tup)

        act_atoms_set: set[int] = set(seeded_set)
        for i, j, _ in active_c:
            act_atoms_set.add(i)
            act_atoms_set.add(j)
        for i, j, _, _ in active_b:
            act_atoms_set.add(i)
            act_atoms_set.add(j)
        for i, j in active_two:
            act_atoms_set.add(i)
            act_atoms_set.add(j)
        for i_n, i_ca, i_c, i_cb in active_chiral:
            act_atoms_set.update((i_n, i_ca, i_c, i_cb))
        if not act_atoms_set:
            converged_flag = True
            break

        act_atoms = sorted(act_atoms_set)
        a_map = {a: idx for idx, a in enumerate(act_atoms)}
        x0_sub = x0[act_atoms]
        y_prev_sub = y[act_atoms].copy()
        c_loc = [(a_map[i], a_map[j], dmin, ("c", i, j)) for i, j, dmin in active_c]
        b_loc = [(a_map[i], a_map[j], bmin, bmax, ("b", i, j)) for i, j, bmin, bmax in active_b]
        t_loc = [(a_map[i], a_map[j], ("t", i, j)) for i, j in active_two]
        chiral_loc = [
            (a_map[i_n], a_map[i_ca], a_map[i_c], a_map[i_cb], ("chi", i_ca, i_cb))
            for i_n, i_ca, i_c, i_cb in active_chiral
        ]

        res = minimize(
            _al_objective_and_grad,
            y_prev_sub.reshape(-1),
            args=(
                x0_sub,
                c_loc,
                b_loc,
                t_loc,
                chiral_loc,
                nu,
                mu,
                spec.two_link_min_A,
                spec.two_link_max_A,
                chiral_target_vol,
            ),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250},
        )
        y_new_sub = res.x.reshape(-1, 3)
        step_norm = float(np.max(np.abs(y_new_sub - y_prev_sub))) if len(y_new_sub) else 0.0
        y[act_atoms] = y_new_sub

        max_viol = 0.0
        for ia, ja, dmin, key in c_loc:
            d = float(np.linalg.norm(y[act_atoms[ia]] - y[act_atoms[ja]]))
            viol = max(0.0, dmin - d)
            max_viol = max(max_viol, viol)
            nu[key] = max(0.0, nu.get(key, 0.0) + mu * viol)
        for ia, ja, bmin, bmax, key in b_loc:
            d = float(np.linalg.norm(y[act_atoms[ia]] - y[act_atoms[ja]]))
            viol = max(0.0, bmin - d, d - bmax)
            max_viol = max(max_viol, viol)
            nu[key] = max(0.0, nu.get(key, 0.0) + mu * viol)
        for ia, ja, key in t_loc:
            d = float(np.linalg.norm(y[act_atoms[ia]] - y[act_atoms[ja]]))
            viol = max(0.0, spec.two_link_min_A - d, d - spec.two_link_max_A)
            max_viol = max(max_viol, viol)
            nu[key] = max(0.0, nu.get(key, 0.0) + mu * viol)
        for i_n, i_ca, i_c, i_cb, key in chiral_loc:
            v_n = y[act_atoms[i_n]] - y[act_atoms[i_ca]]
            v_c = y[act_atoms[i_c]] - y[act_atoms[i_ca]]
            v_cb = y[act_atoms[i_cb]] - y[act_atoms[i_ca]]
            vol = float(np.dot(np.cross(v_n, v_c), v_cb))
            viol = max(0.0, chiral_target_vol - vol)
            max_viol = max(max_viol, viol)
            nu[key] = max(0.0, nu.get(key, 0.0) + mu * viol)
        if max_viol <= 0.5 * spec.feasibility_tol_A:
            converged_flag = True
            break
        if (
            prev_max_viol is not None
            and step_norm < 1e-7
            and abs(prev_max_viol - max_viol) < 1e-7
            and mu >= 1e5
        ):
            fixed_point_plateau = True
            break
        prev_max_viol = max_viol
        mu = min(mu * 4.0, 1e6)

    # Apply displacements onto a new Pose (rigid per-residue shift for ca_backbone!)
    new_coords = pose.coords_numpy().astype(np.float64).copy()
    if spec.scope == "ca_backbone":
        arr = pose._atom_array_readonly()
        shift_by_res: dict[tuple[str, int], np.ndarray] = {}
        for loc_i in range(len(x0)):
            delta = y[loc_i] - x0[loc_i]
            if float(np.dot(delta, delta)) > 1e-16:
                shift_by_res[(geom.chains[loc_i], geom.res_ids[loc_i])] = delta
        for ai in range(len(arr)):
            if arr.hetero[ai]:
                continue
            rk = (str(arr.chain_id[ai]), int(arr.res_id[ai]))
            sh = shift_by_res.get(rk)
            if sh is not None:
                new_coords[ai] += sh
    else:
        new_coords[geom.atom_indices] = y

    repaired_pose = pose.with_coords(new_coords)
    # Determine exact stop_reason before building final certificate
    geom_after_chk = _extract_scoped_geometry(repaired_pose, spec, reference_pose=pose)
    rem_dist = _find_distance_violations(
        geom_after_chk, geom_after_chk.coords, spec, tol_A=spec.feasibility_tol_A
    )
    rem_d = _count_d_chirality_violations(repaired_pose) if spec.check_chirality else 0
    if len(rem_dist) + rem_d == 0:
        final_stop: StopReason = "feasible"
        final_conv = True
    elif converged_flag or fixed_point_plateau:
        final_stop = "fixed_point_infeasible"
        final_conv = True
    else:
        final_stop = "max_iters_infeasible"
        final_conv = False

    cert = certify_minimal_intervention(
        pose,
        repaired_pose,
        constraints=spec,
        budget_A2=budget_A2,
        seeded_atoms=frozenset(seeded_set),
        converged=final_conv,
        n_outer_iters_used=iters_used,
        stop_reason=final_stop,
    )
    return repaired_pose, cert


# ---------------------------------------------------------------------------
# MS-32 Tamper-Evident Coordinate-Blame CatCIF Sealing & Verification
# ---------------------------------------------------------------------------


def blame_manifest_path(archive_path: str | Path) -> Path:
    """Return the companion ``.blame.json`` manifest path for a sealed CatCIF archive."""
    p = Path(archive_path)
    return p.with_name(p.name + ".blame.json")


def seal_minimal_intervention_catcif(
    before: Pose,
    after: Pose,
    certificate: MinimalInterventionCertificate,
    archive_path: str | Path,
    *,
    ed25519_private_key: str | bytes | None = None,
    hmac_key: str | bytes | None = None,
) -> tuple[CatCIFArchive, Path]:
    """Seal ``before`` & ``after`` structures + MS-32 per-atom blame into a cryptographic CatCIF bundle."""
    if ed25519_private_key is not None and hmac_key is not None:
        raise ValueError("Specify at most one of ed25519_private_key or hmac_key.")

    arch = write_catcif_archive(
        archive_path,
        {"before": before.to_pdb_string(), "after": after.to_pdb_string()},
        ed25519_private_key=ed25519_private_key,
        hmac_key=hmac_key,
    )
    core_payload: dict[str, object] = {
        "schema_version": "demotic.minimal_intervention_blame.v1",
        "archive_name": arch.archive_path.name,
        "catcif_merkle_root_sha256": arch.merkle_root_sha256,
        "before_pose_sha256": certificate.before_pose_sha256,
        "after_pose_sha256": certificate.after_pose_sha256,
        "certificate": certificate.to_dict(),
    }
    core_bytes = canonical_json_bytes(core_payload)
    payload_sha = hashlib.sha256(core_bytes).hexdigest()

    manifest: dict[str, object] = dict(core_payload)
    manifest["payload_sha256"] = payload_sha
    if ed25519_private_key is not None:
        stmt = build_in_toto_statement(
            subject_name=arch.archive_path.name,
            subject_sha256=payload_sha,
            predicate_type="https://demotic.bio/attestations/minimal-intervention-blame/v1",
            predicate=core_payload,
        )
        manifest["integrity_mode"] = "attested_ed25519"
        manifest["dsse_envelope"] = sign_dsse_envelope(
            canonical_json_bytes(stmt),
            private_key=ed25519_private_key,
            artifact_domain=BLAME_CATCIF_CRYPTO_DOMAIN,
        )
    elif hmac_key is not None:
        hk_bytes = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        manifest["integrity_mode"] = "authenticated_hmac_sha256"
        manifest["hmac_sha256"] = compute_hmac_sha256(
            core_bytes, hk_bytes, domain=BLAME_CATCIF_CRYPTO_DOMAIN
        )
    else:
        manifest["integrity_mode"] = "integrity_only_unkeyed_sha256"

    mpath = blame_manifest_path(arch.archive_path)
    atomic_write_text(mpath, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return arch, mpath


def verify_minimal_intervention_catcif(
    archive_path: str | Path,
    *,
    ed25519_public_key: str | bytes | None = None,
    hmac_key: str | bytes | None = None,
    require_attested: bool = False,
) -> BlameCatCIFVerificationReport:
    """Fail-closed 5-state verification of a sealed MS-32 Coordinate-Blame CatCIF bundle."""
    ap = Path(archive_path)
    mp = blame_manifest_path(ap)
    issues: list[str] = []

    if not mp.is_file():
        issues.append(f"Missing companion blame manifest '{mp.name}'.")
        prov = capture_provenance(
            device="cpu", parameters={"method": "verify_minimal_intervention_catcif"}
        )
        return BlameCatCIFVerificationReport(
            archive_path=str(ap),
            blame_manifest_path=str(mp),
            verified=False,
            verification_status="failed",
            integrity_mode="missing",
            catcif_merkle_root_sha256="",
            before_pose_sha256="",
            after_pose_sha256="",
            n_blame_entries=0,
            issues=tuple(issues),
            provenance=prov,
            summary=f"Blame CatCIF verification FAILED: missing {mp.name}.",
        )

    try:
        raw_doc = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"Corrupted blame manifest JSON: {exc}")
        prov = capture_provenance(
            device="cpu", parameters={"method": "verify_minimal_intervention_catcif"}
        )
        return BlameCatCIFVerificationReport(
            archive_path=str(ap),
            blame_manifest_path=str(mp),
            verified=False,
            verification_status="failed",
            integrity_mode="corrupted",
            catcif_merkle_root_sha256="",
            before_pose_sha256="",
            after_pose_sha256="",
            n_blame_entries=0,
            issues=tuple(issues),
            provenance=prov,
            summary=f"Blame CatCIF verification FAILED: corrupted {mp.name}.",
        )

    mode = str(raw_doc.get("integrity_mode", "unknown"))
    expected_root = str(raw_doc.get("catcif_merkle_root_sha256", ""))
    before_sha = str(raw_doc.get("before_pose_sha256", ""))
    after_sha = str(raw_doc.get("after_pose_sha256", ""))
    cert_dict = raw_doc.get("certificate")
    n_blame = (
        len(cert_dict.get("per_atom_blame", ()))
        if isinstance(cert_dict, dict) and isinstance(cert_dict.get("per_atom_blame"), list)
        else 0
    )

    core_payload: dict[str, object] = {
        "schema_version": raw_doc.get("schema_version"),
        "archive_name": raw_doc.get("archive_name"),
        "catcif_merkle_root_sha256": expected_root,
        "before_pose_sha256": before_sha,
        "after_pose_sha256": after_sha,
        "certificate": cert_dict,
    }
    core_bytes = canonical_json_bytes(core_payload)
    actual_payload_sha = hashlib.sha256(core_bytes).hexdigest()
    decl_payload_sha = str(raw_doc.get("payload_sha256", ""))
    if not hmac.compare_digest(actual_payload_sha, decl_payload_sha):
        issues.append("Blame manifest payload_sha256 mismatch (tampered certificate or metadata).")

    # Verify underlying CatCIF archive against declared Merkle root & keys
    req_catcif_status: VerificationStatus | None = None
    if require_attested:
        req_catcif_status = (
            "authenticated_symmetric"
            if (hmac_key is not None and ed25519_public_key is None)
            else "attested_asymmetric"
        )
    cat_rep = verify_catcif_archive(
        ap,
        ed25519_public_key=ed25519_public_key,
        hmac_key=hmac_key,
        expected_merkle_root=expected_root or None,
        require_status=req_catcif_status,
    )
    if not cat_rep.verified:
        issues.extend(cat_rep.issues or (cat_rep.summary,))

    # Verify blame manifest cryptographic signature
    if mode == "attested_ed25519":
        env = raw_doc.get("dsse_envelope")
        if not isinstance(env, dict):
            issues.append("Blame manifest claims attested_ed25519 but lacks dsse_envelope.")
        else:
            pub_to_use: str | bytes | None = ed25519_public_key
            if pub_to_use is None:
                sigs = env.get("signatures")
                if isinstance(sigs, list) and sigs and isinstance(sigs[0], dict):
                    emb = sigs[0].get("public_key_hex")
                    if isinstance(emb, str) and emb:
                        pub_to_use = emb
            if pub_to_use is None:
                issues.append("Missing Ed25519 public key for attested_ed25519 blame manifest.")
            else:
                expected_stmt = build_in_toto_statement(
                    subject_name=str(raw_doc.get("archive_name", ap.name)),
                    subject_sha256=actual_payload_sha,
                    predicate_type="https://demotic.bio/attestations/minimal-intervention-blame/v1",
                    predicate=core_payload,
                )
                ok, _, err = verify_dsse_envelope(
                    env,
                    public_key=pub_to_use,
                    expected_artifact_domain=BLAME_CATCIF_CRYPTO_DOMAIN,
                    expected_payload_bytes=canonical_json_bytes(expected_stmt),
                )
                if not ok:
                    issues.append(f"Blame manifest Ed25519 DSSE failed: {err}")
    elif mode == "authenticated_hmac_sha256":
        if hmac_key is None:
            issues.append(
                "Blame manifest requires hmac_key for authenticated_hmac_sha256 verification."
            )
        else:
            hk_bytes = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
            mac_hex = str(raw_doc.get("hmac_sha256", ""))
            if not verify_hmac_sha256(
                core_bytes, mac_hex, hk_bytes, domain=BLAME_CATCIF_CRYPTO_DOMAIN
            ):
                issues.append("Blame manifest HMAC-SHA256 verification failed.")
    elif mode == "integrity_only_unkeyed_sha256":
        if ed25519_public_key is not None or hmac_key is not None or require_attested:
            issues.append(
                "Blame manifest is unkeyed integrity_only_unkeyed_sha256; refused under key/require_attested."
            )
    else:
        issues.append(f"Unrecognized blame manifest integrity_mode={mode!r}.")

    status = compute_verification_status(len(issues) == 0, mode)
    if require_attested and status not in ("attested_asymmetric", "authenticated_symmetric"):
        issues.append(f"require_attested=True not satisfied (status={status!r}).")
        status = "failed"
    verified = len(issues) == 0 and status != "failed" and status != "unknown_integrity_mode"

    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "verify_minimal_intervention_catcif",
            "verified": verified,
            "status": status,
        },
    )
    summary = (
        f"Blame CatCIF verification {'PASSED' if verified else 'FAILED'} "
        f"(status={status}, blame_entries={n_blame}, issues={len(issues)})."
    )
    return BlameCatCIFVerificationReport(
        archive_path=str(ap),
        blame_manifest_path=str(mp),
        verified=verified,
        verification_status=status,
        integrity_mode=mode,
        catcif_merkle_root_sha256=cat_rep.merkle_root_sha256,
        before_pose_sha256=before_sha,
        after_pose_sha256=after_sha,
        n_blame_entries=n_blame,
        issues=tuple(issues),
        provenance=prov,
        summary=summary,
    )


__all__ = [
    "BLAME_CATCIF_CRYPTO_DOMAIN",
    "AtomBlame",
    "BlameCatCIFVerificationReport",
    "ConstraintScope",
    "DisplacementFloorResult",
    "DistanceViolation",
    "DualShadowPrice",
    "MinimalConstraintSpec",
    "MinimalInterventionCertificate",
    "ViolationKind",
    "blame_manifest_path",
    "certify_minimal_intervention",
    "compute_lean_displacement_floor",
    "project_minimal_intervention",
    "seal_minimal_intervention_catcif",
    "verify_minimal_intervention_catcif",
]
