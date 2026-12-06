"""Six additional Lean 4 (v4.34.1) / Mathlib structural-biology & ML barrier certifiers (`demotic.theorems.geometry_ml`).

Implements exact rational ``fractions.Fraction`` boundary checks corresponding 1-to-1 to:
1. ``certify_backbone_kinematics``   -> ``Formal/Geometry/BackboneKin.lean``
2. ``certify_se3_frames``            -> ``Formal/Geometry/SE3Frames.lean``
3. ``certify_steric_packing``        -> ``Formal/Geometry/StericPack.lean``
4. ``certify_structural_metrics``    -> ``Formal/Geometry/StructMetric.lean``
5. ``certify_generator_selector``    -> ``Formal/Stats/GenSelect.lean``
6. ``certify_precision_drift``       -> ``Formal/Stats/PrecisionDrift.lean``
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from .base import (
    THEOREM_REGISTRY,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    check_finite_float,
    check_int,
    check_unit_closed,
    check_unit_open,
    to_fraction,
)

# ---------------------------------------------------------------------------
# 24. Backbone Kinematics & Loop Closure (Formal/Geometry/BackboneKin.lean)
# ---------------------------------------------------------------------------


def certify_backbone_kinematics(
    bond_lengths_A: Sequence[RationalLike],
    *,
    target_end_to_end_A: RationalLike | None = None,
    observed_turning_angles_rad: Sequence[float] | None = None,
    is_closed_loop: bool = False,
    lever_arm_perp_A: RationalLike | None = None,
    dihedral_step_rad: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify kinematic chain reachability, two-link closure, Fenchel total curvature, and torsion lever-arm bounds.

    Lean 4 provenance: ``Formal/Geometry/BackboneKin.lean`` Theorems 1, 2, 4, 5:
      - Chain Reachability Annulus: ``max_k (2 b_k - sum b_i) <= R <= sum b_i``.
      - Two-Link Cosine Closure (n=2): ``|b_1 - b_2| <= R <= b_1 + b_2``.
      - Discrete Fenchel Theorem (closed loops): ``sum_i arccos <u_i, u_{i+1}> >= 2*pi``.
      - Dihedral Torsion Lever-Arm Displacement: ``||r' - r|| = 2 r_perp |sin(dphi/2)| <= r_perp |dphi|``.
    """
    ref = THEOREM_REGISTRY["backbone_kinematics_barriers"]
    if not bond_lengths_A:
        raise ValueError("bond_lengths_A must be non-empty.")

    bs = [to_fraction(f"bond_lengths_A[{i}]", b) for i, b in enumerate(bond_lengths_A)]
    for i, b in enumerate(bs):
        if b <= 0:
            raise ValueError(f"bond_lengths_A[{i}] must be > 0, got {b}.")

    perimeter = sum(bs, Fraction(0))
    max_b = max(bs)
    r_min = max(Fraction(0), 2 * max_b - perimeter)
    r_max = perimeter
    loop_closure_possible = (2 * max_b) <= perimeter

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    exact_q: str = str(r_max)
    headline_val = float(r_max)
    headline_name = "max_chain_reach_A"

    if target_end_to_end_A is not None:
        r_req = to_fraction("target_end_to_end_A", target_end_to_end_A)
        if r_req < 0:
            raise ValueError(f"target_end_to_end_A must be >= 0, got {target_end_to_end_A}.")
        headline_name = "target_end_to_end_A"
        headline_val = float(r_req)
        exact_q = str(r_req)
        if not (r_min <= r_req <= r_max):
            verdict = "impossible"
            reasons.append(
                f"target span {float(r_req):.3f} A lies outside exact reachability annulus "
                f"[{float(r_min):.3f}, {float(r_max):.3f}] A"
            )

    if is_closed_loop and not loop_closure_possible:
        verdict = "impossible"
        reasons.append(
            f"closed loop impossible: longest bond {float(max_b):.3f} A exceeds half-perimeter "
            f"{float(perimeter / 2):.3f} A"
        )

    total_turning: float | None = None
    fenchel_satisfied: bool | None = None
    if observed_turning_angles_rad is not None:
        angs = [
            check_finite_float(f"observed_turning_angles_rad[{i}]", a, low=0.0, high=math.pi + 1e-9)
            for i, a in enumerate(observed_turning_angles_rad)
        ]
        total_turning = float(sum(angs))
        if is_closed_loop:
            fenchel_satisfied = total_turning >= (2.0 * math.pi - 1e-9)
            if not fenchel_satisfied:
                verdict = "impossible"
                reasons.append(
                    f"closed-loop turning sum {total_turning:.4f} rad violates Discrete Fenchel floor 2*pi={2.0 * math.pi:.4f} rad"
                )

    exact_chord_disp: float | None = None
    linear_disp_bound: float | None = None
    if lever_arm_perp_A is not None and dihedral_step_rad is not None:
        rp = to_fraction("lever_arm_perp_A", lever_arm_perp_A)
        dp = to_fraction("dihedral_step_rad", dihedral_step_rad)
        if rp < 0:
            raise ValueError(f"lever_arm_perp_A must be >= 0, got {lever_arm_perp_A}.")
        exact_chord_disp = 2.0 * float(rp) * abs(math.sin(float(dp) / 2.0))
        linear_disp_bound = float(rp) * abs(float(dp))

    if verdict == "impossible":
        summary = f"IMPOSSIBLE (BackboneKin.lean): {'; '.join(reasons)}."
        fix = "Adjust loop length, anchor span, or backbone torsion budget before running structure generation/kinematics."
    else:
        summary = (
            f"CERTIFIED (BackboneKin.lean): {len(bs)}-link chain reachability annulus is "
            f"[{float(r_min):.3f}, {float(r_max):.3f}] A (loop_closure_possible={loop_closure_possible})."
        )
        fix = "Proceed with SE(3)-equivariant POCS/SHAKE-RATTLE backbone projection."

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline_name,
        bound_value=headline_val,
        exact_rational=exact_q,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "piecewise-linear chain with fixed positive bond lengths in real inner-product space",
        ),
        metrics={
            "n_links": len(bs),
            "perimeter_A": round(float(perimeter), 6),
            "r_min_A": round(float(r_min), 6),
            "r_max_A": round(float(r_max), 6),
            "loop_closure_possible": loop_closure_possible,
            "total_turning_rad": None if total_turning is None else round(total_turning, 6),
            "fenchel_floor_rad": round(2.0 * math.pi, 6),
            "fenchel_satisfied": fenchel_satisfied,
            "torsion_exact_chord_disp_A": None
            if exact_chord_disp is None
            else round(exact_chord_disp, 6),
            "torsion_linear_upper_bound_A": None
            if linear_disp_bound is None
            else round(linear_disp_bound, 6),
        },
    )


# ---------------------------------------------------------------------------
# 25. SE(3) Frame Equivariance, Chirality & Monge Obstruction (Formal/Geometry/SE3Frames.lean)
# ---------------------------------------------------------------------------


def certify_se3_frames(
    *,
    rotation_matrices: np.ndarray | Sequence[Sequence[Sequence[float]]] | None = None,
    pair_matrix_2x2: tuple[tuple[RationalLike, RationalLike], tuple[RationalLike, RationalLike]]
    | None = None,
    orthogonality_tol: float = 1e-4,
) -> TheoremCertificate:
    """Certify SE(3) frame orthogonality, L-chirality (det > 0), and 1D-vs-2D Monge representation floor.

    Lean 4 provenance: ``Formal/Geometry/SE3Frames.lean`` Theorems 1, 2, 3, 5:
      - Proper rigid frames require ``R^T R = I`` and ``det(R) = +1`` (catches mirror-image D-reflections).
      - Monge Obstruction: any 1D additive potential ``f(i)+g(j)`` incurs exact floor
        ``max|e| >= |Delta|/4`` and ``sum e^2 >= Delta^2/4`` where
        ``Delta = (C_00 + C_11) - (C_01 + C_10)``.
    """
    ref = THEOREM_REGISTRY["se3_frame_equivariance"]
    tol = check_finite_float("orthogonality_tol", orthogonality_tol, low=0.0, strict_low=True)
    if rotation_matrices is None and pair_matrix_2x2 is None:
        raise ValueError("Provide rotation_matrices and/or pair_matrix_2x2.")

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    max_orth_err: float | None = None
    min_det: float | None = None
    n_reflections = 0
    n_frames = 0
    monge_delta: Fraction | None = None
    monge_linf_floor: Fraction | None = None
    monge_l2_sq_floor: Fraction | None = None

    if rotation_matrices is not None:
        rots = np.asarray(rotation_matrices, dtype=np.float64)
        if rots.ndim == 2:
            rots = rots[None, :, :]
        if rots.ndim != 3 or rots.shape[1:] != (3, 3):
            raise ValueError(f"rotation_matrices must have shape (..., 3, 3); got {rots.shape}.")
        if not bool(np.all(np.isfinite(rots))):
            raise ValueError("rotation_matrices must contain only finite numbers.")
        n_frames = int(rots.shape[0])
        eye3 = np.eye(3, dtype=np.float64)
        orth_errs = [float(np.linalg.norm(r.T @ r - eye3, ord="fro")) for r in rots]
        dets = [float(np.linalg.det(r)) for r in rots]
        max_orth_err = max(orth_errs) if orth_errs else 0.0
        min_det = min(dets) if dets else 1.0
        n_reflections = sum(1 for d in dets if d <= 0.0)
        if n_reflections > 0:
            verdict = "impossible"
            reasons.append(
                f"{n_reflections}/{n_frames} frame(s) have det(R) <= 0 (min det={min_det:.4f}): "
                "improper O(3) reflection / mirror-image chiral flip"
            )
        elif max_orth_err > tol:
            verdict = "refused"
            reasons.append(
                f"frame orthogonality defect ||R^T R - I||_F = {max_orth_err:.3e} > tol={tol:.3e}"
            )

    if pair_matrix_2x2 is not None:
        c00 = to_fraction("pair_matrix_2x2[0][0]", pair_matrix_2x2[0][0])
        c01 = to_fraction("pair_matrix_2x2[0][1]", pair_matrix_2x2[0][1])
        c10 = to_fraction("pair_matrix_2x2[1][0]", pair_matrix_2x2[1][0])
        c11 = to_fraction("pair_matrix_2x2[1][1]", pair_matrix_2x2[1][1])
        monge_delta = (c00 + c11) - (c01 + c10)
        monge_linf_floor = abs(monge_delta) / 4
        monge_l2_sq_floor = (monge_delta * monge_delta) / 4
        if monge_delta != 0 and verdict == "certified":
            verdict = "warning"
            reasons.append(
                f"non-zero 2x2 Monge cross-difference |Delta|={float(abs(monge_delta)):.4f} proves "
                f"any 1D-additive head suffers universal error floor >= {float(monge_linf_floor):.4f}"
            )

    if monge_linf_floor is not None:
        headline_metric = "monge_1d_linf_error_floor"
        bound_value = float(monge_linf_floor)
        exact_q: str | None = str(monge_linf_floor)
    else:
        headline_metric = "max_orthogonality_error_fro"
        bound_value = float(max_orth_err or 0.0)
        exact_q = None

    if verdict == "certified":
        summary = (
            f"CERTIFIED (SE3Frames.lean): {n_frames} proper SO(3) frame(s) "
            f"(max ||R^T R - I||_F={max_orth_err or 0.0:.2e}, min det={min_det or 1.0:.4f}, 0 reflections)."
        )
        fix = "All rigid frames are proper right-handed SE(3) frames with exact FAPE/IPA equivariance."
    else:
        summary = f"{verdict.upper()} (SE3Frames.lean): {'; '.join(reasons)}."
        fix = (
            "Enforce right-handed SO(3) SVD/Gram-Schmidt frame projection (det=+1) and retain a 2D pair trunk "
            "for non-Monge pairwise interactions."
        )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline_metric,
        bound_value=bound_value,
        exact_rational=exact_q,
        summary=summary,
        actionable_fix=fix,
        assumptions=("proper SE(3) frames obey R^T R = I and det(R) = +1",),
        metrics={
            "n_frames": n_frames,
            "max_orthogonality_error_fro": max_orth_err,
            "min_determinant": min_det,
            "n_reflections": n_reflections,
            "monge_delta": None if monge_delta is None else float(monge_delta),
            "monge_linf_floor": None if monge_linf_floor is None else float(monge_linf_floor),
            "monge_l2_sq_floor": None if monge_l2_sq_floor is None else float(monge_l2_sq_floor),
        },
    )


# ---------------------------------------------------------------------------
# 26. Steric Packing & Excluded-Volume Barriers (Formal/Geometry/StericPack.lean)
# ---------------------------------------------------------------------------


def certify_steric_packing(
    n_points: int,
    d_min_A: RationalLike,
    *,
    observed_rg_A: RationalLike | None = None,
    observed_enclosing_radius_A: RationalLike | None = None,
    max_overlap_delta_A: RationalLike | None = None,
    dim: int = 3,
) -> TheoremCertificate:
    """Certify clash-free radius-of-gyration floor, excluded-volume packing radius, and clash-repair energy wall.

    Lean 4 provenance: ``Formal/Geometry/StericPack.lean`` Theorems 1, 2, 4:
      - Clash-free Rg^2 floor: ``Rg^2 >= ((N - 1) / (2 N)) * d_min^2``.
      - Excluded-volume wall: ``R_center >= (d_min / 2) * (N^(1/d) - 1)``.
      - Minimal clash-repair squared displacement: ``||y1-x1||^2 + ||y2-x2||^2 >= delta^2 / 2``.
    """
    ref = THEOREM_REGISTRY["steric_packing_barriers"]
    n = check_int("n_points", n_points, low=1)
    d_dim = check_int("dim", dim, low=1, high=16)
    dmin = to_fraction("d_min_A", d_min_A)
    if dmin <= 0:
        raise ValueError(f"d_min_A must be > 0, got {d_min_A}.")

    rg_sq_floor = Fraction(n - 1, 2 * n) * dmin * dmin
    rg_floor = math.sqrt(float(rg_sq_floor))
    r_ball = float(dmin) / 2.0
    enclosing_r_floor = r_ball * (float(n) ** (1.0 / d_dim) - 1.0)

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []

    if observed_rg_A is not None:
        rg_obs = to_fraction("observed_rg_A", observed_rg_A)
        if rg_obs < 0:
            raise ValueError(f"observed_rg_A must be >= 0, got {observed_rg_A}.")
        if rg_obs * rg_obs < rg_sq_floor:
            verdict = "impossible"
            reasons.append(
                f"observed Rg={float(rg_obs):.3f} A violates clash-free floor {rg_floor:.3f} A "
                f"for N={n} spheres at d_min={float(dmin):.2f} A (steric clash mathematically guaranteed)"
            )

    if observed_enclosing_radius_A is not None:
        r_obs = check_finite_float(
            "observed_enclosing_radius_A", float(observed_enclosing_radius_A), low=0.0
        )
        if r_obs < enclosing_r_floor - 1e-12:
            verdict = "impossible"
            reasons.append(
                f"enclosing radius {r_obs:.3f} A < excluded-volume floor {enclosing_r_floor:.3f} A"
            )

    min_repair_sq: Fraction | None = None
    if max_overlap_delta_A is not None:
        delta = to_fraction("max_overlap_delta_A", max_overlap_delta_A)
        if delta < 0:
            raise ValueError(f"max_overlap_delta_A must be >= 0, got {max_overlap_delta_A}.")
        min_repair_sq = (delta * delta) / 2
        if delta > 0 and verdict == "certified":
            verdict = "warning"
            reasons.append(
                f"steric overlap delta={float(delta):.3f} A requires minimal squared repair displacement "
                f">= {float(min_repair_sq):.4f} A^2"
            )

    if verdict == "certified":
        summary = (
            f"CERTIFIED (StericPack.lean): N={n} centers at d_min={float(dmin):.2f} A satisfy "
            f"Rg floor >= {rg_floor:.3f} A and packing radius floor >= {enclosing_r_floor:.3f} A."
        )
        fix = "No excluded-volume obstruction detected."
    else:
        summary = f"{verdict.upper()} (StericPack.lean): {'; '.join(reasons)}."
        fix = "Run BackboneKinematicsProjector (POCS/SHAKE-RATTLE) or relax coordinates to restore steric clearance."

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="clash_free_rg_floor_A",
        bound_value=rg_floor,
        exact_rational=str(rg_sq_floor),
        summary=summary,
        actionable_fix=fix,
        assumptions=("pairwise distinct hard-sphere separation ||x_i - x_j|| >= d_min_A",),
        metrics={
            "n_points": n,
            "dim": d_dim,
            "d_min_A": float(dmin),
            "rg_sq_floor_A2": round(float(rg_sq_floor), 6),
            "rg_floor_A": round(rg_floor, 6),
            "enclosing_radius_floor_A": round(enclosing_r_floor, 6),
            "min_clash_repair_sq_disp_A2": None
            if min_repair_sq is None
            else round(float(min_repair_sq), 6),
        },
    )


# ---------------------------------------------------------------------------
# 27. Structural Metric Conversion Sandwich (Formal/Geometry/StructMetric.lean)
# ---------------------------------------------------------------------------


def certify_structural_metrics(
    *,
    f1: RationalLike,
    f2: RationalLike,
    f4: RationalLike,
    f8: RationalLike,
    d0_A: RationalLike,
    observed_tm: RationalLike | None = None,
    observed_rmsd_A: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify exact GDT-TS-to-TM layer-cake sandwich and the exact 85/256 GDT-TS vs RMSD Markov floor.

    Lean 4 provenance: ``Formal/Geometry/StructMetric.lean`` Theorems 1 & 3:
      - ``f1*w(1) + (f2-f1)*w(2) + (f4-f2)*w(4) + (f8-f4)*w(8) <= TM(d, d0) <= f1 + (f2-f1)*w(1) + (f4-f2)*w(2) + (f8-f4)*w(4) + (1-f8)*w(8)``
      - ``GDT_TS >= 1 - (85 / 256) * RMSD^2``
    """
    ref = THEOREM_REGISTRY["structural_metric_barriers"]
    q1 = check_unit_closed("f1", f1)
    q2 = check_unit_closed("f2", f2)
    q4 = check_unit_closed("f4", f4)
    q8 = check_unit_closed("f8", f8)
    if not (q1 <= q2 <= q4 <= q8):
        raise ValueError(
            f"GDT cutoff fractions must be monotone f1 <= f2 <= f4 <= f8; got ({q1}, {q2}, {q4}, {q8})."
        )
    d0 = to_fraction("d0_A", d0_A)
    if d0 <= 0:
        raise ValueError(f"d0_A must be > 0, got {d0_A}.")

    def _w(t: int) -> Fraction:
        d0_sq = d0 * d0
        return d0_sq / (d0_sq + Fraction(t * t))

    w1, w2, w4, w8 = _w(1), _w(2), _w(4), _w(8)
    tm_lo = q1 * w1 + (q2 - q1) * w2 + (q4 - q2) * w4 + (q8 - q4) * w8
    tm_hi = q1 + (q2 - q1) * w1 + (q4 - q2) * w2 + (q8 - q4) * w4 + (Fraction(1) - q8) * w8
    gdt_ts = (q1 + q2 + q4 + q8) / 4

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []

    if observed_tm is not None:
        tm_obs = check_unit_closed("observed_tm", observed_tm)
        if not (tm_lo <= tm_obs <= tm_hi):
            verdict = "impossible"
            reasons.append(
                f"reported TM={float(tm_obs):.4f} falls outside exact GDT layer-cake sandwich "
                f"[{float(tm_lo):.4f}, {float(tm_hi):.4f}] (alignment/superposition mismatch or metric bug)"
            )

    gdt_markov_floor: Fraction | None = None
    if observed_rmsd_A is not None:
        rmsd = to_fraction("observed_rmsd_A", observed_rmsd_A)
        if rmsd < 0:
            raise ValueError(f"observed_rmsd_A must be >= 0, got {observed_rmsd_A}.")
        gdt_markov_floor = Fraction(1) - Fraction(85, 256) * rmsd * rmsd
        if gdt_ts < gdt_markov_floor:
            verdict = "impossible"
            reasons.append(
                f"reported GDT_TS={float(gdt_ts):.4f} < exact 85/256 Markov floor "
                f"{float(gdt_markov_floor):.4f} for RMSD={float(rmsd):.3f} A"
            )

    if verdict == "certified":
        summary = (
            f"CERTIFIED (StructMetric.lean): GDT_TS={float(gdt_ts):.4f} implies exact TM sandwich "
            f"[{float(tm_lo):.4f}, {float(tm_hi):.4f}] at d0={float(d0):.2f} A."
        )
        fix = "Reported GDT-TS, TM-score, and RMSD are mutually consistent under StructMetric.lean."
    else:
        summary = f"IMPOSSIBLE (StructMetric.lean): {'; '.join(reasons)}."
        fix = "Audit residue alignment lengths, d0 normalization, and superposition frame consistency."

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="tm_layer_cake_lower_bound",
        bound_value=float(tm_lo),
        exact_rational=str(tm_lo),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "same aligned residue set evaluated for GDT cutoffs (1,2,4,8 A), TM(d0), and RMSD",
        ),
        metrics={
            "gdt_ts": round(float(gdt_ts), 6),
            "tm_lower_bound": round(float(tm_lo), 6),
            "tm_upper_bound": round(float(tm_hi), 6),
            "tm_lower_exact": str(tm_lo),
            "tm_upper_exact": str(tm_hi),
            "gdt_markov_floor": None
            if gdt_markov_floor is None
            else round(float(gdt_markov_floor), 6),
        },
    )


# ---------------------------------------------------------------------------
# 28. Generator-vs-Selector Regret & Best-of-K Walls (Formal/Stats/GenSelect.lean)
# ---------------------------------------------------------------------------


def certify_generator_selector(
    *,
    mean_oracle_quality: RationalLike,
    mean_selected_quality: RationalLike,
    mean_random_quality: RationalLike | None = None,
    per_sample_hit_prob: RationalLike | None = None,
    failure_delta: RationalLike = Fraction(1, 20),
    k_samples: int | None = None,
    scorer_error_eps: RationalLike | None = None,
) -> TheoremCertificate:
    """Decompose total shortfall into exact generator-ceiling gap vs selector regret + Best-of-K walls.

    Lean 4 provenance: ``Formal/Stats/GenSelect.lean`` Theorems 1, 2, 3, 4, 5:
      - ``1 - E[q_sel] = (1 - E[q_max]) + (E[q_max] - E[q_sel])`` (exact bottleneck attribution).
      - Best-of-K sandwich: ``((1-p)/p) ln(1/delta) <= K* <= (1/p) ln(1/delta)``.
      - Diminishing returns ceiling: ``g(K) <= 1 / (K + 1)``.
      - Bounded-error scorer top-1 regret: ``q_opt - q_sel <= 2 * eps``.
    """
    ref = THEOREM_REGISTRY["generator_selector_barriers"]
    q_max = check_unit_closed("mean_oracle_quality", mean_oracle_quality)
    q_sel = check_unit_closed("mean_selected_quality", mean_selected_quality)
    if q_sel > q_max:
        raise ValueError(
            f"mean_selected_quality ({float(q_sel):.4f}) cannot exceed mean_oracle_quality ({float(q_max):.4f})."
        )

    gen_gap = Fraction(1) - q_max
    sel_regret = q_max - q_sel
    total_gap = Fraction(1) - q_sel
    dominant_bottleneck = "generator_ceiling" if gen_gap >= sel_regret else "selector_regret"

    capture_fraction: Fraction | None = None
    gen_spread: Fraction | None = None
    if mean_random_quality is not None:
        q_rand = check_unit_closed("mean_random_quality", mean_random_quality)
        if q_rand > q_sel:
            raise ValueError(
                f"mean_random_quality ({float(q_rand):.4f}) exceeds mean_selected_quality ({float(q_sel):.4f})."
            )
        gen_spread = q_max - q_rand
        if gen_spread > 0:
            capture_fraction = (q_sel - q_rand) / gen_spread

    k_lo: float | None = None
    k_exact: float | None = None
    k_hi: float | None = None
    marginal_gain_ceiling: Fraction | None = None
    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []

    if per_sample_hit_prob is not None:
        p = check_unit_open("per_sample_hit_prob", per_sample_hit_prob)
        d = check_unit_open("failure_delta", failure_delta)
        log_inv_d = math.log(1.0 / float(d))
        k_lo = ((1.0 - float(p)) / float(p)) * log_inv_d
        k_exact = log_inv_d / (-math.log(1.0 - float(p)))
        k_hi = (1.0 / float(p)) * log_inv_d
        if k_samples is not None:
            ki = check_int("k_samples", k_samples, low=1)
            marginal_gain_ceiling = Fraction(1, ki + 1)
            if float(ki) < k_exact - 1e-12:
                verdict = "refused"
                reasons.append(
                    f"Best-of-K budget K={ki} < required K*={math.ceil(k_exact)} "
                    f"for hit rate p={float(p):.4f} at delta={float(d):.3f}"
                )
    elif k_samples is not None:
        ki = check_int("k_samples", k_samples, low=1)
        marginal_gain_ceiling = Fraction(1, ki + 1)

    max_top1_regret: Fraction | None = None
    if scorer_error_eps is not None:
        eps = to_fraction("scorer_error_eps", scorer_error_eps)
        if eps < 0:
            raise ValueError(f"scorer_error_eps must be >= 0, got {scorer_error_eps}.")
        max_top1_regret = 2 * eps

    if verdict == "certified" and total_gap > Fraction(1, 5):
        verdict = "warning"

    if dominant_bottleneck == "generator_ceiling":
        fix = (
            f"Generator ceiling gap ({float(gen_gap):.3f}) dominates selector regret ({float(sel_regret):.3f}): "
            "improve candidate generation / MSA / conditioning rather than tuning the reranker."
        )
    else:
        fix = (
            f"Selector regret ({float(sel_regret):.3f}) dominates generator ceiling gap ({float(gen_gap):.3f}): "
            "improve scoring/calibration/multi-draw confirmation rather than sampling more candidates."
        )

    summary = (
        f"{verdict.upper()} (GenSelect.lean): total shortfall {float(total_gap):.3f} = "
        f"generator_gap({float(gen_gap):.3f}) + selector_regret({float(sel_regret):.3f}) "
        f"[dominant={dominant_bottleneck}]" + (f"; {'; '.join(reasons)}" if reasons else "") + "."
    )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="generator_ceiling_gap"
        if dominant_bottleneck == "generator_ceiling"
        else "selector_regret",
        bound_value=float(gen_gap if dominant_bottleneck == "generator_ceiling" else sel_regret),
        exact_rational=str(gen_gap if dominant_bottleneck == "generator_ceiling" else sel_regret),
        summary=summary,
        actionable_fix=fix,
        assumptions=("quality scores normalized to [0, 1] with q_sel <= q_max <= 1",),
        metrics={
            "generator_ceiling_gap": round(float(gen_gap), 6),
            "selector_regret": round(float(sel_regret), 6),
            "total_shortfall": round(float(total_gap), 6),
            "dominant_bottleneck": dominant_bottleneck,
            "capture_fraction": None
            if capture_fraction is None
            else round(float(capture_fraction), 6),
            "generator_spread": None if gen_spread is None else round(float(gen_spread), 6),
            "best_of_k_lower": None if k_lo is None else round(k_lo, 4),
            "best_of_k_exact": None if k_exact is None else round(k_exact, 4),
            "best_of_k_upper": None if k_hi is None else round(k_hi, 4),
            "marginal_gain_ceiling": None
            if marginal_gain_ceiling is None
            else round(float(marginal_gain_ceiling), 6),
            "bounded_scorer_max_regret_2eps": None
            if max_top1_regret is None
            else round(float(max_top1_regret), 6),
        },
    )


# ---------------------------------------------------------------------------
# 29. Precision Drift, Sub-ULP & Hybrid Denoiser Bounds (Formal/Stats/PrecisionDrift.lean)
# ---------------------------------------------------------------------------


def certify_precision_drift(
    *,
    unit_roundoff: RationalLike,
    n_ops: int = 1,
    stage1_error: RationalLike | None = None,
    step_lipschitz: Sequence[RationalLike] | None = None,
    step_magnitudes: Sequence[RationalLike] | None = None,
    stage2_unit_roundoff: RationalLike | None = None,
    proposed_update_abs: RationalLike | None = None,
    max_tolerable_drift: RationalLike | None = None,
    intermediate_spacing: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify Higham gamma_K rounding, hybrid trunk-denoiser drift, sub-ULP stagnation, and double-rounding bounds.

    Lean 4 provenance: ``Formal/Stats/PrecisionDrift.lean`` Theorems 1, 2, 3, 5:
      - Higham Lemma 3.1: ``gamma_K = K*u / (1 - K*u)`` for ``K*u < 1``.
      - Hybrid Trunk + Iterative Denoiser Drift:
        ``e_S <= eps_1 * prod L_j + u_2 * sum_s M_s * prod_{j>s} L_j``.
      - Sub-ULP Stagnation Wall: ``|Delta| < u / 2 => fl(w + Delta) = w``.
      - Double-Rounding Degradation: ``|x_2 - x| <= (Delta + delta) / 2``.
    """
    ref = THEOREM_REGISTRY["precision_diffusion_barriers"]
    u = to_fraction("unit_roundoff", unit_roundoff)
    if u < 0:
        raise ValueError(f"unit_roundoff must be >= 0, got {unit_roundoff}.")
    k = check_int("n_ops", n_ops, low=1)
    ku = k * u

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []

    if ku >= Fraction(1):
        verdict = "impossible"
        gamma_k: Fraction | None = None
        reasons.append(f"Higham stability condition violated: K*u = {float(ku):.4g} >= 1")
    else:
        gamma_k = ku / (Fraction(1) - ku)

    hybrid_bound: Fraction | None = None
    if stage1_error is not None and step_lipschitz is not None and step_magnitudes is not None:
        if len(step_lipschitz) != len(step_magnitudes):
            raise ValueError("step_lipschitz and step_magnitudes must have the same length.")
        e1 = to_fraction("stage1_error", stage1_error)
        if e1 < 0:
            raise ValueError("stage1_error must be >= 0.")
        u2 = (
            to_fraction("stage2_unit_roundoff", stage2_unit_roundoff)
            if stage2_unit_roundoff is not None
            else u
        )
        if u2 < 0:
            raise ValueError("stage2_unit_roundoff must be >= 0.")
        ls = [to_fraction(f"step_lipschitz[{i}]", v) for i, v in enumerate(step_lipschitz)]
        ms = [to_fraction(f"step_magnitudes[{i}]", v) for i, v in enumerate(step_magnitudes)]
        for i, (lv, mv) in enumerate(zip(ls, ms, strict=True)):
            if lv < 0 or mv < 0:
                raise ValueError(f"step_lipschitz[{i}] and step_magnitudes[{i}] must be >= 0.")
        n_steps = len(ls)
        # Suffix products prod_{j=s+1}^{S-1} L_j
        suffix: list[Fraction] = [Fraction(1)] * (n_steps + 1)
        for s in range(n_steps - 1, -1, -1):
            suffix[s] = suffix[s + 1] * ls[s]
        term1 = e1 * suffix[0]
        term2 = u2 * sum((ms[s] * suffix[s + 1] for s in range(n_steps)), Fraction(0))
        hybrid_bound = term1 + term2

    sub_ulp_stagnated: bool | None = None
    if proposed_update_abs is not None:
        upd = to_fraction("proposed_update_abs", proposed_update_abs)
        if upd < 0:
            raise ValueError("proposed_update_abs must be >= 0.")
        sub_ulp_stagnated = (2 * upd) < u
        if sub_ulp_stagnated:
            if verdict == "certified":
                verdict = "refused"
            reasons.append(
                f"sub-ULP stagnation: |Delta|={float(upd):.3e} < u/2={float(u / 2):.3e} rounds identically to 0"
            )

    double_round_bound: Fraction | None = None
    if intermediate_spacing is not None:
        d_int = to_fraction("intermediate_spacing", intermediate_spacing)
        if d_int < 0:
            raise ValueError("intermediate_spacing must be >= 0.")
        double_round_bound = (u + d_int) / 2

    primary_q = (
        hybrid_bound if hybrid_bound is not None else (gamma_k if gamma_k is not None else ku)
    )
    if max_tolerable_drift is not None:
        tol = to_fraction("max_tolerable_drift", max_tolerable_drift)
        if tol <= 0:
            raise ValueError("max_tolerable_drift must be > 0.")
        if primary_q > tol:
            if verdict == "certified":
                verdict = "refused"
            reasons.append(
                f"precision drift bound {float(primary_q):.4e} exceeds max_tolerable_drift {float(tol):.4e}"
            )

    if verdict == "certified":
        summary = (
            f"CERTIFIED (PrecisionDrift.lean): exact drift bound={float(primary_q):.4e} "
            f"(gamma_{k}={float(gamma_k):.4e} at u={float(u):.3e})."
            if gamma_k is not None
            else f"CERTIFIED (PrecisionDrift.lean): exact drift bound={float(primary_q):.4e}."
        )
        fix = "Precision schedule is within exact certified bounds; keep late diffusion/kinematics steps in FP32/FP64."
    else:
        summary = f"{verdict.upper()} (PrecisionDrift.lean): {'; '.join(reasons)}."
        fix = "Promote late iterative steps or sub-ULP updates from BF16/FP16 to FP32/FP64 (avoid double rounding)."

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="hybrid_precision_drift_bound"
        if hybrid_bound is not None
        else "higham_gamma_k",
        bound_value=float(primary_q),
        exact_rational=str(primary_q),
        summary=summary,
        actionable_fix=fix,
        assumptions=("IEEE-754 round-to-nearest arithmetic with unit roundoff u",),
        metrics={
            "unit_roundoff": float(u),
            "n_ops": k,
            "higham_gamma_k": None if gamma_k is None else float(gamma_k),
            "hybrid_drift_bound": None if hybrid_bound is None else float(hybrid_bound),
            "sub_ulp_stagnated": sub_ulp_stagnated,
            "double_rounding_bound": None
            if double_round_bound is None
            else float(double_round_bound),
        },
    )
