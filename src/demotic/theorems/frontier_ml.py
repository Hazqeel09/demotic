"""Eleven Frontier Lean 4 (v4.34.1) / Mathlib Theorem Certifiers (`demotic.theorems.frontier_ml`, Layer 1).

Implements exact rational ``fractions.Fraction`` boundary checks corresponding 1-to-1 to
``Hazqeel09/solved`` (taking Demotic from 29 to 40 SHA-256-pinned theorem families):
 30. ``certify_flow_matching``          -> ``Formal/Physics/FlowMatching.lean``
 31. ``certify_pk_compartment``         -> ``Formal/Biophysics/PKCompartment.lean``
 32. ``certify_kabsch_rigidity``        -> ``Formal/Geometry/KabschRigid.lean``
 33. ``certify_distance_geometry``      -> ``Formal/Geometry/DistGeom.lean`` + ``TriangleClosure.lean``
 34. ``certify_docking_funnel``         -> ``Formal/Geometry/FunnelDocking.lean``
 35. ``certify_proper_calibration``     -> ``Formal/Stats/ProperScoring.lean``
 36. ``certify_ensemble_diversity``     -> ``Formal/Stats/EnsembleBlend.lean``
 37. ``certify_split_leakage``          -> ``Formal/Stats/SplitLeakage.lean``
 38. ``certify_multifidelity_surrogate``-> ``Formal/Stats/MultiFidelity.lean`` + ``SurrogateParadox.lean``
 39. ``certify_diffusion_snr``          -> ``Formal/Physics/DiffusionSNR.lean``
 40. ``certify_hessian_quantization``   -> ``Formal/Stats/HessianQuant.lean``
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
# 30. Flow-Matching Straightness & Benamou-Brenier Action (FlowMatching.lean)
# ---------------------------------------------------------------------------


def certify_flow_matching(
    step_displacements: Sequence[RationalLike],
    *,
    observed_endpoint_norm: RationalLike | None = None,
    max_curvature_ratio: RationalLike = Fraction(3, 2),
) -> TheoremCertificate:
    """Certify discrete Benamou-Brenier kinetic action floor and 1-step Euler straightness.

    Lean 4 provenance: ``Formal/Physics/FlowMatching.lean`` Theorems 1, 2, 3:
      - ``E_kin = N * sum_k ||v_k||^2 >= ||sum_k v_k||^2 = ||x_1 - x_0||^2`` with equality iff straight.
      - Straightness excess ``S_excess = E_kin - ||x_1 - x_0||^2 >= 0`` bounds 1-step Euler discretization error.
    """
    ref = THEOREM_REGISTRY["flow_matching_straightness"]
    if not step_displacements:
        raise ValueError("step_displacements must be non-empty.")
    vs = [to_fraction(f"step_displacements[{i}]", v) for i, v in enumerate(step_displacements)]
    n = len(vs)
    v_sum = sum(vs, Fraction(0))
    action_exact = Fraction(n) * sum((v * v for v in vs), Fraction(0))
    endpoint_sq = (
        to_fraction("observed_endpoint_norm", observed_endpoint_norm) ** 2
        if observed_endpoint_norm is not None
        else v_sum * v_sum
    )
    max_ratio = to_fraction("max_curvature_ratio", max_curvature_ratio)
    if max_ratio < 1:
        raise ValueError("max_curvature_ratio must be >= 1.")

    excess = action_exact - endpoint_sq
    mean_v = v_sum / Fraction(n)
    euler_deviation_bound = sum((abs(v - mean_v) for v in vs), Fraction(0)) / Fraction(n)
    straightness_ratio = (float(action_exact) / float(endpoint_sq)) if endpoint_sq > 0 else 1.0

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    if excess < 0:
        verdict = "impossible"
        reasons.append(
            f"Reported endpoint^2 ({float(endpoint_sq):.5f}) exceeds discrete Benamou-Brenier kinetic "
            f"action ({float(action_exact):.5f}); mathematically impossible."
        )
    elif endpoint_sq > 0 and action_exact > max_ratio * endpoint_sq:
        verdict = "warning"
        reasons.append(
            f"Curved flow trajectory (action/endpoint^2 = {straightness_ratio:.3f} > {float(max_ratio):.3f}); "
            "1-step sampling will suffer Euler error — apply reflow or increase NFE."
        )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="benamou_brenier_straightness_ratio",
        bound_value=straightness_ratio,
        exact_rational=str(excess),
        summary="; ".join(reasons)
        if reasons
        else f"CERTIFIED (FlowMatching.lean): kinetic action={float(action_exact):.4f} >= endpoint^2={float(endpoint_sq):.4f} (ratio={straightness_ratio:.3f}).",
        actionable_fix=(
            "Audit step displacement vectors; kinetic action cannot be smaller than squared endpoint displacement."
            if verdict == "impossible"
            else (
                "Run 1-2 reflow straightening rounds or increase ODE solver steps."
                if verdict == "warning"
                else "Trajectory is near-straight; low-NFE sampling is mathematically sound."
            )
        ),
        assumptions=("Uniform step grid 1/N over t in [0, 1]", "Euclidean L2 kinetic action"),
        metrics={
            "n_steps": n,
            "kinetic_action": round(float(action_exact), 6),
            "endpoint_norm_sq": round(float(endpoint_sq), 6),
            "straightness_excess": round(float(excess), 6),
            "straightness_ratio": round(straightness_ratio, 6),
            "euler_deviation_bound": round(float(euler_deviation_bound), 6),
        },
    )


# ---------------------------------------------------------------------------
# 31. Multi-Dose PK Compartment & Therapeutic Window (PKCompartment.lean)
# ---------------------------------------------------------------------------


def certify_pk_compartment(
    *,
    dose_mg: float,
    volume_L: float,
    half_life_h: float,
    dosing_interval_h: float,
    c_eff_mg_L: float,
    c_tox_mg_L: float,
) -> TheoremCertificate:
    """Certify multi-dose steady-state PK window, exact loading dose, and tau_max wall.

    Lean 4 provenance: ``Formal/Biophysics/PKCompartment.lean`` Theorems 1-5:
      - ``k = ln(2)/t_{1/2}``, ``r = exp(-k*tau)``, ``C_ss_max = (D/V)/(1-r)``, ``C_ss_min = C_ss_max * r``.
      - Exact loading dose ``D_L = D / (1 - r)`` attains steady state immediately on dose 1.
      - Therapeutic window existence iff ``tau <= ln(C_tox / C_eff) / k``.
      - 5-half-life attainment: ``1 - exp(-k * 5 * t_{1/2}) = 31/32`` exact.
      - Clearance AUC invariance: ``AUC_ss = D / (k * V) = D / CL``.
    """
    ref = THEOREM_REGISTRY["pk_compartment_dosing"]
    D = check_finite_float("dose_mg", dose_mg, low=1e-12)
    V = check_finite_float("volume_L", volume_L, low=1e-12)
    t_half = check_finite_float("half_life_h", half_life_h, low=1e-12)
    tau = check_finite_float("dosing_interval_h", dosing_interval_h, low=1e-12)
    c_eff = check_finite_float("c_eff_mg_L", c_eff_mg_L, low=1e-12)
    c_tox = check_finite_float("c_tox_mg_L", c_tox_mg_L, low=1e-12)
    if c_tox <= c_eff:
        raise ValueError(f"c_tox_mg_L ({c_tox}) must strictly exceed c_eff_mg_L ({c_eff}).")

    k = math.log(2.0) / t_half
    r = math.exp(-k * tau)
    accum = 1.0 / (1.0 - r)
    c0 = D / V
    c_ss_peak = c0 * accum
    c_ss_trough = c_ss_peak * r
    loading_dose_mg = D * accum
    tau_max_h = math.log(c_tox / c_eff) / k
    cl_L_h = k * V
    auc_ss = D / cl_L_h
    d_min_mg = c_eff * V * (1.0 - r) / r
    d_max_mg = c_tox * V * (1.0 - r)

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    if tau > tau_max_h:
        verdict = "impossible"
        reasons.append(
            f"IMPOSSIBLE (PKCompartment.lean Thm 3): dosing interval tau={tau:.2f} h exceeds exact "
            f"therapeutic window wall tau_max={tau_max_h:.2f} h (no maintenance dose D > 0 can keep "
            f"C_trough >= {c_eff:.3g} and C_peak <= {c_tox:.3g} mg/L)."
        )
    elif c_ss_trough < c_eff:
        verdict = "refused"
        reasons.append(
            f"Sub-therapeutic trough C_ss_min={c_ss_trough:.4g} < C_eff={c_eff:.4g} mg/L "
            f"(increase dose into [{d_min_mg:.2f}, {d_max_mg:.2f}] mg)."
        )
    elif c_ss_peak > c_tox:
        verdict = "refused"
        reasons.append(
            f"Toxic peak C_ss_max={c_ss_peak:.4g} > C_tox={c_tox:.4g} mg/L "
            f"(reduce dose into [{d_min_mg:.2f}, {d_max_mg:.2f}] mg)."
        )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="tau_max_therapeutic_wall_h",
        bound_value=tau_max_h,
        exact_rational="31/32",  # exact 5-half-life steady-state attainment fraction
        summary="; ".join(reasons)
        if reasons
        else (
            f"CERTIFIED (PKCompartment.lean): C_ss=[{c_ss_trough:.3g}, {c_ss_peak:.3g}] inside "
            f"[{c_eff:.3g}, {c_tox:.3g}] mg/L (tau={tau:.1f} <= tau_max={tau_max_h:.1f} h, "
            f"loading_dose={loading_dose_mg:.2f} mg)."
        ),
        actionable_fix=(
            f"Shorten dosing interval tau <= {tau_max_h:.2f} h or extend half-life (FcRn/albumin fusion/PEGylation)."
            if verdict == "impossible"
            else (
                f"Adjust maintenance dose D into safe interval [{d_min_mg:.2f}, {d_max_mg:.2f}] mg."
                if verdict == "refused"
                else f"Optional day-1 loading dose D_L = {loading_dose_mg:.2f} mg reaches exact steady state immediately."
            )
        ),
        assumptions=(
            "One-compartment linear first-order elimination (IV bolus / rapid absorption)",
        ),
        metrics={
            "elimination_rate_k_per_h": round(k, 6),
            "clearance_L_per_h": round(cl_L_h, 6),
            "decay_fraction_r": round(r, 6),
            "accumulation_factor": round(accum, 4),
            "c_ss_peak_mg_L": round(c_ss_peak, 6),
            "c_ss_trough_mg_L": round(c_ss_trough, 6),
            "loading_dose_mg": round(loading_dose_mg, 4),
            "tau_max_h": round(tau_max_h, 4),
            "safe_dose_min_mg": round(d_min_mg, 4),
            "safe_dose_max_mg": round(d_max_mg, 4),
            "auc_ss_mg_h_per_L": round(auc_ss, 6),
            "five_half_life_attainment": 31.0 / 32.0,
        },
    )


# ---------------------------------------------------------------------------
# 32. Kabsch-Umeyama SO(3) Chiral Rigidity (KabschRigid.lean)
# ---------------------------------------------------------------------------


def certify_kabsch_rigidity(
    singular_values: Sequence[RationalLike],
    *,
    det_vu_sign: int = 1,
    n_points: int = 1,
) -> TheoremCertificate:
    """Certify Kabsch-Umeyama SO(3) chiral reflection 4*sigma_min gap.

    Lean 4 provenance: ``Formal/Geometry/KabschRigid.lean`` Theorems 1-5:
      - When ``det(V U^T) < 0``, proper SO(3) alignment pays an exact irreducible penalty
        ``Delta_SSE = 4 * sigma_3`` relative to improper O(3) reflection.
    """
    ref = THEOREM_REGISTRY["kabsch_chiral_rigidity"]
    if len(singular_values) != 3:
        raise ValueError(
            f"Expected exactly 3 singular values (sigma_1 >= sigma_2 >= sigma_3), got {len(singular_values)}."
        )
    n_pts = check_int("n_points", n_points, low=1)
    if det_vu_sign not in (-1, 1):
        raise ValueError(f"det_vu_sign must be +1 or -1, got {det_vu_sign}.")

    svs = sorted(
        (to_fraction(f"sigma[{i}]", s) for i, s in enumerate(singular_values)), reverse=True
    )
    if svs[2] < 0:
        raise ValueError("Singular values must be >= 0.")
    s1, s2, s3 = svs
    o3_trace = s1 + s2 + s3
    so3_trace = (s1 + s2 + s3) if det_vu_sign == 1 else (s1 + s2 - s3)
    chiral_sse_gap = Fraction(0) if det_vu_sign == 1 else (Fraction(4) * s3)
    chiral_rmsd_sq_gap = chiral_sse_gap / Fraction(n_pts)

    verdict: TheoremVerdict = (
        "certified" if det_vu_sign == 1 else ("warning" if s3 > 0 else "certified")
    )
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="so3_chiral_sse_gap_A2",
        bound_value=float(chiral_sse_gap),
        exact_rational=str(chiral_sse_gap),
        summary=(
            f"WARNING (KabschRigid.lean Thm 3): improper reflection optimal in O(3); proper SO(3) "
            f"enforces irreducible chiral penalty 4*sigma_3 = {float(chiral_sse_gap):.4f} A^2 "
            f"(Delta RMSD^2 = {float(chiral_rmsd_sq_gap):.5f} A^2)."
            if verdict == "warning"
            else f"CERTIFIED (KabschRigid.lean): proper SO(3) rotation achieves full Von Neumann trace {float(so3_trace):.4f}."
        ),
        actionable_fix=(
            "Inspect structure for D-amino-acid mirror inversion before reporting RMSD/TM."
            if verdict == "warning"
            else "Chirality-preserving SO(3) alignment is optimal."
        ),
        assumptions=("3D point-cloud SVD H = U diag(sigma_1, sigma_2, sigma_3) V^T",),
        metrics={
            "sigma_1": round(float(s1), 6),
            "sigma_2": round(float(s2), 6),
            "sigma_3": round(float(s3), 6),
            "det_vu_sign": det_vu_sign,
            "o3_trace_ceiling": round(float(o3_trace), 6),
            "so3_trace_ceiling": round(float(so3_trace), 6),
            "chiral_sse_gap_A2": round(float(chiral_sse_gap), 6),
            "chiral_rmsd_sq_gap_A2": round(float(chiral_rmsd_sq_gap), 6),
        },
    )


# ---------------------------------------------------------------------------
# 33. Euclidean Distance Geometry & Cayley-Menger Closure (DistGeom/TriangleClosure)
# ---------------------------------------------------------------------------


def certify_distance_geometry(
    d12: RationalLike,
    d23: RationalLike,
    d13: RationalLike,
) -> TheoremCertificate:
    """Certify 3-point Euclidean realizability via exact Heron/Cayley-Menger & triangle-repair floor.

    Lean 4 provenance: ``Formal/Geometry/DistGeom.lean`` + ``TriangleClosure.lean``:
      - ``CM_3 = (d12+d23+d13)(d12+d23-d13)(d12+d13-d23)(d23+d13-d12) >= 0`` iff realizable in R^3.
      - When ``delta = max_edge - (other_1 + other_2) > 0``, minimum L2 repair energy is ``delta^2 / 3``.
    """
    ref = THEOREM_REGISTRY["distance_geometry_closure"]
    a = to_fraction("d12", d12)
    b = to_fraction("d23", d23)
    c = to_fraction("d13", d13)
    if a < 0 or b < 0 or c < 0:
        raise ValueError("Distances must be >= 0.")

    s_abc = a + b + c
    heron16 = s_abc * (a + b - c) * (a + c - b) * (b + c - a)
    edges = sorted((a, b, c))
    violation = max(Fraction(0), edges[2] - (edges[0] + edges[1]))
    repair_l2_sq = (violation * violation) / Fraction(3)

    verdict: TheoremVerdict = "impossible" if violation > 0 else "certified"
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="triangle_violation_A",
        bound_value=float(violation),
        exact_rational=str(repair_l2_sq),
        summary=(
            f"IMPOSSIBLE (DistGeom/TriangleClosure.lean): triangle violation delta={float(violation):.4f} A "
            f"(16*Area^2={float(heron16):.4f} < 0); irreducible L2 repair energy >= delta^2/3 = {float(repair_l2_sq):.5f} A^2."
            if verdict == "impossible"
            else f"CERTIFIED (TriangleClosure.lean): Euclidean-realizable triple (16*Area^2={float(heron16):.4f} >= 0)."
        ),
        actionable_fix=(
            "Project predicted distance matrix onto the metric polytope (triangle-inequality closure) before 3D embedding."
            if verdict == "impossible"
            else "Triple satisfies exact Cayley-Menger realizability."
        ),
        assumptions=("3-point distance triple (d12, d23, d13) >= 0",),
        metrics={
            "d12_A": round(float(a), 6),
            "d23_A": round(float(b), 6),
            "d13_A": round(float(c), 6),
            "heron_16_area_sq": round(float(heron16), 6),
            "triangle_violation_A": round(float(violation), 6),
            "min_l2_repair_sq_A2": round(float(repair_l2_sq), 6),
        },
    )


# ---------------------------------------------------------------------------
# 34. Docking Funnel Capture & Jamming Barrier (FunnelDocking.lean)
# ---------------------------------------------------------------------------


def certify_docking_funnel(
    *,
    funnel_slope_tan_beta: RationalLike,
    roughness_friction_mu: RationalLike,
    restitution_e: RationalLike = Fraction(1, 2),
) -> TheoremCertificate:
    """Certify conical funnel self-jamming barrier (``tan(beta) <= mu``) and bounce-out ceiling.

    Lean 4 provenance: ``Formal/Geometry/FunnelDocking.lean`` Theorems 1 & 3:
      - If static roughness/friction ``mu >= tan(beta)`` (funnel slope), descent jams on the funnel wall.
      - Inelastic bounce-out height ceiling scales as ``e^2``.
    """
    ref = THEOREM_REGISTRY["docking_funnel_barriers"]
    slope = to_fraction("funnel_slope_tan_beta", funnel_slope_tan_beta)
    mu = to_fraction("roughness_friction_mu", roughness_friction_mu)
    e = check_unit_closed("restitution_e", restitution_e)
    if slope <= 0:
        raise ValueError("funnel_slope_tan_beta must be > 0.")
    if mu < 0:
        raise ValueError("roughness_friction_mu must be >= 0.")

    margin = slope - mu
    bounce_ratio = e * e
    verdict: TheoremVerdict = "impossible" if margin <= 0 else "certified"
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="funnel_capture_margin",
        bound_value=float(margin),
        exact_rational=str(margin),
        summary=(
            f"IMPOSSIBLE (FunnelDocking.lean Thm 1): funnel slope tan(beta)={float(slope):.4f} <= "
            f"roughness mu={float(mu):.4f}; trajectory self-jams in kinetic traps."
            if verdict == "impossible"
            else f"CERTIFIED (FunnelDocking.lean): positive funnel capture margin {float(margin):.4f} (bounce ceiling e^2={float(bounce_ratio):.4f})."
        ),
        actionable_fix=(
            "Steepen binding funnel (improve hotspot complementarity / remove frustrated polar traps) or apply annealed sampling."
            if verdict == "impossible"
            else "Funnel slope exceeds trapping roughness."
        ),
        assumptions=("Effective funnel slope tan(beta) > 0 and roughness coefficient mu >= 0",),
        metrics={
            "funnel_slope_tan_beta": round(float(slope), 6),
            "roughness_friction_mu": round(float(mu), 6),
            "capture_margin": round(float(margin), 6),
            "bounce_energy_ratio_e2": round(float(bounce_ratio), 6),
        },
    )


# ---------------------------------------------------------------------------
# 35. Strictly Proper Scoring & ECE-Brier Sandwich (ProperScoring.lean)
# ---------------------------------------------------------------------------


def certify_proper_calibration(
    bin_weights: Sequence[RationalLike],
    bin_mean_probs: Sequence[RationalLike],
    bin_empirical_rates: Sequence[RationalLike],
    *,
    max_ece: RationalLike = Fraction(1, 10),
) -> TheoremCertificate:
    """Certify exact Brier calibration-refinement decomposition and ``ECE^2 <= Cal <= ECE`` sandwich.

    Lean 4 provenance: ``Formal/Stats/ProperScoring.lean`` Theorems 1 & 4:
      - ``Brier = Refinement + Calibration``, where ``Refinement = sum w_b q_b (1 - q_b)``,
        ``Calibration = sum w_b (q_b - p_b)^2``.
      - Exact sandwich: ``ECE^2 <= Calibration <= ECE``.
    """
    ref = THEOREM_REGISTRY["proper_scoring_calibration"]
    if not bin_weights or not (len(bin_weights) == len(bin_mean_probs) == len(bin_empirical_rates)):
        raise ValueError(
            "bin_weights, bin_mean_probs, and bin_empirical_rates must be non-empty and equal length."
        )

    ws = [to_fraction(f"w[{i}]", w) for i, w in enumerate(bin_weights)]
    ps = [check_unit_closed(f"p[{i}]", p) for i, p in enumerate(bin_mean_probs)]
    qs = [check_unit_closed(f"q[{i}]", q) for i, q in enumerate(bin_empirical_rates)]
    if any(w < 0 for w in ws) or sum(ws, Fraction(0)) <= 0:
        raise ValueError("bin_weights must be non-negative with positive sum.")

    w_tot = sum(ws, Fraction(0))
    wn = [w / w_tot for w in ws]
    ece = sum((wn[i] * abs(qs[i] - ps[i]) for i in range(len(wn))), Fraction(0))
    cal2 = sum((wn[i] * (qs[i] - ps[i]) ** 2 for i in range(len(wn))), Fraction(0))
    refinement = sum((wn[i] * qs[i] * (Fraction(1) - qs[i]) for i in range(len(wn))), Fraction(0))
    brier = refinement + cal2
    max_e = check_unit_closed("max_ece", max_ece)

    sandwich_ok = (ece * ece <= cal2) and (cal2 <= ece)
    verdict: TheoremVerdict = (
        "certified"
        if (sandwich_ok and ece <= max_e)
        else ("impossible" if not sandwich_ok else "warning")
    )
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="expected_calibration_error",
        bound_value=float(ece),
        exact_rational=str(ece),
        summary=(
            f"CERTIFIED (ProperScoring.lean): ECE={float(ece):.4f} <= {float(max_e):.4f}, "
            f"Brier={float(brier):.4f} = Ref({float(refinement):.4f}) + Cal({float(cal2):.4f}), "
            f"ECE^2 <= Cal <= ECE verified exact."
            if verdict == "certified"
            else f"WARNING (ProperScoring.lean): miscalibrated scorer ECE={float(ece):.4f} > {float(max_e):.4f} (Cal={float(cal2):.4f})."
        ),
        actionable_fix=(
            "Fit monotone temperature scaling or PAVA isotonic calibration on a held-out calibration split."
            if verdict != "certified"
            else "Probabilities are well-calibrated under strictly proper Brier decomposition."
        ),
        assumptions=("Probability predictions p_b and empirical event rates q_b in [0, 1]",),
        metrics={
            "ece": round(float(ece), 6),
            "brier_total": round(float(brier), 6),
            "brier_refinement": round(float(refinement), 6),
            "brier_calibration": round(float(cal2), 6),
            "ece_squared_lower": round(float(ece * ece), 6),
            "sandwich_verified": sandwich_ok,
        },
    )


# ---------------------------------------------------------------------------
# 36. Ensemble Diversity & Equicorrelated Variance Floor (EnsembleBlend.lean)
# ---------------------------------------------------------------------------


def certify_ensemble_diversity(
    member_predictions: Sequence[RationalLike],
    *,
    weights: Sequence[RationalLike] | None = None,
    target_value: RationalLike | None = None,
    equicorrelation_rho: RationalLike | None = None,
    member_variance: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify Krogh-Vedelsby ambiguity decomposition and equicorrelated variance floor ``rho * sigma^2``.

    Lean 4 provenance: ``Formal/Stats/EnsembleBlend.lean`` Theorems 1 & 2:
      - ``(f_bar - y)^2 = sum w_i (f_i - y)^2 - sum w_i (f_i - f_bar)^2`` (exact diversity bonus).
      - Under equicorrelation ``rho in [0, 1]``, ``Var(mean_M) = sigma^2 * (rho + (1-rho)/M) >= rho * sigma^2``.
    """
    ref = THEOREM_REGISTRY["ensemble_diversity_barriers"]
    if not member_predictions:
        raise ValueError("member_predictions must be non-empty.")
    fs = [to_fraction(f"f[{i}]", v) for i, v in enumerate(member_predictions)]
    m = len(fs)
    if weights is None:
        wn = [Fraction(1, m)] * m
    else:
        if len(weights) != m:
            raise ValueError("weights must have same length as member_predictions.")
        ws = [to_fraction(f"w[{i}]", w) for i, w in enumerate(weights)]
        if any(w < 0 for w in ws) or sum(ws, Fraction(0)) <= 0:
            raise ValueError("weights must be non-negative with positive sum.")
        w_sum = sum(ws, Fraction(0))
        wn = [w / w_sum for w in ws]

    fbar = sum((wn[i] * fs[i] for i in range(m)), Fraction(0))
    ambiguity = sum((wn[i] * (fs[i] - fbar) ** 2 for i in range(m)), Fraction(0))

    metrics: dict[str, object] = {
        "n_members": m,
        "ensemble_mean": round(float(fbar), 6),
        "krogh_vedelsby_ambiguity": round(float(ambiguity), 6),
    }
    if target_value is not None:
        y = to_fraction("target_value", target_value)
        avg_mse = sum((wn[i] * (fs[i] - y) ** 2 for i in range(m)), Fraction(0))
        ens_mse = (fbar - y) ** 2
        metrics["member_weighted_mse"] = round(float(avg_mse), 6)
        metrics["ensemble_mse"] = round(float(ens_mse), 6)

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    exact_q = str(ambiguity)
    headline = "krogh_vedelsby_ambiguity"
    bound_val = float(ambiguity)

    if equicorrelation_rho is not None and member_variance is not None:
        rho = check_unit_closed("equicorrelation_rho", equicorrelation_rho)
        sig2 = to_fraction("member_variance", member_variance)
        if sig2 <= 0:
            raise ValueError("member_variance must be > 0.")
        var_m = sig2 * (rho + (Fraction(1) - rho) / Fraction(m))
        var_floor = rho * sig2
        metrics["equicorrelated_var_M"] = round(float(var_m), 6)
        metrics["irreducible_var_floor"] = round(float(var_floor), 6)
        headline = "irreducible_var_floor"
        bound_val = float(var_floor)
        exact_q = str(var_floor)
        if rho >= Fraction(4, 5):
            verdict = "warning"
            reasons.append(
                f"High inter-model correlation rho={float(rho):.3f} traps ensemble variance >= {float(var_floor):.4f} "
                "(adding correlated draws cannot beat rho * sigma^2)."
            )
    elif ambiguity == 0 and m > 1:
        verdict = "warning"
        reasons.append(
            "Zero ensemble ambiguity: all ensemble members agree identically (no diversity gain)."
        )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline,
        bound_value=bound_val,
        exact_rational=exact_q,
        summary="; ".join(reasons)
        if reasons
        else f"CERTIFIED (EnsembleBlend.lean): Krogh-Vedelsby diversity gain = {float(ambiguity):.5f} across {m} members.",
        actionable_fix=(
            "Introduce orthogonal predictor families (e.g. Boltz-2 + Chai-1 + physics) to lower inter-model correlation rho."
            if verdict == "warning"
            else "Ensemble diversity provides strictly positive variance reduction."
        ),
        assumptions=("Convex combination weights w_i >= 0, sum w_i = 1",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 37. Scaffold/Cluster Split Leakage & Kish DEFF (SplitLeakage.lean)
# ---------------------------------------------------------------------------


def certify_split_leakage(
    cluster_sizes: Sequence[int],
    *,
    train_fraction: RationalLike = Fraction(4, 5),
    intracluster_corr_rho: RationalLike = Fraction(1, 2),
    max_collision_prob: RationalLike = Fraction(1, 10),
) -> TheoremCertificate:
    """Certify random-split cluster leakage collision floor and Kish cluster design effect.

    Lean 4 provenance: ``Formal/Stats/SplitLeakage.lean`` Theorems 1 & 2:
      - Random split leakage floor: ``p_coll = (1/N) * sum_g m_g * (1 - (1 - f)^(m_g - 1))``.
      - Kish cluster design effect: ``DEFF = 1 + (m_bar - 1) * rho``, ``N_eff = N / DEFF``.
    """
    ref = THEOREM_REGISTRY["split_leakage_barriers"]
    if not cluster_sizes:
        raise ValueError("cluster_sizes must be non-empty.")
    ms = [check_int(f"cluster_sizes[{i}]", m, low=1) for i, m in enumerate(cluster_sizes)]
    f = check_unit_open("train_fraction", train_fraction)
    rho = check_unit_closed("intracluster_corr_rho", intracluster_corr_rho)
    max_p = check_unit_closed("max_collision_prob", max_collision_prob)

    n_total = sum(ms)
    g_count = len(ms)
    m_bar = Fraction(n_total, g_count)
    # Exact rational random-split cluster collision probability
    one_minus_f = Fraction(1) - f
    coll_num = sum(
        (Fraction(m) * (Fraction(1) - (one_minus_f ** (m - 1))) for m in ms), Fraction(0)
    )
    p_coll = coll_num / Fraction(n_total)
    deff = Fraction(1) + (m_bar - Fraction(1)) * rho
    n_eff = Fraction(n_total) / deff

    verdict: TheoremVerdict = "refused" if p_coll > max_p else "certified"
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="random_split_collision_prob",
        bound_value=float(p_coll),
        exact_rational=str(p_coll),
        summary=(
            f"REFUSED (SplitLeakage.lean Thm 1): random split leaks {100.0 * float(p_coll):.1f}% of test "
            f"examples into training clusters (> {100.0 * float(max_p):.1f}%); Kish N_eff={float(n_eff):.1f}/{n_total} (DEFF={float(deff):.2f})."
            if verdict == "refused"
            else f"CERTIFIED (SplitLeakage.lean): collision prob={100.0 * float(p_coll):.2f}% <= {100.0 * float(max_p):.1f}%, Kish N_eff={float(n_eff):.1f}/{n_total}."
        ),
        actionable_fix=(
            "Use cluster/lineage group-splitting (e.g. CalibrationBench.group_split at <30% sequence identity) instead of random splitting."
            if verdict == "refused"
            else "Cluster structure permits low-leakage evaluation."
        ),
        assumptions=("Uniform random split at fraction f across G clusters of sizes m_g >= 1",),
        metrics={
            "n_total": n_total,
            "n_clusters": g_count,
            "mean_cluster_size": round(float(m_bar), 4),
            "random_split_collision_prob": round(float(p_coll), 6),
            "kish_deff": round(float(deff), 4),
            "kish_n_eff": round(float(n_eff), 2),
        },
    )


# ---------------------------------------------------------------------------
# 38. Multi-Fidelity Control Variates & Surrogate Paradox (MultiFidelity + SurrogateParadox)
# ---------------------------------------------------------------------------


def certify_multifidelity_surrogate(
    *,
    corr_surrogate_truth: RationalLike,
    cost_high_fidelity: RationalLike,
    cost_low_fidelity: RationalLike,
    corr_treatment_surrogate: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify Peherstorfer-Willcox multi-fidelity speedup threshold AND Surrogate-Paradox safety.

    Lean 4 provenance: ``Formal/Stats/MultiFidelity.lean`` + ``SurrogateParadox.lean``:
      - Multi-fidelity control variate beats pure high-fidelity Monte Carlo iff
        ``rho^2 > 4 * w / (1 + w)^2`` where ``w = c_low / c_high`` (exact speedup factor ``(sqrt(1-rho^2) + sqrt(w * rho^2))^(-2)``).
      - Surrogate paradox is strictly excluded iff ``rho_TS^2 + rho_SY^2 > 1`` (when ``rho_TS`` is supplied).
    """
    ref = THEOREM_REGISTRY["multifidelity_surrogate_barriers"]
    rho_sy = to_fraction("corr_surrogate_truth", corr_surrogate_truth)
    if abs(rho_sy) > 1:
        raise ValueError("corr_surrogate_truth must lie in [-1, 1].")
    c_hi = to_fraction("cost_high_fidelity", cost_high_fidelity)
    c_lo = to_fraction("cost_low_fidelity", cost_low_fidelity)
    if c_hi <= 0 or c_lo <= 0:
        raise ValueError("Costs must be > 0.")

    w = c_lo / c_hi
    rho_sq = rho_sy * rho_sy
    mf_threshold = (Fraction(4) * w) / ((Fraction(1) + w) ** 2)
    mf_beats_hf = rho_sq > mf_threshold

    r2_f = float(rho_sq)
    w_f = float(w)
    denom = math.sqrt(max(0.0, 1.0 - r2_f)) + math.sqrt(max(0.0, w_f * r2_f))
    mf_variance_ratio = denom * denom if denom > 0 else 1.0
    speedup = (1.0 / mf_variance_ratio) if mf_variance_ratio > 0 else 1.0

    paradox_safe: bool | None = None
    paradox_sum: Fraction | None = None
    if corr_treatment_surrogate is not None:
        rho_ts = to_fraction("corr_treatment_surrogate", corr_treatment_surrogate)
        if abs(rho_ts) > 1:
            raise ValueError("corr_treatment_surrogate must lie in [-1, 1].")
        paradox_sum = rho_ts * rho_ts + rho_sq
        paradox_safe = paradox_sum > Fraction(1)

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    if paradox_safe is False and paradox_sum is not None:
        verdict = "refused"
        reasons.append(
            f"REFUSED (SurrogateParadox.lean): rho_TS^2 + rho_SY^2 = {float(paradox_sum):.4f} <= 1.0; "
            "a positive gain on the fast surrogate does NOT guarantee positive gain on true physics (surrogate paradox possible)."
        )
    if not mf_beats_hf:
        if verdict == "certified":
            verdict = "warning"
        reasons.append(
            f"Multi-fidelity threshold not met: rho^2={r2_f:.4f} <= 4w/(1+w)^2={float(mf_threshold):.4f} "
            "(pure high-fidelity sampling has lower variance per unit cost)."
        )

    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="multifidelity_effective_speedup",
        bound_value=speedup,
        exact_rational=str(mf_threshold),
        summary="; ".join(reasons)
        if reasons
        else (
            f"CERTIFIED (MultiFidelity+SurrogateParadox.lean): rho^2={r2_f:.4f} > {float(mf_threshold):.4f} "
            f"(exact variance reduction {speedup:.2f}x at cost ratio w={w_f:.4g})."
        ),
        actionable_fix=(
            "Do not optimize solely against this surrogate; pair with high-fidelity physics/MLIP anchoring."
            if verdict == "refused"
            else (
                "Skip low-fidelity surrogate or improve its correlation with the reference oracle."
                if verdict == "warning"
                else "Use Peherstorfer-Willcox multi-fidelity control variate allocation."
            )
        ),
        assumptions=("Finite variances and positive evaluation costs c_low, c_high > 0",),
        metrics={
            "rho_sy_sq": round(r2_f, 6),
            "cost_ratio_w": round(w_f, 6),
            "mf_rho_sq_threshold": round(float(mf_threshold), 6),
            "mf_beats_high_fidelity": mf_beats_hf,
            "mf_variance_ratio": round(mf_variance_ratio, 6),
            "mf_effective_speedup": round(speedup, 4),
            "surrogate_paradox_sum": None if paradox_sum is None else round(float(paradox_sum), 6),
            "surrogate_paradox_excluded": paradox_safe,
        },
    )


# ---------------------------------------------------------------------------
# 39. Diffusion Log-SNR Schedule & Wiener MMSE Ceiling (DiffusionSNR.lean)
# ---------------------------------------------------------------------------


def certify_diffusion_snr(
    alpha_bar_schedule: Sequence[RationalLike],
    *,
    signal_variance_v: RationalLike = Fraction(1),
) -> TheoremCertificate:
    """Certify VP log-SNR monotonicity, Wiener MMSE bounds, and uniform log-SNR discretization optimality.

    Lean 4 provenance: ``Formal/Physics/DiffusionSNR.lean`` Theorems 1, 3, 5:
      - ``logSNR(a) = ln(a / (1 - a))`` is strictly monotone in ``a in (0, 1)``.
      - Discretization error ``sum Delta_k^2 = Lambda^2 / K + sum (Delta_k - bar)^2 >= Lambda^2 / K``
        with strict minimum at uniform log-SNR spacing.
    """
    ref = THEOREM_REGISTRY["diffusion_snr_barriers"]
    if len(alpha_bar_schedule) < 2:
        raise ValueError("alpha_bar_schedule must contain at least 2 points in (0, 1).")
    alphas = [check_unit_open(f"alpha_bar[{i}]", a) for i, a in enumerate(alpha_bar_schedule)]
    v = to_fraction("signal_variance_v", signal_variance_v)
    if v <= 0:
        raise ValueError("signal_variance_v must be > 0.")

    log_snrs = [math.log(float(a) / (1.0 - float(a))) for a in alphas]
    deltas = [abs(log_snrs[i + 1] - log_snrs[i]) for i in range(len(log_snrs) - 1)]
    monotone = all(log_snrs[i + 1] < log_snrs[i] for i in range(len(log_snrs) - 1)) or all(
        log_snrs[i + 1] > log_snrs[i] for i in range(len(log_snrs) - 1)
    )
    k = len(deltas)
    lam_span = sum(deltas)
    disc_err = sum(d * d for d in deltas)
    uniform_floor = (lam_span * lam_span) / float(k)
    inefficiency = (disc_err / uniform_floor) if uniform_floor > 0 else 1.0

    snr_hi = max(float(a) / (1.0 - float(a)) for a in alphas)
    mmse_min = float(v) / (1.0 + float(v) * snr_hi)

    verdict: TheoremVerdict = (
        "impossible" if not monotone else ("warning" if inefficiency > 1.5 else "certified")
    )
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="log_snr_schedule_inefficiency",
        bound_value=inefficiency,
        exact_rational=str(Fraction(1, k)),
        summary=(
            "IMPOSSIBLE (DiffusionSNR.lean Thm 1): alpha_bar schedule is non-monotone in log-SNR."
            if verdict == "impossible"
            else (
                f"WARNING (DiffusionSNR.lean Thm 5): non-uniform log-SNR spacing incurs {inefficiency:.2f}x "
                f"discretization error above uniform floor {uniform_floor:.3f}."
                if verdict == "warning"
                else f"CERTIFIED (DiffusionSNR.lean): monotone schedule (inefficiency={inefficiency:.3f}x, min Wiener MMSE={mmse_min:.5f})."
            )
        ),
        actionable_fix=(
            "Enforce strictly monotone alpha_bar(t) and switch to uniform log-SNR spacing."
            if verdict != "certified"
            else "Schedule is monotone and near-optimal in log-SNR."
        ),
        assumptions=(
            "Gaussian linear forward channel x_t = sqrt(alpha_bar) x_0 + sqrt(1 - alpha_bar) eps",
        ),
        metrics={
            "n_steps": k,
            "monotone_log_snr": monotone,
            "log_snr_span": round(lam_span, 5),
            "discretization_err": round(disc_err, 5),
            "uniform_floor": round(uniform_floor, 5),
            "schedule_inefficiency": round(inefficiency, 5),
            "min_wiener_mmse": round(mmse_min, 6),
        },
    )


# ---------------------------------------------------------------------------
# 40. Hessian/GPTQ Quantization & Outlier MSE Blowup (HessianQuant.lean)
# ---------------------------------------------------------------------------


def certify_hessian_quantization(
    *,
    weight_std: RationalLike,
    weight_max_abs: RationalLike,
    bits: int = 8,
    group_max_abs: Sequence[RationalLike] | None = None,
    max_outlier_blowup: RationalLike = Fraction(100),
) -> TheoremCertificate:
    """Certify diagonal Hessian 1/4-per-bit law, outlier ``(M/sigma)^2`` MSE blowup, and group-quant drop.

    Lean 4 provenance: ``Formal/Stats/HessianQuant.lean`` Theorems 1, 4, 5:
      - Adding 1 bit reduces worst-case Hessian quantization distortion by exact factor ``1/4``.
      - A single activation/weight outlier ``M > sigma`` inflates uniform MSE by exact factor ``(M / sigma)^2``.
      - Per-group quantization strictly dominates global scaling whenever ``max_g M_g <= M_glob``.
    """
    ref = THEOREM_REGISTRY["hessian_quantization_barriers"]
    b = check_int("bits", bits, low=1, high=32)
    sig = to_fraction("weight_std", weight_std)
    m_glob = to_fraction("weight_max_abs", weight_max_abs)
    max_blow = to_fraction("max_outlier_blowup", max_outlier_blowup)
    if sig <= 0 or m_glob < sig:
        raise ValueError("Require 0 < weight_std <= weight_max_abs.")

    q_levels = Fraction((1 << (b - 1)) - 1) if b > 1 else Fraction(1)
    blowup = (m_glob / sig) ** 2
    step_glob = m_glob / q_levels
    mse_ceil_glob = (step_glob * step_glob) / Fraction(4)

    group_drop_ratio: float | None = None
    if group_max_abs:
        gm = [to_fraction(f"group_max[{i}]", v) for i, v in enumerate(group_max_abs)]
        if any(v < 0 for v in gm):
            raise ValueError("group_max_abs entries must be >= 0.")
        if max(gm) > m_glob:
            raise ValueError(
                f"HessianQuant.lean Thm 5 precondition violated: max(group_max_abs)={float(max(gm)):.6g} "
                f"> weight_max_abs={float(m_glob):.6g}. Pass the true global max_abs >= max_g M_g."
            )
        avg_grp_sq = sum((v * v for v in gm), Fraction(0)) / Fraction(len(gm))
        group_drop_ratio = float(avg_grp_sq / (m_glob * m_glob)) if m_glob > 0 else 1.0

    verdict: TheoremVerdict = (
        "warning" if (blowup > max_blow and group_max_abs is None) else "certified"
    )
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="outlier_mse_blowup_factor",
        bound_value=float(blowup),
        exact_rational=str(blowup),
        summary=(
            f"WARNING (HessianQuant.lean Thm 4): outlier ratio M/sigma={float(m_glob / sig):.2f} inflates "
            f"global {b}-bit MSE by exact factor (M/sigma)^2 = {float(blowup):.1f}x (> {float(max_blow):.1f}x)."
            if verdict == "warning"
            else (
                f"CERTIFIED (HessianQuant.lean): {b}-bit quantization (outlier blowup={float(blowup):.2f}x"
                + (
                    f", group-quant reduces MSE ceiling to {100.0 * group_drop_ratio:.1f}% of global"
                    if group_drop_ratio is not None
                    else ""
                )
                + ")."
            )
        ),
        actionable_fix=(
            "Switch from global tensor quantization to per-channel / per-group quantization (e.g. Int8Channel) or BF16 for outlier blocks."
            if verdict == "warning"
            else "Quantization dynamic range is well-controlled."
        ),
        assumptions=("Uniform symmetric b-bit quantizer over [-M, M]",),
        metrics={
            "bits": b,
            "outlier_ratio_M_over_sigma": round(float(m_glob / sig), 4),
            "outlier_mse_blowup": round(float(blowup), 4),
            "global_step_size": round(float(step_glob), 6),
            "global_mse_ceiling": round(float(mse_ceil_glob), 8),
            "one_extra_bit_factor": 0.25,
            "group_quant_mse_ratio": None
            if group_drop_ratio is None
            else round(group_drop_ratio, 6),
        },
    )


# Small numpy helper re-export prevention check
_ = np.asarray
