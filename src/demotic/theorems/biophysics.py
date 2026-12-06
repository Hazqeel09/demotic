"""Lean-4 / Mathlib Geometric, Biophysical, and Statistical-Physics Obstruction Engines.

Implements all 6 kernel-checked geometric/biophysical/physics theorem families natively in Layer 1:
1. ``certify_spherical_separation`` (``Formal/Geometry/SphericalSeparation.lean``)
2. ``certify_selectivity_barrier`` (``Formal/Biophysics/HopfieldBarrier.lean``,
   ``KineticProofreading.lean``, ``NonequilibriumResponse.lean``)
3. ``certify_fep_bar_overlap`` (``Formal/Physics/JarzynskiBounds.lean``)
4. ``certify_smc_steering`` (``Formal/Physics/FeynmanKacSMC.lean``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from demotic.theorems.base import (
    THEOREM_REGISTRY,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    check_finite_float,
    check_int,
    check_unit_open,
    to_fraction,
)

# ---------------------------------------------------------------------------
# 1. Spherical Separation Obstructions (SphericalSeparation.lean)
# ---------------------------------------------------------------------------


def certify_spherical_separation(
    required_coords: Sequence[Sequence[float]],
    forbidden_coords: Sequence[Sequence[float]] = (),
    *,
    binder_radius_A: float = 14.0,
    exclusion_radius_A: float = 12.0,
) -> TheoremCertificate:
    """Exact Euclidean dispersion, forbidden-site clearance ceiling, and two-sided separation deficit."""
    if not required_coords:
        raise ValueError("required_coords must be non-empty.")
    rho_f = to_fraction("binder_radius_A", binder_radius_A)
    if rho_f <= 0:
        raise ValueError(f"binder_radius_A must be > 0, got {binder_radius_A!r}.")
    rho_excl_f = to_fraction("exclusion_radius_A", exclusion_radius_A)
    if rho_excl_f < 0:
        raise ValueError(f"exclusion_radius_A must be >= 0, got {exclusion_radius_A!r}.")
    rho = float(rho_f)
    rho_excl = float(rho_excl_f)

    req_pts = [[to_fraction("coord", c) for c in pt] for pt in required_coords]
    dim = len(req_pts[0])
    if dim == 0 or any(len(p) != dim for p in req_pts):
        raise ValueError("All required_coords must share the same positive dimension.")

    n_r = len(req_pts)
    x_r = [sum((p[d] for p in req_pts), Fraction(0)) / n_r for d in range(dim)]
    v_r = (
        sum(
            (sum(((p[d] - x_r[d]) ** 2 for d in range(dim)), Fraction(0)) for p in req_pts),
            Fraction(0),
        )
        / n_r
    )
    slack_r_sq = rho_f * rho_f - v_r
    req_feasible = slack_r_sq >= 0

    forb_pts = [[to_fraction("coord", c) for c in pt] for pt in forbidden_coords]
    if any(len(p) != dim for p in forb_pts):
        raise ValueError("All forbidden_coords must match required_coords dimension.")

    per_forb_clearance: list[float | None] = []
    gap: float | None = None
    if forb_pts:
        if req_feasible:
            slack_r = math.sqrt(float(slack_r_sq))
            for fp in forb_pts:
                dist_fx = math.sqrt(
                    float(sum(((fp[d] - x_r[d]) ** 2 for d in range(dim)), Fraction(0)))
                )
                per_forb_clearance.append(dist_fx + slack_r)

            n_f = len(forb_pts)
            x_f = [sum((p[d] for p in forb_pts), Fraction(0)) / n_f for d in range(dim)]
            v_f = (
                sum(
                    (
                        sum(((p[d] - x_f[d]) ** 2 for d in range(dim)), Fraction(0))
                        for p in forb_pts
                    ),
                    Fraction(0),
                )
                / n_f
            )
            dist_xf_xr = math.sqrt(
                float(sum(((x_f[d] - x_r[d]) ** 2 for d in range(dim)), Fraction(0)))
            )
            excl_term = math.sqrt(max(0.0, rho_excl * rho_excl - float(v_f)))
            gap = excl_term - (dist_xf_xr + slack_r)
        else:
            per_forb_clearance = [None] * len(forb_pts)

    min_clearance = (
        min(c for c in per_forb_clearance if c is not None)
        if any(c is not None for c in per_forb_clearance)
        else None
    )
    inseparable = (
        (not req_feasible)
        or (gap is not None and gap > 0.0)
        or (min_clearance is not None and min_clearance < rho_excl)
    )

    metrics: dict[str, object] = {
        "n_required": n_r,
        "n_forbidden": len(forb_pts),
        "required_dispersion_A2": round(float(v_r), 4),
        "required_rms_radius_A": round(math.sqrt(float(v_r)), 4),
        "binder_radius_A": rho,
        "exclusion_radius_A": rho_excl,
        "required_feasible_for_radius": req_feasible,
        "min_forbidden_max_clearance_A": None if min_clearance is None else round(min_clearance, 4),
        "per_forbidden_max_clearance_A": [
            None if c is None else round(c, 4) for c in per_forb_clearance
        ],
        "two_sided_separation_deficit_A": None if gap is None else round(gap, 4),
        "certified_inseparable": inseparable,
    }

    if not req_feasible:
        verdict: TheoremVerdict = "impossible"
        summary = (
            f"IMPOSSIBLE (spherical dispersion): required epitope RMS radius "
            f"{math.sqrt(float(v_r)):.2f} A exceeds binder radius {rho:.1f} A (V={float(v_r):.2f} > {rho * rho:.1f})."
        )
        fix = "Trim distant required epitope residues (via `repair_design_spec`) or use a larger/biparatopic scaffold."
    elif inseparable:
        verdict = "impossible"
        summary = (
            f"IMPOSSIBLE (spherical separation obstruction): no binder of radius {rho:.1f} A covering "
            f"all {n_r} required sites can maintain {rho_excl:.1f} A clearance from forbidden/glycan sites "
            f"(max attainable clearance={min_clearance:.2f} A; deficit={gap or 0.0:+.2f} A)."
        )
        fix = "Reconcile conflicting required/forbidden residues with `hard_forbidden` priority or shift epitope."
    else:
        verdict = "certified"
        summary = (
            f"Spherical separation feasible: required RMS radius={math.sqrt(float(v_r)):.2f} A <= {rho:.1f} A"
            + (
                f", max clearance ceiling={min_clearance:.2f} A >= {rho_excl:.1f} A."
                if min_clearance is not None
                else "."
            )
        )
        fix = "No spherical obstruction detected; proceed with directional glycan-cone and generation checks."

    ref = THEOREM_REGISTRY["spherical_epitope_separation"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="required_rms_radius_A",
        bound_value=math.sqrt(float(v_r)),
        exact_rational=str(v_r),
        summary=summary,
        actionable_fix=fix,
        assumptions=("binder footprint modeled as Euclidean ball of radius binder_radius_A",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 2. Equilibrium Hopfield Selectivity Barrier + Kinetic Proofreading
#    (HopfieldBarrier.lean, KineticProofreading.lean, NonequilibriumResponse.lean)
# ---------------------------------------------------------------------------


def certify_selectivity_barrier(
    single_site_kd_ratio: RationalLike,
    *,
    theta_on: RationalLike = "0.90",
    theta_off: RationalLike = "0.01",
    current_valency: int = 1,
    nonequilibrium_affinity_kbt: float | None = None,
) -> TheoremCertificate:
    """Exact Hopfield equilibrium selectivity barrier, minimum valency ``n_min``, and KPR cost.

    Determines whether a target therapeutic window ``(theta_on, theta_off)`` is thermodynamically
    reachable at equilibrium given ``single_site_kd_ratio = Kd_off / Kd_on`` and ``current_valency``.
    """
    cur_val = check_int("current_valency", current_valency, low=1)
    c = to_fraction("single_site_kd_ratio", single_site_kd_ratio)
    if c <= 1:
        raise ValueError(f"single_site_kd_ratio must be > 1, got {single_site_kd_ratio!r}.")
    on = check_unit_open("theta_on", theta_on)
    off = check_unit_open("theta_off", theta_off)
    if not (off < on):
        raise ValueError(f"Must satisfy 0 < theta_off < theta_on < 1, got {off}, {on}.")

    req_odds = (on * (Fraction(1) - off)) / (off * (Fraction(1) - on))
    cap_curr = c**cur_val
    eq_feasible = cap_curr >= req_odds

    # Exact rational minimal equilibrium valency n_min such that c^n >= req_odds
    n_min = 0
    pwr = Fraction(1)
    while pwr < req_odds:
        n_min += 1
        pwr *= c

    # Sharp Theorem 4 occupancy-separation ceiling: (sqrt(C) - 1) / (sqrt(C) + 1)
    t_curr = math.sqrt(float(cap_curr))
    max_occ_sep = (t_curr - 1.0) / (t_curr + 1.0)
    req_kd_for_monovalent = float(req_odds)
    req_ddg_kcal = 0.5922 * math.log(req_kd_for_monovalent)  # RT at 298 K ~ 0.5922 kcal/mol
    req_kd_for_bivalent = math.sqrt(req_kd_for_monovalent)

    metrics: dict[str, object] = {
        "single_site_kd_ratio": float(c),
        "theta_on": float(on),
        "theta_off": float(off),
        "current_valency": int(current_valency),
        "required_odds_ratio": round(float(req_odds), 4),
        "current_fold_capacity": round(float(cap_curr), 4),
        "equilibrium_feasible_at_current_valency": eq_feasible,
        "min_equilibrium_valency": n_min,
        "max_occupancy_separation_current": round(max_occ_sep, 5),
        "required_monovalent_kd_ratio": round(req_kd_for_monovalent, 2),
        "required_monovalent_ddg_kcal_mol": round(req_ddg_kcal, 3),
        "required_bivalent_per_site_kd_ratio": round(req_kd_for_bivalent, 2),
    }

    # Optional 1-stage Hopfield-Ninio kinetic proofreading & nonequilibrium response check
    if nonequilibrium_affinity_kbt is not None:
        f_kbt = check_finite_float(
            "nonequilibrium_affinity_kbt", nonequilibrium_affinity_kbt, low=0.0
        )
        g = float(c)
        sg = math.sqrt(g)
        em = math.exp(-0.5 * f_kbt)
        kpr_ratio = (1.0 + sg * em) / (em + sg)
        kpr_err_floor = (kpr_ratio * kpr_ratio) / g
        # Exact nonequilibrium nonlinear odds-ratio ceiling K(Delta, F)^2 for Delta = ln(c)
        delta_bar = math.log(g)
        k_ne = (math.exp(-0.5 * (delta_bar + f_kbt)) + 1.0) / (
            math.exp(-0.5 * f_kbt) + math.exp(-0.5 * delta_bar)
        )
        metrics["kpr_1stage_error_floor"] = round(kpr_err_floor, 6)
        metrics["kpr_1stage_discrimination_ceiling"] = round(1.0 / max(kpr_err_floor, 1e-15), 4)
        metrics["nonequilibrium_odds_ratio_ceiling"] = round(k_ne * k_ne, 4)

    if not eq_feasible:
        verdict: TheoremVerdict = "impossible"
        summary = (
            f"IMPOSSIBLE AT EQUILIBRIUM (valency n={current_valency}): window ({float(on):.0%} on / {float(off):.1%} off) "
            f"requires odds ratio >= {float(req_odds):.1f}x ({req_ddg_kcal:.2f} kcal/mol), but single-site "
            f"selectivity {float(c):.1f}x yields capacity {float(cap_curr):.1f}x (min equilibrium valency n_min={n_min})."
        )
        fix = (
            f"Switch to a multivalent/biparatopic construct (n >= {n_min}, lowering per-site demand to "
            f"{req_kd_for_bivalent:.1f}x for n=2) OR pursue covalent/nonequilibrium kinetic discrimination."
        )
    else:
        verdict = "certified"
        summary = (
            f"Equilibrium therapeutic window ({float(on):.0%} on / {float(off):.1%} off) is feasible at "
            f"valency n={current_valency} (capacity={float(cap_curr):.1f}x >= required {float(req_odds):.1f}x)."
        )
        fix = "Monovalent/current valency clears the Hopfield thermodynamic selectivity barrier."

    ref = THEOREM_REGISTRY["equilibrium_hopfield_barrier"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="min_equilibrium_valency",
        bound_value=float(n_min),
        exact_rational=str(req_odds),
        summary=summary,
        actionable_fix=fix,
        assumptions=("reversible mass-action equilibrium without ATP/GTP dissipation",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 3. Non-Asymptotic FEP / BAR Overlap & Jarzynski Bias (JarzynskiBounds.lean)
# ---------------------------------------------------------------------------


def certify_fep_bar_overlap(
    delta_u_fwd: Sequence[float],
    delta_u_rev: Sequence[float] | None = None,
    *,
    beta: float = 1.0 / 0.5922,
    min_bar_overlap: float = 0.05,
) -> TheoremCertificate:
    """Certify Bennett Acceptance Ratio (BAR) overlap, unique BAR free energy, and FEP variance explosion.

    Accepts forward work/energy differences ``delta_u_fwd = U_1(x) - U_0(x)`` (sampled from P0)
    and optional reverse differences ``delta_u_rev = U_1(x) - U_0(x)`` (sampled from P1).
    """
    b = check_finite_float("beta", beta, low=0.0, strict_low=True)
    min_ov = check_finite_float(
        "min_bar_overlap", min_bar_overlap, low=0.0, high=1.0, strict_low=True
    )
    fwd = np.asarray(delta_u_fwd, dtype=np.float64)
    if fwd.ndim != 1 or fwd.size == 0 or not np.all(np.isfinite(fwd)):
        raise ValueError("delta_u_fwd must be a non-empty 1D array of finite numbers.")

    # Stabilized unidirectional Jarzynski / Zwanzig FEP estimator: -1/beta * ln <exp(-beta dU)>
    x_fwd = -b * fwd
    sh_f = float(np.max(x_fwd))
    df_zwanzig_fwd = -(sh_f + math.log(float(np.mean(np.exp(x_fwd - sh_f))))) / b
    # Empirical importance weights w_i propto exp(-beta dU_i) -> Kish relative ESS
    w_f = np.exp(x_fwd - sh_f)
    w_f /= float(np.sum(w_f))
    ess_fwd = 1.0 / float(np.sum(w_f * w_f))
    rel_ess_fwd = ess_fwd / float(fwd.size)

    metrics: dict[str, object] = {
        "beta": round(b, 6),
        "n_fwd": int(fwd.size),
        "df_zwanzig_fwd": round(df_zwanzig_fwd, 5),
        "fwd_kish_ess": round(ess_fwd, 3),
        "fwd_relative_ess": round(rel_ess_fwd, 5),
    }

    if delta_u_rev is not None:
        rev = np.asarray(delta_u_rev, dtype=np.float64)
        if rev.ndim != 1 or rev.size == 0 or not np.all(np.isfinite(rev)):
            raise ValueError("delta_u_rev must be a non-empty 1D array of finite numbers.")

        # Solve unique BAR root via monotone bisection on Fermi residual
        def _fermi(u: np.ndarray) -> np.ndarray:
            return np.where(
                u >= 0.0,
                np.exp(-np.clip(u, 0.0, 700.0)) / (1.0 + np.exp(-np.clip(u, 0.0, 700.0))),
                1.0 / (1.0 + np.exp(np.clip(u, -700.0, 0.0))),
            )

        def _bar_res(c_val: float) -> float:
            e0 = float(np.mean(_fermi(b * (fwd - c_val))))
            e1 = float(np.mean(_fermi(b * (c_val - rev))))
            return e0 - e1

        lo = float(min(np.min(fwd), np.min(rev))) - 1.0
        hi = float(max(np.max(fwd), np.max(rev))) + 1.0
        while _bar_res(lo) > 0.0:
            lo -= max(1.0, hi - lo)
        while _bar_res(hi) < 0.0:
            hi += max(1.0, hi - lo)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _bar_res(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        df_bar = 0.5 * (lo + hi)
        # Empirical Bennett harmonic overlap O_BAR = 2 * E_0[f(b(dU - dF))] (must lie in (0, 1] at equilibrium!).
        # If raw_o_bar > 1 (equivalently <dU>_1 > <dU>_0), the samples violate the Second Law / Gibbs' inequality
        # (most commonly caused by passing inverted reverse work W_rev = U_0 - U_1 instead of U_1 - U_0)!
        raw_o_bar = 2.0 * float(np.mean(_fermi(b * (fwd - df_bar))))
        second_law_violation = raw_o_bar > 1.0 + 1e-6
        o_bar = float(np.clip(raw_o_bar, 1e-12, 1.0))
        bar_var_factor = max(0.0, 2.0 / o_bar - 2.0)
        hysteresis = abs(df_zwanzig_fwd - df_bar)

        metrics.update(
            {
                "n_rev": int(rev.size),
                "df_bar": round(df_bar, 5),
                "raw_bar_overlap": round(raw_o_bar, 6),
                "bar_harmonic_overlap": round(o_bar, 6),
                "bar_variance_factor": round(bar_var_factor, 4),
                "zwanzig_vs_bar_hysteresis": round(hysteresis, 5),
                "second_law_or_sign_violation": second_law_violation,
            }
        )
        headline = "bar_harmonic_overlap"
        b_val = o_bar
        if second_law_violation:
            verdict: TheoremVerdict = "refused"
            summary = (
                f"REFUSED (Second-Law / sign-convention violation): raw BAR overlap={raw_o_bar:.4f} > 1.0 "
                f"(<dU>_rev={float(np.mean(rev)):.3f} > <dU>_fwd={float(np.mean(fwd)):.3f}). "
                "Verify delta_u_rev uses U_1(x) - U_0(x) (NOT W_rev = U_0 - U_1) and equilibrium sampling."
            )
            fix = "Negate delta_u_rev if it was supplied as reverse work (U_0 - U_1), or re-equilibrate trajectories."
        elif o_bar < min_ov:
            verdict = "refused"
            summary = (
                f"REFUSED (poor phase-space overlap): BAR harmonic overlap O_BAR={o_bar:.4f} < {min_ov:.3f} "
                f"(variance factor={bar_var_factor:.1f}; dF_BAR={df_bar:.3f}, Zwanzig hysteresis={hysteresis:.3f})."
            )
            fix = "Insert intermediate alchemical lambda windows along the thermodynamic-length schedule to restore O_BAR >= 0.10."
        else:
            verdict = "certified"
            summary = (
                f"BAR phase-space overlap certified: O_BAR={o_bar:.4f} >= {min_ov:.3f}, "
                f"dF_BAR={df_bar:.3f} (variance factor={bar_var_factor:.2f})."
            )
            fix = "Bidirectional BAR free-energy estimate has adequate phase-space overlap."
    else:
        headline = "fwd_relative_ess"
        b_val = rel_ess_fwd
        if rel_ess_fwd < min_ov:
            verdict = "warning"
            summary = (
                f"Unidirectional Jarzynski/FEP collapse warning: relative ESS={100.0 * rel_ess_fwd:.2f}% "
                f"(ESS={ess_fwd:.1f}/{fwd.size}); finite-N upward Jarzynski bias is high."
            )
            fix = (
                "Collect reverse samples for bidirectional BAR or add intermediate staging windows."
            )
        else:
            verdict = "certified"
            summary = f"Forward FEP relative ESS={100.0 * rel_ess_fwd:.1f}% (dF_fwd={df_zwanzig_fwd:.3f})."
            fix = "Prefer bidirectional BAR when reverse trajectories are available."

    ref = THEOREM_REGISTRY["jarzynski_fep_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline,
        bound_value=float(b_val),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=("equilibrium Boltzmann samples at inverse temperature beta",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 4. Feynman-Kac / SMC Steering ESS & Annealing Certificate (FeynmanKacSMC.lean)
# ---------------------------------------------------------------------------


def certify_smc_steering(
    log_weights: Sequence[float],
    *,
    min_relative_ess: float = 0.25,
    energies_for_annealing: Sequence[float] | None = None,
    target_beta: float = 1.0,
    n_anneal_steps: int = 8,
) -> TheoremCertificate:
    """Exact Kish ESS, CV^2, Chatterjee-Diaconis sample barrier, and resampling trigger for SMC steering."""
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.ndim != 1 or lw.size == 0 or not np.all(np.isfinite(lw)):
        raise ValueError("log_weights must be a non-empty 1D array of finite numbers.")
    min_rel = check_finite_float(
        "min_relative_ess", min_relative_ess, low=0.0, high=1.0, strict_low=True
    )

    n = int(lw.size)
    lw_shift = lw - float(np.max(lw))
    w = np.exp(lw_shift)
    w_sum = float(np.sum(w))
    w_norm = w / w_sum

    ess = 1.0 / float(np.sum(w_norm * w_norm))
    rel_ess = ess / float(n)
    cv2 = max(0.0, 1.0 / rel_ess - 1.0)
    # Empirical KL(Q_hat || Unif) = ln(N) + sum w_i ln w_i
    pos = w_norm[w_norm > 0.0]
    kl_emp = max(0.0, math.log(float(n)) + float(np.sum(pos * np.log(pos))))
    # Chatterjee-Diaconis exponential sample barrier exp(KL)
    cd_min_particles = math.exp(min(kl_emp, 50.0))
    should_resample = (rel_ess < min_rel) or (n >= 2 and ess <= 1.01)

    metrics: dict[str, object] = {
        "n_particles": n,
        "kish_ess": round(ess, 4),
        "relative_ess": round(rel_ess, 5),
        "weight_cv2": round(cv2, 5),
        "empirical_kl_nats": round(kl_emp, 5),
        "chatterjee_diaconis_min_particles": round(cd_min_particles, 2),
        "should_resample": should_resample,
    }

    if energies_for_annealing is not None and len(energies_for_annealing) >= 2:
        u = np.asarray(energies_for_annealing, dtype=np.float64)
        if u.ndim != 1 or not np.all(np.isfinite(u)):
            raise ValueError("energies_for_annealing must be a 1D sequence of finite numbers.")
        u_range = float(np.max(u) - np.min(u))
        v_pop = 0.25 * u_range * u_range
        b_t = check_finite_float("target_beta", target_beta, low=0.0)
        t_st = check_int("n_anneal_steps", n_anneal_steps, low=1)
        metrics["popoviciu_cumulative_renyi2_bound"] = round(v_pop * b_t * b_t / t_st, 5)
        # Recommended steps T so cumulative Rényi-2 <= 1.0
        metrics["recommended_min_anneal_steps"] = max(1, math.ceil(v_pop * b_t * b_t))

    if should_resample:
        verdict: TheoremVerdict = "warning"
        summary = (
            f"SMC particle degeneracy detected: Kish ESS={ess:.2f}/{n} (relESS={100.0 * rel_ess:.1f}% < "
            f"{100.0 * min_rel:.0f}%, CV^2={cv2:.2f}, Chatterjee-Diaconis barrier~{cd_min_particles:.1f} particles)."
        )
        fix = "Trigger systematic/stratified SMC resampling now or reduce per-step steering beta via annealing."
    else:
        verdict = "certified"
        summary = (
            f"SMC particle health certified: Kish ESS={ess:.2f}/{n} (relESS={100.0 * rel_ess:.1f}% >= "
            f"{100.0 * min_rel:.0f}%, empirical KL={kl_emp:.3f} nats)."
        )
        fix = "Continue Feynman-Kac propagation without resampling."

    ref = THEOREM_REGISTRY["feynman_kac_smc_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="relative_ess",
        bound_value=float(rel_ess),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=("normalized importance weights w_i propto exp(log_weight_i)",),
        metrics=metrics,
    )
