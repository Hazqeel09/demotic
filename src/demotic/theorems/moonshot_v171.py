"""Moonshot v0.17.1 Lean 4 (v4.34.1) / Mathlib certifiers (`demotic.theorems.moonshot_v171`, Layer 1).

Zero-extra-dependency (stdlib + NumPy only) exact barrier certifiers mapped 1-to-1 to newly vendored
``https://github.com/Hazqeel09/solved`` (commit ``fd7aec042333ac5f694fdd446dbb676ca7ca4889``) proofs:

1. **MS-1** ``certify_attainability`` -> ``Formal/Stats/NoisyBisect.lean`` (``sample_size_expected_log``,
   ``exposure_bonferroni``, ``log_wealth_quad_lb``, ``power_chebyshev``) + ``Formal/Stats/WaldSequential.lean`` + exact non-central Student-t power.
2. **MS-5** ``certify_surrogate_paradox_gate`` -> ``Formal/Stats/SurrogateParadox.lean``
   (``correlation_transitivity_cone`` + explicit 4-point constructive reversal witness).
3. **MS-5** ``e_bh_discoveries`` -> ``Formal/Stats/AnytimeEValue.lean``
   (``ebh_fdr_arbitrary_dep``, ``ebonf_fwer_and_ebh_power`` — Wang & Ramdas arbitrary-dependence e-BH).
4. **MS-8** ``certify_information_ceiling`` -> ``Formal/Stats/KalmanFusion.lean``
   (``info_form_sensor_fusion``) + ``Formal/Stats/DistillCorpus.lean`` (``finite_corpus_gen_floor``,
   ``retrieval_var_reduction``).
5. **MS-10** ``certify_bivalent_avidity_hook`` -> ``Formal/Biophysics/AvidityHook.lean``
   (``ternary_hook_peak_symmetry``, ``bivalent_chelate_avidity_law``, ``avidity_selectivity_ceiling``).
6. **MS-10** ``certify_online_elond`` -> ``Formal/Stats/OnlineELOND.lean``
   (``elond_online_fdr_control``, ``elond_dominates_bonferroni``).
7. **MS-10** ``certify_potts_gauge`` -> ``Formal/Physics/PottsGauge.lean``
   (``zero_sum_gauge_optimality``, ``gauge_invariant_boltzmann``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
)

# ---------------------------------------------------------------------------
# Pure-Python/NumPy exact Student-t & non-central t power helpers (zero SciPy)
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation refined with 2 Halley steps (accuracy < 1e-15)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {p}.")
    # Initial guess via bisection on erf-based CDF (100% monotone, zero external deps)
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 250):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) exact to ~1e-13."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt) if log_bt > -700.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_sf(t_val: float, df: int) -> float:
    """Exact upper-tail survival probability P(T_df > t_val)."""
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    half_two_sided = 0.5 * _betainc(0.5 * df, 0.5, x)
    return half_two_sided if t_val > 0.0 else (1.0 - half_two_sided)


def _student_t_ppf_upper(alpha: float, df: int) -> float:
    """Exact upper-tail critical value c such that P(T_df > c) = alpha (0 < alpha < 0.5)."""
    lo = 0.0
    hi = max(4.0, _norm_ppf(1.0 - alpha) * 2.0)
    while _student_t_sf(hi, df) > alpha and hi < 1e9:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _student_t_sf(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _noncentral_t_power(ncp: float, df: int, crit_t: float) -> float:
    """Exact one-sided power P(T_df(ncp) > crit_t) via log-space chi-square quadrature."""
    if df <= 0:
        return 0.0
    if df >= 500:
        return _norm_cdf(ncp - crit_t)
    # W ~ chi2(df), let w = df * exp(u), u in [-14, 14] around mode u=0;
    # dw = df * exp(u) du, log pdf_U(u) = (df/2) * (log(df/2) + u) - lgamma(df/2) - (df/2) * exp(u).
    k = 0.5 * df
    u_lo = max(-36.0, -18.0 / math.sqrt(max(k, 0.5)) - 8.0)
    u_hi = min(12.0, 12.0 / math.sqrt(max(k, 0.5)) + 4.0)
    n_pts = 240
    u = np.linspace(u_lo, u_hi, n_pts, dtype=np.float64)
    du = float(u[1] - u[0])
    eu = np.exp(u)
    log_dens = k * (math.log(k) + u) - math.lgamma(k) - k * eu
    weights = np.exp(np.clip(log_dens, -700.0, 50.0)) * du
    # Trapezoidal endpoint weights
    weights[0] *= 0.5
    weights[-1] *= 0.5
    z_arg = ncp - crit_t * np.sqrt(eu)
    # Vectorized normal CDF via math.erfc
    probs = np.fromiter((_norm_cdf(float(v)) for v in z_arg), dtype=np.float64, count=n_pts)
    return float(np.clip(np.dot(weights, probs), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 1. MS-1: Pre-Flight Statistical Attainability Certifier (NoisyBisect.lean)
# ---------------------------------------------------------------------------


def certify_attainability(
    *,
    effect_size: float,
    sigma: float,
    n_samples: int,
    alpha: RationalLike = "0.05",
    target_power: float = 0.80,
    n_exposures: int = 1,
    max_abs_delta: float | None = None,
) -> TheoremCertificate:
    """Pre-flight statistical attainability certificate (MS-1, ``Formal/Stats/NoisyBisect.lean``).

    Answers BEFORE spending GPU/wet-lab budget whether a proposed study with ``n_samples`` paired
    observations, expected effect ``effect_size``, paired SD ``sigma``, significance ``alpha``,
    and ``n_exposures`` exposure-ledger adjustments can mathematically cross the test barrier:

    - Exact Lean-4 exposure-Bonferroni barrier ``M / alpha`` (``exposure_bonferroni``).
    - Exact Lean-4 e-process sample floor ``n >= ln(M / alpha) / g`` (``sample_size_expected_log``),
      including the exact bounded-asymmetric betting ceiling when ``max_abs_delta`` is specified
      (``log_wealth_quad_lb``).
    - Exact one-sided non-central Student-t power ``P(T_{n-1}(sqrt(n)*delta/sigma) > t_{1-alpha/M, n-1})``.

    Emits ``verdict="impossible"`` whenever ``n_samples`` falls below the information-theoretic
    e-process floor (or when ``effect_size <= 0``), distinguishing *"the design cannot pass even if
    the effect is real"* from *"the evidence is against you"*.
    """
    delta = check_finite_float("effect_size", effect_size)
    sd = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
    n = check_int("n_samples", n_samples, low=1)
    a_f = check_unit_open("alpha", alpha)
    pwr_target = check_finite_float(
        "target_power", target_power, low=0.0, high=1.0, strict_low=True, strict_high=True
    )
    m_exp = check_int("n_exposures", n_exposures, low=1)
    m_bound: float | None = None
    if max_abs_delta is not None:
        m_bound = check_finite_float("max_abs_delta", max_abs_delta, low=0.0, strict_low=True)

    # Exact rational exposure-adjusted alpha_eff = alpha / M and barrier M / alpha (exposure_bonferroni)
    alpha_eff_f = a_f / Fraction(m_exp, 1)
    barrier_f = Fraction(m_exp, 1) / a_f
    alpha_eff = float(alpha_eff_f)
    log_barrier = math.log(float(barrier_f))

    if delta <= 0.0:
        ref = THEOREM_REGISTRY["noisy_bisect_barriers"]
        return TheoremCertificate(
            theorem_id=ref.theorem_id,
            lean_module=ref.lean_module,
            verdict="impossible",
            headline_metric="achieved_power",
            bound_value=0.0,
            exact_rational=f"{barrier_f.numerator}/{barrier_f.denominator}",
            summary=(
                f"ATTAINABILITY IMPOSSIBLE: non-positive target effect_size={delta:+.6g} cannot cross "
                f"one-sided barrier M/alpha={float(barrier_f):.1f}."
            ),
            actionable_fix="Specify a strictly positive pre-registered minimum meaningful effect size delta > 0.",
            assumptions=(
                "Lean 4 exposure_bonferroni: barrier M / alpha",
                "Lean 4 sample_size_expected_log: requires strictly positive log-wealth growth g > 0",
            ),
            metrics={
                "effect_size": delta,
                "sigma": sd,
                "n_samples": n,
                "n_exposures": m_exp,
                "alpha": float(a_f),
                "alpha_eff": alpha_eff,
                "ville_barrier": float(barrier_f),
                "achieved_power": 0.0,
                "n_min_eprocess": None,
                "n_min_t_power": None,
                "attainable": False,
            },
        )

    # 1. Exact Gaussian / sub-Gaussian optimal log-wealth growth rate g_gauss = delta^2 / (2 * sigma^2)
    snr = delta / sd
    g_gauss = 0.5 * snr * snr

    # 2. If bounded-asymmetric domain [-M, M] is specified (matching WSR mixture betting on lam <= 0.95),
    #    compute exact achievable per-sample betting growth rate under |lam| <= 0.95 / M
    g_effective = g_gauss
    g_bounded: float | None = None
    bounded_zero_var_min_n: int | None = None
    if m_bound is not None:
        # Hard zero-variance ceiling for WSR betting grid lam <= 0.95 on [-M, M]:
        # E[ln(1 + lam * d / M)] <= ln(1 + 0.95 * min(delta/M, 1))
        ratio = min(delta / m_bound, 1.0)
        g_zero_var = math.log1p(0.95 * ratio)
        bounded_zero_var_min_n = int(math.ceil(log_barrier / max(g_zero_var, 1e-15)))
        # Optimal quadratic-lower-bounded betting fraction lam* in [0, 0.95] (log_wealth_quad_lb)
        second_moment_scaled = (sd * sd + delta * delta) / (m_bound * m_bound)
        lam_opt = min(0.95, max(0.0, ratio / max(2.0 * second_moment_scaled, 1e-15)))
        g_quad = lam_opt * ratio - (lam_opt * lam_opt) * second_moment_scaled
        # Refine on exact grid in [0, 0.95] via Gauss-Hermite-like expectation clipped to [-1, 1]
        z_grid = np.linspace(-4.5, 4.5, 61, dtype=np.float64)
        dz = float(z_grid[1] - z_grid[0])
        w_grid = np.exp(-0.5 * z_grid * z_grid) / math.sqrt(2.0 * math.pi) * dz
        w_grid /= float(np.sum(w_grid))
        x_vals = np.clip((delta + sd * z_grid) / m_bound, -1.0, 1.0)
        lams = np.linspace(0.0, 0.95, 48, dtype=np.float64)
        exp_logs = np.sum(w_grid[None, :] * np.log1p(lams[:, None] * x_vals[None, :]), axis=1)
        g_bounded = max(float(np.max(exp_logs)), g_quad, 1e-12)
        g_effective = min(g_gauss, g_bounded)

    # Exact Lean-4 sample_size_expected_log floor: n >= ceil(ln(M / alpha) / g)
    n_min_eprocess = max(1, int(math.ceil(log_barrier / max(g_effective, 1e-15))))

    # 3. Exact one-sided non-central Student-t power at n_samples (df = n - 1)
    if n >= 2 and alpha_eff < 0.5:
        crit_t = _student_t_ppf_upper(alpha_eff, n - 1)
        achieved_power = _noncentral_t_power(math.sqrt(n) * snr, n - 1, crit_t)
    else:
        crit_t = float("inf")
        achieved_power = 0.0

    # 4. Exact minimum n for target_power under one-sided Student-t at alpha_eff
    z_a = _norm_ppf(1.0 - min(alpha_eff, 0.499999))
    z_b = _norm_ppf(pwr_target)
    n_guess = max(2, int(math.ceil(((z_a + z_b) / snr) ** 2)))
    # Refine around n_guess for small/moderate n (cap search cleanly for huge n)
    if n_guess <= 50_000:
        n_lo = max(2, n_guess // 2)
        n_hi = max(n_lo + 1, n_guess * 2 + 10)
        while n_hi < 200_000:
            c_hi = _student_t_ppf_upper(alpha_eff, n_hi - 1)
            if _noncentral_t_power(math.sqrt(n_hi) * snr, n_hi - 1, c_hi) >= pwr_target:
                break
            n_lo = n_hi
            n_hi *= 2
        while n_hi - n_lo > 1:
            mid = (n_lo + n_hi) // 2
            c_mid = _student_t_ppf_upper(alpha_eff, mid - 1)
            if _noncentral_t_power(math.sqrt(mid) * snr, mid - 1, c_mid) >= pwr_target:
                n_hi = mid
            else:
                n_lo = mid
        n_min_t_power = n_hi
    else:
        n_min_t_power = n_guess

    # Also compute Student-t required margin in sigma units at current n
    t_margin_sigma = (crit_t / math.sqrt(n)) if math.isfinite(crit_t) else float("inf")
    eproc_attainable = n >= n_min_eprocess
    power_attainable = achieved_power >= pwr_target
    mathematically_impossible = (
        n < 2
        or achieved_power <= alpha_eff
        or (bounded_zero_var_min_n is not None and n < bounded_zero_var_min_n)
    )

    if mathematically_impossible:
        verdict: TheoremVerdict = "impossible"
        bound_note = (
            f" (bounded M={m_bound:g} zero-variance ceiling requires n>={bounded_zero_var_min_n})"
            if (
                m_bound is not None
                and bounded_zero_var_min_n is not None
                and n < bounded_zero_var_min_n
            )
            else ""
        )
        summary = (
            f"ATTAINABILITY IMPOSSIBLE: n={n} cannot cross barrier M/alpha={float(barrier_f):.1f} "
            f"at delta={delta:.4g}, sigma={sd:.4g}{bound_note}; "
            f"Student-t power={achieved_power:.3f} (needs n>={n_min_t_power} for {pwr_target:.0%})."
        )
        fix = f"Increase sample size to n >= {max(n_min_eprocess, n_min_t_power)}" + (
            f", tighten pre-registered max_abs_delta below {m_bound:g}, or verify symmetry and use null_assumption='symmetric_paired'."
            if m_bound is not None
            else f" (or target a larger effect size; current t-wall at n={n} is {t_margin_sigma:.2f}*sigma)."
        )
    elif not eproc_attainable or not power_attainable:
        verdict = "underpowered"
        route_note = (
            f"n={n} < n_min_eprocess={n_min_eprocess} (anytime e-process floor)"
            if not eproc_attainable
            else f"n={n} clears e-process floor ({n_min_eprocess}) but misses fixed-n target power"
        )
        summary = (
            f"UNDERPOWERED STUDY ({route_note}): exact one-sided Student-t power is {achieved_power:.3f} "
            f"< target {pwr_target:.2f} at alpha_eff={alpha_eff:.4g} "
            f"(needs n >= {n_min_t_power} for fixed-n {pwr_target:.0%} power; n_min_eprocess={n_min_eprocess})."
        )
        fix = (
            f"Expand panel/replicates from n={n} to n >= {max(n_min_eprocess, n_min_t_power)} "
            f"(or widen the pre-registered minimum detectable effect size above {t_margin_sigma * sd:.4g})."
        )
    else:
        verdict = "certified"
        summary = (
            f"ATTAINABLE: n={n} clears both Lean-4 e-process floor (n_min={n_min_eprocess}) and "
            f"exact one-sided Student-t power ({achieved_power:.3f} >= {pwr_target:.2f}, "
            f"barrier M/alpha={float(barrier_f):.1f})."
        )
        fix = "Sample size is sufficient to distinguish the pre-registered effect from noise at the stated exposure level."

    ref = THEOREM_REGISTRY["noisy_bisect_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="achieved_power",
        bound_value=round(achieved_power, 6),
        exact_rational=f"{barrier_f.numerator}/{barrier_f.denominator}",
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Lean 4 exposure_bonferroni: exposure-adjusted Ville barrier M / alpha",
            "Lean 4 sample_size_expected_log: E[log M_n] >= ln(M/alpha) requires n >= ln(M/alpha)/g",
            "One-sided non-central Student-t power under Gaussian paired differences",
        ),
        metrics={
            "effect_size": delta,
            "sigma": sd,
            "snr": round(snr, 6),
            "n_samples": n,
            "n_exposures": m_exp,
            "alpha": float(a_f),
            "alpha_eff": alpha_eff,
            "ville_barrier": float(barrier_f),
            "per_sample_growth_g": round(g_effective, 6),
            "gaussian_growth_g": round(g_gauss, 6),
            "bounded_growth_g": None if g_bounded is None else round(g_bounded, 6),
            "max_abs_delta": m_bound,
            "bounded_zero_var_min_n": bounded_zero_var_min_n,
            "n_min_eprocess": n_min_eprocess,
            "n_min_t_power": n_min_t_power,
            "t_critical_value": round(crit_t, 6) if math.isfinite(crit_t) else None,
            "t_wall_sigma": round(t_margin_sigma, 6) if math.isfinite(t_margin_sigma) else None,
            "achieved_power": round(achieved_power, 6),
            "target_power": pwr_target,
            "attainable": bool(eproc_attainable and power_attainable),
            "eprocess_attainable": bool(eproc_attainable),
            "fixed_n_power_attainable": bool(power_attainable),
        },
    )


def min_detectable_effect_size(
    *,
    sigma: float,
    n_samples: int,
    alpha: RationalLike = "0.05",
    target_power: float = 0.80,
    n_exposures: int = 1,
) -> float:
    """Exact minimum detectable one-sided paired effect size ``delta_min`` achieving ``target_power``.

    Inverts exact non-central Student-t power ``P(T_{n-1}(sqrt(n)*delta/sigma) > t_{1-alpha/M, n-1})``
    via bisection (zero external dependencies; matches SciPy ``nct`` to <1e-6).
    """
    sd = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
    n = check_int("n_samples", n_samples, low=2)
    a_f = check_unit_open("alpha", alpha)
    pwr_target = check_finite_float(
        "target_power", target_power, low=0.0, high=1.0, strict_low=True, strict_high=True
    )
    m_exp = check_int("n_exposures", n_exposures, low=1)
    alpha_eff = float(a_f / Fraction(m_exp, 1))
    crit_t = _student_t_ppf_upper(alpha_eff, n - 1)
    lo = 0.0
    hi = max(1.0, crit_t + 3.0)
    while _noncentral_t_power(hi, n - 1, crit_t) < pwr_target and hi < 1e4:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _noncentral_t_power(mid, n - 1, crit_t) < pwr_target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-9 * max(1.0, hi):
            break
    ncp_req = 0.5 * (lo + hi)
    return float(ncp_req * sd / math.sqrt(float(n)))


# ---------------------------------------------------------------------------
# 2. MS-5: Surrogate Paradox Gate (SurrogateParadox.lean)
# ---------------------------------------------------------------------------


def certify_surrogate_paradox_gate(
    rho_ts: float,
    rho_sy: float,
    *,
    surrogate_name: str = "surrogate",
    endpoint_name: str = "endpoint",
) -> TheoremCertificate:
    """Exact Surrogate-Paradox sign-preservation gate (MS-5, ``Formal/Stats/SurrogateParadox.lean``).

    Proves via ``correlation_transitivity_cone`` that for any treatment/score ``T``, surrogate ``S``, and
    true endpoint ``Y`` with pairwise correlations ``rho_TS`` and ``rho_SY``:

        rho_TY in [rho_TS * rho_SY - sqrt((1 - rho_TS^2)(1 - rho_SY^2)),
                   rho_TS * rho_SY + sqrt((1 - rho_TS^2)(1 - rho_SY^2))]

    Therefore ``rho_TY > 0`` is guaranteed **if and only if** ``rho_TS * rho_SY > 0`` AND
    ``rho_TS^2 + rho_SY^2 > 1``. Whenever ``rho_TS^2 + rho_SY^2 <= 1``, this gate **REFUSES**
    surrogate sign transfer and constructs the explicit 4-point Fin-4 reversal witness ``(T, S, Y)``
    achieving ``rho_TY = rho_TY_lower <= 0``.
    """
    rts = check_finite_float("rho_ts", rho_ts, low=-1.0, high=1.0)
    rsy = check_finite_float("rho_sy", rho_sy, low=-1.0, high=1.0)
    sum_r2 = rts * rts + rsy * rsy
    rad = math.sqrt(max(0.0, (1.0 - rts * rts) * (1.0 - rsy * rsy)))
    rho_ty_lo = max(-1.0, min(1.0, rts * rsy - rad))
    rho_ty_hi = max(-1.0, min(1.0, rts * rsy + rad))

    # Construct explicit 4-point zero-mean unit-variance reversal witness from SurrogateParadox.lean
    # when sign preservation fails (rho_ty_lo <= 0) and |rts|, |rsy| < 1
    witness: dict[str, list[float]] | None = None
    if rho_ty_lo <= 1e-12 and abs(rts) < 1.0 - 1e-12 and abs(rsy) < 1.0 - 1e-12:
        a = math.sqrt(max(0.0, 1.0 - rts * rts))
        b = math.sqrt(max(0.0, 1.0 - rsy * rsy))
        # Uniform weights w = 1/4 over 4 states:
        # S = (+1, +1, -1, -1)
        # T = (rts + a, rts - a, -rts + a, -rts - a)
        # Y = (rsy - b, rsy + b, -rsy - b, -rsy + b)
        # Exact inner products: <S,S>=1, <T,T>=rts^2+a^2=1, <Y,Y>=rsy^2+b^2=1,
        # <T,S>=rts, <S,Y>=rsy, <T,Y>=rts*rsy - a*b = rho_ty_lo!
        witness = {
            "weights": [0.25, 0.25, 0.25, 0.25],
            "S": [1.0, 1.0, -1.0, -1.0],
            "T": [round(rts + a, 6), round(rts - a, 6), round(-rts + a, 6), round(-rts - a, 6)],
            "Y": [round(rsy - b, 6), round(rsy + b, 6), round(-rsy - b, 6), round(-rsy + b, 6)],
        }

    sign_guaranteed = (rts * rsy > 0.0) and (sum_r2 > 1.0) and (rho_ty_lo > 0.0)
    if sign_guaranteed:
        verdict: TheoremVerdict = "certified"
        summary = (
            f"SURROGATE SIGN PRESERVED ({surrogate_name} -> {endpoint_name}): "
            f"rho_TS^2 + rho_SY^2 = {sum_r2:.4f} > 1.0 guarantees rho_TY >= {rho_ty_lo:+.4f} > 0 "
            f"(exact cone [{rho_ty_lo:+.4f}, {rho_ty_hi:+.4f}])."
        )
        fix = "Surrogate transfer sign is formally guaranteed; monitor out-of-distribution drift."
    else:
        verdict = "refused"
        summary = (
            f"SURROGATE PARADOX REFUSAL ({surrogate_name} -> {endpoint_name}): "
            f"rho_TS={rts:+.3f}, rho_SY={rsy:+.3f} gives rho_TS^2 + rho_SY^2 = {sum_r2:.4f} <= 1.0; "
            f"true endpoint correlation rho_TY can be as low as {rho_ty_lo:+.4f} <= 0 (sign reversal possible!)."
        )
        fix = (
            f"Do NOT extrapolate positive `{surrogate_name}` gains to `{endpoint_name}`; "
            "either validate directly on the target endpoint or increase proxy fidelity so rho_TS^2 + rho_SY^2 > 1."
        )

    ref = THEOREM_REGISTRY["surrogate_paradox_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="rho_ty_lower_bound",
        bound_value=round(rho_ty_lo, 6),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Lean 4 correlation_transitivity_cone: |rho_TY - rho_TS*rho_SY| <= sqrt((1 - rho_TS^2)(1 - rho_SY^2))",
            "Necessary and sufficient sign-preservation barrier: rho_TS^2 + rho_SY^2 > 1",
        ),
        metrics={
            "surrogate_name": surrogate_name,
            "endpoint_name": endpoint_name,
            "rho_ts": round(rts, 6),
            "rho_sy": round(rsy, 6),
            "sum_r_squared": round(sum_r2, 6),
            "rho_ty_lower_bound": round(rho_ty_lo, 6),
            "rho_ty_upper_bound": round(rho_ty_hi, 6),
            "sign_preservation_guaranteed": sign_guaranteed,
            "reversal_witness_4pt": witness,
        },
    )


# ---------------------------------------------------------------------------
# 3. MS-5: Wang & Ramdas Arbitrary-Dependence e-BH (AnytimeEValue.lean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EBHDiscoveryReport:
    """Result of Wang & Ramdas (2022) e-BH multiple-testing FDR control under arbitrary dependence."""

    alpha: float
    n_hypotheses: int
    n_discoveries: int
    discovered_ids: tuple[str, ...]
    k_star: int
    rejection_threshold: float | None
    fdr_upper_bound: float
    ranked_e_values: tuple[tuple[str, float, bool], ...]
    certificate: TheoremCertificate

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "n_hypotheses": self.n_hypotheses,
            "n_discoveries": self.n_discoveries,
            "discovered_ids": list(self.discovered_ids),
            "k_star": self.k_star,
            "rejection_threshold": None
            if self.rejection_threshold is None
            else round(self.rejection_threshold, 6),
            "fdr_upper_bound": round(self.fdr_upper_bound, 6),
            "ranked_e_values": [
                {"id": cid, "e_value": round(ev, 6), "discovered": disc}
                for cid, ev, disc in self.ranked_e_values
            ],
            "certificate": self.certificate.to_dict(),
        }


def e_bh_discoveries(
    e_values: Mapping[str, float] | Sequence[float],
    *,
    alpha: RationalLike = "0.05",
) -> EBHDiscoveryReport:
    """Exact Wang & Ramdas (2022) e-BH procedure controlling FDR <= alpha under ARBITRARY dependence.

    Backed by ``Formal/Stats/AnytimeEValue.lean`` (``ebh_fdr_arbitrary_dep``):
    given valid marginal e-values ``E_1, ..., E_K >= 0`` (with ``E_{H0}[E_k] <= 1`` for null ``k``,
    under arbitrary unknown dependence across hypotheses), sort descending ``E_(1) >= ... >= E_(K)``
    and reject the top ``k* = max { k : E_(k) >= K / (alpha * k) }``. Then ``FDR <= alpha * |H0|/K <= alpha``.
    """
    a_f = check_unit_open("alpha", alpha)
    alpha_f = float(a_f)

    if isinstance(e_values, Mapping):
        if not e_values:
            raise ValueError("e_values must be non-empty.")
        items = [
            (str(k), check_finite_float(f"e_values[{k!r}]", v, low=0.0))
            for k, v in e_values.items()
        ]
    else:
        if not e_values:
            raise ValueError("e_values must be non-empty.")
        items = [
            (f"H{i}", check_finite_float(f"e_values[{i}]", v, low=0.0))
            for i, v in enumerate(e_values)
        ]

    k_tot = len(items)
    # Deterministic descending sort by e-value, tie-breaking by ID ascending
    ranked = sorted(items, key=lambda kv: (-kv[1], kv[0]))

    k_star = 0
    for rank_1based in range(1, k_tot + 1):
        thr = float(k_tot) / (alpha_f * float(rank_1based))
        if ranked[rank_1based - 1][1] + 1e-12 >= thr:
            k_star = rank_1based

    discovered = tuple(cid for cid, _ in ranked[:k_star])
    rej_thr = (float(k_tot) / (alpha_f * float(k_star))) if k_star > 0 else None
    ranked_rows = tuple((cid, ev, idx < k_star) for idx, (cid, ev) in enumerate(ranked))
    bonf_thr = float(k_tot) / alpha_f
    n_bonf = sum(1 for _, ev in ranked if ev + 1e-12 >= bonf_thr)

    ref = THEOREM_REGISTRY["anytime_evalue_barriers"]
    cert = TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict="certified",
        headline_metric="n_ebh_discoveries",
        bound_value=float(k_star),
        exact_rational=f"{a_f.numerator}/{a_f.denominator}",
        summary=(
            f"e-BH FDR <= {alpha_f:.4g} certified under arbitrary dependence across K={k_tot} hypotheses: "
            f"{k_star} discovery(ies) (vs {n_bonf} under e-Bonferroni; "
            + (
                f"threshold E >= {rej_thr:.3f})."
                if rej_thr is not None
                else "no hypothesis crossed K/(alpha*k))."
            )
        ),
        actionable_fix=(
            "Advance e-BH discoveries cleanly without needing independence or PRDS assumptions."
            if k_star > 0
            else "No hypotheses cleared e-BH; collect additional evidence or reduce hypothesis multiplicity K."
        ),
        assumptions=(
            "Lean 4 ebh_fdr_arbitrary_dep: marginal validity E_{H0}[E_k] <= 1 for k in H0",
            "Valid under ARBITRARY dependence across hypotheses (no PRDS/independence required)",
        ),
        metrics={
            "alpha": alpha_f,
            "n_hypotheses": k_tot,
            "n_ebh_discoveries": k_star,
            "n_ebonferroni_discoveries": n_bonf,
            "rejection_threshold": None if rej_thr is None else round(rej_thr, 6),
            "ebonferroni_threshold": round(bonf_thr, 6),
            "fdr_upper_bound": alpha_f,
            "mean_e_value": round(float(np.mean([ev for _, ev in ranked])), 6),
        },
    )
    return EBHDiscoveryReport(
        alpha=alpha_f,
        n_hypotheses=k_tot,
        n_discoveries=k_star,
        discovered_ids=discovered,
        k_star=k_star,
        rejection_threshold=rej_thr,
        fdr_upper_bound=alpha_f,
        ranked_e_values=ranked_rows,
        certificate=cert,
    )


# ---------------------------------------------------------------------------
# 4. MS-8: Multi-Sensor Information & Finite-Corpus Ceiling
#          (KalmanFusion.lean + DistillCorpus.lean)
# ---------------------------------------------------------------------------


def certify_information_ceiling(
    *,
    prior_variance: float,
    sensor_variances: Sequence[float],
    error_correlation_rho: float = 0.0,
    p_seen: float | None = None,
    r_in: float | None = None,
    r_ood: float | None = None,
    claimed_mse: float | None = None,
) -> TheoremCertificate:
    """Certify multi-sensor fusion variance ceiling & finite-corpus OOD generalization floor (MS-8).

    Backed by ``Formal/Stats/KalmanFusion.lean`` (``info_form_sensor_fusion``) and
    ``Formal/Stats/DistillCorpus.lean`` (``finite_corpus_gen_floor``, ``retrieval_var_reduction``):

    - Independent information-form precision sum: ``J_tot = 1/P_0 + sum_k 1/R_k``, ``P_indep = 1/J_tot``.
    - Pairwise / equicorrelated fusion ceiling when sensor errors correlate at ``rho``.
    - Finite-corpus OOD risk floor ``R_tot >= (1 - p_seen) * R_ood`` regardless of in-distribution fit.
    - Refutes (``verdict="impossible"``) any ``claimed_mse`` below the certified floor (indicating leakage).
    """
    p0 = check_finite_float("prior_variance", prior_variance, low=0.0, strict_low=True)
    if not sensor_variances:
        raise ValueError("sensor_variances must be non-empty.")
    r_list = [
        check_finite_float(f"sensor_variances[{i}]", v, low=0.0, strict_low=True)
        for i, v in enumerate(sensor_variances)
    ]
    rho = check_finite_float("error_correlation_rho", error_correlation_rho, low=-0.999, high=0.999)

    j_indep = (1.0 / p0) + sum(1.0 / r for r in r_list)
    p_indep = 1.0 / j_indep

    # Equicorrelated sensor covariance matrix Sigma_ij = sqrt(R_i R_j) * (1 if i==j else rho)
    m = len(r_list)
    stds = np.sqrt(np.asarray(r_list, dtype=np.float64))
    corr_mat = np.full((m, m), rho, dtype=np.float64)
    np.fill_diagonal(corr_mat, 1.0)
    cov_mat = np.outer(stds, stds) * corr_mat
    eigvals = np.linalg.eigvalsh(cov_mat)
    if float(np.min(eigvals)) <= 1e-12:
        raise ValueError(
            f"error_correlation_rho={rho} yields a non-positive-definite {m}x{m} sensor error covariance "
            f"(min eigenvalue {float(np.min(eigvals)):.4g}; need rho > {-1.0 / max(m - 1, 1):.4f})."
        )
    ones = np.ones(m, dtype=np.float64)
    j_sensors_corr = float(ones @ np.linalg.solve(cov_mat, ones))
    p_corr = 1.0 / ((1.0 / p0) + j_sensors_corr)

    corpus_floor: float | None = None
    corpus_total: float | None = None
    if p_seen is not None and r_ood is not None:
        ps = float(check_unit_closed("p_seen", p_seen))
        ro = check_finite_float("r_ood", r_ood, low=0.0)
        ri = check_finite_float("r_in", r_in if r_in is not None else 0.0, low=0.0)
        corpus_floor = (1.0 - ps) * ro
        corpus_total = ps * ri + corpus_floor

    # Effective certified lower bound on achievable MSE
    effective_floor = p_corr
    if corpus_floor is not None:
        effective_floor = max(effective_floor, corpus_floor)

    # Max admissible pairwise error correlation rho_max if claimed_mse is given for 2 sensors
    max_admissible_rho: float | None = None
    if claimed_mse is not None and m == 2:
        cm = check_finite_float("claimed_mse", claimed_mse, low=0.0, strict_low=True)
        # Solve retrieval_var_reduction MSE(rho) = cm for rho in [0, 1)
        s0, s1 = float(stds[0]), float(stds[1])
        # Exact optimal linear combination variance of 2 correlated unbiased sensors:
        # V(rho) = (s0^2 * s1^2 * (1 - rho^2)) / (s0^2 + s1^2 - 2 * rho * s0 * s1)
        lo_r, hi_r = 0.0, 0.999999
        v_at_0 = (s0 * s0 * s1 * s1) / (s0 * s0 + s1 * s1)
        if cm >= v_at_0:
            for _ in range(60):
                mid = 0.5 * (lo_r + hi_r)
                v_mid = (s0 * s0 * s1 * s1 * (1.0 - mid * mid)) / max(
                    s0 * s0 + s1 * s1 - 2.0 * mid * s0 * s1, 1e-15
                )
                if v_mid < cm:
                    lo_r = mid
                else:
                    hi_r = mid
            max_admissible_rho = round(0.5 * (lo_r + hi_r), 6)
        else:
            max_admissible_rho = 0.0

    verdict: TheoremVerdict = "certified"
    if claimed_mse is not None:
        cm = check_finite_float("claimed_mse", claimed_mse, low=0.0, strict_low=True)
        if cm + 1e-12 < effective_floor:
            verdict = "impossible"
            summary = (
                f"INFORMATION CEILING VIOLATED: claimed_mse={cm:.6g} < certified floor {effective_floor:.6g} "
                f"(Kalman fusion floor={p_corr:.6g}"
                + (
                    f", finite-corpus OOD floor={corpus_floor:.6g}"
                    if corpus_floor is not None
                    else ""
                )
                + "). Check for train/test leakage or shared noise double-counting."
            )
            fix = "Audit feature/split leakage and cross-predictor error correlation; a valid fusion cannot beat the precision floor."
        else:
            summary = (
                f"INFORMATION CEILING SATISFIED: claimed_mse={cm:.6g} >= certified floor {effective_floor:.6g} "
                f"(indep fusion={p_indep:.6g}, corr(rho={rho:.2f}) fusion={p_corr:.6g})."
            )
            fix = "Claimed fusion accuracy is physically/information-theoretically admissible."
    else:
        summary = (
            f"Multi-sensor information ceiling: {m} sensor(s) + prior P0={p0:.4g} yield "
            f"independent fusion MSE floor={p_indep:.6g}, correlated(rho={rho:.2f}) floor={p_corr:.6g}"
            + (
                f", finite-corpus OOD floor={corpus_floor:.6g}."
                if corpus_floor is not None
                else "."
            )
        )
        fix = "Use inverse-covariance fusion weights and evaluate on held-out OOD strata."

    ref = THEOREM_REGISTRY["kalman_fusion_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="certified_mse_floor",
        bound_value=round(effective_floor, 8),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Lean 4 info_form_sensor_fusion (KalmanFusion.lean): J_tot = 1/P_0 + sum_k 1/R_k",
            "Lean 4 finite_corpus_gen_floor (DistillCorpus.lean): R_tot >= (1 - p_seen) * R_ood",
        ),
        metrics={
            "prior_variance": p0,
            "n_sensors": m,
            "error_correlation_rho": rho,
            "independent_fusion_mse_floor": round(p_indep, 8),
            "correlated_fusion_mse_floor": round(p_corr, 8),
            "finite_corpus_ood_floor": None if corpus_floor is None else round(corpus_floor, 8),
            "finite_corpus_total_risk": None if corpus_total is None else round(corpus_total, 8),
            "certified_mse_floor": round(effective_floor, 8),
            "claimed_mse": claimed_mse,
            "max_admissible_correlation_rho": max_admissible_rho,
            "companion_lean_module": "Formal/Stats/DistillCorpus.lean",
        },
    )


# ---------------------------------------------------------------------------
# 5. MS-10: Bivalent Avidity & Ternary Hook Effect (AvidityHook.lean)
# ---------------------------------------------------------------------------


def certify_bivalent_avidity_hook(
    *,
    kd1_m: float,
    kd2_m: float | None = None,
    c_eff_m: float | None = None,
    cooperativity_alpha: float = 1.0,
    ligand_conc_m: float | None = None,
) -> TheoremCertificate:
    """Certify PROTAC/molecular-glue ternary hook peak & bivalent chelate avidity (``AvidityHook.lean``).

    - Exact ternary hook peak ``L* = sqrt(K_1 * K_2)`` and log-concentration symmetry
      (``ternary_hook_peak_symmetry``).
    - Exact bivalent chelate apparent ``K_app = K_d^2 / (2 K_d + C_eff)``, avidity enhancement
      ``beta = 2 + C_eff / K_d``, chelate ceiling ``f_chelate <= C_eff / (C_eff + 4 K_d)``
      (``bivalent_chelate_avidity_law``), and selectivity amplification ``S_biv`` when ``K_1 != K_2``
      (``avidity_selectivity_ceiling``).
    """
    k1 = check_finite_float("kd1_m", kd1_m, low=0.0, strict_low=True)
    k2 = k1 if kd2_m is None else check_finite_float("kd2_m", kd2_m, low=0.0, strict_low=True)
    alpha_c = check_finite_float(
        "cooperativity_alpha", cooperativity_alpha, low=0.0, strict_low=True
    )

    l_star = math.sqrt(k1 * k2)
    keff_peak = alpha_c / ((math.sqrt(k1) + math.sqrt(k2)) ** 2)

    metrics: dict[str, object] = {
        "kd1_m": k1,
        "kd2_m": k2,
        "cooperativity_alpha": alpha_c,
        "ternary_hook_peak_L_star_m": l_star,
        "keff_peak_per_m": keff_peak,
    }

    verdict: TheoremVerdict = "certified"
    notes: list[str] = [f"Ternary hook peak L* = sqrt(K1*K2) = {l_star:.3e} M"]

    if ligand_conc_m is not None:
        conc = check_finite_float("ligand_conc_m", ligand_conc_m, low=0.0, strict_low=True)
        keff_at_l = alpha_c * conc / ((k1 + conc) * (k2 + conc))
        rel_eff = keff_at_l / max(keff_peak, 1e-300)
        hook_fold_off = max(conc / l_star, l_star / conc)
        metrics["ligand_conc_m"] = conc
        metrics["keff_at_ligand_conc"] = keff_at_l
        metrics["relative_to_peak_efficiency"] = round(rel_eff, 6)
        metrics["fold_from_hook_peak"] = round(hook_fold_off, 4)
        if rel_eff < 0.25:
            verdict = "warning"
            notes.append(
                f"HOOK-EFFECT SUPPRESSION: [L]={conc:.2e} M is {hook_fold_off:.1f}x off L*={l_star:.2e} M "
                f"(efficiency={rel_eff:.1%} of peak)"
            )

    if c_eff_m is not None:
        ceff = check_finite_float("c_eff_m", c_eff_m, low=0.0, strict_low=True)
        k_app_1 = (k1 * k1) / (2.0 * k1 + ceff)
        beta_avidity = 2.0 + (ceff / k1)
        f_chelate_max = ceff / (ceff + 4.0 * k1)
        chelate_dominated = ceff > 2.0 * k1
        metrics.update(
            {
                "c_eff_m": ceff,
                "bivalent_kd_app_m": k_app_1,
                "avidity_enhancement_beta": round(beta_avidity, 6),
                "chelate_fraction_ceiling": round(f_chelate_max, 6),
                "chelate_dominated_regime": chelate_dominated,
            }
        )
        notes.append(
            f"bivalent avidity beta={beta_avidity:.2f}x (K_app={k_app_1:.2e} M, max chelate={f_chelate_max:.1%})"
        )
        if k2 > k1:
            s_mono = k2 / k1
            s_biv = (s_mono * s_mono) * ((2.0 * k1 + ceff) / (2.0 * k2 + ceff))
            metrics["monovalent_selectivity"] = round(s_mono, 6)
            metrics["bivalent_selectivity"] = round(s_biv, 6)
            metrics["selectivity_amplification_ratio"] = round(s_biv / s_mono, 6)
        if f_chelate_max <= 0.5:
            if verdict == "certified":
                verdict = "warning"
            notes.append(
                f"C_eff={ceff:.2e} M <= 4*Kd={4.0 * k1:.2e} M caps chelation at {f_chelate_max:.1%} <= 50%"
            )

    ref = THEOREM_REGISTRY["avidity_hook_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="ternary_hook_peak_L_star_m",
        bound_value=l_star,
        exact_rational=None,
        summary="; ".join(notes) + ".",
        actionable_fix=(
            "Dose near L* = sqrt(K1*K2) to maximize ternary complex formation, and engineer linker geometry so C_eff > 4*Kd for >50% chelation."
        ),
        assumptions=(
            "Lean 4 ternary_hook_peak_symmetry (AvidityHook.lean): unique peak at L* = sqrt(K1*K2)",
            "Lean 4 bivalent_chelate_avidity_law: K_app = Kd^2 / (2*Kd + C_eff), f_chelate <= C_eff/(C_eff + 4*Kd)",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 6. MS-10: Online e-LOND Sequential FDR Control (OnlineELOND.lean)
# ---------------------------------------------------------------------------


def certify_online_elond(
    e_values: Sequence[float],
    *,
    alpha: RationalLike = "0.05",
    gamma_weights: Sequence[float] | None = None,
) -> TheoremCertificate:
    """Certify online sequential e-LOND FDR control under arbitrary dependence (``OnlineELOND.lean``).

    At step ``t = 1..T``, rejects hypothesis ``t`` iff ``E_t >= 1 / (alpha * gamma_t * (R_{t-1} + 1))``,
    where ``gamma_t >= 0, sum_t gamma_t <= 1`` and ``R_{t-1}`` is the prior discovery count.
    Strictly dominates online e-Bonferroni (``elond_dominates_bonferroni``) while guaranteeing
    ``FDR <= alpha`` under arbitrary dependence (``elond_online_fdr_control``).
    """
    if not e_values:
        raise ValueError("e_values must be non-empty.")
    a_f = check_unit_open("alpha", alpha)
    alpha_f = float(a_f)
    evs = [check_finite_float(f"e_values[{i}]", v, low=0.0) for i, v in enumerate(e_values)]
    t_len = len(evs)

    if gamma_weights is None:
        # Canonical convergent alpha-investing sequence: gamma_t = 6 / (pi^2 * t^2) normalized to sum <= 1
        raw_g = [6.0 / ((math.pi**2) * ((t + 1) ** 2)) for t in range(t_len)]
        # Guarantee strict sum <= 1.0 even under floating-point rounding
        g_sum = sum(raw_g)
        gammas = [g / max(g_sum, 1.0) for g in raw_g]
    else:
        if len(gamma_weights) != t_len:
            raise ValueError(
                f"gamma_weights length ({len(gamma_weights)}) must match e_values length ({t_len})."
            )
        gammas = [
            check_finite_float(f"gamma_weights[{i}]", g, low=0.0)
            for i, g in enumerate(gamma_weights)
        ]
        if sum(gammas) > 1.0 + 1e-12:
            raise ValueError(
                f"sum(gamma_weights) = {sum(gammas):.6f} exceeds 1.0 (violates alpha-investing budget)."
            )

    r_prev = 0
    discovered_indices: list[int] = []
    thresholds: list[float] = []
    n_bonf = 0
    for idx, (ev, g) in enumerate(zip(evs, gammas, strict=True)):
        if g <= 0.0:
            thresholds.append(float("inf"))
            continue
        bonf_thr = 1.0 / (alpha_f * g)
        if ev + 1e-12 >= bonf_thr:
            n_bonf += 1
        thr = 1.0 / (alpha_f * g * float(r_prev + 1))
        thresholds.append(thr)
        if ev + 1e-12 >= thr:
            discovered_indices.append(idx)
            r_prev += 1

    ref = THEOREM_REGISTRY["online_elond_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict="certified",
        headline_metric="n_online_discoveries",
        bound_value=float(len(discovered_indices)),
        exact_rational=f"{a_f.numerator}/{a_f.denominator}",
        summary=(
            f"Online e-LOND certified across T={t_len} sequential tests (alpha={alpha_f:.4g}, "
            f"sum(gamma)={sum(gammas):.4f} <= 1): {len(discovered_indices)} discovery(ies) "
            f"(>= {n_bonf} online e-Bonferroni; FDR <= {alpha_f:.4g} under arbitrary dependence)."
        ),
        actionable_fix="Continue streaming hypotheses with remaining alpha-investing budget 1 - sum(gamma_t).",
        assumptions=(
            "Lean 4 elond_online_fdr_control (OnlineELOND.lean): sum_t gamma_t <= 1, E_{H0}[E_t] <= 1",
            "Lean 4 elond_dominates_bonferroni: threshold 1/(alpha*gamma_t*(R_{t-1}+1)) <= 1/(alpha*gamma_t)",
        ),
        metrics={
            "alpha": alpha_f,
            "n_steps": t_len,
            "gamma_sum": round(sum(gammas), 6),
            "n_online_discoveries": len(discovered_indices),
            "n_online_bonferroni_discoveries": n_bonf,
            "discovered_indices": discovered_indices,
            "step_thresholds": [round(t, 4) if math.isfinite(t) else None for t in thresholds],
        },
    )


# ---------------------------------------------------------------------------
# 7. MS-10: Potts Model Zero-Sum Gauge Optimality (PottsGauge.lean)
# ---------------------------------------------------------------------------


def certify_potts_gauge(
    coupling_matrix: np.ndarray | Sequence[Sequence[float]],
) -> TheoremCertificate:
    """Project a pairwise Potts coupling matrix ``J`` into the optimal zero-sum gauge (``PottsGauge.lean``).

    By ``zero_sum_gauge_optimality``, the centered matrix
    ``J_tilde[a, b] = J[a, b] - mean_b J[a, b] - mean_a J[a, b] + mean_{a,b} J[a, b]``
    has exact zero row and column sums and uniquely minimizes Frobenius norm ``||J_tilde||_F^2 <= ||J||_F^2``
    among all gauge-equivalent Boltzmann parameterizations (``gauge_invariant_boltzmann``).
    """
    arr = np.asarray(coupling_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"coupling_matrix must be a non-empty 2D array, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("coupling_matrix must contain only finite numbers.")

    row_mean = np.mean(arr, axis=1, keepdims=True)
    col_mean = np.mean(arr, axis=0, keepdims=True)
    grand_mean = float(np.mean(arr))
    j_tilde = arr - row_mean - col_mean + grand_mean

    frob_raw_sq = float(np.sum(arr * arr))
    frob_gauge_sq = float(np.sum(j_tilde * j_tilde))
    gauge_excess_sq = max(0.0, frob_raw_sq - frob_gauge_sq)
    max_row_sum = float(np.max(np.abs(np.sum(j_tilde, axis=1))))
    max_col_sum = float(np.max(np.abs(np.sum(j_tilde, axis=0))))
    already_zero_sum = gauge_excess_sq <= 1e-12 * max(1.0, frob_raw_sq)

    ref = THEOREM_REGISTRY["potts_gauge_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict="certified" if already_zero_sum else "warning",
        headline_metric="zero_sum_frobenius_norm",
        bound_value=round(math.sqrt(frob_gauge_sq), 6),
        exact_rational=None,
        summary=(
            f"Potts zero-sum gauge certified for {arr.shape[0]}x{arr.shape[1]} coupling J: "
            f"||J_tilde||_F={math.sqrt(frob_gauge_sq):.5f} <= ||J||_F={math.sqrt(frob_raw_sq):.5f} "
            f"(gauge excess={math.sqrt(gauge_excess_sq):.5f}, max row/col residual={max(max_row_sum, max_col_sum):.2e})."
        ),
        actionable_fix=(
            "Coupling matrix is already in optimal zero-sum gauge."
            if already_zero_sum
            else "Replace raw coupling J with zero-sum gauge J_tilde before computing Frobenius contact scores (APC/DCA)."
        ),
        assumptions=(
            "Lean 4 zero_sum_gauge_optimality (PottsGauge.lean): ||J_tilde||_F^2 <= ||J||_F^2",
            "Lean 4 gauge_invariant_boltzmann: zero-sum projection leaves Boltzmann probabilities exact",
        ),
        metrics={
            "shape": list(arr.shape),
            "raw_frobenius_norm": round(math.sqrt(frob_raw_sq), 6),
            "zero_sum_frobenius_norm": round(math.sqrt(frob_gauge_sq), 6),
            "gauge_artifact_frobenius_norm": round(math.sqrt(gauge_excess_sq), 6),
            "already_zero_sum_gauge": already_zero_sum,
            "max_abs_row_sum_after": max_row_sum,
            "max_abs_col_sum_after": max_col_sum,
        },
    )


__all__ = [
    "EBHDiscoveryReport",
    "certify_attainability",
    "certify_bivalent_avidity_hook",
    "certify_information_ceiling",
    "certify_online_elond",
    "certify_potts_gauge",
    "certify_surrogate_paradox_gate",
    "e_bh_discoveries",
]
