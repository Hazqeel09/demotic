"""Lean-4 / Mathlib Statistical Certification, FWER, Separability, Portfolio, Goodhart, D-Optimal, and Shift Engines.

Implements all 7 kernel-checked statistical theorem families natively in Demotic Layer 1:
1. ``certify_sample_complexity`` (``Formal/Stats/Certification.lean``)
2. ``certify_fwer_draws`` (``Formal/Stats/ThresholdScreening.lean``)
3. ``certify_separability_ceiling`` (``Formal/Stats/RankingEnvelopes.lean``)
4. ``certify_portfolio_correlation`` (``Formal/Stats/PortfolioBounds.lean``)
5. ``certify_goodhart_risk`` (``Formal/Stats/GoodhartBounds.lean``)
6. ``certify_d_optimal_batch`` (``Formal/Stats/ExperimentalDesign.lean``)
7. ``certify_distribution_shift`` (``Formal/Stats/DistributionShift.lean``)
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
    check_unit_closed,
    check_unit_open,
    exact_clopper_pearson_upper,
    to_fraction,
)

# ---------------------------------------------------------------------------
# 1. Exact Sample Complexity for Bounded Violation Rate (Certification.lean)
# ---------------------------------------------------------------------------


def _bernoulli_kl(a: float, b: float) -> float:
    if not (0.0 < a < 1.0 and 0.0 < b < 1.0):
        raise ValueError(f"Bernoulli parameters must lie in (0, 1), got a={a}, b={b}.")
    return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))


def certify_sample_complexity(
    alpha: RationalLike | None = None,
    delta: RationalLike | None = None,
    *,
    n_observed_negatives: int | None = None,
    observed_fp: int | None = None,
) -> TheoremCertificate:
    """Exact zero-violation trial count ``n*(alpha, delta)``, Pinsker/BH floors, and Clopper-Pearson bound."""
    if all(v is None for v in (alpha, delta, n_observed_negatives, observed_fp)):
        raise ValueError(
            "certify_sample_complexity requires at least one explicit parameter "
            "(alpha, delta, n_observed_negatives, or observed_fp); "
            "refusing to certify bare library defaults."
        )
    alpha_eff: RationalLike = "0.05" if alpha is None else alpha
    delta_eff: RationalLike = "0.05" if delta is None else delta
    obs_fp_eff = 0 if observed_fp is None else observed_fp
    a = check_unit_open("alpha", alpha_eff)
    d = check_unit_open("delta", delta_eff)
    if not (a < Fraction(1, 2)):
        raise ValueError(f"alpha must lie in (0, 1/2), got {alpha_eff!r}.")
    if not (d < Fraction(1, 2)):
        raise ValueError(f"delta must lie in (0, 1/2), got {delta_eff!r}.")

    one_minus_a = Fraction(1) - a
    n_star = max(1, math.ceil(math.log(float(d)) / math.log(float(one_minus_a))))
    while n_star > 1 and one_minus_a ** (n_star - 1) <= d:
        n_star -= 1
    while one_minus_a**n_star > d:
        n_star += 1

    af, df = float(a), float(d)
    if af >= 0.5 or 2.0 * af >= 1.0:
        raise ValueError(f"alpha is too close to 1/2 for float KL precision: {alpha_eff!r}.")
    kl_12 = _bernoulli_kl(af, 2.0 * af)
    pinsker = math.ceil(2.0 * (1.0 - 2.0 * df) ** 2 / kl_12)
    bh = math.ceil(math.log(1.0 / (4.0 * df * (1.0 - df))) / kl_12)
    rec_min = max(n_star, pinsker, bh)

    halved_prob = (Fraction(1) - a / 2) ** n_star
    doubled_prob = (Fraction(1) - 2 * a) ** n_star

    metrics: dict[str, object] = {
        "alpha": af,
        "delta": df,
        "exact_min_trials": n_star,
        "detection_lower_bound_pinsker": pinsker,
        "detection_lower_bound_bh": bh,
        "recommended_min_negatives": rec_min,
        "halved_rate_zero_violation_prob": round(float(halved_prob), 6),
        "doubled_rate_zero_violation_prob": round(float(doubled_prob), 6),
    }

    verdict: TheoremVerdict = "certified"
    if n_observed_negatives is not None:
        n_obs = check_int("n_observed_negatives", n_observed_negatives, low=1)
        fp_obs = check_int("observed_fp", obs_fp_eff, low=0, high=n_obs)
        cp_upper = exact_clopper_pearson_upper(fp_obs, n_obs, df)
        meets_zero = fp_obs == 0 and (one_minus_a**n_obs <= d)
        meets_det = n_obs >= max(pinsker, bh)
        metrics.update(
            {
                "n_observed_negatives": n_obs,
                "observed_fp": fp_obs,
                "observed_fpr": round(fp_obs / n_obs, 6),
                "exact_fpr_upper_bound": round(cp_upper, 6),
                "meets_zero_violation_bound": meets_zero,
                "meets_detection_floor": meets_det,
            }
        )
        # Exact Fraction boundary predicate when observed_fp == 0 (never flipped by IEEE-754 ULP!)
        fails_fpr_bound = (not meets_zero) if fp_obs == 0 else (cp_upper > af)
        if fails_fpr_bound:
            verdict = "refused"
            summary = (
                f"REFUSED: {fp_obs}/{n_obs} negatives give exact Clopper-Pearson "
                f"upper FPR={cp_upper:.3f} > alpha={af:.3f} (exact zero-violation floor n*={n_star}, "
                f"Bretagnolle-Huber detection floor={bh})."
            )
            fix = f"Expand independent unique-parent negative controls to >= {rec_min} (current={n_obs})."
        elif not meets_det:
            verdict = "warning"
            if fp_obs == 0:
                summary = (
                    f"Zero-violation ceiling met ({n_obs} >= n*={n_star}), but below "
                    f"Bretagnolle-Huber detection floor ({bh}); a compliant alpha/2 gate passes n* only "
                    f"{100.0 * float(halved_prob):.1f}% of the time."
                )
            else:
                summary = (
                    f"Clopper-Pearson upper FPR ({cp_upper:.4f}) clears alpha={af:.3f} "
                    f"({fp_obs}/{n_obs} FP), but sample size is below Bretagnolle-Huber detection floor ({bh})."
                )
            fix = f"Increase independent negative controls to >= {rec_min} to stabilize certification power."
        else:
            summary = (
                f"Negative-control pool ({n_obs}, FP={fp_obs}) clears both exact "
                f"n*={n_star} and Bretagnolle-Huber detection floor={bh} (CP upper FPR={cp_upper:.4f})."
            )
            fix = "Negative-control sample size is adequately powered for FPR certification."
    else:
        summary = (
            f"At alpha={af:.3g}, delta={df:.3g}: exact zero-violation n*={n_star}, "
            f"Pinsker={pinsker}, Bretagnolle-Huber={bh} (halved-rate pass prob={100.0 * float(halved_prob):.2f}%)."
        )
        fix = f"Size external negative control panel to >= {rec_min} unique-parent non-binders."

    ref = THEOREM_REGISTRY["certification_samples"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="recommended_min_negatives",
        bound_value=float(rec_min),
        exact_rational=str(Fraction(n_star)),
        summary=summary,
        actionable_fix=fix,
        assumptions=("i.i.d. independent negative controls (distinct parent lineages)",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 2. Cohort FWER & Adaptive Screening Complexity (ThresholdScreening.lean)
# ---------------------------------------------------------------------------


def certify_fwer_draws(
    n_designs: int,
    sigma: float,
    margin: float,
    delta: float = 0.05,
    *,
    observed_draws: int | None = None,
) -> TheoremCertificate:
    """Exact adaptive and simultaneous-FWER draw requirements per design under Gaussian noise ``sigma``."""
    n_des = check_int("n_designs", n_designs, low=1)
    s = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
    m = check_finite_float("margin", margin, low=0.0, strict_low=True)
    d = check_finite_float("delta", delta, low=0.0, high=0.5, strict_low=True, strict_high=True)

    gap = 2.0 * m

    def _sym_kl(eps: float) -> float:
        return (1.0 - 2.0 * eps) * math.log((1.0 - eps) / eps)

    eps_star = -math.expm1(math.log1p(-d) / float(n_des))
    if eps_star <= 0.0 or eps_star >= 0.5:
        raise ValueError(
            f"delta={d!r} and n_designs={n_des} underflowed/overflowed boundary error rate eps*={eps_star!r}."
        )
    coeff = 8.0 * s * s / (gap * gap)
    uncond_arm = coeff * _sym_kl(d)
    fwer_arm_lo = coeff * _sym_kl(eps_star)
    fwer_arm_hi = coeff * math.log(float(n_des) / d)
    fwer_arm_ceil = math.ceil(fwer_arm_hi)
    tight_ratio = math.log(float(n_des) / d) / _sym_kl(eps_star)

    metrics: dict[str, object] = {
        "n_designs": n_des,
        "sigma": s,
        "margin": m,
        "delta": d,
        "unconditional_adaptive_per_arm_lower": round(uncond_arm, 4),
        "fwer_per_arm_lower": round(fwer_arm_lo, 4),
        "fwer_per_arm_sufficient": round(fwer_arm_hi, 4),
        "fwer_per_arm_sufficient_ceil": fwer_arm_ceil,
        "fwer_total_lower": round(fwer_arm_lo * n_des, 2),
        "fwer_total_sufficient": round(fwer_arm_hi * n_des, 2),
        "tightness_ratio": round(tight_ratio, 4),
    }

    verdict: TheoremVerdict = "certified"
    if observed_draws is not None:
        obs_d = check_int("observed_draws", observed_draws, low=1)
        metrics["observed_draws"] = obs_d
        metrics["draw_deficit"] = max(0, fwer_arm_ceil - obs_d)
        if obs_d < math.ceil(fwer_arm_lo):
            verdict = "refused"
            summary = (
                f"REFUSED (FWER draw deficit): observed {obs_d} draw(s) is below the exact "
                f"simultaneous-FWER lower bound ({fwer_arm_lo:.1f}; sufficient={fwer_arm_ceil}) for "
                f"N={n_des} designs at sigma={s:.4f}, margin={m:.4f}, delta={d:.3g}."
            )
            fix = (
                f"Collect >= {fwer_arm_ceil} draws/design (or widen threshold margin >= {2.0 * m:.3f} / "
                "use a lower-variance orthogonal predictor)."
            )
        elif obs_d < fwer_arm_ceil:
            verdict = "warning"
            summary = (
                f"Borderline FWER coverage: observed {obs_d} draws clears the lower bound "
                f"({fwer_arm_lo:.1f}) but is below the exact sufficient count ({fwer_arm_ceil})."
            )
            fix = f"Add {fwer_arm_ceil - obs_d} draw(s) to guarantee simultaneous FWER <= {d:.3g}."
        else:
            summary = (
                f"Observed {obs_d} draws clears exact simultaneous-FWER requirement "
                f"({fwer_arm_ceil}) across N={n_des} designs (margin={m:.4f}, sigma={s:.4f})."
            )
            fix = "Measurement count is FWER-certified for cohort promotion."
    else:
        summary = (
            f"Cohort FWER <= {d:.3g} across N={n_des} designs (sigma={s:.4f}, margin={m:.4f}) "
            f"requires {fwer_arm_lo:.1f}..{fwer_arm_hi:.1f} draws/design (sufficient ceil={fwer_arm_ceil})."
        )
        fix = f"Budget >= {fwer_arm_ceil} confirmation draws per borderline candidate (or reject margin-poor designs early)."

    ref = THEOREM_REGISTRY["cohort_classification_cost"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="fwer_per_arm_sufficient_ceil",
        bound_value=float(fwer_arm_ceil),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=("sub-Gaussian per-draw noise <= sigma", "independent-arm threshold protocol"),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 3. Sharp Ranking Envelopes under TV Overlap (RankingEnvelopes.lean)
# ---------------------------------------------------------------------------


def certify_separability_ceiling(
    pi: float,
    tv_distance: float,
    *,
    observed_roc_auc: float | None = None,
    chi: float = 0.05,
    bedroc_alpha: float = 20.0,
) -> TheoremCertificate:
    """Exact two-sided ROC-AUC, PR-AUC, EF@chi, and BEDROC(alpha) envelopes given ``(pi, TV(P, Q))``."""
    p = check_finite_float("pi", pi, low=0.0, high=1.0, strict_low=True, strict_high=True)
    d = check_finite_float("tv_distance", tv_distance, low=0.0, high=1.0)
    c = check_finite_float("chi", chi, low=0.0, high=1.0, strict_low=True)
    a = check_finite_float("bedroc_alpha", bedroc_alpha, low=0.0, strict_low=True)

    auc_lo = 0.5 * (1.0 + d)
    auc_hi = 0.5 + d - 0.5 * d * d
    pr_lo = p / (1.0 - (1.0 - p) * d)
    if d == 0.0:
        pr_hi = p
    elif d == 1.0:
        pr_hi = 1.0
    elif p * d <= 1e-300:
        pr_hi = d + p * (1.0 - d)
    else:
        pr_hi = d + p * (1.0 - d) + p * (1.0 - p) * d * math.log((1.0 - (1.0 - p) * d) / (p * d))
    ef_hi = min(1.0 / c, 1.0 / p, 1.0 + (1.0 - p) * d / c)

    # Numerically stable BEDROC(alpha) ceiling via -expm1 (avoids 0/0 cancellation as alpha -> 0,
    # where exact limit is ROC-AUC ceiling auc_hi = 0.5 + d - 0.5*d^2!).
    if a < 1e-6:
        bedroc_hi = auc_hi
    else:
        i_max = (-math.expm1(-a * p * d)) / (a * p) + (
            math.exp(-a * p * d) * (-math.expm1(-a * (1.0 - d)))
        ) / a
        i_perf = (-math.expm1(-a * p)) / (a * p)
        i_min = (math.exp(-a * (1.0 - p)) * (-math.expm1(-a * p))) / (a * p)
        denom_b = i_perf - i_min
        bedroc_hi = (
            auc_hi if abs(denom_b) <= 1e-15 else float(np.clip((i_max - i_min) / denom_b, 0.0, 1.0))
        )

    d_frac = to_fraction("tv_distance", tv_distance)
    auc_hi_exact = Fraction(1, 2) + d_frac - d_frac * d_frac / 2

    metrics: dict[str, object] = {
        "pi": p,
        "tv_distance": d,
        "roc_auc_envelope": [round(auc_lo, 5), round(auc_hi, 5)],
        "pr_auc_envelope": [round(pr_lo, 5), round(pr_hi, 5)],
        "ef_ceiling": round(ef_hi, 4),
        "ef_fraction": c,
        "bedroc_ceiling": round(bedroc_hi, 5),
        "bedroc_alpha": a,
    }

    verdict: TheoremVerdict = "certified"
    if observed_roc_auc is not None:
        obs = check_finite_float("observed_roc_auc", observed_roc_auc, low=0.0, high=1.0)
        implied_min_tv = 0.0 if obs <= 0.5 else 1.0 - math.sqrt(max(0.0, 2.0 * (1.0 - obs)))
        exceeds = obs > auc_hi + 1e-12
        metrics["observed_roc_auc"] = obs
        metrics["implied_min_tv_for_observed_auc"] = round(implied_min_tv, 5)
        metrics["exceeds_tv_ceiling"] = exceeds
        if exceeds:
            verdict = "warning"
            summary = (
                f"Synthetic-decoy optimism alert: observed ROC-AUC={obs:.3f} exceeds TV={d:.2f} ceiling "
                f"({auc_hi:.3f}), mathematically implying true separation TV >= {implied_min_tv:.3f}. "
                f"At realistic TV={d:.2f} (pi={p:.3f}), NO monotone recalibration can exceed PR-AUC={pr_hi:.3f}."
            )
            fix = "Validate on real experimental non-binders rather than easy synthetic decoys; audit feature TV(P, Q)."
        else:
            summary = (
                f"Observed ROC-AUC={obs:.3f} is consistent with TV={d:.2f} envelope "
                f"[{auc_lo:.3f}, {auc_hi:.3f}] (PR-AUC ceiling={pr_hi:.3f}, BEDROC ceiling={bedroc_hi:.3f})."
            )
            fix = "Feature separability is within the information-theoretic TV envelope."
    else:
        summary = (
            f"At pi={p:.3f}, TV={d:.2f}: sharp ROC-AUC in [{auc_lo:.3f}, {auc_hi:.3f}], "
            f"PR-AUC in [{pr_lo:.3f}, {pr_hi:.3f}], EF@{100 * c:.0f}% <= {ef_hi:.2f}x, BEDROC({a:g}) <= {bedroc_hi:.3f}."
        )
        fix = "If your target PR-AUC/BEDROC exceeds these ceilings, improve features/predictors — threshold tuning cannot cross this barrier."

    ref = THEOREM_REGISTRY["separability_ceiling"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="pr_auc_upper",
        bound_value=float(pr_hi),
        exact_rational=str(auc_hi_exact),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "population class distributions P (positives), Q (negatives) with TV(P, Q) = tv_distance",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 4. Correlated Portfolio Saturation Bounds (PortfolioBounds.lean)
# ---------------------------------------------------------------------------


def certify_portfolio_correlation(
    p_hit: RationalLike,
    correlation_rho: RationalLike,
    k: int,
    *,
    target_hit_prob: float | None = None,
) -> TheoremCertificate:
    """Exact exchangeable correlated portfolio bounds and infinite-``k`` saturation ceiling."""
    ki = check_int("k", k, low=1)
    pf = check_unit_open("p_hit", p_hit)
    rf = check_unit_closed("correlation_rho", correlation_rho)

    indep = Fraction(1) - (Fraction(1) - pf) ** ki
    denom = pf + rf * (Fraction(1) - pf)
    asym_floor = pf / denom
    lower = asym_floor * (Fraction(1) - (Fraction(1) - pf) ** ki * (Fraction(1) - rf) ** ki)
    upper = Fraction(1) - (Fraction(1) - pf) * (Fraction(1) - pf * (Fraction(1) - rf)) ** (ki - 1)
    overstatement = indep - lower

    metrics: dict[str, object] = {
        "p_hit": float(pf),
        "correlation_rho": float(rf),
        "k": ki,
        "independent_hit_prob": round(float(indep), 6),
        "exchangeable_lower_bound": round(float(lower), 6),
        "exchangeable_upper_bound": round(float(upper), 6),
        "asymptotic_lower_ceiling": round(float(asym_floor), 6),
        "independence_overstatement": round(float(overstatement), 6),
    }

    verdict: TheoremVerdict = "certified"
    if target_hit_prob is not None:
        tgt_f = check_unit_open("target_hit_prob", target_hit_prob)
        tgt = float(tgt_f)
        metrics["target_hit_prob"] = tgt
        if asym_floor < tgt_f:
            verdict = "impossible"
            summary = (
                f"IMPOSSIBLE UNDER CORRELATION rho={float(rf):.2f}: worst-case exchangeable portfolio "
                f"P(>=1 hit) saturates at {100.0 * float(asym_floor):.1f}% EVEN AS k -> infinity "
                f"(below target {100.0 * tgt:.1f}%; naive independence overstates by +{100.0 * float(overstatement):.1f} pp at k={ki})."
            )
            fix = (
                "Stop scaling k within one predictor/generator family! Reduce pairwise correlation rho "
                "by diversifying generators, cross-family validators, and target epitopes."
            )
        elif lower < tgt_f:
            verdict = "warning"
            summary = (
                f"At k={ki}, rho={float(rf):.2f}, worst-case P(>=1 hit)={100.0 * float(lower):.1f}% "
                f"< target {100.0 * tgt:.1f}% (asymptotic ceiling={100.0 * float(asym_floor):.1f}%)."
            )
            fix = "Increase k or lower pairwise correlation rho via diverse scaffolds/predictors."
        else:
            summary = (
                f"Portfolio k={ki} clears target {100.0 * tgt:.1f}% even under worst-case correlation "
                f"rho={float(rf):.2f} (lower bound={100.0 * float(lower):.1f}%)."
            )
            fix = (
                "Portfolio size and decorrelation satisfy the correlated hit-probability guarantee."
            )
    else:
        if float(overstatement) >= 0.20:
            verdict = "warning"
        summary = (
            f"k={ki}, p={float(pf):.2f}, rho={float(rf):.2f}: naive indep={100.0 * float(indep):.1f}% "
            f"vs worst-case lower={100.0 * float(lower):.1f}% (infinite-k ceiling={100.0 * float(asym_floor):.1f}%)."
        )
        fix = (
            "Diversify model families/epitopes to lower rho before synthesizing more clones."
            if float(rf) > 0.25
            else "Correlation is low; portfolio scaling behaves close to independent."
        )

    ref = THEOREM_REGISTRY["correlated_portfolio_bounds"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="asymptotic_lower_ceiling",
        bound_value=float(asym_floor),
        exact_rational=str(asym_floor),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "exchangeable binary outcomes with marginal p_hit and pairwise correlation rho >= 0",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 5. Variational Goodhart Bounds & Echo-Chamber Floor (GoodhartBounds.lean)
# ---------------------------------------------------------------------------


def certify_goodhart_risk(
    proxy_error_std: float,
    *,
    p_base: Sequence[float] | None = None,
    q_selected: Sequence[float] | None = None,
    selection_fraction: float | None = None,
    n_proxies: int = 1,
    proxy_correlation: float = 0.0,
    max_tolerable_drift: float | None = None,
) -> TheoremCertificate:
    """Exact Pearson chi^2 / Kish ESS Goodhart drift ceiling and equicorrelated proxy variance floor.

    Supply either explicit discrete distributions ``(p_base, q_selected)`` OR top-``alpha``
    selection fraction ``selection_fraction`` (where exact conditional top-alpha selection has
    ``chi^2 = (1 - alpha) / alpha`` and ``ESS_rel = alpha``!).
    """
    sig = check_finite_float("proxy_error_std", proxy_error_std, low=0.0)
    n_prox = check_int("n_proxies", n_proxies, low=1)
    rho_p = check_finite_float(
        "proxy_correlation",
        proxy_correlation,
        low=-1.0 / max(n_prox - 1, 1) if n_prox > 1 else -1.0,
        high=1.0,
    )

    if p_base is not None and q_selected is not None:
        if len(p_base) != len(q_selected) or not p_base:
            raise ValueError("p_base and q_selected must be non-empty of equal length.")
        pf = [to_fraction("p_base", x) for x in p_base]
        qf = [to_fraction("q_selected", x) for x in q_selected]
        if any(x <= 0 for x in pf) or any(x < 0 for x in qf):
            raise ValueError("p_base must be strictly positive and q_selected non-negative.")
        sp = sum(pf, Fraction(0))
        sq = sum(qf, Fraction(0))
        if sp <= 0 or sq <= 0:
            raise ValueError("p_base and q_selected must have strictly positive total mass.")
        pf = [x / sp for x in pf]
        qf = [x / sq for x in qf]
        chi2_exact = sum(
            (pi * (qi / pi - 1) ** 2 for qi, pi in zip(qf, pf, strict=True)), Fraction(0)
        )
        ess_exact = Fraction(1) / (Fraction(1) + chi2_exact)
        kl_nats = sum(
            float(qi) * math.log(float(qi / pi)) for qi, pi in zip(qf, pf, strict=True) if qi > 0
        )
    elif selection_fraction is not None:
        sf = check_unit_open("selection_fraction", selection_fraction)
        chi2_exact = (Fraction(1) - sf) / sf
        ess_exact = sf
        kl_nats = -math.log(float(sf))
    else:
        raise ValueError("Provide either (p_base, q_selected) or selection_fraction.")

    # Multi-proxy effective error std under equicorrelated proxies: sigma^2 * (rho + (1 - rho)/k)
    eff_var_factor = max(0.0, rho_p + (1.0 - rho_p) / float(n_proxies))
    echo_floor_factor = max(0.0, rho_p)
    eff_sigma = sig * math.sqrt(eff_var_factor)
    echo_floor_sigma = sig * math.sqrt(echo_floor_factor)

    # Exact Cauchy-Schwarz / chi^2 Goodhart gap bound: |E_q[eps] - E_p[eps]| <= eff_sigma * sqrt(chi^2)
    chi2_f = float(chi2_exact)
    ess_f = float(ess_exact)
    goodhart_ceiling = eff_sigma * math.sqrt(max(0.0, chi2_f))
    echo_floor_drift = echo_floor_sigma * math.sqrt(max(0.0, chi2_f))

    metrics: dict[str, object] = {
        "proxy_error_std": sig,
        "n_proxies": int(n_proxies),
        "proxy_correlation": rho_p,
        "effective_proxy_error_std": round(eff_sigma, 6),
        "echo_chamber_error_floor_std": round(echo_floor_sigma, 6),
        "chi2_divergence": round(chi2_f, 6),
        "kl_divergence_nats": round(kl_nats, 6),
        "kish_relative_ess": round(ess_f, 6),
        "worst_case_goodhart_drift": round(goodhart_ceiling, 6),
        "echo_chamber_drift_floor": round(echo_floor_drift, 6),
    }

    verdict: TheoremVerdict = "certified"
    if max_tolerable_drift is not None:
        mtd = check_finite_float(
            "max_tolerable_drift", max_tolerable_drift, low=0.0, strict_low=True
        )
        metrics["max_tolerable_drift"] = mtd
        if echo_floor_drift > mtd:
            verdict = "impossible"
            summary = (
                f"IMPOSSIBLE (Goodhart echo-chamber floor): even with infinite proxies at correlation "
                f"rho={rho_p:.2f} and ESS_rel={ess_f:.3f}, worst-case Goodhart drift >= {echo_floor_drift:.4f} "
                f"> tolerable {mtd:.4f} (current k={n_proxies}: {goodhart_ceiling:.4f})."
            )
            fix = "Add an orthogonal predictor/physics family (reduce rho) or relax selection pressure (increase ESS_rel)."
        elif goodhart_ceiling > mtd:
            verdict = "refused"
            summary = (
                f"REFUSED (Goodhart risk): selection ESS_rel={ess_f:.3f} (chi^2={chi2_f:.2f}) admits "
                f"worst-case proxy-true drift up to {goodhart_ceiling:.4f} > tolerable {mtd:.4f}."
            )
            fix = "Require orthogonal re-folding / independent verification before accepting proxy-selected mutations."
        else:
            summary = (
                f"Goodhart drift bounded at <= {goodhart_ceiling:.4f} <= {mtd:.4f} "
                f"(ESS_rel={ess_f:.3f}, chi^2={chi2_f:.2f})."
            )
            fix = "Selection pressure and proxy error are within the certified Goodhart envelope."
    else:
        if ess_f < 0.10:
            verdict = "warning"
        summary = (
            f"Selection ESS_rel={ess_f:.3f} (chi^2={chi2_f:.2f}, KL={kl_nats:.2f} nats) admits "
            f"worst-case Goodhart drift <= {goodhart_ceiling:.4f} (echo floor={echo_floor_drift:.4f})."
        )
        fix = (
            "High selection pressure (ESS_rel < 10%): verify top candidates with an orthogonal model family."
            if ess_f < 0.10
            else "Moderate selection pressure; continue monitoring proxy vs orthogonal agreement."
        )

    ref = THEOREM_REGISTRY["variational_goodhart_bounds"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="worst_case_goodhart_drift",
        bound_value=float(goodhart_ceiling),
        exact_rational=str(chi2_exact),
        summary=summary,
        actionable_fix=fix,
        assumptions=("finite proxy-true error variance sigma^2 under baseline p",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 6. Kiefer-Wolfowitz D-Optimal Active Design (ExperimentalDesign.lean)
# ---------------------------------------------------------------------------


def certify_d_optimal_batch(
    features: Sequence[Sequence[float]],
    *,
    batch_k: int | None = None,
    batch_correlation_rho: float | None = None,
    snr_s: float = 4.0,
    tol: float = 1e-8,
    max_iter: int = 3000,
) -> TheoremCertificate:
    """Solve D-optimal design via Titterington-Fedorov updates with exact Kiefer-Wolfowitz duality gap."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"features must be a non-empty 2D matrix (M, d), got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("features must contain only finite numbers.")
    m, d = arr.shape
    if m < d:
        raise ValueError(f"Need at least d={d} candidates to span feature dimension, got M={m}.")
    max_it = check_int("max_iter", max_iter, low=1)
    tol_f = check_finite_float("tol", tol, low=0.0, strict_low=True)
    if batch_k is not None:
        top_k = min(m, check_int("batch_k", batch_k, low=1))
    else:
        top_k = min(m, max(d, 4))

    # Strict full-column-rank check BEFORE optimization (prevents fake certification with negative gap!)
    rank = int(np.linalg.matrix_rank(arr))
    if rank < d:
        raise ValueError(
            f"Feature matrix is rank-deficient (rank={rank} < feature_dim={d}); remove constant or "
            "collinear feature columns before running D-optimal design."
        )

    weights = np.full(m, 1.0 / m, dtype=np.float64)
    gap = math.inf
    log_det = -math.inf
    leverages = np.zeros(m, dtype=np.float64)
    iters = 0
    for it in range(1, max_it + 1):
        iters = it
        info = (arr.T * weights) @ arr
        sign, ld = np.linalg.slogdet(info)
        if sign <= 0.0 or not math.isfinite(float(ld)):
            raise ValueError("Feature matrix became singular during D-optimal optimization.")
        log_det = float(ld)
        inv_info = np.linalg.inv(info)
        leverages = np.einsum("ij,jk,ik->i", arr, inv_info, arr)
        q_max = float(np.max(leverages))
        gap = q_max - float(d)
        if gap <= tol_f:
            break
        weights = weights * np.maximum(leverages / float(d), 1e-15)
        weights /= float(np.sum(weights))
    else:
        # Recompute exact log_det, leverages, and duality gap for the final updated weights
        info = (arr.T * weights) @ arr
        sign, ld = np.linalg.slogdet(info)
        if sign > 0.0 and math.isfinite(float(ld)):
            log_det = float(ld)
            inv_info = np.linalg.inv(info)
            leverages = np.einsum("ij,jk,ik->i", arr, inv_info, arr)
            gap = float(np.max(leverages)) - float(d)

    # Support ranking for concrete discrete batch selection
    ranked_idx = [int(i) for i in np.argsort(-weights)]
    selected = ranked_idx[:top_k]

    metrics: dict[str, object] = {
        "n_candidates": m,
        "feature_dim": d,
        "log_det_info": round(log_det, 6),
        "max_leverage": round(float(np.max(leverages)), 6),
        "kiefer_wolfowitz_duality_gap": round(float(gap), 8),
        "iterations": iters,
        "optimal_weights": [round(float(w), 6) for w in weights],
        "selected_indices": selected,
    }

    if batch_correlation_rho is not None:
        s_val = check_finite_float("snr_s", snr_s, low=0.0, strict_low=True)
        rho = check_finite_float("batch_correlation_rho", batch_correlation_rho, low=0.0, high=1.0)
        alpha = 1.0 + (1.0 - rho) * s_val
        top = 1.0 + (1.0 + (top_k - 1) * rho) * s_val
        mi_corr = 0.5 * ((top_k - 1) * math.log(alpha) + math.log(top))
        eff_k = mi_corr / (0.5 * math.log1p(s_val))
        metrics["effective_independent_batch_size"] = round(eff_k, 4)
        metrics["batch_efficiency_ratio"] = round(eff_k / max(top_k, 1), 4)

    verdict: TheoremVerdict = (
        "certified" if (0.0 <= gap <= max(tol_f * 100.0, 1e-4) or abs(gap) <= 1e-8) else "warning"
    )
    summary = (
        f"D-optimal active design over {m} candidates (d={d}): log det M(w*)={log_det:.4f}, "
        f"Kiefer-Wolfowitz duality gap={gap:.2e} in {iters} iters; top support={selected[:6]}."
    )
    fix = "Allocate next wet-lab DBTL batch proportionally to the certified D-optimal support weights."

    ref = THEOREM_REGISTRY["active_design_optimality"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="kiefer_wolfowitz_duality_gap",
        bound_value=float(gap),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "linearized/kernelized feature map spanning R^d",
            "homoscedastic Gaussian noise",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 7. Distribution-Shift Envelopes & Active Target Anchoring (DistributionShift.lean)
# ---------------------------------------------------------------------------


def certify_distribution_shift(
    p_source: Sequence[float],
    q_target: Sequence[float],
    *,
    loss_range: float = 1.0,
    n_source_samples: int = 100,
    anchor_lambda: float | None = None,
    max_chi2: float = 9.0,
) -> TheoremCertificate:
    """Exact TV risk-shift envelope, Kish covariate-shift ESS, clipped IW threshold, and active anchoring."""
    if len(p_source) != len(q_target) or not p_source:
        raise ValueError("p_source and q_target must be non-empty of equal length.")
    lr = check_finite_float("loss_range", loss_range, low=0.0)
    n_src = check_int("n_source_samples", n_source_samples, low=1)

    pf = [to_fraction("p_source", x) for x in p_source]
    qf = [to_fraction("q_target", x) for x in q_target]
    if any(x < 0 for x in pf) or any(x < 0 for x in qf):
        raise ValueError("Distributions must be non-negative.")
    sp, sq = sum(pf, Fraction(0)), sum(qf, Fraction(0))
    if sp <= 0 or sq <= 0:
        raise ValueError("Distributions must have strictly positive total mass.")
    pf = [x / sp for x in pf]
    qf = [x / sq for x in qf]

    tv_exact = Fraction(1, 2) * sum(
        (abs(px - qx) for px, qx in zip(pf, qf, strict=True)), Fraction(0)
    )
    support_gap = any(px == 0 and qx > 0 for px, qx in zip(pf, qf, strict=True))
    if support_gap:
        chi2_f = math.inf
        kish_ess_factor = 0.0
        m_star = math.inf
        mse_norm = math.inf
        chi2_str = "inf"
    else:
        chi2_exact = sum(
            (px * (qx / px - 1) ** 2 for px, qx in zip(pf, qf, strict=True) if px > 0),
            Fraction(0),
        )
        chi2_f = float(chi2_exact)
        kish_ess_factor = 1.0 / (1.0 + chi2_f)
        m_star = (n_src * (1.0 + chi2_f) ** 2 / 8.0) ** (1.0 / 3.0)
        mse_norm = ((1.0 + chi2_f) ** 2) / (16.0 * m_star * m_star) + m_star / n_src
        chi2_str = str(chi2_exact)

    max_risk_shift = lr * float(tv_exact)
    # Minimal target-domain anchoring fraction lambda guaranteeing chi^2(Q || P_lambda) <= max_chi2:
    # (1 - lam) / lam <= max_chi2  <=>  lam >= 1 / (1 + max_chi2)
    min_anchor_lambda = 1.0 / (
        1.0 + check_finite_float("max_chi2", max_chi2, low=0.0, strict_low=True)
    )

    metrics: dict[str, object] = {
        "tv_distance": round(float(tv_exact), 6),
        "max_risk_shift": round(max_risk_shift, 6),
        "support_mismatch": support_gap,
        "chi2_divergence": None if not math.isfinite(chi2_f) else round(chi2_f, 6),
        "kish_effective_sample_factor": round(kish_ess_factor, 6),
        "effective_n_source": round(n_src * kish_ess_factor, 2),
        "optimal_iw_clip_m": None if not math.isfinite(m_star) else round(m_star, 4),
        "optimal_iw_mse_over_b2": None if not math.isfinite(mse_norm) else round(mse_norm, 6),
        "recommended_min_target_anchor_lambda": round(min_anchor_lambda, 4),
    }

    if anchor_lambda is not None:
        lam_f = check_unit_open("anchor_lambda", anchor_lambda)
        p_lam = [(Fraction(1) - lam_f) * px + lam_f * qx for px, qx in zip(pf, qf, strict=True)]
        anch_chi2 = sum(
            (px * (qx / px - 1) ** 2 for px, qx in zip(p_lam, qf, strict=True) if px > 0),
            Fraction(0),
        )
        anch_cap = (Fraction(1) - lam_f) / lam_f
        metrics["anchored_chi2"] = round(float(anch_chi2), 6)
        metrics["anchored_chi2_universal_cap"] = round(float(anch_cap), 6)

    if support_gap:
        verdict: TheoremVerdict = "refused"
        summary = (
            f"REFUSED (support mismatch): target Q places mass outside source P (TV={float(tv_exact):.3f}, "
            f"chi^2=inf, Kish ESS=0%). Pure source-domain calibration cannot transfer."
        )
        fix = (
            f"Inject >= {100.0 * min_anchor_lambda:.1f}% target-domain anchor labels (lambda >= {min_anchor_lambda:.2f}) "
            f"to cap anchored chi^2 <= {max_chi2:.1f} regardless of source support."
        )
    elif chi2_f > max_chi2:
        verdict = "warning"
        summary = (
            f"Severe covariate shift (TV={float(tv_exact):.3f}, chi^2={chi2_f:.2f}, Kish ESS={100.0 * kish_ess_factor:.1f}%, "
            f"effective N={n_src * kish_ess_factor:.1f}/{n_src})."
        )
        fix = f"Add target-domain anchoring (lambda >= {min_anchor_lambda:.2f}) or clip importance weights at M*={m_star:.2f}."
    else:
        verdict = "certified"
        summary = (
            f"Transfer shift within envelope (TV={float(tv_exact):.3f}, max risk shift <= {max_risk_shift:.4f}, "
            f"chi^2={chi2_f:.2f}, Kish ESS={100.0 * kish_ess_factor:.1f}%)."
        )
        fix = "Source-to-target covariate overlap supports calibrated transfer."

    ref = THEOREM_REGISTRY["distribution_shift_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="kish_effective_sample_factor",
        bound_value=float(kish_ess_factor),
        exact_rational=chi2_str if not support_gap else None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "bounded loss in [0, loss_range]",
            "discrete histogram or importance-weight support",
        ),
        metrics=metrics,
    )
