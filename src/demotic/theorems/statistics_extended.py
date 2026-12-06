"""Extended Lean-4 / Mathlib Statistical & Geometric Obstruction Certifiers (Entries 20–23).

Implements 4 additional kernel-checked theorem families natively in Layer 1:
1. ``certify_conformal_shift`` (``Formal/Stats/ConformalShift.lean``)
2. ``certify_consensus_scoring`` (``Formal/Stats/Consensus.lean``)
3. ``certify_reliability_and_evalue`` (``Formal/Stats/Reliability.lean``)
4. ``certify_pareto_and_procrustes`` (``Formal/Geometry/ParetoRMSD.lean``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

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
# 1. Weighted Conformal Prediction under Covariate Shift (ConformalShift.lean)
# ---------------------------------------------------------------------------


def certify_conformal_shift(
    weights: Sequence[RationalLike],
    *,
    scores: Sequence[RationalLike] | None = None,
    alpha: RationalLike = "0.10",
    true_weights: Sequence[RationalLike] | None = None,
) -> TheoremCertificate:
    """Exact rational WCP coverage sandwich, Kish-ESS triviality-mass barrier, and misspecification floors."""
    if not weights:
        raise ValueError("weights must be non-empty.")
    a_f = check_unit_open("alpha", alpha)
    w_raw = [to_fraction(f"weights[{i}]", w) for i, w in enumerate(weights)]
    if any(w <= 0 for w in w_raw):
        raise ValueError("All importance weights must be strictly positive.")
    w_sum = sum(w_raw, Fraction(0))
    probs = [w / w_sum for w in w_raw]
    m = len(probs)

    p_max = max(probs)
    sum_sq = sum((p * p for p in probs), Fraction(0))
    neff = Fraction(1, 1) / sum_sq
    chi2_unif = Fraction(m) * sum(((p - Fraction(1, m)) ** 2 for p in probs), Fraction(0))
    triv_mass = sum((p for p in probs if p > a_f), Fraction(0))
    triv_floor = (
        (Fraction(1) - a_f * neff) / ((Fraction(1) - a_f) * neff)
        if neff < Fraction(1, 1) / a_f
        else Fraction(0)
    )
    stability_threshold = Fraction(1, 1) / (a_f * a_f)

    metrics: dict[str, object] = {
        "n_calibration": m,
        "alpha": float(a_f),
        "target_coverage": float(Fraction(1) - a_f),
        "p_max": round(float(p_max), 6),
        "kish_ess": round(float(neff), 4),
        "chi2_from_uniform": round(float(chi2_unif), 6),
        "trivial_mass": round(float(triv_mass), 6),
        "trivial_mass_lower_bound": round(float(triv_floor), 6),
        "ess_triviality_floor": round(float(Fraction(1, 1) / a_f), 4),
        "ess_stability_threshold_inv_alpha_sq": round(float(stability_threshold), 4),
    }

    if scores is not None:
        if len(scores) != m:
            raise ValueError("scores must have the same length as weights.")
        sc_f = [to_fraction(f"scores[{i}]", s) for i, s in enumerate(scores)]
        target_cdf = Fraction(1) - a_f
        tstar = max(sc_f)
        for cand in sorted(set(sc_f)):
            cdf = sum((p for p, s in zip(probs, sc_f, strict=True) if s <= cand), Fraction(0))
            if cdf >= target_cdf:
                tstar = cand
                break
        cov = sum((p for p, s in zip(probs, sc_f, strict=True) if s <= tstar), Fraction(0))
        metrics["wcp_quantile"] = round(float(tstar), 6)
        metrics["exact_coverage"] = round(float(cov), 6)

        if true_weights is not None:
            if len(true_weights) != m:
                raise ValueError("true_weights must match weights length.")
            tw_raw = [to_fraction(f"true_weights[{i}]", w) for i, w in enumerate(true_weights)]
            if any(w < 0 for w in tw_raw) or sum(tw_raw, Fraction(0)) <= 0:
                raise ValueError("true_weights must be non-negative with positive sum.")
            tw_sum = sum(tw_raw, Fraction(0))
            p_true = [w / tw_sum for w in tw_raw]
            true_cov = sum(
                (pt for pt, s in zip(p_true, sc_f, strict=True) if s <= tstar), Fraction(0)
            )
            tv = sum((abs(pt - ph) for pt, ph in zip(p_true, probs, strict=True)), Fraction(0)) / 2
            kl = sum(
                float(pt) * math.log(float(pt / ph))
                for pt, ph in zip(p_true, probs, strict=True)
                if pt > 0
            )
            metrics.update(
                {
                    "true_coverage_under_misspec": round(float(true_cov), 6),
                    "weight_tv_distance": round(float(tv), 6),
                    "tv_coverage_floor": round(float(Fraction(1) - a_f - tv), 6),
                    "pinsker_coverage_floor": round(
                        float(Fraction(1) - a_f) - math.sqrt(max(0.0, kl) / 2.0), 6
                    ),
                    "bh_coverage_floor": round(
                        float(Fraction(1) - a_f) - math.sqrt(max(0.0, 1.0 - math.exp(-kl))), 6
                    ),
                }
            )

    exact_rat = f"{neff.numerator}/{neff.denominator}"
    if neff < Fraction(1, 1) / a_f:
        verdict: TheoremVerdict = "impossible"
        summary = (
            f"CONFORMAL TRIVIALITY COLLAPSE: Kish ESS={float(neff):.2f} < 1/alpha={float(Fraction(1) / a_f):.1f} "
            f"(chi^2={float(chi2_unif):.2f}); >= {100.0 * float(triv_floor):.1f}% of test mass is forced into "
            "vacuous infinite prediction sets."
        )
        fix = (
            "Anchor the calibration set with target-domain controls or clip importance weights before "
            "using conformal pre-filtering under this covariate shift."
        )
    elif p_max > a_f:
        verdict = "refused"
        summary = (
            f"REFUSED: max importance weight p_max={float(p_max):.4f} > alpha={float(a_f):.4f} "
            f"(trivial mass={100.0 * float(triv_mass):.1f}%, Kish ESS={float(neff):.2f})."
        )
        fix = "Collect additional target-domain calibration examples or reduce shift severity."
    elif neff < stability_threshold:
        verdict = "warning"
        summary = (
            f"Moderate covariate shift: Kish ESS={float(neff):.2f} clears 1/alpha={float(Fraction(1) / a_f):.1f} "
            f"but sits below 1/alpha^2={float(stability_threshold):.1f} stability threshold."
        )
        fix = "Monitor conformal set sizes and add target-domain anchors if shift increases."
    else:
        verdict = "certified"
        summary = (
            f"Weighted conformal prediction certified: Kish ESS={float(neff):.2f} >= 1/alpha^2={float(stability_threshold):.1f}, "
            f"zero trivial mass (chi^2={float(chi2_unif):.3f})."
        )
        fix = (
            "Importance-weighted conformal coverage guarantee is non-trivial and well-conditioned."
        )

    ref = THEOREM_REGISTRY["conformal_shift_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="kish_ess",
        bound_value=float(neff),
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Weighted exchangeability under covariate shift",
            "Exact rational Kish ESS & WCP quantile",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 2. Probabilistic Consensus Scoring & Log-Odds Ambiguity (Consensus.lean)
# ---------------------------------------------------------------------------


def certify_consensus_scoring(
    member_probabilities: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    source_prior: float | None = None,
    target_prior: float | None = None,
    max_chernoff_disagreement: float = 0.25,
) -> TheoremCertificate:
    """Exact Chernoff log-pool disagreement, weighted JSD vs H(w) ceiling, Jeffreys symmetry & prior shift."""
    if not member_probabilities:
        raise ValueError("member_probabilities must be non-empty.")
    m = len(member_probabilities)
    ps = [
        min(max(check_finite_float(f"p[{i}]", p, low=0.0, high=1.0), 1e-6), 1.0 - 1e-6)
        for i, p in enumerate(member_probabilities)
    ]
    if weights is None:
        ws = [1.0 / m] * m
    else:
        if len(weights) != m:
            raise ValueError("weights must match member_probabilities length.")
        w_raw = [
            check_finite_float(f"w[{i}]", w, low=0.0, strict_low=True)
            for i, w in enumerate(weights)
        ]
        w_sum = sum(w_raw)
        ws = [w / w_sum for w in w_raw]
    max_cd = check_finite_float(
        "max_chernoff_disagreement", max_chernoff_disagreement, low=0.0, strict_low=True
    )

    # Bernoulli distributions [(p_m, 1 - p_m)]
    p_lin_1 = sum(w * p for w, p in zip(ws, ps, strict=True))
    g1 = math.prod(p**w for w, p in zip(ws, ps, strict=True))
    g0 = math.prod((1.0 - p) ** w for w, p in zip(ws, ps, strict=True))
    z_w = g1 + g0
    c_w = -math.log(max(z_w, 1e-15))
    p_log_1 = g1 / z_w
    p_log_0 = g0 / z_w

    def _kl2(a1: float, b1: float) -> float:
        a0, b0 = 1.0 - a1, 1.0 - b1
        return a1 * math.log(a1 / b1) + a0 * math.log(a0 / b0)

    jsd_w = sum(w * _kl2(p, p_lin_1) for w, p in zip(ws, ps, strict=True))
    h_w = -sum(w * math.log(w) for w in ws if w > 0.0)
    jeffreys = _kl2(p_log_1, p_lin_1) + _kl2(p_lin_1, p_log_1)

    # Exact Krogh-Vedelsby Brier ambiguity among members (2 * Var_w(p))
    brier_ambiguity = 2.0 * sum(w * ((p - p_lin_1) ** 2) for w, p in zip(ws, ps, strict=True))

    recal_log: float | None = None
    if source_prior is not None and target_prior is not None:
        pi0 = check_finite_float(
            "source_prior", source_prior, low=0.0, high=1.0, strict_low=True, strict_high=True
        )
        pi1 = check_finite_float(
            "target_prior", target_prior, low=0.0, high=1.0, strict_low=True, strict_high=True
        )
        logit0 = math.log(p_log_1 / p_log_0)
        shift = math.log((pi1 * (1.0 - pi0)) / (pi0 * (1.0 - pi1)))
        recal_log = 1.0 / (1.0 + math.exp(-(logit0 + shift)))

    metrics: dict[str, object] = {
        "n_predictors": m,
        "p_linear_pool": round(p_lin_1, 6),
        "p_log_odds_pool": round(p_log_1, 6),
        "chernoff_affinity": round(z_w, 6),
        "chernoff_disagreement": round(c_w, 6),
        "weighted_jsd": round(jsd_w, 6),
        "weight_entropy_ceiling": round(h_w, 6),
        "jeffreys_lin_vs_log": round(jeffreys, 6),
        "brier_ambiguity_bonus": round(brier_ambiguity, 6),
        "prior_recalibrated_log_pool": None if recal_log is None else round(recal_log, 6),
    }

    if m < 2:
        verdict: TheoremVerdict = "warning"
        summary = "Single-predictor consensus has zero Chernoff diversity bonus; add an independent model family."
        fix = "Evaluate at least 2 independent predictor families (e.g. Boltz-2 + AF2-Multimer / Chai-1)."
    elif c_w > max_cd:
        verdict = "refused"
        summary = (
            f"SEVERE PREDICTOR CONFLICT: Chernoff disagreement C_w={c_w:.4f} > {max_cd:.2f} "
            f"(P_log={p_log_1:.3f}, P_lin={p_lin_1:.3f}, JSD={jsd_w:.4f}/{h_w:.4f}, Jeffreys={jeffreys:.4f})."
        )
        fix = "Inspect individual predicted binding modes for alternate poses or target fold collapse before ranking."
    elif c_w > 0.5 * max_cd:
        verdict = "warning"
        summary = (
            f"Moderate predictor disagreement: Chernoff C_w={c_w:.4f} (P_log={p_log_1:.3f}, "
            f"P_lin={p_lin_1:.3f}, Jeffreys={jeffreys:.4f})."
        )
        fix = "Prefer log-odds consensus with prior recalibration and check pose RMSD agreement across families."
    else:
        verdict = "certified"
        summary = (
            f"Calibrated log-odds consensus certified across {m} predictors: P_log={p_log_1:.3f} "
            f"(Chernoff C_w={c_w:.4f}, JSD={jsd_w:.4f} <= H(w)={h_w:.4f})."
        )
        fix = "Cross-predictor posterior probabilities agree cleanly; safe for downstream ranking."

    ref = THEOREM_REGISTRY["consensus_scoring_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="chernoff_disagreement",
        bound_value=float(c_w),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Strictly positive calibrated Bernoulli posteriors",
            "Proper logarithmic / Brier scoring rules",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 3. Assay Reliability Attenuation & Anytime-Valid E-Value Barriers
# ---------------------------------------------------------------------------


def certify_reliability_and_evalue(
    *,
    single_draw_icc: RationalLike | None = None,
    target_reliability: RationalLike = "0.90",
    observed_replicates: int | None = None,
    observed_model_r2: float | None = None,
    e_values: Sequence[float] | None = None,
    e_values_are_conditional_increments: bool = False,
    alpha: RationalLike = "0.05",
    n_peeks: int | None = None,
) -> TheoremCertificate:
    """Exact rational Spearman-Brown replicates, assay R^2 attenuation ceiling & Ville anytime e-value bound."""
    if single_draw_icc is None and e_values is None:
        raise ValueError("certify_reliability_and_evalue requires single_draw_icc and/or e_values.")

    a_f = check_unit_open("alpha", alpha)
    metrics: dict[str, object] = {"alpha": float(a_f)}
    verdict: TheoremVerdict = "certified"
    exact_rat: str | None = None
    headline_metric = "min_replicates_k"
    bound_val = 1.0
    issues: list[str] = []

    if single_draw_icc is not None:
        rho_f = to_fraction("single_draw_icc", single_draw_icc)
        tgt_f = check_unit_open("target_reliability", target_reliability)
        if rho_f <= 0 or rho_f >= 1:
            if rho_f <= 0:
                verdict = "impossible"
                issues.append(
                    f"Single-draw ICC={float(rho_f):.4f} <= 0: pure noise cannot be rescued by replicates."
                )
                metrics["single_draw_icc"] = float(rho_f)
                metrics["min_replicates_k"] = None
            else:
                metrics["single_draw_icc"] = 1.0
                metrics["min_replicates_k"] = 1
                metrics["r2_attenuation_ceiling"] = 1.0
        else:
            # Exact rational ceiling: ceil(target * (1 - rho) / (rho * (1 - target)))
            thresh = (tgt_f * (1 - rho_f)) / (rho_f * (1 - tgt_f))
            k_star = max(1, (thresh.numerator + thresh.denominator - 1) // thresh.denominator)
            icc_k_star = (k_star * rho_f) / (1 + (k_star - 1) * rho_f)
            exact_rat = f"{icc_k_star.numerator}/{icc_k_star.denominator}"
            headline_metric = "min_replicates_k"
            bound_val = float(k_star)
            metrics.update(
                {
                    "single_draw_icc": round(float(rho_f), 6),
                    "target_reliability": round(float(tgt_f), 6),
                    "min_replicates_k": k_star,
                    "achieved_icc_at_k_star": round(float(icc_k_star), 6),
                    "r2_attenuation_ceiling": round(float(rho_f), 6),
                }
            )
            if observed_replicates is not None:
                k_obs = check_int("observed_replicates", observed_replicates, low=1)
                icc_obs = (k_obs * rho_f) / (1 + (k_obs - 1) * rho_f)
                metrics["observed_replicates"] = k_obs
                metrics["observed_icc_1_k"] = round(float(icc_obs), 6)
                metrics["r2_attenuation_ceiling_at_k_obs"] = round(float(icc_obs), 6)
                if k_obs < k_star:
                    verdict = "refused"
                    issues.append(
                        f"UNDER-REPLICATED: {k_obs} draw(s) yield ICC(1,{k_obs})={float(icc_obs):.3f} "
                        f"< target {float(tgt_f):.2f} (exact Spearman-Brown requires k >= {k_star})."
                    )
                if observed_model_r2 is not None:
                    r2_o = check_finite_float(
                        "observed_model_r2", observed_model_r2, low=0.0, high=1.0
                    )
                    metrics["observed_model_r2"] = r2_o
                    metrics["deattenuated_r2_estimate"] = round(min(1.0, r2_o / float(icc_obs)), 6)
                    if r2_o > float(icc_obs) + 1e-6:
                        verdict = "warning"
                        issues.append(
                            f"Observed R^2={r2_o:.3f} exceeds assay reliability ceiling {float(icc_obs):.3f} "
                            "(check for data leakage or overfit noise)."
                        )
            elif observed_model_r2 is not None:
                r2_o = check_finite_float("observed_model_r2", observed_model_r2, low=0.0, high=1.0)
                metrics["observed_model_r2"] = r2_o
                if r2_o > float(rho_f) + 1e-6:
                    verdict = "warning"
                    issues.append(
                        f"Observed R^2={r2_o:.3f} exceeds single-replicate reliability ceiling {float(rho_f):.3f} "
                        "(check for leakage)."
                    )

    if e_values is not None:
        if not e_values:
            raise ValueError("e_values must be non-empty when provided.")
        evs = [check_finite_float(f"e_values[{i}]", e, low=0.0) for i, e in enumerate(e_values)]
        if not isinstance(e_values_are_conditional_increments, bool):
            raise TypeError("e_values_are_conditional_increments must be a bool.")
        ville_thr = float(Fraction(1, 1) / a_f)
        if e_values_are_conditional_increments or len(evs) == 1:
            # Cumulative e-process M_t = prod_{s<=t} E_s (ONLY valid when E_{H0}[E_s | F_{s-1}] <= 1!)
            m_proc: list[float] = []
            running = 1.0
            for e in evs:
                running *= e
                m_proc.append(running)
            max_m = max(m_proc)
            final_m = m_proc[-1]
            comb_mode = "conditional_product_martingale"
        else:
            # Non-conditional / dependent e-values MUST NOT be multiplied (would destroy Ville validity!).
            # By Formal/Stats/AnytimeEValue.lean (`evalue_markov_and_mixture`), their arithmetic mean is
            # a valid e-value under arbitrary unknown dependence.
            mean_e = float(sum(evs) / len(evs))
            max_m = mean_e
            final_m = mean_e
            comb_mode = "arbitrary_dependence_mixture_mean"
        anytime_reject = max_m >= ville_thr
        if single_draw_icc is None:
            headline_metric = "max_e_process"
            bound_val = float(max_m)
        metrics.update(
            {
                "n_sequential_steps": len(evs),
                "combination_mode": comb_mode,
                "e_values_are_conditional_increments": e_values_are_conditional_increments,
                "final_e_process": round(final_m, 6),
                "max_e_process": round(max_m, 6),
                "ville_rejection_threshold": round(ville_thr, 4),
                "anytime_valid_reject": anytime_reject,
                "anytime_valid_p_value": round(min(1.0, 1.0 / max(max_m, 1e-12)), 6),
            }
        )
        if n_peeks is not None:
            npk = check_int("n_peeks", n_peeks, low=1)
            naive_inflated = 1.0 - (1.0 - float(a_f)) ** npk
            metrics["naive_fixed_p_peeking_fwer"] = round(naive_inflated, 6)
        if not anytime_reject and verdict == "certified":
            verdict = "warning"
            issues.append(
                f"Anytime-valid e-value ({comb_mode})={max_m:.3f} has not yet crossed Ville threshold 1/alpha={ville_thr:.1f}."
            )

    if verdict == "certified":
        summary = (
            f"Reliability & anytime-valid evidence certified ({headline_metric}={bound_val:.4g})."
        )
        fix = (
            "Measurement reliability and sequential stopping evidence satisfy exact Lean-4 bounds."
        )
    else:
        summary = " ".join(issues)
        fix = "Increase replicate draws to meet exact Spearman-Brown k* or continue collecting cohorts until M_t >= 1/alpha."

    ref = THEOREM_REGISTRY["reliability_attenuation_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline_metric,
        bound_value=bound_val,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "One-way random-effects ICC(1,1) model",
            "Nonnegative e-process supermartingale under H0 (Ville)",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 4. Pareto Scalarization Completeness & dRMSD-Procrustes Geometry
# ---------------------------------------------------------------------------


def certify_pareto_and_procrustes(
    *,
    pareto_front_2d: Sequence[tuple[RationalLike, RationalLike]] | None = None,
    reference_point_2d: tuple[RationalLike, RationalLike] | None = None,
    directions: tuple[Literal["minimize", "maximize"], Literal["minimize", "maximize"]] = (
        "minimize",
        "minimize",
    ),
    observed_drmsd_A: float | None = None,
    observed_rmsd_A: float | None = None,
    n_atoms: int | None = None,
) -> TheoremCertificate:
    """Certify 2D Pareto hypervolume, linear-scalarization blindness (non-convexity) & dRMSD/RMSD geometry."""
    if pareto_front_2d is None and observed_drmsd_A is None:
        raise ValueError(
            "certify_pareto_and_procrustes requires pareto_front_2d and/or observed_drmsd_A+observed_rmsd_A."
        )
    if len(directions) != 2 or any(d not in ("minimize", "maximize") for d in directions):
        raise ValueError(
            f"directions must be a 2-tuple of 'minimize' or 'maximize', got {directions!r}."
        )

    metrics: dict[str, object] = {}
    verdict: TheoremVerdict = "certified"
    exact_rat: str | None = None
    headline_metric = "pareto_hypervolume_2d"
    bound_val = 0.0
    issues: list[str] = []

    if pareto_front_2d is not None:
        if not pareto_front_2d:
            raise ValueError("pareto_front_2d must be non-empty.")
        sx = Fraction(-1) if directions[0] == "maximize" else Fraction(1)
        sy = Fraction(-1) if directions[1] == "maximize" else Fraction(1)
        raw_pts = [(sx * to_fraction("x", a), sy * to_fraction("y", b)) for a, b in pareto_front_2d]
        # Extract strict non-dominated front in canonical minimization coordinates
        pts_sorted = sorted(set(raw_pts))
        front: list[tuple[Fraction, Fraction]] = []
        best_y: Fraction | None = None
        for a, b in pts_sorted:
            if best_y is None or b < best_y:
                front.append((a, b))
                best_y = b

        # Detect non-convex Pareto points (blind to ALL positive linear scalarizations!)
        # A point P_j is strictly above the chord between P_i and P_k (i < j < k) iff
        # cross((P_k - P_i), (P_j - P_i)) > 0 -> unreachable by any linear weights (w1, w2) > 0!
        blind_indices: list[int] = []
        for j in range(1, len(front) - 1):
            aj, bj = front[j]
            is_blind = False
            for i in range(j):
                ai, bi = front[i]
                for k in range(j + 1, len(front)):
                    ak, bk = front[k]
                    # Chord height at aj: bi + (bk - bi) * (aj - ai) / (ak - ai)
                    if (bj - bi) * (ak - ai) > (bk - bi) * (aj - ai):
                        is_blind = True
                        break
                if is_blind:
                    break
            if is_blind:
                blind_indices.append(j)

        if reference_point_2d is not None:
            r1 = sx * to_fraction("ref_x", reference_point_2d[0])
            r2 = sy * to_fraction("ref_y", reference_point_2d[1])
            if any(not (a < r1 and b < r2) for a, b in front):
                raise ValueError(
                    f"All Pareto front points must strictly dominate reference_point_2d under directions={directions}."
                )
            hv = Fraction(0)
            for i, (ai, bi) in enumerate(front):
                next_x = front[i + 1][0] if i + 1 < len(front) else r1
                hv += (next_x - ai) * (r2 - bi)
            exact_rat = f"{hv.numerator}/{hv.denominator}"
            bound_val = float(hv)
            metrics["pareto_hypervolume_2d"] = round(float(hv), 6)
            metrics["directions"] = list(directions)
        else:
            bound_val = float(len(blind_indices))
            headline_metric = "n_linearly_unreachable_pareto_points"

        # Compute exact Chebychev utopia and recovery weights for any blind point
        utopia_x = min(a for a, _ in front) - Fraction(1, 100)
        utopia_y = min(b for _, b in front) - Fraction(1, 100)
        cheb_example: list[float] | None = None
        if blind_indices:
            bx, by = front[blind_indices[0]]
            w1 = Fraction(1, 1) / (bx - utopia_x)
            w2 = Fraction(1, 1) / (by - utopia_y)
            cheb_example = [round(float(w1 / (w1 + w2)), 4), round(float(w2 / (w1 + w2)), 4)]
            verdict = "warning"
            issues.append(
                f"{len(blind_indices)}/{len(front)} Pareto-optimal design(s) lie in a non-convex indentation and are "
                "MATHEMATICALLY UNREACHABLE by any positive linear-weight scalarization (use NSGA-II or augmented Chebychev)."
            )

        metrics.update(
            {
                "n_pareto_front": len(front),
                "n_linearly_unreachable": len(blind_indices),
                "linearly_unreachable_indices": blind_indices,
                "chebychev_recovery_weights_example": cheb_example,
            }
        )

    if observed_drmsd_A is not None:
        if observed_rmsd_A is None:
            raise ValueError(
                "dRMSD-vs-RMSD envelope check requires both observed_drmsd_A and observed_rmsd_A."
            )
        drmsd = check_finite_float("observed_drmsd_A", observed_drmsd_A, low=0.0)
        rmsd = check_finite_float("observed_rmsd_A", observed_rmsd_A, low=0.0)
        if n_atoms is not None:
            na = check_int("n_atoms", n_atoms, low=2)
            factor = math.sqrt(2.0 * na / (na - 1.0))
        else:
            factor = math.sqrt(2.0)
        max_drmsd = factor * rmsd
        if pareto_front_2d is None:
            headline_metric = "drmsd_upper_envelope_A"
            bound_val = float(max_drmsd)
        metrics.update(
            {
                "observed_drmsd_A": round(drmsd, 4),
                "observed_rmsd_A": round(rmsd, 4),
                "drmsd_upper_envelope_A": round(max_drmsd, 4),
                "chiral_mirror_blindness_warning": bool(drmsd < 0.10 and rmsd > 1.0),
            }
        )
        if drmsd > max_drmsd + 1e-6:
            verdict = "impossible"
            issues.append(
                f"IMPOSSIBLE geometry: dRMSD={drmsd:.3f} A exceeds sharp Procrustes ceiling "
                f"{factor:.4f}*RMSD={max_drmsd:.3f} A (mismatched atom ordering or coordinate bug)."
            )
        elif drmsd < 0.10 and rmsd > 1.0:
            if verdict == "certified":
                verdict = "warning"
            issues.append(
                f"CHIRAL MIRROR BLINDNESS: dRMSD={drmsd:.3f} A ~ 0 while SO(3)-RMSD={rmsd:.3f} A > 1.0 A "
                "(distance-only losses are blind to mirror-image/D-amino-acid inversions!)."
            )

    if verdict == "certified":
        summary = f"Pareto & Procrustes geometry certified ({headline_metric}={bound_val:.4g})."
        fix = "Pareto front and structural alignment metrics satisfy exact geometric bounds."
    else:
        summary = " ".join(issues)
        fix = "Use NSGA-II / augmented Chebychev scalarization for non-convex trade-offs and SO(3) Kabsch RMSD for chirality."

    ref = THEOREM_REGISTRY["pareto_procrustes_geometry"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline_metric,
        bound_value=bound_val,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Minimization orientation on 2D Pareto front",
            "Euclidean pairwise distance / SO(3) Procrustes metric",
        ),
        metrics=metrics,
    )
