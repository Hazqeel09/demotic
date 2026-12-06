"""Extended Statistical Metrology, Info-Thermo & ML Lean-4 Certifiers (`demotic.theorems.metrology_v15`, Layer 1).

Exact rational (`fractions.Fraction`) and verified numerical oracles mirroring the 8 new
metrology/ML/info-thermo Lean 4 (v4.34.1) / Mathlib formalizations from ``Hazqeel09/solved`` (commit ``fd7aec0``):
1. ``certify_noise_scaling`` (`Formal/Stats/NoiseScaling.lean`)
2. ``certify_crn_variance`` (`Formal/Stats/CRNVariance.lean`)
3. ``certify_anytime_lockstep`` (`Formal/Physics/AnytimeLockstep.lean`)
4. ``certify_shrinkage_estimation`` (`Formal/Stats/LedoitWolf.lean`)
5. ``certify_minimax_indistinguishability`` (`Formal/Stats/FanoLeCam.lean`, `ChernoffStein.lean`)
6. ``certify_markov_mixing`` (`Formal/Stats/MarkovMixing.lean`)
7. ``certify_info_thermo`` (`Formal/Physics/InfoThermo.lean`)
8. ``certify_contrastive_and_quantum`` (`Formal/Stats/ContrastiveInfo.lean`, `Formal/Physics/QuantumBounds.lean`)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from .base import (
    THEOREM_REGISTRY,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    check_finite_float,
    check_int,
    to_fraction,
)


def certify_noise_scaling(
    *,
    n_samples: int,
    noise_sigma_sq: RationalLike,
    df_small: RationalLike,
    df_large: RationalLike,
    observed_gain: RationalLike | None = None,
    singular_vals: Sequence[RationalLike] | None = None,
    ridge_lam: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify exact 3-axis noise-overfit delta sigma^2*(df2 - df1)/N, ridge effective DoF, and Mallows Cp."""
    n = check_int("n_samples", n_samples, low=1)
    s2 = to_fraction("noise_sigma_sq", noise_sigma_sq)
    d1 = to_fraction("df_small", df_small)
    d2 = to_fraction("df_large", df_large)
    if s2 <= 0 or d1 < 0 or d2 <= d1:
        raise ValueError("require noise_sigma_sq > 0, df_small >= 0, and df_large > df_small.")

    overfit_risk = s2 * (d2 - d1) / Fraction(n, 1)
    metrics: dict[str, object] = {
        "n_samples": n,
        "noise_sigma_sq": float(s2),
        "df_small": float(d1),
        "df_large": float(d2),
        "excess_noise_overfit_delta": float(overfit_risk),
        "excess_noise_overfit_exact": str(overfit_risk),
    }

    if singular_vals is not None and ridge_lam is not None:
        lam = to_fraction("ridge_lam", ridge_lam)
        if lam <= 0:
            raise ValueError("ridge_lam must be > 0.")
        sv = [to_fraction("singular_val", v) for v in singular_vals]
        eff_df = sum(((s * s) / (s * s + lam) for s in sv), Fraction(0))
        metrics["ridge_effective_df"] = float(eff_df)
        metrics["ridge_effective_df_exact"] = str(eff_df)

    if observed_gain is not None:
        gain = to_fraction("observed_gain", observed_gain)
        metrics["observed_gain"] = float(gain)
        if gain <= overfit_risk:
            verdict: TheoremVerdict = "obstruction"
            summary = (
                f"Data-starved capacity growth: observed gain={float(gain):.5f} <= exact noise-overfit "
                f"penalty sigma^2*(df2-df1)/N={float(overfit_risk):.5f} at N={n}."
            )
            fix = "Keep the smaller analytic/linear readout head; add an uncorrelated information stream or more samples before scaling parameters."
        else:
            verdict = "certified"
            summary = (
                f"Capacity expansion justified: observed gain={float(gain):.5f} clears noise-overfit "
                f"wall {float(overfit_risk):.5f} at N={n}."
            )
            fix = "Wider head clears the Mallows/noise-scaling wall."
    elif float(d2) > 0.5 * float(n):
        verdict = "warning"
        summary = (
            f"High df/N ratio ({float(d2):.1f}/{n}): widening model incurs exact noise risk "
            f"{float(overfit_risk):.5f}."
        )
        fix = "Prefer regularized/smaller head until sample size N grows or noise sigma^2 drops."
    else:
        verdict = "certified"
        summary = f"Noise-scaling overfit delta={float(overfit_risk):.5f} at N={n} (df {float(d1):.1f}->{float(d2):.1f})."
        fix = "Readout parameter count is well-supported by N."

    ref = THEOREM_REGISTRY["noise_scaling_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="excess_noise_overfit_delta",
        bound_value=float(overfit_risk),
        exact_rational=str(overfit_risk),
        summary=summary,
        actionable_fix=fix,
        assumptions=("Linear/ridge regression noise-variance scaling on finite sample size N",),
        metrics=metrics,
    )


def certify_crn_variance(
    *,
    sigma_x: RationalLike,
    sigma_y: RationalLike,
    paired_corr_rho: RationalLike,
) -> TheoremCertificate:
    """Certify Common Random Numbers paired-difference variance reduction and variance ratio."""
    sx = to_fraction("sigma_x", sigma_x)
    sy = to_fraction("sigma_y", sigma_y)
    rho = to_fraction("paired_corr_rho", paired_corr_rho)
    if sx <= 0 or sy <= 0 or rho < -1 or rho > 1:
        raise ValueError("require sigma_x > 0, sigma_y > 0, and paired_corr_rho in [-1, 1].")

    v_ind = sx * sx + sy * sy
    v_crn = v_ind - Fraction(2, 1) * rho * sx * sy
    ratio = v_crn / v_ind
    savings = Fraction(1, 1) - ratio

    if rho <= 0:
        verdict: TheoremVerdict = "warning"
        summary = (
            f"No CRN variance reduction (rho={float(rho):.3f} <= 0): paired var={float(v_crn):.5f} "
            f">= independent var={float(v_ind):.5f}."
        )
        fix = "Ensure candidate and baseline share identical panel cases, seeds, and MSA inputs for true paired CRN."
    else:
        verdict = "certified"
        summary = (
            f"CRN paired evaluation certified: rho={float(rho):.3f} cuts comparison variance by "
            f"{100.0 * float(savings):.1f}% (V_crn={float(v_crn):.5f} vs V_ind={float(v_ind):.5f})."
        )
        fix = "Maintain paired seed/case locking for maximum statistical power."

    ref = THEOREM_REGISTRY["crn_variance_reduction"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="crn_variance_ratio",
        bound_value=float(ratio),
        exact_rational=str(ratio),
        summary=summary,
        actionable_fix=fix,
        assumptions=("Matched paired observations (X_i, Y_i) on identical cases/seeds",),
        metrics={
            "v_independent": float(v_ind),
            "v_crn": float(v_crn),
            "crn_variance_ratio": float(ratio),
            "variance_reduction_fraction": float(savings),
            "paired_corr_rho": float(rho),
        },
    )


def certify_anytime_lockstep(
    *,
    q_max: float,
    decay_lambda: float,
    delay_cost_L: float,
    elapsed_time: float | None = None,
    tick_delta: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify optimal anytime stopping time t* = ln(lambda*Q_max/L)/lambda and lockstep grid snapping."""
    qm = check_finite_float("q_max", q_max, low=1e-9)
    lam = check_finite_float("decay_lambda", decay_lambda, low=1e-9)
    cost = check_finite_float("delay_cost_L", delay_cost_L, low=1e-9)

    if lam * qm <= cost:
        t_star, u_star = 0.0, 0.0
    else:
        t_star = math.log(lam * qm / cost) / lam
        u_star = qm * (1.0 - math.exp(-lam * t_star)) - cost * t_star

    metrics: dict[str, object] = {
        "q_max": qm,
        "decay_lambda": lam,
        "delay_cost_L": cost,
        "optimal_stop_time_t_star": round(t_star, 6),
        "optimal_net_utility_u_star": round(u_star, 6),
    }
    exact_rat: str | None = None
    if elapsed_time is not None and tick_delta is not None:
        et = to_fraction("elapsed_time", elapsed_time)
        td = to_fraction("tick_delta", tick_delta)
        if et < 0 or td <= 0:
            raise ValueError("elapsed_time >= 0 and tick_delta > 0 required.")
        snapped = Fraction(math.ceil(et / td), 1) * td
        metrics["lockstep_snapped_time"] = float(snapped)
        exact_rat = str(snapped)

    if t_star == 0.0:
        verdict: TheoremVerdict = "obstruction"
        summary = f"Anytime stopping wall: marginal quality gain lambda*Q_max={lam * qm:.4g} <= delay cost L={cost:.4g}; stop immediately."
        fix = "Terminate compute sweep now (t*=0); additional draws yield negative net utility."
    elif elapsed_time is not None and elapsed_time > t_star:
        verdict = "warning"
        summary = f"Elapsed compute ({elapsed_time:.3g}) passed optimal anytime stop t*={t_star:.3g} (u*={u_star:.4g})."
        fix = "Stop sampling and commit current best candidate."
    else:
        verdict = "certified"
        summary = f"Anytime stopping schedule certified: optimal stop t*={t_star:.4g}, peak utility u*={u_star:.4g}."
        fix = "Continue within budgeted compute window up to t*."

    ref = THEOREM_REGISTRY["anytime_lockstep_stopping"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="optimal_stop_time_t_star",
        bound_value=t_star,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Concave exponential quality saturation Q_max*(1 - exp(-lambda*t)) minus linear compute delay L*t",
        ),
        metrics=metrics,
    )


def certify_shrinkage_estimation(
    *,
    sample_var_b2: RationalLike,
    target_sq_dist_d2: RationalLike,
    n_features_p: int | None = None,
    n_samples_n: int | None = None,
) -> TheoremCertificate:
    """Certify Ledoit-Wolf optimal shrinkage alpha* = b^2/(b^2+d^2) and Marchenko-Pastur spectral condition wall."""
    b2 = to_fraction("sample_var_b2", sample_var_b2)
    d2 = to_fraction("target_sq_dist_d2", target_sq_dist_d2)
    if b2 <= 0 or d2 <= 0:
        raise ValueError("sample_var_b2 and target_sq_dist_d2 must be > 0.")

    alpha_star = b2 / (b2 + d2)
    min_risk = (b2 * d2) / (b2 + d2)
    metrics: dict[str, object] = {
        "ledoit_wolf_alpha_star": float(alpha_star),
        "ledoit_wolf_alpha_exact": str(alpha_star),
        "shrunk_min_risk": float(min_risk),
        "unshrunk_risk": float(b2),
    }

    mp_cond: float | None = None
    singular_regime = False
    if n_features_p is not None and n_samples_n is not None:
        p = check_int("n_features_p", n_features_p, low=1)
        n = check_int("n_samples_n", n_samples_n, low=1)
        gamma = float(p) / float(n)
        metrics["aspect_ratio_p_over_n"] = round(gamma, 5)
        if gamma >= 1.0:
            singular_regime = True
            metrics["sample_covariance_singular"] = True
        else:
            sg = math.sqrt(gamma)
            mp_cond = ((1.0 + sg) / (1.0 - sg)) ** 2
            metrics["marchenko_pastur_cond"] = round(mp_cond, 3)

    if singular_regime:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"Sample covariance is rank-deficient (p/n={metrics['aspect_ratio_p_over_n']} >= 1); "
            f"Ledoit-Wolf shrinkage alpha*={float(alpha_star):.4f} is mandatory."
        )
        fix = f"Apply Ledoit-Wolf covariance shrinkage alpha*={float(alpha_star):.4f} or reduce feature dimension p < n."
    elif mp_cond is not None and mp_cond > 25.0:
        verdict = "warning"
        summary = (
            f"Ill-conditioned Marchenko-Pastur spectrum (cond={mp_cond:.1f}); "
            f"optimal Ledoit-Wolf shrinkage alpha*={float(alpha_star):.4f} reduces risk to {float(min_risk):.4g}."
        )
        fix = "Use Ledoit-Wolf shrunk covariance / RLDA rather than unregularized sample inversion."
    else:
        verdict = "certified"
        summary = (
            f"Shrinkage estimation certified: optimal alpha*={float(alpha_star):.4f} "
            f"lowers MSE risk from {float(b2):.4g} to {float(min_risk):.4g}."
        )
        fix = "Covariance conditioning supports stable estimation."

    ref = THEOREM_REGISTRY["shrinkage_estimation_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="ledoit_wolf_alpha_star",
        bound_value=float(alpha_star),
        exact_rational=str(alpha_star),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Frobenius-norm shrinkage toward isotropic target and Marchenko-Pastur bulk spectrum",
        ),
        metrics=metrics,
    )


def certify_minimax_indistinguishability(
    *,
    effect_delta: RationalLike,
    n_samples: int,
    per_sample_kl_kappa: RationalLike = Fraction(1, 2),
    c0_const: RationalLike = Fraction(1, 2),
    num_hypotheses: int = 2,
) -> TheoremCertificate:
    """Certify Le Cam / Pinsker / Fano minimax indistinguishability and KL-tensorization sample wall."""
    delta = to_fraction("effect_delta", effect_delta)
    if delta <= 0:
        raise ValueError("effect_delta must be > 0.")
    n = check_int("n_samples", n_samples, low=1)
    kappa = to_fraction("per_sample_kl_kappa", per_sample_kl_kappa)
    c0 = to_fraction("c0_const", c0_const)
    m_hyp = check_int("num_hypotheses", num_hypotheses, low=2)
    if kappa <= 0 or c0 <= 0:
        raise ValueError("per_sample_kl_kappa and c0_const must be > 0.")

    n_wall = c0 / (kappa * delta * delta)
    total_kl = float(Fraction(n, 1) * kappa * delta * delta)
    lecam_pinsker = max(0.0, 0.5 * float(delta) * (1.0 - math.sqrt(min(2.0, total_kl / 2.0))))
    fano_floor = max(0.0, 1.0 - (total_kl + math.log(2.0)) / math.log(float(m_hyp)))

    if Fraction(n, 1) < n_wall:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"Minimax indistinguishability wall: N={n} < required N_wall={float(n_wall):.1f} "
            f"for effect delta={float(delta):.5f} (Le Cam-Pinsker floor={lecam_pinsker:.5f})."
        )
        fix = f"Do NOT claim generalization at N={n}; expand sealed panel to N >= {math.ceil(float(n_wall))} or increase effect size."
    else:
        verdict = "certified"
        summary = (
            f"Minimax distinguishability cleared: N={n} >= N_wall={float(n_wall):.1f} "
            f"for delta={float(delta):.5f} (total KL={total_kl:.3f} nats)."
        )
        fix = "Sample size clears the information-theoretic Le Cam/Fano indistinguishability floor."

    ref = THEOREM_REGISTRY["minimax_indistinguishability"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="kl_sample_complexity_wall",
        bound_value=float(n_wall),
        exact_rational=str(n_wall),
        summary=summary,
        actionable_fix=fix,
        assumptions=("Local KL tensorization KL(P^N || Q^N) = N * kappa * delta^2",),
        metrics={
            "effect_delta": float(delta),
            "n_samples": n,
            "kl_sample_complexity_wall": float(n_wall),
            "total_kl_nats": round(total_kl, 5),
            "lecam_pinsker_floor": round(lecam_pinsker, 6),
            "fano_error_floor": round(fano_floor, 5),
        },
    )


def certify_markov_mixing(
    *,
    spectral_gap_gamma: float,
    pi_min: float,
    target_tv_eps: float = 0.05,
    observed_steps: int | None = None,
    conductance_phi: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify reversible Markov/MD mixing-time ceiling ln(1/(2*eps*sqrt(pi_min)))/gamma and Cheeger sandwich."""
    gap = check_finite_float("spectral_gap_gamma", spectral_gap_gamma, low=1e-12, high=2.0)
    pmin = check_finite_float("pi_min", pi_min, low=1e-15, high=1.0)
    eps = check_finite_float("target_tv_eps", target_tv_eps, low=1e-9, high=0.5)

    t_mix = max(0.0, math.log(1.0 / (2.0 * eps * math.sqrt(pmin))) / gap)
    metrics: dict[str, object] = {
        "spectral_gap_gamma": gap,
        "pi_min": pmin,
        "target_tv_eps": eps,
        "spectral_mixing_time_ceiling": round(t_mix, 3),
    }

    exact_rat: str | None = None
    if conductance_phi is not None:
        phi = to_fraction("conductance_phi", conductance_phi)
        if not (0 < phi <= 1):
            raise ValueError("conductance_phi must lie in (0, 1].")
        t_lo = Fraction(1, 1) / (Fraction(2, 1) * phi)
        t_hi = Fraction(2, 1) / (phi * phi)
        metrics["cheeger_relax_lower"] = float(t_lo)
        metrics["cheeger_relax_upper"] = float(t_hi)
        exact_rat = str(t_hi)

    if observed_steps is not None:
        obs = check_int("observed_steps", observed_steps, low=0)
        metrics["observed_steps"] = obs
        if float(obs) < t_mix:
            verdict: TheoremVerdict = "warning"
            summary = (
                f"Ensemble/MD trajectory under-mixed: {obs} steps < spectral mixing ceiling "
                f"{t_mix:.1f} steps (gap={gap:.4f}, eps={eps})."
            )
            fix = f"Extend sampling beyond {math.ceil(t_mix)} steps or use enhanced/Boltzmann-generator proposals."
        else:
            verdict = "certified"
            summary = f"Markov mixing certified: {obs} steps >= mixing ceiling {t_mix:.1f} (gap={gap:.4f})."
            fix = "Conformational sampler has cleared the L2-to-TV spectral mixing ceiling."
    else:
        verdict = "certified"
        summary = f"Spectral mixing ceiling={t_mix:.1f} steps for gap={gap:.4f}, pi_min={pmin:.3g}, eps={eps}."
        fix = f"Budget at least {math.ceil(t_mix)} steps for TV <= {eps} equilibrium sampling."

    ref = THEOREM_REGISTRY["markov_mixing_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="spectral_mixing_time_ceiling",
        bound_value=t_mix,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Reversible finite-state Markov transition kernel with spectral gap gamma = 1 - lambda_2",
        ),
        metrics=metrics,
    )


def certify_info_thermo(
    *,
    delta_f_kcal_mol: RationalLike,
    temperature_K: float = 300.0,
    mutual_info_nats: RationalLike = Fraction(0, 1),
    extracted_work_kcal_mol: RationalLike | None = None,
    erased_bits: int = 1,
) -> TheoremCertificate:
    """Certify Landauer erasure floor and Sagawa-Ueda Maxwell-demon closed-cycle thermodynamic work bound."""
    df = to_fraction("delta_f_kcal_mol", delta_f_kcal_mol)
    temp = check_finite_float("temperature_K", temperature_K, low=1.0)
    mi = to_fraction("mutual_info_nats", mutual_info_nats)
    bits = check_int("erased_bits", erased_bits, low=1)
    if mi < 0:
        raise ValueError("mutual_info_nats must be >= 0.")

    kb = 0.00198720425864083
    kbt_f = to_fraction("kBT_kcal_mol", round(kb * temp, 8))
    w_su = -df + kbt_f * mi
    w_closed = w_su - kbt_f * mi  # exact == -delta_f
    landauer_kcal = float(bits) * kb * temp * math.log(2.0)

    metrics: dict[str, object] = {
        "delta_f_kcal_mol": float(df),
        "kBT_kcal_mol": float(kbt_f),
        "mutual_info_nats": float(mi),
        "sagawa_ueda_work_ceiling_kcal_mol": float(w_su),
        "closed_cycle_work_ceiling_kcal_mol": float(w_closed),
        "landauer_heat_floor_kcal_mol": round(landauer_kcal, 6),
    }

    if extracted_work_kcal_mol is not None:
        w_obs = to_fraction("extracted_work_kcal_mol", extracted_work_kcal_mol)
        metrics["extracted_work_kcal_mol"] = float(w_obs)
        if w_obs > w_su:
            verdict: TheoremVerdict = "obstruction"
            summary = (
                f"Sagawa-Ueda second-law violation: claimed work {float(w_obs):.4f} > "
                f"ceiling {float(w_su):.4f} kcal/mol."
            )
            fix = "Audit non-equilibrium protocol energies/importance weights; physical work cannot exceed -DeltaF + kBT*I."
        else:
            verdict = "certified"
            summary = (
                f"Information-thermodynamic bound certified: work {float(w_obs):.4f} <= "
                f"Sagawa-Ueda ceiling {float(w_su):.4f} kcal/mol."
            )
            fix = "Non-equilibrium work and free-energy estimates obey the second law."
    else:
        verdict = "certified"
        summary = (
            f"Sagawa-Ueda ceiling={float(w_su):.4f} kcal/mol (closed-cycle={float(w_closed):.4f}, "
            f"Landauer floor={landauer_kcal:.4f} kcal/mol for {bits} bit(s))."
        )
        fix = (
            "Use Sagawa-Ueda ceiling to audit steered MD / Boltzmann reweighting work dissipation."
        )

    ref = THEOREM_REGISTRY["info_thermo_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="sagawa_ueda_work_ceiling_kcal_mol",
        bound_value=float(w_su),
        exact_rational=str(w_su),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Isothermal heat bath at temperature T and finite feedback mutual information I",
        ),
        metrics=metrics,
    )


def certify_contrastive_and_quantum(
    *,
    contrastive_logits: Sequence[float] | None = None,
    positive_index: int = 0,
    dist_p: Sequence[float] | None = None,
    dist_q: Sequence[float] | None = None,
    query_norm: float | None = None,
    key_err: float | None = None,
    head_dim: int | None = None,
) -> TheoremCertificate:
    """Certify InfoNCE log-K mutual-information cap, KV-cache logit drift, and Fuchs-van de Graaf bounds."""
    metrics: dict[str, object] = {}
    headline_name = "infonce_mi_lower_bound_nats"
    headline_val = 0.0
    verdict: TheoremVerdict = "certified"
    notes: list[str] = []

    if contrastive_logits is not None:
        k = len(contrastive_logits)
        if k < 2 or not (0 <= positive_index < k):
            raise ValueError("contrastive_logits must have length >= 2 and valid positive_index.")
        s0 = float(contrastive_logits[positive_index])
        loss = math.log(sum(math.exp(float(s) - s0) for s in contrastive_logits))
        cap = math.log(float(k))
        mi_lb = max(0.0, cap - loss)
        metrics["infonce_loss"] = round(loss, 5)
        metrics["infonce_log_k_cap"] = round(cap, 5)
        metrics["infonce_mi_lower_bound_nats"] = round(mi_lb, 5)
        headline_val = mi_lb
        notes.append(f"InfoNCE MI >= {mi_lb:.3f} nats (cap ln({k})={cap:.3f})")
        if loss >= cap - 1e-6:
            verdict = "warning"

    if dist_p is not None and dist_q is not None:
        if not dist_p or len(dist_p) != len(dist_q):
            raise ValueError(
                "dist_p and dist_q must be non-empty equal-length probability vectors."
            )
        if abs(sum(dist_p) - 1.0) > 1e-6 or abs(sum(dist_q) - 1.0) > 1e-6:
            raise ValueError("dist_p and dist_q must sum to 1.")
        root_f = sum(
            math.sqrt(max(0.0, float(px)) * max(0.0, float(qx)))
            for px, qx in zip(dist_p, dist_q, strict=True)
        )
        tv = 0.5 * sum(abs(float(px) - float(qx)) for px, qx in zip(dist_p, dist_q, strict=True))
        fvg_lo = 1.0 - root_f
        fvg_hi = math.sqrt(max(0.0, 1.0 - root_f * root_f))
        metrics["bhattacharyya_root_fidelity"] = round(root_f, 6)
        metrics["fvg_tv_lower"] = round(fvg_lo, 6)
        metrics["tv_distance"] = round(tv, 6)
        metrics["fvg_tv_upper"] = round(fvg_hi, 6)
        if contrastive_logits is None:
            headline_name = "tv_distance"
            headline_val = tv
        notes.append(f"Fuchs-van de Graaf {fvg_lo:.3f} <= TV={tv:.3f} <= {fvg_hi:.3f}")

    if query_norm is not None and key_err is not None and head_dim is not None:
        qn = check_finite_float("query_norm", query_norm, low=0.0)
        ke = check_finite_float("key_err", key_err, low=0.0)
        hd = check_int("head_dim", head_dim, low=1)
        drift = qn * ke / math.sqrt(float(hd))
        metrics["kv_cache_logit_drift_bound"] = round(drift, 6)
        if contrastive_logits is None and dist_p is None:
            headline_name = "kv_cache_logit_drift_bound"
            headline_val = drift
        notes.append(f"KV-cache logit drift <= {drift:.4f}")
        if drift > 1.0:
            verdict = "warning"

    if not notes:
        raise ValueError(
            "Provide at least one of contrastive_logits, (dist_p, dist_q), or (query_norm, key_err, head_dim)."
        )

    summary = "Contrastive/Quantum bounds: " + "; ".join(notes) + "."
    fix = (
        "Increase negative batch K or sharpen contrastive encoder temperature / KV-cache precision."
        if verdict != "certified"
        else "Contrastive representation & fidelity bounds certified."
    )
    ref = THEOREM_REGISTRY["contrastive_quantum_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric=headline_name,
        bound_value=headline_val,
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=("InfoNCE variational MI bound and Fuchs-van de Graaf fidelity-TV inequality",),
        metrics=metrics,
    )
