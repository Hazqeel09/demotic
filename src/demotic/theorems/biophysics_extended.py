"""Extended Lean-4 / Mathlib Biophysical & Non-Equilibrium Physics Obstruction Certifiers (Entries 14–19).

Implements 6 additional kernel-checked theorem families natively in Layer 1:
1. ``certify_wyman_ph_switch`` (``Formal/Biophysics/WymanLinkage.lean``)
2. ``certify_preorganization`` (``Formal/Biophysics/Preorganization.lean``)
3. ``certify_allosteric_coupling`` (``Formal/Biophysics/Allostery.lean``)
4. ``certify_epistasis`` (``Formal/Biophysics/Epistasis.lean``)
5. ``certify_drug_resistance`` (``Formal/Biophysics/DrugResist.lean``)
6. ``certify_discrete_tur`` (``Formal/Physics/DiscreteTUR.lean``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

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
# 1. Wyman Protonation-Linkage & Recycling-Antibody pH-Switch Barriers
# ---------------------------------------------------------------------------


def certify_wyman_ph_switch(
    *,
    ph_high: float | None = None,
    ph_low: float | None = None,
    n_ionizable_sites: int | None = None,
    delta_pka: float | None = None,
    min_neutral_retention: float | None = None,
    target_switch_ratio: float | None = None,
) -> TheoremCertificate:
    """Exact Wyman protonation-linkage pH-switch ceiling, optimal pKa midpoint, and minimum site count."""
    if all(
        v is None
        for v in (
            ph_high,
            ph_low,
            n_ionizable_sites,
            delta_pka,
            min_neutral_retention,
            target_switch_ratio,
        )
    ):
        raise ValueError(
            "certify_wyman_ph_switch requires at least one explicit parameter "
            "(ph_high, ph_low, n_ionizable_sites, delta_pka, min_neutral_retention, "
            "or target_switch_ratio); refusing to certify bare library defaults."
        )
    ph_hi = check_finite_float("ph_high", 7.4 if ph_high is None else ph_high, low=0.0, high=14.0)
    ph_lo = check_finite_float("ph_low", 6.0 if ph_low is None else ph_low, low=0.0, high=14.0)
    if ph_lo >= ph_hi:
        raise ValueError(f"Require ph_low < ph_high, got ph_low={ph_lo}, ph_high={ph_hi}.")
    k_sites = check_int(
        "n_ionizable_sites", 1 if n_ionizable_sites is None else n_ionizable_sites, low=1
    )
    dpka = check_finite_float("delta_pka", 1.5 if delta_pka is None else delta_pka, low=0.0)
    ret_min = check_finite_float(
        "min_neutral_retention",
        0.50 if min_neutral_retention is None else min_neutral_retention,
        low=0.0,
        high=1.0,
        strict_low=True,
    )

    delta_ph = ph_hi - ph_lo
    h1 = 10.0 ** (-ph_hi)
    h2 = 10.0 ** (-ph_lo)
    r_win = h2 / h1
    rho = 10.0**dpka

    # Exact optimal single-site pKa placement (WymanLinkage.lean)
    k_u_opt = math.sqrt(h1 * h2 / rho)
    k_b_opt = rho * k_u_opt
    opt_pka_u = -math.log10(k_u_opt)
    opt_pka_b = -math.log10(k_b_opt)
    opt_single_switch = ((1.0 + math.sqrt(rho * r_win)) / (math.sqrt(r_win) + math.sqrt(rho))) ** 2
    ret_at_opt = (1.0 + h1 / k_b_opt) / (1.0 + h1 / k_u_opt)

    # Sharp k-site Pareto ceiling at minimum retention R_min: S_max = (r - (r - 1) R^(1/k))^k
    per_site_pareto = r_win - (r_win - 1.0) * (ret_min ** (1.0 / k_sites))
    s_max_pareto = per_site_pareto**k_sites
    s_max_unconstrained = r_win**k_sites
    s_max_dpka_capped = min(s_max_pareto, opt_single_switch**k_sites)

    min_sites_req: int | None = None
    if target_switch_ratio is not None:
        t_sw = check_finite_float("target_switch_ratio", target_switch_ratio, low=1.0)
        min_sites_req = 0 if t_sw == 1.0 else math.ceil(math.log10(t_sw) / delta_ph)
    else:
        t_sw = None

    metrics: dict[str, object] = {
        "ph_high": ph_hi,
        "ph_low": ph_lo,
        "delta_ph": round(delta_ph, 4),
        "window_ratio_r": round(r_win, 4),
        "n_ionizable_sites": k_sites,
        "delta_pka": dpka,
        "min_neutral_retention": ret_min,
        "optimal_pka_unbound": round(opt_pka_u, 4),
        "optimal_pka_bound": round(opt_pka_b, 4),
        "optimal_single_site_switch": round(opt_single_switch, 4),
        "retention_at_single_site_opt": round(ret_at_opt, 4),
        "pareto_max_switch_at_retention": round(s_max_pareto, 4),
        "dpka_capped_max_switch": round(s_max_dpka_capped, 4),
        "unconstrained_max_switch": round(s_max_unconstrained, 4),
        "target_switch_ratio": t_sw,
        "min_sites_for_target": min_sites_req,
    }

    if t_sw is not None and t_sw > s_max_pareto + 1e-12:
        verdict: TheoremVerdict = "impossible"
        summary = (
            f"IMPOSSIBLE Wyman pH switch: target {t_sw:.2f}x across pH {ph_hi:.1f}->{ph_lo:.1f} "
            f"exceeds exact {k_sites}-site Pareto ceiling {s_max_pareto:.2f}x at neutral retention >= {ret_min:.0%} "
            f"(minimum sites required >= {min_sites_req})."
        )
        fix = (
            f"Introduce >= {max(k_sites + 1, min_sites_req or 1)} interfacial Histidine switch residues "
            f"or relax neutral-pH retention floor below {ret_min:.0%}."
        )
    elif t_sw is not None and t_sw > s_max_dpka_capped + 1e-12:
        verdict = "refused"
        summary = (
            f"REFUSED: target {t_sw:.2f}x is below the thermodynamic ceiling ({s_max_pareto:.2f}x) "
            f"but exceeds the {k_sites}-site Delta-pKa={dpka:.2f} cap ({s_max_dpka_capped:.2f}x)."
        )
        fix = (
            f"Increase interfacial electrostatic desolvation shift (Delta-pKa > {dpka:.2f}) around "
            f"pKa_U~{opt_pka_u:.2f} -> pKa_B~{opt_pka_b:.2f} or add another Histidine site."
        )
    else:
        verdict = "certified"
        summary = (
            f"Wyman pH-switch feasible across pH {ph_hi:.1f}->{ph_lo:.1f} with {k_sites} site(s): "
            f"Pareto max={s_max_pareto:.2f}x (Delta-pKa cap={s_max_dpka_capped:.2f}x, optimal pKa_U={opt_pka_u:.2f})."
        )
        fix = f"Tune interfacial His pKa near {opt_pka_u:.2f} (unbound) -> {opt_pka_b:.2f} (bound) to saturate switch."

    ref = THEOREM_REGISTRY["wyman_ph_switch_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="pareto_max_switch_at_retention",
        bound_value=float(s_max_pareto),
        exact_rational=None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Independent or linked Wyman protonation polynomials",
            "Isothermal acid-base equilibrium",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 2. Conformational Pre-Organization, Subspace Rigidification & CS/IF Kinetics
# ---------------------------------------------------------------------------


def certify_preorganization(
    unbound_energies: Sequence[float],
    interaction_energies: Sequence[float],
    *,
    beta: float = 1.0,
    rigidify_subset: Sequence[int] | None = None,
    max_reorg_penalty: float | None = None,
    cs_if_rates: tuple[RationalLike, RationalLike, RationalLike, RationalLike, RationalLike]
    | None = None,
) -> TheoremCertificate:
    """Exact Boltzmann reorganization decomposition, subspace rigidification shift, and CS/IF flux ratio."""
    if not unbound_energies or len(unbound_energies) != len(interaction_energies):
        raise ValueError(
            "unbound_energies and interaction_energies must be non-empty and equal length."
        )
    b = check_finite_float("beta", beta, low=0.0, strict_low=True)
    e0 = [check_finite_float("e0", x) for x in unbound_energies]
    v_int = [check_finite_float("v_int", x) for x in interaction_energies]
    e1 = [a + v for a, v in zip(e0, v_int, strict=True)]

    def _boltz(es: Sequence[float]) -> tuple[list[float], float]:
        shifts = [-b * e for e in es]
        m = max(shifts)
        unnorm = [math.exp(s - m) for s in shifts]
        z = sum(unnorm)
        log_z = m + math.log(z)
        return [u / z for u in unnorm], -log_z / b

    p0, f0 = _boltz(e0)
    p1, f1 = _boltz(e1)
    df_bind = f1 - f0
    mean_v = sum(q * v for q, v in zip(p1, v_int, strict=True))
    kl = sum(q * math.log(q / p) for p, q in zip(p0, p1, strict=True) if q > 0.0 and p > 0.0)
    df_reorg = kl / b
    strain = sum((q - p) * e for p, q, e in zip(p0, p1, e0, strict=True))
    h0 = -sum(p * math.log(p) for p in p0 if p > 0.0)
    h1 = -sum(q * math.log(q) for q in p1 if q > 0.0)
    ent_pen = (h0 - h1) / b

    metrics: dict[str, object] = {
        "n_states": len(e0),
        "beta": b,
        "delta_f_bind": round(df_bind, 6),
        "mean_interaction_bound": round(mean_v, 6),
        "delta_f_reorg": round(df_reorg, 6),
        "strain_enthalpy": round(strain, 6),
        "entropy_penalty": round(ent_pen, 6),
        "kl_p1_p0": round(kl, 6),
        "identity_residual": round(abs(df_bind - (mean_v + df_reorg)), 12),
    }

    if rigidify_subset is not None:
        if not rigidify_subset:
            raise ValueError("rigidify_subset must be non-empty when provided.")
        idx_set = sorted(
            {check_int("subset_idx", i, low=0, high=len(e0) - 1) for i in rigidify_subset}
        )
        p_a = sum(p0[i] for i in idx_set)
        q_a = sum(p1[i] for i in idx_set)
        _, f0_sub = _boltz([e0[i] for i in idx_set])
        _, f1_sub = _boltz([e1[i] for i in idx_set])
        ddf_preorg = (f1_sub - f0_sub) - df_bind
        metrics.update(
            {
                "rigidify_subset_p0": round(p_a, 6),
                "rigidify_subset_p1": round(q_a, 6),
                "rigidification_ddf": round(ddf_preorg, 6),
                "rigidification_beneficial": bool(q_a > p_a),
            }
        )

    exact_rat: str | None = None
    if cs_if_rates is not None:
        k1f, k2f, o1f, o2f, cf = (
            to_fraction(n, v)
            for n, v in zip(("k1", "k2*", "kon1", "kon2", "c"), cs_if_rates, strict=True)
        )
        if any(x <= 0 for x in (k1f, k2f, o1f, o2f, cf)):
            raise ValueError("All CS/IF kinetic rates and concentration must be > 0.")
        flux_ratio = (k1f * o2f * (k2f + o1f * cf)) / (k2f * o1f * (k1f + o2f * cf))
        exact_rat = f"{flux_ratio.numerator}/{flux_ratio.denominator}"
        dominant = (
            "conformational_selection"
            if flux_ratio > 1
            else ("induced_fit" if flux_ratio < 1 else "balanced")
        )
        crossover: float | None = None
        if (o2f - o1f) * (k2f - k1f) > 0:
            c_star = (k1f * k2f * (o2f - o1f)) / (o1f * o2f * (k2f - k1f))
            crossover = float(c_star)
        metrics.update(
            {
                "cs_if_flux_ratio": round(float(flux_ratio), 6),
                "dominant_pathway": dominant,
                "cs_if_crossover_conc": None if crossover is None else round(crossover, 6),
            }
        )

    if max_reorg_penalty is not None:
        cap = check_finite_float("max_reorg_penalty", max_reorg_penalty, low=0.0)
        if df_reorg > cap:
            verdict: TheoremVerdict = "refused"
            summary = (
                f"HIGH REORGANIZATION PENALTY: Delta-F_reorg={df_reorg:.3f} > cap {cap:.3f} "
                f"(strain={strain:+.3f}, -T*DeltaS={ent_pen:+.3f}, KL={kl:.3f} nats)."
            )
            fix = (
                "Pre-organize the unbound scaffold toward the bound state (core packing, disulfide/staple, "
                "or loop rigidification where q_A > p_A) before wet-lab synthesis."
            )
        else:
            verdict = "certified"
            summary = (
                f"Pre-organization certified: Delta-F_reorg={df_reorg:.3f} <= {cap:.3f} "
                f"(Delta-F_bind={df_bind:.3f}, strain={strain:+.3f}, -T*DeltaS={ent_pen:+.3f})."
            )
            fix = "Conformational pre-organization penalty is within budget."
    elif df_reorg > 2.0 / b:
        verdict = "warning"
        summary = (
            f"Substantial conformational reorganization penalty: Delta-F_reorg={df_reorg:.3f} "
            f"(KL={kl:.3f} nats > 2.0; strain={strain:+.3f}, -T*DeltaS={ent_pen:+.3f})."
        )
        fix = "Check unbound monomer fold stability (`check_monomer_collapse`) and rigidify flexible paratope loops."
    else:
        verdict = "certified"
        summary = (
            f"Well pre-organized conformational ensemble: Delta-F_reorg={df_reorg:.3f} "
            f"(KL={kl:.3f} nats, Delta-F_bind={df_bind:.3f})."
        )
        fix = "Ensemble is thermodynamically pre-organized."

    ref = THEOREM_REGISTRY["preorganization_binding_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="delta_f_reorg",
        bound_value=float(df_reorg),
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Boltzmann equilibrium unbound/bound ensembles",
            "Finite discrete conformational support",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 3. Allosteric Cooperativity & Multi-Domain Coupling Barriers
# ---------------------------------------------------------------------------


def certify_allosteric_coupling(
    *,
    n_sites: int | None = None,
    mwc_c: RationalLike | None = None,
    mwc_L: RationalLike | None = None,
    ligand_x: RationalLike | None = None,
    eam_gamma: RationalLike | None = None,
    cascade_couplings_kbt: Sequence[float] | None = None,
    target_hill_slope: float | None = None,
    target_population_shift: float | None = None,
) -> TheoremCertificate:
    """Exact MWC Hill-slope ceiling, EAM link-shift ceiling, and serial allosteric cascade attenuation."""
    if all(
        v is None
        for v in (
            n_sites,
            mwc_c,
            mwc_L,
            ligand_x,
            eam_gamma,
            cascade_couplings_kbt,
            target_hill_slope,
            target_population_shift,
        )
    ):
        raise ValueError(
            "certify_allosteric_coupling requires at least one explicit parameter "
            "(n_sites, mwc_c, mwc_L+ligand_x, eam_gamma, cascade_couplings_kbt, "
            "target_hill_slope, or target_population_shift); refusing to certify bare library defaults."
        )
    if (mwc_L is not None) != (ligand_x is not None):
        raise ValueError(
            "Exact MWC Hill slope evaluation requires both mwc_L and ligand_x together."
        )
    n = check_int("n_sites", 2 if n_sites is None else n_sites, low=1)
    c_raw: RationalLike = "0.01" if mwc_c is None else mwc_c
    c_f = to_fraction("mwc_c", c_raw)
    if c_f <= 0:
        raise ValueError(f"mwc_c must be > 0, got {c_raw!r}.")
    sqrt_c = math.sqrt(float(c_f))
    hill_ceiling = 1.0 + (n - 1) * ((1.0 - sqrt_c) / (1.0 + sqrt_c)) ** 2

    metrics: dict[str, object] = {
        "n_sites": n,
        "mwc_c": float(c_f),
        "mwc_hill_ceiling": round(hill_ceiling, 6),
    }
    exact_rat: str | None = None

    if mwc_L is not None and ligand_x is not None:
        l_f = to_fraction("mwc_L", mwc_L)
        x_f = to_fraction("ligand_x", ligand_x)
        if l_f <= 0 or x_f <= 0:
            raise ValueError("mwc_L and ligand_x must be strictly positive.")
        a = (1 + x_f) ** n
        b = l_f * (1 + c_f * x_f) ** n
        z = a + b
        r_st, t_st = a / z, b / z
        p_r, p_t = x_f / (1 + x_f), (c_f * x_f) / (1 + c_f * x_f)
        w_var = r_st * p_r * (1 - p_r) + t_st * p_t * (1 - p_t)
        b_var = r_st * t_st * (p_r - p_t) ** 2
        hill_exact = Fraction(1) + Fraction(n - 1) * (b_var / (w_var + b_var))
        exact_rat = f"{hill_exact.numerator}/{hill_exact.denominator}"
        metrics.update(
            {
                "mwc_hill_exact": round(float(hill_exact), 6),
                "r_state_fraction": round(float(r_st), 6),
                "between_variance_fraction": round(float(b_var / (w_var + b_var)), 6),
            }
        )

    link_ceil: float | None = None
    if eam_gamma is not None:
        g_f = to_fraction("eam_gamma", eam_gamma)
        if g_f <= 0:
            raise ValueError(f"eam_gamma must be > 0, got {eam_gamma!r}.")
        sg = math.sqrt(float(g_f))
        link_ceil = abs(sg - 1.0) / (sg + 1.0)
        metrics["eam_gamma"] = float(g_f)
        metrics["eam_link_shift_ceiling"] = round(link_ceil, 6)

    cascade_unif: float | None = None
    if cascade_couplings_kbt is not None:
        if not cascade_couplings_kbt:
            raise ValueError("cascade_couplings_kbt must be non-empty when provided.")
        js = [
            check_finite_float("coupling_kbt", j, low=0.0, strict_low=True)
            for j in cascade_couplings_kbt
        ]
        non_unif = math.prod(math.tanh(j / 4.0) for j in js)
        mean_j = sum(js) / len(js)
        cascade_unif = math.tanh(mean_j / 4.0) ** len(js)
        metrics.update(
            {
                "cascade_links": len(js),
                "cascade_nonuniform_ceiling": round(non_unif, 6),
                "cascade_uniform_ceiling": round(cascade_unif, 6),
            }
        )

    verdict: TheoremVerdict = "certified"
    reasons: list[str] = []
    if target_hill_slope is not None:
        th = check_finite_float("target_hill_slope", target_hill_slope, low=0.0, strict_low=True)
        metrics["target_hill_slope"] = th
        if th < 1.0:
            verdict = "impossible"
            reasons.append(
                f"Negative cooperativity (Hill={th:.2f} < 1) is impossible in any MWC concerted model (requires KNF sequential coupling)."
            )
        elif th > hill_ceiling + 1e-12:
            verdict = "impossible"
            reasons.append(
                f"Target Hill slope {th:.3f} exceeds exact {n}-site MWC ceiling {hill_ceiling:.3f} (c={float(c_f):.4g})."
            )

    if target_population_shift is not None:
        tps = check_finite_float(
            "target_population_shift", target_population_shift, low=0.0, high=1.0
        )
        metrics["target_population_shift"] = tps
        eff_ceil = min(
            [x for x in (link_ceil, cascade_unif) if x is not None],
            default=1.0,
        )
        if tps > eff_ceil + 1e-12:
            verdict = "impossible"
            reasons.append(
                f"Target allosteric shift {tps:.3f} exceeds exact EAM/cascade ceiling {eff_ceil:.3f}."
            )

    if verdict == "impossible":
        summary = "IMPOSSIBLE allosteric specification: " + " ".join(reasons)
        fix = "Increase oligomeric valency n, strengthen inter-domain coupling energy |J|, or shorten the allosteric relay chain."
    else:
        summary = (
            f"Allosteric coupling feasible: {n}-site MWC Hill ceiling={hill_ceiling:.3f}"
            + (f", EAM shift ceiling={link_ceil:.3f}" if link_ceil is not None else "")
            + (f", cascade ceiling={cascade_unif:.4f}" if cascade_unif is not None else "")
            + "."
        )
        fix = "Allosteric cooperativity / domain-coupling target lies within thermodynamic bounds."

    ref = THEOREM_REGISTRY["allosteric_coupling_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="mwc_hill_ceiling",
        bound_value=float(hill_ceiling),
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=("Concerted MWC / 4-state EAM / serial Ising-like domain coupling",),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 4. Walsh-Hadamard Epistasis, WT Extrapolation Bias & Sign-Epistasis Barriers
# ---------------------------------------------------------------------------


def certify_epistasis(
    fitness_values: Sequence[RationalLike],
    *,
    n_loci: int | None = None,
    max_epistatic_fraction: float = 0.25,
) -> TheoremCertificate:
    """Exact rational Walsh-Hadamard epistasis spectrum, WT additive extrapolation bias & sign-epistasis cert."""
    if not fitness_values:
        raise ValueError("fitness_values must be non-empty of length 2^L.")
    n = len(fitness_values)
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"fitness_values length must be a power of 2 >= 2 (2^L), got {n}.")
    l_bits = n.bit_length() - 1
    if n_loci is not None and check_int("n_loci", n_loci, low=1) != l_bits:
        raise ValueError(f"n_loci={n_loci} disagrees with len(fitness_values)={n} (2^{l_bits}).")
    if l_bits > 10:
        raise ValueError(
            f"Exact Walsh-Hadamard transform supports L <= 10 (<= 1024 genotypes), got L={l_bits}."
        )
    max_ef = check_finite_float("max_epistatic_fraction", max_epistatic_fraction, low=0.0, high=1.0)

    vals = [to_fraction(f"f[{i}]", v) for i, v in enumerate(fitness_values)]
    # Exact Fast Walsh-Hadamard Transform in Fraction arithmetic (O(L * 2^L))
    coeffs = list(vals)
    step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            for j in range(step):
                u = coeffs[i + j]
                v = coeffs[i + j + step]
                coeffs[i + j] = u + v
                coeffs[i + j + step] = u - v
        step <<= 1
    coeffs = [c / n for c in coeffs]

    total_var = sum((coeffs[s] ** 2 for s in range(1, n)), Fraction(0))
    add_var = sum((coeffs[1 << i] ** 2 for i in range(l_bits)), Fraction(0))
    epi_var = sum((coeffs[s] ** 2 for s in range(n) if s.bit_count() >= 2), Fraction(0))
    dirichlet = sum((Fraction(s.bit_count()) * (coeffs[s] ** 2) for s in range(1, n)), Fraction(0))

    # Exact WT single-mutant additive extrapolation MSE and bias penalty
    f0 = vals[0]
    wt_effects = [vals[1 << i] - f0 for i in range(l_bits)]
    wt_preds = [
        f0 + sum((wt_effects[i] for i in range(l_bits) if (x >> i) & 1), Fraction(0))
        for x in range(n)
    ]
    wt_mse = sum(((vals[x] - wt_preds[x]) ** 2 for x in range(n)), Fraction(0)) / n
    c0_bias = (
        sum(((s.bit_count() - 1) * coeffs[s] for s in range(n) if s.bit_count() >= 2), Fraction(0))
        ** 2
    )
    ci_bias = sum(
        (
            sum((coeffs[s] for s in range(n) if s.bit_count() >= 2 and ((s >> i) & 1)), Fraction(0))
            ** 2
            for i in range(l_bits)
        ),
        Fraction(0),
    )
    wt_bias = c0_bias + ci_bias

    maxima = [x for x in range(n) if all(vals[x ^ (1 << i)] < vals[x] for i in range(l_bits))]
    se_loci: list[int] = []
    for i in range(l_bits):
        bit = 1 << i
        effs = [vals[x ^ bit] - vals[x] for x in range(n) if not ((x >> i) & 1)]
        if any(e > 0 for e in effs) and any(e < 0 for e in effs):
            se_loci.append(i)

    epi_frac = (epi_var / total_var) if total_var > 0 else Fraction(0)
    exact_rat = f"{epi_frac.numerator}/{epi_frac.denominator}"
    dir_ratio = float(dirichlet / total_var) if total_var > 0 else 0.0

    metrics: dict[str, object] = {
        "n_loci": l_bits,
        "n_genotypes": n,
        "total_variance": round(float(total_var), 6),
        "additive_variance": round(float(add_var), 6),
        "epistatic_variance": round(float(epi_var), 6),
        "epistatic_fraction": round(float(epi_frac), 6),
        "dirichlet_energy": round(float(dirichlet), 6),
        "dirichlet_to_variance_ratio": round(dir_ratio, 6),
        "wt_additive_extrapolation_mse": round(float(wt_mse), 6),
        "wt_bias_penalty": round(float(wt_bias), 6),
        "n_strict_local_maxima": len(maxima),
        "strict_local_maxima_masks": maxima,
        "sign_epistatic_loci": se_loci,
        "has_sign_epistasis": bool(se_loci),
    }

    if se_loci and float(epi_frac) > max_ef:
        verdict: TheoremVerdict = "refused"
        summary = (
            f"STRONG SIGN EPISTASIS: epistatic variance={100.0 * float(epi_frac):.1f}% (> {100.0 * max_ef:.0f}%), "
            f"sign-epistatic loci={se_loci}, {len(maxima)} local peak(s), WT additive MSE={float(wt_mse):.4g}. "
            "Single-mutant scans CANNOT be extrapolated additively."
        )
        fix = (
            "Do NOT combine single-point mutations additively without joint co-folding/verification; "
            "use combinatorial sampling, multi-mutant re-folding, or backbone resampling."
        )
    elif se_loci or float(epi_frac) > max_ef:
        verdict = "warning"
        summary = (
            f"Moderate epistasis detected: epistatic fraction={100.0 * float(epi_frac):.1f}%, "
            f"sign-epistatic loci={se_loci}, WT extrapolation bias={float(wt_bias):.4g}."
        )
        fix = "Jointly verify every multi-mutation combination with an orthogonal fold/binding oracle before accepting."
    else:
        verdict = "certified"
        summary = (
            f"Additive landscape certified: epistatic fraction={100.0 * float(epi_frac):.1f}% <= {100.0 * max_ef:.0f}%, "
            f"zero sign-epistatic loci, {len(maxima)} peak(s)."
        )
        fix = "Single-mutant additive extrapolation is well-conditioned on this mutational neighborhood."

    ref = THEOREM_REGISTRY["epistasis_fourier_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="epistatic_fraction",
        bound_value=float(epi_frac),
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Complete combinatorial fitness measurements on {0,1}^L",
            "Exact rational Walsh-Hadamard basis",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 5. Multi-Drug Synergy, Resistance Escape & Broad-Spectrum Pharmacology
# ---------------------------------------------------------------------------


def certify_drug_resistance(
    *,
    variant_scores: Sequence[float] | None = None,
    variant_weights: Sequence[float] | None = None,
    minimax_beta: float = 2.0,
    min_breadth_floor: float | None = None,
    n_pop: int | None = None,
    n_drugs: int | None = None,
    mutation_rate: RationalLike | None = None,
    cross_resistance_rho: RationalLike | None = None,
    hill_eff: float | None = None,
    hill_tox: float | None = None,
    eps_eff: float = 0.10,
    delta_tox: float = 0.10,
    observed_selectivity_ratio: float | None = None,
) -> TheoremCertificate:
    """Certify broad-spectrum LSE minimax potency, orthogonal vs cross-resistant escape, & therapeutic window."""
    if variant_scores is None and n_pop is None and hill_eff is None:
        raise ValueError(
            "certify_drug_resistance requires at least one of variant_scores, n_pop+n_drugs+mutation_rate, or hill_eff+hill_tox."
        )

    metrics: dict[str, object] = {}
    verdict: TheoremVerdict = "certified"
    exact_rat: str | None = None
    headline_metric = "broad_spectrum_lse"
    bound_val = 0.0
    issues: list[str] = []

    if variant_scores is not None:
        if not variant_scores:
            raise ValueError("variant_scores must be non-empty.")
        scores = [check_finite_float("variant_score", s) for s in variant_scores]
        b = check_finite_float("minimax_beta", minimax_beta, low=0.0, strict_low=True)
        if variant_weights is None:
            ws = [1.0 / len(scores)] * len(scores)
        else:
            if len(variant_weights) != len(scores):
                raise ValueError("variant_weights must match variant_scores length.")
            w_raw = [
                check_finite_float("weight", w, low=0.0, strict_low=True) for w in variant_weights
            ]
            w_tot = sum(w_raw)
            ws = [w / w_tot for w in w_raw]
        s_min = min(scores)
        # Shift by s_min for numerical stability
        raw = [w * math.exp(-b * (s - s_min)) for w, s in zip(ws, scores, strict=True)]
        z = sum(raw)
        lse = s_min - math.log(z) / b
        q_adv = [r / z for r in raw]
        worst_idx = int(min(range(len(scores)), key=scores.__getitem__))
        headline_metric = "broad_spectrum_lse"
        bound_val = float(lse)
        metrics.update(
            {
                "n_variants": len(scores),
                "minimax_beta": b,
                "min_variant_score": round(s_min, 4),
                "mean_variant_score": round(sum(w * s for w, s in zip(ws, scores, strict=True)), 4),
                "broad_spectrum_lse": round(lse, 4),
                "adversarial_weights": [round(q, 4) for q in q_adv],
                "worst_variant_index": worst_idx,
            }
        )
        if min_breadth_floor is not None:
            fl = check_finite_float("min_breadth_floor", min_breadth_floor)
            metrics["min_breadth_floor"] = fl
            if lse < fl:
                verdict = "refused"
                issues.append(
                    f"Broad-spectrum LSE minimax={lse:.3f} (worst variant #{worst_idx}={s_min:.3f}) < floor {fl:.3f}."
                )

    if n_pop is not None:
        if n_drugs is None or mutation_rate is None or cross_resistance_rho is None:
            raise ValueError(
                "Cross-resistance audit requires n_pop, n_drugs, mutation_rate, and cross_resistance_rho."
            )
        npop = check_int("n_pop", n_pop, low=1)
        kd = check_int("n_drugs", n_drugs, low=1)
        mu = check_unit_open("mutation_rate", mutation_rate)
        rho = to_fraction("cross_resistance_rho", cross_resistance_rho)
        if not (Fraction(0) < rho <= Fraction(1)):
            raise ValueError(
                f"cross_resistance_rho must lie in (0, 1], got {cross_resistance_rho!r}."
            )
        p_orth = mu**kd
        p_cross = Fraction(1) - (Fraction(1) - rho * mu) * (Fraction(1) - p_orth)
        amp = p_cross / p_orth
        pop_orth = 1.0 - math.exp(npop * math.log1p(-float(p_orth))) if float(p_orth) < 1.0 else 1.0
        pop_cross = (
            1.0 - math.exp(npop * math.log1p(-float(p_cross))) if float(p_cross) < 1.0 else 1.0
        )
        exact_rat = f"{amp.numerator}/{amp.denominator}"
        if variant_scores is None:
            headline_metric = "cross_resistance_amplification"
            bound_val = float(amp)
        metrics.update(
            {
                "n_pop": npop,
                "n_drugs": kd,
                "p_escape_orthogonal": float(p_orth),
                "p_escape_cross_resistant": float(p_cross),
                "pop_escape_orthogonal": round(pop_orth, 6),
                "pop_escape_cross_resistant": round(pop_cross, 6),
                "cross_resistance_amplification": round(float(amp), 4),
            }
        )
        if pop_cross > 0.05 and float(amp) > 10.0:
            verdict = "refused"
            issues.append(
                f"Cross-resistance amplifies single-cell escape by {float(amp):.1f}x "
                f"(population escape={100.0 * pop_cross:.1f}% vs orthogonal {100.0 * pop_orth:.2f}%)."
            )

    if hill_eff is not None or hill_tox is not None:
        if hill_eff is None or hill_tox is None:
            raise ValueError("Therapeutic window ratio requires both hill_eff and hill_tox.")
        he = check_finite_float("hill_eff", hill_eff, low=0.0, strict_low=True)
        ht = check_finite_float("hill_tox", hill_tox, low=0.0, strict_low=True)
        ee = check_finite_float(
            "eps_eff", eps_eff, low=0.0, high=1.0, strict_low=True, strict_high=True
        )
        dt = check_finite_float(
            "delta_tox", delta_tox, low=0.0, high=1.0, strict_low=True, strict_high=True
        )
        min_sel = ((1.0 - ee) / ee) ** (1.0 / he) * ((1.0 - dt) / dt) ** (1.0 / ht)
        if variant_scores is None and n_pop is None:
            headline_metric = "min_selectivity_ratio"
            bound_val = float(min_sel)
        metrics["min_selectivity_ratio"] = round(min_sel, 4)
        if observed_selectivity_ratio is not None:
            obs_s = check_finite_float(
                "observed_selectivity_ratio", observed_selectivity_ratio, low=0.0, strict_low=True
            )
            metrics["observed_selectivity_ratio"] = obs_s
            if obs_s < min_sel:
                verdict = "impossible"
                issues.append(
                    f"IMPOSSIBLE therapeutic window: observed IC50_tox/IC50_eff={obs_s:.2f} < minimum {min_sel:.2f}."
                )

    if verdict == "certified":
        summary = f"Broad-spectrum & resistance-escape bounds satisfied ({headline_metric}={bound_val:.4g})."
        fix = (
            "Cocktail/pan-variant coverage and therapeutic window satisfy exact resistance bounds."
        )
    else:
        summary = " ".join(issues)
        fix = "Target non-overlapping epitopes/mechanisms to eliminate cross-resistance or improve weakest serotype/isoform."

    ref = THEOREM_REGISTRY["drug_resistance_barriers"]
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
            "Hill dose-response / independent mutational escape / Log-Sum-Exp minimax duality",
        ),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 6. Discrete-Time Thermodynamic Uncertainty Relations (DiscreteTUR.lean)
# ---------------------------------------------------------------------------


def certify_discrete_tur(
    entropy_production_sigma: float,
    *,
    observed_snr_sq: float | None = None,
    n_orthogonal_currents: int = 1,
) -> TheoremCertificate:
    """Certify discrete-time TUR precision bounds (Timpanaro tight FT bound & multi-current 1/(k-1) ceiling)."""
    sigma = check_finite_float("entropy_production_sigma", entropy_production_sigma, low=0.0)
    k_curr = check_int("n_orthogonal_currents", n_orthogonal_currents, low=1)

    # Solve 2 u tanh(u) = sigma by monotone bisection (DiscreteTUR.lean)
    if sigma == 0.0:
        lo = hi = u0 = 0.0
    else:
        lo, hi = 0.0, sigma + 1.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if 2.0 * mid * math.tanh(mid) < sigma:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-13:
                break
        u0 = 0.5 * (lo + hi)

    tight_snr_sq_max = math.sinh(u0) ** 2
    # Rigorous upper enclosure from monotone bisection bracket [lo, hi] (prevents loose 1e-9 slack!)
    tight_snr_sq_upper = math.sinh(hi) ** 2 + 1e-12
    hasegawa_snr_sq_max = math.expm1(sigma) / 2.0
    multi_curr_min_ceil = (1.0 / (k_curr - 1)) if k_curr >= 2 else math.inf

    metrics: dict[str, object] = {
        "entropy_production_sigma": round(sigma, 6),
        "tight_tur_u0": round(u0, 6),
        "tight_ft_max_snr_sq": round(tight_snr_sq_max, 6),
        "hasegawa_van_vu_max_snr_sq": round(hasegawa_snr_sq_max, 6),
        "n_orthogonal_currents": k_curr,
        "multi_current_min_snr_sq_ceiling": None
        if not math.isfinite(multi_curr_min_ceil)
        else round(multi_curr_min_ceil, 6),
    }

    if observed_snr_sq is not None:
        obs = check_finite_float("observed_snr_sq", observed_snr_sq, low=0.0)
        metrics["observed_snr_sq"] = round(obs, 6)
        if obs > tight_snr_sq_upper:
            verdict: TheoremVerdict = "impossible"
            summary = (
                f"IMPOSSIBLE discrete-time precision: observed SNR^2={obs:.4g} exceeds tight fluctuation-theorem "
                f"TUR ceiling sinh^2(u0)={tight_snr_sq_max:.4g} at dissipation Sigma={sigma:.3f}."
            )
            fix = "Check trajectory reversibility, non-stationarity, or sampling bias; precision violates discrete TUR."
        else:
            verdict = "certified"
            summary = (
                f"Discrete TUR satisfied: observed SNR^2={obs:.4g} <= tight FT ceiling {tight_snr_sq_max:.4g} "
                f"(Sigma={sigma:.3f})."
            )
            fix = "Observed trajectory current precision is thermodynamically consistent."
    else:
        verdict = "certified"
        summary = (
            f"Discrete TUR ceiling at Sigma={sigma:.3f}: max SNR^2={tight_snr_sq_max:.4g} "
            f"(Hasegawa-Van Vu={hasegawa_snr_sq_max:.4g})."
        )
        fix = "Use tight FT discrete TUR (not continuous-time 2/Sigma, which fails in discrete-time dynamics)."

    ref = THEOREM_REGISTRY["discrete_tur_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="tight_ft_max_snr_sq",
        bound_value=float(tight_snr_sq_max),
        exact_rational=f"1/{k_curr - 1}" if k_curr >= 2 else None,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Time-reversal symmetric discrete trajectory involution",
            "Antisymmetric current observable",
        ),
        metrics=metrics,
    )
