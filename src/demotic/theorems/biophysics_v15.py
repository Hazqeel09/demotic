"""Extended Biophysics & Physics Lean-4 Certifiers (`demotic.theorems.biophysics_v15`, Layer 1).

Exact rational (`fractions.Fraction`) and verified numerical oracles mirroring the 8 new
biophysics/physics Lean 4 (v4.34.1) / Mathlib formalizations from ``Hazqeel09/solved`` (commit ``fd7aec0``):
1. ``certify_pocs_projection`` (`Formal/Geometry/POCSProject.lean`)
2. ``certify_symplectic_md`` (`Formal/Physics/SymplecticMD.lean`)
3. ``certify_glycan_shield_lean`` (`Formal/Biophysics/GlycanShield.lean`)
4. ``certify_enzyme_bioavailability`` (`Formal/Biophysics/EnzymeBioavail.lean`)
5. ``certify_msa_covariation`` (`Formal/Stats/MSACovariation.lean`)
6. ``certify_loop_entropy`` (`Formal/Biophysics/LoopEntropy.lean`)
7. ``certify_debye_huckel`` (`Formal/Physics/DebyeHuckel.lean`)
8. ``certify_turing_fisher`` (`Formal/Biophysics/TuringFisher.lean`)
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


def certify_pocs_projection(
    *,
    cos_friedrichs_angle: RationalLike | None = None,
    n_steps: int | None = None,
    relaxation_omega: RationalLike | None = None,
    x_before: Sequence[RationalLike] | None = None,
    x_projected: Sequence[RationalLike] | None = None,
    feasible_ref: Sequence[RationalLike] | None = None,
    target_contraction: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify POCS Fejer monotonicity, Friedrichs contraction c^(2k), and relaxation omega*(2-omega)."""
    if all(
        v is None
        for v in (
            cos_friedrichs_angle,
            n_steps,
            relaxation_omega,
            x_before,
            x_projected,
            feasible_ref,
            target_contraction,
        )
    ):
        raise ValueError(
            "certify_pocs_projection requires at least one explicit parameter "
            "(cos_friedrichs_angle, n_steps, relaxation_omega, target_contraction, "
            "or x_before+x_projected+feasible_ref); refusing to certify bare library defaults."
        )
    fejer_args = (x_before, x_projected, feasible_ref)
    if any(v is not None for v in fejer_args) and not all(v is not None for v in fejer_args):
        raise ValueError(
            "Fejer monotonicity check requires all three of (x_before, x_projected, feasible_ref)."
        )
    c_raw: RationalLike = Fraction(3, 5) if cos_friedrichs_angle is None else cos_friedrichs_angle
    c = to_fraction("cos_friedrichs_angle", c_raw)
    if not (Fraction(0) <= c < Fraction(1)):
        raise ValueError(f"cos_friedrichs_angle must lie in [0, 1), got {c_raw}.")
    k = check_int("n_steps", 16 if n_steps is None else n_steps, low=0)
    w_raw: RationalLike = Fraction(1, 1) if relaxation_omega is None else relaxation_omega
    w = to_fraction("relaxation_omega", w_raw)
    if not (Fraction(0) < w < Fraction(2)):
        raise ValueError(f"relaxation_omega must lie strictly in (0, 2), got {w_raw}.")
    targ_raw: RationalLike = Fraction(1, 100) if target_contraction is None else target_contraction
    targ = to_fraction("target_contraction", targ_raw)
    if targ <= 0:
        raise ValueError("target_contraction must be > 0.")

    contraction = c ** (2 * k)
    descent_coeff = w * (Fraction(2) - w)
    fejer_ok = True
    metrics: dict[str, object] = {
        "cos_friedrichs_angle": float(c),
        "n_steps": k,
        "friedrichs_contraction_factor": float(contraction),
        "friedrichs_contraction_exact": str(contraction),
        "relaxation_omega": float(w),
        "relaxed_descent_coeff": float(descent_coeff),
        "relaxed_descent_exact": str(descent_coeff),
    }

    if x_before is not None and x_projected is not None and feasible_ref is not None:
        if not (len(x_before) == len(x_projected) == len(feasible_ref) and len(x_before) > 0):
            raise ValueError(
                "x_before, x_projected, and feasible_ref must be equal non-empty sequences."
            )
        xb = [to_fraction("x_before", v) for v in x_before]
        xp = [to_fraction("x_projected", v) for v in x_projected]
        yr = [to_fraction("feasible_ref", v) for v in feasible_ref]
        d_py = sum(((a - b) ** 2 for a, b in zip(xp, yr, strict=True)), Fraction(0))
        d_xp = sum(((a - b) ** 2 for a, b in zip(xb, xp, strict=True)), Fraction(0))
        d_xy = sum(((a - b) ** 2 for a, b in zip(xb, yr, strict=True)), Fraction(0))
        fejer_ok = d_py + d_xp <= d_xy
        metrics["fejer_d_py_sq"] = float(d_py)
        metrics["fejer_d_xp_sq"] = float(d_xp)
        metrics["fejer_d_xy_sq"] = float(d_xy)
        metrics["fejer_monotone"] = fejer_ok

    if not fejer_ok:
        verdict: TheoremVerdict = "obstruction"
        summary = "POCS Fejer monotonicity violated: ||p - y||^2 + ||x - p||^2 > ||x - y||^2 (non-convex step overshoot)."
        fix = "Reduce POCS relaxation omega toward 1.0 or damp non-convex steric projection step size."
    elif contraction > targ:
        verdict = "warning"
        summary = (
            f"Friedrichs contraction c^(2k)={float(contraction):.4g} exceeds target {float(targ):.4g} "
            f"after {k} step(s) (omega*(2-omega)={float(descent_coeff):.4f})."
        )
        fix = f"Increase POCS iterations beyond {k} or use exact relaxation omega=1.0."
    else:
        verdict = "certified"
        summary = (
            f"POCS projection certified: Friedrichs contraction={float(contraction):.4g} <= {float(targ):.4g}, "
            f"descent coeff={float(descent_coeff):.4f}."
        )
        fix = "Proceed with SE(3) POCS projection schedule."

    ref = THEOREM_REGISTRY["pocs_projection_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="friedrichs_contraction_factor",
        bound_value=float(contraction),
        exact_rational=str(contraction),
        summary=summary,
        actionable_fix=fix,
        assumptions=("Alternating projections onto convex constraint subspaces",),
        metrics=metrics,
    )


def certify_symplectic_md(
    *,
    max_angular_freq_omega: RationalLike,
    timestep_h: RationalLike,
    x0: RationalLike = Fraction(1, 1),
    v0: RationalLike = Fraction(0, 1),
    langevin_gamma: RationalLike | None = None,
    thermal_vel_var: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify Velocity-Verlet symplectic stability (omega*h < 2), shadow Hamiltonian, and Langevin FDT."""
    w = to_fraction("max_angular_freq_omega", max_angular_freq_omega)
    h = to_fraction("timestep_h", timestep_h)
    if w <= 0 or h <= 0:
        raise ValueError("max_angular_freq_omega and timestep_h must be > 0.")
    x = to_fraction("x0", x0)
    v = to_fraction("v0", v0)

    wh = w * h
    stable = wh < Fraction(2, 1)
    e0 = (v * v + w * w * x * x) / Fraction(2, 1)
    # Exact 1-step Euler vs Velocity-Verlet energy & shadow Hamiltonian
    ex1, ev1 = x + h * v, v - h * w * w * x
    e_euler = (ev1 * ev1 + w * w * ex1 * ex1) / Fraction(2, 1)
    c = Fraction(1, 1) - (wh * wh) / Fraction(2, 1)
    vx1 = c * x + h * v
    vv1 = -w * w * h * (Fraction(1, 1) - (wh * wh) / Fraction(4, 1)) * x + c * v
    h_mod_0 = (
        Fraction(1, 2) * v * v
        + Fraction(1, 2) * w * w * (Fraction(1, 1) - (wh * wh) / Fraction(4, 1)) * x * x
    )
    h_mod_1 = (
        Fraction(1, 2) * vv1 * vv1
        + Fraction(1, 2) * w * w * (Fraction(1, 1) - (wh * wh) / Fraction(4, 1)) * vx1 * vx1
    )

    metrics: dict[str, object] = {
        "omega_h": float(wh),
        "omega_h_exact": str(wh),
        "verlet_stable": stable,
        "initial_energy": float(e0),
        "euler_1step_energy": float(e_euler),
        "shadow_hamiltonian_0": float(h_mod_0),
        "shadow_hamiltonian_1": float(h_mod_1),
        "shadow_hamiltonian_conserved": h_mod_0 == h_mod_1,
    }
    if langevin_gamma is not None and thermal_vel_var is not None:
        g = to_fraction("langevin_gamma", langevin_gamma)
        tv = to_fraction("thermal_vel_var", thermal_vel_var)
        if abs(g) >= 1 or tv <= 0:
            raise ValueError("require |langevin_gamma| < 1 and thermal_vel_var > 0.")
        fdt_var = (Fraction(1, 1) - g * g) * tv
        metrics["langevin_fdt_noise_var"] = float(fdt_var)
        metrics["langevin_fdt_noise_var_exact"] = str(fdt_var)

    if not stable:
        verdict: TheoremVerdict = "obstruction"
        summary = f"Symplectic Verlet stability violated: omega*h={float(wh):.4f} >= 2.0 (guaranteed blowup)."
        fix = f"Reduce MD timestep below h < {float(Fraction(2) / w):.4g} or apply SHAKE/RATTLE H-bond constraints."
    elif wh > Fraction(3, 2):
        verdict = "warning"
        summary = f"MD timestep approaches Verlet stability wall: omega*h={float(wh):.4f} (shadow H conserved={h_mod_0 == h_mod_1})."
        fix = "Halve MD timestep to keep omega*h <= 1.0 and shadow-Hamiltonian drift minimal."
    else:
        verdict = "certified"
        summary = (
            f"Symplectic Velocity-Verlet certified: omega*h={float(wh):.4f} < 2, "
            f"exact shadow Hamiltonian conserved (drift=0)."
        )
        fix = "MD integrator timestep satisfies exact symplectic stability."

    ref = THEOREM_REGISTRY["symplectic_md_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="omega_h",
        bound_value=float(wh),
        exact_rational=str(wh),
        summary=summary,
        actionable_fix=fix,
        assumptions=("Harmonic stiffness upper bound omega on fastest unconstrained bond mode",),
        metrics=metrics,
    )


def certify_glycan_shield_lean(
    *,
    atom_radius_A: RationalLike | None = None,
    probe_radius_A: RationalLike | None = None,
    cone_half_angle_deg: float | None = None,
    total_surface_area_A2: RationalLike | None = None,
    glycan_patch_areas_A2: Sequence[RationalLike] | None = None,
    cleft_center_dist_A: RationalLike | None = None,
    cleft_r1_A: RationalLike | None = None,
    cleft_r2_A: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify Lee-Richards probe inflation, glycan solid-angle fraction, unshielded area floor, and cleft access."""
    if all(
        v is None
        for v in (
            atom_radius_A,
            probe_radius_A,
            cone_half_angle_deg,
            total_surface_area_A2,
            glycan_patch_areas_A2,
            cleft_center_dist_A,
            cleft_r1_A,
            cleft_r2_A,
        )
    ):
        raise ValueError(
            "certify_glycan_shield_lean requires at least one explicit parameter "
            "(total_surface_area_A2, glycan_patch_areas_A2, atom_radius_A, probe_radius_A, "
            "cone_half_angle_deg, or cleft geometry); refusing to certify bare library defaults."
        )
    cleft_args = (cleft_center_dist_A, cleft_r1_A, cleft_r2_A)
    if any(v is not None for v in cleft_args) and not all(v is not None for v in cleft_args):
        raise ValueError(
            "Cleft probe accessibility check requires all three of "
            "(cleft_center_dist_A, cleft_r1_A, cleft_r2_A)."
        )
    ra = to_fraction("atom_radius_A", Fraction(17, 10) if atom_radius_A is None else atom_radius_A)
    rp = to_fraction(
        "probe_radius_A", Fraction(14, 10) if probe_radius_A is None else probe_radius_A
    )
    if ra <= 0 or rp <= 0:
        raise ValueError("atom_radius_A and probe_radius_A must be > 0.")
    alpha_deg = check_finite_float(
        "cone_half_angle_deg",
        55.0 if cone_half_angle_deg is None else cone_half_angle_deg,
        low=0.0,
        high=180.0,
        strict_low=True,
        strict_high=True,
    )
    alpha_rad = math.radians(alpha_deg)
    a_tot = to_fraction(
        "total_surface_area_A2",
        Fraction(1000, 1) if total_surface_area_A2 is None else total_surface_area_A2,
    )
    if a_tot <= 0:
        raise ValueError("total_surface_area_A2 must be > 0.")
    patches = [to_fraction("glycan_patch_area", p) for p in (glycan_patch_areas_A2 or ())]
    if any(p < 0 for p in patches):
        raise ValueError("glycan_patch_areas_A2 entries must be >= 0.")

    inflation = (Fraction(1, 1) + rp / ra) ** 2
    sphere_frac = 0.5 * (1.0 - math.cos(alpha_rad))
    solid_angle_sr = 4.0 * math.pi * sphere_frac
    residual_floor = a_tot - sum(patches, Fraction(0))
    residual_frac = residual_floor / a_tot

    cleft_ok: bool | None = None
    if cleft_center_dist_A is not None and cleft_r1_A is not None and cleft_r2_A is not None:
        d = to_fraction("cleft_center_dist_A", cleft_center_dist_A)
        r1 = to_fraction("cleft_r1_A", cleft_r1_A)
        r2 = to_fraction("cleft_r2_A", cleft_r2_A)
        if r1 <= 0 or r2 <= 0 or d < 0:
            raise ValueError("cleft radii must be > 0 and distance >= 0.")
        cleft_ok = (r1 + r2 + Fraction(2) * rp) <= d

    metrics: dict[str, object] = {
        "probe_area_inflation": float(inflation),
        "probe_area_inflation_exact": str(inflation),
        "glycan_cone_solid_angle_sr": round(solid_angle_sr, 5),
        "glycan_cone_sphere_fraction": round(sphere_frac, 5),
        "residual_unshielded_area_A2": float(residual_floor),
        "residual_unshielded_fraction": float(residual_frac),
        "cleft_probe_accessible": cleft_ok,
    }

    if residual_floor <= 0 or cleft_ok is False:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"Glycan/steric shield obstruction: residual unshielded floor={float(residual_floor):.1f} A^2 "
            f"(cleft_accessible={cleft_ok}, cone covers {100.0 * sphere_frac:.1f}% of sphere)."
        )
        fix = "Re-target epitope to a glycan-free exposed patch via discover_designable_epitopes or switch to a smaller binder/VHH."
    elif residual_frac < Fraction(1, 5):
        verdict = "warning"
        summary = (
            f"Tight glycan window: union-bound unshielded floor is {100.0 * float(residual_frac):.1f}% "
            f"({float(residual_floor):.1f} A^2; probe inflation={float(inflation):.2f}x)."
        )
        fix = "Verify 6 A directional reachability via check_epitope_reachability before launching generation."
    else:
        verdict = "certified"
        summary = (
            f"Glycan shield window certified: unshielded floor={float(residual_floor):.1f} A^2 "
            f"({100.0 * float(residual_frac):.1f}%), cone fraction={100.0 * sphere_frac:.1f}%."
        )
        fix = "Target surface preserves an unshielded approach corridor."

    ref = THEOREM_REGISTRY["glycan_shield_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="residual_unshielded_fraction",
        bound_value=float(residual_frac),
        exact_rational=str(residual_frac),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Lee-Richards rolling-probe geometry and spherical-cap solid-angle occlusion",
        ),
        metrics=metrics,
    )


def certify_enzyme_bioavailability(
    *,
    ki_nM: RationalLike | None = None,
    substrate_conc: RationalLike | None = None,
    km_conc: RationalLike | None = None,
    inhibition_mode: str = "competitive",
    fa: RationalLike | None = None,
    fg: RationalLike | None = None,
    qh_L_per_h: RationalLike | None = None,
    fu: RationalLike | None = None,
    cl_int_L_per_h: RationalLike | None = None,
    hepatic_extraction_eh: RationalLike | None = None,
    min_oral_f: RationalLike | None = None,
) -> TheoremCertificate:
    """Certify exact Cheng-Prusoff IC50-Ki conversion, hepatic extraction E_H, and oral bioavailability F."""
    if all(
        v is None
        for v in (
            ki_nM,
            substrate_conc,
            km_conc,
            fa,
            fg,
            qh_L_per_h,
            fu,
            cl_int_L_per_h,
            hepatic_extraction_eh,
            min_oral_f,
        )
    ):
        raise ValueError(
            "certify_enzyme_bioavailability requires at least one explicit physical parameter "
            "(ki_nM+substrate_conc+km_conc, fa, fg, hepatic_extraction_eh, "
            "qh_L_per_h+fu+cl_int_L_per_h, or min_oral_f); refusing to certify bare library defaults."
        )
    cp_args = (ki_nM, substrate_conc, km_conc)
    if any(v is not None for v in cp_args) and not all(v is not None for v in cp_args):
        raise ValueError(
            "Cheng-Prusoff IC50-Ki conversion requires all three of (ki_nM, substrate_conc, km_conc)."
        )
    cl_args = (qh_L_per_h, fu, cl_int_L_per_h)
    if any(v is not None for v in cl_args) and not all(v is not None for v in cl_args):
        raise ValueError(
            "Well-stirred hepatic extraction requires all three of (qh_L_per_h, fu, cl_int_L_per_h)."
        )
    f_a = to_fraction("fa", Fraction(4, 5) if fa is None else fa)
    f_g = to_fraction("fg", Fraction(9, 10) if fg is None else fg)
    f_min = to_fraction("min_oral_f", Fraction(1, 5) if min_oral_f is None else min_oral_f)
    if not (0 <= f_a <= 1 and 0 <= f_g <= 1 and 0 <= f_min <= 1):
        raise ValueError("fa, fg, and min_oral_f must lie in [0, 1].")

    if hepatic_extraction_eh is not None:
        eh = to_fraction("hepatic_extraction_eh", hepatic_extraction_eh)
        if not (0 <= eh <= 1):
            raise ValueError("hepatic_extraction_eh must lie in [0, 1].")
    elif qh_L_per_h is not None and fu is not None and cl_int_L_per_h is not None:
        qh = to_fraction("qh_L_per_h", qh_L_per_h)
        fu_f = to_fraction("fu", fu)
        cli = to_fraction("cl_int_L_per_h", cl_int_L_per_h)
        if qh <= 0 or fu_f <= 0 or cli <= 0:
            raise ValueError("qh_L_per_h, fu, and cl_int_L_per_h must be > 0.")
        eh = (fu_f * cli) / (qh + fu_f * cli)
    else:
        eh = Fraction(1, 5)

    oral_f = f_a * f_g * (Fraction(1, 1) - eh)
    metrics: dict[str, object] = {
        "fa": float(f_a),
        "fg": float(f_g),
        "hepatic_extraction_eh": float(eh),
        "hepatic_availability": float(Fraction(1, 1) - eh),
        "oral_bioavailability_F": float(oral_f),
        "oral_bioavailability_exact": str(oral_f),
    }

    if ki_nM is not None and substrate_conc is not None and km_conc is not None:
        ki = to_fraction("ki_nM", ki_nM)
        s = to_fraction("substrate_conc", substrate_conc)
        km = to_fraction("km_conc", km_conc)
        if ki <= 0 or s <= 0 or km <= 0:
            raise ValueError("ki_nM, substrate_conc, and km_conc must be > 0.")
        if inhibition_mode == "competitive":
            ic50 = ki * (Fraction(1, 1) + s / km)
        elif inhibition_mode == "uncompetitive":
            ic50 = ki * (Fraction(1, 1) + km / s)
        else:
            raise ValueError("inhibition_mode must be 'competitive' or 'uncompetitive'.")
        metrics["cheng_prusoff_ic50_nM"] = float(ic50)
        metrics["cheng_prusoff_ic50_exact"] = str(ic50)
        metrics["inhibition_mode"] = inhibition_mode

    if oral_f < f_min:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"Oral bioavailability wall breached: F={100.0 * float(oral_f):.1f}% < target {100.0 * float(f_min):.1f}% "
            f"(E_H={100.0 * float(eh):.1f}%)."
        )
        fix = "Reduce intrinsic hepatic clearance CL_int, raise f_a/f_g permeability, or switch to IV/SC biologic dosing."
    else:
        verdict = "certified"
        summary = (
            f"Enzyme/bioavailability certified: oral F={100.0 * float(oral_f):.1f}% >= {100.0 * float(f_min):.1f}% "
            f"(E_H={100.0 * float(eh):.1f}%)."
        )
        fix = "Candidate satisfies first-pass oral bioavailability ceiling."

    ref = THEOREM_REGISTRY["enzyme_bioavailability_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="oral_bioavailability_F",
        bound_value=float(oral_f),
        exact_rational=str(oral_f),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Well-stirred hepatic clearance model and steady-state Michaelis-Menten kinetics",
        ),
        metrics=metrics,
    )


def certify_msa_covariation(
    *,
    cluster_sizes: Sequence[RationalLike],
    sample_corr_r: RationalLike = Fraction(3, 5),
    r12: float | None = None,
    r23: float | None = None,
    r13: float | None = None,
    true_contacts: RationalLike | None = None,
    bg_fp: RationalLike | None = None,
    trans_fp: RationalLike | None = None,
    min_neff: RationalLike = Fraction(32, 1),
) -> TheoremCertificate:
    """Certify MSA effective depth N_eff, Schur precision, sampling variance, and transitive PPV inflation."""
    if not cluster_sizes:
        raise ValueError("cluster_sizes must be non-empty.")
    cs = [to_fraction("cluster_size", m) for m in cluster_sizes]
    if any(m < 1 for m in cs):
        raise ValueError("Every MSA cluster size m_i must satisfy m_i >= 1.")
    n_eff = sum((Fraction(1, 1) / m for m in cs), Fraction(0))
    r = to_fraction("sample_corr_r", sample_corr_r)
    if r * r >= 1:
        raise ValueError("sample_corr_r must satisfy r^2 < 1.")
    min_n = to_fraction("min_neff", min_neff)

    det = Fraction(1, 1) - r * r
    theta_11 = Fraction(1, 1) / det
    theta_12 = -r / det
    corr_var = (det * det) / n_eff

    metrics: dict[str, object] = {
        "n_sequences_raw": len(cs),
        "n_eff": float(n_eff),
        "n_eff_exact": str(n_eff),
        "schur_theta_11": float(theta_11),
        "schur_theta_12": float(theta_12),
        "correlation_sampling_var": float(corr_var),
        "correlation_sampling_std": round(math.sqrt(float(corr_var)), 5),
    }
    if r12 is not None and r23 is not None and r13 is not None:
        if not (-1.0 < r12 < 1.0 and -1.0 < r23 < 1.0):
            raise ValueError("r12 and r23 must lie in (-1, 1).")
        pcorr = (r13 - r12 * r23) / math.sqrt((1.0 - r12 * r12) * (1.0 - r23 * r23))
        metrics["partial_corr_r13_given_2"] = round(pcorr, 5)
    if true_contacts is not None and bg_fp is not None and trans_fp is not None:
        tc = to_fraction("true_contacts", true_contacts)
        bf = to_fraction("bg_fp", bg_fp)
        tf = to_fraction("trans_fp", trans_fp)
        if tc <= 0 or bf < 0 or tf <= 0:
            raise ValueError("true_contacts > 0, bg_fp >= 0, trans_fp > 0 required.")
        ppv_direct = tc / (tc + bf)
        ppv_full = tc / (tc + bf + tf)
        metrics["ppv_direct"] = float(ppv_direct)
        metrics["ppv_full"] = float(ppv_full)
        metrics["ppv_direct_over_full"] = float(ppv_direct / ppv_full)

    if n_eff < min_n:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"MSA covariation starved: N_eff={float(n_eff):.2f} < {float(min_n):.1f} "
            f"(corr sampling std={math.sqrt(float(corr_var)):.3f}; single-seq/shallow-MSA regime)."
        )
        fix = "Run full metagenomic MSA search (Jackhmmer/MMseqs2) or inject orthogonal template/physics information."
    else:
        verdict = "certified"
        summary = (
            f"MSA covariation depth certified: N_eff={float(n_eff):.2f} >= {float(min_n):.1f}, "
            f"corr sampling std={math.sqrt(float(corr_var)):.4f}."
        )
        fix = "Evolutionary covariation stream has sufficient effective depth."

    ref = THEOREM_REGISTRY["msa_covariation_barriers"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="n_eff",
        bound_value=float(n_eff),
        exact_rational=str(n_eff),
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Sequence-similarity cluster reweighting and Gaussian graphical precision inversion",
        ),
        metrics=metrics,
    )


def certify_loop_entropy(
    *,
    loop_length_residues: int,
    temperature_K: float = 310.0,
    gas_r_kcal_mol_K: float = 0.00198720425864083,
    dhm_kcal_mol: float | None = None,
    tm_K: float | None = None,
    dcp_kcal_mol_K: float | None = None,
    ddg_kcal_mol: RationalLike | None = None,
    dsm_kcal_mol_K: RationalLike | None = None,
    max_closure_penalty_kcal_mol: float = 3.5,
) -> TheoremCertificate:
    """Certify Jacobson-Stockmayer loop-closure entropy, cyclization ddG, and Gibbs-Helmholtz stability."""
    n = check_int("loop_length_residues", loop_length_residues, low=1)
    t = check_finite_float("temperature_K", temperature_K, low=1.0)
    r_gas = check_finite_float("gas_r_kcal_mol_K", gas_r_kcal_mol_K, low=1e-9)
    cap = check_finite_float("max_closure_penalty_kcal_mol", max_closure_penalty_kcal_mol, low=0.0)

    d_s = -1.5 * r_gas * math.log(float(n))
    t_ds_penalty = -t * d_s  # >= 0 entropic cost of closing loop of length n
    metrics: dict[str, object] = {
        "loop_length_residues": n,
        "temperature_K": t,
        "loop_closure_entropy_kcal_mol_K": round(d_s, 6),
        "cyclization_free_energy_kcal_mol": round(t_ds_penalty, 4),
    }

    exact_rat: str | None = None
    if ddg_kcal_mol is not None and dsm_kcal_mol_K is not None:
        ddg_f = to_fraction("ddg_kcal_mol", ddg_kcal_mol)
        dsm_f = to_fraction("dsm_kcal_mol_K", dsm_kcal_mol_K)
        if ddg_f <= 0 or dsm_f <= 0:
            raise ValueError("ddg_kcal_mol and dsm_kcal_mol_K must be > 0.")
        dtm = ddg_f / dsm_f
        metrics["linear_delta_tm_K"] = float(dtm)
        exact_rat = str(dtm)

    gh_dg: float | None = None
    if dhm_kcal_mol is not None and tm_K is not None and dcp_kcal_mol_K is not None:
        if tm_K <= 0.0 or dcp_kcal_mol_K <= 0.0:
            raise ValueError("tm_K and dcp_kcal_mol_K must be > 0.")
        gh_dg = dhm_kcal_mol * (1.0 - t / tm_K) - dcp_kcal_mol_K * (
            (tm_K - t) + t * math.log(t / tm_K)
        )
        ts = tm_K * math.exp(-dhm_kcal_mol / (tm_K * dcp_kcal_mol_K))
        metrics["gibbs_helmholtz_dG_kcal_mol"] = round(gh_dg, 4)
        metrics["max_stability_temp_K"] = round(ts, 2)

    if gh_dg is not None and gh_dg <= 0.0:
        verdict: TheoremVerdict = "obstruction"
        summary = f"Thermostability obstruction: Gibbs-Helmholtz dG({t:.0f} K)={gh_dg:.2f} <= 0 kcal/mol (unfolded)."
        fix = (
            "Introduce disulfide/cyclization bridge or rigidify long flexible loops to increase Tm."
        )
    elif t_ds_penalty > cap:
        verdict = "warning"
        summary = (
            f"High Jacobson-Stockmayer loop entropy cost: L={n} incurs T*dS={t_ds_penalty:.2f} kcal/mol "
            f"(exceeds {cap:.2f} kcal/mol ceiling)."
        )
        fix = "Shorten CDR/linker loop or staple with proline/disulfide pre-organization."
    else:
        verdict = "certified"
        summary = (
            f"Loop closure entropy certified: L={n} incurs {t_ds_penalty:.2f} kcal/mol "
            f"(<= {cap:.2f} kcal/mol ceiling)."
        )
        fix = "Loop length and folding thermostability lie inside physical bounds."

    ref = THEOREM_REGISTRY["loop_entropy_thermostability"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="cyclization_free_energy_kcal_mol",
        bound_value=t_ds_penalty,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Gaussian chain Jacobson-Stockmayer loop closure and constant-DeltaCp Gibbs-Helmholtz model",
        ),
        metrics=metrics,
    )


def certify_debye_huckel(
    *,
    ionic_strength_M: float | None = None,
    debye_const_A_sqrtM: float | None = None,
    cutoff_r_A: float | None = None,
    max_abs_charge_prod: float | None = None,
    dielectric_eff: float | None = None,
    coulomb_const_kcal_A: float | None = None,
    bjerrum_length_A: RationalLike | None = None,
    charge_spacing_A: RationalLike | None = None,
    max_cutoff_tail: float | None = None,
) -> TheoremCertificate:
    """Certify Debye screening length, physical Yukawa cutoff energy tail (kcal/mol), and Manning condensation."""
    # Refuse zero-argument calls uniformly across all 64 theorem certifiers rather than relying
    # on incidental default parameter combinations (e.g. r_cut=12 A producing verdict='warning').
    if all(
        v is None
        for v in (
            ionic_strength_M,
            debye_const_A_sqrtM,
            cutoff_r_A,
            max_abs_charge_prod,
            dielectric_eff,
            coulomb_const_kcal_A,
            bjerrum_length_A,
            charge_spacing_A,
            max_cutoff_tail,
        )
    ):
        raise ValueError(
            "certify_debye_huckel requires at least one explicit physical parameter "
            "(ionic_strength_M, cutoff_r_A, dielectric_eff, charge_spacing_A, etc.); "
            "refusing to evaluate bare library defaults."
        )
    ion = check_finite_float(
        "ionic_strength_M", 0.15 if ionic_strength_M is None else ionic_strength_M, low=1e-6
    )
    c_deb = check_finite_float(
        "debye_const_A_sqrtM",
        3.04 if debye_const_A_sqrtM is None else debye_const_A_sqrtM,
        low=1e-6,
    )
    r_cut = check_finite_float("cutoff_r_A", 12.0 if cutoff_r_A is None else cutoff_r_A, low=1e-3)
    q_abs = check_finite_float(
        "max_abs_charge_prod",
        1.0 if max_abs_charge_prod is None else max_abs_charge_prod,
        low=0.0,
    )
    eps_eff = check_finite_float(
        "dielectric_eff", 16.0 if dielectric_eff is None else dielectric_eff, low=1e-6
    )
    k_coul = check_finite_float(
        "coulomb_const_kcal_A",
        332.0637 if coulomb_const_kcal_A is None else coulomb_const_kcal_A,
        low=1e-6,
    )
    tail_lim = check_finite_float(
        "max_cutoff_tail", 0.25 if max_cutoff_tail is None else max_cutoff_tail, low=1e-9
    )
    bjerrum_eff: RationalLike = Fraction(71, 10) if bjerrum_length_A is None else bjerrum_length_A

    lambda_d = c_deb / math.sqrt(ion)
    kappa = 1.0 / lambda_d  # inverse Debye screening length (A^-1)
    tail_inv_A = q_abs * math.exp(-kappa * r_cut) / r_cut
    prefactor_kcal_A = k_coul / eps_eff
    tail_kcal_mol = prefactor_kcal_A * tail_inv_A

    metrics: dict[str, object] = {
        "ionic_strength_M": ion,
        "dielectric_eff": eps_eff,
        "coulomb_prefactor_kcal_A": round(prefactor_kcal_A, 4),
        "debye_length_A": round(lambda_d, 4),
        "kappa_inv_A": round(kappa, 5),
        "cutoff_r_A": r_cut,
        "cutoff_tail_inv_A": round(tail_inv_A, 6),
        "cutoff_tail_kcal_mol": round(tail_kcal_mol, 6),
        "cutoff_tail_ceiling": round(tail_kcal_mol, 6),
    }

    exact_rat: str | None = None
    if charge_spacing_A is not None:
        lb = to_fraction("bjerrum_length_A", bjerrum_eff)
        b = to_fraction("charge_spacing_A", charge_spacing_A)
        if lb <= 0 or b <= 0:
            raise ValueError("bjerrum_length_A and charge_spacing_A must be > 0.")
        xi = lb / b
        if xi <= 1:
            cond_frac = Fraction(0, 1)
            eff_frac = Fraction(1, 1)
        else:
            eff_frac = Fraction(1, 1) / xi
            cond_frac = Fraction(1, 1) - eff_frac
        metrics["manning_xi"] = float(xi)
        metrics["manning_condensed_fraction"] = float(cond_frac)
        metrics["manning_effective_charge_fraction"] = float(eff_frac)
        exact_rat = str(eff_frac)

    if tail_kcal_mol > tail_lim:
        verdict: TheoremVerdict = "warning"
        summary = (
            f"Electrostatic cutoff truncation tail={tail_kcal_mol:.4g} kcal/mol > {tail_lim:.4g} kcal/mol "
            f"at r_c={r_cut:.1f} A (eps_eff={eps_eff:.1f}, lambda_D={lambda_d:.2f} A at I={ion:.3f} M)."
        )
        fix = f"Increase electrostatic cutoff beyond {max(r_cut + 4.0, 3.0 * lambda_d):.1f} A or use PME long-range electrostatics."
    else:
        verdict = "certified"
        summary = (
            f"Debye-Huckel screening certified: lambda_D={lambda_d:.2f} A (I={ion:.3f} M), "
            f"cutoff energy tail={tail_kcal_mol:.4g} kcal/mol <= {tail_lim:.4g} kcal/mol."
        )
        fix = "Screened electrostatic truncation error lies within energy tolerance."

    ref = THEOREM_REGISTRY["debye_huckel_electrostatics"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="debye_length_A",
        bound_value=lambda_d,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=(
            "Linearized Poisson-Boltzmann screening and cylindrical Manning polyelectrolyte line charge",
        ),
        metrics=metrics,
    )


def certify_turing_fisher(
    *,
    diffusion_D: float,
    growth_or_clearance_r: float,
    du: RationalLike | None = None,
    dv: RationalLike | None = None,
    j_a: RationalLike | None = None,
    j_b: RationalLike | None = None,
    j_c: RationalLike | None = None,
    j_d: RationalLike | None = None,
    min_penetration_speed: float = 0.0,
) -> TheoremCertificate:
    """Certify Fisher-KPP spatial wave speed c* = 2*sqrt(D*r) and Turing reaction-diffusion bifurcation."""
    d_coef = check_finite_float("diffusion_D", diffusion_D, low=1e-12)
    r_rate = check_finite_float("growth_or_clearance_r", growth_or_clearance_r, low=1e-12)
    min_c = check_finite_float("min_penetration_speed", min_penetration_speed, low=0.0)

    c_star = 2.0 * math.sqrt(d_coef * r_rate)
    lam_star = -math.sqrt(r_rate / d_coef)
    metrics: dict[str, object] = {
        "diffusion_D": d_coef,
        "growth_or_clearance_r": r_rate,
        "fisher_kpp_min_speed": round(c_star, 6),
        "fisher_kpp_decay_rate": round(lam_star, 6),
    }

    exact_rat: str | None = None
    turing_unstable = False
    if (
        du is not None
        and dv is not None
        and j_a is not None
        and j_b is not None
        and j_c is not None
        and j_d is not None
    ):
        du_f = to_fraction("du", du)
        dv_f = to_fraction("dv", dv)
        a_f = to_fraction("j_a", j_a)
        b_f = to_fraction("j_b", j_b)
        c_f = to_fraction("j_c", j_c)
        d_f = to_fraction("j_d", j_d)
        det_j = a_f * d_f - b_f * c_f
        if du_f <= 0 or dv_f <= 0 or det_j <= 0:
            raise ValueError("du > 0, dv > 0, and det(J) > 0 required for Turing check.")
        qc = (dv_f * a_f + du_f * d_f) / (Fraction(2, 1) * du_f * dv_f)
        margin = float(dv_f * a_f + du_f * d_f) - 2.0 * math.sqrt(float(du_f * dv_f * det_j))
        turing_unstable = margin > 0.0 and qc > 0
        metrics["turing_critical_q_sq"] = float(qc)
        metrics["turing_onset_margin"] = round(margin, 6)
        metrics["turing_pattern_unstable"] = turing_unstable
        exact_rat = str(qc)

    if c_star < min_c:
        verdict: TheoremVerdict = "obstruction"
        summary = (
            f"Spatial transport wall: Fisher-KPP speed c*={c_star:.4g} < required {min_c:.4g}."
        )
        fix = "Decrease hydrodynamic radius (e.g. miniprotein/VHH vs IgG) or lower binding-site barrier affinity."
    elif turing_unstable:
        verdict = "warning"
        summary = (
            f"Turing reaction-diffusion instability detected (margin={metrics['turing_onset_margin']}); "
            f"Fisher-KPP speed c*={c_star:.4g}."
        )
        fix = "Expect spatially heterogeneous patchy distribution in TME; monitor spatial coverage rather than bulk concentration."
    else:
        verdict = "certified"
        summary = f"Reaction-diffusion transport certified: Fisher-KPP wave speed c*={c_star:.4g}."
        fix = "Spatial transport dynamics satisfy penetration speed criteria."

    ref = THEOREM_REGISTRY["turing_fisher_transport"]
    return TheoremCertificate(
        theorem_id=ref.theorem_id,
        lean_module=ref.lean_module,
        verdict=verdict,
        headline_metric="fisher_kpp_min_speed",
        bound_value=c_star,
        exact_rational=exact_rat,
        summary=summary,
        actionable_fix=fix,
        assumptions=("Continuum reaction-diffusion transport in homogeneous tissue domain",),
        metrics=metrics,
    )
