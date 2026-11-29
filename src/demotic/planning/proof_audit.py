"""Unified Proof-Carrying Macromolecular Design Autopilot (`demotic.planning.proof_audit`).

Unifies all 13 Lean-4 / Mathlib kernel-verified theorem families (`demotic.theorems`) with
directional GlycoSHIELD cone checks, strict ``hard_forbidden > required > soft_forbidden``
precedence, and raw-vs-relaxed coordinate hygiene into ONE foolproof audit call that returns:

- A hard epistemic verdict (``certified`` / ``warning`` / ``refused`` / ``impossible``),
- Itemized machine-checked ``TheoremCertificate``s with exact Lean 4 module provenance,
- Severity-ranked blockers with mechanism-specific fixes, and
- A concrete, ready-to-execute ``next_tool_call`` so even a weak LLM orchestrator cannot
  waste GPU compute on mathematically impossible or statistically underpowered campaigns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.planning.spec_audit import (
    BinderGlycanClashReport,
    DesignSpecAuditReport,
    GlycanShieldReport,
    audit_design_spec,
    check_binder_glycan_clash,
    compute_glycan_cone_mask,
)
from demotic.theorems import (
    TheoremCertificate,
    TheoremVerdict,
    certify_distribution_shift,
    certify_fep_bar_overlap,
    certify_fwer_draws,
    certify_goodhart_risk,
    certify_portfolio_correlation,
    certify_sample_complexity,
    certify_selectivity_barrier,
    certify_separability_ceiling,
    certify_smc_steering,
)

_VERDICT_RANK: dict[TheoremVerdict, int] = {
    "certified": 0,
    "warning": 1,
    "refused": 2,
    "impossible": 3,
}


@dataclass(frozen=True)
class ProofBlocker:
    """Single mathematically or physically certified campaign blocker with a direct remedy."""

    source: str
    severity: TheoremVerdict
    lean_module: str
    message: str
    actionable_fix: str
    recommended_tool: str

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "severity": self.severity,
            "lean_module": self.lean_module,
            "message": self.message,
            "actionable_fix": self.actionable_fix,
            "recommended_tool": self.recommended_tool,
        }


@dataclass(frozen=True)
class ProofCarryingAuditReport:
    """Comprehensive proof-carrying pre-flight / campaign audit with foolproof next action."""

    verdict: TheoremVerdict
    certified: bool
    n_certificates: int
    n_blockers: int
    certificates: dict[str, TheoremCertificate]
    blockers: tuple[ProofBlocker, ...]
    next_tool_call: dict[str, object]
    summary: str
    glycan_shield: GlycanShieldReport | None = None
    binder_glycan_clash: BinderGlycanClashReport | None = None
    spec_audit: DesignSpecAuditReport | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "certified": self.certified,
            "n_certificates": self.n_certificates,
            "n_blockers": self.n_blockers,
            "certificates": {k: v.to_dict() for k, v in self.certificates.items()},
            "blockers": [b.to_dict() for b in self.blockers],
            "next_tool_call": dict(self.next_tool_call),
            "summary": self.summary,
            "glycan_shield": self.glycan_shield.to_dict() if self.glycan_shield is not None else None,
            "binder_glycan_clash": (
                self.binder_glycan_clash.to_dict() if self.binder_glycan_clash is not None else None
            ),
            "spec_audit": self.spec_audit.to_dict() if self.spec_audit is not None else None,
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Proof-Carrying Design Audit",
            "",
            f"- **Overall Verdict:** `{self.verdict.upper()}` (`certified={self.certified}`)",
            f"- **Certificates Evaluated:** `{self.n_certificates}` | **Blockers:** `{self.n_blockers}`",
            f"- **Summary:** {self.summary}",
            f"- **Recommended Next Tool:** `{self.next_tool_call.get('tool')}` — {self.next_tool_call.get('reason')}",
        ]
        if self.certificates:
            lines.extend(
                [
                    "",
                    "## Machine-Checked Theorem Certificates",
                    "",
                    "| Certificate | Verdict | Headline Bound | Lean 4 Module | Summary |",
                    "| :--- | :--- | ---: | :--- | :--- |",
                ]
            )
            for name, cert in self.certificates.items():
                lines.append(
                    f"| `{name}` | **{cert.verdict.upper()}** | `{cert.bound_value:.4g}` | "
                    f"`{cert.lean_module}` | {cert.summary} |"
                )
        if self.blockers:
            lines.extend(["", "## Ranked Blockers & Remedies", ""])
            for idx, blk in enumerate(self.blockers, start=1):
                lines.append(
                    f"{idx}. **[{blk.severity.upper()}] `{blk.source}`**: {blk.message} "
                    f"-> *{blk.actionable_fix}* (tool: `{blk.recommended_tool}`)"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


_TOOL_BY_CERT: dict[str, str] = {
    "spherical_separation": "repair_design_spec",
    "sample_complexity": "check_bench_power",
    "fwer_draws": "screen_and_confirm",
    "separability_ceiling": "certify_descriptor",
    "portfolio_correlation": "select_hit_portfolio",
    "goodhart_risk": "check_ranking_fragility",
    "selectivity_barrier": "specificity_margin",
    "distribution_shift": "propose_next_round",
    "fep_bar_overlap": "run_md_stability",
    "smc_steering": "steer_pose",
}


def proof_carrying_audit(
    *,
    # 1. Structural geometry, spec & directional GlycoSHIELD inputs
    target_pose: Pose | None = None,
    complex_pose: Pose | None = None,
    target_chains: Sequence[str] | None = None,
    binder_chains: Sequence[str] | None = None,
    required_epitope: Sequence[str] = (),
    forbidden_patches: Sequence[str] = (),
    hard_forbidden: Sequence[str] = (),
    auto_shield_glycans: bool = True,
    explicit_glycan_sites: Sequence[str] = (),
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    # 2. Sample-complexity / calibration bench inputs
    bench_alpha: float | None = None,
    bench_delta: float = 0.05,
    n_observed_negatives: int | None = None,
    observed_fp: int = 0,
    # 3. Cohort simultaneous-FWER draw inputs
    n_designs: int | None = None,
    sigma_w: float | None = None,
    threshold_margin: float | None = None,
    fwer_delta: float = 0.05,
    observed_draws: int | None = None,
    # 4. Ranking separability / synthetic-decoy inputs
    prevalence_pi: float | None = None,
    tv_distance: float | None = None,
    observed_roc_auc: float | None = None,
    # 5. Correlated portfolio saturation inputs
    p_hit: float | None = None,
    portfolio_correlation_rho: float | None = None,
    portfolio_k: int | None = None,
    target_hit_prob: float | None = None,
    # 6. Goodhart & echo-chamber risk inputs
    proxy_error_std: float | None = None,
    selection_fraction: float | None = None,
    p_base: Sequence[float] | None = None,
    q_selected: Sequence[float] | None = None,
    n_proxies: int = 1,
    proxy_correlation: float = 0.0,
    max_tolerable_drift: float | None = None,
    # 7. Hopfield selectivity / kinetic proofreading inputs
    single_site_kd_ratio: float | None = None,
    theta_on: float = 0.90,
    theta_off: float = 0.01,
    current_valency: int = 1,
    nonequilibrium_affinity_kbt: float | None = None,
    # 8. Distribution shift & target anchoring inputs
    p_source: Sequence[float] | None = None,
    q_target: Sequence[float] | None = None,
    n_source_samples: int = 100,
    anchor_lambda: float | None = None,
    # 9. FEP / BAR overlap inputs
    fep_delta_u_fwd: Sequence[float] | None = None,
    fep_delta_u_rev: Sequence[float] | None = None,
    # 10. SMC / Feynman-Kac steering inputs
    smc_log_weights: Sequence[float] | None = None,
    # 11. Raw-vs-relaxed coordinate hygiene inputs
    geometry_source: Literal["raw", "relaxed"] | None = None,
    raw_clashscore: float | None = None,
    raw_dg_separated: float | None = None,
) -> ProofCarryingAuditReport:
    """Run all applicable machine-checked Lean-4 theorem certificates and physical guards in one call.

    Any subset of inputs may be provided; every populated domain runs its exact kernel-checked
    obstruction/certification theorem and contributes to the global verdict lattice
    (``impossible > refused > warning > certified``) and foolproof ``next_tool_call``.
    """
    certs: dict[str, TheoremCertificate] = {}
    blockers: list[ProofBlocker] = []

    glycan_shield: GlycanShieldReport | None = None
    binder_clash: BinderGlycanClashReport | None = None
    spec_rep: DesignSpecAuditReport | None = None

    # 1. Structural GlycoSHIELD cones, hard_forbidden precedence & Spherical Separation
    if target_pose is not None:
        glycan_shield = compute_glycan_cone_mask(
            target_pose,
            target_chains=target_chains,
            explicit_sites=explicit_glycan_sites,
        )
        eff_hard_forb = list(hard_forbidden)
        if auto_shield_glycans and glycan_shield.masked_target_residues:
            eff_hard_forb = list(dict.fromkeys([*eff_hard_forb, *glycan_shield.masked_target_residues]))
        if required_epitope or forbidden_patches or eff_hard_forb:
            spec_rep = audit_design_spec(
                target_pose,
                required_epitope=required_epitope,
                forbidden_patches=forbidden_patches,
                hard_forbidden=eff_hard_forb,
                min_sep_A=min_sep_A,
                max_paratope_span_A=max_paratope_span_A,
            )
            if spec_rep.spherical_certificate is not None:
                certs["spherical_separation"] = spec_rep.spherical_certificate
            if not spec_rep.satisfiable:
                blockers.append(
                    ProofBlocker(
                        source="design_spec_satisfiability",
                        severity="impossible",
                        lean_module="Formal/Geometry/SphericalSeparation.lean",
                        message=spec_rep.summary,
                        actionable_fix="Run `repair_design_spec` respecting `hard_forbidden > required > soft_forbidden`.",
                        recommended_tool="repair_design_spec",
                    )
                )
            elif spec_rep.dropped_required:
                blockers.append(
                    ProofBlocker(
                        source="design_spec_reconciliation",
                        severity="warning",
                        lean_module="Formal/Geometry/SphericalSeparation.lean",
                        message=(
                            f"{len(spec_rep.dropped_required)} required residue(s) conflict with "
                            "forbidden/glycan patches or are deeply buried."
                        ),
                        actionable_fix="Use `repair_design_spec` to obtain a SHA-256-verified reachable epitope.",
                        recommended_tool="repair_design_spec",
                    )
                )

    if complex_pose is not None:
        if not binder_chains:
            raise ValueError("complex_pose requires binder_chains to evaluate binder-vs-glycan-cone clash.")
        eff_t_chains = (
            list(target_chains)
            if target_chains
            else [c for c in complex_pose.chains if c not in set(binder_chains)]
        )
        if not eff_t_chains:
            raise ValueError("Could not infer target_chains from complex_pose; specify target_chains explicitly.")
        binder_clash = check_binder_glycan_clash(
            complex_pose,
            target_chains=eff_t_chains,
            binder_chains=binder_chains,
            explicit_sites=explicit_glycan_sites,
        )
        if binder_clash.verdict == "clashing":
            blockers.append(
                ProofBlocker(
                    source="binder_glycan_cone_clash",
                    severity="refused",
                    lean_module="GlycoSHIELD (CG->ND2 directional cone)",
                    message=binder_clash.summary,
                    actionable_fix=(
                        "Reject or re-target away from the clashing glycan cone; pass "
                        "`compute_glycan_cone_mask().masked_target_residues` as `hard_forbidden`."
                    ),
                    recommended_tool="repair_design_spec",
                )
            )
        elif binder_clash.verdict == "marginal":
            blockers.append(
                ProofBlocker(
                    source="binder_glycan_cone_proximity",
                    severity="warning",
                    lean_module="GlycoSHIELD (CG->ND2 directional cone)",
                    message=binder_clash.summary,
                    actionable_fix="Verify glycosylation occupancy on native antigen or shift epitope outward.",
                    recommended_tool="check_glycan_shield",
                )
            )

    # 2. Sample-complexity certification
    if bench_alpha is not None or n_observed_negatives is not None:
        certs["sample_complexity"] = certify_sample_complexity(
            alpha=0.05 if bench_alpha is None else bench_alpha,
            delta=bench_delta,
            n_observed_negatives=n_observed_negatives,
            observed_fp=observed_fp,
        )

    # 3. Simultaneous-FWER draw complexity (fail loud on partial domain group!)
    fwer_fields = (n_designs, sigma_w, threshold_margin)
    if any(x is not None for x in fwer_fields):
        if not all(x is not None for x in fwer_fields):
            raise ValueError(
                "FWER draw audit requires ALL three of (n_designs, sigma_w, threshold_margin); "
                f"got n_designs={n_designs!r}, sigma_w={sigma_w!r}, threshold_margin={threshold_margin!r}."
            )
        assert n_designs is not None and sigma_w is not None and threshold_margin is not None
        certs["fwer_draws"] = certify_fwer_draws(
            n_designs=n_designs,
            sigma=sigma_w,
            margin=threshold_margin,
            delta=fwer_delta,
            observed_draws=observed_draws,
        )

    # 4. Ranking separability ceiling (fail loud on partial domain group!)
    if (prevalence_pi is not None) != (tv_distance is not None):
        raise ValueError(
            "Separability ceiling audit requires BOTH prevalence_pi and tv_distance; "
            f"got prevalence_pi={prevalence_pi!r}, tv_distance={tv_distance!r}."
        )
    if prevalence_pi is not None and tv_distance is not None:
        certs["separability_ceiling"] = certify_separability_ceiling(
            pi=prevalence_pi,
            tv_distance=tv_distance,
            observed_roc_auc=observed_roc_auc,
        )

    # 5. Correlated portfolio saturation (fail loud on partial domain group!)
    port_fields = (p_hit, portfolio_correlation_rho, portfolio_k)
    if any(x is not None for x in port_fields):
        if not all(x is not None for x in port_fields):
            raise ValueError(
                "Portfolio correlation audit requires ALL three of (p_hit, portfolio_correlation_rho, portfolio_k); "
                f"got p_hit={p_hit!r}, rho={portfolio_correlation_rho!r}, k={portfolio_k!r}."
            )
        assert p_hit is not None and portfolio_correlation_rho is not None and portfolio_k is not None
        certs["portfolio_correlation"] = certify_portfolio_correlation(
            p_hit=p_hit,
            correlation_rho=portfolio_correlation_rho,
            k=portfolio_k,
            target_hit_prob=target_hit_prob,
        )

    # 6. Goodhart risk & echo-chamber floor (fail loud on partial domain group!)
    has_gh_dist = selection_fraction is not None or (p_base is not None and q_selected is not None)
    if proxy_error_std is not None and not has_gh_dist:
        raise ValueError(
            "Goodhart audit with proxy_error_std requires either selection_fraction or (p_base, q_selected)."
        )
    if has_gh_dist and proxy_error_std is None:
        raise ValueError("Goodhart audit with selection_fraction/(p_base, q_selected) requires proxy_error_std.")
    if proxy_error_std is not None and has_gh_dist:
        certs["goodhart_risk"] = certify_goodhart_risk(
            proxy_error_std=proxy_error_std,
            p_base=p_base,
            q_selected=q_selected,
            selection_fraction=selection_fraction,
            n_proxies=n_proxies,
            proxy_correlation=proxy_correlation,
            max_tolerable_drift=max_tolerable_drift,
        )

    # 7. Hopfield equilibrium selectivity & kinetic proofreading barrier
    if single_site_kd_ratio is not None:
        certs["selectivity_barrier"] = certify_selectivity_barrier(
            single_site_kd_ratio=single_site_kd_ratio,
            theta_on=theta_on,
            theta_off=theta_off,
            current_valency=current_valency,
            nonequilibrium_affinity_kbt=nonequilibrium_affinity_kbt,
        )

    # 8. Distribution shift & target-domain anchoring (fail loud on partial domain group!)
    if (p_source is not None) != (q_target is not None):
        raise ValueError("Distribution shift audit requires BOTH p_source and q_target.")
    if p_source is not None and q_target is not None:
        certs["distribution_shift"] = certify_distribution_shift(
            p_source=p_source,
            q_target=q_target,
            n_source_samples=n_source_samples,
            anchor_lambda=anchor_lambda,
        )

    # 9. FEP / BAR overlap
    if fep_delta_u_fwd is not None:
        certs["fep_bar_overlap"] = certify_fep_bar_overlap(
            delta_u_fwd=fep_delta_u_fwd,
            delta_u_rev=fep_delta_u_rev,
        )

    # 10. SMC / Feynman-Kac steering ESS
    if smc_log_weights is not None:
        certs["smc_steering"] = certify_smc_steering(log_weights=smc_log_weights)

    # 11. Raw-vs-relaxed coordinate hygiene check
    if geometry_source == "raw" and (
        (raw_clashscore is not None and float(raw_clashscore) > 15.0)
        or (raw_dg_separated is not None and float(raw_dg_separated) > 0.0)
    ):
        blockers.append(
            ProofBlocker(
                source="unrelaxed_coordinates_hygiene",
                severity="warning",
                lean_module="Biophysical Coordinate Hygiene",
                message=(
                    f"Raw unrelaxed coordinates reported elevated clashscore ({raw_clashscore}) or "
                    f"positive dG_separated ({raw_dg_separated}); do not reject on unrelaxed geometry."
                ),
                actionable_fix="Run constrained Cartesian relaxation (`relax_pose` / `FastRelaxMover(constrain_ca=True)`) before energy/clash gating.",
                recommended_tool="relax_pose",
            )
        )

    if not certs and glycan_shield is None and binder_clash is None and not blockers:
        raise ValueError(
            "proof_carrying_audit requires at least one audit domain (e.g. target_pose, "
            "n_designs+sigma_w+threshold_margin, p_hit+portfolio_correlation_rho+portfolio_k, "
            "single_site_kd_ratio, proxy_error_std+selection_fraction, etc.)."
        )

    # Convert non-certified theorem certificates into ranked blockers
    for cname, cert in certs.items():
        if cert.verdict != "certified":
            blockers.append(
                ProofBlocker(
                    source=cname,
                    severity=cert.verdict,
                    lean_module=cert.lean_module,
                    message=cert.summary,
                    actionable_fix=cert.actionable_fix,
                    recommended_tool=_TOOL_BY_CERT.get(cname, "guided_triage"),
                )
            )

    blockers.sort(key=lambda b: (-_VERDICT_RANK[b.severity], b.source))

    worst_verdict: TheoremVerdict = "certified"
    for cert in certs.values():
        if _VERDICT_RANK[cert.verdict] > _VERDICT_RANK[worst_verdict]:
            worst_verdict = cert.verdict
    for blk in blockers:
        if _VERDICT_RANK[blk.severity] > _VERDICT_RANK[worst_verdict]:
            worst_verdict = blk.severity

    if blockers:
        top = blockers[0]
        next_call: dict[str, object] = {
            "tool": top.recommended_tool,
            "priority": top.severity,
            "blocker": top.source,
            "reason": top.actionable_fix,
        }
    else:
        next_call = {
            "tool": "export_campaign_dossier",
            "priority": "certified",
            "blocker": None,
            "reason": "All machine-checked certificates and physical guards passed; safe to advance campaign.",
        }

    is_certified = worst_verdict == "certified"
    if is_certified:
        summary = (
            f"CERTIFIED: all {len(certs)} machine-checked theorem certificate(s) and physical "
            "guards passed with zero blockers."
        )
    else:
        summary = (
            f"{worst_verdict.upper()}: {len(blockers)} blocker(s) across {len(certs)} theorem "
            f"certificate(s); top blocker `{blockers[0].source}` -> run `{blockers[0].recommended_tool}`."
        )

    input_fingerprint_payload = {
        "target_pose_sha": hash_pose(target_pose) if target_pose is not None else None,
        "complex_pose_sha": hash_pose(complex_pose) if complex_pose is not None else None,
        "required_epitope": list(required_epitope),
        "forbidden_patches": list(forbidden_patches),
        "hard_forbidden": list(hard_forbidden),
        "bench_alpha": bench_alpha,
        "n_observed_negatives": n_observed_negatives,
        "n_designs": n_designs,
        "sigma_w": sigma_w,
        "threshold_margin": threshold_margin,
        "observed_draws": observed_draws,
        "p_hit": p_hit,
        "portfolio_correlation_rho": portfolio_correlation_rho,
        "portfolio_k": portfolio_k,
        "proxy_error_std": proxy_error_std,
        "selection_fraction": selection_fraction,
        "single_site_kd_ratio": single_site_kd_ratio,
        "current_valency": current_valency,
        "geometry_source": geometry_source,
    }
    sha = hash_payload(input_fingerprint_payload)
    prov = capture_provenance(
        input_sha256=sha,
        parameters={
            "n_certificates": len(certs),
            "n_blockers": len(blockers),
            "verdict": worst_verdict,
        },
    )
    return ProofCarryingAuditReport(
        verdict=worst_verdict,
        certified=is_certified,
        n_certificates=len(certs),
        n_blockers=len(blockers),
        certificates=certs,
        blockers=tuple(blockers),
        next_tool_call=next_call,
        summary=summary,
        glycan_shield=glycan_shield,
        binder_glycan_clash=binder_clash,
        spec_audit=spec_rep,
        provenance=prov,
    )
