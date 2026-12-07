"""Unified 68-Family Proof-Carrying Causal Autopilot (`demotic.planning.proof_audit`).

Unifies Demotic's 68 Lean-4 / Mathlib kernel-verified theorem families (`demotic.theorems`,
`len(THEOREM_REGISTRY) == 68`) with:
- Directional GlycoSHIELD cone masking & multi-radius sensitivity (`compute_glycan_cone_mask`,
  `check_binder_glycan_clash`),
- 6 A Fibonacci-sphere directional epitope reachability (`check_epitope_reachability`),
- Sequence-aligned chain / mature-domain residue reconciliation (`reconcile_chain_residue_numbering`),
- Target-fold-collapse guardrails (catching single-sequence MSA omission & missing cofactors),
- Raw-vs-relaxed coordinate hygiene, and
- **Three-Strata Causal Obstruction Classification** (`mathematical_impossibility` vs
  `measurement_invalidity` vs `actionable_optimization`) plus explicit **`do_not_do` vetoes** and
  a **schema-validated `next_tool_call`** so even a weak LLM orchestrator produces valid,
  scientifically defensible macromolecular design decisions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.utils import split_interface_chains
from demotic.planning.spec_audit import (
    BinderGlycanClashReport,
    ChainReconciliationReport,
    DesignSpecAuditReport,
    EpitopeReachabilityReport,
    GlycanShieldReport,
    audit_design_spec,
    check_binder_glycan_clash,
    check_epitope_reachability,
    compute_glycan_cone_mask,
    reconcile_chain_residue_numbering,
)
from demotic.theorems import (
    THEOREM_REGISTRY,
    TheoremCertificate,
    TheoremVerdict,
    certify_allosteric_coupling,
    certify_conformal_shift,
    certify_consensus_scoring,
    certify_d_optimal_batch,
    certify_discrete_tur,
    certify_distribution_shift,
    certify_drug_resistance,
    certify_epistasis,
    certify_fep_bar_overlap,
    certify_fwer_draws,
    certify_goodhart_risk,
    certify_pareto_and_procrustes,
    certify_portfolio_correlation,
    certify_preorganization,
    certify_reliability_and_evalue,
    certify_sample_complexity,
    certify_selectivity_barrier,
    certify_separability_ceiling,
    certify_smc_steering,
    certify_wyman_ph_switch,
)
from demotic.theorems.base import check_int

AuditVerdict = TheoremVerdict | Literal["insufficient_evidence"]

CausalStratum = Literal[
    "mathematical_impossibility",
    "measurement_invalidity",
    "actionable_optimization",
    "insufficient_evidence",
    "ready_to_advance",
]

_VERDICT_RANK: dict[str, int] = {
    "certified": 0,
    "insufficient_evidence": 1,
    "warning": 2,
    "underpowered": 3,
    "refused": 4,
    "obstruction": 5,
    "impossible": 6,
}

_STRATUM_RANK: dict[CausalStratum, int] = {
    "ready_to_advance": 0,
    "insufficient_evidence": 1,
    "actionable_optimization": 2,
    "measurement_invalidity": 3,
    "mathematical_impossibility": 4,
}


@dataclass(frozen=True)
class ProofBlocker:
    """Single mathematically or physically certified campaign blocker with causal stratum & direct remedy."""

    source: str
    severity: TheoremVerdict
    lean_module: str
    message: str
    actionable_fix: str
    recommended_tool: str
    causal_stratum: CausalStratum = "actionable_optimization"

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "severity": self.severity,
            "causal_stratum": self.causal_stratum,
            "lean_module": self.lean_module,
            "message": self.message,
            "actionable_fix": self.actionable_fix,
            "recommended_tool": self.recommended_tool,
        }


@dataclass(frozen=True)
class ProofCarryingAuditReport(DemoticReport):
    """Comprehensive 68-family proof-carrying causal audit with coverage accounting, DO-NOT-DO vetoes & next action."""

    verdict: AuditVerdict
    certified: bool
    n_certificates: int
    n_blockers: int
    certificates: dict[str, TheoremCertificate]
    blockers: tuple[ProofBlocker, ...]
    next_tool_call: dict[str, object]
    summary: str
    causal_stratum: CausalStratum = "ready_to_advance"
    n_families_total: int = 0
    n_families_exercised: int = 0
    min_families_exercised: int = 2
    coverage_fraction: float = 0.0
    families_exercised: tuple[str, ...] = ()
    families_skipped: tuple[str, ...] = ()
    do_not_do: tuple[str, ...] = ()
    glycan_shield: GlycanShieldReport | None = None
    binder_glycan_clash: BinderGlycanClashReport | None = None
    spec_audit: DesignSpecAuditReport | None = None
    epitope_reachability: EpitopeReachabilityReport | None = None
    chain_reconciliation: ChainReconciliationReport | None = None
    provenance: ProvenanceStamp | None = None

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Proof-Carrying Design Audit (Causal Autopilot)",
            "",
            f"- **Overall Verdict:** `{self.verdict.upper()}` (`certified={self.certified}`)",
            f"- **Causal Stratum:** `{self.causal_stratum.upper()}`",
            f"- **Theorem Coverage:** `{self.n_families_exercised}` of `{self.n_families_total}` families exercised "
            f"(`{100.0 * self.coverage_fraction:.1f}%`, min required=`{self.min_families_exercised}`, "
            f"`{len(self.families_skipped)}` skipped for want of inputs) | "
            f"**Certificates:** `{self.n_certificates}` | **Blockers:** `{self.n_blockers}`",
            f"- **Summary:** {self.summary}",
            f"- **Recommended Next Tool:** `{self.next_tool_call.get('tool')}` — {self.next_tool_call.get('reason')}",
        ]
        if self.do_not_do:
            lines.extend(["", "## Explicit DO-NOT-DO Vetoes", ""])
            for veto in self.do_not_do:
                lines.append(f"- **DO NOT:** {veto}")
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
                    f"{idx}. **[{blk.severity.upper()} | {blk.causal_stratum}] `{blk.source}`**: {blk.message} "
                    f"-> *{blk.actionable_fix}* (tool: `{blk.recommended_tool}`)"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


# Every single value MUST match an existing registered tool in `AgentToolbox.tool_names`!
_TOOL_BY_CERT: dict[str, str] = {
    "spherical_separation": "repair_design_spec",
    "sample_complexity": "check_bench_power",
    "fwer_draws": "screen_and_confirm",
    "separability_ceiling": "certify_descriptor",
    "portfolio_correlation": "select_hit_portfolio",
    "goodhart_risk": "check_ranking_fragility",
    "selectivity_barrier": "check_specificity",
    "distribution_shift": "dbtl_advise",
    "d_optimal_batch": "dbtl_advise",
    "fep_bar_overlap": "run_md_stability",
    "smc_steering": "steer_pose",
    "wyman_ph_switch": "analyze_ph_switch",
    "preorganization": "analyze_stability",
    "allosteric_coupling": "guided_triage",
    "epistasis": "alanine_scan",
    "drug_resistance": "guided_triage",
    "discrete_tur": "run_md_stability",
    "conformal_shift": "check_bench_power",
    "consensus_scoring": "discover_predictors",
    "reliability_and_evalue": "screen_and_confirm",
    "pareto_and_procrustes": "campaign_rank",
}

_MEASUREMENT_CERTS: frozenset[str] = frozenset(
    {
        "sample_complexity",
        "fwer_draws",
        "goodhart_risk",
        "distribution_shift",
        "conformal_shift",
        "consensus_scoring",
        "reliability_and_evalue",
        "fep_bar_overlap",
    }
)


def _classify_cert_stratum(cert_name: str, verdict: TheoremVerdict) -> CausalStratum:
    if verdict == "impossible":
        return "mathematical_impossibility"
    if cert_name in _MEASUREMENT_CERTS:
        return "measurement_invalidity"
    return "actionable_optimization"


def _veto_for_blocker(source: str, severity: TheoremVerdict) -> str | None:
    if source == "target_fold_collapse":
        return "interpret low ipSAE or zero off-target scores from a collapsed target fold (pLDDT < 65); refold with MSA and required cofactors first."
    if source == "unrelaxed_coordinates_hygiene":
        return "reject designs on raw unrelaxed clashscore or positive dG_separated; run constrained FastRelax first."
    if source in ("design_spec_satisfiability", "spherical_separation", "epitope_reachability"):
        return "launch GPU generation against an unsatisfiable or glycan-occluded epitope specification."
    if source == "binder_glycan_cone_clash":
        return "advance a binder that penetrates a native target N-glycan cone or attempt sequence-only point repair to fix a pose-level glycan collision."
    if source == "fwer_draws" or source == "reliability_and_evalue":
        return "promote single-draw or under-replicated passes, or peek repeatedly with fixed-horizon p-values (use anytime-valid e-process)."
    if source == "goodhart_risk":
        return "optimize a single model family without orthogonal cross-family verification (echo-chamber Goodhart cliff)."
    if source == "epistasis":
        return "combine single-mutant scan ΔΔG predictions additively when sign epistasis is present; re-fold every multi-mutant."
    if source == "pareto_and_procrustes":
        return "use weighted-sum linear scalarization on a non-convex Pareto front or distance-only dRMSD to judge chirality."
    if source == "conformal_shift" or source == "distribution_shift":
        return "extrapolate synthetic-decoy cutoffs directly to wet-lab targets without target-domain anchoring."
    if severity == "impossible":
        return f"spend additional GPU sampling trying to bypass the Lean-4 impossibility barrier `{source}`; change spec, valency, or target."
    return None


def proof_carrying_audit(
    *,
    # 1. Structural geometry, spec, reachability & directional GlycoSHIELD inputs
    target_pose: Pose | None = None,
    complex_pose: Pose | None = None,
    interface: str | None = None,
    target_chains: Sequence[str] | None = None,
    binder_chains: Sequence[str] | None = None,
    required_epitope: Sequence[str] = (),
    forbidden_patches: Sequence[str] = (),
    hard_forbidden: Sequence[str] = (),
    auto_shield_glycans: bool = True,
    glycan_constraint_mode: Literal[
        "volumetric_reachability", "contact_prohibition"
    ] = "volumetric_reachability",
    explicit_glycan_sites: Sequence[str] = (),
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    binder_length_range: tuple[int, int] | None = None,
    check_reachability: bool = True,
    strict_asn_atoms: bool = False,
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
    # 11. Raw-vs-relaxed coordinate hygiene & target-fold-collapse guard
    geometry_source: Literal["raw", "relaxed"] | None = None,
    raw_clashscore: float | None = None,
    raw_dg_separated: float | None = None,
    target_mean_plddt: float | None = None,
    # 12. D-optimal wet-lab batching (ExperimentalDesign.lean)
    d_optimal_feature_matrix: Sequence[Sequence[float]] | None = None,
    d_optimal_batch_k: int | None = None,
    d_optimal_noise_var: float = 1.0,
    # 13. Wyman pH-switch barrier (WymanLinkage.lean)
    wyman_ph_high: float | None = None,
    wyman_ph_low: float | None = None,
    wyman_n_sites: int = 1,
    wyman_delta_pka: float = 1.5,
    wyman_min_retention: float = 0.50,
    wyman_target_switch: float | None = None,
    # 14. Conformational pre-organization (Preorganization.lean)
    preorg_unbound_energies: Sequence[float] | None = None,
    preorg_interaction_energies: Sequence[float] | None = None,
    preorg_max_penalty: float | None = None,
    # 15. Allosteric coupling (Allostery.lean)
    allosteric_n_sites: int | None = None,
    allosteric_mwc_c: float = 0.01,
    allosteric_target_hill: float | None = None,
    allosteric_eam_gamma: float | None = None,
    allosteric_target_shift: float | None = None,
    # 16. Walsh-Hadamard epistasis (Epistasis.lean)
    epistasis_fitness_values: Sequence[float] | None = None,
    epistasis_max_fraction: float = 0.25,
    # 17. Multi-drug resistance & broad-spectrum LSE (DrugResist.lean)
    variant_scores: Sequence[float] | None = None,
    min_breadth_floor: float | None = None,
    resistance_n_pop: int | None = None,
    resistance_n_drugs: int | None = None,
    mutation_rate: float | None = None,
    cross_resistance_rho: float | None = None,
    # 18. Discrete-time TUR (DiscreteTUR.lean)
    tur_entropy_production: float | None = None,
    tur_observed_snr_sq: float | None = None,
    # 19. Weighted Conformal Prediction shift (ConformalShift.lean)
    conformal_weights: Sequence[float] | None = None,
    conformal_scores: Sequence[float] | None = None,
    conformal_alpha: float = 0.10,
    # 20. Probabilistic Consensus Scoring (Consensus.lean)
    consensus_member_probs: Sequence[float] | None = None,
    consensus_weights: Sequence[float] | None = None,
    # 21. Assay Reliability Attenuation & Anytime E-Value (Reliability.lean)
    single_draw_icc: float | None = None,
    target_reliability: float = 0.90,
    observed_replicates: int | None = None,
    e_values: Sequence[float] | None = None,
    e_value_alpha: float = 0.05,
    # 22. Pareto Scalarization & dRMSD-Procrustes Geometry (ParetoRMSD.lean)
    pareto_front_2d: Sequence[tuple[float, float]] | None = None,
    pareto_reference_2d: tuple[float, float] | None = None,
    observed_drmsd_A: float | None = None,
    observed_rmsd_A: float | None = None,
    n_atoms: int | None = None,
    # 23. Coverage gate: minimum distinct theorem families required before advancing
    min_families_exercised: int = 2,
) -> ProofCarryingAuditReport:
    """Run all applicable machine-checked Lean-4 theorem certificates and physical guards in one call.

    Any subset of Demotic's 68 Lean-4 theorem families (`len(THEOREM_REGISTRY)`) and structural
    checks may be provided; every populated domain executes its exact kernel-checked bound and
    contributes to the global verdict lattice (``impossible > refused > warning >
    insufficient_evidence > certified``), causal stratum, ``do_not_do`` vetoes, and schema-valid
    ``next_tool_call``. Never certifies an under-covered audit: requires at least
    ``min_families_exercised`` (default ``2``) distinct passing theorem families with zero blockers
    before returning ``certified=True`` and ``causal_stratum="ready_to_advance"``.
    """
    min_fam = check_int(
        "min_families_exercised", min_families_exercised, low=1, high=len(THEOREM_REGISTRY)
    )
    if interface is not None:
        ref_pose = complex_pose if complex_pose is not None else target_pose
        side_a, side_b = split_interface_chains(interface, pose=ref_pose)
        # Convention: in "TARGET_BINDER" (e.g. "C_AB" or "A_B"), side_a is target_chains, side_b is binder_chains.
        if target_chains is not None and tuple(target_chains) != tuple(side_a):
            raise ValueError(
                f"Conflicting interface={interface!r} (target={list(side_a)}) and "
                f"target_chains={list(target_chains)!r}."
            )
        if binder_chains is not None and tuple(binder_chains) != tuple(side_b):
            raise ValueError(
                f"Conflicting interface={interface!r} (binder={list(side_b)}) and "
                f"binder_chains={list(binder_chains)!r}."
            )
        target_chains = list(side_a)
        binder_chains = list(side_b)

    certs: dict[str, TheoremCertificate] = {}
    blockers: list[ProofBlocker] = []

    glycan_shield: GlycanShieldReport | None = None
    binder_clash: BinderGlycanClashReport | None = None
    spec_rep: DesignSpecAuditReport | None = None
    reach_rep: EpitopeReachabilityReport | None = None
    chain_rec: ChainReconciliationReport | None = None

    # 0. Target-fold-collapse guardrail (catches single-sequence MSA omission / missing metal ions)
    if target_mean_plddt is not None:
        if isinstance(target_mean_plddt, bool) or not math.isfinite(float(target_mean_plddt)):
            raise ValueError(
                f"target_mean_plddt must be finite numeric, got {target_mean_plddt!r}."
            )
        t_plddt = float(target_mean_plddt)
        if 0.0 <= t_plddt <= 1.0:
            t_plddt *= 100.0
        if t_plddt < 65.0:
            blockers.append(
                ProofBlocker(
                    source="target_fold_collapse",
                    severity="refused",
                    causal_stratum="measurement_invalidity",
                    lean_module="Structural Fold Integrity Guard",
                    message=(
                        f"Target chain mean pLDDT={t_plddt:.1f} < 65.0 indicates target fold collapse "
                        "(typically caused by single-sequence `msa: empty` or omitted catalytic metal ions)."
                    ),
                    actionable_fix=(
                        "Refold the natural target chain with a real MSA (e.g. `--use_msa_server`) and "
                        "required cofactors (ZN/CA) before interpreting any binding or specificity scores."
                    ),
                    recommended_tool="discover_predictors",
                )
            )

    # 1. Structural GlycoSHIELD cones, Fibonacci reachability, hard_forbidden precedence & Spherical Separation
    if target_pose is not None:
        if glycan_constraint_mode not in ("volumetric_reachability", "contact_prohibition"):
            raise ValueError(
                "glycan_constraint_mode must be 'volumetric_reachability' or 'contact_prohibition', "
                f"got {glycan_constraint_mode!r}."
            )
        glycan_shield = compute_glycan_cone_mask(
            target_pose,
            target_chains=target_chains,
            explicit_sites=explicit_glycan_sites,
            strict_asn_atoms=strict_asn_atoms,
        )
        eff_hard_forb = list(hard_forbidden)
        # Volumetric glycan cones restrict 3D approach volume (checked via Fibonacci reachability
        # pre-flight & directional binder cone clash post-fold). Promoting the entire 16 A cone mask
        # into per-residue `hard_forbidden` applies an extra `min_sep_A` footprint halo (~26 A total),
        # collapsing genuinely reachable glycoprotein epitopes to empty! Only do that when explicitly
        # requested via `glycan_constraint_mode="contact_prohibition"`.
        if (
            auto_shield_glycans
            and glycan_constraint_mode == "contact_prohibition"
            and glycan_shield.masked_target_residues
        ):
            eff_hard_forb = list(
                dict.fromkeys([*eff_hard_forb, *glycan_shield.masked_target_residues])
            )
        if (
            required_epitope
            or forbidden_patches
            or eff_hard_forb
            or binder_length_range is not None
        ):
            spec_rep = audit_design_spec(
                target_pose,
                required_epitope=required_epitope,
                forbidden_patches=forbidden_patches,
                hard_forbidden=eff_hard_forb,
                min_sep_A=min_sep_A,
                max_paratope_span_A=max_paratope_span_A,
                binder_length_range=binder_length_range,
            )
            if spec_rep.spherical_certificate is not None:
                certs["spherical_separation"] = spec_rep.spherical_certificate
            if not spec_rep.satisfiable:
                blockers.append(
                    ProofBlocker(
                        source="design_spec_satisfiability",
                        severity="impossible",
                        causal_stratum="mathematical_impossibility",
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
                        causal_stratum="actionable_optimization",
                        lean_module="Formal/Geometry/SphericalSeparation.lean",
                        message=(
                            f"{len(spec_rep.dropped_required)} required residue(s) conflict with "
                            "forbidden/glycan patches or are deeply buried."
                        ),
                        actionable_fix="Use `repair_design_spec` to obtain a SHA-256-verified reachable epitope.",
                        recommended_tool="repair_design_spec",
                    )
                )
        if check_reachability and required_epitope:
            reach_rep = check_epitope_reachability(
                target_pose,
                required_epitope=required_epitope,
                target_chains=target_chains,
                explicit_glycan_sites=explicit_glycan_sites,
            )
            if reach_rep.verdict == "infeasible":
                blockers.append(
                    ProofBlocker(
                        source="epitope_reachability",
                        severity="impossible",
                        causal_stratum="mathematical_impossibility",
                        lean_module="6 A Fibonacci-Sphere Contact-Shell Geometry",
                        message=reach_rep.summary,
                        actionable_fix="Re-target a surface-exposed, glycan-free epitope before running GPU generation.",
                        recommended_tool="repair_design_spec",
                    )
                )
            elif reach_rep.verdict == "partially_occluded":
                blockers.append(
                    ProofBlocker(
                        source="epitope_reachability",
                        severity="warning",
                        causal_stratum="actionable_optimization",
                        lean_module="6 A Fibonacci-Sphere Contact-Shell Geometry",
                        message=reach_rep.summary,
                        actionable_fix="Drop or substitute occluded required residues via `repair_design_spec`.",
                        recommended_tool="repair_design_spec",
                    )
                )

    if complex_pose is not None:
        if not binder_chains:
            raise ValueError(
                "complex_pose requires binder_chains to evaluate binder-vs-glycan-cone clash."
            )
        eff_t_chains = (
            list(target_chains)
            if target_chains
            else [c for c in complex_pose.chains if c not in set(binder_chains)]
        )
        if not eff_t_chains:
            raise ValueError(
                "Could not infer target_chains from complex_pose; specify target_chains explicitly."
            )

        # Automatically reconcile chain labels & mature-domain numbering if target_pose is also supplied!
        eff_explicit_glycans = list(explicit_glycan_sites)
        if target_pose is not None:
            try:
                chain_rec = reconcile_chain_residue_numbering(
                    target_pose,
                    complex_pose,
                    ref_chain=target_chains[0] if target_chains else None,
                    query_chain=eff_t_chains[0],
                    labels_to_map=explicit_glycan_sites,
                )
                if explicit_glycan_sites and chain_rec.remapped_labels:
                    eff_explicit_glycans = list(chain_rec.remapped_labels)
            except ValueError:
                chain_rec = None

        binder_clash = check_binder_glycan_clash(
            complex_pose,
            target_chains=eff_t_chains,
            binder_chains=binder_chains,
            explicit_sites=eff_explicit_glycans,
            strict_asn_atoms=strict_asn_atoms,
        )
        if binder_clash.verdict == "clashing":
            blockers.append(
                ProofBlocker(
                    source="binder_glycan_cone_clash",
                    severity="refused",
                    causal_stratum="actionable_optimization",
                    lean_module="GlycoSHIELD (CG->ND2 directional cone)",
                    message=binder_clash.summary,
                    actionable_fix=(
                        "Reject or re-target away from the clashing glycan cone; pass "
                        "`compute_glycan_cone_mask().masked_target_residues` as `hard_forbidden`."
                    ),
                    recommended_tool="repair_design_spec",
                )
            )
        elif binder_clash.verdict == "indeterminate":
            blockers.append(
                ProofBlocker(
                    source="binder_glycan_cone_indeterminate",
                    severity="warning",
                    causal_stratum="measurement_invalidity",
                    lean_module="GlycoSHIELD (CG->ND2 directional cone)",
                    message=binder_clash.summary,
                    actionable_fix="Rebuild full-atom Asn side chains (`prepare_structure`) before glycan cone gating.",
                    recommended_tool="check_glycan_shield",
                )
            )
        elif binder_clash.verdict == "marginal":
            blockers.append(
                ProofBlocker(
                    source="binder_glycan_cone_proximity",
                    severity="warning",
                    causal_stratum="actionable_optimization",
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
        if n_designs is None or sigma_w is None or threshold_margin is None:
            raise ValueError(
                "n_designs, sigma_w, and threshold_margin must all be provided together."
            )
        certs["fwer_draws"] = certify_fwer_draws(
            n_designs=n_designs,
            sigma=sigma_w,
            margin=threshold_margin,
            delta=fwer_delta,
            observed_draws=observed_draws,
        )

    # 4. Ranking separability ceiling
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

    # 5. Correlated portfolio saturation
    port_fields = (p_hit, portfolio_correlation_rho, portfolio_k)
    if any(x is not None for x in port_fields):
        if not all(x is not None for x in port_fields):
            raise ValueError(
                "Portfolio correlation audit requires ALL three of (p_hit, portfolio_correlation_rho, portfolio_k); "
                f"got p_hit={p_hit!r}, rho={portfolio_correlation_rho!r}, k={portfolio_k!r}."
            )
        if p_hit is None or portfolio_correlation_rho is None or portfolio_k is None:
            raise ValueError(
                "p_hit, portfolio_correlation_rho, and portfolio_k must all be provided together."
            )
        certs["portfolio_correlation"] = certify_portfolio_correlation(
            p_hit=p_hit,
            correlation_rho=portfolio_correlation_rho,
            k=portfolio_k,
            target_hit_prob=target_hit_prob,
        )

    # 6. Goodhart risk & echo-chamber floor
    has_gh_dist = selection_fraction is not None or (p_base is not None and q_selected is not None)
    if proxy_error_std is not None and not has_gh_dist:
        raise ValueError(
            "Goodhart audit with proxy_error_std requires either selection_fraction or (p_base, q_selected)."
        )
    if has_gh_dist and proxy_error_std is None:
        raise ValueError(
            "Goodhart audit with selection_fraction/(p_base, q_selected) requires proxy_error_std."
        )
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

    # 8. Distribution shift & target-domain anchoring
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
                causal_stratum="measurement_invalidity",
                lean_module="Biophysical Coordinate Hygiene",
                message=(
                    f"Raw unrelaxed coordinates reported elevated clashscore ({raw_clashscore}) or "
                    f"positive dG_separated ({raw_dg_separated}); do not reject on unrelaxed geometry."
                ),
                actionable_fix="Run constrained Cartesian relaxation (`relax_pose` / `FastRelaxMover(constrain_ca=True)`) before energy/clash gating.",
                recommended_tool="relax_pose",
            )
        )

    # 12. D-optimal wet-lab batching
    if d_optimal_feature_matrix is not None:
        certs["d_optimal_batch"] = certify_d_optimal_batch(
            d_optimal_feature_matrix,
            batch_k=d_optimal_batch_k or min(4, len(d_optimal_feature_matrix)),
            snr_s=1.0 / max(float(d_optimal_noise_var), 1e-6),
        )

    # 13. Wyman pH-switch barrier
    if wyman_ph_high is not None or wyman_ph_low is not None or wyman_target_switch is not None:
        certs["wyman_ph_switch"] = certify_wyman_ph_switch(
            ph_high=7.4 if wyman_ph_high is None else wyman_ph_high,
            ph_low=6.0 if wyman_ph_low is None else wyman_ph_low,
            n_ionizable_sites=wyman_n_sites,
            delta_pka=wyman_delta_pka,
            min_neutral_retention=wyman_min_retention,
            target_switch_ratio=wyman_target_switch,
        )

    # 14. Conformational pre-organization
    if (preorg_unbound_energies is not None) != (preorg_interaction_energies is not None):
        raise ValueError(
            "Pre-organization audit requires BOTH preorg_unbound_energies and preorg_interaction_energies."
        )
    if preorg_unbound_energies is not None and preorg_interaction_energies is not None:
        certs["preorganization"] = certify_preorganization(
            preorg_unbound_energies,
            preorg_interaction_energies,
            max_reorg_penalty=preorg_max_penalty,
        )

    # 15. Allosteric coupling
    if (
        allosteric_n_sites is not None
        or allosteric_target_hill is not None
        or allosteric_eam_gamma is not None
    ):
        certs["allosteric_coupling"] = certify_allosteric_coupling(
            n_sites=2 if allosteric_n_sites is None else allosteric_n_sites,
            mwc_c=allosteric_mwc_c,
            eam_gamma=allosteric_eam_gamma,
            target_hill_slope=allosteric_target_hill,
            target_population_shift=allosteric_target_shift,
        )

    # 16. Walsh-Hadamard epistasis
    if epistasis_fitness_values is not None:
        certs["epistasis"] = certify_epistasis(
            epistasis_fitness_values,
            max_epistatic_fraction=epistasis_max_fraction,
        )

    # 17. Broad-spectrum & drug resistance
    if variant_scores is not None or resistance_n_pop is not None:
        certs["drug_resistance"] = certify_drug_resistance(
            variant_scores=variant_scores,
            min_breadth_floor=min_breadth_floor,
            n_pop=resistance_n_pop,
            n_drugs=resistance_n_drugs,
            mutation_rate=mutation_rate,
            cross_resistance_rho=cross_resistance_rho,
        )

    # 18. Discrete-time TUR
    if tur_entropy_production is not None:
        certs["discrete_tur"] = certify_discrete_tur(
            tur_entropy_production,
            observed_snr_sq=tur_observed_snr_sq,
        )

    # 19. Weighted Conformal Prediction shift
    if conformal_weights is not None:
        certs["conformal_shift"] = certify_conformal_shift(
            conformal_weights,
            scores=conformal_scores,
            alpha=conformal_alpha,
        )

    # 20. Probabilistic Consensus Scoring
    if consensus_member_probs is not None:
        certs["consensus_scoring"] = certify_consensus_scoring(
            consensus_member_probs,
            weights=consensus_weights,
        )

    # 21. Assay Reliability Attenuation & Anytime E-Value
    if single_draw_icc is not None or e_values is not None:
        certs["reliability_and_evalue"] = certify_reliability_and_evalue(
            single_draw_icc=single_draw_icc,
            target_reliability=target_reliability,
            observed_replicates=observed_replicates,
            e_values=e_values,
            alpha=e_value_alpha,
        )

    # 22. Pareto Scalarization & dRMSD-Procrustes Geometry
    if pareto_front_2d is not None or observed_drmsd_A is not None:
        certs["pareto_and_procrustes"] = certify_pareto_and_procrustes(
            pareto_front_2d=pareto_front_2d,
            reference_point_2d=pareto_reference_2d,
            observed_drmsd_A=observed_drmsd_A,
            observed_rmsd_A=observed_rmsd_A,
            n_atoms=n_atoms,
        )

    if not certs and glycan_shield is None and binder_clash is None and not blockers:
        raise ValueError(
            "proof_carrying_audit requires at least one audit domain (e.g. target_pose, "
            "n_designs+sigma_w+threshold_margin, p_hit+portfolio_correlation_rho+portfolio_k, "
            "single_site_kd_ratio, proxy_error_std+selection_fraction, epistasis_fitness_values, etc.)."
        )

    # Convert non-certified theorem certificates into causally stratified ranked blockers
    for cname, cert in certs.items():
        if cert.verdict != "certified":
            blockers.append(
                ProofBlocker(
                    source=cname,
                    severity=cert.verdict,
                    causal_stratum=_classify_cert_stratum(cname, cert.verdict),
                    lean_module=cert.lean_module,
                    message=cert.summary,
                    actionable_fix=cert.actionable_fix,
                    recommended_tool=_TOOL_BY_CERT.get(cname, "guided_triage"),
                )
            )

    blockers.sort(
        key=lambda b: (-_VERDICT_RANK[b.severity], -_STRATUM_RANK[b.causal_stratum], b.source)
    )

    n_families_total = len(THEOREM_REGISTRY)
    exercised_ids = tuple(sorted({c.theorem_id for c in certs.values()}))
    skipped_ids = tuple(sorted(set(THEOREM_REGISTRY.keys()) - set(exercised_ids)))
    n_families_exercised = len(exercised_ids)
    coverage_fraction = (
        round(n_families_exercised / n_families_total, 6) if n_families_total > 0 else 0.0
    )
    meets_coverage = n_families_exercised >= min_fam

    worst_verdict: AuditVerdict = "certified" if meets_coverage else "insufficient_evidence"
    for cert in certs.values():
        if _VERDICT_RANK[cert.verdict] > _VERDICT_RANK[worst_verdict]:
            worst_verdict = cert.verdict
    for blk in blockers:
        if _VERDICT_RANK[blk.severity] > _VERDICT_RANK[worst_verdict]:
            worst_verdict = blk.severity

    if meets_coverage:
        worst_stratum: CausalStratum = "ready_to_advance"
    elif n_families_exercised > 0:
        worst_stratum = "actionable_optimization"
    else:
        worst_stratum = "insufficient_evidence"
    for blk in blockers:
        if _STRATUM_RANK[blk.causal_stratum] > _STRATUM_RANK[worst_stratum]:
            worst_stratum = blk.causal_stratum

    vetoes: list[str] = []
    for blk in blockers:
        v = _veto_for_blocker(blk.source, blk.severity)
        if v is not None and v not in vetoes:
            vetoes.append(v)

    def _suggest_missing_inputs() -> list[str]:
        candidates: list[tuple[str, list[str]]] = [
            ("fwer_draws", ["n_designs", "sigma_w", "threshold_margin"]),
            ("portfolio_correlation", ["p_hit", "portfolio_correlation_rho", "portfolio_k"]),
            ("goodhart_risk", ["proxy_error_std", "selection_fraction"]),
            ("spherical_separation", ["required_epitope", "forbidden_patches"]),
            ("sample_complexity", ["n_observed_negatives"]),
            ("reliability_and_evalue", ["single_draw_icc", "observed_replicates"]),
        ]
        missing: list[str] = []
        for cert_key, fields in candidates:
            if cert_key not in certs:
                missing.extend(fields)
            if len(missing) >= 6:
                break
        return missing[:6]

    next_call: dict[str, object]
    if blockers:
        top = blockers[0]
        next_call = {
            "tool": top.recommended_tool,
            "priority": top.severity,
            "causal_stratum": top.causal_stratum,
            "blocker": top.source,
            "reason": top.actionable_fix,
        }
    elif not meets_coverage:
        missing_inputs = _suggest_missing_inputs()
        if n_families_exercised == 0:
            missing_hint = (
                "Zero theorem families were exercised (only structural glycan/spec guard(s) ran). "
                f"Supply at least {min_fam} quantitative theorem domain(s) — e.g. `(n_designs, "
                "sigma_w, threshold_margin)` for FWER draw complexity, `(p_hit, "
                "portfolio_correlation_rho, portfolio_k)` for portfolio saturation, "
                "`(proxy_error_std, selection_fraction)` for Goodhart drift, or "
                "`required_epitope` + `forbidden_patches` for spherical separation."
            )
            blocker_key = "zero_theorem_certificates_exercised"
        else:
            missing_hint = (
                f"Only {n_families_exercised} of {n_families_total} theorem families exercised "
                f"({100.0 * coverage_fraction:.1f}%, below min_families_exercised={min_fam}). "
                f"Supply additional orthogonal theorem inputs ({', '.join(missing_inputs)}) "
                "before advancing, or pass min_families_exercised explicitly for a scoped check."
            )
            blocker_key = "insufficient_theorem_coverage"
        next_call = {
            "tool": "proof_carrying_audit",
            "priority": "insufficient_evidence",
            "causal_stratum": worst_stratum,
            "blocker": blocker_key,
            "missing_highest_value_inputs": missing_inputs,
            "reason": missing_hint,
        }
    else:
        next_call = {
            "tool": "export_campaign_dossier",
            "priority": "certified",
            "causal_stratum": "ready_to_advance",
            "blocker": None,
            "reason": (
                f"All {n_families_exercised} exercised machine-checked theorem family(ies) "
                f"(>= min_families_exercised={min_fam}) and physical guards passed with zero "
                "blockers; safe to advance campaign."
            ),
        }

    is_certified = meets_coverage and worst_verdict == "certified" and len(blockers) == 0
    coverage_prefix = (
        f"{n_families_exercised} of {n_families_total} theorem families exercised "
        f"({100.0 * coverage_fraction:.1f}%, min={min_fam}, {len(skipped_ids)} skipped for want of inputs)"
    )
    if is_certified:
        summary = (
            f"CERTIFIED ({coverage_prefix}): all {len(certs)} machine-checked theorem "
            "certificate(s) and physical guards passed with zero blockers."
        )
    elif not meets_coverage and not blockers:
        summary = (
            f"INSUFFICIENT_EVIDENCE [{worst_stratum}] ({coverage_prefix}): physical guards and "
            f"{n_families_exercised} theorem family(ies) checked with 0 blockers, but coverage is "
            f"below min_families_exercised={min_fam} — cannot certify or advance without "
            "additional orthogonal theorem evidence."
        )
    else:
        summary = (
            f"{worst_verdict.upper()} [{worst_stratum}] ({coverage_prefix}): {len(blockers)} "
            f"blocker(s) across {len(certs)} theorem certificate(s); top blocker "
            f"`{blockers[0].source}` -> run `{blockers[0].recommended_tool}`."
        )

    input_fingerprint_payload = {
        "target_pose_sha": hash_pose(target_pose) if target_pose is not None else None,
        "complex_pose_sha": hash_pose(complex_pose) if complex_pose is not None else None,
        "required_epitope": list(required_epitope),
        "forbidden_patches": list(forbidden_patches),
        "hard_forbidden": list(hard_forbidden),
        "target_mean_plddt": target_mean_plddt,
        "n_certificates": len(certs),
        "n_families_exercised": n_families_exercised,
        "n_families_total": n_families_total,
        "min_families_exercised": min_fam,
        "coverage_fraction": coverage_fraction,
        "certificate_ids": sorted(certs.keys()),
        "geometry_source": geometry_source,
    }
    sha = hash_payload(input_fingerprint_payload)
    prov = capture_provenance(
        input_sha256=sha,
        parameters={
            "n_certificates": len(certs),
            "n_families_exercised": n_families_exercised,
            "n_families_total": n_families_total,
            "min_families_exercised": min_fam,
            "coverage_fraction": coverage_fraction,
            "n_blockers": len(blockers),
            "verdict": worst_verdict,
            "causal_stratum": worst_stratum,
        },
        device=str(complex_pose.device)
        if complex_pose is not None
        else (str(target_pose.device) if target_pose is not None else "cpu"),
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
        causal_stratum=worst_stratum,
        n_families_total=n_families_total,
        n_families_exercised=n_families_exercised,
        min_families_exercised=min_fam,
        coverage_fraction=coverage_fraction,
        families_exercised=exercised_ids,
        families_skipped=skipped_ids,
        do_not_do=tuple(vetoes),
        glycan_shield=glycan_shield,
        binder_glycan_clash=binder_clash,
        spec_audit=spec_rep,
        epitope_reachability=reach_rep,
        chain_reconciliation=chain_rec,
        provenance=prov,
    )
