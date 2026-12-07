"""Structured failure-mode bucketing (`diagnose_failure_bucket`) over Demotic biophysical reports.

Maps every candidate design cleanly into an interpretable, mutually-ranked failure bucket
so teams never have to invent ad-hoc triage rules across campaigns:
- ``fails_to_fold_alone``: unbound monomer unstable / low monomer pLDDT / misfolded.
- ``drifts_off_epitope``: monomer folds, but complex drifts away from target epitope.
- ``low_confidence_or_weak_binding``: on-epitope, but weak ipSAE / pDockQ2 / dG_separated.
- ``docks_but_packs_badly``: binds target epitope with reasonable confidence, but fails
  Sc / packstat / dBUNS / clashes (prime target for ``DesignRepairer`` / ``FastRelax``!).
- ``high_variance_unstable``: decent median score, but high draw-to-draw IQR / low convergence.
- ``developability_or_specificity_veto``: binds cleanly, but fails SAP / liabilities / off-target margin.
- ``passes_all``: clears all fold, epitope, binding, packing, variance, and developability checks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from demotic.analysis.confidence import ConfidenceReport
from demotic.analysis.interface import EnsembleInterfaceReport, InterfaceReport
from demotic.analysis.specificity import SpecificityMarginReport
from demotic.analysis.stability import BoundVsUnboundReport, MonomerStabilityReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import wilson_ci95
from demotic.diagnostics.diagnosis import DiagnosticReport

FailureBucket = Literal[
    "fails_to_fold_alone",
    "drifts_off_epitope",
    "low_confidence_or_weak_binding",
    "docks_but_packs_badly",
    "high_variance_unstable",
    "developability_or_specificity_veto",
    "passes_all",
]

_NEXT_STEP_BY_BUCKET: dict[FailureBucket, str] = {
    "fails_to_fold_alone": (
        "Redesign core packing / sequence solubility (ProteinMPNN / core PackRotamers) "
        "or switch to a more stable scaffold before re-docking."
    ),
    "drifts_off_epitope": (
        "Relax or reposition epitope hotspot constraints and resample binder backbones; "
        "side-chain packing alone will not pull a drifted pose back onto the epitope."
    ),
    "low_confidence_or_weak_binding": (
        "Improve primary interface contacts (alanine-scan hotspots, hotspot-seeded design, "
        "or alternative binder scaffold geometry)."
    ),
    "docks_but_packs_badly": (
        "Run `DesignRepairer` + local `FastRelax` / `OpenMMRelax` to resolve clashes, "
        "satisfy buried polar atoms (dBUNS), and tighten Sc/packstat without disturbing anchors."
    ),
    "high_variance_unstable": (
        "Stabilize flexible interface loops, increase ensemble draws to verify true median, "
        "or run short GPU `DynamicsRunner` MD to identify the rigid contact core."
    ),
    "developability_or_specificity_veto": (
        "Apply surface negative-design / SAP-reducing mutations (via `DesignRepairer`) away "
        "from protected binding anchors to clear aggregation, liability, or off-target cross-reactivity."
    ),
    "passes_all": "Candidate passes all biophysical buckets; advance to wet-lab synthesis or MD confirmation.",
}


@dataclass(frozen=True)
class FailureBucketReport:
    """Structured failure-mode triage verdict for a single design."""

    design_name: str
    primary_bucket: FailureBucket
    secondary_buckets: tuple[FailureBucket, ...]
    root_cause_summary: str
    recommended_next_step: str
    evidence: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "design_name": self.design_name,
            "primary_bucket": self.primary_bucket,
            "secondary_buckets": list(self.secondary_buckets),
            "root_cause_summary": self.root_cause_summary,
            "recommended_next_step": self.recommended_next_step,
            "evidence": dict(self.evidence),
        }


def diagnose_failure_bucket(
    *,
    design_name: str = "design",
    diagnostic: DiagnosticReport | None = None,
    monomer: MonomerStabilityReport | BoundVsUnboundReport | None = None,
    interface_report: InterfaceReport | None = None,
    confidence: ConfidenceReport | None = None,
    ensemble: EnsembleInterfaceReport | None = None,
    specificity: SpecificityMarginReport | None = None,
    confidence_samples: Sequence[float] | None = None,
    epitope_rmsd_A: float | None = None,
    dockq_to_target_spec: float | None = None,
    # Biophysical thresholds (literature defaults, all overridable)
    min_ipsae: float = 0.61,
    max_dg_separated: float = -15.0,
    min_sc: float = 0.60,
    max_dbuns: int = 3,
    max_clashscore: float = 15.0,
    max_epitope_rmsd_A: float = 4.0,
    min_dockq_spec: float = 0.49,
    max_sample_iqr: float = 0.12,
    min_convergence_rate: float = 0.60,
) -> FailureBucketReport:
    """Classify a candidate design into a canonical biophysical failure bucket.

    Priority order reflects causal biophysical dependency (downstream metrics cannot be
    trusted if upstream fold or epitope placement failed):
    1. ``fails_to_fold_alone``
    2. ``drifts_off_epitope``
    3. ``low_confidence_or_weak_binding``
    4. ``docks_but_packs_badly``
    5. ``high_variance_unstable``
    6. ``developability_or_specificity_veto``
    7. ``passes_all``
    """
    iface = interface_report or (diagnostic.interface_report if diagnostic else None)
    conf = confidence or (diagnostic.confidence_report if diagnostic else None)
    name = (
        diagnostic.pose_name
        if (diagnostic is not None and design_name == "design")
        else design_name
    )

    triggered: list[tuple[FailureBucket, str]] = []
    evidence: dict[str, object] = {}

    # 1. Fails to fold alone (monomer stability / pre-organization)
    if monomer is not None:
        mono_rep = (
            monomer.monomer_stability if isinstance(monomer, BoundVsUnboundReport) else monomer
        )
        evidence["monomer_verdict"] = mono_rep.verdict
        if mono_rep.verdict == "unstable_or_misfolded":
            triggered.append(("fails_to_fold_alone", mono_rep.explanation))
        elif isinstance(monomer, BoundVsUnboundReport) and monomer.verdict == "unstable_monomer":
            triggered.append(("fails_to_fold_alone", monomer.explanation))

    # 2. Drifts off target epitope
    if epitope_rmsd_A is not None:
        evidence["epitope_rmsd_A"] = round(float(epitope_rmsd_A), 3)
        if epitope_rmsd_A > max_epitope_rmsd_A:
            triggered.append(
                (
                    "drifts_off_epitope",
                    f"Complex drifted off intended epitope (epitope RMSD={epitope_rmsd_A:.2f} A > {max_epitope_rmsd_A:.1f} A).",
                )
            )
    if dockq_to_target_spec is not None:
        evidence["dockq_to_target_spec"] = round(float(dockq_to_target_spec), 3)
        if dockq_to_target_spec < min_dockq_spec:
            triggered.append(
                (
                    "drifts_off_epitope",
                    f"Complex fails epitope pose recovery (DockQ={dockq_to_target_spec:.3f} < {min_dockq_spec:.2f}).",
                )
            )

    # 3. Low confidence or weak binding
    weak_reasons: list[str] = []
    if conf is not None:
        evidence["ipsae_min"] = round(conf.ipsae_min, 4)
        evidence["confidence_regime"] = conf.regime
        if conf.ipsae_min < min_ipsae:
            weak_reasons.append(f"ipsae_min={conf.ipsae_min:.3f} < {min_ipsae:.2f}")
    if iface is not None:
        evidence["dG_separated"] = round(iface.dG_separated, 2)
        if iface.dG_separated > max_dg_separated:
            weak_reasons.append(
                f"dG_separated={iface.dG_separated:.2f} > {max_dg_separated:.1f} REU"
            )
    if weak_reasons:
        triggered.append(
            (
                "low_confidence_or_weak_binding",
                "Weak binding signal: " + "; ".join(weak_reasons) + ".",
            )
        )

    # 4. Docks but packs badly (Sc / packstat / dBUNS / clashes)
    pack_reasons: list[str] = []
    if iface is not None:
        evidence["sc_value"] = round(iface.sc_value, 4)
        evidence["delta_unsat_hbonds"] = iface.delta_unsat_hbonds
        if iface.sc_value > 0.0 and iface.sc_value < min_sc:
            pack_reasons.append(f"low Sc={iface.sc_value:.3f} < {min_sc:.2f}")
        if iface.delta_unsat_hbonds > max_dbuns:
            pack_reasons.append(f"high dBUNS={iface.delta_unsat_hbonds} > {max_dbuns}")
    if diagnostic is not None:
        evidence["clashscore"] = round(diagnostic.clash_report.clashscore, 2)
        if diagnostic.clash_report.clashscore > max_clashscore:
            pack_reasons.append(
                f"high clashscore={diagnostic.clash_report.clashscore:.1f} > {max_clashscore:.1f}"
            )
    if pack_reasons:
        triggered.append(
            (
                "docks_but_packs_badly",
                "Interface packing/steric issues: " + "; ".join(pack_reasons) + ".",
            )
        )

    # 5. High draw-to-draw variance / instability
    var_reasons: list[str] = []
    if ensemble is not None:
        evidence["joint_convergence_rate"] = round(ensemble.joint_convergence_rate, 3)
        if ensemble.joint_convergence_rate < min_convergence_rate:
            var_reasons.append(
                f"low ensemble convergence ({ensemble.joint_convergence_rate:.1%} < {min_convergence_rate:.0%})"
            )
    if confidence_samples is not None and len(confidence_samples) >= 2:
        arr = np.asarray(confidence_samples, dtype=np.float64)
        iqr = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))
        evidence["confidence_sample_iqr"] = round(iqr, 4)
        if iqr > max_sample_iqr:
            var_reasons.append(f"high multi-draw confidence IQR={iqr:.3f} > {max_sample_iqr:.2f}")
    if var_reasons:
        triggered.append(
            (
                "high_variance_unstable",
                "Unstable draw distribution: " + "; ".join(var_reasons) + ".",
            )
        )

    # 6. Developability or specificity veto
    dev_reasons: list[str] = []
    if specificity is not None:
        evidence["specificity_verdict"] = specificity.verdict
        evidence["delta_spec"] = round(specificity.delta_spec, 4)
        if specificity.verdict == "promiscuous_or_off_target":
            dev_reasons.append(specificity.explanation)
    if diagnostic is not None:
        dev = diagnostic.developability_report
        evidence["sap_positive_sum_5a"] = round(dev.sap_positive_sum_5a, 2)
        evidence["exposed_high_risk_liabilities"] = dev.n_exposed_high_risk_liabilities
        if dev.sap_positive_sum_5a > 80.0:
            dev_reasons.append(f"high aggregation patch SAP_5A={dev.sap_positive_sum_5a:.1f}")
        if dev.n_exposed_high_risk_liabilities >= 2:
            dev_reasons.append(
                f"{dev.n_exposed_high_risk_liabilities} exposed high-risk chemical liabilities"
            )
    if dev_reasons:
        triggered.append(
            (
                "developability_or_specificity_veto",
                "Developability/selectivity block: " + "; ".join(dev_reasons) + ".",
            )
        )

    if not triggered:
        return FailureBucketReport(
            design_name=name,
            primary_bucket="passes_all",
            secondary_buckets=(),
            root_cause_summary="Passes fold stability, epitope placement, binding confidence, packing, variance, and developability checks.",
            recommended_next_step=_NEXT_STEP_BY_BUCKET["passes_all"],
            evidence=evidence,
        )

    # Deduplicate buckets preserving causal priority order
    seen: list[FailureBucket] = []
    reasons: list[str] = []
    for bucket, rsn in triggered:
        reasons.append(rsn)
        if bucket not in seen:
            seen.append(bucket)

    primary = seen[0]
    secondary = tuple(seen[1:])
    return FailureBucketReport(
        design_name=name,
        primary_bucket=primary,
        secondary_buckets=secondary,
        root_cause_summary=" ".join(reasons),
        recommended_next_step=_NEXT_STEP_BY_BUCKET[primary],
        evidence=evidence,
    )


def summarize_cohort_buckets(reports: Sequence[FailureBucketReport]) -> dict[str, object]:
    """Aggregate failure-mode bucket counts across a design campaign cohort."""
    n = len(reports)
    counts = Counter(r.primary_bucket for r in reports)
    ranked = [
        {
            "bucket": bucket,
            "count": cnt,
            "fraction": round(cnt / max(n, 1), 4),
            "recommended_action": _NEXT_STEP_BY_BUCKET[bucket],
        }
        for bucket, cnt in counts.most_common()
    ]
    top_failure = next((x["bucket"] for x in ranked if x["bucket"] != "passes_all"), None)
    return {
        "n_designs": n,
        "n_passing": counts.get("passes_all", 0),
        "dominant_failure_bucket": top_failure,
        "buckets": ranked,
    }


FailurePillar = Literal[
    "folding_stability",
    "epitope_targeting",
    "interface_binding",
    "interface_packing",
    "developability_specificity",
    "under_measurement_or_variance",
]

_BUCKET_TO_PILLAR: dict[str, FailurePillar] = {
    "fails_to_fold_alone": "folding_stability",
    "drifts_off_epitope": "epitope_targeting",
    "low_confidence_or_weak_binding": "interface_binding",
    "docks_but_packs_badly": "interface_packing",
    "developability_or_specificity_veto": "developability_specificity",
    "high_variance_unstable": "under_measurement_or_variance",
    "under_measured": "under_measurement_or_variance",
}

_PILLAR_ACTIONS: dict[FailurePillar, str] = {
    "folding_stability": (
        "Redesign monomer hydrophobic core / solubility (ProteinMPNN / core PackRotamers) "
        "or switch to a pre-organized scaffold before re-evaluating complexes."
    ),
    "epitope_targeting": (
        "Run `repair_design_spec` & `analyze_epitope_usage`: verify epitope accessibility/steric "
        "separation and resample backbones rather than tweaking side-chains."
    ),
    "interface_binding": (
        "Strengthen primary interface hotspots (alanine-scan anchors, hotspot-seeded backbone "
        "generation, or alternative binder geometry)."
    ),
    "interface_packing": (
        "Run `DesignRepairer` + local `FastRelax` / `OpenMMRelax` to fix clashes, dBUNS, and "
        "Connolly Sc while protecting binding anchors."
    ),
    "developability_specificity": (
        "Apply surface negative-design / SAP-reducing mutations away from protected anchors "
        "via `DesignRepairer` to clear aggregation, chemical liabilities, or off-target binding."
    ),
    "under_measurement_or_variance": (
        "Run multi-draw confirmation (`screen_and_confirm` / `plan_funnel`) and independent "
        "cross-family co-folding (`cross_family_verify`) before trusting single-draw screening hits."
    ),
}


@dataclass(frozen=True)
class FailureCauseAttribution:
    """Ranked causal failure pillar with Wilson 95% CI, sole-blocker count, and evidence."""

    pillar: FailurePillar
    n_affected: int
    fraction_affected: float
    wilson_ci95: tuple[float, float]
    sole_blocker_count: int
    affected_design_ids: tuple[str, ...]
    evidence_summary: str
    recommended_action: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pillar": self.pillar,
            "n_affected": self.n_affected,
            "fraction_affected": round(self.fraction_affected, 4),
            "wilson_ci95": [round(self.wilson_ci95[0], 4), round(self.wilson_ci95[1], 4)],
            "sole_blocker_count": self.sole_blocker_count,
            "affected_design_ids": list(self.affected_design_ids),
            "evidence_summary": self.evidence_summary,
            "recommended_action": self.recommended_action,
        }


@dataclass(frozen=True)
class CohortFailureAttributionReport:
    """Quantitative cohort-level failure attribution ranking causal pillars with CIs & rescues."""

    cohort_name: str
    n_designs: int
    n_passing: int
    n_failing_or_under_measured: int
    dominant_pillar: FailurePillar | None
    causes: tuple[FailureCauseAttribution, ...]
    bucket_counts: dict[str, int]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "cohort_name": self.cohort_name,
            "n_designs": self.n_designs,
            "n_passing": self.n_passing,
            "n_failing_or_under_measured": self.n_failing_or_under_measured,
            "dominant_pillar": self.dominant_pillar,
            "causes": [c.to_dict() for c in self.causes],
            "bucket_counts": dict(self.bucket_counts),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Cohort Failure Attribution (`{self.cohort_name}`)",
            "",
            f"- **Designs:** `{self.n_designs}` | **Confirmed Pass:** `{self.n_passing}` | "
            f"**Failing / Under-Measured:** `{self.n_failing_or_under_measured}`",
            f"- **Dominant Cause:** `{self.dominant_pillar or 'none'}`",
            f"- **Summary:** {self.summary}",
        ]
        if self.causes:
            lines.extend(
                [
                    "",
                    "| Rank | Causal Pillar | Affected | Rate (95% Wilson CI) | Sole-Blocker | Recommended Action |",
                    "| ---: | :--- | ---: | :--- | ---: | :--- |",
                ]
            )
            for idx, c in enumerate(self.causes, 1):
                lines.append(
                    f"| {idx} | `{c.pillar}` | {c.n_affected}/{self.n_designs} | "
                    f"{100.0 * c.fraction_affected:.1f}% [{100.0 * c.wilson_ci95[0]:.1f}%, {100.0 * c.wilson_ci95[1]:.1f}%] | "
                    f"**{c.sole_blocker_count}** | {c.recommended_action} |"
                )
        return "\n".join(lines)


def _gate_name_to_pillar(gate_name: str) -> FailurePillar | None:
    """Map a gate name to a causal failure pillar using exact word tokens (never 2-letter substrings!)."""
    import re as _re

    tokens = set(_re.split(r"[^a-z0-9]+", gate_name.lower())) - {""}
    if tokens & {"fold", "folding", "monomer", "collapse", "plddt", "monomer_plddt", "stability"}:
        return "folding_stability"
    if tokens & {"epitope", "dockq", "hotspot", "hotspots", "paratope"}:
        return "epitope_targeting"
    if tokens & {
        "sap",
        "agg",
        "aggregation",
        "liab",
        "liability",
        "liabilities",
        "tap",
        "spec",
        "specificity",
        "self",
        "dev",
        "developability",
        "charge",
        "viscosity",
    }:
        return "developability_specificity"
    if tokens & {"sc", "pack", "packstat", "clash", "clashscore", "buns", "dbuns", "hbonds"}:
        return "interface_packing"
    if tokens & {
        "ipsae",
        "pdockq",
        "pdockq2",
        "iptm",
        "dg",
        "affinity",
        "binding",
        "bind",
        "interface",
    }:
        return "interface_binding"
    return None


def attribute_failures(
    cohort: Any,
    *,
    min_confirm_draws: int = 5,
    cohort_name: str | None = None,
    require_cross_family: bool = False,
) -> CohortFailureAttributionReport:
    """Attribute cohort failures into ranked causal pillars with Wilson CIs & sole-blocker counts.

    Accepts any of:
    - ``CanonicalCampaignArtifact`` (automatically inspects draw counts, optional cross-family
      coverage, gates, verdicts, and failure buckets!)
    - ``CampaignReport`` (from ``CampaignAnalyzer``)
    - ``Sequence[DesignResult | FailureBucketReport]``
    """
    from demotic.diagnostics.campaign import CampaignReport
    from demotic.diagnostics.campaign_schema import CanonicalCampaignArtifact, DesignResult

    records: list[
        tuple[str, set[FailurePillar], str, str, bool]
    ] = []  # (id, pillars, primary_bucket, detail, is_pass)
    resolved_name = cohort_name or "cohort"

    if isinstance(cohort, CanonicalCampaignArtifact):
        resolved_name = cohort_name or cohort.campaign_name
        eff_min_draws = max(int(min_confirm_draws), int(cohort.min_confirm_draws))
        items: Sequence[Any] = cohort.designs
    elif isinstance(cohort, CampaignReport):
        eff_min_draws = int(min_confirm_draws)
        items = cohort.entries
    elif isinstance(cohort, Sequence) and not isinstance(cohort, (str, bytes)):
        eff_min_draws = int(min_confirm_draws)
        items = cohort
    else:
        raise TypeError(
            "attribute_failures expects a CanonicalCampaignArtifact, CampaignReport, or "
            f"sequence of DesignResult/FailureBucketReport, got {type(cohort).__name__}."
        )

    if not items:
        raise ValueError("attribute_failures requires a non-empty cohort.")

    bucket_counts: Counter[str] = Counter()
    for item in items:
        pillars: set[FailurePillar] = set()
        if isinstance(item, DesignResult):
            did = item.uid
            pb = str(item.failure_bucket or "low_confidence_or_weak_binding")
            bucket_counts[pb] += 1
            if pb in _BUCKET_TO_PILLAR:
                pillars.add(_BUCKET_TO_PILLAR[pb])
            # Detect under-measurement explicitly (including 0-draw passes!)
            has_enough_draws = bool(item.draws) and item.min_draws_across_metrics >= eff_min_draws
            if item.verdict == "under_measured" or (
                item.verdict in ("pass", "near_miss") and not has_enough_draws
            ):
                pillars.add("under_measurement_or_variance")
            if (
                require_cross_family
                and item.verdict == "pass"
                and item.n_distinct_predictor_families < 2
            ):
                pillars.add("under_measurement_or_variance")
            for gname, gstat in item.gates.items():
                if gstat != "failed":
                    continue
                mapped_p = _gate_name_to_pillar(gname)
                if mapped_p is not None:
                    pillars.add(mapped_p)
            # Never count fail/vetoed/near_miss/under_measured as passing even if failure_bucket was mislabeled!
            if item.verdict == "vetoed" and not pillars:
                pillars.add("developability_specificity")
            elif item.verdict in ("fail", "near_miss") and not pillars:
                pillars.add("interface_binding")
            is_pass = item.is_confirmed_pass(eff_min_draws) and not pillars
            detail = item.notes or pb
            records.append((did, pillars, pb, detail, is_pass))
        elif isinstance(item, FailureBucketReport):
            did = item.design_name
            pb = item.primary_bucket
            bucket_counts[pb] += 1
            for b in (item.primary_bucket, *item.secondary_buckets):
                if b in _BUCKET_TO_PILLAR:
                    pillars.add(_BUCKET_TO_PILLAR[b])
            records.append((did, pillars, pb, item.root_cause_summary, not pillars))
        else:
            # CampaignEntry from CampaignAnalyzer
            did = str(getattr(item, "name", "design"))
            pb = str(getattr(item, "failure_bucket", "passes_all"))
            bucket_counts[pb] += 1
            if pb in _BUCKET_TO_PILLAR:
                pillars.add(_BUCKET_TO_PILLAR[pb])
            for gname in getattr(item, "failed_gates", ()):
                mapped_p = _gate_name_to_pillar(str(gname))
                if mapped_p is not None:
                    pillars.add(mapped_p)
            records.append((did, pillars, pb, pb, not pillars))

    n_total = len(records)
    n_pass = sum(1 for _d, _ps, _pb, _det, ok in records if ok)
    n_fail = n_total - n_pass

    all_pillars: tuple[FailurePillar, ...] = (
        "folding_stability",
        "epitope_targeting",
        "interface_binding",
        "interface_packing",
        "developability_specificity",
        "under_measurement_or_variance",
    )

    causes: list[FailureCauseAttribution] = []
    for p in all_pillars:
        aff = [did for did, ps, _pb, _det, _ok in records if p in ps]
        if not aff:
            continue
        sole = sum(1 for _did, ps, _pb, _det, _ok in records if ps == {p})
        frac = len(aff) / max(n_total, 1)
        ci_lo, ci_hi = wilson_ci95(len(aff), n_total)
        ev_sum = (
            f"{len(aff)}/{n_total} designs ({100.0 * frac:.1f}%, 95% Wilson CI "
            f"[{100.0 * ci_lo:.1f}%, {100.0 * ci_hi:.1f}%]) affected by `{p}`; "
            f"{sole} design(s) blocked SOLELY by this pillar."
        )
        causes.append(
            FailureCauseAttribution(
                pillar=p,
                n_affected=len(aff),
                fraction_affected=frac,
                wilson_ci95=(ci_lo, ci_hi),
                sole_blocker_count=sole,
                affected_design_ids=tuple(aff),
                evidence_summary=ev_sum,
                recommended_action=_PILLAR_ACTIONS[p],
            )
        )

    causes.sort(key=lambda c: (-c.n_affected, -c.sole_blocker_count, c.pillar))
    dom = causes[0].pillar if causes else None
    if dom is None:
        summary = (
            f"All {n_total}/{n_total} designs in `{resolved_name}` clear every failure pillar."
        )
    else:
        top = causes[0]
        summary = (
            f"Dominant failure cause in `{resolved_name}` is `{dom}` "
            f"({top.n_affected}/{n_total} designs, {100.0 * top.fraction_affected:.1f}%; "
            f"{top.sole_blocker_count} sole-blocker rescue(s)). {top.recommended_action}"
        )

    prov = capture_provenance(
        input_sha256=hash_payload([(did, sorted(ps)) for did, ps, _pb, _det, _ok in records]),
        parameters={"cohort_name": resolved_name, "n_designs": n_total, "dominant_pillar": dom},
        device="cpu",
    )
    return CohortFailureAttributionReport(
        cohort_name=resolved_name,
        n_designs=n_total,
        n_passing=n_pass,
        n_failing_or_under_measured=n_fail,
        dominant_pillar=dom,
        causes=tuple(causes),
        bucket_counts=dict(bucket_counts),
        summary=summary,
        provenance=prov,
    )
