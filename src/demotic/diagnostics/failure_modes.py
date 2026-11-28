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
from typing import Literal

import numpy as np

from demotic.analysis.confidence import ConfidenceReport
from demotic.analysis.interface import EnsembleInterfaceReport, InterfaceReport
from demotic.analysis.specificity import SpecificityMarginReport
from demotic.analysis.stability import BoundVsUnboundReport, MonomerStabilityReport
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
    name = diagnostic.pose_name if (diagnostic is not None and design_name == "design") else design_name

    triggered: list[tuple[FailureBucket, str]] = []
    evidence: dict[str, object] = {}

    # 1. Fails to fold alone (monomer stability / pre-organization)
    if monomer is not None:
        mono_rep = monomer.monomer_stability if isinstance(monomer, BoundVsUnboundReport) else monomer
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
            weak_reasons.append(f"dG_separated={iface.dG_separated:.2f} > {max_dg_separated:.1f} REU")
    if weak_reasons:
        triggered.append(
            ("low_confidence_or_weak_binding", "Weak binding signal: " + "; ".join(weak_reasons) + ".")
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
            pack_reasons.append(f"high clashscore={diagnostic.clash_report.clashscore:.1f} > {max_clashscore:.1f}")
    if pack_reasons:
        triggered.append(
            ("docks_but_packs_badly", "Interface packing/steric issues: " + "; ".join(pack_reasons) + ".")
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
            ("high_variance_unstable", "Unstable draw distribution: " + "; ".join(var_reasons) + ".")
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
            dev_reasons.append(f"{dev.n_exposed_high_risk_liabilities} exposed high-risk chemical liabilities")
    if dev_reasons:
        triggered.append(
            ("developability_or_specificity_veto", "Developability/selectivity block: " + "; ".join(dev_reasons) + ".")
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
