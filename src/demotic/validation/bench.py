"""Standardized, cryptographically fingerprinted CalibrationBench for reproducible judge comparison.

Ensures every lab and every pipeline iteration evaluates scoring metrics on the EXACT
same labeled positive controls + multi-class adversarial decoy cohort (including optional
wet-lab failure or cross-docked decoys), reporting AP (PR-AUC), ROC-AUC, BEDROC(20),
Top-k enrichment, precision-at-tail, bootstrap 95% CIs, and per-decoy blind spots.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import norm

from demotic.analysis.confidence import ConfidenceReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.utils import atomic_write_text
from demotic.theorems import (
    TheoremCertificate,
    certify_sample_complexity,
    certify_separability_ceiling,
)
from demotic.validation.certification import CertificationReport, certify
from demotic.validation.decoy_generator import (
    DEFAULT_DECOY_KINDS,
    DecoyKind,
    GeneratedDecoy,
    make_decoys,
)
from demotic.validation.metrics_registry import MetricSpec

BenchStratum = Literal["native_vs_native", "design_vs_design", "crystal_vs_generated", "default"]
BenchPartition = Literal["development", "calibration", "evaluation", "unspecified"]


def min_detectable_auc(
    n_pos: int,
    n_neg: int,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Exact small-sample-guarded Hanley-McNeil (1982) minimum detectable ROC-AUC (one-sided ``alpha``).

    First checks whether the exact one-sided Mann-Whitney U test can mathematically reject at
    significance ``alpha`` even with perfect separation (``1 / comb(n_pos + n_neg, n_pos) <= alpha``).
    When exact rejection is impossible (e.g. ``(2, 3)`` or ``(2, 4)`` at ``alpha=0.05``), returns ``1.0``.
    Otherwise bisects Hanley-McNeil's variance equation:
    ``Var(AUC) = (A*(1-A) + (n_pos-1)*(Q1 - A^2) + (n_neg-1)*(Q2 - A^2)) / (n_pos * n_neg)``.
    """
    import math as _math

    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if not (0.5 <= float(power) < 1.0):
        raise ValueError(f"power must be in [0.5, 1), got {power}.")
    if n_pos < 1 or n_neg < 1:
        return 1.0
    # Exact permutation floor: minimum attainable one-sided Mann-Whitney U p-value at AUC = 1.0
    min_exact_p = 1.0 / _math.comb(int(n_pos) + int(n_neg), int(n_pos))
    if min_exact_p > float(alpha):
        return 1.0

    z_a = float(norm.ppf(1.0 - float(alpha)))
    z_b = float(norm.ppf(float(power)))
    se_null = float(np.sqrt((n_pos + n_neg + 1.0) / (12.0 * n_pos * n_neg)))

    def _achieves_power(auc: float) -> bool:
        q1 = auc / (2.0 - auc)
        q2 = (2.0 * auc * auc) / (1.0 + auc)
        var = (
            auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)
        ) / (n_pos * n_neg)
        se_alt = float(np.sqrt(max(var, 1e-12)))
        return (auc - 0.5) >= (z_a * se_null + z_b * se_alt)

    if not _achieves_power(0.9999):
        return 1.0
    lo, hi = 0.5, 0.9999
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _achieves_power(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


@dataclass(frozen=True)
class BenchItem:
    """Single labeled entry in a ``CalibrationBench`` with lineage, family, study, lab & partition metadata."""

    item_id: str
    pose: Pose
    label: int  # 1 = positive control, 0 = negative decoy
    kind: str  # e.g. 'positive_control', 'greasy_interface', 'wet_lab_failure', 'cross_docked'
    sha256: str
    stratum: str = "default"  # e.g. 'native_vs_native', 'design_vs_design', 'crystal_vs_generated'
    parent_id: str = (
        ""  # parent structure / candidate lineage (so 100 variants from 2 parents stay visible!)
    )
    target_family: str = ""  # target or protein-family grouping for leak-free GroupKFold splitting
    study_id: str = ""  # study / campaign identifier
    lab_id: str = ""  # contributing laboratory identifier
    endpoint: str = ""  # experimental endpoint (e.g. 'spr_kd_nm', 'skempi_ddg_kcal_mol')
    condition_summary: str = ""  # experimental condition summary (e.g. 'pH 7.4, 298 K, PBS')
    label_evidence: str = ""  # evidence supporting the positive/negative label
    partition: BenchPartition = "unspecified"


@dataclass(frozen=True)
class GroupSplitReport:
    """Leak-free group-based Development / Calibration / Evaluation partition of a CalibrationBench."""

    group_by: str
    n_total_items: int
    n_unique_groups: int
    development: CalibrationBench | None
    calibration: CalibrationBench | None
    evaluation: CalibrationBench | None
    groups_by_partition: dict[str, tuple[str, ...]]
    zero_group_overlap_verified: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "group_by": self.group_by,
            "n_total_items": self.n_total_items,
            "n_unique_groups": self.n_unique_groups,
            "n_development": len(self.development.items) if self.development else 0,
            "n_calibration": len(self.calibration.items) if self.calibration else 0,
            "n_evaluation": len(self.evaluation.items) if self.evaluation else 0,
            "groups_by_partition": {k: list(v) for k, v in self.groups_by_partition.items()},
            "zero_group_overlap_verified": self.zero_group_overlap_verified,
        }


def evaluate_bench_power(
    *,
    bench_name: str,
    n_controls: int,
    n_decoys: int,
    n_unique_control_parents: int = 0,
    n_unique_decoy_parents: int = 0,
    n_unique_parents: int | None = None,
    n_ctrl_untracked: int = 0,
    n_dec_untracked: int = 0,
    alpha: float = 0.05,
    power: float = 0.80,
    target_auc: float = 0.75,
    max_detectable_auc: float = 0.92,
    min_samples_per_class: int = 5,
    min_unique_parents: int | None = None,
    enforce_parent_power: bool = True,
) -> BenchPowerReport:
    """Pure-math statistical power & lineage-pseudoreplication gate (no Pose construction needed)."""
    import math as _math

    if not (0.5 < float(target_auc) < 1.0):
        raise ValueError(f"target_auc must be in (0.5, 1.0), got {target_auc}.")
    if not (0.5 < float(max_detectable_auc) <= 1.0):
        raise ValueError(f"max_detectable_auc must be in (0.5, 1.0], got {max_detectable_auc}.")
    n_pos = int(n_controls)
    n_neg = int(n_decoys)
    n_ctrl_p = int(n_unique_control_parents)
    n_dec_p = int(n_unique_decoy_parents)
    n_all_p = int(n_unique_parents) if n_unique_parents is not None else (n_ctrl_p + n_dec_p)

    exact_min_p = 1.0 / _math.comb(n_pos + n_neg, n_pos) if (n_pos > 0 and n_neg > 0) else 1.0
    m_auc = min_detectable_auc(n_pos, n_neg, alpha=alpha, power=power)
    eff_n_pos = (n_ctrl_p + int(n_ctrl_untracked)) if n_ctrl_p > 0 else n_pos
    eff_n_neg = (n_dec_p + int(n_dec_untracked)) if n_dec_p > 0 else n_neg
    eff_m_auc = min_detectable_auc(eff_n_pos, eff_n_neg, alpha=alpha, power=power)
    req_n = _required_balanced_n_for_auc(target_auc, alpha=alpha, power=power)

    refusals: list[str] = []
    if n_pos < int(min_samples_per_class):
        refusals.append(
            f"Insufficient positive controls ({n_pos} < required {min_samples_per_class})."
        )
    if n_neg < int(min_samples_per_class):
        refusals.append(
            f"Insufficient negative decoys ({n_neg} < required {min_samples_per_class})."
        )
    if exact_min_p > float(alpha):
        refusals.append(
            f"Exact Mann-Whitney permutation floor p={exact_min_p:.4f} > alpha={alpha:.3g} "
            "(mathematically impossible to reach significance even at AUC=1.0)."
        )
    if m_auc > float(max_detectable_auc):
        refusals.append(
            f"Min detectable AUC ({m_auc:.3f} at {power:.0%} power) exceeds gate ceiling "
            f"{max_detectable_auc:.2f}; need >= {req_n} positives & {req_n} negatives "
            f"to power target AUC={target_auc:.2f}."
        )
    if (
        enforce_parent_power
        and (n_ctrl_p > 0 or n_dec_p > 0)
        and (eff_n_pos < n_pos or eff_n_neg < n_neg)
        and eff_m_auc > float(max_detectable_auc)
    ):
        refusals.append(
            f"Parent-clustered pseudoreplication: effective independent lineages ({eff_n_pos} ctrl / "
            f"{eff_n_neg} decoy) yield effective min detectable AUC={eff_m_auc:.3f} > {max_detectable_auc:.2f}."
        )
    if min_unique_parents is not None and n_all_p < int(min_unique_parents):
        refusals.append(
            f"Insufficient independent parent lineages ({n_all_p} < required {min_unique_parents})."
        )

    can_cert = len(refusals) == 0
    if can_cert:
        summary = (
            f"Bench `{bench_name}` passes power gate ({n_pos} controls vs {n_neg} decoys; "
            f"min detectable AUC={m_auc:.3f} <= {max_detectable_auc:.2f})."
        )
    else:
        summary = (
            f"Certification REFUSED on `{bench_name}` (underpowered: {n_pos} controls vs {n_neg} decoys, "
            f"min detectable AUC={m_auc:.3f}; need >= {req_n} per class for AUC={target_auc:.2f})."
        )

    cert_thm: TheoremCertificate | None = None
    if 0.0 < float(alpha) < 0.5:
        cert_n_neg = eff_n_neg if enforce_parent_power else n_neg
        cert_thm = certify_sample_complexity(
            alpha=float(alpha),
            delta=0.05,
            n_observed_negatives=cert_n_neg if cert_n_neg >= 1 else None,
        )

    return BenchPowerReport(
        bench_name=bench_name,
        n_controls=n_pos,
        n_decoys=n_neg,
        n_unique_control_parents=n_ctrl_p,
        n_unique_decoy_parents=n_dec_p,
        n_unique_parents=n_all_p,
        alpha=float(alpha),
        target_power=float(power),
        target_auc=float(target_auc),
        max_detectable_auc=float(max_detectable_auc),
        exact_min_p_value=float(exact_min_p),
        min_detectable_auc=float(m_auc),
        effective_min_detectable_auc=float(eff_m_auc),
        min_detectable_cliffs_delta=float(2.0 * m_auc - 1.0),
        required_n_per_class_for_target_auc=req_n,
        can_certify=can_cert,
        refusal_reasons=tuple(refusals),
        summary=summary,
        certification_certificate=cert_thm,
    )


@dataclass(frozen=True)
class BenchPowerReport:
    """Statistical power & minimum-detectable-effect gate for a ``CalibrationBench``.

    Prevents premature judge certification on tiny or heavily parent-clustered benchmarks by
    computing exact Mann-Whitney permutation floors, Hanley-McNeil minimum detectable AUC and
    Cliff's delta, effective parent-clustered sample sizes, and the exact required sample size
    per class to power a target AUC.
    """

    bench_name: str
    n_controls: int
    n_decoys: int
    n_unique_control_parents: int
    n_unique_decoy_parents: int
    n_unique_parents: int
    alpha: float
    target_power: float
    target_auc: float
    max_detectable_auc: float
    exact_min_p_value: float
    min_detectable_auc: float
    effective_min_detectable_auc: float
    min_detectable_cliffs_delta: float
    required_n_per_class_for_target_auc: int
    can_certify: bool
    refusal_reasons: tuple[str, ...]
    summary: str
    certification_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "bench_name": self.bench_name,
            "n_controls": self.n_controls,
            "n_decoys": self.n_decoys,
            "n_unique_control_parents": self.n_unique_control_parents,
            "n_unique_decoy_parents": self.n_unique_decoy_parents,
            "n_unique_parents": self.n_unique_parents,
            "alpha": self.alpha,
            "target_power": self.target_power,
            "target_auc": self.target_auc,
            "max_detectable_auc": self.max_detectable_auc,
            "exact_min_p_value": round(self.exact_min_p_value, 6),
            "min_detectable_auc": round(self.min_detectable_auc, 4),
            "effective_min_detectable_auc": round(self.effective_min_detectable_auc, 4),
            "min_detectable_cliffs_delta": round(self.min_detectable_cliffs_delta, 4),
            "required_n_per_class_for_target_auc": self.required_n_per_class_for_target_auc,
            "can_certify": self.can_certify,
            "refusal_reasons": list(self.refusal_reasons),
            "summary": self.summary,
            "certification_certificate": (
                self.certification_certificate.to_dict()
                if self.certification_certificate is not None
                else None
            ),
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Benchmark Power Analysis (`{self.bench_name}`)",
            "",
            f"- **Certification Allowed:** `{'YES' if self.can_certify else 'REFUSED (UNDERPOWERED)'}`",
            f"- **Sample Sizes:** `{self.n_controls}` controls vs `{self.n_decoys}` decoys "
            f"(unique parents: `{self.n_unique_parents}`)",
            f"- **Exact Min Attainable p-value:** `{self.exact_min_p_value:.4g}` (alpha=`{self.alpha:.3g}`)",
            f"- **Min Detectable ROC-AUC ({self.target_power:.0%} power):** `{self.min_detectable_auc:.3f}` "
            f"(Cliff's delta `{self.min_detectable_cliffs_delta:+.3f}`; parent-effective `{self.effective_min_detectable_auc:.3f}`)",
            f"- **Required Balanced N per Class for AUC >= {self.target_auc:.2f}:** `{self.required_n_per_class_for_target_auc}`",
            f"- **Summary:** {self.summary}",
        ]
        if self.refusal_reasons:
            lines.extend(["", "## Certification Refusal Reasons", ""])
            for r in self.refusal_reasons:
                lines.append(f"- {r}")
        return "\n".join(lines)


def _required_balanced_n_for_auc(
    target_auc: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    max_n: int = 10000,
) -> int:
    """Solve smallest balanced n_pos == n_neg achieving min_detectable_auc <= target_auc."""
    if target_auc <= 0.501:
        return max_n
    lo = 2
    hi = 32
    while hi < max_n and min_detectable_auc(hi, hi, alpha=alpha, power=power) > target_auc:
        lo = hi + 1
        hi = min(max_n, hi * 2)
    if min_detectable_auc(hi, hi, alpha=alpha, power=power) > target_auc:
        return max_n
    while lo < hi:
        mid = (lo + hi) // 2
        if min_detectable_auc(mid, mid, alpha=alpha, power=power) <= target_auc:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


@dataclass(frozen=True)
class BenchEvaluationReport:
    """Standardized small-sample-aware, lineage-transparent & difficulty-stratified benchmark report."""

    bench_name: str
    bench_sha256: str
    metric_name: str
    certification: CertificationReport
    average_precision: float
    roc_auc: float
    bedroc_20: float
    ef_1pct: float
    ef_5pct: float
    ef_10pct: float
    precision_at_recall_80: float
    recall_at_fpr_05: float
    top_k_hits: dict[int, int] = field(default_factory=dict)
    min_detectable_auc_80: float = 0.5
    is_underpowered: bool = False
    per_stratum: dict[str, dict[str, object]] = field(default_factory=dict)
    n_unique_parents: int = 0
    n_unique_families: int = 0
    n_unique_studies: int = 0
    n_unique_labs: int = 0
    lineage_warnings: tuple[str, ...] = ()
    power_report: BenchPowerReport | None = None
    separability_certificate: TheoremCertificate | None = None

    @property
    def verdict(self) -> Literal["certified", "rejected", "underpowered"]:
        """Power-gated verdict: NEVER returns ``'certified'`` when the bench fails power gating."""
        if self.is_underpowered or (
            self.power_report is not None and not self.power_report.can_certify
        ):
            return "underpowered"
        return self.certification.verdict

    @property
    def passed(self) -> bool:
        """True strictly when certified AND adequately powered."""
        return self.verdict == "certified"

    def to_dict(self) -> dict[str, object]:
        return {
            "bench_name": self.bench_name,
            "bench_sha256": self.bench_sha256,
            "metric_name": self.metric_name,
            "verdict": self.verdict,
            "is_underpowered": self.is_underpowered,
            "min_detectable_auc_80": round(self.min_detectable_auc_80, 4),
            "power_report": self.power_report.to_dict() if self.power_report is not None else None,
            "separability_certificate": (
                self.separability_certificate.to_dict()
                if self.separability_certificate is not None
                else None
            ),
            "average_precision": round(self.average_precision, 4),
            "roc_auc": round(self.roc_auc, 4),
            "roc_auc_ci95": [
                round(self.certification.auc_ci95_low, 4),
                round(self.certification.auc_ci95_high, 4),
            ],
            "bedroc_20": round(self.bedroc_20, 4),
            "enrichment_factors": {
                "ef_1pct": round(self.ef_1pct, 3),
                "ef_5pct": round(self.ef_5pct, 3),
                "ef_10pct": round(self.ef_10pct, 3),
            },
            "precision_at_recall_80": round(self.precision_at_recall_80, 4),
            "recall_at_fpr_05": round(self.recall_at_fpr_05, 4),
            "top_k_hits": {str(k): v for k, v in self.top_k_hits.items()},
            "lineage_summary": {
                "n_items": self.certification.n_controls + self.certification.n_decoys,
                "n_unique_parents": self.n_unique_parents,
                "n_unique_families": self.n_unique_families,
                "n_unique_studies": self.n_unique_studies,
                "n_unique_labs": self.n_unique_labs,
                "warnings": list(self.lineage_warnings),
            },
            "per_stratum": dict(self.per_stratum),
            "per_decoy_kind": {
                k: v.to_dict() for k, v in self.certification.per_decoy_kind.items()
            },
            "provenance": self.certification.provenance.to_dict()
            if self.certification.provenance
            else None,
        }


def _tail_metrics(
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    higher_is_better: bool,
    top_ks: Sequence[int] = (1, 5, 10),
) -> tuple[float, float, dict[int, int]]:
    """Compute tie-invariant EF@1%, precision at >=80% recall, and expected Hits@k."""
    from demotic.validation.certification import _enrichment_factor, _expected_hits_top_k

    p = pos if higher_is_better else -pos
    n = neg if higher_is_better else -neg
    n_pos = len(p)
    n_tot = n_pos + len(n)
    ef1 = _enrichment_factor(p, n, 0.01)

    # Grouped-tie precision at >=80% recall (constant scorer gets exact base_rate, never 1.0!)
    scores = np.concatenate([p, n])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(n), dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = labels[order]

    tp_cum = 0.0
    n_cum = 0.0
    prec_at_r80 = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        tp_cum += float(np.sum(sorted_y[i:j]))
        n_cum += float(j - i)
        if tp_cum / max(n_pos, 1) >= 0.80:
            prec_at_r80 = float(tp_cum / n_cum)
            break
        i = j

    hits_k = {int(k): int(round(_expected_hits_top_k(p, n, int(k)))) for k in top_ks}
    return ef1, prec_at_r80, hits_k


class CalibrationBench:
    """Reproducible, SHA-256 fingerprinted benchmark of positive controls & adversarial decoys."""

    def __init__(
        self,
        name: str,
        items: Sequence[BenchItem],
        *,
        provenance: ProvenanceStamp | None = None,
    ) -> None:
        if not items:
            raise ValueError("CalibrationBench requires at least one BenchItem.")
        self.name = name
        self.items: tuple[BenchItem, ...] = tuple(items)
        self.controls: tuple[BenchItem, ...] = tuple(it for it in self.items if it.label == 1)
        self.decoys: tuple[BenchItem, ...] = tuple(it for it in self.items if it.label == 0)
        self.bench_sha256: str = hash_payload(
            [(it.item_id, it.label, it.kind, it.sha256) for it in self.items]
        )
        self.provenance = provenance or capture_provenance(
            input_sha256=self.bench_sha256,
            parameters={
                "bench_name": name,
                "n_controls": len(self.controls),
                "n_decoys": len(self.decoys),
            },
            device="cpu",
        )

    @classmethod
    def build(
        cls,
        controls: Pose | Sequence[Pose],
        *,
        name: str = "demotic_calibration_bench",
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        kinds: Sequence[DecoyKind] = DEFAULT_DECOY_KINDS,
        n_per_kind: int = 2,
        extra_decoys: Sequence[tuple[Pose, str]] | Sequence[GeneratedDecoy] | None = None,
        repack: bool = True,
        seed: int = 42,
    ) -> CalibrationBench:
        """Build a standardized benchmark from positive control Pose(s) + adversarial decoys."""
        ctrl_list = [controls] if isinstance(controls, Pose) else list(controls)
        if not ctrl_list:
            raise ValueError("CalibrationBench.build requires at least one control Pose.")

        items: list[BenchItem] = []
        for idx, cp in enumerate(ctrl_list):
            parent_lbl = cp.name or f"control_{idx + 1}"
            items.append(
                BenchItem(
                    item_id=parent_lbl,
                    pose=cp,
                    label=1,
                    kind="positive_control",
                    sha256=hash_pose(cp),
                    parent_id=parent_lbl,
                    label_evidence="experimental_crystal_complex",
                )
            )
            generated = make_decoys(
                cp,
                interface=interface,
                kinds=kinds,
                n_per_kind=n_per_kind,
                repack=repack,
                seed=seed + idx * 101,
            )
            for dec in generated:
                items.append(
                    BenchItem(
                        item_id=dec.pose.name,
                        pose=dec.pose,
                        label=0,
                        kind=dec.kind,
                        sha256=hash_pose(dec.pose),
                        parent_id=parent_lbl,
                        label_evidence=f"synthetic_decoy:{dec.kind}",
                    )
                )

        if extra_decoys:
            for e_idx, ed in enumerate(extra_decoys):
                if isinstance(ed, GeneratedDecoy):
                    ep, ekind = ed.pose, ed.kind
                else:
                    ep, ekind = ed[0], str(ed[1])
                items.append(
                    BenchItem(
                        item_id=ep.name or f"extra_decoy_{e_idx + 1}",
                        pose=ep,
                        label=0,
                        kind=ekind,
                        sha256=hash_pose(ep),
                    )
                )
        return cls(name=name, items=items)

    def power(
        self,
        *,
        alpha: float = 0.05,
        power: float = 0.80,
        target_auc: float = 0.75,
        max_detectable_auc: float = 0.92,
        min_samples_per_class: int = 5,
        min_unique_parents: int | None = None,
        enforce_parent_power: bool = True,
    ) -> BenchPowerReport:
        """Compute statistical power, minimum detectable ROC-AUC / Cliff's delta, and certification gate.

        Refuses certification (``can_certify=False``) when sample sizes fall below
        ``min_samples_per_class``, when the exact Mann-Whitney permutation floor exceeds ``alpha``,
        when ``min_detectable_auc > max_detectable_auc``, or when parent-clustered pseudoreplication
        causes ``effective_min_detectable_auc > max_detectable_auc`` (when ``parent_id`` metadata is
        present and ``enforce_parent_power=True``) or violates ``min_unique_parents``.
        """
        ctrl_parents = {it.parent_id for it in self.controls if it.parent_id}
        dec_parents = {it.parent_id for it in self.decoys if it.parent_id}
        n_ctrl_untracked = sum(1 for it in self.controls if not it.parent_id)
        n_dec_untracked = sum(1 for it in self.decoys if not it.parent_id)
        return evaluate_bench_power(
            bench_name=self.name,
            n_controls=len(self.controls),
            n_decoys=len(self.decoys),
            n_unique_control_parents=len(ctrl_parents),
            n_unique_decoy_parents=len(dec_parents),
            n_unique_parents=len(ctrl_parents | dec_parents),
            n_ctrl_untracked=n_ctrl_untracked,
            n_dec_untracked=n_dec_untracked,
            alpha=alpha,
            power=power,
            target_auc=target_auc,
            max_detectable_auc=max_detectable_auc,
            min_samples_per_class=min_samples_per_class,
            min_unique_parents=min_unique_parents,
            enforce_parent_power=enforce_parent_power,
        )

    def evaluate(
        self,
        metric: Callable[[Pose], float] | MetricSpec,
        *,
        metric_name: str | None = None,
        higher_is_better: bool | None = None,
        target_fpr: float = 0.05,
        min_samples_per_class: int = 5,
        max_detectable_auc: float = 0.92,
        min_unique_parents: int | None = None,
        expected_tv_distance: float = 0.50,
        n_bootstrap: int = 1000,
        seed: int = 42,
    ) -> BenchEvaluationReport:
        """Evaluate any callable or ``@metric``-decorated scorer on this exact benchmark."""
        spec: MetricSpec | None = None
        if isinstance(metric, MetricSpec):
            spec = metric
            fn = metric.fn
        elif callable(metric):
            fn = metric
            spec = getattr(metric, "metric_spec", None)
        else:
            raise TypeError("metric must be a callable or MetricSpec.")
        if fn is None:
            raise ValueError(f"MetricSpec {spec.name if spec else ''} has no callable attached.")

        m_name = metric_name or (spec.name if spec else getattr(fn, "__name__", "metric"))
        hib: Any = (
            higher_is_better
            if higher_is_better is not None
            else (spec.higher_is_better if spec is not None else "auto")
        )

        pos_scores = np.array([float(fn(it.pose)) for it in self.controls], dtype=np.float64)
        neg_scores = np.array([float(fn(it.pose)) for it in self.decoys], dtype=np.float64)
        decoy_kinds = [it.kind for it in self.decoys]

        pwr = self.power(
            alpha=0.05,
            power=0.80,
            target_auc=0.75,
            max_detectable_auc=max_detectable_auc,
            min_samples_per_class=min_samples_per_class,
            min_unique_parents=min_unique_parents,
        )

        cert = certify(
            None,
            pos_scores,
            neg_scores,
            descriptor_name=m_name,
            target_fpr=target_fpr,
            higher_is_better=hib,
            min_samples_per_class=min_samples_per_class,
            n_bootstrap=n_bootstrap,
            decoy_kinds=decoy_kinds,
            seed=seed,
        )
        ef1, prec_r80, hits_k = _tail_metrics(
            pos_scores, neg_scores, higher_is_better=cert.higher_is_better
        )
        m_auc = pwr.min_detectable_auc
        underpowered = cert.verdict == "underpowered" or not pwr.can_certify

        # Difficulty-stratified per-stratum evaluation (native_vs_native, design_vs_design, crystal_vs_generated)
        strata_pos: dict[str, list[float]] = defaultdict(list)
        strata_neg: dict[str, list[float]] = defaultdict(list)
        for it, sc in zip(self.controls, pos_scores, strict=True):
            strata_pos[it.stratum].append(float(sc))
        for it, sc in zip(self.decoys, neg_scores, strict=True):
            strata_neg[it.stratum].append(float(sc))

        per_stratum: dict[str, dict[str, object]] = {}
        for st_name in sorted(set(strata_pos.keys()) | set(strata_neg.keys())):
            sp = np.asarray(strata_pos.get(st_name, []), dtype=np.float64)
            sn = np.asarray(strata_neg.get(st_name, []), dtype=np.float64)
            if len(sp) < 1 or len(sn) < 1:
                per_stratum[st_name] = {
                    "n_pos": len(sp),
                    "n_neg": len(sn),
                    "verdict": "single_class_only",
                }
                continue
            scert = certify(
                None,
                sp,
                sn,
                descriptor_name=f"{m_name}[{st_name}]",
                target_fpr=target_fpr,
                higher_is_better=cert.higher_is_better,
                min_samples_per_class=min_samples_per_class,
                n_bootstrap=min(n_bootstrap, 500),
                seed=seed,
            )
            st_md = min_detectable_auc(len(sp), len(sn))
            per_stratum[st_name] = {
                "n_pos": len(sp),
                "n_neg": len(sn),
                "roc_auc": round(scert.auc, 4),
                "roc_auc_ci95": [round(scert.auc_ci95_low, 4), round(scert.auc_ci95_high, 4)],
                "average_precision": round(scert.pr_auc, 4),
                "min_detectable_auc_80": round(st_md, 4),
                "verdict": "underpowered"
                if (
                    len(sp) < min_samples_per_class
                    or len(sn) < min_samples_per_class
                    or st_md >= 0.98
                )
                else scert.verdict,
            }

        # Effective independent parent / family / study / lab accounting (prevents pseudoreplication!)
        tracked_parents = {it.parent_id for it in self.items if it.parent_id}
        untracked_parent_items = sum(1 for it in self.items if not it.parent_id)
        n_eff_parents = len(tracked_parents) if tracked_parents else 0
        families = {it.target_family for it in self.items if it.target_family}
        studies = {it.study_id for it in self.items if it.study_id}
        labs = {it.lab_id for it in self.items if it.lab_id}
        lin_warns: list[str] = []
        if untracked_parent_items > 0:
            lin_warns.append(
                f"{untracked_parent_items}/{len(self.items)} benchmark item(s) have no `parent_id` lineage recorded."
            )
        if n_eff_parents > 0 and len(self.items) >= 4 * n_eff_parents:
            lin_warns.append(
                f"Pseudoreplication / lineage clustering alert: {len(self.items)} benchmark items "
                f"derive from only {n_eff_parents} unique parent structure(s). Report effective parent "
                "count alongside total item count and use `group_split()` before calibration/evaluation."
            )
        if families and len(families) < 3:
            lin_warns.append(
                f"Narrow target-family breadth: only {len(families)} unique target family/families "
                f"({sorted(families)}); generalization across unrelated protein families is not established."
            )

        sep_cert: TheoremCertificate | None = None
        n_tot_items = len(self.controls) + len(self.decoys)
        if (
            len(self.controls) >= 1
            and len(self.decoys) >= 1
            and 0.0 <= float(expected_tv_distance) <= 1.0
        ):
            pi_obs = len(self.controls) / float(n_tot_items)
            if 0.0 < pi_obs < 1.0 and np.isfinite(cert.auc):
                sep_cert = certify_separability_ceiling(
                    pi=pi_obs,
                    tv_distance=float(expected_tv_distance),
                    observed_roc_auc=float(np.clip(cert.auc, 0.0, 1.0)),
                )

        return BenchEvaluationReport(
            bench_name=self.name,
            bench_sha256=self.bench_sha256,
            metric_name=m_name,
            certification=cert,
            average_precision=cert.pr_auc,
            roc_auc=cert.auc,
            bedroc_20=cert.bedroc_20,
            ef_1pct=ef1,
            ef_5pct=cert.ef_5pct,
            ef_10pct=cert.ef_10pct,
            precision_at_recall_80=prec_r80,
            recall_at_fpr_05=cert.tpr_at_target_fpr,
            top_k_hits=hits_k,
            min_detectable_auc_80=m_auc,
            is_underpowered=underpowered,
            per_stratum=per_stratum,
            n_unique_parents=n_eff_parents,
            n_unique_families=len(families),
            n_unique_studies=len(studies),
            n_unique_labs=len(labs),
            lineage_warnings=tuple(lin_warns),
            power_report=pwr,
            separability_certificate=sep_cert,
        )

    def group_split(
        self,
        *,
        group_by: Literal["parent_id", "target_family", "study_id", "lab_id"] = "parent_id",
        dev_frac: float = 0.50,
        cal_frac: float = 0.25,
        eval_frac: float = 0.25,
        seed: int = 42,
    ) -> GroupSplitReport:
        """Partition items into strictly group-disjoint Development, Calibration, and Evaluation benches.

        Prevents related variants from the same parent interface, target family, study, or lab from
        leaking across training, probability-calibration, and final held-out evaluation splits,
        while balancing positive/negative label coverage across partitions.
        """
        valid_group_fields = ("parent_id", "target_family", "study_id", "lab_id")
        if group_by not in valid_group_fields:
            raise ValueError(f"group_by must be one of {valid_group_fields}, got {group_by!r}.")
        if (
            dev_frac < 0.0
            or cal_frac < 0.0
            or eval_frac < 0.0
            or (dev_frac + cal_frac + eval_frac) <= 0.0
        ):
            raise ValueError("Partition fractions must be non-negative and sum to > 0.")

        by_group: dict[str, list[BenchItem]] = defaultdict(list)
        missing_group_items: list[str] = []
        for it in self.items:
            raw_g = str(getattr(it, group_by, "")).strip()
            if not raw_g:
                missing_group_items.append(it.item_id)
                continue
            by_group[raw_g].append(it)

        if missing_group_items:
            raise ValueError(
                f"Cannot perform leak-free group_split(group_by={group_by!r}): {len(missing_group_items)} "
                f"item(s) lack `{group_by}` metadata ({missing_group_items[:5]}). Populate `{group_by}` "
                "on every BenchItem before splitting."
            )

        groups = sorted(by_group.keys())
        rng = np.random.default_rng(int(seed))
        perm = [groups[i] for i in rng.permutation(len(groups))]

        total_f = dev_frac + cal_frac + eval_frac
        target_fracs = {
            "development": dev_frac / total_f,
            "calibration": cal_frac / total_f,
            "evaluation": eval_frac / total_f,
        }
        active_parts = [p for p, f in target_fracs.items() if f > 0.0]
        if len(groups) < len(active_parts):
            raise ValueError(
                f"Cannot form {len(active_parts)} group-disjoint partitions from only {len(groups)} "
                f"unique `{group_by}` group(s): {groups}."
            )

        # Stratified greedy group assignment: prioritize groups containing positives/both classes first
        def _has_pos(g: str) -> bool:
            return any(it.label == 1 for it in by_group[g])

        def _has_neg(g: str) -> bool:
            return any(it.label == 0 for it in by_group[g])

        ordered_groups = sorted(
            perm, key=lambda g: (not (_has_pos(g) and _has_neg(g)), not _has_pos(g))
        )
        assigned_groups: dict[str, list[str]] = {
            p: [] for p in ("development", "calibration", "evaluation")
        }
        assigned_counts: dict[str, int] = {
            p: 0 for p in ("development", "calibration", "evaluation")
        }
        assigned_pos: dict[str, int] = {p: 0 for p in ("development", "calibration", "evaluation")}
        assigned_neg: dict[str, int] = {p: 0 for p in ("development", "calibration", "evaluation")}
        total_items = len(self.items)

        # Seed each active partition with one group first
        for p, g in zip(active_parts, ordered_groups[: len(active_parts)], strict=True):
            assigned_groups[p].append(g)
            assigned_counts[p] += len(by_group[g])
            assigned_pos[p] += sum(1 for it in by_group[g] if it.label == 1)
            assigned_neg[p] += sum(1 for it in by_group[g] if it.label == 0)

        for g in ordered_groups[len(active_parts) :]:
            g_pos = sum(1 for it in by_group[g] if it.label == 1)
            g_neg = sum(1 for it in by_group[g] if it.label == 0)

            def _part_score(p: str, _gp: int = g_pos, _gn: int = g_neg) -> tuple[int, float]:
                # Strongly prefer giving a missing class to any partition lacking positives or negatives
                need_class = int(
                    (_gp > 0 and assigned_pos[p] == 0) or (_gn > 0 and assigned_neg[p] == 0)
                )
                deficit = target_fracs[p] - (assigned_counts[p] / max(total_items, 1))
                return (need_class, deficit)

            best_p = max(active_parts, key=_part_score)
            assigned_groups[best_p].append(g)
            assigned_counts[best_p] += len(by_group[g])
            assigned_pos[best_p] += g_pos
            assigned_neg[best_p] += g_neg

        def _make_sub(part_name: BenchPartition) -> CalibrationBench | None:
            gs = assigned_groups[part_name]
            if not gs:
                return None
            sub_items = [
                BenchItem(
                    item_id=it.item_id,
                    pose=it.pose,
                    label=it.label,
                    kind=it.kind,
                    sha256=it.sha256,
                    stratum=it.stratum,
                    parent_id=it.parent_id,
                    target_family=it.target_family,
                    study_id=it.study_id,
                    lab_id=it.lab_id,
                    endpoint=it.endpoint,
                    condition_summary=it.condition_summary,
                    label_evidence=it.label_evidence,
                    partition=part_name,
                )
                for g in gs
                for it in by_group[g]
            ]
            return CalibrationBench(name=f"{self.name}_{part_name}", items=sub_items)

        dev_b = _make_sub("development")
        cal_b = _make_sub("calibration")
        eval_b = _make_sub("evaluation")

        # Verify zero overlap across groups AND structure SHA-256 AND parent_id across partitions!
        s_dev = set(assigned_groups["development"])
        s_cal = set(assigned_groups["calibration"])
        s_eval = set(assigned_groups["evaluation"])
        groups_disjoint = not ((s_dev & s_cal) or (s_dev & s_eval) or (s_cal & s_eval))

        def _item_shas(b: CalibrationBench | None) -> set[str]:
            return {it.sha256 for it in b.items} if b is not None else set()

        sh_dev, sh_cal, sh_eval = _item_shas(dev_b), _item_shas(cal_b), _item_shas(eval_b)
        shas_disjoint = not ((sh_dev & sh_cal) or (sh_dev & sh_eval) or (sh_cal & sh_eval))
        disjoint = bool(groups_disjoint and shas_disjoint)

        return GroupSplitReport(
            group_by=group_by,
            n_total_items=total_items,
            n_unique_groups=len(groups),
            development=dev_b,
            calibration=cal_b,
            evaluation=eval_b,
            groups_by_partition={k: tuple(sorted(v)) for k, v in assigned_groups.items()},
            zero_group_overlap_verified=disjoint,
        )

    def compare(
        self,
        metrics: Mapping[str, Callable[[Pose], float]],
        **eval_kwargs: Any,
    ) -> list[BenchEvaluationReport]:
        """Evaluate and rank multiple metrics on this exact benchmark."""
        reps = [self.evaluate(fn, metric_name=name, **eval_kwargs) for name, fn in metrics.items()]
        reps.sort(
            key=lambda r: (r.certification.passed, r.average_precision, r.roc_auc), reverse=True
        )
        return reps

    def save_manifest(self, path: str | Path) -> Path:
        """Write benchmark metadata and SHA-256 manifest so results can be audited across labs."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "bench_sha256": self.bench_sha256,
            "n_controls": len(self.controls),
            "n_decoys": len(self.decoys),
            "items": [
                {
                    "item_id": it.item_id,
                    "label": it.label,
                    "kind": it.kind,
                    "stratum": it.stratum,
                    "parent_id": it.parent_id,
                    "target_family": it.target_family,
                    "study_id": it.study_id,
                    "lab_id": it.lab_id,
                    "endpoint": it.endpoint,
                    "condition_summary": it.condition_summary,
                    "label_evidence": it.label_evidence,
                    "partition": it.partition,
                    "sha256": it.sha256,
                }
                for it in self.items
            ],
            "provenance": self.provenance.to_dict(),
        }
        atomic_write_text(out, json.dumps(payload, indent=2))
        return out


# ---------------------------------------------------------------------------
# Target-Side Positive-Control Ceiling Probe & Target Failure Audit (P1-3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CeilingProbeReport:
    """Positive-control ceiling verification before declaring a design cohort a failure."""

    target_name: str
    known_binder_name: str
    metric_name: str
    n_draws: int
    control_median: float
    control_iqr: float
    control_std: float
    control_ci95: tuple[float, float]
    target_threshold: float
    achievable_threshold: float  # realistic threshold bounded by positive-control median - 0.5*IQR
    target_plddt_mean: float | None
    confidence_regime: str | None
    verdict: Literal["assay_ready", "assay_ceiling_limited", "target_backbone_unreliable"]
    explanation: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "known_binder_name": self.known_binder_name,
            "metric_name": self.metric_name,
            "n_draws": self.n_draws,
            "control_median": round(self.control_median, 4),
            "control_iqr": round(self.control_iqr, 4),
            "control_std": round(self.control_std, 4),
            "control_ci95": [round(self.control_ci95[0], 4), round(self.control_ci95[1], 4)],
            "target_threshold": round(self.target_threshold, 4),
            "achievable_threshold": round(self.achievable_threshold, 4),
            "target_plddt_mean": (
                None if self.target_plddt_mean is None else round(self.target_plddt_mean, 2)
            ),
            "confidence_regime": self.confidence_regime,
            "verdict": self.verdict,
            "explanation": self.explanation,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def ceiling_probe(
    positive_control_scores: Sequence[float],
    *,
    target_threshold: float,
    target_name: str = "target",
    known_binder_name: str = "known_binder",
    metric_name: str = "ipsae_min",
    higher_is_better: bool = True,
    target_plddt: Sequence[float] | np.ndarray | None = None,
    confidence_report: ConfidenceReport | None = None,
    min_target_plddt: float = 70.0,
    seed: int = 42,
) -> CeilingProbeReport:
    """Verify whether a known positive-control binder actually clears ``target_threshold`` in your setup.

    If a known real binder cannot clear ``target_threshold`` under your exact co-folding/scoring
    setup, the ceiling is the **assay/predictor**, NOT the designs!
    """
    arr = np.asarray(positive_control_scores, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("ceiling_probe requires at least one positive-control score draw.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("positive_control_scores must contain only finite numbers.")
    if not np.isfinite(float(target_threshold)):
        raise ValueError(f"target_threshold must be finite, got {target_threshold}.")

    q25, med, q75 = (float(x) for x in np.quantile(arr, [0.25, 0.5, 0.75]))
    iqr = q75 - q25
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    rng = np.random.default_rng(seed)
    if len(arr) >= 2:
        boots = np.median(rng.choice(arr, size=(1000, len(arr)), replace=True), axis=1)
        ci_lo, ci_hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
    else:
        ci_lo = ci_hi = med

    plddt_mean: float | None = None
    if target_plddt is not None and len(target_plddt) > 0:
        plddt_arr = np.asarray(target_plddt, dtype=np.float64)
        if not np.all(np.isfinite(plddt_arr)):
            raise ValueError("target_plddt must contain only finite numbers.")
        if float(np.max(plddt_arr)) <= 1.0 and float(np.min(plddt_arr)) >= 0.0:
            plddt_arr = plddt_arr * 100.0
        plddt_mean = float(np.mean(plddt_arr))

    regime = confidence_report.regime if confidence_report is not None else None
    sign = 1.0 if higher_is_better else -1.0
    clears = (sign * med) >= (sign * float(target_threshold))
    achievable = (med - 0.5 * iqr) if higher_is_better else (med + 0.5 * iqr)

    if plddt_mean is not None and plddt_mean < float(min_target_plddt):
        verdict: Literal["assay_ready", "assay_ceiling_limited", "target_backbone_unreliable"] = (
            "target_backbone_unreliable"
        )
        explanation = (
            f"Target backbone confidence is low (mean pLDDT={plddt_mean:.1f} < {min_target_plddt:.1f}); "
            "co-folding scores on this target construct are unreliable regardless of binder quality."
        )
    elif not clears:
        verdict = "assay_ceiling_limited"
        gate_str = f">= {achievable:.3f}" if higher_is_better else f"<= {achievable:.3f}"
        verb = "Relax threshold to"
        explanation = (
            f"Assay ceiling limited: known positive control `{known_binder_name}` achieved median "
            f"`{metric_name}`={med:.3f} (IQR={iqr:.3f}) which FAILS requested threshold "
            f"{target_threshold:.3f}. {verb} {gate_str} (or adjust predictor/MSA "
            "setup) before rejecting designed cohorts."
        )
    else:
        verdict = "assay_ready"
        explanation = (
            f"Positive control `{known_binder_name}` cleanly clears threshold ({med:.3f} vs "
            f"{target_threshold:.3f}, sigma_w={std:.3f}); assay setup is validated for cohort triage."
        )

    prov = capture_provenance(
        input_sha256=hash_payload([round(float(x), 5) for x in arr]),
        parameters={
            "target_name": target_name,
            "metric_name": metric_name,
            "target_threshold": target_threshold,
        },
        device="cpu",
    )
    return CeilingProbeReport(
        target_name=target_name,
        known_binder_name=known_binder_name,
        metric_name=metric_name,
        n_draws=len(arr),
        control_median=med,
        control_iqr=iqr,
        control_std=std,
        control_ci95=(ci_lo, ci_hi),
        target_threshold=float(target_threshold),
        achievable_threshold=float(achievable),
        target_plddt_mean=plddt_mean,
        confidence_regime=regime,
        verdict=verdict,
        explanation=explanation,
        provenance=prov,
    )


@dataclass(frozen=True)
class TargetAuditReport:
    """Target-centric cohort audit exposing recurring target-side failure residues & hydrophobicity."""

    target_chains: tuple[str, ...]
    n_designs: int
    per_residue_failure_counts: dict[str, int]
    top_failure_residues: list[tuple[str, int, float]]  # (pdb_label, count, fraction)
    target_hydrophobic_fraction: float
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_chains": list(self.target_chains),
            "n_designs": self.n_designs,
            "target_hydrophobic_fraction": round(self.target_hydrophobic_fraction, 4),
            "top_failure_residues": [
                {"residue": r, "count": c, "fraction": round(f, 4)}
                for r, c, f in self.top_failure_residues
            ],
            "per_residue_failure_counts": dict(self.per_residue_failure_counts),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def target_audit(
    target_pose: Pose,
    failure_residues_per_design: Sequence[Sequence[str]],
    *,
    target_chains: Sequence[str] | None = None,
) -> TargetAuditReport:
    """Aggregate target-side recurring defect residues and true surface hydrophobicity (SASA RSA >= 0.20)."""
    from demotic.analysis.surface import compute_sasa

    t_chains = tuple(target_chains) if target_chains is not None else tuple(target_pose.chains)
    t_set = set(t_chains)
    hydro_aas = {"A", "V", "I", "L", "M", "F", "W", "Y"}
    t_res = [r for r in target_pose.residues if r.chain_id in t_set and r.is_polymer]
    # True surface hydrophobicity: filter to solvent-exposed residues (SASA >= 25 A^2)
    sasa_vals = compute_sasa(target_pose).per_residue
    surf_res = [r for r in t_res if float(sasa_vals[r.index]) >= 25.0]
    denom_res = surf_res if surf_res else t_res
    hydro_frac = sum(1 for r in denom_res if r.aa1 in hydro_aas) / max(len(denom_res), 1)

    counts: Counter[str] = Counter()
    n_designs = len(failure_residues_per_design)
    for res_list in failure_residues_per_design:
        for lbl in set(res_list):
            if ":" in lbl and lbl.split(":", 1)[0] in t_set:
                counts[lbl] += 1

    top = [(r, c, c / max(n_designs, 1)) for r, c in counts.most_common(12)]
    prov = capture_provenance(
        input_sha256=hash_pose(target_pose),
        parameters={"target_chains": list(t_chains), "n_designs": n_designs},
        device="cpu",
    )
    return TargetAuditReport(
        target_chains=t_chains,
        n_designs=n_designs,
        per_residue_failure_counts=dict(counts),
        top_failure_residues=top,
        target_hydrophobic_fraction=float(hydro_frac),
        provenance=prov,
    )
