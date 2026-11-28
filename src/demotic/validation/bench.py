"""Standardized, cryptographically fingerprinted CalibrationBench for reproducible judge comparison.

Ensures every lab and every pipeline iteration evaluates scoring metrics on the EXACT
same labeled positive controls + multi-class adversarial decoy cohort (including optional
wet-lab failure or cross-docked decoys), reporting AP (PR-AUC), ROC-AUC, BEDROC(20),
Top-k enrichment, precision-at-tail, bootstrap 95% CIs, and per-decoy blind spots.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.validation.certification import CertificationReport, certify
from demotic.validation.decoy_generator import (
    DEFAULT_DECOY_KINDS,
    DecoyKind,
    GeneratedDecoy,
    make_decoys,
)
from demotic.validation.metrics_registry import MetricSpec


@dataclass(frozen=True)
class BenchItem:
    """Single labeled entry in a ``CalibrationBench``."""

    item_id: str
    pose: Pose
    label: int  # 1 = positive control, 0 = negative decoy
    kind: str  # e.g. 'native_control', 'greasy_interface', 'wet_lab_failure', 'cross_docked'
    sha256: str


@dataclass(frozen=True)
class BenchEvaluationReport:
    """Standardized benchmark evaluation with early enrichment, tail precision, and bench hash."""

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

    def to_dict(self) -> dict[str, object]:
        return {
            "bench_name": self.bench_name,
            "bench_sha256": self.bench_sha256,
            "metric_name": self.metric_name,
            "verdict": self.certification.verdict,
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
            "per_decoy_kind": {k: v.to_dict() for k, v in self.certification.per_decoy_kind.items()},
            "provenance": self.certification.provenance.to_dict() if self.certification.provenance else None,
        }


def _tail_metrics(
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    higher_is_better: bool,
    top_ks: Sequence[int] = (1, 5, 10),
) -> tuple[float, float, dict[int, int]]:
    """Compute EF@1%, precision at >=80% recall, and Hits@k."""
    p = pos if higher_is_better else -pos
    n = neg if higher_is_better else -neg
    scores = np.concatenate([p, n])
    labels = np.concatenate([np.ones(len(p), dtype=np.int64), np.zeros(len(n), dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    sl = labels[order]

    n_pos = len(p)
    n_tot = len(scores)
    k1 = max(1, int(np.ceil(0.01 * n_tot)))
    ef1 = float((np.sum(sl[:k1]) / k1) / (n_pos / n_tot))

    tp_cum = np.cumsum(sl)
    recalls = tp_cum / max(n_pos, 1)
    ranks = np.arange(1, n_tot + 1, dtype=np.float64)
    precisions = tp_cum / ranks
    hits_80 = np.flatnonzero(recalls >= 0.80)
    prec_at_r80 = float(precisions[hits_80[0]]) if len(hits_80) > 0 else 0.0

    hits_k = {int(k): int(np.sum(sl[: min(int(k), n_tot)])) for k in top_ks}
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
            parameters={"bench_name": name, "n_controls": len(self.controls), "n_decoys": len(self.decoys)},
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
            items.append(
                BenchItem(
                    item_id=cp.name or f"control_{idx + 1}",
                    pose=cp,
                    label=1,
                    kind="positive_control",
                    sha256=hash_pose(cp),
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

    def evaluate(
        self,
        metric: Callable[[Pose], float] | MetricSpec,
        *,
        metric_name: str | None = None,
        higher_is_better: bool | None = None,
        target_fpr: float = 0.05,
        min_samples_per_class: int = 5,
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
        )

    def compare(
        self,
        metrics: Mapping[str, Callable[[Pose], float]],
        **eval_kwargs: Any,
    ) -> list[BenchEvaluationReport]:
        """Evaluate and rank multiple metrics on this exact benchmark."""
        reps = [self.evaluate(fn, metric_name=name, **eval_kwargs) for name, fn in metrics.items()]
        reps.sort(key=lambda r: (r.certification.passed, r.average_precision, r.roc_auc), reverse=True)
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
                {"item_id": it.item_id, "label": it.label, "kind": it.kind, "sha256": it.sha256}
                for it in self.items
            ],
            "provenance": self.provenance.to_dict(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out
