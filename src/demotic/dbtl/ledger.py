"""Provenance-tracked DBTL Wet-Lab Feedback Ledger, Prospective Judge Audit & Rule Rewriter.

Closes the Design-Build-Test-Learn (DBTL) loop in autonomous protein & therapeutic design:
1. Persists every candidate design (sequence + in-silico Demotic features + failure bucket)
   and every wet-lab assay readout (SPR/BLI ``K_D``, ``IC_50``, binary binding, expression,
   ``T_m``, polyreactivity) — with first-class **censoring support** (``exact``,
   ``right_censored`` such as ``KD > 10,000 nM``, ``left_censored`` such as ``KD < 0.1 nM``)
   in an atomic, append-only JSONL ledger.
2. **Prospective Judge Audit** (``audit_in_silico_judges``): evaluates EVERY in-silico Demotic
   descriptor against real wet-lab hits vs wet-lab failures (specifically exposing
   *in-silico-passed, wet-lab-failed* traps) using Demotic's exact ``validation.certify()``
   statistical engine (ROC-AUC + bootstrap 95% CI, Cliff's delta, BEDROC, ScoreCalibrator ECE).
3. **Autonomous Design Rule Rewriting** (``recommend_rule_updates``): computes optimal Youden's
   J cutoffs and effect sizes across real wet-lab outcomes and emits machine-readable
   ``DesignRuleUpdate`` directives telling the next generative round which gates to tighten,
   keep, or drop.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.system import AssayCondition
from demotic.types import DemoticError
from demotic.validation.certification import CertificationReport, certify

CensoringKind = Literal["exact", "right_censored", "left_censored"]
ReplicateKind = Literal[
    "primary", "technical_replicate", "biological_replicate", "repeat_confirmation"
]
OutcomeStatus = Literal[
    "quantitative",
    "censored",
    "no_detected_binding",
    "failed_expression",
    "assay_failed",
    "not_tested",
]
RuleAction = Literal[
    "tighten_gate",
    "keep_metric",
    "downweight_or_drop",
    "invert_direction_candidate",
    "needs_more_data",
]


class CrossConditionPoolingError(DemoticError, ValueError):
    """Raised when attempting to silently flatten measurements recorded under distinct conditions."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_utc_sort_key(ts: str) -> float:
    """Normalize ISO-8601 timestamp (including 'Z' or +/-HH:MM offsets) to UTC epoch seconds."""
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return float(dt.astimezone(UTC).timestamp())
    except ValueError:
        import warnings as _warnings

        _warnings.warn(
            f"Unparseable ISO-8601 timestamp {ts!r} in DBTLLedger; falling back to epoch 0.0 for sort ordering.",
            UserWarning,
            stacklevel=3,
        )
        return 0.0


@dataclass(frozen=True)
class DesignRecord:
    """In-silico candidate design registered in a DBTL campaign."""

    design_id: str
    round_id: int
    sequence: str = ""
    features: dict[str, float] = field(default_factory=dict)
    failure_bucket: str = "unknown"
    generator_name: str = "unknown"
    in_silico_passed: bool = True
    metadata: dict[str, object] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "design",
            "design_id": self.design_id,
            "round_id": self.round_id,
            "sequence": self.sequence,
            "features": {k: float(v) for k, v in self.features.items()},
            "failure_bucket": self.failure_bucket,
            "generator_name": self.generator_name,
            "in_silico_passed": self.in_silico_passed,
            "metadata": dict(self.metadata),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DesignRecord:
        feats_raw = d.get("features", {})
        feats = (
            {str(k): float(v) for k, v in feats_raw.items()}
            if isinstance(feats_raw, Mapping)
            else {}
        )
        meta_raw = d.get("metadata", {})
        meta = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
        return cls(
            design_id=str(d["design_id"]),
            round_id=int(d.get("round_id", 0)),
            sequence=str(d.get("sequence", "")),
            features=feats,
            failure_bucket=str(d.get("failure_bucket", "unknown")),
            generator_name=str(d.get("generator_name", "unknown")),
            in_silico_passed=bool(d.get("in_silico_passed", True)),
            metadata=meta,
            timestamp_utc=str(d.get("timestamp_utc", _utc_now())),
        )


@dataclass(frozen=True)
class AssayMeasurement:
    """Experimental wet-lab assay observation with full condition, replicate, lab & raw-file provenance."""

    design_id: str
    round_id: int
    assay_name: str
    value: float
    unit: str = "unitless"
    higher_is_better: bool = False  # e.g. False for KD/IC50 (nM), True for Tm/expression/enrichment
    censoring: CensoringKind = "exact"
    outcome_status: OutcomeStatus | None = None
    is_hit: bool | None = None
    hit_threshold: float | None = None
    notes: str = ""
    timestamp_utc: str = field(default_factory=_utc_now)
    # Condition & laboratory provenance (None / "" means explicitly unknown — never fabricated!)
    condition: AssayCondition | None = None
    lab_id: str = ""
    batch_id: str = ""
    measurement_date: str = ""
    replicate_id: str = ""
    replicate_kind: ReplicateKind = "primary"
    construct_id: str = ""
    study_id: str = ""
    blinded_id: str = ""
    raw_file_path: str = ""
    raw_file_sha256: str = ""

    @property
    def condition_fingerprint(self) -> str:
        """Canonical condition key preserving unrecorded fields & construct_id without silent fabrication."""
        if self.condition is None:
            return f"unknown|construct={self.construct_id}" if self.construct_id else "unknown"
        c = self.condition
        unrec_raw = c.extra.get("unrecorded_condition_fields", ())
        unrec = set(unrec_raw) if isinstance(unrec_raw, (list, tuple, set)) else set()
        ph_s = "unknown" if "ph" in unrec else f"{c.ph:.2f}"
        t_s = "unknown" if "temperature_k" in unrec else f"{c.temperature_k:.2f}K"
        i_s = "unknown" if "ionic_strength_m" in unrec else f"{c.ionic_strength_m:.3f}M"
        buf_s = "unknown" if ("buffer" in unrec or not c.buffer) else c.buffer
        cons_s = self.construct_id or c.construct_id or "unknown"
        return f"pH={ph_s}|T={t_s}|I={i_s}|buf={buf_s}|construct={cons_s}"

    @property
    def resolved_outcome_status(self) -> OutcomeStatus:
        if self.outcome_status is not None:
            return self.outcome_status
        return "censored" if self.censoring != "exact" else "quantitative"

    @property
    def is_binding_informative(self) -> bool:
        """False for failed_expression / assay_failed / not_tested so they never poison affinity models."""
        return self.resolved_outcome_status not in (
            "failed_expression",
            "assay_failed",
            "not_tested",
        )

    def resolved_is_hit(self) -> bool | None:
        """Return explicit ``is_hit`` or derive from ``value`` vs ``hit_threshold`` & outcome status."""
        if not self.is_binding_informative:
            return None
        if self.resolved_outcome_status == "no_detected_binding":
            return False if self.is_hit is None else bool(self.is_hit)
        if self.is_hit is not None:
            return bool(self.is_hit)
        if self.hit_threshold is None:
            return None
        if self.higher_is_better:
            if self.censoring == "left_censored":
                return False if self.value <= self.hit_threshold else None
            if self.censoring == "right_censored":
                return True if self.value >= self.hit_threshold else None
            return bool(self.value >= self.hit_threshold)
        if self.censoring == "right_censored":
            return False if self.value >= self.hit_threshold else None
        if self.censoring == "left_censored":
            return True if self.value <= self.hit_threshold else None
        return bool(self.value <= self.hit_threshold)

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "assay",
            "design_id": self.design_id,
            "round_id": self.round_id,
            "assay_name": self.assay_name,
            "value": float(self.value),
            "unit": self.unit,
            "higher_is_better": self.higher_is_better,
            "censoring": self.censoring,
            "outcome_status": self.resolved_outcome_status,
            "is_hit": self.is_hit,
            "hit_threshold": self.hit_threshold,
            "notes": self.notes,
            "timestamp_utc": self.timestamp_utc,
            "condition": self.condition.to_dict() if self.condition is not None else None,
            "condition_fingerprint": self.condition_fingerprint,
            "lab_id": self.lab_id,
            "batch_id": self.batch_id,
            "measurement_date": self.measurement_date,
            "replicate_id": self.replicate_id,
            "replicate_kind": self.replicate_kind,
            "construct_id": self.construct_id,
            "study_id": self.study_id,
            "blinded_id": self.blinded_id,
            "raw_file_path": self.raw_file_path,
            "raw_file_sha256": self.raw_file_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AssayMeasurement:
        censor_raw = str(d.get("censoring", "exact"))
        censor: CensoringKind
        if censor_raw == "exact":
            censor = "exact"
        elif censor_raw == "right_censored":
            censor = "right_censored"
        elif censor_raw == "left_censored":
            censor = "left_censored"
        else:
            raise ValueError(f"Invalid censoring mode {censor_raw!r}.")
        ostatus = d.get("outcome_status")
        ostatus_s: OutcomeStatus | None
        if ostatus is None:
            ostatus_s = None
        else:
            os_val = str(ostatus)
            if os_val in (
                "quantitative",
                "censored",
                "no_detected_binding",
                "failed_expression",
                "assay_failed",
                "not_tested",
            ):
                ostatus_s = os_val
            else:
                raise ValueError(f"Invalid outcome_status {os_val!r}.")
        cond_raw = d.get("condition")
        cond_obj: AssayCondition | None = None
        if isinstance(cond_raw, Mapping):
            cond_obj = AssayCondition(
                ph=float(cond_raw.get("ph", 7.4)),
                temperature_k=float(cond_raw.get("temperature_k", 298.15)),
                ionic_strength_m=float(cond_raw.get("ionic_strength_m", 0.15)),
                buffer=str(cond_raw.get("buffer", "PBS")),
                construct_id=str(cond_raw.get("construct_id", "wt")),
                extra=dict(cond_raw.get("extra", {}))
                if isinstance(cond_raw.get("extra"), Mapping)
                else {},
            )
        rep_kind_raw = str(d.get("replicate_kind", "primary"))
        rep_kind: ReplicateKind = (
            rep_kind_raw
            if rep_kind_raw
            in ("primary", "technical_replicate", "biological_replicate", "repeat_confirmation")
            else "primary"
        )
        return cls(
            design_id=str(d["design_id"]),
            round_id=int(d.get("round_id", 0)),
            assay_name=str(d["assay_name"]),
            value=float(d["value"]),
            unit=str(d.get("unit", "unitless")),
            higher_is_better=bool(d.get("higher_is_better", False)),
            censoring=censor,
            outcome_status=ostatus_s,
            is_hit=None if d.get("is_hit") is None else bool(d["is_hit"]),
            hit_threshold=(None if d.get("hit_threshold") is None else float(d["hit_threshold"])),
            notes=str(d.get("notes", "")),
            timestamp_utc=str(d.get("timestamp_utc", _utc_now())),
            condition=cond_obj,
            lab_id=str(d.get("lab_id", "")),
            batch_id=str(d.get("batch_id", "")),
            measurement_date=str(d.get("measurement_date", "")),
            replicate_id=str(d.get("replicate_id", "")),
            replicate_kind=rep_kind,
            construct_id=str(d.get("construct_id", "")),
            study_id=str(d.get("study_id", "")),
            blinded_id=str(d.get("blinded_id", "")),
            raw_file_path=str(d.get("raw_file_path", "")),
            raw_file_sha256=str(d.get("raw_file_sha256", "")),
        )


@dataclass(frozen=True)
class FrozenPredictionSnapshot:
    """Immutable pre-experiment prediction record preventing post-hoc calibration leakage."""

    snapshot_id: str
    round_id: int
    assay_name: str
    predicted_hit_probabilities: dict[str, float]
    model_version: str = "demotic"
    sha256: str = ""
    timestamp_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "frozen_prediction",
            "snapshot_id": self.snapshot_id,
            "round_id": self.round_id,
            "assay_name": self.assay_name,
            "predicted_hit_probabilities": {
                k: round(float(v), 6) for k, v in self.predicted_hit_probabilities.items()
            },
            "model_version": self.model_version,
            "sha256": self.sha256,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FrozenPredictionSnapshot:
        preds = d.get("predicted_hit_probabilities", {})
        return cls(
            snapshot_id=str(d["snapshot_id"]),
            round_id=int(d.get("round_id", 0)),
            assay_name=str(d["assay_name"]),
            predicted_hit_probabilities=(
                {str(k): float(v) for k, v in preds.items()} if isinstance(preds, Mapping) else {}
            ),
            model_version=str(d.get("model_version", "demotic")),
            sha256=str(d.get("sha256", "")),
            timestamp_utc=str(d.get("timestamp_utc", _utc_now())),
        )


@dataclass(frozen=True)
class FrozenEvaluationReport:
    """Zero-leakage prospective calibration evaluation against a frozen pre-experiment snapshot."""

    snapshot_id: str
    assay_name: str
    n_frozen: int
    n_evaluated: int
    n_hits: int
    n_excluded_non_binding: int  # failed_expression / assay_failed excluded cleanly
    brier_score: float
    mean_predicted_prob: float
    empirical_hit_rate: float
    roc_auc: float | None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot_id,
            "assay_name": self.assay_name,
            "n_frozen": self.n_frozen,
            "n_evaluated": self.n_evaluated,
            "n_hits": self.n_hits,
            "n_excluded_non_binding": self.n_excluded_non_binding,
            "brier_score": round(self.brier_score, 5),
            "mean_predicted_prob": round(self.mean_predicted_prob, 4),
            "empirical_hit_rate": round(self.empirical_hit_rate, 4),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 4),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class DesignRuleUpdate:
    """Machine-readable design rule / gate update derived from wet-lab outcomes."""

    feature_name: str
    action: RuleAction
    direction: Literal["higher_is_better", "lower_is_better"]
    wet_lab_auc: float
    cliffs_delta: float
    suggested_threshold: float | None
    hit_median: float
    fail_median: float
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "action": self.action,
            "direction": self.direction,
            "wet_lab_auc": round(self.wet_lab_auc, 4),
            "cliffs_delta": round(self.cliffs_delta, 4),
            "suggested_threshold": (
                None if self.suggested_threshold is None else round(self.suggested_threshold, 4)
            ),
            "hit_median": round(self.hit_median, 4),
            "fail_median": round(self.fail_median, 4),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class JudgeWetLabAudit:
    """Prospective validation of one in-silico feature against experimental wet-lab hits vs failures."""

    feature_name: str
    higher_is_better: bool
    certification: CertificationReport
    youden_threshold: float | None
    hit_median: float
    fail_median: float

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "higher_is_better": self.higher_is_better,
            "auc": round(self.certification.auc, 4),
            "auc_ci_95": [
                round(self.certification.auc_ci95_low, 4),
                round(self.certification.auc_ci95_high, 4),
            ],
            "cliffs_delta": round(self.certification.cliffs_delta, 4),
            "verdict": self.certification.verdict,
            "youden_threshold": (
                None if self.youden_threshold is None else round(self.youden_threshold, 4)
            ),
            "hit_median": round(self.hit_median, 4),
            "fail_median": round(self.fail_median, 4),
        }


@dataclass(frozen=True)
class ProspectiveJudgeAuditReport:
    """Campaign-wide prospective calibration audit comparing in-silico judges vs real wet-lab data."""

    assay_name: str
    n_tested: int
    n_hits: int
    n_failures: int
    hit_rate: float
    n_in_silico_passed_wet_lab_failed: int  # false-positive trap count
    failure_bucket_hit_rates: dict[str, dict[str, object]]
    feature_audits: list[JudgeWetLabAudit]  # sorted by descending wet-lab AUC
    rule_updates: list[DesignRuleUpdate]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "assay_name": self.assay_name,
            "n_tested": self.n_tested,
            "n_hits": self.n_hits,
            "n_failures": self.n_failures,
            "hit_rate": round(self.hit_rate, 4),
            "n_in_silico_passed_wet_lab_failed": self.n_in_silico_passed_wet_lab_failed,
            "failure_bucket_hit_rates": self.failure_bucket_hit_rates,
            "feature_audits": [a.to_dict() for a in self.feature_audits],
            "rule_updates": [u.to_dict() for u in self.rule_updates],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic DBTL Prospective Wet-Lab Audit (`{self.assay_name}`)",
            "",
            f"- **Tested Designs:** `{self.n_tested}` (**{self.n_hits} hits**, **{self.n_failures} failures**, "
            f"hit rate = `{100.0 * self.hit_rate:.1f}%`)",
            f"- **In-Silico Passed -> Wet-Lab Failed (False-Positive Traps):** `{self.n_in_silico_passed_wet_lab_failed}`",
            "",
            "## 1. Prospective In-Silico Judge Performance on Wet-Lab Outcomes",
            "",
            "| Feature | Direction | Wet-Lab AUC | 95% CI | Cliff's d | Hit Med | Fail Med | Verdict |",
            "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
        ]
        for a in self.feature_audits:
            dstr = "max" if a.higher_is_better else "min"
            lines.append(
                f"| `{a.feature_name}` | `{dstr}` | {a.certification.auc:.3f} | "
                f"[{a.certification.auc_ci95_low:.2f}, {a.certification.auc_ci95_high:.2f}] | "
                f"{a.certification.cliffs_delta:+.2f} | {a.hit_median:.3f} | {a.fail_median:.3f} | "
                f"`{a.certification.verdict}` |"
            )
        if self.rule_updates:
            lines.extend(["", "## 2. Autonomous Design Rule Updates for Next Round", ""])
            for u in self.rule_updates:
                lines.append(f"- **`{u.feature_name}` -> `{u.action}`**: {u.rationale}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _youden_optimal_threshold(
    pos_vals: np.ndarray,
    neg_vals: np.ndarray,
    *,
    higher_is_better: bool,
) -> float:
    """Compute exact Youden's J = TPR - FPR maximizing threshold."""
    s_pos = pos_vals if higher_is_better else -pos_vals
    s_neg = neg_vals if higher_is_better else -neg_vals
    all_s = np.unique(np.concatenate([s_pos, s_neg]))
    if len(all_s) == 1:
        return float(pos_vals[0])
    mids = 0.5 * (all_s[:-1] + all_s[1:])
    best_j = -2.0
    best_t = float(mids[0])
    for t in mids:
        tpr = float(np.mean(s_pos >= t))
        fpr = float(np.mean(s_neg >= t))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_t = float(t)
    return best_t if higher_is_better else -best_t


class DBTLLedger:
    """Append-only, provenance-tracked Design-Build-Test-Learn (DBTL) campaign ledger.

    Persists designs and experimental wet-lab assay results to a JSONL file (optional) so
    multi-round autonomous campaigns can be paused, resumed, audited, and fed directly into
    ``ActiveLearningAdvisor``.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._designs: dict[str, DesignRecord] = {}
        self._assays: list[AssayMeasurement] = []
        self._frozen_snapshots: dict[str, FrozenPredictionSnapshot] = {}
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        if self.path is None:
            raise RuntimeError("DBTLLedger._load() called with path=None.")
        for line in self.path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rtype = obj.get("record_type")
            if rtype == "design":
                rec = DesignRecord.from_dict(obj)
                self._designs[rec.design_id] = rec
            elif rtype == "assay":
                self._assays.append(AssayMeasurement.from_dict(obj))
            elif rtype == "frozen_prediction":
                snap = FrozenPredictionSnapshot.from_dict(obj)
                self._frozen_snapshots[snap.snapshot_id] = snap

    def _append_record(self, payload: Mapping[str, object]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    @property
    def designs(self) -> dict[str, DesignRecord]:
        return dict(self._designs)

    @property
    def assays(self) -> list[AssayMeasurement]:
        return list(self._assays)

    def register_design(
        self,
        design_id: str,
        *,
        round_id: int = 0,
        sequence: str = "",
        features: Mapping[str, float] | None = None,
        failure_bucket: str = "unknown",
        generator_name: str = "unknown",
        in_silico_passed: bool = True,
        metadata: Mapping[str, object] | None = None,
    ) -> DesignRecord:
        """Register an in-silico candidate design with its Demotic descriptor vector."""
        rec = DesignRecord(
            design_id=str(design_id),
            round_id=int(round_id),
            sequence=str(sequence),
            features={
                str(k): float(v) for k, v in (features or {}).items() if np.isfinite(float(v))
            },
            failure_bucket=str(failure_bucket),
            generator_name=str(generator_name),
            in_silico_passed=bool(in_silico_passed),
            metadata=dict(metadata or {}),
        )
        self._designs[rec.design_id] = rec
        self._append_record(rec.to_dict())
        return rec

    def record_assay(
        self,
        design_id: str,
        assay_name: str,
        value: float,
        *,
        round_id: int | None = None,
        unit: str = "unitless",
        higher_is_better: bool = False,
        censoring: CensoringKind = "exact",
        outcome_status: OutcomeStatus | None = None,
        is_hit: bool | None = None,
        hit_threshold: float | None = None,
        notes: str = "",
        condition: AssayCondition | None = None,
        lab_id: str = "",
        batch_id: str = "",
        measurement_date: str = "",
        replicate_id: str = "",
        replicate_kind: ReplicateKind = "primary",
        construct_id: str = "",
        study_id: str = "",
        blinded_id: str = "",
        raw_file_path: str = "",
        raw_file_sha256: str = "",
        timestamp_utc: str | None = None,
    ) -> AssayMeasurement:
        """Record a wet-lab experimental assay readout preserving conditions, replicates & lab provenance."""
        if not np.isfinite(float(value)):
            raise ValueError(f"Assay value must be finite, got {value}.")
        if round_id is None:
            round_id = self._designs[design_id].round_id if design_id in self._designs else 0
        meas = AssayMeasurement(
            design_id=str(design_id),
            round_id=int(round_id),
            assay_name=str(assay_name),
            value=float(value),
            unit=str(unit),
            higher_is_better=bool(higher_is_better),
            censoring=censoring,
            outcome_status=outcome_status,
            is_hit=is_hit,
            hit_threshold=hit_threshold,
            notes=str(notes),
            timestamp_utc=str(timestamp_utc) if timestamp_utc is not None else _utc_now(),
            condition=condition,
            lab_id=str(lab_id),
            batch_id=str(batch_id),
            measurement_date=str(measurement_date),
            replicate_id=str(replicate_id),
            replicate_kind=replicate_kind,
            construct_id=str(construct_id),
            study_id=str(study_id),
            blinded_id=str(blinded_id),
            raw_file_path=str(raw_file_path),
            raw_file_sha256=str(raw_file_sha256),
        )
        self._assays.append(meas)
        self._append_record(meas.to_dict())
        return meas

    def freeze_predictions(
        self,
        *,
        round_id: int,
        assay_name: str,
        predicted_hit_probabilities: Mapping[str, float],
        snapshot_id: str | None = None,
        model_version: str = "demotic",
    ) -> FrozenPredictionSnapshot:
        """Freeze pre-experiment predictions cryptographically BEFORE wet-lab outcomes arrive."""
        clean_probs: dict[str, float] = {}
        for k, v in predicted_hit_probabilities.items():
            fv = float(v)
            if not np.isfinite(fv):
                raise ValueError(
                    f"Frozen prediction probability for {k!r} must be finite, got {v!r}."
                )
            clean_probs[str(k)] = float(np.clip(fv, 0.0, 1.0))
        digest = hash_payload(
            {"round_id": round_id, "assay_name": assay_name, "preds": clean_probs},
            length=None,
        )
        sid = snapshot_id or f"snap_r{round_id}_{assay_name}_{digest[:8]}"
        if sid in self._frozen_snapshots:
            raise ValueError(f"FrozenPredictionSnapshot {sid!r} is immutable and already exists.")
        snap = FrozenPredictionSnapshot(
            snapshot_id=sid,
            round_id=int(round_id),
            assay_name=str(assay_name),
            predicted_hit_probabilities=clean_probs,
            model_version=str(model_version),
            sha256=digest,
        )
        self._frozen_snapshots[sid] = snap
        self._append_record(snap.to_dict())
        return snap

    def evaluate_frozen_predictions(self, snapshot_id: str) -> FrozenEvaluationReport:
        """Evaluate a frozen pre-experiment prediction snapshot against subsequently recorded outcomes."""
        if snapshot_id not in self._frozen_snapshots:
            raise KeyError(
                f"Unknown frozen snapshot {snapshot_id!r}. Available: {sorted(self._frozen_snapshots)}"
            )
        snap = self._frozen_snapshots[snapshot_id]
        latest = self.latest_assays(snap.assay_name)

        y_true: list[float] = []
        y_prob: list[float] = []
        n_excl = 0
        for did, p_pred in snap.predicted_hit_probabilities.items():
            meas = latest.get(did)
            if meas is None:
                continue
            if not meas.is_binding_informative:
                n_excl += 1
                continue
            hit = meas.resolved_is_hit()
            if hit is None:
                continue
            y_true.append(1.0 if hit else 0.0)
            y_prob.append(float(p_pred))

        if not y_true:
            raise ValueError(
                f"No binding-informative wet-lab outcomes found yet for frozen snapshot {snapshot_id!r}."
            )
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_prob, dtype=np.float64)
        brier = float(np.mean((yp - yt) ** 2))
        n_pos = int(np.sum(yt > 0.5))
        n_neg = len(yt) - n_pos
        auc_val: float | None = None
        if n_pos > 0 and n_neg > 0:
            cert = certify(
                None,
                yp[yt > 0.5],
                yp[yt <= 0.5],
                descriptor_name=snapshot_id,
                higher_is_better=True,
                n_bootstrap=200,
            )
            auc_val = float(cert.auc)

        prov = capture_provenance(
            input_sha256=snap.sha256,
            parameters={"snapshot_id": snapshot_id, "n_evaluated": len(yt), "n_excluded": n_excl},
            device="cpu",
        )
        return FrozenEvaluationReport(
            snapshot_id=snapshot_id,
            assay_name=snap.assay_name,
            n_frozen=len(snap.predicted_hit_probabilities),
            n_evaluated=len(yt),
            n_hits=n_pos,
            n_excluded_non_binding=n_excl,
            brier_score=brier,
            mean_predicted_prob=float(np.mean(yp)),
            empirical_hit_rate=float(np.mean(yt)),
            roc_auc=auc_val,
            provenance=prov,
        )

    def condition_grouped_assays(
        self,
        assay_name: str,
        *,
        aggregation: Literal["all_observations", "median", "mean"] = "all_observations",
    ) -> dict[tuple[str, str, str], list[AssayMeasurement] | dict[str, object]]:
        """Group every assay observation by ``(design_id, condition_fingerprint, lab_id)``.

        Preserves every replicate, condition, and laboratory without accidental pooling or overwriting.
        Numeric ``median``/``mean`` aggregates ONLY exact ``quantitative`` observations (never mixing
        ``no_detected_binding`` ``0.0`` placeholders or censored bounds into quantitative averages!).
        """
        grouped: dict[tuple[str, str, str], list[AssayMeasurement]] = {}
        for m in self._assays:
            if m.assay_name != assay_name:
                continue
            key = (m.design_id, m.condition_fingerprint, m.lab_id or "unknown_lab")
            grouped.setdefault(key, []).append(m)

        if aggregation == "all_observations":
            return dict(grouped)

        out: dict[tuple[str, str, str], list[AssayMeasurement] | dict[str, object]] = {}
        for key, obs in grouped.items():
            quant_vals = [m.value for m in obs if m.resolved_outcome_status == "quantitative"]
            n_cens = sum(1 for m in obs if m.resolved_outcome_status == "censored")
            n_ndb = sum(1 for m in obs if m.resolved_outcome_status == "no_detected_binding")
            agg_val: float | None = None
            if quant_vals:
                agg_val = (
                    float(np.median(quant_vals))
                    if aggregation == "median"
                    else float(np.mean(quant_vals))
                )
            out[key] = {
                "design_id": key[0],
                "condition_fingerprint": key[1],
                "lab_id": key[2],
                "n_observations": len(obs),
                "n_quantitative": len(quant_vals),
                "n_censored": n_cens,
                "n_no_detected_binding": n_ndb,
                "aggregation": aggregation,
                "aggregated_value": agg_val,
                "unit": obs[-1].unit,
                "replicate_ids": [m.replicate_id for m in obs],
                "statuses": [m.resolved_outcome_status for m in obs],
            }
        return out

    def latest_assays(
        self,
        assay_name: str,
        *,
        condition_fingerprint: str | None = None,
        lab_id: str | None = None,
        allow_cross_condition: bool = False,
    ) -> dict[str, AssayMeasurement]:
        """Return latest measurement per ``design_id`` ordered by ``(round_id, utc_timestamp, append_index)``.

        Refuses (``CrossConditionPoolingError``) to silently flatten measurements recorded under
        distinct conditions for ``assay_name`` (within OR across designs) unless filtered by
        ``condition_fingerprint`` or explicitly opted in via ``allow_cross_condition=True``.
        """
        all_conds: set[str] = set()
        best_key: dict[str, tuple[int, float, int]] = {}
        out: dict[str, AssayMeasurement] = {}
        for idx, m in enumerate(self._assays):
            if m.assay_name != assay_name:
                continue
            if (
                condition_fingerprint is not None
                and m.condition_fingerprint != condition_fingerprint
            ):
                continue
            if lab_id is not None and m.lab_id != lab_id:
                continue
            all_conds.add(m.condition_fingerprint)
            key = (int(m.round_id), _parse_utc_sort_key(m.timestamp_utc), idx)
            if m.design_id not in best_key or key >= best_key[m.design_id]:
                best_key[m.design_id] = key
                out[m.design_id] = m

        if not allow_cross_condition and condition_fingerprint is None and len(all_conds) > 1:
            raise CrossConditionPoolingError(
                f"Cannot flatten `{assay_name}` across multiple distinct conditions: {sorted(all_conds)}. "
                f"Use `condition_grouped_assays({assay_name!r})`, pass `condition_fingerprint=...`, "
                "or set `allow_cross_condition=True` deliberately."
            )
        return out

    def untested_designs(
        self,
        assay_name: str,
        *,
        condition_fingerprint: str | None = None,
        allow_cross_condition: bool = False,
    ) -> list[DesignRecord]:
        """Return all registered designs lacking a completed measurement for ``assay_name``."""
        latest = self.latest_assays(
            assay_name,
            condition_fingerprint=condition_fingerprint,
            allow_cross_condition=allow_cross_condition,
        )
        completed = {
            did
            for did, m in latest.items()
            if m.resolved_outcome_status not in ("not_tested", "assay_failed")
        }
        return [d for did, d in self._designs.items() if did not in completed]

    def audit_in_silico_judges(
        self,
        assay_name: str,
        *,
        feature_directions: Mapping[str, bool] | None = None,
        n_bootstrap: int = 500,
        seed: int = 42,
    ) -> ProspectiveJudgeAuditReport:
        """Prospectively certify every in-silico metric against real wet-lab hits vs failures.

        Parameters
        ----------
        assay_name:
            Name of the wet-lab assay (e.g. ``"spr_kd_nm"``, ``"binding_binary"``).
        feature_directions:
            Optional mapping ``feature_name -> higher_is_better`` (bool). For features not
            listed, direction is inferred from Demotic's ``METRIC_REGISTRY`` or falls back to
            higher_is_better=True unless the feature name starts with ``dG`` / ``clash`` /
            ``sap`` / ``delta_unsat`` / ``total_score``.
        """
        from demotic.validation.metrics_registry import METRIC_REGISTRY

        latest = self.latest_assays(assay_name)
        paired: list[tuple[DesignRecord, AssayMeasurement, bool]] = []
        for did, meas in latest.items():
            rec = self._designs.get(did)
            if rec is None:
                continue
            hit = meas.resolved_is_hit()
            if hit is not None:
                paired.append((rec, meas, hit))

        if not paired:
            raise ValueError(
                f"No registered designs with resolved hit/fail labels found for assay {assay_name!r}. "
                "Provide is_hit or hit_threshold when calling record_assay()."
            )

        hits = [(r, m) for r, m, h in paired if h]
        fails = [(r, m) for r, m, h in paired if not h]
        n_tested = len(paired)
        n_hits = len(hits)
        n_fails = len(fails)
        n_fp_traps = sum(1 for r, _ in fails if r.in_silico_passed)

        # Failure-bucket empirical hit rates
        bucket_counts: Counter[str] = Counter()
        bucket_hits: Counter[str] = Counter()
        for r, _, h in paired:
            bucket_counts[r.failure_bucket] += 1
            if h:
                bucket_hits[r.failure_bucket] += 1
        bucket_summary: dict[str, dict[str, object]] = {
            b: {
                "n_tested": cnt,
                "n_hits": bucket_hits[b],
                "hit_rate": round(bucket_hits[b] / max(cnt, 1), 4),
            }
            for b, cnt in sorted(bucket_counts.items())
        }

        # Collect all shared numeric feature names
        all_features = sorted({k for r, _, _ in paired for k in r.features})
        fdir_map = dict(feature_directions or {})

        audits: list[JudgeWetLabAudit] = []
        updates: list[DesignRuleUpdate] = []

        for fname in all_features:
            pos_vals = np.array(
                [r.features[fname] for r, _ in hits if fname in r.features], dtype=np.float64
            )
            neg_vals = np.array(
                [r.features[fname] for r, _ in fails if fname in r.features], dtype=np.float64
            )
            if len(pos_vals) < 1 or len(neg_vals) < 1:
                continue

            if fname in fdir_map:
                hib = bool(fdir_map[fname])
            elif fname in METRIC_REGISTRY:
                hib = bool(METRIC_REGISTRY.get(fname).higher_is_better)
            else:
                low_prefixes = (
                    "dg",
                    "clash",
                    "sap",
                    "delta_unsat",
                    "buns",
                    "total_score",
                    "rmsd",
                    "kd",
                    "ic50",
                )
                hib = not fname.lower().startswith(low_prefixes)

            cert = certify(
                None,
                pos_vals,
                neg_vals,
                descriptor_name=fname,
                higher_is_better=hib,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            youden_t = _youden_optimal_threshold(pos_vals, neg_vals, higher_is_better=hib)
            hit_med = float(np.median(pos_vals))
            fail_med = float(np.median(neg_vals))

            audits.append(
                JudgeWetLabAudit(
                    feature_name=fname,
                    higher_is_better=hib,
                    certification=cert,
                    youden_threshold=youden_t,
                    hit_median=hit_med,
                    fail_median=fail_med,
                )
            )

        # Second pass: compute Benjamini-Hochberg FDR across all audited features so scanning
        # dozens of features on small wet-lab cohorts does NOT fire tighten_gate on pure noise!
        raw_pvals = [
            float(a.certification.permutation_p_value)
            if np.isfinite(float(a.certification.permutation_p_value))
            else 1.0
            for a in audits
        ]
        m_feat = len(raw_pvals)
        if m_feat > 0:
            order_p = np.argsort(raw_pvals, kind="mergesort")
            bh_q = [1.0] * m_feat
            run_min = 1.0
            for rank_rev in range(m_feat - 1, -1, -1):
                idx_p = int(order_p[rank_rev])
                q_val = min(1.0, raw_pvals[idx_p] * float(m_feat) / float(rank_rev + 1))
                run_min = min(run_min, q_val)
                bh_q[idx_p] = run_min
        else:
            bh_q = []

        for a_idx, audit_item in enumerate(audits):
            fname = audit_item.feature_name
            hib = audit_item.higher_is_better
            cert = audit_item.certification
            youden_t = audit_item.youden_threshold
            hit_med = audit_item.hit_median
            fail_med = audit_item.fail_median
            q_fdr = bh_q[a_idx] if a_idx < len(bh_q) else 1.0

            dir_lbl: Literal["higher_is_better", "lower_is_better"] = (
                "higher_is_better" if hib else "lower_is_better"
            )
            op = ">=" if hib else "<="
            if cert.n_controls < 3 or cert.n_decoys < 3 or cert.verdict == "underpowered":
                action: RuleAction = "needs_more_data"
                rationale = (
                    f"Underpowered wet-lab audit ({cert.n_controls} hit(s), {cert.n_decoys} failure(s), "
                    f"verdict={cert.verdict}, provisional AUC={cert.auc:.2f}, BH-q={q_fdr:.3f}). "
                    "Collect more wet-lab data before rewriting selection gates."
                )
            elif cert.auc >= 0.75 and abs(cert.cliffs_delta) >= 0.33 and q_fdr <= 0.10:
                action = "tighten_gate"
                rationale = (
                    f"Strong prospective wet-lab predictor (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}, "
                    f"BH-FDR q={q_fdr:.3f}, hit median={hit_med:.3f} vs fail median={fail_med:.3f}). "
                    f"Enforce `{fname} {op} {youden_t:.3f}` in the next generative round."
                )
            elif cert.auc >= 0.62 and q_fdr <= 0.20:
                action = "keep_metric"
                rationale = (
                    f"Statistically supported moderate wet-lab signal (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}, "
                    f"BH-FDR q={q_fdr:.3f} <= 0.20); retain as secondary ranking feature (suggested cutoff `{op} {youden_t:.3f}`)."
                )
            elif cert.auc <= 0.25 and abs(cert.cliffs_delta) >= 0.33:
                action = "invert_direction_candidate"
                rationale = (
                    f"Strongly ANTI-CORRELATED wet-lab signal (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}, "
                    f"BH-FDR q={q_fdr:.3f}): hits scored systematically opposite to `{dir_lbl}` "
                    f"(hit median={hit_med:.3f} vs fail median={fail_med:.3f}). Audit sign/direction convention before dropping!"
                )
            else:
                action = "downweight_or_drop"
                rationale = (
                    f"Insufficient prospective wet-lab separation (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}, "
                    f"BH-FDR q={q_fdr:.3f}): did not reliably separate wet-lab hits ({hit_med:.3f}) from "
                    f"failures ({fail_med:.3f}) after BH-FDR multiplicity control. Downweight or remove `{fname}`."
                )

            updates.append(
                DesignRuleUpdate(
                    feature_name=fname,
                    action=action,
                    direction=dir_lbl,
                    wet_lab_auc=float(cert.auc),
                    cliffs_delta=float(cert.cliffs_delta),
                    suggested_threshold=float(youden_t) if youden_t is not None else None,
                    hit_median=hit_med,
                    fail_median=fail_med,
                    rationale=rationale,
                )
            )

        audits.sort(key=lambda a: (-a.certification.auc, -abs(a.certification.cliffs_delta)))
        updates.sort(key=lambda u: (-u.wet_lab_auc, u.feature_name))

        prov = capture_provenance(
            input_sha256=hash_payload([r.design_id for r, _, _ in paired]),
            parameters={
                "assay_name": assay_name,
                "n_tested": n_tested,
                "n_hits": n_hits,
                "n_failures": n_fails,
            },
            device="cpu",
        )
        return ProspectiveJudgeAuditReport(
            assay_name=assay_name,
            n_tested=n_tested,
            n_hits=n_hits,
            n_failures=n_fails,
            hit_rate=n_hits / max(n_tested, 1),
            n_in_silico_passed_wet_lab_failed=n_fp_traps,
            failure_bucket_hit_rates=bucket_summary,
            feature_audits=audits,
            rule_updates=updates,
            provenance=prov,
        )
