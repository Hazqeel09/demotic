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
from typing import Literal

import numpy as np

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.certification import CertificationReport, certify

CensoringKind = Literal["exact", "right_censored", "left_censored"]
RuleAction = Literal["tighten_gate", "keep_metric", "downweight_or_drop", "needs_more_data"]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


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
    def from_dict(cls, d: Mapping[str, object]) -> DesignRecord:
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
    """Experimental wet-lab assay observation (with censoring & hit call)."""

    design_id: str
    round_id: int
    assay_name: str
    value: float
    unit: str = "unitless"
    higher_is_better: bool = False  # e.g. False for KD/IC50 (nM), True for Tm/expression/enrichment
    censoring: CensoringKind = "exact"
    is_hit: bool | None = None
    hit_threshold: float | None = None
    notes: str = ""
    timestamp_utc: str = field(default_factory=_utc_now)

    def resolved_is_hit(self) -> bool | None:
        """Return explicit ``is_hit`` or derive from ``value`` vs ``hit_threshold`` & censoring."""
        if self.is_hit is not None:
            return bool(self.is_hit)
        if self.hit_threshold is None:
            return None
        if self.higher_is_better:
            if self.censoring == "left_censored":
                return False if self.value <= self.hit_threshold else None
            return bool(self.value >= self.hit_threshold)
        if self.censoring == "right_censored":
            return False if self.value >= self.hit_threshold else None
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
            "is_hit": self.is_hit,
            "hit_threshold": self.hit_threshold,
            "notes": self.notes,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> AssayMeasurement:
        censor = str(d.get("censoring", "exact"))
        if censor not in ("exact", "right_censored", "left_censored"):
            raise ValueError(f"Invalid censoring mode {censor!r}.")
        return cls(
            design_id=str(d["design_id"]),
            round_id=int(d.get("round_id", 0)),
            assay_name=str(d["assay_name"]),
            value=float(d["value"]),
            unit=str(d.get("unit", "unitless")),
            higher_is_better=bool(d.get("higher_is_better", False)),
            censoring=censor,  # type: ignore[arg-type]
            is_hit=None if d.get("is_hit") is None else bool(d["is_hit"]),
            hit_threshold=(
                None if d.get("hit_threshold") is None else float(d["hit_threshold"])
            ),
            notes=str(d.get("notes", "")),
            timestamp_utc=str(d.get("timestamp_utc", _utc_now())),
        )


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
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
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
            features={str(k): float(v) for k, v in (features or {}).items() if np.isfinite(float(v))},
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
        is_hit: bool | None = None,
        hit_threshold: float | None = None,
        notes: str = "",
    ) -> AssayMeasurement:
        """Record a wet-lab experimental assay readout for a registered (or external) design."""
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
            is_hit=is_hit,
            hit_threshold=hit_threshold,
            notes=str(notes),
        )
        self._assays.append(meas)
        self._append_record(meas.to_dict())
        return meas

    def latest_assays(self, assay_name: str) -> dict[str, AssayMeasurement]:
        """Return the latest measurement per ``design_id`` for ``assay_name``."""
        out: dict[str, AssayMeasurement] = {}
        for m in self._assays:
            if m.assay_name == assay_name:
                out[m.design_id] = m
        return out

    def untested_designs(self, assay_name: str) -> list[DesignRecord]:
        """Return all registered designs that do not yet have a measurement for ``assay_name``."""
        tested = set(self.latest_assays(assay_name).keys())
        return [d for did, d in self._designs.items() if did not in tested]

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
                low_prefixes = ("dg", "clash", "sap", "delta_unsat", "buns", "total_score", "rmsd", "kd", "ic50")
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

            # Generate concrete autonomous rule update
            dir_lbl: Literal["higher_is_better", "lower_is_better"] = (
                "higher_is_better" if hib else "lower_is_better"
            )
            op = ">=" if hib else "<="
            if len(pos_vals) < 3 or len(neg_vals) < 3:
                action: RuleAction = "needs_more_data"
                rationale = (
                    f"Only {len(pos_vals)} hit(s) and {len(neg_vals)} failure(s) observed; "
                    f"provisional AUC={cert.auc:.2f}. Keep collecting wet-lab data before rewriting gates."
                )
            elif cert.auc >= 0.75 and abs(cert.cliffs_delta) >= 0.33:
                action = "tighten_gate"
                rationale = (
                    f"Strong prospective wet-lab predictor (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}, "
                    f"hit median={hit_med:.3f} vs fail median={fail_med:.3f}). "
                    f"Enforce `{fname} {op} {youden_t:.3f}` in the next generative round."
                )
            elif cert.auc >= 0.62:
                action = "keep_metric"
                rationale = (
                    f"Moderate wet-lab signal (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}); "
                    f"retain as secondary ranking feature (suggested cutoff `{op} {youden_t:.3f}`)."
                )
            else:
                action = "downweight_or_drop"
                rationale = (
                    f"Poor prospective wet-lab separation (AUC={cert.auc:.3f}, Cliff's d={cert.cliffs_delta:+.2f}): "
                    f"in-silico values did not separate wet-lab hits ({hit_med:.3f}) from failures ({fail_med:.3f}). "
                    f"Downweight or remove `{fname}` from this target's ranking objective."
                )

            updates.append(
                DesignRuleUpdate(
                    feature_name=fname,
                    action=action,
                    direction=dir_lbl,
                    wet_lab_auc=float(cert.auc),
                    cliffs_delta=float(cert.cliffs_delta),
                    suggested_threshold=float(youden_t),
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
