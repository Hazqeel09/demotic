"""Canonical, Cohort-Scoped Campaign Schema & Lossless Registry (`demotic.diagnostics.campaign_schema`).

Eliminates ad-hoc per-design JSON files, cross-cohort ``job_id`` collisions, and silent
metric/median-definition drift (e.g. ``0.186`` single-draw vs ``0.196`` multi-draw median):

1. **Globally Unique Cohort-Scoped IDs**: Every ``DesignResult`` is addressed by
   ``uid = f"{cohort_id}::{design_id}"`` alongside full 64-hex ``sequence_sha256``.
2. **Locked Metric Draw Definitions**: Every ``MetricDraws`` stores raw per-draw values,
   exact deterministic median, IQR, mean, std, deterministic bootstrap 95% CI, and an explicit
   ``score_definition`` tag (e.g. ``"ipsae_min_d0res"``). Any attempt to combine conflicting
   definitions for the same metric raises ``ConsistencyError`` immediately.
3. **One-Call Integration**: Converts seamlessly into ``CohortSummary`` (for
   ``reconcile_cohort_summaries``), ``CampaignDecisionState`` (for ``recommend_campaign_action``),
   ``attribute_failures``, ``export_campaign_dossier``, pandas DataFrames, and atomic JSON files.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import atomic_write_json
from demotic.diagnostics.evidence_report import CohortSummary, ConsistencyError
from demotic.planning.decision import CampaignDecisionState

DesignVerdict = Literal["pass", "near_miss", "fail", "under_measured", "vetoed"]
GateOutcome = Literal["passed", "failed", "warn", "missing"]


def _deterministic_median_ci95(values: np.ndarray, *, n_boot: int = 400) -> tuple[float, float]:
    """Deterministic percentile bootstrap 95% CI on the median (seeded from exact values)."""
    if len(values) == 1:
        v = float(values[0])
        return (v, v)
    seed_hex = hash_payload([round(float(x), 8) for x in values], length=8)
    rng = np.random.default_rng(int(seed_hex, 16))
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    meds = np.median(values[idx], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return (float(lo), float(hi))


@dataclass(frozen=True)
class MetricDraws:
    """Raw per-draw measurements with locked score definition and exact deterministic summary stats."""

    metric_name: str
    score_definition: str
    draws: tuple[float, ...]
    higher_is_better: bool = True
    threshold: float | None = None
    unit: str = "unitless"

    def __post_init__(self) -> None:
        if not self.metric_name.strip():
            raise ValueError("MetricDraws.metric_name must be non-empty.")
        if not self.score_definition.strip():
            raise ValueError(
                f"MetricDraws({self.metric_name!r}) requires an explicit non-empty score_definition."
            )
        if not self.draws:
            raise ValueError(f"MetricDraws({self.metric_name!r}) requires at least one draw value.")
        for v in self.draws:
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(
                    f"MetricDraws({self.metric_name!r}) contains invalid/non-finite draw {v!r}."
                )
        if self.threshold is not None and (
            isinstance(self.threshold, bool) or not math.isfinite(float(self.threshold))
        ):
            raise ValueError(
                f"MetricDraws({self.metric_name!r}) threshold must be finite, got {self.threshold!r}."
            )

    @property
    def n_draws(self) -> int:
        return len(self.draws)

    @property
    def median(self) -> float:
        return float(np.median(np.asarray(self.draws, dtype=np.float64)))

    @property
    def iqr(self) -> float:
        arr = np.asarray(self.draws, dtype=np.float64)
        if len(arr) < 2:
            return 0.0
        return float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))

    @property
    def mean(self) -> float:
        return float(np.mean(np.asarray(self.draws, dtype=np.float64)))

    @property
    def std(self) -> float:
        arr = np.asarray(self.draws, dtype=np.float64)
        return float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0

    @property
    def ci95(self) -> tuple[float, float]:
        return _deterministic_median_ci95(np.asarray(self.draws, dtype=np.float64))

    @property
    def pass_rate(self) -> float | None:
        if self.threshold is None:
            return None
        arr = np.asarray(self.draws, dtype=np.float64)
        if self.higher_is_better:
            return float(np.mean(arr >= float(self.threshold)))
        return float(np.mean(arr <= float(self.threshold)))

    def to_dict(self) -> dict[str, object]:
        lo, hi = self.ci95
        return {
            "metric_name": self.metric_name,
            "score_definition": self.score_definition,
            "n_draws": self.n_draws,
            "draws": [float(x) for x in self.draws],
            "median": round(self.median, 6),
            "iqr": round(self.iqr, 6),
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "higher_is_better": self.higher_is_better,
            "threshold": None if self.threshold is None else float(self.threshold),
            "pass_rate": None if self.pass_rate is None else round(self.pass_rate, 4),
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MetricDraws:
        raw_draws = d["draws"]
        parsed_draws: list[float] = []
        for x in raw_draws:
            if isinstance(x, bool):
                raise ValueError(f"MetricDraws.from_dict rejects boolean draw value {x!r}.")
            parsed_draws.append(float(x))
        raw_thr = d.get("threshold")
        if isinstance(raw_thr, bool):
            raise ValueError(f"MetricDraws.from_dict rejects boolean threshold {raw_thr!r}.")
        return cls(
            metric_name=str(d["metric_name"]),
            score_definition=str(d["score_definition"]),
            draws=tuple(parsed_draws),
            higher_is_better=bool(d.get("higher_is_better", True)),
            threshold=None if raw_thr is None else float(raw_thr),
            unit=str(d.get("unit", "unitless")),
        )


@dataclass(frozen=True)
class DesignResult:
    """Canonical, cohort-scoped per-design record with locked draws, gates, verdict & provenance."""

    cohort_id: str
    design_id: str
    sequence: str = ""
    generation_spec_version: str = "v1"
    draws: dict[str, MetricDraws] = field(default_factory=dict)
    descriptors: dict[str, float] = field(default_factory=dict)
    gates: dict[str, GateOutcome] = field(default_factory=dict)
    verdict: DesignVerdict = "fail"
    failure_bucket: str | None = None
    predictor_families: tuple[str, ...] = ()
    estimated_hit_prob: float | None = None
    notes: str = ""
    metadata: dict[str, object] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def __post_init__(self) -> None:
        if not self.cohort_id.strip():
            raise ValueError("DesignResult.cohort_id must be non-empty.")
        if not self.design_id.strip():
            raise ValueError("DesignResult.design_id must be non-empty.")
        if self.verdict not in ("pass", "near_miss", "fail", "under_measured", "vetoed"):
            raise ValueError(f"DesignResult({self.uid!r}) has invalid verdict {self.verdict!r}.")
        if self.failure_bucket is None:
            default_bucket = (
                "passes_all"
                if self.verdict == "pass"
                else (
                    "under_measured"
                    if self.verdict == "under_measured"
                    else "low_confidence_or_weak_binding"
                )
            )
            object.__setattr__(self, "failure_bucket", default_bucket)
        for k, md in self.draws.items():
            if k != md.metric_name:
                raise ValueError(
                    f"DesignResult({self.uid!r}) draws key {k!r} disagrees with MetricDraws.metric_name {md.metric_name!r}."
                )
        for k, v in self.descriptors.items():
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(
                    f"DesignResult({self.uid!r}) descriptor {k!r} must be finite, got {v!r}."
                )
        for gname, gout in self.gates.items():
            if gout not in ("passed", "failed", "warn", "missing"):
                raise ValueError(
                    f"DesignResult({self.uid!r}) gate {gname!r} has invalid status {gout!r}."
                )
        if self.estimated_hit_prob is not None:
            if isinstance(self.estimated_hit_prob, bool):
                raise ValueError(f"DesignResult({self.uid!r}) estimated_hit_prob must not be bool.")
            ep = float(self.estimated_hit_prob)
            if not math.isfinite(ep) or not (0.0 <= ep <= 1.0):
                raise ValueError(
                    f"DesignResult({self.uid!r}) estimated_hit_prob must be in [0, 1], got {ep!r}."
                )

    @property
    def uid(self) -> str:
        """Globally unique cohort-scoped identifier preventing cross-cohort job_id collisions."""
        return f"{self.cohort_id}::{self.design_id}"

    @property
    def sequence_sha256(self) -> str:
        clean = "".join(c for c in self.sequence.strip().upper() if c.isalpha())
        return hash_payload(clean, length=None) if clean else ""

    @property
    def min_draws_across_metrics(self) -> int:
        if not self.draws:
            return 0
        return min(md.n_draws for md in self.draws.values())

    @property
    def n_distinct_predictor_families(self) -> int:
        return len(set(f.strip().lower() for f in self.predictor_families if f.strip()))

    def is_confirmed_pass(self, min_confirm_draws: int = 5) -> bool:
        """Canonical cross-module definition of a confirmed passing design (anti-Winner's-Curse)."""
        if self.verdict != "pass":
            return False
        if any(g == "failed" for g in self.gates.values()):
            return False
        return bool(self.draws) and self.min_draws_across_metrics >= int(min_confirm_draws)

    def to_dict(self) -> dict[str, object]:
        return {
            "uid": self.uid,
            "cohort_id": self.cohort_id,
            "design_id": self.design_id,
            "sequence": self.sequence,
            "sequence_sha256": self.sequence_sha256,
            "generation_spec_version": self.generation_spec_version,
            "draws": {k: v.to_dict() for k, v in self.draws.items()},
            "descriptors": {k: round(float(v), 6) for k, v in self.descriptors.items()},
            "gates": dict(self.gates),
            "verdict": self.verdict,
            "failure_bucket": self.failure_bucket,
            "predictor_families": list(self.predictor_families),
            "estimated_hit_prob": None
            if self.estimated_hit_prob is None
            else round(float(self.estimated_hit_prob), 4),
            "notes": self.notes,
            "metadata": dict(self.metadata),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DesignResult:
        draws_raw = d.get("draws", {})
        draws = (
            {str(k): MetricDraws.from_dict(v) for k, v in draws_raw.items()}
            if isinstance(draws_raw, Mapping)
            else {}
        )
        desc_raw = d.get("descriptors", {})
        descriptors: dict[str, float] = {}
        if isinstance(desc_raw, Mapping):
            for k, v in desc_raw.items():
                if isinstance(v, bool):
                    raise ValueError(
                        f"DesignResult.from_dict rejects boolean descriptor {k!r}={v!r}."
                    )
                descriptors[str(k)] = float(v)
        gates_raw = d.get("gates", {})
        gates: dict[str, GateOutcome] = (
            {str(k): v for k, v in gates_raw.items()} if isinstance(gates_raw, Mapping) else {}
        )
        raw_ehp = d.get("estimated_hit_prob")
        if isinstance(raw_ehp, bool):
            raise ValueError(
                f"DesignResult.from_dict rejects boolean estimated_hit_prob {raw_ehp!r}."
            )
        return cls(
            cohort_id=str(d["cohort_id"]),
            design_id=str(d["design_id"]),
            sequence=str(d.get("sequence", "")),
            generation_spec_version=str(d.get("generation_spec_version", "v1")),
            draws=draws,
            descriptors=descriptors,
            gates=gates,
            verdict=d.get("verdict", "fail"),
            failure_bucket=None if d.get("failure_bucket") is None else str(d["failure_bucket"]),
            predictor_families=tuple(str(f) for f in d.get("predictor_families", ())),
            estimated_hit_prob=None if raw_ehp is None else float(raw_ehp),
            notes=str(d.get("notes", "")),
            metadata=dict(d.get("metadata", {})) if isinstance(d.get("metadata"), Mapping) else {},
        )


@dataclass(frozen=True)
class CanonicalCampaignArtifact:
    """Single canonical, schema-locked campaign artifact replacing fragmented JSONs & dashboards.

    Enforces two critical integrity invariants on construction and during ``merge``:
    1. **Zero Cohort-Scoped UID Collisions**: Every ``(cohort_id, design_id)`` pair is unique.
    2. **Zero Score-Definition Drift**: Every metric across every design and cohort MUST share
       the exact same ``score_definition`` string (otherwise raises ``ConsistencyError``).
    """

    campaign_name: str
    target_id: str
    designs: tuple[DesignResult, ...]
    min_confirm_draws: int = 5
    schema_version: str = "demotic.campaign.v1"
    score_definitions: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def __post_init__(self) -> None:
        if not self.campaign_name.strip():
            raise ValueError("CanonicalCampaignArtifact.campaign_name must be non-empty.")
        seen_uids: set[str] = set()
        resolved_defs: dict[str, str] = dict(self.score_definitions)
        for des in self.designs:
            if des.uid in seen_uids:
                raise ConsistencyError(
                    f"Duplicate cohort-scoped design UID {des.uid!r} in campaign {self.campaign_name!r}. "
                    "Use distinct cohort_id or design_id values."
                )
            seen_uids.add(des.uid)
            for mname, md in des.draws.items():
                if mname in resolved_defs and resolved_defs[mname] != md.score_definition:
                    raise ConsistencyError(
                        f"Score-definition drift detected for metric {mname!r} on design {des.uid!r}: "
                        f"campaign locks {resolved_defs[mname]!r} but design uses {md.score_definition!r}."
                    )
                resolved_defs[mname] = md.score_definition
        object.__setattr__(self, "score_definitions", resolved_defs)
        if self.provenance is None:
            prov = capture_provenance(
                input_sha256=hash_payload([d.uid for d in self.designs], length=None),
                parameters={
                    "campaign_name": self.campaign_name,
                    "target_id": self.target_id,
                    "n_designs": len(self.designs),
                    "schema_version": self.schema_version,
                },
                device="cpu",
            )
            object.__setattr__(self, "provenance", prov)

    @property
    def cohort_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(d.cohort_id for d in self.designs))

    @property
    def n_designs(self) -> int:
        return len(self.designs)

    @property
    def n_cohorts(self) -> int:
        return len(self.cohort_ids)

    @property
    def passing_designs(self) -> tuple[DesignResult, ...]:
        return tuple(d for d in self.designs if d.verdict == "pass")

    @property
    def confirmed_passing_designs(self) -> tuple[DesignResult, ...]:
        """Designs passing all gates WITH >= min_confirm_draws (consistent across all modules)."""
        return tuple(d for d in self.designs if d.is_confirmed_pass(self.min_confirm_draws))

    def merge(self, other: CanonicalCampaignArtifact) -> CanonicalCampaignArtifact:
        """Merge another campaign artifact into a unified artifact with strict UID & definition guards."""
        if other.target_id != self.target_id:
            raise ConsistencyError(
                f"Cannot merge campaigns for different targets: {self.target_id!r} vs {other.target_id!r}."
            )
        combined_defs = dict(self.score_definitions)
        for mname, sdef in other.score_definitions.items():
            if mname in combined_defs and combined_defs[mname] != sdef:
                raise ConsistencyError(
                    f"Cannot merge cohorts with conflicting score_definition for {mname!r}: "
                    f"{combined_defs[mname]!r} vs {sdef!r}."
                )
            combined_defs[mname] = sdef
        return CanonicalCampaignArtifact(
            campaign_name=self.campaign_name,
            target_id=self.target_id,
            designs=self.designs + other.designs,
            min_confirm_draws=max(self.min_confirm_draws, other.min_confirm_draws),
            score_definitions=combined_defs,
            metadata={**self.metadata, **other.metadata},
        )

    def cohort_summaries(self) -> list[CohortSummary]:
        """Derive per-cohort ``CohortSummary`` objects for ``reconcile_cohort_summaries``."""
        by_cohort: dict[str, list[DesignResult]] = defaultdict(list)
        for d in self.designs:
            by_cohort[d.cohort_id].append(d)

        summaries: list[CohortSummary] = []
        for cid, items in by_cohort.items():
            spec_vers = sorted({d.generation_spec_version for d in items})
            gate_names = tuple(sorted({g for d in items for g in d.gates}))
            sdefs: dict[str, str] = {}
            for d in items:
                for mname, md in d.draws.items():
                    sdefs[mname] = md.score_definition
            n_pass = sum(1 for d in items if d.verdict == "pass")
            summaries.append(
                CohortSummary(
                    cohort_id=cid,
                    generation_spec_version=",".join(spec_vers),
                    gate_set_name=f"{len(gate_names)}_gates" if gate_names else "unspecified",
                    n_candidates=len(items),
                    n_passed=n_pass,
                    required_gates=gate_names,
                    score_definitions=sdefs,
                )
            )
        return summaries

    def to_decision_state(
        self,
        *,
        spec_satisfiable: bool = True,
        remaining_budget_usd: float = 1000.0,
        target_portfolio_hit_prob: float = 0.85,
        target_min_confirmed: int = 3,
        cross_family_required: bool = True,
        cost_per_cohort_usd: float = 50.0,
        designs_per_cohort: int = 24,
        dominant_failure_cause: str | None = None,
        dominant_failure_rate: float = 0.0,
    ) -> CampaignDecisionState:
        """Project this canonical campaign artifact directly into a ``CampaignDecisionState``."""
        confirmed: list[DesignResult] = []
        under_measured: list[DesignResult] = []
        repairable: list[DesignResult] = []

        for d in self.designs:
            has_enough_draws = (
                bool(d.draws) and d.min_draws_across_metrics >= self.min_confirm_draws
            )
            if d.is_confirmed_pass(self.min_confirm_draws):
                confirmed.append(d)
            elif d.verdict == "under_measured" or (
                d.verdict in ("pass", "near_miss") and not has_enough_draws
            ):
                under_measured.append(d)
            elif d.failure_bucket in (
                "docks_but_packs_badly",
                "developability_or_specificity_veto",
            ):
                repairable.append(d)

        n_xfamily = sum(1 for d in confirmed if d.n_distinct_predictor_families >= 2)
        hit_probs = tuple(
            float(d.estimated_hit_prob) if d.estimated_hit_prob is not None else 0.35
            for d in confirmed
        )

        # Compute per-cohort yield history & consecutive zero-yield trailing streak
        by_coh: dict[str, list[DesignResult]] = defaultdict(list)
        for d in self.designs:
            by_coh[d.cohort_id].append(d)
        history: list[tuple[int, int]] = []
        zero_streak = 0
        for cid in self.cohort_ids:
            items = by_coh[cid]
            n_p = sum(1 for d in items if d.is_confirmed_pass(self.min_confirm_draws))
            history.append((n_p, len(items)))
            if n_p == 0:
                zero_streak += 1
            else:
                zero_streak = 0

        return CampaignDecisionState(
            campaign_name=self.campaign_name,
            n_cohorts_completed=self.n_cohorts,
            n_designs_evaluated=self.n_designs,
            n_confirmed_pass=len(confirmed),
            n_under_measured_pass_or_near=len(under_measured),
            n_repairable_packing_or_dev=len(repairable),
            n_cross_family_verified=n_xfamily,
            confirmed_hit_probs=hit_probs,
            target_portfolio_hit_prob=target_portfolio_hit_prob,
            target_min_confirmed=target_min_confirmed,
            min_confirm_draws=self.min_confirm_draws,
            spec_satisfiable=spec_satisfiable,
            dominant_failure_cause=dominant_failure_cause,
            dominant_failure_rate=dominant_failure_rate,
            consecutive_zero_yield_cohorts=zero_streak,
            remaining_budget_usd=remaining_budget_usd,
            cost_per_cohort_usd=cost_per_cohort_usd,
            designs_per_cohort=designs_per_cohort,
            cross_family_required=cross_family_required,
            cohort_yield_history=tuple(history),
        )

    def to_dataframe(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for d in self.designs:
            row: dict[str, object] = {
                "uid": d.uid,
                "cohort_id": d.cohort_id,
                "design_id": d.design_id,
                "spec_version": d.generation_spec_version,
                "verdict": d.verdict,
                "failure_bucket": d.failure_bucket,
                "min_draws": d.min_draws_across_metrics,
                "n_families": d.n_distinct_predictor_families,
                "estimated_hit_prob": d.estimated_hit_prob,
            }
            for mname, md in d.draws.items():
                row[f"{mname}_median"] = md.median
                row[f"{mname}_iqr"] = md.iqr
                row[f"{mname}_n"] = md.n_draws
            for k, v in d.descriptors.items():
                row[k] = v
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "campaign_name": self.campaign_name,
            "target_id": self.target_id,
            "n_cohorts": self.n_cohorts,
            "cohort_ids": list(self.cohort_ids),
            "n_designs": self.n_designs,
            "n_pass": len(self.passing_designs),
            "min_confirm_draws": self.min_confirm_draws,
            "score_definitions": dict(self.score_definitions),
            "metadata": dict(self.metadata),
            "designs": [d.to_dict() for d in self.designs],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Canonical Campaign Artifact (`{self.campaign_name}`)",
            "",
            f"- **Target:** `{self.target_id}` | **Schema:** `{self.schema_version}`",
            f"- **Cohorts:** `{self.n_cohorts}` (`{', '.join(self.cohort_ids)}`) | "
            f"**Designs:** `{self.n_designs}` | **Passing:** `{len(self.passing_designs)}/{self.n_designs}`",
        ]
        if self.score_definitions:
            defs_s = ", ".join(f"`{k}={v}`" for k, v in sorted(self.score_definitions.items()))
            lines.append(f"- **Locked Score Definitions:** {defs_s}")
        lines.extend(
            [
                "",
                "| UID | Verdict | Failure Bucket | Draws | Families | Key Metrics |",
                "| :--- | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for d in self.designs[:25]:
            m_str = ", ".join(
                f"{k}={md.median:.3f} (n={md.n_draws})" for k, md in list(d.draws.items())[:3]
            )
            lines.append(
                f"| `{d.uid}` | `{d.verdict}` | `{d.failure_bucket}` | "
                f"{d.min_draws_across_metrics} | {d.n_distinct_predictor_families} | {m_str or '-'} |"
            )
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        """Atomically persist this canonical campaign artifact to JSON."""
        p = Path(path)
        atomic_write_json(p, self.to_dict())
        return p

    @classmethod
    def load(cls, path: str | Path) -> CanonicalCampaignArtifact:
        """Load and validate a canonical campaign artifact JSON from disk."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            campaign_name=str(raw["campaign_name"]),
            target_id=str(raw["target_id"]),
            designs=tuple(DesignResult.from_dict(x) for x in raw.get("designs", ())),
            min_confirm_draws=int(raw.get("min_confirm_draws", 5)),
            schema_version=str(raw.get("schema_version", "demotic.campaign.v1")),
            score_definitions={
                str(k): str(v) for k, v in dict(raw.get("score_definitions", {})).items()
            },
            metadata=dict(raw.get("metadata", {})),
        )


def merge_campaign_artifacts(
    artifacts: Sequence[CanonicalCampaignArtifact],
) -> CanonicalCampaignArtifact:
    """Merge multiple canonical campaign artifacts with strict UID & score-definition consistency."""
    if not artifacts:
        raise ValueError(
            "merge_campaign_artifacts requires at least one CanonicalCampaignArtifact."
        )
    acc = artifacts[0]
    for nxt in artifacts[1:]:
        acc = acc.merge(nxt)
    return acc
