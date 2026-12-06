"""Open-Box Multi-Design Campaign Intelligence, Constrained Diverse Pareto, and Counterfactual Gate Attribution.

When evaluating a cohort of candidate protein/binder designs, ``CampaignAnalyzer``:
1. Computes exact NSGA-II non-dominated Pareto ranks, crowding distances, AND
   **Deb et al. (2002) Constrained-Domination** ranks (feasible designs dominate infeasible;
   lower constraint violation dominates higher violation).
2. Performs **Counterfactual & Regional Gate Attribution** — quantifying not only gate kill
   rates and sole-blocker rescue counts, but also cohort median/IQR, best-observed gap to
   threshold, failure regime classification (``passing`` / ``near_threshold_tunable`` /
   ``localized_defect`` / ``systemic_spec_mismatch``), contiguous structural regions driving
   failures (e.g. ``B:14-22``), and concrete spec-level engineering advice.
3. Provides ``select_diverse_shortlist()`` combining explicit **hard vetoes** (clashscore,
   developability SAP, chemical liabilities) with pairwise **structural TM-score & sequence
   identity clustering** + Pareto-best cluster-medoid / MaxMin diversity selection so a
   shortlist never collapses into near-clones of one pose.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from demotic.analysis.metrics import compute_tm_score
from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.diagnostics.diagnosis import DesignDoctor, DiagnosticReport
from demotic.diagnostics.failure_modes import diagnose_failure_bucket, summarize_cohort_buckets
from demotic.theorems import TheoremCertificate, certify_pareto_and_procrustes

ObjectiveDirection = Literal["min", "max"]
VetoOp = Literal["<=", ">=", "<", ">"]
FailureRegime = Literal[
    "passing",
    "near_threshold_tunable",
    "localized_defect",
    "systemic_spec_mismatch",
]

_RES_LABEL_RE = re.compile(r"^([^:]+):(-?\d+)")


def _parse_res_label(label: str) -> tuple[str, int] | None:
    m = _RES_LABEL_RE.match(label.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _sequence_identity(seq_a: str, seq_b: str) -> float:
    """Fast length-normalized positional sequence identity in [0, 1]."""
    if not seq_a and not seq_b:
        return 1.0
    if not seq_a or not seq_b:
        return 0.0
    if len(seq_a) == len(seq_b):
        matches = sum(1 for a, b in zip(seq_a, seq_b, strict=True) if a == b)
        return matches / len(seq_a)
    # Global Levenshtein/alignment-free k-mer Jaccard fallback for unequal lengths
    k = 3
    if min(len(seq_a), len(seq_b)) < k:
        matches = sum(1 for a, b in zip(seq_a, seq_b, strict=False) if a == b)
        return matches / max(len(seq_a), len(seq_b))
    ka = Counter(seq_a[i : i + k] for i in range(len(seq_a) - k + 1))
    kb = Counter(seq_b[i : i + k] for i in range(len(seq_b) - k + 1))
    inter = sum((ka & kb).values())
    union = sum((ka | kb).values())
    return inter / max(union, 1)


@dataclass(frozen=True, slots=True)
class RegionalAttribution:
    """Contiguous structural region (chain + residue span) repeatedly driving cohort defects."""

    chain: str
    start_res: int
    end_res: int
    defect_types: tuple[str, ...]
    n_designs_affected: int
    fraction_affected: float
    residues: tuple[str, ...]

    @property
    def region_label(self) -> str:
        if self.start_res == self.end_res:
            return f"{self.chain}:{self.start_res}"
        return f"{self.chain}:{self.start_res}-{self.end_res}"

    def to_dict(self) -> dict[str, object]:
        return {
            "region": self.region_label,
            "chain": self.chain,
            "start_res": self.start_res,
            "end_res": self.end_res,
            "defect_types": list(self.defect_types),
            "n_designs_affected": self.n_designs_affected,
            "fraction_affected": round(self.fraction_affected, 4),
            "residues": list(self.residues),
        }


@dataclass(frozen=True, slots=True)
class GateBottleneck:
    """Cohort-level failure statistics, counterfactual rescue count, and spec-level advice."""

    gate_name: str
    category: str
    n_fail: int
    n_warn: int
    n_pass: int
    fail_rate: float
    marginal_only_fail_count: int  # designs that passed EVERY other gate and failed ONLY this one
    cohort_median: float = 0.0
    cohort_iqr: float = 0.0
    best_observed: float = 0.0
    threshold_desc: str = ""
    failure_regime: FailureRegime = "passing"
    actionable_spec_advice: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "gate_name": self.gate_name,
            "category": self.category,
            "n_fail": self.n_fail,
            "n_warn": self.n_warn,
            "n_pass": self.n_pass,
            "fail_rate": round(self.fail_rate, 4),
            "marginal_only_fail_count": self.marginal_only_fail_count,
            "cohort_median": round(self.cohort_median, 4),
            "cohort_iqr": round(self.cohort_iqr, 4),
            "best_observed": round(self.best_observed, 4),
            "threshold": self.threshold_desc,
            "failure_regime": self.failure_regime,
            "actionable_spec_advice": self.actionable_spec_advice,
        }


@dataclass(frozen=True)
class CampaignEntry:
    """Evaluated candidate design with Pareto rank, crowding distance, and full metrics."""

    name: str
    pareto_rank: int
    crowding_distance: float
    overall_status: str
    n_fail: int
    metrics: dict[str, float]
    failed_gates: tuple[str, ...]
    report: DiagnosticReport | None = None
    failure_bucket: str = "passes_all"

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "pareto_rank": self.pareto_rank,
            "crowding_distance": (
                None if not np.isfinite(self.crowding_distance) else round(self.crowding_distance, 4)
            ),
            "overall_status": self.overall_status,
            "n_fail": self.n_fail,
            "failure_bucket": self.failure_bucket,
            "failed_gates": list(self.failed_gates),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


@dataclass(frozen=True)
class CampaignReport:
    """Open-box cohort analytics, Pareto frontier, counterfactual bottleneck & regional attribution."""

    n_designs: int
    n_all_pass: int
    objectives: dict[str, ObjectiveDirection]
    entries: list[CampaignEntry]  # sorted by (pareto_rank, -crowding_distance)
    pareto_front: list[CampaignEntry]
    bottlenecks: list[GateBottleneck]  # sorted by descending fail_rate
    recurring_defect_residues: list[tuple[str, str, int]]  # (residue, defect_type, count)
    metric_correlations: dict[str, dict[str, float]]
    regional_attributions: list[RegionalAttribution] = field(default_factory=list)
    failure_bucket_summary: dict[str, object] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None
    pareto_certificate: TheoremCertificate | None = None

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for e in self.entries:
            row: dict[str, object] = {
                "name": e.name,
                "pareto_rank": e.pareto_rank,
                "crowding_distance": e.crowding_distance,
                "status": e.overall_status,
                "n_fail": e.n_fail,
                "failure_bucket": e.failure_bucket,
                "failed_gates": ",".join(e.failed_gates),
            }
            row.update(e.metrics)
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_designs": self.n_designs,
            "n_all_pass": self.n_all_pass,
            "objectives": self.objectives,
            "pareto_front_names": [e.name for e in self.pareto_front],
            "failure_bucket_summary": dict(self.failure_bucket_summary),
            "bottlenecks": [b.to_dict() for b in self.bottlenecks],
            "regional_attributions": [r.to_dict() for r in self.regional_attributions],
            "recurring_defect_residues": [
                {"residue": r, "defect_type": dt, "count": cnt}
                for r, dt, cnt in self.recurring_defect_residues
            ],
            "entries": [e.to_dict() for e in self.entries],
            "metric_correlations": self.metric_correlations,
            "pareto_certificate": (
                self.pareto_certificate.to_dict() if self.pareto_certificate is not None else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Open-Box Campaign Report ({self.n_designs} designs)",
            "",
            f"- **Full Gate Pass:** `{self.n_all_pass}/{self.n_designs}`",
            f"- **Pareto-Optimal Frontier (Rank 1):** `{len(self.pareto_front)}` designs "
            f"(`{', '.join(e.name for e in self.pareto_front[:8])}`)",
            "",
            "## 1. Failure-Mode Bottlenecks & Spec Attribution",
            "",
            "| Gate | Fail Rate | Median (IQR) | Best Observed | Sole-Blocker | Regime |",
            "| :--- | ---: | :--- | ---: | ---: | :--- |",
        ]
        for b in self.bottlenecks:
            lines.append(
                f"| `{b.gate_name}` | {100.0 * b.fail_rate:.1f}% | "
                f"{b.cohort_median:.3f} ({b.cohort_iqr:.3f}) | {b.best_observed:.3f} | "
                f"**{b.marginal_only_fail_count}** | `{b.failure_regime}` |"
            )

        advice_lines = [b for b in self.bottlenecks if b.n_fail > 0 and b.actionable_spec_advice]
        if advice_lines:
            lines.extend(["", "### Spec-Level & Counterfactual Guidance", ""])
            for b in advice_lines[:6]:
                lines.append(f"- **`{b.gate_name}` ({b.failure_regime}):** {b.actionable_spec_advice}")

        if self.regional_attributions:
            lines.extend(["", "## 2. Structural Regions Driving Cohort Defects", ""])
            for reg in self.regional_attributions[:8]:
                dts = ", ".join(reg.defect_types)
                lines.append(
                    f"- **`{reg.region_label}`** (`{dts}`): affects **{reg.n_designs_affected}/{self.n_designs}** "
                    f"designs ({100.0 * reg.fraction_affected:.0f}%)"
                )

        if self.recurring_defect_residues:
            lines.extend(["", "## 3. Recurring Defect Residues Across Cohort", ""])
            for res, dt, cnt in self.recurring_defect_residues[:10]:
                pct = 100.0 * cnt / max(self.n_designs, 1)
                lines.append(f"- `{res}` (`{dt}`): present in **{cnt}/{self.n_designs}** designs ({pct:.0f}%)")

        lines.extend(["", "## 4. Pareto Frontier Candidates", ""])
        obj_cols = list(self.objectives.keys())
        header = "| Design | Rank | Status | " + " | ".join(obj_cols) + " |"
        sep = "| :--- | ---: | :--- | " + " | ".join(["---:"] * len(obj_cols)) + " |"
        lines.extend([header, sep])
        for e in self.pareto_front[:15]:
            vals = " | ".join(f"{e.metrics.get(c, float('nan')):.3f}" for c in obj_cols)
            lines.append(f"| `{e.name}` | {e.pareto_rank} | {e.overall_status} | {vals} |")

        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def compute_pareto_ranks_and_crowding(
    values: np.ndarray,
    directions: Sequence[ObjectiveDirection],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NSGA-II fast non-dominated sorting and crowding distance (Deb et al. 2002)."""
    return compute_constrained_pareto_ranks(values, directions, constraint_violations=None)


def compute_constrained_pareto_ranks(
    values: np.ndarray,
    directions: Sequence[ObjectiveDirection],
    constraint_violations: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Deb et al. (2002) Constrained-Domination NSGA-II non-dominated sorting + crowding.

    Constrained-domination rule: candidate ``i`` constrained-dominates ``j`` iff:
    1. ``i`` is feasible (``violation[i] <= 0``) and ``j`` is infeasible (``violation[j] > 0``); OR
    2. Both ``i`` and ``j`` are infeasible and ``violation[i] < violation[j]``; OR
    3. Both ``i`` and ``j`` are feasible and ``i`` Pareto-dominates ``j`` on all objectives.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D objective matrix (N, M), got shape {arr.shape}.")
    n, m = arr.shape
    if len(directions) != m:
        raise ValueError(f"Expected {m} objective directions, got {len(directions)}.")
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)

    if constraint_violations is None:
        viol = np.zeros(n, dtype=np.float64)
    else:
        viol = np.asarray(constraint_violations, dtype=np.float64)
        if viol.shape != (n,):
            raise ValueError(f"Expected constraint_violations shape ({n},), got {viol.shape}.")

    signs = np.array([1.0 if d == "min" else -1.0 for d in directions], dtype=np.float64)
    obj = arr * signs[None, :]

    def _dominates(i: int, j: int) -> bool:
        vi = float(viol[i])
        vj = float(viol[j])
        if vi <= 0.0 and vj > 0.0:
            return True
        if vi > 0.0 and vj <= 0.0:
            return False
        if vi > 0.0 and vj > 0.0:
            return vi < vj
        return bool(np.all(obj[i] <= obj[j])) and bool(np.any(obj[i] < obj[j]))

    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(i, j):
                dom_sets[i].append(j)
            elif _dominates(j, i):
                dom_counts[i] += 1
        if dom_counts[i] == 0:
            fronts[0].append(i)

    ranks = np.zeros(n, dtype=np.int64)
    f_idx = 0
    while f_idx < len(fronts) and fronts[f_idx]:
        next_front: list[int] = []
        for p in fronts[f_idx]:
            ranks[p] = f_idx + 1
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        f_idx += 1

    crowding = np.zeros(n, dtype=np.float64)
    for front in fronts:
        k = len(front)
        if k == 0:
            continue
        if k <= 2:
            for p in front:
                crowding[p] = float("inf")
            continue
        for col in range(m):
            order = sorted(front, key=lambda idx: obj[idx, col])
            crowding[order[0]] = float("inf")
            crowding[order[-1]] = float("inf")
            span = obj[order[-1], col] - obj[order[0], col]
            if span <= 1e-12:
                continue
            for pos in range(1, k - 1):
                if np.isfinite(crowding[order[pos]]):
                    crowding[order[pos]] += (obj[order[pos + 1], col] - obj[order[pos - 1], col]) / span

    return ranks, crowding


# ---------------------------------------------------------------------------
# Constrained Diverse Shortlisting (Hard Vetoes + TM/Seq Clustering + MaxMin)
# ---------------------------------------------------------------------------

DEFAULT_HARD_VETOES: dict[str, tuple[VetoOp, float]] = {
    "clashscore": ("<=", 15.0),
    "sap_positive_sum_5a": ("<=", 80.0),
    "exposed_high_risk_liabilities": ("<=", 2.0),
}


@dataclass(frozen=True, slots=True)
class VetoedDesign:
    """Candidate eliminated by one or more explicit hard vetoes."""

    name: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class ShortlistCandidate:
    """Diverse, constraint-feasible shortlisted design with cluster assignment and similarity metadata."""

    rank: int
    name: str
    cluster_id: int
    constrained_pareto_rank: int
    crowding_distance: float
    min_distance_to_selected: float  # 1 - max similarity to previously selected items
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "name": self.name,
            "cluster_id": self.cluster_id,
            "constrained_pareto_rank": self.constrained_pareto_rank,
            "crowding_distance": (
                None if not np.isfinite(self.crowding_distance) else round(self.crowding_distance, 4)
            ),
            "min_distance_to_selected": round(self.min_distance_to_selected, 4),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


@dataclass(frozen=True)
class ShortlistReport:
    """Result of constrained Pareto + structural/sequence diversity shortlisting."""

    k_requested: int
    n_input: int
    n_vetoed: int
    n_feasible: int
    n_clusters: int
    hard_vetoes: dict[str, str]
    tm_threshold: float
    seq_id_threshold: float
    selected: list[ShortlistCandidate]
    vetoed: list[VetoedDesign]
    clusters: dict[int, list[str]]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "k_requested": self.k_requested,
            "n_input": self.n_input,
            "n_vetoed": self.n_vetoed,
            "n_feasible": self.n_feasible,
            "n_clusters": self.n_clusters,
            "hard_vetoes": dict(self.hard_vetoes),
            "tm_threshold": self.tm_threshold,
            "seq_id_threshold": self.seq_id_threshold,
            "selected": [s.to_dict() for s in self.selected],
            "vetoed": [v.to_dict() for v in self.vetoed],
            "clusters": {str(cid): names for cid, names in self.clusters.items()},
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Constrained Diverse Shortlist (selected {len(self.selected)}/{self.k_requested})",
            "",
            f"- **Cohort:** `{self.n_input}` input -> `{self.n_vetoed}` vetoed -> `{self.n_feasible}` feasible across `{self.n_clusters}` structural/sequence clusters",
            f"- **Diversity Thresholds:** `TM-score >= {self.tm_threshold:.2f}` or `SeqID >= {self.seq_id_threshold:.2f}` clustered together",
            "",
            "| # | Design | Cluster | Pareto Rank | Diversity Dist | Key Metrics |",
            "| ---: | :--- | ---: | ---: | ---: | :--- |",
        ]
        for s in self.selected:
            m_str = ", ".join(f"{k}={v:.2f}" for k, v in list(s.metrics.items())[:4])
            lines.append(
                f"| {s.rank} | `{s.name}` | C{s.cluster_id} | {s.constrained_pareto_rank} | "
                f"{s.min_distance_to_selected:.3f} | {m_str} |"
            )
        if self.vetoed:
            lines.extend(["", "## Hard-Vetoed Designs", ""])
            for v in self.vetoed[:15]:
                lines.append(f"- `{v.name}`: {'; '.join(v.reasons)}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _check_veto(val: float, op: VetoOp, thr: float) -> bool:
    """Return True if value PASSES the veto constraint."""
    if op == "<=":
        return val <= thr
    if op == ">=":
        return val >= thr
    if op == "<":
        return val < thr
    if op == ">":
        return val > thr
    raise ValueError(f"Unknown veto operator {op!r}.")


def select_diverse_shortlist(
    campaign: CampaignReport,
    poses: Mapping[str, Pose] | Sequence[Pose] | None = None,
    *,
    k: int = 10,
    hard_vetoes: Mapping[str, tuple[VetoOp, float]] | None = None,
    tm_threshold: float | None = 0.80,
    seq_id_threshold: float | None = 0.85,
    cluster_mode: Literal["both", "either"] = "both",
    sequences: Mapping[str, str] | None = None,
    max_per_cluster: int = 1,
) -> ShortlistReport:
    """Select up to ``k`` diverse, constraint-feasible candidates from a ``CampaignReport``.

    1. Applies explicit ``hard_vetoes`` (recording exact failure reasons per vetoed design).
    2. Recomputes exact **Deb (2002) Constrained-Domination NSGA-II** ranks over feasible designs.
    3. Builds a pairwise similarity graph via exact **TM-score** (when ``poses`` provided) and
       **sequence identity** (when ``poses`` or ``sequences`` provided), clustering near-clones.
       - ``cluster_mode='both'`` (default): near-clones share BOTH similar fold (``TM >= tm_threshold``)
         AND similar sequence (``SeqID >= seq_id_threshold``) when both are active — ideal for both
         fixed-backbone sequence design and multi-scaffold design.
       - ``cluster_mode='either'``: strict scaffold deduplication (clusters if EITHER TM or SeqID
         exceeds its threshold).
    4. Greedily selects the Pareto-optimal medoid from distinct clusters first, using MaxMin
       farthest-point diversity tie-breaking so the shortlist maximizes both biophysical quality
       and structural/sequence diversity.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if cluster_mode not in {"both", "either"}:
        raise ValueError(f"cluster_mode must be 'both' or 'either', got {cluster_mode!r}.")

    veto_map = dict(hard_vetoes) if hard_vetoes is not None else dict(DEFAULT_HARD_VETOES)
    pose_by_name: dict[str, Pose] = {}
    if isinstance(poses, Mapping):
        pose_by_name = dict(poses)
    elif poses is not None:
        # Match positional poses to campaign entries cleanly even when cloned poses share `.name`!
        pose_list = list(poses)
        if len(pose_list) == len(campaign.entries):
            for entry, p in zip(campaign.entries, pose_list, strict=True):
                pose_by_name[entry.name] = p
        else:
            seen_counts: dict[str, int] = {}
            for p in pose_list:
                cnt = seen_counts.get(p.name, 0) + 1
                seen_counts[p.name] = cnt
                key = p.name if cnt == 1 else f"{p.name}#{cnt}"
                pose_by_name[key] = p

    seq_by_name: dict[str, str] = dict(sequences) if sequences else {}
    for name, p in pose_by_name.items():
        seq_by_name.setdefault(name, p.sequence())

    feasible: list[CampaignEntry] = []
    vetoed: list[VetoedDesign] = []

    for entry in campaign.entries:
        reasons: list[str] = []
        for metric_name, (op, thr) in veto_map.items():
            if metric_name not in entry.metrics:
                continue
            val = float(entry.metrics[metric_name])
            if not _check_veto(val, op, thr):
                reasons.append(f"{metric_name}={val:.3f} violates {op} {thr}")
        if reasons:
            vetoed.append(VetoedDesign(name=entry.name, reasons=tuple(reasons)))
        else:
            feasible.append(entry)

    if not feasible:
        return ShortlistReport(
            k_requested=k,
            n_input=len(campaign.entries),
            n_vetoed=len(vetoed),
            n_feasible=0,
            n_clusters=0,
            hard_vetoes={m: f"{op} {thr}" for m, (op, thr) in veto_map.items()},
            tm_threshold=float(tm_threshold) if tm_threshold is not None else 0.0,
            seq_id_threshold=float(seq_id_threshold) if seq_id_threshold is not None else 0.0,
            selected=[],
            vetoed=vetoed,
            clusters={},
            provenance=capture_provenance(parameters={"k": k, "n_input": len(campaign.entries)}),
        )

    # Recompute constrained Pareto ranks on feasible candidates (using n_fail as soft constraint violation)
    obj_names = list(campaign.objectives.keys())
    obj_dirs = [campaign.objectives[o] for o in obj_names]
    mat = np.array([[e.metrics[o] for o in obj_names] for e in feasible], dtype=np.float64)
    soft_viol = np.array([float(e.n_fail) for e in feasible], dtype=np.float64)
    c_ranks, c_crowd = compute_constrained_pareto_ranks(mat, obj_dirs, constraint_violations=soft_viol)

    n_f = len(feasible)
    sim_mat = np.eye(n_f, dtype=np.float64)
    is_clone = np.eye(n_f, dtype=bool)

    for i in range(n_f):
        ni = feasible[i].name
        for j in range(i + 1, n_f):
            nj = feasible[j].name
            sim_tm = 0.0
            sim_seq = 0.0
            if ni in pose_by_name and nj in pose_by_name:
                pi, pj = pose_by_name[ni], pose_by_name[nj]
                if pi.n_residues == pj.n_residues and pi.chains == pj.chains:
                    try:
                        sim_tm = float(compute_tm_score(pi, pj))
                    except (ValueError, RuntimeError) as exc:
                        import warnings as _warnings

                        _warnings.warn(
                            f"TM-score fallback to sequence identity for ({ni}, {nj}): {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        sim_tm = 0.0
            if ni in seq_by_name and nj in seq_by_name:
                sim_seq = _sequence_identity(seq_by_name[ni], seq_by_name[nj])

            # Fallback metric-space cosine/RBF proximity only when neither poses nor sequences are given
            if ni not in pose_by_name and ni not in seq_by_name:
                span = np.ptp(mat, axis=0)
                span = np.where(span > 1e-9, span, 1.0)
                dist_norm = float(np.linalg.norm((mat[i] - mat[j]) / span) / np.sqrt(len(obj_names)))
                sim_val = float(np.exp(-2.0 * dist_norm))
                clone_flag = False
            else:
                checks: list[bool] = []
                sim_parts: list[float] = []
                if tm_threshold is not None and ni in pose_by_name and nj in pose_by_name:
                    checks.append(sim_tm >= tm_threshold)
                    sim_parts.append(sim_tm)
                if seq_id_threshold is not None and ni in seq_by_name and nj in seq_by_name:
                    checks.append(sim_seq >= seq_id_threshold)
                    sim_parts.append(sim_seq)
                if not checks:
                    clone_flag = False
                    sim_val = 0.0
                elif cluster_mode == "both":
                    clone_flag = all(checks)
                    sim_val = float(np.mean(sim_parts))
                else:
                    clone_flag = any(checks)
                    sim_val = max(sim_parts)

            sim_mat[i, j] = sim_mat[j, i] = sim_val
            is_clone[i, j] = is_clone[j, i] = clone_flag

    # Greedy Pareto-ordered cluster assignment (medoid = best Pareto candidate seeds each cluster)
    pareto_order = sorted(
        range(n_f),
        key=lambda idx: (int(c_ranks[idx]), -float(c_crowd[idx]), feasible[idx].n_fail, feasible[idx].name),
    )
    cluster_of = [-1] * n_f
    clusters_idx: dict[int, list[int]] = {}
    for idx in pareto_order:
        assigned = -1
        for cid, members in clusters_idx.items():
            # Join cluster if near-clone to its Pareto medoid
            if is_clone[idx, members[0]]:
                assigned = cid
                break
        if assigned < 0:
            assigned = len(clusters_idx)
            clusters_idx[assigned] = [idx]
        else:
            clusters_idx[assigned].append(idx)
        cluster_of[idx] = assigned

    # Greedy diverse selection: pick highest-ranked Pareto candidate maximizing novelty across clusters
    selected_idx: list[int] = []
    cluster_used: Counter[int] = Counter()
    target_k = min(k, n_f)

    # Pass 1: respect max_per_cluster cap, prioritizing best constrained Pareto rank + MaxMin diversity
    while len(selected_idx) < target_k:
        pool = [
            idx
            for idx in pareto_order
            if idx not in selected_idx and cluster_used[cluster_of[idx]] < max_per_cluster
        ]
        if not pool:
            break
        if not selected_idx:
            best_next = pool[0]
        else:
            # Prefer lowest constrained Pareto rank; among tied rank, pick farthest (MaxMin) from selected
            best_rank = min(int(c_ranks[idx]) for idx in pool)
            rank_pool = [idx for idx in pool if int(c_ranks[idx]) == best_rank]
            best_next = max(
                rank_pool,
                key=lambda idx: (
                    min(1.0 - float(sim_mat[idx, s]) for s in selected_idx),
                    float(c_crowd[idx]),
                ),
            )
        selected_idx.append(best_next)
        cluster_used[cluster_of[best_next]] += 1

    selected_out: list[ShortlistCandidate] = []
    for pos, idx in enumerate(selected_idx):
        if pos == 0:
            min_dist = 1.0
        else:
            min_dist = min(1.0 - float(sim_mat[idx, prev]) for prev in selected_idx[:pos])
        e = feasible[idx]
        selected_out.append(
            ShortlistCandidate(
                rank=pos + 1,
                name=e.name,
                cluster_id=cluster_of[idx],
                constrained_pareto_rank=int(c_ranks[idx]),
                crowding_distance=float(c_crowd[idx]),
                min_distance_to_selected=min_dist,
                metrics=dict(e.metrics),
            )
        )

    cluster_names = {cid: [feasible[i].name for i in idxs] for cid, idxs in clusters_idx.items()}
    prov = capture_provenance(
        input_sha256=hash_payload([e.name for e in campaign.entries]),
        parameters={
            "k": k,
            "tm_threshold": tm_threshold,
            "seq_id_threshold": seq_id_threshold,
            "max_per_cluster": max_per_cluster,
            "hard_vetoes": {m: f"{op} {thr}" for m, (op, thr) in veto_map.items()},
        },
    )
    return ShortlistReport(
        k_requested=k,
        n_input=len(campaign.entries),
        n_vetoed=len(vetoed),
        n_feasible=n_f,
        n_clusters=len(clusters_idx),
        hard_vetoes={m: f"{op} {thr}" for m, (op, thr) in veto_map.items()},
        tm_threshold=float(tm_threshold) if tm_threshold is not None else 0.0,
        seq_id_threshold=float(seq_id_threshold) if seq_id_threshold is not None else 0.0,
        selected=selected_out,
        vetoed=vetoed,
        clusters=cluster_names,
        provenance=prov,
    )


def _group_regional_attributions(
    reports: Sequence[DiagnosticReport],
    *,
    max_gap: int = 3,
) -> list[RegionalAttribution]:
    """Group recurring defect residues into contiguous structural segments (e.g. ``B:14-22``)."""
    n = len(reports)
    if n == 0:
        return []
    # Map (chain, resnum) -> (set of design indices, set of defect types, set of labels)
    site_designs: dict[tuple[str, int], set[int]] = defaultdict(set)
    site_types: dict[tuple[str, int], set[str]] = defaultdict(set)
    site_labels: dict[tuple[str, int], set[str]] = defaultdict(set)

    for d_idx, rep in enumerate(reports):
        for d in rep.defects:
            for lbl in d.residues:
                parsed = _parse_res_label(lbl)
                if parsed is None:
                    continue
                site_designs[parsed].add(d_idx)
                site_types[parsed].add(d.defect_type)
                site_labels[parsed].add(lbl)

    min_count = 2 if n >= 2 else 1
    by_chain: dict[str, list[int]] = defaultdict(list)
    for (ch, rnum), didxs in site_designs.items():
        if len(didxs) >= min_count:
            by_chain[ch].append(rnum)

    regions: list[RegionalAttribution] = []
    for ch, rnums in by_chain.items():
        rnums_sorted = sorted(set(rnums))
        if not rnums_sorted:
            continue
        seg_start = rnums_sorted[0]
        seg_end = rnums_sorted[0]
        seg_nums = [rnums_sorted[0]]

        def _flush(chain_id: str, s_start: int, s_end: int, nums: list[int]) -> None:
            aff_designs: set[int] = set()
            dtypes: set[str] = set()
            lbls: set[str] = set()
            for r in nums:
                aff_designs |= site_designs[(chain_id, r)]
                dtypes |= site_types[(chain_id, r)]
                lbls |= site_labels[(chain_id, r)]
            regions.append(
                RegionalAttribution(
                    chain=chain_id,
                    start_res=s_start,
                    end_res=s_end,
                    defect_types=tuple(sorted(dtypes)),
                    n_designs_affected=len(aff_designs),
                    fraction_affected=len(aff_designs) / n,
                    residues=tuple(sorted(lbls)),
                )
            )

        for rnum in rnums_sorted[1:]:
            if rnum - seg_end <= max_gap:
                seg_end = rnum
                seg_nums.append(rnum)
            else:
                _flush(ch, seg_start, seg_end, seg_nums)
                seg_start = seg_end = rnum
                seg_nums = [rnum]
        _flush(ch, seg_start, seg_end, seg_nums)

    regions.sort(key=lambda r: (-r.fraction_affected, -len(r.residues), r.chain, r.start_res))
    return regions


def _classify_gate_failure(
    gate_name: str,
    category: str,
    threshold_desc: str,
    vals: np.ndarray,
    n_fail: int,
    n_total: int,
    marginal_only: int,
    regions: Sequence[RegionalAttribution],
) -> tuple[float, FailureRegime, str]:
    """Determine best-observed value, failure regime, and concrete spec-level engineering advice."""
    lower_is_better = ("<=" in threshold_desc) or ("<" in threshold_desc)
    best_obs = float(np.min(vals)) if lower_is_better else float(np.max(vals))
    med = float(np.median(vals))
    fail_rate = n_fail / max(n_total, 1)

    if n_fail == 0:
        return best_obs, "passing", "All designs pass this gate."

    top_reg_str = (
        f" Primary recurring defect region: `{regions[0].region_label}` "
        f"({100.0 * regions[0].fraction_affected:.0f}% of cohort)."
        if regions
        else ""
    )

    if fail_rate >= 0.85:
        regime: FailureRegime = "systemic_spec_mismatch"
        if category == "confidence":
            advice = (
                f"Systemic confidence failure ({n_fail}/{n_total} fail `{gate_name}`, best={best_obs:.3f} vs "
                f"target `{threshold_desc}`): the design specification / scaffold-epitope geometry is likely "
                f"over-constrained or incompatible with the target epitope. Relax hotspot constraints, "
                f"re-sample backbones/scaffolds, or adjust target epitope region rather than running more side-chain packing."
                f"{top_reg_str}"
            )
        elif category == "interface":
            advice = (
                f"Systemic interface failure ({n_fail}/{n_total} fail `{gate_name}`, median={med:.2f}, best={best_obs:.2f} "
                f"vs `{threshold_desc}`): backbone placement or scaffold shape complementarity is insufficient at the "
                f"specification level; re-dock or regenerate binder backbones before sequence optimization.{top_reg_str}"
            )
        else:
            advice = (
                f"Systemic failure ({n_fail}/{n_total} fail `{gate_name}`, median={med:.2f}, best={best_obs:.2f} "
                f"vs `{threshold_desc}`): check upstream generation protocol or relax/pre-filter spec.{top_reg_str}"
            )
    elif marginal_only > 0:
        regime = "near_threshold_tunable"
        advice = (
            f"High-ROI bottleneck: {marginal_only}/{n_total} designs fail ONLY `{gate_name}` "
            f"(best={best_obs:.3f} vs `{threshold_desc}`). Fixing this single gate via targeted "
            f"`DesignRepairer` mutations or local `FastRelax` immediately rescues {marginal_only} candidate(s).{top_reg_str}"
        )
    else:
        regime = "localized_defect"
        advice = (
            f"Localized cohort defect ({n_fail}/{n_total} fail `{gate_name}`, median={med:.3f} vs `{threshold_desc}`). "
            f"Filter or apply targeted `DesignRepairer` fixes on failing candidates.{top_reg_str}"
        )
    return best_obs, regime, advice


class CampaignAnalyzer:
    """Multi-design cohort analyzer combining Glass-Box diagnostics with NSGA-II Pareto & counterfactual attribution."""

    def __init__(
        self,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        objectives: Mapping[str, ObjectiveDirection] | None = None,
        pack_separated: bool = False,
        seed: int = 42,
    ) -> None:
        self.interface = interface
        if objectives is not None:
            self.objectives: dict[str, ObjectiveDirection] = dict(objectives)
        elif interface is not None:
            self.objectives = {
                "dG_separated": "min",
                "sc_value": "max",
                "interface_packstat": "max",
                "delta_unsat_hbonds": "min",
                "sap_positive_sum_5a": "min",
                "clashscore": "min",
            }
        else:
            self.objectives = {
                "total_score": "min",
                "packstat": "max",
                "sap_positive_sum_5a": "min",
                "clashscore": "min",
            }
        self.pack_separated = pack_separated
        self.seed = int(seed)

    @staticmethod
    def _extract_metrics(rep: DiagnosticReport) -> dict[str, float]:
        m: dict[str, float] = {
            "total_score": rep.score_breakdown.total,
            "clashscore": rep.clash_report.clashscore,
            "rama_favored_pct": rep.rama_report.favored_pct,
            "packstat": rep.packstat_report.packstat,
            "sap_positive_sum_5a": rep.developability_report.sap_positive_sum_5a,
            "sap_max_5a": rep.developability_report.sap_max_5a,
            "exposed_high_risk_liabilities": float(
                rep.developability_report.n_exposed_high_risk_liabilities
            ),
        }
        if rep.interface_report is not None:
            ir = rep.interface_report
            m.update(
                {
                    "dG_separated": ir.dG_separated,
                    "dG_cross": ir.dG_cross,
                    "dSASA_int": ir.dSASA_int,
                    "sc_value": ir.sc_value,
                    "interface_packstat": ir.interface_packstat,
                    "interface_hbonds": float(ir.interface_hbonds),
                    "delta_unsat_hbonds": float(ir.delta_unsat_hbonds),
                }
            )
        if rep.confidence_report is not None:
            cr = rep.confidence_report
            m["ipsae_min"] = float(cr.ipsae_min)
            m["ipsae_max"] = float(cr.ipsae_max)
            m["ilis"] = float(cr.ilis)
            if cr.pdockq2 is not None:
                m["pdockq2"] = float(cr.pdockq2)
        return m

    def analyze_reports(self, reports: Sequence[DiagnosticReport]) -> CampaignReport:
        """Aggregate precomputed ``DiagnosticReport`` objects into a full ``CampaignReport``."""
        if not reports:
            raise ValueError("CampaignAnalyzer requires at least one DiagnosticReport.")

        n = len(reports)
        metrics_list = [self._extract_metrics(r) for r in reports]
        obj_names = [k for k in self.objectives if all(k in m for m in metrics_list)]
        if not obj_names:
            raise ValueError(
                f"None of the configured objectives {list(self.objectives)} were found in reports."
            )
        obj_dirs = [self.objectives[k] for k in obj_names]
        mat = np.array([[m[k] for k in obj_names] for m in metrics_list], dtype=np.float64)
        ranks, crowding = compute_pareto_ranks_and_crowding(mat, obj_dirs)

        bucket_reports = [
            diagnose_failure_bucket(design_name=rep.pose_name, diagnostic=rep)
            for rep in reports
        ]
        bucket_summary = summarize_cohort_buckets(bucket_reports)

        entries: list[CampaignEntry] = []
        for idx, (rep, m_dict, brep) in enumerate(
            zip(reports, metrics_list, bucket_reports, strict=True)
        ):
            failed = tuple(g.name for g in rep.gates if g.status == "fail")
            entries.append(
                CampaignEntry(
                    name=rep.pose_name,
                    pareto_rank=int(ranks[idx]),
                    crowding_distance=float(crowding[idx]),
                    overall_status=rep.overall_status,
                    n_fail=rep.n_fail,
                    metrics=m_dict,
                    failed_gates=failed,
                    report=rep,
                    failure_bucket=brep.primary_bucket,
                )
            )
        entries.sort(key=lambda e: (e.pareto_rank, -e.crowding_distance, e.n_fail))
        pareto_front = [e for e in entries if e.pareto_rank == 1]

        regional_attributions = _group_regional_attributions(reports)

        # Gate bottleneck statistics + counterfactual & spec-level attribution
        gate_meta: dict[str, tuple[str, str]] = {}  # name -> (category, threshold_desc)
        gate_counts: dict[str, dict[str, int]] = {}
        gate_values: dict[str, list[float]] = defaultdict(list)
        marginal_counts: Counter[str] = Counter()

        for rep in reports:
            failed_names = [g.name for g in rep.gates if g.status == "fail"]
            if len(failed_names) == 1:
                marginal_counts[failed_names[0]] += 1
            for g in rep.gates:
                gate_meta[g.name] = (g.category, g.threshold_desc)
                c = gate_counts.setdefault(g.name, {"fail": 0, "warn": 0, "pass": 0})
                c[g.status] += 1
                if g.value is not None:
                    gate_values[g.name].append(float(g.value))

        bottlenecks: list[GateBottleneck] = []
        for gname, counts in gate_counts.items():
            cat, thr_desc = gate_meta[gname]
            vals = np.asarray(gate_values[gname], dtype=np.float64)
            q25, med, q75 = (float(x) for x in np.quantile(vals, [0.25, 0.5, 0.75]))
            best_obs, regime, advice = _classify_gate_failure(
                gname,
                cat,
                thr_desc,
                vals,
                counts["fail"],
                n,
                marginal_counts[gname],
                regional_attributions,
            )
            bottlenecks.append(
                GateBottleneck(
                    gate_name=gname,
                    category=cat,
                    n_fail=counts["fail"],
                    n_warn=counts["warn"],
                    n_pass=counts["pass"],
                    fail_rate=counts["fail"] / n,
                    marginal_only_fail_count=marginal_counts[gname],
                    cohort_median=med,
                    cohort_iqr=q75 - q25,
                    best_observed=best_obs,
                    threshold_desc=thr_desc,
                    failure_regime=regime,
                    actionable_spec_advice=advice,
                )
            )
        bottlenecks.sort(key=lambda b: (-b.fail_rate, -b.marginal_only_fail_count, b.gate_name))

        # Recurring defect residues across cohort
        defect_counter: Counter[tuple[str, str]] = Counter()
        for rep in reports:
            seen_in_design: set[tuple[str, str]] = set()
            for d in rep.defects:
                for res_lbl in d.residues:
                    seen_in_design.add((res_lbl, d.defect_type))
            for key in seen_in_design:
                defect_counter[key] += 1

        recurring = [
            (res_lbl, dtype, cnt)
            for (res_lbl, dtype), cnt in defect_counter.most_common(15)
            if cnt >= 2 or n == 1
        ]

        # Metric Spearman correlation matrix (when cohort has >= 3 designs)
        corr_matrix: dict[str, dict[str, float]] = {}
        if n >= 3:
            for i_col, name_i in enumerate(obj_names):
                corr_matrix[name_i] = {}
                for j_col, name_j in enumerate(obj_names):
                    if i_col == j_col:
                        corr_matrix[name_i][name_j] = 1.0
                    elif np.std(mat[:, i_col]) > 1e-9 and np.std(mat[:, j_col]) > 1e-9:
                        r_val = float(spearmanr(mat[:, i_col], mat[:, j_col]).statistic)
                        corr_matrix[name_i][name_j] = round(r_val, 4) if np.isfinite(r_val) else 0.0
                    else:
                        corr_matrix[name_i][name_j] = 0.0

        pareto_cert: TheoremCertificate | None = None
        if len(obj_names) >= 2 and len(pareto_front) >= 2:
            o0, o1 = obj_names[0], obj_names[1]
            s0 = 1.0 if self.objectives[o0] == "min" else -1.0
            s1 = 1.0 if self.objectives[o1] == "min" else -1.0
            pts_2d: list[tuple[float, float]] = []
            for e in pareto_front:
                v0 = float(e.metrics.get(o0, 0.0)) * s0
                v1 = float(e.metrics.get(o1, 0.0)) * s1
                if np.isfinite(v0) and np.isfinite(v1):
                    pts_2d.append((round(v0, 4), round(v1, 4)))
            if len(pts_2d) >= 2:
                ref_x = round(max(p[0] for p in pts_2d) + 1.0, 4)
                ref_y = round(max(p[1] for p in pts_2d) + 1.0, 4)
                pareto_cert = certify_pareto_and_procrustes(
                    pareto_front_2d=pts_2d,
                    reference_point_2d=(ref_x, ref_y),
                )

        n_all_pass = sum(1 for r in reports if r.n_fail == 0)
        prov = capture_provenance(
            input_sha256=hash_payload([r.pose_name for r in reports]),
            parameters={
                "interface": str(self.interface) if self.interface else None,
                "n_designs": n,
                "objectives": {k: self.objectives[k] for k in obj_names},
            },
        )
        return CampaignReport(
            n_designs=n,
            n_all_pass=n_all_pass,
            objectives={k: self.objectives[k] for k in obj_names},
            entries=entries,
            pareto_front=pareto_front,
            bottlenecks=bottlenecks,
            recurring_defect_residues=recurring,
            metric_correlations=corr_matrix,
            regional_attributions=regional_attributions,
            failure_bucket_summary=bucket_summary,
            provenance=prov,
            pareto_certificate=pareto_cert,
        )

    def analyze_poses(self, poses: Sequence[Pose | PredictedComplex]) -> CampaignReport:
        """Diagnose a sequence of ``Pose`` or ``PredictedComplex`` candidates into a ``CampaignReport``."""
        if not poses:
            raise ValueError("CampaignAnalyzer.analyze_poses requires at least one Pose.")
        doctor = DesignDoctor(
            interface=self.interface,
            pack_separated=self.pack_separated,
            seed=self.seed,
        )
        reports = [doctor.diagnose(p) for p in poses]
        return self.analyze_reports(reports)
