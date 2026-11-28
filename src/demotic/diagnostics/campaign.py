"""Open-Box Multi-Design Campaign Intelligence & Exact NSGA-II Pareto Front Optimizer.

When evaluating a cohort of candidate protein/binder designs, ``CampaignAnalyzer``:
1. Computes exact NSGA-II non-dominated Pareto ranks and crowding distances across
   competing objectives (binding affinity, shape complementarity, packing,
   developability/SAP, clashscore, confidence) — avoiding arbitrary linear weights.
2. Quantifies gate kill rates AND marginal bottleneck counts (designs failing *only*
   one gate) so teams know the exact highest-leverage fix for their design campaign.
3. Aggregates recurring defect residues and recurring buried unsatisfied polar atoms
   across the entire cohort.
4. Computes feature–outcome Spearman correlations to reveal trade-offs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from demotic.core.pose import Pose
from demotic.diagnostics.diagnosis import DesignDoctor, DiagnosticReport

ObjectiveDirection = Literal["min", "max"]


@dataclass(frozen=True, slots=True)
class GateBottleneck:
    """Cohort-level failure statistics for a single biophysical gate."""

    gate_name: str
    category: str
    n_fail: int
    n_warn: int
    n_pass: int
    fail_rate: float
    marginal_only_fail_count: int  # designs that passed EVERY other gate and failed ONLY this one

    def to_dict(self) -> dict[str, object]:
        return {
            "gate_name": self.gate_name,
            "category": self.category,
            "n_fail": self.n_fail,
            "n_warn": self.n_warn,
            "n_pass": self.n_pass,
            "fail_rate": round(self.fail_rate, 4),
            "marginal_only_fail_count": self.marginal_only_fail_count,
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

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "pareto_rank": self.pareto_rank,
            "crowding_distance": (
                None if not np.isfinite(self.crowding_distance) else round(self.crowding_distance, 4)
            ),
            "overall_status": self.overall_status,
            "n_fail": self.n_fail,
            "failed_gates": list(self.failed_gates),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


@dataclass(frozen=True)
class CampaignReport:
    """Open-box cohort analytics, Pareto frontier, bottleneck attribution, and recurring defects."""

    n_designs: int
    n_all_pass: int
    objectives: dict[str, ObjectiveDirection]
    entries: list[CampaignEntry]  # sorted by (pareto_rank, -crowding_distance)
    pareto_front: list[CampaignEntry]
    bottlenecks: list[GateBottleneck]  # sorted by descending fail_rate
    recurring_defect_residues: list[tuple[str, str, int]]  # (residue, defect_type, count)
    metric_correlations: dict[str, dict[str, float]]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for e in self.entries:
            row: dict[str, object] = {
                "name": e.name,
                "pareto_rank": e.pareto_rank,
                "crowding_distance": e.crowding_distance,
                "status": e.overall_status,
                "n_fail": e.n_fail,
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
            "bottlenecks": [b.to_dict() for b in self.bottlenecks],
            "recurring_defect_residues": [
                {"residue": r, "defect_type": dt, "count": cnt}
                for r, dt, cnt in self.recurring_defect_residues
            ],
            "entries": [e.to_dict() for e in self.entries],
            "metric_correlations": self.metric_correlations,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Open-Box Campaign Report ({self.n_designs} designs)",
            "",
            f"- **Full Gate Pass:** `{self.n_all_pass}/{self.n_designs}`",
            f"- **Pareto-Optimal Frontier (Rank 1):** `{len(self.pareto_front)}` designs "
            f"(`{', '.join(e.name for e in self.pareto_front[:8])}`)",
            "",
            "## 1. Failure-Mode Bottlenecks (Why Designs Fail)",
            "",
            "| Gate | Category | Fail Rate | Fail / Warn / Pass | Sole-Blocker Count |",
            "| :--- | :--- | ---: | :--- | ---: |",
        ]
        for b in self.bottlenecks:
            lines.append(
                f"| `{b.gate_name}` | {b.category} | {100.0 * b.fail_rate:.1f}% | "
                f"{b.n_fail} / {b.n_warn} / {b.n_pass} | **{b.marginal_only_fail_count}** |"
            )

        if self.recurring_defect_residues:
            lines.extend(["", "## 2. Recurring Defect Residues Across Cohort", ""])
            for res, dt, cnt in self.recurring_defect_residues[:10]:
                pct = 100.0 * cnt / max(self.n_designs, 1)
                lines.append(f"- `{res}` (`{dt}`): present in **{cnt}/{self.n_designs}** designs ({pct:.0f}%)")

        lines.extend(["", "## 3. Pareto Frontier Candidates", ""])
        obj_cols = list(self.objectives.keys())
        header = "| Design | Rank | Status | " + " | ".join(obj_cols) + " |"
        sep = "| :--- | ---: | :--- | " + " | ".join(["---:"] * len(obj_cols)) + " |"
        lines.extend([header, sep])
        for e in self.pareto_front[:15]:
            vals = " | ".join(f"{e.metrics.get(c, float('nan')):.3f}" for c in obj_cols)
            lines.append(f"| `{e.name}` | {e.pareto_rank} | {e.overall_status} | {vals} |")
        return "\n".join(lines)


def compute_pareto_ranks_and_crowding(
    values: np.ndarray,
    directions: Sequence[ObjectiveDirection],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NSGA-II fast non-dominated sorting and crowding distance (Deb et al. 2002).

    Parameters
    ----------
    values:
        Matrix of shape ``(N, M)`` for ``N`` candidates and ``M`` objectives.
    directions:
        Sequence of length ``M`` with ``'min'`` or ``'max'``.

    Returns
    -------
    ``(ranks, crowding)`` where ``ranks`` are 1-based Pareto front indices
    (1 = Pareto optimal) and ``crowding`` are crowding distances (``inf`` for
    boundary solutions on each front).
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D objective matrix (N, M), got shape {arr.shape}.")
    n, m = arr.shape
    if len(directions) != m:
        raise ValueError(f"Expected {m} objective directions, got {len(directions)}.")
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)

    # Transform all objectives to minimization
    signs = np.array([1.0 if d == "min" else -1.0 for d in directions], dtype=np.float64)
    obj = arr * signs[None, :]

    # Standard NSGA-II dominance graph
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            le_all = bool(np.all(obj[i] <= obj[j]))
            lt_any = bool(np.any(obj[i] < obj[j]))
            if le_all and lt_any:
                dom_sets[i].append(j)
            elif bool(np.all(obj[j] <= obj[i])) and bool(np.any(obj[j] < obj[i])):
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

    # Crowding distance per Pareto front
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


class CampaignAnalyzer:
    """Multi-design cohort analyzer combining Glass-Box diagnostics with NSGA-II Pareto optimization."""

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
            m.update(
                {
                    "ipsae_min": cr.ipsae_min,
                    "ipsae_max": cr.ipsae_max,
                    "pdockq2": cr.pdockq2,
                    "ilis": cr.ilis,
                }
            )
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

        entries: list[CampaignEntry] = []
        for idx, (rep, m_dict) in enumerate(zip(reports, metrics_list, strict=True)):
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
                )
            )
        entries.sort(key=lambda e: (e.pareto_rank, -e.crowding_distance, e.n_fail))
        pareto_front = [e for e in entries if e.pareto_rank == 1]

        # Gate bottleneck statistics (including sole-blocker marginal counts!)
        gate_meta: dict[str, str] = {}
        gate_counts: dict[str, dict[str, int]] = {}
        marginal_counts: Counter[str] = Counter()

        for rep in reports:
            failed_names = [g.name for g in rep.gates if g.status == "fail"]
            if len(failed_names) == 1:
                marginal_counts[failed_names[0]] += 1
            for g in rep.gates:
                gate_meta[g.name] = g.category
                c = gate_counts.setdefault(g.name, {"fail": 0, "warn": 0, "pass": 0})
                c[g.status] += 1

        bottlenecks = [
            GateBottleneck(
                gate_name=gname,
                category=gate_meta[gname],
                n_fail=counts["fail"],
                n_warn=counts["warn"],
                n_pass=counts["pass"],
                fail_rate=counts["fail"] / n,
                marginal_only_fail_count=marginal_counts[gname],
            )
            for gname, counts in gate_counts.items()
        ]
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

        n_all_pass = sum(1 for r in reports if r.n_fail == 0)
        return CampaignReport(
            n_designs=n,
            n_all_pass=n_all_pass,
            objectives={k: self.objectives[k] for k in obj_names},
            entries=entries,
            pareto_front=pareto_front,
            bottlenecks=bottlenecks,
            recurring_defect_residues=recurring,
            metric_correlations=corr_matrix,
        )

    def analyze_poses(self, poses: Sequence[Pose]) -> CampaignReport:
        """Diagnose a sequence of ``Pose`` candidates and produce a ``CampaignReport``."""
        if not poses:
            raise ValueError("CampaignAnalyzer.analyze_poses requires at least one Pose.")
        doctor = DesignDoctor(
            interface=self.interface,
            pack_separated=self.pack_separated,
            seed=self.seed,
        )
        reports = [doctor.diagnose(p) for p in poses]
        return self.analyze_reports(reports)
