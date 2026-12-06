"""Calibrated Pre-Filter Cascade Ladder with Conformal Risk Control (Angelopoulos & Bates 2024).

Enables principled 2,000 -> 50 high-throughput design funnels:
- Orders cheap tiers first (e.g., clashscore / coarse SASA / fast score) and expensive tiers
  last (e.g., full InterfaceAnalyzer / OpenMM MM-GBSA / MD).
- Calibrates each tier's survival threshold using **exact finite-sample conformal order statistics**
  with Bonferroni FNR budget allocation across tiers so the cumulative cascade recall satisfies
  ``E[Recall_cascade] >= min_recall`` distribution-free — NEVER silently discarding true positives
  when calibration sets are small.
- Reports exact empirical recall, Clopper-Pearson lower 95% confidence bound on recall,
  per-tier rejection rates, measured per-tier wall-clock latency, and projected speedup factor.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.stats import beta as beta_dist

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import TheoremCertificate, certify_conformal_shift


def _clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson (1 - alpha) lower bound on recall k/n."""
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))


@dataclass(frozen=True)
class PrefilterTier:
    """Single stage in a cheap-to-expensive pre-filter cascade."""

    name: str
    scorer: Callable[[Any], float]
    higher_is_better: bool = True
    cost_hint_ms: float | None = None


@dataclass(frozen=True, slots=True)
class CalibratedTier:
    """Calibrated threshold, finite-sample FNR budget, and measured cost for one cascade tier."""

    name: str
    higher_is_better: bool
    threshold: float
    alpha_allocated: float
    empirical_tier_recall: float
    empirical_neg_rejection_rate: float
    mean_cost_ms: float
    conservative_pass_all: bool

    def passes(self, score: float) -> bool:
        if self.conservative_pass_all:
            return True
        if self.higher_is_better:
            return score >= self.threshold
        return score <= self.threshold

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "higher_is_better": self.higher_is_better,
            "threshold": None if not math.isfinite(self.threshold) else round(self.threshold, 6),
            "alpha_allocated": round(self.alpha_allocated, 5),
            "empirical_tier_recall": round(self.empirical_tier_recall, 4),
            "empirical_neg_rejection_rate": round(self.empirical_neg_rejection_rate, 4),
            "mean_cost_ms": round(self.mean_cost_ms, 3),
            "conservative_pass_all": self.conservative_pass_all,
        }


@dataclass(frozen=True)
class LadderCalibrationReport:
    """Measured recall guarantee, funnel compression, and projected speedup of a calibrated ladder."""

    target_recall: float
    n_calibration_positives: int
    n_calibration_negatives: int
    empirical_cascade_recall: float
    recall_lower_95_clopper_pearson: float
    overall_neg_rejection_rate: float
    funnel_survival_rate: float
    projected_speedup: float
    tiers: tuple[CalibratedTier, ...]
    warnings: list[str] = field(default_factory=list)
    provenance: ProvenanceStamp | None = None
    conformal_shift_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_recall": self.target_recall,
            "n_calibration_positives": self.n_calibration_positives,
            "n_calibration_negatives": self.n_calibration_negatives,
            "empirical_cascade_recall": round(self.empirical_cascade_recall, 4),
            "recall_lower_95_clopper_pearson": round(self.recall_lower_95_clopper_pearson, 4),
            "overall_neg_rejection_rate": round(self.overall_neg_rejection_rate, 4),
            "funnel_survival_rate": round(self.funnel_survival_rate, 4),
            "projected_speedup": round(self.projected_speedup, 3),
            "tiers": [t.to_dict() for t in self.tiers],
            "warnings": list(self.warnings),
            "conformal_shift_certificate": (
                self.conformal_shift_certificate.to_dict()
                if self.conformal_shift_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Conformal Pre-Filter Ladder Calibration",
            "",
            f"- **Target Cumulative Recall Floor:** `{self.target_recall:.1%}`",
            f"- **Empirical Cascade Recall:** `{self.empirical_cascade_recall:.1%}` "
            f"(Clopper-Pearson 95% lower bound: `{self.recall_lower_95_clopper_pearson:.1%}` on `n={self.n_calibration_positives}` positives)",
            f"- **Negative Rejection:** `{self.overall_neg_rejection_rate:.1%}` rejected (`n={self.n_calibration_negatives}` negatives; survival=`{self.funnel_survival_rate:.1%}`)",
            f"- **Projected Compute Speedup:** `{self.projected_speedup:.2f}x`",
            "",
            "| Tier | Cutoff | FNR Budget | Tier Recall | Neg Rejected | Latency (ms/item) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for t in self.tiers:
            op = ">=" if t.higher_is_better else "<="
            cut = "PASS ALL (underpowered)" if t.conservative_pass_all else f"{op} {t.threshold:.4f}"
            lines.append(
                f"| `{t.name}` | `{cut}` | {t.alpha_allocated:.4f} | "
                f"{t.empirical_tier_recall:.1%} | {t.empirical_neg_rejection_rate:.1%} | {t.mean_cost_ms:.2f} |"
            )
        if self.warnings:
            lines.extend(["", "## Calibration Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


@dataclass(frozen=True)
class LadderFilterResult:
    """Output of lazily running a calibrated ``PrefilterLadder`` over candidate designs."""

    survivors: list[Any]
    survivor_indices: list[int]
    n_input: int
    per_tier_input_counts: dict[str, int]
    per_tier_survivor_counts: dict[str, int]
    per_tier_elapsed_s: dict[str, float]
    scores_by_tier: dict[str, dict[int, float]]
    total_elapsed_s: float

    @property
    def compression_ratio(self) -> float:
        return len(self.survivors) / max(self.n_input, 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_input": self.n_input,
            "n_survivors": len(self.survivors),
            "survivor_indices": list(self.survivor_indices),
            "compression_ratio": round(self.compression_ratio, 4),
            "per_tier_input_counts": dict(self.per_tier_input_counts),
            "per_tier_survivor_counts": dict(self.per_tier_survivor_counts),
            "per_tier_elapsed_s": {k: round(v, 4) for k, v in self.per_tier_elapsed_s.items()},
            "total_elapsed_s": round(self.total_elapsed_s, 4),
        }


class PrefilterLadder:
    """Multi-tier cheap->expensive pre-filter cascade calibrated via Conformal Risk Control."""

    def __init__(self, tiers: Sequence[PrefilterTier]) -> None:
        if not tiers:
            raise ValueError("PrefilterLadder requires at least one PrefilterTier.")
        self.tiers: tuple[PrefilterTier, ...] = tuple(tiers)
        self.calibration: LadderCalibrationReport | None = None

    def calibrate(
        self,
        positives: Sequence[Any],
        negatives: Sequence[Any],
        *,
        min_recall: float = 0.95,
        budget_allocation: Literal["equal", "front_loaded"] = "equal",
        importance_weights: Sequence[float] | None = None,
        strict_clean_git: bool = False,
    ) -> LadderCalibrationReport:
        """Calibrate finite-sample recall-guaranteed thresholds for all tiers.

        Uses exact Conformal Risk Control order statistics (or Weighted Conformal Prediction
        under covariate shift when ``importance_weights`` are supplied): for tier ``t`` with FNR
        budget ``alpha_t`` (where ``sum_t alpha_t = 1 - min_recall``), computes the exact
        finite-sample quantile and attaches a Lean-4 ``conformal_shift_certificate``
        (``Formal/Stats/ConformalShift.lean``) auditing Kish ESS & trivial-set collapse.
        """
        if len(positives) == 0 or len(negatives) == 0:
            raise ValueError("calibrate() requires non-empty positives and negatives.")
        if not (0.0 < min_recall < 1.0):
            raise ValueError(f"min_recall must be in (0, 1), got {min_recall}.")

        n_pos = len(positives)
        n_neg = len(negatives)
        w_norm: np.ndarray | None = None
        p_test_inf: float = 0.0
        shift_cert: TheoremCertificate | None = None
        if importance_weights is not None:
            if len(importance_weights) != n_pos:
                raise ValueError(
                    f"importance_weights length ({len(importance_weights)}) must match positives ({n_pos})."
                )
            w_arr = np.asarray([float(w) for w in importance_weights], dtype=np.float64)
            if not bool(np.all(np.isfinite(w_arr))) or bool(np.any(w_arr <= 0.0)):
                raise ValueError("importance_weights must be strictly positive and finite.")
            w_max = float(np.max(w_arr))
            denom = float(np.sum(w_arr)) + w_max
            w_norm = w_arr / denom
            p_test_inf = w_max / denom
            # Pass exact Tibshirani (n + 1) calibration + test-point weights to ConformalShift.lean
            shift_cert = certify_conformal_shift(
                [float(w) for w in w_arr] + [w_max],
                alpha=1.0 - float(min_recall),
            )
        else:
            shift_cert = certify_conformal_shift(
                [1.0] * (n_pos + 1),
                alpha=1.0 - float(min_recall),
            )

        n_tiers = len(self.tiers)
        alpha_total = 1.0 - float(min_recall)
        if budget_allocation == "equal":
            alphas = [alpha_total / n_tiers] * n_tiers
        elif budget_allocation == "front_loaded":
            # Give earlier cheaper tiers slightly more FNR budget to prune aggressively
            weights = np.linspace(1.5, 0.5, n_tiers)
            weights = weights / np.sum(weights)
            alphas = [float(alpha_total * w) for w in weights]
        else:
            raise ValueError(f"Unknown budget_allocation {budget_allocation!r}.")

        pos_alive = np.ones(n_pos, dtype=bool)
        neg_alive = np.ones(n_neg, dtype=bool)

        cal_tiers: list[CalibratedTier] = []
        warnings: list[str] = []
        if shift_cert is not None and shift_cert.verdict in ("impossible", "refused"):
            warnings.append(f"Conformal shift alert ({shift_cert.verdict}): {shift_cert.summary}")
        tier_costs_ms: list[float] = []
        tier_neg_surv_rates: list[float] = []

        for tier, alpha_t in zip(self.tiers, alphas, strict=True):
            t0 = time.perf_counter()
            pos_raw = np.array([float(tier.scorer(x)) for x in positives], dtype=np.float64)
            neg_raw = np.array([float(tier.scorer(x)) for x in negatives], dtype=np.float64)
            if not bool(np.all(np.isfinite(pos_raw))) or not bool(np.all(np.isfinite(neg_raw))):
                raise ValueError(f"Tier {tier.name!r} produced non-finite (NaN/Inf) scores during calibration.")
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_pos + n_neg, 1)
            cost_ms = float(tier.cost_hint_ms) if tier.cost_hint_ms is not None else dt_ms
            tier_costs_ms.append(max(cost_ms, 1e-4))

            pos_ori = pos_raw if tier.higher_is_better else -pos_raw
            if w_norm is not None:
                # Exact Tibshirani (2019) weighted conformal (1 - alpha_t)-coverage cutoff:
                # test point carries p_test_inf = w_max / (sum(w) + w_max); pass-all if p_test_inf > alpha_t.
                order = np.argsort(pos_ori)
                if p_test_inf > alpha_t + 1e-12:
                    conservative = True
                    raw_thr = float("-inf") if tier.higher_is_better else float("inf")
                    warnings.append(
                        f"Tier `{tier.name}`: test-point weight p_inf={p_test_inf:.4f} > alpha={alpha_t:.4f} "
                        "(WCP triviality barrier); set to conservative pass-all."
                    )
                else:
                    conservative = False
                    # Find highest oriented cutoff such that weighted mass strictly below cutoff <= alpha_t - p_test_inf
                    budget = max(0.0, alpha_t - p_test_inf)
                    cum = 0.0
                    idx_sel = 0
                    for pos_k, orig_i in enumerate(order):
                        if cum + float(w_norm[orig_i]) <= budget + 1e-12:
                            cum += float(w_norm[orig_i])
                            idx_sel = min(pos_k + 1, n_pos - 1)
                        else:
                            break
                    ori_thr = float(pos_ori[order[idx_sel]])
                    raw_thr = ori_thr if tier.higher_is_better else -ori_thr
            else:
                sorted_pos_ori = np.sort(pos_ori)
                # Exact finite-sample Conformal Risk Control order statistic k = floor((n_pos + 1) * alpha_t)
                k = int(math.floor((n_pos + 1) * alpha_t + 1e-12))
                if k <= 0:
                    conservative = True
                    raw_thr = float("-inf") if tier.higher_is_better else float("inf")
                    warnings.append(
                        f"Tier `{tier.name}`: n_positives={n_pos} is too small for finite-sample "
                        f"FNR budget alpha={alpha_t:.4f} (need >= {int(math.ceil(1.0 / alpha_t)) - 1} positives). "
                        "Set to conservative pass-all to preserve the conformal recall guarantee."
                    )
                else:
                    conservative = False
                    # k is 1-based index into sorted_pos_ori: at most (k-1) positives strictly below threshold
                    idx = min(k - 1, n_pos - 1)
                    ori_thr = float(sorted_pos_ori[idx])
                    raw_thr = ori_thr if tier.higher_is_better else -ori_thr

            if conservative:
                p_pass = np.ones(n_pos, dtype=bool)
                n_pass = np.ones(n_neg, dtype=bool)
            elif tier.higher_is_better:
                p_pass = pos_raw >= raw_thr
                n_pass = neg_raw >= raw_thr
            else:
                p_pass = pos_raw <= raw_thr
                n_pass = neg_raw <= raw_thr

            # Track survival fraction among negatives entering this tier
            neg_entering = int(np.sum(neg_alive))
            tier_neg_surv_rates.append(neg_entering / max(n_neg, 1))
            pos_alive &= p_pass
            neg_alive &= n_pass

            cal_tiers.append(
                CalibratedTier(
                    name=tier.name,
                    higher_is_better=tier.higher_is_better,
                    threshold=raw_thr,
                    alpha_allocated=alpha_t,
                    empirical_tier_recall=float(np.mean(p_pass)),
                    empirical_neg_rejection_rate=float(1.0 - np.mean(n_pass)),
                    mean_cost_ms=cost_ms,
                    conservative_pass_all=conservative,
                )
            )

        n_pos_surv = int(np.sum(pos_alive))
        emp_recall = n_pos_surv / n_pos
        recall_lb = _clopper_pearson_lower(n_pos_surv, n_pos, alpha=0.05)
        warnings.append(
            "In-sample diagnostic note: `empirical_cascade_recall` and `recall_lower_95_clopper_pearson` "
            "are computed on the same positive set used to calibrate tier thresholds; evaluate on a separate "
            "held-out positive cohort for out-of-sample recall certification."
        )
        neg_surv_rate = float(np.mean(neg_alive))
        neg_rej_rate = 1.0 - neg_surv_rate

        # Projected speedup vs evaluating all tiers on every negative candidate
        full_cost = sum(tier_costs_ms)
        cascade_cost = sum(c * s for c, s in zip(tier_costs_ms, tier_neg_surv_rates, strict=True))
        speedup = full_cost / max(cascade_cost, 1e-9)

        prov = capture_provenance(
            input_sha256=hash_payload({"tiers": [t.name for t in self.tiers], "n_pos": n_pos, "n_neg": n_neg}),
            parameters={
                "min_recall": min_recall,
                "budget_allocation": budget_allocation,
                "tiers": [t.name for t in self.tiers],
            },
            strict_clean_git=strict_clean_git,
        )

        report = LadderCalibrationReport(
            target_recall=min_recall,
            n_calibration_positives=n_pos,
            n_calibration_negatives=n_neg,
            empirical_cascade_recall=emp_recall,
            recall_lower_95_clopper_pearson=recall_lb,
            overall_neg_rejection_rate=neg_rej_rate,
            funnel_survival_rate=neg_surv_rate,
            projected_speedup=speedup,
            tiers=tuple(cal_tiers),
            warnings=warnings,
            provenance=prov,
            conformal_shift_certificate=shift_cert,
        )
        self.calibration = report
        return report

    def filter(self, items: Sequence[Any]) -> LadderFilterResult:
        """Lazily apply calibrated tiers in order — expensive tiers only run on survivors."""
        if self.calibration is None:
            raise RuntimeError(
                "PrefilterLadder must be calibrated with `.calibrate(positives, negatives)` before calling `.filter()`."
            )
        t_start = time.perf_counter()
        active_indices = list(range(len(items)))
        in_counts: dict[str, int] = {}
        surv_counts: dict[str, int] = {}
        elapsed_by_tier: dict[str, float] = {}
        scores_by_tier: dict[str, dict[int, float]] = {}

        for tier, cal in zip(self.tiers, self.calibration.tiers, strict=True):
            in_counts[tier.name] = len(active_indices)
            t0 = time.perf_counter()
            tier_scores: dict[int, float] = {}
            next_active: list[int] = []
            for idx in active_indices:
                if cal.conservative_pass_all:
                    next_active.append(idx)
                    continue
                val = float(tier.scorer(items[idx]))
                tier_scores[idx] = val
                if cal.passes(val):
                    next_active.append(idx)
            elapsed_by_tier[tier.name] = time.perf_counter() - t0
            scores_by_tier[tier.name] = tier_scores
            active_indices = next_active
            surv_counts[tier.name] = len(active_indices)

        survivors = [items[i] for i in active_indices]
        return LadderFilterResult(
            survivors=survivors,
            survivor_indices=active_indices,
            n_input=len(items),
            per_tier_input_counts=in_counts,
            per_tier_survivor_counts=surv_counts,
            per_tier_elapsed_s=elapsed_by_tier,
            scores_by_tier=scores_by_tier,
            total_elapsed_s=time.perf_counter() - t_start,
        )
