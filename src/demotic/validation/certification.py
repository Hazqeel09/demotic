"""Statistical judge certification (`validation.certify`): ROC-AUC, BEDROC, bootstrap CI, FPR calibration, and power gating.

Certifies whether a biophysical descriptor or neural confidence metric genuinely separates
positive controls (e.g., experimental co-crystals / wet-lab binders) from negative decoys
(including adversarial property-matched decoys from ``make_decoys``).

Key scientific safeguards beyond naive AUC:
1. Exact Mann-Whitney U ROC-AUC with stratified bootstrap 95% CI and permutation p-value.
2. Early recognition metrics: Average Precision (PR-AUC), exact discrete BEDROC (alpha=20.0,
   Truchon & Bayly 2007 JCIM), and Enrichment Factors (EF@5%, EF@10%, EF@20%).
3. Non-parametric effect sizes (Cliff's delta, Cohen's d) and target-FPR threshold calibration
   with exact Clopper-Pearson upper 95% confidence bound on true FPR.
4. Honest statistical power gating: returns ``verdict='underpowered'`` rather than rubber-stamping
   an anecdotal 2-sample AUC when sample size is below ``min_samples_per_class``.
5. Glass-Box per-decoy-kind breakdown exposing exact blind spots (e.g., passes vs rigid-body
   decoys but fails vs greasy hydrophobic decoys).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.stats import beta as beta_dist

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.calibration import ScoreCalibrator, fit_score_calibrator
from demotic.validation.decoy_generator import GeneratedDecoy

CertificationVerdict = Literal["certified", "rejected", "underpowered"]


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson (1 - alpha) upper bound on binomial rate k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def _exact_roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC assuming higher scores favor positives."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized exact pairwise comparison (handles ties with 0.5 weight)
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (len(pos) * len(neg)))


def _exact_pr_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Tie-invariant Average Precision (Davis & Goadrich / sklearn-exact grouped-tie precision-recall).

    Evaluates precision strictly at unique score thresholds so tied positives and negatives share
    their group precision — a constant dummy scorer achieves exact ``base_rate = n_pos / n_tot``,
    NEVER a fake ``1.0``.
    """
    n_pos = len(pos)
    n_tot = n_pos + len(neg)
    if n_pos == 0 or n_tot == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = labels[order]

    # Group identical score values together (standard sklearn average_precision_score semantics)
    tp_cum = 0.0
    n_cum = 0.0
    ap = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        group_tp = float(np.sum(sorted_y[i:j]))
        group_n = float(j - i)
        tp_cum += group_tp
        n_cum += group_n
        if group_tp > 0.0:
            precision_g = tp_cum / n_cum
            ap += precision_g * (group_tp / n_pos)
        i = j
    return float(ap)


def _exact_bedroc(pos: np.ndarray, neg: np.ndarray, *, alpha: float = 20.0) -> float:
    """Exact discrete BEDROC (Truchon & Bayly 2007 JCIM, Eq. 36) bounded strictly in [0, 1].

    Tie-safe via average ranks of tied scores.
    """
    n_pos = len(pos)
    n_neg = len(neg)
    n_tot = n_pos + n_neg
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    scores = np.concatenate([pos, neg])
    # Descending fractional ranks 1..N with midranks for exact ties
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n_tot, dtype=np.float64)
    sorted_s = scores[order]
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_ranks = ranks[:n_pos]
    s_obs = float(np.sum(np.exp(-alpha * pos_ranks / n_tot)))
    # Exact discrete upper & lower sums guarantee BEDROC in [0, 1] for any finite N
    s_max = float(np.sum(np.exp(-alpha * np.arange(1, n_pos + 1, dtype=np.float64) / n_tot)))
    s_min = float(
        np.sum(np.exp(-alpha * np.arange(n_neg + 1, n_tot + 1, dtype=np.float64) / n_tot))
    )
    denom = s_max - s_min
    if denom <= 1e-15:
        return 0.5
    return float(np.clip((s_obs - s_min) / denom, 0.0, 1.0))


def _expected_hits_top_k(pos: np.ndarray, neg: np.ndarray, k: int) -> float:
    """Tie-invariant expected number of positives in the top-``k`` ranked items (uniform tie-breaking)."""
    n_pos = len(pos)
    n_tot = n_pos + len(neg)
    if n_pos == 0 or n_tot == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), n_tot)
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = labels[order]

    rem = k_eff
    hits = 0.0
    i = 0
    while i < n_tot and rem > 0:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        g_size = j - i
        g_pos = float(np.sum(sorted_y[i:j]))
        if g_size <= rem:
            hits += g_pos
            rem -= g_size
        else:
            # Uniform random expectation over the straddling tie group
            hits += g_pos * (rem / g_size)
            rem = 0
        i = j
    return float(hits)


def _enrichment_factor(pos: np.ndarray, neg: np.ndarray, fraction: float) -> float:
    """Tie-invariant Enrichment Factor at top ``fraction`` of ranked pool (1.0 = random / constant scorer)."""
    n_pos = len(pos)
    n_tot = n_pos + len(neg)
    if n_pos == 0 or n_tot == 0:
        return float("nan")
    k = max(1, int(np.ceil(fraction * n_tot)))
    hits_top_k = _expected_hits_top_k(pos, neg, k)
    base_rate = n_pos / n_tot
    return float((hits_top_k / k) / base_rate)


def _cliffs_delta(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact non-parametric Cliff's delta in [-1, +1] (2*AUC - 1)."""
    return float(2.0 * _exact_roc_auc(pos, neg) - 1.0)


def _cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) < 2 or len(neg) < 2:
        std_all = float(np.std(np.concatenate([pos, neg]), ddof=0))
        if std_all <= 1e-12:
            return 0.0
        return float((np.mean(pos) - np.mean(neg)) / std_all)
    s1 = float(np.var(pos, ddof=1))
    s2 = float(np.var(neg, ddof=1))
    pooled = np.sqrt(((len(pos) - 1) * s1 + (len(neg) - 1) * s2) / (len(pos) + len(neg) - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(pos) - np.mean(neg)) / pooled)


def _calibrate_threshold_at_fpr(
    pos_oriented: np.ndarray,
    neg_oriented: np.ndarray,
    target_fpr: float,
    higher_is_better: bool,
) -> tuple[float, float, float]:
    """Find the most permissive threshold achieving empirical FPR <= ``target_fpr``.

    Returns ``(raw_threshold, empirical_fpr, empirical_tpr)``.
    """
    n_neg = len(neg_oriented)
    max_fp = int(np.floor(target_fpr * n_neg + 1e-12))
    sorted_neg = np.sort(neg_oriented)[::-1]  # highest (most positive-like) decoys first
    if max_fp <= 0:
        # Strict cutoff above the highest decoy
        oriented_thr = float(sorted_neg[0]) + 1e-9
    elif max_fp >= n_neg:
        oriented_thr = float(sorted_neg[-1]) - 1e-9
    else:
        # Allow at most max_fp decoys >= threshold -> place threshold strictly above sorted_neg[max_fp]
        oriented_thr = 0.5 * (float(sorted_neg[max_fp - 1]) + float(sorted_neg[max_fp]))
        if oriented_thr <= float(sorted_neg[max_fp]):
            oriented_thr = float(sorted_neg[max_fp]) + 1e-9

    emp_fpr = float(np.mean(neg_oriented >= oriented_thr))
    emp_tpr = float(np.mean(pos_oriented >= oriented_thr))
    raw_thr = oriented_thr if higher_is_better else -oriented_thr
    return raw_thr, emp_fpr, emp_tpr


def _youden_j_threshold(
    pos_oriented: np.ndarray,
    neg_oriented: np.ndarray,
    higher_is_better: bool,
) -> tuple[float, float]:
    """Find threshold maximizing Youden's J = TPR - FPR."""
    cands = np.unique(np.concatenate([pos_oriented, neg_oriented]))
    best_j = -2.0
    best_thr = float(cands[0])
    for t in cands:
        tpr = float(np.mean(pos_oriented >= t))
        fpr = float(np.mean(neg_oriented >= t))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_thr = float(t)
    raw_thr = best_thr if higher_is_better else -best_thr
    return raw_thr, best_j


@dataclass(frozen=True, slots=True)
class PerDecoyKindMetrics:
    """Separation metrics of a descriptor against a specific adversarial decoy class."""

    kind: str
    n_decoys: int
    auc: float
    bedroc_20: float
    cliffs_delta: float
    decoy_median: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "n_decoys": self.n_decoys,
            "auc": round(self.auc, 4),
            "bedroc_20": round(self.bedroc_20, 4),
            "cliffs_delta": round(self.cliffs_delta, 4),
            "decoy_median": round(self.decoy_median, 4),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class CertificationReport:
    """Publication-grade judge certification report with power gating, early recognition, and provenance."""

    descriptor_name: str
    verdict: CertificationVerdict
    verdict_reason: str
    n_controls: int
    n_decoys: int
    higher_is_better: bool
    direction_inferred: bool
    auc: float
    auc_ci95_low: float
    auc_ci95_high: float
    permutation_p_value: float
    pr_auc: float
    bedroc_20: float
    ef_5pct: float
    ef_10pct: float
    ef_20pct: float
    cliffs_delta: float
    cohens_d: float
    target_fpr: float
    threshold_at_target_fpr: float
    empirical_fpr_at_threshold: float
    fpr_upper_95_clopper_pearson: float
    tpr_at_target_fpr: float
    youden_j_threshold: float
    youden_j_score: float
    control_median: float
    control_iqr: float
    decoy_median: float
    decoy_iqr: float
    per_decoy_kind: dict[str, PerDecoyKindMetrics] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    calibrator: ScoreCalibrator | None = None
    provenance: ProvenanceStamp | None = None

    @property
    def passed(self) -> bool:
        return self.verdict == "certified"

    def predict_proba(
        self,
        scores: float | Sequence[float] | np.ndarray,
        *,
        prior_positive: float | None = None,
    ) -> float | np.ndarray:
        """Return calibrated ``P(positive | score)`` with optional Bayes prior shift."""
        if self.calibrator is None:
            raise RuntimeError("No ScoreCalibrator attached to this CertificationReport.")
        return self.calibrator.predict_proba(scores, prior_positive=prior_positive)

    def to_dict(self) -> dict[str, object]:
        return {
            "descriptor_name": self.descriptor_name,
            "verdict": self.verdict,
            "passed": self.passed,
            "verdict_reason": self.verdict_reason,
            "n_controls": self.n_controls,
            "n_decoys": self.n_decoys,
            "higher_is_better": self.higher_is_better,
            "direction_inferred": self.direction_inferred,
            "auc": round(self.auc, 4),
            "auc_ci95": [round(self.auc_ci95_low, 4), round(self.auc_ci95_high, 4)],
            "permutation_p_value": round(self.permutation_p_value, 6),
            "pr_auc": round(self.pr_auc, 4),
            "bedroc_20": round(self.bedroc_20, 4),
            "enrichment_factors": {
                "ef_5pct": round(self.ef_5pct, 3),
                "ef_10pct": round(self.ef_10pct, 3),
                "ef_20pct": round(self.ef_20pct, 3),
            },
            "cliffs_delta": round(self.cliffs_delta, 4),
            "cohens_d": round(self.cohens_d, 4),
            "calibration": {
                "target_fpr": self.target_fpr,
                "threshold_at_target_fpr": round(self.threshold_at_target_fpr, 6),
                "empirical_fpr": round(self.empirical_fpr_at_threshold, 4),
                "fpr_upper_95_clopper_pearson": round(self.fpr_upper_95_clopper_pearson, 4),
                "tpr_at_target_fpr": round(self.tpr_at_target_fpr, 4),
                "youden_j_threshold": round(self.youden_j_threshold, 6),
                "youden_j_score": round(self.youden_j_score, 4),
            },
            "distributions": {
                "control_median": round(self.control_median, 4),
                "control_iqr": round(self.control_iqr, 4),
                "decoy_median": round(self.decoy_median, 4),
                "decoy_iqr": round(self.decoy_iqr, 4),
            },
            "per_decoy_kind": {k: v.to_dict() for k, v in self.per_decoy_kind.items()},
            "calibrator": self.calibrator.to_dict() if self.calibrator else None,
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        op = ">=" if self.higher_is_better else "<="
        lines = [
            f"# Demotic Judge Certification: `{self.descriptor_name}`",
            "",
            f"**Verdict:** `{self.verdict.upper()}` — {self.verdict_reason}",
            f"- **Sample Sizes:** `{self.n_controls}` controls vs `{self.n_decoys}` decoys",
            f"- **ROC-AUC:** `{self.auc:.4f}` (95% bootstrap CI: `[{self.auc_ci95_low:.4f}, {self.auc_ci95_high:.4f}]`, permutation `p = {self.permutation_p_value:.4g}`)",
            f"- **Early Recognition:** `BEDROC(20) = {self.bedroc_20:.4f}`, `PR-AUC = {self.pr_auc:.4f}`, `EF@10% = {self.ef_10pct:.2f}x`",
            f"- **Effect Size:** `Cliff's delta = {self.cliffs_delta:+.3f}`, `Cohen's d = {self.cohens_d:+.3f}`",
            f"- **Calibrated Cutoff (target FPR <= {self.target_fpr:.0%}):** score `{op} {self.threshold_at_target_fpr:.4f}` "
            f"(TPR=`{self.tpr_at_target_fpr:.1%}`, empirical FPR=`{self.empirical_fpr_at_threshold:.1%}`, Clopper-Pearson 95% upper FPR=`{self.fpr_upper_95_clopper_pearson:.1%}`)",
            f"- **Distributions:** Controls median=`{self.control_median:.4f}` (IQR `{self.control_iqr:.4f}`) vs Decoys median=`{self.decoy_median:.4f}` (IQR `{self.decoy_iqr:.4f}`)",
        ]
        if self.per_decoy_kind:
            lines.extend(
                [
                    "",
                    "## Per-Decoy-Class Breakdown",
                    "",
                    "| Decoy Kind | N | AUC | BEDROC(20) | Cliff's d | Decoy Median | Status |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for m in self.per_decoy_kind.values():
                lines.append(
                    f"| `{m.kind}` | {m.n_decoys} | {m.auc:.3f} | {m.bedroc_20:.3f} | "
                    f"{m.cliffs_delta:+.3f} | {m.decoy_median:.3f} | "
                    f"{'**PASS**' if m.passed else '**FAIL**'} |"
                )
        if self.warnings:
            lines.extend(["", "## Statistical Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _extract_value(item: Any, descriptor: Callable[[Any], float] | None) -> float:
    if descriptor is None:
        return float(item)
    target = item.pose if isinstance(item, GeneratedDecoy) else item
    return float(descriptor(target))


def certify(
    descriptor: Callable[[Any], float] | None,
    controls: Sequence[Any] | np.ndarray,
    decoys: Sequence[Any] | np.ndarray,
    *,
    descriptor_name: str | None = None,
    target_fpr: float = 0.05,
    higher_is_better: bool | Literal["auto"] = "auto",
    min_auc: float = 0.75,
    min_ci_low: float = 0.55,
    max_p_value: float = 0.05,
    min_samples_per_class: int = 5,
    n_bootstrap: int = 2000,
    n_permutations: int = 2000,
    bedroc_alpha: float = 20.0,
    decoy_kinds: Sequence[str] | None = None,
    seed: int = 42,
    strict_clean_git: bool = False,
) -> CertificationReport:
    """Statistically certify whether a descriptor reliably separates positive controls from decoys.

    Parameters
    ----------
    descriptor:
        Callable mapping each control/decoy item (or ``GeneratedDecoy.pose``) to a float score.
        Pass ``None`` if ``controls`` and ``decoys`` are already numeric arrays of scores.
    controls:
        Positive control structures or scores (e.g., native co-crystals / confirmed wet-lab binders).
    decoys:
        Negative decoy structures (e.g., from ``make_decoys``) or scores.
    higher_is_better:
        ``True`` if larger scores indicate positives (e.g., Sc, ipSAE), ``False`` if lower scores
        indicate positives (e.g., dG_separated, clashscore), or ``'auto'`` to infer from medians
        (with an explicit audit warning).
    min_samples_per_class:
        Minimum number of controls AND decoys required for a ``'certified'`` verdict. Below this
        floor, returns ``'underpowered'`` to prevent false confidence on tiny cohorts (e.g., 2 controls).
    """
    if len(controls) == 0 or len(decoys) == 0:
        raise ValueError(
            f"certify() requires non-empty controls and decoys; got {len(controls)} controls, {len(decoys)} decoys."
        )
    if not (0.0 <= target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in [0, 1), got {target_fpr}.")
    if n_bootstrap < 1 or n_permutations < 1 or min_samples_per_class < 1:
        raise ValueError(
            f"n_bootstrap ({n_bootstrap}), n_permutations ({n_permutations}), and "
            f"min_samples_per_class ({min_samples_per_class}) must all be >= 1."
        )

    name = descriptor_name or (getattr(descriptor, "__name__", None) or "descriptor")
    raw_pos = np.array([_extract_value(x, descriptor) for x in controls], dtype=np.float64)
    raw_neg = np.array([_extract_value(x, descriptor) for x in decoys], dtype=np.float64)

    if not (np.all(np.isfinite(raw_pos)) and np.all(np.isfinite(raw_neg))):
        raise ValueError(
            f"Descriptor `{name}` returned NaN or Inf values on controls/decoys; "
            "fix or filter non-finite outputs before certification."
        )

    warnings: list[str] = []
    if higher_is_better == "auto":
        raw_auc_pos = _exact_roc_auc(raw_pos, raw_neg)
        inferred_higher = raw_auc_pos >= 0.5
        direction_inferred = True
        warnings.append(
            f"Score orientation was inferred automatically (`higher_is_better={inferred_higher}`); "
            "pass explicit `higher_is_better=True/False` for pre-registered certification."
        )
    else:
        inferred_higher = bool(higher_is_better)
        direction_inferred = False

    pos = raw_pos if inferred_higher else -raw_pos
    neg = raw_neg if inferred_higher else -raw_neg

    auc = _exact_roc_auc(pos, neg)
    pr_auc = _exact_pr_auc(pos, neg)
    bedroc = _exact_bedroc(pos, neg, alpha=bedroc_alpha)
    ef5 = _enrichment_factor(pos, neg, 0.05)
    ef10 = _enrichment_factor(pos, neg, 0.10)
    ef20 = _enrichment_factor(pos, neg, 0.20)
    cliffs = _cliffs_delta(pos, neg)
    cohens = _cohens_d(pos, neg)

    # Stratified BCa (Bias-Corrected and Accelerated, Efron 1987) bootstrap 95% CI on ROC-AUC
    from scipy.stats import norm as _scipy_norm

    rng = np.random.default_rng(seed)
    n_pos = len(pos)
    n_neg = len(neg)
    boot_aucs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        p_s = pos[rng.integers(0, n_pos, size=n_pos)]
        n_s = neg[rng.integers(0, n_neg, size=n_neg)]
        boot_aucs[b] = _exact_roc_auc(p_s, n_s)

    # BCa bias correction z0 and jackknife acceleration a_hat (falls back cleanly to percentile if degenerate)
    prop_less = float(np.mean(boot_aucs < auc)) + 0.5 * float(np.mean(boot_aucs == auc))
    if (
        1e-4 < prop_less < 1.0 - 1e-4
        and n_pos >= 2
        and n_neg >= 2
        and float(np.std(boot_aucs)) > 1e-12
    ):
        z0 = float(_scipy_norm.ppf(prop_less))
        # Stratified jackknife leave-one-out AUC values across positives and negatives
        jk_pos = np.array(
            [_exact_roc_auc(np.delete(pos, i), neg) for i in range(n_pos)], dtype=np.float64
        )
        jk_neg = np.array(
            [_exact_roc_auc(pos, np.delete(neg, j)) for j in range(n_neg)], dtype=np.float64
        )
        u_pos = float(np.mean(jk_pos)) - jk_pos
        u_neg = float(np.mean(jk_neg)) - jk_neg
        num = float(np.sum(u_pos**3)) / (n_pos**3) + float(np.sum(u_neg**3)) / (n_neg**3)
        den = (float(np.sum(u_pos**2)) / (n_pos**2) + float(np.sum(u_neg**2)) / (n_neg**2)) ** 1.5
        acc = (num / (6.0 * den)) if den > 1e-15 else 0.0
        z_lo = float(_scipy_norm.ppf(0.025))
        z_hi = float(_scipy_norm.ppf(0.975))
        d_lo = 1.0 - acc * (z0 + z_lo)
        d_hi = 1.0 - acc * (z0 + z_hi)
        if abs(d_lo) > 1e-9 and abs(d_hi) > 1e-9:
            q_lo = float(np.clip(_scipy_norm.cdf(z0 + (z0 + z_lo) / d_lo), 0.0, 1.0))
            q_hi = float(np.clip(_scipy_norm.cdf(z0 + (z0 + z_hi) / d_hi), 0.0, 1.0))
            ci_low, ci_high = (
                float(np.quantile(boot_aucs, q_lo)),
                float(np.quantile(boot_aucs, q_hi)),
            )
        else:
            ci_low, ci_high = (
                float(np.quantile(boot_aucs, 0.025)),
                float(np.quantile(boot_aucs, 0.975)),
            )
    else:
        ci_low, ci_high = (
            float(np.quantile(boot_aucs, 0.025)),
            float(np.quantile(boot_aucs, 0.975)),
        )

    # Permutation test for H0: AUC = 0.5 (two-sided when direction was inferred from data!)
    pooled = np.concatenate([pos, neg])
    n_tot = len(pooled)
    exceed = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n_tot)
        perm_auc = _exact_roc_auc(pooled[perm[:n_pos]], pooled[perm[n_pos:]])
        stat_p = max(perm_auc, 1.0 - perm_auc) if direction_inferred else perm_auc
        if stat_p >= auc - 1e-12:
            exceed += 1
    p_val = float((exceed + 1) / (n_permutations + 1))

    # Threshold calibration
    thr_fpr, emp_fpr, emp_tpr = _calibrate_threshold_at_fpr(pos, neg, target_fpr, inferred_higher)
    n_fp = int(np.sum(neg >= (thr_fpr if inferred_higher else -thr_fpr)))
    fpr_cp_upper = _clopper_pearson_upper(n_fp, n_neg, alpha=0.05)
    youden_thr, youden_j = _youden_j_threshold(pos, neg, inferred_higher)

    # Per-decoy-kind Glass-Box breakdown
    resolved_kinds: list[str] | None = None
    if decoy_kinds is not None:
        if len(decoy_kinds) != len(decoys):
            raise ValueError("decoy_kinds length must match len(decoys).")
        resolved_kinds = [str(k) for k in decoy_kinds]
    elif all(isinstance(d, GeneratedDecoy) for d in decoys):
        resolved_kinds = [d.kind for d in decoys]

    per_kind: dict[str, PerDecoyKindMetrics] = {}
    failed_kinds: list[str] = []
    if resolved_kinds is not None:
        for k in dict.fromkeys(resolved_kinds):
            mask = np.array([rk == k for rk in resolved_kinds], dtype=bool)
            neg_k = neg[mask]
            raw_neg_k = raw_neg[mask]
            auc_k = _exact_roc_auc(pos, neg_k)
            bedroc_k = _exact_bedroc(pos, neg_k, alpha=bedroc_alpha)
            cliffs_k = _cliffs_delta(pos, neg_k)
            passed_k = auc_k >= min_auc
            if not passed_k:
                failed_kinds.append(f"{k}(AUC={auc_k:.2f})")
            per_kind[k] = PerDecoyKindMetrics(
                kind=k,
                n_decoys=int(mask.sum()),
                auc=auc_k,
                bedroc_20=bedroc_k,
                cliffs_delta=cliffs_k,
                decoy_median=float(np.median(raw_neg_k)),
                passed=passed_k,
            )

    # Power & verdict gating (both sample-size floor AND exact Mann-Whitney permutation floor!)
    import math as _math

    exact_min_p = (
        min(1.0, 2.0 / _math.comb(n_pos + n_neg, n_pos))
        if direction_inferred
        else (1.0 / _math.comb(n_pos + n_neg, n_pos))
    )
    if n_pos < min_samples_per_class or n_neg < min_samples_per_class or exact_min_p > max_p_value:
        verdict: CertificationVerdict = "underpowered"
        if exact_min_p > max_p_value:
            reason = (
                f"Mathematically underpowered ({n_pos} controls, {n_neg} decoys): even perfect separation "
                f"has exact one-sided Mann-Whitney p={exact_min_p:.4f} > alpha={max_p_value:.3g}. "
                f"Observed AUC={auc:.3f} cannot be certified."
            )
        else:
            reason = (
                f"Underpowered sample size ({n_pos} controls, {n_neg} decoys; need >= {min_samples_per_class} each). "
                f"Observed AUC={auc:.3f} (CI [{ci_low:.3f}, {ci_high:.3f}]) cannot be certified reliably."
            )
        warnings.append(reason)
    elif auc < min_auc:
        verdict = "rejected"
        reason = f"ROC-AUC {auc:.3f} is below required floor {min_auc:.2f}."
    elif ci_low < min_ci_low:
        verdict = "rejected"
        reason = (
            f"ROC-AUC 95% CI lower bound {ci_low:.3f} falls below {min_ci_low:.2f} "
            "(insufficient separation reliability)."
        )
    elif p_val > max_p_value:
        verdict = "rejected"
        reason = f"Permutation p-value {p_val:.4g} exceeds alpha={max_p_value:.3g}."
    else:
        verdict = "certified"
        reason = (
            f"Certified: AUC={auc:.3f} (95% CI [{ci_low:.3f}, {ci_high:.3f}], p={p_val:.3g}), "
            f"BEDROC(20)={bedroc:.3f}, TPR={emp_tpr:.1%} at FPR<={target_fpr:.0%}."
        )
        if failed_kinds:
            warnings.append(
                f"Overall judge certified, but exhibits blind spots on specific decoy classes: {', '.join(failed_kinds)}."
            )

    if fpr_cp_upper > max(target_fpr * 3.0, 0.25):
        warnings.append(
            f"Small decoy pool (n={n_neg}): exact Clopper-Pearson 95% upper bound on true FPR is {fpr_cp_upper:.1%} "
            f"(increase decoys via `make_decoys` for tighter FPR calibration)."
        )

    c_q25, c_med, c_q75 = (float(x) for x in np.quantile(raw_pos, [0.25, 0.5, 0.75]))
    d_q25, d_med, d_q75 = (float(x) for x in np.quantile(raw_neg, [0.25, 0.5, 0.75]))

    prov = capture_provenance(
        input_sha256=hash_payload(
            {"pos": raw_pos.round(6).tolist(), "neg": raw_neg.round(6).tolist()}
        ),
        parameters={
            "descriptor_name": name,
            "target_fpr": target_fpr,
            "higher_is_better": inferred_higher,
            "min_auc": min_auc,
            "min_ci_low": min_ci_low,
            "min_samples_per_class": min_samples_per_class,
            "n_bootstrap": n_bootstrap,
            "n_permutations": n_permutations,
            "seed": seed,
        },
        strict_clean_git=strict_clean_git,
        device="cpu",
    )

    cal = fit_score_calibrator(raw_pos, raw_neg, higher_is_better=inferred_higher, method="platt")

    return CertificationReport(
        descriptor_name=name,
        verdict=verdict,
        verdict_reason=reason,
        n_controls=n_pos,
        n_decoys=n_neg,
        higher_is_better=inferred_higher,
        direction_inferred=direction_inferred,
        auc=auc,
        auc_ci95_low=ci_low,
        auc_ci95_high=ci_high,
        permutation_p_value=p_val,
        pr_auc=pr_auc,
        bedroc_20=bedroc,
        ef_5pct=ef5,
        ef_10pct=ef10,
        ef_20pct=ef20,
        cliffs_delta=cliffs,
        cohens_d=cohens,
        target_fpr=target_fpr,
        threshold_at_target_fpr=thr_fpr,
        empirical_fpr_at_threshold=emp_fpr,
        fpr_upper_95_clopper_pearson=fpr_cp_upper,
        tpr_at_target_fpr=emp_tpr,
        youden_j_threshold=youden_thr,
        youden_j_score=youden_j,
        control_median=c_med,
        control_iqr=c_q75 - c_q25,
        decoy_median=d_med,
        decoy_iqr=d_q75 - d_q25,
        per_decoy_kind=per_kind,
        warnings=warnings,
        calibrator=cal,
        provenance=prov,
    )


def compare_descriptors(
    descriptors: Mapping[str, Callable[[Any], float]],
    controls: Sequence[Any],
    decoys: Sequence[Any],
    **certify_kwargs: Any,
) -> list[CertificationReport]:
    """Certify and rank multiple competing descriptors on the exact same control/decoy benchmark."""
    reports = [
        certify(fn, controls, decoys, descriptor_name=name, **certify_kwargs)
        for name, fn in descriptors.items()
    ]
    reports.sort(key=lambda r: (r.passed, r.auc, r.bedroc_20), reverse=True)
    return reports
