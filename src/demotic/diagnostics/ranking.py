"""Certified-axis composite rank aggregation with Leave-One-Axis-Out stability & bootstrap rank CIs.

Solves three silent failure modes in macromolecular design shortlisting:
1. **Uncertified axis dilution**: automatically gates axes through ``CertificationReport``
   so uncertified / rejected metrics (AUC ~ 0.50) can NEVER dilute genuine discriminators.
2. **Missing-value corruption**: explicit policies (``'penalize_worst'``, ``'median_impute'``,
   ``'renormalize_available'``) instead of silently dropping candidates or propagating NaN.
3. **False precision of bare integer ranks**: propagates per-axis measurement noise
   ``sigma_within`` (from ``check_reproducibility`` or ensemble IQR) via parametric Monte Carlo
   bootstrap to compute **95% rank confidence intervals**, ``P(rank == 1)``, ``P(in top-K)``,
   the **indistinguishable top set**, and **Leave-One-Axis-Out (LOAO)** Spearman/Kendall stability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import kendalltau, spearmanr

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.certification import CertificationReport
from demotic.validation.metrics_registry import METRIC_REGISTRY

AxisDirection = Literal["min", "max"]
MissingPolicy = Literal["penalize_worst", "median_impute", "renormalize_available"]
NormMethod = Literal["rank_percentile", "robust_z"]


@dataclass(frozen=True)
class RankAxis:
    """Single scoring axis in a certified composite ranking."""

    name: str
    direction: AxisDirection
    weight: float = 1.0
    certification: CertificationReport | None = None
    noise_std: float = (
        0.0  # within-design scorer noise sigma (from check_reproducibility / ensemble)
    )

    def __post_init__(self) -> None:
        if self.direction not in ("max", "min"):
            raise ValueError(
                f"RankAxis({self.name!r}) direction must be strictly 'max' or 'min', got {self.direction!r}. "
                "Refusing to fall back silently to avoid inverting rankings."
            )
        if not math.isfinite(float(self.weight)) or float(self.weight) < 0.0:
            raise ValueError(
                f"RankAxis({self.name!r}) weight must be finite and >= 0, got {self.weight!r}."
            )
        if not math.isfinite(float(self.noise_std)) or float(self.noise_std) < 0.0:
            raise ValueError(
                f"RankAxis({self.name!r}) noise_std must be finite and >= 0, got {self.noise_std!r}."
            )

    @classmethod
    def from_registry(
        cls,
        name: str,
        *,
        weight: float = 1.0,
        certification: CertificationReport | None = None,
        noise_std: float = 0.0,
    ) -> RankAxis:
        """Construct a ``RankAxis`` using the physical orientation declared in ``METRIC_REGISTRY``."""
        spec = METRIC_REGISTRY.get(name)
        return cls(
            name=spec.name,
            direction="max" if spec.higher_is_better else "min",
            weight=weight,
            certification=certification,
            noise_std=noise_std,
        )


@dataclass(frozen=True, slots=True)
class LOAOAxisStability:
    """Sensitivity of the composite ranking when one axis is removed (Leave-One-Axis-Out)."""

    dropped_axis: str
    spearman_rho: float
    kendall_tau: float
    top_k_overlap: float
    top_1_preserved: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "dropped_axis": self.dropped_axis,
            "spearman_rho": round(self.spearman_rho, 4),
            "kendall_tau": round(self.kendall_tau, 4),
            "top_k_overlap": round(self.top_k_overlap, 4),
            "top_1_preserved": self.top_1_preserved,
        }


@dataclass(frozen=True)
class RankedCandidate:
    """Candidate design with composite score, point rank, bootstrap 95% rank CI, and top-K probabilities."""

    name: str
    point_rank: int
    composite_score: float
    rank_ci95_low: int
    rank_ci95_high: int
    prob_top_1: float
    prob_top_k: float
    n_missing_axes: int
    axis_contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "point_rank": self.point_rank,
            "composite_score": round(self.composite_score, 4),
            "rank_ci95": [self.rank_ci95_low, self.rank_ci95_high],
            "prob_top_1": round(self.prob_top_1, 4),
            "prob_top_k": round(self.prob_top_k, 4),
            "n_missing_axes": self.n_missing_axes,
            "axis_contributions": {k: round(v, 4) for k, v in self.axis_contributions.items()},
        }


@dataclass(frozen=True)
class CertifiedRankReport:
    """Complete certified-axis rank aggregation, bootstrap rank intervals, and LOAO stability audit."""

    n_candidates: int
    top_k: int
    active_axes: tuple[str, ...]
    excluded_axes: dict[str, str]  # axis_name -> exclusion reason
    normalization: NormMethod
    missing_policy: MissingPolicy
    rankings: list[RankedCandidate]
    indistinguishable_top_set: tuple[str, ...]
    loao_stability: list[LOAOAxisStability]
    most_influential_axis: str | None
    veto_role_warnings: list[str] = field(default_factory=list)
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_candidates": self.n_candidates,
            "top_k": self.top_k,
            "active_axes": list(self.active_axes),
            "excluded_axes": dict(self.excluded_axes),
            "normalization": self.normalization,
            "missing_policy": self.missing_policy,
            "indistinguishable_top_set": list(self.indistinguishable_top_set),
            "most_influential_axis": self.most_influential_axis,
            "loao_stability": [s.to_dict() for s in self.loao_stability],
            "rankings": [r.to_dict() for r in self.rankings],
            "veto_role_warnings": list(self.veto_role_warnings),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Certified-Axis Rank Aggregation ({self.n_candidates} candidates)",
            "",
            f"- **Active Axes:** `{', '.join(self.active_axes)}`",
            f"- **Indistinguishable Top Set (95% rank CI overlaps Rank 1):** `{', '.join(self.indistinguishable_top_set)}`",
        ]
        if self.excluded_axes:
            excl = "; ".join(f"`{k}` ({v})" for k, v in self.excluded_axes.items())
            lines.append(f"- **Excluded Uncertified Axes:** {excl}")
        if self.most_influential_axis:
            lines.append(f"- **Most Influential Axis (LOAO):** `{self.most_influential_axis}`")
        lines.extend(
            [
                "",
                f"| Rank | Design | Score | 95% Rank CI | P(Top-1) | P(Top-{self.top_k}) |",
                "| ---: | :--- | ---: | :--- | ---: | ---: |",
            ]
        )
        for r in self.rankings[:15]:
            lines.append(
                f"| {r.point_rank} | `{r.name}` | {r.composite_score:.4f} | "
                f"[{r.rank_ci95_low}, {r.rank_ci95_high}] | {r.prob_top_1:.1%} | {r.prob_top_k:.1%} |"
            )
        if self.loao_stability:
            lines.extend(
                [
                    "",
                    "## Leave-One-Axis-Out (LOAO) Stability",
                    "",
                    "| Dropped Axis | Spearman rho | Kendall tau | Top-K Overlap | Top-1 Kept? |",
                    "| :--- | ---: | ---: | ---: | :--- |",
                ]
            )
            for s in self.loao_stability:
                lines.append(
                    f"| `{s.dropped_axis}` | {s.spearman_rho:.3f} | {s.kendall_tau:.3f} | "
                    f"{s.top_k_overlap:.1%} | {'YES' if s.top_1_preserved else 'NO'} |"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _normalize_column(col: np.ndarray, direction: AxisDirection, norm: NormMethod) -> np.ndarray:
    """Orient (higher = better) and normalize finite entries of a single axis column."""
    oriented = col.copy() if direction == "max" else -col
    finite = np.isfinite(oriented)
    out = np.full_like(oriented, np.nan, dtype=np.float64)
    if not np.any(finite):
        return out

    vals = oriented[finite]
    if norm == "rank_percentile":
        n_v = len(vals)
        if n_v == 1:
            out[finite] = 0.5
        else:
            # Midranks for ties -> exact [0, 1] percentile
            order = np.argsort(vals, kind="mergesort")
            ranks = np.empty(n_v, dtype=np.float64)
            sv = vals[order]
            i = 0
            while i < n_v:
                j = i + 1
                while j < n_v and sv[j] == sv[i]:
                    j += 1
                ranks[order[i:j]] = 0.5 * (i + (j - 1)) / (n_v - 1)
                i = j
            out[finite] = ranks
    elif norm == "robust_z":
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        scale = 1.4826 * mad if mad > 1e-12 else float(np.std(vals))
        if scale <= 1e-12:
            out[finite] = 0.0
        else:
            out[finite] = (vals - med) / scale
    else:
        raise ValueError(f"Unknown normalization method {norm!r}.")
    return out


def _aggregate_matrix(
    raw_mat: np.ndarray,
    axes: Sequence[RankAxis],
    norm: NormMethod,
    missing_policy: MissingPolicy,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute composite scores (N,) and per-axis weighted contribution matrix (N, M)."""
    n, m = raw_mat.shape
    weights = np.array([max(0.0, float(a.weight)) for a in axes], dtype=np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        raise ValueError("Total axis weight must be > 0.")
    weights = weights / w_sum

    norm_mat = np.empty((n, m), dtype=np.float64)
    for j, ax in enumerate(axes):
        col = _normalize_column(raw_mat[:, j], ax.direction, norm)
        miss = ~np.isfinite(col)
        if np.any(miss):
            if np.all(miss):
                col[:] = 0.0
            elif missing_policy == "penalize_worst":
                worst = float(np.nanmin(col))
                col[miss] = worst - (0.05 if norm == "rank_percentile" else 0.5)
            elif missing_policy == "median_impute":
                col[miss] = float(np.nanmedian(col))
            elif missing_policy == "renormalize_available":
                pass  # leave NaN for per-row weight renormalization below
            else:
                raise ValueError(f"Unknown missing_policy {missing_policy!r}.")
        norm_mat[:, j] = col

    if missing_policy == "renormalize_available":
        scores = np.zeros(n, dtype=np.float64)
        contrib = np.zeros((n, m), dtype=np.float64)
        for i in range(n):
            avail = np.isfinite(norm_mat[i])
            if not np.any(avail):
                scores[i] = float("-inf")
            else:
                row_w = weights * avail
                row_w = row_w / float(np.sum(row_w))
                contrib[i, avail] = row_w[avail] * norm_mat[i, avail]
                scores[i] = float(np.sum(contrib[i, avail]))
        return scores, contrib

    contrib = norm_mat * weights[None, :]
    scores = np.sum(contrib, axis=1)
    return scores, contrib


def _scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert descending scores to 1-based tie-safe average midranks (1 = best; order-invariant)."""
    from scipy.stats import rankdata

    return np.asarray(rankdata(-scores, method="average"), dtype=np.float64)


def _tie_aware_topk_probs(scores: np.ndarray, k: int) -> np.ndarray:
    """Exact permutation-invariant top-k inclusion probabilities sharing credit equally across ties."""
    n = len(scores)
    probs = np.zeros(n, dtype=np.float64)
    k_eff = min(max(1, k), n)
    order = np.argsort(-scores, kind="mergesort")
    sv = scores[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sv[j] - sv[i]) <= 1e-12:
            j += 1
        # Positions [i, j) are tied; slots remaining in top-k are max(0, min(j, k_eff) - i)
        slots_in_k = max(0, min(j, k_eff) - i)
        if slots_in_k > 0:
            probs[order[i:j]] = float(slots_in_k) / float(j - i)
        i = j
    return probs


def aggregate_certified_ranks(
    candidates: Mapping[str, Mapping[str, float | None]],
    axes: Sequence[RankAxis],
    *,
    require_certified: bool = True,
    normalization: NormMethod = "rank_percentile",
    missing_policy: MissingPolicy = "penalize_worst",
    top_k: int = 5,
    n_bootstrap: int = 1000,
    per_candidate_noise: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 42,
    strict_clean_git: bool = False,
) -> CertifiedRankReport:
    """Aggregate multiple certified axes with LOAO stability and bootstrap rank confidence intervals.

    Parameters
    ----------
    candidates:
        Mapping ``design_name -> {axis_name: score_or_None}``.
    axes:
        Sequence of ``RankAxis`` definitions (with optional ``CertificationReport`` and ``noise_std``).
    require_certified:
        When ``True``, any axis whose attached ``certification`` has ``passed=False``
        (``'rejected'`` or ``'underpowered'``) is automatically excluded and logged.
    n_bootstrap:
        Number of Monte Carlo noise perturbations used to compute 95% rank CIs and
        ``P(rank == 1)`` / ``P(in top-K)``.
    """
    if not candidates:
        raise ValueError("aggregate_certified_ranks requires at least one candidate.")
    if not axes:
        raise ValueError("aggregate_certified_ranks requires at least one RankAxis.")

    active: list[RankAxis] = []
    excluded: dict[str, str] = {}
    veto_warnings: list[str] = []
    for ax in axes:
        if require_certified and ax.certification is not None and not ax.certification.passed:
            excluded[ax.name] = (
                f"verdict={ax.certification.verdict} (AUC={ax.certification.auc:.3f})"
            )
            continue
        try:
            reg_spec = METRIC_REGISTRY.get(ax.name)
            if reg_spec.role == "veto":
                veto_warnings.append(
                    f"Axis `{ax.name}` is declared `role='veto'` (tier={reg_spec.tier}): "
                    "prefer enforcing it as a hard veto in `select_diverse_shortlist` rather than a ranking axis."
                )
        except KeyError:
            pass
        active.append(ax)

    if not active:
        raise ValueError(
            f"All axes were excluded by certification gate: {excluded}. "
            "Certify at least one axis or pass `require_certified=False`."
        )

    names = list(candidates.keys())
    n = len(names)
    m = len(active)
    k_eff = min(max(1, top_k), n)

    raw_mat = np.full((n, m), np.nan, dtype=np.float64)
    noise_mat = np.zeros((n, m), dtype=np.float64)
    for i, cname in enumerate(names):
        row = candidates[cname]
        c_noise = per_candidate_noise.get(cname, {}) if per_candidate_noise else {}
        for j, ax in enumerate(active):
            val = row.get(ax.name)
            if val is not None and math.isfinite(float(val)):
                raw_mat[i, j] = float(val)
            sig = c_noise.get(ax.name, ax.noise_std)
            noise_mat[i, j] = max(0.0, float(sig))

    base_scores, contrib = _aggregate_matrix(raw_mat, active, normalization, missing_policy)
    base_ranks = _scores_to_ranks(base_scores)

    # Propagated input-noise rank confidence intervals (exact tie-aware probabilities when zero noise)
    has_noise = bool(np.any(noise_mat > 0.0))
    if has_noise and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot_ranks = np.empty((n_bootstrap, n), dtype=np.float64)
        boot_top1 = np.empty((n_bootstrap, n), dtype=np.float64)
        boot_topk = np.empty((n_bootstrap, n), dtype=np.float64)
        for b in range(n_bootstrap):
            pert = raw_mat + rng.normal(0.0, noise_mat)
            b_scores, _ = _aggregate_matrix(pert, active, normalization, missing_policy)
            boot_ranks[b] = _scores_to_ranks(b_scores)
            boot_top1[b] = _tie_aware_topk_probs(b_scores, 1)
            boot_topk[b] = _tie_aware_topk_probs(b_scores, k_eff)
        ci_low = np.quantile(boot_ranks, 0.025, axis=0)
        ci_high = np.quantile(boot_ranks, 0.975, axis=0)
        p_top1 = np.mean(boot_top1, axis=0)
        p_topk = np.mean(boot_topk, axis=0)
    else:
        # Exact tie-aware min/max rank span and fractional top-1 / top-k probabilities (order-invariant!)
        ci_low = np.empty(n, dtype=np.float64)
        ci_high = np.empty(n, dtype=np.float64)
        for i in range(n):
            n_strictly_better = int(np.sum(base_scores > base_scores[i] + 1e-12))
            n_tied = int(np.sum(np.abs(base_scores - base_scores[i]) <= 1e-12))
            ci_low[i] = float(n_strictly_better + 1)
            ci_high[i] = float(n_strictly_better + n_tied)
        p_top1 = _tie_aware_topk_probs(base_scores, 1)
        p_topk = _tie_aware_topk_probs(base_scores, k_eff)

    ranked_list: list[RankedCandidate] = []
    for i, cname in enumerate(names):
        n_miss = int(np.sum(~np.isfinite(raw_mat[i])))
        ax_contribs = {active[j].name: float(contrib[i, j]) for j in range(m)}
        ranked_list.append(
            RankedCandidate(
                name=cname,
                point_rank=int(math.floor(float(base_ranks[i]) + 1e-9)),
                composite_score=float(base_scores[i]),
                rank_ci95_low=int(math.floor(float(ci_low[i]) + 1e-9)),
                rank_ci95_high=int(math.ceil(float(ci_high[i]) - 1e-9)),
                prob_top_1=float(p_top1[i]),
                prob_top_k=float(p_topk[i]),
                n_missing_axes=n_miss,
                axis_contributions=ax_contribs,
            )
        )
    ranked_list.sort(key=lambda r: (r.point_rank, -r.composite_score, r.name))

    # Indistinguishable top set: every design whose 95% rank CI reaches Rank 1
    indist = tuple(r.name for r in ranked_list if r.rank_ci95_low <= 1)

    # Leave-One-Axis-Out (LOAO) stability
    loao: list[LOAOAxisStability] = []
    base_top_k_set = {r.name for r in ranked_list[:k_eff]}
    base_top_1 = ranked_list[0].name
    if m >= 2 and n >= 2:
        for drop_j, ax in enumerate(active):
            keep_cols = [j for j in range(m) if j != drop_j]
            sub_axes = [active[j] for j in keep_cols]
            sub_scores, _ = _aggregate_matrix(
                raw_mat[:, keep_cols], sub_axes, normalization, missing_policy
            )
            sub_ranks = _scores_to_ranks(sub_scores)
            rho = float(spearmanr(base_ranks, sub_ranks).statistic)
            tau = float(kendalltau(base_ranks, sub_ranks).statistic)
            rho = rho if math.isfinite(rho) else 1.0
            tau = tau if math.isfinite(tau) else 1.0
            sub_order = [names[i] for i in np.argsort(sub_ranks)]
            overlap = len(base_top_k_set & set(sub_order[:k_eff])) / k_eff
            loao.append(
                LOAOAxisStability(
                    dropped_axis=ax.name,
                    spearman_rho=rho,
                    kendall_tau=tau,
                    top_k_overlap=overlap,
                    top_1_preserved=(sub_order[0] == base_top_1),
                )
            )
        loao.sort(key=lambda s: (s.spearman_rho, s.top_k_overlap))
        most_infl = loao[0].dropped_axis
    else:
        most_infl = active[0].name if active else None

    prov = capture_provenance(
        input_sha256=hash_payload({"candidates": names, "axes": [a.name for a in active]}),
        parameters={
            "active_axes": [a.name for a in active],
            "excluded_axes": excluded,
            "normalization": normalization,
            "missing_policy": missing_policy,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        },
        strict_clean_git=strict_clean_git,
        device="cpu",
    )
    return CertifiedRankReport(
        n_candidates=n,
        top_k=k_eff,
        active_axes=tuple(a.name for a in active),
        excluded_axes=excluded,
        normalization=normalization,
        missing_policy=missing_policy,
        rankings=ranked_list,
        indistinguishable_top_set=indist,
        loao_stability=loao,
        most_influential_axis=most_infl,
        veto_role_warnings=veto_warnings,
        provenance=prov,
    )
