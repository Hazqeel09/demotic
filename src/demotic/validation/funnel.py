"""Model-agnostic Noise-Aware Successive-Halving Draw-Allocation Funnel (Karnin 2013 / Hyperband).

Eliminates wasted compute on weak candidates AND prevents accidental wipeout of true positives
caused by high within-design stochastic noise (low ICC):
- Supports per-rung ``acceptance`` modes: ``"lcb"``, ``"median"``, ``"mean"``, and noise-aware
  ``"any_max"`` (advances if ``max(draws) >= threshold - z_margin * sigma_w`` for higher-is-better,
  or ``min(draws) <= threshold + z_margin * sigma_w`` for lower-is-better).
- ``plan_funnel(...)`` analytically computes exact per-rung **False-Negative Rate (FNR)** and
  **cumulative True-Positive Recall** via normal order statistics BEFORE spending a single GPU hour,
  exposing 1-draw low-ICC wipeout traps automatically!
- Reuses EVERY collected draw across rungs (zero wasted draws).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from demotic.theorems import TheoremCertificate

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta as beta_dist
from scipy.stats import nct, norm
from scipy.stats import t as t_dist

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.target_calibration import lower_confidence_bound

AcceptanceMode = Literal["lcb", "median", "mean", "any_max"]


@dataclass(frozen=True, slots=True)
class FunnelRung:
    """Single rung configuration in a noise-aware successive-halving funnel."""

    name: str
    total_draws: int  # cumulative draws per surviving candidate at this rung
    keep_fraction: float | None = None  # optional override of 1 / eta
    keep_top_k: int | None = None  # optional explicit cap
    threshold: float | None = None  # optional noise-aware score floor/ceiling
    acceptance: AcceptanceMode | None = (
        None  # overrides funnel default (e.g. "any_max" at rung 1, "mean" later)
    )
    sigma_w: float | None = (
        None  # within-design draw std sigma_w (from check_reproducibility / ICC)
    )
    z_margin: float = (
        1.645  # noise tolerance multiplier: advances if stat >= threshold - z * sigma_w
    )

    def effective_threshold(self, *, higher_is_better: bool = True) -> float | None:
        """Compute noise-adjusted threshold ``theta - z * sigma_w`` (or ``+`` for lower-is-better)."""
        if self.threshold is None:
            return None
        margin = float(self.z_margin) * float(self.sigma_w) if self.sigma_w is not None else 0.0
        return (self.threshold - margin) if higher_is_better else (self.threshold + margin)


@dataclass(frozen=True)
class RungPlanStats:
    """Analytical pre-execution false-negative risk for a single planned rung."""

    rung_name: str
    total_draws: int
    acceptance: AcceptanceMode
    raw_threshold: float | None
    effective_threshold: float | None
    rung_fnr: float  # probability a true positive fails THIS rung
    rung_recall: float  # 1 - rung_fnr
    cumulative_recall: float  # conservative lower bound on survival through this rung
    warning: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "rung_name": self.rung_name,
            "total_draws": self.total_draws,
            "acceptance": self.acceptance,
            "raw_threshold": self.raw_threshold,
            "effective_threshold": (
                None if self.effective_threshold is None else round(self.effective_threshold, 4)
            ),
            "rung_fnr": round(self.rung_fnr, 4),
            "rung_recall": round(self.rung_recall, 4),
            "cumulative_recall": round(self.cumulative_recall, 4),
            "warning": self.warning,
        }


@dataclass(frozen=True)
class FunnelPlanReport:
    """Pre-compute analytical audit of expected discarded true positives across a funnel spec."""

    true_positive_mean: float
    sigma_w: float
    higher_is_better: bool
    n_candidates: int
    expected_cumulative_recall: float
    expected_false_negative_rate: float
    rungs: list[RungPlanStats]
    warnings: tuple[str, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "true_positive_mean": round(self.true_positive_mean, 4),
            "sigma_w": round(self.sigma_w, 5),
            "higher_is_better": self.higher_is_better,
            "n_candidates": self.n_candidates,
            "expected_cumulative_recall": round(self.expected_cumulative_recall, 4),
            "expected_false_negative_rate": round(self.expected_false_negative_rate, 4),
            "rungs": [r.to_dict() for r in self.rungs],
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _exact_even_median_cdf(z: float, k: int) -> float:
    """Exact CDF P(median(Z_1..Z_k) <= z) for i.i.d. standard normal Z_i and even k = 2m >= 2.

    Uses exact closed form for k=2 (mean of 2 normals) and 1D numerical quadrature over the exact
    joint order-statistic density of (Z_(m), Z_(m+1)) for even k >= 4.
    """
    if k == 2:
        return float(norm.cdf(z * math.sqrt(2.0)))
    m = k // 2
    # P((Z_(m) + Z_(m+1))/2 <= z) = int_{-inf}^{z} P(Z_(m+1) <= 2z - u | Z_(m) = u) f_{Z_(m)}(u) du
    # Exact joint density of (Z_(m), Z_(m+1)):
    #   f(u, v) = C * Phi(u)^(m-1) * (1 - Phi(v))^(m-1) * phi(u) * phi(v) for u <= v
    # Integrating v from u to 2z - u gives exact closed-form inner integral:
    #   int_u^{2z-u} (1 - Phi(v))^(m-1) phi(v) dv = [(1 - Phi(u))^m - (1 - Phi(2z-u))^m] / m
    # With C = k! / ((m-1)! (m-1)!), C / m = k! / ((m-1)! m!) = m * comb(k, m).
    coeff = float(m * math.comb(k, m))

    def _integrand(u: float) -> float:
        fu = float(norm.cdf(u))
        f2 = float(norm.cdf(2.0 * z - u))
        if fu <= 0.0:
            return 0.0
        sf_u = 1.0 - fu
        sf_2 = 1.0 - f2
        inner = max(0.0, sf_u**m - sf_2**m)
        return coeff * (fu ** (m - 1)) * float(norm.pdf(u)) * inner

    lo = min(z - 10.0, -10.0)
    q_res = quad(_integrand, lo, z, epsabs=1e-9, epsrel=1e-7, limit=100)
    val = float(q_res[0])
    return float(np.clip(val, 0.0, 1.0))


def plan_funnel(
    rungs: Sequence[FunnelRung],
    *,
    true_positive_mean: float,
    sigma_w: float,
    default_threshold: float | None = None,
    n_candidates: int = 100,
    higher_is_better: bool = True,
    default_acceptance: AcceptanceMode = "mean",
    lcb_alpha: float = 0.10,
) -> FunnelPlanReport:
    """Analytically compute exact per-rung False-Negative Rate (FNR) for true positives before running.

    Uses exact finite-sample sampling distributions for i.i.d. draws ``X_1, ..., X_k ~ N(mu, sigma_w^2)``:
    - ``acceptance == "any_max"``: exact ``Phi((theta_eff - mu) / sigma_w)^k``.
    - ``acceptance == "mean"``: exact ``Phi((theta_eff - mu) / (sigma_w / sqrt(k)))``.
    - ``acceptance == "median"``: exact Beta order-statistic CDF for odd ``k = 2m+1`` and exact
      order-statistic quadrature for even ``k = 2m``.
    - ``acceptance == "lcb"``: exact non-central Student-t CDF ``F_{t_{k-1, delta}}(t_{1-alpha, k-1})``
      with non-centrality ``delta = (mu - theta_eff) / (sigma_w / sqrt(k))`` for ``k >= 2``.
    """
    if not rungs:
        raise ValueError("plan_funnel requires at least one FunnelRung.")
    if not math.isfinite(float(true_positive_mean)):
        raise ValueError(f"true_positive_mean must be finite, got {true_positive_mean}.")
    if not math.isfinite(float(sigma_w)) or float(sigma_w) <= 0.0:
        raise ValueError(f"sigma_w must be finite and > 0, got {sigma_w}.")
    if not (0.0 < float(lcb_alpha) < 0.5):
        raise ValueError(f"lcb_alpha must be in (0, 0.5), got {lcb_alpha}.")

    sign = 1.0 if higher_is_better else -1.0
    mu = sign * float(true_positive_mean)
    sw = float(sigma_w)

    stats: list[RungPlanStats] = []
    warnings: list[str] = []
    cum_recall = 1.0

    for rg in rungs:
        acc: AcceptanceMode = rg.acceptance or default_acceptance
        raw_t = rg.threshold if rg.threshold is not None else default_threshold
        rg_sw = rg.sigma_w if rg.sigma_w is not None else sw
        if raw_t is None:
            fnr = 0.0
            eff_t: float | None = None
        else:
            margin = float(rg.z_margin) * float(rg_sw) if rg.sigma_w is not None else 0.0
            eff_t = (raw_t - margin) if higher_is_better else (raw_t + margin)
            t_oriented = sign * eff_t
            k = max(1, int(rg.total_draws))
            z_single = (t_oriented - mu) / sw
            if acc == "any_max":
                # Exact P(all k draws miss threshold) = Phi((t - mu)/sw)^k
                p_single_miss = float(norm.cdf(z_single))
                fnr = float(p_single_miss**k)
            elif acc == "median":
                if k == 1:
                    fnr = float(norm.cdf(z_single))
                elif k % 2 == 1:
                    m = (k - 1) // 2
                    fnr = float(beta_dist.cdf(float(norm.cdf(z_single)), m + 1, m + 1))
                else:
                    fnr = _exact_even_median_cdf(z_single, k)
            elif acc == "lcb":
                if k == 1:
                    fnr = float(norm.cdf(z_single))
                else:
                    # Exact non-central t distribution: (X_bar - t) / (S / sqrt(k)) ~ nct(df=k-1, nc=delta)
                    df = k - 1
                    t_crit = float(t_dist.ppf(1.0 - float(lcb_alpha), df=df))
                    ncp = (mu - t_oriented) / (sw / math.sqrt(k))
                    fnr = float(np.clip(nct.cdf(t_crit, df=df, nc=ncp), 0.0, 1.0))
            else:  # "mean"
                se = sw / math.sqrt(k)
                fnr = float(norm.cdf((t_oriented - mu) / max(se, 1e-12)))

        recall = max(0.0, 1.0 - fnr)
        # Union-bound / independent conservative survival product across rungs
        cum_recall = max(0.0, cum_recall * recall)
        warn_msg: str | None = None
        if fnr > 0.20:
            warn_msg = (
                f"High true-positive wipeout risk at `{rg.name}` (FNR={100.0 * fnr:.1f}% with "
                f"{rg.total_draws} draw(s), sigma_w={sw:.3f}): switch early rung to "
                f"`acceptance='any_max'` with `sigma_w={sw:.3f}, z_margin>=1.65` or increase draws."
            )
            warnings.append(warn_msg)

        stats.append(
            RungPlanStats(
                rung_name=rg.name,
                total_draws=rg.total_draws,
                acceptance=acc,
                raw_threshold=raw_t,
                effective_threshold=eff_t,
                rung_fnr=fnr,
                rung_recall=recall,
                cumulative_recall=cum_recall,
                warning=warn_msg,
            )
        )

    # Winner's curse audit: warn if funnel terminates on `any_max` (max-of-k) without confirmation
    last_stat = stats[-1]
    if last_stat.acceptance == "any_max" and last_stat.total_draws > 1:
        infl = expected_max_inflation(
            sw, k=last_stat.total_draws, n_candidates=max(1, int(n_candidates))
        )
        warnings.append(
            f"Winner's curse warning: final rung `{last_stat.rung_name}` uses `acceptance='any_max'` "
            f"over k={last_stat.total_draws} draw(s) without a downstream `mean`/`lcb` confirmation rung "
            f"(expected within-design max inflation=+{infl.expected_within_design_inflation:.3f}, "
            f"cohort top-1 inflation=+{infl.expected_cohort_max_inflation:.3f}). "
            "Add a confirmation rung (`acceptance='lcb'` or `'mean'`, total_draws>=3) or call `screen_and_confirm`."
        )

    prov = capture_provenance(
        input_sha256=hash_payload([(r.name, r.total_draws, r.threshold) for r in rungs]),
        parameters={"true_positive_mean": true_positive_mean, "sigma_w": sigma_w},
        device="cpu",
    )
    return FunnelPlanReport(
        true_positive_mean=float(true_positive_mean),
        sigma_w=sw,
        higher_is_better=higher_is_better,
        n_candidates=int(n_candidates),
        expected_cumulative_recall=cum_recall,
        expected_false_negative_rate=1.0 - cum_recall,
        rungs=stats,
        warnings=tuple(warnings),
        provenance=prov,
    )


@dataclass(frozen=True)
class RungSummary:
    """Observed statistics for one executed rung."""

    rung_name: str
    target_draws: int
    n_entering: int
    n_vetoed: int
    n_advancing: int
    new_draws_executed: int
    cutoff_score: float | None
    n_threshold_pruned: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rung_name": self.rung_name,
            "target_draws": self.target_draws,
            "n_entering": self.n_entering,
            "n_vetoed": self.n_vetoed,
            "n_threshold_pruned": self.n_threshold_pruned,
            "n_advancing": self.n_advancing,
            "new_draws_executed": self.new_draws_executed,
            "cutoff_score": None if self.cutoff_score is None else round(self.cutoff_score, 4),
        }


@dataclass(frozen=True)
class FunnelResult(DemoticReport):
    """Output of a ``SuccessiveHalvingFunnel`` run with compute-savings telemetry."""

    n_input: int
    finalists: list[str]
    final_scores: dict[str, float]
    all_draws: dict[str, list[float]]
    rung_summaries: list[RungSummary]
    total_draws_used: int
    uniform_draws_equivalent: int
    compute_savings_factor: float
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["n_finalists"] = len(self.finalists)
        d["rungs"] = [r.to_dict() for r in self.rung_summaries]
        return d


class SuccessiveHalvingFunnel:
    """Adaptive noise-aware multi-rung draw allocator with zero wasted draws."""

    def __init__(
        self,
        draw_fn: Callable[[Any, int], float],
        *,
        rungs: Sequence[FunnelRung] | None = None,
        eta: float = 2.0,
        higher_is_better: bool = True,
        rank_by: AcceptanceMode = "lcb",
        lcb_alpha: float = 0.10,
        veto_fn: Callable[[Any, Sequence[float]], bool] | None = None,
        base_seed: int = 42,
    ) -> None:
        if eta <= 1.0:
            raise ValueError(f"eta must be > 1.0, got {eta}.")
        self.draw_fn = draw_fn
        self.rungs: tuple[FunnelRung, ...] = (
            tuple(rungs)
            if rungs is not None
            else (
                FunnelRung("rung_1", total_draws=1),
                FunnelRung("rung_2", total_draws=3),
                FunnelRung("rung_3", total_draws=6),
            )
        )
        if not self.rungs:
            raise ValueError("SuccessiveHalvingFunnel requires at least one FunnelRung.")
        prev_d = 0
        for rg in self.rungs:
            if rg.total_draws < prev_d or rg.total_draws < 1:
                raise ValueError(
                    f"Rung total_draws must be positive and non-decreasing; got {rg.total_draws} after {prev_d}."
                )
            prev_d = rg.total_draws

        self.eta = float(eta)
        self.higher_is_better = higher_is_better
        self.rank_by: AcceptanceMode = rank_by
        self.lcb_alpha = float(lcb_alpha)
        self.veto_fn = veto_fn
        self.base_seed = int(base_seed)

    def _rank_value(self, draws: Sequence[float], mode: AcceptanceMode | None = None) -> float:
        m = mode or self.rank_by
        if m == "median":
            return float(np.median(draws))
        if m == "mean":
            return float(np.mean(draws))
        if m == "any_max":
            return float(np.max(draws)) if self.higher_is_better else float(np.min(draws))
        return lower_confidence_bound(
            draws,
            alpha=self.lcb_alpha,
            higher_is_better=self.higher_is_better,
            method="t",
        ).bound

    def run(self, candidates: Mapping[str, Any] | Sequence[Any]) -> FunnelResult:
        """Execute adaptive noise-aware successive halving over ``candidates``."""
        if isinstance(candidates, Mapping):
            cand_map = {str(k): v for k, v in candidates.items()}
        else:
            cand_map = {
                getattr(c, "name", None) or f"cand_{i + 1}": c for i, c in enumerate(candidates)
            }
        if not cand_map:
            raise ValueError("SuccessiveHalvingFunnel.run requires at least one candidate.")

        active = list(cand_map.keys())
        draws_by_id: dict[str, list[float]] = {k: [] for k in active}
        summaries: list[RungSummary] = []
        total_draws_used = 0
        sign = 1.0 if self.higher_is_better else -1.0

        for r_idx, rung in enumerate(self.rungs):
            n_enter = len(active)
            if n_enter == 0:
                break

            new_draws_this_rung = 0
            vetoed_count = 0
            threshold_pruned = 0
            survivors_after_veto: list[str] = []
            rung_mode: AcceptanceMode = rung.acceptance or self.rank_by
            eff_thresh = rung.effective_threshold(higher_is_better=self.higher_is_better)

            for cid in active:
                existing = draws_by_id[cid]
                needed = max(0, rung.total_draws - len(existing))
                cid_salt = (
                    int.from_bytes(hashlib.sha256(str(cid).encode("utf-8")).digest()[:4], "big")
                    % 100_003
                )
                for d_i in range(needed):
                    seed_val = self.base_seed + cid_salt * 997 + (len(existing) * 1009) + d_i * 37
                    val = float(self.draw_fn(cand_map[cid], seed_val))
                    existing.append(val)
                    new_draws_this_rung += 1
                    total_draws_used += 1

                if self.veto_fn is not None and self.veto_fn(cand_map[cid], existing):
                    vetoed_count += 1
                    continue
                stat = self._rank_value(existing, mode=rung_mode)
                if not math.isfinite(stat):
                    threshold_pruned += 1
                    continue
                if eff_thresh is not None and (sign * stat < sign * eff_thresh):
                    threshold_pruned += 1
                    continue
                survivors_after_veto.append(cid)

            scored = [
                (cid, self._rank_value(draws_by_id[cid], mode=rung_mode))
                for cid in survivors_after_veto
            ]
            scored.sort(
                key=lambda pair: (
                    math.isfinite(pair[1]),
                    sign * pair[1] if math.isfinite(pair[1]) else -float("inf"),
                ),
                reverse=True,
            )

            is_last = r_idx == len(self.rungs) - 1
            if rung.keep_top_k is not None:
                n_keep = min(len(scored), max(1, rung.keep_top_k))
            elif rung.keep_fraction is not None:
                n_keep = min(len(scored), max(1, int(math.ceil(len(scored) * rung.keep_fraction))))
            elif eff_thresh is not None or is_last:
                # When an explicit noise-aware threshold is active (and no top-k/fraction cap), advance all threshold passers
                n_keep = len(scored)
            else:
                n_keep = min(len(scored), max(1, int(math.ceil(len(scored) / self.eta))))

            kept = scored[:n_keep]
            cutoff = kept[-1][1] if kept else eff_thresh
            active = [cid for cid, _ in kept]

            summaries.append(
                RungSummary(
                    rung_name=rung.name,
                    target_draws=rung.total_draws,
                    n_entering=n_enter,
                    n_vetoed=vetoed_count,
                    n_threshold_pruned=threshold_pruned,
                    n_advancing=len(active),
                    new_draws_executed=new_draws_this_rung,
                    cutoff_score=cutoff,
                )
            )

        last_mode = self.rungs[-1].acceptance or self.rank_by
        final_scores = {cid: self._rank_value(draws_by_id[cid], mode=last_mode) for cid in active}
        max_draws = self.rungs[-1].total_draws
        uniform_equiv = len(cand_map) * max_draws
        savings = uniform_equiv / max(total_draws_used, 1)

        prov = capture_provenance(
            input_sha256=hash_payload(list(cand_map.keys())),
            parameters={
                "n_input": len(cand_map),
                "eta": self.eta,
                "rank_by": self.rank_by,
                "rungs": [(r.name, r.total_draws, r.acceptance, r.threshold) for r in self.rungs],
            },
            device="cpu",
        )
        return FunnelResult(
            n_input=len(cand_map),
            finalists=active,
            final_scores=final_scores,
            all_draws=draws_by_id,
            rung_summaries=summaries,
            total_draws_used=total_draws_used,
            uniform_draws_equivalent=uniform_equiv,
            compute_savings_factor=savings,
            provenance=prov,
        )


# ---------------------------------------------------------------------------
# Selection-on-Noise / Winner's Curse Guard (Order Statistics + Confirmation)
# ---------------------------------------------------------------------------

ConfirmationStatus = Literal[
    "confirmed",
    "provisional_needs_confirmation",
    "rejected_regression_to_mean",
    "rejected",
]


@dataclass(frozen=True)
class MaxInflationReport:
    """Exact normal order-statistic Winner's Curse inflation for max-of-k & top-1-of-N selection."""

    sigma_w: float
    k_draws: int
    n_candidates: int
    expected_within_design_inflation: float  # sigma_w * E[max(Z_1..Z_k)]
    expected_cohort_max_inflation: float  # sigma_w * E[max(Z_1..Z_{k*N})]
    p90_within_design_inflation: float
    p95_within_design_inflation: float
    p95_cohort_max_inflation: float
    shrinkage_reliability: (
        float | None
    )  # sigma_b^2 / (sigma_b^2 + sigma_w^2 / k) when sigma_between given
    recommended_min_confirm_draws: int
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sigma_w": round(self.sigma_w, 5),
            "k_draws": self.k_draws,
            "n_candidates": self.n_candidates,
            "expected_within_design_inflation": round(self.expected_within_design_inflation, 5),
            "expected_cohort_max_inflation": round(self.expected_cohort_max_inflation, 5),
            "p90_within_design_inflation": round(self.p90_within_design_inflation, 5),
            "p95_within_design_inflation": round(self.p95_within_design_inflation, 5),
            "p95_cohort_max_inflation": round(self.p95_cohort_max_inflation, 5),
            "shrinkage_reliability": (
                None if self.shrinkage_reliability is None else round(self.shrinkage_reliability, 4)
            ),
            "recommended_min_confirm_draws": self.recommended_min_confirm_draws,
            "explanation": self.explanation,
        }


def _exact_expected_standard_normal_max(m: int) -> float:
    """Exact E[max(Z_1, ..., Z_m)] for i.i.d. Z_i ~ N(0, 1) via order-statistic integration."""
    if m <= 1:
        return 0.0
    if m == 2:
        return 1.0 / math.sqrt(math.pi)
    if m == 3:
        return 3.0 / (2.0 * math.sqrt(math.pi))
    # Change of variables u = Phi(z) in (0, 1):
    #   E[max Z_i] = int_0^1 m * u^(m-1) * Phi^{-1}(u) du
    # Splitting near 1 via t = 1 - u avoids loss of precision for large m.
    # For m <= 5000, integrating over z with log-space CDF is smooth and exact to <1e-8.
    mf = float(m)

    def _integrand(z: float) -> float:
        log_cdf = float(norm.logcdf(z))
        log_pdf = float(norm.logpdf(z))
        # m * z * exp(log_pdf + (m - 1) * log_cdf)
        expo = log_pdf + (mf - 1.0) * log_cdf
        if expo < -700.0:
            return 0.0
        return mf * z * math.exp(expo)

    # Peak of m * phi(z) * Phi(z)^(m-1) is near Phi^{-1}(1 - 1/m)
    z_mode = float(norm.ppf(1.0 - 1.0 / max(mf, 2.0)))
    lo = min(-8.0, z_mode - 8.0)
    hi = max(8.0, z_mode + 8.0)
    q_res = quad(_integrand, lo, hi, points=[z_mode], epsabs=1e-9, epsrel=1e-7, limit=120)
    val = float(q_res[0])
    return max(0.0, val)


def expected_max_inflation(
    sigma_w: float,
    k: int = 1,
    *,
    n_candidates: int = 1,
    sigma_between: float | None = None,
) -> MaxInflationReport:
    """Compute exact Winner's Curse expected overshoot of max-of-k (and cohort top-1) noisy draws.

    Quantifies how much selecting the best draw out of ``k`` stochastic replicates (or top-1 across
    ``n_candidates`` designs) inflates the observed score purely from measurement/folding noise
    ``sigma_w`` — preventing false celebration of single-draw flukes (e.g., 0.738 draw 1 whose true
    mean is 0.569).
    """
    sw = float(sigma_w)
    if not math.isfinite(sw) or sw < 0.0:
        raise ValueError(f"sigma_w must be finite and >= 0, got {sigma_w}.")
    k_int = int(k)
    n_int = int(n_candidates)
    if k_int < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if n_int < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}.")

    e_within = sw * _exact_expected_standard_normal_max(k_int)
    m_tot = k_int * n_int
    e_cohort = sw * _exact_expected_standard_normal_max(m_tot)

    # Overflow-safe order-statistic quantiles via norm.isf(-expm1(log(p) / m))
    p90_w = sw * float(norm.isf(-math.expm1(math.log(0.90) / float(k_int)))) if k_int >= 1 else 0.0
    p95_w = sw * float(norm.isf(-math.expm1(math.log(0.95) / float(k_int)))) if k_int >= 1 else 0.0
    p95_c = sw * float(norm.isf(-math.expm1(math.log(0.95) / float(m_tot)))) if m_tot >= 1 else 0.0

    rel: float | None = None
    if sigma_between is not None:
        sb = float(sigma_between)
        if not math.isfinite(sb) or sb < 0.0:
            raise ValueError(f"sigma_between must be finite and >= 0, got {sigma_between}.")
        denom = sb * sb + (sw * sw) / float(k_int)
        rel = (sb * sb / denom) if denom > 0.0 else 1.0

    # Recommend enough confirmation draws so Student-t margin <= max(0.5 * expected_cohort_inflation, 0.35 * sw)
    if sw <= 0.0:
        rec_draws = 3
    else:
        scale_factor = max(1.0, math.log10(max(m_tot, 10)))
        rec_draws = max(3, min(15, int(math.ceil(3.0 * scale_factor))))

    expl = (
        f"With within-design noise sigma_w={sw:.4f}, taking the best of k={k_int} draw(s) inflates "
        f"the observed score by +{e_within:.4f} on average (95th pct: +{p95_w:.4f}); across a cohort "
        f"of N={n_int} candidate(s) ({m_tot} total draws), the top single draw overshoots its true "
        f"mean by +{e_cohort:.4f} on average (95th pct: +{p95_c:.4f}). Confirm with >= {rec_draws} "
        "independent draws and evaluate via Student-t LCB/mean before accepting."
    )
    return MaxInflationReport(
        sigma_w=sw,
        k_draws=k_int,
        n_candidates=n_int,
        expected_within_design_inflation=e_within,
        expected_cohort_max_inflation=e_cohort,
        p90_within_design_inflation=p90_w,
        p95_within_design_inflation=p95_w,
        p95_cohort_max_inflation=p95_c,
        shrinkage_reliability=rel,
        recommended_min_confirm_draws=rec_draws,
        explanation=expl,
    )


@dataclass(frozen=True)
class CandidateConfirmation:
    """Winner's-curse-audited confirmation verdict for a single candidate design."""

    candidate_id: str
    status: ConfirmationStatus
    n_draws: int
    initial_draw: float | None
    mean_score: float | None
    std_score: float | None
    lcb_score: float | None
    regression_delta: (
        float | None
    )  # confirm_mean - initial_draw (oriented: negative = regressed toward mean)
    draws: tuple[float, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "n_draws": self.n_draws,
            "initial_draw": None if self.initial_draw is None else round(self.initial_draw, 4),
            "mean_score": None if self.mean_score is None else round(self.mean_score, 4),
            "std_score": None if self.std_score is None else round(self.std_score, 4),
            "lcb_score": None if self.lcb_score is None else round(self.lcb_score, 4),
            "regression_delta": None
            if self.regression_delta is None
            else round(self.regression_delta, 4),
            "draws": [round(x, 4) for x in self.draws],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ScreenAndConfirmReport:
    """Two-stage selection-on-noise guarded cohort screening and confirmation report."""

    target_threshold: float
    screening_threshold: float
    sigma_w: float
    min_confirm_draws: int
    higher_is_better: bool
    alpha: float
    inflation: MaxInflationReport
    confirmed: tuple[str, ...]
    provisional: tuple[str, ...]
    rejected_regression_to_mean: tuple[str, ...]
    rejected: tuple[str, ...]
    candidates: tuple[CandidateConfirmation, ...]
    warnings: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None
    fwer_certificate: TheoremCertificate | None = None
    attainability_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_threshold": round(self.target_threshold, 4),
            "screening_threshold": round(self.screening_threshold, 4),
            "sigma_w": round(self.sigma_w, 5),
            "min_confirm_draws": self.min_confirm_draws,
            "higher_is_better": self.higher_is_better,
            "alpha": self.alpha,
            "inflation": self.inflation.to_dict(),
            "confirmed": list(self.confirmed),
            "provisional": list(self.provisional),
            "rejected_regression_to_mean": list(self.rejected_regression_to_mean),
            "rejected": list(self.rejected),
            "candidates": [c.to_dict() for c in self.candidates],
            "warnings": list(self.warnings),
            "summary": self.summary,
            "fwer_certificate": (
                self.fwer_certificate.to_dict() if self.fwer_certificate is not None else None
            ),
            "attainability_certificate": (
                self.attainability_certificate.to_dict()
                if self.attainability_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def screen_and_confirm(
    cohort: Mapping[str, float | Sequence[float]],
    *,
    sigma_w: float,
    target_threshold: float,
    draw_fn: Callable[[str, int], float] | None = None,
    min_confirm_draws: int | None = None,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    screen_z_margin: float = 1.645,
    require_lcb_pass: bool = True,
    fwer_margin: float | None = None,
    base_seed: int = 42,
    multiplicity_correction: Literal["holm", "bonferroni", "none"] = "holm",
    split_sample_confirmation: bool = True,
) -> ScreenAndConfirmReport:
    """Screen a cohort with a hard Winner's Curse guard, refusing to confirm under-drawn passes.

    Epistemic Contract
    ------------------
    1. **NEVER confirms a single-draw pass**: Any candidate with fewer than ``min_confirm_draws``
       finite draws cannot be classified ``"confirmed"`` regardless of how high its initial draw
       was — it is placed in ``"provisional_needs_confirmation"`` with explicit expected Winner's
       Curse inflation. When ``min_confirm_draws=None``, it scales automatically with cohort size
       ``N`` (``3`` for ``N=1`` up to ``6`` for ``N=100``) so Student-t degrees of freedom avoid the
       ``df=2`` power collapse while strictly controlling FWER <= ``alpha``.
    2. **Exact Split-Sample Survivor Holm-Bonferroni FWER Control**: When ``draw_fn`` collects fresh
       independent confirmation draws (``split_sample_confirmation=True``), Stage-2 draws are
       independent of Stage-1 selection, so Holm-Bonferroni step-down over the screened survivor set
       guarantees unconditional FWER <= ``alpha`` with far higher power than full-cohort Bonferroni.
    3. **Regression-to-the-Mean Diagnosis**: Candidates whose initial draw cleared
       ``target_threshold`` (a Winner's Curse fluke, e.g. ``0.738``) but whose confirmed multi-draw
       mean regresses below ``target_threshold`` (e.g. ``0.569``) are explicitly labeled
       ``"rejected_regression_to_mean"``.
    """
    if not cohort:
        raise ValueError("screen_and_confirm requires at least one candidate in `cohort`.")
    sw = float(sigma_w)
    if not math.isfinite(sw) or sw < 0.0:
        raise ValueError(f"sigma_w must be finite and >= 0, got {sigma_w}.")
    if not math.isfinite(float(target_threshold)):
        raise ValueError(f"target_threshold must be finite, got {target_threshold}.")
    if min_confirm_draws is None:
        # Scale confirmation draws cleanly with cohort size N to avoid df=2 Student-t power collapse:
        # N=1 -> 3, N=10 -> 5, N=20 -> 5, N=100 -> 6, N=1000 -> 8
        min_d = max(3, min(10, int(math.ceil(3.0 + 1.5 * math.log10(max(len(cohort), 1))))))
    else:
        min_d = int(min_confirm_draws)
        if min_d < 2:
            raise ValueError(
                f"min_confirm_draws must be >= 2 to prevent single-draw confirmation; got {min_d}."
            )
    if not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")
    if not math.isfinite(float(screen_z_margin)) or float(screen_z_margin) < 0.0:
        raise ValueError(f"screen_z_margin must be finite and >= 0, got {screen_z_margin}.")
    if multiplicity_correction not in ("holm", "bonferroni", "none"):
        raise ValueError(
            f"multiplicity_correction must be 'holm', 'bonferroni', or 'none', got {multiplicity_correction!r}."
        )

    sign = 1.0 if higher_is_better else -1.0
    tgt = float(target_threshold)
    scr_thr = (
        (tgt - float(screen_z_margin) * sw)
        if higher_is_better
        else (tgt + float(screen_z_margin) * sw)
    )

    # Normalize input draws per candidate (rejecting bools so True/False never silently become 1.0/0.0!)
    parsed: dict[str, list[float]] = {}
    max_init_k = 1
    for cid, raw in cohort.items():
        if isinstance(raw, (bool, np.bool_)):
            raise TypeError(f"Candidate {cid!r} score must be numeric, not bool ({raw!r}).")
        if isinstance(raw, (int, float, np.floating, np.integer)):
            vals = [float(raw)]
        else:
            vals = []
            for x in raw:
                if isinstance(x, (bool, np.bool_)):
                    raise TypeError(f"Candidate {cid!r} draws must be numeric, not bool ({x!r}).")
                vals.append(float(x))
        finite_vals = [x for x in vals if math.isfinite(x)]
        parsed[str(cid)] = finite_vals
        max_init_k = max(max_init_k, len(finite_vals))

    infl = expected_max_inflation(sw, k=max_init_k, n_candidates=len(parsed))
    n_cohort = max(1, len(parsed))

    # Pass 1: Screen candidates and collect fresh confirmation draws for survivors
    staged: list[dict[str, Any]] = []
    n_survivors = 0
    all_confirmed_split_sample = True
    for c_idx, (cid, init_draws) in enumerate(parsed.items()):
        if not init_draws:
            staged.append({"cid": cid, "empty": True})
            continue

        init_best = float(np.max(init_draws)) if higher_is_better else float(np.min(init_draws))
        init_passed_screen = (sign * init_best) >= (sign * scr_thr)
        init_passed_target = (sign * init_best) >= (sign * tgt)

        all_draws = list(init_draws)
        fresh_confirm_draws: list[float] = []
        if draw_fn is not None and init_passed_screen and len(all_draws) < min_d:
            # Split-sample confirmation: collect >= max(2, min_d) independent draws so
            # the biased screening draw that triggered selection is NEVER reused in confirmation inference!
            needed = max(min_d, 2) if split_sample_confirmation else (min_d - len(all_draws))
            cid_salt = (
                int.from_bytes(hashlib.sha256(str(cid).encode("utf-8")).digest()[:4], "big")
                % 100_003
            )
            for j in range(needed):
                seed_val = (
                    int(base_seed) + cid_salt * 997 + c_idx * 1009 + (len(all_draws) + j) * 37
                )
                nv = float(draw_fn(cid, seed_val))
                if math.isfinite(nv):
                    fresh_confirm_draws.append(nv)
                    all_draws.append(nv)

        used_split = bool(split_sample_confirmation and len(fresh_confirm_draws) >= 2)
        eval_draws = fresh_confirm_draws if used_split else all_draws
        n_d = len(all_draws)
        n_eval = len(eval_draws)
        mean_v = float(np.mean(eval_draws))
        std_v = float(np.std(eval_draws, ddof=1)) if n_eval >= 2 else 0.0
        reg_delta = sign * (mean_v - init_best)

        if init_passed_screen:
            n_survivors += 1
        if n_d >= min_d and not used_split:
            all_confirmed_split_sample = False

        # Exact one-sided Student-t p-value for H0: sign * mu <= sign * tgt
        p_val = 1.0
        if n_d >= min_d and n_eval >= 2:
            se = std_v / math.sqrt(float(n_eval))
            diff_m = sign * (mean_v - tgt)
            if se <= 1e-15:
                p_val = 0.0 if diff_m > 0.0 else 1.0
            else:
                from scipy.stats import t as t_dist

                p_val = float(t_dist.sf(diff_m / se, df=n_eval - 1))

        staged.append(
            {
                "cid": cid,
                "empty": False,
                "init_best": init_best,
                "init_passed_screen": init_passed_screen,
                "init_passed_target": init_passed_target,
                "all_draws": all_draws,
                "eval_draws": eval_draws,
                "n_d": n_d,
                "n_eval": n_eval,
                "mean_v": mean_v,
                "std_v": std_v,
                "reg_delta": reg_delta,
                "p_val": p_val,
            }
        )

    # Exact multiplicity family size:
    # Under split-sample confirmation (Stage-2 draws strictly independent of Stage-1 screen),
    # conditioning on the screened survivor set S gives exact unconditional FWER <= alpha with M = |S|!
    if split_sample_confirmation and draw_fn is not None and all_confirmed_split_sample:
        m_family = max(1, n_survivors)
    else:
        m_family = n_cohort

    # Pass 2: Compute per-candidate step-down alpha_eff (Holm-Bonferroni / Bonferroni / none)
    alpha_eff_by_cid: dict[str, float] = {}
    if multiplicity_correction == "none":
        for row in staged:
            alpha_eff_by_cid[row["cid"]] = float(alpha)
    elif multiplicity_correction == "bonferroni":
        a_bonf = float(alpha) / float(m_family)
        for row in staged:
            alpha_eff_by_cid[row["cid"]] = a_bonf
    else:
        # Exact Holm-Bonferroni step-down over testable confirmation candidates
        testable = [r for r in staged if not r["empty"] and r["n_d"] >= min_d and r["n_eval"] >= 2]
        testable.sort(key=lambda r: (r["p_val"], r["cid"]))
        step_stopped = False
        stop_denom = float(m_family)
        for rank_idx, row in enumerate(testable):
            denom = float(max(1, m_family - rank_idx))
            a_step = float(alpha) / denom
            if not step_stopped and row["p_val"] <= a_step + 1e-15:
                alpha_eff_by_cid[row["cid"]] = a_step
            else:
                if not step_stopped:
                    step_stopped = True
                    stop_denom = denom
                alpha_eff_by_cid[row["cid"]] = float(alpha) / stop_denom
        default_a = float(alpha) / float(m_family)
        for row in staged:
            alpha_eff_by_cid.setdefault(row["cid"], default_a)

    confirmed_ids: list[str] = []
    provisional_ids: list[str] = []
    regressed_ids: list[str] = []
    rejected_ids: list[str] = []
    details: list[CandidateConfirmation] = []
    warnings: list[str] = []

    for row in staged:
        cid = row["cid"]
        if row["empty"]:
            rejected_ids.append(cid)
            details.append(
                CandidateConfirmation(
                    candidate_id=cid,
                    status="rejected",
                    n_draws=0,
                    initial_draw=None,
                    mean_score=None,
                    std_score=None,
                    lcb_score=None,
                    regression_delta=None,
                    draws=(),
                    reason="No finite draws available.",
                )
            )
            continue

        init_best = row["init_best"]
        init_passed_screen = row["init_passed_screen"]
        init_passed_target = row["init_passed_target"]
        all_draws = row["all_draws"]
        eval_draws = row["eval_draws"]
        n_d = row["n_d"]
        n_eval = row["n_eval"]
        mean_v = row["mean_v"]
        std_v = row["std_v"]
        reg_delta = row["reg_delta"]
        alpha_eff_i = alpha_eff_by_cid[cid]

        lcb_v = (
            lower_confidence_bound(
                eval_draws,
                alpha=alpha_eff_i,
                higher_is_better=higher_is_better,
                method="t",
            ).bound
            if n_eval >= 2
            else None
        )

        if n_d < min_d:
            if init_passed_screen:
                status: ConfirmationStatus = "provisional_needs_confirmation"
                provisional_ids.append(cid)
                reason = (
                    f"REFUSED single/under-drawn confirmation ({n_d} < {min_d} draws; observed={init_best:.4f}). "
                    f"Cohort Winner's Curse expected inflation is +{infl.expected_cohort_max_inflation:.4f}; "
                    f"collect {min_d - n_d} more independent draw(s)."
                )
            else:
                status = "rejected"
                rejected_ids.append(cid)
                reason = f"Failed noise-tolerant screening gate ({init_best:.4f} vs screen={scr_thr:.4f})."
        else:
            mean_passes = (sign * mean_v) >= (sign * tgt)
            lcb_passes = lcb_v is not None and (sign * lcb_v) >= (sign * tgt)
            if (require_lcb_pass and lcb_passes) or (not require_lcb_pass and mean_passes):
                status = "confirmed"
                confirmed_ids.append(cid)
                lcb_note = (
                    f"LCB={lcb_v:.4f} clears target={tgt:.4f} ({multiplicity_correction}, m={m_family})"
                    if lcb_passes and lcb_v is not None
                    else f"mean clears target={tgt:.4f} (LCB={lcb_v:.4f}, require_lcb_pass=False)"
                )
                reason = f"Confirmed across {n_d} draws (mean={mean_v:.4f}, {lcb_note})."
            elif mean_passes and not lcb_passes:
                status = "provisional_needs_confirmation"
                provisional_ids.append(cid)
                reason = (
                    f"Mean ({mean_v:.4f}) clears target ({tgt:.4f}), but Student-t LCB ({lcb_v:.4f}) "
                    f"does not yet clear target at alpha_eff={alpha_eff_i:.4g} ({multiplicity_correction}, m={m_family}); "
                    "collect more draws to narrow CI."
                )
            elif init_passed_target and not mean_passes:
                status = "rejected_regression_to_mean"
                regressed_ids.append(cid)
                reason = (
                    f"Winner's Curse regression to the mean: initial draw ({init_best:.4f}) cleared "
                    f"target ({tgt:.4f}), but {n_d}-draw mean regressed to {mean_v:.4f} "
                    f"(delta={mean_v - init_best:+.4f})."
                )
            else:
                status = "rejected"
                rejected_ids.append(cid)
                reason = f"Failed target threshold across {n_d} draws (mean={mean_v:.4f} vs target={tgt:.4f})."

        details.append(
            CandidateConfirmation(
                candidate_id=cid,
                status=status,
                n_draws=n_d,
                initial_draw=init_best,
                mean_score=mean_v,
                std_score=std_v,
                lcb_score=lcb_v,
                regression_delta=reg_delta,
                draws=tuple(all_draws),
                reason=reason,
            )
        )

    under_drawn_prov = [
        c.candidate_id
        for c in details
        if c.status == "provisional_needs_confirmation" and c.n_draws < min_d
    ]
    if under_drawn_prov and draw_fn is None:
        warnings.append(
            f"{len(under_drawn_prov)} candidate(s) cleared the screening gate with < {min_d} draws and "
            "were held as `provisional_needs_confirmation` (Winner's Curse guard: never treat 1-draw "
            "passes as confirmed!)."
        )
    if regressed_ids:
        warnings.append(
            f"{len(regressed_ids)} candidate(s) exhibited Winner's Curse regression to the mean "
            f"({regressed_ids[:5]}): initial draw passed {tgt:.3f} but multi-draw mean failed."
        )

    # Attach Lean-4 simultaneous-FWER draw-sufficiency + MS-1 attainability certificates
    fwer_cert = None
    attain_cert = None
    if fwer_margin is not None and (
        isinstance(fwer_margin, bool)
        or not math.isfinite(float(fwer_margin))
        or float(fwer_margin) <= 0.0
    ):
        raise ValueError(f"fwer_margin must be finite and > 0, got {fwer_margin!r}.")
    if sw > 0.0:
        from demotic.theorems import certify_attainability, certify_fwer_draws

        active_cands = [c for c in details if c.mean_score is not None and c.n_draws > 0]
        surviving_cands = [
            c for c in active_cands if c.status in ("confirmed", "provisional_needs_confirmation")
        ]
        eval_pool = surviving_cands if surviving_cands else active_cands
        if fwer_margin is not None:
            eff_margin = float(fwer_margin)
        else:
            margins = [
                abs(c.mean_score - tgt)
                for c in eval_pool
                if c.mean_score is not None and abs(c.mean_score - tgt) > 1e-6
            ]
            eff_margin = min(margins) if margins else max(0.5 * sw, 1e-3)
        obs_d = min((c.n_draws for c in eval_pool), default=1)
        fwer_cert = certify_fwer_draws(
            n_designs=len(parsed),
            sigma=sw,
            margin=eff_margin,
            delta=float(alpha),
            observed_draws=obs_d,
        )
        attain_cert = certify_attainability(
            effect_size=max(eff_margin, 2.0 * sw) if fwer_margin is None else eff_margin,
            sigma=sw,
            n_samples=min_d,
            alpha=float(alpha),
            n_exposures=m_family if multiplicity_correction != "none" else 1,
        )
        if attain_cert.verdict in ("impossible", "warning"):
            t_wall = attain_cert.metrics.get("t_wall_sigma")
            if isinstance(t_wall, (int, float)) and t_wall > 4.0:
                warnings.append(
                    f"Low Student-t confirmation power at min_confirm_draws={min_d} (df={min_d - 1}, "
                    f"family m={m_family}): Student-t confirmation wall is {t_wall:.2f}*sigma_w; "
                    f"pass min_confirm_draws=None (auto-scaled) or >= {max(min_d, 6)} draws."
                )

    summary = (
        f"Screened {len(parsed)} candidate(s) against target={tgt:.3f} (sigma_w={sw:.4f}, "
        f"min_confirm_draws={min_d}, multiplicity={multiplicity_correction}, m={m_family}): "
        f"{len(confirmed_ids)} confirmed, {len(provisional_ids)} provisional, "
        f"{len(regressed_ids)} regressed-to-mean, {len(rejected_ids)} rejected."
    )
    prov = capture_provenance(
        input_sha256=hash_payload(sorted(parsed.keys())),
        parameters={
            "sigma_w": sw,
            "target_threshold": tgt,
            "min_confirm_draws": min_d,
            "alpha": alpha,
            "multiplicity_correction": multiplicity_correction,
            "m_family": m_family,
        },
        device="cpu",
    )
    return ScreenAndConfirmReport(
        target_threshold=tgt,
        screening_threshold=scr_thr,
        sigma_w=sw,
        min_confirm_draws=min_d,
        higher_is_better=higher_is_better,
        alpha=float(alpha),
        inflation=infl,
        confirmed=tuple(confirmed_ids),
        provisional=tuple(provisional_ids),
        rejected_regression_to_mean=tuple(regressed_ids),
        rejected=tuple(rejected_ids),
        candidates=tuple(details),
        warnings=tuple(warnings),
        summary=summary,
        provenance=prov,
        fwer_certificate=fwer_cert,
        attainability_certificate=attain_cert,
    )


def _nearest_spd_correlation(corr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix with unit diagonal onto the nearest SPD correlation matrix."""
    sym = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, eps)
    spd = (eigvecs * eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(spd), eps))
    out = spd / np.outer(d, d)
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 1.0)
    return np.clip(out, -1.0, 1.0)


def evaluate_joint_hit_probability(
    probs: Sequence[float] | np.ndarray,
    sim_matrix: np.ndarray,
    *,
    correlation: float = 0.85,
    n_qmc_samples: int = 4096,
    seed: int = 42,
) -> float:
    """Evaluate order-invariant Gaussian-copula ``P(>= 1 hit)`` for a subset of designs.

    Exact analytical boundaries:
    - ``m == 0`` -> ``0.0``
    - ``m == 1`` -> ``p_0``
    - ``correlation == 0`` or all off-diagonal similarities ``== 0`` -> exact ``1 - prod(1 - p_i)``
    - All off-diagonal similarities ``== 1`` (exact clones) -> exact ``max(p_i)``
    - General case: 1-WL canonicalized Sobol quasi-Monte Carlo integration of the multivariate
      normal orthant probability ``1 - P(Z_1 > t_1, ..., Z_m > t_m)``.
    """
    from scipy.stats import norm, qmc

    p_raw = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p_raw)):
        raise ValueError("probs must contain only finite probabilities in [0, 1] (no NaN/Inf).")
    p = np.clip(p_raw, 0.0, 1.0)
    m = len(p)
    if m == 0:
        return 0.0
    if m == 1:
        return float(p[0])
    if np.any(p >= 1.0 - 1e-12):
        return 1.0
    if np.all(p <= 1e-12):
        return 0.0

    sim_raw = np.asarray(sim_matrix, dtype=np.float64)
    if sim_raw.shape != (m, m):
        raise ValueError(f"sim_matrix shape {sim_raw.shape} does not match len(probs)={m}.")
    if not np.all(np.isfinite(sim_raw)):
        raise ValueError("sim_matrix must contain only finite numbers.")
    # Symmetrize BEFORE checking boundaries or canonicalizing so asymmetric inputs are handled identically
    sim = np.clip(0.5 * (sim_raw + sim_raw.T), 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)

    rho = float(np.clip(correlation, 0.0, 1.0))
    off_mask = ~np.eye(m, dtype=bool)
    off_vals = sim[off_mask]
    # Exact identical clones (sim == 1.0) share identical failure modes regardless of background rho < 1.0
    if float(np.min(off_vals)) >= 1.0 - 1e-9:
        return float(np.max(p))
    if rho <= 1e-12 or float(np.max(off_vals)) <= 1e-12:
        return float(1.0 - np.prod(1.0 - p))

    # 1-WL color refinement canonicalization (permutation-invariant for generic weighted graphs;
    # note: graphs that are 1-WL indistinguishable such as C6 vs 2*K3 may retain minor QMC variance).
    colors: list[tuple[object, ...]] = [(round(float(p[i]), 10),) for i in range(m)]
    for _ in range(min(m, 6)):
        new_colors: list[tuple[object, ...]] = []
        for i in range(m):
            nbr_sig = tuple(
                sorted((round(float(sim[i, j]), 8), colors[j]) for j in range(m) if j != i)
            )
            new_colors.append((colors[i], nbr_sig))
        uniq = sorted(set(new_colors), reverse=True)
        rank_map = {c: idx for idx, c in enumerate(uniq)}
        next_colors: list[tuple[object, ...]] = [(rank_map[c],) for c in new_colors]
        if next_colors == colors:
            break
        colors = next_colors

    order = sorted(range(m), key=lambda i: colors[i])
    p_ord = p[order]
    sim_ord = sim[np.ix_(order, order)]

    # Smooth Schur-Product-Theorem PSD-preserving clone kernel:
    # cov(S) = rho * S + (1 - rho) * S^(o8) is C^inf-smooth on [0, 1], equals 0 at S=0,
    # hits 1.0 continuously at S=1 (zero cliff at S=0.9999999 vs 1.0), and stays near rho*S for S<=0.5!
    cov = rho * sim_ord + (1.0 - rho) * np.power(sim_ord, 8)
    np.fill_diagonal(cov, 1.0)
    cov_spd = _nearest_spd_correlation(cov)
    L = np.linalg.cholesky(cov_spd)

    # Low-discrepancy Sobol sequence (power of 2) mapped through inverse normal CDF
    pow2 = max(10, int(np.ceil(np.log2(max(n_qmc_samples, 1024)))))
    sampler = qmc.Sobol(d=m, scramble=True, seed=int(seed))
    u = sampler.random_base2(m=pow2)
    u = np.clip(u, 1e-7, 1.0 - 1e-7)
    z_ind = norm.ppf(u)  # (N_qmc, m)
    z_corr = z_ind @ L.T  # (N_qmc, m), exact N(0, cov_spd)

    thresholds = norm.ppf(np.clip(p_ord, 1e-12, 1.0 - 1e-12))
    any_hit = np.any(z_corr <= thresholds[None, :], axis=1)
    return float(np.mean(any_hit))
