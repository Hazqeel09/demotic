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

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta as beta_dist
from scipy.stats import nct, norm
from scipy.stats import t as t_dist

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
    acceptance: AcceptanceMode | None = None  # overrides funnel default (e.g. "any_max" at rung 1, "mean" later)
    sigma_w: float | None = None  # within-design draw std sigma_w (from check_reproducibility / ICC)
    z_margin: float = 1.645  # noise tolerance multiplier: advances if stat >= threshold - z * sigma_w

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
        inner = max(0.0, sf_u ** m - sf_2 ** m)
        return coeff * (fu ** (m - 1)) * float(norm.pdf(u)) * inner

    lo = min(z - 10.0, -10.0)
    val, _ = quad(_integrand, lo, z, epsabs=1e-9, epsrel=1e-7, limit=100)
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
                fnr = float(p_single_miss ** k)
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

    prov = capture_provenance(
        input_sha256=hash_payload([(r.name, r.total_draws, r.threshold) for r in rungs]),
        parameters={"true_positive_mean": true_positive_mean, "sigma_w": sigma_w},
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
class FunnelResult:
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
        return {
            "n_input": self.n_input,
            "n_finalists": len(self.finalists),
            "finalists": list(self.finalists),
            "final_scores": {k: round(v, 4) for k, v in self.final_scores.items()},
            "total_draws_used": self.total_draws_used,
            "uniform_draws_equivalent": self.uniform_draws_equivalent,
            "compute_savings_factor": round(self.compute_savings_factor, 3),
            "rungs": [r.to_dict() for r in self.rung_summaries],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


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
                for d_i in range(needed):
                    seed_val = self.base_seed + (len(existing) * 1009) + d_i * 37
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

            scored = [(cid, self._rank_value(draws_by_id[cid], mode=rung_mode)) for cid in survivors_after_veto]
            scored.sort(key=lambda pair: (math.isfinite(pair[1]), sign * pair[1] if math.isfinite(pair[1]) else -float("inf")), reverse=True)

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
