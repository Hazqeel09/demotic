"""Model-agnostic Successive-Halving Adaptive Draw-Allocation Funnel (Karnin 2013 / Hyperband).

Eliminates wasted compute on weak candidates by allocating stochastic scorer draws
(e.g., Boltz-2 seeds, FastRelax trajectories, InterfaceAnalyzer replicates) adaptively:
- Rung 0: evaluate all ``N`` candidates with ``b_0`` draws (e.g., 1–2 draws).
- Rung r: prune to the top ``ceil(N_r / eta)`` ranked by conservative Lower Confidence Bound
  (or median), then add ONLY the incremental ``b_r - b_{r-1}`` new draws (reusing every draw
  already collected!).
- Supports optional hard veto callbacks per rung and reports exact total draws saved vs
  naive uniform allocation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.target_calibration import lower_confidence_bound


@dataclass(frozen=True, slots=True)
class FunnelRung:
    """Single rung configuration in a successive-halving funnel."""

    name: str
    total_draws: int  # cumulative draws per surviving candidate at this rung
    keep_fraction: float | None = None  # optional override of 1 / eta
    keep_top_k: int | None = None  # optional explicit cap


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

    def to_dict(self) -> dict[str, object]:
        return {
            "rung_name": self.rung_name,
            "target_draws": self.target_draws,
            "n_entering": self.n_entering,
            "n_vetoed": self.n_vetoed,
            "n_advancing": self.n_advancing,
            "new_draws_executed": self.new_draws_executed,
            "cutoff_score": None if self.cutoff_score is None else round(self.cutoff_score, 4),
        }


@dataclass(frozen=True)
class FunnelResult:
    """Output of a ``SuccessiveHalvingFunnel`` run with compute-savings telemetry."""

    n_input: int
    finalists: list[str]
    final_scores: dict[str, float]  # ranking score (LCB or median) for finalists
    all_draws: dict[str, list[float]]  # every collected draw per candidate (zero wasted draws)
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
    """Adaptive multi-rung draw allocator with zero wasted draws and LCB/median promotion."""

    def __init__(
        self,
        draw_fn: Callable[[Any, int], float],
        *,
        rungs: Sequence[FunnelRung] | None = None,
        eta: float = 2.0,
        higher_is_better: bool = True,
        rank_by: Literal["lcb", "median", "mean"] = "lcb",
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
        self.rank_by = rank_by
        self.lcb_alpha = float(lcb_alpha)
        self.veto_fn = veto_fn
        self.base_seed = int(base_seed)

    def _rank_value(self, draws: Sequence[float]) -> float:
        if self.rank_by == "median":
            return float(np.median(draws))
        if self.rank_by == "mean":
            return float(np.mean(draws))
        return lower_confidence_bound(
            draws,
            alpha=self.lcb_alpha,
            higher_is_better=self.higher_is_better,
            method="t",
        ).bound

    def run(self, candidates: Mapping[str, Any] | Sequence[Any]) -> FunnelResult:
        """Execute adaptive successive halving over ``candidates``."""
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
            survivors_after_veto: list[str] = []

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
                survivors_after_veto.append(cid)

            scored = [(cid, self._rank_value(draws_by_id[cid])) for cid in survivors_after_veto]
            scored.sort(key=lambda pair: sign * pair[1], reverse=True)

            is_last = r_idx == len(self.rungs) - 1
            if rung.keep_top_k is not None:
                n_keep = min(len(scored), max(1, rung.keep_top_k))
            elif rung.keep_fraction is not None:
                n_keep = min(len(scored), max(1, int(math.ceil(len(scored) * rung.keep_fraction))))
            elif is_last:
                n_keep = len(scored)
            else:
                n_keep = min(len(scored), max(1, int(math.ceil(len(scored) / self.eta))))

            kept = scored[:n_keep]
            cutoff = kept[-1][1] if kept else None
            active = [cid for cid, _ in kept]

            summaries.append(
                RungSummary(
                    rung_name=rung.name,
                    target_draws=rung.total_draws,
                    n_entering=n_enter,
                    n_vetoed=vetoed_count,
                    n_advancing=len(active),
                    new_draws_executed=new_draws_this_rung,
                    cutoff_score=cutoff,
                )
            )

        final_scores = {cid: self._rank_value(draws_by_id[cid]) for cid in active}
        max_draws = self.rungs[-1].total_draws
        uniform_equiv = len(cand_map) * max_draws
        savings = uniform_equiv / max(total_draws_used, 1)

        prov = capture_provenance(
            input_sha256=hash_payload(list(cand_map.keys())),
            parameters={
                "n_input": len(cand_map),
                "eta": self.eta,
                "rank_by": self.rank_by,
                "rungs": [(r.name, r.total_draws) for r in self.rungs],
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
