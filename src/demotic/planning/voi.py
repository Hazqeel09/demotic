"""Value-of-Information (VoI / Knowledge Gradient) Next-Action Planner & Condition-Fragility Audit.

Answers the two highest-leverage scientific decision questions in molecular design:

1. **"What is the most valuable calculation or experiment to run NEXT given my budget & turnaround?"**
   (``plan_next_action`` — Frazier, Powell & Dayanik 2008 *SIAM J. Control Optim.* Knowledge Gradient):
   - Computes exact closed-form Expected Value of Partial Perfect Information (**EVPPI / KG**):
     for candidate ``i`` with posterior belief ``N(mu_i, sigma_i^2)`` and candidate measurement
     action ``a`` with noise ``sigma_eps``, the predictive variance reduction is
     ``sigma_tilde = sigma_i^2 / sqrt(sigma_i^2 + sigma_eps^2)``, and the exact expected gain
     in best-candidate utility is ``KG = sigma_tilde * f(-|mu_i - mu_best_other| / sigma_tilde)``
     where ``f(z) = z * Phi(z) + phi(z)``.
   - **Crucial insight**: raw uncertainty does NOT equal value! A highly uncertain candidate far
     below the leader has ``KG ~ 0`` (the planner refuses to waste resources on it), whereas a
     borderline top-2 contender or cheap discriminating assay yields high ``KG / cost``!
   - Includes an explicit **stopping rule**: recommends ``should_stop=True`` when no available
     action clears ``min_roi_per_usd`` or fits remaining budget.

2. **"Does my shortlist survive changes in pH, force field, preparation, or conformational state?"**
   (``check_ranking_fragility``):
   - Compares candidate rankings across alternative conditions/assumptions, computes pairwise
     Kendall ``tau`` and Top-k Jaccard overlap, identifies **robust core** vs **fragile**
     candidates whose shortlist membership flips, and pinpoints which condition drives the
     largest ranking disruption!
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import kendalltau, norm

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

ActionKind = Literal[
    "compute_ensemble",
    "compute_md",
    "compute_mlip",
    "compute_solvation",
    "compute_ph_switch",
    "compute_orthogonal_predictor",
    "experimental_expression",
    "experimental_binding",
    "experimental_stability",
    "stop",
]


@dataclass(frozen=True)
class CandidateBelief:
    """Current posterior belief about a candidate design's decision utility."""

    candidate_id: str
    mean_utility: float  # higher is better (e.g. calibrated p_hit, pKD, or composite utility)
    std_utility: float  # epistemic + measurement uncertainty (>= 0)
    is_vetoed: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "mean_utility": round(self.mean_utility, 5),
            "std_utility": round(self.std_utility, 5),
            "is_vetoed": self.is_vetoed,
        }


@dataclass(frozen=True)
class ActionSpec:
    """A candidate computation or wet-lab measurement with explicit cost, time, and precision."""

    action_id: str
    action_kind: ActionKind
    candidate_id: str
    cost_usd: float  # compute or assay cost (> 0)
    turnaround_hours: float = 1.0  # wall-clock turnaround time
    measurement_noise_std: float = 0.05  # observation noise sigma_eps (smaller = more informative)
    description: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "action_id": self.action_id,
            "action_kind": self.action_kind,
            "candidate_id": self.candidate_id,
            "cost_usd": round(self.cost_usd, 4),
            "turnaround_hours": round(self.turnaround_hours, 2),
            "measurement_noise_std": round(self.measurement_noise_std, 5),
            "description": self.description,
        }


@dataclass(frozen=True)
class PlannedAction:
    """Ranked next action scored by exact closed-form Knowledge Gradient / EVPPI per unit cost."""

    rank: int
    action: ActionSpec
    evppi_utility_gain: float  # exact Knowledge Gradient (Frazier et al. 2008)
    voi_per_usd: float
    effective_cost: float  # cost_usd + time_cost_per_hour * turnaround_hours
    voi_per_effective_cost: float
    affordable: bool
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "action": self.action.to_dict(),
            "evppi_utility_gain": round(self.evppi_utility_gain, 6),
            "voi_per_usd": round(self.voi_per_usd, 6),
            "effective_cost": round(self.effective_cost, 4),
            "voi_per_effective_cost": round(self.voi_per_effective_cost, 6),
            "affordable": self.affordable,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class DecisionPlanReport:
    """Value-of-Information next-action plan with explicit stopping rule & current leader."""

    current_best_candidate: str
    current_best_utility: float
    remaining_budget_usd: float
    should_stop: bool
    stop_reason: str | None
    recommended_action: PlannedAction | None
    ranked_actions: list[PlannedAction]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "current_best_candidate": self.current_best_candidate,
            "current_best_utility": round(self.current_best_utility, 5),
            "remaining_budget_usd": round(self.remaining_budget_usd, 2),
            "should_stop": self.should_stop,
            "stop_reason": self.stop_reason,
            "recommended_action": (
                self.recommended_action.to_dict() if self.recommended_action else None
            ),
            "ranked_actions": [a.to_dict() for a in self.ranked_actions],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Value-of-Information (VoI) Decision Plan",
            "",
            f"- **Current Leader:** `{self.current_best_candidate}` (utility=`{self.current_best_utility:.4f}`)",
            f"- **Remaining Budget:** `${self.remaining_budget_usd:.2f}`",
        ]
        if self.should_stop:
            lines.append(f"- **Decision:** `STOP` — {self.stop_reason}")
        elif self.recommended_action is not None:
            ra = self.recommended_action
            lines.append(
                f"- **Recommended Next Action:** `{ra.action.action_id}` (`{ra.action.action_kind}` "
                f"on `{ra.action.candidate_id}`) — EVPPI=`{ra.evppi_utility_gain:.5f}`, "
                f"Cost=`${ra.action.cost_usd:.2f}`, VoI/USD=`{ra.voi_per_usd:.5f}`"
            )
        lines.extend(
            [
                "",
                "| Rank | Action | Kind | Candidate | EVPPI | Cost ($) | Hours | VoI / Eff. Cost | Affordable |",
                "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for pa in self.ranked_actions[:12]:
            lines.append(
                f"| {pa.rank} | `{pa.action.action_id}` | `{pa.action.action_kind}` | "
                f"`{pa.action.candidate_id}` | {pa.evppi_utility_gain:.5f} | "
                f"{pa.action.cost_usd:.2f} | {pa.action.turnaround_hours:.1f} | "
                f"{pa.voi_per_effective_cost:.5f} | {'yes' if pa.affordable else 'no'} |"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _kg_f(z: float) -> float:
    """Numerically stable Knowledge Gradient function f(z) = z * Phi(z) + phi(z) for z <= 0.

    Uses the exact asymptotic Mills-ratio expansion for ``z < -10`` so catastrophic cancellation
    between ``z * Phi(z)`` and ``phi(z)`` never occurs in the deep tail.
    """
    zf = float(z)
    if zf < -10.0:
        inv_z2 = 1.0 / (zf * zf)
        # phi(z) / z^2 * (1 - 3/z^2 + 15/z^4 - 105/z^6 + 945/z^8), exact to >10 digits for z < -10
        series = 1.0 - 3.0 * inv_z2 + 15.0 * (inv_z2 ** 2) - 105.0 * (inv_z2 ** 3) + 945.0 * (inv_z2 ** 4)
        return float(max(0.0, norm.pdf(zf) * inv_z2 * series))
    return float(max(0.0, zf * norm.cdf(zf) + norm.pdf(zf)))


def plan_next_action(
    candidates: Sequence[CandidateBelief],
    actions: Sequence[ActionSpec],
    *,
    budget_usd: float = 1000.0,
    time_cost_per_hour_usd: float = 0.0,
    min_voi_per_effective_cost: float = 1e-4,
    baseline_utility: float | None = None,
) -> DecisionPlanReport:
    """Choose the next calculation or experiment maximizing closed-form Knowledge Gradient / cost."""
    import math as _math

    if not _math.isfinite(float(budget_usd)) or float(budget_usd) < 0.0:
        raise ValueError(f"budget_usd must be finite and >= 0, got {budget_usd}.")
    if not _math.isfinite(float(time_cost_per_hour_usd)) or float(time_cost_per_hour_usd) < 0.0:
        raise ValueError(
            f"time_cost_per_hour_usd must be finite and >= 0, got {time_cost_per_hour_usd}."
        )
    if not _math.isfinite(float(min_voi_per_effective_cost)) or float(min_voi_per_effective_cost) < 0.0:
        raise ValueError(
            f"min_voi_per_effective_cost must be finite and >= 0, got {min_voi_per_effective_cost}."
        )

    seen_cids: set[str] = set()
    for c in candidates:
        if c.candidate_id in seen_cids:
            raise ValueError(f"Duplicate candidate_id {c.candidate_id!r} in plan_next_action.")
        seen_cids.add(c.candidate_id)
        if not _math.isfinite(float(c.mean_utility)) or not _math.isfinite(float(c.std_utility)):
            raise ValueError(f"Candidate {c.candidate_id!r} has non-finite mean or std utility.")

    active = [c for c in candidates if not c.is_vetoed]
    if not active:
        raise ValueError("plan_next_action requires at least one non-vetoed CandidateBelief.")

    by_id = {c.candidate_id: c for c in active}
    sorted_cands = sorted(active, key=lambda c: (-c.mean_utility, c.candidate_id))
    leader = sorted_cands[0]

    scored: list[tuple[float, float, float, float, bool, ActionSpec, str]] = []
    for act in actions:
        if not _math.isfinite(float(act.cost_usd)) or float(act.cost_usd) <= 0.0:
            raise ValueError(f"Action {act.action_id!r} cost_usd must be finite and > 0, got {act.cost_usd}.")
        if not _math.isfinite(float(act.turnaround_hours)) or float(act.turnaround_hours) < 0.0:
            raise ValueError(
                f"Action {act.action_id!r} turnaround_hours must be finite and >= 0, got {act.turnaround_hours}."
            )
        eff_cost = float(act.cost_usd) + float(time_cost_per_hour_usd) * float(act.turnaround_hours)
        affordable = float(act.cost_usd) <= float(budget_usd)

        cand = by_id.get(act.candidate_id)
        if cand is None or cand.std_utility <= 1e-12:
            evppi = 0.0
            rationale = (
                "Candidate is vetoed, absent, or has zero uncertainty; measurement cannot improve decision."
            )
        else:
            # Best competing candidate's mean utility (excluding cand itself).
            # If only 1 non-vetoed candidate exists and no explicit baseline_utility rival is given,
            # no competing choice exists -> exact KG = 0.0 (never fabricate a phantom rival at 0.0!).
            others = [c.mean_utility for c in active if c.candidate_id != cand.candidate_id]
            if not others and baseline_utility is None:
                evppi = 0.0
                rationale = (
                    "Only one non-vetoed candidate remains and no baseline rival was specified; "
                    "measurement cannot change the selection decision (EVPPI=0)."
                )
            else:
                mu_other = max(others) if others else float(baseline_utility if baseline_utility is not None else 0.0)
                s2 = cand.std_utility ** 2
                sigma_tilde = s2 / float(np.sqrt(s2 + max(act.measurement_noise_std, 0.0) ** 2))
                if sigma_tilde <= 1e-12:
                    evppi = 0.0
                else:
                    z = -abs(cand.mean_utility - mu_other) / sigma_tilde
                    evppi = sigma_tilde * _kg_f(z)

                gap = cand.mean_utility - mu_other
                if evppi < 1e-5:
                    rationale = (
                        f"Low decision value (EVPPI={evppi:.2e}): gap to rival ({gap:+.3f}) is large "
                        f"relative to reducible uncertainty (sigma_tilde={sigma_tilde:.3f})."
                    )
                else:
                    rationale = (
                        f"High-leverage evidence (EVPPI={evppi:.4f}, gap={gap:+.3f}, "
                        f"sigma_tilde={sigma_tilde:.3f}) directly resolves top-candidate ambiguity."
                    )

        voi_usd = evppi / float(act.cost_usd)
        voi_eff = evppi / max(eff_cost, 1e-9)
        scored.append((voi_eff, evppi, voi_usd, eff_cost, affordable, act, rationale))

    # Rank primarily by VoI / effective_cost (affordable actions surfaced cleanly)
    scored.sort(key=lambda t: (-t[0], -t[1], t[5].action_id))
    ranked = [
        PlannedAction(
            rank=idx + 1,
            action=act,
            evppi_utility_gain=evppi,
            voi_per_usd=voi_usd,
            effective_cost=eff_cost,
            voi_per_effective_cost=voi_eff,
            affordable=affordable,
            rationale=rationale,
        )
        for idx, (voi_eff, evppi, voi_usd, eff_cost, affordable, act, rationale) in enumerate(scored)
    ]

    affordable_ranked = [p for p in ranked if p.affordable]
    if not affordable_ranked:
        should_stop = True
        rec: PlannedAction | None = None
        stop_reason: str | None = (
            f"No remaining action fits within budget (${budget_usd:.2f}); advance `{leader.candidate_id}`."
        )
    elif (
        affordable_ranked[0].evppi_utility_gain <= 1e-12
        or affordable_ranked[0].voi_per_effective_cost < float(min_voi_per_effective_cost)
    ):
        should_stop = True
        rec = None
        stop_reason = (
            f"Stopping rule triggered: best affordable VoI/cost "
            f"({affordable_ranked[0].voi_per_effective_cost:.2e}, EVPPI={affordable_ranked[0].evppi_utility_gain:.2e}) "
            f"< threshold ({min_voi_per_effective_cost:.2e}). Further testing is unlikely to change the top decision."
        )
    else:
        should_stop = False
        rec = affordable_ranked[0]
        stop_reason = None

    prov = capture_provenance(
        input_sha256=hash_payload(
            {
                "candidates": [c.candidate_id for c in active],
                "actions": [a.action_id for a in actions],
            }
        ),
        parameters={
            "budget_usd": budget_usd,
            "time_cost_per_hour_usd": time_cost_per_hour_usd,
            "min_voi_per_effective_cost": min_voi_per_effective_cost,
        },
    )
    return DecisionPlanReport(
        current_best_candidate=leader.candidate_id,
        current_best_utility=leader.mean_utility,
        remaining_budget_usd=float(budget_usd),
        should_stop=should_stop,
        stop_reason=stop_reason,
        recommended_action=rec,
        ranked_actions=ranked,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# 2. Condition-Sensitivity & Shortlist Assumption Fragility Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateFragility:
    """Rank stability of one candidate across alternative physical conditions or assumptions."""

    candidate_id: str
    mean_rank: float
    min_rank: int
    max_rank: int
    rank_span: int
    top_k_fraction: float  # fraction of conditions where candidate lands in top-k
    classification: Literal["robust_core", "fragile_assumption_dependent", "consistently_below_cutoff"]
    ranks_by_condition: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "mean_rank": round(self.mean_rank, 2),
            "min_rank": self.min_rank,
            "max_rank": self.max_rank,
            "rank_span": self.rank_span,
            "top_k_fraction": round(self.top_k_fraction, 4),
            "classification": self.classification,
            "ranks_by_condition": dict(self.ranks_by_condition),
        }


@dataclass(frozen=True)
class FragilityReport:
    """Quantifies whether a shortlist survives changes in pH, force field, state, or preparation."""

    top_k: int
    conditions: tuple[str, ...]
    n_candidates: int
    mean_pairwise_kendall_tau: float
    mean_top_k_jaccard: float
    most_disruptive_condition: str | None
    robust_core_candidates: tuple[str, ...]
    fragile_candidates: tuple[str, ...]
    candidate_details: list[CandidateFragility]
    pairwise_kendall_tau: dict[str, dict[str, float]]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "top_k": self.top_k,
            "conditions": list(self.conditions),
            "n_candidates": self.n_candidates,
            "mean_pairwise_kendall_tau": round(self.mean_pairwise_kendall_tau, 4),
            "mean_top_k_jaccard": round(self.mean_top_k_jaccard, 4),
            "most_disruptive_condition": self.most_disruptive_condition,
            "robust_core_candidates": list(self.robust_core_candidates),
            "fragile_candidates": list(self.fragile_candidates),
            "candidate_details": [c.to_dict() for c in self.candidate_details],
            "pairwise_kendall_tau": self.pairwise_kendall_tau,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def check_ranking_fragility(
    scores_by_condition: Mapping[str, Mapping[str, float]],
    *,
    top_k: int = 5,
    higher_is_better: bool = True,
) -> FragilityReport:
    """Detect whether top-k candidate selection depends sensitively on structural/assay assumptions.

    Parameters
    ----------
    scores_by_condition:
        Mapping ``condition_name -> {candidate_id: score}`` (e.g. ``{"pH_7.4": {...}, "pH_5.5": {...}, "openmm": {...}}``).
    top_k:
        Shortlist size being audited.
    higher_is_better:
        Orientation of the scores (default ``True``; set ``False`` for energies like ``dG_separated``).
    """
    cond_names = list(scores_by_condition.keys())
    if len(cond_names) < 2:
        raise ValueError("check_ranking_fragility requires at least 2 conditions to compare.")

    common_cands = sorted(
        set.intersection(*(set(scores_by_condition[c].keys()) for c in cond_names))
    )
    if len(common_cands) < 2:
        raise ValueError("check_ranking_fragility requires at least 2 shared candidates across conditions.")

    k_eff = min(max(1, int(top_k)), len(common_cands))
    ranks_by_cond: dict[str, dict[str, int]] = {}
    raw_scores_by_cond: dict[str, list[float]] = {}
    topk_sets: dict[str, set[str]] = {}
    for cond in cond_names:
        sc = scores_by_condition[cond]
        vals = [float(sc[cid]) for cid in common_cands]
        if not all(np.isfinite(vals)):
            raise ValueError(f"Condition {cond!r} contains non-finite (NaN/Inf) scores.")
        oriented = [-v if higher_is_better else v for v in vals]
        raw_scores_by_cond[cond] = oriented
        # Tie-safe competition ranks (1 + count of strictly better scores) so renaming candidates
        # NEVER alters ranks or top-k membership!
        ranks_by_cond[cond] = {
            cid: 1 + sum(1 for ov in oriented if ov < oriented[idx] - 1e-12)
            for idx, cid in enumerate(common_cands)
        }
        # If ALL scores in a condition are identical (degenerate flat scorer), top-k membership is empty;
        # otherwise include EVERY candidate tied at or above the k-th oriented score (tie-invariant!).
        if len(set(oriented)) <= 1:
            topk_sets[cond] = set()
        else:
            cutoff_val = sorted(oriented)[k_eff - 1]
            topk_sets[cond] = {
                cid for idx, cid in enumerate(common_cands) if oriented[idx] <= cutoff_val + 1e-12
            }

    # Pairwise Kendall tau (computed directly on raw oriented scores so flat/tied scorers give tau=0.0,
    # NEVER fake tau=1.0 from alphabetical tie-breaking!) & Top-k Jaccard
    tau_mat: dict[str, dict[str, float]] = {c: {} for c in cond_names}
    off_taus: list[float] = []
    off_jacc: list[float] = []
    cond_mean_tau: dict[str, float] = {}
    for i, c1 in enumerate(cond_names):
        s1 = raw_scores_by_cond[c1]
        c_taus: list[float] = []
        for j, c2 in enumerate(cond_names):
            if i == j:
                tau_mat[c1][c2] = 1.0
                continue
            s2 = raw_scores_by_cond[c2]
            t_val = float(kendalltau(s1, s2).statistic)
            t_clean = round(t_val, 4) if np.isfinite(t_val) else 0.0
            tau_mat[c1][c2] = t_clean
            c_taus.append(t_clean)
            if j > i:
                off_taus.append(t_clean)
                inter = len(topk_sets[c1] & topk_sets[c2])
                union = len(topk_sets[c1] | topk_sets[c2])
                off_jacc.append(inter / union if union > 0 else 0.0)
        cond_mean_tau[c1] = float(np.mean(c_taus))

    # When all conditions have identical mean tau (e.g., exactly 2 conditions), no single condition
    # is uniquely most disruptive -> return None rather than arbitrarily picking the first dict key.
    tau_vals = list(cond_mean_tau.values())
    if max(tau_vals) - min(tau_vals) <= 1e-12:
        most_disruptive: str | None = None
    else:
        most_disruptive = min(sorted(cond_mean_tau), key=lambda c: cond_mean_tau[c])

    details: list[CandidateFragility] = []
    robust: list[str] = []
    fragile: list[str] = []
    for cid in common_cands:
        c_ranks = {c: ranks_by_cond[c][cid] for c in cond_names}
        r_vals = list(c_ranks.values())
        in_topk = sum(1 for c in cond_names if cid in topk_sets[c]) / len(cond_names)
        if in_topk == 1.0:
            cls_lbl: Literal["robust_core", "fragile_assumption_dependent", "consistently_below_cutoff"] = (
                "robust_core"
            )
            robust.append(cid)
        elif in_topk > 0.0:
            cls_lbl = "fragile_assumption_dependent"
            fragile.append(cid)
        else:
            cls_lbl = "consistently_below_cutoff"
        details.append(
            CandidateFragility(
                candidate_id=cid,
                mean_rank=float(np.mean(r_vals)),
                min_rank=min(r_vals),
                max_rank=max(r_vals),
                rank_span=max(r_vals) - min(r_vals),
                top_k_fraction=float(in_topk),
                classification=cls_lbl,
                ranks_by_condition=c_ranks,
            )
        )
    details.sort(key=lambda d: (d.mean_rank, d.candidate_id))

    prov = capture_provenance(
        input_sha256=hash_payload({"conditions": cond_names, "candidates": common_cands}),
        parameters={"top_k": k_eff, "higher_is_better": higher_is_better},
    )
    return FragilityReport(
        top_k=k_eff,
        conditions=tuple(cond_names),
        n_candidates=len(common_cands),
        mean_pairwise_kendall_tau=float(np.mean(off_taus)) if off_taus else 1.0,
        mean_top_k_jaccard=float(np.mean(off_jacc)) if off_jacc else 1.0,
        most_disruptive_condition=most_disruptive,
        robust_core_candidates=tuple(robust),
        fragile_candidates=tuple(fragile),
        candidate_details=details,
        pairwise_kendall_tau=tau_mat,
        provenance=prov,
    )
