"""Campaign-Level Strategic Decision Engine (`demotic.planning.decision`).

Answers the round-level orchestration question every autonomous agent and campaign lead faces:
**"Given my current cohort results, failure attribution, spec health, and remaining budget —
what should I do NEXT: repair the spec, confirm under-measured leads, repair packing defects,
run another cohort, advance to wet lab, escalate to a human, or stop?"**

Complements Demotic's tactical per-candidate ``plan_next_action`` (Knowledge Gradient VoI) with
campaign-level Bayesian decision theory:
- **Exact Beta-Binomial Yield Posterior**: updates a conservative prior ``Beta(1, 9)`` with
  observed cohort outcomes to compute exact posterior yield mean, 95% credible interval, and
  expected portfolio ``P(>=1 hit)`` lift from generating another cohort of ``M`` designs.
- **Anti-Winner's-Curse Confirmation Priority**: prioritizes cheap multi-draw confirmation and
  cross-family verification of under-measured passers/near-misses over blindly generating more
  single-draw cohorts.
- **Diminishing-Returns & Ceiling Escalation**: refuses infinite GPU loops when consecutive
  cohorts produce zero yield; escalates with causal failure evidence instead.
- **Foolproof Agent Integration**: emits ``next_tool_call`` naming the exact Demotic MCP tool
  and parameters to invoke next.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import beta as beta_dist

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

CampaignAction = Literal[
    "repair_spec",
    "confirm_candidates",
    "repair_designs",
    "run_next_cohort",
    "advance_to_wet_lab",
    "escalate_to_human",
    "stop_budget_exhausted",
]
DecisionConfidence = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class CampaignDecisionState(DemoticReport):
    """Compact quantitative state of an ongoing design campaign at a round boundary."""

    campaign_name: str = "campaign"
    n_cohorts_completed: int = 0
    n_designs_evaluated: int = 0
    n_confirmed_pass: int = 0
    n_under_measured_pass_or_near: int = 0
    n_repairable_packing_or_dev: int = 0
    n_cross_family_verified: int = 0
    confirmed_hit_probs: tuple[float, ...] = ()
    target_portfolio_hit_prob: float = 0.85
    target_min_confirmed: int = 3
    min_confirm_draws: int = 5
    spec_satisfiable: bool = True
    dominant_failure_cause: str | None = None
    dominant_failure_rate: float = 0.0
    consecutive_zero_yield_cohorts: int = 0
    max_zero_yield_cohorts: int = 3
    remaining_budget_usd: float = 1000.0
    cost_per_confirm_candidate_usd: float = 2.0
    cost_per_repair_candidate_usd: float = 1.0
    cost_per_cohort_usd: float = 50.0
    designs_per_cohort: int = 24
    cross_family_required: bool = True
    cohort_yield_history: tuple[tuple[int, int], ...] = ()  # ((n_pass, n_total), ...)
    min_gain_per_100usd: float = 0.02
    confirmed_similarity: float = 0.50
    confirmed_sequences: tuple[str, ...] = ()
    confirmed_similarity_matrix: tuple[tuple[float, ...], ...] | None = None
    estimated_true_positive_mean: float | None = None
    estimated_sigma_w: float | None = None

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["n_confirmed_sequences"] = len(self.confirmed_sequences)
        return d


@dataclass(frozen=True)
class CampaignDecisionOption:
    """Single evaluated strategic option with quantitative expected gain, cost, and feasibility."""

    action: CampaignAction
    expected_gain: float
    estimated_cost_usd: float
    gain_per_100usd: float
    affordable: bool
    confidence: DecisionConfidence
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "expected_gain": round(self.expected_gain, 5),
            "estimated_cost_usd": round(self.estimated_cost_usd, 2),
            "gain_per_100usd": round(self.gain_per_100usd, 5),
            "affordable": self.affordable,
            "confidence": self.confidence,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class CampaignDecisionReport(DemoticReport):
    """Structured strategic next-action recommendation with honest prior/posterior evidence & tool call."""

    campaign_name: str
    action: CampaignAction
    rationale: str
    expected_gain: float
    estimated_cost_usd: float
    confidence: DecisionConfidence
    current_portfolio_hit_prob: float
    evidence_basis: Literal["empirical_posterior", "prior_only"]
    n_cohorts_completed: int
    n_designs_evaluated: int
    n_confirmed_pass: int
    posterior_cohort_yield_mean: float | None = None
    posterior_cohort_yield_ci95: tuple[float, float] | None = None
    prior_cohort_yield_mean: float | None = None
    prior_cohort_yield_ci95: tuple[float, float] | None = None
    blocking_evidence: tuple[str, ...] = ()
    ranked_alternatives: tuple[CampaignDecisionOption, ...] = ()
    next_tool_call: dict[str, object] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def to_markdown(self) -> str:
        if (
            self.evidence_basis == "empirical_posterior"
            and self.posterior_cohort_yield_mean is not None
        ):
            ci = self.posterior_cohort_yield_ci95 or (0.0, 1.0)
            yield_line = (
                f"- **Posterior Cohort Yield Rate (n={self.n_designs_evaluated}):** "
                f"`{self.posterior_cohort_yield_mean:.1%}` (95% CrI `[{ci[0]:.1%}, {ci[1]:.1%}]`)"
            )
        else:
            p_mean = (
                self.prior_cohort_yield_mean if self.prior_cohort_yield_mean is not None else 0.1
            )
            p_ci = self.prior_cohort_yield_ci95 or (0.0, 1.0)
            yield_line = (
                f"- **Prior-Only Cohort Yield Rate (n=0 observations — NO empirical posterior yet):** "
                f"`{p_mean:.1%}` (95% prior interval `[{p_ci[0]:.1%}, {p_ci[1]:.1%}]`)"
            )
        lines = [
            f"# Demotic Campaign Decision Engine (`{self.campaign_name}`)",
            "",
            f"- **Recommended Action:** `{self.action.upper()}` (confidence=`{self.confidence}`, evidence_basis=`{self.evidence_basis}`)",
            f"- **Observations:** cohorts=`{self.n_cohorts_completed}`, designs=`{self.n_designs_evaluated}`, confirmed_pass=`{self.n_confirmed_pass}`",
            f"- **Rationale:** {self.rationale}",
            f"- **Expected Portfolio Gain:** `{self.expected_gain:+.4f}` | **Est. Cost:** `${self.estimated_cost_usd:.2f}`",
            f"- **Current Confirmed Portfolio P(>=1 hit):** `{self.current_portfolio_hit_prob:.1%}`",
            yield_line,
        ]
        if self.blocking_evidence:
            lines.extend(["", "## Blocking Evidence", ""])
            for ev in self.blocking_evidence:
                lines.append(f"- {ev}")
        if self.ranked_alternatives:
            lines.extend(
                [
                    "",
                    "## Evaluated Strategic Alternatives",
                    "",
                    "| Action | Exp. Gain | Cost ($) | Gain / $100 | Affordable | Confidence |",
                    "| :--- | ---: | ---: | ---: | :---: | :--- |",
                ]
            )
            for opt in self.ranked_alternatives:
                lines.append(
                    f"| `{opt.action}` | {opt.expected_gain:+.4f} | {opt.estimated_cost_usd:.2f} | "
                    f"{opt.gain_per_100usd:+.4f} | {'yes' if opt.affordable else 'no'} | `{opt.confidence}` |"
                )
        return "\n".join(lines)


def _pairwise_seq_identity(a: str, b: str) -> float:
    sa, sb = a.strip().upper(), b.strip().upper()
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    n_min = min(len(sa), len(sb))
    n_max = max(len(sa), len(sb))
    matches = sum(1 for x, y in zip(sa[:n_min], sb[:n_min], strict=True) if x == y)
    return float(matches) / float(n_max)


def _portfolio_hit_prob(
    probs: Sequence[float],
    n_fallback_confirmed: int,
    *,
    intra_cohort_correlation: float = 0.65,
    assumed_similarity: float = 0.50,
    confirmed_sequences: Sequence[str] = (),
    confirmed_similarity_matrix: Sequence[Sequence[float]] | None = None,
) -> float:
    """Compute correlated Gaussian-copula portfolio P(>=1 hit) (consistent with ``select_hit_portfolio``)."""
    clean: list[float] = []
    for p in probs:
        if isinstance(p, bool):
            raise ValueError(f"confirmed_hit_probs must not contain booleans, got {p!r}.")
        fp = float(p)
        if not math.isfinite(fp) or not (0.0 <= fp <= 1.0):
            raise ValueError(
                f"confirmed_hit_probs must contain only finite probabilities in [0, 1], got {p!r}."
            )
        clean.append(fp)
    n_missing = max(0, int(n_fallback_confirmed) - len(clean))
    all_p = clean + [0.35] * n_missing
    if not all_p:
        return 0.0
    if len(all_p) == 1:
        return float(all_p[0])
    from demotic.validation.funnel import evaluate_joint_hit_probability

    m = len(all_p)
    if confirmed_similarity_matrix is not None:
        sim = np.asarray(confirmed_similarity_matrix, dtype=np.float64)
        if sim.shape != (m, m):
            raise ValueError(
                f"confirmed_similarity_matrix must have shape ({m}, {m}), got {sim.shape}."
            )
        if not bool(np.all(np.isfinite(sim))):
            raise ValueError("confirmed_similarity_matrix must contain only finite numbers.")
        sim = np.clip(0.5 * (sim + sim.T), 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)
    elif confirmed_sequences and len(confirmed_sequences) >= m:
        sim = np.eye(m, dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                s_ij = _pairwise_seq_identity(confirmed_sequences[i], confirmed_sequences[j])
                sim[i, j] = sim[j, i] = s_ij
    else:
        sim = np.full((m, m), float(assumed_similarity), dtype=np.float64)
        np.fill_diagonal(sim, 1.0)
    return float(
        evaluate_joint_hit_probability(
            all_p,
            sim,
            correlation=float(intra_cohort_correlation),
            n_qmc_samples=2048,
            seed=42,
        )
    )


def recommend_campaign_action(state: CampaignDecisionState) -> CampaignDecisionReport:
    """Compute the optimal next strategic campaign action using Bayesian yield & portfolio math."""
    for fname, fval in (
        ("remaining_budget_usd", state.remaining_budget_usd),
        ("cost_per_confirm_candidate_usd", state.cost_per_confirm_candidate_usd),
        ("cost_per_repair_candidate_usd", state.cost_per_repair_candidate_usd),
        ("cost_per_cohort_usd", state.cost_per_cohort_usd),
        ("min_gain_per_100usd", state.min_gain_per_100usd),
        ("dominant_failure_rate", state.dominant_failure_rate),
    ):
        if isinstance(fval, bool) or not math.isfinite(float(fval)) or float(fval) < 0.0:
            raise ValueError(
                f"CampaignDecisionState.{fname} must be finite and >= 0, got {fval!r}."
            )
    if (
        isinstance(state.target_portfolio_hit_prob, bool)
        or not math.isfinite(float(state.target_portfolio_hit_prob))
        or not (0.0 < state.target_portfolio_hit_prob <= 1.0)
    ):
        raise ValueError(
            f"target_portfolio_hit_prob must be in (0, 1], got {state.target_portfolio_hit_prob}."
        )
    for cname, cval in (
        ("n_cohorts_completed", state.n_cohorts_completed),
        ("n_designs_evaluated", state.n_designs_evaluated),
        ("n_confirmed_pass", state.n_confirmed_pass),
        ("n_under_measured_pass_or_near", state.n_under_measured_pass_or_near),
        ("n_repairable_packing_or_dev", state.n_repairable_packing_or_dev),
        ("n_cross_family_verified", state.n_cross_family_verified),
        ("consecutive_zero_yield_cohorts", state.consecutive_zero_yield_cohorts),
    ):
        if isinstance(cval, bool) or int(cval) < 0:
            raise ValueError(
                f"CampaignDecisionState.{cname} must be a non-negative integer, got {cval!r}."
            )

    if (
        isinstance(state.confirmed_similarity, bool)
        or not math.isfinite(float(state.confirmed_similarity))
        or not (0.0 <= float(state.confirmed_similarity) <= 1.0)
    ):
        raise ValueError(
            f"confirmed_similarity must be in [0, 1], got {state.confirmed_similarity!r}."
        )
    p_curr = _portfolio_hit_prob(
        state.confirmed_hit_probs,
        state.n_confirmed_pass,
        assumed_similarity=float(state.confirmed_similarity),
        confirmed_sequences=state.confirmed_sequences,
        confirmed_similarity_matrix=state.confirmed_similarity_matrix,
    )
    # Effective remaining headroom accounts for BOTH probability shortfall AND count shortfall
    count_shortfall = max(
        0.0,
        (state.target_min_confirmed - state.n_confirmed_pass) / max(state.target_min_confirmed, 1),
    )
    prob_headroom = max(1.0 - p_curr, 0.25 * count_shortfall)
    gap = max(0.0, float(state.target_portfolio_hit_prob) - p_curr)

    # Exact Beta-Binomial yield distribution (weakly informative conservative Beta(1, 9) prior).
    # Never label a zero-observation Beta(1, 9) prior as an empirical posterior!
    if state.cohort_yield_history:
        tot_pass = sum(max(0, int(p)) for p, _t in state.cohort_yield_history)
        tot_eval = sum(max(0, int(t)) for _p, t in state.cohort_yield_history)
    else:
        tot_pass = int(state.n_confirmed_pass)
        tot_eval = max(int(state.n_designs_evaluated), tot_pass)
    tot_fail = max(0, tot_eval - tot_pass)
    alpha_post = 1.0 + tot_pass
    beta_post = 9.0 + tot_fail
    yield_mean = float(alpha_post / (alpha_post + beta_post))
    yield_ci95 = (
        float(beta_dist.ppf(0.025, alpha_post, beta_post)),
        float(beta_dist.ppf(0.975, alpha_post, beta_post)),
    )
    has_obs = tot_eval > 0
    evidence_basis: Literal["empirical_posterior", "prior_only"] = (
        "empirical_posterior" if has_obs else "prior_only"
    )
    post_mean: float | None = yield_mean if has_obs else None
    post_ci95: tuple[float, float] | None = yield_ci95 if has_obs else None
    prior_mean: float | None = None if has_obs else yield_mean
    prior_ci95: tuple[float, float] | None = None if has_obs else yield_ci95

    blocking: list[str] = []
    if not has_obs:
        blocking.append(
            "prior_only_no_observations: n_designs_evaluated=0 — yield estimate reflects the "
            "uninformative Beta(1, 9) prior, NOT empirical cohort observations."
        )
    options: list[CampaignDecisionOption] = []

    # 1. Pre-flight / systemic spec impossibility check (ALWAYS first — never burn GPU on impossible specs!)
    systemic_epitope_failure = (
        state.dominant_failure_cause == "epitope_targeting"
        and state.dominant_failure_rate >= 0.75
        and state.n_confirmed_pass == 0
        and state.n_designs_evaluated >= 8
    )
    if not state.spec_satisfiable or systemic_epitope_failure:
        reason_spec = (
            "Pre-flight design specification is UNSATISFIABLE (physical steric/burial/bound conflict)."
            if not state.spec_satisfiable
            else (
                f"Systemic epitope-targeting failure ({state.dominant_failure_rate:.0%} of "
                f"{state.n_designs_evaluated} designs drifted off-epitope with 0 confirmed passes): "
                "repair epitope/forbidden constraints before generating more designs."
            )
        )
        blocking.append(reason_spec)
        opt_spec = CampaignDecisionOption(
            action="repair_spec",
            expected_gain=max(gap, 0.50),
            estimated_cost_usd=0.01,
            gain_per_100usd=max(gap, 0.50) * 10000.0,
            affordable=True,
            confidence="high",
            rationale=reason_spec,
        )
        options.append(opt_spec)
        prov = capture_provenance(
            input_sha256=hash_payload(state.to_dict()),
            parameters={"action": "repair_spec", "campaign": state.campaign_name},
            device="cpu",
        )
        return CampaignDecisionReport(
            campaign_name=state.campaign_name,
            action="repair_spec",
            rationale=reason_spec,
            expected_gain=opt_spec.expected_gain,
            estimated_cost_usd=opt_spec.estimated_cost_usd,
            confidence="high",
            current_portfolio_hit_prob=p_curr,
            evidence_basis=evidence_basis,
            n_cohorts_completed=int(state.n_cohorts_completed),
            n_designs_evaluated=int(tot_eval),
            n_confirmed_pass=int(state.n_confirmed_pass),
            posterior_cohort_yield_mean=post_mean,
            posterior_cohort_yield_ci95=post_ci95,
            prior_cohort_yield_mean=prior_mean,
            prior_cohort_yield_ci95=prior_ci95,
            blocking_evidence=tuple(blocking),
            ranked_alternatives=(opt_spec,),
            next_tool_call={
                "tool": "repair_design_spec",
                "arguments": {"suggest_surface_substitutes": True},
            },
            provenance=prov,
        )

    # 2. Check if portfolio ALREADY meets wet-lab advancement criteria!
    need_xfamily = (
        state.cross_family_required
        and state.n_confirmed_pass > 0
        and state.n_cross_family_verified < min(state.n_confirmed_pass, state.target_min_confirmed)
    )
    ready_for_wet_lab = (
        state.n_confirmed_pass >= state.target_min_confirmed
        and p_curr >= state.target_portfolio_hit_prob
        and not need_xfamily
    )
    if ready_for_wet_lab:
        rationale_adv = (
            f"Campaign goal achieved: {state.n_confirmed_pass} confirmed design(s) "
            f"(cross-family verified={state.n_cross_family_verified}) reach portfolio "
            f"P(>=1 hit)={p_curr:.1%} >= target {state.target_portfolio_hit_prob:.1%}. "
            "Freeze predictions, export review dossier, and advance to wet-lab synthesis."
        )
        opt_adv = CampaignDecisionOption(
            action="advance_to_wet_lab",
            expected_gain=0.0,
            estimated_cost_usd=0.0,
            gain_per_100usd=0.0,
            affordable=True,
            confidence="high",
            rationale=rationale_adv,
        )
        prov = capture_provenance(
            input_sha256=hash_payload(state.to_dict()),
            parameters={"action": "advance_to_wet_lab", "campaign": state.campaign_name},
            device="cpu",
        )
        return CampaignDecisionReport(
            campaign_name=state.campaign_name,
            action="advance_to_wet_lab",
            rationale=rationale_adv,
            expected_gain=0.0,
            estimated_cost_usd=0.0,
            confidence="high",
            current_portfolio_hit_prob=p_curr,
            evidence_basis=evidence_basis,
            n_cohorts_completed=int(state.n_cohorts_completed),
            n_designs_evaluated=int(tot_eval),
            n_confirmed_pass=int(state.n_confirmed_pass),
            posterior_cohort_yield_mean=post_mean,
            posterior_cohort_yield_ci95=post_ci95,
            prior_cohort_yield_mean=prior_mean,
            prior_cohort_yield_ci95=prior_ci95,
            blocking_evidence=(),
            ranked_alternatives=(opt_adv,),
            next_tool_call={
                "tool": "export_campaign_dossier",
                "arguments": {"out_dir": "./dossier_out"},
            },
            provenance=prov,
        )

    # 3. Evaluate Option A: Confirm under-measured candidates or missing cross-family verification
    n_to_confirm = state.n_under_measured_pass_or_near + (
        max(
            0,
            min(state.n_confirmed_pass, state.target_min_confirmed) - state.n_cross_family_verified,
        )
        if need_xfamily
        else 0
    )
    if n_to_confirm > 0:
        n_batch = min(n_to_confirm, 8)
        cost_conf = max(0.01, float(n_batch) * float(state.cost_per_confirm_candidate_usd))
        # Expected true-confirmation rate after Winner's Curse shrinkage (~0.45) * per-confirmed hit prob (~0.35)
        p_effective_each = 0.45 * 0.35 if state.n_under_measured_pass_or_near > 0 else 0.25
        exp_gain_conf = float(prob_headroom * (1.0 - (1.0 - p_effective_each) ** n_batch))
        if need_xfamily:
            exp_gain_conf = max(exp_gain_conf, 0.15)
            blocking.append(
                f"{state.n_confirmed_pass - state.n_cross_family_verified} confirmed candidate(s) lack "
                "independent cross-family verification (echo-chamber gate active)."
            )
        else:
            blocking.append(
                f"{state.n_under_measured_pass_or_near} screening pass/near-miss candidate(s) have "
                f"< {state.min_confirm_draws} confirmation draws (Winner's Curse risk)."
            )
        options.append(
            CampaignDecisionOption(
                action="confirm_candidates",
                expected_gain=exp_gain_conf,
                estimated_cost_usd=cost_conf,
                gain_per_100usd=100.0 * exp_gain_conf / cost_conf,
                affordable=cost_conf <= state.remaining_budget_usd,
                confidence="high",
                rationale=(
                    f"Confirm {n_batch} existing under-measured/single-family candidate(s) with "
                    f">= {state.min_confirm_draws} draws & cross-family verification (${cost_conf:.2f}) "
                    "before spending on a new generative cohort."
                ),
            )
        )

    # 4. Evaluate Option B: Localized physics repair (`DesignRepairer`) for docked-but-badly-packed leads
    if state.n_repairable_packing_or_dev > 0:
        n_rep = min(state.n_repairable_packing_or_dev, 6)
        cost_rep = max(0.01, float(n_rep) * float(state.cost_per_repair_candidate_usd))
        p_rescue_hit = 0.30 * 0.35
        exp_gain_rep = float(prob_headroom * (1.0 - (1.0 - p_rescue_hit) ** n_rep))
        options.append(
            CampaignDecisionOption(
                action="repair_designs",
                expected_gain=exp_gain_rep,
                estimated_cost_usd=cost_rep,
                gain_per_100usd=100.0 * exp_gain_rep / cost_rep,
                affordable=cost_rep <= state.remaining_budget_usd,
                confidence="medium" if n_rep >= 2 else "low",
                rationale=(
                    f"Run closed-loop `DesignRepairer` on {n_rep} on-epitope design(s) with localized "
                    f"packing/clash/dBUNS/SAP defects (${cost_rep:.2f}) rather than discarding valid backbones."
                ),
            )
        )

    # 5. Evaluate Option C: Run another generative cohort (Bayesian Beta-Binomial yield lift)
    cost_coh = max(0.01, float(state.cost_per_cohort_usd))
    p_per_design_hit = yield_mean * 0.35
    exp_gain_coh = float(
        prob_headroom * (1.0 - (1.0 - p_per_design_hit) ** max(1, state.designs_per_cohort))
    )
    ceiling_hit = state.consecutive_zero_yield_cohorts >= state.max_zero_yield_cohorts
    if not ceiling_hit:
        yield_desc = (
            f"Bayesian yield posterior={yield_mean:.1%} (n={tot_eval})"
            if has_obs
            else f"Beta(1,9) prior={yield_mean:.1%} (n=0 observations, prior-only)"
        )
        options.append(
            CampaignDecisionOption(
                action="run_next_cohort",
                expected_gain=exp_gain_coh,
                estimated_cost_usd=cost_coh,
                gain_per_100usd=100.0 * exp_gain_coh / cost_coh,
                affordable=cost_coh <= state.remaining_budget_usd,
                confidence="medium" if state.n_cohorts_completed >= 1 else "low",
                rationale=(
                    f"Generate cohort #{state.n_cohorts_completed + 1} ({state.designs_per_cohort} designs, "
                    f"est. ${cost_coh:.2f}): {yield_desc} projects "
                    f"+{exp_gain_coh:.3f} portfolio P(>=1 hit) lift"
                    + (
                        f"; address dominant failure `{state.dominant_failure_cause}`."
                        if state.dominant_failure_cause
                        else "."
                    )
                ),
            )
        )
    else:
        blocking.append(
            f"{state.consecutive_zero_yield_cohorts} consecutive cohort(s) produced 0 confirmed passes "
            f"(>= ceiling {state.max_zero_yield_cohorts}; posterior yield={yield_mean:.1%})."
        )

    # Sort affordable options by ROI (gain_per_100usd), preferring confirmation over generation on ties
    priority_tie = {
        "repair_spec": 0,
        "confirm_candidates": 1,
        "repair_designs": 2,
        "run_next_cohort": 3,
        "advance_to_wet_lab": 4,
        "escalate_to_human": 5,
        "stop_budget_exhausted": 6,
    }
    options.sort(key=lambda o: (not o.affordable, -o.gain_per_100usd, priority_tie[o.action]))
    affordable_opts = [
        o for o in options if o.affordable and o.gain_per_100usd >= state.min_gain_per_100usd
    ]

    if affordable_opts:
        chosen = affordable_opts[0]
        next_cohort_args: dict[str, object] = {
            "rungs": [
                {"name": "screen", "n_draws": 2},
                {"name": "confirm", "n_draws": state.min_confirm_draws},
            ],
            "n_candidates": state.designs_per_cohort,
        }
        if state.estimated_true_positive_mean is not None:
            next_cohort_args["true_positive_mean"] = float(state.estimated_true_positive_mean)
        if state.estimated_sigma_w is not None:
            next_cohort_args["sigma_w"] = float(state.estimated_sigma_w)
        if state.estimated_true_positive_mean is None or state.estimated_sigma_w is None:
            next_cohort_args["calibration_required"] = (
                "Estimate true_positive_mean and sigma_w from your target's `check_reproducibility` / "
                "`analyze_icc_variance` audit before calling `plan_funnel`."
            )
        tool_map: dict[CampaignAction, dict[str, object]] = {
            "confirm_candidates": {
                "tool": "screen_and_confirm",
                "arguments": {"min_confirm_draws": state.min_confirm_draws},
            },
            "repair_designs": {"tool": "repair_pose", "arguments": {"max_mutations": 2}},
            "run_next_cohort": {
                "tool": "plan_funnel",
                "arguments": next_cohort_args,
            },
        }
        next_call = tool_map.get(chosen.action, {"tool": "guided_triage", "arguments": {}})
        prov = capture_provenance(
            input_sha256=hash_payload(state.to_dict()),
            parameters={"action": chosen.action, "campaign": state.campaign_name},
            device="cpu",
        )
        return CampaignDecisionReport(
            campaign_name=state.campaign_name,
            action=chosen.action,
            rationale=chosen.rationale,
            expected_gain=chosen.expected_gain,
            estimated_cost_usd=chosen.estimated_cost_usd,
            confidence=chosen.confidence,
            current_portfolio_hit_prob=p_curr,
            evidence_basis=evidence_basis,
            n_cohorts_completed=int(state.n_cohorts_completed),
            n_designs_evaluated=int(tot_eval),
            n_confirmed_pass=int(state.n_confirmed_pass),
            posterior_cohort_yield_mean=post_mean,
            posterior_cohort_yield_ci95=post_ci95,
            prior_cohort_yield_mean=prior_mean,
            prior_cohort_yield_ci95=prior_ci95,
            blocking_evidence=tuple(blocking),
            ranked_alternatives=tuple(options),
            next_tool_call=next_call,
            provenance=prov,
        )

    # Distinguish true budget exhaustion vs diminishing returns / structural ceiling
    any_affordable_at_all = any(o.affordable for o in options)
    if ceiling_hit or any_affordable_at_all:
        esc_reason = (
            (
                f"Escalate to human scientist: {state.consecutive_zero_yield_cohorts} consecutive zero-yield "
                f"cohorts ({state.n_designs_evaluated} designs) indicate a structural/scaffold/target bottleneck"
                + (
                    f" dominated by `{state.dominant_failure_cause}` ({state.dominant_failure_rate:.0%})."
                    if state.dominant_failure_cause
                    else "."
                )
            )
            if ceiling_hit
            else (
                f"Escalate to human scientist: remaining compute options fall below diminishing-returns "
                f"ROI floor (min_gain_per_100usd={state.min_gain_per_100usd:.3f}) despite ${state.remaining_budget_usd:.2f} "
                f"budget remaining; review confirmed leads ({state.n_confirmed_pass}) or revise strategy."
            )
        )
        esc_opt = CampaignDecisionOption(
            action="escalate_to_human",
            expected_gain=0.0,
            estimated_cost_usd=0.0,
            gain_per_100usd=0.0,
            affordable=True,
            confidence="high",
            rationale=esc_reason,
        )
        prov = capture_provenance(
            input_sha256=hash_payload(state.to_dict()),
            parameters={"action": "escalate_to_human", "campaign": state.campaign_name},
            device="cpu",
        )
        return CampaignDecisionReport(
            campaign_name=state.campaign_name,
            action="escalate_to_human",
            rationale=esc_reason,
            expected_gain=0.0,
            estimated_cost_usd=0.0,
            confidence="high",
            current_portfolio_hit_prob=p_curr,
            evidence_basis=evidence_basis,
            n_cohorts_completed=int(state.n_cohorts_completed),
            n_designs_evaluated=int(tot_eval),
            n_confirmed_pass=int(state.n_confirmed_pass),
            posterior_cohort_yield_mean=post_mean,
            posterior_cohort_yield_ci95=post_ci95,
            prior_cohort_yield_mean=prior_mean,
            prior_cohort_yield_ci95=prior_ci95,
            blocking_evidence=tuple(blocking),
            ranked_alternatives=tuple([esc_opt, *options]),
            next_tool_call={
                "tool": "export_campaign_dossier",
                "arguments": {"out_dir": "./dossier_out"},
            },
            provenance=prov,
        )

    stop_reason = (
        f"Stop compute: remaining budget (${state.remaining_budget_usd:.2f}) is insufficient to fund "
        f"any candidate action. Export dossier with {state.n_confirmed_pass} confirmed candidate(s) "
        f"(P(>=1 hit)={p_curr:.1%})."
    )
    stop_opt = CampaignDecisionOption(
        action="stop_budget_exhausted",
        expected_gain=0.0,
        estimated_cost_usd=0.0,
        gain_per_100usd=0.0,
        affordable=True,
        confidence="high",
        rationale=stop_reason,
    )
    prov = capture_provenance(
        input_sha256=hash_payload(state.to_dict()),
        parameters={"action": "stop_budget_exhausted", "campaign": state.campaign_name},
        device="cpu",
    )
    return CampaignDecisionReport(
        campaign_name=state.campaign_name,
        action="stop_budget_exhausted",
        rationale=stop_reason,
        expected_gain=0.0,
        estimated_cost_usd=0.0,
        confidence="high",
        current_portfolio_hit_prob=p_curr,
        evidence_basis=evidence_basis,
        n_cohorts_completed=int(state.n_cohorts_completed),
        n_designs_evaluated=int(tot_eval),
        n_confirmed_pass=int(state.n_confirmed_pass),
        posterior_cohort_yield_mean=post_mean,
        posterior_cohort_yield_ci95=post_ci95,
        prior_cohort_yield_mean=prior_mean,
        prior_cohort_yield_ci95=prior_ci95,
        blocking_evidence=tuple(blocking),
        ranked_alternatives=tuple([stop_opt, *options]),
        next_tool_call={
            "tool": "export_campaign_dossier",
            "arguments": {"out_dir": "./dossier_out"},
        },
        provenance=prov,
    )


# Concise ergonomic alias matching `next_action(state)` API sketch
next_action = recommend_campaign_action
