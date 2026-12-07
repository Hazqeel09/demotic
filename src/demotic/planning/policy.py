"""Orthogonal Acceptance Policy & Goodhart's Law Guard (`demotic.planning.policy`).

Prevents optimizing a single proxy metric at the expense of physical validity or orthogonal
predictors: an improvement of ``+0.10 ipSAE`` that degrades Connolly ``Sc``, increases
buried unsatisfied polar atoms, or disagrees across orthogonal predictors is automatically
rejected with explicit, machine-actionable reasons.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.validation.consensus import PredictorConsensusReport

Direction = Literal["max", "min"]


@dataclass(frozen=True)
class MetricRule:
    """Single directional acceptance or non-regression rule for ``SelectionPolicy``."""

    name: str
    direction: Direction = "max"
    min_gain: float = 0.0  # minimum oriented improvement required (positive = must improve)
    max_regression: float = 0.0  # maximum oriented degradation tolerated (>= 0)

    def __post_init__(self) -> None:
        if self.direction not in ("max", "min"):
            raise ValueError(
                f"MetricRule {self.name!r} direction must be 'max' or 'min', got {self.direction!r}."
            )


@dataclass(frozen=True)
class VetoRule:
    """Hard biophysical safety veto (e.g. clashscore <= 15, delta_unsat_hbonds <= 3)."""

    name: str
    op: Literal["<=", ">=", "<", ">"] = "<="
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if self.op not in ("<=", ">=", "<", ">"):
            raise ValueError(
                f"VetoRule {self.name!r} op must be one of '<=', '>=', '<', '>'; got {self.op!r}."
            )

    def passes(self, value: float) -> bool:
        v = float(value)
        if not math.isfinite(v):
            return False
        if self.op == "<=":
            return v <= self.threshold
        if self.op == ">=":
            return v >= self.threshold
        if self.op == "<":
            return v < self.threshold
        if self.op == ">":
            return v > self.threshold
        raise ValueError(f"Invalid VetoRule comparator {self.op!r}.")


@dataclass(frozen=True)
class SelectionPolicy:
    """Composable Goodhart-safe candidate acceptance policy requiring orthogonal corroboration."""

    primary_rules: tuple[MetricRule, ...] = ()
    orthogonal_rules: tuple[MetricRule, ...] = ()
    vetoes: tuple[VetoRule, ...] = ()
    require_n_orthogonal_non_regressing: int = 0
    require_n_orthogonal_improving: int = 0
    max_predictor_disagreement_js: float | None = 0.25
    reject_if_missing_orthogonal: bool = False


@dataclass(frozen=True)
class AcceptanceDecisionReport:
    """Auditable accept/reject verdict with exact Goodhart drift & veto diagnostics."""

    accepted: bool
    goodhart_warning: bool
    reasons: tuple[str, ...]
    deltas: dict[str, float]  # oriented delta (> 0 ALWAYS means improvement)
    veto_failures: tuple[str, ...] = ()
    n_orthogonal_evaluated: int = 0
    n_orthogonal_non_regressing: int = 0
    n_orthogonal_improving: int = 0
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "goodhart_warning": self.goodhart_warning,
            "reasons": list(self.reasons),
            "deltas": {k: round(v, 5) for k, v in self.deltas.items()},
            "veto_failures": list(self.veto_failures),
            "n_orthogonal_evaluated": self.n_orthogonal_evaluated,
            "n_orthogonal_non_regressing": self.n_orthogonal_non_regressing,
            "n_orthogonal_improving": self.n_orthogonal_improving,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _oriented_delta(base_val: float, cand_val: float, direction: Direction) -> float:
    if direction == "max":
        return cand_val - base_val
    if direction == "min":
        return base_val - cand_val
    raise ValueError(f"Invalid direction {direction!r}; expected 'max' or 'min'.")


def accept_improvement(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    policy: SelectionPolicy,
    *,
    consensus: PredictorConsensusReport | None = None,
) -> AcceptanceDecisionReport:
    """Decide whether ``candidate`` represents a genuine, Goodhart-safe improvement over ``baseline``."""
    reasons: list[str] = []
    veto_failures: list[str] = []
    deltas: dict[str, float] = {}
    accepted = True
    primary_passed = True

    # 1. Hard vetoes on candidate
    for v in policy.vetoes:
        if v.name not in candidate:
            accepted = False
            msg = f"Veto metric `{v.name}` missing from candidate scores."
            veto_failures.append(msg)
            reasons.append(msg)
            continue
        val = float(candidate[v.name])
        if not v.passes(val):
            accepted = False
            msg = f"Hard veto failed: `{v.name}`={val:.3f} violates `{v.op} {v.threshold}`."
            veto_failures.append(msg)
            reasons.append(msg)

    # 2. Primary gain rules
    for rule in policy.primary_rules:
        if rule.name not in baseline or rule.name not in candidate:
            accepted = False
            primary_passed = False
            reasons.append(f"Primary metric `{rule.name}` missing from baseline or candidate.")
            continue
        d = _oriented_delta(float(baseline[rule.name]), float(candidate[rule.name]), rule.direction)
        deltas[rule.name] = d
        if not math.isfinite(d) or d < rule.min_gain:
            accepted = False
            primary_passed = False
            reasons.append(
                f"Primary metric `{rule.name}` oriented gain {d:+.4f} failed (non-finite or < min_gain {rule.min_gain:+.4f})."
            )

    # 3. Orthogonal corroboration rules (Goodhart guard!)
    n_orth_eval = 0
    n_orth_non_reg = 0
    n_orth_impr = 0
    orth_regressions: list[str] = []
    for rule in policy.orthogonal_rules:
        if rule.name not in baseline or rule.name not in candidate:
            if policy.reject_if_missing_orthogonal:
                accepted = False
                reasons.append(
                    f"Orthogonal metric `{rule.name}` missing from baseline or candidate."
                )
            continue
        n_orth_eval += 1
        d = _oriented_delta(float(baseline[rule.name]), float(candidate[rule.name]), rule.direction)
        deltas[rule.name] = d
        if not math.isfinite(d):
            orth_regressions.append(f"Orthogonal metric `{rule.name}` is non-finite ({d!r}).")
        elif d >= -rule.max_regression:
            n_orth_non_reg += 1
        else:
            orth_regressions.append(
                f"Orthogonal metric `{rule.name}` regressed by {d:+.4f} (max allowed -{rule.max_regression:.4f})."
            )
        if math.isfinite(d) and d >= rule.min_gain and d > 0.0:
            n_orth_impr += 1

    if orth_regressions:
        accepted = False
        reasons.extend(orth_regressions)

    if n_orth_non_reg < policy.require_n_orthogonal_non_regressing:
        accepted = False
        reasons.append(
            f"Only {n_orth_non_reg}/{policy.require_n_orthogonal_non_regressing} orthogonal metrics "
            "passed non-regression check."
        )
    if n_orth_impr < policy.require_n_orthogonal_improving:
        accepted = False
        reasons.append(
            f"Only {n_orth_impr}/{policy.require_n_orthogonal_improving} orthogonal metrics improved."
        )

    # 4. Cross-predictor consensus disagreement guard (None or non-finite JS fails closed!)
    consensus_disagreed = False
    if consensus is not None and policy.max_predictor_disagreement_js is not None:
        raw_js = consensus.js_divergence
        js_val = float(raw_js) if raw_js is not None else float("nan")
        if (
            raw_js is None
            or not math.isfinite(js_val)
            or js_val > policy.max_predictor_disagreement_js
            or consensus.disagreement_flag
        ):
            accepted = False
            consensus_disagreed = True
            js_str = "None (missing/uncomputable)" if raw_js is None else f"{js_val:.3f}"
            reasons.append(
                f"Cross-predictor disagreement detected (JS={js_str} vs max "
                f"{policy.max_predictor_disagreement_js:.3f}); primary gain is not corroborated."
            )

    goodhart_warning = bool(
        primary_passed
        and policy.primary_rules
        and (bool(orth_regressions) or bool(veto_failures) or consensus_disagreed)
    )
    if accepted and not reasons:
        reasons.append(
            f"Accepted: cleared all {len(policy.primary_rules)} primary, {n_orth_eval} orthogonal, "
            f"and {len(policy.vetoes)} veto checks."
        )

    prov = capture_provenance(
        input_sha256=hash_payload({"baseline": dict(baseline), "candidate": dict(candidate)}),
        parameters={
            "n_primary": len(policy.primary_rules),
            "n_orthogonal": len(policy.orthogonal_rules),
            "n_vetoes": len(policy.vetoes),
            "accepted": accepted,
            "goodhart_warning": goodhart_warning,
        },
        device="cpu",
    )
    return AcceptanceDecisionReport(
        accepted=accepted,
        goodhart_warning=goodhart_warning,
        reasons=tuple(reasons),
        deltas=deltas,
        veto_failures=tuple(veto_failures),
        n_orthogonal_evaluated=n_orth_eval,
        n_orthogonal_non_regressing=n_orth_non_reg,
        n_orthogonal_improving=n_orth_impr,
        provenance=prov,
    )
