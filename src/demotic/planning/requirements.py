"""Compiler for Measurable Molecular Behaviour Requirements (`demotic.planning.requirements`).

Translates structured molecular behaviour specifications (selective binding, pH switching,
off-target/interferent rejection, kinetic release, thermal stability) into an auditable
evaluation plan that explicitly distinguishes:
1. Requirements evaluable in silico (and which Demotic engine provides evidence),
2. Requirements that **MUST** be measured experimentally (never hallucinated as computational passes),
3. Unsupported assumptions & explicit falsification criteria.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

ComparatorOp = Literal["<=", ">=", "<", ">"]
RequirementVerdict = Literal[
    "pass_in_silico",
    "fail_in_silico",
    "pass_experimental",
    "fail_experimental",
    "needs_experiment",
    "missing_evidence",
]


@dataclass(frozen=True)
class BehavioralRequirement:
    """Single measurable molecular behaviour requirement with unit, condition & falsification check."""

    req_id: str
    description: str
    observable: str  # e.g. "dG_separated", "ddg_ph_switch", "delta_spec", "tm_c", "k_off_s_inv"
    op: ComparatorOp
    threshold: float
    unit: str
    state_id: str = "bound"
    condition_summary: str = "pH 7.4, 298 K"
    evaluable_in_silico: bool = True
    recommended_engine: str = "InterfaceAnalyzer"
    required_experiment: str | None = None
    falsification_criterion: str = ""
    priority: Literal["hard_gate", "soft_objective"] = "hard_gate"

    def __post_init__(self) -> None:
        if self.op not in ("<=", ">=", "<", ">"):
            raise ValueError(
                f"BehavioralRequirement {self.req_id!r} op must be one of '<=', '>=', '<', '>'; got {self.op!r}."
            )
        if self.priority not in ("hard_gate", "soft_objective"):
            raise ValueError(
                f"BehavioralRequirement {self.req_id!r} priority must be 'hard_gate' or 'soft_objective', got {self.priority!r}."
            )

    def check_value(self, value: float) -> bool:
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
        raise ValueError(f"Invalid comparator {self.op!r}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "req_id": self.req_id,
            "description": self.description,
            "observable": self.observable,
            "criterion": f"{self.observable} {self.op} {self.threshold} {self.unit}",
            "state_id": self.state_id,
            "condition_summary": self.condition_summary,
            "evaluable_in_silico": self.evaluable_in_silico,
            "recommended_engine": self.recommended_engine,
            "required_experiment": self.required_experiment,
            "falsification_criterion": self.falsification_criterion,
            "priority": self.priority,
        }


@dataclass(frozen=True)
class CandidateRequirementEval:
    """Per-requirement evaluation status for one candidate design."""

    req_id: str
    observable: str
    verdict: RequirementVerdict
    observed_value: float | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "req_id": self.req_id,
            "observable": self.observable,
            "verdict": self.verdict,
            "observed_value": None
            if self.observed_value is None
            else round(self.observed_value, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RequirementPlanReport:
    """Compiled scientific execution plan separating computable checks from required wet-lab assays."""

    campaign_name: str
    n_requirements: int
    computable_requirements: tuple[BehavioralRequirement, ...]
    experimental_only_requirements: tuple[BehavioralRequirement, ...]
    required_states: tuple[str, ...]
    required_engines: tuple[str, ...]
    required_experiments: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def evaluate_candidate(
        self,
        observables: Mapping[str, float],
        *,
        experimental_observables: Mapping[str, float] | None = None,
    ) -> dict[str, object]:
        """Evaluate a candidate against ALL compiled requirements without pretending models replace assays."""
        exp_map = dict(experimental_observables or {})
        results: list[CandidateRequirementEval] = []
        all_reqs = self.computable_requirements + self.experimental_only_requirements

        for req in all_reqs:
            state_key = f"{req.state_id}:{req.observable}"
            if not req.evaluable_in_silico:
                lookup_key = state_key if state_key in exp_map else req.observable
                if lookup_key in exp_map:
                    v = float(exp_map[lookup_key])
                    passed = req.check_value(v)
                    results.append(
                        CandidateRequirementEval(
                            req_id=req.req_id,
                            observable=req.observable,
                            verdict="pass_experimental" if passed else "fail_experimental",
                            observed_value=v,
                            detail=f"Experimental value {v:.3g} {req.unit} vs {req.op} {req.threshold}.",
                        )
                    )
                else:
                    results.append(
                        CandidateRequirementEval(
                            req_id=req.req_id,
                            observable=req.observable,
                            verdict="needs_experiment",
                            observed_value=None,
                            detail=(
                                f"Cannot be verified in silico; requires experiment: "
                                f"{req.required_experiment or req.observable}."
                            ),
                        )
                    )
            else:
                lookup_key = state_key if state_key in observables else req.observable
                if lookup_key not in observables:
                    results.append(
                        CandidateRequirementEval(
                            req_id=req.req_id,
                            observable=req.observable,
                            verdict="missing_evidence",
                            observed_value=None,
                            detail=f"Run `{req.recommended_engine}` to evaluate `{req.observable}`.",
                        )
                    )
                else:
                    v = float(observables[lookup_key])
                    passed = req.check_value(v)
                    results.append(
                        CandidateRequirementEval(
                            req_id=req.req_id,
                            observable=req.observable,
                            verdict="pass_in_silico" if passed else "fail_in_silico",
                            observed_value=v,
                            detail=f"{req.observable}={v:.3g} {req.unit} vs {req.op} {req.threshold}.",
                        )
                    )

        n_fail = sum(1 for r in results if r.verdict in ("fail_in_silico", "fail_experimental"))
        n_exp = sum(1 for r in results if r.verdict == "needs_experiment")
        n_miss = sum(1 for r in results if r.verdict == "missing_evidence")
        if n_fail > 0:
            overall = "rejected"
        elif n_miss > 0:
            overall = "incomplete_in_silico"
        elif n_exp > 0:
            overall = "ready_for_experiment"
        else:
            overall = "all_verified"

        return {
            "campaign_name": self.campaign_name,
            "overall_status": overall,
            "n_failed": n_fail,
            "n_needs_experiment": n_exp,
            "n_missing_in_silico": n_miss,
            "evaluations": [r.to_dict() for r in results],
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_name": self.campaign_name,
            "n_requirements": self.n_requirements,
            "required_states": list(self.required_states),
            "required_engines": list(self.required_engines),
            "required_experiments": list(self.required_experiments),
            "computable_requirements": [r.to_dict() for r in self.computable_requirements],
            "experimental_only_requirements": [
                r.to_dict() for r in self.experimental_only_requirements
            ],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def compile_requirements(
    campaign_name: str,
    requirements: Sequence[BehavioralRequirement],
) -> RequirementPlanReport:
    """Compile measurable behavioural requirements into an auditable computation + experiment plan."""
    if not requirements:
        raise ValueError("compile_requirements requires at least one BehavioralRequirement.")

    comp = tuple(r for r in requirements if r.evaluable_in_silico)
    exp_only = tuple(r for r in requirements if not r.evaluable_in_silico)
    states = tuple(dict.fromkeys(r.state_id for r in requirements))
    engines = tuple(dict.fromkeys(r.recommended_engine for r in comp if r.recommended_engine))
    experiments = tuple(dict.fromkeys((r.required_experiment or r.observable) for r in exp_only))
    summary = (
        f"Available models can evaluate {len(comp)}/{len(requirements)} requirement(s) "
        f"(via {list(engines)}); {len(exp_only)} requirement(s) require experimental measurement "
        f"({list(experiments)})."
    )
    prov = capture_provenance(
        input_sha256=hash_payload([r.req_id for r in requirements]),
        parameters={"campaign_name": campaign_name, "n_requirements": len(requirements)},
        device="cpu",
    )
    return RequirementPlanReport(
        campaign_name=campaign_name,
        n_requirements=len(requirements),
        computable_requirements=comp,
        experimental_only_requirements=exp_only,
        required_states=states,
        required_engines=engines,
        required_experiments=experiments,
        summary=summary,
        provenance=prov,
    )
