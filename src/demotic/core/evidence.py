"""Typed Scientific Evidence & Claim Semantics (`demotic.core.evidence`).

Extends the unit-safety discipline of ``EnergyValue`` into **scientific meaning**:
every computational score, confidence metric, calibrated prediction, or experimental
measurement can declare:
- **What it actually is** (``EvidenceKind``): geometric descriptor, force-field energy,
  predictor confidence, thermodynamic estimate, calibrated assay prediction, or
  experimental observation.
- **What scope it has been validated on** (``ValidationScope``): unvalidated, synthetic
  decoys only, retrospective held-out, or prospective wet-lab.
- **Optimization lineage** (``optimized_by_generator``): flags Goodhart's Law bias when
  a score was directly optimized during candidate generation or automated repair so
  downstream agents know which evidence remains genuinely independent!
- **Experimental / structural conditions** (pH, temperature, construct, preparation).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

EvidenceKind = Literal[
    "geometric_descriptor",
    "force_field_energy",
    "predictor_confidence",
    "thermodynamic_estimate",
    "calibrated_assay_prediction",
    "experimental_observation",
]

ValidationScope = Literal[
    "unvalidated",
    "synthetic_decoys_only",
    "retrospective_held_out",
    "prospective_wet_lab",
]

ClaimStatus = Literal[
    "supported",
    "contradicted",
    "inconclusive",
    "outside_validated_scope",
]

ClaimTier = Literal[
    "supported_prediction",
    "descriptive_score",
    "no_supported_prediction",
]


@dataclass(frozen=True)
class PredictionScope:
    """Explicit domain, dataset, condition, and exclusion boundaries for a predictive claim."""

    endpoint: str
    validation_dataset: str = ""
    target_classes: tuple[str, ...] = ()
    model_version: str = ""
    preparation_version: str = ""
    validated_conditions: dict[str, object] = field(default_factory=dict)
    exclusions: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "endpoint": self.endpoint,
            "validation_dataset": self.validation_dataset,
            "target_classes": list(self.target_classes),
            "model_version": self.model_version,
            "preparation_version": self.preparation_version,
            "validated_conditions": dict(self.validated_conditions),
            "exclusions": list(self.exclusions),
            "missing_information": list(self.missing_information),
        }


@dataclass(frozen=True)
class ScopedPredictionReport:
    """Enforced three-tier prediction envelope preventing overclaiming outside validated scope."""

    name: str
    tier: ClaimTier
    raw_value: float
    unit: str
    calibrated_probability: float | None  # Strictly None unless tier == 'supported_prediction'
    abstention_reason: str | None
    scope: PredictionScope | None
    evidence_claim: EvidenceClaim
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tier": self.tier,
            "raw_value": round(float(self.raw_value), 5),
            "unit": self.unit,
            "calibrated_probability": (
                None if self.calibrated_probability is None else round(float(self.calibrated_probability), 5)
            ),
            "abstention_reason": self.abstention_reason,
            "scope": self.scope.to_dict() if self.scope is not None else None,
            "evidence_claim": self.evidence_claim.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def classify_claim_tier(
    claim: EvidenceClaim,
    *,
    scope: PredictionScope | None = None,
    in_applicability_domain: bool = True,
    calibrated_probability: float | None = None,
) -> ScopedPredictionReport:
    """Classify any computational/calibrated claim into supported_prediction, descriptive_score, or no_supported_prediction.

    Enforces the epistemic contract that fallback or out-of-domain predictions NEVER silently
    retain a calibrated experimental probability.
    """
    reasons: list[str] = []
    if not in_applicability_domain or claim.status == "outside_validated_scope":
        reasons.append("Query lies outside the validated applicability domain.")
    if claim.status == "contradicted":
        reasons.append("Underlying evidence claim is contradicted.")
    if scope is not None and scope.missing_information:
        reasons.append(f"Missing required scope information: {list(scope.missing_information)}.")

    if reasons:
        tier: ClaimTier = "no_supported_prediction"
        out_prob: float | None = None
        reason_str: str | None = " ".join(reasons)
    elif claim.supports_prospective_probability and (scope is None or bool(scope.validation_dataset)):
        tier = "supported_prediction"
        out_prob = (
            float(calibrated_probability)
            if calibrated_probability is not None
            else (float(claim.value) if 0.0 <= float(claim.value) <= 1.0 else None)
        )
        reason_str = None
    else:
        tier = "descriptive_score"
        out_prob = None
        reason_str = (
            "Calculation is available as a relative/descriptive score, but calibrated experimental "
            f"probability is not established (kind={claim.kind}, validation_scope={claim.validation_scope})."
        )

    prov = capture_provenance(
        input_sha256=hash_payload([claim.name, claim.value, tier, in_applicability_domain]),
        parameters={"tier": tier, "in_applicability_domain": in_applicability_domain},
    )
    return ScopedPredictionReport(
        name=claim.name,
        tier=tier,
        raw_value=float(claim.value),
        unit=claim.unit,
        calibrated_probability=out_prob,
        abstention_reason=reason_str,
        scope=scope,
        evidence_claim=claim,
        provenance=prov,
    )


@dataclass(frozen=True)
class EvidenceClaim:
    """Self-describing scientific claim carrying type, scope, conditions, uncertainty & bias lineage."""

    name: str
    value: float
    unit: str
    kind: EvidenceKind
    validation_scope: ValidationScope = "unvalidated"
    status: ClaimStatus = "inconclusive"
    uncertainty: float | None = None
    uncertainty_kind: str | None = None  # e.g. "std", "iqr", "ci95_halfwidth", "epistemic_gp_std"
    conditions: dict[str, object] = field(default_factory=dict)
    optimized_by_generator: bool = False  # True if generator/repairer actively maximized/minimized this metric
    applicable_domain: str = "general"
    notes: str = ""
    provenance: ProvenanceStamp | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.value)):
            raise ValueError(f"EvidenceClaim {self.name!r} requires finite value; got {self.value!r}.")
        if self.uncertainty is not None:
            u = float(self.uncertainty)
            if not math.isfinite(u) or u < 0.0:
                raise ValueError(
                    f"EvidenceClaim {self.name!r} requires finite non-negative uncertainty; got {self.uncertainty!r}."
                )

    @property
    def is_independent_evidence(self) -> bool:
        """True iff this claim was NOT directly optimized during generation/repair."""
        return not self.optimized_by_generator

    @property
    def supports_prospective_probability(self) -> bool:
        """True iff this claim is legitimately calibrated on held-out/prospective assay data."""
        return (
            self.kind in ("calibrated_assay_prediction", "experimental_observation")
            and self.validation_scope in ("retrospective_held_out", "prospective_wet_lab")
            and self.status != "outside_validated_scope"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": round(float(self.value), 5),
            "unit": self.unit,
            "kind": self.kind,
            "validation_scope": self.validation_scope,
            "status": self.status,
            "uncertainty": None if self.uncertainty is None else round(float(self.uncertainty), 5),
            "uncertainty_kind": self.uncertainty_kind,
            "conditions": dict(self.conditions),
            "optimized_by_generator": self.optimized_by_generator,
            "is_independent_evidence": self.is_independent_evidence,
            "supports_prospective_probability": self.supports_prospective_probability,
            "applicable_domain": self.applicable_domain,
            "notes": self.notes,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class EvidenceAuditReport:
    """Audit of a bundle of ``EvidenceClaim``s for Goodhart/optimization bias and validation gaps."""

    n_claims: int
    n_independent_claims: int
    n_optimized_claims: int
    n_prospective_calibrated: int
    n_contradicted: int
    n_outside_scope: int
    overall_status: ClaimStatus
    warnings: tuple[str, ...]
    claims: tuple[EvidenceClaim, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_claims": self.n_claims,
            "n_independent_claims": self.n_independent_claims,
            "n_optimized_claims": self.n_optimized_claims,
            "n_prospective_calibrated": self.n_prospective_calibrated,
            "n_contradicted": self.n_contradicted,
            "n_outside_scope": self.n_outside_scope,
            "overall_status": self.overall_status,
            "warnings": list(self.warnings),
            "claims": [c.to_dict() for c in self.claims],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def audit_evidence_claims(claims: Sequence[EvidenceClaim]) -> EvidenceAuditReport:
    """Evaluate whether a candidate's evidence bundle is independent, in-domain, and well-calibrated."""
    if not claims:
        raise ValueError("audit_evidence_claims requires at least one EvidenceClaim.")

    n_ind = sum(1 for c in claims if c.is_independent_evidence)
    n_opt = sum(1 for c in claims if c.optimized_by_generator)
    n_cal = sum(1 for c in claims if c.supports_prospective_probability)
    n_contra = sum(1 for c in claims if c.status == "contradicted")
    n_oos = sum(1 for c in claims if c.status == "outside_validated_scope")

    warnings: list[str] = []
    if n_opt > 0 and n_ind == 0:
        warnings.append(
            "Goodhart's Law risk: ALL supplied evidence claims were directly optimized during "
            "generation/repair. Acquire at least one independent orthogonal check (e.g., OpenMM, "
            "MLIP, solvation, or wet-lab assay) before advancing."
        )
    if n_cal == 0:
        warnings.append(
            "No claim is calibrated against held-out or prospective experimental outcomes; "
            "treat scores as relative rankings rather than calibrated wet-lab hit probabilities."
        )
    if n_oos > 0:
        oos_names = [c.name for c in claims if c.status == "outside_validated_scope"]
        warnings.append(f"Claims outside validated applicability domain: {oos_names}.")

    if n_contra > 0:
        overall: ClaimStatus = "contradicted"
    elif n_oos == len(claims):
        overall = "outside_validated_scope"
    elif n_ind > 0 and any(c.is_independent_evidence and c.status == "supported" for c in claims):
        overall = "supported"
    else:
        overall = "inconclusive"

    prov = capture_provenance(
        input_sha256=hash_payload([
            (c.name, round(float(c.value), 6), c.unit, c.kind, c.validation_scope, c.status, c.optimized_by_generator)
            for c in claims
        ]),
        parameters={"n_claims": len(claims), "n_independent": n_ind, "n_optimized": n_opt},
    )
    return EvidenceAuditReport(
        n_claims=len(claims),
        n_independent_claims=n_ind,
        n_optimized_claims=n_opt,
        n_prospective_calibrated=n_cal,
        n_contradicted=n_contra,
        n_outside_scope=n_oos,
        overall_status=overall,
        warnings=tuple(warnings),
        claims=tuple(claims),
        provenance=prov,
    )
