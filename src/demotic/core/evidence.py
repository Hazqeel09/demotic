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

import dataclasses
import difflib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import sanitize_json_value
from demotic.types import EpistemicTypeError, MethodFidelity, ValidationScope

EvidenceKind = Literal[
    "geometric_descriptor",
    "force_field_energy",
    "predictor_confidence",
    "thermodynamic_estimate",
    "calibrated_assay_prediction",
    "experimental_observation",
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
                None
                if self.calibrated_probability is None
                else round(float(self.calibrated_probability), 5)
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
    elif claim.supports_prospective_probability and (
        scope is None or bool(scope.validation_dataset)
    ):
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
        device="cpu",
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
    optimized_by_generator: bool = (
        False  # True if generator/repairer actively maximized/minimized this metric
    )
    applicable_domain: str = "general"
    notes: str = ""
    provenance: ProvenanceStamp | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.value)):
            raise ValueError(
                f"EvidenceClaim {self.name!r} requires finite value; got {self.value!r}."
            )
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
        input_sha256=hash_payload(
            [
                (
                    c.name,
                    round(float(c.value), 6),
                    c.unit,
                    c.kind,
                    c.validation_scope,
                    c.status,
                    c.optimized_by_generator,
                )
                for c in claims
            ]
        ),
        parameters={"n_claims": len(claims), "n_independent": n_ind, "n_optimized": n_opt},
        device="cpu",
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


# ---------------------------------------------------------------------------
# Self-Certifying Glass-Box Method Provenance Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodProvenance:
    """Explicit fidelity, citation, approximation, and validation-anchor metadata carried by Demotic results.

    Prevents any metric or heuristic proxy from overclaiming equivalence to a published software
    package or experimental calibration:
      - ``"faithful"``: implements the exact published algorithm/formula and is anchored against at least
        one published quantitative reference value (``reference_anchors`` required).
      - ``"approximate"``: physically derived closed-form approximation with explicit physical
        assumptions documented in ``known_approximations``.
      - ``"inspired_by"``: parametric/heuristic proxy inspired by a published concept; never claims
        equivalence to the original software or trained model.
      - ``"rank_ordinal"``: ordinal rank proxy with no continuous calibrated biological/physical unit.
    """

    method_id: str
    named_method: str
    citation: str
    fidelity: MethodFidelity
    validation_scope: ValidationScope
    known_approximations: tuple[str, ...] = ()
    reference_anchors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.method_id or not self.method_id.strip():
            raise ValueError("MethodProvenance.method_id must be non-empty.")
        if self.fidelity == "faithful" and not self.reference_anchors:
            raise ValueError(
                f"MethodProvenance {self.method_id!r} claims fidelity='faithful' but declares no reference_anchors."
            )
        if self.fidelity in ("approximate", "inspired_by") and not self.known_approximations:
            raise ValueError(
                f"MethodProvenance {self.method_id!r} with fidelity={self.fidelity!r} must disclose known_approximations."
            )
        if self.fidelity == "rank_ordinal" and self.validation_scope == "prospective_wet_lab":
            raise ValueError(
                f"MethodProvenance {self.method_id!r} with fidelity='rank_ordinal' cannot claim prospective_wet_lab scope."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "named_method": self.named_method,
            "citation": self.citation,
            "fidelity": self.fidelity,
            "validation_scope": self.validation_scope,
            "known_approximations": list(self.known_approximations),
            "reference_anchors": list(self.reference_anchors),
        }


METHOD_PROVENANCE_REGISTRY: dict[str, MethodProvenance] = {
    "connolly_sc": MethodProvenance(
        method_id="connolly_sc",
        named_method="Connolly Molecular-Surface Shape Complementarity (Sc)",
        citation="Lawrence & Colman (1993) J. Mol. Biol. 234:946-950",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Discrete Fibonacci dot density (default 15 dots/A^2) on Connolly probe radius 1.7 A.",
        ),
        reference_anchors=(
            "2PTC trypsin-BPTI Sc=0.7657 vs Lawrence & Colman (1993) reference Sc=0.76",
            "1STP streptavidin-biotin Sc=0.7892",
        ),
    ),
    "void_packing_score": MethodProvenance(
        method_id="void_packing_score",
        named_method="Multi-Probe Interstitial Void Packing Score",
        citation="Inspired by Sheffler & Baker (2009) Protein Sci. 18:229-239 (PackStat concept)",
        fidelity="inspired_by",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "Uses an analytical exponential map exp(-5 * void_frac) over 8 spherical probe radii (0.3-3.0 A) "
            "rather than Rosetta's 30-probe SVM-trained PackStat classifier.",
            "Not numerically interchangeable with Rosetta PackStat; use for relative cavity ranking.",
        ),
    ),
    "screened_debye_huckel_thole": MethodProvenance(
        method_id="screened_debye_huckel_thole",
        named_method="Solvent-Screened Debye-Huckel Electrostatics + Two-Body Thole-Damped First-Order Polarization",
        citation="Debye & Huckel (1923); Thole (1981) Chem. Phys. 59:341-350; Manning (1969) J. Chem. Phys. 51:924",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uniform effective protein dielectric (default eps=16.0) for pair Coulomb scaling with bulk aqueous "
            "solvent Debye screening length lambda_D = 3.04 / sqrt(I) A (7.85 A at 150 mM, 298 K).",
            "First-order (non-self-consistent) isotropic induced-dipole polarization using two-body Thole "
            "reduced distance u_ij = r_ij / (alpha_i * alpha_j)^(1/6); does not solve full coupled SCF dipole tensors.",
            "Henderson-Hasselbalch residue-level formal charges at specified pH rather than continuum Poisson-Boltzmann pKa shifts.",
        ),
        reference_anchors=(
            "Bulk aqueous Debye length lambda_D=7.849 A at I=0.15 M, T=298 K (textbook 7.85 A)",
            "Manning critical condensation xi = l_B / b = 4.18 for B-DNA (b=1.7 A, l_B=7.1 A) -> 76% charge condensation",
        ),
    ),
    "geometric_cavity_water": MethodProvenance(
        method_id="geometric_cavity_water",
        named_method="Wesson-Eisenberg ASP Desolvation + Geometric Interfacial Cavity Water Heuristic",
        citation="Wesson & Eisenberg (1992) Protein Sci. 1:227; cavity heuristics inspired by inhomogeneous solvation concepts",
        fidelity="inspired_by",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "ASP desolvation follows Wesson & Eisenberg (1992) atomic solvation parameters.",
            "Enclosed interfacial cavity penalties (-1.25 bridging, -0.25 polar-satisfied, +1.85 apolar-frustrated kcal/mol/water) "
            "are fast geometric H-bond-contact heuristics, NOT explicit-MD WaterMap/GIST inhomogeneous solvation thermodynamics.",
        ),
    ),
    "rosetta_beta2016": MethodProvenance(
        method_id="rosetta_beta2016",
        named_method="Rosetta beta2016 All-Atom Score Function (tmol GPU implementation)",
        citation="Alford et al. (2017) JCTC 13:3031; tmol differentiable Rosetta physics kernel",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Statistical/physical Rosetta Energy Units (REU); not directly convertible to kcal/mol.",
        ),
        reference_anchors=(
            "1BRS barnase-barstar top-5 alanine-scan hotspots match Schreiber & Fersht (1995) 5/5",
        ),
    ),
    "interface_confidence_suite": MethodProvenance(
        method_id="interface_confidence_suite",
        named_method="Interface Confidence Suite (Dunbrack ipSAE v4, Zhu pDockQ2, Bryant pDockQ, Kim LIS)",
        citation="Dunbrack (2025) ipSAE; Zhu et al. (2023) Bioinformatics 39:btad424; Bryant et al. (2022) Nat. Commun.; Kim et al. (2024) LIS",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Evaluates the exact published analytical formulas over user-supplied PAE/pLDDT arrays; "
            "accuracy on a novel target depends on the upstream structure predictor calibration.",
        ),
        reference_anchors=(
            "pDockQ2 sigmoid L=1.31, x0=84.733, k=0.075, b=0.005, d0=10.0 A (Zhu et al. 2023)",
            "pDockQ sigmoid L=0.724, x0=152.611, k=0.052, b=0.018 (Bryant et al. 2022)",
        ),
    ),
    "hla_supertype_pssm": MethodProvenance(
        method_id="hla_supertype_pssm",
        named_method="11-Supertype Anchor-Pocket MHC-I/II PSSM Immunogenicity Screen",
        citation="Inspired by Sidney et al. (2008) BMC Immunol. 9:1 & Zeng/Baker/Liu EPIC (bioRxiv 2026)",
        fidelity="inspired_by",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "Built-in scorer uses calibrated anchor-pocket log-odds PSSMs over 11 global HLA supertypes "
            "rather than a neural MHC presentation model (plug an EPICBackend for neural scoring).",
        ),
    ),
    "krogh_thiele_tme": MethodProvenance(
        method_id="krogh_thiele_tme",
        named_method="Krogh/Thiele Binding-Site-Barrier Penetration & Spatial TME Graph",
        citation="Thurber, Schmidt & Wittrup (2008) Adv. Drug Deliv. Rev. 60:1421; Fisher (1937) / KPP",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Steady-state Krogh cylinder binding-site-barrier penetration depth R_pen = sqrt(2*D_eff*C_wall/(k_e*Ag)) "
            "assuming homogeneous interstitial diffusivity D_eff and uniform perivascular capillary void fraction.",
        ),
        reference_anchors=(
            "IgG ~100 um perivascular halo vs miniprotein >200 um tumor penetration at ~200 nM antigen (Thurber & Wittrup 2008)",
        ),
    ),
    "cellgemma_expression_decoder": MethodProvenance(
        method_id="cellgemma_expression_decoder",
        named_method="Two-Stage CellGemma + Fitted ExpressionDecoder (Linear / MLP / Per-Gene BMA RKHS)",
        citation="Google DeepMind CellGemma (google/cellgemma-e4b); Shen & Louis (1998) JRSS-B Constrained Bayes",
        fidelity="approximate",
        validation_scope="unvalidated",
        known_approximations=(
            "Continuous LFC/TPM predictions require an explicitly fitted or loaded Stage-2 ExpressionDecoder "
            "(linear/MLP/BMA-RKHS weights) calibrated on perturbation transcriptomics; defaults to "
            "validation_scope='unvalidated' until verified on a held-out split.",
        ),
    ),
    "cellgemma_rank_ordinal": MethodProvenance(
        method_id="cellgemma_rank_ordinal",
        named_method="Stage-1 CellGemma Ranked Residual Token Ordinal Proxy (No Stage-2 Decoder Attached)",
        citation="Google DeepMind CellGemma Stage-1 autoregressive residual tokens",
        fidelity="rank_ordinal",
        validation_scope="unvalidated",
        known_approximations=(
            "Converts discrete Stage-1 +GENE/-GENE token rank into bounded [-1, +1] ordinal scores without a "
            "Stage-2 ExpressionDecoder; magnitudes are NOT continuous log2 fold-changes.",
        ),
    ),
    "cellgemma_mechanistic_ppi": MethodProvenance(
        method_id="cellgemma_mechanistic_ppi",
        named_method="Cell-State-Gated 3-Hop Signed Regulatory & PPI Graph Propagator",
        citation="Literature-curated MAPK/MITF/GPNMB, IFNG/JAK-STAT, EGFR/MET/AXL bypass circuits",
        fidelity="inspired_by",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "Zero-dependency deterministic regulatory-graph prior over ~65 curated oncology/immune genes; "
            "useful for rapid mechanistic hypothesis screening when google/cellgemma-e4b weights are absent.",
        ),
    ),
    "preregistered_fgl_eprocess": MethodProvenance(
        method_id="preregistered_fgl_eprocess",
        named_method="Order-Invariant Bounded-Betting Mixture Capital Paired E-Process",
        citation="Waudby-Smith & Ramdas (2024) JRSS-B 86:1-27; Howard et al. (2021) Ann. Stat. 49:1055",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Integrates exact linear betting factors 1 + lambda * z_i over a deterministic grid of "
            "lambda in [0, 1) on bounded rescaled differences z_i in [-1, 1], giving an exact "
            "permutation-invariant nonnegative supermartingale under H0: E[d_i] <= 0.",
        ),
        reference_anchors=(
            "Exact supermartingale validity E[E_n] <= 1 under H0: E[d_i] <= 0 with Ville P(sup_t E_t >= 1/alpha) <= alpha even on skewed bounded nulls",
        ),
    ),
    "molprobity_clashscore": MethodProvenance(
        method_id="molprobity_clashscore",
        named_method="MolProbity-Style Non-Bonded Steric Clashscore (All-Atom & Heavy-Atom Modes)",
        citation="Word et al. (1999) J. Mol. Biol. 285:1735; Williams et al. (2018) Protein Sci. 27:293",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uses exact 1-2/1-3/1-4 covalent exclusion CSR graph and 0.40 A overlap threshold (0.60 A H-bond allowance), "
            "but hydrogens built by tmol do not undergo Reduce-style Asn/Gln/His flip optimization; use heavy_atoms_only=True "
            "for un-reduced crystallographic coordinates.",
        ),
        reference_anchors=(
            "Matches independent scipy cKDTree non-bonded overlap evaluation identically on 1BRS and 2PTC",
        ),
    ),
    "ramachandran_lovell_approx": MethodProvenance(
        method_id="ramachandran_lovell_approx",
        named_method="5-Class Rectangular Lovell-Inspired Ramachandran Classifier",
        citation="Inspired by Lovell et al. (2003) Proteins 50:437-450 (Richardson Top8000)",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uses axis-aligned rectangular favored/allowed regions across 5 residue classes (general, Ile/Val, pre-Pro, Pro, Gly) "
            "rather than kernel-density Top8000 probability contours; cis X-Pro peptide bonds are indexed to residue i+1.",
        ),
        reference_anchors=(
            "1VFB crystal structure: 0 non-Pro cis peptide bonds (Ser7-Pro8 and Thr94-Pro95 correctly classified as cis-Pro)",
        ),
    ),
    "dockq_v2": MethodProvenance(
        method_id="dockq_v2",
        named_method="DockQ Interface Quality Score (fnat, iRMSD, LRMSD)",
        citation="Basu & Wallner (2016) PLOS ONE 11:e0161879; Mirabello & Wallner (2024) Bioinformatics",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Evaluates standard DockQ formula (fnat + 1/(1+(iRMSD/1.5)^2) + 1/(1+(LRMSD/8.5)^2))/3 "
            "on matched chain/residue keys between model and native reference.",
        ),
        reference_anchors=(
            "Exact identity DockQ=1.0, fnat=1.0, iRMSD=0.0, LRMSD=0.0 on self-aligned 2PTC and 1BRS complexes",
        ),
    ),
    "lddt_superposition_free": MethodProvenance(
        method_id="lddt_superposition_free",
        named_method="Superposition-Free Local Distance Difference Test (lDDT)",
        citation="Mariani et al. (2013) Bioinformatics 29:2722-2728",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Evaluates standard 15 A inclusion radius and (0.5, 1.0, 2.0, 4.0) A thresholds over index-matched atoms.",
        ),
        reference_anchors=(
            "Exact equivalence between sparse cKDTree and dense O(N^2) Mariani (2013) formulation to 1e-15 on 1BRS",
        ),
    ),
    "tm_score_index_matched": MethodProvenance(
        method_id="tm_score_index_matched",
        named_method="Index-Matched TM-Score with Iterative TM-Weighted Kabsch Superposition",
        citation="Zhang & Skolnick (2004) Proteins 57:702-710",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uses multi-window seeding and iterative TM-weighted Kabsch refinement over pre-aligned 1-to-1 CA indices; "
            "does not perform sequence-independent structural alignment (TM-align).",
        ),
        reference_anchors=(
            "Exact d0(L) = 1.24 * cbrt(L - 15) - 1.8 scaling (floor 0.5 A) and TM=1.0 on identical coordinates",
        ),
    ),
    "hbonds_and_buns": MethodProvenance(
        method_id="hbonds_and_buns",
        named_method="Chemically Typed Geometric Hydrogen Bonds & Buried Unsatisfied Polars (BUNS/dBUNS)",
        citation="McDonald & Thornton (1994) J. Mol. Biol. 238:777; Coventry & Baker (2021) Protein Sci.",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Excludes non-acceptor protonated nitrogens (backbone N, Lys NZ, Arg NE/NH1/NH2, Asn ND2, Gln NE2, protonated His) "
            "and uses strict <= 3.5 A salt-bridge proximity for BUNS satisfaction; does not model explicit solvent bridges.",
        ),
    ),
    "boltzmann_reweighting": MethodProvenance(
        method_id="boltzmann_reweighting",
        named_method="Self-Normalized Boltzmann Importance-Sampling Reweighting & Kish ESS",
        citation="Torrie & Valleau (1977) J. Comput. Phys. 23:187; Kish (1965) Survey Sampling",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Explicitly distinguishes proposal-temperature Boltzmann ensembles (uniform weights at T == T_0, no double-counting) "
            "from uniform-proposal ensembles and explicit log-proposal densities; self-normalized IS carries O(1/ESS) finite-sample bias.",
        ),
        reference_anchors=(
            "1D harmonic oscillator at 300 K: <E>=0.294 kcal/mol vs analytical k_B T / 2 = 0.298 kcal/mol",
        ),
    ),
    "monomer_stability_suite": MethodProvenance(
        method_id="monomer_stability_suite",
        named_method="Rosetta beta2016 Monomer Stability, P-SEA Secondary Structure & Hydrophobic Core Audit",
        citation="Alford et al. (2017) JCTC 13:3031; Park et al. (2016) JCTC 12:6201; Labesse et al. (1997) P-SEA",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uses empirical ~1.74 REU / k_B T scaling (Park et al. 2016 / Alford et al. 2017) for bound-vs-unbound "
            "Boltzmann fold-stability heuristics and P-SEA CA-geometry secondary structure assignment.",
        ),
        reference_anchors=(
            "1UBQ native crystal structure: P-SEA H=14.5%, E=34.2%, positive core packing, stable folded classification",
        ),
    ),
    "openmm_md_stability": MethodProvenance(
        method_id="openmm_md_stability",
        named_method="OpenMM AMBER ff14SB Implicit-GBn2 / Explicit-TIP3P MD Stability & MM-GBSA",
        citation="Eastman et al. (2023) J. Phys. Chem. B 128:109 (OpenMM 8); Maier et al. (2015) ff14SB",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Short sub-nanosecond probes (< 100 ps) carry explicit is_short_probe warnings and cannot certify long-timescale "
            "unbinding kinetics; implicit MM-GBSA isolates partner chains A+B to exclude spectator chains and restraints.",
        ),
    ),
    "mlip_analytical_nonbonded_proxy": MethodProvenance(
        method_id="mlip_analytical_nonbonded_proxy",
        named_method="Float64 Differentiable Lennard-Jones + Screened-Coulomb Analytical Fallback Proxy",
        citation="Classical UFF/AMBER-inspired non-bonded fallback (NOT a trained quantum MLIP)",
        fidelity="inspired_by",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "Built-in zero-checkpoint fallback uses element-level partial charges and LJ/Coulomb terms in float64 "
            "(provably conservative forces for testing/smoke runs; always flagged is_classical_proxy=True). "
            "Install HyFF/MACE/UMA/AIMNet2 via ASEMLIPBackend or HyFFBackend for genuine DFT-level energies.",
        ),
    ),
    "posebusters_ligand_eval": MethodProvenance(
        method_id="posebusters_ligand_eval",
        named_method="PoseBusters Chemical-Validity & Symmetry-Corrected Pocket-Aligned Ligand RMSD",
        citation="Buttenschoen, Morris & Deane (2024) Chem. Sci. 15:3130-3139",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Checks RDKit sanitization, connectivity, bond lengths/angles, internal & protein clashes, and aromatic/double-bond "
            "planarity alongside full RDKit graph-automorphism symmetry-corrected RMSD.",
        ),
        reference_anchors=(
            "Exact automorphism invariance on symmetric benzene/biphenyl ligands (sym-RMSD=0.0 A under ring flip)",
        ),
    ),
    "kinematics_se3_pocs": MethodProvenance(
        method_id="kinematics_se3_pocs",
        named_method="Zero-Parameter SE(3) POCS/SHAKE-RATTLE CA-Backbone Kinematics Projector",
        citation="Ryckaert, Ciccotti & Berendsen (1977) J. Comput. Phys. 23:327 (SHAKE); Von Neumann POCS",
        fidelity="approximate",
        validation_scope="synthetic_decoys_only",
        known_approximations=(
            "Projects sequential CA-CA distances (preserving cis-Pro ~2.95 A and skipping missing-density res_id breaks) "
            "and translates each residue's sidechain/backbone atoms rigidly by its CA displacement; does not independently "
            "rebuild peptide-plane C(i)-N(i+1) bonds.",
        ),
    ),
    "steering_physics_guide": MethodProvenance(
        method_id="steering_physics_guide",
        named_method="Scoped Differentiable Physics Steering Guide (Clash + Bound-Minus-Unbound dBUNS + 3D SAP)",
        citation="Demotic PhysicsSteeringGuide; Coventry & Baker (2021) BUNS; Chennamsetty et al. (2009) SAP",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Smooth differentiable surrogates for heavy-atom steric clash, partner-masked delta-BUNS, and 3D SAP "
            "strictly scoped to the declared interface subsystem (zero spectator-chain gradient leakage).",
        ),
        reference_anchors=(
            "2PTC E_I, 1VFB AB_C, 1BRS A_D, 1MEL A_B: out_of_scope_grad_share=0.000000 under +100 A spectator shift",
        ),
    ),
    "steering_precision_gate": MethodProvenance(
        method_id="steering_precision_gate",
        named_method="Float32 vs Float64 Steering Gradient Precision & Sign-Agreement Gate",
        citation="Higham (2002) Accuracy and Stability of Numerical Algorithms; Lean 4 PrecisionDrift.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(),
        reference_anchors=(
            "2PTC E_I float32 vs float64 steering gradient: cos=1.000000, rel_L2=1.56e-6, sign_agree=100.0%",
        ),
    ),
    "attainability_power_gate": MethodProvenance(
        method_id="attainability_power_gate",
        named_method="Exact Non-Central Student-t Power, Minimum Detectable Effect & Lean 4 E-Process Sample Floor",
        citation="Lean 4 Formal/Stats/NoisyBisect.lean (sample_size_expected_log, exposure_bonferroni) & WaldSequential.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Fixed-n power uses exact one-sided non-central Student-t under Gaussian paired differences; "
            "anytime e-process floor is exact under the declared sub-Gaussian or bounded domain.",
        ),
        reference_anchors=(
            "n=59, sigma=0.05, alpha=0.05 (one-sided, 80% power): MDE=0.01638; delta=0.00103 requires n=14,500+",
        ),
    ),
    "surrogate_paradox_gate": MethodProvenance(
        method_id="surrogate_paradox_gate",
        named_method="Exact Correlation Transitivity Cone & Constructive 4-Point Surrogate-Paradox Witness",
        citation="Chen, Geng & Jia (2007) J. R. Stat. Soc. B; Lean 4 Formal/Stats/SurrogateParadox.lean (correlation_transitivity_cone)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(),
        reference_anchors=(
            "Exact sign-preservation threshold rho_TS^2 + rho_SY^2 > 1 verified against explicit Fin 4 attainment witness",
        ),
    ),
    "merkle_exposure_ledger": MethodProvenance(
        method_id="merkle_exposure_ledger",
        named_method="RFC 6962 Append-Only Merkle Exposure Ledger, STH Lineage, Foreclosure & Negative-Result Certification",
        citation="RFC 6962 Certificate Transparency; Lean 4 LeaderboardFit.lean & NoisyBisect.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Local witness co-signing prevents silent local rollback only when STH checkpoints are published to an external witness.",
        ),
        reference_anchors=(
            "RFC 6962 domain-separated 0x00 leaf / 0x01 node hashes with Ed25519 DSSE STH lineage verification",
        ),
    ),
    "objective_compiler_gate": MethodProvenance(
        method_id="objective_compiler_gate",
        named_method="Epistemic Multi-Objective Compiler (Role-Separated Veto/Rank Enforcement + Goodhart Gate)",
        citation="Lean 4 Formal/Stats/GoodhartBounds.lean & Formal/Stats/SurrogateParadox.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(),
        reference_anchors=(
            "Hard EpistemicTypeError refusal when veto/diagnostic metrics enter rank scalarization",
        ),
    ),
    "grapa_anytime_eprocess": MethodProvenance(
        method_id="grapa_anytime_eprocess",
        named_method="GRAPA Adaptive Betting Anytime-Valid E-Process (Waudby-Smith & Ramdas)",
        citation="Waudby-Smith & Ramdas (2024) JRSS-B 86:1-27; Lean 4 Formal/Stats/AnytimeEValue.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Uses strictly predictable (F_{t-1}-measurable) betting fraction lambda_t clipped to [0, c] so Ville's inequality holds at all stopping times.",
        ),
        reference_anchors=(
            "Monte-Carlo null Type-I error <= 0.05 across 100 optional peeks; strictly higher power than fixed betting at small effects",
        ),
    ),
    "dockq_tm_lddt_suite": MethodProvenance(
        method_id="dockq_tm_lddt_suite",
        named_method="Vectorized Structural Geometry Suite (DockQ, TM-Weighted Kabsch TM-Score, All-Atom lDDT)",
        citation="Basu & Wallner (2016) PLOS ONE (DockQ); Zhang & Skolnick (2004) Proteins (TM-score); Mariani et al. (2013) Bioinformatics (lDDT)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "DockQ uses sequence-aligned / res_id-aligned interface chains with standard fnat/LRMS/iRMS thresholds; "
            "TM-score uses iteratively reweighted Kabsch superposition with standard L>21 d0 scaling.",
        ),
        reference_anchors=(
            "Self-comparison on 2PTC/1VFB/1BRS yields DockQ=1.000, TM-score=1.000, lDDT=1.000; exact SE(3) invariance",
        ),
    ),
    "tmol_kinematic_optimization": MethodProvenance(
        method_id="tmol_kinematic_optimization",
        named_method="Native tmol FoldForest / MoveMap Internal-Coordinate Torsion & Jump Minimization",
        citation="RosettaCommons tmol 1.0 (BSD-3-Clause); Alford et al. (2017) JCTC 13:3031; Lean 4 BackboneKin.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Internal-coordinate kinematics preserves ideal covalent bond lengths/angles by construction "
            "(float64 path routes through PyTorch LBFGS strong-Wolfe because upstream tmol LBFGS_Armijo C++ "
            "line-search kernel is float32-only).",
        ),
        reference_anchors=(
            "1UBQ float64 torsion minimization: 195.06 -> 187.56 REU, max backbone bond drift 0.000e+00 A, "
            "unselected atom displacement 0.0000 A",
        ),
    ),
    "tmol_ligand_fragment_attribution": MethodProvenance(
        method_id="tmol_ligand_fragment_attribution",
        named_method="Sub-Ligand Covalent R-Group Fragmentation & Differentiable Per-Fragment RosettaGenFF Attribution",
        citation="RosettaCommons tmol 1.0 ligand fragmentation & calculate_fragment_interactions (BSD-3-Clause)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Partitions ligands across non-ring heavy-atom bridge bonds (min 3 heavy atoms/fragment, max 4 connections); "
            "fragment-fragment covalent couplings remain isolated from fragment-receptor interaction energies.",
        ),
        reference_anchors=(
            "1STP (BTN, 3 fragments) and 1HSG (MK1, 3 fragments): exact additivity against _unsplit_pose_stack "
            "(+4.7e-7 REU on 1STP) and 100% lossless atom recombination via recombine_fragmented_ligands",
        ),
    ),
    "tmol_metal_and_na_physics": MethodProvenance(
        method_id="tmol_metal_and_na_physics",
        named_method="Native tmol Metal-Coordination, Nucleic-Acid Torsion & General-Torsion Energy Decomposition",
        citation="RosettaCommons tmol 1.0 MetalCoordinationEnergyTerm & NaTorsionEnergyTerm (BSD-3-Clause)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Classical Rosetta beta2016 coordination geometry and NA backbone/sugar-pucker potentials in REU; "
            "does not replace DFT/QM ligand-field theory for transition-metal spin-state transitions.",
        ),
        reference_anchors=(
            "2PTC crystallographic Ca2+ binding site: E_metal=0.752 REU matching exact donor shell "
            "(E:70:OE2, E:72:O, E:75:O, E:80:OE2)",
        ),
    ),
    "tmol_conjugate_lockstep_packing": MethodProvenance(
        method_id="tmol_conjugate_lockstep_packing",
        named_method="Lockstep Conjugated-Group Rotamer Packing with Disulfide CYD Protection",
        citation="RosettaCommons tmol 1.0 _find_conjugated_groups & PackRotamers (BSD-3-Clause)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Discrete Dunbrack rotamer library sampling with deterministic RNG seeding; protects covalent "
            "disulfide cysteines (CYD) by default to prevent bond rupture.",
        ),
        reference_anchors=(
            "2PTC (18 disulfide cysteines): 428.21 -> -48.27 REU with max disulfide SG drift 0.0000 A",
        ),
    ),
    "catcif_cryptographic_archive": MethodProvenance(
        method_id="catcif_cryptographic_archive",
        named_method="Chaperone-Compatible CatCIF Concatenated mmCIF Archive with RFC 6962 Merkle & Ed25519 DSSE Seal",
        citation="RosettaCommons Chaperone CatCIF stream format; RFC 6962 Merkle Tree; RFC 8032 Ed25519 DSSE",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "O(1) byte-offset random access requires companion .idx.json sidecar; fail-closed SHA-256 "
            "verification detects any 1-byte archive or index tampering.",
        ),
        reference_anchors=(
            "Lossless Pose.from_file round-trip on 1UBQ/2PTC/1STP with 100% 1-byte tamper rejection",
        ),
    ),
    "tmol_batched_physics_engine": MethodProvenance(
        method_id="tmol_batched_physics_engine",
        named_method="Heterogeneous-Length GPU PoseStack Batch Scoring, Native ConstraintSets & CUDA-Graph Audit",
        citation="RosettaCommons tmol 1.0 PoseStackBuilder & ConstraintSet (BSD-3-Clause)",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "CUDA scatter-accumulated beta2016 terms carry size-scaled run-to-run drift bounded by "
            "cuda_score_noise_floor_reu (1.0e-3 REU / 1K atoms), and multi-pose multi-threaded CPU "
            "batches carry OpenMP float32 reduction-order drift bounded by cpu_batch_noise_floor_reu "
            "(5.0e-4 REU / 1K atoms; exact 0.0 at n_threads=1); adjacent noise-ambiguous pairs are "
            "explicitly flagged and optionally resolved via canonical single-threaded CPU verification.",
        ),
        reference_anchors=(
            "Heterogeneous [1UBQ, 2PTC] batch + 3-launch rigid dG_separated + CUDA-graph grad cosine 1.000000",
        ),
    ),
    "certified_mis_copula_portfolio": MethodProvenance(
        method_id="certified_mis_copula_portfolio",
        named_method="Exact Needleman-Wunsch MIS Diversity Selection + Order-Invariant Gaussian Copula Hit Portfolio",
        citation="Needleman & Wunsch (1970); Henikoff & Henikoff (1992) BLOSUM62; Lean 4 PortfolioCopula.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Joint P(>=1 hit) under Gaussian copula depends on calibrated marginal hit probabilities and "
            "specified latent correlation rho; diversity ceiling is enforced strictly on pairwise global identity.",
        ),
        reference_anchors=(
            "Hard provenance guard + fail-loud require_target + exact pairwise seq_id <= max_seq_identity guarantee",
        ),
    ),
    "autoresearch_iron_laws_gate": MethodProvenance(
        method_id="autoresearch_iron_laws_gate",
        named_method="Closed-Loop AutoResearch 6-Iron-Law Gate (Frozen Scorer SHA-256, RFC 6962 Ledger, Wilson CI, GRAPA E-Process)",
        citation="Wilson (1927) JASA; Waudby-Smith & Ramdas (2024) JRSS-B; Lean 4 NoisyBisect.lean & AnytimeEValue.lean",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Zero-pass 1-diagnostic circuit breaker triggers at n_passed == 0 for n_total >= 5; "
            "promotion requires matching frozen scorer_sha256, condition parity, and anytime-valid or non-overlapping CI lift.",
        ),
        reference_anchors=(
            "Mechanically blocks scorer-threshold drift (Iron Law 1) and zero-pass scaling (Iron Law 3) with ValueError",
        ),
    ),
    "minimal_intervention_certificate": MethodProvenance(
        method_id="minimal_intervention_certificate",
        named_method="Primal-Dual Minimal-Intervention Repair & Lean-4 Exact-Rational Displacement Lower Bound",
        citation="Lagrangian QP Dual + Eckart-Young Chirality Floor + Active-Set Float64 AL-LBFGS; Lean 4 DemoticInvariants.lean Theorems 21-26",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Certifies physical constraint feasibility and squared-displacement minimality (L <= OPT <= U) ONLY; "
            "explicitly does NOT certify biological accuracy (certifies_accuracy=False). Refuses vacuous optimality "
            "and coverage claims on zero-violation inputs; in ca_backbone scope, D-chiral inversions remain "
            "uncovered (use heavy_atoms scope for Eckart-Young chirality lower bounds and repair).",
        ),
        reference_anchors=(
            "1UBQ/1MEL/2PTC crystal perturbation benchmarks: exact rational L <= U across all fixtures, "
            "1-16 localized clashes rho=1.004-1.010x, mirror 1UBQ heavy_atoms rho=1.046x (100% coverage)",
        ),
    ),
    "coordinate_blame_catcif": MethodProvenance(
        method_id="coordinate_blame_catcif",
        named_method="Tamper-Evident Per-Atom Coordinate-Blame CatCIF Sealing & Fail-Closed Verification",
        citation="CatCIF stream format; RFC 6962 Merkle Tree; RFC 8032 Ed25519 DSSE; domain-separated HMAC-SHA256",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Per-atom causal attribution traces violated distance constraints, Lagrangian shadow prices, "
            "and Lean theorems through .blame.json bound to the CatCIF Merkle root; requires companion "
            ".idx.json and .blame.json files for fail-closed verification.",
        ),
        reference_anchors=(
            "1UBQ Ed25519 DSSE + HMAC blame sealing: 100% fail-closed rejection on 1-byte archive, index, "
            "or .blame.json tampering and wrong-key attempts",
        ),
    ),
    "structural_reach_ablation": MethodProvenance(
        method_id="structural_reach_ablation",
        named_method="Input-Scoped Single-Residue Ablation Reach & Substrate Noise-Floor Ambiguity Classifier",
        citation="Rigid MutateResidueMover single-site alanine ablation; calibrated CUDA/CPU beta2016 noise floors",
        fidelity="faithful",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Classifies single-residue rigid ablations only (never_scored / load_bearing / scored_without_effect / "
            "noise_ambiguous / not_ablated) scoped to inputs_digest. Does NOT prove mutational safety, "
            "multi-site epistasis, expression, or folding stability.",
        ),
        reference_anchors=(
            "2PTC E_I crystal interface: separates load_bearing hotspots (I:39 ARG, +3.93 REU), protected "
            "disulfides (18 CYD), never_scored distal shell (169 res), and CUDA noise_ambiguous margins",
        ),
    ),
    "kinematic_path_infeasibility": MethodProvenance(
        method_id="kinematic_path_infeasibility",
        named_method="Kabsch-Aligned Discrete Geodesic Continuation & Chirality-Conflict Path Disagreement Classifier",
        citation="Kabsch (1976) Acta Cryst A32; MS-31 float64 AL-LBFGS feasible-set projection",
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        known_approximations=(
            "Chirality inversion detection is an exact topological obstruction; steric/detour barrier checks "
            "use K-waypoint discrete geodesic continuation with local AL-LBFGS projection rather than "
            "exhaustive global motion planning, so strained_transition/topologically_incompatible verdicts "
            "from steric barriers are conservative warnings against naive coordinate averaging.",
        ),
        reference_anchors=(
            "1UBQ soft conformational shear -> conformational_continuous (detour=1.000, safe midpoint); "
            "1UBQ & 2PTC mirror chirality inversions -> topologically_incompatible (midpoint refused)",
        ),
    ),
}


def get_method_provenance(method_id: str) -> MethodProvenance:
    """Look up a registered Demotic ``MethodProvenance`` entry (fails loud on unknown IDs)."""
    if method_id not in METHOD_PROVENANCE_REGISTRY:
        raise KeyError(
            f"Unknown method_id {method_id!r}; registered methods: {sorted(METHOD_PROVENANCE_REGISTRY)}."
        )
    return METHOD_PROVENANCE_REGISTRY[method_id]


@dataclass(frozen=True)
class SelfProvenanceAuditReport:
    """Self-audit report verifying that Demotic's own methods obey its Glass-Box epistemic rules."""

    all_passed: bool
    n_methods: int
    by_fidelity: dict[str, int]
    violations: tuple[str, ...]
    methods: tuple[MethodProvenance, ...]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "n_methods": self.n_methods,
            "by_fidelity": dict(self.by_fidelity),
            "violations": list(self.violations),
            "methods": [m.to_dict() for m in self.methods],
            "summary": self.summary,
        }


def audit_demotic_self_provenance() -> SelfProvenanceAuditReport:
    """Audit Demotic's own ``METHOD_PROVENANCE_REGISTRY`` against its Glass-Box epistemic invariants."""
    violations: list[str] = []
    counts: dict[str, int] = {"faithful": 0, "approximate": 0, "inspired_by": 0, "rank_ordinal": 0}
    items = tuple(METHOD_PROVENANCE_REGISTRY[k] for k in sorted(METHOD_PROVENANCE_REGISTRY))
    for mp in items:
        counts[mp.fidelity] = counts.get(mp.fidelity, 0) + 1
        if mp.fidelity == "faithful":
            if not mp.reference_anchors:
                violations.append(f"{mp.method_id}: fidelity='faithful' missing reference_anchors.")
            if mp.validation_scope not in ("retrospective_held_out", "prospective_wet_lab"):
                violations.append(
                    f"{mp.method_id}: fidelity='faithful' requires held-out or wet-lab validation_scope, got {mp.validation_scope!r}."
                )
        if mp.fidelity in ("approximate", "inspired_by") and not mp.known_approximations:
            violations.append(
                f"{mp.method_id}: fidelity={mp.fidelity!r} missing known_approximations."
            )
        if mp.fidelity == "rank_ordinal" and mp.validation_scope != "unvalidated":
            violations.append(
                f"{mp.method_id}: rank_ordinal proxy should declare validation_scope='unvalidated'."
            )

    ok = len(violations) == 0
    summary = (
        f"Demotic Self-Provenance Audit {'PASSED' if ok else 'FAILED'}: "
        f"{len(items)} methods ({counts['faithful']} faithful, {counts['approximate']} approximate, "
        f"{counts['inspired_by']} inspired_by, {counts['rank_ordinal']} rank_ordinal), {len(violations)} violation(s)."
    )
    return SelfProvenanceAuditReport(
        all_passed=ok,
        n_methods=len(items),
        by_fidelity=counts,
        violations=tuple(violations),
        methods=items,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# MS-4: Epistemic Information-Flow Lattice (`EpistemicLabel`, `Evidence[T]`, `declassify`)
#       & Field-Complete `DemoticReport` Base Class
# ---------------------------------------------------------------------------

FIDELITY_ORDER: dict[MethodFidelity, int] = {
    "rank_ordinal": 0,
    "inspired_by": 1,
    "approximate": 2,
    "faithful": 3,
}
_FIDELITY_BY_RANK: dict[int, MethodFidelity] = {v: k for k, v in FIDELITY_ORDER.items()}

VALIDATION_SCOPE_ORDER: dict[ValidationScope, int] = {
    "unvalidated": 0,
    "synthetic_decoys_only": 1,
    "retrospective_held_out": 2,
    "prospective_wet_lab": 3,
}
_SCOPE_BY_RANK: dict[int, ValidationScope] = {v: k for k, v in VALIDATION_SCOPE_ORDER.items()}


@dataclass(frozen=True)
class EpistemicLabel:
    """Product-lattice trust label for scientific evidence (Denning-style information-flow control).

    Ordering on trust components (higher = stronger trust):
      - ``fidelity``: ``rank_ordinal (0) < inspired_by (1) < approximate (2) < faithful (3)``
      - ``validation_scope``: ``unvalidated (0) < synthetic_decoys_only (1) < retrospective_held_out (2) < prospective_wet_lab (3)``
      - ``is_in_sample``: taint bit (``False`` is stronger than ``True``; join is logical OR)
      - ``optimized_by_generator``: Goodhart taint bit (``False`` is stronger than ``True``; join is logical OR)

    Combining two inputs propagates the **greatest lower bound (meet)** on trust so a derived
    quantity can NEVER silently upgrade beyond its weakest input without an explicit, logged
    ``declassify(...)`` certificate.
    """

    fidelity: MethodFidelity = "approximate"
    validation_scope: ValidationScope = "unvalidated"
    is_in_sample: bool = False
    optimized_by_generator: bool = False
    unit: str = ""
    source_method: str = ""
    declassification_log: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.fidelity not in FIDELITY_ORDER:
            raise ValueError(
                f"Unknown fidelity {self.fidelity!r}; valid: {sorted(FIDELITY_ORDER)}."
            )
        if self.validation_scope not in VALIDATION_SCOPE_ORDER:
            raise ValueError(
                f"Unknown validation_scope {self.validation_scope!r}; valid: {sorted(VALIDATION_SCOPE_ORDER)}."
            )

    @property
    def is_certifiable_input(self) -> bool:
        """True iff this label may enter a formal out-of-sample certification without downgrading it."""
        return (
            self.fidelity == "faithful"
            and not self.is_in_sample
            and not self.optimized_by_generator
        )

    def meet(self, other: EpistemicLabel, *, allow_mixed_units: bool = False) -> EpistemicLabel:
        """Return the exact lattice meet (greatest lower bound on trust) of ``self`` and ``other``."""
        if not isinstance(other, EpistemicLabel):
            raise TypeError(f"Expected EpistemicLabel, got {type(other).__name__}.")
        if self.unit and other.unit and self.unit != other.unit:
            if not allow_mixed_units:
                raise EpistemicTypeError(
                    f"Incompatible Evidence units in lattice meet: {self.unit!r} vs {other.unit!r}."
                )
            merged_unit = "composite"
        else:
            merged_unit = self.unit or other.unit
        fid = _FIDELITY_BY_RANK[min(FIDELITY_ORDER[self.fidelity], FIDELITY_ORDER[other.fidelity])]
        scope = _SCOPE_BY_RANK[
            min(
                VALIDATION_SCOPE_ORDER[self.validation_scope],
                VALIDATION_SCOPE_ORDER[other.validation_scope],
            )
        ]
        src_parts = [
            tok
            for s in (self.source_method, other.source_method)
            if s
            for tok in s.split("+")
            if tok
        ]
        merged_src = "+".join(dict.fromkeys(src_parts))
        merged_log = tuple(dict.fromkeys((*self.declassification_log, *other.declassification_log)))
        return EpistemicLabel(
            fidelity=fid,
            validation_scope=scope,
            is_in_sample=(self.is_in_sample or other.is_in_sample),
            optimized_by_generator=(self.optimized_by_generator or other.optimized_by_generator),
            unit=merged_unit,
            source_method=merged_src,
            declassification_log=merged_log,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "fidelity": self.fidelity,
            "validation_scope": self.validation_scope,
            "is_in_sample": self.is_in_sample,
            "optimized_by_generator": self.optimized_by_generator,
            "is_certifiable_input": self.is_certifiable_input,
            "unit": self.unit,
            "source_method": self.source_method,
            "declassification_log": list(self.declassification_log),
        }


def lattice_meet(*labels: EpistemicLabel, allow_mixed_units: bool = False) -> EpistemicLabel:
    """Compute the associative, commutative, idempotent lattice meet of one or more ``EpistemicLabel``s."""
    if not labels:
        raise ValueError("lattice_meet requires at least one EpistemicLabel.")
    acc = labels[0]
    for lbl in labels[1:]:
        acc = acc.meet(lbl, allow_mixed_units=allow_mixed_units)
    return acc


@dataclass(frozen=True)
class Evidence[T]:
    """Type-safe carrier binding a scientific value ``value: T`` to its ``EpistemicLabel``.

    Prevents silent epistemic promotion (e.g. exponentiating ``rank_ordinal`` scores into TPM,
    or feeding ``in_sample`` / Goodhart-tainted numbers into formal certification gates).
    """

    value: T
    label: EpistemicLabel

    def require_fidelity(
        self, min_fidelity: MethodFidelity, *, context: str = "operation"
    ) -> Evidence[T]:
        if FIDELITY_ORDER[self.label.fidelity] < FIDELITY_ORDER[min_fidelity]:
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: requires fidelity >= {min_fidelity!r}, "
                f"got {self.label.fidelity!r} (source={self.label.source_method!r})."
            )
        return self

    def require_scope(
        self, min_scope: ValidationScope, *, context: str = "operation"
    ) -> Evidence[T]:
        if VALIDATION_SCOPE_ORDER[self.label.validation_scope] < VALIDATION_SCOPE_ORDER[min_scope]:
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: requires validation_scope >= {min_scope!r}, "
                f"got {self.label.validation_scope!r} (source={self.label.source_method!r})."
            )
        return self

    def require_out_of_sample(self, *, context: str = "operation") -> Evidence[T]:
        if self.label.is_in_sample:
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: value is tainted as `is_in_sample=True` and cannot "
                "support an out-of-sample guarantee without held-out validation."
            )
        return self

    def require_unoptimized(self, *, context: str = "operation") -> Evidence[T]:
        if self.label.optimized_by_generator:
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: value is tainted as `optimized_by_generator=True` "
                "(Goodhart's Law bias; cannot serve as an independent evaluation metric)."
            )
        return self

    def as_continuous_lfc(self, *, context: str = "continuous LFC conversion") -> float:
        """Unwrap as continuous log2 fold-change; raises ``EpistemicTypeError`` on ``rank_ordinal``."""
        if self.label.fidelity == "rank_ordinal":
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: `rank_ordinal` scores are dimensionless rank orderings, "
                "NOT continuous log2 fold-changes. Attach a calibrated Stage-2 ExpressionDecoder first."
            )
        if not isinstance(self.value, (int, float)) or isinstance(self.value, bool):
            raise EpistemicTypeError(
                f"Expected numeric value for {context}, got {type(self.value).__name__}."
            )
        fv = float(self.value)
        if not math.isfinite(fv):
            raise EpistemicTypeError(f"Non-finite value {fv!r} cannot be used in {context}.")
        return fv

    def exp2_fold_change(self, base_expression_tpm: float) -> Evidence[float]:
        """Compute ``base_expression_tpm * 2**lfc``; structurally refused for ``rank_ordinal`` evidence."""
        lfc = self.as_continuous_lfc(context="exp2_fold_change (LFC -> TPM)")
        base = float(base_expression_tpm)
        if not math.isfinite(base) or base < 0.0:
            raise ValueError(
                f"base_expression_tpm must be finite and >= 0, got {base_expression_tpm!r}."
            )
        post = max(0.0, base * (2.0 ** max(-8.0, min(8.0, lfc))))
        return Evidence(
            value=post,
            label=EpistemicLabel(
                fidelity=self.label.fidelity,
                validation_scope=self.label.validation_scope,
                is_in_sample=self.label.is_in_sample,
                optimized_by_generator=self.label.optimized_by_generator,
                unit="TPM",
                source_method=self.label.source_method,
                declassification_log=self.label.declassification_log,
            ),
        )

    def combine[U](
        self, other: Evidence[Any], fn: Callable[[T, Any], U], *, result_unit: str | None = None
    ) -> Evidence[U]:
        """Combine two ``Evidence`` values while automatically propagating ``lattice_meet``."""
        if not isinstance(other, Evidence):
            raise TypeError(f"Expected Evidence, got {type(other).__name__}.")
        if self.label.fidelity == "rank_ordinal" or other.label.fidelity == "rank_ordinal":
            raise EpistemicTypeError(
                "Cannot combine `rank_ordinal` Evidence via continuous arithmetic; "
                "use rank-based statistics or attach a calibrated continuous decoder."
            )
        joined = self.label.meet(other.label)
        if result_unit is not None:
            joined = dataclasses.replace(joined, unit=result_unit)
        return Evidence(value=fn(self.value, other.value), label=joined)

    @staticmethod
    def _coerce_numeric(val: object, op: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise EpistemicTypeError(
                f"Evidence {op} requires numeric values, got {type(val).__name__}."
            )
        return float(val)

    def __add__(self, other: object) -> Evidence[float]:
        if not isinstance(other, Evidence):
            return NotImplemented
        return self.combine(
            other, lambda a, b: self._coerce_numeric(a, "+") + self._coerce_numeric(b, "+")
        )

    def __sub__(self, other: object) -> Evidence[float]:
        if not isinstance(other, Evidence):
            return NotImplemented
        return self.combine(
            other, lambda a, b: self._coerce_numeric(a, "-") - self._coerce_numeric(b, "-")
        )

    def __mul__(self, scalar: object) -> Evidence[float]:
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            if self.label.fidelity == "rank_ordinal":
                raise EpistemicTypeError(
                    "Cannot scale `rank_ordinal` Evidence as a continuous quantity."
                )
            return Evidence(
                value=self._coerce_numeric(self.value, "*") * float(scalar), label=self.label
            )
        return NotImplemented

    def to_dict(self) -> dict[str, object]:
        return {
            "value": _serialize_report_value(self.value),
            "label": self.label.to_dict(),
        }


def declassify[T](
    evidence: Evidence[T],
    *,
    certificate_id: str,
    justification: str,
    target_fidelity: MethodFidelity | None = None,
    target_scope: ValidationScope | None = None,
    clear_in_sample: bool = False,
    clear_optimized: bool = False,
) -> Evidence[T]:
    """Explicitly upgrade an ``Evidence[T]`` label with a mandatory, logged audit trail."""
    if not isinstance(evidence, Evidence):
        raise TypeError(f"Expected Evidence, got {type(evidence).__name__}.")
    cid = str(certificate_id).strip()
    just = str(justification).strip()
    if not cid or not just:
        raise ValueError("declassify() requires non-empty `certificate_id` and `justification`.")
    lbl = evidence.label
    new_fid = target_fidelity if target_fidelity is not None else lbl.fidelity
    new_scope = target_scope if target_scope is not None else lbl.validation_scope
    new_in_sample = False if clear_in_sample else lbl.is_in_sample
    new_opt = False if clear_optimized else lbl.optimized_by_generator
    entry = f"[{cid}] {lbl.fidelity}/{lbl.validation_scope} -> {new_fid}/{new_scope}: {just}"
    return Evidence(
        value=evidence.value,
        label=EpistemicLabel(
            fidelity=new_fid,
            validation_scope=new_scope,
            is_in_sample=new_in_sample,
            optimized_by_generator=new_opt,
            unit=lbl.unit,
            source_method=lbl.source_method,
            declassification_log=(*lbl.declassification_log, entry),
        ),
    )


def evidence_from_method[T](
    value: T,
    method_id: str,
    *,
    unit: str = "",
    is_in_sample: bool = False,
    optimized_by_generator: bool = False,
) -> Evidence[T]:
    """Construct an ``Evidence[T]`` stamped directly from ``METHOD_PROVENANCE_REGISTRY[method_id]``."""
    mp = get_method_provenance(method_id)
    return Evidence(
        value=value,
        label=EpistemicLabel(
            fidelity=mp.fidelity,
            validation_scope=mp.validation_scope,
            is_in_sample=bool(is_in_sample),
            optimized_by_generator=bool(optimized_by_generator),
            unit=str(unit),
            source_method=mp.method_id,
        ),
    )


def _serialize_report_value(val: Any) -> Any:
    """Field-complete recursive JSON serializer for ``DemoticReport`` subclasses.

    Enforces MS-13 trust-boundary integrity: any embedded ``TheoremCertificate`` (detected via
    duck-typed ``verify_integrity`` without creating a Layer-1 cycle) is verified live before
    serialization so mutated or tampered certificates can never silently serialize.
    """
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if not math.isfinite(val) else val
    if isinstance(val, Path):
        return str(val)
    verify_fn = getattr(val, "verify_integrity", None)
    if callable(verify_fn) and hasattr(val, "certificate_content_sha256") and not verify_fn():
        raise ValueError(
            f"Refusing to serialize tampered TheoremCertificate {getattr(val, 'theorem_id', '?')!r}: "
            "certificate_content_sha256 or vendored Lean proof provenance check failed."
        )
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return val.to_dict()
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return {
            f.name: _serialize_report_value(getattr(val, f.name)) for f in dataclasses.fields(val)
        }
    if isinstance(val, dict):
        return {str(k): _serialize_report_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_serialize_report_value(v) for v in val]
    if isinstance(val, (set, frozenset)):
        return [_serialize_report_value(v) for v in sorted(val, key=str)]
    return sanitize_json_value(val)


class DemoticReport:
    """Field-complete base class for Demotic scientific reports (compatible with both frozen and mutable dataclasses).

    Automatically serializes EVERY dataclass field (except runtime non-JSON objects explicitly
    declared in ``_NON_SERIALIZED_FIELDS`` such as ``Pose``, ``torch.Tensor``, or callables) via
    ``to_dict()`` so newly added scientific fields, evidence arrays, or provenance metadata can
    never be silently dropped by a hand-written serializer.
    """

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset()
    _ATTR_HINTS: ClassVar[dict[str, str]] = {}

    def to_dict(self) -> dict[str, object]:
        if not dataclasses.is_dataclass(self):
            raise TypeError(
                f"{type(self).__name__} must be a dataclass to use DemoticReport.to_dict()."
            )
        skip = self._NON_SERIALIZED_FIELDS
        return {
            f.name: _serialize_report_value(getattr(self, f.name))
            for f in dataclasses.fields(cast(Any, self))
            if f.name not in skip
        }

    def __getattr__(self, name: str) -> Any:
        # Only invoked when standard attribute lookup fails — zero overhead on valid accesses.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        field_names = (
            [f.name for f in dataclasses.fields(cast(Any, self))]
            if dataclasses.is_dataclass(self)
            else []
        )
        matches = difflib.get_close_matches(name, field_names, n=3, cutoff=0.45)
        explicit = type(self)._ATTR_HINTS.get(name)
        if explicit is not None and explicit in field_names and explicit not in matches:
            matches = [explicit, *matches[:2]]
        hint = f" Did you mean: {', '.join(repr(m) for m in matches)}?" if matches else ""
        avail = (
            f" Available fields: {', '.join(field_names[:16])}"
            + (" ..." if len(field_names) > 16 else "")
            if field_names
            else ""
        )
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute {name!r}.{hint}{avail}"
        )
