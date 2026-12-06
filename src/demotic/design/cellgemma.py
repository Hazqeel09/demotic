"""Closed-Loop CellGemma Virtual-Cell-to-Atomic Co-Design Engine (`demotic.design.cellgemma`, Layer 6).

Unites Google DeepMind's **CellGemma** (``google/cellgemma-e4b``, Gemma 4 E4B open-weights virtual-cell
perturbation model, Apache 2.0) with Demotic's atomic physics, spatial TME transport, HLA immunogenicity,
and Lean-4 proof-carrying verification stack to unlock three cross-scale capabilities impossible in either
a structure-only protein designer or a cell-only foundation model alone:

1. **Authentic Two-Stage CellGemma Representation & Pluggable Backends**:
   - ``CellSentence`` & ``encode_cell_sentence`` / ``decode_cell_sentence``: canonical expression-ranked
     whole-gene token sequences (~20k protein-coding gene vocabulary without subword fragmentation).
   - ``PerturbationSpec`` covering all 4 CellGemma modalities (``small_molecule`` with SMILES,
     ``cytokine``, single/multi-gene ``crispr``, ``clinical_treatment``) plus ``combination`` regimens
     and local STRING PPI neighborhood context.
   - Stage-1 compact ranked residual differential tokens (``+GENE`` / ``-GENE`` relative to the
     population-average baseline) + Stage-2 ``ExpressionDecoder`` continuous log-fold-change (LFC)
     and post-perturbation TPM vectors.
   - Pluggable ``VirtualCellBackend`` protocol with:
     * ``HuggingFaceCellGemmaBackend`` (``google/cellgemma-e4b`` local GPU/CPU inference + optional
       dataset-specific Stage-2 ``ExpressionDecoder`` weights, lazy-imported, fail-loud if absent).
     * ``MechanisticPathwayVirtualCell`` (zero-dependency, deterministic, cell-state-gated 3-hop
       signed gene-regulatory & PPI propagator over curated oncology/immunotherapy/resistance circuits).
2. **Closed-Loop Virtual-Cell-to-Structure Co-Design (``codesign_virtual_cell_to_structure``)**:
   - **Antigen-Sensitization vs. Binding-Site Barrier (BSB) Paradox Solver**: when priming upregulates
     an antigen-low tumor target (e.g., GPNMB) by 5x–15x, feeds the post-perturbation interstitial
     antigen density directly into Krogh/Thiele transport (``analyze_spatial_tme`` + Lean-4
     ``TuringFisher.lean``) across IgG / VHH / miniprotein / small-molecule modalities to detect
     perivascular BSB trapping and automatically switch to a tumor-penetrating scaffold.
   - **Pre-Emptive Transcriptional Escape-to-Bispecific Synthesis**: predicts compensatory surface
     bypass receptors (``MET``, ``AXL``, ``ERBB3``, ``IGF1R``, ``CD274``/PD-L1) and intracellular
     survival buffers (``BCL2``, ``MCL1``, ``ABCB1``) triggered by primary target blockade/priming,
     certifies 2-locus synergy/antagonism with Lean-4 ``Epistasis.lean`` and escape suppression with
     Lean-4 ``DrugResist.lean``, and proposes a pre-emptive bispecific architecture BEFORE
     monotherapy resistance emerges.
   - **Priming-Amplified Immunogenicity & Acidic-TME Structural Coupling**: couples virtual-cell
     MHC-I antigen-presentation shifts (``HLA-A/B/B2M/TAP1/TAP2``) into Demotic's HLA-I/II T-cell
     epitope burden multiplier (``screen_hla_immunogenicity``), audits acidic-TME pH 6.5 vs 7.4
     electrostatic interface shift (``analyze_electrostatics``), and proves the minimal multivalent
     avidity ``n_min`` needed to spare healthy vital organs (Lean-4 ``HopfieldBarrier.lean``).
3. **CellGemma Pearson-Delta Benchmark Auditor (``evaluate_perturbation_benchmark``)**:
   - Evaluates perturbation predictors using DeepMind's exact **Pearson Delta** (correlation of
     treatment-specific residual shifts vs population-average baseline), cosine Delta, Top-k DEG
     sign accuracy & Jaccard overlap, certified by Lean-4 ``SplitLeakage.lean``, ``FanoLeCam.lean``,
     and ``ContrastiveInfo.lean``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.types import EpistemicTypeError, ValidationScope

if TYPE_CHECKING:
    from demotic.core.pose import Pose
from demotic.design.spatial_tme import (
    _MODALITY_DIFFUSIVITY_UM2_S,
    ModalityTransport,
    SpatialTMEReport,
    analyze_spatial_tme,
)
from demotic.design.translational import (
    CellularContextReport,
    HLAImmunogenicityReport,
    evaluate_cellular_tissue_context,
    screen_hla_immunogenicity,
)
from demotic.theorems import (
    TheoremCertificate,
    certify_contrastive_and_quantum,
    certify_drug_resistance,
    certify_epistasis,
    certify_minimax_indistinguishability,
    certify_selectivity_barrier,
    certify_split_leakage,
    certify_turing_fisher,
    tag_certificate_input_epistemics,
)

PerturbationClass = Literal["small_molecule", "cytokine", "crispr", "clinical_treatment", "combination"]
EditMode = Literal["knockout", "knockdown", "activation", "inhibition", "stimulation"]
CoDesignStrategy = Literal[
    "direct_monotherapy",
    "prime_and_bind_miniprotein",
    "preemptive_bispecific_interception",
    "switch_modality_bsb_blocked",
    "abort_off_tumor_toxicity",
]

# ---------------------------------------------------------------------------
# Curated Literature-Grounded Oncology, Antigen-Presentation & Resistance Graph
# ---------------------------------------------------------------------------
# Directed signed regulatory edges: source_gene -> tuple[(target_gene, signed_weight)]
# Captures experimentally validated transcriptional & signaling circuits:
#   - MAPK/BRAF/MEK -> MITF/TFEB repression -> GPNMB surface antigen sensitization
#     (DeepMind CellGemma thyroid cancer / melanoma CAR-T sensitization axis)
#   - IFNG -> JAK1/JAK2 -> STAT1/IRF1 -> HLA-A/HLA-B/B2M/TAP1/TAP2/PSMB8/CXCL9/CXCL10
#     plus adaptive immune checkpoint evasion CD274 (PD-L1) & IDO1
#   - EGFR / ERBB2 RTK blockade -> compensatory bypass MET, AXL, ERBB3, IGF1R
#   - TGFB1 -> fibrotic immune exclusion (FAP, ACTA2, COL1A1) & MHC-I suppression
#   - HDAC/DNMT inhibition -> chromatin derepression of surface/MHC-I antigens
#   - TP53 / BAX / BCL2 / MCL1 survival & apoptosis balance
CURATED_REGULATORY_GRAPH: dict[str, tuple[tuple[str, float], ...]] = {
    "IFNG": (("JAK1", 0.90), ("JAK2", 0.90), ("STAT1", 0.85)),
    "JAK1": (("STAT1", 0.95), ("IRF1", 0.70)),
    "JAK2": (("STAT1", 0.95), ("IRF1", 0.65)),
    "STAT1": (
        ("IRF1", 0.90),
        ("HLA-A", 0.85),
        ("HLA-B", 0.80),
        ("B2M", 0.82),
        ("TAP1", 0.88),
        ("TAP2", 0.78),
        ("PSMB8", 0.76),
        ("CXCL9", 0.92),
        ("CXCL10", 0.95),
        ("CD274", 0.92),  # Adaptive PD-L1 immune-checkpoint escape
        ("PDCD1LG2", 0.58),
        ("IDO1", 0.75),
    ),
    "IRF1": (
        ("HLA-A", 0.75),
        ("B2M", 0.72),
        ("TAP1", 0.70),
        ("CD274", 0.65),
        ("CASP1", 0.50),
    ),
    "TNF": (("NFKB1", 0.90), ("ICAM1", 0.80), ("CXCL10", 0.55), ("BCL2", 0.35), ("CD274", 0.45)),
    "IL2": (("STAT5A", 0.90), ("IFNG", 0.60), ("GZMB", 0.80), ("PRF1", 0.75)),
    "TGFB1": (
        ("SMAD3", 0.90),
        ("FAP", 0.85),
        ("ACTA2", 0.82),
        ("COL1A1", 0.88),
        ("HLA-A", -0.60),
        ("B2M", -0.50),
        ("CXCL9", -0.70),
        ("AXL", 0.55),
    ),
    # MAPK / BRAF / MEK -> MITF/TFEB -> GPNMB antigen sensitization axis
    "BRAF": (("MAP2K1", 0.95), ("MAPK1", 0.80)),
    "MAP2K1": (("MAPK1", 0.95), ("MITF", -0.78), ("TFEB", -0.68), ("DUSP6", 0.85)),
    "MAPK1": (
        ("MYC", 0.75),
        ("CCND1", 0.72),
        ("MITF", -0.82),
        ("TFEB", -0.70),
        ("GPNMB", -0.45),
        ("ERBB3", -0.52),  # Feedback derepression of HER3 upon MAPK inhibition
        ("FOXO3", -0.60),
    ),
    "MITF": (("GPNMB", 1.15), ("PMEL", 0.95), ("MLANA", 0.90), ("BCL2", 0.42)),
    "TFEB": (("GPNMB", 0.95), ("LAMP1", 0.75), ("CTSD", 0.65)),
    # RTK / EGFR / ERBB2 signaling & clinical bypass resistance network
    "EGFR": (
        ("MAPK1", 0.78),
        ("AKT1", 0.72),
        ("MYC", 0.65),
        ("CCND1", 0.60),
        ("MET", -0.75),     # Bypass receptor upregulation upon EGFR blockade
        ("AXL", -0.70),     # EMT/bypass RTK upregulation
        ("ERBB3", -0.62),   # Compensatory HER3 surge
        ("IGF1R", -0.45),
    ),
    "ERBB2": (
        ("AKT1", 0.82),
        ("MAPK1", 0.68),
        ("MYC", 0.62),
        ("ERBB3", -0.72),
        ("IGF1R", -0.58),
        ("MET", -0.48),
    ),
    "MET": (("AKT1", 0.85), ("MAPK1", 0.75), ("MYC", 0.65), ("BCL2", 0.40)),
    "AXL": (("AKT1", 0.78), ("BCL2", 0.45), ("VIM", 0.72), ("CD274", 0.50)),
    "ERBB3": (("AKT1", 0.88), ("MCL1", 0.48)),
    "AKT1": (("MTOR", 0.85), ("MCL1", 0.55), ("BCL2", 0.50), ("FOXO3", -0.72), ("BAX", -0.55)),
    "FOXO3": (("ERBB3", 0.65), ("BAX", 0.60), ("BCL2L11", 0.72)),
    # Epigenetic modifiers (HDAC1 / DNMT1) -> broad surface & MHC-I derepression
    "HDAC1": (
        ("GPNMB", -0.72),
        ("HLA-A", -0.65),
        ("B2M", -0.62),
        ("CDKN1A", -0.85),
        ("TACSTD2", -0.55),
        ("CD274", -0.42),
    ),
    "DNMT1": (
        ("HLA-A", -0.70),
        ("B2M", -0.65),
        ("TAP1", -0.58),
        ("GPNMB", -0.50),
        ("ULBP1", -0.68),
        ("ERV3-1", -0.85),
    ),
    # Apoptosis & survival regulators
    "TP53": (("CDKN1A", 0.90), ("BAX", 0.85), ("BBC3", 0.80), ("BCL2", -0.60)),
    "BCL2": (("BAX", -0.80), ("CASP3", -0.70)),
    "MCL1": (("BAX", -0.75), ("CASP3", -0.65)),
}

# Literature-grounded compound / cytokine primary perturbation seeds: (gene, initial_delta_lfc)
CURATED_PERTURBATION_SEEDS: dict[str, tuple[tuple[str, float], ...]] = {
    "trametinib": (("MAP2K1", -2.2), ("MAPK1", -1.6)),
    "cobimetinib": (("MAP2K1", -2.0), ("MAPK1", -1.4)),
    "dabrafenib": (("BRAF", -2.1), ("MAP2K1", -1.4)),
    "vemurafenib": (("BRAF", -2.0), ("MAP2K1", -1.3)),
    "osimertinib": (("EGFR", -2.3),),
    "erlotinib": (("EGFR", -2.0),),
    "lapatinib": (("ERBB2", -2.0), ("EGFR", -1.2)),
    "trastuzumab": (("ERBB2", -1.9),),
    "crizotinib": (("MET", -2.2),),
    "cabozantinib": (("MET", -2.0), ("AXL", -1.8)),
    "vorinostat": (("HDAC1", -2.1),),
    "entinostat": (("HDAC1", -1.9),),
    "decitabine": (("DNMT1", -2.2),),
    "azacitidine": (("DNMT1", -2.0),),
    "venetoclax": (("BCL2", -2.3),),
    "ifng": (("IFNG", 2.4),),
    "ifn-gamma": (("IFNG", 2.4),),
    "tnf": (("TNF", 2.1),),
    "tnfa": (("TNF", 2.1),),
    "il2": (("IL2", 2.0),),
    "tgfb1": (("TGFB1", 2.2),),
}

# Generic population-average vehicle/stress shift subtracted to isolate treatment-specific residuals
DEFAULT_POPULATION_MEAN_SHIFT: dict[str, float] = {
    "HSPA1A": 0.35,
    "FOS": 0.28,
    "JUN": 0.25,
    "DDIT3": 0.20,
    "ACTB": 0.02,
    "GAPDH": 0.01,
}

# Druggable cell-surface bypass resistance receptors & immune checkpoints (bispecific targets!)
SURFACE_ESCAPE_RECEPTORS: frozenset[str] = frozenset(
    {"MET", "AXL", "ERBB3", "IGF1R", "CD274", "PDCD1LG2", "CD47", "EGFR", "ERBB2", "TACSTD2", "CD276"}
)
# Intracellular anti-apoptotic / drug-efflux survival buffers (small-molecule co-dose targets!)
INTRACELLULAR_SURVIVAL_BUFFERS: frozenset[str] = frozenset(
    {"BCL2", "MCL1", "ABCB1", "ABCG2", "BIRC5", "IDO1"}
)
# MHC-I antigen processing & presentation genes (amplifies foreign binder T-cell immunogenicity!)
MHC1_PRESENTATION_GENES: tuple[str, ...] = ("HLA-A", "HLA-B", "B2M", "TAP1", "TAP2", "PSMB8")


# ---------------------------------------------------------------------------
# Stage-1 Cell Sentence & Perturbation Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellSentence:
    """Expression-ranked whole-gene token sequence (CellGemma / Cell2Sentence format)."""

    cell_type: str
    tissue: str
    donor_id: str
    ordered_genes: tuple[str, ...]
    expression_tpm: dict[str, float]
    top_k: int = 2000

    def as_text(self, max_genes: int = 256) -> str:
        """Render canonical CellGemma cell-sentence text header + space-separated whole-gene tokens."""
        k = max(1, int(max_genes))
        tokens = " ".join(self.ordered_genes[:k])
        return f"cell_type={self.cell_type} | tissue={self.tissue} | donor={self.donor_id} | genes: {tokens}"

    def tpm(self, gene: str) -> float:
        return float(self.expression_tpm.get(gene.strip().upper(), 0.0))

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_type": self.cell_type,
            "tissue": self.tissue,
            "donor_id": self.donor_id,
            "n_genes": len(self.ordered_genes),
            "top_genes": list(self.ordered_genes[:25]),
            "sentence_preview": self.as_text(max_genes=32),
        }


def encode_cell_sentence(
    expression_tpm: Mapping[str, float],
    *,
    cell_type: str = "solid_tumor",
    tissue: str = "tumor",
    donor_id: str = "donor_0",
    top_k: int = 2000,
) -> CellSentence:
    """Encode a gene-expression TPM mapping into a canonical ranked ``CellSentence``."""
    if not expression_tpm:
        raise ValueError("expression_tpm must contain at least one gene measurement.")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    cleaned: dict[str, float] = {}
    for raw_g, raw_v in expression_tpm.items():
        g = str(raw_g).strip().upper()
        if not g:
            raise ValueError("Gene symbol cannot be empty.")
        v = float(raw_v)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"Expression TPM for {g!r} must be finite and >= 0, got {raw_v!r}.")
        cleaned[g] = v

    # Deterministic expression-descending sort (ties broken lexicographically by gene symbol)
    ranked = sorted(cleaned.keys(), key=lambda g: (-cleaned[g], g))[: int(top_k)]
    return CellSentence(
        cell_type=cell_type.strip() or "unknown_cell",
        tissue=tissue.strip() or "unknown_tissue",
        donor_id=donor_id.strip() or "donor_0",
        ordered_genes=tuple(ranked),
        expression_tpm=cleaned,
        top_k=int(top_k),
    )


def decode_cell_sentence(sentence_text: str) -> tuple[str, str, tuple[str, ...]]:
    """Decode a canonical ``CellSentence.as_text()`` string into ``(cell_type, tissue, ordered_genes)``."""
    if not sentence_text or not sentence_text.strip():
        raise ValueError("sentence_text must be non-empty.")
    ct_match = re.search(r"cell_type=([^|]+)", sentence_text)
    ti_match = re.search(r"tissue=([^|]+)", sentence_text)
    cell_type = ct_match.group(1).strip() if ct_match else "unknown_cell"
    tissue = ti_match.group(1).strip() if ti_match else "unknown_tissue"
    gene_part = sentence_text.split("genes:", 1)[1] if "genes:" in sentence_text else sentence_text
    genes = tuple(tok.strip().upper() for tok in gene_part.split() if tok.strip())
    if not genes:
        raise ValueError("No gene tokens found in sentence_text.")
    return cell_type, tissue, genes


@dataclass(frozen=True)
class PerturbationSpec:
    """Strictly typed CellGemma perturbation specification across all 4 classes + combinations."""

    name: str
    perturbation_class: PerturbationClass
    smiles: str | None = None
    target_genes: tuple[str, ...] = ()
    edit_mode: EditMode = "inhibition"
    dose_uM: float | None = None
    duration_h: float = 24.0
    ppi_neighbors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    components: tuple[PerturbationSpec, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("PerturbationSpec.name must be non-empty.")
        if self.duration_h <= 0.0 or not math.isfinite(self.duration_h):
            raise ValueError(f"duration_h must be finite and > 0, got {self.duration_h}.")
        if self.dose_uM is not None and (self.dose_uM < 0.0 or not math.isfinite(self.dose_uM)):
            raise ValueError(f"dose_uM must be finite and >= 0, got {self.dose_uM}.")
        if self.perturbation_class == "combination" and len(self.components) < 2:
            raise ValueError("combination PerturbationSpec requires at least 2 components.")
        if self.perturbation_class == "crispr" and not self.target_genes:
            raise ValueError("crispr PerturbationSpec requires non-empty target_genes.")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "perturbation_class": self.perturbation_class,
            "smiles": self.smiles,
            "target_genes": list(self.target_genes),
            "edit_mode": self.edit_mode,
            "dose_uM": self.dose_uM,
            "duration_h": self.duration_h,
            "n_components": len(self.components),
        }


@dataclass(frozen=True)
class DifferentialExpressionShift:
    """Two-stage CellGemma perturbation shift: Stage-1 ranked residual tokens + Stage-2 continuous LFC/TPM."""

    perturbation_name: str
    perturbation_class: PerturbationClass
    cell_type: str
    backend_name: str
    ranked_residual_tokens: tuple[str, ...]
    residual_lfc: dict[str, float]
    baseline_mean_shift_lfc: dict[str, float]
    total_lfc: dict[str, float]
    post_expression_tpm: dict[str, float]
    upregulated_genes: tuple[tuple[str, float], ...]
    downregulated_genes: tuple[tuple[str, float], ...]
    activated_resistance_pathways: tuple[str, ...]
    antigen_presentation_delta_lfc: float
    summary: str
    is_continuous_lfc: bool = True
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("cellgemma_mechanistic_ppi")
    )
    provenance: ProvenanceStamp | None = None

    def require_continuous_lfc(self, *, context: str = "quantitative LFC/TPM calculation") -> DifferentialExpressionShift:
        """Fail loud with ``EpistemicTypeError`` if this shift carries only dimensionless ``rank_ordinal`` scores."""
        if not self.is_continuous_lfc:
            raise EpistemicTypeError(
                f"Epistemic refusal in {context}: shift from backend `{self.backend_name}` has "
                "is_continuous_lfc=False (Stage-1 rank_ordinal proxy only — NOT continuous log2 fold-changes). "
                "Attach a calibrated Stage-2 ExpressionDecoder before computing TPM or biophysical coupling."
            )
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "perturbation_name": self.perturbation_name,
            "perturbation_class": self.perturbation_class,
            "cell_type": self.cell_type,
            "backend_name": self.backend_name,
            "is_continuous_lfc": self.is_continuous_lfc,
            "ranked_residual_tokens": list(self.ranked_residual_tokens[:40]),
            "residual_lfc": {k: round(v, 4) for k, v in self.residual_lfc.items()},
            "total_lfc": {k: round(v, 4) for k, v in self.total_lfc.items()},
            "post_expression_tpm": {k: round(v, 3) for k, v in self.post_expression_tpm.items()},
            "upregulated_genes": [[g, round(v, 4)] for g, v in self.upregulated_genes[:20]],
            "downregulated_genes": [[g, round(v, 4)] for g, v in self.downregulated_genes[:20]],
            "activated_resistance_pathways": list(self.activated_resistance_pathways),
            "antigen_presentation_delta_lfc": round(self.antigen_presentation_delta_lfc, 4),
            "method_provenance": self.method_provenance.to_dict(),
            "is_prediction": True,
            "not_wet_lab_evidence": True,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


# ---------------------------------------------------------------------------
# Virtual-Cell Backend Protocol, Mechanistic Propagator & HuggingFace CellGemma
# ---------------------------------------------------------------------------


@runtime_checkable
class VirtualCellBackend(Protocol):
    """Protocol for CellGemma or mechanistic single-cell perturbation predictors."""

    @property
    def name(self) -> str: ...

    def predict_shift(
        self,
        cell: CellSentence,
        perturbation: PerturbationSpec,
        *,
        baseline_mean_shift: Mapping[str, float] | None = None,
    ) -> DifferentialExpressionShift:
        """Predict treatment-specific residual differential expression relative to population-average baseline."""
        ...


def _basal_activity_gate(tpm: float, *, is_seed_or_cytokine: bool = False) -> float:
    """Smooth Michaelis-Menten cell-state activity gate in [0.15, 1.0] (or 1.0 for exogenous ligands)."""
    if is_seed_or_cytokine:
        return 1.0
    x = math.log1p(max(0.0, float(tpm)))
    # If upstream TF/RTK is completely absent in a healthy organ (TPM ~ 0), gate damps propagation strongly
    return 0.08 + 0.92 * (x / (x + 1.4))


def _assemble_shift_report(
    *,
    cell: CellSentence,
    perturbation: PerturbationSpec,
    backend_name: str,
    residual_lfc: dict[str, float],
    baseline_mean_shift: Mapping[str, float],
    min_token_abs_lfc: float = 0.15,
    is_continuous_lfc: bool = True,
    method_provenance: MethodProvenance | None = None,
) -> DifferentialExpressionShift:
    """Build a canonical two-stage ``DifferentialExpressionShift`` from residual LFC values."""
    all_genes = sorted(set(cell.expression_tpm.keys()) | set(residual_lfc.keys()) | set(baseline_mean_shift.keys()))
    base_clean = {g: float(baseline_mean_shift.get(g, 0.0)) for g in all_genes if abs(float(baseline_mean_shift.get(g, 0.0))) > 1e-9}
    res_clean = {g: float(residual_lfc.get(g, 0.0)) for g in all_genes if abs(float(residual_lfc.get(g, 0.0))) > 1e-6}
    total_lfc: dict[str, float] = {}
    post_tpm: dict[str, float] = {}

    for g in all_genes:
        tot = float(residual_lfc.get(g, 0.0)) + (float(baseline_mean_shift.get(g, 0.0)) if is_continuous_lfc else 0.0)
        if abs(tot) > 1e-6:
            total_lfc[g] = tot
        if is_continuous_lfc:
            pre = float(cell.expression_tpm.get(g, 0.0))
            # For genes induced de novo from near-zero baseline, use 0.25 TPM pseudocount floor only on positive shift
            base_expr = pre if pre > 0.0 else (0.25 if tot > 0.25 else 0.0)
            post_tpm[g] = max(0.0, base_expr * (2.0 ** max(-8.0, min(8.0, tot))))

    # Stage-1 ranked residual tokens (+GENE / -GENE ordered by |residual_lfc|)
    sig_items = [(g, v) for g, v in res_clean.items() if abs(v) >= float(min_token_abs_lfc)]
    sig_items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    tokens = tuple(f"{'+' if v > 0.0 else '-'}{g}" for g, v in sig_items)
    up = tuple(sorted(((g, v) for g, v in res_clean.items() if v >= float(min_token_abs_lfc)), key=lambda kv: (-kv[1], kv[0])))
    down = tuple(sorted(((g, v) for g, v in res_clean.items() if v <= -float(min_token_abs_lfc)), key=lambda kv: (kv[1], kv[0])))

    # Flag activated resistance & backup survival pathways with honest unit label
    unit_tag = "LFC" if is_continuous_lfc else "rank_ordinal"
    res_paths: list[str] = []
    for g, v in up:
        if g in SURFACE_ESCAPE_RECEPTORS and v >= 0.45:
            res_paths.append(f"surface_bypass:{g}(+{v:.2f} {unit_tag})")
        elif g in INTRACELLULAR_SURVIVAL_BUFFERS and v >= 0.45:
            res_paths.append(f"survival_buffer:{g}(+{v:.2f} {unit_tag})")

    mhc_vals = [float(res_clean.get(g, 0.0)) for g in MHC1_PRESENTATION_GENES if g in res_clean]
    mhc_delta = float(np.mean(mhc_vals)) if mhc_vals else 0.0

    top_up_str = ", ".join(f"+{g}({v:+.2f})" for g, v in up[:4]) or "none"
    top_dn_str = ", ".join(f"-{g}({v:+.2f})" for g, v in down[:3]) or "none"
    scale_note = (
        f"MHC-I delta={mhc_delta:+.2f} LFC"
        if is_continuous_lfc
        else f"MHC-I ordinal_score={mhc_delta:+.2f} [RANK_ORDINAL ONLY — NO TPM/LFC DECODER]"
    )
    summary = (
        f"Virtual-cell shift ({backend_name}, {cell.cell_type}, {perturbation.name}[{perturbation.perturbation_class}]): "
        f"top_up=[{top_up_str}], top_down=[{top_dn_str}], {scale_note}, "
        f"resistance_flags={len(res_paths)}."
    )
    return DifferentialExpressionShift(
        perturbation_name=perturbation.name,
        perturbation_class=perturbation.perturbation_class,
        cell_type=cell.cell_type,
        backend_name=backend_name,
        ranked_residual_tokens=tokens,
        residual_lfc=res_clean,
        baseline_mean_shift_lfc=base_clean,
        total_lfc=total_lfc,
        post_expression_tpm=post_tpm,
        upregulated_genes=up,
        downregulated_genes=down,
        activated_resistance_pathways=tuple(res_paths),
        antigen_presentation_delta_lfc=mhc_delta,
        summary=summary,
        is_continuous_lfc=is_continuous_lfc,
        method_provenance=(
            method_provenance
            if method_provenance is not None
            else get_method_provenance("cellgemma_mechanistic_ppi")
        ),
        provenance=capture_provenance(
            input_sha256=hash_payload(
                {"cell": cell.to_dict(), "pert": perturbation.to_dict(), "backend": backend_name}
            ),
            parameters={"perturbation": perturbation.name, "backend": backend_name},
        ),
    )


class MechanisticPathwayVirtualCell:
    """Zero-dependency, cell-state-gated signed regulatory & PPI perturbation propagator.

    Satisfies both ``VirtualCellBackend`` and ``CellGemmaBackend`` (from ``demotic.design.translational``).
    Uses curated oncology/immunotherapy signaling circuits with 3-hop damped diffusion, Michaelis-Menten
    saturation, basal transcription-factor expression gating, and combinatorial non-linear epistasis.
    """

    def __init__(
        self,
        *,
        regulatory_graph: Mapping[str, Sequence[tuple[str, float]]] | None = None,
        n_hops: int = 3,
        hop_damping: float = 0.68,
    ) -> None:
        if n_hops < 1 or n_hops > 6:
            raise ValueError(f"n_hops must lie in [1, 6], got {n_hops}.")
        if not (0.1 <= hop_damping <= 1.0):
            raise ValueError(f"hop_damping must lie in [0.1, 1.0], got {hop_damping}.")
        self._graph: dict[str, tuple[tuple[str, float], ...]] = {
            k.upper(): tuple((t.upper(), float(w)) for t, w in v)
            for k, v in (regulatory_graph if regulatory_graph is not None else CURATED_REGULATORY_GRAPH).items()
        }
        self._n_hops = int(n_hops)
        self._damping = float(hop_damping)

    @property
    def name(self) -> str:
        return "demotic_mechanistic_regulatory_graph_v1"

    def _seed_deltas(self, perturbation: PerturbationSpec) -> dict[str, float]:
        seeds: dict[str, float] = {}
        key = perturbation.name.strip().lower()
        dose_scale = 1.0
        if perturbation.dose_uM is not None:
            # Hill dose scaling normalized around EC50 ~ 0.5 uM
            d = float(perturbation.dose_uM)
            dose_scale = (2.0 * d) / (d + 0.5) if d > 0.0 else 0.0
        dur_scale = min(1.35, max(0.35, math.log1p(perturbation.duration_h) / math.log1p(24.0)))
        scale = dose_scale * dur_scale

        if key in CURATED_PERTURBATION_SEEDS:
            for g, w in CURATED_PERTURBATION_SEEDS[key]:
                seeds[g] = seeds.get(g, 0.0) + w * scale

        sign_map = {
            "knockout": -2.6,
            "knockdown": -1.7,
            "inhibition": -1.9,
            "activation": 2.1,
            "stimulation": 2.0,
        }
        base_mag = sign_map[perturbation.edit_mode] * scale
        for raw_g in perturbation.target_genes:
            g = raw_g.strip().upper()
            if g and g not in seeds:
                seeds[g] = base_mag

        # If perturbation is a cytokine named directly by gene symbol (e.g. "IFNG", "TGFB1")
        if not seeds and perturbation.perturbation_class == "cytokine":
            g = perturbation.name.strip().upper()
            seeds[g] = 2.0 * scale

        # If a novel small molecule carries SMILES + ppi_neighbors without curated target seeds,
        # seed its declared PPI target anchors cleanly instead of returning empty.
        if not seeds and perturbation.ppi_neighbors:
            for anchor in perturbation.ppi_neighbors:
                seeds[anchor.strip().upper()] = base_mag * 0.85

        return seeds

    def _propagate_single(self, cell: CellSentence, perturbation: PerturbationSpec) -> dict[str, float]:
        seeds = self._seed_deltas(perturbation)
        if not seeds:
            return {}

        # Merge perturbation-specific local STRING PPI neighbors onto a copy of the graph
        adj: dict[str, list[tuple[str, float]]] = {k: list(v) for k, v in self._graph.items()}
        for src, nbrs in perturbation.ppi_neighbors.items():
            s = src.strip().upper()
            adj.setdefault(s, [])
            existing = {t for t, _ in adj[s]}
            for nb in nbrs:
                t = nb.strip().upper()
                if t and t not in existing:
                    adj[s].append((t, 0.45))

        exogenous = perturbation.perturbation_class == "cytokine"
        accum: dict[str, float] = dict(seeds)
        frontier: dict[str, float] = dict(seeds)

        for hop in range(self._n_hops):
            next_frontier: dict[str, float] = {}
            decay = self._damping ** (hop + 1)
            for src, delta in frontier.items():
                if abs(delta) < 1e-4:
                    continue
                # Lineage/cell-state gating: an inactive upstream regulator cannot strongly drive downstream targets
                gate = _basal_activity_gate(cell.tpm(src), is_seed_or_cytokine=(exogenous and hop == 0))
                # If a gene is directly knocked out/inhibited at hop 0, its downstream effect scales with
                # whether the target pathway was actually active in this cell!
                eff_delta = delta * gate
                for tgt, weight in adj.get(src, ()):
                    # Downstream transcription requires either positive activation or basal expression to downregulate
                    tgt_gate = 1.0
                    contrib = eff_delta * weight * decay
                    if contrib > 0.0 and src in ("MITF", "TFEB") and cell.tpm(src) < 0.2:
                        # Lineage-restricted TF absent in healthy vital organs (e.g. cardiomyocyte) -> damped
                        tgt_gate = 0.12
                    next_frontier[tgt] = next_frontier.get(tgt, 0.0) + contrib * tgt_gate
            for g, v in next_frontier.items():
                accum[g] = accum.get(g, 0.0) + v
            frontier = next_frontier

        # Smooth biophysical saturation (log2FC bounded cleanly in [-4.0, +4.0])
        return {g: 4.0 * math.tanh(v / 4.0) for g, v in accum.items() if abs(v) > 1e-5}

    def predict_shift(
        self,
        cell: CellSentence,
        perturbation: PerturbationSpec,
        *,
        baseline_mean_shift: Mapping[str, float] | None = None,
    ) -> DifferentialExpressionShift:
        base_shift = (
            dict(DEFAULT_POPULATION_MEAN_SHIFT)
            if baseline_mean_shift is None
            else {k.upper(): float(v) for k, v in baseline_mean_shift.items()}
        )

        if perturbation.perturbation_class == "combination":
            comp_deltas = [self._propagate_single(cell, c) for c in perturbation.components]
            all_g = sorted({g for d in comp_deltas for g in d})
            combined: dict[str, float] = {}
            for g in all_g:
                vals = [d.get(g, 0.0) for d in comp_deltas]
                linear_sum = sum(vals)
                # Non-linear combinatorial epistasis: concordant co-directional convergence gets
                # positive synergy bonus; opposing arms partially cancel with sub-additive saturation.
                nonzero = [v for v in vals if abs(v) > 0.15]
                synergy = 0.0
                if len(nonzero) >= 2 and all(v > 0.0 for v in nonzero):
                    synergy = 0.25 * math.sqrt(sum(v * v for v in nonzero))
                elif len(nonzero) >= 2 and all(v < 0.0 for v in nonzero):
                    synergy = -0.25 * math.sqrt(sum(v * v for v in nonzero))
                combined[g] = 4.2 * math.tanh((linear_sum + synergy) / 4.2)
            residual = combined
        else:
            residual = self._propagate_single(cell, perturbation)

        return _assemble_shift_report(
            cell=cell,
            perturbation=perturbation,
            backend_name=self.name,
            residual_lfc=residual,
            baseline_mean_shift=base_shift,
        )

    # Backward-compatible CellGemmaBackend protocol method (demotic.design.translational)
    def predict_perturbation_response(
        self,
        target_gene: str,
        cell_state: str,
        modality: str,
    ) -> dict[str, float]:
        g = target_gene.strip().upper()
        cell = encode_cell_sentence(
            {g: 25.0, "EGFR": 30.0, "MAPK1": 25.0, "MITF": 12.0, "HLA-A": 20.0, "B2M": 30.0},
            cell_type=cell_state,
            tissue=cell_state,
        )
        pert = PerturbationSpec(
            name=f"{modality}_block_{g}",
            perturbation_class="crispr",
            target_genes=(g,),
            edit_mode="inhibition",
        )
        shift = self.predict_shift(cell, pert)
        bypass_pressure = sum(max(0.0, shift.residual_lfc.get(r, 0.0)) for r in SURFACE_ESCAPE_RECEPTORS if r != g)
        efficacy = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-(-shift.residual_lfc.get(g, 0.0) - 0.5)))))
        return {
            "efficacy_score": round(efficacy, 4),
            "bypass_escape_pressure_lfc": round(bypass_pressure, 4),
            "mhc1_delta_lfc": round(shift.antigen_presentation_delta_lfc, 4),
        }


# ---------------------------------------------------------------------------
# Stage-2 ExpressionDecoders (MLP & Per-Gene BMA RKHS + Constrained Bayes)
# ---------------------------------------------------------------------------


@runtime_checkable
class ExpressionDecoder(Protocol):
    """Protocol for Stage-2 continuous gene-expression decoders mapping Stage-1 features to LFCs."""

    @property
    def gene_names(self) -> tuple[str, ...]: ...

    def decode(self, features: np.ndarray) -> np.ndarray:
        """Map 1D ``(D,)`` or 2D ``(N, D)`` feature matrix into continuous LFC vector(s) ``(G,)`` / ``(N, G)``."""
        ...


class MLPExpressionDecoder:
    """Dataset-specific 2-layer GELU/ReLU MLP Stage-2 ExpressionDecoder loadable from ``.npz`` or ``.json``.

    Implements Google DeepMind CellGemma's lightweight Stage-2 ``ExpressionDecoder`` forward pass in
    pure NumPy (zero PyTorch dependency at inference time).
    """

    def __init__(
        self,
        *,
        gene_names: Sequence[str],
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        activation: Literal["gelu", "relu", "tanh"] = "gelu",
        validation_scope: ValidationScope = "unvalidated",
    ) -> None:
        self._genes = tuple(str(g).strip().upper() for g in gene_names)
        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.activation = activation
        self.validation_scope: ValidationScope = validation_scope
        if self.w1.ndim != 2 or self.w2.ndim != 2:
            raise ValueError("w1 and w2 must be 2D matrices.")
        if self.w1.shape[1] != self.b1.shape[0] or self.w1.shape[1] != self.w2.shape[0]:
            raise ValueError("Hidden dimension mismatch across w1, b1, w2.")
        if self.w2.shape[1] != len(self._genes) or self.b2.shape[0] != len(self._genes):
            raise ValueError("Output dimension of w2/b2 must match len(gene_names).")

    @property
    def gene_names(self) -> tuple[str, ...]:
        return self._genes

    def decode(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        if x.shape[1] != self.w1.shape[0]:
            raise ValueError(f"Expected feature dim {self.w1.shape[0]}, got {x.shape[1]}.")
        h = x @ self.w1 + self.b1[None, :]
        if self.activation == "relu":
            h = np.maximum(0.0, h)
        elif self.activation == "tanh":
            h = np.tanh(h)
        else:
            # Exact Gaussian Error Linear Unit (GELU)
            h = 0.5 * h * (1.0 + np.vectorize(math.erf)(h / math.sqrt(2.0)))
        out = h @ self.w2 + self.b2[None, :]
        return out[0] if squeeze else out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            decoder_kind=np.array("mlp"),
            activation=np.array(self.activation),
            gene_names=np.array(self._genes, dtype=str),
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )
        return p


class PerGeneBMARKHSDecoder:
    """Zero-SGD analytical Stage-2 ExpressionDecoder: Per-Gene BMA RKHS + Shen-Louis (1998) Constrained Bayes.

    Implements closed-form scale-invariant leave-one-out PRESS Bayesian Model Averaging over a
    logarithmic regularization grid (``linear`` / ``rbf`` / ``laplace`` kernels) plus practice-LOO-gated
    Shen & Louis (1998, JRSS-B) Constrained-Bayes variance restoration (zero shrinkage inflation on
    unpredictable genes with LOO R^2 <= 0).
    """

    def __init__(
        self,
        *,
        kernel: Literal["linear", "rbf", "laplace"] = "linear",
        bma_tau: float = 0.25,
        constrained_bayes: bool = True,
        cb_step: float = 0.25,
        cb_max_scale: float = 2.0,
        scale_invariant: bool = True,
        validation_scope: ValidationScope = "unvalidated",
    ) -> None:
        self.kernel = kernel
        self.bma_tau = float(bma_tau)
        self.constrained_bayes = bool(constrained_bayes)
        self.cb_step = float(cb_step)
        self.cb_max_scale = float(cb_max_scale)
        self.scale_invariant = bool(scale_invariant)
        self.validation_scope: ValidationScope = validation_scope
        self._genes: tuple[str, ...] = ()
        self._x_train: np.ndarray | None = None
        self._dual_coef: np.ndarray | None = None
        self._y_mean: np.ndarray | None = None
        self._cb_factors: np.ndarray | None = None
        self._gamma: float = 1.0
        self.loo_r2_per_gene_: np.ndarray | None = None

    @property
    def gene_names(self) -> tuple[str, ...]:
        return self._genes

    def _normalize_rows(self, x: np.ndarray) -> np.ndarray:
        if not self.scale_invariant:
            return x
        rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-12)
        return x / rms

    def _kernel_matrix(self, a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
        if self.kernel == "linear":
            return (a @ b.T) / max(float(a.shape[1]), 1.0)
        if self.kernel == "rbf":
            a2 = np.sum(a * a, axis=1, keepdims=True)
            b2 = np.sum(b * b, axis=1, keepdims=True).T
            d2 = np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))
            return np.exp(-gamma * d2)
        # Heavy-tailed Laplace kernel exp(-gamma * ||a - b||_1) via C-level scipy cdist (zero 3D broadcast!)
        from scipy.spatial.distance import cdist

        d1 = cdist(a, b, metric="cityblock")
        return np.exp(-gamma * d1)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        gene_names: Sequence[str],
        lambda_grid: Sequence[float] | None = None,
    ) -> PerGeneBMARKHSDecoder:
        """Fit exact closed-form per-gene BMA RKHS dual weights and LOO-gated Constrained-Bayes factors."""
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 3:
            raise ValueError("Require 2D x_train (N, D) and y_train (N, G) with matching N >= 3.")
        if y.shape[1] != len(gene_names):
            raise ValueError("len(gene_names) must match y_train.shape[1].")

        n, g = y.shape
        xn = self._normalize_rows(x)
        y_mean = np.mean(y, axis=0)
        yc = y - y_mean[None, :]

        # Median-distance heuristic bandwidth for RBF/Laplace kernels
        if self.kernel == "rbf":
            d2 = np.maximum(0.0, np.sum(xn * xn, axis=1, keepdims=True) + np.sum(xn * xn, axis=1) - 2.0 * (xn @ xn.T))
            med = float(np.median(d2[d2 > 1e-12])) if np.any(d2 > 1e-12) else 1.0
            gamma = 1.0 / max(med, 1e-6)
        elif self.kernel == "laplace":
            from scipy.spatial.distance import cdist

            d1 = cdist(xn, xn, metric="cityblock")
            med = float(np.median(d1[d1 > 1e-12])) if np.any(d1 > 1e-12) else 1.0
            gamma = 1.0 / max(med, 1e-6)
        else:
            gamma = 1.0

        kmat = self._kernel_matrix(xn, xn, gamma)
        eigvals, eigvecs = np.linalg.eigh(kmat)
        eigvals = np.maximum(eigvals, 0.0)
        eigvecs_sq = eigvecs * eigvecs  # (N, N) precomputed once
        qty = eigvecs.T @ yc  # (N, G)

        lams = (
            np.asarray(lambda_grid, dtype=np.float64)
            if lambda_grid is not None
            else np.logspace(-3, 3, 13)
        )
        m_grid = len(lams)
        loo_mse = np.zeros((m_grid, g), dtype=np.float64)
        inv_s_mat = np.empty((m_grid, n), dtype=np.float64)
        loo_scales: list[np.ndarray] = []
        alphas_list: list[np.ndarray] = []

        # Exact spectral shortcut: residual y_c - H_lam y_c = lam * alpha_lam (halves all DGEMMs!)
        for idx_l, lam_raw in enumerate(lams):
            lam = float(lam_raw)
            inv_s = 1.0 / (eigvals + lam)
            inv_s_mat[idx_l] = inv_s
            filt = eigvals * inv_s  # eigenvalues of hat matrix H
            h_diag = np.clip(eigvecs_sq @ filt, 0.0, 1.0 - 1e-6)
            alpha_l = eigvecs @ (inv_s[:, None] * qty)
            scale_l = lam / (1.0 - h_diag)
            loo_err = scale_l[:, None] * alpha_l
            loo_mse[idx_l] = np.mean(loo_err * loo_err, axis=0) + 1e-12
            loo_scales.append(scale_l)
            alphas_list.append(alpha_l)

        # Exact per-gene BMA posterior weights over lambda grid
        log_lik = -0.5 * float(n) * np.log(loo_mse) / max(self.bma_tau, 1e-3)
        log_lik -= np.max(log_lik, axis=0, keepdims=True)
        weights = np.exp(log_lik)
        weights /= np.sum(weights, axis=0, keepdims=True)  # (M, G)

        # Single BLAS DGEMM for exact BMA dual weights across all M lambdas simultaneously!
        eff_inv_s = inv_s_mat.T @ weights  # (N, G)
        dual = eigvecs @ (eff_inv_s * qty)

        # Cache-contiguous accumulation of BMA LOO predictions (zero 3D einsum overhead!)
        loo_err_bma = np.zeros((n, g), dtype=np.float64)
        for idx_l in range(m_grid):
            loo_err_bma += (loo_scales[idx_l][:, None] * weights[idx_l][None, :]) * alphas_list[idx_l]
        loo_pred = yc - loo_err_bma

        # Practice-LOO R^2 and Shen & Louis (1998) Constrained-Bayes variance restoration
        var_y = np.var(yc, axis=0) + 1e-12
        var_err = np.mean((yc - loo_pred) ** 2, axis=0)
        loo_r2 = 1.0 - var_err / var_y
        cb_factors = np.ones(g, dtype=np.float64)
        if self.constrained_bayes:
            std_y = np.sqrt(var_y)
            std_p = np.sqrt(np.var(loo_pred, axis=0) + 1e-12)
            raw_ratio = np.clip(std_y / std_p, 1.0, self.cb_max_scale)
            gate = np.sqrt(np.maximum(0.0, loo_r2))
            cb_factors = 1.0 + self.cb_step * gate * (raw_ratio - 1.0)
            cb_factors = np.where(loo_r2 > 0.0, np.clip(cb_factors, 1.0, self.cb_max_scale), 1.0)

        self._genes = tuple(str(gn).strip().upper() for gn in gene_names)
        self._x_train = xn
        self._dual_coef = dual
        self._y_mean = y_mean
        self._cb_factors = cb_factors
        self._gamma = gamma
        self.loo_r2_per_gene_ = loo_r2
        return self

    def decode(self, features: np.ndarray) -> np.ndarray:
        if self._x_train is None or self._dual_coef is None or self._y_mean is None or self._cb_factors is None:
            raise RuntimeError("PerGeneBMARKHSDecoder must be fitted or loaded before decode().")
        x = np.asarray(features, dtype=np.float64)
        squeeze = x.ndim == 1
        if squeeze:
            x = x[None, :]
        xn = self._normalize_rows(x)
        k_test = self._kernel_matrix(xn, self._x_train, self._gamma)
        raw = (k_test @ self._dual_coef) * self._cb_factors[None, :] + self._y_mean[None, :]
        return raw[0] if squeeze else raw

    def save(self, path: str | Path) -> Path:
        if self._x_train is None or self._dual_coef is None or self._y_mean is None or self._cb_factors is None:
            raise RuntimeError("Cannot save an unfitted PerGeneBMARKHSDecoder.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            decoder_kind=np.array("bma_rkhs"),
            kernel=np.array(self.kernel),
            scale_invariant=np.array(self.scale_invariant),
            gamma=np.array(self._gamma, dtype=np.float64),
            gene_names=np.array(self._genes, dtype=str),
            x_train=self._x_train,
            dual_coef=self._dual_coef,
            y_mean=self._y_mean,
            cb_factors=self._cb_factors,
        )
        return p


def load_expression_decoder(path: str | Path) -> ExpressionDecoder:
    """Load a persisted Stage-2 ``ExpressionDecoder`` (``MLPExpressionDecoder`` or ``PerGeneBMARKHSDecoder``)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage-2 ExpressionDecoder checkpoint not found: {p}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return MLPExpressionDecoder(
            gene_names=raw["gene_names"],
            w1=np.asarray(raw["w1"], dtype=np.float64),
            b1=np.asarray(raw["b1"], dtype=np.float64),
            w2=np.asarray(raw["w2"], dtype=np.float64),
            b2=np.asarray(raw["b2"], dtype=np.float64),
            activation=raw.get("activation", "gelu"),
        )
    data = np.load(p, allow_pickle=False)
    kind = str(data["decoder_kind"].item()) if "decoder_kind" in data else "mlp"
    genes = [str(g) for g in data["gene_names"].tolist()]
    if kind == "bma_rkhs":
        k_raw = str(data["kernel"].item())
        kernel_lit: Literal["linear", "rbf", "laplace"]
        if k_raw == "linear":
            kernel_lit = "linear"
        elif k_raw == "laplace":
            kernel_lit = "laplace"
        elif k_raw == "rbf":
            kernel_lit = "rbf"
        else:
            raise ValueError(f"Unsupported BMA RKHS kernel {k_raw!r} in {p}.")
        dec = PerGeneBMARKHSDecoder(
            kernel=kernel_lit,
            scale_invariant=bool(data["scale_invariant"].item()),
        )
        dec._genes = tuple(genes)
        dec._gamma = float(data["gamma"].item())
        dec._x_train = np.asarray(data["x_train"], dtype=np.float64)
        dec._dual_coef = np.asarray(data["dual_coef"], dtype=np.float64)
        dec._y_mean = np.asarray(data["y_mean"], dtype=np.float64)
        dec._cb_factors = np.asarray(data["cb_factors"], dtype=np.float64)
        return dec
    act_raw = str(data["activation"].item()) if "activation" in data else "gelu"
    act_lit: Literal["gelu", "relu", "tanh"]
    if act_raw == "relu":
        act_lit = "relu"
    elif act_raw == "tanh":
        act_lit = "tanh"
    elif act_raw == "gelu":
        act_lit = "gelu"
    else:
        raise ValueError(f"Unsupported MLP activation {act_raw!r} in {p}.")
    return MLPExpressionDecoder(
        gene_names=genes,
        w1=np.asarray(data["w1"], dtype=np.float64),
        b1=np.asarray(data["b1"], dtype=np.float64),
        w2=np.asarray(data["w2"], dtype=np.float64),
        b2=np.asarray(data["b2"], dtype=np.float64),
        activation=act_lit,
    )


class HuggingFaceCellGemmaBackend:
    """Production local-GPU/CPU Hugging Face backend for Google DeepMind ``google/cellgemma-e4b``.

    Implements CellGemma's two-stage architecture honestly:
      - Stage 1: Gemma 4 E4B autoregressive prediction of compact ranked residual tokens (``+GENE`` / ``-GENE``)
        conditioned on the whole-gene ``CellSentence`` and perturbation metadata (SMILES / CRISPR / cytokine / PPI).
      - Stage 2: When ``decoder_weights_path`` (or an in-memory ``expression_decoder``) is provided, loads and
        executes the fitted ``MLPExpressionDecoder`` or ``PerGeneBMARKHSDecoder`` to produce continuous LFCs
        tagged ``fidelity='approximate'``. When NO Stage-2 decoder is attached, returns explicit bounded
        ``rank_ordinal_residual`` scores in ``[-1, +1]`` tagged ``is_continuous_lfc=False`` and
        ``fidelity='rank_ordinal'`` (NEVER fabricates continuous log-fold-changes from rank decay!).
    """

    def __init__(
        self,
        *,
        model_id: str = "google/cellgemma-e4b",
        decoder_weights_path: str | Path | None = None,
        expression_decoder: ExpressionDecoder | None = None,
        device: str = "auto",
        max_new_tokens: int = 256,
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.decoder_weights_path = str(decoder_weights_path) if decoder_weights_path is not None else None
        self._decoder: ExpressionDecoder | None = (
            expression_decoder
            if expression_decoder is not None
            else (load_expression_decoder(decoder_weights_path) if decoder_weights_path is not None else None)
        )
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.local_files_only = bool(local_files_only)
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def name(self) -> str:
        stage2 = "+stage2_decoder" if self._decoder is not None else "+stage1_rank_ordinal"
        return f"cellgemma_hf:{self.model_id}{stage2}"

    @staticmethod
    def format_prompt(cell: CellSentence, perturbation: PerturbationSpec, *, max_genes: int = 512) -> str:
        """Format a deterministic CellGemma Stage-1 prompt with cell sentence and perturbation context."""
        lines = [
            "TASK: predict_residual_differential_expression",
            f"CELL_SENTENCE: {cell.as_text(max_genes=max_genes)}",
            f"PERTURBATION_NAME: {perturbation.name}",
            f"PERTURBATION_CLASS: {perturbation.perturbation_class}",
            f"EDIT_MODE: {perturbation.edit_mode}",
            f"DURATION_H: {perturbation.duration_h:g}",
        ]
        if perturbation.smiles:
            lines.append(f"SMILES: {perturbation.smiles}")
        if perturbation.dose_uM is not None:
            lines.append(f"DOSE_UM: {perturbation.dose_uM:g}")
        if perturbation.target_genes:
            lines.append("TARGET_GENES: " + " ".join(g.upper() for g in perturbation.target_genes))
        if perturbation.ppi_neighbors:
            ppi_str = "; ".join(
                f"{k.upper()}:{' '.join(v.upper() for v in vs)}" for k, vs in sorted(perturbation.ppi_neighbors.items())
            )
            lines.append(f"PPI_CONTEXT: {ppi_str}")
        if perturbation.components:
            comp_str = " + ".join(f"{c.name}({c.perturbation_class})" for c in perturbation.components)
            lines.append(f"COMBINATION_COMPONENTS: {comp_str}")
        lines.append("OUTPUT_RESIDUAL_TOKENS:")
        return "\n".join(lines) + "\n"

    @staticmethod
    def parse_residual_tokens(raw_text: str) -> dict[str, float]:
        """Parse Stage-1 ranked ``+GENE`` / ``-GENE`` tokens into bounded ``[-1, +1]`` ordinal rank scores.

        These values represent **rank-ordered directionality only** (NOT continuous biological log2 fold-changes;
        attach a Stage-2 ``ExpressionDecoder`` via ``decoder_weights_path`` for continuous LFC decoding).
        """
        matches = re.findall(r"([+-])([A-Za-z0-9][A-Za-z0-9._-]{1,20})", raw_text)
        unique: list[tuple[str, str]] = []
        seen: set[str] = set()
        for sign, raw_gene in matches:
            g = raw_gene.upper()
            if g not in seen:
                seen.add(g)
                unique.append((sign, g))
        n = len(unique)
        if n == 0:
            return {}
        # Honest normalized ordinal rank score in (0, 1] (signed): rank 0 -> +/-1.0, last -> +/-(1/n)
        return {
            g: ((n - idx) / float(n)) if sign == "+" else -((n - idx) / float(n))
            for idx, (sign, g) in enumerate(unique)
        }

    def decode_stage2_from_tokens(self, raw_text: str) -> tuple[dict[str, float], bool, MethodProvenance]:
        """Decode Stage-1 token output through an attached Stage-2 ``ExpressionDecoder`` if available."""
        ordinal = self.parse_residual_tokens(raw_text)
        if self._decoder is None:
            return ordinal, False, get_method_provenance("cellgemma_rank_ordinal")
        feat = np.array([float(ordinal.get(g, 0.0)) for g in self._decoder.gene_names], dtype=np.float64)
        lfc_vec = self._decoder.decode(feat)
        res = {
            g: float(v)
            for g, v in zip(self._decoder.gene_names, lfc_vec.tolist(), strict=True)
            if abs(float(v)) > 1e-6
        }
        base_prov = get_method_provenance("cellgemma_expression_decoder")
        dec_scope: ValidationScope = getattr(self._decoder, "validation_scope", "unvalidated")
        mprov = replace(base_prov, validation_scope=dec_scope)
        return res, True, mprov

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"HuggingFaceCellGemmaBackend requires `transformers` and `torch` to load `{self.model_id}`. "
                "Install them (`pip install transformers torch`) and download Apache-2.0 weights from "
                "https://huggingface.co/google/cellgemma-e4b, or use `MechanisticPathwayVirtualCell()` "
                "for zero-dependency regulatory-graph inference."
            ) from exc

        if self.revision is None and not self.local_files_only:
            import warnings

            warnings.warn(
                f"Loading HuggingFace model {self.model_id!r} without a pinned `revision` commit SHA; "
                "pass revision='<commit_sha>' for bit-reproducible provenance.",
                UserWarning,
                stacklevel=2,
            )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                torch_dtype=dtype,
                device_map=self.device if self.device != "cpu" else None,
                local_files_only=self.local_files_only,
            )
            self._model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CellGemma weights `{self.model_id}`: {exc}. "
                "Verify Hugging Face access / local cache for `google/cellgemma-e4b`."
            ) from exc

    def predict_shift(
        self,
        cell: CellSentence,
        perturbation: PerturbationSpec,
        *,
        baseline_mean_shift: Mapping[str, float] | None = None,
    ) -> DifferentialExpressionShift:
        self._ensure_loaded()
        import torch

        prompt = self.format_prompt(cell, perturbation)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        if hasattr(self._model, "device"):
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        decoded = str(self._tokenizer.decode(gen_tokens, skip_special_tokens=True))
        residual, is_cont, mprov = self.decode_stage2_from_tokens(decoded)
        base_shift = (
            dict(DEFAULT_POPULATION_MEAN_SHIFT)
            if baseline_mean_shift is None
            else {k.upper(): float(v) for k, v in baseline_mean_shift.items()}
        )
        return _assemble_shift_report(
            cell=cell,
            perturbation=perturbation,
            backend_name=self.name,
            residual_lfc=residual,
            baseline_mean_shift=base_shift,
            is_continuous_lfc=is_cont,
            method_provenance=mprov,
        )


def discover_cellgemma_backend(
    *,
    model_id: str = "google/cellgemma-e4b",
) -> dict[str, object]:
    """Probe local Python environment for Hugging Face ``transformers`` and cached ``google/cellgemma-e4b`` weights."""
    tf_installed = False
    cached = False
    try:
        import transformers  # noqa: F401

        tf_installed = True
    except ImportError:
        tf_installed = False

    if tf_installed:
        try:
            from huggingface_hub import try_to_load_from_cache

            hit = try_to_load_from_cache(repo_id=model_id, filename="config.json")
            cached = isinstance(hit, str) and bool(hit)
        except Exception:
            cached = False

    return {
        "model_id": model_id,
        "transformers_installed": tf_installed,
        "weights_cached_locally": cached,
        "recommended_backend": f"HuggingFaceCellGemmaBackend('{model_id}')"
        if cached
        else "MechanisticPathwayVirtualCell()",
    }


# ---------------------------------------------------------------------------
# MOONSHOT: Closed-Loop Virtual-Cell-to-Structure Co-Design Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VirtualCellCoDesignReport:
    """Unified multi-scale report coupling CellGemma perturbation shifts with 3D structure, TME BSB & Lean-4 proofs."""

    target_gene: str
    backend_name: str
    strategy: CoDesignStrategy
    # 1. Target sensitization & Trojan-horse off-tumor safety
    pre_tumor_tpm: float
    post_tumor_tpm: float
    target_fold_lift: float
    pre_selectivity_ratio: float
    post_selectivity_ratio: float
    worst_healthy_organ: str
    max_healthy_post_tpm: float
    trojan_horse_off_tumor_flag: bool
    pre_tissue_report: CellularContextReport
    post_tissue_report: CellularContextReport
    # 2. Antigen-Sensitization vs. Binding-Site Barrier (BSB) Paradox
    preferred_modality: ModalityTransport
    recommended_modality: ModalityTransport
    median_vessel_distance_um: float
    pre_penetration_um_by_modality: dict[str, float]
    post_penetration_um_by_modality: dict[str, float]
    bsb_collapse_detected: bool
    turing_fisher_certificate: TheoremCertificate
    spatial_tme_report: SpatialTMEReport | None
    # 3. Pre-emptive Transcriptional Escape-to-Bispecific Synthesis
    priming_shift: DifferentialExpressionShift | None
    blockade_shift: DifferentialExpressionShift
    escape_receptors_surface: tuple[tuple[str, float], ...]
    escape_buffers_intracellular: tuple[tuple[str, float], ...]
    preemptive_bispecific_partners: tuple[str, ...]
    epistasis_certificate: TheoremCertificate | None
    resistance_certificate: TheoremCertificate
    # 4. Structural, Acidic-TME Electrostatic & Priming-Amplified Immunogenicity Coupling
    selectivity_certificate: TheoremCertificate
    mhc1_presentation_lift_lfc: float
    immunogenicity_amplification_factor: float
    hla_report: HLAImmunogenicityReport | None
    effective_amplified_hla_burden: float | None
    acidic_tme_electrostatic_shift_kcal_mol: float | None
    # 5. Stupid-LLM-proof execution directives
    do_not_do: tuple[str, ...]
    recommended_next_calls: tuple[dict[str, object], ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_gene": self.target_gene,
            "backend_name": self.backend_name,
            "strategy": self.strategy,
            "pre_tumor_tpm": round(self.pre_tumor_tpm, 3),
            "post_tumor_tpm": round(self.post_tumor_tpm, 3),
            "target_fold_lift": round(self.target_fold_lift, 3),
            "pre_selectivity_ratio": round(self.pre_selectivity_ratio, 3),
            "post_selectivity_ratio": round(self.post_selectivity_ratio, 3),
            "worst_healthy_organ": self.worst_healthy_organ,
            "max_healthy_post_tpm": round(self.max_healthy_post_tpm, 3),
            "trojan_horse_off_tumor_flag": self.trojan_horse_off_tumor_flag,
            "preferred_modality": self.preferred_modality,
            "recommended_modality": self.recommended_modality,
            "median_vessel_distance_um": round(self.median_vessel_distance_um, 2),
            "pre_penetration_um_by_modality": {k: round(v, 2) for k, v in self.pre_penetration_um_by_modality.items()},
            "post_penetration_um_by_modality": {k: round(v, 2) for k, v in self.post_penetration_um_by_modality.items()},
            "bsb_collapse_detected": self.bsb_collapse_detected,
            "turing_fisher_certificate": self.turing_fisher_certificate.to_dict(),
            "spatial_tme_report": self.spatial_tme_report.to_dict() if self.spatial_tme_report else None,
            "priming_shift": self.priming_shift.to_dict() if self.priming_shift else None,
            "blockade_shift": self.blockade_shift.to_dict(),
            "escape_receptors_surface": [[g, round(v, 4)] for g, v in self.escape_receptors_surface],
            "escape_buffers_intracellular": [[g, round(v, 4)] for g, v in self.escape_buffers_intracellular],
            "preemptive_bispecific_partners": list(self.preemptive_bispecific_partners),
            "epistasis_certificate": self.epistasis_certificate.to_dict() if self.epistasis_certificate else None,
            "resistance_certificate": self.resistance_certificate.to_dict(),
            "selectivity_certificate": self.selectivity_certificate.to_dict(),
            "mhc1_presentation_lift_lfc": round(self.mhc1_presentation_lift_lfc, 4),
            "immunogenicity_amplification_factor": round(self.immunogenicity_amplification_factor, 3),
            "hla_report": self.hla_report.to_dict() if self.hla_report else None,
            "effective_amplified_hla_burden": None
            if self.effective_amplified_hla_burden is None
            else round(self.effective_amplified_hla_burden, 4),
            "acidic_tme_electrostatic_shift_kcal_mol": None
            if self.acidic_tme_electrostatic_shift_kcal_mol is None
            else round(self.acidic_tme_electrostatic_shift_kcal_mol, 4),
            "do_not_do": list(self.do_not_do),
            "recommended_next_calls": [dict(c) for c in self.recommended_next_calls],
            "is_prediction": True,
            "not_wet_lab_evidence": True,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _tpm_to_interstitial_antigen_nM(tpm: float, *, nM_per_tpm: float = 20.0) -> float:
    """Convert surface-target TPM to effective tumor interstitial receptor concentration (nM).

    Calibrated to Thurber, Schmidt & Wittrup (Adv. Drug Deliv. Rev. 2008): ~10-50 TPM corresponds to
    ~200-1000 nM interstitial receptor density (~2e5-1e6 receptors/cell at 3e8 cells/mL, void fraction 0.24).
    """
    return max(1.0, float(tpm) * float(nM_per_tpm))


def _thiele_penetration_um(
    modality: ModalityTransport,
    *,
    antigen_density_nM: float,
    plasma_conc_nM: float,
    internalization_rate_per_s: float,
    interstitial_void_fraction: float = 0.20,
) -> float:
    """Krogh/Thiele binding-site-barrier penetration depth (um) with capillary void-fraction Biot scaling."""
    d_eff = _MODALITY_DIFFUSIVITY_UM2_S[modality]
    ke = max(float(internalization_rate_per_s), 1e-8)
    ag = max(float(antigen_density_nM), 1e-6)
    c_wall = max(float(plasma_conc_nM) * float(interstitial_void_fraction), 1e-6)
    return math.sqrt(2.0 * d_eff * c_wall / (ke * ag))


def codesign_virtual_cell_to_structure(
    *,
    target_gene: str,
    tumor_cell: CellSentence,
    healthy_vital_cells: Mapping[str, CellSentence],
    priming_perturbation: PerturbationSpec | None = None,
    target_blockade_perturbation: PerturbationSpec | None = None,
    pose: Pose | None = None,
    interface: str | None = None,
    binder_chain: str | None = None,
    preferred_modality: ModalityTransport = "igg_antibody",
    median_vessel_distance_um: float = 110.0,
    spatial_tme_coords_um: Sequence[Sequence[float]] | None = None,
    spatial_tme_cell_types: Sequence[str] | None = None,
    plasma_conc_nM: float = 50.0,
    internalization_rate_per_s: float = 1e-4,
    min_engageable_tpm: float = 15.0,
    backend: VirtualCellBackend | None = None,
) -> VirtualCellCoDesignReport:
    """Run Demotic's closed-loop Virtual-Cell <-> 3D Structure <-> Spatial TME <-> Escape-Interception co-design.

    Couples CellGemma differential expression shifts across tumor and healthy vital organs directly into:
      1. Off-tumor Trojan-horse safety screening (``evaluate_cellular_tissue_context``),
      2. Antigen-sensitization vs. Krogh/Thiele Binding-Site Barrier modality selection (``TuringFisher.lean``),
      3. Pre-emptive bispecific escape-receptor interception & combinatorial epistasis (``Epistasis.lean`` & ``DrugResist.lean``),
      4. Priming-amplified HLA-I/II immunogenicity, acidic-TME electrostatics, and Hopfield selectivity (``HopfieldBarrier.lean``).
    """
    tg = target_gene.strip().upper()
    if not tg:
        raise ValueError("target_gene must be non-empty.")
    if not healthy_vital_cells:
        raise ValueError("healthy_vital_cells must contain at least one healthy organ CellSentence.")
    if preferred_modality not in _MODALITY_DIFFUSIVITY_UM2_S:
        raise ValueError(f"Unknown preferred_modality {preferred_modality!r}.")
    if median_vessel_distance_um <= 0.0 or not math.isfinite(median_vessel_distance_um):
        raise ValueError("median_vessel_distance_um must be finite and > 0.")

    vc: VirtualCellBackend = backend if backend is not None else MechanisticPathwayVirtualCell()

    # 1. Baseline & post-priming tumor vs. healthy vital-organ target expression
    pre_tumor_tpm = tumor_cell.tpm(tg)
    pre_healthy_map = {org: cell.tpm(tg) for org, cell in healthy_vital_cells.items()}
    pre_tissue = evaluate_cellular_tissue_context(
        target_gene=tg,
        tumor_expression_tpm=pre_tumor_tpm,
        healthy_tissue_tpm=pre_healthy_map,
        cell_state=tumor_cell.cell_type,
        modality=preferred_modality,
    )

    priming_shift: DifferentialExpressionShift | None = None
    post_healthy_map: dict[str, float] = dict(pre_healthy_map)
    if priming_perturbation is not None:
        priming_shift = vc.predict_shift(tumor_cell, priming_perturbation).require_continuous_lfc(
            context="codesign_virtual_cell_to_structure(priming_perturbation)"
        )
        post_tumor_tpm = float(priming_shift.post_expression_tpm.get(tg, pre_tumor_tpm))
        for org, hcell in healthy_vital_cells.items():
            h_shift = vc.predict_shift(hcell, priming_perturbation).require_continuous_lfc(
                context=f"codesign_virtual_cell_to_structure(healthy:{org})"
            )
            post_healthy_map[org] = float(h_shift.post_expression_tpm.get(tg, hcell.tpm(tg)))
        post_tumor_cell = encode_cell_sentence(
            priming_shift.post_expression_tpm,
            cell_type=f"{tumor_cell.cell_type}+primed",
            tissue=tumor_cell.tissue,
            donor_id=tumor_cell.donor_id,
        )
    else:
        post_tumor_tpm = pre_tumor_tpm
        post_tumor_cell = tumor_cell

    post_tissue = evaluate_cellular_tissue_context(
        target_gene=tg,
        tumor_expression_tpm=post_tumor_tpm,
        healthy_tissue_tpm=post_healthy_map,
        cell_state=post_tumor_cell.cell_type,
        modality=preferred_modality,
    )
    fold_lift = (post_tumor_tpm + 0.1) / (pre_tumor_tpm + 0.1)
    # Trojan-horse priming: priming lifts a healthy vital organ significantly and erodes tumor selectivity
    healthy_lift_ratios = [
        (post_healthy_map[o] + 0.1) / (pre_healthy_map[o] + 0.1) for o in pre_healthy_map
    ]
    trojan_horse = (
        post_tissue.on_target_off_tumor_risk == "high_off_tumor_risk"
        or (
            priming_perturbation is not None
            and max(healthy_lift_ratios) >= 2.0
            and post_tissue.tumor_to_healthy_selectivity_ratio < 0.85 * pre_tissue.tumor_to_healthy_selectivity_ratio
        )
    )

    # 2. Antigen-Sensitization vs. Binding-Site Barrier (BSB) Paradox Solver
    ag_pre = _tpm_to_interstitial_antigen_nM(pre_tumor_tpm)
    ag_post = _tpm_to_interstitial_antigen_nM(post_tumor_tpm)
    modalities_ordered: tuple[ModalityTransport, ...] = (
        "igg_antibody",
        "vhh_nanobody",
        "miniprotein",
        "small_molecule",
    )
    pre_pen = {
        m: _thiele_penetration_um(
            m,
            antigen_density_nM=ag_pre,
            plasma_conc_nM=plasma_conc_nM,
            internalization_rate_per_s=internalization_rate_per_s,
        )
        for m in modalities_ordered
    }
    post_pen = {
        m: _thiele_penetration_um(
            m,
            antigen_density_nM=ag_post,
            plasma_conc_nM=plasma_conc_nM,
            internalization_rate_per_s=internalization_rate_per_s,
        )
        for m in modalities_ordered
    }
    bsb_collapse = (
        post_pen[preferred_modality] < float(median_vessel_distance_um)
        and (
            pre_pen[preferred_modality] >= float(median_vessel_distance_um)
            or fold_lift >= 1.5
        )
    )

    # Pick the largest biologic modality (preferring preferred_modality if it clears!) that penetrates post-priming
    if post_pen[preferred_modality] >= float(median_vessel_distance_um):
        rec_modality: ModalityTransport = preferred_modality
    else:
        clearing = [m for m in modalities_ordered if post_pen[m] >= float(median_vessel_distance_um)]
        rec_modality = clearing[0] if clearing else "small_molecule"

    spatial_rep: SpatialTMEReport | None = None
    if spatial_tme_coords_um is not None and spatial_tme_cell_types is not None:
        spatial_rep = analyze_spatial_tme(
            spatial_tme_coords_um,
            spatial_tme_cell_types,
            modality=rec_modality,
            antigen_density_nM=ag_post,
            plasma_conc_nM=plasma_conc_nM,
            internalization_rate_per_s=internalization_rate_per_s,
        )
        tf_cert = spatial_rep.turing_fisher_certificate
    else:
        tf_cert = certify_turing_fisher(
            diffusion_D=_MODALITY_DIFFUSIVITY_UM2_S[rec_modality],
            growth_or_clearance_r=max(float(internalization_rate_per_s), 1e-8),
            min_penetration_speed=0.05 if post_pen[rec_modality] < float(median_vessel_distance_um) else 0.0,
        )

    # 3. Pre-emptive Transcriptional Escape-to-Bispecific Synthesis & Epistasis Certification
    blockade_spec = (
        target_blockade_perturbation
        if target_blockade_perturbation is not None
        else PerturbationSpec(
            name=f"binder_blockade_{tg}",
            perturbation_class="crispr",
            target_genes=(tg,),
            edit_mode="inhibition",
        )
    )
    blockade_shift = vc.predict_shift(post_tumor_cell, blockade_spec).require_continuous_lfc(
        context="codesign_virtual_cell_to_structure(blockade_shift)"
    )
    vc_input_fid = blockade_shift.method_provenance.fidelity
    tf_cert = tag_certificate_input_epistemics(
        tf_cert,
        input_fidelity=vc_input_fid,
        reason="Derived from virtual-cell predicted post-priming antigen density, not wet-lab receptor quantification.",
    )

    # Aggregate upregulated escape genes from BOTH priming AND primary target blockade
    merged_escape: dict[str, float] = {}
    for sh in [s for s in (priming_shift, blockade_shift) if s is not None]:
        for g, lfc in sh.residual_lfc.items():
            if g == tg or lfc < 0.40:
                continue
            merged_escape[g] = max(merged_escape.get(g, 0.0), float(lfc))

    esc_surface = tuple(
        sorted(((g, v) for g, v in merged_escape.items() if g in SURFACE_ESCAPE_RECEPTORS), key=lambda kv: (-kv[1], kv[0]))
    )
    esc_intra = tuple(
        sorted(
            ((g, v) for g, v in merged_escape.items() if g in INTRACELLULAR_SURVIVAL_BUFFERS),
            key=lambda kv: (-kv[1], kv[0]),
        )
    )
    bispecific_partners = tuple(g for g, _ in esc_surface[:2])

    # Lean-4 Walsh-Hadamard 2-locus epistasis across (untreated, priming, blockade, priming + blockade)
    epistasis_cert: TheoremCertificate | None = None
    if priming_perturbation is not None:
        combo_spec = PerturbationSpec(
            name=f"{priming_perturbation.name}+{blockade_spec.name}",
            perturbation_class="combination",
            components=(priming_perturbation, blockade_spec),
        )
        combo_shift = vc.predict_shift(tumor_cell, combo_spec)
        # Define composite therapeutic kill-readiness score on each corner of the 2x2 lattice:
        # higher target sensitization + stronger oncogenic suppression - escape surge
        def _kill_fitness(expr_tpm: Mapping[str, float], delta_map: Mapping[str, float]) -> float:
            targ_sig = math.log1p(max(0.0, float(expr_tpm.get(tg, 0.0))))
            onco_drop = -0.5 * (float(delta_map.get("MYC", 0.0)) + float(delta_map.get("AKT1", 0.0)))
            esc_pen = 0.25 * sum(max(0.0, float(delta_map.get(r, 0.0))) for r in SURFACE_ESCAPE_RECEPTORS if r != tg)
            return round(max(0.01, targ_sig + onco_drop - esc_pen), 4)

        b_only = vc.predict_shift(tumor_cell, blockade_spec)
        if priming_shift is None:
            raise RuntimeError("Expected non-None priming_shift when evaluating 2x2 epistasis.")
        f00 = _kill_fitness(tumor_cell.expression_tpm, {})
        f01 = _kill_fitness(b_only.post_expression_tpm, b_only.residual_lfc)
        f10 = _kill_fitness(priming_shift.post_expression_tpm, priming_shift.residual_lfc)
        f11 = _kill_fitness(combo_shift.post_expression_tpm, combo_shift.residual_lfc)
        epistasis_cert = tag_certificate_input_epistemics(
            certify_epistasis([f00, f10, f01, f11], n_loci=2),
            input_fidelity=vc_input_fid,
            reason="Evaluated on synthetic composite virtual-cell kill-readiness scores, not experimental 2x2 lethality.",
        )

    # Lean-4 DrugResist.lean: monotherapy (1 arm) vs pre-emptive bispecific (2 orthogonal arms)
    n_arms = 2 if bispecific_partners else 1
    res_cert = tag_certificate_input_epistemics(
        certify_drug_resistance(
            n_pop=10_000_000,
            n_drugs=n_arms,
            mutation_rate=Fraction(1, 100_000),
            cross_resistance_rho=Fraction(1, 20) if n_arms >= 2 else Fraction(1, 2),
        ),
        input_fidelity="inspired_by",
        reason="Uses scenario default mutation_rate=1e-5 and n_pop=1e7 rather than measured clinical tumor parameters.",
    )

    # 4. Hopfield Selectivity (HopfieldBarrier.lean), Priming-Amplified HLA Immunogenicity & Acidic-TME Electrostatics
    sel_ratio_for_lean = max(1.05, round(post_tissue.tumor_to_healthy_selectivity_ratio, 2))
    sel_cert = tag_certificate_input_epistemics(
        certify_selectivity_barrier(
            single_site_kd_ratio=sel_ratio_for_lean,
            theta_on=Fraction(9, 10),
            theta_off=Fraction(1, 20),
            current_valency=1,
        ),
        input_fidelity=vc_input_fid,
        reason="Uses virtual-cell predicted tumor/healthy TPM ratio as proxy for single-site effective selectivity.",
    )

    mhc_lift = (
        float(priming_shift.antigen_presentation_delta_lfc)
        if priming_shift is not None
        else float(blockade_shift.antigen_presentation_delta_lfc)
    )
    immuno_amp = 2.0 ** max(0.0, min(3.0, mhc_lift))

    hla_rep: HLAImmunogenicityReport | None = None
    eff_hla_burden: float | None = None
    acidic_shift: float | None = None
    if pose is not None:
        target_chain_for_hla = binder_chain if binder_chain is not None else (pose.chains[-1] if pose.chains else None)
        chain_len = sum(1 for r in pose.residues if r.is_polymer and (target_chain_for_hla is None or r.chain_id == target_chain_for_hla))
        if chain_len >= 9:
            hla_rep = screen_hla_immunogenicity(pose, chain=target_chain_for_hla)
            eff_hla_burden = hla_rep.population_weighted_burden * immuno_amp
        if interface is not None:
            from demotic.analysis.electrostatics import analyze_electrostatics

            e_phys = analyze_electrostatics(pose, interface=interface, ph=7.4)
            e_acid = analyze_electrostatics(pose, interface=interface, ph=6.5)
            v_phys = (
                e_phys.interface_screened_coulomb_kcal_mol
                if e_phys.interface_screened_coulomb_kcal_mol is not None
                else e_phys.total_screened_coulomb_kcal_mol
            )
            v_acid = (
                e_acid.interface_screened_coulomb_kcal_mol
                if e_acid.interface_screened_coulomb_kcal_mol is not None
                else e_acid.total_screened_coulomb_kcal_mol
            )
            acidic_shift = float(v_acid - v_phys)

    # 5. Synthesize Stupid-LLM-Proof Strategy, Guardrails & Executable Next Tool Calls
    do_not_do: list[str] = []
    next_calls: list[dict[str, object]] = []

    if trojan_horse:
        strategy: CoDesignStrategy = "abort_off_tumor_toxicity"
        do_not_do.append(
            f"DO NOT advance {tg} with this priming regimen: healthy `{post_tissue.worst_vital_organ}` reaches "
            f"{post_tissue.max_healthy_vital_tpm:.1f} TPM (selectivity={post_tissue.tumor_to_healthy_selectivity_ratio:.2f}x)."
        )
        next_calls.append(
            {
                "tool": "screen_combinatorial_perturbations",
                "reason": "Search for a tumor-selective priming drug that spares healthy vital organs.",
            }
        )
    elif bispecific_partners:
        strategy = "preemptive_bispecific_interception"
        do_not_do.append(
            f"DO NOT deploy monotherapy targeting only {tg}: CellGemma predicts bypass escape via "
            f"{', '.join(f'{g}(+{v:.2f} LFC)' for g, v in esc_surface[:3])}."
        )
        if bsb_collapse:
            do_not_do.append(
                f"DO NOT deploy {preferred_modality} after priming: antigen lift ({fold_lift:.1f}x) drops penetration "
                f"from {pre_pen[preferred_modality]:.1f} to {post_pen[preferred_modality]:.1f} um (< {median_vessel_distance_um:.0f} um); "
                f"use `{rec_modality}` ({post_pen[rec_modality]:.1f} um)."
            )
        next_calls.append(
            {
                "tool": "plan_design_campaign",
                "arguments": {"target_architecture": f"{tg}_x_{bispecific_partners[0]}_bispecific", "modality": rec_modality},
            }
        )
    elif bsb_collapse:
        strategy = "switch_modality_bsb_blocked" if priming_perturbation is None else "prime_and_bind_miniprotein"
        do_not_do.append(
            f"DO NOT deploy bulky `{preferred_modality}` (Thiele depth={post_pen[preferred_modality]:.1f} um < "
            f"vessel spacing {median_vessel_distance_um:.0f} um); switch to `{rec_modality}` ({post_pen[rec_modality]:.1f} um)."
        )
        next_calls.append(
            {
                "tool": "analyze_spatial_tme",
                "arguments": {"modality": rec_modality, "antigen_density_nM": round(ag_post, 2)},
            }
        )
    elif priming_perturbation is not None and pre_tumor_tpm < min_engageable_tpm <= post_tumor_tpm:
        strategy = "prime_and_bind_miniprotein"
        next_calls.append(
            {
                "tool": "plan_design_campaign",
                "arguments": {"target_gene": tg, "modality": rec_modality},
            }
        )
    else:
        strategy = "direct_monotherapy"
        next_calls.append({"tool": "openbox_autopilot_brief", "arguments": {"target_gene": tg}})

    if immuno_amp >= 1.35:
        do_not_do.append(
            f"DO NOT skip binder de-immunization: priming boosts MHC-I machinery ({mhc_lift:+.2f} LFC, "
            f"{immuno_amp:.2f}x T-cell epitope presentation amplifier)."
        )
        next_calls.append({"tool": "screen_hla_immunogenicity", "arguments": {"amplification_factor": round(immuno_amp, 2)}})

    if esc_intra:
        do_not_do.append(
            f"Consider BH3/efflux co-sensitization: intracellular survival buffer elevated ({esc_intra[0][0]} +{esc_intra[0][1]:.2f} LFC)."
        )

    min_val_raw = sel_cert.metrics.get("min_equilibrium_valency", 1)
    n_min_v = int(min_val_raw) if isinstance(min_val_raw, (int, float)) else 1
    if n_min_v > 1:
        do_not_do.append(
            f"DO NOT rely on monovalent affinity alone for 90%/5% selectivity window at {post_tissue.tumor_to_healthy_selectivity_ratio:.2f}x "
            f"expression ratio: Lean-4 HopfieldBarrier.lean requires multivalent avidity n_min >= {n_min_v} or AND-gate logic."
        )

    summary = (
        f"Virtual-Cell->Structure Co-Design [{tg} | {strategy}]: tumor {pre_tumor_tpm:.1f}->{post_tumor_tpm:.1f} TPM "
        f"({fold_lift:.2f}x), tumor/healthy={post_tissue.tumor_to_healthy_selectivity_ratio:.2f}x "
        f"(worst={post_tissue.worst_vital_organ}), modality={preferred_modality}->{rec_modality} "
        f"(BSB_collapse={bsb_collapse}), bispecific_escape={list(bispecific_partners)}, "
        f"MHC-I amp={immuno_amp:.2f}x."
    )
    return VirtualCellCoDesignReport(
        target_gene=tg,
        backend_name=vc.name,
        strategy=strategy,
        pre_tumor_tpm=pre_tumor_tpm,
        post_tumor_tpm=post_tumor_tpm,
        target_fold_lift=fold_lift,
        pre_selectivity_ratio=pre_tissue.tumor_to_healthy_selectivity_ratio,
        post_selectivity_ratio=post_tissue.tumor_to_healthy_selectivity_ratio,
        worst_healthy_organ=str(post_tissue.worst_vital_organ or "unknown"),
        max_healthy_post_tpm=post_tissue.max_healthy_vital_tpm,
        trojan_horse_off_tumor_flag=trojan_horse,
        pre_tissue_report=pre_tissue,
        post_tissue_report=post_tissue,
        preferred_modality=preferred_modality,
        recommended_modality=rec_modality,
        median_vessel_distance_um=float(median_vessel_distance_um),
        pre_penetration_um_by_modality={str(k): float(v) for k, v in pre_pen.items()},
        post_penetration_um_by_modality={str(k): float(v) for k, v in post_pen.items()},
        bsb_collapse_detected=bsb_collapse,
        turing_fisher_certificate=tf_cert,
        spatial_tme_report=spatial_rep,
        priming_shift=priming_shift,
        blockade_shift=blockade_shift,
        escape_receptors_surface=esc_surface,
        escape_buffers_intracellular=esc_intra,
        preemptive_bispecific_partners=bispecific_partners,
        epistasis_certificate=epistasis_cert,
        resistance_certificate=res_cert,
        selectivity_certificate=sel_cert,
        mhc1_presentation_lift_lfc=mhc_lift,
        immunogenicity_amplification_factor=immuno_amp,
        hla_report=hla_rep,
        effective_amplified_hla_burden=eff_hla_burden,
        acidic_tme_electrostatic_shift_kcal_mol=acidic_shift,
        do_not_do=tuple(do_not_do),
        recommended_next_calls=tuple(next_calls),
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload(
                {
                    "target": tg,
                    "tumor": tumor_cell.to_dict(),
                    "priming": priming_perturbation.to_dict() if priming_perturbation else None,
                    "modality": preferred_modality,
                }
            ),
            parameters={"backend": vc.name, "vessel_um": median_vessel_distance_um},
        ),
    )


# ---------------------------------------------------------------------------
# Combinatorial Virtual-Cell Priming Screen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CombinatorialScreenCandidate:
    """Single ranked perturbation / drug-combination candidate from a virtual-cell priming screen."""

    perturbation_name: str
    perturbation_class: PerturbationClass
    pareto_score: float
    post_tumor_tpm: float
    target_fold_lift: float
    post_selectivity_ratio: float
    trojan_horse_rejected: bool
    recommended_modality: ModalityTransport
    bsb_collapse_detected: bool
    escape_partners: tuple[str, ...]
    strategy: CoDesignStrategy

    def to_dict(self) -> dict[str, object]:
        return {
            "perturbation_name": self.perturbation_name,
            "perturbation_class": self.perturbation_class,
            "pareto_score": round(self.pareto_score, 4),
            "post_tumor_tpm": round(self.post_tumor_tpm, 3),
            "target_fold_lift": round(self.target_fold_lift, 3),
            "post_selectivity_ratio": round(self.post_selectivity_ratio, 3),
            "trojan_horse_rejected": self.trojan_horse_rejected,
            "recommended_modality": self.recommended_modality,
            "bsb_collapse_detected": self.bsb_collapse_detected,
            "escape_partners": list(self.escape_partners),
            "strategy": self.strategy,
        }


def screen_combinatorial_perturbations(
    *,
    target_gene: str,
    tumor_cell: CellSentence,
    healthy_vital_cells: Mapping[str, CellSentence],
    candidate_perturbations: Sequence[PerturbationSpec],
    include_pairwise_combinations: bool = True,
    preferred_modality: ModalityTransport = "miniprotein",
    median_vessel_distance_um: float = 110.0,
    backend: VirtualCellBackend | None = None,
) -> list[CombinatorialScreenCandidate]:
    """Screen single and pairwise-combinatorial priming perturbations under joint sensitization, safety & BSB physics."""
    if not candidate_perturbations:
        raise ValueError("candidate_perturbations must be non-empty.")

    vc: VirtualCellBackend = backend if backend is not None else MechanisticPathwayVirtualCell()
    pool: list[PerturbationSpec] = list(candidate_perturbations)
    if include_pairwise_combinations and len(candidate_perturbations) >= 2:
        for i in range(len(candidate_perturbations)):
            for j in range(i + 1, len(candidate_perturbations)):
                a, b = candidate_perturbations[i], candidate_perturbations[j]
                pool.append(
                    PerturbationSpec(
                        name=f"{a.name}+{b.name}",
                        perturbation_class="combination",
                        components=(a, b),
                    )
                )

    ranked: list[CombinatorialScreenCandidate] = []
    for pert in pool:
        rep = codesign_virtual_cell_to_structure(
            target_gene=target_gene,
            tumor_cell=tumor_cell,
            healthy_vital_cells=healthy_vital_cells,
            priming_perturbation=pert,
            preferred_modality=preferred_modality,
            median_vessel_distance_um=median_vessel_distance_um,
            backend=vc,
        )
        # Joint physical Pareto utility: log2(antigen lift) * log1p(selectivity) * penetration_clearance - escape_penalty
        pen_ratio = min(1.2, rep.post_penetration_um_by_modality[rep.recommended_modality] / max(median_vessel_distance_um, 1.0))
        esc_pen = 0.35 * len(rep.escape_receptors_surface)
        raw_score = math.log2(max(1.0, rep.target_fold_lift)) * math.log1p(max(0.0, rep.post_selectivity_ratio)) * pen_ratio - esc_pen
        if rep.trojan_horse_off_tumor_flag:
            raw_score -= 100.0
        ranked.append(
            CombinatorialScreenCandidate(
                perturbation_name=pert.name,
                perturbation_class=pert.perturbation_class,
                pareto_score=raw_score,
                post_tumor_tpm=rep.post_tumor_tpm,
                target_fold_lift=rep.target_fold_lift,
                post_selectivity_ratio=rep.post_selectivity_ratio,
                trojan_horse_rejected=rep.trojan_horse_off_tumor_flag,
                recommended_modality=rep.recommended_modality,
                bsb_collapse_detected=rep.bsb_collapse_detected,
                escape_partners=rep.preemptive_bispecific_partners,
                strategy=rep.strategy,
            )
        )

    ranked.sort(key=lambda c: (-c.pareto_score, c.perturbation_name))
    return ranked


# ---------------------------------------------------------------------------
# Authentic CellGemma Pearson-Delta Benchmark Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerturbationBenchmarkReport:
    """CellGemma Pearson-Delta perturbation generalization audit backed by 3 Lean-4 formal proofs."""

    n_perturbations: int
    n_genes: int
    mean_pearson_delta: float
    baseline_mean_pearson_delta: float
    pearson_delta_lift: float
    mean_cosine_delta: float
    topk_sign_accuracy: float
    topk_jaccard: float
    per_perturbation_pearson_delta: dict[str, float]
    beats_population_baseline: bool
    split_leakage_certificate: TheoremCertificate | None
    minimax_certificate: TheoremCertificate
    fidelity_certificate: TheoremCertificate
    summary: str
    pds_l1: float | None = None
    pds_cosine: float | None = None
    global_residual_r2: float | None = None
    trans_only_excluded: bool = False
    # MS-9 Mandatory baselines (Ahlmann-Eltze et al. Nature Methods 2025; Arc VCC 2025)
    baseline_raw_pearson: dict[str, float] = field(default_factory=dict)
    strongest_baseline_name: str = "population_mean_loo"
    strongest_baseline_pearson: float = 0.0
    lift_over_strongest_baseline: float = 0.0
    lift_ci95_low: float | None = None
    lift_ci95_high: float | None = None
    beats_strongest_baseline: bool = False
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_perturbations": self.n_perturbations,
            "n_genes": self.n_genes,
            "mean_pearson_delta": round(self.mean_pearson_delta, 4),
            "baseline_mean_pearson_delta": round(self.baseline_mean_pearson_delta, 4),
            "pearson_delta_lift": round(self.pearson_delta_lift, 4),
            "baseline_raw_pearson": {k: round(v, 4) for k, v in self.baseline_raw_pearson.items()},
            "strongest_baseline_name": self.strongest_baseline_name,
            "strongest_baseline_pearson": round(self.strongest_baseline_pearson, 4),
            "lift_over_strongest_baseline": round(self.lift_over_strongest_baseline, 4),
            "lift_ci95_low": None if self.lift_ci95_low is None else round(self.lift_ci95_low, 4),
            "lift_ci95_high": None if self.lift_ci95_high is None else round(self.lift_ci95_high, 4),
            "beats_strongest_baseline": self.beats_strongest_baseline,
            "mean_cosine_delta": round(self.mean_cosine_delta, 4),
            "pds_l1": None if self.pds_l1 is None else round(self.pds_l1, 4),
            "pds_cosine": None if self.pds_cosine is None else round(self.pds_cosine, 4),
            "global_residual_r2": None if self.global_residual_r2 is None else round(self.global_residual_r2, 4),
            "trans_only_excluded": self.trans_only_excluded,
            "topk_sign_accuracy": round(self.topk_sign_accuracy, 4),
            "topk_jaccard": round(self.topk_jaccard, 4),
            "per_perturbation_pearson_delta": {k: round(v, 4) for k, v in self.per_perturbation_pearson_delta.items()},
            "beats_population_baseline": self.beats_population_baseline,
            "split_leakage_certificate": None
            if self.split_leakage_certificate is None
            else self.split_leakage_certificate.to_dict(),
            "minimax_certificate": self.minimax_certificate.to_dict(),
            "fidelity_certificate": self.fidelity_certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else 0.0


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    c = float(np.dot(a, b) / (na * nb))
    return c if math.isfinite(c) else 0.0


def _pds_from_distance_matrix(dist_mat: np.ndarray) -> float:
    """Compute exact Virtual Cell Challenge Perturbation Discrimination Score with mid-rank ties."""
    n = int(dist_mat.shape[0])
    if n < 2:
        return 0.5
    diag = np.diag(dist_mat)[:, None]
    # Mask self-comparison off diagonal
    off = ~np.eye(n, dtype=bool)
    n_less = np.sum((dist_mat < diag - 1e-12) & off, axis=1)
    n_tie = np.sum((np.abs(dist_mat - diag) <= 1e-12) & off, axis=1)
    scores = 1.0 - (n_less + 0.5 * n_tie) / float(n - 1)
    return float(np.mean(scores))


def evaluate_perturbation_benchmark_matrix(
    *,
    observed_matrix: np.ndarray,
    predicted_matrix: np.ndarray,
    perturbation_names: Sequence[str] | None = None,
    gene_names: Sequence[str] | None = None,
    population_mean_vector: np.ndarray | None = None,
    donor_or_cellline_cluster_sizes: Sequence[int] | None = None,
    top_k: int = 20,
    exclude_perturbed_gene: bool = False,
    predicted_is_continuous_lfc: bool = True,
    perturbation_features: np.ndarray | None = None,
) -> PerturbationBenchmarkReport:
    """Vectorized NumPy fast-path for genome-wide CellGemma / Virtual Cell Challenge benchmarks.

    Enforces MS-9 mandatory baselines (Ahlmann-Eltze et al. Nature Methods 2025; Arc VCC 2025):
    always evaluates LOO population-mean, zero-change, additive combination (when ``A+B`` pairs
    are present), and LOO ridge-linear (when ``perturbation_features`` are supplied) baselines
    alongside the model, reporting paired 95% CI lift over the strongest baseline, and refusing
    ``predicted_is_continuous_lfc=False`` (``rank_ordinal``) inputs.
    """
    if not predicted_is_continuous_lfc:
        raise EpistemicTypeError(
            "Epistemic refusal in evaluate_perturbation_benchmark_matrix: predicted_is_continuous_lfc=False "
            "(rank_ordinal proxy) cannot be evaluated as continuous Pearson-Delta LFCs. "
            "Attach a calibrated Stage-2 ExpressionDecoder or evaluate rank metrics explicitly."
        )
    obs_mat = np.asarray(observed_matrix, dtype=np.float64)
    pred_mat = np.asarray(predicted_matrix, dtype=np.float64)
    if obs_mat.ndim != 2 or pred_mat.ndim != 2 or obs_mat.shape != pred_mat.shape:
        raise ValueError(f"observed_matrix {obs_mat.shape} and predicted_matrix {pred_mat.shape} must be equal 2D arrays.")
    n_p, n_g = obs_mat.shape
    if n_p < 1 or n_g < 3:
        raise ValueError(f"Benchmark requires N >= 1 perturbations and G >= 3 genes, got ({n_p}, {n_g}).")
    if not (np.all(np.isfinite(obs_mat)) and np.all(np.isfinite(pred_mat))):
        raise ValueError("observed_matrix and predicted_matrix must contain only finite numbers.")

    obs_keys = (
        [str(k) for k in perturbation_names]
        if perturbation_names is not None
        else [f"pert_{i}" for i in range(n_p)]
    )
    if len(obs_keys) != n_p:
        raise ValueError("len(perturbation_names) must match observed_matrix.shape[0].")
    g_names = (
        [str(g).strip().upper() for g in gene_names]
        if gene_names is not None
        else [f"G{j}" for j in range(n_g)]
    )
    if len(g_names) != n_g:
        raise ValueError("len(gene_names) must match observed_matrix.shape[1].")

    # Optional trans-only mask: build BEFORE LOO population means so cis knockdowns/spikes on the
    # perturbed target gene never leak into other perturbations' LOO column averages or row means.
    valid_mask = np.ones((n_p, n_g), dtype=bool)
    if exclude_perturbed_gene:
        g_lookup = {g: j for j, g in enumerate(g_names)}
        for i, pk in enumerate(obs_keys):
            target_sym = pk.strip().upper().split("_", 1)[0]
            j_self = g_lookup.get(pk.strip().upper(), g_lookup.get(target_sym))
            if j_self is not None:
                valid_mask[i, j_self] = False

    if population_mean_vector is not None:
        fixed_pop = np.asarray(population_mean_vector, dtype=np.float64)
        if fixed_pop.shape != (n_g,):
            raise ValueError(f"population_mean_vector must have shape ({n_g},), got {fixed_pop.shape}.")
        obs_pop_vecs = np.repeat(fixed_pop[None, :], n_p, axis=0)
        pred_pop_vecs = obs_pop_vecs
    elif n_p >= 2:
        obs_masked = np.where(valid_mask, obs_mat, 0.0)
        pred_masked = np.where(valid_mask, pred_mat, 0.0)
        col_cnt = np.sum(valid_mask, axis=0, keepdims=True)
        loo_cnt = col_cnt - valid_mask.astype(np.int64)
        obs_loo_sum = np.sum(obs_masked, axis=0, keepdims=True) - obs_masked
        pred_loo_sum = np.sum(pred_masked, axis=0, keepdims=True) - pred_masked
        obs_pop_vecs = np.where(loo_cnt > 0, obs_loo_sum / np.maximum(loo_cnt, 1), 0.0)
        pred_pop_vecs = np.where(loo_cnt > 0, pred_loo_sum / np.maximum(loo_cnt, 1), 0.0)
    else:
        obs_pop_vecs = np.zeros_like(obs_mat)
        pred_pop_vecs = np.zeros_like(pred_mat)

    y_res_mat = np.where(valid_mask, obs_mat - obs_pop_vecs, 0.0)
    p_res_mat = np.where(valid_mask, pred_mat - pred_pop_vecs, 0.0)

    # Vectorized per-row Pearson & Cosine over valid (trans-only if requested) residuals
    def _row_pearson(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            ac = a - np.mean(a, axis=1, keepdims=True)
            bc = b - np.mean(b, axis=1, keepdims=True)
        else:
            cnt = np.maximum(np.sum(mask, axis=1, keepdims=True), 1)
            a_m = np.where(mask, a, 0.0)
            b_m = np.where(mask, b, 0.0)
            ac = np.where(mask, a_m - (np.sum(a_m, axis=1, keepdims=True) / cnt), 0.0)
            bc = np.where(mask, b_m - (np.sum(b_m, axis=1, keepdims=True) / cnt), 0.0)
        num = np.sum(ac * bc, axis=1)
        den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
        return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

    def _row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        num = np.sum(a * b, axis=1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

    m_arg = valid_mask if exclude_perturbed_gene else None
    r_arr = _row_pearson(y_res_mat, p_res_mat, m_arg)
    cos_arr = _row_cosine(y_res_mat, p_res_mat)
    base_arr = _row_pearson(obs_mat, obs_pop_vecs, m_arg)
    raw_model_arr = _row_pearson(obs_mat, pred_mat, m_arg)

    # Global Residual R^2 = 1 - ||Y_res - P_res||_F^2 / ||Y_res||_F^2
    ss_res = float(np.sum((y_res_mat - p_res_mat) ** 2))
    ss_tot = float(np.sum(y_res_mat * y_res_mat))
    global_r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    # VCC PDS-L1 and PDS-Cosine (chunked L1 for RAM safety on large N x G)
    if n_p >= 2:
        p_norm = np.linalg.norm(p_res_mat, axis=1, keepdims=True)
        y_norm = np.linalg.norm(y_res_mat, axis=1, keepdims=True)
        p_unit = np.where(p_norm > 1e-12, p_res_mat / np.maximum(p_norm, 1e-12), 0.0)
        y_unit = np.where(y_norm > 1e-12, y_res_mat / np.maximum(y_norm, 1e-12), 0.0)
        cos_dist = 1.0 - np.clip(p_unit @ y_unit.T, -1.0, 1.0)
        pds_cos = _pds_from_distance_matrix(cos_dist)

        l1_dist = np.empty((n_p, n_p), dtype=np.float64)
        chunk = 64
        for s in range(0, n_p, chunk):
            e = min(n_p, s + chunk)
            l1_dist[s:e] = np.sum(np.abs(p_res_mat[s:e, None, :] - y_res_mat[None, :, :]), axis=-1)
        pds_l1 = _pds_from_distance_matrix(l1_dist)
    else:
        pds_l1, pds_cos = 0.5, 0.5

    k_eff = min(max(1, int(top_k)), n_g)
    sign_accs: list[float] = []
    jaccards: list[float] = []
    for i in range(n_p):
        yr = y_res_mat[i]
        pr = p_res_mat[i]
        top_true = np.argpartition(-np.abs(yr), k_eff - 1)[:k_eff] if k_eff < n_g else np.arange(n_g)
        top_pred = np.argpartition(-np.abs(pr), k_eff - 1)[:k_eff] if k_eff < n_g else np.arange(n_g)
        st, sp = set(top_true.tolist()), set(top_pred.tolist())
        union = len(st | sp)
        jaccards.append(len(st & sp) / float(union) if union > 0 else 0.0)
        sign_accs.append(float(np.mean((yr[top_true] * pr[top_true]) > 0.0)))

    per_r = {pk: float(r_arr[i]) for i, pk in enumerate(obs_keys)}
    mean_r = float(np.mean(r_arr))
    mean_base_r = float(np.mean(base_arr))
    raw_model_r = float(np.mean(raw_model_arr))
    lift = raw_model_r - mean_base_r

    # MS-9 Mandatory Baselines: population-mean (LOO), zero-change, additive combination (for A+B),
    # and LOO ridge-linear regression (when perturbation_features are provided).
    baseline_arrays: dict[str, np.ndarray] = {
        "population_mean_loo": base_arr,
        "zero_change": np.zeros(n_p, dtype=np.float64),
    }

    # Additive combination baseline (A+B -> obs[A] + obs[B], fallback to LOO pop mean for singletons)
    key_to_row = {pk: idx for idx, pk in enumerate(obs_keys)}
    has_combo = False
    add_pred = obs_pop_vecs.copy()
    for i, pk in enumerate(obs_keys):
        if "+" in pk:
            parts = [p.strip() for p in pk.split("+") if p.strip()]
            if len(parts) >= 2 and all(p in key_to_row for p in parts):
                add_pred[i] = np.sum([obs_mat[key_to_row[p]] for p in parts], axis=0)
                has_combo = True
    if has_combo:
        baseline_arrays["additive_combination"] = _row_pearson(obs_mat, add_pred, m_arg)

    # Exact closed-form LOO Ridge-Linear baseline when perturbation features X (N_pert, D) are provided
    if perturbation_features is not None:
        x_feat = np.asarray(perturbation_features, dtype=np.float64)
        if x_feat.ndim != 2 or x_feat.shape[0] != n_p:
            raise ValueError(
                f"perturbation_features must have shape ({n_p}, D), got {x_feat.shape}."
            )
        if not np.all(np.isfinite(x_feat)):
            raise ValueError("perturbation_features must contain only finite numbers.")
        if n_p >= 3:
            xm = x_feat - np.mean(x_feat, axis=0, keepdims=True)
            ym = obs_mat - np.mean(obs_mat, axis=0, keepdims=True)
            kmat = xm @ xm.T
            evals, evecs = np.linalg.eigh(kmat)
            evals = np.maximum(evals, 0.0)
            best_ridge_loo = obs_pop_vecs.copy()
            best_mse = float("inf")
            qty = evecs.T @ ym
            ev2 = evecs * evecs
            for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
                inv_s = 1.0 / (evals + lam)
                h_diag = np.clip(ev2 @ (evals * inv_s), 0.0, 1.0 - 1e-6)
                alpha_l = evecs @ (inv_s[:, None] * qty)
                loo_err = (lam / (1.0 - h_diag))[:, None] * alpha_l
                mse_l = float(np.mean(loo_err * loo_err))
                if mse_l < best_mse:
                    best_mse = mse_l
                    best_ridge_loo = obs_mat - loo_err
            baseline_arrays["ridge_linear_loo"] = _row_pearson(obs_mat, best_ridge_loo, m_arg)

    baseline_means: dict[str, float] = {k: float(np.mean(v)) for k, v in baseline_arrays.items()}
    strongest_name = max(baseline_means, key=lambda k: (baseline_means[k], k))
    strongest_arr = baseline_arrays[strongest_name]
    strongest_mean = baseline_means[strongest_name]
    paired_lifts = raw_model_arr - strongest_arr
    lift_strongest = float(np.mean(paired_lifts))
    ci_lo: float | None = None
    ci_hi: float | None = None
    if n_p >= 2:
        from scipy.stats import t as student_t

        se = float(np.std(paired_lifts, ddof=1)) / math.sqrt(float(n_p))
        t_crit = float(student_t.ppf(0.975, df=n_p - 1))
        ci_lo = lift_strongest - t_crit * se
        ci_hi = lift_strongest + t_crit * se

    leak_cert: TheoremCertificate | None = None
    if donor_or_cellline_cluster_sizes is not None and len(donor_or_cellline_cluster_sizes) > 0:
        leak_cert = certify_split_leakage([int(c) for c in donor_or_cellline_cluster_sizes])

    r_std = max(float(np.std(r_arr, ddof=1)) if n_p > 1 else 0.25, 0.05)
    eff = max(abs(mean_r), 1e-4)
    kappa = 1.0 / max(2.0 * r_std * r_std, 1e-4)
    minimax_cert = tag_certificate_input_epistemics(
        certify_minimax_indistinguishability(
            effect_delta=round(eff, 5),
            n_samples=n_p,
            per_sample_kl_kappa=round(kappa, 4),
            c0_const=Fraction(1, 2),
        ),
        input_fidelity="approximate",
        input_is_in_sample=True,
        reason="Plug-in effect_delta and empirical variance estimated from the evaluated benchmark vector itself (in-sample diagnostic).",
    )

    p_dist_raw = np.mean(np.abs(y_res_mat), axis=0) + 1e-6
    q_dist_raw = np.mean(np.abs(p_res_mat), axis=0) + 1e-6
    p_dist = (p_dist_raw / float(np.sum(p_dist_raw))).tolist()
    q_dist = (q_dist_raw / float(np.sum(q_dist_raw))).tolist()
    fid_cert = tag_certificate_input_epistemics(
        certify_contrastive_and_quantum(dist_p=p_dist, dist_q=q_dist),
        input_fidelity="approximate",
        input_is_in_sample=True,
        reason="Computed on empirical L1 magnitude profiles of the evaluated benchmark batch (in-sample diagnostic).",
    )

    beats_strongest = bool(
        lift_strongest > 0.0 and (ci_lo is None or ci_lo > 0.0)
    )
    beats = bool(
        mean_r > 0.15
        and lift > 0.0
        and lift_strongest > 0.0
        and (leak_cert is None or leak_cert.verdict == "certified")
    )
    ci_str = (
        f" [95% CI {ci_lo:+.4f}..{ci_hi:+.4f}]"
        if (ci_lo is not None and ci_hi is not None)
        else ""
    )
    summary = (
        f"CellGemma Perturbation Benchmark (N={n_p} perturbations, G={n_g} genes): "
        f"Pearson_Delta={mean_r:.4f} (raw={raw_model_r:.4f} vs strongest_baseline `{strongest_name}`={strongest_mean:.4f}, "
        f"lift={lift_strongest:+.4f}{ci_str}), PDS-L1={pds_l1:.4f}, PDS-Cos={pds_cos:.4f}, "
        f"Global_R2={global_r2:.4f}, Top-{k_eff} sign_acc={100.0 * float(np.mean(sign_accs)):.1f}%, "
        f"beats_baseline={beats}."
    )
    return PerturbationBenchmarkReport(
        n_perturbations=n_p,
        n_genes=n_g,
        mean_pearson_delta=mean_r,
        baseline_mean_pearson_delta=mean_base_r,
        pearson_delta_lift=lift,
        mean_cosine_delta=float(np.mean(cos_arr)),
        topk_sign_accuracy=float(np.mean(sign_accs)),
        topk_jaccard=float(np.mean(jaccards)),
        per_perturbation_pearson_delta=per_r,
        beats_population_baseline=beats,
        split_leakage_certificate=leak_cert,
        minimax_certificate=minimax_cert,
        fidelity_certificate=fid_cert,
        summary=summary,
        pds_l1=pds_l1,
        pds_cosine=pds_cos,
        global_residual_r2=global_r2,
        trans_only_excluded=bool(exclude_perturbed_gene),
        baseline_raw_pearson=baseline_means,
        strongest_baseline_name=strongest_name,
        strongest_baseline_pearson=strongest_mean,
        lift_over_strongest_baseline=lift_strongest,
        lift_ci95_low=ci_lo,
        lift_ci95_high=ci_hi,
        beats_strongest_baseline=beats_strongest,
        provenance=capture_provenance(
            input_sha256=hash_payload({"n_p": n_p, "n_g": n_g, "trans": bool(exclude_perturbed_gene)}),
            parameters={"top_k": k_eff, "exclude_perturbed_gene": bool(exclude_perturbed_gene)},
        ),
    )


def evaluate_perturbation_benchmark(
    *,
    observed_deltas: Mapping[str, Mapping[str, float]],
    predicted_deltas: Mapping[str, Mapping[str, float]],
    population_mean_delta: Mapping[str, float] | None = None,
    donor_or_cellline_cluster_sizes: Sequence[int] | None = None,
    top_k: int = 20,
    exclude_perturbed_gene: bool = False,
    predicted_is_continuous_lfc: bool = True,
    perturbation_features: np.ndarray | None = None,
) -> PerturbationBenchmarkReport:
    """Evaluate dict-of-dicts perturbation predictions (delegates to vectorized ``evaluate_perturbation_benchmark_matrix``)."""
    if not predicted_is_continuous_lfc:
        raise EpistemicTypeError(
            "Epistemic refusal in evaluate_perturbation_benchmark: predicted_is_continuous_lfc=False "
            "(rank_ordinal proxy) cannot be evaluated as continuous Pearson-Delta LFCs."
        )
    if not observed_deltas or not predicted_deltas:
        raise ValueError("observed_deltas and predicted_deltas must be non-empty.")
    obs_keys = sorted(observed_deltas.keys())
    missing = [k for k in obs_keys if k not in predicted_deltas]
    if missing:
        raise ValueError(f"predicted_deltas missing perturbation(s): {missing[:5]}.")

    genes = sorted({g.upper() for m in observed_deltas.values() for g in m} | {g.upper() for m in predicted_deltas.values() for g in m})
    if len(genes) < 3:
        raise ValueError(f"Benchmark requires at least 3 genes for Pearson-Delta correlation, got {len(genes)}.")

    n_p = len(obs_keys)
    obs_mat = np.zeros((n_p, len(genes)), dtype=np.float64)
    pred_mat = np.zeros((n_p, len(genes)), dtype=np.float64)
    g_idx = {g: i for i, g in enumerate(genes)}
    for r_i, pk in enumerate(obs_keys):
        for g, v in observed_deltas[pk].items():
            obs_mat[r_i, g_idx[g.upper()]] = float(v)
        for g, v in predicted_deltas[pk].items():
            pred_mat[r_i, g_idx[g.upper()]] = float(v)

    pop_vec = (
        np.array([float(population_mean_delta.get(g, 0.0)) for g in genes], dtype=np.float64)
        if population_mean_delta is not None
        else None
    )
    return evaluate_perturbation_benchmark_matrix(
        observed_matrix=obs_mat,
        predicted_matrix=pred_mat,
        perturbation_names=obs_keys,
        gene_names=genes,
        population_mean_vector=pop_vec,
        donor_or_cellline_cluster_sizes=donor_or_cellline_cluster_sizes,
        top_k=top_k,
        exclude_perturbed_gene=exclude_perturbed_gene,
        predicted_is_continuous_lfc=predicted_is_continuous_lfc,
        perturbation_features=perturbation_features,
    )


__all__ = [
    "CURATED_PERTURBATION_SEEDS",
    "CURATED_REGULATORY_GRAPH",
    "DEFAULT_POPULATION_MEAN_SHIFT",
    "INTRACELLULAR_SURVIVAL_BUFFERS",
    "MHC1_PRESENTATION_GENES",
    "SURFACE_ESCAPE_RECEPTORS",
    "CellSentence",
    "CoDesignStrategy",
    "CombinatorialScreenCandidate",
    "DifferentialExpressionShift",
    "EditMode",
    "ExpressionDecoder",
    "HuggingFaceCellGemmaBackend",
    "MLPExpressionDecoder",
    "MechanisticPathwayVirtualCell",
    "PerGeneBMARKHSDecoder",
    "PerturbationBenchmarkReport",
    "PerturbationClass",
    "PerturbationSpec",
    "VirtualCellBackend",
    "VirtualCellCoDesignReport",
    "codesign_virtual_cell_to_structure",
    "decode_cell_sentence",
    "discover_cellgemma_backend",
    "encode_cell_sentence",
    "evaluate_perturbation_benchmark",
    "evaluate_perturbation_benchmark_matrix",
    "load_expression_decoder",
    "screen_combinatorial_perturbations",
]
