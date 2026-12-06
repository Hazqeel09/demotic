"""GPU protein design protocols: antibody/VHH engineering, mutational scanning, developability, and symmetry."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "antibody",
        "cellgemma",
        "developability",
        "docking",
        "safety",
        "scanning",
        "spatial_tme",
        "symmetry",
        "translational",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AggregationHotspot": ("demotic.design.developability", "AggregationHotspot"),
    "AggregationReport": ("demotic.design.developability", "AggregationReport"),
    "AlanineScanner": ("demotic.design.scanning", "AlanineScanner"),
    "AntibodyChainAnnotation": ("demotic.design.antibody", "AntibodyChainAnnotation"),
    "AntibodyReport": ("demotic.design.antibody", "AntibodyReport"),
    "AssayRoutingReport": ("demotic.design.developability", "AssayRoutingReport"),
    "CDRRegionName": ("demotic.design.antibody", "CDRRegionName"),
    "CDRSelector": ("demotic.design.antibody", "CDRSelector"),
    "CURATED_PERTURBATION_SEEDS": ("demotic.design.cellgemma", "CURATED_PERTURBATION_SEEDS"),
    "CURATED_REGULATORY_GRAPH": ("demotic.design.cellgemma", "CURATED_REGULATORY_GRAPH"),
    "CallableInverseFolder": ("demotic.design.inverse_fold", "CallableInverseFolder"),
    "CellGemmaBackend": ("demotic.design.translational", "CellGemmaBackend"),
    "CellSentence": ("demotic.design.cellgemma", "CellSentence"),
    "CellularContextReport": ("demotic.design.translational", "CellularContextReport"),
    "ChemicalLiability": ("demotic.design.developability", "ChemicalLiability"),
    "ClinicalPKReport": ("demotic.design.translational", "ClinicalPKReport"),
    "CoDesignStrategy": ("demotic.design.cellgemma", "CoDesignStrategy"),
    "CombinatorialScreenCandidate": ("demotic.design.cellgemma", "CombinatorialScreenCandidate"),
    "DEFAULT_POPULATION_MEAN_SHIFT": ("demotic.design.cellgemma", "DEFAULT_POPULATION_MEAN_SHIFT"),
    "DeimmunizationProposal": ("demotic.design.translational", "DeimmunizationProposal"),
    "DevelopabilityReport": ("demotic.design.developability", "DevelopabilityReport"),
    "DifferentialExpressionShift": ("demotic.design.cellgemma", "DifferentialExpressionShift"),
    "DockingDecoy": ("demotic.design.docking", "DockingDecoy"),
    "DockingRefiner": ("demotic.design.docking", "DockingRefiner"),
    "DockingResult": ("demotic.design.docking", "DockingResult"),
    "DomainType": ("demotic.design.antibody", "DomainType"),
    "EPICBackend": ("demotic.design.translational", "EPICBackend"),
    "EditMode": ("demotic.design.cellgemma", "EditMode"),
    "EpitopeTargetingReport": ("demotic.design.antibody", "EpitopeTargetingReport"),
    "ExpressionDecoder": ("demotic.design.cellgemma", "ExpressionDecoder"),
    "HLAEpitopeHit": ("demotic.design.translational", "HLAEpitopeHit"),
    "HLAImmunogenicityReport": ("demotic.design.translational", "HLAImmunogenicityReport"),
    "HLA_SUPERTYPE_MOTIFS": ("demotic.design.translational", "HLA_SUPERTYPE_MOTIFS"),
    "HuggingFaceCellGemmaBackend": ("demotic.design.cellgemma", "HuggingFaceCellGemmaBackend"),
    "INTRACELLULAR_SURVIVAL_BUFFERS": (
        "demotic.design.cellgemma",
        "INTRACELLULAR_SURVIVAL_BUFFERS",
    ),
    "ImmunogenicityRisk": ("demotic.design.translational", "ImmunogenicityRisk"),
    "InverseFoldReport": ("demotic.design.inverse_fold", "InverseFoldReport"),
    "InverseFoldSample": ("demotic.design.inverse_fold", "InverseFoldSample"),
    "InverseFolder": ("demotic.design.inverse_fold", "InverseFolder"),
    "MHC1_PRESENTATION_GENES": ("demotic.design.cellgemma", "MHC1_PRESENTATION_GENES"),
    "MLPExpressionDecoder": ("demotic.design.cellgemma", "MLPExpressionDecoder"),
    "MechanisticPathwayVirtualCell": ("demotic.design.cellgemma", "MechanisticPathwayVirtualCell"),
    "ModalityTransport": ("demotic.design.spatial_tme", "ModalityTransport"),
    "MutationScanResult": ("demotic.design.scanning", "MutationScanResult"),
    "PerGeneBMARKHSDecoder": ("demotic.design.cellgemma", "PerGeneBMARKHSDecoder"),
    "PerturbationBenchmarkReport": ("demotic.design.cellgemma", "PerturbationBenchmarkReport"),
    "PerturbationClass": ("demotic.design.cellgemma", "PerturbationClass"),
    "PerturbationSpec": ("demotic.design.cellgemma", "PerturbationSpec"),
    "PhysicsInverseFolder": ("demotic.design.inverse_fold", "PhysicsInverseFolder"),
    "ProteinMPNNBackend": ("demotic.design.inverse_fold", "ProteinMPNNBackend"),
    "ProteomeSource": ("demotic.design.safety", "ProteomeSource"),
    "SURFACE_ESCAPE_RECEPTORS": ("demotic.design.cellgemma", "SURFACE_ESCAPE_RECEPTORS"),
    "SelfSimilarityHit": ("demotic.design.safety", "SelfSimilarityHit"),
    "SelfSimilarityReport": ("demotic.design.safety", "SelfSimilarityReport"),
    "SelfSimilarityRisk": ("demotic.design.safety", "SelfSimilarityRisk"),
    "SequenceVsBackboneReport": ("demotic.design.inverse_fold", "SequenceVsBackboneReport"),
    "SiteSaturationScanner": ("demotic.design.scanning", "SiteSaturationScanner"),
    "SpatialTMEReport": ("demotic.design.spatial_tme", "SpatialTMEReport"),
    "SymmetricAlanineScanner": ("demotic.design.symmetry", "SymmetricAlanineScanner"),
    "SymmetricMutateMover": ("demotic.design.symmetry", "SymmetricMutateMover"),
    "SymmetricScanResult": ("demotic.design.symmetry", "SymmetricScanResult"),
    "SymmetrySpec": ("demotic.design.symmetry", "SymmetrySpec"),
    "SynthesisRoute": ("demotic.design.developability", "SynthesisRoute"),
    "TAPFlag": ("demotic.design.antibody", "TAPFlag"),
    "TAPProfile": ("demotic.design.antibody", "TAPProfile"),
    "TMEPhenotype": ("demotic.design.spatial_tme", "TMEPhenotype"),
    "VirtualCellBackend": ("demotic.design.cellgemma", "VirtualCellBackend"),
    "VirtualCellCoDesignReport": ("demotic.design.cellgemma", "VirtualCellCoDesignReport"),
    "analyze_antibody_interface": ("demotic.design.antibody", "analyze_antibody_interface"),
    "analyze_clinical_pk_window": ("demotic.design.translational", "analyze_clinical_pk_window"),
    "analyze_epitope_targeting": ("demotic.design.antibody", "analyze_epitope_targeting"),
    "analyze_spatial_tme": ("demotic.design.spatial_tme", "analyze_spatial_tme"),
    "annotate_antibody": ("demotic.design.antibody", "annotate_antibody"),
    "annotate_antibody_chain": ("demotic.design.antibody", "annotate_antibody_chain"),
    "codesign_virtual_cell_to_structure": (
        "demotic.design.cellgemma",
        "codesign_virtual_cell_to_structure",
    ),
    "compute_aggregation_propensity": (
        "demotic.design.developability",
        "compute_aggregation_propensity",
    ),
    "compute_developability": ("demotic.design.developability", "compute_developability"),
    "compute_isoelectric_point": ("demotic.design.developability", "compute_isoelectric_point"),
    "compute_net_charge": ("demotic.design.developability", "compute_net_charge"),
    "decode_cell_sentence": ("demotic.design.cellgemma", "decode_cell_sentence"),
    "discover_cellgemma_backend": ("demotic.design.cellgemma", "discover_cellgemma_backend"),
    "encode_cell_sentence": ("demotic.design.cellgemma", "encode_cell_sentence"),
    "evaluate_cellular_tissue_context": (
        "demotic.design.translational",
        "evaluate_cellular_tissue_context",
    ),
    "evaluate_perturbation_benchmark": (
        "demotic.design.cellgemma",
        "evaluate_perturbation_benchmark",
    ),
    "evaluate_perturbation_benchmark_matrix": (
        "demotic.design.cellgemma",
        "evaluate_perturbation_benchmark_matrix",
    ),
    "evaluate_sequence_vs_backbone": (
        "demotic.design.inverse_fold",
        "evaluate_sequence_vs_backbone",
    ),
    "inverse_fold": ("demotic.design.inverse_fold", "inverse_fold"),
    "load_expression_decoder": ("demotic.design.cellgemma", "load_expression_decoder"),
    "route_to_assay": ("demotic.design.developability", "route_to_assay"),
    "screen_combinatorial_perturbations": (
        "demotic.design.cellgemma",
        "screen_combinatorial_perturbations",
    ),
    "screen_hla_immunogenicity": ("demotic.design.translational", "screen_hla_immunogenicity"),
    "screen_self_similarity": ("demotic.design.safety", "screen_self_similarity"),
}

__all__ = [
    "AggregationHotspot",
    "AggregationReport",
    "AlanineScanner",
    "AntibodyChainAnnotation",
    "AntibodyReport",
    "AssayRoutingReport",
    "CDRRegionName",
    "CDRSelector",
    "CURATED_PERTURBATION_SEEDS",
    "CURATED_REGULATORY_GRAPH",
    "CallableInverseFolder",
    "CellGemmaBackend",
    "CellSentence",
    "CellularContextReport",
    "ChemicalLiability",
    "ClinicalPKReport",
    "CoDesignStrategy",
    "CombinatorialScreenCandidate",
    "DEFAULT_POPULATION_MEAN_SHIFT",
    "DeimmunizationProposal",
    "DevelopabilityReport",
    "DifferentialExpressionShift",
    "DockingDecoy",
    "DockingRefiner",
    "DockingResult",
    "DomainType",
    "EPICBackend",
    "EditMode",
    "EpitopeTargetingReport",
    "ExpressionDecoder",
    "HLAEpitopeHit",
    "HLAImmunogenicityReport",
    "HLA_SUPERTYPE_MOTIFS",
    "HuggingFaceCellGemmaBackend",
    "INTRACELLULAR_SURVIVAL_BUFFERS",
    "ImmunogenicityRisk",
    "InverseFoldReport",
    "InverseFoldSample",
    "InverseFolder",
    "MHC1_PRESENTATION_GENES",
    "MLPExpressionDecoder",
    "MechanisticPathwayVirtualCell",
    "ModalityTransport",
    "MutationScanResult",
    "PerGeneBMARKHSDecoder",
    "PerturbationBenchmarkReport",
    "PerturbationClass",
    "PerturbationSpec",
    "PhysicsInverseFolder",
    "ProteinMPNNBackend",
    "ProteomeSource",
    "SURFACE_ESCAPE_RECEPTORS",
    "SelfSimilarityHit",
    "SelfSimilarityReport",
    "SelfSimilarityRisk",
    "SequenceVsBackboneReport",
    "SiteSaturationScanner",
    "SpatialTMEReport",
    "SymmetricAlanineScanner",
    "SymmetricMutateMover",
    "SymmetricScanResult",
    "SymmetrySpec",
    "SynthesisRoute",
    "TAPFlag",
    "TAPProfile",
    "TMEPhenotype",
    "VirtualCellBackend",
    "VirtualCellCoDesignReport",
    "analyze_antibody_interface",
    "analyze_clinical_pk_window",
    "analyze_epitope_targeting",
    "analyze_spatial_tme",
    "annotate_antibody",
    "annotate_antibody_chain",
    "codesign_virtual_cell_to_structure",
    "compute_aggregation_propensity",
    "compute_developability",
    "compute_isoelectric_point",
    "compute_net_charge",
    "decode_cell_sentence",
    "discover_cellgemma_backend",
    "encode_cell_sentence",
    "evaluate_cellular_tissue_context",
    "evaluate_perturbation_benchmark",
    "evaluate_perturbation_benchmark_matrix",
    "evaluate_sequence_vs_backbone",
    "inverse_fold",
    "load_expression_decoder",
    "route_to_assay",
    "screen_combinatorial_perturbations",
    "screen_hla_immunogenicity",
    "screen_self_similarity",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        # Prevent Python's submodule auto-binding from shadowing same-named exported symbols
        # (e.g., `demotic.design.inverse_fold` function vs submodule).
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf in _LAZY_EXPORTS and leaf != name:
            globals()[leaf] = getattr(mod, _LAZY_EXPORTS[leaf][1])
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"demotic.design.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'demotic.design' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))


class _DesignPackageModule(types.ModuleType):
    """Preserve callable ``demotic.design.inverse_fold`` even if the submodule is imported first."""

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in _LAZY_EXPORTS
            and isinstance(value, types.ModuleType)
            and getattr(value, "__name__", None) == _LAZY_EXPORTS[name][0]
        ):
            value = getattr(value, _LAZY_EXPORTS[name][1], value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _DesignPackageModule
