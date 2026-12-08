"""Strict Pydantic-validated AgentToolbox with OpenAI, Anthropic, Gemini, and MCP tool schema exporters.

Every tool call returns a compact, token-efficient ``ToolResponse`` envelope with
structured data, human-readable summary, ``next_suggested_tools``, and explicit
``recovery_hint`` on errors so AI agents self-correct cleanly without raw tracebacks.
"""

from __future__ import annotations

import dataclasses
import difflib
import inspect
import logging
import math
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from demotic.agent.workspace import AgentWorkspace
from demotic.analysis.electrostatics import analyze_electrostatics
from demotic.analysis.epitope import analyze_epitope_usage
from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import InterfaceAnalyzer, interface_score_ensemble
from demotic.analysis.metrics import (
    check_site_steric_clearance,
    compute_clashscore,
    compute_ramachandran,
)
from demotic.analysis.minimal_intervention import (
    MinimalConstraintSpec,
    MinimalInterventionCertificate,
    certify_minimal_intervention,
    project_minimal_intervention,
    seal_minimal_intervention_catcif,
)
from demotic.analysis.solvation import analyze_interface_solvation
from demotic.analysis.specificity import compute_specificity_margin
from demotic.analysis.stability import analyze_bound_vs_unbound, analyze_monomer_stability
from demotic.analysis.surface import compute_shape_complementarity, compute_void_packing_score
from demotic.core.catcif import (
    CatCIFArchive,
    is_catcif_path,
    split_catcif_path,
    verify_catcif_archive,
    write_catcif_archive,
)
from demotic.core.pose import Pose
from demotic.core.prep import prepare_structure
from demotic.core.utils import atomic_write_text, parse_interface_spec, split_interface_chains
from demotic.dbtl.active_learning import AcquisitionKind, ActiveLearningAdvisor
from demotic.dbtl.imports import ColumnMapping, preview_experimental_csv
from demotic.dbtl.ledger import CensoringKind, DBTLLedger, OutcomeStatus
from demotic.design.antibody import analyze_antibody_interface, annotate_antibody
from demotic.design.cellgemma import (
    EditMode,
    MechanisticPathwayVirtualCell,
    PerturbationClass,
    PerturbationSpec,
    codesign_virtual_cell_to_structure,
    discover_cellgemma_backend,
    encode_cell_sentence,
    evaluate_perturbation_benchmark,
)
from demotic.design.developability import (
    compute_aggregation_propensity,
    compute_developability,
    route_to_assay,
)
from demotic.design.docking import DockingRefiner
from demotic.design.inverse_fold import evaluate_sequence_vs_backbone, inverse_fold
from demotic.design.safety import screen_self_similarity
from demotic.design.scanning import AlanineScanner
from demotic.design.spatial_tme import ModalityTransport, analyze_spatial_tme
from demotic.design.translational import analyze_clinical_pk_window, screen_hla_immunogenicity
from demotic.diagnostics.campaign import (
    DEFAULT_HARD_VETOES,
    CampaignAnalyzer,
    select_diverse_shortlist,
)
from demotic.diagnostics.campaign_schema import CanonicalCampaignArtifact
from demotic.diagnostics.counterfactual import probe_interface_counterfactuals
from demotic.diagnostics.diagnosis import DesignDoctor
from demotic.diagnostics.dossier import export_campaign_dossier
from demotic.diagnostics.evidence_report import (
    CandidateCheckResult,
    CheckStatus,
    build_candidate_evidence_report,
)
from demotic.diagnostics.explain import explain_diff
from demotic.diagnostics.failure_modes import attribute_failures
from demotic.diagnostics.mintfig import (
    FigureKind,
    JournalStyle,
    audit_manuscript_claims,
    mint_publication_figure,
    verify_minted_figure,
)
from demotic.diagnostics.portfolio import select_hit_portfolio
from demotic.diagnostics.reach import StructuralReachReport, analyze_structural_reach
from demotic.diagnostics.repair import DesignRepairer
from demotic.dynamics.md import MDSolventModel, md_stability
from demotic.interop import (
    ARAH_PINNED_COMMIT,
    ARAH_RECIPE_FORMAT,
    CANONICAL_DONOR_CATALOG,
    ORACLE_REGISTRY,
    ORACLE_SCHEMA_VERSION,
    PROVEN_CLAIM_BUNDLE_SCHEMA,
    canonical_sha256,
    run_domain_oracle,
)
from demotic.landscape.boltzmann import (
    analyze_conformational_ensemble,
    reweight_boltzmann_ensemble,
)
from demotic.landscape.multistate import analyze_ph_switch
from demotic.ligand.analyzer import LigandInterfaceAnalyzer
from demotic.ligand.fragmentation import LigandFragmentReport, decompose_ligand_fragments
from demotic.movers.conjugates import ConjugatePackReport, pack_conjugated_groups
from demotic.movers.kinematics import KinematicOptimizationReport, kin_optimize_pose
from demotic.movers.packing import MutateResidueMover
from demotic.movers.relax import FastRelaxMover, OpenMMRelaxMover
from demotic.pipeline.blocks import DesignRow, DesignTable, StructureStepRecord
from demotic.pipeline.monitor import CampaignGateReport, evaluate_campaign_gate
from demotic.pipeline.orthogonal_selector import rerank_multimodel_candidates
from demotic.pipeline.portfolio_refine import PortfolioArmName, refine_structure_portfolio
from demotic.pipeline.repro import verify_reproduction_package
from demotic.pipeline.selection import (
    OrderablePortfolioReport,
    select_certified_diverse_portfolio,
)
from demotic.planning.campaign_planner import (
    compile_campaign_plan,
    discover_designable_epitopes,
    optimize_draw_schedule,
)
from demotic.planning.decision import CampaignDecisionState, recommend_campaign_action
from demotic.planning.policy import MetricRule, SelectionPolicy, VetoRule, accept_improvement
from demotic.planning.proof_audit import proof_carrying_audit
from demotic.planning.protocols import BindCraftPresetName, evaluate_bindcraft_filters
from demotic.planning.spec_audit import (
    audit_design_spec,
    check_binder_glycan_clash,
    check_epitope_reachability,
    compute_glycan_cone_mask,
    reconcile_chain_residue_numbering,
    repair_design_spec,
    sweep_glycan_cone_sensitivity,
)
from demotic.planning.voi import (
    ActionKind,
    ActionSpec,
    CandidateBelief,
    check_ranking_fragility,
    plan_next_action,
)
from demotic.predict.backends import discover_predictors
from demotic.predict.geodesic import (
    KinematicPathDisagreementReport,
    assess_kinematic_path_disagreement,
)
from demotic.predict.workflows import SubsetCandidateSpec, select_confirmation_subset
from demotic.scoring.batched_engine import (
    BatchedPhysicsReport,
    batch_interface_ddg,
    batch_score_poses,
)
from demotic.scoring.mlip import AnalyticalNonbondedBackend, MLIPScoreFunction
from demotic.scoring.multimodal_terms import MetalNAPhysicsReport, analyze_metal_and_na_physics
from demotic.scoring.openmm_scoring import OpenMMScoreFunction
from demotic.scoring.score_function import ScoreFunction
from demotic.steer.kinematics import check_backbone_kinematics, project_pose_backbone
from demotic.steer.steering import PhysicsSteeringGuide, SteeringWeights
from demotic.theorems import (
    THEOREM_REGISTRY,
    certify_anytime_lockstep,
    certify_contrastive_and_quantum,
    certify_crn_variance,
    certify_debye_huckel,
    certify_diffusion_snr,
    certify_distance_geometry,
    certify_distribution_shift,
    certify_docking_funnel,
    certify_drug_resistance,
    certify_ensemble_diversity,
    certify_enzyme_bioavailability,
    certify_epistasis,
    certify_flow_matching,
    certify_fwer_draws,
    certify_generator_selector,
    certify_glycan_shield_lean,
    certify_goodhart_risk,
    certify_hessian_quantization,
    certify_info_thermo,
    certify_kabsch_rigidity,
    certify_loop_entropy,
    certify_markov_mixing,
    certify_minimax_indistinguishability,
    certify_msa_covariation,
    certify_multifidelity_surrogate,
    certify_noise_scaling,
    certify_pk_compartment,
    certify_pocs_projection,
    certify_precision_drift,
    certify_proper_calibration,
    certify_reliability_and_evalue,
    certify_selectivity_barrier,
    certify_shrinkage_estimation,
    certify_split_leakage,
    certify_structural_metrics,
    certify_symplectic_md,
    certify_turing_fisher,
)
from demotic.validation.bench import evaluate_bench_power
from demotic.validation.certification import certify
from demotic.validation.decoy_generator import DecoyKind, make_decoys
from demotic.validation.funnel import (
    AcceptanceMode,
    FunnelRung,
    expected_max_inflation,
    plan_funnel,
    screen_and_confirm,
)
from demotic.validation.multimodal import (
    evaluate_ligand_posebusters,
    evaluate_nucleic_acid_structure,
)
from demotic.validation.preregistered_audit import (
    BenchmarkProtocolSpec,
    BenchmarkRunCondition,
    evaluate_preregistered_comparison,
)
from demotic.validation.reference import run_reference_validation_suite
from demotic.validation.reproducibility import (
    AnytimeSequentialMonitor,
    analyze_ensemble_variance,
)

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strict Pydantic Input Schemas (used for validation + LLM JSON schema export)
# ---------------------------------------------------------------------------


class _StrictToolInput(BaseModel):
    """Fail-loud base schema for all AgentToolbox tools: forbids unknown args, NaN/Inf, and recursive DoS payloads."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="after")
    def _enforce_resource_caps(self) -> Self:
        nodes = 0
        max_nodes = 50_000
        max_depth = 32

        def _walk(obj: Any, path: str, depth: int) -> None:
            nonlocal nodes
            nodes += 1
            if nodes > max_nodes:
                raise ValueError(
                    f"Tool input exceeds safety cap of {max_nodes} total nested nodes (at {path!r})."
                )
            if depth > max_depth:
                raise ValueError(
                    f"Tool input exceeds maximum nesting depth of {max_depth} (at {path!r})."
                )
            if isinstance(obj, float):
                if not math.isfinite(obj):
                    raise ValueError(f"Non-finite float {obj!r} is forbidden in field {path!r}.")
            elif isinstance(obj, str):
                if len(obj) > 500_000:
                    raise ValueError(f"Field {path!r} exceeds safety cap of 500,000 characters.")
            elif isinstance(obj, (list, tuple)):
                if len(obj) > 25_000:
                    raise ValueError(f"Field {path!r} exceeds safety cap of 25,000 items.")
                for i, item in enumerate(obj):
                    _walk(item, f"{path}[{i}]", depth + 1)
            elif isinstance(obj, dict):
                if len(obj) > 25_000:
                    raise ValueError(
                        f"Field {path!r} exceeds safety cap of 25,000 mapping entries."
                    )
                for k, v in obj.items():
                    _walk(k, f"{path}.<key>", depth + 1)
                    _walk(v, f"{path}.{k}", depth + 1)
            elif isinstance(obj, BaseModel):
                for sub_k, sub_v in obj.__dict__.items():
                    _walk(sub_v, f"{path}.{sub_k}", depth + 1)

        for fname, val in self.__dict__.items():
            _walk(val, fname, 0)
        return self


class LoadPoseInput(_StrictToolInput):
    path: str | None = Field(
        default=None, max_length=4096, description="Path to a PDB or mmCIF structure file."
    )
    sequence: str | None = Field(
        default=None,
        max_length=10_000,
        description="1-letter amino acid sequence (use '/' for multiple chains) to build an idealized extended pose.",
    )
    boltz_dir: str | None = Field(
        default=None,
        max_length=4096,
        description="Path to a Boltz-1/2/Gen output directory (auto-loads structure + PAE + pLDDT).",
    )
    alphafold_dir: str | None = Field(
        default=None,
        max_length=4096,
        description="Path to an AlphaFold2/3/ColabFold output directory (auto-loads structure + PAE + pLDDT).",
    )
    chai_dir: str | None = Field(
        default=None,
        max_length=4096,
        description="Path to a Chai-1 output directory (auto-loads structure + PAE + pLDDT / CIF B-factor fallback).",
    )
    pose_id: str | None = Field(default=None, description="Optional friendly handle name.")
    chains: list[str] | None = Field(default=None, description="Optional chain ID whitelist.")
    prepare_ligands: bool = Field(
        default=False,
        description="Parameterize small-molecule ligands with RosettaGenFF (recommended for mmCIF complexes).",
    )
    fix_structure: bool = Field(
        default=False,
        description="Repair missing heavy atoms & nonstandard residues via PDBFixer before loading.",
    )
    device: str | None = Field(default=None, description="'auto', 'cuda', or 'cpu'.")
    catcif_public_key: str | None = Field(default=None)
    catcif_require_attested: bool = Field(default=False)


class ListPosesInput(_StrictToolInput):
    pass


class InspectPoseInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle in the workspace.")


class SavePoseInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to export.")
    output_path: str = Field(description="Destination .pdb or .cif file path.")


class ScorePoseInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to score.")
    include_openmm: bool = Field(
        default=False,
        description="Also evaluate independent AMBER ff14SB + GBn2 molecular mechanics energy.",
    )


class DiagnosePoseInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to diagnose with Glass-Box DesignDoctor.")
    interface: str | None = Field(
        default=None, description="Optional interface spec like 'A_B' or 'E_I'."
    )
    designable_chains: list[str] | None = Field(
        default=None, description="Chains editable for mutation recommendations."
    )
    pack_separated: bool = Field(
        default=False, description="Repack interface in separated state during dG evaluation."
    )
    check_solvation: bool = Field(
        default=False,
        description="Also run Wesson-Eisenberg ASP desolvation & 3D cavity-water audit (requires interface).",
    )
    check_antibody: bool = Field(
        default=False,
        description="Also run IMGT antibody/VHH TAP + Germinal CDR helical-collapse audit if Ig chains are present.",
    )
    check_stability: bool = Field(default=False, description="Also run monomer stability gate.")
    detail: Literal["summary", "full"] = Field(
        default="summary",
        description=(
            "Response verbosity: 'summary' (default, compact LLM-safe top-K residue tables + workspace "
            "artifact handle for full arrays) or 'full' (inline all per-residue energy/angle/SAP tables)."
        ),
    )


class ExplainDiffInput(_StrictToolInput):
    before_pose_id: str = Field(description="Baseline pose handle in workspace.")
    after_pose_id: str = Field(description="Modified pose handle in workspace.")


class RepairPoseInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to repair.")
    output_pose_id: str | None = Field(
        default=None, description="Optional handle name for the repaired pose."
    )
    interface: str | None = Field(default=None, description="Optional interface spec like 'E_I'.")
    designable_chains: list[str] | None = Field(default=None, description="Editable chain IDs.")
    max_sites: int = Field(
        default=3, ge=1, le=20, description="Max causal bottleneck sites to scan."
    )
    max_mutations: int = Field(
        default=2, ge=0, le=10, description="Max verified mutations to apply."
    )
    relax_after: bool = Field(
        default=False, description="Run local FastRelax after applying mutations."
    )


class MutatePoseInput(_StrictToolInput):
    pose_id: str = Field(description="Source pose handle.")
    target: str = Field(description="Residue PDB label (e.g. 'A:42' or 'E:184A').")
    new_aa: str = Field(description="Target canonical amino acid (1-letter or 3-letter).")
    repack_radius: float = Field(
        default=6.0, ge=0.0, le=15.0, description="Local repacking shell radius in Angstroms."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional handle for mutated pose."
    )
    allow_disulfide_mutation: bool = Field(
        default=False,
        description="Explicit override to mutate a structural disulfide cysteine (default False refuses destructive disulfide disruption).",
    )


class RelaxPoseInput(_StrictToolInput):
    pose_id: str = Field(description="Source pose handle.")
    engine: Literal["fastrelax", "openmm"] = Field(
        default="fastrelax",
        description="'fastrelax' (Rosetta beta2016) or 'openmm' (AMBER ff14SB + GBn2).",
    )
    repeats: int = Field(default=1, ge=1, le=5, description="FastRelax repeats.")
    constrain_ca: bool = Field(default=True, description="Apply harmonic CA backbone restraints.")
    output_pose_id: str | None = Field(
        default=None, description="Optional handle for relaxed pose."
    )


class AnalyzeInterfaceInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface chain split, e.g. 'E_I' or 'HL_A'.")
    pack_separated: bool = Field(
        default=True, description="Symmetrically repack bound & separated interface states."
    )
    replicates: int = Field(default=2, ge=1, le=10, description="Stochastic packer replicates.")
    compute_openmm_mmgbsa: bool = Field(
        default=False, description="Cross-validate binding free energy with OpenMM AMBER/GBn2."
    )


class AlanineScanInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec, e.g. 'A_D'.")
    replicates: int = Field(default=2, ge=1, le=10, description="Packer replicates per site.")
    top_k: int = Field(default=15, ge=1, le=100, description="Return top K destabilizing hotspots.")


class AnalyzeLigandInput(_StrictToolInput):
    pose_id: str = Field(
        description="Protein-ligand pose handle (loaded with prepare_ligands=True)."
    )
    ligand_resname: str | None = Field(default=None, description="Optional 3-letter ligand code.")
    compute_strain: bool = Field(default=True, description="Compute internal ligand strain energy.")


class DevelopabilityInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to assess.")
    ph: float = Field(default=7.4, ge=1.0, le=13.0, description="Target formulation pH.")


class DockPoseInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec, e.g. 'A_D'.")
    n_decoys: int = Field(
        default=3, ge=1, le=20, description="Number of local docking trajectories."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional handle for best refined decoy."
    )


class CampaignRankInput(_StrictToolInput):
    pose_ids: list[str] = Field(
        min_length=1, description="List of pose handles to compare and Pareto-rank."
    )
    interface: str | None = Field(
        default=None, description="Optional interface spec for interface objectives."
    )


class MakeDecoysInput(_StrictToolInput):
    pose_id: str = Field(description="Reference positive pose handle.")
    interface: str | None = Field(
        default=None, description="Optional interface spec like 'E_I' (required for rigid_body)."
    )
    kinds: list[DecoyKind] = Field(
        default=["sequence_scramble", "surface_shuffle", "greasy_interface", "charge_swap"],
        description="Adversarial decoy kinds: sequence_scramble, surface_shuffle, chain_reverse, greasy_interface, charge_swap, rigid_body.",
    )
    n_per_kind: int = Field(default=1, ge=1, le=10, description="Number of decoys per kind.")
    repack: bool = Field(default=True, description="Repack side chains on generated decoys.")
    seed: int = Field(default=42, description="Deterministic RNG seed.")


class CertifyDescriptorInput(_StrictToolInput):
    metric: Literal[
        "total_score",
        "clashscore",
        "packstat",
        "sc_value",
        "dG_separated",
        "dG_cross",
        "delta_unsat_hbonds",
    ] = Field(
        description="Built-in metric to certify: 'total_score', 'clashscore', 'packstat', 'sc_value', 'dG_separated', 'dG_cross', 'delta_unsat_hbonds'."
    )
    control_pose_ids: list[str] = Field(min_length=1, description="Positive control pose handles.")
    decoy_pose_ids: list[str] = Field(min_length=1, description="Negative decoy pose handles.")
    interface: str | None = Field(
        default=None,
        description="Required for interface metrics (sc_value, dG_separated, dG_cross, delta_unsat_hbonds).",
    )
    target_fpr: float = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
        description="Target false-positive rate for cutoff calibration.",
    )
    min_samples_per_class: int = Field(
        default=5, ge=1, description="Minimum controls and decoys for full certification."
    )


class ScoreInterfaceEnsembleInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec like 'E_I'.")
    n: int = Field(
        default=5, ge=2, le=20, description="Number of independent stochastic packing draws."
    )
    pack_separated: bool = Field(
        default=True, description="Symmetrically repack bound & unbound states per draw."
    )


class ShortlistDiverseInput(_StrictToolInput):
    pose_ids: list[str] = Field(min_length=1, description="Candidate pose handles to shortlist.")
    k: int = Field(
        default=5, ge=1, le=100, description="Maximum number of diverse candidates to return."
    )
    interface: str | None = Field(
        default=None, description="Optional interface spec for interface objectives."
    )
    tm_threshold: float = Field(
        default=0.80, ge=0.0, le=1.0, description="TM-score clustering threshold."
    )
    seq_id_threshold: float = Field(
        default=0.85, ge=0.0, le=1.0, description="Sequence identity clustering threshold."
    )
    max_clashscore: float = Field(
        default=15.0, ge=0.0, description="Hard veto cutoff on MolProbity clashscore."
    )


class AnalyzeAntibodyInput(_StrictToolInput):
    pose_id: str = Field(description="Antibody or nanobody (VHH) complex pose handle.")
    antibody_chains: list[str] | None = Field(
        default=None,
        description="Optional antibody chain IDs (auto-detected via IMGT anchors if omitted).",
    )
    antigen_chains: list[str] | None = Field(
        default=None, description="Optional antigen chain IDs (remaining chains if omitted)."
    )
    target_epitope: list[str] | None = Field(
        default=None,
        description="Optional requested target epitope residue labels, e.g. ['C:45', 'C:48-52'].",
    )
    contact_cutoff: float = Field(
        default=4.5, gt=0.0, le=12.0, description="Heavy-atom contact distance cutoff in Angstroms."
    )
    ph: float = Field(
        default=7.4, ge=1.0, le=13.0, description="Solution pH for TAP electrostatic calculations."
    )


class AnalyzeStabilityInput(_StrictToolInput):
    pose_id: str = Field(
        description="Pose handle to analyze for monomer stability (or bound complex)."
    )
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (alternative to binder_chains).",
    )
    unbound_pose_id: str | None = Field(
        default=None,
        description="Optional unbound monomer pose handle to compute bound-vs-unbound conformational pre-organization & reorganization strain.",
    )
    binder_chains: list[str] | None = Field(
        default=None,
        description="Optional binder chain IDs within bound complex (required when unbound_pose_id is provided on a multichain complex).",
    )


class CheckSpecificityInput(_StrictToolInput):
    design_name: str = Field(
        default="design", description="Name of the candidate binder being audited."
    )
    on_target_scores: list[float] = Field(
        min_length=1, description="On-target binding scores (or ensemble draws)."
    )
    off_target_scores: dict[str, list[float]] = Field(
        description="Mapping off_target_name -> list of off-target scores."
    )
    metric_name: str = Field(
        default="dG_separated", description="Name of the binding metric being compared."
    )
    higher_is_better: bool = Field(
        default=False, description="True for ipSAE/Sc; False for dG_separated/KD."
    )
    margin_threshold: float = Field(
        default=1.0, ge=0.0, description="Minimum selectivity margin required to pass."
    )


class DBTLDesignItem(_StrictToolInput):
    design_id: str = Field(description="Unique design identifier.")
    round_id: int = Field(default=0, ge=0, description="Design round index.")
    sequence: str = Field(
        default="", description="Optional 1-letter sequence for sequence kernel & clone filtering."
    )
    features: dict[str, float] = Field(
        default_factory=dict, description="Numeric in-silico descriptor dictionary."
    )
    failure_bucket: str = Field(
        default="unknown", description="Optional biophysical failure bucket."
    )
    in_silico_passed: bool = Field(
        default=True, description="Whether design passed computational gating."
    )


class DBTLAssayItem(_StrictToolInput):
    design_id: str = Field(description="Measured design identifier.")
    value: float = Field(description="Measured assay value (or censoring bound).")
    higher_is_better: bool = Field(
        default=False, description="True for affinity/Tm/enrichment; False for KD/IC50."
    )
    censoring: CensoringKind = Field(
        default="exact", description="'exact', 'right_censored', or 'left_censored'."
    )
    outcome_status: OutcomeStatus | None = Field(
        default=None,
        description="Optional rich status: 'quantitative', 'censored', 'no_detected_binding', 'failed_expression', 'assay_failed', 'not_tested'.",
    )
    is_hit: bool | None = Field(default=None, description="Optional explicit boolean hit verdict.")
    hit_threshold: float | None = Field(default=None, description="Optional numeric hit cutoff.")


class DBTLAdviseInput(_StrictToolInput):
    assay_name: str = Field(description="Wet-lab assay name (e.g. 'spr_kd_nm', 'binding_binary').")
    designs: list[DBTLDesignItem] = Field(
        min_length=2, description="List of registered design items."
    )
    assays: list[DBTLAssayItem] = Field(
        min_length=2, description="List of wet-lab assay measurement items."
    )
    batch_size: int = Field(
        default=4,
        ge=1,
        le=96,
        description="Number of untested candidates to propose for the next wet-lab round.",
    )
    acquisition: AcquisitionKind = Field(
        default="ei",
        description="Active-learning acquisition function: 'ei', 'ucb', 'pi', or 'ts'.",
    )
    log_transform: bool = Field(
        default=False,
        description="Apply log10 transform to assay values (recommended for KD/IC50 in nM).",
    )
    ledger_path: str | None = Field(
        default=None,
        description="Optional persistent JSONL path to load/append DBTL ledger across sessions.",
    )


class AnalyzeSolvationInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface split, e.g. 'E_I' or 'AB_C'.")
    grid_spacing: float = Field(
        default=0.85,
        ge=0.5,
        le=2.0,
        description="3D interfacial cavity water grid spacing in Angstroms.",
    )


class SteerPoseInput(_StrictToolInput):
    pose_id: str = Field(description="Source pose handle to steer with differentiable physics.")
    interface: str | None = Field(default=None, description="Optional interface spec like 'E_I'.")
    target_epitope: list[str] | None = Field(
        default=None, description="Optional target epitope residue labels."
    )
    n_steps: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Number of differentiable physics steering gradient steps.",
    )
    lr: float = Field(default=0.025, gt=0.0, le=0.5, description="Coordinate steering step size.")
    tether_weight: float = Field(
        default=0.5, ge=0.0, le=10.0, description="Harmonic backbone tether weight."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional handle name for the steered pose."
    )


class AnalyzePHSwitchInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface split, e.g. 'E_I' or 'AB_C'.")
    ph_high: float = Field(
        default=7.4, ge=1.0, le=13.0, description="Physiological pH (default 7.4)."
    )
    ph_low: float = Field(
        default=5.5, ge=1.0, le=13.0, description="Acidic endosomal pH (default 5.5)."
    )


class ScoreMLIPInput(_StrictToolInput):
    pose_id: str = Field(description="Pose handle to evaluate with the pluggable MLIP backend.")
    interface: str | None = Field(
        default=None,
        description="Optional interface split (e.g. 'E_I') to also compute rigid binding dG in kcal/mol.",
    )
    total_charge: int = Field(
        default=0,
        description="Formal net system charge (used for charge-conserving electrostatics and MLIP backends).",
    )


class VoICandidateItem(_StrictToolInput):
    candidate_id: str = Field(description="Unique candidate identifier.")
    mean_utility: float = Field(description="Posterior mean utility estimate.")
    std_utility: float = Field(ge=0.0, description="Posterior uncertainty (standard deviation).")
    is_vetoed: bool = Field(
        default=False, description="True if candidate failed a hard safety veto."
    )


class VoIActionItem(_StrictToolInput):
    action_id: str = Field(description="Unique action identifier.")
    action_kind: ActionKind = Field(
        description="Type of computation or wet-lab assay (canonical demotic.planning.voi.ActionKind)."
    )
    candidate_id: str = Field(description="Target candidate_id to evaluate.")
    cost_usd: float = Field(gt=0.0, description="Direct financial cost in USD (> 0).")
    turnaround_hours: float = Field(
        default=1.0, ge=0.0, description="Wall-clock turnaround in hours."
    )
    measurement_noise_std: float = Field(
        default=0.05, ge=0.0, description="Expected measurement noise std."
    )
    description: str = Field(default="", description="Optional action description.")


class PlanNextActionInput(_StrictToolInput):
    candidates: list[VoICandidateItem] = Field(
        min_length=1, description="List of candidate posterior belief items."
    )
    actions: list[VoIActionItem] = Field(
        min_length=1, description="List of available computation or wet-lab action items."
    )
    budget_usd: float = Field(
        default=1000.0, gt=0.0, description="Remaining financial budget in USD."
    )
    time_cost_per_hour_usd: float = Field(
        default=0.0, ge=0.0, description="Optional wall-clock opportunity cost per hour."
    )
    min_voi_per_effective_cost: float = Field(
        default=1e-4, ge=0.0, description="Stopping rule ROI threshold."
    )


class RouteToAssayInput(_StrictToolInput):
    pose_id: str | None = Field(
        default=None, description="Workspace pose handle (optional if sequence is provided)."
    )
    sequence: str | None = Field(
        default=None, description="1-letter amino acid sequence ('/' separated for multi-chain)."
    )
    is_cyclic: bool = Field(
        default=False, description="Whether the peptide is head-to-tail or disulfide cyclic."
    )
    has_noncanonical_aa: bool = Field(
        default=False, description="Whether the construct requires non-canonical amino acids."
    )


class MetricRuleItem(_StrictToolInput):
    name: str = Field(description="Metric key name.")
    direction: Literal["max", "min"] = Field(
        default="max", description="'max' (higher is better) or 'min' (lower is better)."
    )
    min_gain: float = Field(default=0.0, description="Minimum required oriented improvement.")
    max_regression: float = Field(
        default=0.0, ge=0.0, description="Maximum tolerated oriented regression."
    )


class VetoRuleItem(_StrictToolInput):
    name: str = Field(description="Veto metric key name.")
    op: Literal["<=", ">=", "<", ">"] = Field(default="<=", description="Comparison operator.")
    threshold: float = Field(description="Hard veto cutoff value.")


class AcceptImprovementInput(_StrictToolInput):
    baseline: dict[str, float] = Field(description="Baseline candidate metric dictionary.")
    candidate: dict[str, float] = Field(description="Proposed candidate metric dictionary.")
    primary_rules: list[MetricRuleItem] = Field(
        default_factory=list, description="Primary gain rules."
    )
    orthogonal_rules: list[MetricRuleItem] = Field(
        default_factory=list, description="Orthogonal non-regression/corroboration rules."
    )
    vetoes: list[VetoRuleItem] = Field(
        default_factory=list, description="Hard biophysical safety veto rules."
    )
    require_n_orthogonal_non_regressing: int = Field(default=0, ge=0)
    require_n_orthogonal_improving: int = Field(default=0, ge=0)
    reject_if_missing_orthogonal: bool = Field(
        default=False, description="Fail closed if any declared orthogonal metric is missing."
    )


class SaveWorkspaceInput(_StrictToolInput):
    directory: str = Field(
        description="Destination directory path for durable workspace snapshot (poses + PredictedComplex arrays + SHA-256 ledger)."
    )


class LoadWorkspaceInput(_StrictToolInput):
    directory: str = Field(
        description="Source directory path of a previously saved AgentWorkspace snapshot."
    )
    device: str | None = Field(
        default=None, description="Optional device override ('auto', 'cuda', or 'cpu')."
    )


class DropPoseInput(_StrictToolInput):
    pose_id: str = Field(
        description="Pose handle to drop from workspace memory (provenance ledger remains immutable)."
    )


class SelectHitPortfolioInput(_StrictToolInput):
    hit_probabilities: dict[str, float] = Field(
        description="Mapping design_name -> calibrated hit probability in [0, 1]."
    )
    k: int = Field(
        default=5,
        ge=1,
        le=96,
        description="Wet-lab synthesis budget (number of designs to select).",
    )
    pose_ids: list[str] | None = Field(
        default=None,
        description="Optional workspace pose handles matching keys in hit_probabilities for 3D TM+sequence similarity.",
    )
    sequences: dict[str, str] | None = Field(
        default=None,
        description="Optional mapping design_name -> sequence for similarity correlation.",
    )
    correlation: float = Field(
        default=0.80, ge=0.0, le=1.0, description="Copula correlation strength rho in [0, 1]."
    )


class FunnelRungItem(_StrictToolInput):
    name: str = Field(description="Rung identifier (e.g. 'rung1_screen').")
    total_draws: int = Field(ge=1, le=50, description="Cumulative stochastic draws at this rung.")
    threshold: float | None = Field(default=None, description="Optional numeric pass threshold.")
    acceptance: AcceptanceMode | None = Field(
        default=None, description="'any_max', 'mean', 'median', or 'lcb'."
    )
    sigma_w: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional within-design noise std for sigma-margin thresholding.",
    )
    z_margin: float = Field(
        default=1.65, ge=0.0, description="Sigma-margin multiplier for noise-aware early rungs."
    )


class PlanFunnelInput(_StrictToolInput):
    rungs: list[FunnelRungItem] = Field(
        min_length=1, description="Ordered successive-halving funnel rungs."
    )
    true_positive_mean: float = Field(description="Expected true-positive metric mean.")
    sigma_w: float = Field(
        gt=0.0, description="Within-design stochastic draw standard deviation (> 0)."
    )
    default_threshold: float | None = Field(
        default=None, description="Default pass cutoff if a rung omits threshold."
    )
    higher_is_better: bool = Field(default=True, description="Metric orientation.")
    default_acceptance: AcceptanceMode = Field(
        default="mean", description="Default rung acceptance mode."
    )
    lcb_alpha: float = Field(
        default=0.10,
        gt=0.0,
        lt=0.5,
        description="One-sided alpha for LCB non-central-t FNR calculation.",
    )


class CheckRankingFragilityInput(_StrictToolInput):
    scores_by_condition: dict[str, dict[str, float]] = Field(
        description="Mapping condition_name -> {candidate_id: score} (>= 2 conditions)."
    )
    top_k: int = Field(
        default=5, ge=1, le=100, description="Shortlist size to audit for membership flips."
    )
    higher_is_better: bool = Field(default=True, description="Score orientation.")


class GuidedTriageInput(_StrictToolInput):
    path: str | None = Field(
        default=None,
        description="Optional PDB/mmCIF path to load automatically (if pose_id is not already loaded).",
    )
    boltz_dir: str | None = Field(
        default=None, description="Optional Boltz output directory to load automatically."
    )
    alphafold_dir: str | None = Field(
        default=None, description="Optional AlphaFold output directory to load automatically."
    )
    pose_id: str | None = Field(
        default=None,
        description="Existing workspace pose_id (or friendly name when loading from path).",
    )
    interface: str | None = Field(
        default=None,
        description="Optional interface spec like 'E_I' or 'HL_A' (auto-inferred on 2-chain complexes if omitted!).",
    )
    target_epitope: list[str] | None = Field(
        default=None,
        description="Optional required target epitope labels (e.g. ['C:45', 'C:48-52']).",
    )
    forbidden_patches: list[str] | None = Field(
        default=None,
        description="Optional forbidden target patch labels; triggers automatic pre-flight `audit_design_spec` contradiction check!",
    )
    prepare_ligands: bool = Field(
        default=False,
        description="Parameterize small-molecule ligands with RosettaGenFF when loading mmCIF.",
    )
    ph: float = Field(default=7.4, ge=1.0, le=13.0, description="Operating pH.")


class RunMDStabilityInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose handle to simulate.")
    duration_ns: float = Field(
        default=0.004,
        gt=0.0,
        le=100.0,
        description="MD duration in nanoseconds (default 0.004 ns = 4 ps fast check).",
    )
    interface: str | None = Field(
        default=None,
        description="Optional interface spec like 'E_I' to track contact & H-bond retention + MM-GBSA.",
    )
    solvent: MDSolventModel = Field(
        default="gbn2",
        description="'gbn2' (fast implicit), 'obc2', 'vacuum', or 'explicit_tip3p' (TIP3P water box + 150 mM NaCl + PME/NPT).",
    )
    temperature_k: float = Field(
        default=300.0, gt=0.0, le=600.0, description="Simulation temperature in Kelvin."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional workspace handle for final MD frame."
    )


class AggregationPropensityInput(_StrictToolInput):
    pose_id: str | None = Field(
        default=None,
        description="Workspace pose handle (for 1D AGGRESCAN/CamSol + 3D SAP exposure fusion).",
    )
    sequence: str | None = Field(
        default=None,
        description="Raw 1-letter amino acid sequence (pre-folding 1D aggregation screen).",
    )
    ph: float = Field(default=7.4, ge=1.0, le=13.0, description="Operating pH.")


class SelfSimilarityScreenInput(_StrictToolInput):
    pose_id: str | None = Field(default=None, description="Workspace pose handle to screen.")
    sequence: str | None = Field(default=None, description="Raw 1-letter sequence to screen.")
    proteome_fasta: str | None = Field(
        default=None,
        description="Optional path to reference proteome FASTA (.fa/.fasta/.fa.gz). Uses curated human sentinel panel if omitted.",
    )
    align_top_n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of top k-mer hits to align with BLOSUM62 Smith-Waterman.",
    )


class InverseFoldInput(_StrictToolInput):
    pose_id: str = Field(description="Fixed-backbone workspace pose handle.")
    design_chains: list[str] = Field(min_length=1, description="Chain ID(s) to inverse-fold.")
    n: int = Field(default=4, ge=1, le=32, description="Number of sequence samples to generate.")
    temperatures: list[float] = Field(
        default=[0.1, 0.2], min_length=1, description="Sampling temperatures."
    )
    fixed_positions: list[str] = Field(
        default_factory=list, description="PDB labels to keep fixed (e.g. protected anchors)."
    )
    interface: str | None = Field(
        default=None,
        description="Optional interface spec to also diagnose sequence-vs-backbone bottleneck.",
    )


class DiscoverPredictorsInput(_StrictToolInput):
    pass


class AuditDesignSpecInput(_StrictToolInput):
    pose_id: str = Field(description="Target structure pose handle in workspace.")
    required_epitope: list[str] = Field(
        default_factory=list,
        description="Target residues binder MUST contact (e.g. ['A:45-52', 'A:78']).",
    )
    forbidden_patches: list[str] = Field(
        default_factory=list, description="Soft forbidden target residues binder should avoid."
    )
    hard_forbidden: list[str] = Field(
        default_factory=list,
        description="Hard-forbidden residues (covalent glycans/catalytic sites; strict precedence over required).",
    )
    min_sep_A: float = Field(
        default=10.0,
        ge=0.0,
        le=50.0,
        description="Minimum 3D heavy-atom steric separation (A) between required and forbidden residues.",
    )
    min_required_rsa: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum FreeSASA relative solvent accessibility for required residues.",
    )
    max_paratope_span_A: float = Field(
        default=32.0, gt=0.0, le=200.0, description="Max single-binder 3D epitope diameter (A)."
    )
    strict: bool = Field(
        default=False,
        description="If True, any critical conflict marks satisfiable=False even if a reconciled subset remains.",
    )


class ScreenAndConfirmInput(_StrictToolInput):
    cohort_scores: dict[str, float | list[float]] = Field(
        description="Mapping candidate_id -> initial single draw OR list of stochastic draws."
    )
    sigma_w: float = Field(
        ge=0.0,
        description="Within-design stochastic draw standard deviation (e.g. from check_reproducibility).",
    )
    target_threshold: float = Field(
        description="True-mean target score cutoff that designs must genuinely clear."
    )
    min_confirm_draws: int = Field(
        default=3,
        ge=2,
        le=50,
        description="Minimum draws required before ANY candidate may be marked confirmed (refuses 1-draw confirmation!).",
    )
    higher_is_better: bool = Field(default=True, description="Score orientation.")
    alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="One-sided alpha for Student-t lower confidence bound confirmation.",
    )
    screen_z_margin: float = Field(
        default=1.645, ge=0.0, description="Noise-tolerant screening margin multiplier."
    )


class AnalyzeEpitopeUsageInput(_StrictToolInput):
    pose_ids: list[str] = Field(
        min_length=2,
        description="Workspace pose handles for the cohort of binder-target complexes.",
    )
    labels: dict[str, bool | int | float] = Field(
        description="Mapping pose_id -> binary hit (True/False or 1/0) or continuous score (e.g. ipSAE)."
    )
    interface: str = Field(description="Interface specification, e.g. 'E_I' or 'A_B'.")
    target_chains: list[str] | None = Field(
        default=None, description="Optional explicit target chain IDs."
    )
    good_threshold: float | None = Field(
        default=None,
        description="Cutoff separating good vs bad when continuous labels are provided.",
    )
    higher_is_better: bool = Field(default=True, description="Orientation for continuous labels.")
    contact_cutoff_A: float = Field(
        default=4.5, gt=1.0, le=15.0, description="Heavy-atom contact distance cutoff (A)."
    )
    patch_cluster_cutoff_A: float = Field(
        default=8.0, gt=1.0, le=30.0, description="3D spatial patch clustering cutoff (A)."
    )
    required_epitope: list[str] | None = Field(
        default=None, description="Optional required epitope to cross-check against good designs."
    )
    forbidden_patches: list[str] | None = Field(
        default=None, description="Optional forbidden patch to cross-check against good designs."
    )


class RunReferenceValidationInput(_StrictToolInput):
    pose_id: str = Field(
        description="Reference complex pose handle (e.g. 2PTC) to run independent reference-agreement checks against."
    )
    interface: str = Field(default="E_I", description="Interface specification, e.g. 'E_I'.")
    timing_repeats: int = Field(
        default=3, ge=1, le=20, description="Number of repeated timing runs."
    )


class EvidenceCheckItem(_StrictToolInput):
    check_name: str = Field(
        description="Required check name (e.g. 'ipsae_min', 'clashscore', 'monomer_collapse')."
    )
    status: CheckStatus = Field(description="'passed', 'failed', 'missing', or 'not_applicable'.")
    score_definition: str = Field(
        description="Exact metric/aggregation definition (e.g. 'ipsae_min (Dunbrack d0res)')."
    )
    value: float | None = Field(default=None, description="Observed numeric value if available.")
    unit: str = Field(default="", description="Physical unit.")
    threshold_desc: str = Field(default="", description="Pass threshold description.")
    optimized_by_generator: bool = Field(
        default=False, description="True if generator/repairer directly optimized this metric."
    )
    source_report_ref: str = Field(default="", description="Click-through provenance reference.")


class BuildCandidateEvidenceReportInput(_StrictToolInput):
    candidate_id: str = Field(description="Stable candidate identifier.")
    pose_id: str | None = Field(
        default=None,
        description="Optional workspace pose handle for structure_sha256 & sequence verification.",
    )
    sequence: str | None = Field(
        default=None,
        description="Optional 1-letter sequence (verified against pose if both provided!).",
    )
    target_id: str = Field(description="Target antigen/receptor identifier.")
    construct_id: str = Field(default="wt", description="Construct identifier.")
    cohort_id: str = Field(description="Explicit cohort label.")
    generation_spec_version: str = Field(description="Generation specification version.")
    checks: list[EvidenceCheckItem] = Field(
        min_length=1, description="Required checks with explicit score definitions and statuses."
    )
    html_output_path: str | None = Field(
        default=None,
        description="Optional path to save self-contained PI-friendly HTML review report.",
    )


class PreviewExperimentalImportInput(_StrictToolInput):
    csv_path: str = Field(description="Path to wet-lab experimental CSV/TSV file.")
    design_id_col: str = Field(
        default="design_id", description="Column containing candidate design IDs."
    )
    value_col: str = Field(
        default="value",
        description="Column containing numeric measurements or censoring limits ('>10000', 'NDB', etc.).",
    )
    ledger_path: str | None = Field(
        default=None,
        description="Optional DBTLLedger JSONL path to check candidate registration status.",
    )
    default_assay_name: str = Field(
        default="spr_kd_nm", description="Assay name if column is absent."
    )
    default_unit: str = Field(default="nM", description="Measurement unit if column is absent.")


class VerifyReproductionPackageInput(_StrictToolInput):
    package_dir: str = Field(
        description="Path to an exported Workflow Run RO-Crate reproduction package directory."
    )
    device_override: str | None = Field(
        default=None, description="Optional 'cpu' or 'cuda' override during replay."
    )


class RepairDesignSpecInput(_StrictToolInput):
    pose_id: str = Field(description="Target antigen/receptor pose handle.")
    required_epitope: list[str] = Field(
        default_factory=list,
        description="Required target epitope residue labels/ranges (e.g. ['E:40-45', 'E:57']).",
    )
    forbidden_patches: list[str] = Field(
        default_factory=list, description="Soft forbidden target patch labels/ranges to avoid."
    )
    hard_forbidden: list[str] = Field(
        default_factory=list,
        description="Hard-forbidden residues (covalent glycans/catalytic sites) with strict precedence hard_forbidden > required > soft_forbidden.",
    )
    min_sep_A: float = Field(
        default=10.0,
        gt=0.0,
        le=50.0,
        description="Minimum 3D heavy-atom separation between required & forbidden residues (A).",
    )
    max_paratope_span_A: float = Field(
        default=32.0, gt=5.0, le=100.0, description="Maximum binder paratope diameter (A)."
    )
    min_rsa: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum Tien-2013 relative solvent accessibility.",
    )
    suggest_surface_substitutes: bool = Field(
        default=True,
        description="Replace buried required residues with nearest exposed non-colliding surface neighbors.",
    )
    avoid_glycan_masked: bool = Field(
        default=False, description="Drop required residues masked by exposed N-glycosylation cones."
    )
    reconcile_soft_forbidden: bool = Field(
        default=False,
        description="Enforce strict 3-tier precedence hard_forbidden > required > soft forbidden_patches (drop conflicting soft forbidden instead of required).",
    )
    yaml_output_path: str | None = Field(
        default=None, description="Optional file path to save the repaired spec YAML."
    )


class RecommendCampaignActionInput(_StrictToolInput):
    campaign_name: str = Field(default="campaign", description="Campaign identifier.")
    artifact_path: str | None = Field(
        default=None, description="Optional path to a saved CanonicalCampaignArtifact JSON."
    )
    n_cohorts_completed: int | None = Field(
        default=None,
        ge=0,
        description="Completed cohorts (required unless artifact_path is provided).",
    )
    n_designs_evaluated: int | None = Field(
        default=None,
        ge=0,
        description="Total designs evaluated (required unless artifact_path is provided).",
    )
    allow_prior_only: bool = Field(
        default=False,
        description="Explicitly opt into a prior-only recommendation when n_designs_evaluated == 0.",
    )
    n_confirmed_pass: int = Field(
        default=0, ge=0, description="Designs passing all gates with >= min_confirm_draws."
    )
    n_under_measured_pass_or_near: int = Field(
        default=0, ge=0, description="Under-measured passers or near-misses needing confirmation."
    )
    n_repairable_packing_or_dev: int = Field(
        default=0, ge=0, description="On-epitope designs failing localized packing/SAP."
    )
    n_cross_family_verified: int = Field(
        default=0,
        ge=0,
        description="Confirmed designs verified by >= 2 independent predictor families.",
    )
    confirmed_hit_probs: list[float] = Field(
        default_factory=list, description="Per-confirmed-design hit probabilities in [0, 1]."
    )
    spec_satisfiable: bool = Field(
        default=True, description="Whether pre-flight audit_design_spec passed."
    )
    dominant_failure_cause: str | None = Field(
        default=None, description="Dominant cohort failure pillar if known."
    )
    dominant_failure_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of cohort affected by dominant cause (None = infer from artifact, or 0.0 in manual mode).",
    )
    consecutive_zero_yield_cohorts: int = Field(
        default=0, ge=0, description="Trailing zero-yield cohort streak."
    )
    remaining_budget_usd: float = Field(
        default=1000.0, ge=0.0, description="Remaining compute budget (USD)."
    )
    target_portfolio_hit_prob: float = Field(
        default=0.85, gt=0.0, le=1.0, description="Target portfolio P(>=1 hit)."
    )
    target_min_confirmed: int = Field(
        default=3, ge=1, description="Target minimum number of confirmed designs."
    )
    cross_family_required: bool = Field(
        default=True,
        description="Require >= 2 independent predictor families before wet-lab handoff.",
    )


class AttributeCohortFailuresInput(_StrictToolInput):
    artifact_path: str = Field(description="Path to a saved CanonicalCampaignArtifact JSON.")
    min_confirm_draws: int = Field(
        default=5, ge=1, description="Minimum confirmation draws required per candidate."
    )


class CheckBenchPowerInput(_StrictToolInput):
    bench_name: str = Field(default="calibration_bench", description="Benchmark identifier.")
    n_controls: int = Field(ge=1, description="Number of positive controls in benchmark.")
    n_decoys: int = Field(ge=1, description="Number of negative decoys in benchmark.")
    n_unique_control_parents: int | None = Field(
        default=None, ge=1, description="Optional unique positive parent structures."
    )
    n_unique_decoy_parents: int | None = Field(
        default=None, ge=1, description="Optional unique decoy parent structures."
    )
    target_auc: float = Field(default=0.75, gt=0.5, lt=1.0, description="Target ROC-AUC to power.")
    max_detectable_auc: float = Field(
        default=0.92,
        gt=0.5,
        le=1.0,
        description="Maximum allowable min_detectable_auc for certification.",
    )
    min_samples_per_class: int = Field(
        default=5, ge=1, description="Minimum sample count per class."
    )
    min_unique_parents: int | None = Field(
        default=None, ge=1, description="Optional minimum unique parent lineages required."
    )


class ExportCampaignDossierInput(_StrictToolInput):
    artifact_path: str = Field(description="Path to a saved CanonicalCampaignArtifact JSON.")
    out_dir: str = Field(
        description="Destination directory for dossier.html, dossier.md, and dossier.json."
    )
    top_k: int = Field(default=10, ge=1, le=100, description="Max shortlist candidates to feature.")
    remaining_budget_usd: float = Field(
        default=1000.0, ge=0.0, description="Remaining budget for strategic next-action section."
    )
    title: str | None = Field(default=None, description="Optional custom dossier title.")


class ProofCarryingAuditInput(_StrictToolInput):
    pose_id: str | None = Field(
        default=None,
        description="Optional target pose handle for glycan-cone & spherical-separation certification.",
    )
    complex_pose_id: str | None = Field(
        default=None,
        description="Optional complex pose handle for binder-vs-glycan-cone clash verification.",
    )
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (e.g. 'C_AB' or 'E_I'); parsed as alternative to target_chains/binder_chains.",
    )
    target_chains: list[str] | None = Field(default=None, description="Target chain IDs.")
    binder_chains: list[str] | None = Field(
        default=None, description="Binder chain IDs (required when complex_pose_id is set)."
    )
    required_epitope: list[str] = Field(
        default_factory=list, description="Required epitope residue labels/ranges."
    )
    forbidden_patches: list[str] = Field(
        default_factory=list, description="Soft forbidden patch labels/ranges."
    )
    hard_forbidden: list[str] = Field(
        default_factory=list,
        description="Hard-forbidden residues (strict precedence over required).",
    )
    auto_shield_glycans: bool = Field(
        default=True, description="Auto-compute directional GlycoSHIELD cones and reachability."
    )
    glycan_constraint_mode: Literal["volumetric_reachability", "contact_prohibition"] = Field(
        default="volumetric_reachability",
        description=(
            "How glycan cones are enforced: 'volumetric_reachability' (recommended default; checks 6 A "
            "Fibonacci-sphere reachability + post-fold binder-vs-cone clash without double-inflating "
            "the 16 A cone by a second 10 A min_sep_A halo) or 'contact_prohibition' (legacy blanket hard_forbidden)."
        ),
    )
    explicit_glycan_sites: list[str] = Field(
        default_factory=list, description="Optional explicit glycosylated residue labels."
    )
    n_observed_negatives: int | None = Field(
        default=None,
        ge=1,
        description="Observed calibration negatives for n*=59 / BH=100 sample-complexity audit.",
    )
    n_designs: int | None = Field(
        default=None, ge=1, description="Cohort size N for simultaneous-FWER draw audit."
    )
    sigma_w: float | None = Field(
        default=None, gt=0.0, description="Per-draw measurement noise std."
    )
    threshold_margin: float | None = Field(
        default=None, gt=0.0, description="Distance between candidate mean and threshold."
    )
    observed_draws: int | None = Field(
        default=None, ge=1, description="Observed independent confirmation draws per design."
    )
    prevalence_pi: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Positive class prevalence pi for separability ceiling.",
    )
    tv_distance: float | None = Field(
        default=None, ge=0.0, le=1.0, description="True total-variation separation TV(P, Q)."
    )
    observed_roc_auc: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Observed ROC-AUC for synthetic-decoy optimism check.",
    )
    p_hit: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Marginal per-design hit probability for portfolio saturation bound.",
    )
    portfolio_correlation_rho: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Pairwise failure correlation rho in [0, 1]."
    )
    portfolio_k: int | None = Field(default=None, ge=1, description="Wet-lab synthesis budget k.")
    target_hit_prob: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Target P(>= 1 hit) for portfolio impossibility check.",
    )
    proxy_error_std: float | None = Field(
        default=None, ge=0.0, description="Proxy-vs-true error std for Goodhart drift ceiling."
    )
    selection_fraction: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Top-alpha selection fraction (e.g. 0.01 for top 1%).",
    )
    n_proxies: int = Field(default=1, ge=1, description="Number of averaged proxy scores.")
    proxy_correlation: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Pairwise error correlation among proxy scores."
    )
    max_tolerable_drift: float | None = Field(
        default=None, gt=0.0, description="Optional max tolerable Goodhart drift."
    )
    single_site_kd_ratio: float | None = Field(
        default=None,
        gt=1.0,
        description="Single-site K_D(off)/K_D(on) ratio for Hopfield valency barrier.",
    )
    theta_on: float = Field(
        default=0.90, gt=0.0, lt=1.0, description="Required on-target occupancy."
    )
    theta_off: float = Field(
        default=0.01, gt=0.0, lt=1.0, description="Maximum tolerated off-target occupancy."
    )
    current_valency: int = Field(default=1, ge=1, description="Current binder valency n.")
    nonequilibrium_affinity_kbt: float | None = Field(
        default=None, ge=0.0, description="Optional driving chemical affinity F (in k_B T)."
    )
    geometry_source: Literal["raw", "relaxed"] | None = Field(
        default=None,
        description="Coordinate state ('raw' vs 'relaxed') for unrelaxed-clash guardrail.",
    )
    raw_clashscore: float | None = Field(
        default=None, ge=0.0, description="Observed clashscore on raw coordinates."
    )
    raw_dg_separated: float | None = Field(
        default=None, description="Observed dG_separated on raw coordinates."
    )
    target_mean_plddt: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Target chain mean pLDDT (0-1 or 0-100) for fold-collapse guardrail.",
    )
    binder_length_range: tuple[int, int] | None = Field(
        default=None,
        description="Optional (min_len, max_len) binder length window to audit against generative attractors (e.g. 73-76 aa ubiquitin).",
    )
    single_draw_icc: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Single-draw ICC(1,1) for Spearman-Brown replicate & R^2 attenuation certification.",
    )
    observed_replicates: int | None = Field(
        default=None, ge=1, description="Observed replicates per design for ICC certification."
    )
    e_values: list[float] | None = Field(
        default=None, description="Sequential e-values for Ville anytime-valid optional stopping."
    )
    epistasis_fitness_values: list[float] | None = Field(
        default=None,
        description="Combinatorial fitness vector of length 2^L for Walsh-Hadamard sign-epistasis audit.",
    )
    variant_scores: list[float] | None = Field(
        default=None,
        description="Per-variant/serotype potency scores for Log-Sum-Exp broad-spectrum minimax certification.",
    )
    min_breadth_floor: float | None = Field(
        default=None, description="Minimum acceptable broad-spectrum LSE potency floor."
    )
    conformal_weights: list[float] | None = Field(
        default=None,
        description="Covariate-shift importance weights for Kish-ESS conformal triviality audit.",
    )
    consensus_member_probs: list[float] | None = Field(
        default=None,
        description="Calibrated member probabilities for Chernoff consensus disagreement audit.",
    )
    pareto_front_2d: list[tuple[float, float]] | None = Field(
        default=None,
        description="2D minimization Pareto front to check linear-scalarization blindness.",
    )
    min_families_exercised: int = Field(
        default=2,
        ge=1,
        le=68,
        description=(
            "Minimum distinct Lean-4 theorem families required before reporting certified=True "
            "and causal_stratum='ready_to_advance' (default 2 to prevent single-axis sign-off)."
        ),
    )


class CheckGlycanShieldInput(_StrictToolInput):
    pose_id: str = Field(description="Target or complex pose handle in workspace.")
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (alternative to target_chains/binder_chains).",
    )
    target_chains: list[str] | None = Field(
        default=None, description="Target chain IDs (default: all chains)."
    )
    binder_chains: list[str] | None = Field(
        default=None,
        description="Optional binder chain IDs to check 3D binder penetration into target glycan cones.",
    )
    explicit_sites: list[str] = Field(
        default_factory=list,
        description="Optional explicit glycosylated residue labels (e.g. ['A:120']).",
    )
    core_radius_A: float = Field(
        default=10.0,
        gt=0.0,
        le=30.0,
        description="Proximal glycan core sphere radius around Asn ND2 (A).",
    )
    cone_length_A: float = Field(
        default=16.0, gt=0.0, le=40.0, description="Outward glycan cone length along CG->ND2 (A)."
    )
    cone_half_angle_deg: float = Field(
        default=55.0, gt=1.0, lt=89.0, description="Forward glycan cone half-angle (degrees)."
    )
    strict_asn_atoms: bool = Field(
        default=False,
        description="Mark glycan sites missing physical Asn CG/ND2 atoms as 'indeterminate' instead of falling back.",
    )
    sweep_radii_A: list[float] | None = Field(
        default=None,
        description="Optional list of core radii (e.g. [5.0, 7.0, 10.0]) for multi-radius clash sensitivity sweep (requires binder_chains).",
    )


class CertifyFwerDrawsInput(_StrictToolInput):
    n_designs: int = Field(
        ge=1, le=1_000_000_000, description="Number of candidates N screened simultaneously."
    )
    sigma: float = Field(gt=0.0, description="Within-design per-draw noise standard deviation.")
    margin: float = Field(gt=0.0, description="Distance |mean - threshold| to certify.")
    delta: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Target simultaneous family-wise error rate delta.",
    )
    observed_draws: int | None = Field(
        default=None, ge=1, description="Optional observed draws per design to certify or refuse."
    )


class CertifySelectivityBarrierInput(_StrictToolInput):
    single_site_kd_ratio: float = Field(
        gt=1.0, description="Single-site affinity selectivity ratio K_D(off) / K_D(on) > 1."
    )
    theta_on: float = Field(
        default=0.90, gt=0.0, lt=1.0, description="Required on-target occupancy."
    )
    theta_off: float = Field(
        default=0.01, gt=0.0, lt=1.0, description="Maximum tolerated off-target occupancy."
    )
    current_valency: int = Field(
        default=1, ge=1, description="Current binder valency n (1 = monovalent)."
    )
    nonequilibrium_affinity_kbt: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional driving chemical affinity F (in k_B T) for kinetic proofreading ceiling.",
    )


class CertifyGoodhartAndShiftInput(_StrictToolInput):
    proxy_error_std: float = Field(
        ge=0.0, description="Proxy-vs-true error standard deviation sigma_eps."
    )
    selection_fraction: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Top-alpha selection fraction (e.g. 0.01 for top 1%).",
    )
    p_base: list[float] | None = Field(
        default=None, description="Optional discrete baseline distribution p."
    )
    q_selected: list[float] | None = Field(
        default=None, description="Optional discrete selected distribution q."
    )
    n_proxies: int = Field(default=1, ge=1, description="Number of averaged proxies k.")
    proxy_correlation: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Pairwise proxy error correlation rho."
    )
    max_tolerable_drift: float | None = Field(
        default=None, gt=0.0, description="Optional max tolerable Goodhart drift."
    )
    p_source: list[float] | None = Field(
        default=None,
        description="Optional source-domain distribution P for covariate-shift ESS/anchoring.",
    )
    q_target: list[float] | None = Field(
        default=None, description="Optional target-domain distribution Q."
    )
    n_source_samples: int = Field(
        default=100, ge=1, description="Source sample count n for optimal clipped IW M*(n)."
    )
    anchor_lambda: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Optional target-domain anchor mixture fraction lambda.",
    )


class CheckEpitopeReachabilityInput(_StrictToolInput):
    pose_id: str = Field(description="Target antigen pose handle in workspace.")
    required_epitope: list[str] = Field(
        min_length=1, description="Required epitope residue labels/ranges (e.g. ['A:20-30'])."
    )
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (uses first partner as target_chains).",
    )
    target_chains: list[str] | None = Field(default=None, description="Optional target chain IDs.")
    explicit_glycan_sites: list[str] = Field(
        default_factory=list, description="Optional explicit N-glycan residue labels."
    )
    contact_shell_A: float = Field(
        default=6.0, gt=1.0, le=20.0, description="Fibonacci-sphere approach shell radius (A)."
    )
    n_directions: int = Field(
        default=64,
        ge=8,
        le=512,
        description="Number of Fibonacci-sphere approach directions per residue.",
    )


class ReconcileChainNumberingInput(_StrictToolInput):
    reference_pose_id: str = Field(
        description="Full-length reference target pose handle (e.g. AlphaFold/UniProt numbering)."
    )
    query_pose_id: str = Field(
        description="Cropped/renumbered complex pose handle (e.g. Boltz-2 prediction)."
    )
    ref_chain: str | None = Field(default=None, description="Optional reference chain ID.")
    query_chain: str | None = Field(default=None, description="Optional query chain ID.")
    labels_to_map: list[str] = Field(
        default_factory=list, description="Reference residue labels to remap onto query numbering."
    )


class CertifyAnytimeSequentialInput(_StrictToolInput):
    cohort_pass_counts: list[tuple[int, int]] | None = Field(
        default=None,
        description="Sequential [(n_pass, n_total), ...] cohort outcomes for anytime-valid binomial e-process.",
    )
    null_rate: float = Field(
        default=0.02, gt=0.0, lt=1.0, description="Null hit rate H0: p <= null_rate."
    )
    alt_rate: float = Field(
        default=0.10,
        gt=0.0,
        lt=1.0,
        description="Alternative hit rate H1: p = alt_rate > null_rate.",
    )
    alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Anytime-valid Type-I error level alpha (Ville threshold 1/alpha).",
    )
    single_draw_icc: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional single-draw ICC(1,1) for exact Spearman-Brown replicate planning.",
    )
    target_reliability: float = Field(
        default=0.90, gt=0.0, lt=1.0, description="Target Spearman-Brown reliability."
    )
    observed_replicates: int | None = Field(
        default=None, ge=1, description="Optional observed replicate count."
    )


class CertifyEpistasisAndResistanceInput(_StrictToolInput):
    epistasis_fitness_values: list[float] | None = Field(
        default=None,
        description="Combinatorial fitness vector of length 2^L (WT, singles, doubles...) for Walsh-Hadamard epistasis audit.",
    )
    max_epistatic_fraction: float = Field(
        default=0.25, ge=0.0, le=1.0, description="Maximum acceptable epistatic variance fraction."
    )
    variant_scores: list[float] | None = Field(
        default=None,
        description="Potency/affinity scores across serotypes, isoforms, or escape mutants.",
    )
    minimax_beta: float = Field(
        default=2.0,
        gt=0.0,
        description="Inverse temperature beta for broad-spectrum LSE minimax sandwich.",
    )
    min_breadth_floor: float | None = Field(
        default=None, description="Optional minimum acceptable broad-spectrum LSE potency."
    )
    n_pop: int | None = Field(
        default=None,
        ge=1,
        le=10**12,
        description="Optional pathogen population size for cross-resistance escape audit.",
    )
    n_drugs: int | None = Field(
        default=None, ge=1, le=1000, description="Number of orthogonal drugs/binders in cocktail."
    )
    mutation_rate: float | None = Field(
        default=None, gt=0.0, lt=1.0, description="Per-target escape mutation probability mu."
    )
    cross_resistance_rho: float | None = Field(
        default=None, gt=0.0, le=1.0, description="Cross-resistance probability rho."
    )


class DiscoverEpitopesInput(_StrictToolInput):
    pose_id: str = Field(description="Target antigen/receptor pose handle in workspace.")
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (uses first partner as target_chains).",
    )
    target_chains: list[str] | None = Field(
        default=None, description="Optional target chain IDs (default: all chains)."
    )
    hard_forbidden: list[str] = Field(
        default_factory=list,
        description="Hard-forbidden residue labels/ranges (catalytic/autoimmune/off-target).",
    )
    explicit_glycan_sites: list[str] = Field(
        default_factory=list, description="Optional explicit N-glycan residue labels."
    )
    min_rsa: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum relative solvent accessibility (Tien-2013 RSA).",
    )
    min_sep_A: float = Field(
        default=10.0,
        gt=0.0,
        le=30.0,
        description="Minimum 3D heavy-atom separation from hard_forbidden (A).",
    )
    patch_size: int = Field(
        default=8,
        ge=3,
        le=30,
        description="Number of target residues per discovered epitope patch.",
    )
    max_paratope_span_A: float = Field(
        default=26.0, gt=5.0, le=60.0, description="Maximum CA-CA diameter of each patch (A)."
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of non-overlapping top-ranked epitopes to return.",
    )
    n_directions: int = Field(
        default=32,
        ge=8,
        le=256,
        description="Fibonacci-sphere directions per residue for 6 A reachability.",
    )


class PlanDesignCampaignInput(_StrictToolInput):
    pose_id: str = Field(description="Target antigen/receptor pose handle in workspace.")
    target_id: str | None = Field(default=None, description="Optional human-readable target name.")
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (uses first partner as target_chains).",
    )
    required_epitope: list[str] = Field(
        default_factory=list,
        description="Optional required epitope labels/ranges (auto-discovered if omitted).",
    )
    forbidden_patches: list[str] = Field(
        default_factory=list, description="Optional soft forbidden patch labels/ranges."
    )
    hard_forbidden: list[str] = Field(
        default_factory=list, description="Optional hard-forbidden residue labels/ranges."
    )
    explicit_glycan_sites: list[str] = Field(
        default_factory=list, description="Optional explicit N-glycan residue labels."
    )
    target_chains: list[str] | None = Field(default=None, description="Optional target chain IDs.")
    n_designs: int = Field(default=48, ge=1, description="Number of candidate designs N to screen.")
    sigma_w: float = Field(
        default=0.063, gt=0.0, description="Within-design measurement noise std."
    )
    threshold: float = Field(default=0.70, description="Selection pass threshold.")
    margin: float = Field(default=0.03, gt=0.0, description="Target margin above/below threshold.")
    delta: float = Field(default=0.05, gt=0.0, lt=0.5, description="Simultaneous FWER level delta.")
    target_recall: float = Field(
        default=0.95, gt=0.0, lt=1.0, description="Minimum true-positive recall across schedule."
    )
    single_draw_icc: float | None = Field(
        default=None, ge=-1.0, le=1.0, description="Optional single-draw ICC(1,1) reliability."
    )
    modality: Literal["miniprotein", "vhh_nanobody"] = Field(
        default="miniprotein",
        description="Binder modality ('miniprotein' -> 50..64 aa or 'vhh_nanobody' -> 112..130 aa, both avoiding 73..76 aa ubiquitin attractor).",
    )
    cost_per_eval_usd: float | None = Field(
        default=None, ge=0.0, description="Optional USD cost per structure-prediction evaluation."
    )


class OptimizeDrawScheduleInput(_StrictToolInput):
    n_designs: int = Field(ge=1, description="Number of candidate designs N to screen.")
    sigma_w: float = Field(gt=0.0, description="Within-design per-draw noise std.")
    threshold: float = Field(description="Selection pass threshold.")
    margin: float = Field(gt=0.0, description="True-positive margin above/below threshold.")
    delta: float = Field(default=0.05, gt=0.0, lt=0.5, description="Simultaneous FWER level delta.")
    target_recall: float = Field(
        default=0.95, gt=0.0, lt=1.0, description="Minimum true-positive recall."
    )
    single_draw_icc: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional single-draw ICC(1,1) for Spearman-Brown replicate floor.",
    )
    target_reliability: float = Field(
        default=0.90, gt=0.0, lt=1.0, description="Target Spearman-Brown reliability."
    )
    higher_is_better: bool = Field(
        default=True, description="True if higher score is better (e.g. ipSAE/ipTM)."
    )
    cost_per_eval_usd: float | None = Field(
        default=None, ge=0.0, description="Optional USD cost per evaluation."
    )
    selection_fraction: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
        description="Top-alpha selection fraction for Goodhart drift check.",
    )


class CheckSiteClearanceInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle in workspace.")
    interface: str | None = Field(
        default=None,
        description="Optional '<target_chains>_<binder_chains>' interface spec (alternative to target_chains + binder_chains).",
    )
    target_chains: list[str] | None = Field(
        default=None, description="Target chain IDs (or supply `interface`)."
    )
    binder_chains: list[str] | None = Field(
        default=None, description="Binder chain IDs (or supply `interface`)."
    )
    site_residues: list[str] = Field(
        default_factory=list,
        description=(
            "Optional target site/epitope residue labels/ranges in 'Chain:ResNum' format "
            "(e.g. ['A:30', 'A:35-42']; default: all target chains)."
        ),
    )
    forbidden_residues: list[str] = Field(
        default_factory=list,
        description=(
            "Optional forbidden/protected residue labels/ranges in 'Chain:ResNum' format "
            "(e.g. ['A:57', 'A:102']) to check for heavy-atom contacts."
        ),
    )
    vdw_tolerance_A: float = Field(
        default=0.40,
        ge=0.0,
        le=2.0,
        description="Allowed Bondi VDW interpenetration (A; MolProbity 0.40 A keeps H-bonds clear).",
    )
    hard_overlap_A: float = Field(
        default=2.20,
        gt=0.1,
        le=4.0,
        description="Hard heavy-atom distance floor (A) for physically_impossible overlaps.",
    )
    contact_cutoff_A: float = Field(
        default=4.50,
        gt=0.5,
        le=12.0,
        description="Heavy-atom contact cutoff (A) for forbidden_residues.",
    )
    geometry_source: Literal["raw", "relaxed", "crystal"] = Field(
        default="raw",
        description="Coordinate provenance ('raw', 'relaxed', or 'crystal') for raw-geometry clash guardrails.",
    )


class AnalyzeIccVarianceInput(_StrictToolInput):
    cohort: dict[str, dict[str, list[float]] | list[float]] = Field(
        description=(
            "Either nested {design_id: {seed_id: [draws...]}} (for between-seed vs within-seed ICC(1) "
            "AND cohort single_draw_icc) or flat {design_id: [draws...]} (for between-design cohort ICC)."
        )
    )
    primary_floor: float | None = Field(
        default=None, description="Optional primary metric pass floor for convergence rate."
    )
    secondary_draws: dict[str, dict[str, list[float]]] | None = Field(
        default=None,
        description="Optional aligned secondary metric draws per design (e.g. epitope_recall).",
    )
    secondary_floors: dict[str, float] | None = Field(
        default=None, description="Optional minimum pass floors for secondary_draws metrics."
    )
    higher_is_better: bool = Field(
        default=True, description="True if higher primary metric is better."
    )
    alpha: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Confidence interval alpha (default 0.05 -> 95% CI).",
    )
    target_reliability: float = Field(
        default=0.90, gt=0.0, lt=1.0, description="Target Spearman-Brown reliability."
    )


class SubsetCandidateInput(_StrictToolInput):
    candidate_id: str = Field(description="Unique candidate design identifier.")
    chains: dict[str, str] = Field(
        description="Chain ID -> amino-acid sequence map for co-folding."
    )
    interface: str = Field(description="Interface split spec (e.g. 'A_B').")
    stage1_draws: list[float] = Field(
        default_factory=list, description="Stage-1 score draws already collected."
    )
    stage1_seeds: list[int] = Field(
        default_factory=list, description="Stage-1 random seeds already used."
    )
    target_id: str | None = Field(
        default=None, description="Optional target identifier for per-target stratification."
    )


class PlanConfirmationSubsetInput(_StrictToolInput):
    candidates: list[SubsetCandidateInput] = Field(
        min_length=1, description="Stage-1 candidate pool."
    )
    target_threshold: float = Field(description="Target pass threshold (e.g. 0.70 ipSAE).")
    sigma_w: float | None = Field(
        default=None,
        ge=0.0,
        description="Within-design noise std (auto-estimated from Stage-1 draws if omitted).",
    )
    stage2_total_draws: int = Field(
        default=8, ge=2, description="Target cumulative draws per selected candidate."
    )
    selection_mode: Literal["provisional_and_borderline", "top_k", "explicit_subset"] = Field(
        default="provisional_and_borderline",
        description="Selection strategy: Winner's-Curse provisional/borderline, top_k, or explicit_subset.",
    )
    include_ids: list[str] = Field(
        default_factory=list,
        description="Explicit candidate IDs to fold (required for explicit_subset).",
    )
    exclude_ids: list[str] = Field(
        default_factory=list, description="Candidate IDs to exclude from Stage-2 folding."
    )
    max_candidates: int | None = Field(
        default=None, ge=1, description="Optional global cap on selected candidates."
    )
    max_per_target: int | None = Field(
        default=None, ge=1, description="Optional per-target cap on selected candidates."
    )
    top_k: int | None = Field(
        default=None, ge=1, description="Number of top candidates for selection_mode='top_k'."
    )
    higher_is_better: bool = Field(default=True, description="True if higher score is better.")
    manifest_output_path: str | None = Field(
        default=None, description="Optional path to write portable Stage-2 JSON manifest."
    )


class ProjectBackboneKinematicsInput(_StrictToolInput):
    pose_id: str = Field(
        description="Pose handle in workspace to project via zero-parameter SE(3) POCS kinematics."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional workspace handle name for projected pose."
    )
    n_iters: int = Field(
        default=12, ge=1, le=64, description="Number of POCS/SHAKE-RATTLE projection iterations."
    )
    ca_bond_A: float = Field(
        default=3.804, gt=1.0, le=6.0, description="Target intra-chain CA-CA bond length (A)."
    )
    steric_min_A: float = Field(
        default=3.70, gt=1.0, le=6.0, description="Minimum non-adjacent CA-CA steric clearance (A)."
    )


class RunDomainOracleInput(_StrictToolInput):
    oracle_id: Literal[
        "backbone_kinematics",
        "site_clearance",
        "interface_quality",
        "glycan_reachability",
        "designability_preflight",
        "icc_reliability",
        "generator_vs_selector",
        "bindcraft_filters",
        "clinical_pk_window",
        "boltzmann_ensemble",
        "orthogonal_selector",
        "preregistered_comparison",
        "manuscript_claim_audit",
    ] = Field(description="Registered Demotic domain oracle ID.")
    pose_id: str | None = Field(
        default=None, description="Optional workspace pose handle for structure-based oracles."
    )
    config: dict[str, Any] = Field(
        default_factory=dict, description="Oracle-specific configuration dictionary."
    )
    sealed_holdout: bool = Field(
        default=False, description="Mark evaluation as sealed holdout in the ARAH evidence bundle."
    )
    seed: int = Field(default=42, description="Deterministic replay seed.")
    claim_id: str | None = Field(
        default=None,
        description="Optional ARAH claim_id to also emit a bind_artifact_claim bridge payload.",
    )
    claim_statement: str | None = Field(default=None, description="Optional ARAH claim statement.")
    claim_field_path: str | None = Field(
        default=None,
        description="Dotted path inside oracle canonical payload (e.g. 'metrics.bond_rmsd_A').",
    )


class ProbeInterfaceCounterfactualsInput(_StrictToolInput):
    pose_id: str = Field(description="Complex pose handle in workspace.")
    interface: str = Field(description="Interface split spec (e.g. 'E_I' or 'HL_A').")
    contact_cutoff_A: float = Field(
        default=4.5, gt=1.0, le=10.0, description="Heavy-atom cross-chain contact cutoff (A)."
    )
    top_k: int = Field(
        default=8, ge=1, le=30, description="Number of top causal hotspot/defect levers to return."
    )
    n_controls: int = Field(
        default=4, ge=0, le=20, description="Number of matched non-interface surface controls."
    )
    ph: float = Field(
        default=7.4,
        ge=1.0,
        le=14.0,
        description="Physiological pH for sidechain charge evaluation.",
    )


class CertifyGeneratorVsSelectorInput(_StrictToolInput):
    mean_oracle_quality: float = Field(
        ge=0.0, le=1.0, description="Mean Best-of-K oracle ceiling quality in [0, 1]."
    )
    mean_selected_quality: float = Field(
        ge=0.0, le=1.0, description="Mean selector-chosen quality in [0, 1]."
    )
    mean_random_quality: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional mean random-draw quality."
    )
    per_sample_hit_prob: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Optional per-sample success probability p for Best-of-K sample wall.",
    )
    k_samples: int | None = Field(default=None, ge=1, description="Optional sample budget K.")
    scorer_error_eps: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional uniform scorer error bound eps for 2*eps top-1 margin.",
    )
    unit_roundoff: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional floating-point unit roundoff u (e.g. 2^-8 for BF16) to also certify PrecisionDrift.lean.",
    )
    n_ops: int = Field(
        default=1, ge=1, description="Number of sequential operations for Higham gamma_K."
    )
    proposed_update_abs: float | None = Field(
        default=None, ge=0.0, description="Optional update magnitude to check sub-ULP stagnation."
    )
    gdt_fractions: tuple[float, float, float, float] | None = Field(
        default=None,
        description="Optional (f1, f2, f4, f8) GDT cutoff fractions to certify StructMetric.lean.",
    )
    d0_A: float | None = Field(
        default=None,
        gt=0.0,
        description="TM-score length scale d0 (A) when gdt_fractions is provided.",
    )
    observed_tm: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional observed TM-score for layer-cake sandwich check.",
    )
    observed_rmsd_A: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional observed RMSD (A) for 85/256 Markov floor check.",
    )


class GetCapabilityManifestInput(_StrictToolInput):
    detail: Literal["summary", "full"] = Field(
        default="summary",
        description=(
            "Manifest verbosity: 'summary' (default, compact counts/IDs + invariant full manifest SHA-256) "
            "or 'full' (inline all theorem/oracle/donor metadata entries)."
        ),
    )
    include_tool_schemas: bool = Field(
        default=False,
        description="Include full JSON input schemas for all registered tools (False keeps payload compact for LLMs).",
    )


class RefineStructurePortfolioInput(_StrictToolInput):
    pose_id: str = Field(
        description="Workspace pose handle to refine via zero-training deterministic physics portfolio."
    )
    output_pose_id: str | None = Field(
        default=None, description="Optional handle name for selected best feasible pose."
    )
    arms: list[PortfolioArmName] = Field(
        default=["raw", "pocs", "pack", "pocs_pack"],
        description="Deterministic refinement arms to evaluate.",
    )
    include_openmm: bool = Field(
        default=False,
        description="Also include AMBER ff14SB/GBn2 heavy-atom restrained OpenMM minimization.",
    )
    max_bond_rmsd_A: float = Field(
        default=0.10, gt=0.0, le=2.0, description="Hard G4 CA bond RMSD feasibility ceiling (A)."
    )
    max_severe_clashes: int = Field(
        default=1, ge=0, description="Hard G4 severe clash count (>= 1.0 A overlap) ceiling."
    )
    pocs_iters: int = Field(default=16, ge=1, le=64, description="SE(3) POCS iterations.")
    pack_trajectories: int = Field(
        default=32, ge=4, le=256, description="Rotamer packing trajectories."
    )


class EvaluateLigandPoseBustersInput(_StrictToolInput):
    smiles: str = Field(
        description="Ligand SMILES string for RDKit graph automorphism & PoseBusters chemical checks."
    )
    pred_lig_coords: list[list[float]] = Field(
        description="Predicted ligand heavy-atom coordinates [N, 3] (A)."
    )
    ref_lig_coords: list[list[float]] = Field(
        description="Reference native ligand heavy-atom coordinates [N, 3] (A)."
    )
    pred_prot_ca: list[list[float]] = Field(
        description="Predicted receptor CA coordinates [M, 3] (A)."
    )
    ref_prot_ca: list[list[float]] = Field(
        description="Reference receptor CA coordinates [M, 3] (A)."
    )
    pocket_cutoff_A: float = Field(
        default=10.0,
        gt=2.0,
        le=25.0,
        description="Binding-pocket alignment radius around native ligand (A).",
    )
    rmsd_success_threshold_A: float = Field(
        default=2.0, gt=0.1, le=10.0, description="PoseBusters pose-accuracy RMSD threshold (A)."
    )


class EvaluateNucleicAcidInput(_StrictToolInput):
    pred_c1p: list[list[float]] = Field(
        description="Predicted C1' nucleotide coordinates [L, 3] (A)."
    )
    ref_c1p: list[list[float]] = Field(
        description="Reference native C1' nucleotide coordinates [L, 3] (A)."
    )
    modality: Literal["rna", "dna"] = Field(
        default="rna", description="Nucleic acid modality ('rna' or 'dna')."
    )
    pred_partner_coords: list[list[float]] | None = Field(
        default=None, description="Optional predicted partner coordinates for contact recall."
    )
    ref_partner_coords: list[list[float]] | None = Field(
        default=None, description="Optional reference partner coordinates for contact recall."
    )


class ReweightBoltzmannEnsembleInput(_StrictToolInput):
    energies_kcal_mol: list[float] | None = Field(
        default=None, description="Pre-computed target physics energies (kcal/mol) for each state."
    )
    pose_ids: list[str] | None = Field(
        default=None,
        description="Optional list of workspace pose_ids to score with beta2016 when energies are omitted.",
    )
    log_proposal_densities: list[float] | None = Field(
        default=None,
        description="Optional log q(x_i) proposal densities from a Boltzmann generator / flow model.",
    )
    temperature_K: float = Field(
        default=300.0, gt=1.0, le=2000.0, description="Thermodynamic temperature (K)."
    )
    min_ess_fraction: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="Minimum Kish ESS / N fraction before flagging weight collapse.",
    )
    observables: dict[str, list[float]] | None = Field(
        default=None, description="Optional dict of observable arrays to Boltzmann-reweight."
    )


class ScreenHLAImmunogenicityInput(_StrictToolInput):
    pose_id: str | None = Field(
        default=None, description="Workspace pose handle (optional if sequence is provided)."
    )
    chain: str | None = Field(
        default=None, description="Optional chain ID when screening a workspace pose."
    )
    sequence: str | None = Field(
        default=None, description="1-letter amino acid sequence (>= 9 aa)."
    )
    alleles: list[str] | None = Field(
        default=None,
        description="Optional HLA allele whitelist (defaults to all 11 global supertypes).",
    )
    strong_threshold: float = Field(
        default=0.65, gt=0.0, lt=1.0, description="Strong presentation cutoff in (0, 1)."
    )
    protected_positions_1based: list[int] = Field(
        default_factory=list,
        description="1-based hotspot positions protected from de-immunization mutations.",
    )


class AnalyzeClinicalPKWindowInput(_StrictToolInput):
    dose_mg: float = Field(gt=0.0, description="Maintenance dose D (mg).")
    volume_L: float = Field(gt=0.0, description="Apparent volume of distribution V (L).")
    half_life_h: float = Field(gt=0.0, description="Elimination half-life t_{1/2} (hours).")
    dosing_interval_h: float = Field(gt=0.0, description="Dosing interval tau (hours).")
    c_eff_mg_L: float = Field(
        gt=0.0, description="Minimum effective trough concentration C_eff (mg/L)."
    )
    c_tox_mg_L: float = Field(
        gt=0.0, description="Maximum tolerated peak concentration C_tox (mg/L)."
    )
    use_loading_dose: bool = Field(
        default=False, description="Simulate exact day-1 loading dose D_L = D / (1 - r)."
    )


class EvaluateBindCraftFiltersInput(_StrictToolInput):
    pose_id: str | None = Field(default=None, description="Optional workspace complex pose handle.")
    interface: str | None = Field(
        default=None, description="Interface split (e.g. 'E_I') when pose_id is given."
    )
    metrics: dict[str, float] | None = Field(
        default=None,
        description="Optional pre-computed metrics dict (plddt, i_ptm, i_pae, dG_separated, sc_value, etc.).",
    )
    preset: BindCraftPresetName = Field(
        default="miniprotein_default", description="BindCraft-compatible preset profile."
    )
    pack_separated: bool = Field(
        default=False, description="Repack unbound partners inside InterfaceAnalyzer."
    )


class MintPublicationFigureInput(_StrictToolInput):
    data: dict[str, Any] = Field(description="Source numeric artifact dictionary to plot.")
    output_dir: str = Field(
        description="Directory path to write <figure_id>.svg, .png, and .mint.json."
    )
    figure_id: str = Field(description="Unique filename stem for the minted figure.")
    kind: FigureKind = Field(description="Figure chart type.")
    title: str = Field(description="Publication figure title.")
    subtitle: str = Field(
        default="Demotic Proof-Carrying Scientific Figure", description="Figure subtitle."
    )
    journal_style: JournalStyle = Field(
        default="nature_single", description="Journal column sizing preset."
    )
    caption_claims: dict[str, float] = Field(
        default_factory=dict,
        description="Numeric caption claims verified against source data before minting.",
    )


class VerifyMintedFigureInput(_StrictToolInput):
    sidecar_path: str = Field(
        description="Path to the <figure_id>.mint.json sidecar file to verify cryptographically."
    )


class CertifyFrontierBarrierInput(_StrictToolInput):
    family: Literal[
        "flow_matching",
        "pk_compartment",
        "kabsch_rigidity",
        "distance_geometry",
        "docking_funnel",
        "proper_calibration",
        "ensemble_diversity",
        "split_leakage",
        "multifidelity_surrogate",
        "diffusion_snr",
        "hessian_quantization",
    ] = Field(description="Frontier Lean-4 theorem family to certify.")
    params: dict[str, Any] = Field(description="Keyword arguments for the selected certifier.")


class RerankMultimodelCandidatesInput(_StrictToolInput):
    candidate_pose_ids: dict[str, str] = Field(
        description="Mapping of candidate_label -> workspace pose_id (>= 2 models)."
    )
    neural_confidences: dict[str, float] | None = Field(
        default=None, description="Optional neural confidence score per candidate_label."
    )
    source_models: dict[str, str] | None = Field(
        default=None,
        description="Optional generator family label per candidate_label (e.g. AF3, OpenDDE, Protenix).",
    )
    interface: str | None = Field(
        default=None, description="Optional complex interface split (e.g. 'E_I')."
    )
    physics_weight: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Weight on orthogonal all-atom physics vs neural confidence.",
    )
    use_openmm: bool = Field(
        default=False, description="Also include OpenMM AMBER/GBn2 per-residue energy."
    )


class EvaluatePreRegisteredComparisonInput(_StrictToolInput):
    panel_name: str = Field(
        default="sealed_panel", description="Pre-registered benchmark panel name."
    )
    case_ids: list[str] = Field(description="Exact ordered list of pre-registered case IDs.")
    required_condition: dict[str, Any] = Field(
        description="Required BenchmarkRunCondition dict (msa_mode, n_samples, n_recycles, metric_name, seed_policy)."
    )
    baseline_condition: dict[str, Any] = Field(description="Actual baseline run condition dict.")
    candidate_condition: dict[str, Any] = Field(description="Actual candidate run condition dict.")
    baseline_scores: dict[str, float] = Field(description="Mapping case_id -> baseline score.")
    candidate_scores: dict[str, float] = Field(description="Mapping case_id -> candidate score.")
    alpha: float = Field(
        default=0.05, gt=0.0, lt=1.0, description="Significance level for anytime-valid e-process."
    )
    min_meaningful_delta: float = Field(
        default=0.005, ge=0.0, description="Minimum meaningful paired gain required to claim a win."
    )
    prior_exposures: int = Field(
        default=0,
        ge=0,
        description="Number of prior queries to this panel (0 required for generalization claims).",
    )


class AnalyzeElectrostaticsInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose handle.")
    interface: str | None = Field(
        default=None, description="Optional complex interface split (e.g. 'E_I')."
    )
    ph: float = Field(default=7.4, ge=1.0, le=14.0, description="Solution pH.")
    ionic_strength_M: float = Field(
        default=0.15, gt=0.0, le=5.0, description="Ionic strength I (M)."
    )
    dielectric_eff: float = Field(
        default=16.0,
        gt=1.0,
        le=100.0,
        description="Effective interior/interface dielectric constant.",
    )
    polyelectrolyte_charge_spacing_A: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional charge spacing b (A) for Manning condensation check (e.g. 1.7 A for dsDNA).",
    )


class AnalyzeSpatialTMEInput(_StrictToolInput):
    cell_coords_um: list[list[float]] = Field(
        description="2D or 3D cell coordinates [N, 2] or [N, 3] in micrometers."
    )
    cell_types: list[str] = Field(
        description="Cell-type label per cell (e.g. 'tumor', 't_cell', 'vessel', 'stroma')."
    )
    modality: ModalityTransport = Field(
        default="miniprotein",
        description="Therapeutic modality for Krogh/Thiele binding-site barrier penetration.",
    )
    infiltration_radius_um: float = Field(
        default=35.0,
        gt=1.0,
        description="Immune infiltration proximity cutoff around tumor cells (um).",
    )
    oral_fa: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional oral absorbed fraction f_a."
    )
    oral_fg: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional gut availability f_g."
    )
    hepatic_eh: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional hepatic extraction ratio E_H."
    )


class AnalyzeConformationalEnsembleInput(_StrictToolInput):
    pose_ids: list[str] | None = Field(
        default=None,
        description="Optional list of >= 2 workspace pose_ids representing conformational frames.",
    )
    ca_frames: list[list[list[float]]] | None = Field(
        default=None, description="Optional raw CA coordinate frames [K, L, 3] if pose_ids omitted."
    )
    energies_kcal_mol: list[float] | None = Field(
        default=None,
        description="Optional energies per frame (kcal/mol) for joint Boltzmann + Sagawa-Ueda audit.",
    )
    cluster_cutoff_A: float = Field(
        default=2.0, gt=0.1, description="CA RMSD cutoff for conformational clustering (A)."
    )
    constrained_indices_0based: list[int] | None = Field(
        default=None,
        description="Optional 0-based fixed-motif residue indices to check Gibbs constraint adherence.",
    )


class AuditManuscriptClaimsInput(_StrictToolInput):
    report_text: str | None = Field(
        default=None,
        description="Markdown/plain-text report or abstract with key=value numeric claims.",
    )
    explicit_claims: dict[str, float] | None = Field(
        default=None, description="Optional explicit dict of claim_key -> claimed_value."
    )
    artifacts: dict[str, Any] = Field(
        default_factory=dict,
        description="Mapping of sealed Demotic/mintfig JSON payloads to audit claims against.",
    )
    rel_tol: float = Field(default=1e-2, ge=0.0, description="Relative numeric tolerance.")


class CertifyBiophysicsBarrierInput(_StrictToolInput):
    family: Literal[
        "pocs_projection",
        "symplectic_md",
        "glycan_shield_lean",
        "enzyme_bioavailability",
        "msa_covariation",
        "loop_entropy",
        "debye_huckel",
        "turing_fisher",
    ] = Field(description="Extended biophysics/physics Lean-4 theorem family.")
    params: dict[str, Any] = Field(description="Keyword arguments for the selected certifier.")


class CertifyMetrologyBarrierInput(_StrictToolInput):
    family: Literal[
        "noise_scaling",
        "crn_variance",
        "anytime_lockstep",
        "shrinkage_estimation",
        "minimax_indistinguishability",
        "markov_mixing",
        "info_thermo",
        "contrastive_and_quantum",
    ] = Field(description="Extended metrology/ML/info-thermo Lean-4 theorem family.")
    params: dict[str, Any] = Field(description="Keyword arguments for the selected certifier.")


class DiagnoseScalingAndMSAInput(_StrictToolInput):
    n_samples: int = Field(ge=2, description="Training/dev sample count N.")
    noise_sigma_sq: float = Field(
        gt=0.0, description="Per-case irreducible target noise variance sigma^2."
    )
    df_small: float = Field(
        ge=0.0, description="Effective parameter count / DoF of smaller baseline head."
    )
    df_large: float = Field(
        gt=0.0, description="Effective parameter count / DoF of proposed wider head."
    )
    observed_gain: float | None = Field(
        default=None, description="Optional observed validation gain of the wider head."
    )
    msa_cluster_sizes: list[float] | None = Field(
        default=None,
        description="Optional MSA sequence cluster sizes m_i >= 1 to certify effective depth N_eff.",
    )
    n_features_p: int | None = Field(
        default=None,
        ge=1,
        description="Optional feature dimension p for Marchenko-Pastur conditioning check.",
    )


class OpenBoxAutopilotBriefInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose handle to inspect and route.")
    interface: str | None = Field(
        default=None, description="Optional complex interface split (e.g. 'E_I')."
    )
    preset: BindCraftPresetName = Field(
        default="miniprotein_default",
        description="BindCraft filter profile when interface is supplied.",
    )
    ph: float = Field(
        default=7.4, ge=1.0, le=14.0, description="Solution pH for electrostatics audit."
    )


class PredictVirtualCellShiftInput(_StrictToolInput):
    expression_tpm: dict[str, float] = Field(
        description="Baseline single-cell / bulk gene expression map (gene -> TPM >= 0)."
    )
    perturbation_name: str = Field(
        description="Drug, cytokine, CRISPR, or regimen identifier (e.g. 'trametinib', 'IFNG', 'osimertinib')."
    )
    perturbation_class: PerturbationClass = Field(
        default="small_molecule", description="CellGemma perturbation class."
    )
    smiles: str | None = Field(default=None, description="Optional small-molecule SMILES string.")
    target_genes: list[str] = Field(
        default_factory=list, description="Target gene symbol(s) for CRISPR or targeted blockade."
    )
    edit_mode: EditMode = Field(
        default="inhibition",
        description="Perturbation mode (knockout, knockdown, inhibition, activation, stimulation).",
    )
    dose_uM: float | None = Field(default=None, ge=0.0, description="Optional drug dose in uM.")
    duration_h: float = Field(
        default=24.0, gt=0.0, description="Perturbation exposure duration in hours."
    )
    cell_type: str = Field(
        default="solid_tumor", description="Cell-type annotation for the CellSentence header."
    )
    tissue: str = Field(
        default="tumor", description="Tissue annotation for the CellSentence header."
    )
    ppi_neighbors: dict[str, list[str]] = Field(
        default_factory=dict, description="Optional local STRING PPI neighborhood context."
    )


class CoDesignVirtualCellToStructureInput(_StrictToolInput):
    target_gene: str = Field(
        description="Surface target gene symbol (e.g. 'GPNMB', 'EGFR', 'ERBB2')."
    )
    tumor_expression_tpm: dict[str, float] = Field(
        description="Baseline tumor cell gene expression map (TPM)."
    )
    healthy_vital_expression_tpm: dict[str, dict[str, float]] = Field(
        description="Healthy vital-organ baseline expression maps (e.g. {'heart': {...}, 'brain': {...}, 'lung': {...}, 'liver': {...}})."
    )
    priming_name: str | None = Field(
        default=None,
        description="Optional priming drug/cytokine name (e.g. 'trametinib', 'IFNG', 'vorinostat').",
    )
    priming_class: PerturbationClass = Field(
        default="small_molecule", description="Priming perturbation class."
    )
    priming_smiles: str | None = Field(default=None, description="Optional priming drug SMILES.")
    priming_target_genes: list[str] = Field(
        default_factory=list, description="Optional priming target genes (for CRISPR priming)."
    )
    priming_dose_uM: float | None = Field(
        default=None, ge=0.0, description="Optional priming dose in uM."
    )
    pose_id: str | None = Field(
        default=None,
        description="Optional loaded workspace Pose handle for 3D HLA + acidic-TME electrostatics coupling.",
    )
    interface: str | None = Field(
        default=None,
        description="Optional complex interface split (e.g. 'E_I') when pose_id is supplied.",
    )
    binder_chain: str | None = Field(
        default=None, description="Optional binder chain ID for priming-amplified HLA screening."
    )
    preferred_modality: ModalityTransport = Field(
        default="igg_antibody", description="Initial biologic modality before BSB paradox audit."
    )
    median_vessel_distance_um: float = Field(
        default=110.0, gt=0.0, description="Median tumor-to-vessel Krogh distance in um."
    )
    min_engageable_tpm: float = Field(
        default=15.0,
        ge=0.0,
        description="Minimum post-priming tumor target TPM required for effective engagement.",
    )


class EvaluatePerturbationBenchmarkInput(_StrictToolInput):
    observed_deltas: dict[str, dict[str, float]] = Field(
        description="Ground-truth observed per-perturbation gene LFC deltas."
    )
    predicted_deltas: dict[str, dict[str, float]] = Field(
        description="Model-predicted per-perturbation gene LFC deltas."
    )
    population_mean_delta: dict[str, float] | None = Field(
        default=None, description="Optional fixed population-average baseline shift vector."
    )
    donor_or_cellline_cluster_sizes: list[int] | None = Field(
        default=None, description="Optional cluster sizes for Lean-4 SplitLeakage.lean audit."
    )
    top_k: int = Field(
        default=20,
        ge=1,
        le=500,
        description="Top-k residual DEG count for directional sign accuracy and Jaccard.",
    )


class KinOptimizePoseInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose ID.")
    bb: bool = Field(default=False, description="Allow backbone torsions.")
    chi: bool = Field(default=True, description="Allow sidechain chi.")
    jump: bool = Field(default=False, description="Allow rigid jumps.")
    max_iter: int = Field(default=50, ge=1, le=500)
    kin_dtype: Literal["float32", "float64"] = Field(default="float32")
    ca_restraint_sd_A: float | None = Field(default=None, gt=0.0)
    output_pose_id: str | None = Field(default=None)


class DecomposeLigandFragmentsInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose ID with ligand.")
    ligand_resname: str | None = Field(default=None)
    max_fragments: int = Field(default=3, ge=2, le=8)
    compute_gradients: bool = Field(default=True)


class AnalyzeMetalNAPhysicsInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose ID.")
    compute_gradients: bool = Field(default=True)


class PackConjugatedGroupsInput(_StrictToolInput):
    pose_id: str = Field(description="Workspace pose ID.")
    protect_disulfides: bool = Field(default=True)
    seed: int = Field(default=0)
    output_pose_id: str | None = Field(default=None)


class CatCIFArchiveInput(_StrictToolInput):
    action: Literal["create", "list", "verify"] = Field(description="Archive action.")
    archive_path: str = Field(description="Sandboxed .catcif path.")
    pose_ids: list[str] | None = Field(default=None)
    ed25519_private_key: str | None = Field(default=None)
    ed25519_public_key: str | None = Field(default=None)
    require_attested: bool = Field(default=False)
    expected_merkle_root: str | None = Field(default=None)


class BatchScorePosesInput(_StrictToolInput):
    pose_ids: list[str] = Field(min_length=1, description="Workspace pose IDs.")
    interface: str | None = Field(default=None)
    verify_top_k_on_cpu: int = Field(default=0, ge=0, le=32)


class SelectDiversePortfolioInput(_StrictToolInput):
    pose_ids: list[str] = Field(min_length=1, description="Workspace pose IDs.")
    metric_values: list[float] = Field(min_length=1, description="Score per pose.")
    direction: Literal["min", "max"] = Field(default="min")
    max_seq_identity: float = Field(default=0.5, ge=0.0, le=1.0)
    target_count: int | None = Field(default=None, ge=1)
    require_target: bool = Field(default=False)
    correlation: float = Field(default=0.5, ge=0.0, le=1.0)


class EvaluateCampaignGateInput(_StrictToolInput):
    arm_name: str = Field(description="Arm identifier.")
    n_passed: int = Field(ge=0)
    n_total: int = Field(ge=1)
    baseline_rate: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_rate: float = Field(default=0.20, gt=0.0, le=1.0)
    sequential_diffs: list[float] | None = Field(default=None)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_exposures: int = Field(default=1, ge=1)
    diagnostic_rounds_used: int = Field(default=0, ge=0)


class CertifyMinimalRepairInput(_StrictToolInput):
    pose_id: str
    after_pose_id: str | None = Field(default=None)
    scope: Literal["ca_backbone", "heavy_atoms"] = Field(default="ca_backbone")
    budget_A2: float | None = Field(default=None, ge=0.0)
    max_outer_iters: int = Field(default=8, ge=1, le=20)
    output_pose_id: str | None = Field(default=None)
    seal_catcif_path: str | None = Field(default=None)
    ed25519_private_key: str | None = Field(default=None)


class AnalyzeStructuralReachInput(_StrictToolInput):
    pose_id: str
    interface: str | None = Field(default=None)
    max_dG_separated: float = Field(default=-10.0)
    min_sc: float | None = Field(default=0.55)
    min_dSASA: float | None = Field(default=600.0)
    max_ablations: int = Field(default=8, ge=0, le=64)
    noise_floor_policy: Literal["observed_device", "cuda_bound", "cpu_cross_thread", "exact"] = (
        Field(default="observed_device")
    )
    protect_disulfides: bool = Field(default=True)


class AssessPathDisagreementInput(_StrictToolInput):
    reference_pose_id: str
    query_pose_id: str
    n_waypoints: int = Field(default=7, ge=3, le=21)
    scope: Literal["ca_backbone", "heavy_atoms"] = Field(default="ca_backbone")
    store_midpoint_pose_id: str | None = Field(default=None)


# ---------------------------------------------------------------------------
# Tool Response & Tool Spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolResponse:
    """Canonical structured response envelope returned to AI agents with built-in scientific guardrails."""

    ok: bool
    tool: str
    summary: str
    data: dict[str, Any]
    pose_id: str | None = None
    next_suggested_tools: tuple[str, ...] = ()
    guardrails: tuple[str, ...] = ()
    error_type: str | None = None
    error_message: str | None = None
    recovery_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "tool": self.tool,
            "summary": self.summary,
        }
        if self.pose_id is not None:
            payload["pose_id"] = self.pose_id
        if self.ok:
            payload["data"] = self.data
            if self.next_suggested_tools:
                payload["next_suggested_tools"] = list(self.next_suggested_tools)
            if self.guardrails:
                payload["guardrails"] = list(self.guardrails)
        else:
            payload["error_type"] = self.error_type or "ToolError"
            payload["error_message"] = self.error_message or self.summary
            payload["recovery_hint"] = (
                self.recovery_hint
                or "Inspect the tool inputSchema and preconditions before retrying."
            )
        return payload


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], ToolResponse]
    preconditions: tuple[str, ...] = ()


_INLINE_POSE_SOURCE_TOOLS: frozenset[str] = frozenset({"load_pose", "guided_triage"})
_STATISTICAL_PRECONDITION_TOOLS: frozenset[str] = frozenset(
    {
        "evaluate_preregistered_comparison",
        "plan_funnel",
        "screen_and_confirm",
        "certify_fwer_draws",
        "optimize_draw_schedule",
        "certify_anytime_sequential",
    }
)


def _resolve_interface_or_chains(
    pose: Pose | None,
    interface: str | None,
    target_chains: Sequence[str] | None,
    binder_chains: Sequence[str] | None,
    *,
    require_both: bool = False,
) -> tuple[list[str] | None, list[str] | None]:
    """Resolve unified `interface='<target>_<binder>'` or explicit `target_chains`/`binder_chains` (§4.12)."""
    eff_t = list(target_chains) if target_chains else None
    eff_b = list(binder_chains) if binder_chains else None
    if interface is not None and interface.strip():
        pa, pb = split_interface_chains(interface.strip(), pose=pose)
        if eff_t is not None and tuple(eff_t) != tuple(pa):
            raise ValueError(
                f"Conflicting interface={interface!r} (target={list(pa)}) and target_chains={eff_t!r}."
            )
        if eff_b is not None and tuple(eff_b) != tuple(pb):
            raise ValueError(
                f"Conflicting interface={interface!r} (binder={list(pb)}) and binder_chains={eff_b!r}."
            )
        eff_t = list(pa)
        eff_b = list(pb)
    if require_both and (not eff_t or not eff_b):
        raise ValueError(
            "Provide either `interface` (e.g. 'E_I' or 'C_AB') or both `target_chains` and `binder_chains`."
        )
    return eff_t, eff_b


_SINGLE_POSE_HANDLE_FIELDS: tuple[str, ...] = (
    "before_pose_id",
    "after_pose_id",
    "reference_pose_id",
    "query_pose_id",
    "target_pose_id",
    "complex_pose_id",
    "unbound_pose_id",
)
_PLURAL_POSE_HANDLE_FIELDS: tuple[str, ...] = (
    "pose_ids",
    "control_pose_ids",
    "decoy_pose_ids",
    "candidate_pose_ids",
)


def _infer_tool_preconditions(name: str, model: type[BaseModel]) -> tuple[str, ...]:
    """MS-19: Derive declarative pre-dispatch preconditions from Pydantic schema + tool semantics."""
    fields = set(model.model_fields.keys())
    conds: list[str] = []
    if "pose_id" in fields and name not in _INLINE_POSE_SOURCE_TOOLS:
        conds.append("pose_id must exist in workspace (call load_pose first)")
    elif name == "guided_triage":
        conds.append(
            "pose_id must exist in workspace unless an inline structure source (path/boltz_dir/alphafold_dir) is supplied"
        )
    present_single = [f for f in _SINGLE_POSE_HANDLE_FIELDS if f in fields]
    if present_single:
        joined = ", ".join(present_single)
        conds.append(f"every supplied pose handle ({joined}) must exist in workspace")
    present_plural = [f for f in _PLURAL_POSE_HANDLE_FIELDS if f in fields]
    if present_plural:
        joined_p = ", ".join(present_plural)
        conds.append(f"every pose handle in {joined_p} must exist in workspace")
    if "interface" in fields:
        conds.append("interface uses '<A>_<B>' format with chains in pose")
    if name in _STATISTICAL_PRECONDITION_TOOLS:
        conds.append(
            "statistical threshold/effect/noise parameters must be finite and satisfy attainability invariants"
        )
    if name == "recommend_campaign_action":
        conds.append(
            "provide artifact_path OR explicit (n_cohorts_completed, n_designs_evaluated) with n_designs_evaluated > 0 (or set allow_prior_only=True)"
        )
    return tuple(conds)


def _format_description_with_preconditions(spec: ToolSpec) -> str:
    """Append MS-19 preconditions directly to tool description so every provider/LLM sees them (§4.3)."""
    if not spec.preconditions:
        return spec.description
    return f"{spec.description}\n\nPreconditions: " + "; ".join(spec.preconditions)


def _suggest_extra_fields(
    exc: ValidationError, model: type[BaseModel] | None
) -> dict[str, list[str]]:
    """Suggest closest valid schema field names for Pydantic `extra_forbidden` typos (§5.9)."""
    if model is None:
        return {}
    valid_fields = list(model.model_fields.keys())
    suggestions: dict[str, list[str]] = {}
    for err in exc.errors():
        if err.get("type") == "extra_forbidden":
            loc = err.get("loc", ())
            if loc:
                bad = str(loc[-1])
                matches = difflib.get_close_matches(bad, valid_fields, n=2, cutoff=0.45)
                if matches:
                    suggestions[bad] = matches
    return suggestions


def _recovery_hint_for(
    exc: Exception, tool_name: str, *, input_model: type[BaseModel] | None = None
) -> str:
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, ValidationError):
        sugg = _suggest_extra_fields(exc, input_model)
        if sugg:
            parts = [
                f"unknown argument {k!r} — did you mean {', '.join(repr(m) for m in v)}?"
                for k, v in sugg.items()
            ]
            return f"Fix invalid arguments for `{tool_name}`: " + "; ".join(parts)
        return f"Fix invalid arguments for `{tool_name}` according to its JSON schema."
    if isinstance(exc, PermissionError):
        return "Choose a path strictly inside `sandbox_root` (and never overwrite non-empty non-snapshot directories)."
    if isinstance(exc, KeyError) and "pose_id" in low:
        return "Call `list_poses` to inspect active pose handles, or `load_pose` to load a structure first."
    if "not found" in low and "chain" in low:
        return "Call `inspect_pose` to check valid chain IDs before specifying `interface` or `chains`."
    if "interface" in low and (
        "format" in low or "must contain" in low or "partner" in low or "split" in low
    ):
        return "Specify `interface` as '<chains_A>_<chains_B>', e.g. 'E_I' or 'HL_A'."
    if "prepare_ligands" in low or (
        "ligand" in low
        and ("not found" in low or "no ligand" in low or "missing" in low or "parameteriz" in low)
    ):
        return "Reload the mmCIF structure with `load_pose(path=..., prepare_ligands=True)`."
    if isinstance(exc, FileNotFoundError):
        return "Verify the file path exists on disk before calling `load_pose`."
    return f"Inspect the error message and adjust parameters for `{tool_name}`."


def _classify_tool_error(exc: Exception) -> str:
    """Classify errors so agents distinguish bad arguments vs domain/security refusals vs internal bugs."""
    if isinstance(exc, (ValidationError, KeyError, FileNotFoundError)):
        return "input_error"
    if isinstance(exc, (ValueError, PermissionError, RuntimeError)):
        return "domain_or_runtime_error"
    return "internal_bug"


class AgentToolbox:
    """Complete agentic tool suite over an ``AgentWorkspace`` with multi-provider schema export."""

    def __init__(self, workspace: AgentWorkspace | None = None) -> None:
        self.workspace = workspace if workspace is not None else AgentWorkspace()
        self._specs: dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    def _register(
        self,
        name: str,
        description: str,
        model: type[BaseModel],
        fn: Callable[[Any], ToolResponse],
        *,
        preconditions: Sequence[str] = (),
    ) -> None:
        resolved_pre = (
            tuple(preconditions) if preconditions else _infer_tool_preconditions(name, model)
        )
        self._specs[name] = ToolSpec(
            name=name,
            description=description,
            input_model=model,
            handler=fn,
            preconditions=resolved_pre,
        )

    def tool_preconditions(self, tool_name: str) -> tuple[str, ...]:
        """Return declarative MS-19 preconditions for ``tool_name``."""
        spec = self._specs.get(tool_name)
        if spec is None:
            raise KeyError(f"Unknown tool {tool_name!r}.")
        return spec.preconditions

    def _check_preconditions(self, spec: ToolSpec, parsed: BaseModel) -> ToolResponse | None:
        """MS-19 Pre-Dispatch Gate: refuse unsatisfied workspace/pose_ids/interface/statistical preconditions BEFORE execution."""
        avail_poses = [str(r["pose_id"]) for r in self.workspace.list_poses()]
        single_pid = getattr(parsed, "pose_id", None)
        has_inline_source = spec.name in _INLINE_POSE_SOURCE_TOOLS and any(
            bool(getattr(parsed, src_f, None))
            for src_f in ("path", "boltz_dir", "alphafold_dir", "chai_dir", "sequence")
        )
        if (
            spec.name != "load_pose"
            and not has_inline_source
            and isinstance(single_pid, str)
            and single_pid
            and single_pid not in avail_poses
        ):
            return ToolResponse(
                ok=False,
                tool=spec.name,
                summary=f"Precondition failed for `{spec.name}`: pose_id {single_pid!r} not in workspace.",
                data={
                    "error_category": "precondition_violation",
                    "missing_pose_id": single_pid,
                    "available_pose_ids": avail_poses,
                    "preconditions": list(spec.preconditions),
                },
                error_type="PreconditionViolation",
                error_message=f"Pose {single_pid!r} is not loaded in workspace (available: {avail_poses}).",
                recovery_hint="Call `list_poses` to inspect active pose handles, or `load_pose(path=...)` first.",
            )

        for field_name in _SINGLE_POSE_HANDLE_FIELDS:
            pid = getattr(parsed, field_name, None)
            if isinstance(pid, str) and pid and pid not in avail_poses:
                return ToolResponse(
                    ok=False,
                    tool=spec.name,
                    summary=f"Precondition failed for `{spec.name}`: {field_name}={pid!r} not in workspace.",
                    data={
                        "error_category": "precondition_violation",
                        "missing_field": field_name,
                        "missing_pose_id": pid,
                        "available_pose_ids": avail_poses,
                        "preconditions": list(spec.preconditions),
                    },
                    error_type="PreconditionViolation",
                    error_message=f"Pose {pid!r} for `{field_name}` is not loaded (available: {avail_poses}).",
                    recovery_hint="Call `load_pose` or `list_poses` to inspect valid pose handles.",
                )

        # Enforce plural pose-handle membership across all multi-pose tools (lists & label->pose_id dicts)
        for plural_field in _PLURAL_POSE_HANDLE_FIELDS:
            raw_plural = getattr(parsed, plural_field, None)
            if isinstance(raw_plural, list) and raw_plural:
                handles = [str(pid) for pid in raw_plural if isinstance(pid, str)]
            elif isinstance(raw_plural, dict) and raw_plural:
                handles = [str(pid) for pid in raw_plural.values() if isinstance(pid, str)]
            else:
                handles = []
            if handles:
                missing_ids = [pid for pid in handles if pid not in avail_poses]
                if missing_ids:
                    return ToolResponse(
                        ok=False,
                        tool=spec.name,
                        summary=f"Precondition failed for `{spec.name}`: {plural_field} {missing_ids} not in workspace.",
                        data={
                            "error_category": "precondition_violation",
                            "missing_field": plural_field,
                            "missing_pose_ids": missing_ids,
                            "available_pose_ids": avail_poses,
                            "preconditions": list(spec.preconditions),
                        },
                        error_type="PreconditionViolation",
                        error_message=f"Pose(s) {missing_ids} in `{plural_field}` are not loaded in workspace (available: {avail_poses}).",
                        recovery_hint="Call `load_pose` for each missing structure or `list_poses` to inspect active pose handles.",
                    )

        # Pre-dispatch interface chain membership check when both pose_id and interface are supplied
        iface = getattr(parsed, "interface", None)
        if (
            spec.name != "load_pose"
            and isinstance(single_pid, str)
            and single_pid in avail_poses
            and isinstance(iface, str)
            and iface.strip()
        ):
            pose_obj = self.workspace.get(single_pid)
            pose_chains = list(pose_obj.chains)
            try:
                parse_interface_spec(pose_obj, iface)
            except ValueError as exc:
                return ToolResponse(
                    ok=False,
                    tool=spec.name,
                    summary=f"Precondition failed for `{spec.name}`: invalid interface {iface!r} for pose {single_pid!r}.",
                    data={
                        "error_category": "precondition_violation",
                        "interface": iface,
                        "pose_chains": pose_chains,
                        "preconditions": list(spec.preconditions),
                    },
                    error_type="PreconditionViolation",
                    error_message=str(exc),
                    recovery_hint=(
                        f"Call `inspect_pose(pose_id={single_pid!r})` or choose an interface from {pose_chains}."
                    ),
                )

        # Enforce statistical parameter & attainability invariants BEFORE dispatch (§4.3)
        if spec.name in _STATISTICAL_PRECONDITION_TOOLS:
            for fname in type(parsed).model_fields:
                fval = getattr(parsed, fname, None)
                if isinstance(fval, float) and not math.isfinite(fval):
                    return ToolResponse(
                        ok=False,
                        tool=spec.name,
                        summary=f"Precondition failed for `{spec.name}`: non-finite parameter {fname}={fval!r}.",
                        data={
                            "error_category": "precondition_violation",
                            "invalid_field": fname,
                            "preconditions": list(spec.preconditions),
                        },
                        error_type="PreconditionViolation",
                        error_message=f"Statistical parameter `{fname}` must be finite, got {fval!r}.",
                        recovery_hint=f"Pass a finite numeric value for `{fname}`.",
                    )
            if spec.name == "evaluate_preregistered_comparison":
                b_scores = getattr(parsed, "baseline_scores", None)
                c_scores = getattr(parsed, "candidate_scores", None)
                if (
                    isinstance(b_scores, dict)
                    and isinstance(c_scores, dict)
                    and (not b_scores or not c_scores)
                ):
                    return ToolResponse(
                        ok=False,
                        tool=spec.name,
                        summary=f"Precondition failed for `{spec.name}`: empty baseline_scores or candidate_scores.",
                        data={
                            "error_category": "precondition_violation",
                            "preconditions": list(spec.preconditions),
                        },
                        error_type="PreconditionViolation",
                        error_message="Both `baseline_scores` and `candidate_scores` must be non-empty.",
                        recovery_hint="Supply paired baseline and candidate scores over the pre-registered case_ids.",
                    )
            if spec.name == "plan_funnel":
                rungs = getattr(parsed, "rungs", None)
                if isinstance(rungs, list) and len(rungs) >= 2:
                    draws = [int(getattr(r, "n_draws", 0)) for r in rungs]
                    if any(draws[i] > draws[i + 1] for i in range(len(draws) - 1)):
                        return ToolResponse(
                            ok=False,
                            tool=spec.name,
                            summary=f"Precondition failed for `{spec.name}`: rung n_draws must be non-decreasing ({draws}).",
                            data={
                                "error_category": "precondition_violation",
                                "rung_draws": draws,
                                "preconditions": list(spec.preconditions),
                            },
                            error_type="PreconditionViolation",
                            error_message=f"Funnel rung draw counts must be non-decreasing across rungs, got {draws}.",
                            recovery_hint="Order funnel rungs from lowest `n_draws` (screening) to highest `n_draws` (confirmation).",
                        )

        # Enforce evidence precondition on recommend_campaign_action (§4.4)
        if spec.name == "recommend_campaign_action":
            art_p = getattr(parsed, "artifact_path", None)
            n_coh = getattr(parsed, "n_cohorts_completed", None)
            n_des = getattr(parsed, "n_designs_evaluated", None)
            allow_prior = bool(getattr(parsed, "allow_prior_only", False))
            if not art_p:
                if n_coh is None or n_des is None:
                    return ToolResponse(
                        ok=False,
                        tool=spec.name,
                        summary="Precondition failed for `recommend_campaign_action`: no campaign evidence supplied.",
                        data={
                            "error_category": "precondition_violation",
                            "preconditions": list(spec.preconditions),
                        },
                        error_type="PreconditionViolation",
                        error_message=(
                            "Refusing to generate a priced campaign recommendation from default zeros: "
                            "supply `artifact_path` OR both `n_cohorts_completed` and `n_designs_evaluated`."
                        ),
                        recovery_hint=(
                            "Pass `artifact_path` to a CanonicalCampaignArtifact JSON, or provide explicit "
                            "`n_cohorts_completed` and `n_designs_evaluated` (with `allow_prior_only=True` if 0)."
                        ),
                    )
                if (
                    int(n_des) == 0
                    and not allow_prior
                    and bool(getattr(parsed, "spec_satisfiable", True))
                ):
                    return ToolResponse(
                        ok=False,
                        tool=spec.name,
                        summary="Precondition failed for `recommend_campaign_action`: n_designs_evaluated == 0 without allow_prior_only=True.",
                        data={
                            "error_category": "precondition_violation",
                            "n_designs_evaluated": 0,
                            "preconditions": list(spec.preconditions),
                        },
                        error_type="PreconditionViolation",
                        error_message=(
                            "Zero designs evaluated (`n_designs_evaluated=0`): Bayesian yield estimate would be "
                            "purely the Beta(1, 9) prior, not an empirical posterior."
                        ),
                        recovery_hint=(
                            "Evaluate an initial cohort (or run `plan_design_campaign` first), or pass `allow_prior_only=True` "
                            "explicitly to request a prior-only cold-start recommendation."
                        ),
                    )
        return None

    @property
    def tool_names(self) -> list[str]:
        return list(self._specs.keys())

    # ------------------------------------------------------------------
    # Multi-Provider Schema Exporters (OpenAI, Anthropic, Gemini, MCP)
    # ------------------------------------------------------------------
    _SELF_EXPLANATORY_PROPS: frozenset[str] = frozenset(
        {
            "pose_id",
            "output_pose_id",
            "before_pose_id",
            "after_pose_id",
            "pose_ids",
            "target_pose_id",
            "complex_pose_id",
            "binder_pose_id",
            "reference_pose_id",
            "seed",
            "device",
            "alpha",
            "n_bootstrap",
            "n_samples",
            "n_iters",
            "n_steps",
            "n_decoys",
            "n_designs",
            "top_k",
            "k",
            "ph",
            "temperature_k",
            "temperature_K",
            "detail",
            "chains",
            "target_chains",
            "binder_chains",
            "designable_chains",
            "design_chains",
            "antibody_chains",
            "antigen_chains",
            "name",
            "title",
            "subtitle",
            "output_dir",
            "output_path",
            "path",
            "higher_is_better",
            "replicates",
            "repeats",
            "constrain_ca",
            "pack_separated",
            "include_openmm",
            "use_openmm",
            "check_solvation",
            "check_antibody",
            "check_stability",
            "relax_after",
            "allow_prior_only",
            "sealed_holdout",
            "include_tool_schemas",
        }
    )

    @staticmethod
    def _compact_json_schema(
        node: dict[str, object], *, max_prop_desc: int = 36
    ) -> dict[str, object]:
        """Return a compact, valid JSON Schema Draft 2020-12 copy without Pydantic annotation bloat.

        - Strips auto-generated schema ``title`` annotations (never touching keys inside
          ``properties`` or ``$defs``).
        - Simplifies two-branch nullable ``anyOf`` unions to ``{"type": [T, "null"], ...}``
          and drops redundant ``"default": null`` on nullable properties.
        - Omits redundant descriptions on standardized self-explanatory handles/enums/booleans
          and trims long property descriptions to concise hints so ``tools/list`` stays compact.
        """
        work: dict[str, object] = dict(node)
        raw_any_of = work.get("anyOf")
        if isinstance(raw_any_of, list) and len(raw_any_of) >= 2:
            if len(raw_any_of) == 2:
                a, b = raw_any_of[0], raw_any_of[1]
                null_branch = {"type": "null"}
                non_null = a if b == null_branch else (b if a == null_branch else None)
                if isinstance(non_null, dict) and isinstance(non_null.get("type"), str):
                    base_keys = {k for k in work if k not in ("title", "anyOf")}
                    if not (set(non_null.keys()) & base_keys):
                        work.pop("anyOf", None)
                        for ak, av in non_null.items():
                            work[ak] = [av, "null"] if ak == "type" else av
            elif all(
                isinstance(br, dict)
                and set(br.keys()) == {"type"}
                and isinstance(br.get("type"), str)
                for br in raw_any_of
            ):
                base_keys = {k for k in work if k not in ("title", "anyOf")}
                if "type" not in base_keys:
                    work.pop("anyOf", None)
                    seen_t: list[str] = []
                    for br in raw_any_of:
                        tval = str(br["type"])
                        if tval not in seen_t:
                            seen_t.append(tval)
                    work["type"] = seen_t

        raw_type = work.get("type")
        is_nullable = isinstance(raw_type, list) and "null" in raw_type
        out: dict[str, object] = {}
        for k, v in work.items():
            if k == "title" and isinstance(v, str):
                continue
            if k == "default" and v is None and is_nullable:
                continue
            if k == "additionalProperties" and v is False:
                # Strict extra="forbid" is enforced at runtime by _StrictToolInput in AgentToolbox.call()
                continue
            if k == "properties" and isinstance(v, dict):
                props: dict[str, object] = {}
                for pk, pv in v.items():
                    pk_str = str(pk)
                    if isinstance(pv, dict):
                        pv_comp = AgentToolbox._compact_json_schema(pv, max_prop_desc=max_prop_desc)
                        if (
                            pk_str in AgentToolbox._SELF_EXPLANATORY_PROPS
                            or "enum" in pv_comp
                            or pv_comp.get("type") == "boolean"
                            or ("_" in pk_str and len(pk_str) >= 10)
                        ):
                            pv_comp.pop("description", None)
                        else:
                            raw_d = pv_comp.get("description")
                            if isinstance(raw_d, str) and len(raw_d) > max_prop_desc:
                                first = raw_d.split(". ")[0]
                                pv_comp["description"] = (
                                    first
                                    if len(first) <= max_prop_desc
                                    else (raw_d[: max_prop_desc - 1].rstrip(" ,;:") + ".")
                                )
                        props[pk_str] = pv_comp
                    else:
                        props[pk_str] = pv
                out[k] = props
            elif k == "$defs" and isinstance(v, dict):
                out[k] = {
                    str(dk): (
                        AgentToolbox._compact_json_schema(dv, max_prop_desc=max_prop_desc)
                        if isinstance(dv, dict)
                        else dv
                    )
                    for dk, dv in v.items()
                }
            elif k in ("items", "additionalProperties", "contains", "not") and isinstance(v, dict):
                out[k] = AgentToolbox._compact_json_schema(v, max_prop_desc=max_prop_desc)
            elif k in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(v, list):
                out[k] = [
                    (
                        AgentToolbox._compact_json_schema(item, max_prop_desc=max_prop_desc)
                        if isinstance(item, dict)
                        else item
                    )
                    for item in v
                ]
            else:
                out[k] = v
        return out

    @staticmethod
    def _annotation_to_json_type(ann: object) -> str | list[str]:
        """Map a resolved Python type hint (or annotation string) to a sound JSON Schema 2020-12 type.

        Every array/sequence/ndarray field permits ``["array", "object"]`` because MCP outbound
        wire-budget enforcement (``_elide_tool_payload_to_budget``) can elide any oversized list
        into a structured ``{"_elided": true, "artifact_uri": ...}`` pointer object.
        """

        def _collect(obj: object) -> set[str]:
            if obj is type(None) or obj is None:
                return {"null"}
            if obj is bool:
                return {"boolean"}
            if obj is int:
                return {"integer"}
            if obj is float:
                return {"number"}
            if obj is str or obj is Path:
                return {"string"}
            origin = typing.get_origin(obj)
            if origin is typing.Union or isinstance(obj, types.UnionType):
                out_u: set[str] = set()
                for arg in typing.get_args(obj):
                    out_u |= _collect(arg)
                return out_u or {"object"}
            if origin is Literal:
                lit_types: set[str] = set()
                for v in typing.get_args(obj):
                    if isinstance(v, bool):
                        lit_types.add("boolean")
                    elif isinstance(v, int):
                        lit_types.add("integer")
                    elif isinstance(v, float):
                        lit_types.add("number")
                    elif isinstance(v, str):
                        lit_types.add("string")
                    elif v is None:
                        lit_types.add("null")
                    else:
                        lit_types.add("object")
                return lit_types or {"string"}
            if origin in (list, tuple, set, frozenset, Sequence) or obj in (list, tuple):
                return {"array", "object"}
            if origin in (dict, Mapping) or obj is dict:
                return {"object"}
            if isinstance(obj, type):
                mod_name = getattr(obj, "__module__", "")
                cls_name = getattr(obj, "__name__", "")
                if cls_name == "ndarray" and "numpy" in mod_name:
                    return {"array", "object"}
                if dataclasses.is_dataclass(obj):
                    return {"object"}
                if cls_name == "EnergyValue":
                    return {"object"}
                if issubclass(obj, (str, Path)):
                    return {"string"}
                return {"object"}
            # Fallback for unresolved string annotations
            s = str(obj).strip()
            is_opt = "| None" in s or "None |" in s or "Optional[" in s or "NoneType" in s
            core = s.replace("| None", "").replace("None |", "").strip()
            if core.startswith("Optional[") and core.endswith("]"):
                core = core[9:-1].strip()
            res: set[str]
            if core == "bool":
                res = {"boolean"}
            elif core == "int":
                res = {"integer"}
            elif core in ("float", "float | int", "int | float"):
                res = {"number"}
            elif core in ("str", "Path") or core.startswith("Literal["):
                res = {"string"}
            elif core.startswith(
                ("list[", "tuple[", "Sequence[", "frozenset[", "set[")
            ) or core in (
                "list",
                "tuple",
                "np.ndarray",
                "ndarray",
            ):
                res = {"array", "object"}
            else:
                res = {"object"}
            if is_opt:
                res.add("null")
            return res

        types_set = _collect(ann)
        # Keep deterministic ordering (primary types first, null last)
        ordered = sorted(t for t in types_set if t != "null")
        if "null" in types_set:
            ordered.append("null")
        return ordered[0] if len(ordered) == 1 else ordered

    @classmethod
    def _schema_from_dataclasses(
        cls,
        report_classes: Sequence[type[object]],
        *,
        extra_props: dict[str, str | list[str]] | None = None,
    ) -> dict[str, object]:
        """Mechanically derive a JSON Schema ``data`` object from one or more report dataclass(es)."""
        props: dict[str, object] = {}
        for rcls in report_classes:
            if not dataclasses.is_dataclass(rcls):
                continue
            try:
                resolved_hints: dict[str, object] = typing.get_type_hints(rcls)
            except Exception:
                resolved_hints = {}
            skip = getattr(rcls, "_NON_SERIALIZED_FIELDS", frozenset())
            for f in dataclasses.fields(rcls):
                if f.name in skip or f.name.startswith("_"):
                    continue
                hint = resolved_hints.get(f.name, f.type)
                jtype = cls._annotation_to_json_type(hint)
                if f.name in props:
                    prev_t = props[f.name]
                    if isinstance(prev_t, dict):
                        cur = prev_t.get("type")
                        cur_set = set(cur) if isinstance(cur, list) else {str(cur)}
                        new_set = set(jtype) if isinstance(jtype, list) else {str(jtype)}
                        merged = sorted(t for t in (cur_set | new_set) if t != "null")
                        if "null" in (cur_set | new_set):
                            merged.append("null")
                        props[f.name] = {"type": merged[0] if len(merged) == 1 else merged}
                else:
                    props[f.name] = {"type": jtype}
            if hasattr(rcls, "epistemic_label") and "epistemic_label" not in props:
                props["epistemic_label"] = {"type": ["object", "null"]}
            if isinstance(getattr(rcls, "passed", None), property) and "passed" not in props:
                props["passed"] = {"type": "boolean"}
        if extra_props:
            for k, t in extra_props.items():
                props[k] = {"type": t}
        return {"type": "object", "properties": props}

    @classmethod
    def _build_output_data_schemas(cls) -> dict[str, dict[str, object]]:
        """Build discriminating per-tool ``outputSchema['properties']['data']`` maps for all 98 tools."""
        from demotic.analysis.stability import MonomerStabilityReport
        from demotic.design.cellgemma import DifferentialExpressionShift, VirtualCellCoDesignReport
        from demotic.design.inverse_fold import InverseFoldReport
        from demotic.design.translational import HLAImmunogenicityReport
        from demotic.interop.oracles import OracleEvidenceBundle
        from demotic.scoring.mlip import MLIPBindingReport, MLIPScoreReport
        from demotic.theorems.base import TheoremCertificate
        from demotic.validation.metrics_registry import VetoCertificationReport

        def _ret_dc(fn: Callable[..., object]) -> type[object]:
            try:
                ret = typing.get_type_hints(fn).get("return")
            except Exception:
                ret = inspect.signature(fn).return_annotation
            if dataclasses.is_dataclass(ret) and isinstance(ret, type):
                return ret
            raise TypeError(f"Expected dataclass return type for {fn!r}, got {ret!r}.")

        report_map: dict[str, tuple[type[object], ...]] = {
            "diagnose_pose": (_ret_dc(DesignDoctor.diagnose),),
            "explain_diff": (_ret_dc(explain_diff),),
            "repair_pose": (_ret_dc(DesignRepairer.repair),),
            "analyze_interface": (_ret_dc(InterfaceAnalyzer.analyze),),
            "analyze_ligand": (_ret_dc(LigandInterfaceAnalyzer.analyze),),
            "developability": (_ret_dc(compute_developability),),
            "dock_pose": (_ret_dc(DockingRefiner.run),),
            "campaign_rank": (_ret_dc(CampaignAnalyzer.analyze_poses),),
            "certify_descriptor": (_ret_dc(certify), VetoCertificationReport),
            "score_interface_ensemble": (_ret_dc(interface_score_ensemble),),
            "shortlist_diverse": (_ret_dc(select_diverse_shortlist),),
            "analyze_antibody": (_ret_dc(analyze_antibody_interface),),
            "analyze_stability": (_ret_dc(analyze_bound_vs_unbound), MonomerStabilityReport),
            "check_specificity": (_ret_dc(compute_specificity_margin),),
            "analyze_solvation": (_ret_dc(analyze_interface_solvation),),
            "steer_pose": (_ret_dc(PhysicsSteeringGuide.steer_pose),),
            "analyze_ph_switch": (_ret_dc(analyze_ph_switch),),
            "score_mlip": (MLIPScoreReport, MLIPBindingReport),
            "plan_next_action": (_ret_dc(plan_next_action),),
            "route_to_assay": (_ret_dc(route_to_assay),),
            "accept_improvement": (_ret_dc(accept_improvement),),
            "select_hit_portfolio": (_ret_dc(select_hit_portfolio),),
            "plan_funnel": (_ret_dc(plan_funnel),),
            "check_ranking_fragility": (_ret_dc(check_ranking_fragility),),
            "run_md_stability": (_ret_dc(md_stability),),
            "aggregation_propensity": (_ret_dc(compute_aggregation_propensity),),
            "self_similarity_screen": (_ret_dc(screen_self_similarity),),
            "inverse_fold": (_ret_dc(evaluate_sequence_vs_backbone), InverseFoldReport),
            "audit_design_spec": (_ret_dc(audit_design_spec),),
            "screen_and_confirm": (_ret_dc(screen_and_confirm),),
            "analyze_epitope_usage": (_ret_dc(analyze_epitope_usage),),
            "run_reference_validation": (_ret_dc(run_reference_validation_suite),),
            "build_candidate_evidence_report": (_ret_dc(build_candidate_evidence_report),),
            "preview_experimental_import": (_ret_dc(preview_experimental_csv),),
            "verify_reproduction_package": (_ret_dc(verify_reproduction_package),),
            "repair_design_spec": (_ret_dc(repair_design_spec),),
            "recommend_campaign_action": (_ret_dc(recommend_campaign_action),),
            "attribute_cohort_failures": (_ret_dc(attribute_failures),),
            "check_bench_power": (_ret_dc(evaluate_bench_power),),
            "export_campaign_dossier": (_ret_dc(export_campaign_dossier),),
            "proof_carrying_audit": (_ret_dc(proof_carrying_audit),),
            "check_glycan_shield": (
                _ret_dc(compute_glycan_cone_mask),
                _ret_dc(check_binder_glycan_clash),
            ),
            "certify_fwer_draws": (TheoremCertificate,),
            "certify_selectivity_barrier": (TheoremCertificate,),
            "check_epitope_reachability": (_ret_dc(check_epitope_reachability),),
            "reconcile_chain_numbering": (_ret_dc(reconcile_chain_residue_numbering),),
            "discover_epitopes": (_ret_dc(discover_designable_epitopes),),
            "plan_design_campaign": (_ret_dc(compile_campaign_plan),),
            "optimize_draw_schedule": (_ret_dc(optimize_draw_schedule),),
            "check_site_clearance": (_ret_dc(check_site_steric_clearance),),
            "analyze_icc_variance": (_ret_dc(analyze_ensemble_variance),),
            "plan_confirmation_subset": (_ret_dc(select_confirmation_subset),),
            "project_backbone_kinematics": (_ret_dc(project_pose_backbone),),
            "run_domain_oracle": (OracleEvidenceBundle,),
            "probe_interface_counterfactuals": (_ret_dc(probe_interface_counterfactuals),),
            "refine_structure_portfolio": (_ret_dc(refine_structure_portfolio),),
            "evaluate_ligand_posebusters": (_ret_dc(evaluate_ligand_posebusters),),
            "evaluate_nucleic_acid": (_ret_dc(evaluate_nucleic_acid_structure),),
            "reweight_boltzmann_ensemble": (_ret_dc(reweight_boltzmann_ensemble),),
            "screen_hla_immunogenicity": (HLAImmunogenicityReport,),
            "analyze_clinical_pk_window": (_ret_dc(analyze_clinical_pk_window),),
            "evaluate_bindcraft_filters": (_ret_dc(evaluate_bindcraft_filters),),
            "mint_publication_figure": (_ret_dc(mint_publication_figure),),
            "verify_minted_figure": (_ret_dc(verify_minted_figure),),
            "certify_frontier_barrier": (TheoremCertificate,),
            "rerank_multimodel_candidates": (_ret_dc(rerank_multimodel_candidates),),
            "evaluate_preregistered_comparison": (_ret_dc(evaluate_preregistered_comparison),),
            "analyze_electrostatics": (_ret_dc(analyze_electrostatics),),
            "analyze_spatial_tme": (_ret_dc(analyze_spatial_tme),),
            "analyze_conformational_ensemble": (_ret_dc(analyze_conformational_ensemble),),
            "audit_manuscript_claims": (_ret_dc(audit_manuscript_claims),),
            "certify_biophysics_barrier": (TheoremCertificate,),
            "certify_metrology_barrier": (TheoremCertificate,),
            "predict_virtual_cell_shift": (DifferentialExpressionShift,),
            "codesign_virtual_cell_to_structure": (VirtualCellCoDesignReport,),
            "evaluate_perturbation_benchmark": (_ret_dc(evaluate_perturbation_benchmark),),
            "kin_optimize_pose": (KinematicOptimizationReport,),
            "decompose_ligand_fragments": (LigandFragmentReport,),
            "analyze_metal_na_physics": (MetalNAPhysicsReport,),
            "pack_conjugated_groups": (ConjugatePackReport,),
            "batch_score_poses": (BatchedPhysicsReport,),
            "select_diverse_portfolio": (OrderablePortfolioReport,),
            "evaluate_campaign_gate": (CampaignGateReport,),
            "certify_minimal_repair": (MinimalInterventionCertificate,),
            "analyze_structural_reach": (StructuralReachReport,),
            "assess_path_disagreement": (KinematicPathDisagreementReport,),
        }

        extra_by_tool: dict[str, dict[str, str | list[str]]] = {
            "analyze_electrostatics": {"epistemic_label": ["object", "null"]},
            "assess_path_disagreement": {
                "has_consensus_midpoint_pose": "boolean",
                "midpoint_pose_id": ["string", "null"],
            },
            "certify_minimal_repair": {
                "output_pose_id": ["string", "null"],
                "catcif_archive_path": ["string", "null"],
                "blame_manifest_path": ["string", "null"],
            },
            "analyze_interface": {"epistemic_label": ["object", "null"]},
            "analyze_solvation": {"epistemic_label": ["object", "null"]},
            "build_candidate_evidence_report": {"html_output_path": ["string", "null"]},
            "check_glycan_shield": {
                "glycan_shield": "object",
                "binder_glycan_clash": "object",
                "sensitivity_sweep": ["array", "object"],
            },
            "codesign_virtual_cell_to_structure": {
                "epistemic_label": ["object", "null"],
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
            "developability": {"n_liabilities_total": "integer"},
            "diagnose_pose": {
                "detail_level": "string",
                "epistemic_label": ["object", "null"],
                "failure_bucket": "object",
                "full_tables_artifact": "object",
                "n_defects_total": "integer",
                "summary": "object",
            },
            "evaluate_ion_coordination": {
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
            "evaluate_ligand_posebusters": {
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
            "evaluate_nucleic_acid": {
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
            "plan_confirmation_subset": {"manifest_path": "string"},
            "predict_virtual_cell_shift": {
                "cell_sentence": "object",
                "backend_discovery": "object",
                "epistemic_label": ["object", "null"],
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
            "repair_design_spec": {
                "repaired_spec": "object",
                "yaml": "string",
                "yaml_output_path": ["string", "null"],
            },
            "run_domain_oracle": {
                "arah_artifact_claim": "object",
                "arah_pinned_commit": "string",
            },
            "kin_optimize_pose": {"output_pose_id": "string"},
            "pack_conjugated_groups": {"output_pose_id": "string"},
            "screen_hla_immunogenicity": {
                "is_prediction": "boolean",
                "not_wet_lab_evidence": "boolean",
            },
        }

        out: dict[str, dict[str, object]] = {}
        for tname, classes in report_map.items():
            out[tname] = cls._schema_from_dataclasses(classes, extra_props=extra_by_tool.get(tname))

        custom_specs: dict[str, dict[str, str | list[str]]] = {
            "load_pose": {
                "pose_id": "string",
                "ledger_entry": "object",
                "ligands": ["array", "object"],
                "has_confidence_arrays": "boolean",
                "prep_report": "object",
            },
            "list_poses": {"poses": ["array", "object"], "ledger_length": "integer"},
            "inspect_pose": {
                "chains": ["array", "object"],
                "n_residues": "integer",
                "n_atoms": "integer",
                "sequences": "object",
                "ligands": ["array", "object"],
                "n_disulfides": "integer",
            },
            "save_pose": {"output_path": "string"},
            "score_pose": {"beta2016": "object", "openmm_gbn2": "object"},
            "mutate_pose": {"ledger_entry": "object"},
            "relax_pose": {
                "score_before": ["number", "null"],
                "score_after": ["number", "null"],
                "ledger_entry": "object",
            },
            "alanine_scan": {
                "n_scanned": "integer",
                "n_hotspots": "integer",
                "top_hotspots": ["array", "object"],
            },
            "make_decoys": {
                "decoy_pose_ids": ["array", "object"],
                "decoys": ["array", "object"],
            },
            "dbtl_advise": {
                "prospective_audit": "object",
                "audit_warning": ["string", "null"],
                "active_learning": "object",
            },
            "save_workspace": {
                "snapshot_directory": "string",
                "n_poses": "integer",
                "n_ledger_entries": "integer",
            },
            "load_workspace": {
                "poses": ["array", "object"],
                "n_ledger_entries": "integer",
                "replaced_pose_ids": ["array", "object"],
            },
            "drop_pose": {"dropped": "boolean", "remaining_poses": "integer"},
            "catcif_archive": {
                "action": "string",
                "archive_path": "string",
                "index_path": "string",
                "n_entries": "integer",
                "entries": ["array", "object"],
                "merkle_root_sha256": "string",
                "verification": ["object", "null"],
            },
            "guided_triage": {
                "pose_id": "string",
                "modality": "string",
                "inferred_interface": ["string", "null"],
                "overall_status": "string",
                "failure_bucket": "object",
                "do_not_mutate": ["array", "object"],
                "recommended_action_plan": ["array", "object"],
                "spec_audit": ["object", "null"],
                "assay_routing": "object",
                "diagnosis": "object",
            },
            "discover_predictors": {
                "protenix": "object",
                "boltz": "object",
                "esmfold": "object",
                "chai": "object",
            },
            "certify_goodhart_and_shift": {
                "goodhart_certificate": "object",
                "distribution_shift_certificate": "object",
            },
            "certify_anytime_sequential": {
                "anytime_status": "object",
                "reliability_certificate": "object",
            },
            "certify_epistasis_and_resistance": {
                "epistasis_certificate": "object",
                "resistance_certificate": "object",
            },
            "certify_generator_vs_selector": {
                "generator_selector_certificate": "object",
                "precision_drift_certificate": "object",
                "structural_metrics_certificate": "object",
            },
            "get_capability_manifest": {
                "schema_version": "string",
                "detail_level": "string",
                "demotic_version": "string",
                "n_tools": "integer",
                "n_lean4_theorems": "integer",
                "n_domain_oracles": "integer",
                "manifest_sha256": "string",
                "arah_interop": "object",
                "canonical_donor_ids": ["array", "object"],
                "domain_oracle_ids": ["array", "object"],
                "lean4_theorem_ids": ["array", "object"],
                "lean_provenance": "object",
                "note": "string",
                "self_provenance": "object",
                "tools": ["array", "object"],
            },
            "diagnose_scaling_and_msa": {
                "noise_scaling_certificate": "object",
                "msa_covariation_certificate": "object",
                "shrinkage_certificate": "object",
            },
            "openbox_autopilot_brief": {
                "pose_id": "string",
                "chains": ["array", "object"],
                "n_residues": "integer",
                "geometry": "object",
                "electrostatics": "object",
                "interface_brief": ["object", "null"],
                "protected_disulfides": ["array", "object"],
                "protected_ligands": ["array", "object"],
                "ranked_blockers": ["array", "object"],
                "do_not_do": ["array", "object"],
                "recommended_next_tool_call": "object",
            },
        }
        for tname, field_map in custom_specs.items():
            out[tname] = {
                "type": "object",
                "properties": {k: {"type": t} for k, t in field_map.items()},
            }
        return out

    _CACHED_OUTPUT_DATA_SCHEMAS: dict[str, dict[str, object]] | None = None

    @classmethod
    def _mcp_output_schema_for(
        cls, tool_name: str, *, injects_data_pose_id: bool = False
    ) -> dict[str, object]:
        """Per-tool MCP 2025-06-18 ``outputSchema`` declaring both success ``data`` and error recovery branches."""
        if cls._CACHED_OUTPUT_DATA_SCHEMAS is None:
            cls._CACHED_OUTPUT_DATA_SCHEMAS = cls._build_output_data_schemas()
        raw_data_schema = cls._CACHED_OUTPUT_DATA_SCHEMAS.get(tool_name, {"type": "object"})
        raw_props = raw_data_schema.get("properties")
        if injects_data_pose_id and isinstance(raw_props, dict) and "pose_id" not in raw_props:
            data_schema: dict[str, object] = {
                **raw_data_schema,
                "properties": {**raw_props, "pose_id": {"type": "string"}},
            }
        else:
            data_schema = raw_data_schema
        return {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "tool": {"type": "string"},
                "summary": {"type": "string"},
                "data": data_schema,
                "pose_id": {"type": "string"},
                "next_suggested_tools": {"type": "array"},
                "guardrails": {"type": "array"},
                "_elided": {"type": "object"},
                "error_type": {"type": "string"},
                "error_message": {"type": "string"},
                "recovery_hint": {"type": "string"},
            },
            "required": ["ok", "tool", "summary"],
            "oneOf": [
                {"properties": {"ok": {"const": True}}, "required": ["data"]},
                {
                    "properties": {"ok": {"const": False}},
                    "required": ["error_type", "error_message", "recovery_hint"],
                },
            ],
        }

    def mcp_tools(self) -> list[dict[str, Any]]:
        """Export tools in MCP 2025-06-18 ``tools/list`` format (compact inputSchema, per-tool outputSchema, _meta preconditions)."""
        pose_bearing_fields = (
            {"pose_id", "output_pose_id"}
            | set(_SINGLE_POSE_HANDLE_FIELDS)
            | set(_PLURAL_POSE_HANDLE_FIELDS)
        )
        out: list[dict[str, Any]] = []
        for s in self._specs.values():
            schema = self._compact_json_schema(s.input_model.model_json_schema())
            injects_pose_id = bool(set(s.input_model.model_fields) & pose_bearing_fields)
            entry: dict[str, Any] = {
                "name": s.name,
                "description": _format_description_with_preconditions(s),
                "inputSchema": schema,
                "outputSchema": self._mcp_output_schema_for(
                    s.name, injects_data_pose_id=injects_pose_id
                ),
            }
            if s.preconditions:
                entry["_meta"] = {"io.demotic/preconditions": list(s.preconditions)}
            out.append(entry)
        return out

    def openai_tools(self) -> list[dict[str, Any]]:
        """Export tools in OpenAI / OpenRouter / vLLM function-calling format (preconditions in description)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": _format_description_with_preconditions(s),
                    "parameters": s.input_model.model_json_schema(),
                },
            }
            for s in self._specs.values()
        ]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Export tools in Anthropic / Claude SDK ``tools`` format (preconditions in description)."""
        return [
            {
                "name": s.name,
                "description": _format_description_with_preconditions(s),
                "input_schema": s.input_model.model_json_schema(),
            }
            for s in self._specs.values()
        ]

    def gemini_tools(self) -> list[dict[str, Any]]:
        """Export tools in Google Gemini ``function_declarations`` format (preconditions in description)."""
        return [
            {
                "name": s.name,
                "description": _format_description_with_preconditions(s),
                "parameters": s.input_model.model_json_schema(),
            }
            for s in self._specs.values()
        ]

    # ------------------------------------------------------------------
    # Validated Execution Dispatcher
    # ------------------------------------------------------------------
    def call(self, tool_name: str, arguments: dict[str, Any] | None = None) -> ToolResponse:
        """Validate arguments with Pydantic, invoke tool, and return structured ``ToolResponse``."""
        spec = self._specs.get(tool_name)
        if spec is None:
            close_tools = difflib.get_close_matches(tool_name, self.tool_names, n=3, cutoff=0.45)
            hint = (
                f"Did you mean: {', '.join(repr(t) for t in close_tools)}?"
                if close_tools
                else "Choose one of the registered Demotic tool names."
            )
            return ToolResponse(
                ok=False,
                tool=tool_name,
                summary=f"Unknown tool {tool_name!r}.",
                data={"suggested_tools": close_tools} if close_tools else {},
                error_type="UnknownToolError",
                error_message=f"Tool {tool_name!r} is not registered. Available: {self.tool_names}",
                recovery_hint=hint,
            )
        try:
            parsed = spec.input_model.model_validate(arguments or {})
            pre_fail = self._check_preconditions(spec, parsed)
            if pre_fail is not None:
                return pre_fail
            resp = spec.handler(parsed)
            if resp.ok and resp.pose_id is not None and "pose_id" not in resp.data:
                resp.data["pose_id"] = resp.pose_id
            return resp
        except Exception as exc:
            err_cat = _classify_tool_error(exc)
            if err_cat == "internal_bug":
                _LOGGER.exception("Unexpected internal error in AgentToolbox tool %r", tool_name)
            err_data: dict[str, Any] = {"error_category": err_cat}
            if isinstance(exc, ValidationError):
                sugg = _suggest_extra_fields(exc, spec.input_model)
                if sugg:
                    err_data["field_suggestions"] = sugg
            return ToolResponse(
                ok=False,
                tool=tool_name,
                summary=f"Tool `{tool_name}` failed with {type(exc).__name__}: {exc}",
                data=err_data,
                error_type=type(exc).__name__,
                error_message=str(exc),
                recovery_hint=_recovery_hint_for(exc, tool_name, input_model=spec.input_model),
            )

    # ------------------------------------------------------------------
    # Built-in Tool Implementations
    # ------------------------------------------------------------------
    def _register_builtin_tools(self) -> None:
        self._register(
            "load_pose",
            "Load a PDB/mmCIF structure file or build an extended polypeptide from sequence into a workspace pose handle.",
            LoadPoseInput,
            self._handle_load_pose,
        )
        self._register(
            "list_poses",
            "List all active pose handles and their provenance in the workspace.",
            ListPosesInput,
            self._handle_list_poses,
        )
        self._register(
            "inspect_pose",
            "Inspect chains, sequences, residue counts, disulfides, and ligands of a pose handle.",
            InspectPoseInput,
            self._handle_inspect_pose,
        )
        self._register(
            "save_pose",
            "Save a workspace pose handle to a PDB or mmCIF file on disk.",
            SavePoseInput,
            self._handle_save_pose,
        )
        self._register(
            "score_pose",
            "Evaluate Rosetta beta2016 all-atom energy breakdown (and optional OpenMM AMBER/GBn2).",
            ScorePoseInput,
            self._handle_score_pose,
        )
        self._register(
            "diagnose_pose",
            "Run Glass-Box DesignDoctor: literature-cited gates, protected anchors, root-cause defects, and prioritized fix actions.",
            DiagnosePoseInput,
            self._handle_diagnose_pose,
        )
        self._register(
            "explain_diff",
            "Explain exact energy-term, residue-level, clash, SASA, and H-bond changes between two pose handles.",
            ExplainDiffInput,
            self._handle_explain_diff,
        )
        self._register(
            "repair_pose",
            "Run physics-guided GPU DesignRepairer to diagnose bottlenecks, test targeted mutations, protect anchors, and apply verified fixes.",
            RepairPoseInput,
            self._handle_repair_pose,
        )
        self._register(
            "mutate_pose",
            "Apply a point mutation at a PDB residue label (e.g. 'A:42') with optional local shell repacking.",
            MutatePoseInput,
            self._handle_mutate_pose,
        )
        self._register(
            "relax_pose",
            "Relax a pose using GPU FastRelax (Rosetta beta2016) or OpenMM (AMBER ff14SB + GBn2).",
            RelaxPoseInput,
            self._handle_relax_pose,
        )
        self._register(
            "analyze_interface",
            "Run zero-placeholder InterfaceAnalyzer (dG_separated, dG_cross, dSASA, Connolly Sc, packstat, H-bonds, delta_unsat_hbonds).",
            AnalyzeInterfaceInput,
            self._handle_analyze_interface,
        )
        self._register(
            "alanine_scan",
            "Run batched GPU computational alanine scanning across an interface with matched WT controls and 95% CI.",
            AlanineScanInput,
            self._handle_alanine_scan,
        )
        self._register(
            "analyze_ligand",
            "Run RosettaGenFF + PLIP + RDKit protein-ligand binding, strain, and shape-complementarity analysis.",
            AnalyzeLigandInput,
            self._handle_analyze_ligand,
        )
        self._register(
            "developability",
            "Compute biologics developability: 3D SAP (Chennamsetty 2009), charge patches, pI, and 3D-exposed liabilities.",
            DevelopabilityInput,
            self._handle_developability,
        )
        self._register(
            "dock_pose",
            "Run local GPU rigid-body Monte Carlo docking refinement and register the best decoy.",
            DockPoseInput,
            self._handle_dock_pose,
        )
        self._register(
            "campaign_rank",
            "Run NSGA-II Pareto frontier ranking, counterfactual gate attribution, and regional defect analysis over multiple pose handles.",
            CampaignRankInput,
            self._handle_campaign_rank,
        )
        self._register(
            "make_decoys",
            "Generate adversarial property-matched negative decoys (sequence_scramble, surface_shuffle, chain_reverse, greasy_interface, charge_swap, rigid_body) and register their pose handles.",
            MakeDecoysInput,
            self._handle_make_decoys,
        )
        self._register(
            "certify_descriptor",
            "Statistically certify a biophysical judge (ROC-AUC, bootstrap CI, BEDROC(20), permutation p-value, FPR cutoff, and power gating) on workspace controls vs decoys.",
            CertifyDescriptorInput,
            self._handle_certify_descriptor,
        )
        self._register(
            "score_interface_ensemble",
            "Run multi-draw interface scoring returning robust median, IQR, and Wilson-CI convergence rate above biophysical floors.",
            ScoreInterfaceEnsembleInput,
            self._handle_score_interface_ensemble,
        )
        self._register(
            "shortlist_diverse",
            "Apply hard vetoes + Deb Constrained-Domination Pareto + TM-score/sequence clustering to select a diverse top-k shortlist.",
            ShortlistDiverseInput,
            self._handle_shortlist_diverse,
        )
        self._register(
            "analyze_antibody",
            "Run IMGT VH/VHH/VL annotation, Germinal paratope/CDR-helix collapse audit, Raybould TAP 5-metric developability, and optional epitope-targeting verification.",
            AnalyzeAntibodyInput,
            self._handle_analyze_antibody,
        )
        self._register(
            "analyze_stability",
            "Analyze standalone monomer stability (fold score, packstat, clashes, SS) and optional bound-vs-unbound conformational pre-organization & reorganization strain.",
            AnalyzeStabilityInput,
            self._handle_analyze_stability,
        )
        self._register(
            "check_specificity",
            "Compute target vs off-target selectivity margin (Delta_spec), bootstrap 95% CI, and noise-normalized Z-score.",
            CheckSpecificityInput,
            self._handle_check_specificity,
        )
        self._register(
            "dbtl_advise",
            "Closed-loop DBTL wet-lab intelligence: audit in-silico judges against experimental hits/failures, emit autonomous design rule updates, and propose the next Kriging-Believer active-learning batch.",
            DBTLAdviseInput,
            self._handle_dbtl_advise,
        )
        self._register(
            "analyze_solvation",
            "Compute Wesson-Eisenberg ASP polar/apolar desolvation free energy (kcal/mol) and 3D-grid interfacial bridging vs frustrated cavity water sites.",
            AnalyzeSolvationInput,
            self._handle_analyze_solvation,
        )
        self._register(
            "steer_pose",
            "Run GPU differentiable physics steering (clash + interface/epitope + dBUNS + dSAP autograd) and register the steered pose.",
            SteerPoseInput,
            self._handle_steer_pose,
        )
        self._register(
            "analyze_ph_switch",
            "Evaluate pH-dependent cross-interface electrostatic binding shift (pH 7.4 vs 5.5) and identify recycling-antibody Histidine switch sites.",
            AnalyzePHSwitchInput,
            self._handle_analyze_ph_switch,
        )
        self._register(
            "score_mlip",
            "Score atomic potential energy (kcal/mol), exact forces (fmax), and optional interface dG via Demotic's pluggable MLIP backend.",
            ScoreMLIPInput,
            self._handle_score_mlip,
        )
        self._register(
            "plan_next_action",
            "Value-of-Information (Knowledge Gradient / EVPPI) decision planner choosing the highest-ROI next computation or wet-lab assay (or triggering the stopping rule).",
            PlanNextActionInput,
            self._handle_plan_next_action,
        )
        self._register(
            "route_to_assay",
            "Manufacturability & wet-lab synthesis/expression routing advisor (SPPS peptide vs oligo-pool display vs E. coli vs mammalian CHO/HEK + required QC checks).",
            RouteToAssayInput,
            self._handle_route_to_assay,
        )
        self._register(
            "accept_improvement",
            "Goodhart-safe orthogonal acceptance policy verifying primary gains are corroborated by orthogonal metrics and pass hard biophysical vetoes.",
            AcceptImprovementInput,
            self._handle_accept_improvement,
        )
        self._register(
            "save_workspace",
            "Persist the complete stateful AgentWorkspace (all Poses, ligands, PredictedComplex arrays, and SHA-256 provenance DAG) to a portable directory snapshot.",
            SaveWorkspaceInput,
            self._handle_save_workspace,
        )
        self._register(
            "load_workspace",
            "Restore a previously saved AgentWorkspace directory snapshot (all Poses, ligands, PredictedComplex arrays, and provenance DAG) into the active session.",
            LoadWorkspaceInput,
            self._handle_load_workspace,
        )
        self._register(
            "drop_pose",
            "Remove a pose handle from workspace memory while preserving the immutable SHA-256 provenance ledger.",
            DropPoseInput,
            self._handle_drop_pose,
        )
        self._register(
            "select_hit_portfolio",
            "Order-invariant correlated Gaussian-copula wet-lab hit portfolio optimizer maximizing joint P(>=1 hit) across diverse clusters.",
            SelectHitPortfolioInput,
            self._handle_select_hit_portfolio,
        )
        self._register(
            "plan_funnel",
            "Noise-aware successive-halving funnel planner computing exact per-rung FNR and cumulative true-positive recall BEFORE spending GPU compute.",
            PlanFunnelInput,
            self._handle_plan_funnel,
        )
        self._register(
            "check_ranking_fragility",
            "Cross-condition ranking fragility audit detecting whether top-k shortlists flip across pH, force fields, or predictors.",
            CheckRankingFragilityInput,
            self._handle_check_ranking_fragility,
        )
        self._register(
            "guided_triage",
            "Foolproof one-call Glass-Box autopilot: loads/validates structure, auto-detects modality (antibody/VHH, ligand, protein-protein, monomer), runs unified DesignDoctor + solvation + assay routing, lists DO-NOT-MUTATE anchors/disulfides/ligands, and returns an exact next-step plan.",
            GuidedTriageInput,
            self._handle_guided_triage,
        )
        self._register(
            "run_md_stability",
            "Run OpenMM Langevin MD stability check (implicit GBn2 OR explicit TIP3P water + 150 mM NaCl + PME/NPT) reporting CA RMSD drift, interface contact persistence, interface H-bond retention, and ensemble MM-GBSA.",
            RunMDStabilityInput,
            self._handle_run_md_stability,
        )
        self._register(
            "aggregation_propensity",
            "Compute 1D AGGRESCAN a4v + CamSol intrinsic solubility + optional 3D SAP surface exposure to flag aggregation-prone regions and suggest gatekeeper rescue mutations.",
            AggregationPropensityInput,
            self._handle_aggregation_propensity,
        )
        self._register(
            "self_similarity_screen",
            "Screen sequence/pose against a proteome FASTA (or curated human sentinel panel) via 6/8-mer prefilter + BLOSUM62 Smith-Waterman alignment to flag cross-reactivity/autoimmunity risk.",
            SelfSimilarityScreenInput,
            self._handle_self_similarity_screen,
        )
        self._register(
            "inverse_fold",
            "Generate temperature-stratified fixed-backbone sequence ensembles (and optionally diagnose sequence-defect vs backbone-bottleneck on an interface).",
            InverseFoldInput,
            self._handle_inverse_fold,
        )
        self._register(
            "discover_predictors",
            "Inspect available local structure prediction engines (Protenix, Boltz, ESMFold, Chai) for monomer collapse checks and cross-family echo-chamber verification.",
            DiscoverPredictorsInput,
            self._handle_discover_predictors,
        )
        self._register(
            "audit_design_spec",
            "Pre-flight 3D physical & logical satisfiability audit: detects required/forbidden overlaps, steric footprint collisions (< min_sep_A), FreeSASA buried residues, paratope span overflow, and N-glycan sequon shielding BEFORE spending GPU compute.",
            AuditDesignSpecInput,
            self._handle_audit_design_spec,
        )
        self._register(
            "screen_and_confirm",
            "Winner's-curse-guarded cohort screener: computes exact normal order-statistic max-of-k inflation, REFUSES to mark 1-draw passes as confirmed, and diagnoses regression-to-the-mean illusions via Student-t LCB.",
            ScreenAndConfirmInput,
            self._handle_screen_and_confirm,
        )
        self._register(
            "analyze_epitope_usage",
            "Cohort-level 3D epitope contact & spatial patch enrichment audit (Fisher's exact + BH FDR + patch AUC) revealing where working vs failing designs bind and whether a separable epitope exists.",
            AnalyzeEpitopeUsageInput,
            self._handle_analyze_epitope_usage,
        )
        self._register(
            "run_reference_validation",
            "Execute Demotic's independent reference-agreement validation suite (tie-safe stats, Dunbrack ipSAE v4/pDockQ2, DockQ v2, Connolly S_c & FreeSASA) reporting exact tolerances, unsupported cases, and timing.",
            RunReferenceValidationInput,
            self._handle_run_reference_validation,
        )
        self._register(
            "build_candidate_evidence_report",
            "Assemble a consistency-enforced CandidateEvidenceReport joining identity, fingerprints, required check statuses, and unresolved questions (refusing silent sequence/spec/score-definition/partial-pass mixing) with optional HTML export.",
            BuildCandidateEvidenceReportInput,
            self._handle_build_candidate_evidence_report,
        )
        self._register(
            "preview_experimental_import",
            "Dry-run validation preview of an experimental wet-lab CSV/TSV file preserving censoring, failure statuses, typed AssayConditions (leaving unrecorded conditions 'unknown'), replicates, labs, and raw-file SHA-256.",
            PreviewExperimentalImportInput,
            self._handle_preview_experimental_import,
        )
        self._register(
            "verify_reproduction_package",
            "Verify an exported Workflow Run RO-Crate reproduction package (input SHA-256 digests, RO-Crate metadata, and replayed numerical outputs within declared tolerances).",
            VerifyReproductionPackageInput,
            self._handle_verify_reproduction_package,
        )
        self._register(
            "repair_design_spec",
            "Automatically repair physical, steric, burial (with exposed surface-neighbor substitution), paratope-span, and objective-bound conflicts in a design spec, returning a re-audited spec, YAML, and itemized changelog.",
            RepairDesignSpecInput,
            self._handle_repair_design_spec,
        )
        self._register(
            "recommend_campaign_action",
            "Strategic round-level decision engine (Bayesian Beta-Binomial yield posterior + Winner's Curse + portfolio P(>=1 hit)): recommends repair_spec, confirm_candidates, repair_designs, run_next_cohort, advance_to_wet_lab, escalate_to_human, or stop with exact rationale, expected gain, cost, and next_tool_call.",
            RecommendCampaignActionInput,
            self._handle_recommend_campaign_action,
        )
        self._register(
            "attribute_cohort_failures",
            "Attribute cohort failures from a CanonicalCampaignArtifact JSON into ranked causal pillars (folding, epitope, interface_binding, interface_packing, developability_specificity, under_measurement) with Wilson 95% CIs and sole-blocker rescue counts.",
            AttributeCohortFailuresInput,
            self._handle_attribute_cohort_failures,
        )
        self._register(
            "check_bench_power",
            "Statistical power & minimum-detectable-effect gate for a CalibrationBench: computes exact Mann-Whitney permutation floor, Hanley-McNeil min detectable ROC-AUC, Cliff's delta, required balanced N, and refuses certification on underpowered cohorts.",
            CheckBenchPowerInput,
            self._handle_check_bench_power,
        )
        self._register(
            "export_campaign_dossier",
            "Export a unified, self-contained HTML + Markdown + JSON campaign review dossier composing canonical cohort results, failure attribution, cohort reconciliation, and strategic next-action.",
            ExportCampaignDossierInput,
            self._handle_export_campaign_dossier,
        )
        self._register(
            "proof_carrying_audit",
            "Unified Proof-Carrying Design Autopilot: evaluates all applicable Lean-4 / Mathlib theorem certificates (spherical separation, sample complexity, simultaneous FWER draws, portfolio saturation, Goodhart drift, Hopfield selectivity barrier) + GlycoSHIELD cone mask + coordinate hygiene in one call, returning a hard verdict, ranked blockers, and foolproof next_tool_call.",
            ProofCarryingAuditInput,
            self._handle_proof_carrying_audit,
        )
        self._register(
            "check_glycan_shield",
            "Compute directional GlycoSHIELD N-glycan occlusion cones (10 A core + 16 A forward cone at +/-55 deg along Asn CG->ND2) and optionally check whether a docked/co-folded binder penetrates target glycan volume.",
            CheckGlycanShieldInput,
            self._handle_check_glycan_shield,
        )
        self._register(
            "certify_fwer_draws",
            "Lean-4 machine-checked simultaneous-FWER draw bound (Formal/Stats/ThresholdScreening.lean): computes exact per-arm lower and sufficient draw counts across N designs and certifies or refuses observed draw budgets.",
            CertifyFwerDrawsInput,
            self._handle_certify_fwer_draws,
        )
        self._register(
            "certify_selectivity_barrier",
            "Lean-4 machine-checked Hopfield equilibrium valency barrier & kinetic proofreading ceiling (Formal/Biophysics/HopfieldBarrier.lean): computes exact minimal valency n_min for target selectivity (theta_on, theta_off) and flags monovalent impossibility.",
            CertifySelectivityBarrierInput,
            self._handle_certify_selectivity_barrier,
        )
        self._register(
            "certify_goodhart_and_shift",
            "Lean-4 machine-checked Goodhart drift / echo-chamber variance floor (GoodhartBounds.lean) and optional covariate-shift ESS / active target-anchoring certificate (DistributionShift.lean).",
            CertifyGoodhartAndShiftInput,
            self._handle_certify_goodhart_and_shift,
        )
        self._register(
            "check_epitope_reachability",
            "6 A Fibonacci-sphere directional contact-shell reachability audit: verifies whether each required target residue has an open steric-free and GlycoSHIELD-free binder approach corridor BEFORE spending GPU compute.",
            CheckEpitopeReachabilityInput,
            self._handle_check_epitope_reachability,
        )
        self._register(
            "reconcile_chain_numbering",
            "Exact sequence-aligned chain & mature-domain residue mapping between a full-length reference target pose and a cropped/renumbered complex pose, eliminating silent residue-offset bugs.",
            ReconcileChainNumberingInput,
            self._handle_reconcile_chain_numbering,
        )
        self._register(
            "certify_anytime_sequential",
            "Lean-4 Ville-inequality anytime-valid sequential e-process & Spearman-Brown reliability attenuation certifier (Formal/Stats/Reliability.lean): allows unlimited peeking across iterative cohorts with exact Type-I error control.",
            CertifyAnytimeSequentialInput,
            self._handle_certify_anytime_sequential,
        )
        self._register(
            "certify_epistasis_and_resistance",
            "Lean-4 Walsh-Hadamard epistasis/sign-epistasis certifier (Epistasis.lean) and broad-spectrum Log-Sum-Exp / multi-drug cross-resistance escape certifier (DrugResist.lean).",
            CertifyEpistasisAndResistanceInput,
            self._handle_certify_epistasis_and_resistance,
        )
        self._register(
            "discover_epitopes",
            "Designability-first automatic epitope discovery: finds top-k exposed (Tien-2013 RSA), GlycoSHIELD-free, 6 A Fibonacci-sphere reachable, hotspot-enriched contiguous surface patches pre-certified with audit_design_spec and Lean-4 spherical separation.",
            DiscoverEpitopesInput,
            self._handle_discover_epitopes,
        )
        self._register(
            "plan_design_campaign",
            "One-call Designability-First Campaign Compiler: gates target designability (auto-rescuing blanket-glycan specs or auto-discovering epitopes), picks attractor-safe binder lengths (avoiding 73-76 aa ubiquitin), selects the cheapest certified draw schedule, and emits ready-to-run YAML + DO-NOT-DO vetoes BEFORE spending GPU.",
            PlanDesignCampaignInput,
            self._handle_plan_design_campaign,
        )
        self._register(
            "optimize_draw_schedule",
            "Exact SNR-regime draw-schedule optimizer: compares uniform vs staged successive halving (mean & noise-aware any_max) via non-central-t/Beta recall, Lean-4 FWER draws, Spearman-Brown ICC reliability, and Goodhart drift — preventing low-SNR rung-1 false-negative collapse.",
            OptimizeDrawScheduleInput,
            self._handle_optimize_draw_schedule,
        )
        self._register(
            "check_site_clearance",
            "Element-aware Bondi (1964) / MolProbity VDW steric clearance & forbidden-patch contact audit: cleanly separates valid polar H-bonds (O...N 2.8 A = clear) from hydrophobic clashes (C...C 2.9 A = clash) and nuclear overlaps (<2.2 A = physically_impossible).",
            CheckSiteClearanceInput,
            self._handle_check_site_clearance,
        )
        self._register(
            "analyze_icc_variance",
            "Unbalanced Shrout-Fleiss/Bliese ICC(1) & Searle F-CI variance decomposition: separates between-seed vs within-seed noise (telling you whether to add samples per seed or independent seeds) AND computes cohort between-design single_draw_icc + Lean-4 reliability certificate.",
            AnalyzeIccVarianceInput,
            self._handle_analyze_icc_variance,
        )
        self._register(
            "plan_confirmation_subset",
            "Two-stage confirmation subset planner & manifest exporter: selects the exact chosen/provisional/top-k subset of candidates for Stage-2 co-folding, allocates disjoint seeds, quantifies compute saved vs full cohort, and optionally writes a portable JSON manifest for external runners (Boltz-2/Chai-1/Protenix/prep-ortho).",
            PlanConfirmationSubsetInput,
            self._handle_plan_confirmation_subset,
        )
        self._register(
            "project_backbone_kinematics",
            "Zero-parameter differentiable SE(3)-equivariant POCS/SHAKE-RATTLE backbone projection circuit backed by Lean-4 BackboneKin.lean & StericPack.lean: fixes CA bond distortion & CA clashes while preserving L-chirality.",
            ProjectBackboneKinematicsInput,
            self._handle_project_backbone_kinematics,
        )
        oracle_ids_csv = ", ".join(sorted(ORACLE_REGISTRY.keys()))
        self._register(
            "run_domain_oracle",
            f"Execute any of Demotic's {len(ORACLE_REGISTRY)} registered domain oracles under a "
            f"deterministic, SHA-256-sealed contract protocol ({oracle_ids_csv}) with optional "
            "ARAH bind_artifact_claim bridge payload.",
            RunDomainOracleInput,
            self._handle_run_domain_oracle,
        )
        self._register(
            "probe_interface_counterfactuals",
            "Causal interface counterfactual probe with matched non-interface surface controls: ranks stabilizing hotspots, polar anchors, and destabilizing steric clashes with disulfide DO-NOT-MUTATE vetoes (compact JSON, zero raw tensors — built for DeepSeek & ARAH FB).",
            ProbeInterfaceCounterfactualsInput,
            self._handle_probe_interface_counterfactuals,
        )
        self._register(
            "certify_generator_vs_selector",
            "Lean-4 GenSelect.lean generator-ceiling vs selector-regret decomposition + optional PrecisionDrift.lean (Higham gamma_K / sub-ULP) and StructMetric.lean (GDT-to-TM layer-cake sandwich & 85/256 Markov floor) certifier.",
            CertifyGeneratorVsSelectorInput,
            self._handle_certify_generator_vs_selector,
        )
        self._register(
            "get_capability_manifest",
            f"Emit Demotic's SHA-256-fingerprinted machine-readable capability manifest (version, "
            f"ARAH pinned commit, all {len(THEOREM_REGISTRY)} Lean-4 theorem families, "
            f"{len(ORACLE_REGISTRY)} domain oracles, canonical donor catalog, and all registered MCP tools).",
            GetCapabilityManifestInput,
            self._handle_get_capability_manifest,
        )
        self._register(
            "refine_structure_portfolio",
            "Zero-training deterministic physics refinement portfolio (raw, SE(3) POCS, PackRotamers, POCS+Pack, optional OpenMM heavy-atom relax) with hard G4 feasibility gating (L-chirality, CA bond RMSD, severe clashes) & Lean-4 BackboneKin/StericPack/KabschRigid certificates.",
            RefineStructurePortfolioInput,
            self._handle_refine_structure_portfolio,
        )
        self._register(
            "evaluate_ligand_posebusters",
            "PoseBusters 2024 symmetry-corrected protein-ligand evaluator: exact RDKit graph-automorphism pocket-aligned RMSD + all 9 chemical/steric checks strictly separating pb_chemical_valid, rmsd_le_2A, and joint posebusters_pose_success.",
            EvaluateLigandPoseBustersInput,
            self._handle_evaluate_ligand_posebusters,
        )
        self._register(
            "evaluate_nucleic_acid",
            "All-atom RNA / DNA structural evaluator: C1' Kabsch RMSD, superposition-free C1' lDDT, US-align RNA TM-score, optional partner contact recall, and Lean-4 KabschRigid certificate.",
            EvaluateNucleicAcidInput,
            self._handle_evaluate_nucleic_acid,
        )
        self._register(
            "reweight_boltzmann_ensemble",
            "Boltzmann importance-sampling reweighting for Gibbs / PBG / Boltz / MD conformational ensembles: exact F(T), <E>, entropy S(T), Cv(T), Kish ESS collapse detection, and Lean-4 FeynmanKacSMC + EnsembleBlend certificates.",
            ReweightBoltzmannEnsembleInput,
            self._handle_reweight_boltzmann_ensemble,
        )
        self._register(
            "screen_hla_immunogenicity",
            "Population-scale MHC-I (9-mer) & MHC-II (15-mer core) T-cell immunogenicity screen across 11 global HLA supertypes with hotspot-preserving de-immunization mutation proposals.",
            ScreenHLAImmunogenicityInput,
            self._handle_screen_hla_immunogenicity,
        )
        self._register(
            "analyze_clinical_pk_window",
            "Multi-dose 1-compartment clinical PK regimen simulator & Lean-4 PKCompartment.lean certifier: exact steady-state peak/trough, day-1 loading dose D_L, clearance AUC, and therapeutic window tau_max wall.",
            AnalyzeClinicalPKWindowInput,
            self._handle_analyze_clinical_pk_window,
        )
        self._register(
            "evaluate_bindcraft_filters",
            "Zero-PyRosetta Glass-Box BindCraft-compatible binder filter evaluator (miniprotein_default, peptide_strict, peptide_relaxed, challenging_glycoprotein, antibody_vhh) with sole-blocker rescue routing & Lean-4 FunnelDocking certificate.",
            EvaluateBindCraftFiltersInput,
            self._handle_evaluate_bindcraft_filters,
        )
        self._register(
            "mint_publication_figure",
            "Proof-carrying publication figure minter: generates deterministic journal-grade SVG + PNG (Okabe-Ito palette) cryptographically bound via SHA-256 sidecar (*.mint.json) to source data and verified caption claims.",
            MintPublicationFigureInput,
            self._handle_mint_publication_figure,
        )
        self._register(
            "verify_minted_figure",
            "Independently re-hash SVG/PNG/source data and audit every caption claim inside a minted figure's *.mint.json sidecar to detect silent number drift or tampering.",
            VerifyMintedFigureInput,
            self._handle_verify_minted_figure,
        )
        self._register(
            "certify_frontier_barrier",
            "Unified dispatcher over Demotic's 11 frontier Lean-4 theorem families (flow_matching, pk_compartment, kabsch_rigidity, distance_geometry, docking_funnel, proper_calibration, ensemble_diversity, split_leakage, multifidelity_surrogate, diffusion_snr, hessian_quantization).",
            CertifyFrontierBarrierInput,
            self._handle_certify_frontier_barrier,
        )
        self._register(
            "rerank_multimodel_candidates",
            "Orthogonal all-atom physics multi-model reranker (Rosetta beta2016, MolProbity clashscore, SE(3) kinematics, Ramachandran, optional OpenMM & interface Sc/dG/dBUNS) with G4 feasibility gating and neural-vs-physics de-correlation audit.",
            RerankMultimodelCandidatesInput,
            self._handle_rerank_multimodel_candidates,
        )
        self._register(
            "evaluate_preregistered_comparison",
            "Condition-parity and exposure-safe pre-registered paired benchmark evaluator: blocks MSA/sample mismatches before scoring, and runs CRN variance, Le Cam/Fano minimax wall, bootstrap CI, LOO stability, and anytime-valid e-process.",
            EvaluatePreRegisteredComparisonInput,
            self._handle_evaluate_preregistered_comparison,
        )
        self._register(
            "analyze_electrostatics",
            "First-principles screened Debye-Huckel electrostatics, Thole-damped induced-dipole polarization energy, repulsive hotspot detection, optional Manning polyelectrolyte condensation, and Lean-4 DebyeHuckel certificate.",
            AnalyzeElectrostaticsInput,
            self._handle_analyze_electrostatics,
        )
        self._register(
            "analyze_spatial_tme",
            "Spatial tissue microenvironment (TME) graph analyzer (LUNA/Valar-inspired): immune infiltration phenotype, k-NN mixing entropy, Krogh/Thiele binding-site barrier penetration depth, and Lean-4 TuringFisher + EnzymeBioavail certificates.",
            AnalyzeSpatialTMEInput,
            self._handle_analyze_spatial_tme,
        )
        self._register(
            "analyze_conformational_ensemble",
            "Multi-frame conformational ensemble analyzer (Gibbs/PBG/MD): pairwise CA RMSD spectrum, clustering, reversible Markov spectral gap & mixing-time certificate, Sagawa-Ueda work audit, and fixed-motif constraint adherence.",
            AnalyzeConformationalEnsembleInput,
            self._handle_analyze_conformational_ensemble,
        )
        self._register(
            "audit_manuscript_claims",
            "Mintmatter-inspired zero-hallucination manuscript/report numeric claim auditor: checks prose or explicit numeric claims against sealed Demotic JSON artifacts and flags claim_number_drifted or claim_number_unverified.",
            AuditManuscriptClaimsInput,
            self._handle_audit_manuscript_claims,
        )
        self._register(
            "certify_biophysics_barrier",
            "Unified dispatcher over Demotic's 8 extended biophysics/physics Lean-4 theorem families (pocs_projection, symplectic_md, glycan_shield_lean, enzyme_bioavailability, msa_covariation, loop_entropy, debye_huckel, turing_fisher).",
            CertifyBiophysicsBarrierInput,
            self._handle_certify_biophysics_barrier,
        )
        self._register(
            "certify_metrology_barrier",
            "Unified dispatcher over Demotic's 8 extended metrology/ML/info-thermo Lean-4 theorem families (noise_scaling, crn_variance, anytime_lockstep, shrinkage_estimation, minimax_indistinguishability, markov_mixing, info_thermo, contrastive_and_quantum).",
            CertifyMetrologyBarrierInput,
            self._handle_certify_metrology_barrier,
        )
        self._register(
            "diagnose_scaling_and_msa",
            "Combined data-starved capacity growth & MSA depth diagnoser: runs Lean-4 NoiseScaling.lean, MSACovariation.lean, and LedoitWolf.lean in one call to stop wasted architecture scaling on shallow/noisy streams.",
            DiagnoseScalingAndMSAInput,
            self._handle_diagnose_scaling_and_msa,
        )
        self._register(
            "openbox_autopilot_brief",
            "Compact (<800-token) OpenBox autopilot brief designed so even small/weak LLMs stay valid: summarizes geometry, clashes, electrostatics, BindCraft/counterfactuals, DO-NOT-MUTATE disulfides/ligands, vetoes, and the exact single next JSON tool call.",
            OpenBoxAutopilotBriefInput,
            self._handle_openbox_autopilot_brief,
        )
        self._register(
            "predict_virtual_cell_shift",
            "CellGemma two-stage virtual-cell perturbation predictor: encodes expression into a whole-gene CellSentence, predicts Stage-1 ranked residual +GENE/-GENE tokens and Stage-2 continuous LFC/TPM shifts relative to population-average baseline, and flags resistance & MHC-I shifts.",
            PredictVirtualCellShiftInput,
            self._handle_predict_virtual_cell_shift,
        )
        self._register(
            "codesign_virtual_cell_to_structure",
            "Closed-loop CellGemma Virtual-Cell <-> 3D Structure <-> Spatial TME co-design: solves the Antigen-Sensitization vs. Binding-Site Barrier paradox, flags Trojan-horse off-tumor priming, synthesizes pre-emptive bispecific escape partners, amplifies HLA burden on MHC-I lift, and attaches Lean-4 proofs.",
            CoDesignVirtualCellToStructureInput,
            self._handle_codesign_virtual_cell_to_structure,
        )
        self._register(
            "evaluate_perturbation_benchmark",
            "CellGemma Pearson-Delta perturbation generalization auditor vs population-average baseline, certified by Lean-4 SplitLeakage.lean, FanoLeCam.lean, and ContrastiveInfo.lean.",
            EvaluatePerturbationBenchmarkInput,
            self._handle_evaluate_perturbation_benchmark,
        )
        self._register(
            "kin_optimize_pose",
            "MS-21: tmol FoldForest/MoveMap torsion & jump minimization with Lean-4 BackboneKin.lean certification.",
            KinOptimizePoseInput,
            self._handle_kin_optimize_pose,
        )
        self._register(
            "decompose_ligand_fragments",
            "MS-22: Sub-ligand R-group fragmentation with exact beta2016 energies, autograd forces & additivity check.",
            DecomposeLigandFragmentsInput,
            self._handle_decompose_ligand_fragments,
        )
        self._register(
            "analyze_metal_na_physics",
            "MS-23: Native tmol metal coordination, nucleic-acid torsion & general-torsion decomposition.",
            AnalyzeMetalNAPhysicsInput,
            self._handle_analyze_metal_na_physics,
        )
        self._register(
            "pack_conjugated_groups",
            "MS-24: Lockstep conjugated-group rotamer packing with disulfide CYD protection.",
            PackConjugatedGroupsInput,
            self._handle_pack_conjugated_groups,
        )
        self._register(
            "catcif_archive",
            "MS-26: Create, list, or Ed25519/Merkle-verify Chaperone-compatible CatCIF archives.",
            CatCIFArchiveInput,
            self._handle_catcif_archive,
        )
        self._register(
            "batch_score_poses",
            "MS-27: Heterogeneous GPU batched beta2016 total energy or rigid dG_separated with noise audit.",
            BatchScorePosesInput,
            self._handle_batch_score_poses,
        )
        self._register(
            "select_diverse_portfolio",
            "MS-28: Needleman-Wunsch MIS + Gaussian-copula orderable portfolio with Lean-4 certificate.",
            SelectDiversePortfolioInput,
            self._handle_select_diverse_portfolio,
        )
        self._register(
            "evaluate_campaign_gate",
            "MS-29/30: Wilson CI + zero-pass circuit breaker + GRAPA e-process + Lean-4 attainability gate.",
            EvaluateCampaignGateInput,
            self._handle_evaluate_campaign_gate,
        )
        self._register(
            "certify_minimal_repair",
            "MS-31/32/35: Primal-dual minimal repair, Lean-4 displacement floor, irreparability wall & blame CatCIF.",
            CertifyMinimalRepairInput,
            self._handle_certify_minimal_repair,
        )
        self._register(
            "analyze_structural_reach",
            "MS-33: Input-scoped residue ablation reach & GPU/CPU noise-floor ambiguity classifier.",
            AnalyzeStructuralReachInput,
            self._handle_analyze_structural_reach,
        )
        self._register(
            "assess_path_disagreement",
            "MS-34: Geodesic path-feasibility & chirality conflict check between two poses.",
            AssessPathDisagreementInput,
            self._handle_assess_path_disagreement,
        )
        # Keep get_capability_manifest's advertised tool count synced to exact registry size.
        cap_spec = self._specs.get("get_capability_manifest")
        if cap_spec is not None:
            self._specs["get_capability_manifest"] = ToolSpec(
                name=cap_spec.name,
                description=(
                    f"Emit Demotic's SHA-256-fingerprinted machine-readable capability manifest "
                    f"(version, ARAH pinned commit, all {len(THEOREM_REGISTRY)} Lean-4 theorem "
                    f"families, {len(ORACLE_REGISTRY)} domain oracles, canonical donor catalog, "
                    f"and all {len(self._specs)} MCP tools)."
                ),
                input_model=cap_spec.input_model,
                handler=cap_spec.handler,
                preconditions=cap_spec.preconditions,
            )

    def _handle_load_pose(self, inp: LoadPoseInput) -> ToolResponse:
        sources = [
            bool(inp.path),
            bool(inp.sequence),
            bool(inp.boltz_dir),
            bool(inp.alphafold_dir),
            bool(inp.chai_dir),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "Provide exactly one of `path`, `sequence`, `boltz_dir`, `alphafold_dir`, or `chai_dir`."
            )
        dev = inp.device or self.workspace.default_device
        prep_info: dict[str, object] | None = None
        if inp.boltz_dir:
            b_path = self.workspace.resolve_path(inp.boltz_dir, label="boltz_dir")
            loaded_obj: Any = Pose.from_boltz(
                b_path,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id,
            )
            pose = loaded_obj.pose
            op = "load_boltz"
            params: dict[str, object] = {"boltz_dir": str(b_path), "chains": inp.chains}
        elif inp.alphafold_dir:
            af_path = self.workspace.resolve_path(inp.alphafold_dir, label="alphafold_dir")
            loaded_obj = Pose.from_alphafold(
                af_path,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id,
            )
            pose = loaded_obj.pose
            op = "load_alphafold"
            params = {"alphafold_dir": str(af_path), "chains": inp.chains}
        elif inp.chai_dir:
            ch_path = self.workspace.resolve_path(inp.chai_dir, label="chai_dir")
            loaded_obj = Pose.from_chai(
                ch_path,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id,
            )
            pose = loaded_obj.pose
            op = "load_chai"
            params = {"chai_dir": str(ch_path), "chains": inp.chains}
        elif inp.path:
            if is_catcif_path(inp.path):
                arch_raw, entry_id = split_catcif_path(inp.path)
                arch_resolved = self.workspace.resolve_path(arch_raw, label="path")
                if inp.fix_structure:
                    raise ValueError(
                        "fix_structure=True is not supported directly on CatCIF URIs; load first then prep."
                    )
                catcif_uri = f"{arch_resolved}:{entry_id}"
                pose = Pose.from_file(
                    catcif_uri,
                    chains=inp.chains,
                    prepare_ligands=inp.prepare_ligands,
                    device=dev,
                    name=inp.pose_id or entry_id,
                    catcif_public_key=inp.catcif_public_key,
                    catcif_require_attested=inp.catcif_require_attested,
                )
                loaded_obj = pose
                op = "load_catcif"
                params = {
                    "path": catcif_uri,
                    "chains": inp.chains,
                    "prepare_ligands": inp.prepare_ligands,
                    "catcif_require_attested": inp.catcif_require_attested,
                }
            else:
                in_path = self.workspace.resolve_path(inp.path, label="path")
                if inp.fix_structure and inp.prepare_ligands:
                    raise ValueError(
                        "Cannot combine fix_structure=True with prepare_ligands=True in a single load_pose call "
                        "(PDBFixer removes non-protein heterogens unless keep_water/ligand handling is run separately). "
                        "Use prepare_ligands=True directly for clean protein-ligand mmCIF files, or fix_structure=True "
                        "for canonical protein structures."
                    )
                if inp.fix_structure:
                    prep_rep = prepare_structure(
                        in_path,
                        chains=inp.chains,
                        device=dev,
                        name=inp.pose_id or in_path.stem,
                    )
                    pose = prep_rep.pose
                    prep_info = prep_rep.to_dict()
                else:
                    pose = Pose.from_file(
                        in_path,
                        chains=inp.chains,
                        prepare_ligands=inp.prepare_ligands,
                        device=dev,
                        name=inp.pose_id or in_path.stem,
                    )
                loaded_obj = pose
                op = "load_file"
                params = {
                    "path": str(in_path),
                    "chains": inp.chains,
                    "prepare_ligands": inp.prepare_ligands,
                    "fix_structure": inp.fix_structure,
                }
        else:
            if inp.sequence is None:
                raise ValueError(
                    "sequence must be provided when no file/directory source is given."
                )
            pose = Pose.from_sequence(inp.sequence, device=dev, name=inp.pose_id or "seq_pose")
            loaded_obj = pose
            op = "from_sequence"
            params = {"sequence_len": len(inp.sequence)}

        entry = self.workspace.register(
            loaded_obj, pose_id=inp.pose_id, operation=op, params=params
        )
        ligs = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        data: dict[str, Any] = {
            "pose_id": entry.pose_id,
            "ledger_entry": entry.to_dict(),
            "ligands": ligs,
            "has_confidence_arrays": self.workspace.get_prediction(entry.pose_id) is not None,
        }
        if prep_info is not None:
            data["prep_report"] = prep_info
        return ToolResponse(
            ok=True,
            tool="load_pose",
            pose_id=entry.pose_id,
            summary=(
                f"Loaded pose_id=`{entry.pose_id}` ({pose.n_residues} residues, chains={pose.chains}, "
                f"ligands={ligs}, device={pose.device}, sha256={entry.sha256})."
            ),
            data=data,
            next_suggested_tools=(
                "diagnose_pose",
                "score_pose",
                "analyze_interface",
                "analyze_ligand",
            ),
        )

    def _handle_list_poses(self, _: ListPosesInput) -> ToolResponse:
        items = self.workspace.list_poses()
        return ToolResponse(
            ok=True,
            tool="list_poses",
            summary=f"Workspace holds {len(items)} active pose handle(s).",
            data={"poses": items, "ledger_length": len(self.workspace.ledger())},
        )

    def _handle_inspect_pose(self, inp: InspectPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        disulf = find_disulfides(pose)
        ligs = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        seqs = {ch: pose.sequence(ch) for ch in pose.chains}
        return ToolResponse(
            ok=True,
            tool="inspect_pose",
            pose_id=inp.pose_id,
            summary=f"`{inp.pose_id}`: {pose.n_residues} residues across chains {pose.chains}, {len(ligs)} ligand(s), {len(disulf)} disulfide(s).",
            data={
                "chains": pose.chains,
                "n_residues": pose.n_residues,
                "n_atoms": pose.n_atoms,
                "sequences": seqs,
                "ligands": ligs,
                "n_disulfides": len(disulf),
            },
            next_suggested_tools=("diagnose_pose", "analyze_interface", "developability"),
        )

    def _handle_save_pose(self, inp: SavePoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        safe_out = self.workspace.resolve_path(inp.output_path, label="output_path")
        out_path = pose.save(safe_out)
        return ToolResponse(
            ok=True,
            tool="save_pose",
            pose_id=inp.pose_id,
            summary=f"Saved `{inp.pose_id}` to `{out_path}`.",
            data={"output_path": str(out_path)},
        )

    def _handle_score_pose(self, inp: ScorePoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        sfxn = ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        bd = sfxn.score_breakdown(pose)
        data: dict[str, Any] = {"beta2016": bd.to_dict()}
        extra = ""
        if inp.include_openmm:
            omm_bd = OpenMMScoreFunction(solvent="gbn2").score_breakdown(pose)
            data["openmm_gbn2"] = omm_bd.to_dict()
            extra = f" | OpenMM GBn2={omm_bd.total_kcal_mol:.1f} kcal/mol"
        return ToolResponse(
            ok=True,
            tool="score_pose",
            pose_id=inp.pose_id,
            summary=f"`{inp.pose_id}` beta2016 total={bd.total:.2f} REU{extra}.",
            data=data,
            next_suggested_tools=("diagnose_pose", "relax_pose"),
        )

    def _handle_diagnose_pose(self, inp: DiagnosePoseInput) -> ToolResponse:
        pred = self.workspace.get_prediction(inp.pose_id)
        target: Any = pred if pred is not None else self.workspace.get(inp.pose_id)
        rep = DesignDoctor(
            interface=inp.interface,
            designable_chains=inp.designable_chains,
            pack_separated=inp.pack_separated,
            check_solvation=inp.check_solvation,
            check_antibody=inp.check_antibody,
            check_stability=inp.check_stability,
        ).diagnose(target)
        bucket = rep.failure_bucket()
        payload = rep.to_dict(detail=inp.detail)
        payload["failure_bucket"] = bucket.to_dict()
        if inp.detail == "summary":
            art_meta = self.workspace.store_artifact(
                f"{inp.pose_id}:diagnosis_tables",
                {
                    "pose_id": inp.pose_id,
                    "residue_energy_attribution": rep.residue_energy_attribution,
                    "rama_angles_deg": {
                        "phi_deg": rep.rama_report.phi_deg.tolist(),
                        "psi_deg": rep.rama_report.psi_deg.tolist(),
                        "omega_deg": rep.rama_report.omega_deg.tolist(),
                    },
                    "per_residue_packstat": rep.packstat_report.per_residue_packstat.tolist(),
                    "per_residue_sap_5a": rep.developability_report.per_residue_sap_5a.tolist(),
                    "per_residue_sap_10a": rep.developability_report.per_residue_sap_10a.tolist(),
                },
                kind="diagnosis_per_residue_tables",
            )
            payload["full_tables_artifact"] = art_meta
        top_defects = [f"{d.defect_type}@{','.join(d.residues)}" for d in rep.defects[:4]]
        guards: list[str] = []
        if rep.protected_anchors:
            guards.append(f"DO NOT MUTATE protected binding anchors: {rep.protected_anchors[:8]}.")
        guards.append(
            "In-silico scores are relative physical indicators, not wet-lab proof; verify edits with explain_diff and accept_improvement."
        )
        return ToolResponse(
            ok=True,
            tool="diagnose_pose",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` verdict={rep.overall_status.upper()} bucket={bucket.primary_bucket} "
                f"({rep.n_pass} pass, {rep.n_warn} warn, {rep.n_fail} fail); "
                f"protected_anchors={rep.protected_anchors[:5]}; top_defects={top_defects}."
            ),
            data=payload,
            next_suggested_tools=("repair_pose", "relax_pose", "alanine_scan"),
            guardrails=tuple(guards),
        )

    def _handle_explain_diff(self, inp: ExplainDiffInput) -> ToolResponse:
        p0 = self.workspace.get(inp.before_pose_id)
        p1 = self.workspace.get(inp.after_pose_id)
        rep = explain_diff(p0, p1)
        return ToolResponse(
            ok=True,
            tool="explain_diff",
            pose_id=inp.after_pose_id,
            summary=(
                f"Diff `{inp.before_pose_id}` -> `{inp.after_pose_id}`: "
                f"dE={rep.delta_total_score:+.2f} REU, clashes={rep.delta_clashes:+d}, "
                f"H-bonds={rep.n_hbonds_before}->{rep.n_hbonds_after}, "
                f"mutations={rep.mutated_residues}."
            ),
            data=rep.to_dict(),
        )

    def _handle_repair_pose(self, inp: RepairPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = DesignRepairer(
            interface=inp.interface,
            designable_chains=inp.designable_chains,
            max_sites=inp.max_sites,
            max_mutations_to_apply=inp.max_mutations,
            relax_after=inp.relax_after,
        ).repair(pose)
        entry = self.workspace.register(
            rep.repaired_pose,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_repaired",
            parent_id=inp.pose_id,
            operation="repair_pose",
            params={"interface": inp.interface, "max_mutations": inp.max_mutations},
            metrics={"total_score": rep.after_diagnosis.score_breakdown.total},
        )
        return ToolResponse(
            ok=True,
            tool="repair_pose",
            pose_id=entry.pose_id,
            summary=(
                f"Repaired `{inp.pose_id}` -> `{entry.pose_id}`: tested {len(rep.tested_candidates)} candidates, "
                f"applied {len(rep.applied_repairs)} mutation(s), dE={rep.delta_total_score:+.2f} REU, "
                f"failed gates {rep.before_diagnosis.n_fail} -> {rep.after_diagnosis.n_fail}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("explain_diff", "diagnose_pose", "save_pose"),
        )

    def _handle_mutate_pose(self, inp: MutatePoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        # Foolproof guardrails: refuse mutating small-molecule ligands or structural disulfide cysteines
        res_by_lbl = {r.pdb_label: r for r in pose.residues}
        target_res = res_by_lbl.get(inp.target.strip())
        if target_res is not None:
            if pose.ligand_mask[target_res.index] or not target_res.is_polymer:
                raise ValueError(
                    f"Refusing to mutate non-polymer/ligand residue `{inp.target}` ({target_res.res_name}). "
                    "Use `analyze_ligand` to inspect ligand contacts instead."
                )
            if not inp.allow_disulfide_mutation:
                ds_idx = {b.res_i for b in find_disulfides(pose)} | {
                    b.res_j for b in find_disulfides(pose)
                }
                if target_res.index in ds_idx:
                    raise ValueError(
                        f"Refusing to mutate structural disulfide cysteine `{inp.target}` "
                        "(breaking a disulfide destabilizes the fold). Pass `allow_disulfide_mutation=True` "
                        "only if disulfide removal is explicitly intended."
                    )
        mut = MutateResidueMover(inp.target, inp.new_aa, repack_radius=inp.repack_radius).apply(
            pose
        )
        entry = self.workspace.register(
            mut,
            pose_id=inp.output_pose_id
            or f"{inp.pose_id}_{inp.target.replace(':', '')}{inp.new_aa}",
            parent_id=inp.pose_id,
            operation="mutate_pose",
            params={"target": inp.target, "new_aa": inp.new_aa, "repack_radius": inp.repack_radius},
        )
        return ToolResponse(
            ok=True,
            tool="mutate_pose",
            pose_id=entry.pose_id,
            summary=f"Mutated `{inp.pose_id}` at {inp.target} -> {inp.new_aa}, stored as `{entry.pose_id}`.",
            data={"ledger_entry": entry.to_dict()},
            next_suggested_tools=("explain_diff", "diagnose_pose", "analyze_interface"),
            guardrails=(
                f"Always verify `{entry.pose_id}` against `{inp.pose_id}` using `explain_diff` and `accept_improvement` before advancing.",
            ),
        )

    def _handle_relax_pose(self, inp: RelaxPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        sfxn = ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        e0 = sfxn.score(pose)
        if inp.engine.lower() == "fastrelax":
            fr_mover = FastRelaxMover(sfxn, num_repeats=inp.repeats, constrain_ca=inp.constrain_ca)
            rel = fr_mover.apply(pose)
            constrain_ca_applied = fr_mover.last_constrain_ca_applied
            constraint_weight = fr_mover.last_constraint_weight
            restraint_atoms_applied = "ca" if constrain_ca_applied else "none"
        elif inp.engine.lower() == "openmm":
            omm_mover = OpenMMRelaxMover(
                solvent="gbn2",
                restraint_atoms="ca" if inp.constrain_ca else "none",
            )
            rel = omm_mover.apply(pose)
            constrain_ca_applied = omm_mover.last_restraint_applied
            constraint_weight = omm_mover.restraint_k_kcal_mol_a2 if constrain_ca_applied else 0.0
            restraint_atoms_applied = omm_mover.restraint_atoms if constrain_ca_applied else "none"
        else:
            raise ValueError(
                f"Unknown relax engine {inp.engine!r}; expected 'fastrelax' or 'openmm'."
            )
        e1 = sfxn.score(rel)
        entry = self.workspace.register(
            rel,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_relaxed",
            parent_id=inp.pose_id,
            operation=f"relax_{inp.engine.lower()}",
            params={
                "repeats": inp.repeats,
                "constrain_ca": inp.constrain_ca,
                "constrain_ca_applied": constrain_ca_applied,
                "constraint_weight": constraint_weight,
                "restraint_atoms": restraint_atoms_applied,
            },
            metrics={"total_score": e1},
        )
        return ToolResponse(
            ok=True,
            tool="relax_pose",
            pose_id=entry.pose_id,
            summary=f"Relaxed `{inp.pose_id}` -> `{entry.pose_id}` ({inp.engine}): {e0:.2f} -> {e1:.2f} REU.",
            data={"score_before": e0, "score_after": e1, "ledger_entry": entry.to_dict()},
            next_suggested_tools=("diagnose_pose", "explain_diff", "analyze_interface"),
        )

    def _handle_analyze_interface(self, inp: AnalyzeInterfaceInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = InterfaceAnalyzer(
            inp.interface,
            pack_separated=inp.pack_separated,
            n_pack_replicates=inp.replicates,
            compute_openmm_mmgbsa=inp.compute_openmm_mmgbsa,
        ).analyze(pose)
        return ToolResponse(
            ok=True,
            tool="analyze_interface",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` ({inp.interface}): dG_sep={rep.dG_separated:.2f} REU, "
                f"dSASA={rep.dSASA_int:.0f} A^2, Sc={rep.sc_value:.3f}, "
                f"packstat={rep.interface_packstat:.2f}, H-bonds={rep.interface_hbonds}, "
                f"dBUNS={rep.delta_unsat_hbonds}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("diagnose_pose", "alanine_scan", "repair_pose"),
        )

    def _handle_alanine_scan(self, inp: AlanineScanInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        res = AlanineScanner(interface=inp.interface, n_replicates=inp.replicates).scan(pose)
        top = [r.to_dict() for r in res[: inp.top_k]]
        n_hot = sum(1 for r in res if r.is_hotspot)
        return ToolResponse(
            ok=True,
            tool="alanine_scan",
            pose_id=inp.pose_id,
            summary=f"Scanned {len(res)} interface residues on `{inp.pose_id}`: found {n_hot} hotspot(s) (ddG >= 1.0 REU).",
            data={"n_scanned": len(res), "n_hotspots": n_hot, "top_hotspots": top},
            next_suggested_tools=("diagnose_pose", "mutate_pose"),
        )

    def _handle_analyze_ligand(self, inp: AnalyzeLigandInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = LigandInterfaceAnalyzer(
            ligand_resname=inp.ligand_resname,
            compute_strain=inp.compute_strain,
        ).analyze(pose)
        return ToolResponse(
            ok=True,
            tool="analyze_ligand",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` ligand {rep.ligand_resname}: dG_cross={rep.dG_cross:.2f} REU, "
                f"LE={rep.ligand_efficiency:.2f}, buried={100 * rep.ligand_buried_fraction:.1f}%, "
                f"Sc={rep.sc_value:.3f}, HB={len(rep.interactions.hbonds)}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("diagnose_pose", "relax_pose"),
        )

    def _handle_developability(self, inp: DevelopabilityInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = compute_developability(pose, ph=inp.ph)
        return ToolResponse(
            ok=True,
            tool="developability",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` (pH {inp.ph}): pI={rep.isoelectric_point:.2f}, "
                f"netQ={rep.net_charge:+.2f}, SAP_5A_max={rep.sap_max_5a:.3f}, "
                f"exposed_high_risk_liabilities={rep.n_exposed_high_risk_liabilities}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("repair_pose", "mutate_pose"),
        )

    def _handle_dock_pose(self, inp: DockPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        res = DockingRefiner(inp.interface, n_decoys=inp.n_decoys).run(pose)
        best = res.best
        entry = self.workspace.register(
            best.pose,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_docked",
            parent_id=inp.pose_id,
            operation="dock_pose",
            params={"interface": inp.interface, "n_decoys": inp.n_decoys},
            metrics={"dG_separated": best.dG_separated, "sc_value": best.sc_value},
        )
        return ToolResponse(
            ok=True,
            tool="dock_pose",
            pose_id=entry.pose_id,
            summary=(
                f"Docked `{inp.pose_id}` ({inp.n_decoys} decoys) -> best `{entry.pose_id}`: "
                f"dG_sep={best.dG_separated:.2f} REU, Sc={best.sc_value:.3f}, DockQ={best.dockq_to_ref:.3f}."
            ),
            data=res.to_dict(),
            next_suggested_tools=("diagnose_pose", "explain_diff", "save_pose"),
        )

    def _handle_campaign_rank(self, inp: CampaignRankInput) -> ToolResponse:
        # Preserve PredictedComplex (PAE/pLDDT) arrays so confidence gates are NEVER silently dropped!
        items = [self.workspace.get_pose_or_complex(pid) for pid in inp.pose_ids]
        rep = CampaignAnalyzer(interface=inp.interface).analyze_poses(items)
        top_bottle = rep.bottlenecks[0].gate_name if rep.bottlenecks else "none"
        return ToolResponse(
            ok=True,
            tool="campaign_rank",
            summary=(
                f"Ranked {rep.n_designs} designs: {len(rep.pareto_front)} on Pareto front "
                f"({[e.name for e in rep.pareto_front[:5]]}); top bottleneck gate: `{top_bottle}`."
            ),
            data=rep.to_dict(),
            next_suggested_tools=(
                "shortlist_diverse",
                "select_hit_portfolio",
                "diagnose_pose",
                "repair_pose",
            ),
        )

    def _handle_make_decoys(self, inp: MakeDecoysInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        kinds_typed: list[DecoyKind] = list(inp.kinds)
        decoys = make_decoys(
            pose,
            interface=inp.interface,
            kinds=kinds_typed,
            n_per_kind=inp.n_per_kind,
            repack=inp.repack,
            seed=inp.seed,
        )
        decoy_ids: list[str] = []
        decoy_meta: list[dict[str, object]] = []
        for dec in decoys:
            entry = self.workspace.register(
                dec.pose,
                pose_id=dec.pose.name,
                parent_id=inp.pose_id,
                operation=f"make_decoy_{dec.kind}",
                params={
                    "kind": dec.kind,
                    "interface": inp.interface,
                    "n_mutations": dec.n_mutations,
                },
            )
            decoy_ids.append(entry.pose_id)
            meta = dec.to_dict()
            meta["pose_id"] = entry.pose_id
            decoy_meta.append(meta)
        return ToolResponse(
            ok=True,
            tool="make_decoys",
            pose_id=inp.pose_id,
            summary=f"Generated {len(decoy_ids)} adversarial decoy(s) from `{inp.pose_id}` across kinds {inp.kinds}.",
            data={"decoy_pose_ids": decoy_ids, "decoys": decoy_meta},
            next_suggested_tools=("certify_descriptor", "campaign_rank"),
        )

    def _handle_certify_descriptor(self, inp: CertifyDescriptorInput) -> ToolResponse:
        controls = [self.workspace.get(pid) for pid in inp.control_pose_ids]
        decoys = [self.workspace.get(pid) for pid in inp.decoy_pose_ids]
        m = inp.metric.strip()
        iface_metrics = {"sc_value", "dG_separated", "dG_cross", "delta_unsat_hbonds"}
        if m in iface_metrics and not inp.interface:
            raise ValueError(f"Metric {m!r} requires `interface` (e.g. 'E_I').")

        higher_map: dict[str, bool] = {
            "total_score": False,
            "clashscore": False,
            "packstat": True,
            "sc_value": True,
            "dG_separated": False,
            "dG_cross": False,
            "delta_unsat_hbonds": False,
        }
        if m not in higher_map:
            raise ValueError(f"Unknown metric {m!r}. Supported: {sorted(higher_map.keys())}.")

        def _eval(p: Pose) -> float:
            if m == "total_score":
                return ScoreFunction.beta2016(device=p.device, param_db=p.param_db).score(p)
            if m == "clashscore":
                return compute_clashscore(p).clashscore
            if m == "packstat":
                return compute_void_packing_score(p).packstat
            if inp.interface is None:
                raise ValueError(f"Metric {m!r} requires `interface` to be specified.")
            if m == "sc_value":
                pa, pb = parse_interface_spec(p, inp.interface)
                return compute_shape_complementarity(p, list(pa), list(pb)).sc
            rep = InterfaceAnalyzer(inp.interface, pack_separated=False).analyze(p)
            return float(getattr(rep, m))

        cert = certify(
            _eval,
            controls,
            decoys,
            descriptor_name=m,
            target_fpr=inp.target_fpr,
            higher_is_better=higher_map[m],
            min_samples_per_class=inp.min_samples_per_class,
        )
        return ToolResponse(
            ok=True,
            tool="certify_descriptor",
            summary=(
                f"Certify `{m}`: verdict={cert.verdict.upper()}, AUC={cert.auc:.3f} "
                f"(95% CI [{cert.auc_ci95_low:.3f}, {cert.auc_ci95_high:.3f}]), "
                f"BEDROC(20)={cert.bedroc_20:.3f}, p={cert.permutation_p_value:.3g}."
            ),
            data=cert.to_dict(),
            next_suggested_tools=("campaign_rank", "shortlist_diverse"),
        )

    def _handle_score_interface_ensemble(self, inp: ScoreInterfaceEnsembleInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        ens = interface_score_ensemble(
            pose,
            inp.interface,
            n=inp.n,
            pack_separated=inp.pack_separated,
        )
        return ToolResponse(
            ok=True,
            tool="score_interface_ensemble",
            pose_id=inp.pose_id,
            summary=(
                f"Ensemble ({inp.n} draws) `{inp.pose_id}` ({inp.interface}): "
                f"dG_sep median={ens.dG_separated_median:.2f} (IQR={ens.dG_separated_iqr:.2f}), "
                f"joint convergence={100.0 * ens.joint_convergence_rate:.1f}%."
            ),
            data=ens.to_dict(),
            next_suggested_tools=("diagnose_pose", "repair_pose"),
        )

    def _handle_shortlist_diverse(self, inp: ShortlistDiverseInput) -> ToolResponse:
        # Preserve PredictedComplex (PAE/pLDDT) arrays AND full DEFAULT_HARD_VETOES (SAP + liabilities + clashscore)!
        items = [self.workspace.get_pose_or_complex(pid) for pid in inp.pose_ids]
        raw_poses = [self.workspace.get(pid) for pid in inp.pose_ids]
        camp = CampaignAnalyzer(interface=inp.interface).analyze_poses(items)
        vetoes = dict(DEFAULT_HARD_VETOES)
        vetoes["clashscore"] = ("<=", inp.max_clashscore)
        sl = select_diverse_shortlist(
            camp,
            poses=raw_poses,
            k=inp.k,
            hard_vetoes=vetoes,
            tm_threshold=inp.tm_threshold,
            seq_id_threshold=inp.seq_id_threshold,
        )
        return ToolResponse(
            ok=True,
            tool="shortlist_diverse",
            summary=(
                f"Shortlisted {len(sl.selected)}/{inp.k} diverse candidates from {sl.n_input} designs "
                f"({sl.n_vetoed} vetoed, {sl.n_clusters} clusters): {[s.name for s in sl.selected]}."
            ),
            data=sl.to_dict(),
            next_suggested_tools=("select_hit_portfolio", "score_interface_ensemble", "save_pose"),
        )

    def _handle_analyze_antibody(self, inp: AnalyzeAntibodyInput) -> ToolResponse:
        pose_or_pred = self.workspace.get_pose_or_complex(inp.pose_id)
        rep = analyze_antibody_interface(
            pose_or_pred,
            antibody_chains=inp.antibody_chains,
            antigen_chains=inp.antigen_chains,
            target_epitope=inp.target_epitope,
            contact_cutoff=inp.contact_cutoff,
            ph=inp.ph,
        )
        return ToolResponse(
            ok=True,
            tool="analyze_antibody",
            pose_id=inp.pose_id,
            summary=(
                f"Antibody audit `{inp.pose_id}` ({rep.modality}): "
                f"CDR contacts={100.0 * rep.cdr_contact_fraction:.1f}% ({rep.n_cdr_contacts}/{rep.n_total_binder_contacts}), "
                f"CDR helix={100.0 * rep.cdr_helix_fraction:.1f}%, TAP red_flags={rep.tap.n_red_flags}, "
                f"CDR liabilities={len(rep.cdr_exposed_liabilities)}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("diagnose_pose", "repair_pose", "analyze_interface"),
        )

    def _handle_analyze_stability(self, inp: AnalyzeStabilityInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        _, eff_binder = _resolve_interface_or_chains(pose, inp.interface, None, inp.binder_chains)
        if inp.unbound_pose_id is not None:
            unbound = self.workspace.get(inp.unbound_pose_id)
            b_chains = eff_binder if eff_binder else pose.chains
            rep = analyze_bound_vs_unbound(pose, unbound, binder_chains=b_chains)
            return ToolResponse(
                ok=True,
                tool="analyze_stability",
                pose_id=inp.pose_id,
                summary=(
                    f"Bound vs unbound stability `{inp.pose_id}` vs `{inp.unbound_pose_id}`: "
                    f"CA-RMSD={rep.ca_rmsd_A:.2f} A, TM={rep.tm_score:.3f}, "
                    f"dE_reorg={rep.reorganization_strain.value:+.2f} {rep.reorganization_strain.unit}, "
                    f"verdict={rep.verdict}."
                ),
                data=rep.to_dict(),
                next_suggested_tools=("diagnose_pose", "relax_pose"),
            )
        mono = analyze_monomer_stability(pose)
        return ToolResponse(
            ok=True,
            tool="analyze_stability",
            pose_id=inp.pose_id,
            summary=(
                f"Monomer stability `{inp.pose_id}`: score/res={mono.energy_per_residue_reu:.2f} REU, "
                f"packstat={mono.packstat:.3f}, clashscore={mono.clashscore:.2f}, verdict={mono.verdict}."
            ),
            data=mono.to_dict(),
            next_suggested_tools=("diagnose_pose", "developability"),
        )

    def _handle_check_specificity(self, inp: CheckSpecificityInput) -> ToolResponse:
        rep = compute_specificity_margin(
            inp.on_target_scores,
            inp.off_target_scores,
            target_name=inp.design_name,
            metric_name=inp.metric_name,
            higher_is_better=inp.higher_is_better,
            min_margin=inp.margin_threshold,
        )
        z_str = f"{rep.z_margin:+.2f}" if rep.z_margin is not None else "n/a"
        return ToolResponse(
            ok=True,
            tool="check_specificity",
            summary=(
                f"Specificity `{inp.design_name}` ({inp.metric_name}): "
                f"Delta_spec={rep.delta_spec:+.3f} vs worst off-target `{rep.worst_off_target}` "
                f"(Z={z_str}, verdict={rep.verdict})."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("campaign_rank", "shortlist_diverse"),
        )

    def _handle_dbtl_advise(self, inp: DBTLAdviseInput) -> ToolResponse:
        ledger_p = (
            self.workspace.resolve_path(inp.ledger_path, label="ledger_path")
            if inp.ledger_path
            else None
        )
        ledger = DBTLLedger(ledger_p) if ledger_p is not None else DBTLLedger()
        for d in inp.designs:
            ledger.register_design(
                d.design_id,
                round_id=d.round_id,
                sequence=d.sequence,
                features=d.features,
                failure_bucket=d.failure_bucket,
                in_silico_passed=d.in_silico_passed,
            )
        for a in inp.assays:
            ledger.record_assay(
                a.design_id,
                inp.assay_name,
                a.value,
                higher_is_better=a.higher_is_better,
                censoring=a.censoring,
                outcome_status=a.outcome_status,
                is_hit=a.is_hit,
                hit_threshold=a.hit_threshold,
            )
        audit_dict: dict[str, object] | None = None
        audit_warning: str | None = None
        try:
            audit_rep = ledger.audit_in_silico_judges(inp.assay_name, n_bootstrap=200)
            audit_dict = audit_rep.to_dict()
        except ValueError as exc:
            audit_warning = str(exc)

        al_dict: dict[str, object] | None = None
        untested = ledger.untested_designs(inp.assay_name)
        if untested:
            advisor = ActiveLearningAdvisor(
                acquisition=inp.acquisition, log_transform=inp.log_transform
            )
            al_rep = advisor.propose_next_round(
                ledger,
                inp.assay_name,
                batch_size=min(inp.batch_size, len(untested)),
            )
            al_dict = al_rep.to_dict()

        props = al_dict.get("proposals") if isinstance(al_dict, dict) else None
        n_prop = len(props) if isinstance(props, list) else 0
        guards: list[str] = []
        if audit_warning:
            guards.append(f"Prospective judge audit skipped: {audit_warning}")
        if not inp.ledger_path:
            guards.append("Pass `ledger_path` to persist DBTL designs/assays across sessions.")
        return ToolResponse(
            ok=True,
            tool="dbtl_advise",
            summary=(
                f"DBTL analysis for `{inp.assay_name}`: {len(inp.assays)} wet-lab readout(s), "
                f"{len(untested)} untested candidate(s), proposed {n_prop} next-round design(s)."
            ),
            data={
                "prospective_audit": audit_dict,
                "audit_warning": audit_warning,
                "active_learning": al_dict,
            },
            next_suggested_tools=("plan_next_action", "diagnose_pose", "repair_pose"),
            guardrails=tuple(guards),
        )

    def _handle_analyze_solvation(self, inp: AnalyzeSolvationInput) -> ToolResponse:
        pose_or_pred = self.workspace.get_pose_or_complex(inp.pose_id)
        rep = analyze_interface_solvation(
            pose_or_pred, inp.interface, grid_spacing=inp.grid_spacing
        )
        return ToolResponse(
            ok=True,
            tool="analyze_solvation",
            pose_id=inp.pose_id,
            summary=(
                f"Solvation `{inp.pose_id}` ({inp.interface}): apolar={rep.apolar_burial_gain.value:+.2f}, "
                f"polar_penalty={rep.polar_desolvation_penalty.value:+.2f} kcal/mol, "
                f"bridging_waters={rep.n_bridging_waters}, frustrated_cavities={rep.n_frustrated_cavity_waters}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("diagnose_pose", "repair_pose"),
        )

    def _handle_steer_pose(self, inp: SteerPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        guide = PhysicsSteeringGuide.from_pose(
            pose,
            interface=inp.interface,
            target_epitope=inp.target_epitope,
            weights=SteeringWeights(),
            device=pose.device,
        )
        rep = guide.steer_pose(
            pose,
            n_steps=inp.n_steps,
            lr=inp.lr,
            tether_weight=inp.tether_weight,
        )
        entry = self.workspace.register(
            rep.steered_pose,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_steered",
            parent_id=inp.pose_id,
            operation="steer_pose",
            params={"n_steps": inp.n_steps, "lr": inp.lr, "interface": inp.interface},
        )
        return ToolResponse(
            ok=True,
            tool="steer_pose",
            pose_id=entry.pose_id,
            summary=(
                f"Steered `{inp.pose_id}` -> `{entry.pose_id}` ({inp.n_steps} steps): "
                f"loss {rep.initial_loss:.3f} -> {rep.final_loss:.3f} "
                f"(max disp={rep.max_atom_displacement_A:.2f} A)."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("explain_diff", "diagnose_pose"),
        )

    def _handle_analyze_ph_switch(self, inp: AnalyzePHSwitchInput) -> ToolResponse:
        pose_or_pred = self.workspace.get_pose_or_complex(inp.pose_id)
        rep = analyze_ph_switch(
            pose_or_pred,
            inp.interface,
            ph_high=inp.ph_high,
            ph_low=inp.ph_low,
        )
        return ToolResponse(
            ok=True,
            tool="analyze_ph_switch",
            pose_id=inp.pose_id,
            summary=(
                f"pH switch `{inp.pose_id}` ({inp.interface}, pH {inp.ph_high}->{inp.ph_low}): "
                f"ddG={rep.ddg_ph_switch.value:+.3f} kcal/mol, interface His={rep.n_interface_histidines}, "
                f"acid_releasing={rep.is_acid_releasing_switch}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("mutate_pose", "diagnose_pose"),
        )

    def _handle_score_mlip(self, inp: ScoreMLIPInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        mlip = MLIPScoreFunction(device=pose.device)
        is_proxy = isinstance(mlip.backend, AnalyticalNonbondedBackend)
        guards: tuple[str, ...] = (
            (
                "Using built-in AnalyticalNonbondedBackend (classical soft-core LJ+Coulomb proxy); "
                "plug MACE-OFF/UMA/ORB via ASECalculatorBackend for quantum-grade DFT accuracy.",
            )
            if is_proxy
            else ()
        )
        if inp.interface:
            brep = mlip.score_binding(pose, inp.interface)
            payload = brep.to_dict()
            payload["is_classical_proxy"] = is_proxy
            return ToolResponse(
                ok=True,
                tool="score_mlip",
                pose_id=inp.pose_id,
                summary=(
                    f"MLIP (`{brep.backend_name}`) `{inp.pose_id}` ({inp.interface}): "
                    f"dG_bind={brep.dG_bind.value:+.2f} kcal/mol."
                ),
                data=payload,
                next_suggested_tools=("diagnose_pose", "analyze_solvation"),
                guardrails=guards,
            )
        rep = mlip.score_pose(pose, total_charge=inp.total_charge)
        payload = rep.to_dict()
        payload["is_classical_proxy"] = is_proxy
        return ToolResponse(
            ok=True,
            tool="score_mlip",
            pose_id=inp.pose_id,
            summary=(
                f"MLIP (`{rep.backend_name}`) `{inp.pose_id}`: "
                f"E={rep.energy.value:+.2f} kcal/mol, fmax={rep.fmax_kcal_mol_A:.2f} kcal/(mol*A)."
            ),
            data=payload,
            next_suggested_tools=("steer_pose", "relax_pose"),
            guardrails=guards,
        )

    def _handle_plan_next_action(self, inp: PlanNextActionInput) -> ToolResponse:
        beliefs = [
            CandidateBelief(
                candidate_id=c.candidate_id,
                mean_utility=c.mean_utility,
                std_utility=c.std_utility,
                is_vetoed=c.is_vetoed,
            )
            for c in inp.candidates
        ]
        actions = [
            ActionSpec(
                action_id=a.action_id,
                action_kind=a.action_kind,
                candidate_id=a.candidate_id,
                cost_usd=a.cost_usd,
                turnaround_hours=a.turnaround_hours,
                measurement_noise_std=a.measurement_noise_std,
                description=a.description,
            )
            for a in inp.actions
        ]
        rep = plan_next_action(
            beliefs,
            actions,
            budget_usd=inp.budget_usd,
            time_cost_per_hour_usd=inp.time_cost_per_hour_usd,
            min_voi_per_effective_cost=inp.min_voi_per_effective_cost,
        )
        summary = (
            f"VoI Planner: STOP ({rep.stop_reason})"
            if rep.should_stop
            else (
                f"VoI Planner: run `{rep.recommended_action.action.action_id}` "
                f"(`{rep.recommended_action.action.action_kind}` on `{rep.recommended_action.action.candidate_id}`, "
                f"EVPPI={rep.recommended_action.evppi_utility_gain:.4f}, VoI/USD={rep.recommended_action.voi_per_usd:.5f})."
                if rep.recommended_action
                else "VoI Planner completed."
            )
        )
        return ToolResponse(
            ok=True,
            tool="plan_next_action",
            summary=summary,
            data=rep.to_dict(),
            next_suggested_tools=("dbtl_advise", "save_workspace"),
        )

    def _handle_route_to_assay(self, inp: RouteToAssayInput) -> ToolResponse:
        if bool(inp.pose_id) == bool(inp.sequence):
            raise ValueError("Provide exactly one of `pose_id` or `sequence`.")
        target: Any = self.workspace.get(inp.pose_id) if inp.pose_id else inp.sequence
        rep = route_to_assay(
            target,
            is_cyclic=inp.is_cyclic,
            has_noncanonical_aa=inp.has_noncanonical_aa,
        )
        return ToolResponse(
            ok=True,
            tool="route_to_assay",
            pose_id=inp.pose_id,
            summary=(
                f"Assay routing ({rep.modality}, {rep.total_length} aa): primary=`{rep.primary_route}`, "
                f"cost={rep.cost_class}, turnaround={rep.turnaround_class}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("developability", "analyze_antibody"),
        )

    def _handle_accept_improvement(self, inp: AcceptImprovementInput) -> ToolResponse:
        policy = SelectionPolicy(
            primary_rules=tuple(
                MetricRule(
                    name=r.name,
                    direction=r.direction,
                    min_gain=r.min_gain,
                    max_regression=r.max_regression,
                )
                for r in inp.primary_rules
            ),
            orthogonal_rules=tuple(
                MetricRule(
                    name=r.name,
                    direction=r.direction,
                    min_gain=r.min_gain,
                    max_regression=r.max_regression,
                )
                for r in inp.orthogonal_rules
            ),
            vetoes=tuple(VetoRule(name=v.name, op=v.op, threshold=v.threshold) for v in inp.vetoes),
            require_n_orthogonal_non_regressing=inp.require_n_orthogonal_non_regressing,
            require_n_orthogonal_improving=inp.require_n_orthogonal_improving,
            reject_if_missing_orthogonal=inp.reject_if_missing_orthogonal,
        )
        rep = accept_improvement(inp.baseline, inp.candidate, policy)
        return ToolResponse(
            ok=True,
            tool="accept_improvement",
            summary=(
                f"Acceptance decision: {'ACCEPTED' if rep.accepted else 'REJECTED'} "
                f"(goodhart_warning={rep.goodhart_warning}): {'; '.join(rep.reasons[:2])}"
            ),
            data=rep.to_dict(),
            next_suggested_tools=("campaign_rank", "plan_next_action"),
        )

    def _handle_save_workspace(self, inp: SaveWorkspaceInput) -> ToolResponse:
        snap_dir = self.workspace.save_snapshot(inp.directory)
        return ToolResponse(
            ok=True,
            tool="save_workspace",
            summary=f"Saved durable workspace snapshot ({len(self.workspace.list_poses())} poses, {len(self.workspace.ledger())} ledger steps) to `{snap_dir}`.",
            data={
                "snapshot_directory": str(snap_dir),
                "n_poses": len(self.workspace.list_poses()),
                "n_ledger_entries": len(self.workspace.ledger()),
            },
            next_suggested_tools=("load_workspace", "list_poses"),
        )

    def _handle_load_workspace(self, inp: LoadWorkspaceInput) -> ToolResponse:
        prev_ids = [str(p["pose_id"]) for p in self.workspace.list_poses()]
        restored = AgentWorkspace.load_snapshot(
            inp.directory,
            device=inp.device,
            sandbox_root=self.workspace.sandbox_root,
        )
        # Update existing AgentWorkspace in-place so external references stay attached!
        self.workspace.default_device = restored.default_device
        self.workspace._poses = restored._poses
        self.workspace._predictions = restored._predictions
        self.workspace._ledger = restored._ledger
        self.workspace._counter = restored._counter
        poses = self.workspace.list_poses()
        guards: tuple[str, ...] = (
            (f"Replaced {len(prev_ids)} previously loaded pose(s) in-place: {prev_ids}.",)
            if prev_ids
            else ()
        )
        return ToolResponse(
            ok=True,
            tool="load_workspace",
            summary=f"Restored durable workspace snapshot from `{inp.directory}` ({len(poses)} pose(s), {len(self.workspace.ledger())} ledger step(s)).",
            data={
                "poses": poses,
                "n_ledger_entries": len(self.workspace.ledger()),
                "replaced_pose_ids": prev_ids,
            },
            next_suggested_tools=("list_poses", "diagnose_pose"),
            guardrails=guards,
        )

    def _handle_drop_pose(self, inp: DropPoseInput) -> ToolResponse:
        removed = self.workspace.drop(inp.pose_id)
        if not removed:
            raise KeyError(
                f"Unknown pose_id {inp.pose_id!r}. Active handles: {[p['pose_id'] for p in self.workspace.list_poses()]}"
            )
        return ToolResponse(
            ok=True,
            tool="drop_pose",
            pose_id=inp.pose_id,
            summary=f"Dropped `{inp.pose_id}` from active memory (SHA-256 provenance ledger preserved).",
            data={"dropped": True, "remaining_poses": len(self.workspace.list_poses())},
            next_suggested_tools=("list_poses",),
        )

    def _handle_select_hit_portfolio(self, inp: SelectHitPortfolioInput) -> ToolResponse:
        pose_map: dict[str, Pose] | None = None
        if inp.pose_ids:
            pose_map = {pid: self.workspace.get(pid) for pid in inp.pose_ids}
        rep = select_hit_portfolio(
            inp.hit_probabilities,
            k=inp.k,
            poses=pose_map,
            sequences=inp.sequences,
            correlation=inp.correlation,
        )
        return ToolResponse(
            ok=True,
            tool="select_hit_portfolio",
            summary=(
                f"Selected {len(rep.selected)}/{inp.k} diverse designs: {[c.name for c in rep.selected]} "
                f"| Order-invariant Gaussian-copula P(>=1 hit) = {100.0 * rep.prob_at_least_one_hit:.1f}%."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("plan_next_action", "route_to_assay"),
            guardrails=(
                "Joint P(>=1 hit) assumes input hit_probabilities are calibrated on prospective/held-out data; raw uncalibrated scores are relative rankings only.",
            ),
        )

    def _handle_plan_funnel(self, inp: PlanFunnelInput) -> ToolResponse:
        rungs = [
            FunnelRung(
                name=r.name,
                total_draws=r.total_draws,
                threshold=r.threshold,
                acceptance=r.acceptance,
                sigma_w=r.sigma_w,
                z_margin=r.z_margin,
            )
            for r in inp.rungs
        ]
        rep = plan_funnel(
            rungs,
            true_positive_mean=inp.true_positive_mean,
            sigma_w=inp.sigma_w,
            default_threshold=inp.default_threshold,
            higher_is_better=inp.higher_is_better,
            default_acceptance=inp.default_acceptance,
            lcb_alpha=inp.lcb_alpha,
        )
        return ToolResponse(
            ok=True,
            tool="plan_funnel",
            summary=(
                f"Funnel plan ({len(rep.rungs)} rungs, sigma_w={rep.sigma_w:.3f}): "
                f"expected cumulative TP recall={100.0 * rep.expected_cumulative_recall:.1f}% "
                f"(FNR={100.0 * rep.expected_false_negative_rate:.1f}%, warnings={len(rep.warnings)})."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("score_interface_ensemble", "plan_next_action"),
            guardrails=rep.warnings,
        )

    def _handle_check_ranking_fragility(self, inp: CheckRankingFragilityInput) -> ToolResponse:
        rep = check_ranking_fragility(
            inp.scores_by_condition,
            top_k=inp.top_k,
            higher_is_better=inp.higher_is_better,
        )
        return ToolResponse(
            ok=True,
            tool="check_ranking_fragility",
            summary=(
                f"Ranking fragility ({len(rep.conditions)} conditions, top-{rep.top_k}): "
                f"mean Kendall tau={rep.mean_pairwise_kendall_tau:.3f}, top-k Jaccard={rep.mean_top_k_jaccard:.3f}, "
                f"robust_core={list(rep.robust_core_candidates)}, fragile={list(rep.fragile_candidates)}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("plan_next_action", "shortlist_diverse"),
        )

    def _handle_guided_triage(self, inp: GuidedTriageInput) -> ToolResponse:
        """One-call foolproof Glass-Box autopilot guiding even weak LLMs to scientifically valid decisions."""
        # 1. Resolve or load structure handle cleanly
        sources = [bool(inp.path), bool(inp.boltz_dir), bool(inp.alphafold_dir)]
        if sum(sources) > 1:
            raise ValueError("Provide at most one of `path`, `boltz_dir`, or `alphafold_dir`.")
        if sum(sources) == 1:
            load_resp = self._handle_load_pose(
                LoadPoseInput(
                    path=inp.path,
                    boltz_dir=inp.boltz_dir,
                    alphafold_dir=inp.alphafold_dir,
                    pose_id=inp.pose_id,
                    prepare_ligands=inp.prepare_ligands,
                )
            )
            if load_resp.pose_id is None:
                raise RuntimeError("load_pose succeeded without returning a pose_id.")
            pid = load_resp.pose_id
        elif inp.pose_id:
            pid = inp.pose_id
        else:
            raise ValueError(
                "Provide an existing `pose_id` or a structure source (`path`, `boltz_dir`, or `alphafold_dir`)."
            )

        pose_or_pred = self.workspace.get_pose_or_complex(pid)
        pose = self.workspace.get(pid)

        # 2. Auto-detect modality (antibody/VHH, protein-ligand, protein-protein, or monomer) & interface
        ab_ann = annotate_antibody(pose)
        ab_chains = [ch for ch, a in ab_ann.items() if a.is_antibody]
        has_ligands = len(pose.ligand_residues) > 0
        inferred_iface = inp.interface
        if inferred_iface is None:
            if ab_chains and len(ab_chains) < len(pose.chains):
                ag_chains = [ch for ch in pose.chains if ch not in set(ab_chains)]
                inferred_iface = f"{''.join(ab_chains)}_{''.join(ag_chains)}"
            elif len(pose.chains) == 2:
                inferred_iface = f"{pose.chains[0]}_{pose.chains[1]}"

        if ab_chains:
            modality = "antibody_complex" if inferred_iface else "antibody_monomer"
        elif has_ligands:
            modality = "protein_ligand_complex"
        elif inferred_iface:
            modality = "protein_protein_complex"
        else:
            modality = "monomer"

        # 3. Unified Glass-Box diagnosis (DesignDoctor + solvation + antibody + stability + assay routing)
        diag = DesignDoctor(
            interface=inferred_iface,
            pack_separated=False,
            ph=inp.ph,
            check_solvation=bool(inferred_iface),
            check_antibody=bool(ab_chains),
            check_stability=(modality == "monomer"),
        ).diagnose(pose_or_pred)
        bucket = diag.failure_bucket()
        routing = route_to_assay(pose)

        # 4. Collect exhaustive DO-NOT-MUTATE list (anchors + disulfides + ligands)
        ds_labels = sorted(
            {
                pose.residues[idx].pdb_label
                for b in find_disulfides(pose)
                for idx in (b.res_i, b.res_j)
            }
        )
        lig_labels = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        do_not_mutate = sorted(set(diag.protected_anchors) | set(ds_labels) | set(lig_labels))

        # 5. Build deterministic, foolproof next-step action plan
        action_plan: list[dict[str, object]] = []
        next_tools: list[str] = []
        if diag.overall_status == "fail":
            if diag.clash_report.clashscore > 15.0:
                action_plan.append(
                    {
                        "step": len(action_plan) + 1,
                        "tool": "relax_pose",
                        "args": {"pose_id": pid, "engine": "fastrelax", "constrain_ca": True},
                        "why": f"High steric clashscore ({diag.clash_report.clashscore:.1f} > 15.0); relax before mutation scanning.",
                    }
                )
                next_tools.append("relax_pose")
            action_plan.append(
                {
                    "step": len(action_plan) + 1,
                    "tool": "repair_pose",
                    "args": {"pose_id": pid, "interface": inferred_iface, "max_mutations": 2},
                    "why": f"Closed-loop verified repair targeting top causal bottlenecks ({bucket.primary_bucket}) while protecting anchors/disulfides/ligands.",
                }
            )
            next_tools.append("repair_pose")
            action_plan.append(
                {
                    "step": len(action_plan) + 1,
                    "tool": "explain_diff",
                    "args": {"before_pose_id": pid, "after_pose_id": f"{pid}_repaired"},
                    "why": "Verify causal energy, clash, and H-bond improvements after repair.",
                }
            )
            next_tools.append("explain_diff")
        else:
            if inferred_iface:
                action_plan.append(
                    {
                        "step": len(action_plan) + 1,
                        "tool": "score_interface_ensemble",
                        "args": {"pose_id": pid, "interface": inferred_iface, "n": 5},
                        "why": "Quantify median/IQR and floor convergence across stochastic packing draws.",
                    }
                )
                next_tools.append("score_interface_ensemble")
            action_plan.append(
                {
                    "step": len(action_plan) + 1,
                    "tool": "save_workspace",
                    "args": {"directory": "./demotic_workspace_snapshot"},
                    "why": "Checkpoint verified pose and SHA-256 provenance DAG.",
                }
            )
            next_tools.append("save_workspace")

        if inp.target_epitope and ab_chains:
            action_plan.append(
                {
                    "step": len(action_plan) + 1,
                    "tool": "analyze_antibody",
                    "args": {"pose_id": pid, "target_epitope": inp.target_epitope, "ph": inp.ph},
                    "why": "Verify exact contact recall/precision on requested target epitope.",
                }
            )
            if "analyze_antibody" not in next_tools:
                next_tools.append("analyze_antibody")

        # 3b. Optional pre-flight 3D spec audit if required/forbidden patches were supplied
        spec_audit_dict: dict[str, object] | None = None
        extra_guardrails: list[str] = []
        if inp.target_epitope or inp.forbidden_patches:
            s_rep = audit_design_spec(
                pose,
                required_epitope=inp.target_epitope or (),
                forbidden_patches=inp.forbidden_patches or (),
            )
            spec_audit_dict = s_rep.to_dict()
            if not s_rep.satisfiable:
                extra_guardrails.append(
                    f"CRITICAL SPEC CONTRADICTION: {s_rep.summary} Resolve conflicts BEFORE launching generation!"
                )
            elif s_rep.dropped_required:
                extra_guardrails.append(
                    f"Use `reconciled_required` ({list(s_rep.reconciled_required[:8])}) — "
                    f"dropped {len(s_rep.dropped_required)} conflicting/buried site(s)."
                )

        guardrails = tuple(extra_guardrails) + (
            f"DO NOT MUTATE these protected anchors / disulfides / ligands: {do_not_mutate[:12]}.",
            "NEVER advance a modified pose without checking `explain_diff` and `accept_improvement` (Goodhart guard).",
            "In-silico metrics are uncalibrated rankings unless certified via `dbtl_advise` against wet-lab assays.",
        )

        return ToolResponse(
            ok=True,
            tool="guided_triage",
            pose_id=pid,
            summary=(
                f"Guided Triage `{pid}` ({modality}, interface={inferred_iface}): "
                f"verdict={diag.overall_status.upper()}, bucket={bucket.primary_bucket}, "
                f"gates={diag.n_pass}P/{diag.n_warn}W/{diag.n_fail}F, "
                f"do_not_mutate={len(do_not_mutate)} site(s), assay_route=`{routing.primary_route}`."
            ),
            data={
                "pose_id": pid,
                "modality": modality,
                "inferred_interface": inferred_iface,
                "overall_status": diag.overall_status,
                "failure_bucket": bucket.to_dict(),
                "do_not_mutate": do_not_mutate,
                "recommended_action_plan": action_plan,
                "spec_audit": spec_audit_dict,
                "assay_routing": routing.to_dict(),
                "diagnosis": diag.to_dict(),
            },
            next_suggested_tools=tuple(next_tools[:4]),
            guardrails=guardrails,
        )

    def _handle_run_md_stability(self, inp: RunMDStabilityInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = md_stability(
            pose,
            duration_ns=inp.duration_ns,
            interface=inp.interface,
            solvent=inp.solvent,
            temperature_k=inp.temperature_k,
        )
        entry = self.workspace.register(
            rep.final_pose,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_md",
            parent_id=inp.pose_id,
            operation=f"md_{inp.solvent}",
            params={
                "duration_ns": inp.duration_ns,
                "interface": inp.interface,
                "solvent": inp.solvent,
            },
            metrics={"ca_rmsd_mean_A": rep.ca_rmsd_mean_A},
        )
        return ToolResponse(
            ok=True,
            tool="run_md_stability",
            pose_id=entry.pose_id,
            summary=(
                f"MD stability `{inp.pose_id}` ({inp.solvent}, {rep.total_time_ps:.1f} ps): "
                f"verdict={rep.stability_verdict.upper()}, mean CA-RMSD={rep.ca_rmsd_mean_A:.2f} A, "
                f"contact_persistence={rep.interface_contact_persistence}, hbond_retention={rep.interface_hbond_retention}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("explain_diff", "diagnose_pose"),
        )

    def _handle_aggregation_propensity(self, inp: AggregationPropensityInput) -> ToolResponse:
        if bool(inp.pose_id) == bool(inp.sequence):
            raise ValueError("Provide exactly one of `pose_id` or `sequence`.")
        target: Any = self.workspace.get(inp.pose_id) if inp.pose_id else inp.sequence
        rep = compute_aggregation_propensity(target, ph=inp.ph)
        return ToolResponse(
            ok=True,
            tool="aggregation_propensity",
            pose_id=inp.pose_id,
            summary=(
                f"Aggregation screen: verdict={rep.risk_verdict.upper()}, Na4vSS={rep.na4vss:+.1f}, "
                f"CamSol={rep.camsol_intrinsic_score:+.2f}, APRs={rep.n_aprs} (3D exposed={rep.n_exposed_aprs})."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("mutate_pose", "repair_pose", "route_to_assay"),
            guardrails=rep.warnings,
        )

    def _handle_self_similarity_screen(self, inp: SelfSimilarityScreenInput) -> ToolResponse:
        if bool(inp.pose_id) == bool(inp.sequence):
            raise ValueError("Provide exactly one of `pose_id` or `sequence`.")
        target: Any = self.workspace.get(inp.pose_id) if inp.pose_id else inp.sequence
        fasta_path = (
            self.workspace.resolve_path(inp.proteome_fasta, label="proteome_fasta")
            if inp.proteome_fasta is not None
            else None
        )
        rep = screen_self_similarity(
            target,
            proteome_fasta=fasta_path,
            align_top_n=inp.align_top_n,
        )
        return ToolResponse(
            ok=True,
            tool="self_similarity_screen",
            pose_id=inp.pose_id,
            summary=(
                f"Self-similarity ({rep.proteome_source}, {rep.n_reference_proteins} refs): "
                f"verdict={rep.risk_verdict.upper()}, max_local_id={100 * rep.max_local_identity:.1f}%, "
                f"exact_8mers={rep.total_exact_8mer_hits}."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("mutate_pose", "route_to_assay"),
            guardrails=rep.warnings,
        )

    def _handle_inverse_fold(self, inp: InverseFoldInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        if inp.interface:
            svb = evaluate_sequence_vs_backbone(
                pose,
                inp.interface,
                inp.design_chains,
                n_samples=inp.n,
                temperatures=inp.temperatures,
                fixed_positions=inp.fixed_positions,
            )
            return ToolResponse(
                ok=True,
                tool="inverse_fold",
                pose_id=inp.pose_id,
                summary=(
                    f"Sequence-vs-Backbone `{inp.pose_id}` ({inp.interface}): diagnosis={svb.diagnosis.upper()} "
                    f"(native dG={svb.native_dG_separated:.2f} -> best redesigned={svb.best_redesigned_dG_separated:.2f} REU)."
                ),
                data=svb.to_dict(),
                next_suggested_tools=("diagnose_pose", "repair_pose"),
            )
        rep = inverse_fold(
            pose,
            inp.design_chains,
            n=inp.n,
            temperatures=inp.temperatures,
            fixed_positions=inp.fixed_positions,
        )
        return ToolResponse(
            ok=True,
            tool="inverse_fold",
            pose_id=inp.pose_id,
            summary=(
                f"Inverse-folded `{inp.pose_id}` chains={inp.design_chains} ({rep.n_samples} samples, "
                f"backend={rep.backend_name}): mean recovery={100 * rep.mean_native_recovery:.1f}%, "
                f"mean entropy={rep.mean_shannon_entropy:.2f} bits."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("aggregation_propensity", "self_similarity_screen"),
        )

    def _handle_discover_predictors(self, _: DiscoverPredictorsInput) -> ToolResponse:
        avail = discover_predictors()
        ready = [k for k, v in avail.items() if v.available]
        return ToolResponse(
            ok=True,
            tool="discover_predictors",
            summary=f"Structure predictors probed ({len(avail)}): available locally={ready}.",
            data={k: v.to_dict() for k, v in avail.items()},
            next_suggested_tools=("guided_triage", "load_pose"),
        )

    def _handle_audit_design_spec(self, inp: AuditDesignSpecInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = audit_design_spec(
            pose,
            required_epitope=inp.required_epitope,
            forbidden_patches=inp.forbidden_patches,
            hard_forbidden=inp.hard_forbidden,
            min_sep_A=inp.min_sep_A,
            min_required_rsa=inp.min_required_rsa,
            max_paratope_span_A=inp.max_paratope_span_A,
            strict=inp.strict,
        )
        guards: tuple[str, ...] = (
            (
                "HALT: Specification is physically UNSATISFIABLE — resolve conflicts before spending GPU compute.",
            )
            if not rep.satisfiable
            else (
                "Pass `reconciled_required` (not raw conflicting patches) to downstream steering/design.",
            )
        )
        return ToolResponse(
            ok=True,
            tool="audit_design_spec",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("guided_triage", "steer_pose", "plan_funnel"),
            guardrails=guards,
        )

    def _handle_screen_and_confirm(self, inp: ScreenAndConfirmInput) -> ToolResponse:
        rep = screen_and_confirm(
            inp.cohort_scores,
            sigma_w=inp.sigma_w,
            target_threshold=inp.target_threshold,
            min_confirm_draws=inp.min_confirm_draws,
            higher_is_better=inp.higher_is_better,
            alpha=inp.alpha,
            screen_z_margin=inp.screen_z_margin,
        )
        infl = expected_max_inflation(inp.sigma_w, k=1, n_candidates=len(inp.cohort_scores))
        return ToolResponse(
            ok=True,
            tool="screen_and_confirm",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=(
                "plan_funnel",
                "score_interface_ensemble",
                "select_hit_portfolio",
            ),
            guardrails=(
                "NEVER promote `provisional_needs_confirmation` candidates without collecting "
                f">= {inp.min_confirm_draws} independent draws (cohort 1-draw Winner's Curse inflation = "
                f"+{infl.expected_cohort_max_inflation:.4f}).",
            ),
        )

    def _handle_analyze_epitope_usage(self, inp: AnalyzeEpitopeUsageInput) -> ToolResponse:
        pose_map = {pid: self.workspace.get(pid) for pid in inp.pose_ids}
        rep = analyze_epitope_usage(
            pose_map,
            inp.labels,
            inp.interface,
            target_chains=inp.target_chains,
            good_threshold=inp.good_threshold,
            higher_is_better=inp.higher_is_better,
            contact_cutoff_A=inp.contact_cutoff_A,
            patch_cluster_cutoff_A=inp.patch_cluster_cutoff_A,
            required_epitope=inp.required_epitope,
            forbidden_patches=inp.forbidden_patches,
        )
        guards = tuple(rep.constraint_contradictions) or (
            "If `no_separable_epitope`, focus on backbone/sequence/packing quality rather than epitope steering.",
        )
        return ToolResponse(
            ok=True,
            tool="analyze_epitope_usage",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("audit_design_spec", "inverse_fold", "campaign_rank"),
            guardrails=guards,
        )

    def _handle_run_reference_validation(self, inp: RunReferenceValidationInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = run_reference_validation_suite(
            pose, interface=inp.interface, timing_repeats=inp.timing_repeats
        )
        return ToolResponse(
            ok=True,
            tool="run_reference_validation",
            pose_id=inp.pose_id,
            summary=(
                f"Reference validation on `{inp.pose_id}` ({inp.interface}): "
                f"all_passed={rep.all_passed} ({rep.n_cases_passed}/{rep.n_cases_total} cases passed, "
                f"{rep.n_cases_unsupported} unsupported across {rep.n_domains} domains)."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("build_candidate_evidence_report", "verify_reproduction_package"),
            guardrails=(
                "Reference agreement verifies numerical implementation correctness (NOT experimental binding prediction).",
            ),
        )

    def _handle_build_candidate_evidence_report(
        self, inp: BuildCandidateEvidenceReportInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id) if inp.pose_id else None
        chks = [
            CandidateCheckResult(
                check_name=c.check_name,
                status=c.status,
                score_definition=c.score_definition,
                value=c.value,
                unit=c.unit,
                threshold_desc=c.threshold_desc,
                optimized_by_generator=c.optimized_by_generator,
                source_report_ref=c.source_report_ref,
            )
            for c in inp.checks
        ]
        rep = build_candidate_evidence_report(
            candidate_id=inp.candidate_id,
            sequence=inp.sequence,
            pose=pose,
            target_id=inp.target_id,
            construct_id=inp.construct_id,
            cohort_id=inp.cohort_id,
            generation_spec_version=inp.generation_spec_version,
            checks=chks,
        )
        html_saved: str | None = None
        if inp.html_output_path:
            out_p = self.workspace.resolve_path(inp.html_output_path, label="html_output_path")
            atomic_write_text(out_p, rep.to_html())
            html_saved = str(out_p)
        data = rep.to_dict()
        if html_saved is not None:
            data["html_output_path"] = html_saved
        return ToolResponse(
            ok=True,
            tool="build_candidate_evidence_report",
            pose_id=inp.pose_id,
            summary=(
                f"Candidate `{rep.candidate_id}`: all_required_checks_passed={rep.all_required_checks_passed} "
                f"({rep.n_passed}P/{rep.n_failed}F/{rep.n_missing}M), tier=`{rep.claim_tier}`."
            ),
            data=data,
            next_suggested_tools=("preview_experimental_import", "dbtl_advise"),
            guardrails=(
                "Partial screening passes with missing checks are NEVER reported as full-gate passes.",
            ),
        )

    def _handle_preview_experimental_import(
        self, inp: PreviewExperimentalImportInput
    ) -> ToolResponse:
        ledger_p = (
            self.workspace.resolve_path(inp.ledger_path, label="ledger_path")
            if inp.ledger_path
            else None
        )
        csv_p = self.workspace.resolve_path(inp.csv_path, label="csv_path")
        ledger = DBTLLedger(ledger_p) if ledger_p is not None else None
        mp = ColumnMapping(
            design_id_col=inp.design_id_col,
            value_col=inp.value_col,
            default_assay_name=inp.default_assay_name,
            default_unit=inp.default_unit,
        )
        rep = preview_experimental_csv(csv_p, ledger=ledger, mapping=mp)
        return ToolResponse(
            ok=True,
            tool="preview_experimental_import",
            summary=(
                f"Previewed `{inp.csv_path}`: {rep.n_valid}/{rep.n_rows} valid row(s), "
                f"{len(rep.distinct_conditions)} distinct condition(s), "
                f"{rep.n_unknown_condition_rows} unknown-condition row(s)."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("dbtl_advise", "build_candidate_evidence_report"),
            guardrails=(
                "Distinct experimental conditions and laboratories are preserved separately and never silently pooled.",
            ),
        )

    def _handle_verify_reproduction_package(
        self, inp: VerifyReproductionPackageInput
    ) -> ToolResponse:
        pkg_p = self.workspace.resolve_path(inp.package_dir, label="package_dir")
        rep = verify_reproduction_package(pkg_p, device_override=inp.device_override)
        guards: tuple[str, ...] = (
            (
                "Verification status is `integrity_only` (unkeyed SHA-256): protects against accidental corruption only, "
                "NOT write-access forgery. Sign with Ed25519 (`ed25519_private_key`) or HMAC for cryptographic attestation.",
            )
            if rep.verification_status == "integrity_only"
            else rep.input_mismatches
        )
        return ToolResponse(
            ok=True,
            tool="verify_reproduction_package",
            summary=(
                f"Reproduction package `{rep.package_name}`: status={rep.verification_status.upper()}, "
                f"reproduced={rep.reproduced} ({rep.n_metrics_passed}/{rep.n_metrics_checked} metrics within tolerance, "
                f"RO-Crate valid={rep.ro_crate_valid}, inputs verified={rep.all_inputs_verified})."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("run_reference_validation",),
            guardrails=guards,
        )

    def _handle_repair_design_spec(self, inp: RepairDesignSpecInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = repair_design_spec(
            pose,
            required_epitope=inp.required_epitope,
            forbidden_patches=inp.forbidden_patches,
            hard_forbidden=inp.hard_forbidden,
            min_sep_A=inp.min_sep_A,
            max_paratope_span_A=inp.max_paratope_span_A,
            min_rsa=inp.min_rsa,
            suggest_surface_substitutes=inp.suggest_surface_substitutes,
            avoid_glycan_masked=inp.avoid_glycan_masked,
            reconcile_soft_forbidden=inp.reconcile_soft_forbidden,
        )
        data = rep.to_dict()
        data["yaml"] = rep.spec.to_yaml()
        if inp.yaml_output_path:
            out_p = self.workspace.resolve_path(inp.yaml_output_path, label="yaml_output_path")
            atomic_write_text(out_p, rep.spec.to_yaml())
            data["yaml_output_path"] = str(out_p)
        return ToolResponse(
            ok=True,
            tool="repair_design_spec",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=data,
            next_suggested_tools=("plan_funnel", "recommend_campaign_action", "guided_triage"),
            guardrails=(
                "Verify the repaired required_epitope matches your biological mechanism before launching GPU generation.",
            ),
        )

    def _handle_recommend_campaign_action(self, inp: RecommendCampaignActionInput) -> ToolResponse:
        if inp.artifact_path:
            art_p = self.workspace.resolve_path(inp.artifact_path, label="artifact_path")
            art = CanonicalCampaignArtifact.load(art_p)
            attr = attribute_failures(art, min_confirm_draws=art.min_confirm_draws)
            dom_rate = attr.causes[0].fraction_affected if attr.causes else 0.0
            state = art.to_decision_state(
                spec_satisfiable=inp.spec_satisfiable,
                remaining_budget_usd=inp.remaining_budget_usd,
                target_portfolio_hit_prob=inp.target_portfolio_hit_prob,
                target_min_confirmed=inp.target_min_confirmed,
                cross_family_required=inp.cross_family_required,
                dominant_failure_cause=(
                    inp.dominant_failure_cause
                    if inp.dominant_failure_cause is not None
                    else attr.dominant_pillar
                ),
                dominant_failure_rate=(
                    inp.dominant_failure_rate if inp.dominant_failure_rate is not None else dom_rate
                ),
            )
        else:
            state = CampaignDecisionState(
                campaign_name=inp.campaign_name,
                n_cohorts_completed=int(inp.n_cohorts_completed or 0),
                n_designs_evaluated=int(inp.n_designs_evaluated or 0),
                n_confirmed_pass=inp.n_confirmed_pass,
                n_under_measured_pass_or_near=inp.n_under_measured_pass_or_near,
                n_repairable_packing_or_dev=inp.n_repairable_packing_or_dev,
                n_cross_family_verified=inp.n_cross_family_verified,
                confirmed_hit_probs=tuple(inp.confirmed_hit_probs),
                spec_satisfiable=inp.spec_satisfiable,
                dominant_failure_cause=inp.dominant_failure_cause,
                dominant_failure_rate=(
                    inp.dominant_failure_rate if inp.dominant_failure_rate is not None else 0.0
                ),
                consecutive_zero_yield_cohorts=inp.consecutive_zero_yield_cohorts,
                remaining_budget_usd=inp.remaining_budget_usd,
                target_portfolio_hit_prob=inp.target_portfolio_hit_prob,
                target_min_confirmed=inp.target_min_confirmed,
                cross_family_required=inp.cross_family_required,
            )
        rep = recommend_campaign_action(state)
        next_t = str(rep.next_tool_call.get("tool", "guided_triage"))
        return ToolResponse(
            ok=True,
            tool="recommend_campaign_action",
            summary=(
                f"Campaign `{rep.campaign_name}` -> `{rep.action.upper()}` "
                f"(confidence={rep.confidence}, exp_gain={rep.expected_gain:+.4f}, "
                f"cost=${rep.estimated_cost_usd:.2f}, portfolio_P={rep.current_portfolio_hit_prob:.1%})."
            ),
            data=rep.to_dict(),
            next_suggested_tools=(next_t, "export_campaign_dossier"),
            guardrails=rep.blocking_evidence,
        )

    def _handle_attribute_cohort_failures(self, inp: AttributeCohortFailuresInput) -> ToolResponse:
        art_p = self.workspace.resolve_path(inp.artifact_path, label="artifact_path")
        art = CanonicalCampaignArtifact.load(art_p)
        rep = attribute_failures(art, min_confirm_draws=inp.min_confirm_draws)
        return ToolResponse(
            ok=True,
            tool="attribute_cohort_failures",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=(
                "recommend_campaign_action",
                "repair_design_spec",
                "export_campaign_dossier",
            ),
        )

    def _handle_check_bench_power(self, inp: CheckBenchPowerInput) -> ToolResponse:
        n_cp = (
            inp.n_unique_control_parents
            if inp.n_unique_control_parents is not None
            else inp.n_controls
        )
        n_dp = (
            inp.n_unique_decoy_parents if inp.n_unique_decoy_parents is not None else inp.n_decoys
        )
        rep = evaluate_bench_power(
            bench_name=inp.bench_name,
            n_controls=inp.n_controls,
            n_decoys=inp.n_decoys,
            n_unique_control_parents=min(n_cp, inp.n_controls),
            n_unique_decoy_parents=min(n_dp, inp.n_decoys),
            target_auc=inp.target_auc,
            max_detectable_auc=inp.max_detectable_auc,
            min_samples_per_class=inp.min_samples_per_class,
            min_unique_parents=inp.min_unique_parents,
        )
        return ToolResponse(
            ok=True,
            tool="check_bench_power",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("make_decoys", "certify_descriptor"),
            guardrails=rep.refusal_reasons,
        )

    def _handle_export_campaign_dossier(self, inp: ExportCampaignDossierInput) -> ToolResponse:
        art_p = self.workspace.resolve_path(inp.artifact_path, label="artifact_path")
        out_p = self.workspace.resolve_path(inp.out_dir, label="out_dir")
        art = CanonicalCampaignArtifact.load(art_p)
        rep = export_campaign_dossier(
            art,
            out_dir=out_p,
            top_k=inp.top_k,
            remaining_budget_usd=inp.remaining_budget_usd,
            title=inp.title,
        )
        return ToolResponse(
            ok=True,
            tool="export_campaign_dossier",
            summary=(
                f"Exported dossier for `{rep.campaign_name}` ({rep.n_designs} designs, "
                f"{rep.n_passing} passing, decision=`{rep.decision.action}`) to `{rep.html_path}`."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("recommend_campaign_action", "verify_reproduction_package"),
        )

    def _handle_proof_carrying_audit(self, inp: ProofCarryingAuditInput) -> ToolResponse:
        t_pose = self.workspace.get(inp.pose_id) if inp.pose_id else None
        c_pose = self.workspace.get(inp.complex_pose_id) if inp.complex_pose_id else None
        rep = proof_carrying_audit(
            target_pose=t_pose,
            complex_pose=c_pose,
            interface=inp.interface,
            target_chains=inp.target_chains,
            binder_chains=inp.binder_chains,
            required_epitope=inp.required_epitope,
            forbidden_patches=inp.forbidden_patches,
            hard_forbidden=inp.hard_forbidden,
            auto_shield_glycans=inp.auto_shield_glycans,
            glycan_constraint_mode=inp.glycan_constraint_mode,
            explicit_glycan_sites=inp.explicit_glycan_sites,
            n_observed_negatives=inp.n_observed_negatives,
            n_designs=inp.n_designs,
            sigma_w=inp.sigma_w,
            threshold_margin=inp.threshold_margin,
            observed_draws=inp.observed_draws,
            prevalence_pi=inp.prevalence_pi,
            tv_distance=inp.tv_distance,
            observed_roc_auc=inp.observed_roc_auc,
            p_hit=inp.p_hit,
            portfolio_correlation_rho=inp.portfolio_correlation_rho,
            portfolio_k=inp.portfolio_k,
            target_hit_prob=inp.target_hit_prob,
            proxy_error_std=inp.proxy_error_std,
            selection_fraction=inp.selection_fraction,
            n_proxies=inp.n_proxies,
            proxy_correlation=inp.proxy_correlation,
            max_tolerable_drift=inp.max_tolerable_drift,
            single_site_kd_ratio=inp.single_site_kd_ratio,
            theta_on=inp.theta_on,
            theta_off=inp.theta_off,
            current_valency=inp.current_valency,
            nonequilibrium_affinity_kbt=inp.nonequilibrium_affinity_kbt,
            geometry_source=inp.geometry_source,
            raw_clashscore=inp.raw_clashscore,
            raw_dg_separated=inp.raw_dg_separated,
            target_mean_plddt=inp.target_mean_plddt,
            binder_length_range=inp.binder_length_range,
            single_draw_icc=inp.single_draw_icc,
            observed_replicates=inp.observed_replicates,
            e_values=inp.e_values,
            epistasis_fitness_values=inp.epistasis_fitness_values,
            variant_scores=inp.variant_scores,
            min_breadth_floor=inp.min_breadth_floor,
            conformal_weights=inp.conformal_weights,
            consensus_member_probs=inp.consensus_member_probs,
            pareto_front_2d=inp.pareto_front_2d,
            min_families_exercised=inp.min_families_exercised,
        )
        next_t = str(rep.next_tool_call.get("tool", "guided_triage"))
        guard_list = [f"DO NOT: {v}" for v in rep.do_not_do[:3]]
        guard_list.extend(b.message for b in rep.blockers[:3])
        return ToolResponse(
            ok=True,
            tool="proof_carrying_audit",
            pose_id=inp.pose_id or inp.complex_pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=(next_t, "recommend_campaign_action"),
            guardrails=tuple(guard_list),
        )

    def _handle_check_glycan_shield(self, inp: CheckGlycanShieldInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        eff_t_in, eff_b_in = _resolve_interface_or_chains(
            pose, inp.interface, inp.target_chains, inp.binder_chains
        )
        # Derive unbound target chains BEFORE computing glycan_shield so binder chains never occlude target SASA
        # or leak into masked_target_residues!
        eff_t = eff_t_in or (
            [c for c in pose.chains if c not in set(eff_b_in)] if eff_b_in else None
        )
        shield = compute_glycan_cone_mask(
            pose,
            target_chains=eff_t,
            explicit_sites=inp.explicit_sites,
            core_radius_A=inp.core_radius_A,
            cone_length_A=inp.cone_length_A,
            cone_half_angle_deg=inp.cone_half_angle_deg,
            strict_asn_atoms=inp.strict_asn_atoms,
        )
        data: dict[str, Any] = {"glycan_shield": shield.to_dict()}
        summary = shield.summary
        guards: list[str] = []
        if inp.sweep_radii_A and not eff_b_in:
            raise ValueError(
                "`sweep_radii_A` requires `binder_chains` (or `interface`) to run a binder-vs-glycan clash sensitivity sweep."
            )
        if eff_b_in:
            clash = check_binder_glycan_clash(
                pose,
                target_chains=eff_t or [],
                binder_chains=eff_b_in,
                explicit_sites=inp.explicit_sites,
                core_radius_A=inp.core_radius_A,
                cone_length_A=inp.cone_length_A,
                cone_half_angle_deg=inp.cone_half_angle_deg,
                strict_asn_atoms=inp.strict_asn_atoms,
            )
            data["binder_glycan_clash"] = clash.to_dict()
            summary = f"{shield.summary} | {clash.summary}"
            if clash.verdict == "clashing":
                guards.append(clash.summary)
            if inp.sweep_radii_A:
                sens = sweep_glycan_cone_sensitivity(
                    pose,
                    target_chains=eff_t or [],
                    binder_chains=eff_b_in,
                    core_radii_A=inp.sweep_radii_A,
                    cone_length_A=inp.cone_length_A,
                    cone_half_angle_deg=inp.cone_half_angle_deg,
                    explicit_sites=inp.explicit_sites,
                    strict_asn_atoms=inp.strict_asn_atoms,
                )
                data["sensitivity_sweep"] = sens.to_dict()
                summary = f"{summary} | {sens.summary}"
        return ToolResponse(
            ok=True,
            tool="check_glycan_shield",
            pose_id=inp.pose_id,
            summary=summary,
            data=data,
            next_suggested_tools=("repair_design_spec", "proof_carrying_audit"),
            guardrails=tuple(guards),
        )

    def _handle_certify_fwer_draws(self, inp: CertifyFwerDrawsInput) -> ToolResponse:
        cert = certify_fwer_draws(
            n_designs=inp.n_designs,
            sigma=inp.sigma,
            margin=inp.margin,
            delta=inp.delta,
            observed_draws=inp.observed_draws,
        )
        return ToolResponse(
            ok=True,
            tool="certify_fwer_draws",
            summary=cert.summary,
            data=cert.to_dict(),
            next_suggested_tools=("screen_and_confirm", "plan_funnel"),
            guardrails=(cert.actionable_fix,) if cert.verdict != "certified" else (),
        )

    def _handle_certify_selectivity_barrier(
        self, inp: CertifySelectivityBarrierInput
    ) -> ToolResponse:
        cert = certify_selectivity_barrier(
            single_site_kd_ratio=inp.single_site_kd_ratio,
            theta_on=inp.theta_on,
            theta_off=inp.theta_off,
            current_valency=inp.current_valency,
            nonequilibrium_affinity_kbt=inp.nonequilibrium_affinity_kbt,
        )
        return ToolResponse(
            ok=True,
            tool="certify_selectivity_barrier",
            summary=cert.summary,
            data=cert.to_dict(),
            next_suggested_tools=("check_specificity", "proof_carrying_audit"),
            guardrails=(cert.actionable_fix,) if cert.verdict != "certified" else (),
        )

    def _handle_certify_goodhart_and_shift(self, inp: CertifyGoodhartAndShiftInput) -> ToolResponse:
        gh_cert = certify_goodhart_risk(
            proxy_error_std=inp.proxy_error_std,
            p_base=inp.p_base,
            q_selected=inp.q_selected,
            selection_fraction=inp.selection_fraction,
            n_proxies=inp.n_proxies,
            proxy_correlation=inp.proxy_correlation,
            max_tolerable_drift=inp.max_tolerable_drift,
        )
        data: dict[str, Any] = {"goodhart_certificate": gh_cert.to_dict()}
        summary = gh_cert.summary
        guards: list[str] = [gh_cert.actionable_fix] if gh_cert.verdict != "certified" else []
        if inp.p_source is not None and inp.q_target is not None:
            sh_cert = certify_distribution_shift(
                p_source=inp.p_source,
                q_target=inp.q_target,
                n_source_samples=inp.n_source_samples,
                anchor_lambda=inp.anchor_lambda,
            )
            data["distribution_shift_certificate"] = sh_cert.to_dict()
            summary = f"{gh_cert.summary} | {sh_cert.summary}"
            if sh_cert.verdict != "certified":
                guards.append(sh_cert.actionable_fix)
        return ToolResponse(
            ok=True,
            tool="certify_goodhart_and_shift",
            summary=summary,
            data=data,
            next_suggested_tools=("check_ranking_fragility", "proof_carrying_audit"),
            guardrails=tuple(guards),
        )

    def _handle_check_epitope_reachability(
        self, inp: CheckEpitopeReachabilityInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        eff_t, _ = _resolve_interface_or_chains(pose, inp.interface, inp.target_chains, None)
        rep = check_epitope_reachability(
            pose,
            required_epitope=inp.required_epitope,
            target_chains=eff_t,
            explicit_glycan_sites=inp.explicit_glycan_sites,
            contact_shell_A=inp.contact_shell_A,
            n_directions=inp.n_directions,
        )
        guards: tuple[str, ...] = ()
        if rep.verdict != "feasible":
            guards = (
                f"Blocked residues {list(rep.blocked_residues)} lack open glycan-free approach corridors; "
                "run `repair_design_spec` before spending GPU compute.",
            )
        return ToolResponse(
            ok=True,
            tool="check_epitope_reachability",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("repair_design_spec", "proof_carrying_audit"),
            guardrails=guards,
        )

    def _handle_reconcile_chain_numbering(self, inp: ReconcileChainNumberingInput) -> ToolResponse:
        ref_pose = self.workspace.get(inp.reference_pose_id)
        qry_pose = self.workspace.get(inp.query_pose_id)
        rep = reconcile_chain_residue_numbering(
            ref_pose,
            qry_pose,
            ref_chain=inp.ref_chain,
            query_chain=inp.query_chain,
            labels_to_map=inp.labels_to_map,
        )
        guards: tuple[str, ...] = (
            (f"Unmapped labels {list(rep.unmapped_labels)} are absent from the query chain.",)
            if rep.unmapped_labels
            else ()
        )
        return ToolResponse(
            ok=True,
            tool="reconcile_chain_numbering",
            pose_id=inp.query_pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("check_glycan_shield", "proof_carrying_audit"),
            guardrails=guards,
        )

    def _handle_certify_anytime_sequential(
        self, inp: CertifyAnytimeSequentialInput
    ) -> ToolResponse:
        if inp.cohort_pass_counts is None and inp.single_draw_icc is None:
            raise ValueError("Provide cohort_pass_counts and/or single_draw_icc.")
        data: dict[str, Any] = {}
        parts: list[str] = []
        guards: list[str] = []
        if inp.cohort_pass_counts is not None:
            mon = AnytimeSequentialMonitor(name="agent_sequential_monitor", alpha=inp.alpha)
            st = mon.status()
            for n_pass, n_tot in inp.cohort_pass_counts:
                st = mon.update_binomial_cohort(
                    n_pass, n_tot, null_rate=inp.null_rate, alt_rate=inp.alt_rate
                )
            data["anytime_status"] = st.to_dict()
            parts.append(st.summary)
            if not st.rejected_null:
                guards.append(st.certificate.actionable_fix)
        if inp.single_draw_icc is not None:
            rel_cert = certify_reliability_and_evalue(
                single_draw_icc=inp.single_draw_icc,
                target_reliability=inp.target_reliability,
                observed_replicates=inp.observed_replicates,
                alpha=inp.alpha,
            )
            data["reliability_certificate"] = rel_cert.to_dict()
            parts.append(rel_cert.summary)
            if rel_cert.verdict != "certified":
                guards.append(rel_cert.actionable_fix)
        return ToolResponse(
            ok=True,
            tool="certify_anytime_sequential",
            summary=" | ".join(parts),
            data=data,
            next_suggested_tools=("screen_and_confirm", "recommend_campaign_action"),
            guardrails=tuple(guards),
        )

    def _handle_certify_epistasis_and_resistance(
        self, inp: CertifyEpistasisAndResistanceInput
    ) -> ToolResponse:
        if (
            inp.epistasis_fitness_values is None
            and inp.variant_scores is None
            and inp.n_pop is None
        ):
            raise ValueError(
                "Provide epistasis_fitness_values, variant_scores, and/or n_pop+n_drugs+mutation_rate."
            )
        data: dict[str, Any] = {}
        parts: list[str] = []
        guards: list[str] = []
        if inp.epistasis_fitness_values is not None:
            ecert = certify_epistasis(
                inp.epistasis_fitness_values,
                max_epistatic_fraction=inp.max_epistatic_fraction,
            )
            data["epistasis_certificate"] = ecert.to_dict()
            parts.append(ecert.summary)
            if ecert.verdict != "certified":
                guards.append(ecert.actionable_fix)
        if inp.variant_scores is not None or inp.n_pop is not None:
            rcert = certify_drug_resistance(
                variant_scores=inp.variant_scores,
                minimax_beta=inp.minimax_beta,
                min_breadth_floor=inp.min_breadth_floor,
                n_pop=inp.n_pop,
                n_drugs=inp.n_drugs,
                mutation_rate=inp.mutation_rate,
                cross_resistance_rho=inp.cross_resistance_rho,
            )
            data["resistance_certificate"] = rcert.to_dict()
            parts.append(rcert.summary)
            if rcert.verdict != "certified":
                guards.append(rcert.actionable_fix)
        return ToolResponse(
            ok=True,
            tool="certify_epistasis_and_resistance",
            summary=" | ".join(parts),
            data=data,
            next_suggested_tools=("proof_carrying_audit", "repair_pose"),
            guardrails=tuple(guards),
        )

    def _handle_discover_epitopes(self, inp: DiscoverEpitopesInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        eff_t, _ = _resolve_interface_or_chains(pose, inp.interface, inp.target_chains, None)
        rep = discover_designable_epitopes(
            pose,
            target_chains=eff_t,
            hard_forbidden=inp.hard_forbidden,
            explicit_glycan_sites=inp.explicit_glycan_sites,
            min_rsa=inp.min_rsa,
            min_sep_A=inp.min_sep_A,
            patch_size=inp.patch_size,
            max_paratope_span_A=inp.max_paratope_span_A,
            top_k=inp.top_k,
            n_directions=inp.n_directions,
        )
        guards: tuple[str, ...] = (
            (
                "No reachable, glycan-free surface epitopes satisfied all constraints on this target.",
            )
            if not rep.epitopes
            else ()
        )
        return ToolResponse(
            ok=True,
            tool="discover_epitopes",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("plan_design_campaign", "proof_carrying_audit"),
            guardrails=guards,
        )

    def _handle_plan_design_campaign(self, inp: PlanDesignCampaignInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        eff_t, _ = _resolve_interface_or_chains(pose, inp.interface, inp.target_chains, None)
        plan = compile_campaign_plan(
            pose,
            target_id=inp.target_id,
            required_epitope=inp.required_epitope,
            forbidden_patches=inp.forbidden_patches,
            hard_forbidden=inp.hard_forbidden,
            explicit_glycan_sites=inp.explicit_glycan_sites,
            target_chains=eff_t,
            n_designs=inp.n_designs,
            sigma_w=inp.sigma_w,
            threshold=inp.threshold,
            margin=inp.margin,
            delta=inp.delta,
            target_recall=inp.target_recall,
            single_draw_icc=inp.single_draw_icc,
            modality=inp.modality,
            cost_per_eval_usd=inp.cost_per_eval_usd,
        )
        guards = tuple(f"DO NOT: {v}" for v in plan.do_not_do[:4])
        return ToolResponse(
            ok=True,
            tool="plan_design_campaign",
            pose_id=inp.pose_id,
            summary=plan.summary,
            data=plan.to_dict(),
            next_suggested_tools=("proof_carrying_audit", "optimize_draw_schedule"),
            guardrails=guards,
        )

    def _handle_optimize_draw_schedule(self, inp: OptimizeDrawScheduleInput) -> ToolResponse:
        rep = optimize_draw_schedule(
            n_designs=inp.n_designs,
            sigma_w=inp.sigma_w,
            threshold=inp.threshold,
            margin=inp.margin,
            delta=inp.delta,
            target_recall=inp.target_recall,
            single_draw_icc=inp.single_draw_icc,
            target_reliability=inp.target_reliability,
            higher_is_better=inp.higher_is_better,
            cost_per_eval_usd=inp.cost_per_eval_usd,
            selection_fraction=inp.selection_fraction,
        )
        guards: list[str] = []
        if rep.snr < 0.75:
            guards.append(
                f"Low-SNR regime (SNR={rep.snr:.2f}): avoid 1-draw rung-1 aggressive halving "
                "which wipes out true positives; use the recommended schedule."
            )
        return ToolResponse(
            ok=True,
            tool="optimize_draw_schedule",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("screen_and_confirm", "certify_fwer_draws"),
            guardrails=tuple(guards),
        )

    def _handle_check_site_clearance(self, inp: CheckSiteClearanceInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        eff_t, eff_b = _resolve_interface_or_chains(
            pose, inp.interface, inp.target_chains, inp.binder_chains, require_both=True
        )
        rep = check_site_steric_clearance(
            pose,
            target_chains=eff_t or [],
            binder_chains=eff_b or [],
            site_residues=inp.site_residues,
            forbidden_residues=inp.forbidden_residues,
            vdw_tolerance_A=inp.vdw_tolerance_A,
            hard_overlap_A=inp.hard_overlap_A,
            contact_cutoff_A=inp.contact_cutoff_A,
            geometry_source=inp.geometry_source,
        )
        return ToolResponse(
            ok=True,
            tool="check_site_clearance",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("relax_pose", "check_glycan_shield"),
            guardrails=rep.warnings,
        )

    def _handle_analyze_icc_variance(self, inp: AnalyzeIccVarianceInput) -> ToolResponse:
        rep = analyze_ensemble_variance(
            inp.cohort,
            primary_floor=inp.primary_floor,
            secondary_draws=inp.secondary_draws,
            secondary_floors=inp.secondary_floors,
            higher_is_better=inp.higher_is_better,
            alpha=inp.alpha,
            target_reliability=inp.target_reliability,
        )
        guards: list[str] = []
        if rep.sampling_recommendation == "add_samples_per_seed":
            guards.append(
                f"Sampling-dominated noise (mean seed ICC(1)={rep.mean_seed_icc1:.3f}): "
                "add diffusion samples per seed rather than wasting compute on extra seeds."
            )
        elif rep.sampling_recommendation == "add_seeds":
            guards.append(
                f"Seed-dominated basin switching (mean seed ICC(1)={rep.mean_seed_icc1:.3f}): "
                "add independent random seeds rather than extra samples inside one seed."
            )
        return ToolResponse(
            ok=True,
            tool="analyze_icc_variance",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("optimize_draw_schedule", "plan_confirmation_subset"),
            guardrails=tuple(guards),
        )

    def _handle_plan_confirmation_subset(self, inp: PlanConfirmationSubsetInput) -> ToolResponse:
        specs = [
            SubsetCandidateSpec(
                candidate_id=c.candidate_id,
                chains=dict(c.chains),
                interface=c.interface,
                stage1_draws=tuple(float(x) for x in c.stage1_draws),
                stage1_seeds=tuple(int(s) for s in c.stage1_seeds),
                target_id=c.target_id,
            )
            for c in inp.candidates
        ]
        plan = select_confirmation_subset(
            specs,
            target_threshold=inp.target_threshold,
            sigma_w=inp.sigma_w,
            stage2_total_draws=inp.stage2_total_draws,
            selection_mode=inp.selection_mode,
            include_ids=inp.include_ids,
            exclude_ids=inp.exclude_ids,
            max_candidates=inp.max_candidates,
            max_per_target=inp.max_per_target,
            top_k=inp.top_k,
            higher_is_better=inp.higher_is_better,
        )
        data = plan.to_dict()
        if inp.manifest_output_path:
            safe_mp = self.workspace.resolve_path(
                inp.manifest_output_path, label="manifest_output_path"
            )
            out_p = plan.write_manifest(safe_mp)
            data["manifest_path"] = str(out_p)
        return ToolResponse(
            ok=True,
            tool="plan_confirmation_subset",
            summary=plan.summary,
            data=data,
            next_suggested_tools=("screen_and_confirm", "analyze_icc_variance"),
            guardrails=(
                ("Zero candidates selected for Stage-2 folding under current gate/constraints.",)
                if plan.n_selected == 0
                else ()
            ),
        )

    def capability_manifest(
        self,
        *,
        include_tool_schemas: bool = False,
        detail: Literal["summary", "full"] = "summary",
    ) -> dict[str, object]:
        """Build a deterministic, SHA-256-fingerprinted machine-readable capability manifest for agents & ARAH."""
        import demotic as dm
        from demotic.core.evidence import audit_demotic_self_provenance
        from demotic.theorems import LEAN_PROVENANCE_COMMIT, LEAN_TOOLCHAIN

        if detail not in ("summary", "full"):
            raise ValueError(f"detail must be 'summary' or 'full', got {detail!r}.")
        self_prov = audit_demotic_self_provenance()
        full_core: dict[str, object] = {
            "schema_version": "demotic.capability_manifest.v1",
            "demotic_version": dm.__version__,
            "arah_interop": {
                "pinned_commit": ARAH_PINNED_COMMIT,
                "recipe_format": ARAH_RECIPE_FORMAT,
                "oracle_schema": ORACLE_SCHEMA_VERSION,
                "proven_claim_bundle_schema": PROVEN_CLAIM_BUNDLE_SCHEMA,
            },
            "lean_provenance": {
                "toolchain": LEAN_TOOLCHAIN,
                "commit": LEAN_PROVENANCE_COMMIT,
                "n_families": len(THEOREM_REGISTRY),
            },
            "self_provenance": {
                "all_passed": self_prov.all_passed,
                "n_methods": self_prov.n_methods,
                "by_fidelity": dict(self_prov.by_fidelity),
            },
            "n_tools": len(self.tool_names),
            "tools": sorted(self.tool_names),
            "n_lean4_theorems": len(THEOREM_REGISTRY),
            "lean4_theorems": {k: v.to_dict() for k, v in sorted(THEOREM_REGISTRY.items())},
            "n_domain_oracles": len(ORACLE_REGISTRY),
            "domain_oracles": {k: v.to_dict() for k, v in sorted(ORACLE_REGISTRY.items())},
            "canonical_donors": {
                k: v.to_dict() for k, v in sorted(CANONICAL_DONOR_CATALOG.items())
            },
        }
        if include_tool_schemas:
            full_core["mcp_tool_schemas"] = self.mcp_tools()
        manifest_sha = canonical_sha256(full_core)
        if detail == "full" or include_tool_schemas:
            out: dict[str, object] = dict(full_core)
            out["detail_level"] = "full"
            out["manifest_sha256"] = manifest_sha
            return out
        return {
            "schema_version": full_core["schema_version"],
            "detail_level": "summary",
            "demotic_version": full_core["demotic_version"],
            "arah_interop": full_core["arah_interop"],
            "lean_provenance": full_core["lean_provenance"],
            "self_provenance": full_core["self_provenance"],
            "n_tools": full_core["n_tools"],
            "tools": full_core["tools"],
            "n_lean4_theorems": full_core["n_lean4_theorems"],
            "lean4_theorem_ids": sorted(THEOREM_REGISTRY.keys()),
            "n_domain_oracles": full_core["n_domain_oracles"],
            "domain_oracle_ids": sorted(ORACLE_REGISTRY.keys()),
            "canonical_donor_ids": sorted(CANONICAL_DONOR_CATALOG.keys()),
            "manifest_sha256": manifest_sha,
            "note": "Pass detail='full' for inline theorem/oracle/donor specifications.",
        }

    def _handle_project_backbone_kinematics(
        self, inp: ProjectBackboneKinematicsInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = project_pose_backbone(
            pose,
            n_iters=inp.n_iters,
            ca_bond_A=inp.ca_bond_A,
            steric_min_A=inp.steric_min_A,
        )
        out_id = inp.output_pose_id or f"{inp.pose_id}_kinproj"
        self.workspace.register(
            rep.projected_pose,
            pose_id=out_id,
            parent_id=inp.pose_id,
            operation="project_backbone_kinematics",
            params={
                "n_iters": inp.n_iters,
                "ca_bond_A": inp.ca_bond_A,
                "steric_min_A": inp.steric_min_A,
            },
        )
        return ToolResponse(
            ok=True,
            tool="project_backbone_kinematics",
            pose_id=out_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("run_domain_oracle", "relax_pose"),
            guardrails=(
                (
                    "Projected backbone still has CA clashes; increase n_iters or follow with relax_pose.",
                )
                if rep.after.n_ca_clashes > 0
                else ()
            ),
        )

    def _handle_run_domain_oracle(self, inp: RunDomainOracleInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id) if inp.pose_id else None
        bundle = run_domain_oracle(
            inp.oracle_id,
            pose=pose,
            config=inp.config,
            sealed_holdout=inp.sealed_holdout,
            seed=inp.seed,
        )
        data = bundle.to_dict()
        if inp.claim_id and inp.claim_statement and inp.claim_field_path:
            data["arah_artifact_claim"] = bundle.to_arah_artifact_claim_payload(
                claim_id=inp.claim_id,
                statement=inp.claim_statement,
                field_path=inp.claim_field_path,
            )
        return ToolResponse(
            ok=True,
            tool="run_domain_oracle",
            pose_id=inp.pose_id,
            summary=bundle.summary,
            data=data,
            next_suggested_tools=("proof_carrying_audit", "get_capability_manifest"),
            guardrails=bundle.warnings,
        )

    def _handle_probe_interface_counterfactuals(
        self, inp: ProbeInterfaceCounterfactualsInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = probe_interface_counterfactuals(
            pose,
            inp.interface,
            contact_cutoff_A=inp.contact_cutoff_A,
            top_k=inp.top_k,
            n_controls=inp.n_controls,
            ph=inp.ph,
        )
        guards: list[str] = []
        if not rep.controls_separated:
            guards.append(
                "Hotspot signal did not clearly separate from matched non-interface controls; "
                "verify interface definition or complex docking geometry."
            )
        if rep.top_destabilizing_defects:
            guards.append(
                f"Detected {len(rep.top_destabilizing_defects)} destabilizing steric clash residue(s) at the interface."
            )
        return ToolResponse(
            ok=True,
            tool="probe_interface_counterfactuals",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("repair_pose", "mutate_pose"),
            guardrails=tuple(guards),
        )

    def _handle_certify_generator_vs_selector(
        self, inp: CertifyGeneratorVsSelectorInput
    ) -> ToolResponse:
        gcert = certify_generator_selector(
            mean_oracle_quality=inp.mean_oracle_quality,
            mean_selected_quality=inp.mean_selected_quality,
            mean_random_quality=inp.mean_random_quality,
            per_sample_hit_prob=inp.per_sample_hit_prob,
            k_samples=inp.k_samples,
            scorer_error_eps=inp.scorer_error_eps,
        )
        data: dict[str, Any] = {"generator_selector_certificate": gcert.to_dict()}
        parts = [gcert.summary]
        guards: list[str] = [gcert.actionable_fix] if gcert.verdict != "certified" else []
        if inp.unit_roundoff is not None:
            pcert = certify_precision_drift(
                unit_roundoff=inp.unit_roundoff,
                n_ops=inp.n_ops,
                proposed_update_abs=inp.proposed_update_abs,
            )
            data["precision_drift_certificate"] = pcert.to_dict()
            parts.append(pcert.summary)
            if pcert.verdict != "certified":
                guards.append(pcert.actionable_fix)
        if inp.gdt_fractions is not None and inp.d0_A is not None:
            f1, f2, f4, f8 = inp.gdt_fractions
            scert = certify_structural_metrics(
                f1=f1,
                f2=f2,
                f4=f4,
                f8=f8,
                d0_A=inp.d0_A,
                observed_tm=inp.observed_tm,
                observed_rmsd_A=inp.observed_rmsd_A,
            )
            data["structural_metrics_certificate"] = scert.to_dict()
            parts.append(scert.summary)
            if scert.verdict != "certified":
                guards.append(scert.actionable_fix)
        return ToolResponse(
            ok=True,
            tool="certify_generator_vs_selector",
            summary=" | ".join(parts),
            data=data,
            next_suggested_tools=("optimize_draw_schedule", "proof_carrying_audit"),
            guardrails=tuple(guards),
        )

    def _handle_get_capability_manifest(self, inp: GetCapabilityManifestInput) -> ToolResponse:
        manifest = self.capability_manifest(
            include_tool_schemas=inp.include_tool_schemas,
            detail=inp.detail,
        )
        return ToolResponse(
            ok=True,
            tool="get_capability_manifest",
            summary=(
                f"Demotic v{manifest['demotic_version']} capability manifest: "
                f"{manifest['n_tools']} MCP tools, {manifest['n_lean4_theorems']} Lean-4 theorems, "
                f"{manifest['n_domain_oracles']} domain oracles (ARAH pinned {ARAH_PINNED_COMMIT})."
            ),
            data=manifest,
            next_suggested_tools=("plan_design_campaign", "run_domain_oracle"),
        )

    def _handle_refine_structure_portfolio(
        self, inp: RefineStructurePortfolioInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = refine_structure_portfolio(
            pose,
            arms=inp.arms,
            include_openmm=inp.include_openmm,
            max_bond_rmsd_A=inp.max_bond_rmsd_A,
            max_severe_clashes=inp.max_severe_clashes,
            pocs_iters=inp.pocs_iters,
            pack_trajectories=inp.pack_trajectories,
        )
        out_id = inp.output_pose_id or f"{inp.pose_id}_{rep.selected_arm}"
        self.workspace.register(
            rep.selected_pose,
            pose_id=out_id,
            parent_id=inp.pose_id,
            operation="refine_structure_portfolio",
            params={"selected_arm": rep.selected_arm, "arms": list(inp.arms)},
        )
        return ToolResponse(
            ok=True,
            tool="refine_structure_portfolio",
            pose_id=out_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("evaluate_bindcraft_filters", "run_domain_oracle"),
            guardrails=(
                (
                    "No portfolio arm cleared all hard G4 feasibility thresholds; enable include_openmm=True.",
                )
                if not rep.selected_feasible
                else ()
            ),
        )

    def _handle_evaluate_ligand_posebusters(
        self, inp: EvaluateLigandPoseBustersInput
    ) -> ToolResponse:
        import numpy as np

        rep = evaluate_ligand_posebusters(
            inp.smiles,
            np.asarray(inp.pred_lig_coords, dtype=np.float64),
            np.asarray(inp.ref_lig_coords, dtype=np.float64),
            np.asarray(inp.pred_prot_ca, dtype=np.float64),
            np.asarray(inp.ref_prot_ca, dtype=np.float64),
            pocket_cutoff_A=inp.pocket_cutoff_A,
            rmsd_success_threshold_A=inp.rmsd_success_threshold_A,
        )
        return ToolResponse(
            ok=True,
            tool="evaluate_ligand_posebusters",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mint_publication_figure",),
            guardrails=(
                (
                    "Chemical validity passed but ligand pocket RMSD exceeded threshold (do NOT report as PoseBusters success).",
                )
                if rep.pb_chemical_valid and not rep.rmsd_le_2A
                else ()
            ),
        )

    def _handle_evaluate_nucleic_acid(self, inp: EvaluateNucleicAcidInput) -> ToolResponse:
        import numpy as np

        rep = evaluate_nucleic_acid_structure(
            np.asarray(inp.pred_c1p, dtype=np.float64),
            np.asarray(inp.ref_c1p, dtype=np.float64),
            modality=inp.modality,
            pred_partner_coords=None
            if inp.pred_partner_coords is None
            else np.asarray(inp.pred_partner_coords, dtype=np.float64),
            ref_partner_coords=None
            if inp.ref_partner_coords is None
            else np.asarray(inp.ref_partner_coords, dtype=np.float64),
        )
        return ToolResponse(
            ok=True,
            tool="evaluate_nucleic_acid",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mint_publication_figure",),
        )

    def _handle_reweight_boltzmann_ensemble(
        self, inp: ReweightBoltzmannEnsembleInput
    ) -> ToolResponse:
        poses = [self.workspace.get(pid) for pid in inp.pose_ids] if inp.pose_ids else None
        rep = reweight_boltzmann_ensemble(
            inp.energies_kcal_mol,
            poses=poses,
            log_proposal_densities=inp.log_proposal_densities,
            observables=inp.observables,
            temperature_K=inp.temperature_K,
            min_ess_fraction=inp.min_ess_fraction,
        )
        return ToolResponse(
            ok=True,
            tool="reweight_boltzmann_ensemble",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mint_publication_figure", "run_domain_oracle"),
            guardrails=(
                (
                    "Boltzmann importance weights collapsed (Kish ESS below threshold); sample more states or improve proposal.",
                )
                if rep.weight_collapsed
                else ()
            ),
        )

    def _handle_screen_hla_immunogenicity(self, inp: ScreenHLAImmunogenicityInput) -> ToolResponse:
        if (inp.pose_id is not None) == (inp.sequence is not None):
            raise ValueError(
                "Provide exactly one of `pose_id` or `sequence` to `screen_hla_immunogenicity`, not both or neither."
            )
        src: str | Pose = (
            self.workspace.get(inp.pose_id) if inp.pose_id is not None else str(inp.sequence)
        )
        rep = screen_hla_immunogenicity(
            src,
            chain=inp.chain,
            alleles=inp.alleles,
            strong_threshold=inp.strong_threshold,
            protected_positions_1based=inp.protected_positions_1based,
        )
        return ToolResponse(
            ok=True,
            tool="screen_hla_immunogenicity",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mutate_pose", "mint_publication_figure"),
            guardrails=(
                (
                    "High MHC-I/II epitope burden detected; apply hotspot-preserving deimmunization_proposals.",
                )
                if rep.risk == "high_immunogenicity_risk"
                else ()
            ),
        )

    def _handle_analyze_clinical_pk_window(self, inp: AnalyzeClinicalPKWindowInput) -> ToolResponse:
        rep = analyze_clinical_pk_window(
            dose_mg=inp.dose_mg,
            volume_L=inp.volume_L,
            half_life_h=inp.half_life_h,
            dosing_interval_h=inp.dosing_interval_h,
            c_eff_mg_L=inp.c_eff_mg_L,
            c_tox_mg_L=inp.c_tox_mg_L,
            use_loading_dose=inp.use_loading_dose,
        )
        return ToolResponse(
            ok=True,
            tool="analyze_clinical_pk_window",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mint_publication_figure", "run_domain_oracle"),
            guardrails=(rep.pk_certificate.actionable_fix,) if not rep.regimen_feasible else (),
        )

    def _handle_evaluate_bindcraft_filters(
        self, inp: EvaluateBindCraftFiltersInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id) if inp.pose_id else None
        rep = evaluate_bindcraft_filters(
            pose=pose,
            interface=inp.interface,
            metrics=inp.metrics,
            preset=inp.preset,
            pack_separated=inp.pack_separated,
        )
        nxt = (
            (rep.recommended_next_tool,)
            if rep.recommended_next_tool
            else ("screen_hla_immunogenicity",)
        )
        return ToolResponse(
            ok=True,
            tool="evaluate_bindcraft_filters",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=nxt,
            guardrails=(f"Failed BindCraft gates: {list(rep.failed_gates)}",)
            if not rep.passed
            else (),
        )

    def _handle_mint_publication_figure(self, inp: MintPublicationFigureInput) -> ToolResponse:
        safe_dir = self.workspace.resolve_path(inp.output_dir, label="output_dir")
        rep = mint_publication_figure(
            inp.data,
            safe_dir,
            figure_id=inp.figure_id,
            kind=inp.kind,
            title=inp.title,
            subtitle=inp.subtitle,
            journal_style=inp.journal_style,
            caption_claims=inp.caption_claims,
        )
        return ToolResponse(
            ok=True,
            tool="mint_publication_figure",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("verify_minted_figure",),
        )

    def _handle_verify_minted_figure(self, inp: VerifyMintedFigureInput) -> ToolResponse:
        safe_sp = self.workspace.resolve_path(inp.sidecar_path, label="sidecar_path")
        rep = verify_minted_figure(safe_sp)
        if not rep.verified:
            guards = rep.failed_checks
        elif rep.verification_status == "integrity_only":
            guards = (
                "Figure sidecar verified in `integrity_only` mode (unkeyed SHA-256): NOT cryptographically attested "
                "against write-access forgery. Use Ed25519 DSSE (`ed25519_private_key`) for third-party verification.",
            )
        else:
            guards = ()
        return ToolResponse(
            ok=True,
            tool="verify_minted_figure",
            summary=rep.summary,
            data=rep.to_dict(),
            guardrails=guards,
        )

    def _handle_certify_frontier_barrier(self, inp: CertifyFrontierBarrierInput) -> ToolResponse:
        dispatch: dict[str, Callable[..., Any]] = {
            "flow_matching": certify_flow_matching,
            "pk_compartment": certify_pk_compartment,
            "kabsch_rigidity": certify_kabsch_rigidity,
            "distance_geometry": certify_distance_geometry,
            "docking_funnel": certify_docking_funnel,
            "proper_calibration": certify_proper_calibration,
            "ensemble_diversity": certify_ensemble_diversity,
            "split_leakage": certify_split_leakage,
            "multifidelity_surrogate": certify_multifidelity_surrogate,
            "diffusion_snr": certify_diffusion_snr,
            "hessian_quantization": certify_hessian_quantization,
        }
        fn = dispatch[inp.family]
        cert = fn(**inp.params)
        return ToolResponse(
            ok=True,
            tool="certify_frontier_barrier",
            summary=cert.summary,
            data=cert.to_dict(),
            guardrails=(cert.actionable_fix,) if cert.verdict != "certified" else (),
        )

    def _handle_rerank_multimodel_candidates(
        self, inp: RerankMultimodelCandidatesInput
    ) -> ToolResponse:
        cands = {label: self.workspace.get(pid) for label, pid in inp.candidate_pose_ids.items()}
        rep = rerank_multimodel_candidates(
            cands,
            neural_confidences=inp.neural_confidences,
            source_models=inp.source_models,
            interface=inp.interface,
            physics_weight=inp.physics_weight,
            use_openmm=inp.use_openmm,
        )
        guards: list[str] = []
        if not rep.winner_feasible:
            guards.append(
                "No candidate cleared hard G4 physics gates; run refine_structure_portfolio on the top candidate."
            )
        if rep.overturned_neural_top1:
            guards.append(
                f"Orthogonal physics overturned neural top-1 `{rep.neural_top1_id}` in favor of `{rep.winner_id}`."
            )
        return ToolResponse(
            ok=True,
            tool="rerank_multimodel_candidates",
            pose_id=inp.candidate_pose_ids.get(rep.winner_id),
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("refine_structure_portfolio", "evaluate_bindcraft_filters"),
            guardrails=tuple(guards),
        )

    def _handle_evaluate_preregistered_comparison(
        self, inp: EvaluatePreRegisteredComparisonInput
    ) -> ToolResponse:
        req_c = BenchmarkRunCondition(**inp.required_condition)
        base_c = BenchmarkRunCondition(**inp.baseline_condition)
        cand_c = BenchmarkRunCondition(**inp.candidate_condition)
        spec = BenchmarkProtocolSpec(
            panel_name=inp.panel_name,
            case_ids=tuple(inp.case_ids),
            required_condition=req_c,
            alpha=inp.alpha,
            min_meaningful_delta=inp.min_meaningful_delta,
            prior_exposures=inp.prior_exposures,
        )
        rep = evaluate_preregistered_comparison(
            spec,
            baseline_scores=inp.baseline_scores,
            candidate_scores=inp.candidate_scores,
            baseline_condition=base_c,
            candidate_condition=cand_c,
        )
        return ToolResponse(
            ok=True,
            tool="evaluate_preregistered_comparison",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("audit_manuscript_claims", "mint_publication_figure"),
            guardrails=rep.claim_blockers if not rep.can_claim_generalization else (),
        )

    def _handle_analyze_electrostatics(self, inp: AnalyzeElectrostaticsInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = analyze_electrostatics(
            pose,
            interface=inp.interface,
            ph=inp.ph,
            ionic_strength_M=inp.ionic_strength_M,
            dielectric_eff=inp.dielectric_eff,
            polyelectrolyte_charge_spacing_A=inp.polyelectrolyte_charge_spacing_A,
        )
        return ToolResponse(
            ok=True,
            tool="analyze_electrostatics",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("probe_interface_counterfactuals", "repair_pose"),
            guardrails=(
                (
                    f"{rep.n_repulsive_hotspots} repulsive electrostatic hotspot pair(s) >= +0.5 kcal/mol detected.",
                )
                if rep.n_repulsive_hotspots > 0
                else ()
            ),
        )

    def _handle_analyze_spatial_tme(self, inp: AnalyzeSpatialTMEInput) -> ToolResponse:
        rep = analyze_spatial_tme(
            inp.cell_coords_um,
            inp.cell_types,
            modality=inp.modality,
            infiltration_radius_um=inp.infiltration_radius_um,
            oral_fa=inp.oral_fa,
            oral_fg=inp.oral_fg,
            hepatic_eh=inp.hepatic_eh,
        )
        return ToolResponse(
            ok=True,
            tool="analyze_spatial_tme",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("analyze_clinical_pk_window", "mint_publication_figure"),
            guardrails=(
                (
                    "Binding-site barrier limits tumor penetration; consider smaller miniprotein/VHH modality or affinity tuning.",
                )
                if not rep.penetrates_median_vessel_distance
                else ()
            ),
        )

    def _handle_analyze_conformational_ensemble(
        self, inp: AnalyzeConformationalEnsembleInput
    ) -> ToolResponse:
        frames: Any
        if inp.pose_ids:
            frames = [self.workspace.get(pid) for pid in inp.pose_ids]
        elif inp.ca_frames:
            frames = inp.ca_frames
        else:
            raise ValueError("Provide either `pose_ids` or `ca_frames` (>= 2 frames).")
        rep = analyze_conformational_ensemble(
            frames,
            energies_kcal_mol=inp.energies_kcal_mol,
            cluster_cutoff_A=inp.cluster_cutoff_A,
            constrained_indices_0based=inp.constrained_indices_0based,
        )
        guards: list[str] = []
        if rep.mixing_certificate.verdict != "certified":
            guards.append(rep.mixing_certificate.actionable_fix)
        if rep.constraints_satisfied is False:
            guards.append("Fixed-motif constraint exceeded max_constraint_rmsd_A.")
        return ToolResponse(
            ok=True,
            tool="analyze_conformational_ensemble",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("reweight_boltzmann_ensemble", "mint_publication_figure"),
            guardrails=tuple(guards),
        )

    def _handle_audit_manuscript_claims(self, inp: AuditManuscriptClaimsInput) -> ToolResponse:
        rep = audit_manuscript_claims(
            report_text=inp.report_text,
            explicit_claims=inp.explicit_claims,
            artifacts=inp.artifacts,
            rel_tol=inp.rel_tol,
        )
        return ToolResponse(
            ok=True,
            tool="audit_manuscript_claims",
            summary=rep.summary,
            data=rep.to_dict(),
            guardrails=(
                tuple(it.detail for it in rep.items if it.status != "verified")
                if not rep.all_verified
                else ()
            ),
        )

    def _handle_certify_biophysics_barrier(
        self, inp: CertifyBiophysicsBarrierInput
    ) -> ToolResponse:
        dispatch: dict[str, Callable[..., Any]] = {
            "pocs_projection": certify_pocs_projection,
            "symplectic_md": certify_symplectic_md,
            "glycan_shield_lean": certify_glycan_shield_lean,
            "enzyme_bioavailability": certify_enzyme_bioavailability,
            "msa_covariation": certify_msa_covariation,
            "loop_entropy": certify_loop_entropy,
            "debye_huckel": certify_debye_huckel,
            "turing_fisher": certify_turing_fisher,
        }
        cert = dispatch[inp.family](**inp.params)
        return ToolResponse(
            ok=True,
            tool="certify_biophysics_barrier",
            summary=cert.summary,
            data=cert.to_dict(),
            guardrails=(cert.actionable_fix,) if cert.verdict != "certified" else (),
        )

    def _handle_certify_metrology_barrier(self, inp: CertifyMetrologyBarrierInput) -> ToolResponse:
        dispatch: dict[str, Callable[..., Any]] = {
            "noise_scaling": certify_noise_scaling,
            "crn_variance": certify_crn_variance,
            "anytime_lockstep": certify_anytime_lockstep,
            "shrinkage_estimation": certify_shrinkage_estimation,
            "minimax_indistinguishability": certify_minimax_indistinguishability,
            "markov_mixing": certify_markov_mixing,
            "info_thermo": certify_info_thermo,
            "contrastive_and_quantum": certify_contrastive_and_quantum,
        }
        cert = dispatch[inp.family](**inp.params)
        return ToolResponse(
            ok=True,
            tool="certify_metrology_barrier",
            summary=cert.summary,
            data=cert.to_dict(),
            guardrails=(cert.actionable_fix,) if cert.verdict != "certified" else (),
        )

    def _handle_diagnose_scaling_and_msa(self, inp: DiagnoseScalingAndMSAInput) -> ToolResponse:
        ns_cert = certify_noise_scaling(
            n_samples=inp.n_samples,
            noise_sigma_sq=inp.noise_sigma_sq,
            df_small=inp.df_small,
            df_large=inp.df_large,
            observed_gain=inp.observed_gain,
        )
        data: dict[str, Any] = {"noise_scaling_certificate": ns_cert.to_dict()}
        guards: list[str] = [ns_cert.actionable_fix] if ns_cert.verdict != "certified" else []
        parts = [ns_cert.summary]
        if inp.msa_cluster_sizes:
            msa_cert = certify_msa_covariation(cluster_sizes=inp.msa_cluster_sizes)
            data["msa_covariation_certificate"] = msa_cert.to_dict()
            parts.append(msa_cert.summary)
            if msa_cert.verdict != "certified":
                guards.append(msa_cert.actionable_fix)
        if inp.n_features_p is not None:
            sh_cert = certify_shrinkage_estimation(
                sample_var_b2=inp.noise_sigma_sq,
                target_sq_dist_d2=max(0.05, inp.noise_sigma_sq),
                n_features_p=inp.n_features_p,
                n_samples_n=inp.n_samples,
            )
            data["shrinkage_certificate"] = sh_cert.to_dict()
            parts.append(sh_cert.summary)
            if sh_cert.verdict != "certified":
                guards.append(sh_cert.actionable_fix)
        return ToolResponse(
            ok=True,
            tool="diagnose_scaling_and_msa",
            summary=" | ".join(parts),
            data=data,
            next_suggested_tools=(
                "rerank_multimodel_candidates",
                "evaluate_preregistered_comparison",
            ),
            guardrails=tuple(guards),
        )

    def _handle_openbox_autopilot_brief(self, inp: OpenBoxAutopilotBriefInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        kin = check_backbone_kinematics(pose)
        crep = compute_clashscore(pose, clash_cutoff=0.4, max_report_pairs=200)
        n_sev = sum(1 for _a, _b, ov in crep.worst_clashes if float(ov) >= 1.0)
        rama = compute_ramachandran(pose)
        elec = analyze_electrostatics(pose, interface=inp.interface, ph=inp.ph)
        disulf = [
            f"{pose.residues[d.res_i].pdb_label}-{pose.residues[d.res_j].pdb_label}"
            for d in find_disulfides(pose)
        ]
        ligs = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        brief_iface: dict[str, object] | None = None

        blockers: list[str] = []
        do_not_do: list[str] = []
        if disulf:
            do_not_do.append(f"DO NOT mutate disulfide cysteines: {disulf[:6]}")
        if ligs:
            do_not_do.append(f"DO NOT mutate ligand residues: {ligs[:6]}")

        next_call: dict[str, Any]
        if (
            kin.bond_rmsd_A >= 0.10
            or n_sev > 1
            or (kin.l_chirality_fraction is not None and kin.l_chirality_fraction < 0.99)
        ):
            blockers.append(
                f"Hard G4 physics defect: bond_rmsd={kin.bond_rmsd_A:.4f} A, severe_clashes={n_sev}, L-chiral={kin.l_chirality_fraction}"
            )
            do_not_do.append("DO NOT score/submit distorted coordinates before physics refinement.")
            next_call = {
                "tool": "refine_structure_portfolio",
                "arguments": {"pose_id": inp.pose_id, "arms": ["raw", "pocs", "pack", "pocs_pack"]},
            }
        elif inp.interface is not None:
            bc = evaluate_bindcraft_filters(pose=pose, interface=inp.interface, preset=inp.preset)
            cf = probe_interface_counterfactuals(pose, inp.interface, top_k=5)
            if not bc.passed:
                blockers.append(f"BindCraft `{inp.preset}` failed gates: {list(bc.failed_gates)}")
                next_tool = bc.recommended_next_tool or "repair_pose"
                if next_tool == "repair_pose":
                    _, pb = parse_interface_spec(pose, inp.interface)
                    next_call = {
                        "tool": "repair_pose",
                        "arguments": {
                            "pose_id": inp.pose_id,
                            "interface": inp.interface,
                            "designable_chains": list(pb),
                        },
                    }
                else:
                    next_call = {"tool": next_tool, "arguments": {"pose_id": inp.pose_id}}
            else:
                next_call = {
                    "tool": "screen_hla_immunogenicity",
                    "arguments": {"pose_id": inp.pose_id},
                }
            brief_iface = {
                "bindcraft_passed": bc.passed,
                "failed_gates": list(bc.failed_gates),
                "sole_blocker": bc.sole_blocker,
                "top_stabilizing_hotspots": [e.to_dict() for e in cf.top_stabilizing_hotspots[:4]],
                "top_destabilizing_defects": [
                    e.to_dict() for e in cf.top_destabilizing_defects[:4]
                ],
            }
        else:
            brief_iface = None
            next_call = {"tool": "plan_design_campaign", "arguments": {"pose_id": inp.pose_id}}

        if elec.n_repulsive_hotspots > 0:
            blockers.append(
                f"{elec.n_repulsive_hotspots} repulsive electrostatic hotspot(s) >= +0.5 kcal/mol"
            )

        brief = {
            "pose_id": inp.pose_id,
            "chains": pose.chains,
            "n_residues": pose.n_residues,
            "geometry": {
                "ca_bond_rmsd_A": round(kin.bond_rmsd_A, 4),
                "clashscore": round(crep.clashscore, 2),
                "severe_clashes_1A": n_sev,
                "l_chirality_fraction": kin.l_chirality_fraction,
                "rama_favored_pct": round(rama.favored_pct, 1),
            },
            "electrostatics": {
                "net_charge_e": round(elec.net_charge_e, 2),
                "screened_coulomb_kcal_mol": round(elec.total_screened_coulomb_kcal_mol, 2),
                "thole_pol_kcal_mol": round(elec.thole_polarization_energy_kcal_mol, 3),
                "repulsive_hotspots": elec.n_repulsive_hotspots,
            },
            "interface_brief": brief_iface,
            "protected_disulfides": disulf,
            "protected_ligands": ligs,
            "ranked_blockers": blockers,
            "do_not_do": do_not_do,
            "recommended_next_tool_call": next_call,
        }
        status_tag = "READY" if not blockers else f"{len(blockers)} BLOCKER(S)"
        suggested_tool = str(next_call["tool"])
        return ToolResponse(
            ok=True,
            tool="openbox_autopilot_brief",
            pose_id=inp.pose_id,
            summary=(
                f"OpenBox Autopilot Brief `{inp.pose_id}` [{status_tag}]: "
                f"clash={crep.clashscore:.1f}, bond={kin.bond_rmsd_A:.4f} A, rama={rama.favored_pct:.1f}%, "
                f"next -> `{suggested_tool}`."
            ),
            data=brief,
            next_suggested_tools=(suggested_tool,),
            guardrails=tuple(do_not_do),
        )

    def _handle_predict_virtual_cell_shift(self, inp: PredictVirtualCellShiftInput) -> ToolResponse:
        cs = encode_cell_sentence(inp.expression_tpm, cell_type=inp.cell_type, tissue=inp.tissue)
        ppi = {k: tuple(v) for k, v in inp.ppi_neighbors.items()}
        pert = PerturbationSpec(
            name=inp.perturbation_name,
            perturbation_class=inp.perturbation_class,
            smiles=inp.smiles,
            target_genes=tuple(inp.target_genes),
            edit_mode=inp.edit_mode,
            dose_uM=inp.dose_uM,
            duration_h=inp.duration_h,
            ppi_neighbors=ppi,
        )
        vc = MechanisticPathwayVirtualCell()
        shift = vc.predict_shift(cs, pert)
        data = shift.to_dict()
        data["cell_sentence"] = cs.to_dict()
        data["backend_discovery"] = discover_cellgemma_backend()
        guards = [
            f"Resistance pathway activated: {flag}"
            for flag in shift.activated_resistance_pathways[:4]
        ]
        if shift.antigen_presentation_delta_lfc >= 0.4:
            guards.append(
                f"MHC-I machinery elevated ({shift.antigen_presentation_delta_lfc:+.2f} LFC): "
                "audit binder T-cell immunogenicity via `screen_hla_immunogenicity`."
            )
        return ToolResponse(
            ok=True,
            tool="predict_virtual_cell_shift",
            summary=shift.summary,
            data=data,
            next_suggested_tools=(
                "codesign_virtual_cell_to_structure",
                "evaluate_perturbation_benchmark",
            ),
            guardrails=tuple(guards),
        )

    def _handle_codesign_virtual_cell_to_structure(
        self, inp: CoDesignVirtualCellToStructureInput
    ) -> ToolResponse:
        tumor_cs = encode_cell_sentence(
            inp.tumor_expression_tpm, cell_type="solid_tumor", tissue="tumor"
        )
        healthy_map = {
            org: encode_cell_sentence(expr, cell_type=f"healthy_{org}", tissue=org)
            for org, expr in inp.healthy_vital_expression_tpm.items()
        }
        priming = (
            PerturbationSpec(
                name=inp.priming_name,
                perturbation_class=inp.priming_class,
                smiles=inp.priming_smiles,
                target_genes=tuple(inp.priming_target_genes),
                dose_uM=inp.priming_dose_uM,
            )
            if inp.priming_name is not None
            else None
        )
        pose = self.workspace.get(inp.pose_id) if inp.pose_id is not None else None
        rep = codesign_virtual_cell_to_structure(
            target_gene=inp.target_gene,
            tumor_cell=tumor_cs,
            healthy_vital_cells=healthy_map,
            priming_perturbation=priming,
            pose=pose,
            interface=inp.interface,
            binder_chain=inp.binder_chain,
            preferred_modality=inp.preferred_modality,
            median_vessel_distance_um=inp.median_vessel_distance_um,
            min_engageable_tpm=inp.min_engageable_tpm,
        )
        next_tools = tuple(
            dict.fromkeys(str(c["tool"]) for c in rep.recommended_next_calls if "tool" in c)
        ) or ("plan_design_campaign",)
        return ToolResponse(
            ok=True,
            tool="codesign_virtual_cell_to_structure",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=next_tools,
            guardrails=rep.do_not_do,
        )

    def _handle_evaluate_perturbation_benchmark(
        self, inp: EvaluatePerturbationBenchmarkInput
    ) -> ToolResponse:
        rep = evaluate_perturbation_benchmark(
            observed_deltas=inp.observed_deltas,
            predicted_deltas=inp.predicted_deltas,
            population_mean_delta=inp.population_mean_delta,
            donor_or_cellline_cluster_sizes=inp.donor_or_cellline_cluster_sizes,
            top_k=inp.top_k,
        )
        guards: list[str] = []
        if not rep.beats_population_baseline:
            guards.append(
                "Model did NOT certify a statistically distinguishable lift over the population-average baseline."
            )
        if (
            rep.split_leakage_certificate is not None
            and rep.split_leakage_certificate.verdict != "certified"
        ):
            guards.append(rep.split_leakage_certificate.summary)
        return ToolResponse(
            ok=True,
            tool="evaluate_perturbation_benchmark",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("codesign_virtual_cell_to_structure", "run_domain_oracle"),
            guardrails=tuple(guards),
        )

    def _handle_kin_optimize_pose(self, inp: KinOptimizePoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        opt_pose, rep = kin_optimize_pose(
            pose,
            bb=inp.bb,
            chi=inp.chi,
            jump=inp.jump,
            max_iter=inp.max_iter,
            kin_dtype=inp.kin_dtype,
            ca_restraint_sd_A=inp.ca_restraint_sd_A,
        )
        out_id = inp.output_pose_id or f"{inp.pose_id}_kin"
        self.workspace.register(
            opt_pose,
            pose_id=out_id,
            operation="kin_optimize_pose",
            parent_id=inp.pose_id,
            params={"bb": inp.bb, "chi": inp.chi, "jump": inp.jump, "kin_dtype": inp.kin_dtype},
        )
        data = rep.to_dict()
        data["output_pose_id"] = out_id
        return ToolResponse(
            ok=True,
            tool="kin_optimize_pose",
            pose_id=out_id,
            summary=rep.summary,
            data=data,
            next_suggested_tools=("explain_diff", "score_pose", "catcif_archive"),
        )

    def _handle_decompose_ligand_fragments(
        self, inp: DecomposeLigandFragmentsInput
    ) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = decompose_ligand_fragments(
            pose,
            ligand_resname=inp.ligand_resname,
            device=str(pose.device),
            max_fragments=inp.max_fragments,
            compute_gradients=inp.compute_gradients,
        )
        guards: list[str] = []
        if not rep.additivity_verified:
            guards.append(
                f"Fragment additivity residual {rep.additivity_residual_reu:+.4f} REU exceeded noise floor."
            )
        return ToolResponse(
            ok=True,
            tool="decompose_ligand_fragments",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("analyze_ligand", "kin_optimize_pose"),
            guardrails=tuple(guards),
        )

    def _handle_analyze_metal_na_physics(self, inp: AnalyzeMetalNAPhysicsInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = analyze_metal_and_na_physics(pose, compute_gradients=inp.compute_gradients)
        return ToolResponse(
            ok=True,
            tool="analyze_metal_na_physics",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("score_pose", "kin_optimize_pose"),
        )

    def _handle_pack_conjugated_groups(self, inp: PackConjugatedGroupsInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        packed, rep = pack_conjugated_groups(
            pose,
            protect_disulfides=inp.protect_disulfides,
            seed=inp.seed,
        )
        out_id = inp.output_pose_id or f"{inp.pose_id}_conjpack"
        self.workspace.register(
            packed,
            pose_id=out_id,
            operation="pack_conjugated_groups",
            parent_id=inp.pose_id,
            params={"protect_disulfides": inp.protect_disulfides, "seed": inp.seed},
        )
        data = rep.to_dict()
        data["output_pose_id"] = out_id
        return ToolResponse(
            ok=True,
            tool="pack_conjugated_groups",
            pose_id=out_id,
            summary=rep.summary,
            data=data,
            next_suggested_tools=("explain_diff", "score_pose"),
        )

    def _handle_catcif_archive(self, inp: CatCIFArchiveInput) -> ToolResponse:
        arch_path = self.workspace.resolve_path(inp.archive_path, label="archive_path")
        if inp.action == "create":
            pids = inp.pose_ids or [str(p["pose_id"]) for p in self.workspace.list_poses()]
            if not pids:
                raise ValueError("No poses available in workspace to archive into CatCIF.")
            entries = {pid: self.workspace.get(pid).to_pdb_string() for pid in pids}
            arch = write_catcif_archive(
                arch_path,
                entries,
                ed25519_private_key=inp.ed25519_private_key,
            )
            data: dict[str, object] = {
                "action": "create",
                "archive_path": str(arch.archive_path),
                "index_path": str(arch.index_path),
                "n_entries": arch.n_entries,
                "entries": arch.list_entries(),
                "merkle_root_sha256": arch.merkle_root_sha256,
                "verification": None,
            }
            return ToolResponse(
                ok=True,
                tool="catcif_archive",
                summary=f"Created CatCIF archive {arch.archive_path.name} with {arch.n_entries} entries (merkle={arch.merkle_root_sha256[:12]}).",
                data=data,
                next_suggested_tools=("catcif_archive", "load_pose"),
            )
        if inp.action == "list":
            arch = CatCIFArchive.open(arch_path)
            data = {
                "action": "list",
                "archive_path": str(arch.archive_path),
                "index_path": str(arch.index_path),
                "n_entries": arch.n_entries,
                "entries": arch.list_entries(),
                "merkle_root_sha256": arch.merkle_root_sha256,
                "verification": None,
            }
            return ToolResponse(
                ok=True,
                tool="catcif_archive",
                summary=f"Listed CatCIF archive {arch.archive_path.name}: {arch.n_entries} entries.",
                data=data,
                next_suggested_tools=("load_pose", "catcif_archive"),
            )
        ver = verify_catcif_archive(
            arch_path,
            ed25519_public_key=inp.ed25519_public_key,
            expected_merkle_root=inp.expected_merkle_root,
            require_status="attested_asymmetric" if inp.require_attested else None,
        )
        arch = CatCIFArchive.open(arch_path)
        data = {
            "action": "verify",
            "archive_path": str(arch.archive_path),
            "index_path": str(arch.index_path),
            "n_entries": ver.n_entries,
            "entries": arch.list_entries(),
            "merkle_root_sha256": ver.merkle_root_sha256,
            "verification": ver.to_dict(),
        }
        return ToolResponse(
            ok=True,
            tool="catcif_archive",
            summary=ver.summary,
            data=data,
            next_suggested_tools=("load_pose",),
            guardrails=() if ver.verified else tuple(ver.issues),
        )

    def _handle_batch_score_poses(self, inp: BatchScorePosesInput) -> ToolResponse:
        poses = [self.workspace.get(pid) for pid in inp.pose_ids]
        if inp.interface is not None:
            rep = batch_interface_ddg(
                poses,
                inp.interface,
                verify_top_k_on_cpu=inp.verify_top_k_on_cpu,
            )
        else:
            rep = batch_score_poses(
                poses,
                verify_top_k_on_cpu=inp.verify_top_k_on_cpu,
            )
        guards: list[str] = []
        if rep.noise_ambiguous_adjacent_pairs:
            guards.append(
                f"{len(rep.noise_ambiguous_adjacent_pairs)} adjacent pair(s) fall within CUDA scatter noise floor; verify top-K on CPU."
            )
        return ToolResponse(
            ok=True,
            tool="batch_score_poses",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("select_diverse_portfolio", "kin_optimize_pose"),
            guardrails=tuple(guards),
        )

    def _handle_select_diverse_portfolio(self, inp: SelectDiversePortfolioInput) -> ToolResponse:
        if len(inp.pose_ids) != len(inp.metric_values):
            raise ValueError(
                f"pose_ids ({len(inp.pose_ids)}) and metric_values ({len(inp.metric_values)}) must have equal length."
            )
        rows = [
            DesignRow(
                design_id=pid,
                sequence=self.workspace.get(pid).sequence(),
                structures=(StructureStepRecord(name=pid, path=pid, step_name="workspace"),),
                metrics={"score": float(val)},
            )
            for pid, val in zip(inp.pose_ids, inp.metric_values, strict=True)
        ]
        rep = select_certified_diverse_portfolio(
            DesignTable(rows),
            metric_col="score",
            direction=inp.direction,
            max_seq_identity=inp.max_seq_identity,
            target_count=inp.target_count,
            require_target=inp.require_target,
            correlation=inp.correlation,
        )
        return ToolResponse(
            ok=True,
            tool="select_diverse_portfolio",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("catcif_archive", "evaluate_campaign_gate"),
        )

    def _handle_evaluate_campaign_gate(self, inp: EvaluateCampaignGateInput) -> ToolResponse:
        rep = evaluate_campaign_gate(
            inp.arm_name,
            n_passed=inp.n_passed,
            n_total=inp.n_total,
            baseline_rate=inp.baseline_rate,
            target_rate=inp.target_rate,
            sequential_diffs=inp.sequential_diffs,
            alpha=inp.alpha,
            n_exposures=inp.n_exposures,
            diagnostic_rounds_used=inp.diagnostic_rounds_used,
        )
        guards: list[str] = []
        if rep.circuit_breaker_triggered:
            guards.append(
                f"Zero-pass circuit breaker triggered ({rep.n_passed}/{rep.n_total}): do NOT scale arm."
            )
        return ToolResponse(
            ok=True,
            tool="evaluate_campaign_gate",
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("select_diverse_portfolio", "batch_score_poses"),
            guardrails=tuple(guards),
        )

    def _handle_certify_minimal_repair(self, inp: CertifyMinimalRepairInput) -> ToolResponse:
        before = self.workspace.get(inp.pose_id)
        spec = MinimalConstraintSpec(scope=inp.scope)
        out_id: str | None = None
        if inp.after_pose_id is not None:
            after = self.workspace.get(inp.after_pose_id)
            cert = certify_minimal_intervention(
                before,
                after,
                constraints=spec,
                budget_A2=inp.budget_A2,
            )
            out_id = inp.after_pose_id
        else:
            after, cert = project_minimal_intervention(
                before,
                constraints=spec,
                budget_A2=inp.budget_A2,
                max_outer_iters=inp.max_outer_iters,
            )
            if not cert.irreparable_within_budget:
                out_id = inp.output_pose_id or f"{inp.pose_id}_minrepair"
                self.workspace.register(
                    after,
                    pose_id=out_id,
                    operation="certify_minimal_repair",
                    parent_id=inp.pose_id,
                    params={"scope": inp.scope, "budget_A2": inp.budget_A2},
                )

        cat_path: str | None = None
        blame_path: str | None = None
        if inp.seal_catcif_path is not None and not cert.irreparable_within_budget:
            resolved = self.workspace.resolve_path(inp.seal_catcif_path, label="seal_catcif_path")
            arch, mpath = seal_minimal_intervention_catcif(
                before,
                after,
                cert,
                resolved,
                ed25519_private_key=inp.ed25519_private_key,
            )
            cat_path = str(arch.archive_path)
            blame_path = str(mpath)

        data = cert.to_dict()
        data["output_pose_id"] = out_id
        data["catcif_archive_path"] = cat_path
        data["blame_manifest_path"] = blame_path
        guards: list[str] = [
            "MinimalInterventionCertificate certifies constraint feasibility & squared-displacement minimality ONLY (certifies_accuracy=False)."
        ]
        if cert.irreparable_within_budget:
            guards.append(
                f"IRREPARABLE within budget={cert.budget_A2} A^2: Lean floor L={cert.displacement_sq_lower_bound_A2:.4f} A^2 exceeds budget."
            )
        elif not cert.feasible:
            guards.append(
                f"Repaired pose still has {cert.n_violations_after} remaining constraint violation(s)."
            )
        return ToolResponse(
            ok=True,
            tool="certify_minimal_repair",
            pose_id=out_id or inp.pose_id,
            summary=cert.summary,
            data=data,
            next_suggested_tools=("explain_diff", "analyze_structural_reach", "catcif_archive"),
            guardrails=tuple(guards),
        )

    def _handle_analyze_structural_reach(self, inp: AnalyzeStructuralReachInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        rep = analyze_structural_reach(
            pose,
            interface=inp.interface,
            max_dG_separated=inp.max_dG_separated,
            min_sc=inp.min_sc,
            min_dSASA=inp.min_dSASA,
            max_ablations=inp.max_ablations,
            noise_floor_policy=inp.noise_floor_policy,
            protect_disulfides=inp.protect_disulfides,
        )
        guards: list[str] = [rep.honesty_caveat]
        if rep.n_noise_ambiguous > 0:
            guards.append(
                f"{rep.n_noise_ambiguous} residue(s) fall within the substrate noise floor ({rep.noise_floor_reu:.4e} REU); verify on single-thread CPU or ensemble."
            )
        return ToolResponse(
            ok=True,
            tool="analyze_structural_reach",
            pose_id=inp.pose_id,
            summary=rep.summary,
            data=rep.to_dict(),
            next_suggested_tools=("mutate_pose", "certify_minimal_repair", "diagnose_pose"),
            guardrails=tuple(guards),
        )

    def _handle_assess_path_disagreement(self, inp: AssessPathDisagreementInput) -> ToolResponse:
        pose_a = self.workspace.get(inp.reference_pose_id)
        pose_b = self.workspace.get(inp.query_pose_id)
        spec = MinimalConstraintSpec(scope=inp.scope)
        rep = assess_kinematic_path_disagreement(
            pose_a,
            pose_b,
            n_waypoints=inp.n_waypoints,
            constraints=spec,
        )
        mid_id: str | None = None
        if (
            inp.store_midpoint_pose_id is not None
            and rep.consensus_safe
            and rep.consensus_midpoint_pose is not None
        ):
            mid_id = inp.store_midpoint_pose_id
            self.workspace.register(
                rep.consensus_midpoint_pose,
                pose_id=mid_id,
                operation="assess_path_disagreement_midpoint",
                parent_id=inp.reference_pose_id,
                params={"query_pose_id": inp.query_pose_id, "n_waypoints": inp.n_waypoints},
            )
        data = rep.to_dict()
        data["midpoint_pose_id"] = mid_id
        guards: list[str] = []
        if not rep.consensus_safe:
            guards.append(rep.recommendation)
        return ToolResponse(
            ok=True,
            tool="assess_path_disagreement",
            pose_id=mid_id or inp.reference_pose_id,
            summary=rep.summary,
            data=data,
            next_suggested_tools=("certify_minimal_repair", "explain_diff"),
            guardrails=tuple(guards),
        )
