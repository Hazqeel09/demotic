"""Strict Pydantic-validated AgentToolbox with OpenAI, Anthropic, Gemini, and MCP tool schema exporters.

Every tool call returns a compact, token-efficient ``ToolResponse`` envelope with
structured data, human-readable summary, ``next_suggested_tools``, and explicit
``recovery_hint`` on errors so AI agents self-correct cleanly without raw tracebacks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from demotic.agent.workspace import AgentWorkspace
from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import InterfaceAnalyzer, interface_score_ensemble
from demotic.analysis.metrics import compute_clashscore
from demotic.analysis.solvation import analyze_interface_solvation
from demotic.analysis.specificity import compute_specificity_margin
from demotic.analysis.stability import analyze_bound_vs_unbound, analyze_monomer_stability
from demotic.analysis.surface import compute_packstat, compute_shape_complementarity
from demotic.core.pose import Pose
from demotic.core.prep import prepare_structure
from demotic.dbtl.active_learning import AcquisitionKind, ActiveLearningAdvisor
from demotic.dbtl.ledger import DBTLLedger
from demotic.design.antibody import analyze_antibody_interface
from demotic.design.developability import compute_developability, route_to_assay
from demotic.design.docking import DockingRefiner
from demotic.design.scanning import AlanineScanner
from demotic.diagnostics.campaign import CampaignAnalyzer, select_diverse_shortlist
from demotic.diagnostics.diagnosis import DesignDoctor
from demotic.diagnostics.explain import explain_diff
from demotic.diagnostics.repair import DesignRepairer
from demotic.landscape.multistate import analyze_ph_switch
from demotic.ligand.analyzer import LigandInterfaceAnalyzer
from demotic.movers.packing import MutateResidueMover
from demotic.movers.relax import FastRelaxMover, OpenMMRelaxMover
from demotic.planning.policy import MetricRule, SelectionPolicy, VetoRule, accept_improvement
from demotic.planning.voi import ActionSpec, CandidateBelief, plan_next_action
from demotic.scoring.mlip import MLIPScoreFunction
from demotic.scoring.openmm_scoring import OpenMMScoreFunction
from demotic.scoring.score_function import ScoreFunction
from demotic.steer.steering import PhysicsSteeringGuide, SteeringWeights
from demotic.validation.certification import certify
from demotic.validation.decoy_generator import DecoyKind, make_decoys

# ---------------------------------------------------------------------------
# Strict Pydantic Input Schemas (used for validation + LLM JSON schema export)
# ---------------------------------------------------------------------------

class LoadPoseInput(BaseModel):
    path: str | None = Field(default=None, description="Path to a PDB or mmCIF structure file.")
    sequence: str | None = Field(default=None, description="1-letter amino acid sequence (use '/' for multiple chains) to build an idealized extended pose.")
    boltz_dir: str | None = Field(default=None, description="Path to a Boltz-1/2/Gen output directory (auto-loads structure + PAE + pLDDT).")
    alphafold_dir: str | None = Field(default=None, description="Path to an AlphaFold2/3/ColabFold output directory (auto-loads structure + PAE + pLDDT).")
    pose_id: str | None = Field(default=None, description="Optional friendly handle name.")
    chains: list[str] | None = Field(default=None, description="Optional chain ID whitelist.")
    prepare_ligands: bool = Field(default=False, description="Parameterize small-molecule ligands with RosettaGenFF (recommended for mmCIF complexes).")
    fix_structure: bool = Field(default=False, description="Repair missing heavy atoms & nonstandard residues via PDBFixer before loading.")
    device: str | None = Field(default=None, description="'auto', 'cuda', or 'cpu'.")


class ListPosesInput(BaseModel):
    pass


class InspectPoseInput(BaseModel):
    pose_id: str = Field(description="Pose handle in the workspace.")


class SavePoseInput(BaseModel):
    pose_id: str = Field(description="Pose handle to export.")
    output_path: str = Field(description="Destination .pdb or .cif file path.")


class ScorePoseInput(BaseModel):
    pose_id: str = Field(description="Pose handle to score.")
    include_openmm: bool = Field(default=False, description="Also evaluate independent AMBER ff14SB + GBn2 molecular mechanics energy.")


class DiagnosePoseInput(BaseModel):
    pose_id: str = Field(description="Pose handle to diagnose with Glass-Box DesignDoctor.")
    interface: str | None = Field(default=None, description="Optional interface spec like 'A_B' or 'E_I'.")
    designable_chains: list[str] | None = Field(default=None, description="Chains editable for mutation recommendations.")
    pack_separated: bool = Field(default=False, description="Repack interface in separated state during dG evaluation.")


class ExplainDiffInput(BaseModel):
    pose_before: str = Field(description="Baseline pose handle.")
    pose_after: str = Field(description="Modified pose handle.")


class RepairPoseInput(BaseModel):
    pose_id: str = Field(description="Pose handle to repair.")
    output_pose_id: str | None = Field(default=None, description="Optional handle name for the repaired pose.")
    interface: str | None = Field(default=None, description="Optional interface spec like 'E_I'.")
    designable_chains: list[str] | None = Field(default=None, description="Editable chain IDs.")
    max_sites: int = Field(default=3, ge=1, le=20, description="Max causal bottleneck sites to scan.")
    max_mutations: int = Field(default=2, ge=0, le=10, description="Max verified mutations to apply.")
    relax_after: bool = Field(default=False, description="Run local FastRelax after applying mutations.")


class MutatePoseInput(BaseModel):
    pose_id: str = Field(description="Source pose handle.")
    target: str = Field(description="Residue PDB label (e.g. 'A:42' or 'E:184A').")
    new_aa: str = Field(description="Target canonical amino acid (1-letter or 3-letter).")
    repack_radius: float = Field(default=6.0, ge=0.0, le=15.0, description="Local repacking shell radius in Angstroms.")
    output_pose_id: str | None = Field(default=None, description="Optional handle for mutated pose.")


class RelaxPoseInput(BaseModel):
    pose_id: str = Field(description="Source pose handle.")
    engine: str = Field(default="fastrelax", description="'fastrelax' (Rosetta beta2016) or 'openmm' (AMBER ff14SB + GBn2).")
    repeats: int = Field(default=1, ge=1, le=5, description="FastRelax repeats.")
    constrain_ca: bool = Field(default=True, description="Apply harmonic CA backbone restraints.")
    output_pose_id: str | None = Field(default=None, description="Optional handle for relaxed pose.")


class AnalyzeInterfaceInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface chain split, e.g. 'E_I' or 'HL_A'.")
    pack_separated: bool = Field(default=True, description="Symmetrically repack bound & separated interface states.")
    replicates: int = Field(default=2, ge=1, le=10, description="Stochastic packer replicates.")
    compute_openmm_mmgbsa: bool = Field(default=False, description="Cross-validate binding free energy with OpenMM AMBER/GBn2.")


class AlanineScanInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec, e.g. 'A_D'.")
    replicates: int = Field(default=2, ge=1, le=10, description="Packer replicates per site.")
    top_k: int = Field(default=15, ge=1, le=100, description="Return top K destabilizing hotspots.")


class AnalyzeLigandInput(BaseModel):
    pose_id: str = Field(description="Protein-ligand pose handle (loaded with prepare_ligands=True).")
    ligand_resname: str | None = Field(default=None, description="Optional 3-letter ligand code.")
    compute_strain: bool = Field(default=True, description="Compute internal ligand strain energy.")


class DevelopabilityInput(BaseModel):
    pose_id: str = Field(description="Pose handle to assess.")
    ph: float = Field(default=7.4, ge=1.0, le=13.0, description="Target formulation pH.")


class DockPoseInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec, e.g. 'A_D'.")
    n_decoys: int = Field(default=3, ge=1, le=20, description="Number of local docking trajectories.")
    output_pose_id: str | None = Field(default=None, description="Optional handle for best refined decoy.")


class CampaignRankInput(BaseModel):
    pose_ids: list[str] = Field(min_length=1, description="List of pose handles to compare and Pareto-rank.")
    interface: str | None = Field(default=None, description="Optional interface spec for interface objectives.")


class MakeDecoysInput(BaseModel):
    pose_id: str = Field(description="Reference positive pose handle.")
    interface: str | None = Field(default=None, description="Optional interface spec like 'E_I' (required for rigid_body).")
    kinds: list[str] = Field(
        default=["sequence_scramble", "surface_shuffle", "greasy_interface", "charge_swap"],
        description="Adversarial decoy kinds: sequence_scramble, surface_shuffle, chain_reverse, greasy_interface, charge_swap, rigid_body.",
    )
    n_per_kind: int = Field(default=1, ge=1, le=10, description="Number of decoys per kind.")
    repack: bool = Field(default=True, description="Repack side chains on generated decoys.")
    seed: int = Field(default=42, description="Deterministic RNG seed.")


class CertifyDescriptorInput(BaseModel):
    metric: str = Field(
        description="Built-in metric to certify: 'total_score', 'clashscore', 'packstat', 'sc_value', 'dG_separated', 'dG_cross', 'delta_unsat_hbonds'."
    )
    control_pose_ids: list[str] = Field(min_length=1, description="Positive control pose handles.")
    decoy_pose_ids: list[str] = Field(min_length=1, description="Negative decoy pose handles.")
    interface: str | None = Field(default=None, description="Required for interface metrics (sc_value, dG_separated, dG_cross, delta_unsat_hbonds).")
    target_fpr: float = Field(default=0.05, ge=0.0, lt=1.0, description="Target false-positive rate for cutoff calibration.")
    min_samples_per_class: int = Field(default=5, ge=1, description="Minimum controls and decoys for full certification.")


class ScoreInterfaceEnsembleInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface spec like 'E_I'.")
    n: int = Field(default=5, ge=2, le=20, description="Number of independent stochastic packing draws.")
    pack_separated: bool = Field(default=True, description="Symmetrically repack bound & unbound states per draw.")


class ShortlistDiverseInput(BaseModel):
    pose_ids: list[str] = Field(min_length=1, description="Candidate pose handles to shortlist.")
    k: int = Field(default=5, ge=1, le=100, description="Maximum number of diverse candidates to return.")
    interface: str | None = Field(default=None, description="Optional interface spec for interface objectives.")
    tm_threshold: float = Field(default=0.80, ge=0.0, le=1.0, description="TM-score clustering threshold.")
    seq_id_threshold: float = Field(default=0.85, ge=0.0, le=1.0, description="Sequence identity clustering threshold.")
    max_clashscore: float = Field(default=15.0, ge=0.0, description="Hard veto cutoff on MolProbity clashscore.")


class AnalyzeAntibodyInput(BaseModel):
    pose_id: str = Field(description="Antibody or nanobody (VHH) complex pose handle.")
    antibody_chains: list[str] | None = Field(default=None, description="Optional antibody chain IDs (auto-detected via IMGT anchors if omitted).")
    antigen_chains: list[str] | None = Field(default=None, description="Optional antigen chain IDs (remaining chains if omitted).")
    target_epitope: list[str] | None = Field(default=None, description="Optional requested target epitope residue labels, e.g. ['C:45', 'C:48-52'].")
    contact_cutoff: float = Field(default=4.5, gt=0.0, le=12.0, description="Heavy-atom contact distance cutoff in Angstroms.")
    ph: float = Field(default=7.4, ge=1.0, le=13.0, description="Solution pH for TAP electrostatic calculations.")


class AnalyzeStabilityInput(BaseModel):
    pose_id: str = Field(description="Pose handle to analyze for monomer stability (or bound complex).")
    unbound_pose_id: str | None = Field(default=None, description="Optional unbound monomer pose handle to compute bound-vs-unbound conformational pre-organization & reorganization strain.")
    binder_chains: list[str] | None = Field(default=None, description="Optional binder chain IDs within bound complex (required when unbound_pose_id is provided on a multichain complex).")


class CheckSpecificityInput(BaseModel):
    design_name: str = Field(default="design", description="Name of the candidate binder being audited.")
    on_target_scores: list[float] = Field(min_length=1, description="On-target binding scores (or ensemble draws).")
    off_target_scores: dict[str, list[float]] = Field(description="Mapping off_target_name -> list of off-target scores.")
    metric_name: str = Field(default="dG_separated", description="Name of the binding metric being compared.")
    higher_is_better: bool = Field(default=False, description="True for ipSAE/Sc; False for dG_separated/KD.")
    margin_threshold: float = Field(default=1.0, ge=0.0, description="Minimum selectivity margin required to pass.")


class DBTLAdviseInput(BaseModel):
    assay_name: str = Field(description="Wet-lab assay name (e.g. 'spr_kd_nm', 'binding_binary').")
    designs: list[dict[str, Any]] = Field(min_length=2, description="List of design dicts: {'design_id', 'features': {...}, 'sequence': '', 'in_silico_passed': true}.")
    assays: list[dict[str, Any]] = Field(min_length=2, description="List of wet-lab assay dicts: {'design_id', 'value', 'higher_is_better': false, 'censoring': 'exact', 'is_hit': true/false}.")
    batch_size: int = Field(default=4, ge=1, le=96, description="Number of untested candidates to propose for the next wet-lab round.")
    acquisition: str = Field(default="ei", description="Active-learning acquisition function: 'ei', 'ucb', 'pi', or 'ts'.")
    log_transform: bool = Field(default=False, description="Apply log10 transform to assay values (recommended for KD/IC50 in nM).")


class AnalyzeSolvationInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface split, e.g. 'E_I' or 'AB_C'.")
    grid_spacing: float = Field(default=0.85, ge=0.5, le=2.0, description="3D interfacial cavity water grid spacing in Angstroms.")


class SteerPoseInput(BaseModel):
    pose_id: str = Field(description="Source pose handle to steer with differentiable physics.")
    interface: str | None = Field(default=None, description="Optional interface spec like 'E_I'.")
    target_epitope: list[str] | None = Field(default=None, description="Optional target epitope residue labels.")
    n_steps: int = Field(default=20, ge=1, le=200, description="Number of differentiable physics steering gradient steps.")
    lr: float = Field(default=0.025, gt=0.0, le=0.5, description="Coordinate steering step size.")
    tether_weight: float = Field(default=0.5, ge=0.0, le=10.0, description="Harmonic backbone tether weight.")
    output_pose_id: str | None = Field(default=None, description="Optional handle name for the steered pose.")


class AnalyzePHSwitchInput(BaseModel):
    pose_id: str = Field(description="Complex pose handle.")
    interface: str = Field(description="Interface split, e.g. 'E_I' or 'AB_C'.")
    ph_high: float = Field(default=7.4, ge=1.0, le=13.0, description="Physiological pH (default 7.4).")
    ph_low: float = Field(default=5.5, ge=1.0, le=13.0, description="Acidic endosomal pH (default 5.5).")


class ScoreMLIPInput(BaseModel):
    pose_id: str = Field(description="Pose handle to evaluate with the pluggable MLIP backend.")
    interface: str | None = Field(default=None, description="Optional interface split (e.g. 'E_I') to also compute rigid binding dG in kcal/mol.")


class PlanNextActionInput(BaseModel):
    candidates: list[dict[str, Any]] = Field(min_length=1, description="List of candidate belief dicts: {'candidate_id', 'mean_utility', 'std_utility', 'is_vetoed': false}.")
    actions: list[dict[str, Any]] = Field(min_length=1, description="List of action dicts: {'action_id', 'action_kind', 'candidate_id', 'cost_usd', 'turnaround_hours': 1.0, 'measurement_noise_std': 0.05}.")
    budget_usd: float = Field(default=1000.0, gt=0.0, description="Remaining financial budget in USD.")
    time_cost_per_hour_usd: float = Field(default=0.0, ge=0.0, description="Optional wall-clock opportunity cost per hour.")
    min_voi_per_effective_cost: float = Field(default=1e-4, ge=0.0, description="Stopping rule ROI threshold.")


class RouteToAssayInput(BaseModel):
    pose_id: str | None = Field(default=None, description="Workspace pose handle (optional if sequence is provided).")
    sequence: str | None = Field(default=None, description="1-letter amino acid sequence ('/' separated for multi-chain).")
    is_cyclic: bool = Field(default=False, description="Whether the peptide is head-to-tail or disulfide cyclic.")
    has_noncanonical_aa: bool = Field(default=False, description="Whether the construct requires non-canonical amino acids.")


class AcceptImprovementInput(BaseModel):
    baseline: dict[str, float] = Field(description="Baseline candidate metric dictionary.")
    candidate: dict[str, float] = Field(description="Proposed candidate metric dictionary.")
    primary_rules: list[dict[str, Any]] = Field(default_factory=list, description="Primary gain rules: [{'name', 'direction': 'max'|'min', 'min_gain': 0.0}].")
    orthogonal_rules: list[dict[str, Any]] = Field(default_factory=list, description="Orthogonal non-regression/corroboration rules: [{'name', 'direction', 'min_gain': 0.0, 'max_regression': 0.0}].")
    vetoes: list[dict[str, Any]] = Field(default_factory=list, description="Hard veto rules: [{'name', 'op': '<='|'>=', 'threshold': 15.0}].")
    require_n_orthogonal_non_regressing: int = Field(default=0, ge=0)
    require_n_orthogonal_improving: int = Field(default=0, ge=0)


class SaveWorkspaceInput(BaseModel):
    directory: str = Field(description="Destination directory path for durable workspace snapshot (poses + PredictedComplex arrays + SHA-256 ledger).")


# ---------------------------------------------------------------------------
# Tool Response & Tool Spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolResponse:
    """Canonical structured response envelope returned to AI agents."""

    ok: bool
    tool: str
    summary: str
    data: dict[str, Any]
    pose_id: str | None = None
    next_suggested_tools: tuple[str, ...] = ()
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
        else:
            payload["error_type"] = self.error_type
            payload["error_message"] = self.error_message
            if self.recovery_hint:
                payload["recovery_hint"] = self.recovery_hint
        return payload


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], ToolResponse]


def _recovery_hint_for(exc: Exception, tool_name: str) -> str:
    msg = str(exc)
    low = msg.lower()
    if isinstance(exc, ValidationError):
        return f"Fix invalid arguments for `{tool_name}` according to its JSON schema."
    if isinstance(exc, KeyError) and "pose_id" in low:
        return "Call `list_poses` to inspect active pose handles, or `load_pose` to load a structure first."
    if "not found" in low and "chain" in low:
        return "Call `inspect_pose` to check valid chain IDs before specifying `interface` or `chains`."
    if "interface" in low and ("_" in msg or "partner" in low or "format" in low):
        return "Specify `interface` as '<chains_A>_<chains_B>', e.g. 'E_I' or 'HL_A'."
    if "prepare_ligands" in low or "ligand" in low:
        return "Reload the mmCIF structure with `load_pose(path=..., prepare_ligands=True)`."
    if isinstance(exc, FileNotFoundError):
        return "Verify the file path exists on disk before calling `load_pose`."
    return f"Inspect the error message and adjust parameters for `{tool_name}`."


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
    ) -> None:
        self._specs[name] = ToolSpec(name=name, description=description, input_model=model, handler=fn)

    @property
    def tool_names(self) -> list[str]:
        return list(self._specs.keys())

    # ------------------------------------------------------------------
    # Multi-Provider Schema Exporters (OpenAI, Anthropic, Gemini, MCP)
    # ------------------------------------------------------------------
    def mcp_tools(self) -> list[dict[str, Any]]:
        """Export tools in Model Context Protocol (MCP) ``tools/list`` format."""
        return [
            {
                "name": s.name,
                "description": s.description,
                "inputSchema": s.input_model.model_json_schema(),
            }
            for s in self._specs.values()
        ]

    def openai_tools(self) -> list[dict[str, Any]]:
        """Export tools in OpenAI / OpenRouter / vLLM function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.input_model.model_json_schema(),
                },
            }
            for s in self._specs.values()
        ]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Export tools in Anthropic / Claude SDK ``tools`` format."""
        return [
            {
                "name": s.name,
                "description": s.description,
                "input_schema": s.input_model.model_json_schema(),
            }
            for s in self._specs.values()
        ]

    def gemini_tools(self) -> list[dict[str, Any]]:
        """Export tools in Google Gemini ``function_declarations`` format."""
        return [
            {
                "name": s.name,
                "description": s.description,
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
            return ToolResponse(
                ok=False,
                tool=tool_name,
                summary=f"Unknown tool {tool_name!r}.",
                data={},
                error_type="UnknownToolError",
                error_message=f"Tool {tool_name!r} is not registered. Available: {self.tool_names}",
                recovery_hint="Choose one of the registered Demotic tool names.",
            )
        try:
            parsed = spec.input_model.model_validate(arguments or {})
            return spec.handler(parsed)
        except Exception as exc:
            return ToolResponse(
                ok=False,
                tool=tool_name,
                summary=f"Tool `{tool_name}` failed with {type(exc).__name__}: {exc}",
                data={},
                error_type=type(exc).__name__,
                error_message=str(exc),
                recovery_hint=_recovery_hint_for(exc, tool_name),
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
            "Persist the complete stateful AgentWorkspace (all Poses, PredictedComplex arrays, and SHA-256 provenance DAG) to a portable directory snapshot.",
            SaveWorkspaceInput,
            self._handle_save_workspace,
        )

    def _handle_load_pose(self, inp: LoadPoseInput) -> ToolResponse:
        sources = [bool(inp.path), bool(inp.sequence), bool(inp.boltz_dir), bool(inp.alphafold_dir)]
        if sum(sources) != 1:
            raise ValueError(
                "Provide exactly one of `path`, `sequence`, `boltz_dir`, or `alphafold_dir`."
            )
        dev = inp.device or self.workspace.default_device
        prep_info: dict[str, object] | None = None
        if inp.boltz_dir:
            loaded_obj: Any = Pose.from_boltz(
                inp.boltz_dir,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id,
            )
            pose = loaded_obj.pose
            op = "load_boltz"
            params: dict[str, object] = {"boltz_dir": inp.boltz_dir, "chains": inp.chains}
        elif inp.alphafold_dir:
            loaded_obj = Pose.from_alphafold(
                inp.alphafold_dir,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id,
            )
            pose = loaded_obj.pose
            op = "load_alphafold"
            params = {"alphafold_dir": inp.alphafold_dir, "chains": inp.chains}
        elif inp.path:
            if inp.fix_structure and not inp.prepare_ligands:
                prep_rep = prepare_structure(
                    inp.path,
                    chains=inp.chains,
                    device=dev,
                    name=inp.pose_id or Path(inp.path).stem,
                )
                pose = prep_rep.pose
                prep_info = prep_rep.to_dict()
            else:
                pose = Pose.from_file(
                    inp.path,
                    chains=inp.chains,
                    prepare_ligands=inp.prepare_ligands,
                    device=dev,
                    name=inp.pose_id or Path(inp.path).stem,
                )
            loaded_obj = pose
            op = "load_file"
            params = {
                "path": inp.path,
                "chains": inp.chains,
                "prepare_ligands": inp.prepare_ligands,
                "fix_structure": inp.fix_structure,
            }
        else:
            assert inp.sequence is not None
            pose = Pose.from_sequence(inp.sequence, device=dev, name=inp.pose_id or "seq_pose")
            loaded_obj = pose
            op = "from_sequence"
            params = {"sequence_len": len(inp.sequence)}

        entry = self.workspace.register(loaded_obj, pose_id=inp.pose_id, operation=op, params=params)
        ligs = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        data: dict[str, Any] = {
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
                f"Loaded `{entry.pose_id}` ({pose.n_residues} residues, chains={pose.chains}, "
                f"ligands={ligs}, device={pose.device}, sha256={entry.sha256})."
            ),
            data=data,
            next_suggested_tools=("diagnose_pose", "score_pose", "analyze_interface", "analyze_ligand"),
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
        out_path = pose.save(inp.output_path)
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
        ).diagnose(target)
        bucket = rep.failure_bucket()
        payload = rep.to_dict()
        payload["failure_bucket"] = bucket.to_dict()  # type: ignore[attr-defined]
        top_defects = [f"{d.defect_type}@{','.join(d.residues)}" for d in rep.defects[:4]]
        return ToolResponse(
            ok=True,
            tool="diagnose_pose",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` verdict={rep.overall_status.upper()} bucket={bucket.primary_bucket} "  # type: ignore[attr-defined]
                f"({rep.n_pass} pass, {rep.n_warn} warn, {rep.n_fail} fail); "
                f"protected_anchors={rep.protected_anchors[:5]}; top_defects={top_defects}."
            ),
            data=payload,
            next_suggested_tools=("repair_pose", "relax_pose", "alanine_scan"),
        )

    def _handle_explain_diff(self, inp: ExplainDiffInput) -> ToolResponse:
        p0 = self.workspace.get(inp.pose_before)
        p1 = self.workspace.get(inp.pose_after)
        rep = explain_diff(p0, p1)
        return ToolResponse(
            ok=True,
            tool="explain_diff",
            pose_id=inp.pose_after,
            summary=(
                f"Diff `{inp.pose_before}` -> `{inp.pose_after}`: "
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
        mut = MutateResidueMover(
            inp.target, inp.new_aa, repack_radius=inp.repack_radius
        ).apply(pose)
        entry = self.workspace.register(
            mut,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_{inp.target.replace(':', '')}{inp.new_aa}",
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
        )

    def _handle_relax_pose(self, inp: RelaxPoseInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        sfxn = ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        e0 = sfxn.score(pose)
        if inp.engine.lower() == "fastrelax":
            rel = FastRelaxMover(sfxn, num_repeats=inp.repeats, constrain_ca=inp.constrain_ca).apply(pose)
        elif inp.engine.lower() == "openmm":
            rel = OpenMMRelaxMover(
                solvent="gbn2",
                restraint_atoms="ca" if inp.constrain_ca else "none",
            ).apply(pose)
        else:
            raise ValueError(f"Unknown relax engine {inp.engine!r}; expected 'fastrelax' or 'openmm'.")
        e1 = sfxn.score(rel)
        entry = self.workspace.register(
            rel,
            pose_id=inp.output_pose_id or f"{inp.pose_id}_relaxed",
            parent_id=inp.pose_id,
            operation=f"relax_{inp.engine.lower()}",
            params={"repeats": inp.repeats, "constrain_ca": inp.constrain_ca},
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
                f"LE={rep.ligand_efficiency:.2f}, buried={100*rep.ligand_buried_fraction:.1f}%, "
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
        poses = [self.workspace.get(pid) for pid in inp.pose_ids]
        rep = CampaignAnalyzer(interface=inp.interface).analyze_poses(poses)
        top_bottle = rep.bottlenecks[0].gate_name if rep.bottlenecks else "none"
        return ToolResponse(
            ok=True,
            tool="campaign_rank",
            summary=(
                f"Ranked {rep.n_designs} designs: {len(rep.pareto_front)} on Pareto front "
                f"({[e.name for e in rep.pareto_front[:5]]}); top bottleneck gate: `{top_bottle}`."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("shortlist_diverse", "diagnose_pose", "repair_pose", "save_pose"),
        )

    def _handle_make_decoys(self, inp: MakeDecoysInput) -> ToolResponse:
        pose = self.workspace.get(inp.pose_id)
        kinds_typed: list[DecoyKind] = [k for k in inp.kinds]  # type: ignore[misc]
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
                params={"kind": dec.kind, "interface": inp.interface, "n_mutations": dec.n_mutations},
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
            raise ValueError(
                f"Unknown metric {m!r}. Supported: {sorted(higher_map.keys())}."
            )

        def _eval(p: Pose) -> float:
            if m == "total_score":
                return ScoreFunction.beta2016(device=p.device, param_db=p.param_db).score(p)
            if m == "clashscore":
                return compute_clashscore(p).clashscore
            if m == "packstat":
                return compute_packstat(p).packstat
            assert inp.interface is not None
            if m == "sc_value":
                lhs, rhs = inp.interface.split("_", 1)
                return compute_shape_complementarity(p, list(lhs), list(rhs)).sc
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
        poses = [self.workspace.get(pid) for pid in inp.pose_ids]
        camp = CampaignAnalyzer(interface=inp.interface).analyze_poses(poses)
        sl = select_diverse_shortlist(
            camp,
            poses=poses,
            k=inp.k,
            hard_vetoes={"clashscore": ("<=", inp.max_clashscore)},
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
            next_suggested_tools=("score_interface_ensemble", "save_pose"),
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
        if inp.unbound_pose_id is not None:
            unbound = self.workspace.get(inp.unbound_pose_id)
            b_chains = inp.binder_chains if inp.binder_chains else pose.chains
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
        ledger = DBTLLedger()
        for d in inp.designs:
            ledger.register_design(
                str(d["design_id"]),
                round_id=int(d.get("round_id", 0)),
                sequence=str(d.get("sequence", "")),
                features=d.get("features", {}),
                failure_bucket=str(d.get("failure_bucket", "unknown")),
                in_silico_passed=bool(d.get("in_silico_passed", True)),
            )
        for a in inp.assays:
            ledger.record_assay(
                str(a["design_id"]),
                inp.assay_name,
                float(a["value"]),
                higher_is_better=bool(a.get("higher_is_better", False)),
                censoring=str(a.get("censoring", "exact")),  # type: ignore[arg-type]
                is_hit=a.get("is_hit"),
                hit_threshold=a.get("hit_threshold"),
            )
        audit_dict: dict[str, object] | None = None
        try:
            audit_rep = ledger.audit_in_silico_judges(inp.assay_name, n_bootstrap=200)
            audit_dict = audit_rep.to_dict()
        except ValueError:
            audit_dict = None

        al_dict: dict[str, object] | None = None
        untested = ledger.untested_designs(inp.assay_name)
        if untested:
            acq: AcquisitionKind = inp.acquisition.lower()  # type: ignore[assignment]
            advisor = ActiveLearningAdvisor(acquisition=acq, log_transform=inp.log_transform)
            al_rep = advisor.propose_next_round(
                ledger,
                inp.assay_name,
                batch_size=min(inp.batch_size, len(untested)),
            )
            al_dict = al_rep.to_dict()

        n_prop = len(al_dict["proposals"]) if isinstance(al_dict, dict) else 0
        return ToolResponse(
            ok=True,
            tool="dbtl_advise",
            summary=(
                f"DBTL analysis for `{inp.assay_name}`: {len(inp.assays)} wet-lab readout(s), "
                f"{len(untested)} untested candidate(s), proposed {n_prop} next-round design(s)."
            ),
            data={
                "prospective_audit": audit_dict,
                "active_learning": al_dict,
            },
            next_suggested_tools=("diagnose_pose", "repair_pose", "campaign_rank"),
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
        if inp.interface:
            brep = mlip.score_binding(pose, inp.interface)
            return ToolResponse(
                ok=True,
                tool="score_mlip",
                pose_id=inp.pose_id,
                summary=(
                    f"MLIP (`{brep.backend_name}`) `{inp.pose_id}` ({inp.interface}): "
                    f"dG_bind={brep.dG_bind.value:+.2f} kcal/mol."
                ),
                data=brep.to_dict(),
                next_suggested_tools=("diagnose_pose", "analyze_solvation"),
            )
        rep = mlip.score_pose(pose)
        return ToolResponse(
            ok=True,
            tool="score_mlip",
            pose_id=inp.pose_id,
            summary=(
                f"MLIP (`{rep.backend_name}`) `{inp.pose_id}`: "
                f"E={rep.energy.value:+.2f} kcal/mol, fmax={rep.fmax_kcal_mol_A:.2f} kcal/(mol*A)."
            ),
            data=rep.to_dict(),
            next_suggested_tools=("steer_pose", "relax_pose"),
        )

    def _handle_plan_next_action(self, inp: PlanNextActionInput) -> ToolResponse:
        beliefs = [
            CandidateBelief(
                candidate_id=str(c["candidate_id"]),
                mean_utility=float(c["mean_utility"]),
                std_utility=float(c["std_utility"]),
                is_vetoed=bool(c.get("is_vetoed", False)),
            )
            for c in inp.candidates
        ]
        actions = [
            ActionSpec(
                action_id=str(a["action_id"]),
                action_kind=str(a["action_kind"]),  # type: ignore[arg-type]
                candidate_id=str(a["candidate_id"]),
                cost_usd=float(a["cost_usd"]),
                turnaround_hours=float(a.get("turnaround_hours", 1.0)),
                measurement_noise_std=float(a.get("measurement_noise_std", 0.05)),
                description=str(a.get("description", "")),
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
                    name=str(r["name"]),
                    direction=str(r.get("direction", "max")),  # type: ignore[arg-type]
                    min_gain=float(r.get("min_gain", 0.0)),
                    max_regression=float(r.get("max_regression", 0.0)),
                )
                for r in inp.primary_rules
            ),
            orthogonal_rules=tuple(
                MetricRule(
                    name=str(r["name"]),
                    direction=str(r.get("direction", "max")),  # type: ignore[arg-type]
                    min_gain=float(r.get("min_gain", 0.0)),
                    max_regression=float(r.get("max_regression", 0.0)),
                )
                for r in inp.orthogonal_rules
            ),
            vetoes=tuple(
                VetoRule(
                    name=str(v["name"]),
                    op=str(v.get("op", "<=")),  # type: ignore[arg-type]
                    threshold=float(v["threshold"]),
                )
                for v in inp.vetoes
            ),
            require_n_orthogonal_non_regressing=inp.require_n_orthogonal_non_regressing,
            require_n_orthogonal_improving=inp.require_n_orthogonal_improving,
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
            next_suggested_tools=("list_poses",),
        )
