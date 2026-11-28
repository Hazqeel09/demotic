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
from demotic.analysis.interface import InterfaceAnalyzer
from demotic.core.pose import Pose
from demotic.design.developability import compute_developability
from demotic.design.docking import DockingRefiner
from demotic.design.scanning import AlanineScanner
from demotic.diagnostics.campaign import CampaignAnalyzer
from demotic.diagnostics.diagnosis import DesignDoctor
from demotic.diagnostics.explain import explain_diff
from demotic.diagnostics.repair import DesignRepairer
from demotic.ligand.analyzer import LigandInterfaceAnalyzer
from demotic.movers.packing import MutateResidueMover
from demotic.movers.relax import FastRelaxMover, OpenMMRelaxMover
from demotic.scoring.openmm_scoring import OpenMMScoreFunction
from demotic.scoring.score_function import ScoreFunction

# ---------------------------------------------------------------------------
# Strict Pydantic Input Schemas (used for validation + LLM JSON schema export)
# ---------------------------------------------------------------------------

class LoadPoseInput(BaseModel):
    path: str | None = Field(default=None, description="Path to a PDB or mmCIF structure file.")
    sequence: str | None = Field(default=None, description="1-letter amino acid sequence (use '/' for multiple chains) to build an idealized extended pose.")
    pose_id: str | None = Field(default=None, description="Optional friendly handle name.")
    chains: list[str] | None = Field(default=None, description="Optional chain ID whitelist.")
    prepare_ligands: bool = Field(default=False, description="Parameterize small-molecule ligands with RosettaGenFF (recommended for mmCIF complexes).")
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
            "Run NSGA-II Pareto frontier ranking and cohort failure-mode bottleneck attribution over multiple pose handles.",
            CampaignRankInput,
            self._handle_campaign_rank,
        )

    def _handle_load_pose(self, inp: LoadPoseInput) -> ToolResponse:
        if bool(inp.path) == bool(inp.sequence):
            raise ValueError("Provide exactly one of `path` or `sequence`.")
        dev = inp.device or self.workspace.default_device
        if inp.path:
            pose = Pose.from_file(
                inp.path,
                chains=inp.chains,
                prepare_ligands=inp.prepare_ligands,
                device=dev,
                name=inp.pose_id or Path(inp.path).stem,
            )
            op = "load_file"
            params: dict[str, object] = {
                "path": inp.path,
                "chains": inp.chains,
                "prepare_ligands": inp.prepare_ligands,
            }
        else:
            assert inp.sequence is not None
            pose = Pose.from_sequence(inp.sequence, device=dev, name=inp.pose_id or "seq_pose")
            op = "from_sequence"
            params = {"sequence_len": len(inp.sequence)}

        entry = self.workspace.register(pose, pose_id=inp.pose_id, operation=op, params=params)
        ligs = [f"{r.pdb_label}:{r.res_name}" for r in pose.ligand_residues]
        return ToolResponse(
            ok=True,
            tool="load_pose",
            pose_id=entry.pose_id,
            summary=(
                f"Loaded `{entry.pose_id}` ({pose.n_residues} residues, chains={pose.chains}, "
                f"ligands={ligs}, device={pose.device}, sha256={entry.sha256})."
            ),
            data={"ledger_entry": entry.to_dict(), "ligands": ligs},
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
        pose = self.workspace.get(inp.pose_id)
        rep = DesignDoctor(
            interface=inp.interface,
            designable_chains=inp.designable_chains,
            pack_separated=inp.pack_separated,
        ).diagnose(pose)
        top_defects = [f"{d.defect_type}@{','.join(d.residues)}" for d in rep.defects[:4]]
        return ToolResponse(
            ok=True,
            tool="diagnose_pose",
            pose_id=inp.pose_id,
            summary=(
                f"`{inp.pose_id}` verdict={rep.overall_status.upper()} "
                f"({rep.n_pass} pass, {rep.n_warn} warn, {rep.n_fail} fail); "
                f"protected_anchors={rep.protected_anchors[:5]}; top_defects={top_defects}."
            ),
            data=rep.to_dict(),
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
            next_suggested_tools=("diagnose_pose", "repair_pose", "save_pose"),
        )
