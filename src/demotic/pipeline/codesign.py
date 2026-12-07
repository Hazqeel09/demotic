"""Model-Agnostic Generative Co-Design Protocol & Unified Autonomous ``CoDesignCampaign`` Orchestrator.

Makes Demotic the universal physics, diagnostics, and active-learning Operating System that ANY
generative model (BoltzGen, OpenGerminal, BindCraft, Chai-2, RFdiffusion3, ProteinMPNN, or
Demotic's own GPU physics/differentiable movers) plugs into through one clean ``CandidateGenerator``
protocol:

1. **Generate / Ingest**: ``CandidateGenerator`` protocol + built-in ``DirectoryProposalAdapter``
   (auto-ingests Boltz / AlphaFold / PDB output directories) and ``PhysicsMutagenesisGenerator``
   (GPU anchor-protected design diversification via ``DesignDoctor`` + ``MutateResidueMover``).
2. **Diagnose, Audit & Repair**: runs Glass-Box ``DesignDoctor`` (consuming ``PredictedComplex``
   PAE/pLDDT automatically), optional ``analyze_antibody_interface`` / ``analyze_epitope_targeting``,
   and optional closed-loop ``DesignRepairer`` rescue for ``docks_but_packs_badly`` designs.
3. **Campaign Intelligence & DBTL Registration**: runs ``CampaignAnalyzer`` (NSGA-II Pareto +
   counterfactual bottlenecks + failure-mode buckets) and logs every candidate into ``DBTLLedger``.
4. **Portfolio Selection (Round 0 vs Round >= 1)**:
   - Round 0 (zero wet-lab data): selects the optimal wet-lab synthesis batch via correlated
     submodular ``select_hit_portfolio`` (maximizing $P(\\ge 1\\text{ hit})$).
   - Round >= 1 (wet-lab data present in ``DBTLLedger``): automatically switches to Kriging-Believer
     ``ActiveLearningAdvisor`` conditioned on real experimental measurements!
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from demotic.core.adapters import PredictedComplex, load_alphafold_complex, load_boltz_complex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.dbtl.active_learning import (
    AcquisitionKind,
    ActiveLearningAdvisor,
    ActiveLearningReport,
)
from demotic.dbtl.ledger import DBTLLedger
from demotic.design.antibody import (
    AntibodyReport,
    EpitopeTargetingReport,
    analyze_antibody_interface,
    analyze_epitope_targeting,
)
from demotic.diagnostics.campaign import CampaignAnalyzer, CampaignReport, ObjectiveDirection
from demotic.diagnostics.diagnosis import DesignDoctor, DiagnosticReport
from demotic.diagnostics.failure_modes import diagnose_failure_bucket
from demotic.diagnostics.portfolio import (
    PortfolioSelectionReport,
    select_hit_portfolio,
)
from demotic.diagnostics.repair import DesignRepairer
from demotic.movers.packing import MutateResidueMover
from demotic.scoring.score_function import ScoreFunction


@dataclass(frozen=True)
class DesignProposal:
    """Standardized candidate emitted by any generative backend (BoltzGen, OpenGerminal, Demotic, etc.)."""

    design_id: str
    pose: Pose | PredictedComplex
    generator_name: str = "external"
    round_id: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def raw_pose(self) -> Pose:
        return self.pose.pose if isinstance(self.pose, PredictedComplex) else self.pose


@runtime_checkable
class CandidateGenerator(Protocol):
    """Model-agnostic protocol for plugging any generative design backend into ``CoDesignCampaign``."""

    @property
    def name(self) -> str: ...

    def generate(
        self,
        *,
        round_id: int,
        n_candidates: int,
        constraints: Mapping[str, object] | None = None,
        seed: int = 42,
    ) -> list[DesignProposal]: ...


class DirectoryProposalAdapter:
    """Zero-glue adapter ingesting Boltz / AlphaFold / OpenGerminal / PDB output directories."""

    def __init__(
        self,
        directories_or_files: Sequence[str | Path],
        *,
        generator_name: str = "directory_adapter",
        format_hint: str = "auto",  # "auto" | "boltz" | "alphafold" | "structure"
        chains: Sequence[str] | None = None,
        device: str | None = None,
    ) -> None:
        self._paths = [Path(p) for p in directories_or_files]
        self._name = str(generator_name)
        self.format_hint = str(format_hint)
        self.chains = list(chains) if chains is not None else None
        self.device = device

    @property
    def name(self) -> str:
        return self._name

    def _load_one(self, path: Path) -> Pose | PredictedComplex:
        if path.is_dir():
            if self.format_hint == "boltz" or (
                self.format_hint == "auto"
                and (any(path.glob("pae_*.npz")) or any(path.glob("confidence_*.json")))
            ):
                return load_boltz_complex(path, chains=self.chains, device=self.device)
            if self.format_hint == "alphafold" or (
                self.format_hint == "auto"
                and (any(path.glob("ranking_debug.json")) or any(path.glob("*scores*.json")))
            ):
                return load_alphafold_complex(path, chains=self.chains, device=self.device)
            # Fall back to first PDB/CIF inside directory
            structs = sorted(list(path.glob("*.cif")) + list(path.glob("*.pdb")))
            if not structs:
                raise FileNotFoundError(f"No structure files found in directory {path}.")
            return Pose.from_file(structs[0], chains=self.chains, device=self.device)
        return Pose.from_file(path, chains=self.chains, device=self.device)

    def generate(
        self,
        *,
        round_id: int,
        n_candidates: int,
        constraints: Mapping[str, object] | None = None,
        seed: int = 42,
    ) -> list[DesignProposal]:
        if constraints:
            raise ValueError(
                f"{self._name} replays {len(self._paths)} precomputed structure(s) and cannot "
                f"enforce constraints {sorted(constraints)}; pre-filter the input paths instead, "
                "or use PhysicsMutagenesisGenerator."
            )
        if int(seed) != 42:
            warnings.warn(
                f"{self._name} replays deterministic precomputed files; seed={seed} has no effect.",
                UserWarning,
                stacklevel=2,
            )
        proposals: list[DesignProposal] = []
        for path in self._paths[: max(1, int(n_candidates))]:
            loaded = self._load_one(path)
            did = f"{path.stem}_r{round_id}"
            proposals.append(
                DesignProposal(
                    design_id=did,
                    pose=loaded,
                    generator_name=self._name,
                    round_id=round_id,
                    metadata={"source_path": str(path)},
                )
            )
        return proposals


class PhysicsMutagenesisGenerator:
    """Built-in GPU physics-guided generator proposing anchor-protected surface/interface variants."""

    _SAFE_POLAR_POOL = ("SER", "THR", "ASN", "GLN", "ASP", "GLU", "LYS", "ARG", "ALA", "TYR")

    def __init__(
        self,
        scaffold: Pose,
        *,
        designable_chains: Sequence[str],
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        protected_labels: Sequence[str] | None = None,
        mutations_per_variant: int = 1,
        repack_radius: float = 5.0,
        generator_name: str = "demotic_physics_mutagenesis",
    ) -> None:
        self.scaffold = scaffold
        self.designable_chains = tuple(designable_chains)
        self.interface = interface
        self.protected_labels = set(protected_labels or ())
        self.mutations_per_variant = max(1, int(mutations_per_variant))
        self.repack_radius = float(repack_radius)
        self._name = str(generator_name)

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        *,
        round_id: int,
        n_candidates: int,
        constraints: Mapping[str, object] | None = None,
        seed: int = 42,
    ) -> list[DesignProposal]:
        from demotic.analysis.interactions import find_disulfides

        rng = np.random.default_rng(int(seed) + 1009 * int(round_id))
        sfxn = ScoreFunction(device=self.scaffold.device)
        disulfide_idx: set[int] = set()
        for bond in find_disulfides(self.scaffold):
            disulfide_idx.add(bond.res_i)
            disulfide_idx.add(bond.res_j)

        # Avoid mutating protected labels, disulfides, prolines, or glycines
        raw_prot = (constraints or {}).get("protected_labels", ())
        extra_protected: set[str] = (
            {str(x) for x in raw_prot}
            if isinstance(raw_prot, (list, tuple, set, frozenset))
            else set()
        )
        all_protected = self.protected_labels | extra_protected
        designable_res = [
            r
            for r in self.scaffold.residues
            if r.is_polymer
            and r.chain_id in set(self.designable_chains)
            and r.index not in disulfide_idx
            and r.pdb_label not in all_protected
            and r.res_name.split(":", 1)[0].upper() not in {"PRO", "GLY", "CYS"}
        ]
        if not designable_res:
            raise ValueError(
                f"No editable residues available on chains {self.designable_chains} after protecting "
                f"disulfides and {len(all_protected)} anchor labels."
            )

        proposals: list[DesignProposal] = []
        # Always include baseline scaffold as candidate 0 in Round 0
        start_idx = 0
        if round_id == 0:
            proposals.append(
                DesignProposal(
                    design_id=f"{self.scaffold.name}_r{round_id}_wt",
                    pose=self.scaffold.clone(),
                    generator_name=self._name,
                    round_id=round_id,
                    metadata={"mutations": []},
                )
            )
            start_idx = 1

        for k in range(start_idx, int(n_candidates)):
            cur = self.scaffold.clone()
            n_mut = min(self.mutations_per_variant, len(designable_res))
            chosen = rng.choice(len(designable_res), size=n_mut, replace=False)
            applied_muts: list[str] = []
            for idx_in_pool in chosen:
                res = designable_res[int(idx_in_pool)]
                wt_aa = res.res_name.split(":", 1)[0].upper()
                aa_choices = [a for a in self._SAFE_POLAR_POOL if a != wt_aa]
                new_aa = str(aa_choices[int(rng.integers(0, len(aa_choices)))])
                cur = MutateResidueMover(
                    res.pdb_label,
                    new_aa,
                    repack_radius=self.repack_radius,
                    scorefxn=sfxn,
                    seed=int(seed) + k * 31 + len(applied_muts),
                ).apply(cur)
                applied_muts.append(f"{res.pdb_label}:{wt_aa}->{new_aa}")
            cur.name = f"{self.scaffold.name}_r{round_id}_v{k}"
            proposals.append(
                DesignProposal(
                    design_id=cur.name,
                    pose=cur,
                    generator_name=self._name,
                    round_id=round_id,
                    metadata={"mutations": applied_muts},
                )
            )
        return proposals


@dataclass(frozen=True)
class CoDesignRoundReport:
    """Unified output of one closed-loop ``CoDesignCampaign.run_round()`` iteration."""

    round_id: int
    n_proposed: int
    n_repaired: int
    campaign_report: CampaignReport
    antibody_reports: dict[str, AntibodyReport] = field(default_factory=dict)
    epitope_reports: dict[str, EpitopeTargetingReport] = field(default_factory=dict)
    selection_mode: str = "portfolio"  # "portfolio" (Round 0) or "active_learning" (Round >= 1)
    selected_design_ids: tuple[str, ...] = ()
    portfolio_report: PortfolioSelectionReport | None = None
    active_learning_report: ActiveLearningReport | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "round_id": self.round_id,
            "n_proposed": self.n_proposed,
            "n_repaired": self.n_repaired,
            "selection_mode": self.selection_mode,
            "selected_design_ids": list(self.selected_design_ids),
            "campaign_report": self.campaign_report.to_dict(),
            "antibody_reports": {k: v.to_dict() for k, v in self.antibody_reports.items()},
            "epitope_reports": {k: v.to_dict() for k, v in self.epitope_reports.items()},
            "portfolio_report": self.portfolio_report.to_dict() if self.portfolio_report else None,
            "active_learning_report": (
                self.active_learning_report.to_dict() if self.active_learning_report else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Co-Design Campaign — Round {self.round_id}",
            "",
            f"- **Proposed Candidates:** `{self.n_proposed}` | **Auto-Repaired:** `{self.n_repaired}`",
            f"- **Selection Engine:** `{self.selection_mode}` -> Selected `{len(self.selected_design_ids)}` designs: "
            f"`{', '.join(self.selected_design_ids)}`",
            f"- **Dominant Failure Bucket:** `{self.campaign_report.failure_bucket_summary.get('dominant_failure_bucket', 'n/a')}`",
        ]
        if self.active_learning_report is not None:
            lines.extend(["", self.active_learning_report.to_markdown()])
        elif self.portfolio_report is not None:
            lines.extend(
                [
                    "",
                    f"- **Portfolio Expected >=1 Hit Probability:** `{100.0 * self.portfolio_report.prob_at_least_one_hit:.1f}%`",
                ]
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


class CoDesignCampaign:
    """Harmonious high-level orchestrator uniting generators, Glass-Box diagnostics, antibody/epitope
    audits, auto-repair, Pareto campaign intelligence, portfolio selection, and DBTL active learning.
    """

    def __init__(
        self,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        binder_chains: Sequence[str] | None = None,
        target_chains: Sequence[str] | None = None,
        target_epitope: Sequence[str] | None = None,
        antibody_mode: bool = False,
        objectives: Mapping[str, ObjectiveDirection] | None = None,
        auto_repair_packing_failures: bool = False,
        ledger: DBTLLedger | None = None,
        assay_name: str = "binding_kd_nm",
        acquisition: AcquisitionKind = "ei",
        log_transform_assay: bool = True,
        pack_separated: bool = False,
        seed: int = 42,
    ) -> None:
        self.interface = interface
        self.binder_chains = tuple(binder_chains) if binder_chains else None
        self.target_chains = tuple(target_chains) if target_chains else None
        self.target_epitope = tuple(target_epitope) if target_epitope else None
        self.antibody_mode = bool(antibody_mode)
        self.objectives = dict(objectives) if objectives is not None else None
        self.auto_repair_packing_failures = bool(auto_repair_packing_failures)
        self.ledger = ledger if ledger is not None else DBTLLedger()
        self.assay_name = str(assay_name)
        self.acquisition: AcquisitionKind = acquisition
        self.log_transform_assay = bool(log_transform_assay)
        self.pack_separated = bool(pack_separated)
        self.seed = int(seed)

    def run_round(
        self,
        proposals_or_generators: Sequence[DesignProposal | CandidateGenerator],
        *,
        round_id: int = 0,
        n_per_generator: int = 6,
        select_k: int = 3,
        constraints: Mapping[str, object] | None = None,
    ) -> CoDesignRoundReport:
        """Execute one complete co-design round: Generate -> Diagnose/Repair -> Log -> Select."""
        proposals: list[DesignProposal] = []
        for item in proposals_or_generators:
            if isinstance(item, DesignProposal):
                proposals.append(item)
            elif isinstance(item, CandidateGenerator):
                proposals.extend(
                    item.generate(
                        round_id=round_id,
                        n_candidates=n_per_generator,
                        constraints=constraints,
                        seed=self.seed,
                    )
                )
            else:
                raise TypeError(
                    f"Expected DesignProposal or CandidateGenerator, got {type(item).__name__}."
                )

        if not proposals:
            raise ValueError("CoDesignCampaign.run_round received zero design proposals.")

        doctor = DesignDoctor(
            interface=self.interface,
            designable_chains=list(self.binder_chains) if self.binder_chains else None,
            pack_separated=self.pack_separated,
            seed=self.seed,
        )
        repairer = (
            DesignRepairer(
                interface=self.interface,
                designable_chains=list(self.binder_chains) if self.binder_chains else None,
                max_sites=2,
                max_mutations_to_apply=1,
                relax_after=False,
                seed=self.seed,
            )
            if self.auto_repair_packing_failures
            else None
        )

        diag_reports: list[DiagnosticReport] = []
        ab_reports: dict[str, AntibodyReport] = {}
        ep_reports: dict[str, EpitopeTargetingReport] = {}
        n_repaired = 0
        final_poses: dict[str, Pose] = {}

        for prop in proposals:
            raw_pose = prop.raw_pose
            raw_pose.name = prop.design_id
            diag = doctor.diagnose(prop.pose)
            bucket = diagnose_failure_bucket(design_name=prop.design_id, diagnostic=diag)

            # Closed-loop auto-repair if candidate docks but has repairable packing/liability issues
            if repairer is not None and bucket.primary_bucket in (
                "docks_but_packs_badly",
                "developability_or_specificity_veto",
            ):
                rep_res = repairer.repair(raw_pose)
                if rep_res.applied_repairs:
                    raw_pose = rep_res.repaired_pose
                    raw_pose.name = prop.design_id
                    diag = rep_res.after_diagnosis
                    bucket = diagnose_failure_bucket(design_name=prop.design_id, diagnostic=diag)
                    n_repaired += 1

            final_poses[prop.design_id] = raw_pose
            diag_reports.append(diag)

            # Optional antibody/VHH & epitope-targeting audits
            extra_feats: dict[str, float] = {}
            if self.antibody_mode:
                ab_rep = analyze_antibody_interface(
                    raw_pose,
                    antibody_chains=self.binder_chains,
                    antigen_chains=self.target_chains,
                    target_epitope=self.target_epitope,
                )
                ab_reports[prop.design_id] = ab_rep
                extra_feats["cdr_contact_fraction"] = ab_rep.cdr_contact_fraction
                extra_feats["cdr_helix_fraction"] = ab_rep.cdr_helix_fraction
                extra_feats["tap_psh"] = ab_rep.tap.psh_cdr
                extra_feats["tap_red_flags"] = float(ab_rep.tap.n_red_flags)
                if ab_rep.epitope_report is not None:
                    ep_reports[prop.design_id] = ab_rep.epitope_report
                    extra_feats["epitope_recall"] = ab_rep.epitope_report.epitope_recall
                    extra_feats["epitope_f1"] = ab_rep.epitope_report.epitope_f1
            elif self.target_epitope and self.binder_chains and self.target_chains:
                ep_rep = analyze_epitope_targeting(
                    raw_pose,
                    binder_chains=self.binder_chains,
                    target_chains=self.target_chains,
                    target_epitope=self.target_epitope,
                )
                ep_reports[prop.design_id] = ep_rep
                extra_feats["epitope_recall"] = ep_rep.epitope_recall
                extra_feats["epitope_f1"] = ep_rep.epitope_f1

            # Register every evaluated candidate into the DBTL ledger
            base_feats = CampaignAnalyzer._extract_metrics(diag)
            base_feats.update(extra_feats)
            seq = (
                "".join(raw_pose.sequence(chain=c) for c in self.binder_chains)
                if self.binder_chains
                else raw_pose.sequence()
            )
            self.ledger.register_design(
                prop.design_id,
                round_id=round_id,
                sequence=seq,
                features=base_feats,
                failure_bucket=bucket.primary_bucket,
                generator_name=prop.generator_name,
                in_silico_passed=(diag.n_fail == 0),
                metadata=prop.metadata,
            )

        analyzer = CampaignAnalyzer(
            interface=self.interface,
            objectives=self.objectives,
            pack_separated=self.pack_separated,
            seed=self.seed,
        )
        camp_report = analyzer.analyze_reports(diag_reports)

        # Selection stage: if ledger already has >= 2 wet-lab observations, run Kriging Believer AL;
        # otherwise run correlated submodular Portfolio selection!
        tested_assays = self.ledger.latest_assays(self.assay_name)
        n_tested_in_ledger = sum(1 for did in tested_assays if did in self.ledger.designs)
        untested_this_round = [
            self.ledger.designs[p.design_id] for p in proposals if p.design_id not in tested_assays
        ]

        al_report: ActiveLearningReport | None = None
        port_report: PortfolioSelectionReport | None = None
        if n_tested_in_ledger >= 2 and untested_this_round:
            advisor = ActiveLearningAdvisor(
                acquisition=self.acquisition,
                log_transform=self.log_transform_assay,
                seed=self.seed,
            )
            al_report = advisor.propose_next_round(
                self.ledger,
                self.assay_name,
                batch_size=min(int(select_k), len(untested_this_round)),
                candidate_pool=untested_this_round,
            )
            selected_ids = tuple(p.design_id for p in al_report.proposals)
            sel_mode = "active_learning"
        else:
            # Derive calibrated prior hit probabilities from Pareto rank & gate pass fraction
            p_hit_map: dict[str, float] = {}
            seq_map: dict[str, str] = {}
            max_rank = max((e.pareto_rank for e in camp_report.entries), default=1)
            for e in camp_report.entries:
                rank_score = 1.0 - (e.pareto_rank - 1) / max(max_rank, 1)
                gate_pen = 0.15 * e.n_fail
                p_hit_map[e.name] = float(np.clip(0.15 + 0.55 * rank_score - gate_pen, 0.05, 0.85))
                seq_map[e.name] = self.ledger.designs[e.name].sequence
            port_report = select_hit_portfolio(
                p_hit_map,
                k=min(int(select_k), len(p_hit_map)),
                poses=final_poses,
                sequences=seq_map,
            )
            selected_ids = tuple(s.name for s in port_report.selected)
            sel_mode = "portfolio"

        prov = capture_provenance(
            input_sha256=hash_payload([p.design_id for p in proposals]),
            parameters={
                "round_id": round_id,
                "n_proposed": len(proposals),
                "n_repaired": n_repaired,
                "selection_mode": sel_mode,
                "antibody_mode": self.antibody_mode,
            },
            poses=list(final_poses.values()) if final_poses else None,
            device=None if final_poses else "unknown",
        )
        return CoDesignRoundReport(
            round_id=round_id,
            n_proposed=len(proposals),
            n_repaired=n_repaired,
            campaign_report=camp_report,
            antibody_reports=ab_reports,
            epitope_reports=ep_reports,
            selection_mode=sel_mode,
            selected_design_ids=selected_ids,
            portfolio_report=port_report,
            active_learning_report=al_report,
            provenance=prov,
        )
