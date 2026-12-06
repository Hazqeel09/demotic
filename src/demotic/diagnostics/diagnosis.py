"""Glass-Box Biophysical Diagnostics (`DesignDoctor`): open-box root-cause analysis for molecule design.

Instead of returning opaque scalar scores, ``DesignDoctor`` decomposes every
monomer, protein–protein complex, or protein–ligand complex into:
1. Literature-cited gate verdicts (MolProbity, BindCraft/Pacesa 2025, Cao 2022,
   Lawrence & Colman 1993, Coventry & Baker 2021, Chennamsetty 2009 SAP, Raybould 2019 TAP).
2. Causal strengths (anchor residues & driving physical energy terms — protected from mutation).
3. Causal defects (exact residue/atom/energy-term root cause for clashes, frustrated residues,
   buried unsatisfied polar atoms, cavities, backbone/rotamer strain, aggregation patches,
   and exposed chemical liabilities).
4. Prioritized, residue-specific engineering recommendations with mechanism-matched AA sets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from demotic.diagnostics.failure_modes import FailureBucketReport

import numpy as np

from demotic.analysis.confidence import ConfidenceReport, compute_interface_confidence
from demotic.analysis.interface import InterfaceAnalyzer, InterfaceReport, _parse_interface_spec
from demotic.analysis.metrics import (
    ClashReport,
    RamachandranReport,
    compute_clashscore,
    compute_ramachandran,
    compute_secondary_structure,
)
from demotic.analysis.solvation import SolvationReport, analyze_interface_solvation
from demotic.analysis.stability import MonomerStabilityReport, analyze_monomer_stability
from demotic.analysis.surface import PackStatResult, compute_void_packing_score
from demotic.core.adapters import PredictedComplex
from demotic.core.evidence import (
    DemoticReport,
    EpistemicLabel,
    EvidenceClaim,
    evidence_from_method,
    lattice_meet,
)
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.design.antibody import AntibodyReport, analyze_antibody_interface, annotate_antibody
from demotic.design.developability import DevelopabilityReport, compute_developability
from demotic.ligand.analyzer import LigandInterfaceAnalyzer, LigandInterfaceReport
from demotic.scoring.score_function import ScoreBreakdown, ScoreFunction
from demotic.selectors.selectors import ChainSelector, InterfaceSelector

GateStatus = Literal["pass", "warn", "fail"]
Severity = Literal["critical", "high", "medium", "low"]
GeometrySource = Literal["raw", "relaxed"]


@dataclass(frozen=True, slots=True)
class GateCheck:
    """Single literature-backed biophysical quality gate verdict."""

    name: str
    category: Literal[
        "geometry",
        "interface",
        "ligand",
        "confidence",
        "developability",
        "solvation",
        "antibody",
        "stability",
    ]
    value: float | None
    threshold_desc: str
    status: GateStatus
    citation: str
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "category": self.category,
            "value": round(self.value, 4) if self.value is not None else None,
            "threshold": self.threshold_desc,
            "status": self.status,
            "citation": self.citation,
            "explanation": self.explanation,
        }


@dataclass(frozen=True, slots=True)
class StrengthFinding:
    """Explainable biophysical strength (what is working and should be preserved)."""

    category: str
    summary: str
    residues: tuple[str, ...]
    evidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "summary": self.summary,
            "residues": list(self.residues),
            "evidence": {k: round(v, 4) for k, v in self.evidence.items()},
        }


@dataclass(frozen=True, slots=True)
class DefectFinding:
    """Exact causal defect pinpointing residue, atom, physical mechanism, and severity."""

    defect_type: Literal[
        "steric_clash",
        "frustrated_interface_residue",
        "buried_unsat_polar",
        "packing_cavity",
        "backbone_strain",
        "rotamer_strain",
        "aggregation_hotspot",
        "electrostatic_patch",
        "chemical_liability",
        "ligand_strain",
        "weak_interface_confidence",
    ]
    severity: Severity
    residues: tuple[str, ...]
    atoms: tuple[str, ...]
    driving_term: str
    magnitude: float
    explanation: str
    suggested_fix: str
    candidate_aas: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "defect_type": self.defect_type,
            "severity": self.severity,
            "residues": list(self.residues),
            "atoms": list(self.atoms),
            "driving_term": self.driving_term,
            "magnitude": round(self.magnitude, 4),
            "explanation": self.explanation,
            "suggested_fix": self.suggested_fix,
            "candidate_aas": list(self.candidate_aas),
        }


@dataclass(frozen=True, slots=True)
class RecommendedAction:
    """Prioritized, actionable engineering intervention derived directly from causal defects."""

    priority: int
    action_type: Literal["mutate", "repack_or_relax", "backbone_redesign", "ligand_optimize"]
    target_residues: tuple[str, ...]
    reason: str
    candidate_aas: tuple[str, ...]
    expected_benefit: str

    def to_dict(self) -> dict[str, object]:
        return {
            "priority": self.priority,
            "action_type": self.action_type,
            "target_residues": list(self.target_residues),
            "reason": self.reason,
            "candidate_aas": list(self.candidate_aas),
            "expected_benefit": self.expected_benefit,
        }


@dataclass(frozen=True)
class DiagnosticReport(DemoticReport):
    """Complete Glass-Box diagnostic report answering WHAT works, WHY defects occur, and HOW to fix them."""

    pose_name: str
    overall_status: GateStatus
    n_pass: int
    n_warn: int
    n_fail: int
    score_breakdown: ScoreBreakdown
    clash_report: ClashReport
    rama_report: RamachandranReport
    packstat_report: PackStatResult
    developability_report: DevelopabilityReport
    interface_report: InterfaceReport | None
    ligand_report: LigandInterfaceReport | None
    confidence_report: ConfidenceReport | None
    gates: list[GateCheck]
    strengths: list[StrengthFinding]
    defects: list[DefectFinding]
    protected_anchors: list[str]
    recommendations: list[RecommendedAction]
    residue_energy_attribution: dict[str, dict[str, float]]
    solvation_report: SolvationReport | None = None
    antibody_report: AntibodyReport | None = None
    stability_report: MonomerStabilityReport | None = None
    evidence_claims: tuple[EvidenceClaim, ...] = ()
    provenance: ProvenanceStamp | None = None
    geometry_source: GeometrySource = "raw"
    warnings: tuple[str, ...] = ()

    def failure_bucket(self, **kwargs: Any) -> FailureBucketReport:
        """Classify this ``DiagnosticReport`` into a canonical biophysical failure bucket."""
        from demotic.diagnostics.failure_modes import diagnose_failure_bucket

        return diagnose_failure_bucket(diagnostic=self, **kwargs)

    @property
    def epistemic_label(self) -> EpistemicLabel:
        """Composed Denning-lattice meet across every biophysical diagnostic sub-report."""
        labels: list[EpistemicLabel] = [
            evidence_from_method(
                float(self.score_breakdown.total), "rosetta_beta2016", unit="REU"
            ).label,
            evidence_from_method(
                float(self.clash_report.clashscore), "molprobity_clashscore", unit="per_1000_atoms"
            ).label,
            self.rama_report.favored_evidence.label,
            self.packstat_report.packstat_evidence.label,
        ]
        if self.interface_report is not None:
            labels.append(self.interface_report.epistemic_label)
        if self.solvation_report is not None:
            labels.append(self.solvation_report.solvation_evidence.label)
        if self.confidence_report is not None:
            conf_val = (
                float(self.confidence_report.pdockq)
                if self.confidence_report.pdockq is not None
                else float(self.confidence_report.ipsae_max)
            )
            labels.append(
                evidence_from_method(
                    conf_val,
                    "interface_confidence_suite",
                    unit="dimensionless",
                ).label
            )
        if self.stability_report is not None:
            labels.append(
                evidence_from_method(
                    float(self.stability_report.energy_per_residue_reu),
                    "monomer_stability_suite",
                    unit="REU",
                ).label
            )
        return lattice_meet(*labels, allow_mixed_units=True)

    @staticmethod
    def _summarize_float_series(values: object) -> dict[str, object]:
        if not isinstance(values, list):
            return {"n_values": 0}
        finite = [
            float(v)
            for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))
        ]
        summary: dict[str, object] = {
            "n_values": len(values),
            "n_finite": len(finite),
            "sha256": hash_payload(values),
        }
        if finite:
            arr = np.asarray(finite, dtype=np.float64)
            summary["min"] = round(float(np.min(arr)), 4)
            summary["mean"] = round(float(np.mean(arr)), 4)
            summary["max"] = round(float(np.max(arr)), 4)
        return summary

    def to_dict(
        self,
        *,
        detail: Literal["summary", "full"] = "summary",
        top_k_residues: int = 8,
    ) -> dict[str, object]:
        """Serialize diagnostic report using canonical ``*_report`` keys (no duplicate aliases).

        By default (``detail="summary"``), summarizes large per-residue energy tables and
        angle/SAP arrays into compact top-K + digest statistics suitable for LLM tool payloads.
        Pass ``detail="full"`` to embed complete per-residue tables inline.
        """
        if detail not in ("summary", "full"):
            raise ValueError(f"detail must be 'summary' or 'full', got {detail!r}.")
        d = super().to_dict()
        d["summary"] = {"pass": self.n_pass, "warn": self.n_warn, "fail": self.n_fail}
        d["epistemic_label"] = self.epistemic_label.to_dict()
        d["detail_level"] = detail
        if detail == "summary":
            k = max(1, int(top_k_residues))
            items = list(self.residue_energy_attribution.items())
            by_total_desc = sorted(
                items,
                key=lambda kv: float(kv[1].get("total", 0.0)),
                reverse=True,
            )
            by_total_asc = list(reversed(by_total_desc))

            def _compact_terms(term_map: dict[str, float]) -> dict[str, float]:
                top_terms = sorted(
                    ((tk, tv) for tk, tv in term_map.items() if tk != "total"),
                    key=lambda kv: abs(float(kv[1])),
                    reverse=True,
                )[:3]
                out_t: dict[str, float] = {"total": round(float(term_map.get("total", 0.0)), 3)}
                for tk, tv in top_terms:
                    out_t[tk] = round(float(tv), 3)
                return out_t

            d["residue_energy_attribution"] = {
                "detail": "summary",
                "n_residues": len(items),
                "top_unfavorable": {lbl: _compact_terms(vals) for lbl, vals in by_total_desc[:k]},
                "top_favorable": {
                    lbl: _compact_terms(vals) for lbl, vals in by_total_asc[: max(1, k // 2)]
                },
                "full_table_sha256": hash_payload(self.residue_energy_attribution),
            }
            defects_list = d.get("defects")
            if isinstance(defects_list, list) and len(defects_list) > 12:
                d["n_defects_total"] = len(defects_list)
                d["defects"] = defects_list[:12]
            rama_d = d.get("rama_report")
            if isinstance(rama_d, dict):
                rama_compact = dict(rama_d)
                for col in ("phi_deg", "psi_deg", "omega_deg"):
                    if col in rama_compact:
                        rama_compact[col] = self._summarize_float_series(rama_compact[col])
                d["rama_report"] = rama_compact
            ps_d = d.get("packstat_report")
            if isinstance(ps_d, dict) and "per_residue_packstat" in ps_d:
                ps_compact = dict(ps_d)
                ps_compact["per_residue_packstat"] = self._summarize_float_series(
                    ps_compact["per_residue_packstat"]
                )
                d["packstat_report"] = ps_compact
            dev_d = d.get("developability_report")
            if isinstance(dev_d, dict):
                dev_compact = dict(dev_d)
                for col in ("per_residue_sap_5a", "per_residue_sap_10a"):
                    if col in dev_compact:
                        dev_compact[col] = self._summarize_float_series(dev_compact[col])
                liabs = dev_compact.get("liabilities")
                if isinstance(liabs, list) and len(liabs) > 10:
                    dev_compact["n_liabilities_total"] = len(liabs)
                    dev_compact["liabilities"] = liabs[:10]
                d["developability_report"] = dev_compact
        return d

    def to_markdown(self) -> str:
        """Render a clear, human-readable Glass-Box diagnostic report in Markdown."""
        lines: list[str] = [
            f"# Demotic Glass-Box Diagnostic Report: `{self.pose_name}`",
            "",
            f"**Overall Verdict:** `{self.overall_status.upper()}` "
            f"({self.n_pass} pass, {self.n_warn} warn, {self.n_fail} fail) | "
            f"**Geometry:** `{self.geometry_source}`",
            "",
        ]
        if self.warnings:
            for w in self.warnings:
                lines.append(f"> **WARNING:** {w}")
            lines.append("")
        lines.extend(
            [
                "## 1. Biophysical Quality Gates",
                "",
                "| Gate | Category | Value | Threshold | Status | Basis |",
                "| :--- | :--- | ---: | :--- | :--- | :--- |",
            ]
        )
        for g in self.gates:
            val_s = f"{g.value:.3f}" if g.value is not None else "N/A"
            lines.append(
                f"| `{g.name}` | {g.category} | {val_s} | {g.threshold_desc} | "
                f"**{g.status.upper()}** | {g.citation} |"
            )

        lines.extend(["", "## 2. What Is Working (Preserve These Motifs)", ""])
        if self.protected_anchors:
            lines.append(
                f"- **Protected Anchor Residues (do not mutate):** `{', '.join(self.protected_anchors)}`"
            )
        for s in self.strengths:
            lines.append(f"- **[{s.category}]** {s.summary}")

        lines.extend(["", "## 3. Root-Cause Defects & Biophysical Attribution", ""])
        if not self.defects:
            lines.append("- No significant biophysical defects detected.")
        else:
            for d in self.defects[:15]:
                res_str = ", ".join(d.residues) if d.residues else "global"
                lines.append(
                    f"- **[{d.severity.upper()} | {d.defect_type}]** `{res_str}` "
                    f"(driver: `{d.driving_term}`, magnitude: `{d.magnitude:.2f}`): "
                    f"{d.explanation} -> *{d.suggested_fix}*"
                )

        lines.extend(["", "## 4. Prioritized Engineering Actions", ""])
        if not self.recommendations:
            lines.append(
                "- Design passes primary biophysical gates; ready for wet-lab or MD validation."
            )
        else:
            for rec in self.recommendations:
                aas = f" (try: `{','.join(rec.candidate_aas)}`)" if rec.candidate_aas else ""
                lines.append(
                    f"{rec.priority}. **[{rec.action_type}]** `{', '.join(rec.target_residues)}`{aas} — "
                    f"{rec.reason} *(expected: {rec.expected_benefit})*"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _eval_gate_le(val: float, pass_max: float, warn_max: float) -> GateStatus:
    if val <= pass_max:
        return "pass"
    if val <= warn_max:
        return "warn"
    return "fail"


def _eval_gate_ge(val: float, pass_min: float, warn_min: float) -> GateStatus:
    if val >= pass_min:
        return "pass"
    if val >= warn_min:
        return "warn"
    return "fail"


def _dominant_positive_term(term_dict: dict[str, float]) -> tuple[str, float]:
    pos = [(k, v) for k, v in term_dict.items() if v > 0.0 and k != "ref"]
    if not pos:
        return ("total", 0.0)
    return max(pos, key=lambda kv: kv[1])


def _dominant_negative_terms(term_dict: dict[str, float], k: int = 3) -> dict[str, float]:
    neg = sorted(
        ((t, v) for t, v in term_dict.items() if v < -0.1 and t != "ref"), key=lambda x: x[1]
    )
    return dict(neg[:k])


class DesignDoctor:
    """Open-box biophysical diagnostician explaining successes, root-cause failures, and targeted fixes."""

    def __init__(
        self,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        designable_chains: Sequence[str] | None = None,
        ligand_resname: str | None = None,
        scorefxn: ScoreFunction | None = None,
        pack_separated: bool = True,
        n_pack_replicates: int = 2,
        ph: float = 7.4,
        seed: int = 42,
        check_solvation: bool = False,
        check_antibody: bool = False,
        check_stability: bool = False,
        geometry_source: GeometrySource = "raw",
        relax_before_analysis: bool = False,
    ) -> None:
        self.interface = interface
        self.designable_chains = list(designable_chains) if designable_chains is not None else None
        self.ligand_resname = ligand_resname
        self.scorefxn = scorefxn
        self.pack_separated = pack_separated
        self.n_pack_replicates = max(1, int(n_pack_replicates))
        self.ph = float(ph)
        self.seed = int(seed)
        self.check_solvation = bool(check_solvation)
        self.check_antibody = bool(check_antibody)
        self.check_stability = bool(check_stability)
        if geometry_source not in ("raw", "relaxed"):
            raise ValueError(
                f"geometry_source must be 'raw' or 'relaxed', got {geometry_source!r}."
            )
        self.geometry_source: GeometrySource = geometry_source
        self.relax_before_analysis = bool(relax_before_analysis)

    def diagnose(
        self,
        pose: Pose | PredictedComplex,
        *,
        pae: np.ndarray | None = None,
        plddt: np.ndarray | None = None,
        geometry_source: GeometrySource | None = None,
        relax_before_analysis: bool | None = None,
    ) -> DiagnosticReport:
        """Execute full open-box diagnostic audit on a ``Pose`` or ``PredictedComplex``."""
        if geometry_source is not None and geometry_source not in ("raw", "relaxed"):
            raise ValueError(
                f"geometry_source must be 'raw' or 'relaxed', got {geometry_source!r}."
            )
        if isinstance(pose, PredictedComplex):
            if pae is None:
                pae = pose.pae
            if plddt is None:
                plddt = pose.plddt
            pose = pose.pose
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        eff_relax = (
            self.relax_before_analysis
            if relax_before_analysis is None
            else bool(relax_before_analysis)
        )
        eff_geo: GeometrySource = (
            geometry_source if geometry_source is not None else self.geometry_source
        )
        if eff_relax:
            from demotic.movers.relax import FastRelaxMover

            pose = FastRelaxMover(sfxn, num_repeats=1, constrain_ca=True).apply(pose.clone())
            eff_geo = "relaxed"
        residues = pose.residues
        n_res = pose.n_residues

        # 1. Core energy, per-residue term attribution, geometry, packing, developability
        score_bd = sfxn.score_breakdown(pose)
        term_mats = sfxn.residue_pair_energies_by_term(pose)
        clash_rep = compute_clashscore(pose)
        rama_rep = compute_ramachandran(pose)
        pack_rep = compute_void_packing_score(pose)
        dev_rep = compute_developability(pose, ph=self.ph)
        ss_info = compute_secondary_structure(pose)

        # Build per-residue term breakdown: one-body diagonal + 0.5 * off-diagonal
        res_attr: dict[str, dict[str, float]] = {r.pdb_label: {} for r in residues}
        for tname, mat in term_mats.items():
            diag = np.diag(mat)
            contrib = diag + 0.5 * (mat.sum(axis=1) - diag)
            for i in range(n_res):
                val = float(contrib[i])
                if abs(val) > 1e-4:
                    res_attr[residues[i].pdb_label][tname] = val

        # 2. Optional protein-protein interface, ligand, and AF3/Boltz-2 confidence analyses
        iface_rep: InterfaceReport | None = None
        if self.interface is not None:
            iface_rep = InterfaceAnalyzer(
                self.interface,
                scorefxn=sfxn,
                pack_separated=self.pack_separated,
                n_pack_replicates=self.n_pack_replicates,
                seed=self.seed,
            ).analyze(pose)

        lig_rep: LigandInterfaceReport | None = None
        if self.ligand_resname is not None or len(pose.ligand_residues) > 0:
            lig_rep = LigandInterfaceAnalyzer(
                ligand_resname=self.ligand_resname,
                scorefxn=sfxn,
                compute_strain=True,
                compute_sc=True,
            ).analyze(pose)

        conf_rep: ConfidenceReport | None = None
        if pae is not None and self.interface is not None:
            conf_rep = compute_interface_confidence(pose, pae, plddt, self.interface)

        # 3. Literature-backed quality gates
        gates: list[GateCheck] = [
            GateCheck(
                name="clashscore",
                category="geometry",
                value=clash_rep.clashscore,
                threshold_desc="<= 10.0 (warn <= 20.0)",
                status=_eval_gate_le(clash_rep.clashscore, 10.0, 20.0),
                citation="Williams et al. 2018 (MolProbity)",
                explanation="Non-bonded steric overlaps >= 0.40 A per 1,000 atoms.",
            ),
            GateCheck(
                name="rama_favored_pct",
                category="geometry",
                value=rama_rep.favored_pct,
                threshold_desc=">= 95.0% (warn >= 90.0%)",
                status=_eval_gate_ge(rama_rep.favored_pct, 95.0, 90.0),
                citation="Lovell et al. 2003 (Richardson Top8000)",
                explanation="Fraction of backbone (phi, psi) in favored conformational basins.",
            ),
            GateCheck(
                name="rama_outlier_pct",
                category="geometry",
                value=rama_rep.outlier_pct,
                threshold_desc="<= 1.0% (warn <= 3.0%)",
                status=_eval_gate_le(rama_rep.outlier_pct, 1.0, 3.0),
                citation="Lovell et al. 2003 (MolProbity)",
                explanation="Fraction of backbone torsions in disallowed high-strain regions.",
            ),
            GateCheck(
                name="cis_nonpro",
                category="geometry",
                value=float(rama_rep.n_cis_nonpro),
                threshold_desc="== 0 (warn <= 1)",
                status=_eval_gate_le(float(rama_rep.n_cis_nonpro), 0.0, 1.0),
                citation="Williams et al. 2018 (MolProbity)",
                explanation="Non-proline cis peptide bonds are rare and typically indicate local strain.",
            ),
            GateCheck(
                name="packstat",
                category="geometry",
                value=pack_rep.packstat,
                threshold_desc=">= 0.60 (warn >= 0.50)",
                status=_eval_gate_ge(pack_rep.packstat, 0.60, 0.50),
                citation="Sheffler & Baker 2009 (RosettaHoles)",
                explanation="Multi-probe core packing density free of destabilizing internal voids.",
            ),
            GateCheck(
                name="sap_max_5a",
                category="developability",
                value=dev_rep.sap_max_5a,
                threshold_desc="<= 0.35 (warn <= 0.50)",
                status=_eval_gate_le(dev_rep.sap_max_5a, 0.35, 0.50),
                citation="Chennamsetty et al. 2009 (PNAS)",
                explanation="Peak 5 A local hydrophobic patch aggregation propensity.",
            ),
            GateCheck(
                name="exposed_high_risk_liabilities",
                category="developability",
                value=float(dev_rep.n_exposed_high_risk_liabilities),
                threshold_desc="== 0 (warn <= 1)",
                status=_eval_gate_le(float(dev_rep.n_exposed_high_risk_liabilities), 0.0, 1.0),
                citation="Raybould et al. 2019 (PNAS TAP)",
                explanation="Solvent-exposed N-glycosylation, NG deamidation, DG isomerization, or unpaired Cys.",
            ),
        ]

        if iface_rep is not None:
            gates.extend(
                [
                    GateCheck(
                        name="dG_separated",
                        category="interface",
                        value=iface_rep.dG_separated,
                        threshold_desc="<= -15.0 REU (warn <= -8.0)",
                        status=_eval_gate_le(iface_rep.dG_separated, -15.0, -8.0),
                        citation="Cao et al. 2022 / Pacesa et al. 2025 (BindCraft)",
                        explanation="Symmetrically packed bound-vs-unbound binding free energy.",
                    ),
                    GateCheck(
                        name="dSASA_int",
                        category="interface",
                        value=iface_rep.dSASA_int,
                        threshold_desc=">= 800 A^2 (warn >= 600)",
                        status=_eval_gate_ge(iface_rep.dSASA_int, 800.0, 600.0),
                        citation="Pacesa et al. 2025 (BindCraft)",
                        explanation="Buried solvent-accessible surface area across the interface.",
                    ),
                    GateCheck(
                        name="sc_value",
                        category="interface",
                        value=iface_rep.sc_value,
                        threshold_desc=">= 0.60 (warn >= 0.55)",
                        status=_eval_gate_ge(iface_rep.sc_value, 0.60, 0.55),
                        citation="Lawrence & Colman 1993 / Pacesa et al. 2025",
                        explanation="Exact Connolly molecular surface shape complementarity.",
                    ),
                    GateCheck(
                        name="interface_hbonds",
                        category="interface",
                        value=float(iface_rep.interface_hbonds),
                        threshold_desc=">= 4 (warn >= 2)",
                        status=_eval_gate_ge(float(iface_rep.interface_hbonds), 4.0, 2.0),
                        citation="Pacesa et al. 2025 (BindCraft)",
                        explanation="Cross-interface geometric hydrogen bonds stabilizing specificity.",
                    ),
                    GateCheck(
                        name="delta_unsat_hbonds",
                        category="interface",
                        value=float(iface_rep.delta_unsat_hbonds),
                        threshold_desc="<= 3 (warn <= 5)",
                        status=_eval_gate_le(float(iface_rep.delta_unsat_hbonds), 3.0, 5.0),
                        citation="Coventry & Baker 2021 / Pacesa et al. 2025",
                        explanation="Newly buried polar atoms lacking an H-bond partner carry heavy desolvation cost.",
                    ),
                ]
            )

        if lig_rep is not None:
            gates.extend(
                [
                    GateCheck(
                        name="ligand_dG_cross",
                        category="ligand",
                        value=lig_rep.dG_cross,
                        threshold_desc="<= -10.0 REU (warn <= -5.0)",
                        status=_eval_gate_le(lig_rep.dG_cross, -10.0, -5.0),
                        citation="RosettaGenFF / beta2016",
                        explanation="Cross-interface protein-ligand interaction energy.",
                    ),
                    GateCheck(
                        name="ligand_sc_value",
                        category="ligand",
                        value=lig_rep.sc_value,
                        threshold_desc=">= 0.60 (warn >= 0.50)",
                        status=_eval_gate_ge(lig_rep.sc_value, 0.60, 0.50),
                        citation="Lawrence & Colman 1993",
                        explanation="Pocket-ligand Connolly shape complementarity.",
                    ),
                    GateCheck(
                        name="ligand_buried_fraction",
                        category="ligand",
                        value=lig_rep.ligand_buried_fraction,
                        threshold_desc=">= 0.65 (warn >= 0.45)",
                        status=_eval_gate_ge(lig_rep.ligand_buried_fraction, 0.65, 0.45),
                        citation="Medicinal Chemistry Pocket Burial",
                        explanation="Fraction of ligand surface occluded by the binding pocket.",
                    ),
                ]
            )

        if conf_rep is not None:
            regime_note = (
                f" [REGIME={conf_rep.regime}: {conf_rep.regime_explanation}]"
                if conf_rep.regime != "reliable"
                else ""
            )
            gates.extend(
                [
                    GateCheck(
                        name="ipsae_min",
                        category="confidence",
                        value=conf_rep.ipsae_min,
                        threshold_desc=">= 0.70 (warn >= 0.60)",
                        status=_eval_gate_ge(conf_rep.ipsae_min, 0.70, 0.60),
                        citation="Dunbrack 2025/2026 (ipSAE v4)",
                        explanation=f"Directional inter-chain confidence immune to disordered-tail dilution.{regime_note}",
                    ),
                    GateCheck(
                        name="pdockq2",
                        category="confidence",
                        value=conf_rep.pdockq2,
                        threshold_desc=">= 0.23 (warn >= 0.15)",
                        status=(
                            _eval_gate_ge(conf_rep.pdockq2, 0.23, 0.15)
                            if conf_rep.pdockq2 is not None
                            else "warn"
                        ),
                        citation="Zhu et al. 2023 (Bioinformatics)",
                        explanation=(
                            "Predicted multimeric DockQ quality from interface pLDDT and PAE."
                            if conf_rep.pdockq2 is not None
                            else "pDockQ2 unavailable because per-residue pLDDT was not provided."
                        ),
                    ),
                ]
            )

        # 4. Causal Strengths & Protected Anchor Residues
        strengths: list[StrengthFinding] = []
        protected_anchors: list[str] = []

        if clash_rep.clashscore <= 10.0 and rama_rep.favored_pct >= 95.0:
            strengths.append(
                StrengthFinding(
                    category="geometry",
                    summary=(
                        f"Clean all-atom geometry (clashscore={clash_rep.clashscore:.2f}, "
                        f"Rama favored={rama_rep.favored_pct:.1f}%, "
                        f"H={ss_info['helix_pct']:.0f}%/E={ss_info['sheet_pct']:.0f}%)."
                    ),
                    residues=(),
                    evidence={
                        "clashscore": clash_rep.clashscore,
                        "rama_favored_pct": rama_rep.favored_pct,
                    },
                )
            )

        if iface_rep is not None:
            if iface_rep.sc_value >= 0.65:
                strengths.append(
                    StrengthFinding(
                        category="shape_fit",
                        summary=(
                            f"Strong geometric lock-and-key complementarity (Sc={iface_rep.sc_value:.3f}, "
                            f"dSASA={iface_rep.dSASA_int:.0f} A^2, interface packstat={iface_rep.interface_packstat:.2f})."
                        ),
                        residues=(),
                        evidence={"sc_value": iface_rep.sc_value, "dSASA_int": iface_rep.dSASA_int},
                    )
                )

            # Identify top stabilizing interface anchor residues + exact driving terms
            sorted_anchors = sorted(iface_rep.per_residue_dG.items(), key=lambda kv: kv[1])
            for lbl, dg_val in sorted_anchors[:6]:
                if dg_val > -1.5:
                    break
                protected_anchors.append(lbl)
                drivers = _dominant_negative_terms(res_attr.get(lbl, {}))
                driver_str = ", ".join(f"{k}={v:.2f}" for k, v in drivers.items())
                strengths.append(
                    StrengthFinding(
                        category="binding_anchor",
                        summary=(
                            f"Key binding anchor `{lbl}` contributes {dg_val:.2f} REU to interface energy"
                            + (f" (driven by {driver_str})." if driver_str else ".")
                        ),
                        residues=(lbl,),
                        evidence={"per_residue_dG": dg_val, **drivers},
                    )
                )

        if lig_rep is not None:
            sorted_pocket = sorted(lig_rep.per_residue_dG.items(), key=lambda kv: kv[1])
            for lbl, dg_val in sorted_pocket[:5]:
                if dg_val > -1.0:
                    break
                protected_anchors.append(lbl)
                strengths.append(
                    StrengthFinding(
                        category="ligand_anchor",
                        summary=f"Key pocket residue `{lbl}` contributes {dg_val:.2f} REU to {lig_rep.ligand_resname} binding.",
                        residues=(lbl,),
                        evidence={"per_residue_dG": dg_val},
                    )
                )

        # 5. Root-Cause Defects (pinpointing exact residues, atoms, and physics terms!)
        defects: list[DefectFinding] = []

        # 5a. Steric clashes (grouped by worst atom pairs)
        if clash_rep.n_clashes > 0:
            seen_clash_pairs: set[tuple[str, str]] = set()
            for a_desc, b_desc, ov in clash_rep.worst_clashes[:8]:
                res_a = ":".join(a_desc.split(":")[:2])
                res_b = ":".join(b_desc.split(":")[:2])
                key = (min(res_a, res_b), max(res_a, res_b))
                if key in seen_clash_pairs:
                    continue
                seen_clash_pairs.add(key)
                sev: Severity = "critical" if ov >= 0.80 else ("high" if ov >= 0.55 else "medium")
                defects.append(
                    DefectFinding(
                        defect_type="steric_clash",
                        severity=sev,
                        residues=(res_a, res_b),
                        atoms=(a_desc, b_desc),
                        driving_term="fa_ljrep",
                        magnitude=ov,
                        explanation=f"Severe steric overlap of {ov:.2f} A between {a_desc} and {b_desc}.",
                        suggested_fix="Run local side-chain repacking/FastRelax or mutate bulky clashing sidechain to smaller residue.",
                        candidate_aas=("A", "V", "S", "T"),
                    )
                )

        # 5b. Frustrated interface residues (positive per_residue_dG > +0.5 REU)
        if iface_rep is not None and self.interface is not None:
            pa, pb = _parse_interface_spec(pose, self.interface)
            mask_a = ChainSelector(pa).apply(pose)
            mask_b = ChainSelector(pb).apply(pose)
            idx_a = np.flatnonzero(mask_a)
            idx_b = np.flatnonzero(mask_b)
            res_idx_by_label = {r.pdb_label: r.index for r in residues}

            frustrated = sorted(
                ((lbl, val) for lbl, val in iface_rep.per_residue_dG.items() if val > 0.5),
                key=lambda kv: kv[1],
                reverse=True,
            )
            for lbl, val in frustrated[:6]:
                r_idx = res_idx_by_label[lbl]
                other_indices = idx_b if mask_a[r_idx] else idx_a
                cross_terms = {
                    tname: float(tmat[r_idx, other_indices].sum())
                    for tname, tmat in term_mats.items()
                }
                dom_term, dom_val = _dominant_positive_term(cross_terms)
                if dom_term == "fa_ljrep":
                    fix = "Steric clash across interface — repack or substitute with smaller sidechain."
                    cands: tuple[str, ...] = ("A", "V", "S", "T", "L")
                elif dom_term in {"fa_lk", "lk_ball", "lk_ball_iso"}:
                    fix = "High polar desolvation penalty at interface — replace with hydrophobic or H-bond-forming residue."
                    cands = ("A", "V", "I", "L", "F", "M", "Y")
                elif dom_term == "fa_elec":
                    fix = "Electrostatic repulsion across interface — flip or neutralize sidechain charge."
                    cands = ("Q", "N", "S", "T", "A", "K", "R", "D", "E")
                else:
                    fix = f"Unfavorable interface contribution dominated by {dom_term} — run targeted site saturation."
                    cands = ("A", "V", "L", "I", "F", "Y", "Q", "N", "S", "T")

                defects.append(
                    DefectFinding(
                        defect_type="frustrated_interface_residue",
                        severity="high" if val >= 1.5 else "medium",
                        residues=(lbl,),
                        atoms=(),
                        driving_term=dom_term,
                        magnitude=val,
                        explanation=(
                            f"Interface residue {lbl} actively opposes binding (+{val:.2f} REU), "
                            f"dominated by `{dom_term}` (+{dom_val:.2f} REU)."
                        ),
                        suggested_fix=fix,
                        candidate_aas=cands,
                    )
                )

            # 5c. Buried unsatisfied polar atoms (delta_unsat_hbonds)
            if iface_rep.unsat_hbond_atoms:
                for atom_tag in iface_rep.unsat_hbond_atoms[:8]:
                    parts = atom_tag.split(":")
                    lbl = ":".join(parts[:2])
                    aname = parts[2] if len(parts) > 2 else ""
                    is_bb = aname in {"N", "O"}
                    if is_bb:
                        fix = (
                            f"Buried backbone polar atom `{atom_tag}` lacks H-bond partner — "
                            "place a polar donor/acceptor on opposing partner or adjust backbone loop."
                        )
                        cands_buns: tuple[str, ...] = ()
                    else:
                        fix = (
                            f"Buried sidechain polar atom `{atom_tag}` lacks H-bond partner — "
                            "mutate to hydrophobic/isosteric nonpolar residue or add complementary H-bond partner."
                        )
                        cands_buns = ("A", "V", "I", "L", "M", "F")
                    defects.append(
                        DefectFinding(
                            defect_type="buried_unsat_polar",
                            severity="high" if not is_bb else "medium",
                            residues=(lbl,),
                            atoms=(atom_tag,),
                            driving_term="desolvation/BUNS",
                            magnitude=1.0,
                            explanation=f"Polar atom `{atom_tag}` becomes buried upon complex formation without an H-bond.",
                            suggested_fix=fix,
                            candidate_aas=cands_buns,
                        )
                    )

            # 5d. Underpacked interface cavity residues
            iface_mask = InterfaceSelector(pa, pb, cutoff=8.0).apply(pose)
            low_pack = [
                (residues[i].pdb_label, float(pack_rep.per_residue_packstat[i]))
                for i in np.flatnonzero(iface_mask)
                if pack_rep.per_residue_packstat[i] < 0.55
            ]
            low_pack.sort(key=lambda kv: kv[1])
            for lbl, pval in low_pack[:4]:
                defects.append(
                    DefectFinding(
                        defect_type="packing_cavity",
                        severity="medium",
                        residues=(lbl,),
                        atoms=(),
                        driving_term="void_volume/packstat",
                        magnitude=1.0 - pval,
                        explanation=f"Interface residue {lbl} borders an underpacked void (local packstat={pval:.2f}).",
                        suggested_fix="Fill cavity with larger hydrophobic/aromatic sidechain (e.g. L/I/M/F/W).",
                        candidate_aas=("L", "I", "M", "F", "V", "W"),
                    )
                )

        # 5e. Backbone Ramachandran outliers & rotamer strain
        for out_desc in rama_rep.outlier_residues[:5]:
            lbl = ":".join(out_desc.split(":")[:2])
            defects.append(
                DefectFinding(
                    defect_type="backbone_strain",
                    severity="high",
                    residues=(lbl,),
                    atoms=(),
                    driving_term="rama",
                    magnitude=float(res_attr.get(lbl, {}).get("rama", 2.0)),
                    explanation=f"Ramachandran outlier at {out_desc}.",
                    suggested_fix="Apply backbone-flexible FastRelax or local loop remodeling (or mutate to Gly if positive phi).",
                    candidate_aas=("G",),
                )
            )

        # High Dunbrack rotamer strain (> +3.5 REU)
        strained_rots = sorted(
            (
                (lbl, terms.get("dunbrack_rot", 0.0))
                for lbl, terms in res_attr.items()
                if terms.get("dunbrack_rot", 0.0) > 3.5
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for lbl, dun_val in strained_rots[:4]:
            defects.append(
                DefectFinding(
                    defect_type="rotamer_strain",
                    severity="medium",
                    residues=(lbl,),
                    atoms=(),
                    driving_term="dunbrack_rot",
                    magnitude=dun_val,
                    explanation=f"High side-chain rotamer strain at {lbl} (`dunbrack_rot` = +{dun_val:.2f} REU).",
                    suggested_fix="Repack local shell with Dunbrack sampler or substitute with lower-entropy sidechain.",
                    candidate_aas=("A", "V", "L", "S", "T"),
                )
            )

        # 5f. Exposed 3D SAP aggregation hotspots
        for lbl, aa1, sap_val in dev_rep.top_aggregation_hotspots[:4]:
            if sap_val < 0.30:
                continue
            defects.append(
                DefectFinding(
                    defect_type="aggregation_hotspot",
                    severity="high" if sap_val >= 0.50 else "medium",
                    residues=(lbl,),
                    atoms=(),
                    driving_term="SAP_5A",
                    magnitude=sap_val,
                    explanation=f"Solvent-exposed hydrophobic aggregation hotspot at {lbl} ({aa1}, SAP_5A={sap_val:.3f}).",
                    suggested_fix="If outside binding epitope, mutate to polar/charged solubilizing residue.",
                    candidate_aas=("D", "E", "K", "R", "Q", "N", "S", "T"),
                )
            )

        # 5g. Exposed high-risk chemical liabilities
        for liab in dev_rep.liabilities:
            if not (liab.is_exposed and liab.severity == "high"):
                continue
            if liab.liability_type == "n_glycosylation":
                cands_l: tuple[str, ...] = ("Q", "D", "S", "A")
            elif liab.liability_type == "deamidation":
                cands_l = ("Q", "S", "D", "A")
            elif liab.liability_type == "isomerization":
                cands_l = ("E", "N", "S", "A")
            else:  # unpaired_cysteine
                cands_l = ("S", "A", "V")
            defects.append(
                DefectFinding(
                    defect_type="chemical_liability",
                    severity="high",
                    residues=(liab.pdb_label,),
                    atoms=(),
                    driving_term=liab.liability_type,
                    magnitude=liab.sidechain_sasa_A2,
                    explanation=(
                        f"Solvent-exposed {liab.liability_type} motif `{liab.motif}` at {liab.pdb_label} "
                        f"(sidechain SASA={liab.sidechain_sasa_A2:.1f} A^2)."
                    ),
                    suggested_fix=f"Substitute {liab.pdb_label} to eliminate {liab.liability_type} risk.",
                    candidate_aas=cands_l,
                )
            )

        # 5h. Ligand conformational strain
        if lig_rep is not None and lig_rep.ligand_strain_reu > 5.0:
            defects.append(
                DefectFinding(
                    defect_type="ligand_strain",
                    severity="high" if lig_rep.ligand_strain_reu > 10.0 else "medium",
                    residues=(lig_rep.ligand_label,),
                    atoms=(),
                    driving_term="internal_strain",
                    magnitude=lig_rep.ligand_strain_reu,
                    explanation=(
                        f"Bound ligand {lig_rep.ligand_resname} carries {lig_rep.ligand_strain_reu:.2f} REU "
                        "of internal conformational strain relative to its free minimized geometry."
                    ),
                    suggested_fix="Run Cartesian/Differentiable relaxation of ligand + pocket sidechains, or rigidify ligand scaffold.",
                )
            )

        # 6. Build prioritized actionable engineering recommendations
        recommendations: list[RecommendedAction] = []
        designable_set = set(self.designable_chains) if self.designable_chains is not None else None
        protected_set = set(protected_anchors)

        def _is_designable_label(lbl: str) -> bool:
            if designable_set is None:
                return True
            ch = lbl.split(":", 1)[0]
            return ch in designable_set

        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        ordered_defects = sorted(defects, key=lambda d: (sev_rank[d.severity], -d.magnitude))

        seen_action_keys: set[tuple[str, tuple[str, ...]]] = set()
        for d in ordered_defects:
            editable_res = tuple(
                r for r in d.residues if _is_designable_label(r) and r not in protected_set
            )
            if d.defect_type in {"steric_clash", "rotamer_strain"} and not editable_res:
                action_t: Literal[
                    "mutate", "repack_or_relax", "backbone_redesign", "ligand_optimize"
                ] = "repack_or_relax"
                targets = d.residues
            elif d.defect_type == "backbone_strain":
                action_t = "backbone_redesign"
                targets = d.residues
            elif d.defect_type == "ligand_strain":
                action_t = "ligand_optimize"
                targets = d.residues
            elif editable_res and d.candidate_aas:
                action_t = "mutate"
                targets = editable_res
            else:
                continue

            key = (action_t, targets)
            if key in seen_action_keys:
                continue
            seen_action_keys.add(key)
            recommendations.append(
                RecommendedAction(
                    priority=len(recommendations) + 1,
                    action_type=action_t,
                    target_residues=targets,
                    reason=d.explanation,
                    candidate_aas=d.candidate_aas if action_t == "mutate" else (),
                    expected_benefit=d.suggested_fix,
                )
            )
            if len(recommendations) >= 10:
                break

        # Optional deep symphony diagnostics: Solvation, IMGT Antibody/TAP/Germinal, and Monomer Stability
        solv_rep: SolvationReport | None = None
        if self.check_solvation and self.interface is not None:
            solv_rep = analyze_interface_solvation(pose, self.interface)
            solv_status: GateStatus = (
                "fail"
                if solv_rep.n_frustrated_cavity_waters >= 3
                else ("warn" if solv_rep.n_frustrated_cavity_waters >= 1 else "pass")
            )
            gates.append(
                GateCheck(
                    name="frustrated_cavity_waters",
                    category="solvation",
                    value=float(solv_rep.n_frustrated_cavity_waters),
                    threshold_desc="== 0 (warn <= 2)",
                    status=solv_status,
                    citation="Young et al. (2007) PNAS WaterMap / Wesson-Eisenberg (1992)",
                    explanation=(
                        f"{solv_rep.n_frustrated_cavity_waters} frustrated cavity water site(s) and "
                        f"{solv_rep.n_bridging_waters} bridging water(s) detected across interface."
                    ),
                )
            )
            if solv_rep.n_frustrated_cavity_waters >= 1:
                top_res = tuple(r for r, _ in solv_rep.top_desolvation_penalties[:3])
                defects.append(
                    DefectFinding(
                        defect_type="packing_cavity",
                        severity="high" if solv_rep.n_frustrated_cavity_waters >= 3 else "medium",
                        residues=top_res,
                        atoms=(),
                        driving_term="polar_desolvation",
                        magnitude=float(solv_rep.estimated_water_network_kcal_mol),
                        explanation=(
                            f"Detected {solv_rep.n_frustrated_cavity_waters} frustrated apolar interfacial "
                            f"water cavity site(s) (polar desolvation={solv_rep.polar_desolvation_penalty.value:+.1f} kcal/mol)."
                        ),
                        suggested_fix="Fill apolar cavity with bulky hydrophobic packing or introduce bridging H-bond partner.",
                    )
                )

        ab_rep: AntibodyReport | None = None
        if self.check_antibody:
            ann = annotate_antibody(pose)
            if any(a.is_antibody for a in ann.values()):
                ab_rep = analyze_antibody_interface(pose, ph=self.ph)
                tap_status: GateStatus = (
                    "fail"
                    if ab_rep.tap.n_red_flags > 0
                    else ("warn" if ab_rep.tap.n_amber_flags > 0 else "pass")
                )
                gates.append(
                    GateCheck(
                        name="tap_red_flags",
                        category="developability",
                        value=float(ab_rep.tap.n_red_flags),
                        threshold_desc="== 0 (Raybould 2019 TAP CST)",
                        status=tap_status,
                        citation="Raybould et al. (2019) PNAS TAP",
                        explanation=(
                            f"Raybould TAP audit: {ab_rep.tap.n_red_flags} red and "
                            f"{ab_rep.tap.n_amber_flags} amber developability flag(s)."
                        ),
                    )
                )
                helix_status: GateStatus = "fail" if ab_rep.cdr_helical_collapse_flag else "pass"
                gates.append(
                    GateCheck(
                        name="cdr_helix_fraction",
                        category="antibody",
                        value=float(ab_rep.cdr_helix_fraction),
                        threshold_desc="<= 0.25 (CDR3 <= 0.30)",
                        status=helix_status,
                        citation="Germinal (2025) CDR helical-collapse guard",
                        explanation=(
                            f"CDR helical fraction={100.0 * ab_rep.cdr_helix_fraction:.1f}% "
                            f"(CDR3={100.0 * ab_rep.cdr3_helix_fraction:.1f}%)."
                        ),
                    )
                )
                if ab_rep.cdr_helical_collapse_flag:
                    defects.append(
                        DefectFinding(
                            defect_type="backbone_strain",
                            severity="high",
                            residues=ab_rep.paratope_residues[:5],
                            atoms=(),
                            driving_term="cdr_helical_collapse",
                            magnitude=float(ab_rep.cdr3_helix_fraction),
                            explanation=(
                                f"CDR loop helical collapse detected (CDR={100 * ab_rep.cdr_helix_fraction:.1f}%, "
                                f"CDR3={100 * ab_rep.cdr3_helix_fraction:.1f}%)."
                            ),
                            suggested_fix="Resample CDR loop backbone to restore canonical loop geometry.",
                        )
                    )

        stab_rep: MonomerStabilityReport | None = None
        if self.check_stability:
            stab_rep = analyze_monomer_stability(
                pose, plddt=plddt.tolist() if plddt is not None else None
            )
            stab_status: GateStatus = (
                "pass"
                if stab_rep.verdict == "stable_folded"
                else ("warn" if stab_rep.verdict == "marginal_stability" else "fail")
            )
            gates.append(
                GateCheck(
                    name="monomer_energy_per_res",
                    category="stability",
                    value=float(stab_rep.energy_per_residue_reu),
                    threshold_desc="<= -1.5 REU/res",
                    status=stab_status,
                    citation="Alford et al. (2017) JCTC / beta2016 monomer fold stability",
                    explanation=(
                        f"Monomer stability verdict '{stab_rep.verdict}' "
                        f"({stab_rep.energy_per_residue_reu:.2f} REU/residue)."
                    ),
                )
            )

        # Build typed Layer-1 EvidenceClaims so downstream VoI/DBTL/agents know exact evidence kind & scope
        claims: list[EvidenceClaim] = [
            EvidenceClaim(
                name="beta2016_total_score",
                value=float(score_bd.total),
                unit="REU",
                kind="force_field_energy",
                validation_scope="unvalidated",
                status="supported" if score_bd.total < 0.0 else "inconclusive",
                conditions={"ph": self.ph},
            ),
            EvidenceClaim(
                name="molprobity_clashscore",
                value=float(clash_rep.clashscore),
                unit="clashes/1000_atoms",
                kind="geometric_descriptor",
                validation_scope="retrospective_held_out",
                status="supported" if clash_rep.clashscore <= 15.0 else "contradicted",
            ),
        ]
        if iface_rep is not None:
            claims.append(
                EvidenceClaim(
                    name="interface_sc",
                    value=float(iface_rep.sc_value),
                    unit="dimensionless",
                    kind="geometric_descriptor",
                    validation_scope="retrospective_held_out",
                    status="supported" if iface_rep.sc_value >= 0.60 else "contradicted",
                )
            )
            claims.append(
                EvidenceClaim(
                    name="interface_dG_separated",
                    value=float(iface_rep.dG_separated),
                    unit="REU",
                    kind="force_field_energy",
                    validation_scope="unvalidated",
                    status="supported" if iface_rep.dG_separated <= -15.0 else "inconclusive",
                )
            )
        if conf_rep is not None:
            claims.append(
                EvidenceClaim(
                    name="ipsae_min",
                    value=float(conf_rep.ipsae_min),
                    unit="dimensionless",
                    kind="predictor_confidence",
                    validation_scope="retrospective_held_out",
                    status="supported" if conf_rep.ipsae_min >= 0.61 else "contradicted",
                )
            )
        if solv_rep is not None:
            claims.append(
                EvidenceClaim(
                    name="net_desolvation_energy",
                    value=float(solv_rep.net_desolvation_energy.value),
                    unit="kcal/mol",
                    kind="thermodynamic_estimate",
                    validation_scope="unvalidated",
                    status="supported"
                    if solv_rep.n_frustrated_cavity_waters == 0
                    else "inconclusive",
                )
            )

        n_pass = sum(1 for g in gates if g.status == "pass")
        n_warn = sum(1 for g in gates if g.status == "warn")
        n_fail = sum(1 for g in gates if g.status == "fail")
        overall: GateStatus = "fail" if n_fail > 0 else ("warn" if n_warn > 0 else "pass")

        diag_warnings: list[str] = []
        if eff_geo == "raw" and (
            clash_rep.clashscore > 15.0 or (iface_rep is not None and iface_rep.dG_separated > 0.0)
        ):
            dg_txt = (
                f", dG_separated={iface_rep.dG_separated:+.2f} REU" if iface_rep is not None else ""
            )
            diag_warnings.append(
                f"UNRELAXED COORDINATES GUARDRAIL: Pose evaluated with geometry_source='raw' "
                f"(clashscore={clash_rep.clashscore:.1f}{dg_txt}). Raw co-fold coordinates frequently "
                "carry artifactual side-chain steric overlaps that vanish under constrained relaxation; "
                "re-evaluate with `relax_before_analysis=True` (or `FastRelaxMover(constrain_ca=True)`) "
                "before rejecting this design."
            )

        # Target/chain fold-collapse guardrail (catches single-sequence MSA omission & missing cofactors)
        if plddt is not None and len(plddt) == n_res:
            p_arr_chk = np.asarray(plddt, dtype=np.float64)
            if p_arr_chk.size > 0 and np.all(np.isfinite(p_arr_chk)):
                scale = (
                    100.0
                    if float(np.max(p_arr_chk)) <= 1.0 and float(np.min(p_arr_chk)) >= 0.0
                    else 1.0
                )
                p_100 = p_arr_chk * scale
                chain_means: dict[str, float] = {}
                for ch in pose.chains:
                    c_idxs = [r.index for r in residues if r.chain_id == ch and r.is_polymer]
                    if c_idxs:
                        chain_means[ch] = float(np.mean(p_100[c_idxs]))
                collapsed_chains = {ch: val for ch, val in chain_means.items() if val < 65.0}
                if collapsed_chains:
                    worst_ch = min(collapsed_chains, key=collapsed_chains.__getitem__)
                    worst_val = collapsed_chains[worst_ch]
                    gates.append(
                        GateCheck(
                            name="chain_fold_integrity_plddt",
                            category="confidence",
                            value=worst_val,
                            threshold_desc=">= 65.0 pLDDT per chain",
                            status="fail",
                            citation="Jumper et al. 2021 / Boltz-2 MSA & cofactor fold integrity",
                            explanation=(
                                f"Chain(s) {collapsed_chains} collapsed below 65.0 pLDDT "
                                "(likely missing natural-target MSA or catalytic metal cofactor); "
                                "interface/specificity scores from a broken fold are INVALID."
                            ),
                        )
                    )
                    n_fail += 1
                    overall = "fail"
                    diag_warnings.append(
                        f"FOLD-COLLAPSE GUARDRAIL: Chain(s) {collapsed_chains} have mean pLDDT < 65.0. "
                        "Do NOT interpret low ipSAE or zero off-target binding as biological evidence "
                        "until the chain is refolded with a real MSA and required cofactors (e.g. ZN/CA)."
                    )

        return DiagnosticReport(
            pose_name=pose.name,
            overall_status=overall,
            n_pass=n_pass,
            n_warn=n_warn,
            n_fail=n_fail,
            score_breakdown=score_bd,
            clash_report=clash_rep,
            rama_report=rama_rep,
            packstat_report=pack_rep,
            developability_report=dev_rep,
            interface_report=iface_rep,
            ligand_report=lig_rep,
            confidence_report=conf_rep,
            gates=gates,
            strengths=strengths,
            defects=defects,
            protected_anchors=protected_anchors,
            recommendations=recommendations,
            residue_energy_attribution=res_attr,
            solvation_report=solv_rep,
            antibody_report=ab_rep,
            stability_report=stab_rep,
            evidence_claims=tuple(claims),
            provenance=capture_provenance(
                pose=pose,
                parameters={
                    "interface": str(self.interface) if self.interface else None,
                    "pack_separated": self.pack_separated,
                    "check_solvation": self.check_solvation,
                    "check_antibody": self.check_antibody,
                    "check_stability": self.check_stability,
                    "geometry_source": eff_geo,
                    "seed": self.seed,
                },
            ),
            geometry_source=eff_geo,
            warnings=tuple(diag_warnings),
        )
