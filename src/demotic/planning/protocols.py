"""Glass-Box BindCraft-Compatible Binder Filter Presets (`demotic.planning.protocols`, Layer 6).

Replaces PyRosetta-locked black-box BindCraft filter scripts (Pacesa et al., 2024/2025) with
zero-PyRosetta GPU physics evaluation, strict per-gate provenance, sole-blocker attribution,
actionable Demotic rescue suggestions, and native BindCraft JSON import/export across 5 curated
therapeutic modalities:
  - ``miniprotein_default`` (BindCraft ``default_filters.json`` equivalent for 50-240 aa binders)
  - ``peptide_strict`` (helical/macrocyclic peptide binders, 8-30 aa)
  - ``peptide_relaxed`` (flexible short peptides)
  - ``challenging_glycoprotein`` (relaxed filters for difficult/glycosylated epitopes)
  - ``antibody_vhh`` (nanobody / VHH / scFv therapeutic binders)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from demotic.analysis.interface import InterfaceAnalyzer
from demotic.analysis.metrics import compute_clashscore
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.theorems import (
    TheoremCertificate,
    certify_docking_funnel,
    tag_certificate_input_epistemics,
)

BindCraftPresetName = Literal[
    "miniprotein_default",
    "peptide_strict",
    "peptide_relaxed",
    "challenging_glycoprotein",
    "antibody_vhh",
]


@dataclass(frozen=True)
class FilterGateRule:
    """Single transparent BindCraft-compatible filter threshold with glass-box rescue guidance."""

    metric: str
    op: Literal[">=", "<="]
    threshold: float
    unit: str
    required: bool
    rescue_hint: str
    suggested_tool: str

    def evaluate(
        self, value: float | None
    ) -> tuple[Literal["passed", "failed", "missing"], float | None]:
        if value is None:
            return "missing", None
        v = float(value)
        if self.op == ">=":
            ok = v >= self.threshold
            margin = v - self.threshold
        else:
            ok = v <= self.threshold
            margin = self.threshold - v
        return ("passed" if ok else "failed"), margin

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "op": self.op,
            "threshold": self.threshold,
            "unit": self.unit,
            "required": self.required,
            "rescue_hint": self.rescue_hint,
            "suggested_tool": self.suggested_tool,
        }


BINDCRAFT_FILTER_PRESETS: dict[str, tuple[FilterGateRule, ...]] = {
    "miniprotein_default": (
        FilterGateRule(
            "plddt",
            ">=",
            80.0,
            "0-100",
            False,
            "Redesign core packing via inverse_fold or relax_pose.",
            "inverse_fold",
        ),
        FilterGateRule(
            "i_ptm",
            ">=",
            0.50,
            "0-1",
            False,
            "Improve interface hotspot complementarity or run multi-draw screen.",
            "probe_interface_counterfactuals",
        ),
        FilterGateRule(
            "i_pae",
            "<=",
            10.0,
            "A",
            False,
            "Tighten interface docking geometry or check epitope reachability.",
            "check_epitope_reachability",
        ),
        FilterGateRule(
            "dG_separated",
            "<=",
            -15.0,
            "REU",
            True,
            "Strengthen hotspot contacts / relieve interface repulsion via repair_pose.",
            "repair_pose",
        ),
        FilterGateRule(
            "sc_value",
            ">=",
            0.55,
            "0-1",
            True,
            "Improve steric shape complementarity via pack/relax or interface mutagenesis.",
            "repair_pose",
        ),
        FilterGateRule(
            "dSASA_int",
            ">=",
            800.0,
            "A^2",
            True,
            "Expand binder footprint onto exposed hydrophobic patch.",
            "discover_epitopes",
        ),
        FilterGateRule(
            "n_hbonds",
            ">=",
            3.0,
            "count",
            True,
            "Introduce interfacial polar anchors without burying unsatisfied donors.",
            "probe_interface_counterfactuals",
        ),
        FilterGateRule(
            "delta_unsat_hbonds",
            "<=",
            4.0,
            "count",
            True,
            "Eliminate buried unsatisfied polar atoms (dBUNS) via steer_pose or repair_pose.",
            "steer_pose",
        ),
        FilterGateRule(
            "clashscore",
            "<=",
            15.0,
            "clashes/1000",
            True,
            "Run refine_structure_portfolio (POCS + Pack + OpenMM) to remove clashes.",
            "refine_structure_portfolio",
        ),
    ),
    "peptide_strict": (
        FilterGateRule(
            "plddt",
            ">=",
            70.0,
            "0-100",
            False,
            "Stabilize peptide helicity or cyclization.",
            "inverse_fold",
        ),
        FilterGateRule(
            "i_ptm",
            ">=",
            0.45,
            "0-1",
            False,
            "Anchor peptide into target groove hotspots.",
            "probe_interface_counterfactuals",
        ),
        FilterGateRule(
            "i_pae",
            "<=",
            12.0,
            "A",
            False,
            "Increase multi-draw verification.",
            "screen_and_confirm",
        ),
        FilterGateRule(
            "dG_separated",
            "<=",
            -10.0,
            "REU",
            True,
            "Optimize anchor side chains via repair_pose.",
            "repair_pose",
        ),
        FilterGateRule(
            "sc_value",
            ">=",
            0.55,
            "0-1",
            True,
            "Refine peptide-pocket steric packing.",
            "refine_structure_portfolio",
        ),
        FilterGateRule(
            "dSASA_int", ">=", 450.0, "A^2", True, "Deepen groove engagement.", "dock_pose"
        ),
        FilterGateRule(
            "n_hbonds",
            ">=",
            2.0,
            "count",
            True,
            "Add backbone/sidechain H-bond anchors.",
            "probe_interface_counterfactuals",
        ),
        FilterGateRule(
            "delta_unsat_hbonds",
            "<=",
            3.0,
            "count",
            True,
            "Resolve buried polar donors via steer_pose.",
            "steer_pose",
        ),
        FilterGateRule(
            "clashscore",
            "<=",
            15.0,
            "clashes/1000",
            True,
            "Run refine_structure_portfolio.",
            "refine_structure_portfolio",
        ),
    ),
    "peptide_relaxed": (
        FilterGateRule(
            "dG_separated",
            "<=",
            -6.0,
            "REU",
            True,
            "Optimize hotspot interactions via repair_pose.",
            "repair_pose",
        ),
        FilterGateRule(
            "sc_value",
            ">=",
            0.45,
            "0-1",
            True,
            "Pack and relax interface.",
            "refine_structure_portfolio",
        ),
        FilterGateRule(
            "dSASA_int", ">=", 350.0, "A^2", True, "Increase contact area.", "dock_pose"
        ),
        FilterGateRule(
            "delta_unsat_hbonds",
            "<=",
            5.0,
            "count",
            True,
            "Satisfy buried polar atoms.",
            "steer_pose",
        ),
        FilterGateRule(
            "clashscore",
            "<=",
            25.0,
            "clashes/1000",
            True,
            "Run refine_structure_portfolio.",
            "refine_structure_portfolio",
        ),
    ),
    "challenging_glycoprotein": (
        FilterGateRule(
            "plddt", ">=", 70.0, "0-100", False, "Verify monomer fold stability.", "diagnose_pose"
        ),
        FilterGateRule(
            "i_ptm",
            ">=",
            0.40,
            "0-1",
            False,
            "Re-check GlycoSHIELD reachability and switch patch.",
            "discover_epitopes",
        ),
        FilterGateRule(
            "dG_separated",
            "<=",
            -10.0,
            "REU",
            True,
            "Optimize interface energetics via repair_pose.",
            "repair_pose",
        ),
        FilterGateRule(
            "sc_value",
            ">=",
            0.50,
            "0-1",
            True,
            "Improve shape complementarity.",
            "refine_structure_portfolio",
        ),
        FilterGateRule(
            "dSASA_int",
            ">=",
            600.0,
            "A^2",
            True,
            "Target wider exposed glycan-free patch.",
            "discover_epitopes",
        ),
        FilterGateRule(
            "delta_unsat_hbonds",
            "<=",
            6.0,
            "count",
            True,
            "Reduce buried unsatisfied H-bonds.",
            "steer_pose",
        ),
        FilterGateRule(
            "clashscore",
            "<=",
            20.0,
            "clashes/1000",
            True,
            "Run refine_structure_portfolio.",
            "refine_structure_portfolio",
        ),
    ),
    "antibody_vhh": (
        FilterGateRule(
            "plddt",
            ">=",
            80.0,
            "0-100",
            False,
            "Audit CDR-H3 loop conformation and IMGT framework.",
            "analyze_antibody",
        ),
        FilterGateRule(
            "i_ptm",
            ">=",
            0.50,
            "0-1",
            False,
            "Run cross-family verification across Boltz-2 & Chai-1.",
            "screen_and_confirm",
        ),
        FilterGateRule(
            "dG_separated",
            "<=",
            -14.0,
            "REU",
            True,
            "Affinity-mature CDR paratope via alanine_scan + repair_pose.",
            "repair_pose",
        ),
        FilterGateRule(
            "sc_value",
            ">=",
            0.58,
            "0-1",
            True,
            "Optimize CDR shape complementarity.",
            "refine_structure_portfolio",
        ),
        FilterGateRule(
            "dSASA_int",
            ">=",
            700.0,
            "A^2",
            True,
            "Broaden CDR contact footprint.",
            "analyze_antibody",
        ),
        FilterGateRule(
            "n_hbonds",
            ">=",
            3.0,
            "count",
            True,
            "Add CDR H-bond anchors.",
            "probe_interface_counterfactuals",
        ),
        FilterGateRule(
            "delta_unsat_hbonds",
            "<=",
            4.0,
            "count",
            True,
            "Eliminate buried unsatisfied polar CDR residues.",
            "steer_pose",
        ),
        FilterGateRule(
            "clashscore",
            "<=",
            15.0,
            "clashes/1000",
            True,
            "Run refine_structure_portfolio.",
            "refine_structure_portfolio",
        ),
    ),
}


@dataclass(frozen=True)
class GateEvaluationRow:
    """Single evaluated BindCraft filter gate with exact observed value, margin, and status."""

    metric: str
    op: str
    threshold: float
    observed: float | None
    margin: float | None
    status: Literal["passed", "failed", "missing"]
    required: bool
    rescue_hint: str
    suggested_tool: str

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "op": self.op,
            "threshold": self.threshold,
            "observed": None if self.observed is None else round(self.observed, 4),
            "margin": None if self.margin is None else round(self.margin, 4),
            "status": self.status,
            "required": self.required,
            "rescue_hint": self.rescue_hint,
            "suggested_tool": self.suggested_tool,
        }


@dataclass(frozen=True)
class BindCraftFilterReport:
    """Glass-Box BindCraft-compatible evaluation report with sole-blocker attribution & Lean-4 funnel check."""

    preset_name: str
    passed: bool
    n_passed: int
    n_failed: int
    n_missing_optional: int
    sole_blocker: str | None
    failed_gates: tuple[str, ...]
    recommended_next_tool: str | None
    gates: tuple[GateEvaluationRow, ...]
    metrics_evaluated: dict[str, float]
    funnel_certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "preset_name": self.preset_name,
            "passed": self.passed,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "n_missing_optional": self.n_missing_optional,
            "sole_blocker": self.sole_blocker,
            "failed_gates": list(self.failed_gates),
            "recommended_next_tool": self.recommended_next_tool,
            "gates": [g.to_dict() for g in self.gates],
            "metrics_evaluated": {k: round(v, 4) for k, v in self.metrics_evaluated.items()},
            "funnel_certificate": self.funnel_certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def export_bindcraft_filter_json(
    preset: BindCraftPresetName = "miniprotein_default",
) -> dict[str, Any]:
    """Export a Demotic filter preset in standard BindCraft ``*_filters.json`` format."""
    if preset not in BINDCRAFT_FILTER_PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}; expected one of {sorted(BINDCRAFT_FILTER_PRESETS)}."
        )
    mapping = {
        "plddt": "Average_pLDDT",
        "i_ptm": "Average_i_pTM",
        "i_pae": "Average_i_pAE",
        "dG_separated": "Average_dG",
        "sc_value": "Average_ShapeComplementarity",
        "dSASA_int": "Average_dSASA",
        "n_hbonds": "Average_n_InterfaceHbonds",
        "delta_unsat_hbonds": "Average_n_InterfaceUnsatHbonds",
        "clashscore": "Average_Clashscore",
    }
    out: dict[str, Any] = {}
    for rule in BINDCRAFT_FILTER_PRESETS[preset]:
        bc_key = mapping.get(rule.metric, rule.metric)
        out[bc_key] = {"threshold": rule.threshold, "higher": rule.op == ">="}
    return out


def load_bindcraft_filter_json(
    path_or_dict: str | Path | Mapping[str, Any],
) -> tuple[FilterGateRule, ...]:
    """Import a standard BindCraft ``*_filters.json`` file or dict into Demotic ``FilterGateRule``s."""
    raw = (
        json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
        if isinstance(path_or_dict, (str, Path))
        else dict(path_or_dict)
    )
    reverse_map = {
        "Average_pLDDT": "plddt",
        "Average_i_pTM": "i_ptm",
        "Average_i_pAE": "i_pae",
        "Average_dG": "dG_separated",
        "Average_ShapeComplementarity": "sc_value",
        "Average_dSASA": "dSASA_int",
        "Average_n_InterfaceHbonds": "n_hbonds",
        "Average_n_InterfaceUnsatHbonds": "delta_unsat_hbonds",
        "Average_Clashscore": "clashscore",
    }
    rules: list[FilterGateRule] = []
    for k, spec in raw.items():
        if not isinstance(spec, Mapping) or spec.get("threshold") is None:
            continue
        metric = reverse_map.get(str(k), str(k))
        op: Literal[">=", "<="] = ">=" if bool(spec.get("higher", True)) else "<="
        rules.append(
            FilterGateRule(
                metric=metric,
                op=op,
                threshold=float(spec["threshold"]),
                unit="custom",
                required=True,
                rescue_hint=f"Optimize {metric} to satisfy {op} {spec['threshold']}.",
                suggested_tool="repair_pose",
            )
        )
    if not rules:
        raise ValueError("BindCraft filter JSON contained zero active numeric thresholds.")
    return tuple(rules)


def evaluate_bindcraft_filters(
    *,
    pose: Pose | None = None,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    metrics: Mapping[str, float] | None = None,
    preset: BindCraftPresetName = "miniprotein_default",
    custom_rules: Sequence[FilterGateRule] | None = None,
    pack_separated: bool = False,
) -> BindCraftFilterReport:
    """Evaluate a complex against zero-PyRosetta BindCraft-compatible filters with glass-box diagnosis.

    Accepts either a ``Pose`` + ``interface`` (computed live via Demotic's GPU ``InterfaceAnalyzer``
    and C++17+OpenMP ``compute_clashscore``), pre-computed ``metrics`` (including optional confidence
    metrics ``plddt``, ``i_ptm``, ``i_pae``), or BOTH merged together!
    """
    if custom_rules is not None:
        rules = tuple(custom_rules)
        preset_label = "custom_bindcraft"
    else:
        if preset not in BINDCRAFT_FILTER_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}; expected one of {sorted(BINDCRAFT_FILTER_PRESETS)}."
            )
        rules = BINDCRAFT_FILTER_PRESETS[preset]
        preset_label = preset

    eval_metrics: dict[str, float] = {}
    pose_sha = "metrics_only"
    if pose is not None:
        if interface is None:
            raise ValueError("`interface` (e.g. 'E_I') is required when passing `pose`.")
        ia = InterfaceAnalyzer(
            interface,
            pack_separated=pack_separated,
            n_pack_replicates=1,
            compute_sc=True,
            compute_packstat_metric=False,
        ).analyze(pose)
        cs = compute_clashscore(pose)
        eval_metrics.update(
            {
                "dG_separated": float(ia.dG_separated),
                "sc_value": float(ia.sc_value),
                "dSASA_int": float(ia.dSASA_int),
                "n_hbonds": float(ia.interface_hbonds),
                "delta_unsat_hbonds": float(ia.delta_unsat_hbonds),
                "clashscore": float(cs.clashscore),
            }
        )
        pose_sha = hash_pose(pose)

    if metrics:
        for k, v in metrics.items():
            eval_metrics[str(k)] = float(v)

    if not eval_metrics:
        raise ValueError("Provide either (`pose` + `interface`) or `metrics`.")

    rows: list[GateEvaluationRow] = []
    failed_req: list[GateEvaluationRow] = []
    n_pass = 0
    n_miss_opt = 0
    for rule in rules:
        obs = eval_metrics.get(rule.metric)
        status, margin = rule.evaluate(obs)
        row = GateEvaluationRow(
            metric=rule.metric,
            op=rule.op,
            threshold=rule.threshold,
            observed=obs,
            margin=margin,
            status=status,
            required=rule.required,
            rescue_hint=rule.rescue_hint,
            suggested_tool=rule.suggested_tool,
        )
        rows.append(row)
        if status == "passed":
            n_pass += 1
        elif status == "failed" or rule.required:
            failed_req.append(row)
        else:
            n_miss_opt += 1

    passed = len(failed_req) == 0
    sole_blocker = failed_req[0].metric if len(failed_req) == 1 else None
    next_tool = failed_req[0].suggested_tool if failed_req else None

    # Heuristic dimensionless scaling mapping Rosetta dG & polar/steric roughness into
    # FunnelDocking.lean capture parameters (tagged input_fidelity='inspired_by' so it
    # NEVER self-reports as a formal CERTIFIED bound!).
    dg_mag = max(0.1, -eval_metrics.get("dG_separated", -10.0) / 10.0)
    roughness = max(
        0.05,
        0.1 * eval_metrics.get("delta_unsat_hbonds", 1.0)
        + 0.02 * eval_metrics.get("clashscore", 0.0),
    )
    funnel_cert = tag_certificate_input_epistemics(
        certify_docking_funnel(
            funnel_slope_tan_beta=round(dg_mag, 4),
            roughness_friction_mu=round(roughness, 4),
        ),
        input_fidelity="inspired_by",
        reason="Inputs dg_mag=-dG_separated/10 and roughness=0.1*dBUNS+0.02*clashscore are heuristic dimensionless proxies, not calibrated landscape slopes.",
    )

    summary = (
        f"BindCraft `{preset_label}`: {'PASSED' if passed else 'FAILED'} "
        f"({n_pass} passed, {len(failed_req)} failed"
        + (f", sole_blocker={sole_blocker} -> {next_tool}" if sole_blocker else "")
        + ")."
    )
    return BindCraftFilterReport(
        preset_name=preset_label,
        passed=passed,
        n_passed=n_pass,
        n_failed=len(failed_req),
        n_missing_optional=n_miss_opt,
        sole_blocker=sole_blocker,
        failed_gates=tuple(r.metric for r in failed_req),
        recommended_next_tool=next_tool,
        gates=tuple(rows),
        metrics_evaluated=eval_metrics,
        funnel_certificate=funnel_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=pose_sha if pose is not None else hash_payload(eval_metrics),
            parameters={
                "preset": preset_label,
                "n_gates": len(rules),
                "funnel_inputs_heuristic_scaling": True,
                "funnel_slope_tan_beta_heuristic": round(dg_mag, 4),
                "roughness_friction_mu_heuristic": round(roughness, 4),
            },
            device=str(pose.device) if pose is not None else "cpu",
        ),
    )
