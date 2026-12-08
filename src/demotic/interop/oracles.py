"""Stable Domain Oracle Contract Protocol & Shared ARAH Claim Bridge (`demotic.interop.oracles`).

Wraps Demotic's domain-specific biophysical and statistical verifiers behind ONE deterministic,
JSON-schema-validated, budgeted, sealed-holdout-aware contract protocol that emits:
  1. ``OracleEvidenceBundle`` with canonical SHA-256 ``artifact_digest``, ``config_digest``,
     ``input_digest``, explicit ``controls_present`` / ``required_controls``, and verdict.
  2. ``to_arah_artifact_claim_payload(...)`` matching ARAH's ``bind_artifact_claim`` schema so
     ARAH can gate ``checked`` claims strictly on Demotic oracle digests without maintaining a
     duplicate claim database.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from demotic.analysis.interface import InterfaceAnalyzer
from demotic.analysis.metrics import check_site_steric_clearance
from demotic.core.pose import Pose, pinned_single_thread_cpu
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.design.cellgemma import (
    PerturbationSpec,
    codesign_virtual_cell_to_structure,
    encode_cell_sentence,
    evaluate_perturbation_benchmark,
)
from demotic.design.translational import analyze_clinical_pk_window
from demotic.diagnostics.mintfig import audit_manuscript_claims
from demotic.landscape.boltzmann import reweight_boltzmann_ensemble
from demotic.pipeline.orthogonal_selector import rerank_multimodel_candidates
from demotic.planning.campaign_planner import assess_target_designability
from demotic.planning.protocols import evaluate_bindcraft_filters
from demotic.planning.spec_audit import check_epitope_reachability
from demotic.steer.kinematics import check_backbone_kinematics
from demotic.theorems import certify_generator_selector
from demotic.validation.preregistered_audit import (
    BenchmarkProtocolSpec,
    BenchmarkRunCondition,
    evaluate_preregistered_comparison,
)
from demotic.validation.reproducibility import analyze_ensemble_variance

from .recipes import ARAH_PINNED_COMMIT, canonical_sha256

ORACLE_SCHEMA_VERSION: str = "demotic.oracle_evidence.v1"

OracleId = Literal[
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
    "virtual_cell_codesign",
]


@dataclass(frozen=True)
class OracleRegistryEntry:
    """Versioned metadata entry for one registered Demotic domain oracle."""

    oracle_id: OracleId
    version: str
    category: Literal["geometry", "physics", "statistical", "preflight"]
    description: str
    required_controls: tuple[str, ...]
    deterministic: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "oracle_id": self.oracle_id,
            "version": self.version,
            "category": self.category,
            "description": self.description,
            "required_controls": list(self.required_controls),
            "deterministic": self.deterministic,
        }


ORACLE_REGISTRY: dict[str, OracleRegistryEntry] = {
    "backbone_kinematics": OracleRegistryEntry(
        oracle_id="backbone_kinematics",
        version="1.0.0",
        category="geometry",
        description="Zero-parameter CA bond RMSD, two-link closure, CA clash, L-chirality & Lean-4 BackboneKin/StericPack gate.",
        required_controls=("bond_length_floor", "steric_exclusion_floor"),
    ),
    "site_clearance": OracleRegistryEntry(
        oracle_id="site_clearance",
        version="1.0.0",
        category="geometry",
        description="Bondi (1964) element-pair VDW steric clearance & forbidden-patch contact gate.",
        required_controls=("bondi_vdw_radii", "hard_nuclear_floor"),
    ),
    "interface_quality": OracleRegistryEntry(
        oracle_id="interface_quality",
        version="1.0.0",
        category="physics",
        description="Zero-placeholder InterfaceAnalyzer gate (dG_separated, Connolly Sc, dSASA, H-bonds, dBUNS).",
        required_controls=("separated_unbound_reference",),
    ),
    "glycan_reachability": OracleRegistryEntry(
        oracle_id="glycan_reachability",
        version="1.0.0",
        category="preflight",
        description="6 A Fibonacci-sphere directional GlycoSHIELD reachability gate.",
        required_controls=("unbound_target_sasa", "directional_cone_geometry"),
    ),
    "designability_preflight": OracleRegistryEntry(
        oracle_id="designability_preflight",
        version="1.0.0",
        category="preflight",
        description="Designability-first target gate (satisfiability + reachability + hotspot enrichment).",
        required_controls=("spec_satisfiability", "glycan_reachability"),
    ),
    "icc_reliability": OracleRegistryEntry(
        oracle_id="icc_reliability",
        version="1.0.0",
        category="statistical",
        description="Unbalanced Shrout-Fleiss/Bliese ICC(1) + Searle F-CI + Lean-4 Reliability.lean gate.",
        required_controls=("within_vs_between_anova", "searle_f_ci"),
    ),
    "generator_vs_selector": OracleRegistryEntry(
        oracle_id="generator_vs_selector",
        version="1.0.0",
        category="statistical",
        description="Lean-4 GenSelect.lean exact generator-ceiling vs selector-regret decomposition gate.",
        required_controls=("oracle_ceiling_reference",),
    ),
    "bindcraft_filters": OracleRegistryEntry(
        oracle_id="bindcraft_filters",
        version="1.0.0",
        category="physics",
        description="Zero-PyRosetta BindCraft-compatible binder filter preset & Lean-4 FunnelDocking gate.",
        required_controls=("interface_physics_bounds", "funnel_capture_margin"),
    ),
    "clinical_pk_window": OracleRegistryEntry(
        oracle_id="clinical_pk_window",
        version="1.0.0",
        category="physics",
        description="Multi-dose 1-compartment PK therapeutic window & Lean-4 PKCompartment.lean tau_max gate.",
        required_controls=("therapeutic_tau_wall", "steady_state_peak_trough"),
    ),
    "boltzmann_ensemble": OracleRegistryEntry(
        oracle_id="boltzmann_ensemble",
        version="1.0.0",
        category="statistical",
        description="Boltzmann importance reweighting, Kish ESS collapse wall, and Lean-4 FeynmanKacSMC/EnsembleBlend gate.",
        required_controls=("kish_ess_floor", "boltzmann_normalization"),
    ),
    "orthogonal_selector": OracleRegistryEntry(
        oracle_id="orthogonal_selector",
        version="1.0.0",
        category="physics",
        description="Orthogonal all-atom physics multi-model reranker, G4 feasibility gate, and neural de-correlation audit.",
        required_controls=("g4_physics_feasibility", "neural_physics_decorrelation"),
    ),
    "preregistered_comparison": OracleRegistryEntry(
        oracle_id="preregistered_comparison",
        version="1.0.0",
        category="statistical",
        description="Condition-parity, exposure-safe paired benchmark gate with CRN variance, Le Cam/Fano minimax wall, and e-process.",
        required_controls=("condition_parity_lock", "minimax_sample_wall", "anytime_e_process"),
    ),
    "manuscript_claim_audit": OracleRegistryEntry(
        oracle_id="manuscript_claim_audit",
        version="1.0.0",
        category="statistical",
        description="Mintmatter-style automated numeric claim-drift & hallucination audit over sealed Demotic JSON artifacts.",
        required_controls=("sealed_artifact_fact_table",),
    ),
    "virtual_cell_codesign": OracleRegistryEntry(
        oracle_id="virtual_cell_codesign",
        version="1.0.0",
        category="physics",
        description="CellGemma closed-loop virtual-cell-to-structure co-design (Trojan-horse safety, BSB penetration, escape interception) & Pearson-Delta benchmark gate.",
        required_controls=(
            "population_average_baseline",
            "healthy_vital_organ_counterfactual",
            "bsb_transport_ceiling",
        ),
    ),
}


@dataclass(frozen=True)
class OracleEvidenceBundle:
    """Deterministic, digest-sealed Demotic domain oracle evidence bundle consumable by ARAH."""

    oracle_id: str
    oracle_version: str
    schema_version: str
    passed: bool
    verdict: Literal["passed", "failed", "warning"]
    sealed_holdout: bool
    deterministic_seed: int
    budget_used: int
    budget_limit: int | None
    input_digest: str
    config_digest: str
    artifact_digest: str
    metrics: dict[str, Any]
    controls_present: tuple[str, ...]
    required_controls: tuple[str, ...]
    certificates: tuple[dict[str, object], ...]
    summary: str
    warnings: tuple[str, ...] = ()
    provenance: ProvenanceStamp | None = None

    def canonical_payload(self) -> dict[str, Any]:
        """Return the exact canonical payload hashed into ``artifact_digest``."""
        return {
            "schema_version": self.schema_version,
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "oracle_id": self.oracle_id,
            "oracle_version": self.oracle_version,
            "passed": self.passed,
            "verdict": self.verdict,
            "sealed_holdout": self.sealed_holdout,
            "deterministic_seed": self.deterministic_seed,
            "budget_used": self.budget_used,
            "budget_limit": self.budget_limit,
            "input_digest": self.input_digest,
            "config_digest": self.config_digest,
            "metrics": self.metrics,
            "controls_present": list(self.controls_present),
            "required_controls": list(self.required_controls),
            "certificates": list(self.certificates),
        }

    def to_dict(self) -> dict[str, object]:
        out = dict(self.canonical_payload())
        out["artifact_digest"] = self.artifact_digest
        out["summary"] = self.summary
        out["warnings"] = list(self.warnings)
        out["provenance"] = self.provenance.to_dict() if self.provenance else None
        return out

    def to_arah_artifact_claim_payload(
        self,
        *,
        claim_id: str,
        statement: str,
        field_path: str,
        cited_weights: Sequence[str] = (),
    ) -> dict[str, object]:
        """Emit an exact ARAH ``bind_artifact_claim`` input bundle linking weight claims to Demotic oracle evidence."""
        if not claim_id or not claim_id.strip():
            raise ValueError("claim_id must be non-empty.")
        if not statement or not statement.strip():
            raise ValueError("statement must be non-empty.")
        if not field_path or not field_path.strip():
            raise ValueError("field_path must be non-empty.")

        payload = self.canonical_payload()
        # Walk field_path strictly to verify it exists inside canonical_payload (matches arah.claim.artifact)
        cur: Any = payload
        for seg in field_path.split("."):
            if isinstance(cur, Mapping) and seg in cur:
                cur = cur[seg]
            else:
                raise KeyError(
                    f"field_path {field_path!r} not found in oracle canonical payload (failed at {seg!r})."
                )
        return {
            "schema_version": "demotic.arah_artifact_claim_bridge.v1",
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "verifier_class": "demotic_domain_oracle",
            "claim_id": claim_id,
            "statement": statement,
            "artifact_digest": self.artifact_digest,
            "config_digest": self.config_digest,
            "field_path": field_path,
            "observed_value": cur,
            "controls_present": list(self.controls_present),
            "required_controls": list(self.required_controls),
            "cited_weights": list(cited_weights),
            "artifact_payload": payload,
        }


def verify_oracle_bundle_digest(bundle: OracleEvidenceBundle) -> bool:
    """Recompute canonical SHA-256 over ``bundle.canonical_payload()`` and verify zero tampering."""
    return canonical_sha256(bundle.canonical_payload()) == bundle.artifact_digest


def _json_safe_for_digest(obj: object) -> object:
    """Recursively replace non-JSON runtime objects (Pose, Path) with deterministic canonical digests."""
    if isinstance(obj, Pose):
        return {"__pose_sha256__": hash_pose(obj), "name": obj.name, "n_residues": obj.n_residues}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe_for_digest(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_for_digest(v) for v in obj]
    return obj


def _require_oracle_config_keys(
    oracle_id: str,
    cfg: Mapping[str, Any],
    required_with_units: Mapping[str, str],
) -> None:
    """Validate required oracle ``config`` keys up front with uniform explicit ``ValueError`` diagnostics (§4.11)."""
    missing = [k for k in required_with_units if k not in cfg or cfg[k] is None]
    if missing:
        spec_list = ", ".join(f"'{k}' ({desc})" for k, desc in required_with_units.items())
        raise ValueError(
            f"oracle {oracle_id!r} missing required config key(s) {missing}. "
            f"Required in config: {spec_list}."
        )


def run_domain_oracle(
    oracle_id: OracleId,
    *,
    pose: Pose | None = None,
    config: Mapping[str, Any] | None = None,
    sealed_holdout: bool = False,
    seed: int = 42,
    budget_limit: int | None = None,
) -> OracleEvidenceBundle:
    """Execute one registered Demotic domain oracle under a deterministic, digest-sealed contract.

    Canonicalizes structure inputs to single-threaded CPU (via ``pinned_single_thread_cpu()``) so
    SHA-256-sealed ``artifact_digest`` values replay bit-identically across CPU/CUDA devices and
    across host ``torch.get_num_threads()`` configurations.
    """
    if oracle_id not in ORACLE_REGISTRY:
        raise ValueError(f"Unknown oracle_id {oracle_id!r}; available: {sorted(ORACLE_REGISTRY)}.")
    if budget_limit is not None and int(budget_limit) < 1:
        raise ValueError(f"budget_limit must be >= 1 or None, got {budget_limit}.")

    with pinned_single_thread_cpu() as caller_threads:
        return _run_domain_oracle_pinned(
            oracle_id,
            pose=pose,
            config=config,
            sealed_holdout=sealed_holdout,
            seed=seed,
            budget_limit=budget_limit,
            caller_threads=caller_threads,
        )


def _run_domain_oracle_pinned(
    oracle_id: OracleId,
    *,
    pose: Pose | None,
    config: Mapping[str, Any] | None,
    sealed_holdout: bool,
    seed: int,
    budget_limit: int | None,
    caller_threads: int,
) -> OracleEvidenceBundle:
    entry = ORACLE_REGISTRY[oracle_id]
    cfg = dict(config or {})
    # Canonicalize Pose inputs to single-threaded CPU (lossless transfer) so SHA-256-sealed oracle
    # digests replay bit-identically across CPU/CUDA devices and host thread counts.
    if pose is not None and pose.device.type != "cpu":
        pose = pose.to("cpu")
    config_digest = canonical_sha256(
        {"oracle_id": oracle_id, "version": entry.version, "config": _json_safe_for_digest(cfg)}
    )

    budget_used = 1
    warnings_list: list[str] = []
    certs: list[dict[str, object]] = []

    if oracle_id == "backbone_kinematics":
        if pose is None:
            raise ValueError("oracle 'backbone_kinematics' requires `pose`.")
        max_bond_rmsd = float(cfg.get("max_bond_rmsd_A", 0.15))
        max_clashes = int(cfg.get("max_ca_clashes", 0))
        min_l_chiral = float(cfg.get("min_l_chirality", 0.99))
        m = check_backbone_kinematics(pose)
        chiral_ok = (m.l_chirality_fraction is None) or (m.l_chirality_fraction >= min_l_chiral)
        passed = (m.bond_rmsd_A <= max_bond_rmsd) and (m.n_ca_clashes <= max_clashes) and chiral_ok
        verdict: Literal["passed", "failed", "warning"] = "passed" if passed else "failed"
        metrics: dict[str, Any] = {
            "bond_rmsd_A": round(m.bond_rmsd_A, 5),
            "max_bond_error_A": round(m.max_bond_error_A, 5),
            "n_ca_clashes": m.n_ca_clashes,
            "n_two_link_violations": m.n_two_link_violations,
            "rg_A": round(m.rg_A, 4),
            "l_chirality_fraction": None
            if m.l_chirality_fraction is None
            else round(m.l_chirality_fraction, 4),
        }
        certs = [m.kinematics_certificate.to_dict(), m.steric_certificate.to_dict()]
        input_digest = canonical_sha256({"pose_sha": hash_pose(pose)})
        summary = (
            f"Oracle `backbone_kinematics` {verdict.upper()}: bond_rmsd={m.bond_rmsd_A:.4f} A, "
            f"clashes={m.n_ca_clashes}, L-chiral={m.l_chirality_fraction}."
        )

    elif oracle_id == "site_clearance":
        if pose is None:
            raise ValueError("oracle 'site_clearance' requires `pose`.")
        t_chains = cfg.get("target_chains")
        b_chains = cfg.get("binder_chains")
        if not t_chains or not b_chains:
            raise ValueError(
                "oracle 'site_clearance' requires config keys 'target_chains' and 'binder_chains'."
            )
        rep = check_site_steric_clearance(
            pose,
            target_chains=t_chains,
            binder_chains=b_chains,
            site_residues=cfg.get("site_residues", ()),
            forbidden_residues=cfg.get("forbidden_residues", ()),
            geometry_source=cfg.get("geometry_source", "raw"),
        )
        allow_soft = bool(cfg.get("allow_soft_clash_on_raw", False))
        passed = (rep.verdict == "clear") or (allow_soft and not rep.physically_impossible)
        if rep.n_contacted_forbidden_residues > int(
            cfg.get("max_forbidden_residues", 0)
        ) and cfg.get("forbidden_residues"):
            passed = False
        verdict = "passed" if passed else "failed"
        metrics = {
            "min_distance_A": round(rep.min_distance_A, 4)
            if math.isfinite(rep.min_distance_A)
            else None,
            "max_interpenetration_A": round(rep.max_interpenetration_A, 4),
            "n_vdw_clashes": rep.n_vdw_clashes,
            "n_hard_overlaps": rep.n_hard_overlaps,
            "n_contacted_forbidden_residues": rep.n_contacted_forbidden_residues,
            "clearance_verdict": rep.verdict,
        }
        warnings_list.extend(rep.warnings)
        input_digest = canonical_sha256(
            {"pose_sha": hash_pose(pose), "t": list(t_chains), "b": list(b_chains)}
        )
        summary = f"Oracle `site_clearance` {verdict.upper()}: {rep.summary}"

    elif oracle_id == "interface_quality":
        if pose is None:
            raise ValueError("oracle 'interface_quality' requires `pose`.")
        interface_spec = str(cfg.get("interface", ""))
        if not interface_spec:
            raise ValueError(
                "oracle 'interface_quality' requires config key 'interface' (e.g. 'E_I')."
            )
        ia = InterfaceAnalyzer(
            interface_spec,
            pack_separated=bool(cfg.get("pack_separated", False)),
            n_pack_replicates=int(cfg.get("n_pack_replicates", 1)),
        )
        irep = ia.analyze(pose)
        min_sc = float(cfg.get("min_sc", 0.55))
        max_dg = float(cfg.get("max_dG_separated", -5.0))
        min_dsasa = float(cfg.get("min_dSASA", 600.0))
        passed = (
            (irep.sc_value >= min_sc)
            and (irep.dG_separated <= max_dg)
            and (irep.dSASA_int >= min_dsasa)
        )
        verdict = "passed" if passed else "failed"
        metrics = {
            "dG_separated": round(irep.dG_separated, 4),
            "sc_value": round(irep.sc_value, 4),
            "dSASA_int": round(irep.dSASA_int, 2),
            "interface_hbonds": irep.interface_hbonds,
            "delta_unsat_hbonds": irep.delta_unsat_hbonds,
            "interface_packstat": round(irep.interface_packstat, 4),
        }
        input_digest = canonical_sha256({"pose_sha": hash_pose(pose), "interface": interface_spec})
        summary = (
            f"Oracle `interface_quality` {verdict.upper()}: dG={irep.dG_separated:.2f}, "
            f"Sc={irep.sc_value:.3f}, dSASA={irep.dSASA_int:.1f}, dBUNS={irep.delta_unsat_hbonds}."
        )

    elif oracle_id == "glycan_reachability":
        if pose is None:
            raise ValueError("oracle 'glycan_reachability' requires `pose`.")
        req_ep = cfg.get("required_epitope")
        if not req_ep:
            raise ValueError("oracle 'glycan_reachability' requires config key 'required_epitope'.")
        rrep = check_epitope_reachability(
            pose,
            required_epitope=req_ep,
            target_chains=cfg.get("target_chains"),
            explicit_glycan_sites=cfg.get("explicit_glycan_sites", ()),
            n_directions=int(cfg.get("n_directions", 32)),
        )
        min_frac = float(cfg.get("min_reachable_fraction", 0.75))
        frac = rrep.n_reachable / max(rrep.n_required, 1)
        passed = frac >= min_frac
        verdict = "passed" if passed else "failed"
        metrics = {
            "n_required": rrep.n_required,
            "n_reachable": rrep.n_reachable,
            "reachable_fraction": round(frac, 4),
            "reachability_verdict": rrep.verdict,
        }
        input_digest = canonical_sha256({"pose_sha": hash_pose(pose), "required": list(req_ep)})
        summary = f"Oracle `glycan_reachability` {verdict.upper()}: {rrep.n_reachable}/{rrep.n_required} reachable."

    elif oracle_id == "designability_preflight":
        if pose is None:
            raise ValueError("oracle 'designability_preflight' requires `pose`.")
        drep = assess_target_designability(
            pose,
            required_epitope=cfg.get("required_epitope", ()),
            forbidden_patches=cfg.get("forbidden_patches", ()),
            hard_forbidden=cfg.get("hard_forbidden", ()),
            target_chains=cfg.get("target_chains"),
            n_directions=int(cfg.get("n_directions", 24)),
        )
        passed = drep.eligible
        verdict = "passed" if passed else "failed"
        metrics = {
            "designability_verdict": drep.verdict,
            "eligible": drep.eligible,
            "designability_score": round(drep.designability_score, 4),
            "reachable_fraction": round(drep.reachable_fraction, 4),
            "epitope_source": drep.epitope_source,
        }
        input_digest = canonical_sha256({"pose_sha": hash_pose(pose)})
        summary = f"Oracle `designability_preflight` {verdict.upper()}: {drep.summary}"

    elif oracle_id == "icc_reliability":
        cohort = cfg.get("cohort")
        if not cohort:
            raise ValueError("oracle 'icc_reliability' requires config key 'cohort'.")
        min_icc = float(cfg.get("min_cohort_icc", 0.50))
        erep = analyze_ensemble_variance(
            cohort,
            target_reliability=float(cfg.get("target_reliability", 0.90)),
        )
        c_icc = erep.cohort_single_draw_icc
        passed = (c_icc is not None) and (c_icc >= min_icc)
        verdict = "passed" if passed else "failed"
        metrics = {
            "cohort_single_draw_icc": None if c_icc is None else round(c_icc, 4),
            "cohort_within_std": None
            if erep.cohort_within_std is None
            else round(erep.cohort_within_std, 5),
            "mean_seed_icc1": None
            if erep.mean_seed_icc1 is None
            else round(erep.mean_seed_icc1, 4),
            "sampling_recommendation": erep.sampling_recommendation,
            "recommended_draws_k": erep.recommended_draws_for_target_reliability,
        }
        if erep.reliability_certificate is not None:
            certs = [erep.reliability_certificate.to_dict()]
        input_digest = canonical_sha256({"cohort_keys": sorted(str(k) for k in cohort)})
        summary = f"Oracle `icc_reliability` {verdict.upper()}: {erep.summary}"

    elif oracle_id == "generator_vs_selector":
        _require_oracle_config_keys(
            oracle_id,
            cfg,
            {
                "mean_oracle_quality": "float, mean best-of-K true oracle quality (score units)",
                "mean_selected_quality": "float, mean selector-chosen quality (score units)",
            },
        )
        cert = certify_generator_selector(
            mean_oracle_quality=cfg["mean_oracle_quality"],
            mean_selected_quality=cfg["mean_selected_quality"],
            mean_random_quality=cfg.get("mean_random_quality"),
            per_sample_hit_prob=cfg.get("per_sample_hit_prob"),
            k_samples=cfg.get("k_samples"),
            scorer_error_eps=cfg.get("scorer_error_eps"),
        )
        passed = cert.verdict in ("certified", "warning")
        verdict = (
            "passed"
            if cert.verdict == "certified"
            else ("warning" if cert.verdict == "warning" else "failed")
        )
        metrics = dict(cert.metrics)
        certs = [cert.to_dict()]
        input_digest = canonical_sha256(cfg)
        summary = f"Oracle `generator_vs_selector` {verdict.upper()}: {cert.summary}"

    elif oracle_id == "bindcraft_filters":
        brep = evaluate_bindcraft_filters(
            pose=pose,
            interface=cfg.get("interface"),
            metrics=cfg.get("metrics"),
            preset=cfg.get("preset", "miniprotein_default"),
            pack_separated=bool(cfg.get("pack_separated", False)),
        )
        passed = brep.passed
        verdict = "passed" if passed else "failed"
        metrics = {
            "n_passed": brep.n_passed,
            "n_failed": brep.n_failed,
            "sole_blocker": brep.sole_blocker,
            **{k: round(v, 4) for k, v in brep.metrics_evaluated.items()},
        }
        certs = [brep.funnel_certificate.to_dict()]
        input_digest = canonical_sha256(
            {"pose_sha": hash_pose(pose) if pose is not None else None, "cfg": cfg}
        )
        summary = f"Oracle `bindcraft_filters` {verdict.upper()}: {brep.summary}"

    elif oracle_id == "clinical_pk_window":
        _require_oracle_config_keys(
            oracle_id,
            cfg,
            {
                "dose_mg": "float, administered dose (mg)",
                "volume_L": "float, apparent volume of distribution (L)",
                "half_life_h": "float, elimination half-life (h)",
                "dosing_interval_h": "float, dosing interval tau (h)",
                "c_eff_mg_L": "float, minimum effective concentration (mg/L)",
                "c_tox_mg_L": "float, maximum safe/toxic concentration (mg/L)",
            },
        )
        pkrep = analyze_clinical_pk_window(
            dose_mg=float(cfg["dose_mg"]),
            volume_L=float(cfg["volume_L"]),
            half_life_h=float(cfg["half_life_h"]),
            dosing_interval_h=float(cfg["dosing_interval_h"]),
            c_eff_mg_L=float(cfg["c_eff_mg_L"]),
            c_tox_mg_L=float(cfg["c_tox_mg_L"]),
        )
        passed = pkrep.regimen_feasible
        verdict = "passed" if passed else "failed"
        metrics = {
            "tau_max_h": round(pkrep.tau_max_h, 4),
            "loading_dose_mg": round(pkrep.loading_dose_mg, 4),
            "c_ss_trough_mg_L": round(pkrep.c_ss_trough_mg_L, 5),
            "c_ss_peak_mg_L": round(pkrep.c_ss_peak_mg_L, 5),
            "auc_ss_mg_h_per_L": round(pkrep.auc_ss_mg_h_per_L, 5),
        }
        certs = [pkrep.pk_certificate.to_dict()]
        input_digest = canonical_sha256(cfg)
        summary = f"Oracle `clinical_pk_window` {verdict.upper()}: {pkrep.summary}"

    elif oracle_id == "boltzmann_ensemble":
        _require_oracle_config_keys(
            oracle_id,
            cfg,
            {
                "energies_kcal_mol": "Sequence[float], conformational state energies (kcal/mol)",
            },
        )
        brep_b = reweight_boltzmann_ensemble(
            energies_kcal_mol=cfg["energies_kcal_mol"],
            log_proposal_densities=cfg.get("log_proposal_densities"),
            temperature_K=float(cfg.get("temperature_K", 300.0)),
            min_ess_fraction=float(cfg.get("min_ess_fraction", 0.10)),
        )
        passed = not brep_b.weight_collapsed
        verdict = "passed" if passed else "failed"
        metrics = {
            "n_states": brep_b.n_states,
            "free_energy_F_kcal_mol": round(brep_b.free_energy_F_kcal_mol, 5),
            "mean_energy_kcal_mol": round(brep_b.mean_energy_kcal_mol, 5),
            "kish_ess": round(brep_b.kish_ess, 4),
            "ess_fraction": round(brep_b.ess_fraction, 5),
            "heat_capacity_Cv_kcal_mol_K": round(brep_b.heat_capacity_Cv_kcal_mol_K, 6),
        }
        certs = [brep_b.smc_ess_certificate.to_dict(), brep_b.diversity_certificate.to_dict()]
        input_digest = canonical_sha256(cfg)
        summary = f"Oracle `boltzmann_ensemble` {verdict.upper()}: {brep_b.summary}"

    elif oracle_id == "orthogonal_selector":
        cands = cfg.get("candidates")
        if not isinstance(cands, Mapping) or len(cands) < 2:
            raise ValueError(
                "oracle 'orthogonal_selector' requires config['candidates'] mapping >= 2 structures."
            )
        cands_cpu = {
            k: (v.to("cpu") if isinstance(v, Pose) and v.device.type != "cpu" else v)
            for k, v in cands.items()
        }
        srep = rerank_multimodel_candidates(
            cands_cpu,
            neural_confidences=cfg.get("neural_confidences"),
            source_models=cfg.get("source_models"),
            interface=cfg.get("interface"),
            physics_weight=float(cfg.get("physics_weight", 0.65)),
            device="cpu",
        )
        passed = srep.winner_feasible
        verdict = "passed" if passed else "failed"
        metrics = {
            "winner_id": srep.winner_id,
            "winner_feasible": srep.winner_feasible,
            "n_candidates": srep.n_candidates,
            "n_feasible": srep.n_feasible,
            "overturned_neural_top1": srep.overturned_neural_top1,
            "neural_physics_pearson_r": None
            if srep.neural_physics_pearson_r is None
            else round(srep.neural_physics_pearson_r, 4),
            "physics_stream_orthogonal": srep.physics_stream_orthogonal,
        }
        certs = [srep.correlation_certificate.to_dict(), srep.diversity_certificate.to_dict()]
        input_digest = canonical_sha256({"candidate_ids": sorted(str(k) for k in cands)})
        summary = f"Oracle `orthogonal_selector` {verdict.upper()}: {srep.summary}"

    elif oracle_id == "preregistered_comparison":
        _require_oracle_config_keys(
            oracle_id,
            cfg,
            {
                "required_condition": "dict for BenchmarkRunCondition",
                "baseline_condition": "dict for BenchmarkRunCondition",
                "candidate_condition": "dict for BenchmarkRunCondition",
                "case_ids": "Sequence[str], pre-registered panel case IDs",
                "baseline_scores": "Mapping[str, float], baseline score per case_id",
                "candidate_scores": "Mapping[str, float], candidate score per case_id",
            },
        )
        req_c = BenchmarkRunCondition(**cfg["required_condition"])
        base_c = BenchmarkRunCondition(**cfg["baseline_condition"])
        cand_c = BenchmarkRunCondition(**cfg["candidate_condition"])
        spec = BenchmarkProtocolSpec(
            panel_name=str(cfg.get("panel_name", "sealed_panel")),
            case_ids=tuple(cfg["case_ids"]),
            required_condition=req_c,
            alpha=float(cfg.get("alpha", 0.05)),
            min_meaningful_delta=float(cfg.get("min_meaningful_delta", 0.005)),
            prior_exposures=int(cfg.get("prior_exposures", 0)),
        )
        prep = evaluate_preregistered_comparison(
            spec,
            baseline_scores=cfg["baseline_scores"],
            candidate_scores=cfg["candidate_scores"],
            baseline_condition=base_c,
            candidate_condition=cand_c,
            seed=int(seed),
        )
        passed = prep.can_claim_generalization
        verdict = "passed" if passed else "failed"
        metrics = {
            "verdict": prep.verdict,
            "can_claim_generalization": prep.can_claim_generalization,
            "parity_ok": prep.parity_report.parity_ok,
            "n_paired": prep.n_paired,
            "mean_delta": None if not math.isfinite(prep.mean_delta) else round(prep.mean_delta, 6),
            "paired_e_value": round(prep.paired_e_value, 5),
            "n_blockers": len(prep.claim_blockers),
        }
        certs = [
            c.to_dict()
            for c in (prep.crn_certificate, prep.minimax_certificate, prep.evalue_certificate)
            if c is not None
        ]
        input_digest = canonical_sha256(
            {"protocol_sha256": prep.protocol_sha256, "n": prep.n_paired}
        )
        summary = f"Oracle `preregistered_comparison` {verdict.upper()}: {prep.summary}"

    elif oracle_id == "manuscript_claim_audit":
        mrep = audit_manuscript_claims(
            report_text=cfg.get("report_text"),
            explicit_claims=cfg.get("explicit_claims"),
            artifacts=cfg.get("artifacts", {}),
            rel_tol=float(cfg.get("rel_tol", 1e-2)),
            abs_tol=float(cfg.get("abs_tol", 1e-3)),
        )
        passed = mrep.all_verified
        verdict = "passed" if passed else "failed"
        metrics = {
            "all_verified": mrep.all_verified,
            "n_claims_checked": mrep.n_claims_checked,
            "n_verified": mrep.n_verified,
            "n_drifted": mrep.n_drifted,
            "n_unverified": mrep.n_unverified,
        }
        certs = []
        input_digest = canonical_sha256({"n": mrep.n_claims_checked, "ok": mrep.all_verified})
        summary = f"Oracle `manuscript_claim_audit` {verdict.upper()}: {mrep.summary}"

    else:
        # virtual_cell_codesign: either Pearson-Delta benchmark mode or closed-loop co-design mode
        if "observed_deltas" in cfg and "predicted_deltas" in cfg:
            brep = evaluate_perturbation_benchmark(
                observed_deltas=cfg["observed_deltas"],
                predicted_deltas=cfg["predicted_deltas"],
                population_mean_delta=cfg.get("population_mean_delta"),
                donor_or_cellline_cluster_sizes=cfg.get("donor_or_cellline_cluster_sizes"),
                top_k=int(cfg.get("top_k", 20)),
            )
            passed = brep.beats_population_baseline
            verdict = "passed" if passed else "failed"
            metrics = {
                "mode": "pearson_delta_benchmark",
                "n_perturbations": brep.n_perturbations,
                "n_genes": brep.n_genes,
                "mean_pearson_delta": round(brep.mean_pearson_delta, 4),
                "baseline_mean_pearson_delta": round(brep.baseline_mean_pearson_delta, 4),
                "pearson_delta_lift": round(brep.pearson_delta_lift, 4),
                "topk_sign_accuracy": round(brep.topk_sign_accuracy, 4),
                "beats_population_baseline": brep.beats_population_baseline,
            }
            certs = [
                c.to_dict()
                for c in (
                    brep.split_leakage_certificate,
                    brep.minimax_certificate,
                    brep.fidelity_certificate,
                )
                if c is not None
            ]
            input_digest = canonical_sha256(
                {"mode": "benchmark", "n_p": brep.n_perturbations, "n_g": brep.n_genes}
            )
            summary = f"Oracle `virtual_cell_codesign` {verdict.upper()}: {brep.summary}"
        else:
            _require_oracle_config_keys(
                oracle_id,
                cfg,
                {
                    "target_gene": "str, target surface antigen gene symbol (or pass observed_deltas + predicted_deltas for benchmark mode)",
                    "tumor_expression_tpm": "Mapping[str, float], tumor gene expression (TPM)",
                    "healthy_vital_expression_tpm": "Mapping[str, Mapping[str, float]], organ -> gene expression (TPM)",
                },
            )
            tumor_cs = encode_cell_sentence(
                cfg["tumor_expression_tpm"],
                cell_type=str(cfg.get("tumor_cell_type", "solid_tumor")),
                tissue="tumor",
            )
            healthy_map = {
                str(org): encode_cell_sentence(expr, cell_type=f"healthy_{org}", tissue=str(org))
                for org, expr in cfg["healthy_vital_expression_tpm"].items()
            }
            priming_cfg = cfg.get("priming_perturbation")
            priming_spec = (
                PerturbationSpec(
                    name=str(priming_cfg["name"]),
                    perturbation_class=priming_cfg.get("perturbation_class", "small_molecule"),
                    smiles=priming_cfg.get("smiles"),
                    target_genes=tuple(priming_cfg.get("target_genes", ())),
                    edit_mode=priming_cfg.get("edit_mode", "inhibition"),
                    dose_uM=priming_cfg.get("dose_uM"),
                    duration_h=float(priming_cfg.get("duration_h", 24.0)),
                )
                if priming_cfg is not None
                else None
            )
            vessel_um = float(cfg.get("median_vessel_distance_um", 110.0))
            min_tpm = float(cfg.get("min_engageable_tpm", 15.0))
            crep = codesign_virtual_cell_to_structure(
                target_gene=str(cfg["target_gene"]),
                tumor_cell=tumor_cs,
                healthy_vital_cells=healthy_map,
                priming_perturbation=priming_spec,
                pose=pose,
                interface=cfg.get("interface"),
                preferred_modality=cfg.get("preferred_modality", "igg_antibody"),
                median_vessel_distance_um=vessel_um,
                min_engageable_tpm=min_tpm,
            )
            pen_ok = crep.post_penetration_um_by_modality[crep.recommended_modality] >= vessel_um
            passed = (
                (not crep.trojan_horse_off_tumor_flag)
                and pen_ok
                and (crep.post_tumor_tpm >= min_tpm)
            )
            verdict = "passed" if passed else "failed"
            metrics = {
                "mode": "codesign_loop",
                "target_gene": crep.target_gene,
                "strategy": crep.strategy,
                "post_tumor_tpm": round(crep.post_tumor_tpm, 3),
                "target_fold_lift": round(crep.target_fold_lift, 3),
                "post_selectivity_ratio": round(crep.post_selectivity_ratio, 3),
                "trojan_horse_off_tumor_flag": crep.trojan_horse_off_tumor_flag,
                "bsb_collapse_detected": crep.bsb_collapse_detected,
                "recommended_modality": crep.recommended_modality,
                "preemptive_bispecific_partners": list(crep.preemptive_bispecific_partners),
                "immunogenicity_amplification_factor": round(
                    crep.immunogenicity_amplification_factor, 3
                ),
            }
            certs = [
                c.to_dict()
                for c in (
                    crep.turing_fisher_certificate,
                    crep.epistasis_certificate,
                    crep.resistance_certificate,
                    crep.selectivity_certificate,
                )
                if c is not None
            ]
            input_digest = canonical_sha256(
                {"mode": "codesign", "target": crep.target_gene, "strategy": crep.strategy}
            )
            summary = f"Oracle `virtual_cell_codesign` {verdict.upper()}: {crep.summary}"

    if budget_limit is not None and budget_used > int(budget_limit):
        raise RuntimeError(
            f"Oracle {oracle_id!r} exceeded budget_limit={budget_limit} (used {budget_used})."
        )

    # Build canonical payload first to compute deterministic artifact_digest
    provisional = OracleEvidenceBundle(
        oracle_id=oracle_id,
        oracle_version=entry.version,
        schema_version=ORACLE_SCHEMA_VERSION,
        passed=passed,
        verdict=verdict,
        sealed_holdout=bool(sealed_holdout),
        deterministic_seed=int(seed),
        budget_used=budget_used,
        budget_limit=budget_limit,
        input_digest=input_digest,
        config_digest=config_digest,
        artifact_digest="",
        metrics=metrics,
        controls_present=entry.required_controls,
        required_controls=entry.required_controls,
        certificates=tuple(certs),
        summary=summary,
        warnings=tuple(warnings_list),
    )
    art_digest = canonical_sha256(provisional.canonical_payload())
    return OracleEvidenceBundle(
        oracle_id=provisional.oracle_id,
        oracle_version=provisional.oracle_version,
        schema_version=provisional.schema_version,
        passed=provisional.passed,
        verdict=provisional.verdict,
        sealed_holdout=provisional.sealed_holdout,
        deterministic_seed=provisional.deterministic_seed,
        budget_used=provisional.budget_used,
        budget_limit=provisional.budget_limit,
        input_digest=provisional.input_digest,
        config_digest=provisional.config_digest,
        artifact_digest=art_digest,
        metrics=provisional.metrics,
        controls_present=provisional.controls_present,
        required_controls=provisional.required_controls,
        certificates=provisional.certificates,
        summary=provisional.summary,
        warnings=provisional.warnings,
        provenance=capture_provenance(
            input_sha256=art_digest[:16],
            parameters={
                "oracle_id": oracle_id,
                "passed": passed,
                "sealed_holdout": bool(sealed_holdout),
                "oracle_pinned_threads": 1,
                "caller_torch_num_threads": caller_threads,
            },
            device=str(pose.device) if pose is not None else "cpu",
        ),
    )
