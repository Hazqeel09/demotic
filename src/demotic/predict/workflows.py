"""High-Level Decision-Changing Prediction Workflows: Monomer Collapse & Cross-Family Echo-Chamber Breaker.

1. ``fold_monomer(sequence, backend=...)`` + ``check_monomer_collapse(...)``:
   Answers *"Does the binder actually fold alone in its unbound state, or does it collapse /
   reorganize upon unbinding?"* by comparing the folded unbound monomer against the bound pose
   via Demotic's ``analyze_bound_vs_unbound`` + ``analyze_monomer_stability`` + monomer pLDDT.
2. ``predict_complex(chains, backend=...)`` + ``cross_family_verify(...)``:
   Breaks the single-family echo chamber (e.g. BoltzGen -> Boltz-2) by evaluating independent
   model families through Demotic's exact Dunbrack ipSAE v4 + pDockQ2 + ``aggregate_predictor_consensus``
   (calibrated JS divergence) and explicitly flagging single-family echo chambers!
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from demotic.analysis.confidence import (
    ConfidenceReport,
    compute_interface_confidence,
    compute_interface_confidence_batch,
)
from demotic.analysis.stability import (
    BoundVsUnboundReport,
    MonomerStabilityReport,
    analyze_bound_vs_unbound,
)
from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.utils import atomic_write_json
from demotic.predict.backends import (
    BoltzBackend,
    ChaiBackend,
    ESMFoldBackend,
    ModelFamily,
    ProtenixBackend,
    StructurePredictor,
    discover_predictors,
)
from demotic.predict.geodesic import (
    KinematicPathDisagreementReport,
    assess_kinematic_path_disagreement,
)
from demotic.theorems import TheoremCertificate
from demotic.types import DeviceLike
from demotic.validation.consensus import PredictorConsensusReport, aggregate_predictor_consensus
from demotic.validation.funnel import ScreenAndConfirmReport, screen_and_confirm
from demotic.validation.reproducibility import EnsembleVarianceReport, analyze_ensemble_variance


def _resolve_backend(
    backend: StructurePredictor | str | None,
    *,
    for_complex: bool,
) -> StructurePredictor:
    if backend is not None and not isinstance(backend, str):
        return backend
    if isinstance(backend, str):
        key = backend.strip().lower()
        if key == "protenix":
            return ProtenixBackend()
        if key == "boltz":
            return BoltzBackend()
        if key == "esmfold":
            return ESMFoldBackend()
        if key in ("chai", "chai1", "chai-1"):
            return ChaiBackend()
        raise ValueError(
            f"Unknown predictor backend {backend!r}; expected protenix, boltz, esmfold, or chai."
        )

    avail = discover_predictors()
    order = (
        ("protenix", "boltz", "chai") if for_complex else ("esmfold", "protenix", "boltz", "chai")
    )
    for key in order:
        if avail[key].available:
            return _resolve_backend(key, for_complex=for_complex)
    raise RuntimeError(
        "No local structure predictor backend found in PATH/environment "
        f"(probed: {list(order)}). Install `protenix`, `boltz`, `transformers` (ESMFold), or pass "
        "a `CallablePredictorBackend` / `DirectoryPredictorBackend`."
    )


def fold_monomer(
    sequence: str,
    *,
    backend: StructurePredictor | str | None = None,
    name: str = "monomer",
    seed: int = 42,
    device: DeviceLike = "auto",
) -> PredictedComplex:
    """Fold a single-chain binder sequence into its unbound 3D ``PredictedComplex`` (pose + pLDDT/PAE)."""
    seq_clean = "".join(c for c in sequence.strip().upper() if c.isalpha())
    if len(seq_clean) < 5:
        raise ValueError(f"fold_monomer requires sequence length >= 5, got {len(seq_clean)}.")
    pred = _resolve_backend(backend, for_complex=False)
    return pred.predict_monomer(seq_clean, name=name, seed=seed, device=device)


def predict_complex(
    chains: Mapping[str, str],
    *,
    backend: StructurePredictor | str | None = None,
    name: str = "complex",
    seed: int = 42,
    device: DeviceLike = "auto",
) -> PredictedComplex:
    """Co-fold a multi-chain complex ``{chain_id: sequence}`` into a ``PredictedComplex``."""
    if not chains:
        raise ValueError("predict_complex requires at least one chain sequence.")
    pred = _resolve_backend(backend, for_complex=True)
    return pred.predict_complex(chains, name=name, seed=seed, device=device)


@dataclass(frozen=True)
class MonomerCollapseReport:
    """Combined bound-vs-unbound collapse & autonomous monomer folding audit."""

    binder_name: str
    binder_chains: tuple[str, ...]
    predictor_name: str
    unbound_mean_plddt: float | None
    ca_rmsd_A: float
    tm_score: float
    reorganization_strain_reu: float
    monomer_stability: MonomerStabilityReport
    bound_vs_unbound: BoundVsUnboundReport
    verdict: Literal["folds_autonomously", "partial_reorganization", "induced_fit_or_collapse"]
    explanation: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "binder_name": self.binder_name,
            "binder_chains": list(self.binder_chains),
            "predictor_name": self.predictor_name,
            "unbound_mean_plddt": (
                None if self.unbound_mean_plddt is None else round(self.unbound_mean_plddt, 2)
            ),
            "ca_rmsd_A": round(self.ca_rmsd_A, 3),
            "tm_score": round(self.tm_score, 4),
            "reorganization_strain_reu": round(self.reorganization_strain_reu, 3),
            "verdict": self.verdict,
            "explanation": self.explanation,
            "monomer_stability": self.monomer_stability.to_dict(),
            "bound_vs_unbound": self.bound_vs_unbound.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def check_monomer_collapse(
    bound_pose: Pose | PredictedComplex,
    binder_chains: str | Sequence[str],
    *,
    backend: StructurePredictor | str | None = None,
    unbound_prediction: Pose | PredictedComplex | None = None,
    min_plddt: float = 75.0,
    max_rmsd_A: float = 2.0,
    seed: int = 42,
) -> MonomerCollapseReport:
    """Answer 'does the binder fold alone without collapsing?' by comparing bound vs unbound states."""
    b_pose = bound_pose.pose if isinstance(bound_pose, PredictedComplex) else bound_pose
    b_chains = (binder_chains,) if isinstance(binder_chains, str) else tuple(binder_chains)

    u_plddt_arr: Sequence[float] | None = None
    if unbound_prediction is not None:
        if isinstance(unbound_prediction, PredictedComplex):
            u_pose = unbound_prediction.pose
            if unbound_prediction.plddt is not None and len(unbound_prediction.plddt) > 0:
                p_arr = np.asarray(unbound_prediction.plddt, dtype=np.float64)
                scale = (
                    100.0 if float(np.max(p_arr)) <= 1.0 and float(np.min(p_arr)) >= 0.0 else 1.0
                )
                u_plddt = float(np.mean(p_arr * scale))
                u_plddt_arr = (p_arr * scale).tolist()
            else:
                u_plddt = None
            pred_name = str(unbound_prediction.source)
        else:
            u_pose = unbound_prediction
            u_plddt = None
            pred_name = "provided_unbound_pose"
    else:
        if len(b_chains) == 1:
            u_pred = fold_monomer(
                b_pose.sequence(b_chains[0]),
                backend=backend,
                name=f"{b_pose.name}_unbound",
                seed=seed,
                device=b_pose.device,
            )
        else:
            u_pred = predict_complex(
                {ch: b_pose.sequence(ch) for ch in b_chains},
                backend=backend,
                name=f"{b_pose.name}_unbound",
                seed=seed,
                device=b_pose.device,
            )
        u_pose = u_pred.pose
        if u_pred.plddt is not None and len(u_pred.plddt) > 0:
            p_arr = np.asarray(u_pred.plddt, dtype=np.float64)
            scale = 100.0 if float(np.max(p_arr)) <= 1.0 and float(np.min(p_arr)) >= 0.0 else 1.0
            u_plddt = float(np.mean(p_arr * scale))
            u_plddt_arr = (p_arr * scale).tolist()
        else:
            u_plddt = None
        pred_name = str(u_pred.source)

    bvu = analyze_bound_vs_unbound(
        b_pose,
        u_pose,
        binder_chains=list(b_chains),
        monomer_plddt=u_plddt_arr,
    )
    mono = bvu.monomer_stability

    plddt_ok = u_plddt is None or u_plddt >= float(min_plddt)
    if (
        bvu.ca_rmsd_A <= float(max_rmsd_A)
        and bvu.tm_score >= 0.75
        and plddt_ok
        and mono.verdict != "unstable_or_misfolded"
    ):
        verdict: Literal[
            "folds_autonomously", "partial_reorganization", "induced_fit_or_collapse"
        ] = "folds_autonomously"
        expl = (
            f"Binder folds autonomously in unbound state (CA-RMSD={bvu.ca_rmsd_A:.2f} A, "
            f"TM={bvu.tm_score:.3f}, strain={bvu.reorganization_strain.value:+.2f} REU"
            + (f", unbound pLDDT={u_plddt:.1f}" if u_plddt is not None else "")
            + ")."
        )
    elif bvu.ca_rmsd_A <= 3.5 and bvu.tm_score >= 0.55 and (u_plddt is None or u_plddt >= 60.0):
        verdict = "partial_reorganization"
        expl = (
            f"Moderate unbound reorganization (CA-RMSD={bvu.ca_rmsd_A:.2f} A, TM={bvu.tm_score:.3f}); "
            "binding incurs entropic/conformational pre-organization penalty."
        )
    else:
        verdict = "induced_fit_or_collapse"
        expl = (
            f"Monomer collapse / high induced-fit risk (CA-RMSD={bvu.ca_rmsd_A:.2f} A, TM={bvu.tm_score:.3f}"
            + (f", unbound pLDDT={u_plddt:.1f}" if u_plddt is not None else "")
            + "): binder is unlikely to adopt the bound fold independently."
        )

    prov = capture_provenance(
        input_sha256=hash_pose(b_pose),
        parameters={"binder_chains": list(b_chains), "predictor": pred_name, "verdict": verdict},
        device=str(b_pose.device),
    )
    return MonomerCollapseReport(
        binder_name=b_pose.name,
        binder_chains=b_chains,
        predictor_name=pred_name,
        unbound_mean_plddt=u_plddt,
        ca_rmsd_A=bvu.ca_rmsd_A,
        tm_score=bvu.tm_score,
        reorganization_strain_reu=bvu.reorganization_strain.value,
        monomer_stability=mono,
        bound_vs_unbound=bvu,
        verdict=verdict,
        explanation=expl,
        provenance=prov,
    )


@dataclass(frozen=True)
class FamilyPredictionEval:
    """Interface confidence evaluation from one predictor family."""

    predictor_name: str
    family: ModelFamily
    ipsae_min: float | None
    pdockq2: float | None
    iptm: float | None
    regime: str | None
    passes_threshold: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "predictor_name": self.predictor_name,
            "family": self.family,
            "ipsae_min": None if self.ipsae_min is None else round(self.ipsae_min, 4),
            "pdockq2": None if self.pdockq2 is None else round(self.pdockq2, 4),
            "iptm": None if self.iptm is None else round(self.iptm, 4),
            "regime": self.regime,
            "passes_threshold": self.passes_threshold,
        }


@dataclass(frozen=True)
class CrossFamilyVerificationReport:
    """Multi-family co-folding verification report breaking single-predictor echo chambers."""

    design_name: str
    interface: str
    n_predictors: int
    n_distinct_families: int
    distinct_families: tuple[str, ...]
    echo_chamber_warning: bool
    evaluations: tuple[FamilyPredictionEval, ...]
    consensus: PredictorConsensusReport | None
    verdict: Literal[
        "cross_family_confirmed", "cross_family_disagreement", "echo_chamber_only", "rejected"
    ]
    warnings: tuple[str, ...] = ()
    path_disagreement: KinematicPathDisagreementReport | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "design_name": self.design_name,
            "interface": self.interface,
            "n_predictors": self.n_predictors,
            "n_distinct_families": self.n_distinct_families,
            "distinct_families": list(self.distinct_families),
            "echo_chamber_warning": self.echo_chamber_warning,
            "verdict": self.verdict,
            "warnings": list(self.warnings),
            "evaluations": [e.to_dict() for e in self.evaluations],
            "consensus": self.consensus.to_dict() if self.consensus is not None else None,
            "path_disagreement": (
                self.path_disagreement.to_dict() if self.path_disagreement is not None else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class ComplexEnsemblePredictionReport:
    """Multi-seed ensemble co-folding summary with exact per-draw arrays & median/IQR statistics."""

    name: str
    predictor_name: str
    family: ModelFamily
    seeds: tuple[int, ...]
    interface: str | None
    predictions: tuple[PredictedComplex, ...]
    ipsae_min_draws: tuple[float, ...]
    pdockq2_draws: tuple[float, ...]
    iptm_draws: tuple[float, ...]
    median_ipsae_min: float | None
    iqr_ipsae_min: float | None
    median_pdockq2: float | None
    median_iptm: float | None
    best_draw_index: int
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "predictor_name": self.predictor_name,
            "family": self.family,
            "n_draws": len(self.predictions),
            "seeds": list(self.seeds),
            "interface": self.interface,
            "ipsae_min_draws": [round(x, 4) for x in self.ipsae_min_draws],
            "pdockq2_draws": [round(x, 4) for x in self.pdockq2_draws],
            "iptm_draws": [round(x, 4) for x in self.iptm_draws],
            "median_ipsae_min": None
            if self.median_ipsae_min is None
            else round(self.median_ipsae_min, 4),
            "iqr_ipsae_min": None if self.iqr_ipsae_min is None else round(self.iqr_ipsae_min, 4),
            "median_pdockq2": None
            if self.median_pdockq2 is None
            else round(self.median_pdockq2, 4),
            "median_iptm": None if self.median_iptm is None else round(self.median_iptm, 4),
            "best_draw_index": self.best_draw_index,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def predict_complex_ensemble(
    chains: Mapping[str, str],
    *,
    backend: StructurePredictor | str | None = None,
    seeds: Sequence[int] = (42, 43, 44),
    interface: str | None = None,
    name: str = "complex",
    device: DeviceLike = "auto",
) -> ComplexEnsemblePredictionReport:
    """Run multi-seed complex co-folding and compute exact draw distributions (anti-Winner's-Curse)."""
    if not chains:
        raise ValueError("predict_complex_ensemble requires at least one chain sequence.")
    seed_tup = tuple(int(s) for s in seeds)
    if not seed_tup:
        raise ValueError("predict_complex_ensemble requires at least one seed.")
    pred = _resolve_backend(backend, for_complex=True)

    pcs: list[PredictedComplex] = []
    ipsae_indexed: list[tuple[int, float]] = []
    pdq2_vals: list[float] = []
    iptm_indexed: list[tuple[int, float]] = []

    for idx_s, s in enumerate(seed_tup):
        pc = pred.predict_complex(chains, name=f"{name}_s{s}", seed=s, device=device)
        pcs.append(pc)
        if interface is not None and pc.pae is not None and pc.plddt is not None:
            conf = compute_interface_confidence(pc.pose, pc.pae, pc.plddt, interface)
            if np.isfinite(conf.ipsae_min):
                ipsae_indexed.append((idx_s, float(conf.ipsae_min)))
            if conf.pdockq2 is not None and np.isfinite(conf.pdockq2):
                pdq2_vals.append(float(conf.pdockq2))
        if pc.iptm is not None and np.isfinite(float(pc.iptm)):
            iptm_indexed.append((idx_s, float(pc.iptm)))

    ipsae_vals = [v for _i, v in ipsae_indexed]
    iptm_vals = [v for _i, v in iptm_indexed]

    med_ipsae = float(np.median(ipsae_vals)) if ipsae_vals else None
    iqr_ipsae = (
        float(np.quantile(ipsae_vals, 0.75) - np.quantile(ipsae_vals, 0.25))
        if len(ipsae_vals) >= 2
        else (0.0 if len(ipsae_vals) == 1 else None)
    )
    med_pdq2 = float(np.median(pdq2_vals)) if pdq2_vals else None
    med_iptm = float(np.median(iptm_vals)) if iptm_vals else None
    if ipsae_indexed:
        best_idx = max(ipsae_indexed, key=lambda pair: pair[1])[0]
    elif iptm_indexed:
        best_idx = max(iptm_indexed, key=lambda pair: pair[1])[0]
    else:
        best_idx = 0

    prov = capture_provenance(
        input_sha256=hash_payload(
            {"chains": dict(chains), "seeds": list(seed_tup), "predictor": pred.name}
        ),
        parameters={
            "predictor": pred.name,
            "family": pred.family,
            "n_draws": len(seed_tup),
            "interface": interface,
        },
        device=str(device),
    )
    return ComplexEnsemblePredictionReport(
        name=name,
        predictor_name=pred.name,
        family=pred.family,
        seeds=seed_tup,
        interface=interface,
        predictions=tuple(pcs),
        ipsae_min_draws=tuple(ipsae_vals),
        pdockq2_draws=tuple(pdq2_vals),
        iptm_draws=tuple(iptm_vals),
        median_ipsae_min=med_ipsae,
        iqr_ipsae_min=iqr_ipsae,
        median_pdockq2=med_pdq2,
        median_iptm=med_iptm,
        best_draw_index=best_idx,
        provenance=prov,
    )


def cross_family_verify(
    interface: str,
    *,
    chains: Mapping[str, str] | None = None,
    backends: Sequence[StructurePredictor] | None = None,
    predictions: Sequence[tuple[str, ModelFamily, PredictedComplex]] | None = None,
    ipsae_threshold: float = 0.61,
    design_name: str = "complex",
    seed: int = 42,
    seeds: Sequence[int] | None = None,
    device: DeviceLike = "auto",
    check_path_feasibility: bool = False,
) -> CrossFamilyVerificationReport:
    """Verify a binder–target complex across independent predictor families to break echo chambers.

    Accepts either live ``backends`` + ``chains`` (single ``seed`` or multi-draw ``seeds``) OR
    pre-computed ``predictions`` ``[(predictor_name, family, PredictedComplex), ...]``. Computes
    Dunbrack ipSAE v4 + pDockQ2 on every family and aggregates them via
    ``aggregate_predictor_consensus`` with explicit ``predictor_families`` lineage tracking.
    Explicitly flags ``echo_chamber_warning=True`` whenever fewer than 2 distinct model families
    are evaluated!
    """
    bundles: list[tuple[str, ModelFamily, PredictedComplex]] = []
    if predictions is not None:
        bundles.extend(predictions)

    evals: list[FamilyPredictionEval] = []
    probs_by_pred: dict[str, float] = {}
    fam_by_pred: dict[str, str] = {}
    seen_pred_names: set[str] = set()

    def _register_pred_name(pname: str) -> str:
        if pname in seen_pred_names:
            raise ValueError(
                f"Duplicate predictor name {pname!r} in cross_family_verify; pass distinct predictor names "
                "so consensus never silently overwrites a second family."
            )
        seen_pred_names.add(pname)
        return pname

    if backends is not None:
        if not chains:
            raise ValueError("`chains` must be provided when running live `backends`.")
        run_seeds = tuple(int(s) for s in seeds) if seeds is not None else (int(seed),)
        if len(run_seeds) == 1:
            for b in backends:
                pc = b.predict_complex(
                    chains, name=f"{design_name}_{b.name}", seed=run_seeds[0], device=device
                )
                bundles.append((b.name, b.family, pc))
        else:
            for b in backends:
                pname = _register_pred_name(b.name)
                ens = predict_complex_ensemble(
                    chains,
                    backend=b,
                    seeds=run_seeds,
                    interface=interface,
                    name=f"{design_name}_{pname}",
                    device=device,
                )
                ipsae_v = ens.median_ipsae_min
                pdq2_v = ens.median_pdockq2
                iptm_v = ens.median_iptm
                if ipsae_v is not None:
                    passes = ipsae_v >= float(ipsae_threshold)
                    probs_by_pred[pname] = float(np.clip(ipsae_v, 0.01, 0.99))
                else:
                    passes = bool(
                        iptm_v is not None
                        and np.isfinite(iptm_v)
                        and iptm_v >= float(ipsae_threshold)
                    )
                    if iptm_v is not None and np.isfinite(iptm_v):
                        probs_by_pred[pname] = float(np.clip(iptm_v, 0.01, 0.99))
                fam_by_pred[pname] = b.family
                evals.append(
                    FamilyPredictionEval(
                        predictor_name=pname,
                        family=b.family,
                        ipsae_min=ipsae_v,
                        pdockq2=pdq2_v,
                        iptm=iptm_v,
                        regime=f"median_of_{len(run_seeds)}_draws",
                        passes_threshold=passes,
                    )
                )

    if not bundles and not evals:
        raise ValueError(
            "cross_family_verify requires at least one backend or pre-computed prediction."
        )

    for pname_raw, fam, pc in bundles:
        pname = _register_pred_name(pname_raw)
        conf: ConfidenceReport | None = None
        if pc.pae is not None and pc.plddt is not None:
            conf = compute_interface_confidence(pc.pose, pc.pae, pc.plddt, interface)
            ipsae_val = float(conf.ipsae_min)
            ipsae_v_s: float | None = ipsae_val
            pdq2_v_s: float | None = None if conf.pdockq2 is None else float(conf.pdockq2)
            regime: str | None = conf.regime
            passes_s = ipsae_val >= float(ipsae_threshold)
            probs_by_pred[pname] = float(np.clip(ipsae_val, 0.01, 0.99))
        else:
            ipsae_v_s = None
            pdq2_v_s = None
            regime = None
            iptm_val = float(pc.iptm) if pc.iptm is not None else float("nan")
            valid_iptm = pc.iptm is not None and bool(np.isfinite(iptm_val))
            passes_s = bool(valid_iptm and iptm_val >= float(ipsae_threshold))
            if valid_iptm:
                probs_by_pred[pname] = float(np.clip(iptm_val, 0.01, 0.99))
        fam_by_pred[pname] = fam

        evals.append(
            FamilyPredictionEval(
                predictor_name=pname,
                family=fam,
                ipsae_min=ipsae_v_s,
                pdockq2=pdq2_v_s,
                iptm=pc.iptm,
                regime=regime,
                passes_threshold=passes_s,
            )
        )

    families = tuple(dict.fromkeys(e.family for e in evals))
    echo_warn = len(families) < 2
    consensus: PredictorConsensusReport | None = (
        aggregate_predictor_consensus(
            probs_by_pred,
            design_name=design_name,
            predictor_families={k: fam_by_pred[k] for k in probs_by_pred if k in fam_by_pred},
        )
        if len(probs_by_pred) >= 2
        else None
    )

    warnings: list[str] = []
    if echo_warn:
        warnings.append(
            f"Single-family echo-chamber warning: only {len(families)} model family ({families}) evaluated. "
            "Add an independent family (e.g. Protenix + Boltz) before trusting co-fold confidence."
        )
    if consensus is not None and consensus.disagreement_flag:
        # js_divergence is None whenever per-family score distributions are unavailable (one score
        # per predictor); formatting it directly crashed the whole verification exactly in the
        # disagreement case the warning exists to report.
        js = consensus.js_divergence
        js_text = f"{js:.3f}" if isinstance(js, (int, float)) else "n/a"
        warnings.append(
            f"Cross-family disagreement detected (JS={js_text}): "
            "predictions diverge across independent structure predictors."
        )

    path_rep: KinematicPathDisagreementReport | None = None
    if check_path_feasibility and len(bundles) >= 2:
        p0, p1 = bundles[0][2].pose, bundles[1][2].pose
        if p0.n_residues == p1.n_residues:
            path_rep = assess_kinematic_path_disagreement(p0, p1)
            if path_rep.verdict == "topologically_incompatible":
                warnings.append(
                    f"MS-34 topological incompatibility between {bundles[0][0]} and {bundles[1][0]}: "
                    f"{path_rep.summary}"
                )
            elif path_rep.verdict == "strained_transition":
                warnings.append(
                    f"MS-34 strained conformational barrier between {bundles[0][0]} and {bundles[1][0]}: "
                    f"{path_rep.summary}"
                )

    all_pass = all(e.passes_threshold for e in evals)
    any_pass = any(e.passes_threshold for e in evals)
    if not any_pass:
        verdict: Literal[
            "cross_family_confirmed", "cross_family_disagreement", "echo_chamber_only", "rejected"
        ] = "rejected"
    elif echo_warn:
        verdict = "echo_chamber_only"
    elif path_rep is not None and path_rep.verdict == "topologically_incompatible":
        verdict = "cross_family_disagreement"
    elif all_pass and (consensus is None or not consensus.disagreement_flag):
        verdict = "cross_family_confirmed"
    else:
        verdict = "cross_family_disagreement"

    prov = capture_provenance(
        input_sha256=hash_payload([(e.predictor_name, e.family, e.ipsae_min) for e in evals]),
        parameters={
            "interface": interface,
            "n_families": len(families),
            "verdict": verdict,
            "check_path_feasibility": check_path_feasibility,
        },
        device="cpu",
    )
    return CrossFamilyVerificationReport(
        design_name=design_name,
        interface=interface,
        n_predictors=len(evals),
        n_distinct_families=len(families),
        distinct_families=families,
        echo_chamber_warning=echo_warn,
        evaluations=tuple(evals),
        consensus=consensus,
        verdict=verdict,
        warnings=tuple(warnings),
        path_disagreement=path_rep,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# Two-Stage Confirmation: Subset Selection, Manifest Export & Subset Co-Folding
# ---------------------------------------------------------------------------

SubsetSelectionMode = Literal["provisional_and_borderline", "top_k", "explicit_subset"]
ConfirmationScoreMetric = Literal["ipsae_min", "ipsae_max", "pdockq2", "ilis", "iptm"]


@dataclass(frozen=True)
class SubsetCandidateSpec:
    """Single Stage-1 candidate eligible for targeted Stage-2 subset confirmation folding."""

    candidate_id: str
    chains: dict[str, str]
    interface: str
    stage1_draws: tuple[float, ...] = ()
    stage1_seeds: tuple[int, ...] = ()
    target_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "chains": dict(self.chains),
            "interface": self.interface,
            "stage1_draws": [round(float(x), 4) for x in self.stage1_draws],
            "stage1_seeds": [int(s) for s in self.stage1_seeds],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SelectedSubsetItem:
    """One candidate selected for Stage-2 confirmation folding with disjoint seed allocation."""

    candidate_id: str
    target_id: str | None
    chains: dict[str, str]
    interface: str
    stage1_draws: tuple[float, ...]
    stage1_mean: float | None
    stage1_status: str
    additional_draws_needed: int
    stage2_seeds: tuple[int, ...]
    selection_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "chains": dict(self.chains),
            "interface": self.interface,
            "stage1_draws": [round(x, 4) for x in self.stage1_draws],
            "stage1_mean": None if self.stage1_mean is None else round(self.stage1_mean, 4),
            "stage1_status": self.stage1_status,
            "additional_draws_needed": self.additional_draws_needed,
            "stage2_seeds": list(self.stage2_seeds),
            "selection_reason": self.selection_reason,
        }


@dataclass(frozen=True)
class SubsetConfirmationPlan:
    """Portable, Winner's-Curse-audited Stage-2 confirmation subset plan & external-runner manifest."""

    selection_mode: SubsetSelectionMode
    target_threshold: float
    screening_threshold: float
    sigma_w: float
    sigma_w_source: Literal["provided", "estimated_from_stage1"]
    target_total_draws: int
    higher_is_better: bool
    n_total_candidates: int
    n_selected: int
    n_skipped: int
    selected: tuple[SelectedSubsetItem, ...]
    skipped_ids: tuple[str, ...]
    estimated_stage2_evaluations: int
    full_cohort_evaluations: int
    compute_saved_pct: float
    stage1_screen: ScreenAndConfirmReport
    fwer_certificate: TheoremCertificate | None
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_manifest_dict(self) -> dict[str, object]:
        """Emit a compact JSON manifest consumable by external runners (Boltz-2, Chai-1, Protenix, prep-ortho)."""
        return {
            "schema_version": "demotic.subset_confirmation_manifest.v1",
            "selection_mode": self.selection_mode,
            "target_threshold": round(self.target_threshold, 4),
            "screening_threshold": round(self.screening_threshold, 4),
            "sigma_w": round(self.sigma_w, 5),
            "target_total_draws": self.target_total_draws,
            "n_total_candidates": self.n_total_candidates,
            "n_selected": self.n_selected,
            "selected_ids": [item.candidate_id for item in self.selected],
            "skipped_ids": list(self.skipped_ids),
            "estimated_stage2_evaluations": self.estimated_stage2_evaluations,
            "compute_saved_pct": round(self.compute_saved_pct, 2),
            "jobs": [
                {
                    "candidate_id": item.candidate_id,
                    "target_id": item.target_id,
                    "chains": dict(item.chains),
                    "interface": item.interface,
                    "stage1_n_draws": len(item.stage1_draws),
                    "additional_draws_needed": item.additional_draws_needed,
                    "stage2_seeds": list(item.stage2_seeds),
                    "selection_reason": item.selection_reason,
                }
                for item in self.selected
            ],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def write_manifest(self, path: str | Path) -> Path:
        """Atomically write the Stage-2 subset manifest JSON for external folding pipelines."""
        out = Path(path)
        atomic_write_json(out, self.to_manifest_dict())
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "selection_mode": self.selection_mode,
            "target_threshold": round(self.target_threshold, 4),
            "screening_threshold": round(self.screening_threshold, 4),
            "sigma_w": round(self.sigma_w, 5),
            "sigma_w_source": self.sigma_w_source,
            "target_total_draws": self.target_total_draws,
            "higher_is_better": self.higher_is_better,
            "n_total_candidates": self.n_total_candidates,
            "n_selected": self.n_selected,
            "n_skipped": self.n_skipped,
            "selected_ids": [item.candidate_id for item in self.selected],
            "selected": [item.to_dict() for item in self.selected],
            "skipped_ids": list(self.skipped_ids),
            "estimated_stage2_evaluations": self.estimated_stage2_evaluations,
            "full_cohort_evaluations": self.full_cohort_evaluations,
            "compute_saved_pct": round(self.compute_saved_pct, 2),
            "stage1_screen": self.stage1_screen.to_dict(),
            "fwer_certificate": (
                self.fwer_certificate.to_dict()
                if self.fwer_certificate is not None and hasattr(self.fwer_certificate, "to_dict")
                else None
            ),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Two-Stage Confirmation Subset Plan (`{self.selection_mode}`)",
            "",
            f"- **Selected:** `{self.n_selected}/{self.n_total_candidates}` candidate(s) "
            f"(`{self.estimated_stage2_evaluations}` Stage-2 evals vs `{self.full_cohort_evaluations}` full-cohort = "
            f"**{self.compute_saved_pct:.1f}% compute saved**)",
            f"- **Gate:** threshold `{self.target_threshold:.3f}` | screening gate `{self.screening_threshold:.3f}` "
            f"| `sigma_w = {self.sigma_w:.4f}` ({self.sigma_w_source}) | target total draws `{self.target_total_draws}`",
            "",
            "| Candidate | Target | Stage-1 Mean (n) | Status | +Draws | Seeds | Reason |",
            "| :--- | :--- | ---: | :--- | ---: | :--- | :--- |",
        ]
        for item in self.selected[:30]:
            m_str = "n/a" if item.stage1_mean is None else f"{item.stage1_mean:.3f}"
            lines.append(
                f"| `{item.candidate_id}` | `{item.target_id or '-'}` | {m_str} ({len(item.stage1_draws)}) | "
                f"`{item.stage1_status}` | +{item.additional_draws_needed} | {list(item.stage2_seeds[:6])} | "
                f"{item.selection_reason} |"
            )
        return "\n".join(lines)


def _allocate_disjoint_seeds(
    existing_seeds: Sequence[int], count: int, start_seed: int
) -> tuple[int, ...]:
    used = {int(s) for s in existing_seeds}
    out: list[int] = []
    cur = int(start_seed)
    while len(out) < count:
        if cur not in used:
            out.append(cur)
            used.add(cur)
        cur += 1
    return tuple(out)


def select_confirmation_subset(
    candidates: Sequence[SubsetCandidateSpec],
    *,
    target_threshold: float,
    sigma_w: float | None = None,
    stage2_total_draws: int = 8,
    selection_mode: SubsetSelectionMode = "provisional_and_borderline",
    include_ids: Sequence[str] = (),
    exclude_ids: Sequence[str] = (),
    max_candidates: int | None = None,
    max_per_target: int | None = None,
    top_k: int | None = None,
    higher_is_better: bool = True,
    screen_z_margin: float = 1.645,
    alpha: float = 0.05,
    base_seed: int = 1000,
    fwer_margin: float | None = None,
) -> SubsetConfirmationPlan:
    """Select the exact Stage-2 confirmation subset, allocate disjoint seeds, and emit a portable manifest.

    Solves the two-stage confirmation subset problem cleanly for both Demotic backends and external
    co-folding pipelines (Boltz-2 / Chai-1 / Protenix / ``prep-ortho``):
      - ``"provisional_and_borderline"``: selects all candidates clearing the noise-tolerant Winner's-Curse
        screening gate who have fewer than ``stage2_total_draws`` draws (never confirming 1-draw passes).
      - ``"top_k"``: selects the top-``k`` candidates by Stage-1 mean (optionally stratified by ``max_per_target``).
      - ``"explicit_subset"``: folds ONLY the explicitly chosen ``include_ids`` (failing loud on unknown IDs).
    """
    if not candidates:
        raise ValueError("select_confirmation_subset requires at least one candidate.")
    if int(stage2_total_draws) < 2:
        raise ValueError(f"stage2_total_draws must be >= 2; got {stage2_total_draws}.")
    if selection_mode not in {"provisional_and_borderline", "top_k", "explicit_subset"}:
        raise ValueError(
            "selection_mode must be 'provisional_and_borderline', 'top_k', or 'explicit_subset'; "
            f"got {selection_mode!r}."
        )
    if max_candidates is not None and int(max_candidates) < 1:
        raise ValueError(f"max_candidates must be >= 1 or None; got {max_candidates}.")
    if max_per_target is not None and int(max_per_target) < 1:
        raise ValueError(f"max_per_target must be >= 1 or None; got {max_per_target}.")
    if top_k is not None and int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1 or None; got {top_k}.")

    by_id: dict[str, SubsetCandidateSpec] = {}
    for c in candidates:
        if c.candidate_id in by_id:
            raise ValueError(f"Duplicate candidate_id {c.candidate_id!r} in candidates.")
        if not c.chains:
            raise ValueError(f"Candidate {c.candidate_id!r} must specify non-empty `chains`.")
        by_id[c.candidate_id] = c

    inc_set = set(str(x) for x in include_ids)
    exc_set = set(str(x) for x in exclude_ids)
    unknown_inc = sorted(inc_set - set(by_id))
    if unknown_inc:
        raise ValueError(
            f"include_ids {unknown_inc} not found in candidates (available: {sorted(by_id)[:10]})."
        )
    unknown_exc = sorted(exc_set - set(by_id))
    if unknown_exc:
        raise ValueError(f"exclude_ids {unknown_exc} not found in candidates.")
    if inc_set & exc_set:
        raise ValueError(
            f"Candidate(s) {sorted(inc_set & exc_set)} cannot appear in both include_ids and exclude_ids."
        )
    if selection_mode == "explicit_subset" and not inc_set:
        raise ValueError("selection_mode='explicit_subset' requires non-empty `include_ids`.")

    # Estimate sigma_w from Stage-1 multi-draw replicates if omitted
    if sigma_w is not None:
        sw = float(sigma_w)
        if not math.isfinite(sw) or sw < 0.0:
            raise ValueError(f"sigma_w must be finite and >= 0; got {sigma_w}.")
        sw_source: Literal["provided", "estimated_from_stage1"] = "provided"
    else:
        multi = {
            c.candidate_id: list(c.stage1_draws) for c in candidates if len(c.stage1_draws) >= 2
        }
        if len(multi) < 2:
            raise ValueError(
                "sigma_w was omitted and fewer than 2 candidates have >= 2 Stage-1 draws; "
                "pass explicit `sigma_w`."
            )
        ev = analyze_ensemble_variance(multi, higher_is_better=higher_is_better, alpha=alpha)
        if ev.cohort_within_std is None or not math.isfinite(ev.cohort_within_std):
            raise ValueError(
                "Could not estimate finite sigma_w from Stage-1 draws; pass explicit `sigma_w`."
            )
        sw = float(ev.cohort_within_std)
        sw_source = "estimated_from_stage1"

    # Run Winner's-Curse Stage-1 screen across all candidates that have draws
    cohort_draws: dict[str, list[float]] = {
        c.candidate_id: [float(x) for x in c.stage1_draws if math.isfinite(float(x))]
        for c in candidates
    }
    stage1_rep = screen_and_confirm(
        cohort_draws,
        sigma_w=sw,
        target_threshold=float(target_threshold),
        min_confirm_draws=int(stage2_total_draws),
        higher_is_better=higher_is_better,
        alpha=alpha,
        screen_z_margin=screen_z_margin,
        fwer_margin=fwer_margin,
    )
    cand_conf_by_id = {cc.candidate_id: cc for cc in stage1_rep.candidates}

    sign = 1.0 if higher_is_better else -1.0
    scr_thr = stage1_rep.screening_threshold

    def _sort_key(cid: str) -> tuple[int, float, str]:
        cc = cand_conf_by_id[cid]
        is_inc = 0 if cid in inc_set else 1
        m = cc.mean_score
        val = (-sign * m) if m is not None else float("inf")
        return (is_inc, val, cid)

    ordered_ids = sorted(
        [c.candidate_id for c in candidates if c.candidate_id not in exc_set], key=_sort_key
    )

    selected_items: list[SelectedSubsetItem] = []
    per_target_counts: dict[str, int] = {}
    eff_top_k = (
        int(top_k)
        if top_k is not None
        else (int(max_candidates) if max_candidates is not None else len(ordered_ids))
    )

    for idx_ord, cid in enumerate(ordered_ids):
        spec = by_id[cid]
        cc = cand_conf_by_id[cid]
        add_needed = max(0, int(stage2_total_draws) - len(spec.stage1_draws))

        should_pick = False
        reason = ""
        if cid in inc_set:
            should_pick = True
            reason = "explicitly included in chosen subset"
            if add_needed == 0 and selection_mode == "explicit_subset":
                # Even if already at stage2_total_draws, allow explicit subset tracking with 0 new draws
                reason = "explicitly included (already at target_total_draws)"
        elif selection_mode == "explicit_subset":
            should_pick = False
        elif selection_mode == "top_k":
            if len(selected_items) < eff_top_k and add_needed > 0:
                should_pick = True
                reason = (
                    f"top_k Stage-1 rank (mean={cc.mean_score:.3f})"
                    if cc.mean_score is not None
                    else "top_k selected"
                )
        else:
            # provisional_and_borderline: pick any candidate clearing the noise-tolerant screening gate
            # or currently provisional_needs_confirmation who still needs draws
            passes_screen = cc.mean_score is not None and (
                (cc.mean_score >= scr_thr) if higher_is_better else (cc.mean_score <= scr_thr)
            )
            if (cc.status == "provisional_needs_confirmation" or passes_screen) and add_needed > 0:
                should_pick = True
                reason = (
                    f"provisional/borderline ({cc.status}; mean={cc.mean_score:.3f} vs screen_gate={scr_thr:.3f})"
                    if cc.mean_score is not None
                    else f"provisional ({cc.status})"
                )

        if not should_pick:
            continue

        # Enforce max_per_target / max_candidates caps (never dropping explicit include_ids)
        if cid not in inc_set:
            if max_candidates is not None and len(selected_items) >= int(max_candidates):
                continue
            if (
                max_per_target is not None
                and spec.target_id is not None
                and per_target_counts.get(spec.target_id, 0) >= int(max_per_target)
            ):
                continue

        s2_seeds = _allocate_disjoint_seeds(
            spec.stage1_seeds, add_needed, start_seed=int(base_seed) + idx_ord * 100
        )
        selected_items.append(
            SelectedSubsetItem(
                candidate_id=cid,
                target_id=spec.target_id,
                chains=dict(spec.chains),
                interface=spec.interface,
                stage1_draws=tuple(float(x) for x in spec.stage1_draws),
                stage1_mean=cc.mean_score,
                stage1_status=cc.status,
                additional_draws_needed=add_needed,
                stage2_seeds=s2_seeds,
                selection_reason=reason,
            )
        )
        if spec.target_id is not None:
            per_target_counts[spec.target_id] = per_target_counts.get(spec.target_id, 0) + 1

    selected_id_set = {item.candidate_id for item in selected_items}
    skipped_ids = tuple(c.candidate_id for c in candidates if c.candidate_id not in selected_id_set)

    est_s2_evals = sum(item.additional_draws_needed for item in selected_items)
    full_evals = sum(max(0, int(stage2_total_draws) - len(c.stage1_draws)) for c in candidates)
    saved_pct = 100.0 * (1.0 - est_s2_evals / full_evals) if full_evals > 0 else 0.0

    summary = (
        f"Stage-2 subset plan ({selection_mode}): selected {len(selected_items)}/{len(candidates)} "
        f"candidate(s) for {est_s2_evals} additional folding draw(s) "
        f"({saved_pct:.1f}% compute saved vs full-cohort {full_evals} evals; "
        f"threshold={target_threshold:.3f}, screen_gate={scr_thr:.3f}, sigma_w={sw:.4f})."
    )
    prov = capture_provenance(
        input_sha256=hash_payload([c.candidate_id for c in candidates]),
        parameters={
            "selection_mode": selection_mode,
            "n_selected": len(selected_items),
            "stage2_total_draws": int(stage2_total_draws),
        },
        device="cpu",
    )
    return SubsetConfirmationPlan(
        selection_mode=selection_mode,
        target_threshold=float(target_threshold),
        screening_threshold=scr_thr,
        sigma_w=sw,
        sigma_w_source=sw_source,
        target_total_draws=int(stage2_total_draws),
        higher_is_better=higher_is_better,
        n_total_candidates=len(candidates),
        n_selected=len(selected_items),
        n_skipped=len(skipped_ids),
        selected=tuple(selected_items),
        skipped_ids=skipped_ids,
        estimated_stage2_evaluations=est_s2_evals,
        full_cohort_evaluations=full_evals,
        compute_saved_pct=saved_pct,
        stage1_screen=stage1_rep,
        fwer_certificate=stage1_rep.fwer_certificate,
        summary=summary,
        provenance=prov,
    )


@dataclass(frozen=True)
class TwoStageConfirmationReport:
    """End-to-end Stage-2 subset folding, parallel confidence scoring, & Winner's-Curse confirmation report."""

    plan: SubsetConfirmationPlan
    predictor_name: str
    predictor_family: ModelFamily
    score_metric: ConfirmationScoreMetric
    stage2_draws_by_id: dict[str, tuple[float, ...]]
    combined_draws_by_id: dict[str, tuple[float, ...]]
    final_confirmation: ScreenAndConfirmReport
    subset_variance: EnsembleVarianceReport | None
    n_newly_folded_draws: int
    n_reused_draws: int
    confirmed_ids: tuple[str, ...]
    regressed_ids: tuple[str, ...]
    provisional_ids: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "predictor_name": self.predictor_name,
            "predictor_family": self.predictor_family,
            "score_metric": self.score_metric,
            "n_newly_folded_draws": self.n_newly_folded_draws,
            "n_reused_draws": self.n_reused_draws,
            "confirmed_ids": list(self.confirmed_ids),
            "regressed_ids": list(self.regressed_ids),
            "provisional_ids": list(self.provisional_ids),
            "stage2_draws_by_id": {
                k: [round(x, 4) for x in v] for k, v in self.stage2_draws_by_id.items()
            },
            "combined_draws_by_id": {
                k: [round(x, 4) for x in v] for k, v in self.combined_draws_by_id.items()
            },
            "plan": self.plan.to_dict(),
            "final_confirmation": self.final_confirmation.to_dict(),
            "subset_variance": self.subset_variance.to_dict()
            if self.subset_variance is not None
            else None,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Two-Stage Confirmation Report (`{self.predictor_name}` / `{self.score_metric}`)",
            "",
            self.summary,
            "",
            f"- **Confirmed:** `{list(self.confirmed_ids)}`",
            f"- **Rejected (Winner's-Curse regression to mean):** `{list(self.regressed_ids)}`",
            f"- **Provisional (still under-drawn):** `{list(self.provisional_ids)}`",
            f"- **Compute:** `{self.n_newly_folded_draws}` newly folded draw(s) + `{self.n_reused_draws}` reused draw(s)",
        ]
        if (
            self.subset_variance is not None
            and self.subset_variance.cohort_single_draw_icc is not None
        ):
            lines.append(
                f"- **Subset ICC(1):** `{self.subset_variance.cohort_single_draw_icc:.4f}` "
                f"(`sigma_w = {self.subset_variance.cohort_within_std:.4f}`, "
                f"k* = `{self.subset_variance.recommended_draws_for_target_reliability}`)"
            )
        return "\n".join(lines)


def _extract_conf_metric(conf: ConfidenceReport, metric: ConfirmationScoreMetric) -> float:
    if metric == "ipsae_min":
        return float(conf.ipsae_min)
    if metric == "ipsae_max":
        return float(conf.ipsae_max)
    if metric == "pdockq2":
        if conf.pdockq2 is None:
            raise ValueError("Cannot extract pdockq2 confirmation score when pLDDT is unavailable.")
        return float(conf.pdockq2)
    if metric == "ilis":
        return float(conf.ilis)
    return float(conf.iptm_pae_min)


def run_two_stage_confirmation(
    plan: SubsetConfirmationPlan,
    *,
    backend: StructurePredictor | str | None = None,
    score_metric: ConfirmationScoreMetric = "ipsae_min",
    existing_stage2_draws: Mapping[str, Sequence[float]] | None = None,
    max_workers: int | None = None,
    device: DeviceLike = "auto",
    alpha: float = 0.05,
    require_lcb_pass: bool = True,
) -> TwoStageConfirmationReport:
    """Execute Stage-2 co-folding ONLY on ``plan.selected``, score in parallel, and certify final hits.

    Features:
      - Folds strictly the chosen subset (never wasting GPU on skipped designs).
      - Resumable via ``existing_stage2_draws`` (skips draws already completed).
      - Uses parallel ``compute_interface_confidence_batch`` across newly folded draws.
      - Merges Stage-1 + Stage-2 draws, flags Winner's-Curse regression-to-the-mean via
        ``screen_and_confirm``, and computes live cohort ICC + Lean-4 ``reliability_certificate``.
    """
    if score_metric not in {"ipsae_min", "ipsae_max", "pdockq2", "ilis", "iptm"}:
        raise ValueError(f"Unsupported score_metric {score_metric!r}.")

    pred = _resolve_backend(backend, for_complex=True)
    stage2_draws_by_id: dict[str, tuple[float, ...]] = {}
    combined_draws_by_id: dict[str, tuple[float, ...]] = {}
    n_new = 0
    n_reused = 0

    for item in plan.selected:
        reused_vals = [
            float(x)
            for x in (
                existing_stage2_draws.get(item.candidate_id, ()) if existing_stage2_draws else ()
            )
            if math.isfinite(float(x))
        ]
        n_reused += len(reused_vals)
        remaining_needed = max(0, item.additional_draws_needed - len(reused_vals))
        seeds_to_run = item.stage2_seeds[len(reused_vals) : len(reused_vals) + remaining_needed]

        new_pcs: list[PredictedComplex] = []
        for s in seeds_to_run:
            pc = pred.predict_complex(
                item.chains,
                name=f"{item.candidate_id}_s{s}",
                seed=int(s),
                device=device,
            )
            new_pcs.append(pc)
            n_new += 1

        new_scores: list[float] = []
        if new_pcs:
            if score_metric == "iptm" and all(pc.iptm is not None for pc in new_pcs):
                new_scores = [float(pc.iptm) for pc in new_pcs if pc.iptm is not None]
            else:
                confs = compute_interface_confidence_batch(
                    new_pcs,
                    interface=item.interface,
                    max_workers=max_workers,
                )
                new_scores = [_extract_conf_metric(cf, score_metric) for cf in confs]

        s2_all = tuple(reused_vals + new_scores)
        stage2_draws_by_id[item.candidate_id] = s2_all
        combined_draws_by_id[item.candidate_id] = tuple(list(item.stage1_draws) + list(s2_all))

    # Merge skipped candidates' Stage-1 draws so full cohort accounting stays intact
    stage1_by_id = {cc.candidate_id: cc.draws for cc in plan.stage1_screen.candidates}
    full_combined: dict[str, tuple[float, ...]] = {}
    for cid, draws in stage1_by_id.items():
        full_combined[cid] = combined_draws_by_id.get(cid, draws)

    final_conf = screen_and_confirm(
        full_combined,
        sigma_w=plan.sigma_w,
        target_threshold=plan.target_threshold,
        min_confirm_draws=plan.target_total_draws,
        higher_is_better=plan.higher_is_better,
        alpha=alpha,
        require_lcb_pass=require_lcb_pass,
    )

    # Compute live cohort ICC + Lean-4 reliability certificate across the confirmed subset
    multi_subset = {
        cid: list(draws) for cid, draws in combined_draws_by_id.items() if len(draws) >= 2
    }
    subset_var = (
        analyze_ensemble_variance(multi_subset, higher_is_better=plan.higher_is_better, alpha=alpha)
        if len(multi_subset) >= 2
        else None
    )

    summary = (
        f"Two-stage confirmation ({pred.name}, {score_metric}): folded {n_new} new draw(s) "
        f"(+{n_reused} reused) across {len(plan.selected)} selected candidate(s) -> "
        f"{len(final_conf.confirmed)} confirmed, "
        f"{len(final_conf.rejected_regression_to_mean)} regressed-to-mean, "
        f"{len(final_conf.provisional)} provisional."
    )
    prov = capture_provenance(
        input_sha256=hash_payload(sorted(combined_draws_by_id.keys())),
        parameters={
            "predictor": pred.name,
            "score_metric": score_metric,
            "n_newly_folded": n_new,
            "n_confirmed": len(final_conf.confirmed),
        },
        device=str(device),
    )
    return TwoStageConfirmationReport(
        plan=plan,
        predictor_name=pred.name,
        predictor_family=pred.family,
        score_metric=score_metric,
        stage2_draws_by_id=stage2_draws_by_id,
        combined_draws_by_id=combined_draws_by_id,
        final_confirmation=final_conf,
        subset_variance=subset_var,
        n_newly_folded_draws=n_new,
        n_reused_draws=n_reused,
        confirmed_ids=final_conf.confirmed,
        regressed_ids=final_conf.rejected_regression_to_mean,
        provisional_ids=final_conf.provisional,
        summary=summary,
        provenance=prov,
    )
