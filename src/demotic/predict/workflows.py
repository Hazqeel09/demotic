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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.analysis.confidence import ConfidenceReport, compute_interface_confidence
from demotic.analysis.stability import (
    BoundVsUnboundReport,
    MonomerStabilityReport,
    analyze_bound_vs_unbound,
)
from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.predict.backends import (
    BoltzBackend,
    ChaiBackend,
    ESMFoldBackend,
    ModelFamily,
    ProtenixBackend,
    StructurePredictor,
    discover_predictors,
)
from demotic.types import DeviceLike
from demotic.validation.consensus import PredictorConsensusReport, aggregate_predictor_consensus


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
        raise ValueError(f"Unknown predictor backend {backend!r}; expected protenix, boltz, esmfold, or chai.")

    avail = discover_predictors()
    order = ("protenix", "boltz", "chai") if for_complex else ("esmfold", "protenix", "boltz", "chai")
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
                scale = 100.0 if float(np.max(p_arr)) <= 1.0 and float(np.min(p_arr)) >= 0.0 else 1.0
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
        verdict: Literal["folds_autonomously", "partial_reorganization", "induced_fit_or_collapse"] = (
            "folds_autonomously"
        )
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
    verdict: Literal["cross_family_confirmed", "cross_family_disagreement", "echo_chamber_only", "rejected"]
    warnings: tuple[str, ...] = ()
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
            "median_ipsae_min": None if self.median_ipsae_min is None else round(self.median_ipsae_min, 4),
            "iqr_ipsae_min": None if self.iqr_ipsae_min is None else round(self.iqr_ipsae_min, 4),
            "median_pdockq2": None if self.median_pdockq2 is None else round(self.median_pdockq2, 4),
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
            if np.isfinite(conf.pdockq2):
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
        input_sha256=hash_payload({"chains": dict(chains), "seeds": list(seed_tup), "predictor": pred.name}),
        parameters={"predictor": pred.name, "family": pred.family, "n_draws": len(seed_tup), "interface": interface},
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
                pc = b.predict_complex(chains, name=f"{design_name}_{b.name}", seed=run_seeds[0], device=device)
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
                    passes = bool(iptm_v is not None and np.isfinite(iptm_v) and iptm_v >= float(ipsae_threshold))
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
        raise ValueError("cross_family_verify requires at least one backend or pre-computed prediction.")

    for pname_raw, fam, pc in bundles:
        pname = _register_pred_name(pname_raw)
        conf: ConfidenceReport | None = None
        if pc.pae is not None and pc.plddt is not None:
            conf = compute_interface_confidence(pc.pose, pc.pae, pc.plddt, interface)
            ipsae_v_s: float | None = float(conf.ipsae_min)
            pdq2_v_s: float | None = float(conf.pdockq2)
            regime: str | None = conf.regime
            passes_s = ipsae_v_s >= float(ipsae_threshold)
            probs_by_pred[pname] = float(np.clip(ipsae_v_s, 0.01, 0.99))
        else:
            ipsae_v_s = None
            pdq2_v_s = None
            regime = None
            valid_iptm = pc.iptm is not None and np.isfinite(float(pc.iptm))
            passes_s = bool(valid_iptm and float(pc.iptm) >= float(ipsae_threshold))  # type: ignore[arg-type]
            if valid_iptm:
                probs_by_pred[pname] = float(np.clip(float(pc.iptm), 0.01, 0.99))  # type: ignore[arg-type]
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
        warnings.append(
            f"Cross-family disagreement detected (JS={consensus.js_divergence:.3f}): "
            "predictions diverge across independent structure predictors."
        )

    all_pass = all(e.passes_threshold for e in evals)
    any_pass = any(e.passes_threshold for e in evals)
    if not any_pass:
        verdict: Literal["cross_family_confirmed", "cross_family_disagreement", "echo_chamber_only", "rejected"] = (
            "rejected"
        )
    elif echo_warn:
        verdict = "echo_chamber_only"
    elif all_pass and (consensus is None or not consensus.disagreement_flag):
        verdict = "cross_family_confirmed"
    else:
        verdict = "cross_family_disagreement"

    prov = capture_provenance(
        input_sha256=hash_payload([(e.predictor_name, e.family, e.ipsae_min) for e in evals]),
        parameters={"interface": interface, "n_families": len(families), "verdict": verdict},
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
        provenance=prov,
    )
