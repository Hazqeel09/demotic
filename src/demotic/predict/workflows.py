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
    analyze_monomer_stability,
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

    if unbound_prediction is not None:
        if isinstance(unbound_prediction, PredictedComplex):
            u_pose = unbound_prediction.pose
            u_plddt = (
                float(np.mean(unbound_prediction.plddt))
                if unbound_prediction.plddt is not None and len(unbound_prediction.plddt) > 0
                else None
            )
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
        u_plddt = (
            float(np.mean(u_pred.plddt))
            if u_pred.plddt is not None and len(u_pred.plddt) > 0
            else None
        )
        pred_name = str(u_pred.source)

    bvu = analyze_bound_vs_unbound(b_pose, u_pose, binder_chains=list(b_chains))
    mono = analyze_monomer_stability(u_pose)

    plddt_ok = u_plddt is None or u_plddt >= float(min_plddt)
    if bvu.ca_rmsd_A <= float(max_rmsd_A) and bvu.tm_score >= 0.75 and plddt_ok and mono.verdict != "unstable":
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


def cross_family_verify(
    interface: str,
    *,
    chains: Mapping[str, str] | None = None,
    backends: Sequence[StructurePredictor] | None = None,
    predictions: Sequence[tuple[str, ModelFamily, PredictedComplex]] | None = None,
    ipsae_threshold: float = 0.61,
    design_name: str = "complex",
    seed: int = 42,
    device: DeviceLike = "auto",
) -> CrossFamilyVerificationReport:
    """Verify a binder–target complex across independent predictor families to break echo chambers.

    Accepts either live ``backends`` + ``chains`` OR pre-computed ``predictions``
    ``[(predictor_name, family, PredictedComplex), ...]``. Computes Dunbrack ipSAE v4 + pDockQ2 on
    every family and aggregates them via ``aggregate_predictor_consensus``. Explicitly flags
    ``echo_chamber_warning=True`` whenever fewer than 2 distinct model families are evaluated!
    """
    bundles: list[tuple[str, ModelFamily, PredictedComplex]] = []
    if predictions is not None:
        bundles.extend(predictions)
    if backends is not None:
        if not chains:
            raise ValueError("`chains` must be provided when running live `backends`.")
        for b in backends:
            pc = b.predict_complex(chains, name=f"{design_name}_{b.name}", seed=seed, device=device)
            bundles.append((b.name, b.family, pc))

    if not bundles:
        raise ValueError("cross_family_verify requires at least one backend or pre-computed prediction.")

    evals: list[FamilyPredictionEval] = []
    probs_by_pred: dict[str, float] = {}
    for pname, fam, pc in bundles:
        conf: ConfidenceReport | None = None
        if pc.pae is not None and pc.plddt is not None:
            conf = compute_interface_confidence(pc.pose, pc.pae, pc.plddt, interface)
            ipsae_v: float | None = float(conf.ipsae_min)
            pdq2_v: float | None = float(conf.pdockq2)
            regime: str | None = conf.regime
            passes = ipsae_v >= float(ipsae_threshold)
            probs_by_pred[pname] = float(np.clip(ipsae_v, 0.01, 0.99))
        else:
            ipsae_v = None
            pdq2_v = None
            regime = None
            passes = bool(pc.iptm is not None and pc.iptm >= float(ipsae_threshold))
            if pc.iptm is not None:
                probs_by_pred[pname] = float(np.clip(pc.iptm, 0.01, 0.99))

        evals.append(
            FamilyPredictionEval(
                predictor_name=pname,
                family=fam,
                ipsae_min=ipsae_v,
                pdockq2=pdq2_v,
                iptm=pc.iptm,
                regime=regime,
                passes_threshold=passes,
            )
        )

    families = tuple(dict.fromkeys(e.family for e in evals))
    echo_warn = len(families) < 2
    consensus: PredictorConsensusReport | None = (
        aggregate_predictor_consensus(probs_by_pred, design_name=design_name)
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
