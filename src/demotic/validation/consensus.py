"""Calibrated cross-predictor consensus (e.g., Boltz-2 + AlphaFold3 + Chai-1).

Raw confidence scores (ipSAE, ipTM, pDockQ2) from different structure predictors are NOT
directly comparable because each model has a distinct calibration curve and optimism bias.
``aggregate_predictor_consensus`` maps each predictor onto a common calibrated space:
- When per-predictor ``ScoreCalibrator`` models are supplied: converts each predictor's score
  to calibrated posterior probability ``P_m(binder | s_m)`` (with optional Bayes prior shift)
  and pools them via **reliability-weighted log-odds pooling** (logarithmic opinion pool).
- When per-predictor decoy arrays are supplied instead: converts each predictor to target-
  calibrated robust Z-scores and aggregates via reliability weights.
- Explicitly computes **inter-predictor disagreement** (probability spread & Jensen-Shannon
  divergence) so severe predictor conflicts (e.g., Boltz-2 = 0.90 vs AF3 = 0.20) are flagged
  loudly instead of hidden behind an average!
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import TheoremCertificate, certify_consensus_scoring
from demotic.validation.calibration import ScoreCalibrator, _logit, _sigmoid
from demotic.validation.target_calibration import target_z_score


def _clip_prob(p: float) -> float:
    return min(max(float(p), 1e-6), 1.0 - 1e-6)


def _scalar_logit(p: float) -> float:
    return float(_logit(np.array([_clip_prob(p)], dtype=np.float64))[0])


def _scalar_sigmoid(z: float) -> float:
    return float(_sigmoid(np.array([float(z)], dtype=np.float64))[0])


def _bernoulli_kl(p: float, q: float) -> float:
    pc = _clip_prob(p)
    qc = _clip_prob(q)
    return pc * math.log(pc / qc) + (1.0 - pc) * math.log((1.0 - pc) / (1.0 - qc))


def _js_divergence_bernoulli(probs: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted Jensen-Shannon divergence (in nats, bounded in [0, ln(2)]) across Bernoulli posteriors."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    p_bar = float(sum(wi * _clip_prob(pi) for wi, pi in zip(w, probs, strict=True)))
    js = sum(wi * _bernoulli_kl(pi, p_bar) for wi, pi in zip(w, probs, strict=True))
    return float(max(0.0, js))


@dataclass(frozen=True)
class PredictorConsensusReport:
    """Calibrated multi-predictor consensus score with explicit inter-predictor disagreement diagnostics."""

    design_name: str
    mode: Literal["calibrated_log_odds", "target_z", "raw_weighted"]
    consensus_probability: float | None
    consensus_score: float
    per_predictor_raw: dict[str, float]
    per_predictor_calibrated: dict[str, float]
    predictor_weights: dict[str, float]
    max_spread: float
    js_divergence: float | None
    disagreement_flag: bool
    verdict: Literal[
        "consensus_high", "consensus_moderate", "consensus_low", "predictor_disagreement"
    ]
    explanation: str
    provenance: ProvenanceStamp | None = None
    warnings: list[str] = field(default_factory=list)
    n_independent_families: int = 1
    distinct_families: tuple[str, ...] = ()
    shared_lineage_warning: bool = False
    shared_data_notes: str = ""
    consensus_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "design_name": self.design_name,
            "mode": self.mode,
            "consensus_probability": (
                None if self.consensus_probability is None else round(self.consensus_probability, 4)
            ),
            "consensus_score": round(self.consensus_score, 4),
            "per_predictor_raw": {k: round(v, 4) for k, v in self.per_predictor_raw.items()},
            "per_predictor_calibrated": {
                k: round(v, 4) for k, v in self.per_predictor_calibrated.items()
            },
            "predictor_weights": {k: round(v, 4) for k, v in self.predictor_weights.items()},
            "max_spread": round(self.max_spread, 4),
            "js_divergence": None if self.js_divergence is None else round(self.js_divergence, 4),
            "disagreement_flag": self.disagreement_flag,
            "n_independent_families": self.n_independent_families,
            "distinct_families": list(self.distinct_families),
            "shared_lineage_warning": self.shared_lineage_warning,
            "shared_data_notes": self.shared_data_notes,
            "verdict": self.verdict,
            "explanation": self.explanation,
            "warnings": list(self.warnings),
            "consensus_certificate": (
                self.consensus_certificate.to_dict()
                if self.consensus_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def aggregate_predictor_consensus(
    predictor_scores: Mapping[str, float | Sequence[float]],
    *,
    calibrators: Mapping[str, ScoreCalibrator] | None = None,
    decoy_backgrounds: Mapping[str, Sequence[float]] | None = None,
    weights: Mapping[str, float] | None = None,
    prior_positive: float | None = None,
    higher_is_better: bool = True,
    disagreement_spread_threshold: float = 0.35,
    design_name: str = "design",
    predictor_families: Mapping[str, str] | None = None,
    shared_data_notes: str = "",
) -> PredictorConsensusReport:
    """Aggregate scores from multiple predictors (e.g. Boltz-2, AF3, Chai-1) on a calibrated scale.

    Parameters
    ----------
    predictor_scores:
        Mapping ``predictor_name -> scalar_score`` (or multi-draw sequence, summarized by median).
    calibrators:
        Optional per-predictor ``ScoreCalibrator`` instances enabling exact posterior log-odds pooling.
    decoy_backgrounds:
        Optional per-predictor target decoy arrays enabling target-calibrated Z-score consensus
        when full ``ScoreCalibrator`` models are not available.
    weights:
        Optional reliability weights (e.g., each predictor's certified AUC or ICC).
    """
    if not predictor_scores:
        raise ValueError("aggregate_predictor_consensus requires at least one predictor score.")

    raw: dict[str, float] = {}
    for pname, val in predictor_scores.items():
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"Predictor {pname!r} score must be numeric (not bool), got {val!r}.")
        if isinstance(val, (int, float, np.integer, np.floating)):
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"Predictor {pname!r} score must be finite, got {val!r}.")
            raw[str(pname)] = fv
        else:
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Predictor {pname!r} draw array must be non-empty and finite.")
            raw[str(pname)] = float(np.median(arr))

    names = list(raw.keys())
    w_raw = [max(1e-6, float(weights.get(k, 1.0))) if weights else 1.0 for k in names]
    w_sum = sum(w_raw)
    w_norm = {k: v / w_sum for k, v in zip(names, w_raw, strict=True)}
    warnings: list[str] = []

    if calibrators and all(k in calibrators for k in names):
        mode: Literal["calibrated_log_odds", "target_z", "raw_weighted"] = "calibrated_log_odds"
        cal_probs = {
            k: float(calibrators[k].predict_proba(raw[k], prior_positive=prior_positive))
            for k in names
        }
        # Reliability-weighted log-odds pooling (Logarithmic Opinion Pool)
        pooled_logit = sum(w_norm[k] * _scalar_logit(cal_probs[k]) for k in names)
        cons_prob = _scalar_sigmoid(pooled_logit)
        cons_score = cons_prob
        vals = list(cal_probs.values())
        spread = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0
        js = _js_divergence_bernoulli(vals, [w_norm[k] for k in names]) if len(vals) > 1 else 0.0
        disagree = spread >= disagreement_spread_threshold
        calibrated_map = cal_probs
    elif decoy_backgrounds and all(k in decoy_backgrounds for k in names):
        mode = "target_z"
        z_map = {
            k: target_z_score(
                raw[k], decoy_backgrounds[k], higher_is_better=higher_is_better
            ).robust_z_score
            for k in names
        }
        cons_score = float(sum(w_norm[k] * z_map[k] for k in names))
        cons_prob = None
        vals = list(z_map.values())
        spread = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0
        js = None
        disagree = spread >= 2.0
        calibrated_map = z_map
    else:
        mode = "raw_weighted"
        warnings.append(
            "No per-predictor calibrators or decoy_backgrounds provided: falling back to raw weighted average. "
            "Supply `calibrators` (from `fit_score_calibrator`) to remove inter-predictor scale bias."
        )
        cons_score = float(sum(w_norm[k] * raw[k] for k in names))
        cons_prob = None
        vals = list(raw.values())
        spread = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0
        js = None
        disagree = spread >= disagreement_spread_threshold
        calibrated_map = dict(raw)

    if disagree:
        verdict: Literal[
            "consensus_high", "consensus_moderate", "consensus_low", "predictor_disagreement"
        ] = "predictor_disagreement"
        expl = (
            f"Predictors strongly disagree on `{design_name}` (spread={spread:.3f} across {calibrated_map}): "
            "inspect individual predicted poses for alternate binding modes before advancing."
        )
    elif mode == "calibrated_log_odds" and cons_prob is not None:
        if cons_prob >= 0.75:
            verdict = "consensus_high"
            expl = f"Strong calibrated consensus across {len(names)} predictors: P(binder)={cons_prob:.1%} (spread={spread:.3f})."
        elif cons_prob >= 0.40:
            verdict = "consensus_moderate"
            expl = f"Moderate calibrated consensus across {len(names)} predictors: P(binder)={cons_prob:.1%}."
        else:
            verdict = "consensus_low"
            expl = f"Low calibrated consensus across {len(names)} predictors: P(binder)={cons_prob:.1%}."
    elif mode == "target_z":
        if cons_score >= 2.5:
            verdict = "consensus_high"
            expl = f"Strong target-calibrated Z consensus across {len(names)} predictors (Z={cons_score:+.2f})."
        elif cons_score >= 1.5:
            verdict = "consensus_moderate"
            expl = f"Moderate target-calibrated Z consensus (Z={cons_score:+.2f})."
        else:
            verdict = "consensus_low"
            expl = f"Weak target-calibrated Z consensus (Z={cons_score:+.2f})."
    else:
        verdict = "consensus_moderate"
        expl = f"Uncalibrated weighted consensus across {len(names)} predictors = {cons_score:.3f}."

    fam_map = {
        k: str(predictor_families[k])
        for k in names
        if predictor_families and k in predictor_families
    }
    distinct_fams = tuple(dict.fromkeys(fam_map.values())) if fam_map else tuple(names)
    n_ind_fams = len(distinct_fams)
    shared_lineage = (len(names) >= 2 and n_ind_fams < len(names)) or (
        len(names) >= 2 and predictor_families is None
    )
    if len(names) >= 2 and n_ind_fams < len(names):
        warnings.append(
            f"Shared-lineage warning: {len(names)} predictors span only {n_ind_fams} distinct model "
            f"family/families ({list(distinct_fams)}); agreement does NOT constitute fully independent evidence."
        )
    elif len(names) >= 2 and predictor_families is None:
        warnings.append(
            "Predictor family lineage not declared (`predictor_families=None`): verify predictors do not "
            "share training datasets, MSA pipelines, or architecture checkpoints before claiming independence."
        )
    if shared_data_notes:
        warnings.append(f"Correlated-error / shared-data note: {shared_data_notes}")

    cons_cert: TheoremCertificate | None = None
    if mode == "calibrated_log_odds":
        cons_cert = certify_consensus_scoring(
            [calibrated_map[k] for k in names],
            weights=[w_norm[k] for k in names],
        )

    return PredictorConsensusReport(
        design_name=design_name,
        mode=mode,
        consensus_probability=cons_prob,
        consensus_score=cons_score,
        per_predictor_raw=raw,
        per_predictor_calibrated=calibrated_map,
        predictor_weights=w_norm,
        max_spread=spread,
        js_divergence=js,
        disagreement_flag=disagree,
        verdict=verdict,
        explanation=expl,
        provenance=capture_provenance(
            input_sha256=hash_payload({"design": design_name, "raw": raw}),
            parameters={"mode": mode, "predictors": names, "prior_positive": prior_positive},
            device="cpu",
        ),
        warnings=warnings,
        n_independent_families=n_ind_fams,
        distinct_families=distinct_fams,
        shared_lineage_warning=shared_lineage,
        shared_data_notes=shared_data_notes,
        consensus_certificate=cons_cert,
    )
