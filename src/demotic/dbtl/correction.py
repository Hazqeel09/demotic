"""Hypothesis-Driven Failure Updating & Domain-Bounded Experimental Physics Corrections (`demotic.dbtl.correction`).

Implements two research-backed closed-loop learning primitives:
1. **Competing Failure Hypotheses (`FailureHypothesis` + `update_hypotheses`)**:
   Maintains explicit posterior probabilities across competing physical explanations of a
   wet-lab failure (e.g., poor expression vs weak affinity vs wrong epitope vs aggregation)
   and updates them via exact Bayes' theorem as discriminating assays arrive.
2. **Domain-Bounded Experimental Residual Correction (`BoundedPhysicsCorrection`)**:
   Fits a strictly L2-regularized residual correction ``y_exp = y_phys + w^T phi(x)`` on top
   of a baseline physical model with:
   - Exact **Leave-One-Out Cross-Validation (LOO-CV) Promotion Gate**: refuses promotion unless
     held-out LOO RMSE strictly improves over the unmodified physical baseline!
   - Explicit **Mahalanobis Applicability Domain Guard**: automatically reverts to the
     unmodified baseline (``correction = 0.0, in_domain = False``) whenever a query lies
     outside the validated training manifold!
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

from demotic.core.evidence import ClaimTier
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

# ---------------------------------------------------------------------------
# 1. Bayesian Competing Failure-Hypothesis Tracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FailureHypothesis:
    """Single competing physical hypothesis explaining why a candidate failed."""

    hypothesis_id: str
    mechanism: str
    probability: float
    discriminating_test: str = ""
    evidence_log: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "mechanism": self.mechanism,
            "probability": round(self.probability, 4),
            "discriminating_test": self.discriminating_test,
            "evidence_log": list(self.evidence_log),
        }


def update_hypotheses(
    hypotheses: Sequence[FailureHypothesis],
    likelihood_by_hypothesis: Mapping[str, float],
    *,
    observation_label: str,
) -> list[FailureHypothesis]:
    """Exact Bayesian posterior update over competing failure hypotheses given new evidence."""
    if not hypotheses:
        raise ValueError("update_hypotheses requires at least one FailureHypothesis.")
    raw: list[float] = []
    for h in hypotheses:
        prior = float(h.probability)
        if not math.isfinite(prior) or prior < 0.0:
            raise ValueError(
                f"Prior probability must be finite and >= 0, got {h.probability!r} for {h.hypothesis_id!r}."
            )
        lik = float(likelihood_by_hypothesis.get(h.hypothesis_id, 1.0))
        if not math.isfinite(lik) or lik < 0.0:
            raise ValueError(
                f"Likelihood must be finite and >= 0, got {lik!r} for {h.hypothesis_id!r}."
            )
        raw.append(prior * lik)
    total = sum(raw)
    if not math.isfinite(total) or total <= 1e-15:
        raise ValueError("All hypotheses have zero posterior mass under the supplied likelihoods.")
    updated = [
        FailureHypothesis(
            hypothesis_id=h.hypothesis_id,
            mechanism=h.mechanism,
            probability=r / total,
            discriminating_test=h.discriminating_test,
            evidence_log=(
                *h.evidence_log,
                f"{observation_label} (L={likelihood_by_hypothesis.get(h.hypothesis_id, 1.0):.2g})",
            ),
        )
        for h, r in zip(hypotheses, raw, strict=True)
    ]
    updated.sort(key=lambda h: -h.probability)
    return updated


# ---------------------------------------------------------------------------
# 2. Domain-Bounded Residual Correction to Physical Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorrectionFitReport:
    """Held-out LOO validation & promotion verdict for a ``BoundedPhysicsCorrection``."""

    feature_names: tuple[str, ...]
    n_train: int
    ridge_lambda: float
    mahalanobis_cutoff: float
    baseline_rmse: float
    loo_corrected_rmse: float
    rmse_improvement_pct: float
    promoted: bool
    reason: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "n_train": self.n_train,
            "ridge_lambda": self.ridge_lambda,
            "mahalanobis_cutoff": round(self.mahalanobis_cutoff, 4),
            "baseline_rmse": round(self.baseline_rmse, 4),
            "loo_corrected_rmse": round(self.loo_corrected_rmse, 4),
            "rmse_improvement_pct": round(self.rmse_improvement_pct, 2),
            "promoted": self.promoted,
            "reason": self.reason,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class CorrectedPrediction:
    """Single domain-checked prediction from ``BoundedPhysicsCorrection``."""

    baseline_value: float
    correction_delta: float
    corrected_value: float
    mahalanobis_distance: float
    in_applicability_domain: bool
    used_baseline_fallback: bool
    claim_tier: ClaimTier = "descriptive_score"
    abstention_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_value": round(self.baseline_value, 4),
            "correction_delta": round(self.correction_delta, 4),
            "corrected_value": round(self.corrected_value, 4),
            "mahalanobis_distance": round(self.mahalanobis_distance, 4),
            "in_applicability_domain": self.in_applicability_domain,
            "used_baseline_fallback": self.used_baseline_fallback,
            "claim_tier": self.claim_tier,
            "abstention_reason": self.abstention_reason,
        }


class BoundedPhysicsCorrection:
    """Ridge-regularized, applicability-domain-guarded residual correction on a physical model.

    Reverts automatically to the unmodified physical baseline (``correction_delta = 0``)
    whenever:
    1. LOO held-out cross-validation fails to beat the unmodified baseline (``promoted=False``), OR
    2. A query point exceeds the fitted Mahalanobis applicability-domain radius!
    """

    def __init__(
        self,
        *,
        ridge_lambda: float = 2.0,
        max_correction_magnitude: float = 5.0,
        domain_sigma_multiplier: float = 3.0,
        min_loo_improvement_frac: float = 0.05,
    ) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.max_correction_magnitude = float(max_correction_magnitude)
        self.domain_sigma_multiplier = float(domain_sigma_multiplier)
        self.min_loo_improvement_frac = float(min_loo_improvement_frac)

        self._feature_names: tuple[str, ...] = ()
        self._x_mean = np.zeros(1)
        self._x_std = np.ones(1)
        self._cov_inv = np.eye(1)
        self._maha_cutoff = float("inf")
        self._weights = np.zeros(1)
        self._bias = 0.0
        self._promoted = False
        self._fit_report: CorrectionFitReport | None = None

    @property
    def promoted(self) -> bool:
        return self._promoted

    @property
    def fit_report(self) -> CorrectionFitReport | None:
        return self._fit_report

    def fit(
        self,
        X: np.ndarray,
        y_baseline: np.ndarray,
        y_experimental: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> CorrectionFitReport:
        """Fit bounded residual ``r = y_exp - y_baseline`` and evaluate exact analytical LOO-CV."""
        X_arr = np.asarray(X, dtype=np.float64)
        yb = np.asarray(y_baseline, dtype=np.float64)
        ye = np.asarray(y_experimental, dtype=np.float64)
        if X_arr.ndim != 2 or len(X_arr) != len(yb) or len(yb) != len(ye):
            raise ValueError("X, y_baseline, and y_experimental must have matching sample counts.")
        n, d = X_arr.shape
        if n < 4:
            raise ValueError(
                f"BoundedPhysicsCorrection requires >= 4 training observations, got {n}."
            )
        if d < 1:
            raise ValueError(f"BoundedPhysicsCorrection requires >= 1 feature column, got {d}.")
        if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(yb)) and np.all(np.isfinite(ye))):
            raise ValueError("X, y_baseline, and y_experimental must contain only finite numbers.")

        self._feature_names = (
            tuple(feature_names) if feature_names is not None else tuple(f"f{i}" for i in range(d))
        )
        self._x_mean = np.mean(X_arr, axis=0)
        xs = np.std(X_arr, axis=0)
        self._x_std = np.where(xs > 1e-9, xs, 1.0)
        Xn = (X_arr - self._x_mean) / self._x_std

        # Regularized Mahalanobis covariance inverse (consistent ddof=1 for all d >= 1)
        cov = np.cov(Xn, rowvar=False, ddof=1) if d > 1 else np.array([[float(np.var(Xn, ddof=1))]])
        cov_reg = cov + 0.1 * np.eye(d)
        self._cov_inv = np.linalg.inv(cov_reg)
        train_maha = np.sqrt(np.maximum(np.sum((Xn @ self._cov_inv) * Xn, axis=1), 0.0))
        # Exact chi-square quantile cutoff matching domain_sigma_multiplier in d dimensions
        # (prevents 3*sqrt(d) from becoming vacuously loose in high d!)
        central_prob = float(
            np.clip(2.0 * norm.cdf(self.domain_sigma_multiplier) - 1.0, 0.5, 0.999999)
        )
        chi2_cut = float(np.sqrt(chi2.ppf(central_prob, df=d)))
        self._maha_cutoff = float(max(np.max(train_maha) * 1.15, chi2_cut))

        # Fit Ridge regression on residuals r = y_exp - y_baseline (with unpenalized intercept)
        resid = ye - yb
        r_mean = float(np.mean(resid))
        r_c = resid - r_mean
        lam = max(self.ridge_lambda, 1e-6)
        A = Xn.T @ Xn + lam * np.eye(d)
        w = np.linalg.solve(A, Xn.T @ r_c)

        # True zero-leakage leave-one-out CV: standardizes X inside each fold and refits Ridge
        # cleanly without ANY hat-matrix diagonal clipping artifact (even when n <= d + 1!).
        loo_pred_corr = np.zeros(n, dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            X_tr = X_arr[mask]
            r_tr = resid[mask]
            mu_tr = np.mean(X_tr, axis=0)
            sd_tr = np.std(X_tr, axis=0)
            sd_tr = np.where(sd_tr > 1e-9, sd_tr, 1.0)
            Xn_tr = (X_tr - mu_tr) / sd_tr
            x_te = (X_arr[i] - mu_tr) / sd_tr
            rm_tr = float(np.mean(r_tr))
            w_tr = np.linalg.solve(Xn_tr.T @ Xn_tr + lam * np.eye(d), Xn_tr.T @ (r_tr - rm_tr))
            pred_i = rm_tr + float(x_te @ w_tr)
            loo_pred_corr[i] = float(
                np.clip(pred_i, -self.max_correction_magnitude, self.max_correction_magnitude)
            )

        base_sq_err = (yb - ye) ** 2
        loo_sq_err = ((yb + loo_pred_corr) - ye) ** 2
        base_rmse = float(np.sqrt(np.mean(base_sq_err)))
        loo_rmse = float(np.sqrt(np.mean(loo_sq_err)))
        impr_frac = (base_rmse - loo_rmse) / max(base_rmse, 1e-12)

        # Paired sign-flip permutation test on per-sample LOO squared-error gain so small-sample
        # noise (e.g. n=6..10) cannot spuriously promote to `supported_prediction`!
        delta_se = base_sq_err - loo_sq_err
        obs_gain = float(np.mean(delta_se))
        if n <= 12:
            # Exact enumeration over all 2^n sign flips (<= 4096, deterministic & exact!)
            idx_bits = np.arange(1 << n, dtype=np.uint32)[:, None]
            signs = np.where(
                ((idx_bits >> np.arange(n, dtype=np.uint32)[None, :]) & 1) == 1, 1.0, -1.0
            )
            perm_means = (signs @ delta_se) / float(n)
            p_perm = float(np.mean(perm_means >= obs_gain - 1e-12))
        else:
            rng_p = np.random.default_rng(42)
            signs = rng_p.choice([-1.0, 1.0], size=(4000, n))
            perm_means = (signs @ delta_se) / float(n)
            p_perm = float((1 + np.sum(perm_means >= obs_gain - 1e-12)) / (1 + len(perm_means)))

        promoted = bool(impr_frac >= self.min_loo_improvement_frac and p_perm <= 0.05)

        self._weights = w if promoted else np.zeros(d, dtype=np.float64)
        self._bias = r_mean if promoted else 0.0
        self._promoted = promoted

        reason = (
            f"Promoted: held-out LOO RMSE improved by {100.0 * impr_frac:.1f}% "
            f"({base_rmse:.3f} -> {loo_rmse:.3f}, paired permutation p={p_perm:.4f} <= 0.05)."
            if promoted
            else f"Not promoted (reverted to physical baseline): LOO RMSE improvement "
            f"({100.0 * impr_frac:.1f}%, paired permutation p={p_perm:.4f}) failed promotion gate "
            f"(>= {100.0 * self.min_loo_improvement_frac:.1f}% and p <= 0.05)."
        )
        prov = capture_provenance(
            input_sha256=hash_payload({"n": n, "d": d, "base_rmse": round(base_rmse, 5)}),
            parameters={"ridge_lambda": lam, "promoted": promoted},
            device="cpu",
        )
        self._fit_report = CorrectionFitReport(
            feature_names=self._feature_names,
            n_train=n,
            ridge_lambda=lam,
            mahalanobis_cutoff=self._maha_cutoff,
            baseline_rmse=base_rmse,
            loo_corrected_rmse=loo_rmse,
            rmse_improvement_pct=100.0 * impr_frac,
            promoted=promoted,
            reason=reason,
            provenance=prov,
        )
        return self._fit_report

    def predict_one(
        self, x: Sequence[float] | np.ndarray, baseline_value: float
    ) -> CorrectedPrediction:
        """Apply bounded residual correction iff promoted AND query is inside Mahalanobis domain."""
        if self._fit_report is None:
            raise RuntimeError(
                "BoundedPhysicsCorrection must be fitted before calling predict_one()."
            )
        xv = (np.asarray(x, dtype=np.float64) - self._x_mean) / self._x_std
        maha = float(np.sqrt(max(float(xv @ self._cov_inv @ xv), 0.0)))
        in_domain = maha <= self._maha_cutoff

        if not self._promoted or not in_domain:
            if not in_domain:
                tier: ClaimTier = "no_supported_prediction"
                ab_reason = (
                    f"Query Mahalanobis distance ({maha:.2f}) exceeds applicability cutoff "
                    f"({self._maha_cutoff:.2f}); baseline fallback does NOT carry calibrated support."
                )
            else:
                tier = "descriptive_score"
                ab_reason = "Residual correction was not promoted by LOO-CV; baseline score is descriptive only."
            return CorrectedPrediction(
                baseline_value=float(baseline_value),
                correction_delta=0.0,
                corrected_value=float(baseline_value),
                mahalanobis_distance=maha,
                in_applicability_domain=in_domain,
                used_baseline_fallback=True,
                claim_tier=tier,
                abstention_reason=ab_reason,
            )

        delta = float(
            np.clip(
                self._bias + float(xv @ self._weights),
                -self.max_correction_magnitude,
                self.max_correction_magnitude,
            )
        )
        return CorrectedPrediction(
            baseline_value=float(baseline_value),
            correction_delta=delta,
            corrected_value=float(baseline_value) + delta,
            mahalanobis_distance=maha,
            in_applicability_domain=True,
            used_baseline_fallback=False,
            claim_tier="supported_prediction",
            abstention_reason=None,
        )
