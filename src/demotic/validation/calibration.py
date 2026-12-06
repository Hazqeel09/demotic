"""Score-space posterior probability calibration: P(positive | score) with Bayes prior-shift.

Translates arbitrary biophysical scores or ML confidence outputs into calibrated
probabilities ``P(binder | score)`` using:
1. **Regularized Platt Scaling** (L2-penalized logistic regression, Platt 1999) — smooth,
   well-behaved on moderate sample sizes, analytically invertible for exact posterior cutoffs.
2. **Exact Non-Parametric Isotonic Regression** (Pool Adjacent Violators Algorithm / PAVA,
   Zadrozny & Elkan 2002) — distribution-free monotone probability calibration.
3. **Exact Bayes Prior-Shift Adjustment**: shifts probabilities from calibration prevalence
   ``pi_cal = n_pos / (n_pos + n_neg)`` to any real deployment library base rate ``pi_deploy``
   (e.g., 2% true binders in a 2,000-design screen) without re-fitting.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from demotic.core.utils import atomic_write_json

CalibrationMethod = Literal["platt", "isotonic"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p_clip / (1.0 - p_clip))


def _pava_isotonic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N) Pool Adjacent Violators Algorithm (monotone non-decreasing)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # Merge exact duplicate x values first
    ux: list[float] = []
    sum_y: list[float] = []
    cnt: list[float] = []
    i = 0
    n = len(xs)
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        ux.append(float(xs[i]))
        sum_y.append(float(np.sum(ys[i:j])))
        cnt.append(float(j - i))
        i = j

    # Stack of blocks: [x_min, x_max, sum_y, weight]
    blocks: list[list[float]] = []
    for xi, sy, w in zip(ux, sum_y, cnt, strict=True):
        blocks.append([xi, xi, sy, w])
        while len(blocks) >= 2 and (blocks[-2][2] / blocks[-2][3]) > (
            blocks[-1][2] / blocks[-1][3]
        ):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[1] = b2[1]
            b1[2] += b2[2]
            b1[3] += b2[3]

    # Build piecewise-linear knots from block midpoints/boundaries
    knot_x: list[float] = []
    knot_p: list[float] = []
    for b_min, b_max, sy, w in blocks:
        p = float(np.clip(sy / w, 1e-4, 1.0 - 1e-4))
        knot_x.append(b_min)
        knot_p.append(p)
        if b_max > b_min:
            knot_x.append(b_max)
            knot_p.append(p)
    return np.asarray(knot_x, dtype=np.float64), np.asarray(knot_p, dtype=np.float64)


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(labels[mask]))
        ece += (int(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


@dataclass(frozen=True)
class ScoreCalibrator:
    """Calibrated score -> P(positive | score) model with exact Bayes prior-shift adjustment."""

    method: CalibrationMethod
    higher_is_better: bool
    calibration_prior: float
    brier_score: float
    ece: float
    # Platt parameters on standardized oriented score z = (s_ori - mean) / std
    platt_slope: float | None = None
    platt_intercept: float | None = None
    score_mean: float = 0.0
    score_std: float = 1.0
    # Isotonic knots on oriented score
    iso_x: tuple[float, ...] = ()
    iso_p: tuple[float, ...] = ()
    # Honest out-of-fold cross-validated calibration metrics (vs optimistic in-sample brier/ece)
    cv_brier_score: float | None = None
    cv_ece: float | None = None
    cv_folds: int = 0
    metrics_are_in_sample: bool = True

    def _raw_predict_oriented(self, s_ori: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            if self.platt_slope is None or self.platt_intercept is None:
                raise RuntimeError(
                    "Platt calibrator is missing fitted platt_slope/platt_intercept."
                )
            z = (s_ori - self.score_mean) / self.score_std
            return _sigmoid(self.platt_slope * z + self.platt_intercept)
        kx = np.asarray(self.iso_x, dtype=np.float64)
        kp = np.asarray(self.iso_p, dtype=np.float64)
        return np.interp(s_ori, kx, kp, left=float(kp[0]), right=float(kp[-1]))

    def predict_proba(
        self,
        scores: float | Sequence[float] | np.ndarray,
        *,
        prior_positive: float | None = None,
    ) -> float | np.ndarray:
        """Return calibrated ``P(positive | score)`` with optional Bayes prior shift.

        Parameters
        ----------
        prior_positive:
            Expected true positive prevalence in the deployment screening pool (e.g. ``0.02``).
            If ``None``, uses the calibration dataset's empirical base rate.
        """
        is_scalar = isinstance(scores, (int, float, np.integer, np.floating))
        arr = np.atleast_1d(np.asarray(scores, dtype=np.float64))
        s_ori = arr if self.higher_is_better else -arr
        p_cal = self._raw_predict_oriented(s_ori)

        if prior_positive is not None:
            if not (0.0 < prior_positive < 1.0):
                raise ValueError(f"prior_positive must be in (0, 1), got {prior_positive}.")
            pi0 = float(np.clip(self.calibration_prior, 1e-6, 1.0 - 1e-6))
            log_shift = math.log((prior_positive / (1.0 - prior_positive)) / (pi0 / (1.0 - pi0)))
            p_out = _sigmoid(_logit(p_cal) + log_shift)
        else:
            p_out = p_cal

        return float(p_out[0]) if is_scalar else p_out

    def threshold_for_posterior(
        self,
        min_prob: float = 0.80,
        *,
        prior_positive: float | None = None,
    ) -> float:
        """Compute the score threshold achieving ``P(positive | score) >= min_prob``."""
        if not (0.0 < min_prob < 1.0):
            raise ValueError(f"min_prob must be in (0, 1), got {min_prob}.")

        target_logit = math.log(min_prob / (1.0 - min_prob))
        if prior_positive is not None:
            if not (0.0 < prior_positive < 1.0):
                raise ValueError(f"prior_positive must be in (0, 1), got {prior_positive}.")
            pi0 = float(np.clip(self.calibration_prior, 1e-6, 1.0 - 1e-6))
            log_shift = math.log((prior_positive / (1.0 - prior_positive)) / (pi0 / (1.0 - pi0)))
            cal_logit = target_logit - log_shift
        else:
            cal_logit = target_logit

        if self.method == "platt":
            if self.platt_slope is None or self.platt_intercept is None:
                raise RuntimeError(
                    "Platt calibrator is missing fitted platt_slope/platt_intercept."
                )
            if self.platt_slope <= 1e-9:
                ori_thr = float("inf")
            else:
                z_thr = (cal_logit - self.platt_intercept) / self.platt_slope
                ori_thr = self.score_mean + z_thr * self.score_std
        else:
            cal_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, cal_logit)))))
            kx = np.asarray(self.iso_x, dtype=np.float64)
            kp = np.asarray(self.iso_p, dtype=np.float64)
            hits = np.flatnonzero(kp >= cal_prob)
            ori_thr = float(kx[hits[0]]) if len(hits) > 0 else float("inf")

        return ori_thr if self.higher_is_better else -ori_thr

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "higher_is_better": self.higher_is_better,
            "calibration_prior": float(self.calibration_prior),
            "brier_score": round(self.brier_score, 6),
            "ece": round(self.ece, 6),
            "brier_score_in_sample": round(self.brier_score, 6),
            "ece_in_sample": round(self.ece, 6),
            "cv_brier_score": None
            if self.cv_brier_score is None
            else round(self.cv_brier_score, 6),
            "cv_ece": None if self.cv_ece is None else round(self.cv_ece, 6),
            "cv_folds": int(self.cv_folds),
            "metrics_are_in_sample": bool(self.metrics_are_in_sample),
            "platt_slope": None if self.platt_slope is None else float(self.platt_slope),
            "platt_intercept": None
            if self.platt_intercept is None
            else float(self.platt_intercept),
            "score_mean": float(self.score_mean),
            "score_std": float(self.score_std),
            "iso_x": [float(v) for v in self.iso_x],
            "iso_p": [float(v) for v in self.iso_p],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScoreCalibrator:
        """Reconstruct an exact, runnable ``ScoreCalibrator`` from ``to_dict()`` JSON."""
        method_raw = str(data["method"])
        method_lit: CalibrationMethod
        if method_raw == "platt":
            method_lit = "platt"
        elif method_raw == "isotonic":
            method_lit = "isotonic"
        else:
            raise ValueError(f"Invalid calibration method {method_raw!r}.")
        return cls(
            method=method_lit,
            higher_is_better=bool(data["higher_is_better"]),
            calibration_prior=float(data["calibration_prior"]),
            brier_score=float(data["brier_score"]),
            ece=float(data["ece"]),
            platt_slope=None if data.get("platt_slope") is None else float(data["platt_slope"]),
            platt_intercept=None
            if data.get("platt_intercept") is None
            else float(data["platt_intercept"]),
            score_mean=float(data.get("score_mean", 0.0)),
            score_std=float(data.get("score_std", 1.0)),
            iso_x=tuple(float(v) for v in data.get("iso_x", ())),
            iso_p=tuple(float(v) for v in data.get("iso_p", ())),
            cv_brier_score=None
            if data.get("cv_brier_score") is None
            else float(data["cv_brier_score"]),
            cv_ece=None if data.get("cv_ece") is None else float(data["cv_ece"]),
            cv_folds=int(data.get("cv_folds", 0)),
            metrics_are_in_sample=bool(data.get("metrics_are_in_sample", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically persist this calibrator to JSON for lossless reload."""
        return atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> ScoreCalibrator:
        """Reload a persisted ``ScoreCalibrator`` from JSON."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"ScoreCalibrator file not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _fit_platt_params(
    s_ori: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float,
) -> tuple[float, float, float, float]:
    mean = float(np.mean(s_ori))
    std = float(np.std(s_ori))
    if std <= 1e-12:
        std = 1.0
    z = (s_ori - mean) / std
    n_pos = float(np.sum(y > 0.5))
    n_neg = float(np.sum(y <= 0.5))
    prior = n_pos / max(float(len(y)), 1.0)
    y_smooth = np.where(
        y > 0.5,
        (n_pos + 1.0) / (n_pos + 2.0),
        1.0 / (n_neg + 2.0),
    )

    def _nll(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        lin = a * z + b
        p = _sigmoid(lin)
        loss = float(np.mean(np.logaddexp(0.0, lin) - y_smooth * lin) + 0.5 * l2_reg * (a * a))
        diff = (p - y_smooth) / len(z)
        grad_a = float(np.dot(diff, z) + l2_reg * a)
        grad_b = float(np.sum(diff))
        return loss, np.array([grad_a, grad_b], dtype=np.float64)

    init_b = math.log(max(prior, 1e-6) / max(1.0 - prior, 1e-6))
    res = minimize(
        _nll,
        x0=np.array([1.0, init_b], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None), (None, None)],
    )
    return float(res.x[0]), float(res.x[1]), mean, std


def _cross_validated_calibration(
    s_ori: np.ndarray,
    y: np.ndarray,
    *,
    method: CalibrationMethod,
    l2_reg: float,
    max_folds: int = 5,
) -> tuple[float | None, float | None, int]:
    """Stratified deterministic K-fold out-of-fold Brier score and ECE."""
    pos_idx = np.flatnonzero(y > 0.5)
    neg_idx = np.flatnonzero(y <= 0.5)
    n_folds = min(int(max_folds), len(pos_idx), len(neg_idx))
    if n_folds < 2:
        return None, None, 0
    # Deterministic stratified round-robin assignment on sorted indices
    pos_ord = pos_idx[np.argsort(s_ori[pos_idx], kind="mergesort")]
    neg_ord = neg_idx[np.argsort(s_ori[neg_idx], kind="mergesort")]
    fold_ids = np.empty(len(y), dtype=np.int64)
    for k, idx in enumerate(pos_ord):
        fold_ids[idx] = k % n_folds
    for k, idx in enumerate(neg_ord):
        fold_ids[idx] = k % n_folds

    oof_probs = np.empty(len(y), dtype=np.float64)
    for f in range(n_folds):
        val_m = fold_ids == f
        tr_m = ~val_m
        if method == "platt":
            a, b, m, s = _fit_platt_params(s_ori[tr_m], y[tr_m], l2_reg=l2_reg)
            oof_probs[val_m] = _sigmoid(a * ((s_ori[val_m] - m) / s) + b)
        else:
            kx, kp = _pava_isotonic(s_ori[tr_m], y[tr_m])
            oof_probs[val_m] = np.interp(
                s_ori[val_m], kx, kp, left=float(kp[0]), right=float(kp[-1])
            )
    return float(np.mean((oof_probs - y) ** 2)), _compute_ece(oof_probs, y), n_folds


def fit_score_calibrator(
    control_scores: Sequence[float] | np.ndarray,
    decoy_scores: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    method: CalibrationMethod = "platt",
    l2_reg: float = 0.05,
) -> ScoreCalibrator:
    """Fit a calibrated probability model ``P(positive | score)`` on labeled controls and decoys."""
    pos = np.asarray(control_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(decoy_scores, dtype=np.float64).reshape(-1)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("fit_score_calibrator requires non-empty control_scores and decoy_scores.")
    if method not in {"platt", "isotonic"}:
        raise ValueError(f"Unknown calibration method {method!r}; expected 'platt' or 'isotonic'.")

    raw = np.concatenate([pos, neg])
    s_ori = raw if higher_is_better else -raw
    y = np.concatenate([np.ones(len(pos), dtype=np.float64), np.zeros(len(neg), dtype=np.float64)])
    prior = float(len(pos) / len(y))

    mean = float(np.mean(s_ori))
    std = float(np.std(s_ori))
    if std <= 1e-12:
        std = 1.0

    cv_brier, cv_ece, cv_folds = _cross_validated_calibration(
        s_ori, y, method=method, l2_reg=l2_reg
    )

    if method == "platt":
        slope, intercept, mean, std = _fit_platt_params(s_ori, y, l2_reg=l2_reg)
        z = (s_ori - mean) / std
        probs = _sigmoid(slope * z + intercept)
        brier = float(np.mean((probs - y) ** 2))
        ece = _compute_ece(probs, y)
        return ScoreCalibrator(
            method="platt",
            higher_is_better=higher_is_better,
            calibration_prior=prior,
            brier_score=brier,
            ece=ece,
            platt_slope=slope,
            platt_intercept=intercept,
            score_mean=mean,
            score_std=std,
            cv_brier_score=cv_brier,
            cv_ece=cv_ece,
            cv_folds=cv_folds,
            metrics_are_in_sample=True,
        )

    kx, kp = _pava_isotonic(s_ori, y)
    probs = np.interp(s_ori, kx, kp, left=float(kp[0]), right=float(kp[-1]))
    brier = float(np.mean((probs - y) ** 2))
    ece = _compute_ece(probs, y)
    return ScoreCalibrator(
        method="isotonic",
        higher_is_better=higher_is_better,
        calibration_prior=prior,
        brier_score=brier,
        ece=ece,
        score_mean=mean,
        score_std=std,
        iso_x=tuple(float(v) for v in kx),
        iso_p=tuple(float(v) for v in kp),
        cv_brier_score=cv_brier,
        cv_ece=cv_ece,
        cv_folds=cv_folds,
        metrics_are_in_sample=True,
    )
