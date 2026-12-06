"""Target-calibrated scoring (Z-score & empirical p-value), Empirical-Bayes shrinkage, and LCB ranking.

Replaces brittle universal cutoffs (e.g. 'is 0.674 ipSAE worse than 0.70?') with
target-relative, uncertainty-aware statistics:
1. ``target_z_score(score, target_decoys)``: classical Z, robust modified Z (Iglewicz &
   Hoaglin 1993 MAD), exact finite-sample Phipson-Smyth empirical p-value
   ``(1 + #{decoy >= score}) / (N + 1)``, and decoy quantile.
2. ``hierarchical_shrinkage(target_means, target_ses)``: exact Empirical-Bayes
   normal-normal (James-Stein / DerSimonian-Laird) shrinkage stabilizing noisy small-N
   target estimates toward the cross-target prior.
3. ``lower_confidence_bound(samples)``: exact Student-t or bootstrap LCB (or UCB when
   lower-is-better) rewarding both strong performance AND low variance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import t as student_t


@dataclass(frozen=True, slots=True)
class TargetCalibrationResult:
    """Target-relative statistical calibration of a design score against that target's decoys."""

    score: float
    higher_is_better: bool
    n_decoys: int
    decoy_mean: float
    decoy_std: float
    decoy_median: float
    decoy_mad: float
    z_score: float  # oriented so > 0 ALWAYS means better than target decoy background
    robust_z_score: float  # 0.6745 * (score - median) / MAD (oriented > 0 = better)
    empirical_p_value: float  # exact Phipson-Smyth (1 + k) / (N + 1)
    decoy_percentile: float  # fraction of target decoys beaten by this score in [0, 1]
    verdict: Literal["strong_hit", "moderate_hit", "background"]

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(self.score, 4),
            "higher_is_better": self.higher_is_better,
            "n_decoys": self.n_decoys,
            "decoy_mean": round(self.decoy_mean, 4),
            "decoy_std": round(self.decoy_std, 4),
            "decoy_median": round(self.decoy_median, 4),
            "decoy_mad": round(self.decoy_mad, 4),
            "z_score": round(self.z_score, 3),
            "robust_z_score": round(self.robust_z_score, 3),
            "empirical_p_value": round(self.empirical_p_value, 6),
            "decoy_percentile": round(self.decoy_percentile, 4),
            "verdict": self.verdict,
        }


def target_z_score(
    score: float,
    target_decoys: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
) -> TargetCalibrationResult:
    """Calibrate ``score`` against a specific target's decoy background distribution."""
    dec = np.asarray(target_decoys, dtype=np.float64).reshape(-1)
    if len(dec) < 2:
        raise ValueError(f"target_z_score requires at least 2 target decoys, got {len(dec)}.")
    if not (math.isfinite(float(score)) and np.all(np.isfinite(dec))):
        raise ValueError("score and target_decoys must all be finite numbers.")

    sign = 1.0 if higher_is_better else -1.0
    s_ori = sign * float(score)
    d_ori = sign * dec

    d_mean = float(np.mean(dec))
    d_std = float(np.std(dec, ddof=1))
    d_med = float(np.median(dec))
    d_mad = float(np.median(np.abs(dec - d_med)))

    ori_mean = float(np.mean(d_ori))
    ori_med = float(np.median(d_ori))
    z = (
        (s_ori - ori_mean) / d_std
        if d_std > 1e-12
        else (0.0 if s_ori == ori_mean else math.copysign(10.0, s_ori - ori_mean))
    )
    # Modified Z-score (Iglewicz & Hoaglin 1993): scale MAD by 1.4826 (= 1 / 0.6745)
    mad_scale = 1.4826 * d_mad if d_mad > 1e-12 else d_std
    rz = (s_ori - ori_med) / mad_scale if mad_scale > 1e-12 else z

    # Exact Phipson-Smyth (2010) empirical p-value: never understates p=0 on finite decoy sets
    n_ge = int(np.sum(d_ori >= s_ori))
    emp_p = (n_ge + 1.0) / (len(dec) + 1.0)
    pct = float(np.mean(d_ori < s_ori))

    if rz >= 2.5 and emp_p <= 0.05:
        verdict: Literal["strong_hit", "moderate_hit", "background"] = "strong_hit"
    elif rz >= 1.5 and emp_p <= 0.15:
        verdict = "moderate_hit"
    else:
        verdict = "background"

    return TargetCalibrationResult(
        score=float(score),
        higher_is_better=higher_is_better,
        n_decoys=len(dec),
        decoy_mean=d_mean,
        decoy_std=d_std,
        decoy_median=d_med,
        decoy_mad=d_mad,
        z_score=float(z),
        robust_z_score=float(rz),
        empirical_p_value=float(emp_p),
        decoy_percentile=pct,
        verdict=verdict,
    )


@dataclass(frozen=True, slots=True)
class ShrinkageEstimate:
    """Empirical-Bayes hierarchically shrunk target/design estimate."""

    name: str
    raw_mean: float
    raw_se: float
    shrunk_mean: float
    shrunk_se: float
    shrinkage_weight: (
        float  # weight placed on raw observation in [0, 1] (0 = full shrinkage to prior)
    )
    prior_mean: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "raw_mean": round(self.raw_mean, 4),
            "raw_se": round(self.raw_se, 4),
            "shrunk_mean": round(self.shrunk_mean, 4),
            "shrunk_se": round(self.shrunk_se, 4),
            "shrinkage_weight": round(self.shrinkage_weight, 4),
            "prior_mean": round(self.prior_mean, 4),
        }


def hierarchical_shrinkage(
    observations: Mapping[str, tuple[float, float]] | Mapping[str, Sequence[float]],
    *,
    prior_mean: float | None = None,
    prior_variance: float | None = None,
) -> dict[str, ShrinkageEstimate]:
    """Empirical-Bayes normal-normal hierarchical shrinkage across targets or designs.

    Parameters
    ----------
    observations:
        Mapping ``name -> (mean, se)`` OR ``name -> sample_sequence`` (from which mean & SE
        are computed automatically).
    """
    if not observations:
        return {}

    names: list[str] = []
    means_list: list[float] = []
    ses_list: list[float] = []
    for k, val in observations.items():
        names.append(str(k))
        if (
            isinstance(val, tuple)
            and len(val) == 2
            and all(isinstance(x, (int, float, np.number)) for x in val)
        ):
            means_list.append(float(val[0]))
            ses_list.append(max(0.0, float(val[1])))
        else:
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            if len(arr) == 0:
                raise ValueError(f"Empty sample sequence for {k!r}.")
            means_list.append(float(np.mean(arr)))
            se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            ses_list.append(se)

    y = np.asarray(means_list, dtype=np.float64)
    se2 = np.asarray(ses_list, dtype=np.float64) ** 2

    mu0 = float(np.mean(y)) if prior_mean is None else float(prior_mean)
    if prior_variance is not None:
        tau2 = max(0.0, float(prior_variance))
    elif len(y) >= 2:
        # Method-of-moments between-group variance estimate tau^2 = max(0, Var(y) - mean(se^2))
        tau2 = max(0.0, float(np.var(y, ddof=1)) - float(np.mean(se2)))
    else:
        tau2 = float(np.mean(se2)) if np.mean(se2) > 0 else 1.0

    out: dict[str, ShrinkageEstimate] = {}
    for name, yi, s2 in zip(names, y, se2, strict=True):
        if tau2 + s2 <= 1e-18:
            w = 1.0
            post_var = 0.0
        else:
            w = tau2 / (tau2 + s2)
            post_var = (tau2 * s2) / (tau2 + s2)
        shrunk = w * float(yi) + (1.0 - w) * mu0
        out[name] = ShrinkageEstimate(
            name=name,
            raw_mean=float(yi),
            raw_se=math.sqrt(float(s2)),
            shrunk_mean=float(shrunk),
            shrunk_se=math.sqrt(max(0.0, post_var)),
            shrinkage_weight=float(w),
            prior_mean=mu0,
        )
    return out


@dataclass(frozen=True, slots=True)
class LCBResult:
    """Conservative Lower (or Upper) Confidence Bound for uncertainty-aware design ranking."""

    n_samples: int
    mean: float
    median: float
    std: float
    se: float
    alpha: float
    higher_is_better: bool
    bound: float  # LCB when higher_is_better=True; UCB when higher_is_better=False
    method: Literal["t", "bootstrap"]

    def to_dict(self) -> dict[str, object]:
        return {
            "n_samples": self.n_samples,
            "mean": round(self.mean, 4),
            "median": round(self.median, 4),
            "std": round(self.std, 4),
            "se": round(self.se, 4),
            "alpha": self.alpha,
            "higher_is_better": self.higher_is_better,
            "bound": round(self.bound, 4),
            "method": self.method,
        }


def lower_confidence_bound(
    samples: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    higher_is_better: bool = True,
    method: Literal["t", "bootstrap"] = "t",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> LCBResult:
    """Compute conservative one-sided confidence bound rewarding high signal AND low draw variance.

    - When ``higher_is_better=True`` (e.g., ipSAE, Sc): returns the one-sided ``(1 - alpha)``
      **Lower Confidence Bound (LCB)** — higher LCB is better.
    - When ``higher_is_better=False`` (e.g., dG_separated): returns the one-sided ``(1 - alpha)``
      **Upper Confidence Bound (UCB)** — lower UCB is better.
    """
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("lower_confidence_bound requires non-empty finite samples.")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}.")

    mean = float(np.mean(arr))
    med = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0

    if n == 1:
        bound = mean
    elif method == "t":
        t_crit = float(student_t.ppf(1.0 - alpha, df=n - 1))
        bound = (mean - t_crit * se) if higher_is_better else (mean + t_crit * se)
    elif method == "bootstrap":
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        boot_means = np.mean(arr[idx], axis=1)
        bound = float(np.quantile(boot_means, alpha if higher_is_better else 1.0 - alpha))
    else:
        raise ValueError(f"Unknown LCB method {method!r}; expected 't' or 'bootstrap'.")

    return LCBResult(
        n_samples=n,
        mean=mean,
        median=med,
        std=std,
        se=se,
        alpha=alpha,
        higher_is_better=higher_is_better,
        bound=float(bound),
        method=method,
    )
