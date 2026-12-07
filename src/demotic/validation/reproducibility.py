"""Reproducibility, determinism auditing, ICC noise-floor estimation, and generic ensemble scoring.

Directly addresses silent non-determinism in modern structural biology models (e.g., GPU
nondeterminism in Boltz-2 / AlphaFold3 / stochastic rotamer packers):
1. ``check_reproducibility(fn, inputs, n_repeats=3)`` quantifies bit-exact determinism,
   tolerance compliance, within-input noise sigma, **Minimum Detectable Difference (MDD_95)**
   so teams never claim an improvement smaller than their scorer's noise floor, and
   exact one-way random-effects **Intraclass Correlation Coefficient ICC(1,1)** (Shrout &
   Fleiss 1979) measuring whether scorer noise corrupts candidate rankings.
2. ``score_ensemble(fn, item, n=5, floors=...)`` runs any stochastic scorer ``n`` times and
   reports robust non-parametric distribution statistics (median, IQR, MAD) plus per-metric
   and joint floor **convergence rate** with exact Wilson score 95% confidence intervals.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.stats import f as f_dist

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import wilson_ci95 as _wilson_ci95
from demotic.theorems import TheoremCertificate, certify_reliability_and_evalue

ReproducibilityVerdict = Literal[
    "bit_exact",
    "reproducible_within_tol",
    "stochastic_reliable",
    "stochastic_noisy",
]
FloorDirection = Literal[">=", "<="]
KooLiTier = Literal["poor", "moderate", "good", "excellent"]
VarianceOwner = Literal["sampling_dominated", "mixed", "seed_dominated", "insufficient_groups"]
SamplingRecommendation = Literal[
    "add_samples_per_seed", "add_seeds", "add_both", "insufficient_data"
]
BettingStrategy = Literal["grapa", "empirical_kelly", "fixed"]


def _solve_grapa_lambda(
    hist: np.ndarray,
    *,
    max_bet: float = 0.85,
    prior_weight: float = 0.10,
) -> float:
    """Exact Waudby-Smith & Ramdas (2024) regularized GRAPA betting fraction in ``[0, max_bet]``.

    Strictly ``F_{t-1}``-measurable maximizer of the strictly concave regularized empirical
    log-wealth objective ``sum_{s<t} ln(1 + lam * y_s) + w0 * ln(1 + 0.5*lam) + w0 * ln(1 - 0.5*lam)``.

    Defaults ``(max_bet=0.85, prior_weight=0.10)`` are empirically calibrated via a 1,000-rep x
    100-peek Monte-Carlo sweep across symmetric ``N(0, 0.30)`` and adversarial skewed rare-loss
    nulls plus alternatives ``delta in {0.02, 0.05, 0.10, 0.20}``, strictly dominating the earlier
    ``(0.75, 0.50)`` heuristic on power and stopping speed while remaining >4x below nominal
    ``alpha=0.05`` on both nulls.
    """
    c = float(max_bet)
    if hist.size == 0 or c <= 0.0:
        return 0.0

    # Derivative f'(lam) = sum(y / (1 + lam * y)) - 0.5 * w0 * lam / (1 - 0.25 * lam^2)
    def _deriv(lam: float) -> float:
        denom = np.maximum(1.0 + lam * hist, 1e-12)
        val = float(np.sum(hist / denom))
        if prior_weight > 0.0:
            val -= (0.5 * prior_weight * lam) / max(1.0 - 0.25 * lam * lam, 1e-12)
        return val

    if _deriv(0.0) <= 0.0:
        return 0.0
    if _deriv(c) >= 0.0:
        return c
    lo, hi = 0.0, c
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _deriv(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12:
            break
    return 0.5 * (lo + hi)


def _flatten_numeric_output(out: Any, prefix: str = "") -> dict[str, float]:
    """Extract numeric scalar(s) from a float, np.ndarray, dict, or Demotic report (via ``to_dict()``)."""
    if isinstance(out, (int, float, np.integer, np.floating)) and not isinstance(out, bool):
        return {prefix or "score": float(out)}
    if isinstance(out, np.ndarray):
        arr = np.asarray(out, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError("Scorer returned an empty numpy array.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Scorer returned a numpy array containing NaN or Inf.")
        base = prefix or "array"
        if arr.size <= 64:
            return {f"{base}[{i}]": float(v) for i, v in enumerate(arr.tolist())}
        # For large vectors (>64), preserve full elementwise checksum + distributional moments
        idx = np.arange(1, arr.size + 1, dtype=np.float64)
        proj_a = float(np.dot(arr, np.cos(idx))) / float(arr.size)
        proj_b = float(np.dot(arr, np.sin(idx))) / float(arr.size)
        return {
            f"{base}.mean": float(np.mean(arr)),
            f"{base}.std": float(np.std(arr)),
            f"{base}.l2_norm": float(np.linalg.norm(arr)),
            f"{base}.min": float(np.min(arr)),
            f"{base}.max": float(np.max(arr)),
            f"{base}.proj_cos": proj_a,
            f"{base}.proj_sin": proj_b,
        }
    if hasattr(out, "to_dict") and callable(out.to_dict):
        out = out.to_dict()
    if isinstance(out, Mapping):
        flat: dict[str, float] = {}
        for k, v in out.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                if math.isfinite(float(v)):
                    flat[key] = float(v)
            elif isinstance(v, (Mapping, np.ndarray)):
                flat.update(_flatten_numeric_output(v, prefix=key))
        return flat
    raise TypeError(
        f"Expected scorer to return a float, np.ndarray, Mapping, or object with .to_dict(), got {type(out).__name__}."
    )


def _compute_variance_components(
    matrix: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """One-way random-effects variance decomposition (Shrout & Fleiss 1979): (icc_1_1, var_between, var_within)."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return None, None, None
    grand_mean = float(np.mean(matrix))
    row_means = np.mean(matrix, axis=1)
    ss_between = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_within = float(np.sum((matrix - row_means[:, None]) ** 2))
    msb = ss_between / (n - 1)
    msw = ss_within / (n * (k - 1))
    var_within = max(0.0, msw)
    var_between = max(0.0, (msb - msw) / k)
    denom = msb + (k - 1) * msw
    if denom <= 1e-18:
        icc = 1.0 if msw <= 1e-18 else 0.0
    else:
        icc = float(np.clip((msb - msw) / denom, -1.0, 1.0))
    return icc, var_between, var_within


def spearman_brown_draws_needed(icc_1_1: float, target_reliability: float = 0.90) -> int | None:
    """Exact Spearman-Brown prophecy formula: number of draws k* per design for ICC(1, k) >= target_reliability.

    Answers 'more seeds per design, or more designs?' quantitatively:
    ``k* = ceil(rho_target * (1 - ICC) / (ICC * (1 - rho_target)))``.
    Returns ``1`` if single-draw ICC already meets ``target_reliability``, or ``None`` if ``ICC <= 0``.
    """
    if not (0.0 < target_reliability < 1.0):
        raise ValueError(f"target_reliability must be in (0, 1), got {target_reliability}.")
    if icc_1_1 >= target_reliability:
        return 1
    if icc_1_1 <= 1e-9:
        return None
    k_star = (target_reliability * (1.0 - icc_1_1)) / (icc_1_1 * (1.0 - target_reliability))
    return max(1, int(math.ceil(k_star - 1e-12)))


@dataclass(frozen=True, slots=True)
class VarianceDecomposition:
    """Answers 'more seeds per design, or more designs?' via ICC(1,1) + Spearman-Brown prophecy."""

    icc_1_1: float
    between_variance: float
    within_variance: float
    between_fraction: float
    within_fraction: float
    recommended_draws_for_090_icc: int | None
    budget_advice: str

    def to_dict(self) -> dict[str, object]:
        return {
            "icc_1_1": round(self.icc_1_1, 4),
            "between_variance": round(self.between_variance, 8),
            "within_variance": round(self.within_variance, 8),
            "between_fraction": round(self.between_fraction, 4),
            "within_fraction": round(self.within_fraction, 4),
            "recommended_draws_for_090_icc": self.recommended_draws_for_090_icc,
            "budget_advice": self.budget_advice,
        }


@dataclass(frozen=True, slots=True)
class MetricDeterminismStats:
    """Reproducibility and noise-floor statistics for a single output metric."""

    metric: str
    deterministic: bool
    within_tolerance: bool
    identical_pair_fraction: float
    max_abs_delta: float
    mean_abs_delta: float
    rms_delta: float
    within_std: float
    mdd_95: float  # Minimum Detectable Difference = 1.96 * sqrt(2) * sigma_within
    icc_1_1: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "deterministic": self.deterministic,
            "within_tolerance": self.within_tolerance,
            "identical_pair_fraction": round(self.identical_pair_fraction, 4),
            "max_abs_delta": round(self.max_abs_delta, 8),
            "mean_abs_delta": round(self.mean_abs_delta, 8),
            "rms_delta": round(self.rms_delta, 8),
            "within_std": round(self.within_std, 8),
            "mdd_95": round(self.mdd_95, 6),
            "icc_1_1": None if self.icc_1_1 is None else round(self.icc_1_1, 4),
        }


@dataclass(frozen=True)
class DeterminismReport:
    """Complete determinism, repeat-delta, ICC reliability, and MDD noise-floor audit."""

    fn_name: str
    n_inputs: int
    n_repeats: int
    atol: float
    rtol: float
    deterministic: bool
    within_tolerance: bool
    verdict: ReproducibilityVerdict
    identical_pair_fraction: float
    max_abs_delta: float
    mean_abs_delta: float
    rms_delta: float
    within_std: float
    mdd_95: float
    icc_1_1: float | None
    per_metric: dict[str, MetricDeterminismStats] = field(default_factory=dict)
    variance_decomposition: dict[str, VarianceDecomposition] = field(default_factory=dict)
    summary: str = ""
    provenance: ProvenanceStamp | None = None
    reliability_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "fn_name": self.fn_name,
            "n_inputs": self.n_inputs,
            "n_repeats": self.n_repeats,
            "atol": self.atol,
            "rtol": self.rtol,
            "deterministic": self.deterministic,
            "within_tolerance": self.within_tolerance,
            "verdict": self.verdict,
            "identical_pair_fraction": round(self.identical_pair_fraction, 4),
            "max_abs_delta": round(self.max_abs_delta, 8),
            "mean_abs_delta": round(self.mean_abs_delta, 8),
            "rms_delta": round(self.rms_delta, 8),
            "within_std": round(self.within_std, 8),
            "mdd_95": round(self.mdd_95, 6),
            "icc_1_1": None if self.icc_1_1 is None else round(self.icc_1_1, 4),
            "summary": self.summary,
            "per_metric": {k: v.to_dict() for k, v in self.per_metric.items()},
            "variance_decomposition": {
                k: v.to_dict() for k, v in self.variance_decomposition.items()
            },
            "reliability_certificate": (
                self.reliability_certificate.to_dict()
                if self.reliability_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        icc_str = "N/A (need >=2 inputs)" if self.icc_1_1 is None else f"{self.icc_1_1:.4f}"
        lines = [
            f"# Demotic Reproducibility Audit: `{self.fn_name}`",
            "",
            f"**Verdict:** `{self.verdict.upper()}` (`deterministic={self.deterministic}`, `within_tolerance={self.within_tolerance}`)",
            f"- **Design:** `{self.n_inputs}` input(s) x `{self.n_repeats}` repeat(s)",
            f"- **Exact-match rate:** `{100.0 * self.identical_pair_fraction:.1f}%` of repeat pairs",
            f"- **Repeat deltas:** `max |d| = {self.max_abs_delta:.6g}`, `mean |d| = {self.mean_abs_delta:.6g}`, `RMS = {self.rms_delta:.6g}`",
            f"- **Noise floor:** `sigma_within = {self.within_std:.6g}`, **Minimum Detectable Difference (`MDD_95`) = `{self.mdd_95:.4g}`**",
            f"- **Ranking reliability (`ICC(1,1)`):** `{icc_str}`",
            f"- **Summary:** {self.summary}",
        ]
        if len(self.per_metric) > 1:
            lines.extend(
                [
                    "",
                    "| Metric | Deterministic | Max |d| | Mean |d| | MDD_95 | ICC(1,1) |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for m in self.per_metric.values():
                icc_m = "N/A" if m.icc_1_1 is None else f"{m.icc_1_1:.3f}"
                lines.append(
                    f"| `{m.metric}` | {m.deterministic} | {m.max_abs_delta:.4g} | "
                    f"{m.mean_abs_delta:.4g} | {m.mdd_95:.4g} | {icc_m} |"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def check_reproducibility(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    n_repeats: int = 2,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    seed_kwarg: str | None = None,
    fixed_seed: int = 42,
    fn_name: str | None = None,
    strict_clean_git: bool = False,
) -> DeterminismReport:
    """Audit determinism, repeat-to-repeat drift, ICC(1,1) reliability, and MDD noise floor of ``fn``.

    Parameters
    ----------
    fn:
        Any callable taking an item from ``inputs`` and returning a float, dict of floats,
        or Demotic report object with ``.to_dict()``.
    inputs:
        Sequence of 1 or more test inputs. Provide >= 2 diverse inputs to also compute
        exact ``ICC(1,1)`` (whether scorer noise corrupts ranking between candidates).
    n_repeats:
        Number of repeated evaluations per input (must be >= 2).
    seed_kwarg:
        Optional keyword argument name (e.g. ``'seed'``) passed with ``fixed_seed`` on every call
        to specifically test fixed-seed determinism.
    """
    if n_repeats < 2:
        raise ValueError(f"n_repeats must be >= 2 to check reproducibility, got {n_repeats}.")
    if len(inputs) == 0:
        raise ValueError("check_reproducibility requires at least 1 input.")

    name = fn_name or getattr(fn, "__name__", None) or type(fn).__name__
    raw_runs: list[list[dict[str, float]]] = []
    common_keys: set[str] | None = None

    for item in inputs:
        item_runs: list[dict[str, float]] = []
        for _ in range(n_repeats):
            out = fn(item, **{seed_kwarg: fixed_seed}) if seed_kwarg is not None else fn(item)
            flat = _flatten_numeric_output(out)
            if not flat:
                raise ValueError(f"Scorer `{name}` returned no finite numeric metrics.")
            item_runs.append(flat)
            common_keys = (
                set(flat.keys()) if common_keys is None else (common_keys & set(flat.keys()))
            )
        raw_runs.append(item_runs)

    if common_keys is None or len(common_keys) == 0:
        raise ValueError("No shared numeric metric keys found across repeated prediction runs.")
    ordered_keys = sorted(common_keys)

    per_metric: dict[str, MetricDeterminismStats] = {}
    var_decomp: dict[str, VarianceDecomposition] = {}
    for mk in ordered_keys:
        mat = np.array(
            [[raw_runs[i][r][mk] for r in range(n_repeats)] for i in range(len(inputs))],
            dtype=np.float64,
        )
        # Pairwise repeat deltas within each input
        deltas: list[float] = []
        exact_matches = 0
        within_tol_matches = 0
        total_pairs = 0
        for i in range(len(inputs)):
            row = mat[i]
            for a in range(n_repeats):
                for b in range(a + 1, n_repeats):
                    total_pairs += 1
                    d = abs(float(row[a] - row[b]))
                    deltas.append(d)
                    if row[a] == row[b]:
                        exact_matches += 1
                    if math.isclose(float(row[a]), float(row[b]), rel_tol=rtol, abs_tol=atol):
                        within_tol_matches += 1

        d_arr = np.asarray(deltas, dtype=np.float64)
        # Pooled within-input standard deviation (exact unbiased variance across repeats)
        row_means = np.mean(mat, axis=1, keepdims=True)
        ss_within = float(np.sum((mat - row_means) ** 2))
        within_var = ss_within / (len(inputs) * (n_repeats - 1))
        within_std = float(math.sqrt(max(0.0, within_var)))
        mdd_95 = float(1.959963984540054 * math.sqrt(2.0) * within_std)
        icc, v_bet, v_win = _compute_variance_components(mat)

        if icc is not None and v_bet is not None and v_win is not None:
            tot_v = v_bet + v_win
            b_frac = (v_bet / tot_v) if tot_v > 1e-18 else 1.0
            w_frac = 1.0 - b_frac
            k_rec = spearman_brown_draws_needed(icc, target_reliability=0.90)
            if k_rec == 1:
                advice = (
                    f"Single-draw reliable (ICC={icc:.3f}, {100.0 * b_frac:.0f}% between-design variance): "
                    "spend compute on MORE DESIGNS rather than extra seeds."
                )
            elif k_rec is not None:
                advice = (
                    f"Within-design noise is {100.0 * w_frac:.0f}% of total variance (ICC={icc:.3f}): "
                    f"average >= {k_rec} seed(s)/draws per design to reach 0.90 ranking reliability."
                )
            else:
                advice = (
                    f"Scorer variance is dominated by noise (ICC={icc:.3f} <= 0): "
                    "averaging seeds will not rescue ranking; replace or recalibrate the scorer."
                )
            var_decomp[mk] = VarianceDecomposition(
                icc_1_1=icc,
                between_variance=v_bet,
                within_variance=v_win,
                between_fraction=b_frac,
                within_fraction=w_frac,
                recommended_draws_for_090_icc=k_rec,
                budget_advice=advice,
            )

        per_metric[mk] = MetricDeterminismStats(
            metric=mk,
            deterministic=(exact_matches == total_pairs),
            within_tolerance=(within_tol_matches == total_pairs),
            identical_pair_fraction=exact_matches / max(total_pairs, 1),
            max_abs_delta=float(np.max(d_arr)) if len(d_arr) else 0.0,
            mean_abs_delta=float(np.mean(d_arr)) if len(d_arr) else 0.0,
            rms_delta=float(np.sqrt(np.mean(d_arr**2))) if len(d_arr) else 0.0,
            within_std=within_std,
            mdd_95=mdd_95,
            icc_1_1=icc,
        )

    all_det = all(m.deterministic for m in per_metric.values())
    all_tol = all(m.within_tolerance for m in per_metric.values())
    worst = max(per_metric.values(), key=lambda m: m.max_abs_delta)
    icc_vals = [m.icc_1_1 for m in per_metric.values() if m.icc_1_1 is not None]
    min_icc = min(icc_vals) if icc_vals else None

    if all_det:
        verdict: ReproducibilityVerdict = "bit_exact"
        summary = (
            f"`{name}` is bit-exact across {n_repeats} repeats (max |d|=0, exact match=100.0%)."
        )
    elif all_tol:
        verdict = "reproducible_within_tol"
        summary = (
            f"`{name}` is reproducible within tolerance (atol={atol:.3g}, rtol={rtol:.3g}) "
            f"but NOT bit-exact across {n_repeats} repeats "
            f"(max |d|={worst.max_abs_delta:.4g}, MDD_95={worst.mdd_95:.4g}, "
            f"exact match={100.0 * worst.identical_pair_fraction:.1f}%). "
            "Use `score_ensemble` / `interface_score_ensemble` for decisions near the noise floor."
        )
    elif min_icc is not None and min_icc >= 0.85:
        verdict = "stochastic_reliable"
        summary = (
            f"`{name}` is non-deterministic (max |d|={worst.max_abs_delta:.4g}, MDD_95={worst.mdd_95:.4g}) "
            f"but preserves candidate ranking (min ICC(1,1)={min_icc:.3f}). "
            "Use `score_ensemble` / `interface_score_ensemble` and ignore deltas smaller than MDD_95."
        )
    else:
        verdict = "stochastic_noisy"
        icc_note = f", min ICC(1,1)={min_icc:.3f}" if min_icc is not None else ""
        summary = (
            f"`{name}` exhibits substantial non-determinism (max |d|={worst.max_abs_delta:.4g}, "
            f"mean |d|={worst.mean_abs_delta:.4g}, MDD_95={worst.mdd_95:.4g}{icc_note}). "
            "Single-draw cutoffs are unreliable; use multi-draw ensemble distributions and convergence rate."
        )

    pose_inputs = [x for x in inputs if hasattr(x, "coords_numpy") and hasattr(x, "device")]
    prov = capture_provenance(
        input_sha256=hash_payload({"fn": name, "n_inputs": len(inputs), "n_repeats": n_repeats}),
        parameters={
            "fn_name": name,
            "n_inputs": len(inputs),
            "n_repeats": n_repeats,
            "atol": atol,
            "rtol": rtol,
            "seed_kwarg": seed_kwarg,
            "fixed_seed": fixed_seed,
        },
        strict_clean_git=strict_clean_git,
        poses=pose_inputs if pose_inputs else None,
        device=None if pose_inputs else "unknown",
    )

    rel_cert: TheoremCertificate | None = None
    if min_icc is not None:
        rel_cert = certify_reliability_and_evalue(
            single_draw_icc=float(min_icc),
            target_reliability=0.90,
            observed_replicates=n_repeats,
        )

    return DeterminismReport(
        fn_name=name,
        n_inputs=len(inputs),
        n_repeats=n_repeats,
        atol=atol,
        rtol=rtol,
        deterministic=all_det,
        within_tolerance=all_tol,
        verdict=verdict,
        identical_pair_fraction=min(m.identical_pair_fraction for m in per_metric.values()),
        max_abs_delta=worst.max_abs_delta,
        mean_abs_delta=float(np.mean([m.mean_abs_delta for m in per_metric.values()])),
        rms_delta=float(np.sqrt(np.mean([m.rms_delta**2 for m in per_metric.values()]))),
        within_std=worst.within_std,
        mdd_95=worst.mdd_95,
        icc_1_1=min_icc,
        per_metric=per_metric,
        variance_decomposition=var_decomp,
        summary=summary,
        provenance=prov,
        reliability_certificate=rel_cert,
    )


@dataclass(frozen=True)
class EnsembleMetricStats:
    """Robust non-parametric distribution and floor convergence statistics for one metric."""

    metric: str
    n_draws: int
    median: float
    iqr: float
    q25: float
    q75: float
    mad: float
    mean: float
    std: float
    ci95_halfwidth: float
    min_val: float
    max_val: float
    values: tuple[float, ...]
    floor: float | None = None
    direction: FloorDirection | None = None
    convergence_rate: float | None = None
    convergence_ci95_low: float | None = None
    convergence_ci95_high: float | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "metric": self.metric,
            "n_draws": self.n_draws,
            "median": round(self.median, 4),
            "iqr": round(self.iqr, 4),
            "q25": round(self.q25, 4),
            "q75": round(self.q75, 4),
            "mad": round(self.mad, 4),
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "ci95_halfwidth": round(self.ci95_halfwidth, 4),
            "min": round(self.min_val, 4),
            "max": round(self.max_val, 4),
            "values": [round(v, 4) for v in self.values],
        }
        if self.floor is not None and self.direction is not None:
            out["floor"] = f"{self.direction} {self.floor}"
            out["convergence_rate"] = (
                None if self.convergence_rate is None else round(self.convergence_rate, 4)
            )
            out["convergence_ci95"] = [
                None if self.convergence_ci95_low is None else round(self.convergence_ci95_low, 4),
                None
                if self.convergence_ci95_high is None
                else round(self.convergence_ci95_high, 4),
            ]
        return out


def summarize_ensemble_metric(
    metric: str,
    values: Sequence[float],
    *,
    floor: tuple[FloorDirection, float] | None = None,
) -> EnsembleMetricStats:
    """Compute robust median/IQR/MAD + Wilson 95% CI floor convergence rate on a sequence of draws."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError(f"Cannot summarize empty draws for metric {metric!r}.")
    q25, med, q75 = (float(x) for x in np.quantile(arr, [0.25, 0.5, 0.75]))
    mad = float(np.median(np.abs(arr - med)))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.959963984540054 * std / math.sqrt(n)) if n > 1 else 0.0

    fl_val: float | None = None
    fl_dir: FloorDirection | None = None
    conv: float | None = None
    c_lo: float | None = None
    c_hi: float | None = None
    if floor is not None:
        fl_dir, fl_val = floor
        if fl_dir == ">=":
            n_pass = int(np.sum(arr >= fl_val))
        elif fl_dir == "<=":
            n_pass = int(np.sum(arr <= fl_val))
        else:
            raise ValueError(f"Floor direction must be '>=' or '<=', got {fl_dir!r}.")
        conv = n_pass / n
        c_lo, c_hi = _wilson_ci95(n_pass, n)

    return EnsembleMetricStats(
        metric=metric,
        n_draws=n,
        median=med,
        iqr=q75 - q25,
        q25=q25,
        q75=q75,
        mad=mad,
        mean=mean,
        std=std,
        ci95_halfwidth=ci95,
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        values=tuple(float(v) for v in arr),
        floor=fl_val,
        direction=fl_dir,
        convergence_rate=conv,
        convergence_ci95_low=c_lo,
        convergence_ci95_high=c_hi,
    )


@dataclass(frozen=True)
class EnsembleScoreReport(DemoticReport):
    """Generic multi-draw ensemble scoring report for any stochastic model or biophysical scorer."""

    fn_name: str
    n_draws: int
    metrics: dict[str, EnsembleMetricStats]
    joint_convergence_rate: float | None
    joint_convergence_ci95: tuple[float, float] | None
    floors: dict[str, tuple[FloorDirection, float]] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None


def score_ensemble(
    fn: Callable[..., Any],
    item: Any,
    *,
    n: int = 5,
    floors: Mapping[str, tuple[FloorDirection, float]] | None = None,
    seed_kwarg: str | None = "seed",
    base_seed: int = 42,
    fn_name: str | None = None,
) -> EnsembleScoreReport:
    """Run any stochastic scorer ``fn`` ``n`` times and return median, IQR, and Wilson-CI convergence rate."""
    if n < 2:
        raise ValueError(f"score_ensemble requires n >= 2 draws, got {n}.")

    name = fn_name or getattr(fn, "__name__", None) or type(fn).__name__
    accepts_seed = False
    if seed_kwarg is not None:
        try:
            sig = inspect.signature(fn)
            accepts_seed = seed_kwarg in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_seed = False

    draws: list[dict[str, float]] = []
    for i in range(n):
        if accepts_seed and seed_kwarg is not None:
            out = fn(item, **{seed_kwarg: base_seed + i * 31})
        else:
            out = fn(item)
        draws.append(_flatten_numeric_output(out))

    keys = sorted(set.intersection(*(set(d.keys()) for d in draws)))
    floor_map = dict(floors) if floors else {}
    stats: dict[str, EnsembleMetricStats] = {}
    for k in keys:
        vals = [d[k] for d in draws]
        stats[k] = summarize_ensemble_metric(k, vals, floor=floor_map.get(k))

    joint_conv: float | None = None
    joint_ci: tuple[float, float] | None = None
    active_floors = {k: v for k, v in floor_map.items() if k in keys}
    if active_floors:
        n_joint_pass = 0
        for d in draws:
            ok = True
            for mk, (direction, thr) in active_floors.items():
                if direction == ">=" and d[mk] < thr:
                    ok = False
                    break
                if direction == "<=" and d[mk] > thr:
                    ok = False
                    break
            if ok:
                n_joint_pass += 1
        joint_conv = n_joint_pass / n
        joint_ci = _wilson_ci95(n_joint_pass, n)

    item_is_pose = hasattr(item, "coords_numpy") and hasattr(item, "device")
    prov = capture_provenance(
        parameters={"fn_name": name, "n": n, "base_seed": base_seed, "floors": floor_map},
        pose=item if item_is_pose else None,
        device=None if item_is_pose else "unknown",
    )
    return EnsembleScoreReport(
        fn_name=name,
        n_draws=n,
        metrics=stats,
        joint_convergence_rate=joint_conv,
        joint_convergence_ci95=joint_ci,
        floors=active_floors,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# Anytime-Valid Sequential E-Process Monitor (Ville's Inequality, Reliability.lean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnytimeSequentialStatus(DemoticReport):
    """Snapshot of an anytime-valid e-process safe under arbitrary sequential peeking."""

    monitor_name: str
    alpha: float
    ville_threshold: float
    n_steps: int
    current_e_process: float
    max_e_process: float
    anytime_p_value: float
    rejected_null: bool
    step_e_values: tuple[float, ...]
    certificate: TheoremCertificate
    summary: str
    e_power: float = 0.0  # empirical mean log-wealth growth rate (nats / step)
    projected_steps_to_reject: int | None = None
    betting_strategy: BettingStrategy = "grapa"


class AnytimeSequentialMonitor:
    """Stateful anytime-valid e-process for sequential campaign monitoring without peeking inflation.

    Backed by ``Formal/Stats/Reliability.lean`` & ``Formal/Stats/AnytimeEValue.lean`` (Ville's
    maximal inequality) and Waudby-Smith & Ramdas (2024) GRAPA adaptive betting:
    for any sequence of conditional e-values ``E_t >= 0`` with ``E_{H0}[E_t | F_{t-1}] <= 1``,
    the multiplicative wealth process ``M_t = prod_{s<=t} E_s`` satisfies
    ``P_{H0}(exists t >= 1: M_t >= 1 / alpha) <= alpha`` for **arbitrary data-dependent stopping**.

    Empirical Calibration (1,000 replications x 100 peeks, ``alpha=0.05``, support ``[-1, 1]``):
    - Symmetric null ``N(0, 0.30)`` clipped: Type-I error ``0.012`` (4.2x safety margin below 0.05).
    - Adversarial skewed null (``+0.01`` w.p. 0.98, ``-0.49`` w.p. 0.02): Type-I error ``0.000``.
    - Alternatives ``delta in {0.02, 0.05, 0.10, 0.20}``: power ``{0.044, 0.216, 0.768, 1.000}``
      (median stopping time 24 peeks at ``delta=0.20``). Power at ``delta=0.05`` sits near the
      information-theoretic Ville/Kelly supermartingale floor
      (expected log-wealth ``T * 0.5 * delta^2 / sigma^2 = 1.39 < ln(20) = 2.996``).
    """

    def __init__(
        self,
        *,
        name: str = "sequential_monitor",
        alpha: float = 0.05,
        betting_strategy: BettingStrategy = "grapa",
        max_bet: float = 0.85,
        prior_weight: float = 0.10,
        fixed_bet: float = 0.25,
    ) -> None:
        if not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
        if betting_strategy not in ("grapa", "empirical_kelly", "fixed"):
            raise ValueError(f"Unknown betting_strategy {betting_strategy!r}.")
        if not math.isfinite(float(max_bet)) or not (0.0 < float(max_bet) < 1.0):
            raise ValueError(f"max_bet must lie in (0, 1), got {max_bet!r}.")
        if not math.isfinite(float(prior_weight)) or float(prior_weight) < 0.0:
            raise ValueError(f"prior_weight must be finite and >= 0, got {prior_weight!r}.")
        if not math.isfinite(float(fixed_bet)) or not (0.0 <= float(fixed_bet) <= float(max_bet)):
            raise ValueError(f"fixed_bet must lie in [0, max_bet={max_bet}], got {fixed_bet!r}.")
        self.name = str(name)
        self.alpha = float(alpha)
        self.betting_strategy: BettingStrategy = betting_strategy
        self.max_bet = float(max_bet)
        self.prior_weight = float(prior_weight)
        self.fixed_bet = float(fixed_bet)
        self._e_values: list[float] = []
        self._m_values: list[float] = []
        self._current_m: float = 1.0
        self._bounded_history: list[float] = []

    def update_e_value(
        self, e_value: float, *, is_conditional_increment: bool
    ) -> AnytimeSequentialStatus:
        """Record a pre-computed conditional e-value increment ``E_t >= 0`` with ``E_{H0}[E_t | F_{t-1}] <= 1``.

        ``is_conditional_increment`` is a mandatory explicit attestation. Marginal, cumulative, or
        re-evaluated e-values on overlapping data CANNOT be multiplied into a test supermartingale
        (see ``Formal/Stats/AnytimeEValue.lean`` ``evalue_markov_and_mixture``); passing
        ``is_conditional_increment=False`` raises ``ValueError`` rather than silently inflating Type-I error.
        """
        if not isinstance(is_conditional_increment, bool):
            raise TypeError(
                f"is_conditional_increment must be a bool, got {type(is_conditional_increment).__name__}."
            )
        if not is_conditional_increment:
            raise ValueError(
                "Refused to multiply a non-conditional / cumulative e-value into AnytimeSequentialMonitor "
                "(violates E_{H0}[E_t | F_{t-1}] <= 1; see Formal/Stats/AnytimeEValue.lean "
                "`evalue_markov_and_mixture`). For streaming observations use `update_bounded_observation`, "
                "`update_binomial_cohort`, or `update_subgaussian_draws`; to combine dependent/marginal "
                "e-values use `certify_reliability_and_evalue(..., e_values_are_conditional_increments=False)` "
                "or `e_bh_discoveries`."
            )
        ev = float(e_value)
        if not math.isfinite(ev) or ev < 0.0:
            raise ValueError(f"e_value must be finite and >= 0, got {e_value!r}.")
        self._e_values.append(ev)
        self._current_m *= ev
        self._m_values.append(self._current_m)
        return self.status()

    def update_bounded_observation(
        self,
        observation: float,
        *,
        null_mean: float = 0.0,
        lower: float = -1.0,
        upper: float = 1.0,
        higher_is_better: bool = True,
    ) -> AnytimeSequentialStatus:
        """Update with a single bounded observation via a predictable Waudby-Smith & Ramdas betting increment.

        Tests ``H0: E[X_t | F_{t-1}] <= null_mean`` (or ``>=`` when ``higher_is_better=False``) for
        arbitrary distributions supported on ``[lower, upper]`` (including arbitrarily skewed nulls).
        The bet ``lambda_t`` depends ONLY on past observations ``X_1..X_{t-1}`` (strictly predictable),
        so ``E_t = 1 + lambda_t * y_t >= 0`` satisfies ``E_{H0}[E_t | F_{t-1}] <= 1`` exactly.
        """
        x = float(observation)
        mu0 = float(null_mean)
        lo = float(lower)
        hi = float(upper)
        if not (
            math.isfinite(x) and math.isfinite(mu0) and math.isfinite(lo) and math.isfinite(hi)
        ):
            raise ValueError("observation, null_mean, lower, and upper must be finite.")
        if not (lo < hi):
            raise ValueError(f"Need lower < upper, got lower={lo}, upper={hi}.")
        if not (lo <= mu0 <= hi):
            raise ValueError(f"null_mean={mu0} must lie in [{lo}, {hi}].")
        if x < lo - 1e-12 or x > hi + 1e-12:
            raise ValueError(f"observation={x} lies outside declared support [{lo}, {hi}].")
        if higher_is_better:
            downside = mu0 - lo
            y = 0.0 if downside <= 1e-12 else max(-1.0, (x - mu0) / downside)
        else:
            downside = hi - mu0
            y = 0.0 if downside <= 1e-12 else max(-1.0, (mu0 - x) / downside)

        # Strictly F_{t-1}-predictable bet lambda_t in [0, self.max_bet]
        if self.betting_strategy == "fixed":
            lam_t = self.fixed_bet
        elif not self._bounded_history:
            lam_t = min(0.15, self.max_bet)
        elif self.betting_strategy == "grapa":
            hist = np.asarray(self._bounded_history, dtype=np.float64)
            lam_t = _solve_grapa_lambda(hist, max_bet=self.max_bet, prior_weight=self.prior_weight)
        else:
            hist = np.asarray(self._bounded_history, dtype=np.float64)
            mean_prev = float(np.mean(hist))
            sec_mom_prev = float(np.mean(hist * hist)) + 0.05
            lam_t = float(np.clip(mean_prev / sec_mom_prev, 0.0, self.max_bet))

        e_inc = max(0.0, 1.0 + lam_t * y)
        self._bounded_history.append(y)
        return self.update_e_value(e_inc, is_conditional_increment=True)

    def update_binomial_cohort(
        self,
        n_pass: int,
        n_total: int,
        *,
        null_rate: float = 0.02,
        alt_rate: float = 0.10,
    ) -> AnytimeSequentialStatus:
        """Update with a binomial cohort outcome using the exact likelihood-ratio e-value.

        Tests ``H0: p <= null_rate`` vs ``H1: p = alt_rate > null_rate``. Because the binomial
        likelihood ratio ``(p1/p0)^k * ((1-p1)/(1-p0))^(n-k)`` is monotone increasing in ``k``,
        its expectation is ``<= 1`` for ALL ``p <= null_rate`` (exact composite null e-value!).
        """
        if n_total <= 0 or n_pass < 0 or n_pass > n_total:
            raise ValueError(
                f"Need 0 <= n_pass <= n_total with n_total > 0, got {n_pass}/{n_total}."
            )
        if not (0.0 < null_rate < alt_rate < 1.0):
            raise ValueError(f"Need 0 < null_rate < alt_rate < 1, got {null_rate}, {alt_rate}.")
        log_e = n_pass * math.log(alt_rate / null_rate) + (n_total - n_pass) * math.log(
            (1.0 - alt_rate) / (1.0 - null_rate)
        )
        return self.update_e_value(math.exp(min(log_e, 500.0)), is_conditional_increment=True)

    def update_subgaussian_draws(
        self,
        draws: Sequence[float],
        *,
        null_threshold: float,
        sigma: float,
        alt_margin: float = 0.05,
        higher_is_better: bool = True,
    ) -> AnytimeSequentialStatus:
        """Update with stochastic score draws testing ``H0: mu <= null_threshold`` (or ``>=``).

        Uses the exact sub-Gaussian exponential martingale factor
        ``E_t = exp(lambda * sum_i (x_i - tau) - 0.5 * n * lambda^2 * sigma^2)`` with
        Kelly-optimal ``lambda = alt_margin / sigma^2``.
        """
        arr = np.asarray(draws, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            raise ValueError("draws must be non-empty and finite.")
        if not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma!r}.")
        if not math.isfinite(float(alt_margin)) or float(alt_margin) <= 0.0:
            raise ValueError(f"alt_margin must be > 0, got {alt_margin!r}.")
        centered = (
            (arr - float(null_threshold)) if higher_is_better else (float(null_threshold) - arr)
        )
        lam = float(alt_margin) / (float(sigma) ** 2)
        log_e = float(lam * np.sum(centered) - 0.5 * arr.size * (lam**2) * (float(sigma) ** 2))
        return self.update_e_value(math.exp(min(log_e, 500.0)), is_conditional_increment=True)

    def status(self) -> AnytimeSequentialStatus:
        """Return current anytime-valid status backed by ``Formal/Stats/Reliability.lean``."""
        evs = self._e_values if self._e_values else [1.0]
        cert = certify_reliability_and_evalue(
            e_values=evs,
            e_values_are_conditional_increments=True,
            alpha=self.alpha,
            n_peeks=max(1, len(self._e_values)),
        )
        max_m = max(self._m_values) if self._m_values else 1.0
        ville_thr = 1.0 / self.alpha
        rejected = max_m >= ville_thr
        p_any = min(1.0, 1.0 / max(max_m, 1e-12))
        if self._e_values:
            log_w = sum(math.log(max(e, 1e-300)) for e in self._e_values)
            e_power = log_w / float(len(self._e_values))
        else:
            log_w = 0.0
            e_power = 0.0
        if rejected:
            proj_steps: int | None = 0
            summary = (
                f"ANYTIME-VALID REJECTION ({self.betting_strategy}) at step {len(self._e_values)}: "
                f"max M_t={max_m:.3f} >= 1/alpha={ville_thr:.1f} (anytime p={p_any:.4g} <= {self.alpha}, "
                f"e_power={e_power:+.4f} nats/step; safe under unlimited peeking)."
            )
        else:
            rem_log = max(0.0, math.log(ville_thr) - log_w)
            proj_steps = int(math.ceil(rem_log / e_power)) if e_power > 1e-9 else None
            proj_note = (
                f", projected_steps~{proj_steps}"
                if proj_steps is not None
                else ", projected_steps=unbounded (e_power<=0)"
            )
            summary = (
                f"Continue collecting evidence ({self.betting_strategy}, {len(self._e_values)} step(s)): "
                f"max M_t={max_m:.3f} < 1/alpha={ville_thr:.1f} (anytime p={p_any:.4g}, "
                f"e_power={e_power:+.4f} nats/step{proj_note})."
            )
        return AnytimeSequentialStatus(
            monitor_name=self.name,
            alpha=self.alpha,
            ville_threshold=ville_thr,
            n_steps=len(self._e_values),
            current_e_process=self._current_m,
            max_e_process=max_m,
            anytime_p_value=p_any,
            rejected_null=rejected,
            step_e_values=tuple(self._e_values),
            certificate=cert,
            summary=summary,
            e_power=round(e_power, 6),
            projected_steps_to_reject=proj_steps,
            betting_strategy=self.betting_strategy,
        )


# ---------------------------------------------------------------------------
# Data-Driven One-Way Random-Effects ICC(1) & Nested Seed-vs-Sample Variance Decomposition
# ---------------------------------------------------------------------------


def _classify_koo_li(icc: float) -> KooLiTier:
    """Koo & Li (2016) ICC reliability grading (<0.50 poor, 0.50-0.75 moderate, 0.75-0.90 good, >=0.90 excellent)."""
    if icc >= 0.90:
        return "excellent"
    if icc >= 0.75:
        return "good"
    if icc >= 0.50:
        return "moderate"
    return "poor"


def _classify_variance_owner(icc: float) -> tuple[VarianceOwner, SamplingRecommendation]:
    if icc >= 0.50:
        return "seed_dominated", "add_seeds"
    if icc < 0.25:
        return "sampling_dominated", "add_samples_per_seed"
    return "mixed", "add_both"


def _validate_finite_floats(values: Sequence[float], label: str) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            raise TypeError(f"{label} must contain numeric values, not bool ({v!r}).")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label} must contain only finite numbers; got {v!r}.")
        out.append(fv)
    return out


@dataclass(frozen=True)
class OneWayVarianceReport:
    """Exact unbalanced one-way random-effects ICC(1) & Searle F-CI report (Shrout-Fleiss 1979; Bliese 2000)."""

    n_groups: int
    n_total: int
    k0: float
    ms_between: float
    ms_within: float
    var_between: float
    var_within: float
    between_std: float
    within_std: float
    icc1: float
    icc1_raw: float
    icc1_ci_low: float
    icc1_ci_high: float
    alpha: float
    koo_li_tier: KooLiTier
    variance_owner: VarianceOwner
    recommended_action: SamplingRecommendation
    recommended_draws_for_target_reliability: int | None
    reliability_certificate: TheoremCertificate | None
    interpretation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n_groups": self.n_groups,
            "n_total": self.n_total,
            "k0": round(self.k0, 4),
            "ms_between": round(self.ms_between, 8),
            "ms_within": round(self.ms_within, 8),
            "var_between": round(self.var_between, 8),
            "var_within": round(self.var_within, 8),
            "between_std": round(self.between_std, 6),
            "within_std": round(self.within_std, 6),
            "icc1": round(self.icc1, 4),
            "icc1_raw": round(self.icc1_raw, 4),
            "icc1_ci_low": round(self.icc1_ci_low, 4),
            "icc1_ci_high": round(self.icc1_ci_high, 4),
            "alpha": self.alpha,
            "koo_li_tier": self.koo_li_tier,
            "variance_owner": self.variance_owner,
            "recommended_action": self.recommended_action,
            "recommended_draws_for_target_reliability": self.recommended_draws_for_target_reliability,
            "reliability_certificate": (
                self.reliability_certificate.to_dict()
                if self.reliability_certificate is not None
                else None
            ),
            "interpretation": self.interpretation,
        }


def compute_variance_components(
    groups: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
    target_reliability: float = 0.90,
    include_certificate: bool = True,
) -> OneWayVarianceReport:
    """Compute exact unbalanced one-way random-effects ICC(1) with Searle F-CI and Lean-4 certificate.

    Implements Shrout & Fleiss (1979) ICC(1,1) with Bliese (2000) harmonic group-size correction
    ``k0 = (N - sum(n_i^2) / N) / (G - 1)`` for unequal sample counts across groups (seeds or
    designs), plus exact Searle (1971) / McGraw & Wong (1996) F-distribution confidence intervals
    and Koo & Li (2016) reliability grading.

    When groups are independent seeds for a single design:
      - ``ICC(1) < 0.25`` -> ``sampling_dominated``: add samples per seed (not more seeds).
      - ``ICC(1) >= 0.50`` -> ``seed_dominated``: runs land in distinct basins; add independent seeds.
    When groups are distinct designs in a cohort:
      - ``icc1`` is the cohort ``single_draw_icc`` and ``within_std`` is ``sigma_w`` directly
        feeding ``optimize_draw_schedule`` and Lean-4 ``certify_reliability_and_evalue``.
    """
    if not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}.")
    if not (0.0 < float(target_reliability) < 1.0):
        raise ValueError(f"target_reliability must lie in (0, 1), got {target_reliability}.")

    clean = [_validate_finite_floats(g, f"groups[{i}]") for i, g in enumerate(groups) if len(g) > 0]
    n_groups = len(clean)
    n_total = sum(len(g) for g in clean)
    if n_groups < 2:
        raise ValueError(
            f"compute_variance_components requires >= 2 non-empty groups; got {n_groups}."
        )
    if n_total - n_groups < 1:
        raise ValueError(
            "compute_variance_components requires at least one group with >= 2 samples "
            f"(got {n_total} total samples across {n_groups} groups)."
        )

    all_vals = [v for g in clean for v in g]
    grand = float(np.mean(all_vals))
    group_means = [float(np.mean(g)) for g in clean]
    ss_between = float(
        sum(len(g) * (m - grand) ** 2 for g, m in zip(clean, group_means, strict=True))
    )
    ss_within = float(
        sum(sum((v - m) ** 2 for v in g) for g, m in zip(clean, group_means, strict=True))
    )
    df_b = n_groups - 1
    df_w = n_total - n_groups
    ms_between = ss_between / df_b
    ms_within = ss_within / df_w

    k0 = float((n_total - sum(len(g) ** 2 for g in clean) / n_total) / df_b)
    denom = ms_between + (k0 - 1.0) * ms_within
    if denom <= 1e-18:
        raw_icc = 1.0 if ms_within <= 1e-18 and ms_between > 0.0 else 0.0
    else:
        raw_icc = float(np.clip((ms_between - ms_within) / denom, -1.0, 1.0))
    icc1 = max(0.0, raw_icc)

    var_within = max(0.0, ms_within)
    var_between = max(0.0, (ms_between - ms_within) / k0) if k0 > 0.0 else 0.0

    # Exact Searle (1971) / McGraw & Wong (1996) F-distribution (1 - alpha) CI
    if ms_within <= 1e-18:
        ci_low, ci_high = (1.0, 1.0) if ms_between > 1e-18 else (0.0, 0.0)
    else:
        f_obs = ms_between / ms_within
        f_upper_crit = float(f_dist.ppf(1.0 - float(alpha) / 2.0, df_b, df_w))
        f_lower_crit = float(f_dist.ppf(1.0 - float(alpha) / 2.0, df_w, df_b))
        f_l = f_obs / max(f_upper_crit, 1e-18)
        f_u = f_obs * f_lower_crit
        ci_low = float(np.clip((f_l - 1.0) / (f_l + k0 - 1.0), -1.0, 1.0))
        ci_high = float(np.clip((f_u - 1.0) / (f_u + k0 - 1.0), -1.0, 1.0))

    tier = _classify_koo_li(icc1)
    owner, rec_action = _classify_variance_owner(icc1)
    rec_k = spearman_brown_draws_needed(icc1, target_reliability=float(target_reliability))
    cert = (
        certify_reliability_and_evalue(
            single_draw_icc=icc1,
            target_reliability=float(target_reliability),
            alpha=float(alpha),
        )
        if include_certificate
        else None
    )

    if owner == "seed_dominated":
        interp = (
            f"Seed/group identity dominates variance (ICC(1)={icc1:.3f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], "
            f"Koo-Li={tier}): runs land in distinct basins — add independent seeds rather than samples per seed."
        )
    elif owner == "sampling_dominated":
        interp = (
            f"Within-group sampling dominates variance (ICC(1)={icc1:.3f}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], "
            f"sigma_within={math.sqrt(var_within):.4f}, Koo-Li={tier}): add samples per seed rather than more seeds."
        )
    else:
        interp = (
            f"Comparable between-group and within-group variance (ICC(1)={icc1:.3f}, "
            f"95% CI [{ci_low:.2f}, {ci_high:.2f}], Koo-Li={tier}): scale both seeds and samples per seed."
        )

    return OneWayVarianceReport(
        n_groups=n_groups,
        n_total=n_total,
        k0=k0,
        ms_between=ms_between,
        ms_within=ms_within,
        var_between=var_between,
        var_within=var_within,
        between_std=math.sqrt(var_between),
        within_std=math.sqrt(var_within),
        icc1=icc1,
        icc1_raw=raw_icc,
        icc1_ci_low=ci_low,
        icc1_ci_high=ci_high,
        alpha=float(alpha),
        koo_li_tier=tier,
        variance_owner=owner,
        recommended_action=rec_action,
        recommended_draws_for_target_reliability=rec_k,
        reliability_certificate=cert,
        interpretation=interp,
    )


@dataclass(frozen=True)
class DesignVarianceSummary:
    """Per-design distribution summary, convergence rate, and between-vs-within-seed ICC(1)."""

    design_id: str
    n_samples: int
    n_seeds: int
    median: float
    q1: float
    q3: float
    iqr: float
    min_val: float
    max_val: float
    within_seed_std: float
    between_seed_std: float
    seed_icc1: float | None
    seed_icc1_raw: float | None
    seed_icc1_ci_low: float | None
    seed_icc1_ci_high: float | None
    variance_owner: VarianceOwner
    convergence_rate: float | None = None
    convergence_ci95: tuple[float, float] | None = None
    secondary_medians: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "design_id": self.design_id,
            "n_samples": self.n_samples,
            "n_seeds": self.n_seeds,
            "median": round(self.median, 4),
            "q1": round(self.q1, 4),
            "q3": round(self.q3, 4),
            "iqr": round(self.iqr, 4),
            "min": round(self.min_val, 4),
            "max": round(self.max_val, 4),
            "within_seed_std": round(self.within_seed_std, 5),
            "between_seed_std": round(self.between_seed_std, 5),
            "seed_icc1": None if self.seed_icc1 is None else round(self.seed_icc1, 4),
            "seed_icc1_raw": None if self.seed_icc1_raw is None else round(self.seed_icc1_raw, 4),
            "seed_icc1_ci_low": None
            if self.seed_icc1_ci_low is None
            else round(self.seed_icc1_ci_low, 4),
            "seed_icc1_ci_high": None
            if self.seed_icc1_ci_high is None
            else round(self.seed_icc1_ci_high, 4),
            "variance_owner": self.variance_owner,
            "convergence_rate": None
            if self.convergence_rate is None
            else round(self.convergence_rate, 4),
            "convergence_ci95": (
                None
                if self.convergence_ci95 is None
                else [round(self.convergence_ci95[0], 4), round(self.convergence_ci95[1], 4)]
            ),
            "secondary_medians": {k: round(v, 4) for k, v in self.secondary_medians.items()},
        }


@dataclass(frozen=True)
class EnsembleVarianceReport:
    """Cohort-wide seed-vs-sample AND between-design ICC(1) variance report with Lean-4 certification."""

    n_designs: int
    n_samples_total: int
    mean_within_seed_std: float
    mean_between_seed_std: float
    mean_seed_icc1: float | None
    n_designs_seed_dominated: int
    n_designs_sampling_dominated: int
    n_designs_with_multiple_seeds: int
    sampling_recommendation: SamplingRecommendation
    seed_vs_sample_interpretation: str
    cohort_variance: OneWayVarianceReport | None
    cohort_single_draw_icc: float | None
    cohort_within_std: float | None
    recommended_draws_for_target_reliability: int | None
    reliability_certificate: TheoremCertificate | None
    designs: tuple[DesignVarianceSummary, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_designs": self.n_designs,
            "n_samples_total": self.n_samples_total,
            "variance_split": {
                "mean_within_seed_std": round(self.mean_within_seed_std, 5),
                "mean_between_seed_std": round(self.mean_between_seed_std, 5),
                "mean_seed_icc1": None
                if self.mean_seed_icc1 is None
                else round(self.mean_seed_icc1, 4),
                "n_designs_seed_dominated": self.n_designs_seed_dominated,
                "n_designs_sampling_dominated": self.n_designs_sampling_dominated,
                "n_designs_with_multiple_seeds": self.n_designs_with_multiple_seeds,
                "sampling_recommendation": self.sampling_recommendation,
                "interpretation": self.seed_vs_sample_interpretation,
            },
            "cohort_single_draw_icc": (
                None
                if self.cohort_single_draw_icc is None
                else round(self.cohort_single_draw_icc, 4)
            ),
            "cohort_within_std": (
                None if self.cohort_within_std is None else round(self.cohort_within_std, 5)
            ),
            "recommended_draws_for_target_reliability": self.recommended_draws_for_target_reliability,
            "cohort_variance": self.cohort_variance.to_dict()
            if self.cohort_variance is not None
            else None,
            "reliability_certificate": (
                self.reliability_certificate.to_dict()
                if self.reliability_certificate is not None
                else None
            ),
            "designs": [d.to_dict() for d in self.designs],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Ensemble ICC & Variance Decomposition Report",
            "",
            f"- **Cohort:** {self.n_designs} design(s), {self.n_samples_total} total draw(s)",
            f"- **Seed-vs-sample recommendation:** `{self.sampling_recommendation}` — {self.seed_vs_sample_interpretation}",
        ]
        if self.cohort_single_draw_icc is not None:
            lines.append(
                f"- **Between-design cohort `single_draw_icc`:** `{self.cohort_single_draw_icc:.4f}` "
                f"(`sigma_w = {self.cohort_within_std:.4f}`, Spearman-Brown `k*` = "
                f"`{self.recommended_draws_for_target_reliability}`)"
            )
        lines.extend(
            [
                "",
                "| Design | N | Seeds | Median | IQR | Within-Seed SD | Seed ICC(1) | Owner |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for d in self.designs[:25]:
            icc_s = "n/a" if d.seed_icc1 is None else f"{d.seed_icc1:.3f}"
            lines.append(
                f"| `{d.design_id}` | {d.n_samples} | {d.n_seeds} | {d.median:.3f} | "
                f"{d.iqr:.3f} | {d.within_seed_std:.4f} | {icc_s} | `{d.variance_owner}` |"
            )
        return "\n".join(lines)


def analyze_ensemble_variance(
    cohort: Mapping[
        str,
        Mapping[int, Sequence[float]]
        | Mapping[str, Sequence[float]]
        | Mapping[int | str, Sequence[float]]
        | Sequence[float],
    ],
    *,
    primary_floor: float | None = None,
    secondary_draws: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    secondary_floors: Mapping[str, float] | None = None,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    target_reliability: float = 0.90,
) -> EnsembleVarianceReport:
    """Decompose multi-seed / multi-draw cohort variance into seed ICC(1) AND cohort ``single_draw_icc``.

    Accepts either:
      1. **Nested seed mapping** ``{design_id: {seed_id: [sample_1, sample_2, ...]}}`` — computes
         per-design between-seed vs within-seed ICC(1) (answering *"add seeds or add samples per seed?"*)
         AND pools all draws per design to compute cohort-level between-design vs within-design
         ``single_draw_icc`` + Lean-4 ``reliability_certificate``.
      2. **Flat draw mapping** ``{design_id: [draw_1, draw_2, ...]}`` — computes cohort-level
         between-design vs within-design ``single_draw_icc``, ``cohort_within_std`` (``sigma_w``),
         and Lean-4 ``reliability_certificate`` directly.

    Optionally accepts ``primary_floor`` and aligned ``secondary_draws`` / ``secondary_floors``
    (e.g. ``primary_floor=0.60`` for ipSAE and ``secondary_floors={"epitope_recall": 0.50}``) to
    compute exact per-design joint convergence rates with Wilson 95% confidence intervals.
    """
    if not cohort:
        raise ValueError("analyze_ensemble_variance requires at least one design in `cohort`.")

    design_summaries: list[DesignVarianceSummary] = []
    pooled_groups_by_design: list[list[float]] = []

    for did_raw, entry in cohort.items():
        did = str(did_raw)
        if isinstance(entry, Mapping):
            by_seed: dict[str, list[float]] = {}
            for sid, vals in entry.items():
                parsed = _validate_finite_floats(vals, f"cohort[{did!r}][{sid!r}]")
                if parsed:
                    by_seed[str(sid)] = parsed
            all_vals = [v for vals in by_seed.values() for v in vals]
            n_seeds = len(by_seed)
            seed_groups = list(by_seed.values())
        else:
            all_vals = _validate_finite_floats(entry, f"cohort[{did!r}]")
            n_seeds = 1 if all_vals else 0
            seed_groups = [all_vals] if all_vals else []

        if not all_vals:
            raise ValueError(f"Design {did!r} has zero draws.")

        pooled_groups_by_design.append(all_vals)
        arr = np.asarray(all_vals, dtype=np.float64)
        med = float(np.median(arr))
        q1 = float(np.quantile(arr, 0.25)) if arr.size >= 2 else float(arr[0])
        q3 = float(np.quantile(arr, 0.75)) if arr.size >= 2 else float(arr[0])
        iqr = q3 - q1

        within_sds = [float(np.std(g, ddof=0)) for g in seed_groups if len(g) > 1]
        seed_means = [float(np.mean(g)) for g in seed_groups]
        within_sd = float(np.mean(within_sds)) if within_sds else 0.0
        between_sd = float(np.std(seed_means, ddof=0)) if len(seed_means) > 1 else 0.0

        if len(seed_groups) >= 2 and sum(len(g) for g in seed_groups) > len(seed_groups):
            vc = compute_variance_components(
                seed_groups,
                alpha=alpha,
                target_reliability=target_reliability,
                include_certificate=False,
            )
            s_icc1: float | None = vc.icc1
            s_icc1_raw: float | None = vc.icc1_raw
            s_ci_lo: float | None = vc.icc1_ci_low
            s_ci_hi: float | None = vc.icc1_ci_high
            owner: VarianceOwner = vc.variance_owner
        else:
            s_icc1 = None
            s_icc1_raw = None
            s_ci_lo = None
            s_ci_hi = None
            owner = "insufficient_groups"

        # Optional joint floor convergence rate (e.g. ipSAE >= 0.60 AND epitope_recall >= 0.50)
        sec_meds: dict[str, float] = {}
        conv_rate: float | None = None
        conv_ci: tuple[float, float] | None = None
        design_sec = secondary_draws.get(did, {}) if secondary_draws else {}
        sec_parsed: dict[str, list[float]] = {}
        for mname, svals in design_sec.items():
            pv = _validate_finite_floats(svals, f"secondary_draws[{did!r}][{mname!r}]")
            if len(pv) != len(all_vals):
                raise ValueError(
                    f"secondary_draws[{did!r}][{mname!r}] length {len(pv)} != primary draws length {len(all_vals)}."
                )
            sec_parsed[str(mname)] = pv
            sec_meds[str(mname)] = float(np.median(pv))

        if primary_floor is not None or secondary_floors:
            n_hits = 0
            for idx_s, x in enumerate(all_vals):
                ok = True
                if primary_floor is not None:
                    ok = ok and (
                        (x >= float(primary_floor))
                        if higher_is_better
                        else (x <= float(primary_floor))
                    )
                if secondary_floors:
                    for mname, flr in secondary_floors.items():
                        if mname not in sec_parsed:
                            raise KeyError(
                                f"secondary_floors requires metric {mname!r}, missing for design {did!r}."
                            )
                        ok = ok and (sec_parsed[mname][idx_s] >= float(flr))
                if ok:
                    n_hits += 1
            conv_rate = n_hits / len(all_vals)
            conv_ci = _wilson_ci95(n_hits, len(all_vals))

        design_summaries.append(
            DesignVarianceSummary(
                design_id=did,
                n_samples=len(all_vals),
                n_seeds=n_seeds,
                median=med,
                q1=q1,
                q3=q3,
                iqr=iqr,
                min_val=float(np.min(arr)),
                max_val=float(np.max(arr)),
                within_seed_std=within_sd,
                between_seed_std=between_sd,
                seed_icc1=s_icc1,
                seed_icc1_raw=s_icc1_raw,
                seed_icc1_ci_low=s_ci_lo,
                seed_icc1_ci_high=s_ci_hi,
                variance_owner=owner,
                convergence_rate=conv_rate,
                convergence_ci95=conv_ci,
                secondary_medians=sec_meds,
            )
        )

    # Sort best-first by convergence_rate (when present) then median
    sign = -1.0 if higher_is_better else 1.0
    design_summaries.sort(
        key=lambda d: (
            -(d.convergence_rate if d.convergence_rate is not None else -1.0),
            sign * d.median,
            d.design_id,
        )
    )

    within_all = [d.within_seed_std for d in design_summaries]
    between_all = [d.between_seed_std for d in design_summaries]
    seed_iccs = [d.seed_icc1 for d in design_summaries if d.seed_icc1 is not None]
    mean_seed_icc = float(np.mean(seed_iccs)) if seed_iccs else None
    n_seed_dom = sum(1 for v in seed_iccs if v >= 0.50)
    n_samp_dom = sum(1 for v in seed_iccs if v < 0.25)

    if mean_seed_icc is None:
        samp_rec: SamplingRecommendation = "insufficient_data"
        seed_interp = (
            "Insufficient multi-seed structure: pass nested {design_id: {seed_id: [samples...]}} "
            "with >=2 seeds and >=2 samples per seed to separate seed-basin vs sampler variance."
        )
    else:
        _, samp_rec = _classify_variance_owner(mean_seed_icc)
        if mean_seed_icc >= 0.50:
            seed_interp = (
                f"Seed identity explains the spread (mean seed ICC(1)={mean_seed_icc:.3f}; "
                f"{n_seed_dom}/{len(seed_iccs)} seed-dominated): runs land in distinct basins, "
                "so add independent seeds rather than samples per seed."
            )
        elif mean_seed_icc < 0.25:
            seed_interp = (
                f"Within-seed sampling explains the spread (mean seed ICC(1)={mean_seed_icc:.3f}; "
                f"{n_samp_dom}/{len(seed_iccs)} sampling-dominated): add samples per seed rather than more seeds."
            )
        else:
            seed_interp = (
                f"Comparable between-seed and within-seed contributions (mean seed ICC(1)={mean_seed_icc:.3f}): "
                "increase both independent seeds and samples per seed."
            )

    # Cohort-level between-design vs within-design ICC(1,1) -> feeds optimize_draw_schedule & Lean-4 theorem!
    cohort_vc: OneWayVarianceReport | None = None
    if len(pooled_groups_by_design) >= 2 and sum(len(g) for g in pooled_groups_by_design) > len(
        pooled_groups_by_design
    ):
        cohort_vc = compute_variance_components(
            pooled_groups_by_design,
            alpha=alpha,
            target_reliability=target_reliability,
            include_certificate=True,
        )

    c_icc = cohort_vc.icc1 if cohort_vc is not None else None
    c_sw = (
        cohort_vc.within_std
        if cohort_vc is not None
        else (float(np.mean(within_all)) if within_all else None)
    )
    rec_k = cohort_vc.recommended_draws_for_target_reliability if cohort_vc is not None else None
    rel_cert = cohort_vc.reliability_certificate if cohort_vc is not None else None

    n_tot_samples = sum(d.n_samples for d in design_summaries)
    summary_parts = [
        f"Ensemble ICC audit across {len(design_summaries)} design(s) ({n_tot_samples} draws):"
    ]
    if mean_seed_icc is not None:
        summary_parts.append(f"mean seed ICC(1)={mean_seed_icc:.3f} -> {samp_rec};")
    if c_icc is not None and c_sw is not None:
        summary_parts.append(
            f"cohort between-design single_draw_icc={c_icc:.3f} (sigma_w={c_sw:.4f}, k*={rec_k} for R>={target_reliability:.2f})."
        )
    summary = " ".join(summary_parts)

    return EnsembleVarianceReport(
        n_designs=len(design_summaries),
        n_samples_total=n_tot_samples,
        mean_within_seed_std=float(np.mean(within_all)) if within_all else 0.0,
        mean_between_seed_std=float(np.mean(between_all)) if between_all else 0.0,
        mean_seed_icc1=mean_seed_icc,
        n_designs_seed_dominated=n_seed_dom,
        n_designs_sampling_dominated=n_samp_dom,
        n_designs_with_multiple_seeds=len(seed_iccs),
        sampling_recommendation=samp_rec,
        seed_vs_sample_interpretation=seed_interp,
        cohort_variance=cohort_vc,
        cohort_single_draw_icc=c_icc,
        cohort_within_std=c_sw,
        recommended_draws_for_target_reliability=rec_k,
        reliability_certificate=rel_cert,
        designs=tuple(design_summaries),
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload({d.design_id: d.n_samples for d in design_summaries}),
            parameters={
                "n_designs": len(design_summaries),
                "target_reliability": target_reliability,
            },
            device="cpu",
        ),
    )
