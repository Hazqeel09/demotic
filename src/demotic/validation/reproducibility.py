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

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import wilson_ci95 as _wilson_ci95
from demotic.theorems import TheoremCertificate, certify_reliability_and_evalue

ReproducibilityVerdict = Literal["deterministic", "stochastic_reliable", "stochastic_noisy"]
FloorDirection = Literal[">=", "<="]


def _flatten_numeric_output(out: Any, prefix: str = "") -> dict[str, float]:
    """Extract numeric scalar(s) from a float, dict, or Demotic report (via ``to_dict()``)."""
    if isinstance(out, (int, float, np.integer, np.floating)) and not isinstance(out, bool):
        return {prefix or "score": float(out)}
    if hasattr(out, "to_dict") and callable(out.to_dict):
        out = out.to_dict()
    if isinstance(out, Mapping):
        flat: dict[str, float] = {}
        for k, v in out.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                if math.isfinite(float(v)):
                    flat[key] = float(v)
            elif isinstance(v, Mapping):
                flat.update(_flatten_numeric_output(v, prefix=key))
        return flat
    raise TypeError(
        f"Expected scorer to return a float, Mapping, or object with .to_dict(), got {type(out).__name__}."
    )


def _compute_variance_components(matrix: np.ndarray) -> tuple[float | None, float | None, float | None]:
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
            "variance_decomposition": {k: v.to_dict() for k, v in self.variance_decomposition.items()},
            "reliability_certificate": (
                self.reliability_certificate.to_dict() if self.reliability_certificate is not None else None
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
            lines.extend([
                "",
                "| Metric | Deterministic | Max |d| | Mean |d| | MDD_95 | ICC(1,1) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ])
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
            common_keys = set(flat.keys()) if common_keys is None else (common_keys & set(flat.keys()))
        raw_runs.append(item_runs)

    assert common_keys is not None and len(common_keys) > 0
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

    if all_det or all_tol:
        verdict: ReproducibilityVerdict = "deterministic"
        summary = (
            f"`{name}` is reproducible across {n_repeats} repeats "
            f"(max |d|={worst.max_abs_delta:.3g}, exact match={100.0 * worst.identical_pair_fraction:.1f}%)."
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
                None if self.convergence_ci95_high is None else round(self.convergence_ci95_high, 4),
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
class EnsembleScoreReport:
    """Generic multi-draw ensemble scoring report for any stochastic model or biophysical scorer."""

    fn_name: str
    n_draws: int
    metrics: dict[str, EnsembleMetricStats]
    joint_convergence_rate: float | None
    joint_convergence_ci95: tuple[float, float] | None
    floors: dict[str, tuple[FloorDirection, float]] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "fn_name": self.fn_name,
            "n_draws": self.n_draws,
            "joint_convergence_rate": (
                None
                if self.joint_convergence_rate is None
                else round(self.joint_convergence_rate, 4)
            ),
            "joint_convergence_ci95": (
                None
                if self.joint_convergence_ci95 is None
                else [round(self.joint_convergence_ci95[0], 4), round(self.joint_convergence_ci95[1], 4)]
            ),
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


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

    prov = capture_provenance(
        parameters={"fn_name": name, "n": n, "base_seed": base_seed, "floors": floor_map},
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
class AnytimeSequentialStatus:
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

    def to_dict(self) -> dict[str, object]:
        return {
            "monitor_name": self.monitor_name,
            "alpha": self.alpha,
            "ville_threshold": round(self.ville_threshold, 4),
            "n_steps": self.n_steps,
            "current_e_process": round(self.current_e_process, 6),
            "max_e_process": round(self.max_e_process, 6),
            "anytime_p_value": round(self.anytime_p_value, 6),
            "rejected_null": self.rejected_null,
            "step_e_values": [round(e, 6) for e in self.step_e_values],
            "certificate": self.certificate.to_dict(),
            "summary": self.summary,
        }


class AnytimeSequentialMonitor:
    """Stateful anytime-valid e-process for sequential campaign monitoring without peeking inflation.

    Backed by ``Formal/Stats/Reliability.lean`` (Ville's maximal inequality):
    for any sequence of conditional e-values ``E_t >= 0`` with ``E_{H0}[E_t | F_{t-1}] <= 1``,
    the multiplicative wealth process ``M_t = prod_{s<=t} E_s`` satisfies
    ``P_{H0}(exists t >= 1: M_t >= 1 / alpha) <= alpha`` for **arbitrary data-dependent stopping**.
    """

    def __init__(self, *, name: str = "sequential_monitor", alpha: float = 0.05) -> None:
        if not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
        self.name = str(name)
        self.alpha = float(alpha)
        self._e_values: list[float] = []
        self._m_values: list[float] = []
        self._current_m: float = 1.0

    def update_e_value(self, e_value: float) -> AnytimeSequentialStatus:
        """Record a pre-computed valid e-value ``E_t >= 0`` (with ``E_{H0}[E_t | F_{t-1}] <= 1``)."""
        ev = float(e_value)
        if not math.isfinite(ev) or ev < 0.0:
            raise ValueError(f"e_value must be finite and >= 0, got {e_value!r}.")
        self._e_values.append(ev)
        self._current_m *= ev
        self._m_values.append(self._current_m)
        return self.status()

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
            raise ValueError(f"Need 0 <= n_pass <= n_total with n_total > 0, got {n_pass}/{n_total}.")
        if not (0.0 < null_rate < alt_rate < 1.0):
            raise ValueError(f"Need 0 < null_rate < alt_rate < 1, got {null_rate}, {alt_rate}.")
        log_e = (
            n_pass * math.log(alt_rate / null_rate)
            + (n_total - n_pass) * math.log((1.0 - alt_rate) / (1.0 - null_rate))
        )
        return self.update_e_value(math.exp(min(log_e, 500.0)))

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
        centered = (arr - float(null_threshold)) if higher_is_better else (float(null_threshold) - arr)
        lam = float(alt_margin) / (float(sigma) ** 2)
        log_e = float(lam * np.sum(centered) - 0.5 * arr.size * (lam**2) * (float(sigma) ** 2))
        return self.update_e_value(math.exp(min(log_e, 500.0)))

    def status(self) -> AnytimeSequentialStatus:
        """Return current anytime-valid status backed by ``Formal/Stats/Reliability.lean``."""
        evs = self._e_values if self._e_values else [1.0]
        cert = certify_reliability_and_evalue(
            e_values=evs,
            alpha=self.alpha,
            n_peeks=max(1, len(self._e_values)),
        )
        max_m = max(self._m_values) if self._m_values else 1.0
        ville_thr = 1.0 / self.alpha
        rejected = max_m >= ville_thr
        p_any = min(1.0, 1.0 / max(max_m, 1e-12))
        if rejected:
            summary = (
                f"ANYTIME-VALID REJECTION at step {len(self._e_values)}: max M_t={max_m:.3f} >= "
                f"1/alpha={ville_thr:.1f} (anytime p={p_any:.4g} <= {self.alpha}; safe under unlimited peeking)."
            )
        else:
            summary = (
                f"Continue collecting evidence ({len(self._e_values)} step(s)): max M_t={max_m:.3f} < "
                f"1/alpha={ville_thr:.1f} (anytime p={p_any:.4g})."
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
        )
