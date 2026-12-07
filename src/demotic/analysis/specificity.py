"""Binder specificity margin analysis (`Δ_spec = score_target - max(score_off_target)`).

Quantifies on-target vs off-target selectivity across homologs, paralogs, or non-specific
polyreactivity decoys. Accepts either:
- Precomputed scalar scores or multi-draw score arrays (propagating bootstrap 95% CI on Δ_spec), OR
- ``Pose`` / ``PredictedComplex`` objects evaluated automatically via a user-supplied ``scorer``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import TheoremCertificate, certify_selectivity_barrier

SpecificityVerdict = Literal["specific", "marginal", "promiscuous_or_off_target"]


@dataclass(frozen=True)
class SpecificityMarginReport:
    """Quantitative selectivity margin between an intended target and off-target decoys."""

    target_name: str
    metric_name: str
    higher_is_better: bool
    target_score: float
    worst_off_target: str
    worst_off_target_score: float
    delta_spec: float  # oriented so > 0 ALWAYS means target beats worst off-target
    mean_margin: float  # oriented so > 0 means target beats average off-target
    z_margin: float | None  # margin / noise_floor (off-target std or supplied scorer noise)
    delta_spec_ci95: tuple[float, float] | None
    verdict: SpecificityVerdict
    explanation: str
    off_target_scores: dict[str, float] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None
    selectivity_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "metric_name": self.metric_name,
            "higher_is_better": self.higher_is_better,
            "target_score": round(self.target_score, 4),
            "worst_off_target": self.worst_off_target,
            "worst_off_target_score": round(self.worst_off_target_score, 4),
            "delta_spec": round(self.delta_spec, 4),
            "mean_margin": round(self.mean_margin, 4),
            "z_margin": None if self.z_margin is None else round(self.z_margin, 3),
            "delta_spec_ci95": (
                None
                if self.delta_spec_ci95 is None
                else [round(self.delta_spec_ci95[0], 4), round(self.delta_spec_ci95[1], 4)]
            ),
            "verdict": self.verdict,
            "explanation": self.explanation,
            "off_target_scores": {k: round(v, 4) for k, v in self.off_target_scores.items()},
            "selectivity_certificate": (
                self.selectivity_certificate.to_dict()
                if self.selectivity_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        ci_str = (
            f" (95% CI `[{self.delta_spec_ci95[0]:+.4f}, {self.delta_spec_ci95[1]:+.4f}]`)"
            if self.delta_spec_ci95 is not None
            else ""
        )
        lines = [
            f"# Demotic Specificity Margin: `{self.target_name}` (`{self.metric_name}`)",
            "",
            f"**Verdict:** `{self.verdict.upper()}` — {self.explanation}",
            f"- **On-Target Score:** `{self.target_score:.4f}`",
            f"- **Worst Off-Target:** `{self.worst_off_target}` (`{self.worst_off_target_score:.4f}`)",
            f"- **Specificity Margin (`Delta_spec`):** `{self.delta_spec:+.4f}`{ci_str} (mean margin `{self.mean_margin:+.4f}`)",
        ]
        if self.z_margin is not None:
            lines.append(f"- **Noise-Normalized Margin (`Z_spec`):** `{self.z_margin:+.2f}`")
        if self.selectivity_certificate is not None:
            lines.append(
                f"- **Hopfield Selectivity Certificate:** {self.selectivity_certificate.to_markdown()}"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _eval_samples(
    obj: Any,
    scorer: Callable[[Any], float | Sequence[float]] | None,
) -> np.ndarray:
    val = scorer(obj) if scorer is not None else obj
    if isinstance(val, (int, float, np.integer, np.floating)):
        return np.array([float(val)], dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Specificity scores must be non-empty finite numbers.")
    return arr


def compute_specificity_margin(
    on_target: Any,
    off_targets: Mapping[str, Any] | Sequence[Any],
    *,
    scorer: Callable[[Any], float | Sequence[float]] | None = None,
    higher_is_better: bool = True,
    metric_name: str = "score",
    target_name: str = "target",
    min_margin: float = 0.10,
    scorer_noise_std: float | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    single_site_kd_ratio: float | None = None,
    current_valency: int = 1,
    theta_on: float = 0.90,
    theta_off: float = 0.01,
) -> SpecificityMarginReport:
    """Compute oriented specificity margin ``Delta_spec`` between on-target and off-target complexes.

    ``Delta_spec`` is always oriented so positive values indicate selective preference for the
    intended target over the strongest cross-reactive off-target:
    - When ``higher_is_better=True`` (e.g. ipSAE, Sc): ``score_target - max(score_off_target)``.
    - When ``higher_is_better=False`` (e.g. dG_separated): ``min(score_off_target) - score_target``.
    """
    if isinstance(off_targets, Mapping):
        off_map = {str(k): v for k, v in off_targets.items()}
    else:
        off_map = {
            getattr(v, "name", None) or f"off_target_{i + 1}": v for i, v in enumerate(off_targets)
        }
    if not off_map:
        raise ValueError("compute_specificity_margin requires at least one off-target.")

    t_samples = _eval_samples(on_target, scorer)
    off_samples = {k: _eval_samples(v, scorer) for k, v in off_map.items()}

    sign = 1.0 if higher_is_better else -1.0
    t_med = float(np.median(t_samples))
    off_meds = {k: float(np.median(arr)) for k, arr in off_samples.items()}

    # Worst off-target has the HIGHEST oriented score (most binder-like)
    worst_name = max(off_meds.keys(), key=lambda k: sign * off_meds[k])
    worst_score = off_meds[worst_name]
    delta_spec = sign * (t_med - worst_score)
    mean_off = float(np.mean(list(off_meds.values())))
    mean_margin = sign * (t_med - mean_off)

    # Bootstrap 95% CI on Delta_spec whenever multi-draw samples are available
    ci95: tuple[float, float] | None = None
    has_multi = len(t_samples) > 1 or any(len(a) > 1 for a in off_samples.values())
    if has_multi and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boots = np.empty(n_bootstrap, dtype=np.float64)
        off_arrays = list(off_samples.values())
        for b in range(n_bootstrap):
            tb = float(np.median(t_samples[rng.integers(0, len(t_samples), size=len(t_samples))]))
            ob_max = max(
                sign * float(np.median(arr[rng.integers(0, len(arr), size=len(arr))]))
                for arr in off_arrays
            )
            boots[b] = sign * tb - ob_max
        ci95 = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))

    # Noise-normalized margin
    noise_scale: float | None = None
    if scorer_noise_std is not None and scorer_noise_std > 1e-12:
        noise_scale = float(scorer_noise_std) * np.sqrt(2.0)
    elif len(off_meds) >= 2:
        off_std = float(np.std(list(off_meds.values()), ddof=1))
        if off_std > 1e-12:
            noise_scale = off_std
    z_margin = (delta_spec / noise_scale) if noise_scale is not None else None

    if delta_spec <= 0.0:
        verdict: SpecificityVerdict = "promiscuous_or_off_target"
        explanation = (
            f"Off-target `{worst_name}` ({worst_score:.3f}) matches or outperforms on-target "
            f"`{target_name}` ({t_med:.3f}); negative specificity margin ({delta_spec:+.3f})."
        )
    elif delta_spec < min_margin or (ci95 is not None and ci95[0] <= 0.0):
        verdict = "marginal"
        explanation = (
            f"Positive but narrow specificity margin ({delta_spec:+.3f} vs worst off-target "
            f"`{worst_name}`; target floor {min_margin:.3f}). Run negative-design mutations or "
            "more replicates to confirm selectivity."
        )
    else:
        verdict = "specific"
        explanation = (
            f"Selective for `{target_name}` over all {len(off_meds)} off-target(s) "
            f"(Delta_spec={delta_spec:+.3f} vs `{worst_name}`)."
        )

    sel_cert: TheoremCertificate | None = None
    if single_site_kd_ratio is not None:
        sel_cert = certify_selectivity_barrier(
            single_site_kd_ratio=single_site_kd_ratio,
            theta_on=theta_on,
            theta_off=theta_off,
            current_valency=current_valency,
        )

    prov = capture_provenance(
        input_sha256=hash_payload({"target": t_med, "off_targets": off_meds}),
        parameters={
            "metric_name": metric_name,
            "higher_is_better": higher_is_better,
            "min_margin": min_margin,
            "n_off_targets": len(off_meds),
        },
        device="cpu",
    )
    return SpecificityMarginReport(
        target_name=target_name,
        metric_name=metric_name,
        higher_is_better=higher_is_better,
        target_score=t_med,
        worst_off_target=worst_name,
        worst_off_target_score=worst_score,
        delta_spec=delta_spec,
        mean_margin=mean_margin,
        z_margin=z_margin,
        delta_spec_ci95=ci95,
        verdict=verdict,
        explanation=explanation,
        off_target_scores=off_meds,
        provenance=prov,
        selectivity_certificate=sel_cert,
    )
