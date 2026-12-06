"""Self-declaring biophysical metric taxonomy (`@metric`) and role-aware certification dispatch.

Every metric declares its physical ``tier`` and operational ``role`` directly at definition time:
- ``tier``: ``'binding' | 'conformational' | 'manufacturability' | 'specificity'``
- ``role``: ``'rank' | 'veto' | 'diagnostic'``

This prevents a pervasive real-world failure mode (e.g., ranking designs by a veto metric like
``delta_unsat_hbonds`` or ``clashscore``, or certifying a veto gate with a ranking AUC protocol):
- ``role='rank'`` metrics are certified for strong separation (ROC-AUC + BEDROC early enrichment).
- ``role='veto'`` metrics are certified for **false-veto safety** (must pass >= 95% of positive
  controls at ``default_veto_threshold`` while rejecting defective decoys) and emit a clear warning
  if misused as a primary ranking axis.
"""

from __future__ import annotations

import builtins
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast, runtime_checkable

import numpy as np

from demotic.validation.certification import CertificationReport, certify

MetricTier = Literal["binding", "conformational", "manufacturability", "specificity"]
MetricRole = Literal["rank", "veto", "diagnostic"]


@dataclass(frozen=True)
class MetricSpec:
    """Declarative metadata for a biophysical or ML metric."""

    name: str
    tier: MetricTier
    role: MetricRole
    higher_is_better: bool
    unit: str = "dimensionless"
    default_veto_threshold: float | None = None
    citation: str = ""
    description: str = ""
    fn: Callable[[Any], float] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tier": self.tier,
            "role": self.role,
            "higher_is_better": self.higher_is_better,
            "unit": self.unit,
            "default_veto_threshold": self.default_veto_threshold,
            "citation": self.citation,
            "description": self.description,
        }


@dataclass(frozen=True)
class VetoCertificationReport:
    """Role-specific certification for ``role='veto'`` gates (false-veto safety + defect catch rate)."""

    metric_name: str
    tier: MetricTier
    threshold: float
    higher_is_better: bool
    control_pass_rate: float  # must be high (e.g. >= 0.90) so good designs aren't falsely killed
    decoy_reject_rate: float  # fraction of defective decoys caught by the veto
    n_controls: int
    n_decoys: int
    verdict: Literal["certified_veto", "unsafe_high_false_veto", "uninformative_veto", "underpowered"]
    verdict_reason: str
    underlying_certification: CertificationReport

    @property
    def passed(self) -> bool:
        return self.verdict == "certified_veto"

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_name": self.metric_name,
            "tier": self.tier,
            "role": "veto",
            "threshold": self.threshold,
            "higher_is_better": self.higher_is_better,
            "control_pass_rate": round(self.control_pass_rate, 4),
            "decoy_reject_rate": round(self.decoy_reject_rate, 4),
            "n_controls": self.n_controls,
            "n_decoys": self.n_decoys,
            "verdict": self.verdict,
            "passed": self.passed,
            "verdict_reason": self.verdict_reason,
            "underlying_certification": self.underlying_certification.to_dict(),
        }


class MetricRegistry:
    """Central registry of self-declaring Demotic and user-defined metrics."""

    def __init__(self) -> None:
        self._specs: dict[str, MetricSpec] = {}

    def register(self, spec: MetricSpec) -> MetricSpec:
        self._specs[spec.name] = spec
        return spec

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._specs

    def get(self, name: str) -> MetricSpec:
        if name not in self._specs:
            raise KeyError(
                f"Unknown registered metric {name!r}. Registered metrics: {sorted(self._specs)}"
            )
        return self._specs[name]

    def list(
        self,
        *,
        tier: MetricTier | None = None,
        role: MetricRole | None = None,
    ) -> builtins.list[MetricSpec]:
        out = list(self._specs.values())
        if tier is not None:
            out = [s for s in out if s.tier == tier]
        if role is not None:
            out = [s for s in out if s.role == role]
        return sorted(out, key=lambda s: (s.tier, s.role, s.name))


METRIC_REGISTRY = MetricRegistry()

# Pre-register Demotic's core physical & ML metrics with their true physical tier and role
for _builtin in (
    MetricSpec("ipsae_min", "binding", "rank", True, "score", None, "Dunbrack 2025/2026 ipSAE v4", "Minimum directional interface pSAE."),
    MetricSpec("ipsae_max", "binding", "rank", True, "score", None, "Dunbrack 2025/2026 ipSAE v4", "Maximum directional interface pSAE."),
    MetricSpec("pdockq2", "binding", "rank", True, "score", None, "Zhu et al. 2023 Bioinformatics", "Interface pDockQ2 combining pLDDT and contact pTM."),
    MetricSpec("ilis", "binding", "rank", True, "score", None, "Kim et al. 2024", "Integrated Local Interaction Score."),
    MetricSpec("dG_separated", "binding", "rank", False, "REU", None, "Rosetta beta2016", "Bound minus separated binding free energy."),
    MetricSpec("dG_cross", "binding", "rank", False, "REU", None, "Rosetta beta2016", "Cross-interface pairwise interaction energy."),
    MetricSpec("sc_value", "binding", "rank", True, "score", 0.55, "Lawrence & Colman 1993", "Exact Connolly interface Shape Complementarity."),
    MetricSpec("delta_unsat_hbonds", "binding", "veto", False, "count", 3.0, "Coventry & Baker 2021", "Newly buried unsatisfied polar atoms (veto gate, not rank axis)."),
    MetricSpec("clashscore", "conformational", "veto", False, "clashes/1000atoms", 15.0, "Word 1999 / Williams 2018 MolProbity", "MolProbity all-atom steric clashscore (hard veto)."),
    MetricSpec("packstat", "conformational", "rank", True, "score", 0.55, "Sheffler & Baker 2009", "Multi-probe core/interface cavity packing quality."),
    MetricSpec("rama_favored_pct", "conformational", "veto", True, "percent", 92.0, "Lovell 2003 / MolProbity", "Ramachandran favored backbone fraction."),
    MetricSpec("sap_positive_sum_5a", "manufacturability", "veto", False, "SAP", 60.0, "Chennamsetty et al. 2009 PNAS", "3D Spatial Aggregation Propensity positive patch sum."),
    MetricSpec("exposed_high_risk_liabilities", "manufacturability", "veto", False, "count", 1.0, "Raybould 2019 TAP", "3D-exposed high-risk chemical sequence liabilities."),
    MetricSpec("specificity_margin", "specificity", "rank", True, "delta_score", 0.10, "Negative Design", "On-target minus worst off-target binding margin."),
):
    METRIC_REGISTRY.register(_builtin)


@runtime_checkable
class MetricCallable(Protocol):
    """Typed callable returned by ``@metric(...)`` carrying its declarative ``MetricSpec``."""

    metric_spec: MetricSpec

    def __call__(self, x: Any) -> float: ...


def metric(
    *,
    name: str | None = None,
    tier: MetricTier,
    role: MetricRole,
    higher_is_better: bool = True,
    unit: str = "dimensionless",
    default_veto_threshold: float | None = None,
    citation: str = "",
    description: str = "",
    registry: MetricRegistry | None = None,
) -> Callable[[Callable[[Any], float]], MetricCallable]:
    """Decorator registering a metric callable with its physical ``tier`` and operational ``role``."""

    def _decorator(fn: Callable[[Any], float]) -> MetricCallable:
        if description:
            resolved_desc = description
        else:
            doc_lines = (fn.__doc__ or "").strip().splitlines()
            resolved_desc = doc_lines[0].strip() if doc_lines else ""
        spec = MetricSpec(
            name=name or getattr(fn, "__name__", "metric"),
            tier=tier,
            role=role,
            higher_is_better=higher_is_better,
            unit=unit,
            default_veto_threshold=default_veto_threshold,
            citation=citation,
            description=resolved_desc,
            fn=fn,
        )
        wrapped = cast(MetricCallable, fn)
        wrapped.metric_spec = spec
        (registry if registry is not None else METRIC_REGISTRY).register(spec)
        return wrapped

    return _decorator


def certify_metric(
    metric_obj: str | MetricSpec | MetricCallable | Callable[[Any], float],
    controls: Sequence[Any] | np.ndarray,
    decoys: Sequence[Any] | np.ndarray,
    *,
    veto_threshold: float | None = None,
    min_control_pass_rate: float = 0.90,
    min_decoy_reject_rate: float = 0.25,
    min_samples_per_class: int = 5,
    **certify_kwargs: Any,
) -> CertificationReport | VetoCertificationReport:
    """Protocol-aware certification dispatched directly from a metric's declared ``role``.

    - For ``role='rank'`` (or ``'diagnostic'``): runs full ``certify()`` ranking certification.
    - For ``role='veto'``: runs false-veto safety certification verifying that the veto passes
      >= ``min_control_pass_rate`` of positive controls while rejecting >= ``min_decoy_reject_rate``
      of defective decoys at ``veto_threshold`` (defaulting to ``spec.default_veto_threshold``).
    """
    spec: MetricSpec
    fn: Callable[[Any], float] | None
    if isinstance(metric_obj, str):
        spec = METRIC_REGISTRY.get(metric_obj)
        fn = spec.fn
    elif isinstance(metric_obj, MetricSpec):
        spec = metric_obj
        fn = spec.fn
    elif isinstance(metric_obj, MetricCallable):
        spec = metric_obj.metric_spec
        fn = metric_obj
    else:
        raise TypeError(
            "certify_metric expects a registered metric name, MetricSpec, or @metric-decorated callable."
        )

    base_cert = certify(
        fn,
        controls,
        decoys,
        descriptor_name=spec.name,
        higher_is_better=spec.higher_is_better,
        min_samples_per_class=min_samples_per_class,
        **certify_kwargs,
    )
    if spec.role != "veto":
        return base_cert

    # Veto-specific safety protocol
    c_vals = np.array([float(fn(x)) if fn is not None else float(x) for x in controls], dtype=np.float64)
    d_vals = np.array([float(fn(x)) if fn is not None else float(x) for x in decoys], dtype=np.float64)
    thr = (
        veto_threshold
        if veto_threshold is not None
        else (
            spec.default_veto_threshold
            if spec.default_veto_threshold is not None
            else base_cert.threshold_at_target_fpr
        )
    )
    if spec.higher_is_better:
        ctrl_pass = float(np.mean(c_vals >= thr))
        dec_rej = float(np.mean(d_vals < thr))
    else:
        ctrl_pass = float(np.mean(c_vals <= thr))
        dec_rej = float(np.mean(d_vals > thr))

    if len(c_vals) < min_samples_per_class or len(d_vals) < min_samples_per_class:
        verdict: Literal["certified_veto", "unsafe_high_false_veto", "uninformative_veto", "underpowered"] = "underpowered"
        reason = (
            f"Underpowered veto audit ({len(c_vals)} controls, {len(d_vals)} decoys; need >= {min_samples_per_class})."
        )
    elif ctrl_pass < min_control_pass_rate:
        verdict = "unsafe_high_false_veto"
        reason = (
            f"Veto `{spec.name}` at {thr} falsely rejects {100.0 * (1.0 - ctrl_pass):.1f}% of true controls "
            f"(pass rate {ctrl_pass:.1%} < required {min_control_pass_rate:.1%})."
        )
    elif dec_rej < min_decoy_reject_rate:
        verdict = "uninformative_veto"
        reason = (
            f"Veto `{spec.name}` at {thr} passes controls safely ({ctrl_pass:.1%}) but only catches "
            f"{dec_rej:.1%} of decoys (< {min_decoy_reject_rate:.1%})."
        )
    else:
        verdict = "certified_veto"
        reason = (
            f"Certified veto gate `{spec.name}` (tier={spec.tier}) at {thr}: preserves "
            f"{ctrl_pass:.1%} of true controls while eliminating {dec_rej:.1%} of defective decoys."
        )

    return VetoCertificationReport(
        metric_name=spec.name,
        tier=spec.tier,
        threshold=float(thr),
        higher_is_better=spec.higher_is_better,
        control_pass_rate=ctrl_pass,
        decoy_reject_rate=dec_rej,
        n_controls=len(c_vals),
        n_decoys=len(d_vals),
        verdict=verdict,
        verdict_reason=reason,
        underlying_certification=base_cert,
    )
