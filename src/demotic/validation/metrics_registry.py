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
import difflib
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast, runtime_checkable

import numpy as np

from demotic.core.evidence import (
    DemoticReport,
    EpistemicLabel,
    evidence_from_method,
    lattice_meet,
)
from demotic.core.utils import parse_interface_spec
from demotic.theorems import (
    TheoremCertificate,
    certify_goodhart_risk,
    certify_surrogate_paradox_gate,
)
from demotic.types import DemoticError, EpistemicTypeError, UnitMismatchError

if TYPE_CHECKING:
    from demotic.core.pose import Pose
    from demotic.validation.certification import CertificationReport

MetricTier = Literal["binding", "conformational", "manufacturability", "specificity"]
MetricRole = Literal["rank", "veto", "diagnostic"]
InvarianceKind = Literal[
    "se3_rigid",
    "chain_permutation",
    "spectator_chain_shift",
]
MetricScope = Literal["whole_pose", "declared_interface_only", "single_chain", "sequence_only"]
NormalizationMode = Literal["typical_range", "explicit_scale", "raw"]


class MetricNotApplicableError(DemoticError):
    """Raised when a registered metric's optional prerequisite (e.g. PAE arrays or off-targets) is absent on a Pose."""


_UNIVERSAL_INVARIANCES: tuple[InvarianceKind, ...] = ("se3_rigid",)
_VALID_INVARIANCES: frozenset[str] = frozenset(
    {"se3_rigid", "chain_permutation", "spectator_chain_shift"}
)
_SCOPED_ONLY_INVARIANCES: dict[InvarianceKind, frozenset[MetricScope]] = {
    "spectator_chain_shift": frozenset({"declared_interface_only"}),
}
_MAX_METAMORPHIC_RTOL: float = 0.25
_MAX_METAMORPHIC_ATOL: float = 1.0


@dataclass(frozen=True)
class MetricSpec(DemoticReport):
    """Declarative metadata for a biophysical or ML metric (with MS-12 range/unit & MS-14 invariance/scope)."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"fn"})

    name: str
    tier: MetricTier
    role: MetricRole
    higher_is_better: bool
    unit: str = "dimensionless"
    default_veto_threshold: float | None = None
    citation: str = ""
    description: str = ""
    fn: Callable[..., float] | None = None
    invariant_under: tuple[InvarianceKind, ...] = _UNIVERSAL_INVARIANCES
    scope: MetricScope = "whole_pose"
    typical_range: tuple[float, float] | None = None
    veto_inclusive: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.invariant_under, (str, bytes)):
            raise TypeError(
                f"MetricSpec {self.name!r} invariant_under must be a sequence/tuple of invariance "
                f"kinds, not a bare string {self.invariant_under!r} "
                f"(did you mean ({self.invariant_under!r},)?)."
            )
        unknown_inv = [k for k in self.invariant_under if k not in _VALID_INVARIANCES]
        if unknown_inv:
            raise ValueError(
                f"MetricSpec {self.name!r} declared unknown invariance kind(s) {unknown_inv}; "
                f"expected subset of {sorted(_VALID_INVARIANCES)}."
            )
        missing = [k for k in _UNIVERSAL_INVARIANCES if k not in self.invariant_under]
        if missing:
            raise ValueError(
                f"MetricSpec {self.name!r} must declare universal invariances {missing} — every "
                "physical scalar is invariant under rigid SE(3) motion. "
                "Omitting them would silently disable metamorphic coverage."
            )
        for kind, allowed_scopes in _SCOPED_ONLY_INVARIANCES.items():
            if kind in self.invariant_under and self.scope not in allowed_scopes:
                raise ValueError(
                    f"MetricSpec {self.name!r} has scope={self.scope!r} and cannot declare "
                    f"invariance {kind!r} (allowed scopes: {sorted(allowed_scopes)})."
                )
        if self.unit == "fraction_0_1" and self.typical_range != (0.0, 1.0):
            raise ValueError(
                f"MetricSpec {self.name!r} has unit='fraction_0_1' and must declare "
                f"typical_range=(0.0, 1.0), got {self.typical_range!r}."
            )
        if self.unit == "percent" and self.typical_range != (0.0, 100.0):
            raise ValueError(
                f"MetricSpec {self.name!r} has unit='percent' and must declare "
                f"typical_range=(0.0, 100.0), got {self.typical_range!r}."
            )
        if self.typical_range is not None:
            lo, hi = self.typical_range
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(
                    f"MetricSpec {self.name!r} typical_range must be finite (lo < hi), "
                    f"got {self.typical_range!r}."
                )
            if self.default_veto_threshold is not None:
                thr = float(self.default_veto_threshold)
                if not (math.isfinite(thr) and lo <= thr <= hi):
                    raise ValueError(
                        f"MetricSpec {self.name!r} default_veto_threshold={thr} lies outside "
                        f"typical_range={self.typical_range!r}."
                    )


@dataclass(frozen=True)
class VetoCertificationReport(DemoticReport):
    """Role-specific certification for ``role='veto'`` gates (false-veto safety + defect catch rate)."""

    metric_name: str
    tier: MetricTier
    threshold: float
    higher_is_better: bool
    control_pass_rate: float  # must be high (e.g. >= 0.90) so good designs aren't falsely killed
    decoy_reject_rate: float  # fraction of defective decoys caught by the veto
    n_controls: int
    n_decoys: int
    verdict: Literal[
        "certified_veto", "unsafe_high_false_veto", "uninformative_veto", "underpowered"
    ]
    verdict_reason: str
    underlying_certification: CertificationReport
    role: Literal["veto"] = "veto"

    @property
    def passed(self) -> bool:
        return self.verdict == "certified_veto"

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["control_pass_rate"] = round(self.control_pass_rate, 4)
        d["decoy_reject_rate"] = round(self.decoy_reject_rate, 4)
        d["passed"] = self.passed
        return d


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


# ---------------------------------------------------------------------------
# Lazy Executable Adapters for All 14 Built-in Registered Metrics (MS-14)
# ---------------------------------------------------------------------------


def _require_interface(metric_name: str, interface: str | None) -> str:
    if not interface:
        raise MetricNotApplicableError(
            f"Metric {metric_name!r} has scope='declared_interface_only' and requires `interface` (e.g. 'E_I')."
        )
    return interface


def _extract_confidence_metric(pose: Pose, interface: str | None, field_name: str) -> float:
    iface = _require_interface(field_name, interface)
    meta = getattr(pose, "metadata", {}) or {}
    pae = meta.get("pae")
    plddt = meta.get("plddt")
    if pae is None:
        raise MetricNotApplicableError(
            f"Metric {field_name!r} requires predicted PAE matrix in `pose.metadata['pae']`."
        )
    from demotic.analysis.confidence import compute_interface_confidence

    pae_arr = np.asarray(pae, dtype=np.float64)
    plddt_arr = None if plddt is None else np.asarray(plddt, dtype=np.float64)
    rep = compute_interface_confidence(pose, pae=pae_arr, plddt=plddt_arr, interface=iface)
    val = getattr(rep, field_name)
    if val is None:
        raise MetricNotApplicableError(
            f"Metric {field_name!r} returned None (likely missing pLDDT array in `pose.metadata['plddt']`)."
        )
    return float(val)


def _eval_ipsae_min(pose: Pose, interface: str | None = None) -> float:
    return _extract_confidence_metric(pose, interface, "ipsae_min")


def _eval_ipsae_max(pose: Pose, interface: str | None = None) -> float:
    return _extract_confidence_metric(pose, interface, "ipsae_max")


def _eval_pdockq2(pose: Pose, interface: str | None = None) -> float:
    return _extract_confidence_metric(pose, interface, "pdockq2")


def _eval_ilis(pose: Pose, interface: str | None = None) -> float:
    return _extract_confidence_metric(pose, interface, "ilis")


def _eval_dg_separated(pose: Pose, interface: str | None = None) -> float:
    iface = _require_interface("dG_separated", interface)
    from demotic.analysis.interface import InterfaceAnalyzer

    rep = InterfaceAnalyzer(
        iface,
        pack_separated=False,
        pack_input=False,
        compute_sc=False,
        compute_packstat_metric=False,
    ).analyze(pose)
    return float(rep.dG_separated)


def _eval_dg_cross(pose: Pose, interface: str | None = None) -> float:
    iface = _require_interface("dG_cross", interface)
    from demotic.analysis.interface import InterfaceAnalyzer

    rep = InterfaceAnalyzer(
        iface,
        pack_separated=False,
        pack_input=False,
        compute_sc=False,
        compute_packstat_metric=False,
    ).analyze(pose)
    return float(rep.dG_cross)


def _eval_sc_value(pose: Pose, interface: str | None = None) -> float:
    iface = _require_interface("sc_value", interface)
    from demotic.analysis.surface import compute_shape_complementarity

    pa, pb = parse_interface_spec(pose, iface)
    return float(compute_shape_complementarity(pose, pa, pb).sc)


def _eval_delta_unsat_hbonds(pose: Pose, interface: str | None = None) -> float:
    iface = _require_interface("delta_unsat_hbonds", interface)
    from demotic.analysis.interactions import find_buried_unsatisfied_hbonds

    pa, pb = parse_interface_spec(pose, iface)
    active = list(pa) + list(pb)
    work = pose.extract_chains(active, no_opt_h=True) if set(pose.chains) != set(active) else pose
    pose_a = work.extract_chains(pa, no_opt_h=True)
    pose_b = work.extract_chains(pb, no_opt_h=True)
    buns_ab = find_buried_unsatisfied_hbonds(work)
    buns_a = find_buried_unsatisfied_hbonds(pose_a)
    buns_b = find_buried_unsatisfied_hbonds(pose_b)
    unbound_set = {(lbl, aname) for _, lbl, aname, _ in buns_a.unsat_atoms} | {
        (lbl, aname) for _, lbl, aname, _ in buns_b.unsat_atoms
    }
    newly_unsat = [
        (lbl, aname) for _, lbl, aname, _ in buns_ab.unsat_atoms if (lbl, aname) not in unbound_set
    ]
    return float(len(newly_unsat))


def _eval_clashscore(pose: Pose) -> float:
    from demotic.analysis.metrics import compute_clashscore

    return float(compute_clashscore(pose).clashscore)


def _eval_packstat(pose: Pose) -> float:
    from demotic.analysis.surface import compute_void_packing_score

    return float(compute_void_packing_score(pose).packstat)


def _eval_rama_favored_pct(pose: Pose) -> float:
    from demotic.analysis.metrics import compute_ramachandran

    return float(compute_ramachandran(pose).favored_pct)


def _eval_sap_positive_sum_5a(pose: Pose) -> float:
    from demotic.design.developability import compute_developability

    return float(compute_developability(pose).sap_positive_sum_5a)


def _eval_exposed_high_risk_liabilities(pose: Pose) -> float:
    from demotic.design.developability import compute_developability

    return float(compute_developability(pose).n_exposed_high_risk_liabilities)


def _eval_specificity_margin(pose: Pose, interface: str | None = None) -> float:
    iface = _require_interface("specificity_margin", interface)
    meta = getattr(pose, "metadata", {}) or {}
    off_targets = meta.get("off_target_poses")
    if not isinstance(off_targets, (Mapping, Sequence)) or isinstance(off_targets, (str, bytes)):
        raise MetricNotApplicableError(
            "Metric 'specificity_margin' requires `pose.metadata['off_target_poses']`."
        )
    if not off_targets:
        raise MetricNotApplicableError(
            "Metric 'specificity_margin' requires `pose.metadata['off_target_poses']`."
        )
    from demotic.analysis.specificity import compute_specificity_margin

    rep = compute_specificity_margin(
        pose,
        off_targets,
        scorer=lambda p: _eval_sc_value(p, iface),
        higher_is_better=True,
    )
    return float(rep.delta_spec)


_INTERFACE_INVARIANCES: tuple[InvarianceKind, ...] = (
    "se3_rigid",
    "spectator_chain_shift",
    "chain_permutation",
)
_WHOLE_POSE_INVARIANCES: tuple[InvarianceKind, ...] = (
    "se3_rigid",
    "chain_permutation",
)

# Pre-register Demotic's core physical & ML metrics with real executable `fn`, `typical_range`, invariances & scope
for _builtin in (
    MetricSpec(
        "ipsae_min",
        "binding",
        "rank",
        True,
        "fraction_0_1",
        None,
        "Dunbrack 2025/2026 ipSAE v4",
        "Minimum directional interface pSAE.",
        _eval_ipsae_min,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 1.0),
    ),
    MetricSpec(
        "ipsae_max",
        "binding",
        "rank",
        True,
        "fraction_0_1",
        None,
        "Dunbrack 2025/2026 ipSAE v4",
        "Maximum directional interface pSAE.",
        _eval_ipsae_max,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 1.0),
    ),
    MetricSpec(
        "pdockq2",
        "binding",
        "rank",
        True,
        "fraction_0_1",
        None,
        "Zhu et al. 2023 Bioinformatics",
        "Interface pDockQ2 combining pLDDT and contact pTM.",
        _eval_pdockq2,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 1.0),
    ),
    MetricSpec(
        "ilis",
        "binding",
        "rank",
        True,
        "fraction_0_1",
        None,
        "Kim et al. 2024",
        "Integrated Local Interaction Score.",
        _eval_ilis,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 1.0),
    ),
    MetricSpec(
        "dG_separated",
        "binding",
        "rank",
        False,
        "REU",
        None,
        "Rosetta beta2016",
        "Bound minus separated binding free energy.",
        _eval_dg_separated,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (-60.0, 0.0),
    ),
    MetricSpec(
        "dG_cross",
        "binding",
        "rank",
        False,
        "REU",
        None,
        "Rosetta beta2016",
        "Cross-interface pairwise interaction energy.",
        _eval_dg_cross,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (-60.0, 0.0),
    ),
    MetricSpec(
        "sc_value",
        "binding",
        "rank",
        True,
        "fraction_0_1",
        0.55,
        "Lawrence & Colman 1993",
        "Exact Connolly interface Shape Complementarity.",
        _eval_sc_value,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 1.0),
    ),
    MetricSpec(
        "delta_unsat_hbonds",
        "binding",
        "veto",
        False,
        "count",
        3.0,
        "Coventry & Baker 2021",
        "Newly buried unsatisfied polar atoms (veto gate, not rank axis).",
        _eval_delta_unsat_hbonds,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (0.0, 20.0),
    ),
    MetricSpec(
        "clashscore",
        "conformational",
        "veto",
        False,
        "clashes/1000atoms",
        15.0,
        "Word 1999 / Williams 2018 MolProbity",
        "MolProbity all-atom steric clashscore (hard veto).",
        _eval_clashscore,
        _WHOLE_POSE_INVARIANCES,
        "whole_pose",
        (0.0, 50.0),
    ),
    MetricSpec(
        "packstat",
        "conformational",
        "rank",
        True,
        "fraction_0_1",
        0.55,
        "Inspired by Sheffler & Baker 2009 (void-fraction exponential heuristic)",
        "Multi-probe core/interface void-fraction packing score.",
        _eval_packstat,
        _WHOLE_POSE_INVARIANCES,
        "whole_pose",
        (0.0, 1.0),
    ),
    MetricSpec(
        "rama_favored_pct",
        "conformational",
        "veto",
        True,
        "percent",
        92.0,
        "Inspired by Lovell 2003 (rectangular 5-class basins)",
        "Ramachandran favored backbone fraction.",
        _eval_rama_favored_pct,
        _WHOLE_POSE_INVARIANCES,
        "whole_pose",
        (0.0, 100.0),
    ),
    MetricSpec(
        "sap_positive_sum_5a",
        "manufacturability",
        "veto",
        False,
        "SAP",
        60.0,
        "Chennamsetty et al. 2009 PNAS",
        "3D Spatial Aggregation Propensity positive patch sum.",
        _eval_sap_positive_sum_5a,
        _WHOLE_POSE_INVARIANCES,
        "whole_pose",
        (0.0, 150.0),
    ),
    MetricSpec(
        "exposed_high_risk_liabilities",
        "manufacturability",
        "veto",
        False,
        "count",
        1.0,
        "Raybould 2019 TAP",
        "3D-exposed high-risk chemical sequence liabilities.",
        _eval_exposed_high_risk_liabilities,
        _WHOLE_POSE_INVARIANCES,
        "whole_pose",
        (0.0, 10.0),
    ),
    MetricSpec(
        "specificity_margin",
        "specificity",
        "rank",
        True,
        "delta_score",
        0.10,
        "Negative Design",
        "On-target minus worst off-target binding margin.",
        _eval_specificity_margin,
        _INTERFACE_INVARIANCES,
        "declared_interface_only",
        (-1.0, 1.0),
    ),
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
    invariant_under: Sequence[InvarianceKind] = _UNIVERSAL_INVARIANCES,
    scope: MetricScope = "whole_pose",
    typical_range: tuple[float, float] | None = None,
    veto_inclusive: bool = True,
    registry: MetricRegistry | None = None,
) -> Callable[[Callable[..., float]], MetricCallable]:
    """Decorator registering a metric callable with its physical ``tier``, ``role``, invariances, ``scope``, and ``typical_range``."""

    def _decorator(fn: Callable[..., float]) -> MetricCallable:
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
            invariant_under=tuple(invariant_under),
            scope=scope,
            typical_range=typical_range,
            veto_inclusive=veto_inclusive,
        )
        wrapped = cast(MetricCallable, fn)
        wrapped.metric_spec = spec
        (registry if registry is not None else METRIC_REGISTRY).register(spec)
        return wrapped

    return _decorator


def _lookup_metric_spec(registry: MetricRegistry, name: str) -> MetricSpec:
    """Resolve ``name`` from ``registry`` or fail loud with ``ValueError`` + did-you-mean hints."""
    if name in registry:
        return registry.get(name)
    known = sorted(s.name for s in registry.list())
    matches = difflib.get_close_matches(name, known, n=3, cutoff=0.45)
    hint = f" Did you mean: {', '.join(repr(m) for m in matches)}?" if matches else ""
    raise ValueError(f"Unknown registered metric {name!r}.{hint} Registered metrics: {known}.")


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
        spec = _lookup_metric_spec(METRIC_REGISTRY, metric_obj)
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

    from demotic.validation.certification import certify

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
    c_vals = np.array(
        [float(fn(x)) if fn is not None else float(x) for x in controls], dtype=np.float64
    )
    d_vals = np.array(
        [float(fn(x)) if fn is not None else float(x) for x in decoys], dtype=np.float64
    )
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
        ctrl_pass = float(np.mean(c_vals >= thr if spec.veto_inclusive else c_vals > thr))
        dec_rej = float(np.mean(d_vals < thr if spec.veto_inclusive else d_vals <= thr))
    else:
        ctrl_pass = float(np.mean(c_vals <= thr if spec.veto_inclusive else c_vals < thr))
        dec_rej = float(np.mean(d_vals > thr if spec.veto_inclusive else d_vals >= thr))

    if len(c_vals) < min_samples_per_class or len(d_vals) < min_samples_per_class:
        verdict: Literal[
            "certified_veto", "unsafe_high_false_veto", "uninformative_veto", "underpowered"
        ] = "underpowered"
        reason = f"Underpowered veto audit ({len(c_vals)} controls, {len(d_vals)} decoys; need >= {min_samples_per_class})."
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


# ---------------------------------------------------------------------------
# MS-12: Epistemic Multi-Objective Compiler (Role-Separated Veto/Rank + Goodhart Gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VetoGate(DemoticReport):
    """Strongly typed hard veto constraint for ``CompiledDesignObjective`` (MS-12)."""

    metric: str
    threshold: float
    higher_is_better: bool
    tier: MetricTier
    role: MetricRole
    veto_inclusive: bool = True


@dataclass(frozen=True)
class ObjectiveEvaluationReport(DemoticReport):
    """Typed, provenance-carrying evaluation output of ``CompiledDesignObjective.evaluate()`` (MS-12)."""

    objective_name: str
    feasible: bool
    failed_vetoes: tuple[str, ...]
    rank_score: float
    rank_contributions: dict[str, float]
    standardized_values: dict[str, float]
    raw_values: dict[str, float]
    diagnostics: dict[str, float]
    missing_diagnostics: tuple[str, ...]
    normalization_mode: str
    unit_basis: dict[str, str]
    epistemic_label: EpistemicLabel
    candidate_id: str | None = None


@dataclass(frozen=True)
class CompiledDesignObjective(DemoticReport):
    """Role-verified, dimensionally standardized, Goodhart-audited multi-objective evaluator (MS-12)."""

    name: str
    rank_metrics: tuple[str, ...]
    rank_weights: dict[str, float]
    rank_directions: dict[str, Literal["max", "min"]]
    rank_units: dict[str, str]
    rank_scales: dict[str, tuple[float, float]]
    normalization_mode: str
    veto_gates: tuple[VetoGate, ...]
    diagnostic_metrics: tuple[str, ...]
    goodhart_certificate: TheoremCertificate | None
    surrogate_certificates: tuple[TheoremCertificate, ...]
    epistemic_label: EpistemicLabel
    summary: str

    def evaluate(
        self,
        metrics_by_name: Mapping[str, float],
        *,
        allow_missing_diagnostics: bool = False,
        candidate_id: str | None = None,
    ) -> ObjectiveEvaluationReport:
        """Evaluate hard vetoes FIRST, verify declared diagnostics, then compute unit-standardized rank score."""
        failed_vetoes: list[str] = []
        for gate in self.veto_gates:
            if gate.metric not in metrics_by_name:
                raise KeyError(
                    f"Missing required veto metric {gate.metric!r} for objective {self.name!r}."
                )
            val = float(metrics_by_name[gate.metric])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite veto metric {gate.metric}={val!r}.")
            if gate.higher_is_better:
                violated = (
                    (val < gate.threshold) if gate.veto_inclusive else (val <= gate.threshold)
                )
                op = ">=" if gate.veto_inclusive else ">"
            else:
                violated = (
                    (val > gate.threshold) if gate.veto_inclusive else (val >= gate.threshold)
                )
                op = "<=" if gate.veto_inclusive else "<"
            if violated:
                failed_vetoes.append(f"{gate.metric}={val:.4g} violated {op} {gate.threshold:.4g}")

        rank_score = 0.0
        contributions: dict[str, float] = {}
        std_vals: dict[str, float] = {}
        raw_vals: dict[str, float] = {}
        for m_name in self.rank_metrics:
            if m_name not in metrics_by_name:
                raise KeyError(
                    f"Missing required rank metric {m_name!r} for objective {self.name!r}."
                )
            val = float(metrics_by_name[m_name])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite rank metric {m_name}={val!r}.")
            raw_vals[m_name] = val
            if m_name in self.rank_scales:
                lo, hi = self.rank_scales[m_name]
                span = hi - lo
                scaled = (
                    (val - lo) / span
                    if self.rank_directions[m_name] == "max"
                    else (hi - val) / span
                )
            else:
                sign = 1.0 if self.rank_directions[m_name] == "max" else -1.0
                scaled = sign * val
            std_vals[m_name] = round(scaled, 6)
            contrib = self.rank_weights[m_name] * scaled
            contributions[m_name] = round(contrib, 6)
            rank_score += contrib

        missing_diags = tuple(d for d in self.diagnostic_metrics if d not in metrics_by_name)
        if missing_diags and not allow_missing_diagnostics:
            raise KeyError(
                f"Missing declared Goodhart diagnostic metric(s) {list(missing_diags)} for objective "
                f"{self.name!r}. Supply all declared diagnostics or pass allow_missing_diagnostics=True explicitly."
            )
        diagnostics_out = {
            d_name: float(metrics_by_name[d_name])
            for d_name in self.diagnostic_metrics
            if d_name in metrics_by_name
        }
        return ObjectiveEvaluationReport(
            objective_name=self.name,
            feasible=len(failed_vetoes) == 0,
            failed_vetoes=tuple(failed_vetoes),
            rank_score=round(rank_score, 6),
            rank_contributions=contributions,
            standardized_values=std_vals,
            raw_values=raw_vals,
            diagnostics=diagnostics_out,
            missing_diagnostics=missing_diags,
            normalization_mode=self.normalization_mode,
            unit_basis=dict(self.rank_units),
            epistemic_label=self.epistemic_label,
            candidate_id=candidate_id,
        )

    def evaluate_cohort(
        self,
        candidates: Mapping[str, Mapping[str, float]],
        *,
        mode: Literal["rank_percentile", "typical_range"] = "rank_percentile",
        allow_missing_diagnostics: bool = False,
    ) -> list[ObjectiveEvaluationReport]:
        """Evaluate and sort a candidate cohort (default: scale-free rank-percentile normalization)."""
        if not candidates:
            raise ValueError("evaluate_cohort requires at least one candidate.")
        if mode == "typical_range" or len(candidates) == 1:
            reports = [
                self.evaluate(
                    metrics,
                    allow_missing_diagnostics=allow_missing_diagnostics,
                    candidate_id=cid,
                )
                for cid, metrics in candidates.items()
            ]
            return sorted(
                reports, key=lambda r: (not r.feasible, -r.rank_score, r.candidate_id or "")
            )

        # Scale-free rank-percentile standardization (exact tie-averaged midranks in [0, 1])
        cids = list(candidates.keys())
        n = len(cids)
        pct_by_metric: dict[str, dict[str, float]] = {}
        for m_name in self.rank_metrics:
            vals = []
            for cid in cids:
                if m_name not in candidates[cid]:
                    raise KeyError(
                        f"Candidate {cid!r} missing required rank metric {m_name!r} for objective {self.name!r}."
                    )
                fv = float(candidates[cid][m_name])
                if not math.isfinite(fv):
                    raise ValueError(
                        f"Non-finite rank metric {m_name}={fv!r} on candidate {cid!r}."
                    )
                vals.append(fv)
            sign = 1.0 if self.rank_directions[m_name] == "max" else -1.0
            oriented = np.asarray([sign * v for v in vals], dtype=np.float64)
            order = np.argsort(oriented, kind="mergesort")
            ranks = np.empty(n, dtype=np.float64)
            i = 0
            while i < n:
                j = i
                while j + 1 < n and oriented[order[j + 1]] == oriented[order[i]]:
                    j += 1
                mid = 0.5 * (i + j)
                ranks[order[i : j + 1]] = mid / max(n - 1, 1)
                i = j + 1
            pct_by_metric[m_name] = {cids[k]: float(ranks[k]) for k in range(n)}

        out: list[ObjectiveEvaluationReport] = []
        for cid in cids:
            m_map = candidates[cid]
            base = self.evaluate(
                m_map,
                allow_missing_diagnostics=allow_missing_diagnostics,
                candidate_id=cid,
            )
            std_vals: dict[str, float] = {}
            contribs: dict[str, float] = {}
            score = 0.0
            for m_name in self.rank_metrics:
                sv = pct_by_metric[m_name][cid]
                std_vals[m_name] = round(sv, 6)
                c = self.rank_weights[m_name] * sv
                contribs[m_name] = round(c, 6)
                score += c
            out.append(
                ObjectiveEvaluationReport(
                    objective_name=self.name,
                    feasible=base.feasible,
                    failed_vetoes=base.failed_vetoes,
                    rank_score=round(score, 6),
                    rank_contributions=contribs,
                    standardized_values=std_vals,
                    raw_values=base.raw_values,
                    diagnostics=base.diagnostics,
                    missing_diagnostics=base.missing_diagnostics,
                    normalization_mode="cohort_rank_percentile",
                    unit_basis=dict(self.rank_units),
                    epistemic_label=self.epistemic_label,
                    candidate_id=cid,
                )
            )
        return sorted(out, key=lambda r: (not r.feasible, -r.rank_score, r.candidate_id or ""))


def compile_design_objective(
    *,
    rank_weights: Mapping[str, float],
    vetoes: Mapping[str, float | None] | Sequence[str] = (),
    diagnostics: Sequence[str] = (),
    name: str = "compiled_objective",
    registry: MetricRegistry | None = None,
    normalization: NormalizationMode = "typical_range",
    scales: Mapping[str, tuple[float, float]] | None = None,
    proxy_error_std: float | None = None,
    selection_fraction: float | None = None,
    proxy_correlation: float = 0.0,
    surrogate_endpoint_correlations: Mapping[str, tuple[float, float]] | None = None,
    allow_unverified_surrogate: bool = False,
) -> CompiledDesignObjective:
    """Compile a role-separated, unit-standardized, Goodhart-audited multi-objective specification (MS-12).

    Enforces strict epistemic role AND dimensional separation at compile time:
    - Refuses with ``EpistemicTypeError`` if ANY ``role='veto'`` or ``role='diagnostic'`` metric
      is placed into ``rank_weights``, or if a metric appears in both ``rank_weights`` and ``vetoes``.
    - Refuses with ``UnitMismatchError`` if ``rank_weights`` spans incompatible physical units
      without explicit standardization (``typical_range`` or caller-supplied ``scales``), preventing
      unit-magnitude Goodhart collapse (e.g. REU drowning out [0, 1] Connolly Sc).
    - Optionally attaches Lean-4 ``GoodhartBounds.lean`` and ``SurrogateParadox.lean`` certificates.
    """
    reg = registry if registry is not None else METRIC_REGISTRY
    if not rank_weights:
        raise ValueError("compile_design_objective requires at least one metric in rank_weights.")
    if normalization not in ("typical_range", "explicit_scale", "raw"):
        raise ValueError(
            f"Unknown normalization mode {normalization!r}; expected 'typical_range', 'explicit_scale', or 'raw'."
        )

    if isinstance(vetoes, (str, bytes)):
        raise TypeError(
            f"vetoes must be a mapping or sequence of metric names, not a bare string {vetoes!r} "
            f"(did you mean vetoes=[{vetoes!r}]?)."
        )
    if isinstance(diagnostics, (str, bytes)):
        raise TypeError(
            f"diagnostics must be a sequence of metric names, not a bare string {diagnostics!r} "
            f"(did you mean diagnostics=[{diagnostics!r}]?)."
        )
    veto_map: dict[str, float | None] = (
        {str(k): (None if v is None else float(v)) for k, v in vetoes.items()}
        if isinstance(vetoes, Mapping)
        else {str(k): None for k in vetoes}
    )

    overlap = sorted(set(rank_weights.keys()) & set(veto_map.keys()))
    if overlap:
        raise EpistemicTypeError(
            f"Epistemic role conflict in objective {name!r}: metric(s) {overlap} cannot appear in BOTH "
            "rank_weights and vetoes (optimizing a hard-veto boundary induces Goodhart boundary collapse)."
        )

    raw_weights: dict[str, float] = {}
    rank_dirs: dict[str, Literal["max", "min"]] = {}
    rank_units: dict[str, str] = {}
    rank_specs: dict[str, MetricSpec] = {}
    for m_name, w_raw in rank_weights.items():
        spec = _lookup_metric_spec(reg, str(m_name))
        if spec.role != "rank":
            target_slot = "vetoes=" if spec.role == "veto" else "diagnostics="
            raise EpistemicTypeError(
                f"Epistemic refusal in compile_design_objective({name!r}): metric {spec.name!r} has "
                f"role={spec.role!r} and CANNOT be placed in `rank_weights`. Move {spec.name!r} to `{target_slot}`."
            )
        w = float(w_raw)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(
                f"Weight for rank metric {spec.name!r} must be finite and > 0, got {w_raw!r}."
            )
        raw_weights[spec.name] = w
        rank_dirs[spec.name] = "max" if spec.higher_is_better else "min"
        rank_units[spec.name] = spec.unit
        rank_specs[spec.name] = spec

    distinct_units = sorted(set(rank_units.values()))
    mixed_units = len(distinct_units) > 1
    rank_scales: dict[str, tuple[float, float]] = {}

    if normalization == "raw":
        if mixed_units:
            raise UnitMismatchError(
                f"Cannot scalarize mixed units {rank_units} with normalization='raw' in objective "
                f"{name!r}; use normalization='typical_range' or pass explicit `scales=`."
            )
        norm_mode_used = f"raw_homogeneous({distinct_units[0]})"
    else:
        missing_scales: list[str] = []
        for m_name, spec in rank_specs.items():
            raw_rng = (
                scales[m_name]
                if (scales is not None and m_name in scales)
                else (spec.typical_range if normalization == "typical_range" else None)
            )
            if raw_rng is None:
                missing_scales.append(f"{m_name} (unit={spec.unit!r})")
                continue
            lo, hi = float(raw_rng[0]), float(raw_rng[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError(
                    f"Scale range for {m_name!r} must satisfy finite lo < hi, got {raw_rng!r}."
                )
            rank_scales[m_name] = (lo, hi)

        if missing_scales:
            if mixed_units or normalization == "explicit_scale":
                raise UnitMismatchError(
                    f"Cannot scalarize rank metrics across units {rank_units} without scale bounds for "
                    f"{missing_scales}. Declare `typical_range` on MetricSpec or pass explicit `scales=`."
                )
            # Single homogeneous unit without declared typical_range: fall back to raw homogeneous
            rank_scales.clear()
            norm_mode_used = f"raw_homogeneous({distinct_units[0]})"
        else:
            norm_mode_used = (
                "explicit_scale_unit_interval"
                if normalization == "explicit_scale"
                else "typical_range_unit_interval"
            )

    w_sum = sum(raw_weights.values())
    norm_weights = {k: round(v / w_sum, 8) for k, v in raw_weights.items()}

    veto_gates: list[VetoGate] = []
    for v_name, thr_opt in veto_map.items():
        spec = _lookup_metric_spec(reg, str(v_name))
        if spec.role == "diagnostic":
            raise EpistemicTypeError(
                f"Epistemic refusal in compile_design_objective({name!r}): metric {spec.name!r} has "
                "role='diagnostic' and cannot serve as a hard veto gate. Move it to `diagnostics=`."
            )
        thr = thr_opt if thr_opt is not None else spec.default_veto_threshold
        if thr is None or not math.isfinite(float(thr)):
            raise ValueError(
                f"Veto metric {spec.name!r} has no default_veto_threshold; pass an explicit finite threshold."
            )
        veto_gates.append(
            VetoGate(
                metric=spec.name,
                threshold=float(thr),
                higher_is_better=bool(spec.higher_is_better),
                tier=spec.tier,
                role=spec.role,
                veto_inclusive=bool(spec.veto_inclusive),
            )
        )

    diag_names: list[str] = []
    for d_name in diagnostics:
        spec = _lookup_metric_spec(reg, str(d_name))
        diag_names.append(spec.name)

    gh_cert: TheoremCertificate | None = None
    if proxy_error_std is not None and selection_fraction is not None:
        gh_cert = certify_goodhart_risk(
            proxy_error_std=proxy_error_std,
            selection_fraction=selection_fraction,
            n_proxies=len(norm_weights),
            proxy_correlation=proxy_correlation,
        )

    surr_certs: list[TheoremCertificate] = []
    if surrogate_endpoint_correlations:
        for s_name, (rho_ts, rho_sy) in sorted(surrogate_endpoint_correlations.items()):
            sc = certify_surrogate_paradox_gate(
                rho_ts=rho_ts,
                rho_sy=rho_sy,
                surrogate_name=str(s_name),
                endpoint_name=name,
            )
            surr_certs.append(sc)
            if sc.verdict == "refused" and not allow_unverified_surrogate:
                raise EpistemicTypeError(
                    f"Surrogate-Paradox compile refusal for {s_name!r} in objective {name!r}: {sc.summary} "
                    "Pass allow_unverified_surrogate=True only for exploratory runs."
                )

    compiled_unit = "standardized_unit_interval" if rank_scales else distinct_units[0]
    lbl = lattice_meet(
        evidence_from_method(1.0, "objective_compiler_gate", unit=compiled_unit).label,
    )
    summary = (
        f"Compiled epistemic objective `{name}` [{norm_mode_used}]: {len(norm_weights)} rank metric(s) "
        f"({', '.join(f'{k}:{v:.2f}' for k, v in norm_weights.items())}), "
        f"{len(veto_gates)} hard veto gate(s), {len(diag_names)} diagnostic(s)."
    )
    return CompiledDesignObjective(
        name=str(name),
        rank_metrics=tuple(norm_weights.keys()),
        rank_weights=norm_weights,
        rank_directions=rank_dirs,
        rank_units=rank_units,
        rank_scales=rank_scales,
        normalization_mode=norm_mode_used,
        veto_gates=tuple(veto_gates),
        diagnostic_metrics=tuple(diag_names),
        goodhart_certificate=gh_cert,
        surrogate_certificates=tuple(surr_certs),
        epistemic_label=lbl,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# MS-14: Synthesized Metamorphic Test Suite Driven by Declarative MetricSpecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetamorphicCheckResult(DemoticReport):
    """Single synthesized metamorphic contract check outcome for one metric and one symmetry."""

    metric_name: str
    invariance: InvarianceKind
    scope: MetricScope
    base_value: float
    perturbed_value: float
    abs_diff: float
    tolerance: float
    passed: bool
    detail: str


@dataclass(frozen=True)
class MetamorphicSuiteReport(DemoticReport):
    """Aggregated report from auto-synthesized metamorphic invariance tests (MS-14)."""

    pose_name: str
    interface: str | None
    all_passed: bool
    all_applicable_passed: bool
    n_checks: int
    n_passed: int
    n_failed: int
    n_skipped: int
    n_unexpected_skips: int
    results: tuple[MetamorphicCheckResult, ...]
    skipped: tuple[str, ...]
    unexpected_skips: tuple[str, ...]
    coordinate_precision_floor_A: float
    rtol: float
    atol: float
    summary: str


def _random_so3_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample an exact proper rotation matrix R in SO(3) (det(R) = +1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float64)


def _transform_pose_coords(pose: Pose, new_coords_np: np.ndarray) -> Pose:
    """Create a new Pose with updated coordinates via Biotite AtomArray roundtrip.

    Note (§5.8 precision floor): Biotite ``AtomArray.coord`` stores coordinates in ``float32``,
    injecting ~6e-6 A round-trip quantization noise at |x| ~ 50 A. Synthesized metamorphic
    tolerances therefore cannot certify coordinate invariance tighter than the float32 floor.
    """
    from demotic.core.pose import Pose as _Pose

    arr = pose.to_atom_array()
    arr.coord = np.asarray(new_coords_np, dtype=np.float32)
    out = _Pose.from_atom_array(
        arr,
        name=f"{pose.name}_perturbed",
        device=pose.device,
        strip_hydrogens="never",
        no_opt_h=True,
    )
    meta = getattr(pose, "metadata", None)
    if isinstance(meta, Mapping) and meta:
        out.metadata = dict(meta)
    return out


def _invoke_metric_spec_fn(spec: MetricSpec, pose: Pose, interface: str | None) -> float:
    fn = spec.fn
    if fn is None:
        raise RuntimeError(f"MetricSpec {spec.name!r} has no callable attached (fn is None).")
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    accepts_interface = (
        "interface" in sig.parameters
        or len(params) >= 2
        or any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params)
    )
    if accepts_interface:
        return float(fn(pose, interface))
    return float(fn(pose))


def run_metamorphic_suite(
    pose: Pose,
    *,
    interface: str | None = None,
    metrics: Sequence[str | MetricSpec | MetricCallable] | None = None,
    registry: MetricRegistry | None = None,
    rtol: float = 1e-3,
    atol: float = 1e-4,
    spectator_shift_A: float = 100.0,
    seed: int = 42,
) -> MetamorphicSuiteReport:
    """Synthesize and execute metamorphic symmetry tests directly from ``MetricSpec.invariant_under`` (MS-14).

    Executes against the live ``METRIC_REGISTRY`` (all 14 shipped metrics carry executable ``fn``
    adapters) or a custom ``registry``. Records every skipped metric/check explicitly, distinguishes
    unexpected skips (missing ``fn`` or omitted ``interface`` on a multi-chain pose) from genuine
    prerequisite skips (e.g. crystal PDB lacking PAE arrays), and raises ``ValueError`` if zero
    checks were executable instead of returning a misleading ``FAILED (0/0)``.
    """
    for _nm, _v, _upper in (
        ("rtol", rtol, _MAX_METAMORPHIC_RTOL),
        ("atol", atol, _MAX_METAMORPHIC_ATOL),
    ):
        if isinstance(_v, bool) or not isinstance(_v, (int, float)) or not math.isfinite(float(_v)):
            raise ValueError(f"{_nm} must be a finite non-negative float, got {_v!r}.")
        if float(_v) < 0.0:
            raise ValueError(
                f"{_nm} must be >= 0 (a negative tolerance fails every check), got {_v!r}."
            )
        if float(_v) > _upper:
            raise ValueError(
                f"{_nm}={_v!r} exceeds the maximum admissible metamorphic tolerance {_upper}; "
                "an invariance check with a tolerance that large cannot fail. "
                "Tighten the tolerance, or use certify_descriptor for calibrated thresholds."
            )
    if (
        isinstance(spectator_shift_A, bool)
        or not isinstance(spectator_shift_A, (int, float))
        or not math.isfinite(float(spectator_shift_A))
    ):
        raise ValueError(f"spectator_shift_A must be a finite float, got {spectator_shift_A!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    rtol_f = float(rtol)
    atol_f = float(atol)
    reg = registry if registry is not None else METRIC_REGISTRY
    specs: list[MetricSpec] = []
    if metrics is None:
        specs = list(reg.list())
    else:
        if isinstance(metrics, (str, bytes)):
            raise TypeError(
                f"metrics must be a sequence of metric names, not a bare string {metrics!r} "
                f"(did you mean metrics=[{metrics!r}]?)."
            )
        for item in metrics:
            if isinstance(item, str):
                specs.append(_lookup_metric_spec(reg, item))
            elif isinstance(item, MetricSpec):
                specs.append(item)
            elif isinstance(item, MetricCallable):
                specs.append(item.metric_spec)
            else:
                raise TypeError(
                    f"Expected metric name, MetricSpec, or MetricCallable; got {type(item).__name__}."
                )

    from demotic.core.provenance import hash_pose

    rng = np.random.default_rng(seed)
    arr0 = pose.to_atom_array()
    coords0 = np.asarray(arr0.coord, dtype=np.float64)
    base_hash = hash_pose(pose)
    n_chains = len(pose.chains)
    max_coord_mag = float(np.max(np.abs(coords0))) if coords0.size else 1.0
    coord_floor_A = float(max_coord_mag * float(np.finfo(np.float32).eps))

    # Pre-construct deterministic metamorphic perturbations on demand
    perturbed_cache: dict[InvarianceKind, tuple[Pose | None, str | None]] = {}

    def _get_perturbed(kind: InvarianceKind) -> tuple[Pose | None, str | None]:
        if kind in perturbed_cache:
            return perturbed_cache[kind]
        if kind == "se3_rigid":
            rot = _random_so3_matrix(rng)
            shift = np.array([37.2, -19.8, 51.4], dtype=np.float64)
            p_out = _transform_pose_coords(pose, coords0 @ rot.T + shift[None, :])
            perturbed_cache[kind] = (p_out, None)
            return p_out, None
        if kind == "spectator_chain_shift":
            if not interface:
                reason = (
                    "interface not specified (pass interface='A_B' to test spectator decoupling)"
                )
                perturbed_cache[kind] = (None, reason)
                return None, reason
            pa, pb = parse_interface_spec(pose, interface)
            in_scope = set(pa) | set(pb)
            spectator_mask = ~np.isin(arr0.chain_id, list(in_scope))
            if not bool(np.any(spectator_mask)):
                reason = "pose has no spectator chains outside declared interface"
                perturbed_cache[kind] = (None, reason)
                return None, reason
            c_shift = coords0.copy()
            c_shift[spectator_mask] += np.array(
                [float(spectator_shift_A), 0.0, 0.0], dtype=np.float64
            )
            p_out = _transform_pose_coords(pose, c_shift)
            perturbed_cache[kind] = (p_out, None)
            return p_out, None
        if kind == "chain_permutation":
            chains = list(pose.chains)
            if len(chains) < 2:
                reason = "pose has < 2 chains"
                perturbed_cache[kind] = (None, reason)
                return None, reason
            rev_order = list(reversed(chains))
            idx_blocks = [np.flatnonzero(arr0.chain_id == ch) for ch in rev_order]
            perm = np.concatenate(idx_blocks)
            from demotic.core.pose import Pose as _Pose

            p_out = _Pose.from_atom_array(
                arr0[perm],
                name=f"{pose.name}_chainperm",
                device=pose.device,
                strip_hydrogens="never",
                no_opt_h=True,
            )
            meta = getattr(pose, "metadata", None)
            if isinstance(meta, Mapping) and meta:
                res_perm = np.concatenate(
                    [
                        np.array(
                            [r.index for r in pose.residues if r.chain_id == ch], dtype=np.int64
                        )
                        for ch in rev_order
                    ]
                )
                new_meta = dict(meta)
                if "pae" in new_meta and new_meta["pae"] is not None:
                    pae_arr = np.asarray(new_meta["pae"])
                    if pae_arr.ndim == 2 and pae_arr.shape[0] == len(res_perm):
                        new_meta["pae"] = pae_arr[np.ix_(res_perm, res_perm)]
                if "plddt" in new_meta and new_meta["plddt"] is not None:
                    plddt_arr = np.asarray(new_meta["plddt"])
                    if plddt_arr.ndim == 1 and plddt_arr.shape[0] == len(res_perm):
                        new_meta["plddt"] = plddt_arr[res_perm]
                p_out.metadata = new_meta
            perturbed_cache[kind] = (p_out, None)
            return p_out, None
        return None, f"unsupported invariance kind {kind!r}"

    results: list[MetamorphicCheckResult] = []
    skipped: list[str] = []
    unexpected_skips: list[str] = []

    for spec in specs:
        if not spec.invariant_under:
            msg = f"{spec.name}: no invariances declared"
            skipped.append(msg)
            unexpected_skips.append(msg)
            continue
        if spec.fn is None:
            msg = f"{spec.name}: no callable attached (spec.fn is None)"
            skipped.append(msg)
            unexpected_skips.append(msg)
            continue
        if spec.scope == "declared_interface_only" and not interface:
            msg = (
                f"{spec.name}: skipped because scope='declared_interface_only' and `interface` "
                "was not specified"
            )
            skipped.append(msg)
            if n_chains >= 2:
                unexpected_skips.append(msg)
            continue
        try:
            base_val = _invoke_metric_spec_fn(spec, pose, interface)
        except MetricNotApplicableError as exc:
            skipped.append(f"{spec.name}: not applicable ({exc})")
            continue

        for inv in spec.invariant_under:
            p_pert, skip_reason = _get_perturbed(inv)
            if p_pert is None:
                msg = f"{spec.name}/{inv}: {skip_reason or 'perturbation not admitted'}"
                skipped.append(msg)
                if inv == "spectator_chain_shift" and not interface and n_chains >= 3:
                    unexpected_skips.append(msg)
                continue
            # Vacuity guard: a perturbation MUST prove it actually changed the pose before we count a pass.
            if inv == "se3_rigid":
                max_move = (
                    float(np.abs(p_pert.coords_numpy() - coords0).max()) if coords0.size else 0.0
                )
                is_vacuous = max_move <= 1e-6
            else:
                is_vacuous = hash_pose(p_pert) == base_hash
            if is_vacuous:
                msg = (
                    f"{spec.name}/{inv}: perturbation is the identity "
                    "(base and perturbed poses are indistinguishable) — check cannot fail and is not counted"
                )
                skipped.append(msg)
                unexpected_skips.append(msg)
                continue
            pert_val = _invoke_metric_spec_fn(spec, p_pert, interface)
            diff = abs(pert_val - base_val)
            tol = atol_f + rtol_f * abs(base_val)
            ok = math.isfinite(base_val) and math.isfinite(pert_val) and (diff <= tol)
            detail = (
                f"{spec.name} [{inv}]: base={base_val:.6g}, perturbed={pert_val:.6g}, "
                f"|diff|={diff:.3e} {'<=' if ok else '>'} tol={tol:.3e}"
            )
            results.append(
                MetamorphicCheckResult(
                    metric_name=spec.name,
                    invariance=inv,
                    scope=spec.scope,
                    base_value=base_val,
                    perturbed_value=pert_val,
                    abs_diff=diff,
                    tolerance=tol,
                    passed=ok,
                    detail=detail,
                )
            )

    if len(results) == 0:
        reason_suffix = f" Reasons: {'; '.join(skipped[:8])}" if skipped else ""
        raise ValueError(
            f"Synthesized metamorphic suite on `{pose.name}` executed 0 checks "
            f"({len(skipped)} skipped).{reason_suffix}"
        )

    n_pass = sum(1 for r in results if r.passed)
    n_fail = len(results) - n_pass
    all_app_ok = n_fail == 0
    all_ok = all_app_ok and len(unexpected_skips) == 0
    verdict_txt = (
        "PASSED"
        if all_ok
        else ("INCOMPLETE_SKIPS" if all_app_ok and unexpected_skips else "FAILED")
    )
    summary = (
        f"Synthesized metamorphic suite on `{pose.name}` (rtol={rtol_f:.3g}, atol={atol_f:.3g}): "
        f"{verdict_txt} ({n_pass}/{len(results)} passed, {n_fail} failed, {len(skipped)} skipped "
        f"[{len(unexpected_skips)} unexpected])."
    )
    return MetamorphicSuiteReport(
        pose_name=pose.name,
        interface=interface,
        all_passed=all_ok,
        all_applicable_passed=all_app_ok,
        n_checks=len(results),
        n_passed=n_pass,
        n_failed=n_fail,
        n_skipped=len(skipped),
        n_unexpected_skips=len(unexpected_skips),
        results=tuple(results),
        skipped=tuple(skipped),
        unexpected_skips=tuple(unexpected_skips),
        coordinate_precision_floor_A=coord_floor_A,
        rtol=rtol_f,
        atol=atol_f,
        summary=summary,
    )
