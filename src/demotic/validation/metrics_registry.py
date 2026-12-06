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
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, cast, runtime_checkable

import numpy as np

from demotic.core.evidence import (
    DemoticReport,
    EpistemicLabel,
    evidence_from_method,
    lattice_meet,
)
from demotic.core.pose import Pose
from demotic.core.utils import parse_interface_spec
from demotic.theorems import (
    TheoremCertificate,
    certify_goodhart_risk,
    certify_surrogate_paradox_gate,
)
from demotic.types import EpistemicTypeError
from demotic.validation.certification import CertificationReport, certify

MetricTier = Literal["binding", "conformational", "manufacturability", "specificity"]
MetricRole = Literal["rank", "veto", "diagnostic"]
InvarianceKind = Literal[
    "se3_rigid",
    "chain_permutation",
    "spectator_chain_shift",
    "atom_order_permutation",
]
MetricScope = Literal["whole_pose", "declared_interface_only", "single_chain", "sequence_only"]


@dataclass(frozen=True)
class MetricSpec(DemoticReport):
    """Declarative metadata for a biophysical or ML metric (with MS-14 invariance & scope declarations)."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"fn"})

    name: str
    tier: MetricTier
    role: MetricRole
    higher_is_better: bool
    unit: str = "dimensionless"
    default_veto_threshold: float | None = None
    citation: str = ""
    description: str = ""
    fn: Callable[[Any], float] | None = None
    invariant_under: tuple[InvarianceKind, ...] = ()
    scope: MetricScope = "whole_pose"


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
    verdict: Literal[
        "certified_veto", "unsafe_high_false_veto", "uninformative_veto", "underpowered"
    ]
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

# Pre-register Demotic's core physical & ML metrics with their true physical tier, role, invariances & scope
for _builtin in (
    MetricSpec(
        "ipsae_min",
        "binding",
        "rank",
        True,
        "score",
        None,
        "Dunbrack 2025/2026 ipSAE v4",
        "Minimum directional interface pSAE.",
        None,
        ("se3_rigid",),
        "declared_interface_only",
    ),
    MetricSpec(
        "ipsae_max",
        "binding",
        "rank",
        True,
        "score",
        None,
        "Dunbrack 2025/2026 ipSAE v4",
        "Maximum directional interface pSAE.",
        None,
        ("se3_rigid",),
        "declared_interface_only",
    ),
    MetricSpec(
        "pdockq2",
        "binding",
        "rank",
        True,
        "score",
        None,
        "Zhu et al. 2023 Bioinformatics",
        "Interface pDockQ2 combining pLDDT and contact pTM.",
        None,
        ("se3_rigid",),
        "declared_interface_only",
    ),
    MetricSpec(
        "ilis",
        "binding",
        "rank",
        True,
        "score",
        None,
        "Kim et al. 2024",
        "Integrated Local Interaction Score.",
        None,
        ("se3_rigid",),
        "declared_interface_only",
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
        None,
        ("se3_rigid", "spectator_chain_shift"),
        "declared_interface_only",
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
        None,
        ("se3_rigid", "spectator_chain_shift"),
        "declared_interface_only",
    ),
    MetricSpec(
        "sc_value",
        "binding",
        "rank",
        True,
        "score",
        0.55,
        "Lawrence & Colman 1993",
        "Exact Connolly interface Shape Complementarity.",
        None,
        ("se3_rigid", "spectator_chain_shift"),
        "declared_interface_only",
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
        None,
        ("se3_rigid", "spectator_chain_shift"),
        "declared_interface_only",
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
        None,
        ("se3_rigid", "chain_permutation"),
        "whole_pose",
    ),
    MetricSpec(
        "packstat",
        "conformational",
        "rank",
        True,
        "score",
        0.55,
        "Sheffler & Baker 2009",
        "Multi-probe core/interface cavity packing quality.",
        None,
        ("se3_rigid",),
        "whole_pose",
    ),
    MetricSpec(
        "rama_favored_pct",
        "conformational",
        "veto",
        True,
        "percent",
        92.0,
        "Lovell 2003 / MolProbity",
        "Ramachandran favored backbone fraction.",
        None,
        ("se3_rigid",),
        "whole_pose",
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
        None,
        ("se3_rigid",),
        "whole_pose",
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
        None,
        ("se3_rigid",),
        "whole_pose",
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
        None,
        ("se3_rigid",),
        "declared_interface_only",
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
    invariant_under: Sequence[InvarianceKind] = (),
    scope: MetricScope = "whole_pose",
    registry: MetricRegistry | None = None,
) -> Callable[[Callable[[Any], float]], MetricCallable]:
    """Decorator registering a metric callable with its physical ``tier``, ``role``, invariances, and ``scope``."""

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
            invariant_under=tuple(invariant_under),
            scope=scope,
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
        ctrl_pass = float(np.mean(c_vals >= thr))
        dec_rej = float(np.mean(d_vals < thr))
    else:
        ctrl_pass = float(np.mean(c_vals <= thr))
        dec_rej = float(np.mean(d_vals > thr))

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
class CompiledDesignObjective(DemoticReport):
    """Role-verified, Goodhart-audited multi-objective evaluator (MS-12)."""

    name: str
    rank_metrics: tuple[str, ...]
    rank_weights: dict[str, float]
    rank_directions: dict[str, Literal["max", "min"]]
    veto_gates: tuple[dict[str, object], ...]
    diagnostic_metrics: tuple[str, ...]
    goodhart_certificate: TheoremCertificate | None
    surrogate_certificates: tuple[TheoremCertificate, ...]
    epistemic_label: EpistemicLabel
    summary: str

    def evaluate(self, metrics_by_name: Mapping[str, float]) -> dict[str, object]:
        """Evaluate hard vetoes FIRST, then compute direction-aligned scalarized rank score."""
        failed_vetoes: list[str] = []
        for gate in self.veto_gates:
            g_name = str(gate["metric"])
            if g_name not in metrics_by_name:
                raise KeyError(
                    f"Missing required veto metric {g_name!r} for objective {self.name!r}."
                )
            val = float(metrics_by_name[g_name])
            thr = float(cast(Any, gate["threshold"]))
            hib = bool(gate["higher_is_better"])
            if (hib and val < thr) or (not hib and val > thr):
                op = ">=" if hib else "<="
                failed_vetoes.append(f"{g_name}={val:.4g} violated {op} {thr:.4g}")

        rank_score = 0.0
        contributions: dict[str, float] = {}
        for m_name in self.rank_metrics:
            if m_name not in metrics_by_name:
                raise KeyError(
                    f"Missing required rank metric {m_name!r} for objective {self.name!r}."
                )
            val = float(metrics_by_name[m_name])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite rank metric {m_name}={val!r}.")
            sign = 1.0 if self.rank_directions[m_name] == "max" else -1.0
            contrib = self.rank_weights[m_name] * sign * val
            contributions[m_name] = round(contrib, 6)
            rank_score += contrib

        diagnostics_out = {
            d_name: float(metrics_by_name[d_name])
            for d_name in self.diagnostic_metrics
            if d_name in metrics_by_name
        }
        return {
            "objective_name": self.name,
            "feasible": len(failed_vetoes) == 0,
            "failed_vetoes": failed_vetoes,
            "rank_score": round(rank_score, 6),
            "rank_contributions": contributions,
            "diagnostics": diagnostics_out,
        }


def compile_design_objective(
    *,
    rank_weights: Mapping[str, float],
    vetoes: Mapping[str, float | None] | Sequence[str] = (),
    diagnostics: Sequence[str] = (),
    name: str = "compiled_objective",
    registry: MetricRegistry | None = None,
    proxy_error_std: float | None = None,
    selection_fraction: float | None = None,
    proxy_correlation: float = 0.0,
    surrogate_endpoint_correlations: Mapping[str, tuple[float, float]] | None = None,
    allow_unverified_surrogate: bool = False,
) -> CompiledDesignObjective:
    """Compile a role-separated, Goodhart-audited multi-objective specification (MS-12).

    Enforces strict epistemic role separation at compile time:
    - Refuses with ``EpistemicTypeError`` if ANY ``role='veto'`` or ``role='diagnostic'`` metric
      is placed into ``rank_weights`` (preventing Goodhart collapse onto veto axes like
      ``clashscore`` or ``delta_unsat_hbonds``).
    - Refuses with ``EpistemicTypeError`` if ANY metric appears in both ``rank_weights`` and ``vetoes``.
    - Refuses with ``EpistemicTypeError`` if ANY ``role='diagnostic'`` metric is placed in ``vetoes``.
    - Optionally attaches Lean-4 ``GoodhartBounds.lean`` and ``SurrogateParadox.lean`` certificates.
    """
    reg = registry if registry is not None else METRIC_REGISTRY
    if not rank_weights:
        raise ValueError("compile_design_objective requires at least one metric in rank_weights.")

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
    for m_name, w_raw in rank_weights.items():
        spec = reg.get(str(m_name))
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

    w_sum = sum(raw_weights.values())
    norm_weights = {k: round(v / w_sum, 8) for k, v in raw_weights.items()}

    veto_gates: list[dict[str, object]] = []
    for v_name, thr_opt in veto_map.items():
        spec = reg.get(str(v_name))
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
            {
                "metric": spec.name,
                "threshold": float(thr),
                "higher_is_better": bool(spec.higher_is_better),
                "tier": spec.tier,
                "role": spec.role,
            }
        )

    diag_names: list[str] = []
    for d_name in diagnostics:
        spec = reg.get(str(d_name))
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

    lbl = lattice_meet(
        evidence_from_method(1.0, "objective_compiler_gate", unit="dimensionless").label,
        allow_mixed_units=True,
    )
    summary = (
        f"Compiled epistemic objective `{name}`: {len(norm_weights)} rank metric(s) "
        f"({', '.join(f'{k}:{v:.2f}' for k, v in norm_weights.items())}), "
        f"{len(veto_gates)} hard veto gate(s), {len(diag_names)} diagnostic(s)."
    )
    return CompiledDesignObjective(
        name=str(name),
        rank_metrics=tuple(norm_weights.keys()),
        rank_weights=norm_weights,
        rank_directions=rank_dirs,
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
    n_checks: int
    n_passed: int
    n_failed: int
    n_skipped: int
    results: tuple[MetamorphicCheckResult, ...]
    skipped: tuple[str, ...]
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
    """Create a new Pose with updated coordinates via Biotite AtomArray roundtrip."""
    arr = pose.to_atom_array()
    arr.coord = np.asarray(new_coords_np, dtype=np.float32)
    return Pose.from_atom_array(
        arr, name=f"{pose.name}_perturbed", device=pose.device, strip_hydrogens="never"
    )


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

    For every executable metric (``spec.fn is not None``) declaring invariances in
    ``("se3_rigid", "spectator_chain_shift", "chain_permutation", "atom_order_permutation")``,
    constructs exact physical pose perturbations and checks that metric outputs stay invariant
    within ``atol + rtol * |base|``.
    """
    reg = registry if registry is not None else METRIC_REGISTRY
    specs: list[MetricSpec] = []
    if metrics is None:
        specs = [s for s in reg.list() if s.fn is not None and s.invariant_under]
    else:
        for item in metrics:
            if isinstance(item, str):
                specs.append(reg.get(item))
            elif isinstance(item, MetricSpec):
                specs.append(item)
            elif isinstance(item, MetricCallable):
                specs.append(item.metric_spec)
            else:
                raise TypeError(
                    f"Expected metric name, MetricSpec, or MetricCallable; got {type(item).__name__}."
                )

    rng = np.random.default_rng(int(seed))
    arr0 = pose.to_atom_array()
    coords0 = np.asarray(arr0.coord, dtype=np.float64)

    # Pre-construct deterministic metamorphic perturbations on demand
    perturbed_cache: dict[InvarianceKind, Pose | None] = {}

    def _get_perturbed(kind: InvarianceKind) -> Pose | None:
        if kind in perturbed_cache:
            return perturbed_cache[kind]
        if kind == "se3_rigid":
            rot = _random_so3_matrix(rng)
            shift = np.array([37.2, -19.8, 51.4], dtype=np.float64)
            p_out = _transform_pose_coords(pose, coords0 @ rot.T + shift[None, :])
            perturbed_cache[kind] = p_out
            return p_out
        if kind == "spectator_chain_shift":
            if not interface:
                perturbed_cache[kind] = None
                return None
            pa, pb = parse_interface_spec(pose, interface)
            in_scope = set(pa) | set(pb)
            spectator_mask = ~np.isin(arr0.chain_id, list(in_scope))
            if not bool(np.any(spectator_mask)):
                perturbed_cache[kind] = None
                return None
            c_shift = coords0.copy()
            c_shift[spectator_mask] += np.array(
                [float(spectator_shift_A), 0.0, 0.0], dtype=np.float64
            )
            p_out = _transform_pose_coords(pose, c_shift)
            perturbed_cache[kind] = p_out
            return p_out
        if kind == "chain_permutation":
            chains = list(pose.chains)
            if len(chains) < 2:
                perturbed_cache[kind] = None
                return None
            rev_order = list(reversed(chains))
            idx_blocks = [np.flatnonzero(arr0.chain_id == ch) for ch in rev_order]
            perm = np.concatenate(idx_blocks)
            p_out = Pose.from_atom_array(
                arr0[perm],
                name=f"{pose.name}_chainperm",
                device=pose.device,
                strip_hydrogens="never",
            )
            perturbed_cache[kind] = p_out
            return p_out
        if kind == "atom_order_permutation":
            # Deterministically reverse atom order inside each residue (preserves residue identity & coords)
            perm_blocks: list[np.ndarray] = []
            keys = list(zip(arr0.chain_id, arr0.res_id, arr0.ins_code, strict=True))
            start = 0
            while start < len(keys):
                end = start + 1
                while end < len(keys) and keys[end] == keys[start]:
                    end += 1
                perm_blocks.append(np.arange(end - 1, start - 1, -1, dtype=np.int64))
                start = end
            perm = np.concatenate(perm_blocks) if perm_blocks else np.arange(0, dtype=np.int64)
            p_out = Pose.from_atom_array(
                arr0[perm],
                name=f"{pose.name}_atomperm",
                device=pose.device,
                strip_hydrogens="never",
            )
            perturbed_cache[kind] = p_out
            return p_out
        return None

    results: list[MetamorphicCheckResult] = []
    skipped: list[str] = []

    for spec in specs:
        if spec.fn is None:
            skipped.append(f"{spec.name}: no callable attached (spec.fn is None)")
            continue
        if not spec.invariant_under:
            skipped.append(f"{spec.name}: no invariances declared")
            continue
        base_val = float(spec.fn(pose))
        for inv in spec.invariant_under:
            p_pert = _get_perturbed(inv)
            if p_pert is None:
                skipped.append(
                    f"{spec.name}/{inv}: pose/interface does not admit this perturbation"
                )
                continue
            pert_val = float(spec.fn(p_pert))
            diff = abs(pert_val - base_val)
            tol = float(atol) + float(rtol) * abs(base_val)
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

    n_pass = sum(1 for r in results if r.passed)
    n_fail = len(results) - n_pass
    all_ok = len(results) > 0 and n_fail == 0
    summary = (
        f"Synthesized metamorphic suite on `{pose.name}`: {'PASSED' if all_ok else 'FAILED'} "
        f"({n_pass}/{len(results)} passed, {n_fail} failed, {len(skipped)} skipped)."
    )
    return MetamorphicSuiteReport(
        pose_name=pose.name,
        interface=interface,
        all_passed=all_ok,
        n_checks=len(results),
        n_passed=n_pass,
        n_failed=n_fail,
        n_skipped=len(skipped),
        results=tuple(results),
        skipped=tuple(skipped),
        summary=summary,
    )
