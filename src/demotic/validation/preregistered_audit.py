"""Pre-Registered Condition-Parity & Exposure-Safe Benchmark Guard (`demotic.validation.preregistered_audit`, Layer 6).

Directly eliminates the two most lethal empirical evaluation failures seen in real multi-model
benchmarking campaigns (such as ``fresh59_baseline_correction.md`` and ``exposure_validation.md``):
1. **Apples-to-Oranges Condition Drift**: evaluating a candidate run with official MSA against a
   cached single-sequence baseline (or mismatched sample/recycle counts, case subsets, or metrics)
   and accidentally burning a sealed holdout query before catching the mismatch.
2. **Underpowered / Unclaimed Generalization**: mistaking tiny noisy paired deltas (e.g. +0.00103
   TM on N=59 cases) or tainted multi-read discovery panels for statistically confirmed wins.

Combines deterministic SHA-256 protocol sealing, hard pre-evaluation condition-parity checks,
exposure-count claimability gating, Common Random Numbers (CRN) variance-reduction auditing
(``CRNVariance.lean``), Le Cam / Fano minimax sample-complexity walls (``FanoLeCam.lean``),
exact leave-one-out sign stability, paired bootstrap 95% CIs, and anytime-valid e-process gating
(``Reliability.lean``).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import (
    TheoremCertificate,
    certify_attainability,
    certify_crn_variance,
    certify_minimax_indistinguishability,
    certify_reliability_and_evalue,
)

BenchmarkVerdict = Literal[
    "confirmed_win",
    "exploratory_only_tainted",
    "inconclusive_underpowered",
    "regression",
    "invalid_condition_mismatch",
]
NullAssumption = Literal["bounded_asymmetric", "symmetric_paired"]

# Deterministic pre-registered metric domain bounds M for paired differences d_i in [-M, M].
# NEVER inferred from observed scores (which would break supermartingale predictability!).
_UNIT_INTERVAL_METRICS: frozenset[str] = frozenset(
    {
        "tm_score",
        "tm",
        "lddt",
        "sc",
        "auroc",
        "auc",
        "auprc",
        "ipsae",
        "pdockq",
        "pdockq2",
        "dockq",
        "pds_l1",
        "pds_cosine",
        "accuracy",
        "recall",
        "precision",
        "f1",
        "jaccard",
        "hit_rate",
        "iptm",
        "ptm",
    }
)
_SIGNED_UNIT_METRICS: frozenset[str] = frozenset(
    {
        "pearson",
        "pearson_delta",
        "spearman",
        "kendall",
        "cosine",
        "cosine_delta",
        "r2",
        "cliffs_delta",
    }
)

# Exact order-invariant Waudby-Smith & Ramdas (2024) mixture betting grid lambda_l in [0, 0.95].
# Every lambda < 1 guarantees 1 + lambda * x >= 0.05 > 0 for all x in [-1, 1], yielding an exact
# non-negative supermartingale E[M_n] <= 1 and exact Ville P(sup M_t >= 1/alpha) <= alpha under
# EVERY distribution supported on [-M, M] with E[d_i] <= 0 (symmetric OR arbitrarily skewed).
_BETTING_LAMBDAS: np.ndarray = np.array(
    [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95], dtype=np.float64
)


def _default_max_abs_delta(metric_name: str) -> float:
    m = metric_name.strip().lower()
    if m in _SIGNED_UNIT_METRICS:
        return 2.0
    if m in _UNIT_INTERVAL_METRICS:
        return 1.0
    return 1.0


def compute_exact_mixture_eprocess(
    deltas: np.ndarray,
    *,
    max_abs_delta: float,
    null_assumption: NullAssumption = "bounded_asymmetric",
    symmetric_scale: float | None = None,
) -> tuple[float, np.ndarray]:
    """Compute an exact, 100% order-invariant anytime-valid e-process on paired differences.

    Parameters
    ----------
    deltas:
        1D array of finite paired differences ``d_i = candidate_i - baseline_i``.
    max_abs_delta:
        Pre-registered bound ``M > 0`` with ``|d_i| <= M`` (required for ``bounded_asymmetric``).
    null_assumption:
        - ``"bounded_asymmetric"`` (default): exact Waudby-Smith & Ramdas (2024) mixture capital
          e-process ``E_t = mean_l prod_{i<=t} (1 + lam_l * d_i / M)``. Valid for EVERY distribution
          on ``[-M, M]`` with ``E[d_i] <= 0``, including extreme rare-catastrophe skewed nulls.
        - ``"symmetric_paired"``: exact sign-symmetric odd-kernel mixture betting
          ``E_t = mean_l prod_{i<=t} (1 + lam_l * d_i / (s_0 + |d_i|))`` for symmetric nulls
          ``d_i =_d -d_i`` (explicitly assumes symmetry; NOT valid under asymmetric skewed nulls).

    Returns
    -------
    tuple[float, np.ndarray]
        ``(final_e_value, trajectory_e_values)`` where ``final_e_value`` is exactly permutation-invariant.
    """
    d = np.asarray(deltas, dtype=np.float64)
    if d.size == 0:
        return 1.0, np.ones(0, dtype=np.float64)
    if not np.all(np.isfinite(d)):
        raise ValueError("Paired differences must be finite.")
    if null_assumption == "bounded_asymmetric":
        M = float(max_abs_delta)
        if not math.isfinite(M) or M <= 0.0:
            raise ValueError(f"max_abs_delta must be finite and > 0, got {max_abs_delta!r}.")
        obs_max = float(np.max(np.abs(d)))
        if obs_max > M + 1e-12:
            raise ValueError(
                f"Observed paired delta |d_i|={obs_max:.6g} exceeds pre-registered max_abs_delta={M:.6g}. "
                "Specify an explicit valid max_abs_delta on BenchmarkProtocolSpec BEFORE evaluating."
            )
        x = np.clip(d / M, -1.0, 1.0)
    elif null_assumption == "symmetric_paired":
        s0 = (
            float(symmetric_scale)
            if symmetric_scale is not None
            else max(float(max_abs_delta) * 0.05, 1e-3)
        )
        if not math.isfinite(s0) or s0 <= 0.0:
            raise ValueError(f"symmetric_scale must be finite and > 0, got {s0!r}.")
        x = d / (s0 + np.abs(d))
    else:
        raise ValueError(f"Unknown null_assumption {null_assumption!r}.")

    # log_terms shape: (L, n); exact product over i is commutative -> 100% order-invariant at final step!
    log_terms = np.log1p(_BETTING_LAMBDAS[:, None] * x[None, :])
    cum_log = np.cumsum(log_terms, axis=1)
    m = np.max(cum_log, axis=0, keepdims=True)
    log_e_t = m[0] + np.log(np.mean(np.exp(cum_log - m), axis=0))
    traj = np.exp(np.clip(log_e_t, -60.0, 60.0))
    return float(traj[-1]), traj


@dataclass(frozen=True)
class BenchmarkRunCondition:
    """Explicit execution protocol conditions that MUST match between baseline and candidate.

    Domain-agnostic: structural-biology fields (``msa_mode``, ``n_samples``, ``n_recycles``) default
    cleanly so genomics, perturbation, or general ML benchmarks can pass arbitrary ``protocol_params``.
    """

    msa_mode: str = "unspecified"
    n_samples: int = 1
    n_recycles: int = 0
    metric_name: str = "tm_score"
    seed_policy: str = "fixed_paired"
    extra: tuple[tuple[str, str], ...] = ()
    protocol_params: dict[str, Any] = field(default_factory=dict)

    def normalized_params(self) -> dict[str, Any]:
        merged: dict[str, Any] = {str(k): v for k, v in self.extra}
        for k, v in self.protocol_params.items():
            merged[str(k)] = v
        return merged

    def to_dict(self) -> dict[str, object]:
        return {
            "msa_mode": self.msa_mode,
            "n_samples": self.n_samples,
            "n_recycles": self.n_recycles,
            "metric_name": self.metric_name,
            "seed_policy": self.seed_policy,
            "extra": dict(self.extra),
            "protocol_params": self.normalized_params(),
        }


@dataclass(frozen=True)
class BenchmarkProtocolSpec:
    """Cryptographically sealed pre-registered benchmark protocol."""

    panel_name: str
    case_ids: tuple[str, ...]
    required_condition: BenchmarkRunCondition
    alpha: float = 0.05
    min_meaningful_delta: float = 0.005
    prior_exposures: int = 0
    max_abs_delta: float | None = None
    null_assumption: NullAssumption = "bounded_asymmetric"
    protocol_sha256: str = ""

    def resolved_max_abs_delta(self) -> float:
        if self.max_abs_delta is not None:
            return float(self.max_abs_delta)
        return _default_max_abs_delta(self.required_condition.metric_name)

    def __post_init__(self) -> None:
        if not self.case_ids:
            raise ValueError("BenchmarkProtocolSpec requires non-empty case_ids.")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("BenchmarkProtocolSpec case_ids must be unique.")
        if not (0.0 < float(self.alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha}.")
        if self.prior_exposures < 0:
            raise ValueError("prior_exposures must be >= 0.")
        if self.null_assumption not in ("bounded_asymmetric", "symmetric_paired"):
            raise ValueError(f"Invalid null_assumption {self.null_assumption!r}.")
        if self.max_abs_delta is not None and (
            not math.isfinite(float(self.max_abs_delta)) or float(self.max_abs_delta) <= 0.0
        ):
            raise ValueError(f"max_abs_delta must be finite and > 0, got {self.max_abs_delta!r}.")
        if not self.protocol_sha256:
            payload = {
                "panel_name": self.panel_name,
                "case_ids": sorted(self.case_ids),
                "condition": self.required_condition.to_dict(),
                "alpha": self.alpha,
                "min_meaningful_delta": self.min_meaningful_delta,
                "max_abs_delta": self.resolved_max_abs_delta(),
                "null_assumption": self.null_assumption,
            }
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            object.__setattr__(self, "protocol_sha256", digest)

    def to_dict(self) -> dict[str, object]:
        return {
            "panel_name": self.panel_name,
            "n_cases": len(self.case_ids),
            "required_condition": self.required_condition.to_dict(),
            "alpha": self.alpha,
            "min_meaningful_delta": self.min_meaningful_delta,
            "prior_exposures": self.prior_exposures,
            "max_abs_delta": self.resolved_max_abs_delta(),
            "null_assumption": self.null_assumption,
            "protocol_sha256": self.protocol_sha256,
        }


@dataclass(frozen=True)
class ConditionParityReport:
    """Pre-evaluation audit verifying baseline and candidate ran under identical conditions."""

    parity_ok: bool
    mismatches: tuple[str, ...]
    n_cases_matched: int
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "parity_ok": self.parity_ok,
            "mismatches": list(self.mismatches),
            "n_cases_matched": self.n_cases_matched,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class PreRegisteredComparisonReport:
    """Complete exposure-safe, condition-checked, Lean-4 certified paired benchmark report."""

    panel_name: str
    protocol_sha256: str
    verdict: BenchmarkVerdict
    can_claim_generalization: bool
    claim_blockers: tuple[str, ...]
    parity_report: ConditionParityReport
    n_paired: int
    baseline_mean: float
    candidate_mean: float
    mean_delta: float
    median_delta: float
    paired_std: float
    bootstrap_ci95: tuple[float, float]
    wins: int
    losses: int
    ties: int
    loo_sign_stable: bool
    paired_e_value: float
    crn_certificate: TheoremCertificate | None
    minimax_certificate: TheoremCertificate | None
    evalue_certificate: TheoremCertificate | None
    summary: str
    attainability_certificate: TheoremCertificate | None = None
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("preregistered_fgl_eprocess")
    )
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "panel_name": self.panel_name,
            "protocol_sha256": self.protocol_sha256,
            "verdict": self.verdict,
            "can_claim_generalization": self.can_claim_generalization,
            "claim_blockers": list(self.claim_blockers),
            "parity_report": self.parity_report.to_dict(),
            "n_paired": self.n_paired,
            "baseline_mean": round(self.baseline_mean, 6),
            "candidate_mean": round(self.candidate_mean, 6),
            "mean_delta": round(self.mean_delta, 6),
            "median_delta": round(self.median_delta, 6),
            "paired_std": round(self.paired_std, 6),
            "bootstrap_ci95": [round(self.bootstrap_ci95[0], 6), round(self.bootstrap_ci95[1], 6)],
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "loo_sign_stable": self.loo_sign_stable,
            "paired_e_value": round(self.paired_e_value, 5),
            "crn_certificate": self.crn_certificate.to_dict() if self.crn_certificate else None,
            "minimax_certificate": self.minimax_certificate.to_dict()
            if self.minimax_certificate
            else None,
            "evalue_certificate": self.evalue_certificate.to_dict()
            if self.evalue_certificate
            else None,
            "attainability_certificate": (
                self.attainability_certificate.to_dict() if self.attainability_certificate else None
            ),
            "summary": self.summary,
            "method_provenance": self.method_provenance.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def audit_condition_parity(
    spec: BenchmarkProtocolSpec,
    *,
    baseline_condition: BenchmarkRunCondition,
    candidate_condition: BenchmarkRunCondition,
    baseline_case_ids: Sequence[str],
    candidate_case_ids: Sequence[str],
) -> ConditionParityReport:
    """Strictly verify baseline, candidate, and pre-registered protocol share identical conditions & cases."""
    mismatches: list[str] = []
    req = spec.required_condition
    for field_name in ("msa_mode", "n_samples", "n_recycles", "metric_name", "seed_policy"):
        rv = getattr(req, field_name)
        bv = getattr(baseline_condition, field_name)
        cv = getattr(candidate_condition, field_name)
        if bv != rv:
            mismatches.append(f"baseline.{field_name}={bv!r} != protocol.{field_name}={rv!r}")
        if cv != rv:
            mismatches.append(f"candidate.{field_name}={cv!r} != protocol.{field_name}={rv!r}")
        if bv != cv:
            mismatches.append(f"baseline.{field_name}={bv!r} != candidate.{field_name}={cv!r}")

    # Audit arbitrary domain-agnostic protocol_params / extra keys as well
    rp = req.normalized_params()
    bp = baseline_condition.normalized_params()
    cp = candidate_condition.normalized_params()
    for pk in sorted(set(rp) | set(bp) | set(cp)):
        rv, bv, cv = rp.get(pk), bp.get(pk), cp.get(pk)
        if bv != rv:
            mismatches.append(f"baseline.protocol_params[{pk!r}]={bv!r} != protocol={rv!r}")
        if cv != rv:
            mismatches.append(f"candidate.protocol_params[{pk!r}]={cv!r} != protocol={rv!r}")
        if bv != cv:
            mismatches.append(f"baseline.protocol_params[{pk!r}]={bv!r} != candidate={cv!r}")

    req_set = set(spec.case_ids)
    b_set = set(baseline_case_ids)
    c_set = set(candidate_case_ids)
    if b_set != req_set:
        missing = sorted(req_set - b_set)[:5]
        extra = sorted(b_set - req_set)[:5]
        mismatches.append(
            f"baseline case set differs from protocol (missing={missing}, extra={extra})"
        )
    if c_set != req_set:
        missing = sorted(req_set - c_set)[:5]
        extra = sorted(c_set - req_set)[:5]
        mismatches.append(
            f"candidate case set differs from protocol (missing={missing}, extra={extra})"
        )

    matched = len(req_set & b_set & c_set)
    ok = len(mismatches) == 0
    summary = (
        f"Condition parity PASSED ({matched}/{len(req_set)} paired cases, msa_mode={req.msa_mode!r}, "
        f"n_samples={req.n_samples}, n_recycles={req.n_recycles})."
        if ok
        else f"Condition parity BLOCKED ({len(mismatches)} mismatch(es)): "
        + "; ".join(mismatches[:3])
    )
    return ConditionParityReport(
        parity_ok=ok,
        mismatches=tuple(mismatches),
        n_cases_matched=matched,
        summary=summary,
    )


def evaluate_preregistered_comparison(
    spec: BenchmarkProtocolSpec,
    *,
    baseline_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    baseline_condition: BenchmarkRunCondition,
    candidate_condition: BenchmarkRunCondition,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> PreRegisteredComparisonReport:
    """Audit condition parity BEFORE scoring, then compute CRN/minimax/e-value generalization verdict."""
    parity = audit_condition_parity(
        spec,
        baseline_condition=baseline_condition,
        candidate_condition=candidate_condition,
        baseline_case_ids=list(baseline_scores.keys()),
        candidate_case_ids=list(candidate_scores.keys()),
    )
    if not parity.parity_ok:
        return PreRegisteredComparisonReport(
            panel_name=spec.panel_name,
            protocol_sha256=spec.protocol_sha256,
            verdict="invalid_condition_mismatch",
            can_claim_generalization=False,
            claim_blockers=parity.mismatches,
            parity_report=parity,
            n_paired=0,
            baseline_mean=float("nan"),
            candidate_mean=float("nan"),
            mean_delta=float("nan"),
            median_delta=float("nan"),
            paired_std=float("nan"),
            bootstrap_ci95=(float("nan"), float("nan")),
            wins=0,
            losses=0,
            ties=0,
            loo_sign_stable=False,
            paired_e_value=1.0,
            crn_certificate=None,
            minimax_certificate=None,
            evalue_certificate=None,
            summary=(
                f"INVALID COMPARISON on `{spec.panel_name}`: blocked before scoring due to "
                f"{len(parity.mismatches)} condition mismatch(es). Holdout exposure preserved."
            ),
            provenance=capture_provenance(
                input_sha256=spec.protocol_sha256[:16],
                parameters={"verdict": "invalid_condition_mismatch"},
                device="cpu",
            ),
        )

    cids = sorted(spec.case_ids)
    b = np.array([float(baseline_scores[k]) for k in cids], dtype=np.float64)
    c = np.array([float(candidate_scores[k]) for k in cids], dtype=np.float64)
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("baseline_scores and candidate_scores must contain only finite numbers.")

    n = int(b.size)
    diff = c - b
    b_mean = float(np.mean(b))
    c_mean = float(np.mean(c))
    m_delta = float(np.mean(diff))
    med_delta = float(np.median(diff))
    p_std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = n - wins - losses

    # Deterministic paired bootstrap 95% CI
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = (float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975)))

    # Leave-one-out sign stability
    if n > 1 and abs(m_delta) > 1e-12:
        loo_means = (float(np.sum(diff)) - diff) / float(n - 1)
        loo_stable = bool(np.all(np.sign(loo_means) == np.sign(m_delta)))
    else:
        loo_stable = False

    # Exact, 100% order-invariant anytime-valid mixture betting e-process
    # (Waudby-Smith & Ramdas 2024 JRSS-B): E[M_n] <= 1 and P(sup_t M_t >= 1/alpha) <= alpha
    # across EVERY distribution on [-M, M] with E[d_i] <= 0 (including skewed rare-catastrophe nulls).
    e_val, _e_traj = compute_exact_mixture_eprocess(
        diff,
        max_abs_delta=spec.resolved_max_abs_delta(),
        null_assumption=spec.null_assumption,
        symmetric_scale=max(float(spec.min_meaningful_delta) * 2.0, 1e-3),
    )
    e_reject = e_val >= (1.0 / float(spec.alpha))

    # Lean-4 CRN variance certificate
    raw_sx = float(np.std(b, ddof=1)) if n > 1 else 0.0
    raw_sy = float(np.std(c, ddof=1)) if n > 1 else 0.0
    sx = max(raw_sx, 1e-4)
    sy = max(raw_sy, 1e-4)
    rho = float(np.corrcoef(b, c)[0, 1]) if (n > 1 and raw_sx > 1e-9 and raw_sy > 1e-9) else 0.0
    rho = max(-0.999, min(0.999, rho if math.isfinite(rho) else 0.0))
    crn_cert = certify_crn_variance(
        sigma_x=round(sx, 5), sigma_y=round(sy, 5), paired_corr_rho=round(rho, 4)
    )

    # Lean-4 Le Cam / Fano minimax indistinguishability certificate
    eff_for_wall = max(abs(m_delta), 1e-5)
    # Local Gaussian paired KL curvature kappa = 1 / (2 * paired_var)
    kappa = 1.0 / max(2.0 * p_std * p_std, 1e-6)
    minimax_cert = certify_minimax_indistinguishability(
        effect_delta=round(eff_for_wall, 6),
        n_samples=n,
        per_sample_kl_kappa=round(kappa, 4),
        c0_const=1.0,
    )

    # Lean-4 anytime-valid Ville e-value certificate (pure e-value check; NO fabricated ICC!)
    ev_cert = certify_reliability_and_evalue(
        single_draw_icc=None,
        observed_replicates=None,
        e_values=[round(min(e_val, 1e6), 4)],
        alpha=spec.alpha,
    )

    # MS-1: Pre-registered statistical attainability certificate evaluated strictly at
    # spec.min_meaningful_delta (NOT post-hoc observed delta, avoiding the post-hoc power fallacy!)
    attain_cert = certify_attainability(
        effect_size=max(float(spec.min_meaningful_delta), 1e-6),
        sigma=max(p_std, 1e-4),
        n_samples=n,
        alpha=spec.alpha,
        n_exposures=max(1, int(spec.prior_exposures) + 1),
        max_abs_delta=(
            spec.resolved_max_abs_delta() if spec.null_assumption == "bounded_asymmetric" else None
        ),
    )

    blockers: list[str] = []
    if spec.prior_exposures > 0:
        blockers.append(
            f"panel tainted by {spec.prior_exposures} prior exposure(s) (exploratory only)"
        )
    if m_delta <= 0.0:
        blockers.append(f"non-positive mean delta ({m_delta:+.5f})")
    if m_delta < spec.min_meaningful_delta:
        blockers.append(
            f"mean delta ({m_delta:+.5f}) below pre-registered min_meaningful_delta ({spec.min_meaningful_delta:.5f})"
        )
    if ci_lo <= 0.0:
        blockers.append(f"paired bootstrap 95% CI [{ci_lo:+.5f}, {ci_hi:+.5f}] crosses zero")
    if not loo_stable:
        blockers.append("leave-one-out sign is not stable")
    if not e_reject:
        blockers.append(
            f"paired e-process e={e_val:.3f} < 1/alpha={1.0 / spec.alpha:.1f} (does not reject)"
        )
    if minimax_cert.verdict == "obstruction":
        blockers.append(minimax_cert.summary)

    if m_delta < -spec.min_meaningful_delta and ci_hi < 0.0:
        verdict: BenchmarkVerdict = "regression"
        can_claim = False
    elif spec.prior_exposures > 0:
        verdict = "exploratory_only_tainted"
        can_claim = False
    elif not blockers:
        verdict = "confirmed_win"
        can_claim = True
    else:
        verdict = "inconclusive_underpowered"
        can_claim = False

    summary = (
        f"Pre-registered `{spec.panel_name}` (N={n}): {verdict.upper()} | "
        f"mean_delta={m_delta:+.5f} (cand={c_mean:.5f} vs base={b_mean:.5f}), "
        f"W/L={wins}/{losses}, e={e_val:.3f}, can_claim_generalization={can_claim}."
    )
    return PreRegisteredComparisonReport(
        panel_name=spec.panel_name,
        protocol_sha256=spec.protocol_sha256,
        verdict=verdict,
        can_claim_generalization=can_claim,
        claim_blockers=tuple(blockers),
        parity_report=parity,
        n_paired=n,
        baseline_mean=b_mean,
        candidate_mean=c_mean,
        mean_delta=m_delta,
        median_delta=med_delta,
        paired_std=p_std,
        bootstrap_ci95=(ci_lo, ci_hi),
        wins=wins,
        losses=losses,
        ties=ties,
        loo_sign_stable=loo_stable,
        paired_e_value=e_val,
        crn_certificate=crn_cert,
        minimax_certificate=minimax_cert,
        evalue_certificate=ev_cert,
        attainability_certificate=attain_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload({"proto": spec.protocol_sha256, "delta": round(m_delta, 6)}),
            parameters={"n_paired": n, "verdict": verdict, "can_claim": can_claim},
            device="cpu",
        ),
    )
