"""Core types, exact rational arithmetic, and Lean 4 (v4.34.1) / Mathlib SHA-256 provenance registry for ``demotic.theorems``.

Every certificate produced by ``demotic.theorems`` is **self-contained** (zero external runtime
dependency beyond Python stdlib + NumPy) and maps 1-to-1 to a vendored, SHA-256 hash-pinned
Lean 4 (``leanprover/lean4:v4.34.1``) / Mathlib proof file kernel-checked upstream in
``https://github.com/Hazqeel09/solved`` (commit ``fd7aec042333ac5f694fdd446dbb676ca7ca4889``),
plus Demotic's standalone ``DemoticInvariants.lean`` file that is live-verified locally by the
Lean 4.34.1 kernel via ``verify_local_lean_invariants()``. The manifest's own SHA-256 digest
(``LEAN_MANIFEST_SHA256``) is pinned directly in code so tampering both a ``.lean`` source file
and ``lean_manifest.json`` is immediately rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

from demotic._version import __version__ as _DEMOTIC_VERSION
from demotic.core.crypto import sign_dsse_envelope, verify_dsse_envelope
from demotic.types import MethodFidelity

TheoremVerdict = Literal[
    "certified", "warning", "underpowered", "refused", "impossible", "obstruction"
]
THEOREM_CERT_CRYPTO_DOMAIN = "demotic.theorem_certificate.v1"

# Hard-pinned SHA-256 of `lean_manifest.json` bytes (prevents local manifest + proof rewrite forgery)
LEAN_MANIFEST_SHA256: str = "a3066b0fa673a1e3654070541ac557daca09e176fb9c5841c4e66aa0a99eb6df"
LEAN_UPSTREAM_URL: str = "https://github.com/Hazqeel09/solved"

_THEOREMS_DIR = Path(__file__).resolve().parent
_LEAN_PROOFS_DIR = _THEOREMS_DIR / "lean_proofs"
_LEAN_MANIFEST_PATH = _THEOREMS_DIR / "lean_manifest.json"
_MANIFEST_RAW: dict[str, Any] = (
    json.loads(_LEAN_MANIFEST_PATH.read_text(encoding="utf-8"))
    if _LEAN_MANIFEST_PATH.is_file()
    else {"lean_commit": "", "lean_toolchain": "leanprover/lean4:v4.34.1", "families": {}}
)
LEAN_PROVENANCE_COMMIT: str = str(_MANIFEST_RAW.get("lean_commit", ""))
LEAN_TOOLCHAIN: str = str(_MANIFEST_RAW.get("lean_toolchain", "leanprover/lean4:v4.34.1"))
LEAN_MANIFEST: dict[str, dict[str, Any]] = dict(_MANIFEST_RAW.get("families", {}))
LEAN_SUPPORT_FILES: dict[str, str] = dict(_MANIFEST_RAW.get("support_files_sha256", {}))

_FORBIDDEN_LEAN_TOKENS_RE = re.compile(
    r"(?:\b(?:sorry|admit|axiom|native_decide|unsafe|implemented_by|sorryAx"
    r"|opaque|partial|ofReduceBool|reduceBool|run_cmd|addDecl|skipKernelTC)\b"
    r"|decide\s*\+\s*native"
    r"|@\[[^\]]*\bextern\b"
    r"|^\s*import\s+Lean\b)",
    re.MULTILINE,
)

_ALLOWED_LEAN_STANDARD_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Quot.sound", "Classical.choice"}
)


def _strip_lean_comments(src: str) -> str:
    """Strip Lean 4 ``--`` line and nested ``/- ... -/`` block comments while respecting string literals.

    Raises ``ValueError`` if a block comment is left unterminated (preventing comment-smuggling escapes).
    """
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        ch = src[i]
        if depth == 0 and in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth == 0 and ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(ch)
            i += 1
    if depth != 0:
        raise ValueError("Unterminated Lean 4 block comment (`/-` without matching `-/`) detected.")
    return "".join(out)


def _lean_source_is_clean(src: str) -> bool:
    """Return True iff Lean source parses without unterminated comments and contains zero forbidden escape tokens."""
    try:
        code = _strip_lean_comments(src)
    except ValueError:
        return False
    return _FORBIDDEN_LEAN_TOKENS_RE.search(code) is None


def _manifest_file_pinned_ok() -> bool:
    """Verify the on-disk ``lean_manifest.json`` bytes match the code-pinned ``LEAN_MANIFEST_SHA256``."""
    if not _LEAN_MANIFEST_PATH.is_file():
        return False
    return hashlib.sha256(_LEAN_MANIFEST_PATH.read_bytes()).hexdigest() == LEAN_MANIFEST_SHA256


RationalLike = Fraction | int | float | str | np.integer | np.floating


def check_int(
    name: str,
    value: int,
    *,
    low: int | None = None,
    high: int | None = None,
) -> int:
    """Validate an integer parameter strictly (rejects bool, np.bool_, float, and non-ints)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (not bool/float), got {value!r}.")
    iv = int(value)
    if low is not None and iv < low:
        raise ValueError(f"{name} must be >= {low}, got {iv}.")
    if high is not None and iv > high:
        raise ValueError(f"{name} must be <= {high}, got {iv}.")
    return iv


def to_fraction(name: str, value: RationalLike) -> Fraction:
    """Convert a finite numeric or rational value strictly to ``fractions.Fraction`` (rejects bool/NaN/Inf)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must not be a boolean, got {value!r}.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be finite, got {value!r}.")
        return Fraction(str(fv))
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError(f"{name} must be non-empty.")
        if len(s) > 128:
            raise ValueError(
                f"{name} string length ({len(s)}) exceeds safe rational-parser cap of 128 chars."
            )
        # Guard against huge scientific-notation exponents (e.g. "1e100000000") causing big-int DoS
        exp_match = re.search(r"[eE]([+-]?\d+)$", s)
        if exp_match is not None:
            exp_val = int(exp_match.group(1))
            if abs(exp_val) > 1000:
                raise ValueError(
                    f"{name} scientific-notation exponent ({exp_val}) exceeds safe cap [-1000, 1000]: {value!r}."
                )
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{name} is not a valid finite rational: {value!r}.") from exc
    raise TypeError(f"{name} must be rational-convertible, got {type(value).__name__}.")


def check_unit_open(name: str, value: RationalLike) -> Fraction:
    frac = to_fraction(name, value)
    if not (Fraction(0) < frac < Fraction(1)):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {value!r}.")
    return frac


def check_unit_closed(name: str, value: RationalLike) -> Fraction:
    frac = to_fraction(name, value)
    if not (Fraction(0) <= frac <= Fraction(1)):
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}.")
    return frac


def check_finite_float(
    name: str,
    value: float,
    *,
    low: float | None = None,
    high: float | None = None,
    strict_low: bool = False,
    strict_high: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must not be a boolean, got {value!r}.")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if low is not None and ((fv <= low) if strict_low else (fv < low)):
        op = ">" if strict_low else ">="
        raise ValueError(f"{name} must be {op} {low}, got {fv}.")
    if high is not None and ((fv >= high) if strict_high else (fv > high)):
        op = "<" if strict_high else "<="
        raise ValueError(f"{name} must be {op} {high}, got {fv}.")
    return fv


def exact_clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """Exact one-sided ``(1 - delta)`` Clopper-Pearson upper bound for ``k`` events in ``n`` trials."""
    ki = check_int("k", k, low=0)
    ni = check_int("n", n, low=1)
    if ki > ni:
        raise ValueError(f"k must lie in [0, n], got k={ki}, n={ni}.")
    d = check_finite_float("delta", delta, low=0.0, high=1.0, strict_low=True, strict_high=True)
    if ki == 0:
        return -math.expm1(math.log(d) / ni)
    if ki == ni:
        return 1.0

    def _binom_cdf(p: float) -> float:
        if p >= 1.0:
            return 0.0
        total = 0.0
        log_p = math.log(p)
        log_1mp = math.log1p(-p)
        for j in range(ki + 1):
            log_comb = math.lgamma(ni + 1) - math.lgamma(j + 1) - math.lgamma(ni - j + 1)
            total += math.exp(log_comb + j * log_p + (ni - j) * log_1mp)
        return total

    lo, hi = ki / ni, 1.0
    for _ in range(80):
        if hi - lo <= 1e-15:
            break
        mid = 0.5 * (lo + hi)
        if mid >= 1.0 - 1e-15:
            return 1.0
        if _binom_cdf(mid) > d:
            lo = mid
        else:
            hi = mid
    return float(hi)


@dataclass(frozen=True)
class LeanTheoremRef:
    """SHA-256 hash-pinned provenance pointer to the vendored Lean 4 (v4.34.1) proof file."""

    theorem_id: str
    lean_module: str
    title: str
    domain: Literal["statistics", "geometry", "biophysics", "physics"]
    lean_commit: str = ""
    lean_toolchain: str = ""
    lean_sha256: str = ""
    lean_theorem_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.lean_theorem_names, str):
            raise TypeError(
                f"LeanTheoremRef.lean_theorem_names must be a tuple[str, ...], not a bare str ({self.lean_theorem_names!r})."
            )
        entry = LEAN_MANIFEST.get(self.theorem_id, {})
        if not self.lean_commit:
            object.__setattr__(self, "lean_commit", LEAN_PROVENANCE_COMMIT)
        if not self.lean_toolchain:
            object.__setattr__(self, "lean_toolchain", LEAN_TOOLCHAIN)
        if not self.lean_sha256 and "lean_sha256" in entry:
            object.__setattr__(self, "lean_sha256", str(entry["lean_sha256"]))
        if not self.lean_theorem_names and "theorem_names" in entry:
            object.__setattr__(self, "lean_theorem_names", tuple(entry["theorem_names"]))

    def to_dict(self) -> dict[str, object]:
        return {
            "theorem_id": self.theorem_id,
            "lean_module": self.lean_module,
            "title": self.title,
            "domain": self.domain,
            "lean_commit": self.lean_commit,
            "lean_toolchain": self.lean_toolchain,
            "lean_sha256": self.lean_sha256,
            "lean_theorem_names": list(self.lean_theorem_names),
        }


THEOREM_REGISTRY: dict[str, LeanTheoremRef] = {
    "certification_samples": LeanTheoremRef(
        theorem_id="certification_samples",
        lean_module="Formal/Stats/Certification.lean",
        title="Exact sample requirements for certifying a bounded violation rate",
        domain="statistics",
    ),
    "cohort_classification_cost": LeanTheoremRef(
        theorem_id="cohort_classification_cost",
        lean_module="Formal/Stats/ThresholdScreening.lean",
        title="Measurement complexity of adaptive and simultaneous-FWER threshold screening",
        domain="statistics",
    ),
    "separability_ceiling": LeanTheoremRef(
        theorem_id="separability_ceiling",
        lean_module="Formal/Stats/RankingEnvelopes.lean",
        title="Sharp ROC-AUC, PR-AUC, EF, and BEDROC envelopes under total variation overlap",
        domain="statistics",
    ),
    "correlated_portfolio_bounds": LeanTheoremRef(
        theorem_id="correlated_portfolio_bounds",
        lean_module="Formal/Stats/PortfolioBounds.lean",
        title="Sharp correlated portfolio hit-probability bounds and submodular certificates",
        domain="statistics",
    ),
    "variational_goodhart_bounds": LeanTheoremRef(
        theorem_id="variational_goodhart_bounds",
        lean_module="Formal/Stats/GoodhartBounds.lean",
        title="Variational Goodhart theory, heavy-tail Renyi/chi-squared rescue, and Gibbs phase transitions",
        domain="statistics",
    ),
    "active_design_optimality": LeanTheoremRef(
        theorem_id="active_design_optimality",
        lean_module="Formal/Stats/ExperimentalDesign.lean",
        title="Information-geometric active experimental design, Kiefer-Wolfowitz duality, and batch correlation loss",
        domain="statistics",
    ),
    "distribution_shift_barriers": LeanTheoremRef(
        theorem_id="distribution_shift_barriers",
        lean_module="Formal/Stats/DistributionShift.lean",
        title="Non-asymptotic distribution-shift risk envelopes, active target-domain anchoring, and multi-target conflict",
        domain="statistics",
    ),
    "spherical_epitope_separation": LeanTheoremRef(
        theorem_id="spherical_epitope_separation",
        lean_module="Formal/Geometry/SphericalSeparation.lean",
        title="Spherical separation obstructions and bipartite reconciliation duality",
        domain="geometry",
    ),
    "equilibrium_hopfield_barrier": LeanTheoremRef(
        theorem_id="equilibrium_hopfield_barrier",
        lean_module="Formal/Biophysics/HopfieldBarrier.lean",
        title="Multi-species equilibrium Hopfield barriers and therapeutic-window limits",
        domain="biophysics",
    ),
    "kinetic_proofreading_barriers": LeanTheoremRef(
        theorem_id="kinetic_proofreading_barriers",
        lean_module="Formal/Biophysics/KineticProofreading.lean",
        title="Exact kinetic proofreading error-dissipation and multi-stage yield-error barriers",
        domain="biophysics",
    ),
    "nonequilibrium_nonlinear_response": LeanTheoremRef(
        theorem_id="nonequilibrium_nonlinear_response",
        lean_module="Formal/Biophysics/NonequilibriumResponse.lean",
        title="Sharp nonlinear thermodynamic response bounds for nonequilibrium Markov networks",
        domain="biophysics",
    ),
    "jarzynski_fep_barriers": LeanTheoremRef(
        theorem_id="jarzynski_fep_barriers",
        lean_module="Formal/Physics/JarzynskiBounds.lean",
        title="Exact non-asymptotic free-energy perturbation, Bennett acceptance ratio, and Jarzynski bias barriers",
        domain="physics",
    ),
    "feynman_kac_smc_barriers": LeanTheoremRef(
        theorem_id="feynman_kac_smc_barriers",
        lean_module="Formal/Physics/FeynmanKacSMC.lean",
        title="Feynman-Kac and Sequential Monte Carlo steering, importance-sampling collapse, and optimal annealing barriers",
        domain="physics",
    ),
    "wyman_ph_switch_barriers": LeanTheoremRef(
        theorem_id="wyman_ph_switch_barriers",
        lean_module="Formal/Biophysics/WymanLinkage.lean",
        title="Wyman protonation-linkage thermodynamics and sharp recycling-antibody pH-switch ceilings",
        domain="biophysics",
    ),
    "preorganization_binding_barriers": LeanTheoremRef(
        theorem_id="preorganization_binding_barriers",
        lean_module="Formal/Biophysics/Preorganization.lean",
        title="Conformational pre-organization, subspace rigidification laws, and CS/IF kinetic reversal",
        domain="biophysics",
    ),
    "allosteric_coupling_barriers": LeanTheoremRef(
        theorem_id="allosteric_coupling_barriers",
        lean_module="Formal/Biophysics/Allostery.lean",
        title="Quantitative barriers in allosteric cooperativity and multi-domain coupling",
        domain="biophysics",
    ),
    "epistasis_fourier_barriers": LeanTheoremRef(
        theorem_id="epistasis_fourier_barriers",
        lean_module="Formal/Biophysics/Epistasis.lean",
        title="Walsh-Hadamard epistasis barriers, Poelwijk multi-peak reciprocal sign epistasis theorem (EpistasisPoelwijk.lean), and spectral ruggedness",
        domain="biophysics",
    ),
    "drug_resistance_barriers": LeanTheoremRef(
        theorem_id="drug_resistance_barriers",
        lean_module="Formal/Biophysics/DrugResist.lean",
        title="Quantitative barriers in multi-drug synergy, resistance escape, and broad-spectrum pharmacology",
        domain="biophysics",
    ),
    "discrete_tur_barriers": LeanTheoremRef(
        theorem_id="discrete_tur_barriers",
        lean_module="Formal/Physics/DiscreteTUR.lean",
        title="Discrete-time thermodynamic uncertainty relations: counterexamples, sharp hierarchy, and multi-current saturation",
        domain="physics",
    ),
    "conformal_shift_barriers": LeanTheoremRef(
        theorem_id="conformal_shift_barriers",
        lean_module="Formal/Stats/ConformalShift.lean",
        title="Weighted conformal prediction under covariate shift: coverage sandwiches and ESS barriers",
        domain="statistics",
    ),
    "consensus_scoring_barriers": LeanTheoremRef(
        theorem_id="consensus_scoring_barriers",
        lean_module="Formal/Stats/Consensus.lean",
        title="Probabilistic consensus scoring, log-odds ambiguity, and prior-shift calibration",
        domain="statistics",
    ),
    "reliability_attenuation_barriers": LeanTheoremRef(
        theorem_id="reliability_attenuation_barriers",
        lean_module="Formal/Stats/Reliability.lean",
        title="Assay reproducibility attenuation, optional stopping, and anytime-valid e-value barriers",
        domain="statistics",
    ),
    "pareto_procrustes_geometry": LeanTheoremRef(
        theorem_id="pareto_procrustes_geometry",
        lean_module="Formal/Geometry/ParetoRMSD.lean",
        title="Pareto scalarization completeness, hypervolume monotonicity, and sharp dRMSD-Procrustes geometry",
        domain="geometry",
    ),
    "backbone_kinematics_barriers": LeanTheoremRef(
        theorem_id="backbone_kinematics_barriers",
        lean_module="Formal/Geometry/BackboneKin.lean",
        title="Discrete kinematic chain reachability, two-link closure, Fenchel turning curvature, and torsion lever-arm bounds",
        domain="geometry",
    ),
    "se3_frame_equivariance": LeanTheoremRef(
        theorem_id="se3_frame_equivariance",
        lean_module="Formal/Geometry/SE3Frames.lean",
        title="SE(3) local-frame equivariance, FAPE invariance, chiral reflection sign flip, and 1D-vs-2D Monge obstruction",
        domain="geometry",
    ),
    "steric_packing_barriers": LeanTheoremRef(
        theorem_id="steric_packing_barriers",
        lean_module="Formal/Geometry/StericPack.lean",
        title="Clash-free Rg lower floor, excluded-volume packing wall, minimal clash-repair displacement, and Rankin coordination ceiling",
        domain="geometry",
    ),
    "structural_metric_barriers": LeanTheoremRef(
        theorem_id="structural_metric_barriers",
        lean_module="Formal/Geometry/StructMetric.lean",
        title="Multi-threshold GDT-to-TM layer-cake sandwich, 85/256 GDT-RMSD Markov floor, and superposition conflict barriers",
        domain="geometry",
    ),
    "generator_selector_barriers": LeanTheoremRef(
        theorem_id="generator_selector_barriers",
        lean_module="Formal/Stats/GenSelect.lean",
        title="Generator-ceiling vs selector-regret decomposition, Best-of-K sample sandwich, 1/(K+1) diminishing returns, and 2*eps scorer margin",
        domain="statistics",
    ),
    "precision_diffusion_barriers": LeanTheoremRef(
        theorem_id="precision_diffusion_barriers",
        lean_module="Formal/Stats/PrecisionDrift.lean",
        title="Higham gamma_K multiplicative rounding, hybrid trunk-denoiser precision drift, sub-ULP stagnation, and double-rounding bounds",
        domain="statistics",
    ),
    "flow_matching_straightness": LeanTheoremRef(
        theorem_id="flow_matching_straightness",
        lean_module="Formal/Physics/FlowMatching.lean",
        title="Discrete Benamou-Brenier kinetic action floor, rectified-flow contraction, 1-step Euler straightness, and CFM equivalence",
        domain="physics",
    ),
    "pk_compartment_dosing": LeanTheoremRef(
        theorem_id="pk_compartment_dosing",
        lean_module="Formal/Biophysics/PKCompartment.lean",
        title="Multi-dose pharmacokinetic steady-state accumulation, exact loading dose, therapeutic window tau wall, and clearance AUC invariance",
        domain="biophysics",
    ),
    "kabsch_chiral_rigidity": LeanTheoremRef(
        theorem_id="kabsch_chiral_rigidity",
        lean_module="Formal/Geometry/KabschRigid.lean",
        title="Kabsch-Umeyama SO(3) chiral reflection 4*sigma_min gap, Von Neumann trace ceiling, and centroid Pythagorean decoupling",
        domain="geometry",
    ),
    "distance_geometry_closure": LeanTheoremRef(
        theorem_id="distance_geometry_closure",
        lean_module="Formal/Geometry/TriangleClosure.lean",
        title="Schoenberg Gram PSD realizability, Cayley-Menger 3-point/4-point closure, triangle-repair floor, and rank-1 expressivity separation",
        domain="geometry",
    ),
    "docking_funnel_barriers": LeanTheoremRef(
        theorem_id="docking_funnel_barriers",
        lean_module="Formal/Geometry/FunnelDocking.lean",
        title="Conical funnel self-jamming wall, aperture ballistic capture, and inelastic bounce-out energy ceiling",
        domain="geometry",
    ),
    "proper_scoring_calibration": LeanTheoremRef(
        theorem_id="proper_scoring_calibration",
        lean_module="Formal/Stats/ProperScoring.lean",
        title="Strictly proper Brier calibration-refinement decomposition, ECE^2 <= Cal <= ECE sandwich, log-loss clipping, and temperature rank invariance",
        domain="statistics",
    ),
    "ensemble_diversity_barriers": LeanTheoremRef(
        theorem_id="ensemble_diversity_barriers",
        lean_module="Formal/Stats/EnsembleBlend.lean",
        title="Krogh-Vedelsby ambiguity decomposition, equicorrelated variance floor rho*sigma^2, optimal weak-model blending, and negative-weight blowup",
        domain="statistics",
    ),
    "split_leakage_barriers": LeanTheoremRef(
        theorem_id="split_leakage_barriers",
        lean_module="Formal/Stats/SplitLeakage.lean",
        title="Scaffold/cluster-split leakage collision floor, Kish cluster design effect, Y-randomization null R^2, and LOO leverage identity",
        domain="statistics",
    ),
    "multifidelity_surrogate_barriers": LeanTheoremRef(
        theorem_id="multifidelity_surrogate_barriers",
        lean_module="Formal/Stats/MultiFidelity.lean",
        title="Smith-rule screening cascade optimality, Peherstorfer-Willcox multi-fidelity control-variate threshold, and Surrogate-Paradox rho_TS^2 + rho_SY^2 > 1 barrier",
        domain="statistics",
    ),
    "diffusion_snr_barriers": LeanTheoremRef(
        theorem_id="diffusion_snr_barriers",
        lean_module="Formal/Physics/DiffusionSNR.lean",
        title="VP/VE log-SNR monotonicity, Tweedie posterior-mean identity, Wiener MMSE ceiling, Guo-Shamai-Verdu I-MMSE, and uniform log-SNR optimality",
        domain="physics",
    ),
    "hessian_quantization_barriers": LeanTheoremRef(
        theorem_id="hessian_quantization_barriers",
        lean_module="Formal/Stats/HessianQuant.lean",
        title="Diagonal Hessian 1/4-per-bit quantization law, GPTQ Schur compensation, AM-GM water-filling bit allocation, and outlier (M/sigma)^2 MSE blowup",
        domain="statistics",
    ),
    "pocs_projection_barriers": LeanTheoremRef(
        theorem_id="pocs_projection_barriers",
        lean_module="Formal/Geometry/POCSProject.lean",
        title="POCS alternating projection Fejer monotonicity, Friedrichs two-subspace contraction c^(2k), and relaxed descent omega*(2-omega)",
        domain="geometry",
    ),
    "symplectic_md_barriers": LeanTheoremRef(
        theorem_id="symplectic_md_barriers",
        lean_module="Formal/Physics/SymplecticMD.lean",
        title="Velocity-Verlet symplectic stability (omega*h < 2), exact conserved shadow Hamiltonian, Euler energy blowup, and Langevin FDT noise variance",
        domain="physics",
    ),
    "glycan_shield_barriers": LeanTheoremRef(
        theorem_id="glycan_shield_barriers",
        lean_module="Formal/Biophysics/GlycanShield.lean",
        title="Lee-Richards probe inflation (1 + r_p/R)^2, spherical-cap glycan solid-angle occlusion, union-bound unshielded floor, and cleft accessibility",
        domain="biophysics",
    ),
    "enzyme_bioavailability_barriers": LeanTheoremRef(
        theorem_id="enzyme_bioavailability_barriers",
        lean_module="Formal/Biophysics/EnzymeBioavail.lean",
        title="Cheng-Prusoff competitive/uncompetitive IC50-Ki conversion, well-stirred hepatic extraction E_H, and multiplicative oral bioavailability F",
        domain="biophysics",
    ),
    "msa_covariation_barriers": LeanTheoremRef(
        theorem_id="msa_covariation_barriers",
        lean_module="Formal/Stats/MSACovariation.lean",
        title="Cluster-reweighted MSA effective depth N_eff, 3-node partial correlation, Schur precision, sampling variance (1-r^2)^2/N_eff, and transitive contact PPV",
        domain="statistics",
    ),
    "loop_entropy_thermostability": LeanTheoremRef(
        theorem_id="loop_entropy_thermostability",
        lean_module="Formal/Biophysics/LoopEntropy.lean",
        title="Jacobson-Stockmayer loop-closure entropy -(3/2) R ln n, cyclization ddG, Gibbs-Helmholtz stability curve, and linear DeltaTm shift",
        domain="biophysics",
    ),
    "debye_huckel_electrostatics": LeanTheoremRef(
        theorem_id="debye_huckel_electrostatics",
        lean_module="Formal/Physics/DebyeHuckel.lean",
        title="Screened Yukawa electrostatics, Debye screening length C/sqrt(I), cutoff tail ceiling, and exact Manning counterion condensation",
        domain="physics",
    ),
    "turing_fisher_transport": LeanTheoremRef(
        theorem_id="turing_fisher_transport",
        lean_module="Formal/Biophysics/TuringFisher.lean",
        title="Turing reaction-diffusion bifurcation margin, critical wavenumber q_c, and Fisher-KPP minimum spatial wave speed 2*sqrt(D*r)",
        domain="biophysics",
    ),
    "noise_scaling_barriers": LeanTheoremRef(
        theorem_id="noise_scaling_barriers",
        lean_module="Formal/Stats/NoiseScaling.lean",
        title="Ridge effective degrees of freedom, Mallows Cp expectation, Chinchilla symmetric floor, and exact excess noise-overfit delta",
        domain="statistics",
    ),
    "crn_variance_reduction": LeanTheoremRef(
        theorem_id="crn_variance_reduction",
        lean_module="Formal/Stats/CRNVariance.lean",
        title="Common Random Numbers paired-difference variance reduction, antithetic variates, seat-swapped bias cancellation, and stratified variance",
        domain="statistics",
    ),
    "anytime_lockstep_stopping": LeanTheoremRef(
        theorem_id="anytime_lockstep_stopping",
        lean_module="Formal/Physics/AnytimeLockstep.lean",
        title="Lockstep grid snapping, optimal anytime stopping (t*, u*), clamped score normalization, and proportional compute allocation",
        domain="physics",
    ),
    "shrinkage_estimation_barriers": LeanTheoremRef(
        theorem_id="shrinkage_estimation_barriers",
        lean_module="Formal/Stats/LedoitWolf.lean",
        title="Ledoit-Wolf optimal shrinkage alpha* = b^2/(b^2+d^2), shrunk condition number, Marchenko-Pastur spectral wall, and regularized LDA SNR",
        domain="statistics",
    ),
    "minimax_indistinguishability": LeanTheoremRef(
        theorem_id="minimax_indistinguishability",
        lean_module="Formal/Stats/FanoLeCam.lean",
        title="Le Cam TV/Pinsker lower bound, Fano error floor, Chernoff-Bhattacharyya overlap, and KL-tensorization sample wall c0/(kappa*delta^2)",
        domain="statistics",
    ),
    "markov_mixing_barriers": LeanTheoremRef(
        theorem_id="markov_mixing_barriers",
        lean_module="Formal/Stats/MarkovMixing.lean",
        title="TV-chi^2 L2 contraction, spectral mixing-time ceiling, and full discrete Cheeger inequality (MarkovCheeger.lean)",
        domain="statistics",
    ),
    "info_thermo_barriers": LeanTheoremRef(
        theorem_id="info_thermo_barriers",
        lean_module="Formal/Physics/InfoThermo.lean",
        title="Landauer erasure heat floor, Carnot and Curzon-Ahlborn efficiency, and Sagawa-Ueda Maxwell-demon closed-cycle work bound",
        domain="physics",
    ),
    "contrastive_quantum_barriers": LeanTheoremRef(
        theorem_id="contrastive_quantum_barriers",
        lean_module="Formal/Stats/ContrastiveInfo.lean",
        title="InfoNCE log-K mutual-information cap, EWC Pareto optimum, KV-cache logit drift, Schrodinger-Robertson uncertainty, and Fuchs-van de Graaf bounds",
        domain="statistics",
    ),
    "surrogate_paradox_barriers": LeanTheoremRef(
        theorem_id="surrogate_paradox_barriers",
        lean_module="Formal/Stats/SurrogateParadox.lean",
        title="Exact Surrogate-Paradox sign-preservation cone (rho_TS^2 + rho_SY^2 > 1), 4-point reversal witness, Prentice mediation, Simpson reversal, and Manski partial-ID bounds",
        domain="statistics",
    ),
    "distance_geometry_gram_barriers": LeanTheoremRef(
        theorem_id="distance_geometry_gram_barriers",
        lean_module="Formal/Geometry/DistGeom.lean",
        title="Schoenberg Gram PSD realizability, triangle-repair floor, simplex dimension wall, TM-score RMSD envelope, and Rg superposition floor",
        domain="geometry",
    ),
    "chernoff_stein_barriers": LeanTheoremRef(
        theorem_id="chernoff_stein_barriers",
        lean_module="Formal/Stats/ChernoffStein.lean",
        title="Neyman-Pearson optimality, Chernoff-t ceiling, product exponential decay, minimum length floor, and multiclass union exponent",
        domain="statistics",
    ),
    "quantum_fidelity_barriers": LeanTheoremRef(
        theorem_id="quantum_fidelity_barriers",
        lean_module="Formal/Physics/QuantumBounds.lean",
        title="Schrodinger-Robertson uncertainty, Fuchs-van de Graaf fidelity sandwich, Heisenberg vs SQL scaling, no-cloning overlap, and depolarizing channel fidelity",
        domain="physics",
    ),
    "anytime_evalue_barriers": LeanTheoremRef(
        theorem_id="anytime_evalue_barriers",
        lean_module="Formal/Stats/AnytimeEValue.lean",
        title="Arbitrary-dependence e-value mixture validity, Wang-Ramdas e-BH FDR control, e-Bonferroni dominance, selection variance ceiling, and sub-Gaussian max ceiling",
        domain="statistics",
    ),
    "noisy_bisect_barriers": LeanTheoremRef(
        theorem_id="noisy_bisect_barriers",
        lean_module="Formal/Stats/NoisyBisect.lean",
        title="Noisy bisection tight query bounds, betting log-wealth quadratic floor, expected log-wealth sample floor, Chebyshev power, exposure Bonferroni M/alpha, and Wald SPRT identity (WaldSequential.lean)",
        domain="statistics",
    ),
    "leaderboard_overfit_barriers": LeanTheoremRef(
        theorem_id="leaderboard_overfit_barriers",
        lean_module="Formal/Stats/LeaderboardFit.lean",
        title="Inverse-variance CV/public fusion, public-private shakeup variance, adaptive probe bias sigma*sqrt(2*ln(M)/n), OOF leakage bias floor, and ladder budget",
        domain="statistics",
    ),
    "online_elond_barriers": LeanTheoremRef(
        theorem_id="online_elond_barriers",
        lean_module="Formal/Stats/OnlineELOND.lean",
        title="Online e-LOND sequential FDR control under arbitrary dependence, e-LOND dominance over Bonferroni, plus ComputeScaling.lean Amdahl/roofline/successive-halving bounds",
        domain="statistics",
    ),
    "kalman_fusion_barriers": LeanTheoremRef(
        theorem_id="kalman_fusion_barriers",
        lean_module="Formal/Stats/KalmanFusion.lean",
        title="Optimal Kalman gain variance, exact steady-state DARE, information-form multi-sensor fusion ceiling, delayed measurement inflation, and NIS Mahalanobis gate",
        domain="statistics",
    ),
    "distillation_corpus_barriers": LeanTheoremRef(
        theorem_id="distillation_corpus_barriers",
        lean_module="Formal/Stats/DistillCorpus.lean",
        title="Knowledge-distillation KL risk decomposition, finite-corpus OOD generalization floor (1 - p_seen)*R_ood, retrieval variance reduction, temperature softmax entropy, and rate-distortion",
        domain="statistics",
    ),
    "avidity_hook_barriers": LeanTheoremRef(
        theorem_id="avidity_hook_barriers",
        lean_module="Formal/Biophysics/AvidityHook.lean",
        title="Ternary PROTAC/glue hook-effect peak L* = sqrt(K1*K2) & log-symmetry, bivalent chelate avidity beta = 2 + C_eff/Kd, selectivity amplification ceiling, and multivalent threshold",
        domain="biophysics",
    ),
    "potts_gauge_barriers": LeanTheoremRef(
        theorem_id="potts_gauge_barriers",
        lean_module="Formal/Physics/PottsGauge.lean",
        title="Zero-sum Potts gauge Frobenius optimality, gauge-invariant Boltzmann law, multi-information independence floor, Chow-Liu tree optimality, and log-Z convexity",
        domain="physics",
    ),
}


def _compute_certificate_content_sha256(cert: TheoremCertificate) -> str:
    """Compute canonical SHA-256 digest binding every claim/verdict/metric field of ``TheoremCertificate``."""
    bv = float(cert.bound_value)
    bv_norm: float | str = (
        round(bv, 12) if math.isfinite(bv) else ("nan" if math.isnan(bv) else str(bv))
    )
    payload = {
        "theorem_id": cert.theorem_id,
        "lean_module": cert.lean_module,
        "lean_commit": cert.lean_commit,
        "lean_toolchain": cert.lean_toolchain,
        "lean_sha256": cert.lean_sha256,
        "lean_theorem_names": list(cert.lean_theorem_names),
        "verdict": cert.verdict,
        "epistemic_status": cert.epistemic_status,
        "input_fidelity": cert.input_fidelity,
        "input_is_in_sample": bool(cert.input_is_in_sample),
        "headline_metric": cert.headline_metric,
        "bound_value": bv_norm,
        "exact_rational": cert.exact_rational,
        "summary": cert.summary,
        "actionable_fix": cert.actionable_fix,
        "assumptions": list(cert.assumptions),
        "metrics": cert.metrics,
        "computation_context": dict(cert.computation_context),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_uv_lock_sha256() -> str | None:
    """Return SHA-256 of repo `uv.lock` when running from a source checkout, else None."""
    lock_p = Path(__file__).resolve().parents[3] / "uv.lock"
    if lock_p.is_file():
        return hashlib.sha256(lock_p.read_bytes()).hexdigest()
    return None


@dataclass(frozen=True)
class TheoremCertificate:
    """Cryptographically hash-pinned proof-carrying certificate attached to Demotic reports and decisions."""

    theorem_id: str
    lean_module: str
    verdict: TheoremVerdict
    headline_metric: str
    bound_value: float
    exact_rational: str | None
    summary: str
    actionable_fix: str
    assumptions: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    lean_commit: str = ""
    lean_toolchain: str = ""
    lean_sha256: str = ""
    lean_theorem_names: tuple[str, ...] = ()
    input_fidelity: MethodFidelity = "faithful"
    input_is_in_sample: bool = False
    epistemic_status: Literal["formal_bound", "heuristic_input_bound", "in_sample_diagnostic"] = (
        "formal_bound"
    )
    certificate_content_sha256: str = ""
    computation_context: dict[str, Any] = field(default_factory=dict)
    dsse_envelope: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.assumptions, str):
            raise TypeError(
                f"TheoremCertificate.assumptions must be a tuple[str, ...], not a bare str ({self.assumptions!r}). "
                "Did you forget a trailing comma in a 1-tuple?"
            )
        if isinstance(self.lean_theorem_names, str):
            raise TypeError(
                f"TheoremCertificate.lean_theorem_names must be a tuple[str, ...], not a bare str ({self.lean_theorem_names!r})."
            )
        if self.input_fidelity not in ("faithful", "approximate", "inspired_by", "rank_ordinal"):
            raise ValueError(
                f"Invalid TheoremCertificate.input_fidelity={self.input_fidelity!r}; "
                "must be one of 'faithful', 'approximate', 'inspired_by', 'rank_ordinal'."
            )
        entry = LEAN_MANIFEST.get(self.theorem_id, {})
        if not self.lean_commit:
            object.__setattr__(self, "lean_commit", LEAN_PROVENANCE_COMMIT)
        if not self.lean_toolchain:
            object.__setattr__(self, "lean_toolchain", LEAN_TOOLCHAIN)
        if not self.lean_sha256 and "lean_sha256" in entry:
            object.__setattr__(self, "lean_sha256", str(entry["lean_sha256"]))
        if not self.lean_theorem_names and "theorem_names" in entry:
            object.__setattr__(self, "lean_theorem_names", tuple(entry["theorem_names"]))
        # Structural anti-proof-laundering guard (MS-4): a certificate fed heuristic or in-sample
        # inputs can NEVER report verdict='certified' as a formal guarantee!
        if self.input_is_in_sample:
            object.__setattr__(self, "epistemic_status", "in_sample_diagnostic")
            if self.verdict == "certified":
                object.__setattr__(self, "verdict", "warning")
            if not self.summary.startswith("[IN-SAMPLE INPUT"):
                object.__setattr__(
                    self,
                    "summary",
                    f"[IN-SAMPLE INPUT — NOT OUT-OF-SAMPLE CERTIFIED] {self.summary}",
                )
        elif self.input_fidelity != "faithful":
            object.__setattr__(self, "epistemic_status", "heuristic_input_bound")
            if self.verdict == "certified":
                object.__setattr__(self, "verdict", "warning")
            if not self.summary.startswith("[HEURISTIC INPUT"):
                object.__setattr__(
                    self,
                    "summary",
                    f"[HEURISTIC INPUT ({self.input_fidelity}) — NOT FORMALLY CERTIFIED] {self.summary}",
                )
        # Bind content digest only when unset at construction; dataclasses.replace() keeps the
        # old digest so mutating verdict/bound_value/metrics is caught by provenance verification!
        if not self.certificate_content_sha256:
            object.__setattr__(
                self, "certificate_content_sha256", _compute_certificate_content_sha256(self)
            )

    def verify_integrity(
        self,
        *,
        ed25519_public_key: str | bytes | None = None,
        require_attested: bool = False,
    ) -> bool:
        """Trust-boundary integrity check (called automatically by ``DemoticReport.to_dict()``)."""
        return verify_theorem_certificate_provenance(
            self,
            ed25519_public_key=ed25519_public_key,
            require_attested=require_attested,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "theorem_id": self.theorem_id,
            "lean_module": self.lean_module,
            "lean_commit": self.lean_commit,
            "lean_toolchain": self.lean_toolchain,
            "lean_sha256": self.lean_sha256,
            "lean_theorem_names": list(self.lean_theorem_names),
            "verdict": self.verdict,
            "epistemic_status": self.epistemic_status,
            "input_fidelity": self.input_fidelity,
            "input_is_in_sample": self.input_is_in_sample,
            "headline_metric": self.headline_metric,
            "bound_value": round(float(self.bound_value), 6)
            if math.isfinite(float(self.bound_value))
            else None,
            "exact_rational": self.exact_rational,
            "summary": self.summary,
            "actionable_fix": self.actionable_fix,
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
            "certificate_content_sha256": self.certificate_content_sha256,
            "computation_context": dict(self.computation_context),
            "dsse_envelope": dict(self.dsse_envelope) if self.dsse_envelope is not None else None,
            "attested_asymmetric": self.dsse_envelope is not None,
        }

    def to_markdown(self) -> str:
        att_tag = "Ed25519-attested" if self.dsse_envelope is not None else "unattested"
        tag = (
            f"{self.verdict.upper()} · {att_tag}"
            if self.epistemic_status == "formal_bound"
            else f"{self.verdict.upper()} ({self.epistemic_status}, {att_tag})"
        )
        return (
            f"**[{tag}] `{self.theorem_id}`** (`{self.lean_module}`, "
            f"`sha256:{self.lean_sha256[:12]}`): {self.summary} — *Action:* {self.actionable_fix}"
        )


def attest_theorem_certificate(
    cert: TheoremCertificate,
    *,
    ed25519_private_key: str | bytes,
    input_sha256: str = "",
    metric_id: str = "",
    seed: int | None = None,
    extra_context: Mapping[str, Any] | None = None,
) -> TheoremCertificate:
    """MS-13 Computation-Bound Attestation: bind ``cert`` to its computation context and sign with Ed25519 DSSE.

    Binds the certificate digest to ``demotic_version``, ``lean_manifest_sha256``, optional
    ``input_sha256``, ``metric_id``, ``seed``, and ``uv_lock_sha256`` inside an RFC 8032 Ed25519
    DSSE in-toto v1 envelope so third parties can distinguish genuine attested computations from
    freshly minted self-consistent dicts.
    """
    ctx: dict[str, Any] = {
        **dict(cert.computation_context),
        "demotic_version": _DEMOTIC_VERSION,
        "lean_manifest_sha256": LEAN_MANIFEST_SHA256,
    }
    if input_sha256:
        ctx["input_sha256"] = str(input_sha256)
    if metric_id:
        ctx["metric_id"] = str(metric_id)
    if seed is not None:
        ctx["seed"] = int(seed)
    lock_sha = _resolve_uv_lock_sha256()
    if lock_sha is not None:
        ctx["uv_lock_sha256"] = lock_sha
    if extra_context:
        for k, v in extra_context.items():
            ctx[str(k)] = v

    rebound = replace(
        cert,
        computation_context=ctx,
        certificate_content_sha256="",
        dsse_envelope=None,
    )
    stmt_bytes = json.dumps(
        {
            "theorem_id": rebound.theorem_id,
            "certificate_content_sha256": rebound.certificate_content_sha256,
            "lean_sha256": rebound.lean_sha256,
            "computation_context": rebound.computation_context,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    env = sign_dsse_envelope(
        stmt_bytes,
        private_key=ed25519_private_key,
        artifact_domain=THEOREM_CERT_CRYPTO_DOMAIN,
    )
    return replace(rebound, dsse_envelope=dict(env))


def tag_certificate_input_epistemics(
    cert: TheoremCertificate,
    *,
    input_fidelity: MethodFidelity,
    input_is_in_sample: bool = False,
    reason: str = "",
) -> TheoremCertificate:
    """Propagate input epistemic fidelity/taint onto ``cert`` (downgrades heuristic/in-sample CERTIFIED -> WARNING)."""
    new_assumptions = (*cert.assumptions, reason) if reason else cert.assumptions
    return replace(
        cert,
        input_fidelity=input_fidelity,
        input_is_in_sample=bool(input_is_in_sample),
        assumptions=new_assumptions,
        certificate_content_sha256="",
        dsse_envelope=None,
    )


def verify_theorem_certificate_provenance(
    cert: TheoremCertificate,
    *,
    ed25519_public_key: str | bytes | None = None,
    require_attested: bool = False,
) -> bool:
    """Verify manifest pin, vendored Lean 4.34.1 SHA-256/tokens, content digest, and optional Ed25519 DSSE attestation.

    When ``ed25519_public_key`` is supplied or ``require_attested=True``, rejects any unattested
    self-minted ``TheoremCertificate`` (closing the self-consistency vs. provenance gap, MS-13).
    """
    if not _manifest_file_pinned_ok():
        return False
    if cert.theorem_id not in THEOREM_REGISTRY or cert.theorem_id not in LEAN_MANIFEST:
        return False
    if not cert.certificate_content_sha256:
        return False
    if cert.certificate_content_sha256 != _compute_certificate_content_sha256(cert):
        return False
    entry = LEAN_MANIFEST[cert.theorem_id]
    if entry.get("has_sorry_or_admit") or entry.get("has_forbidden_axiom_or_escape"):
        return False
    expected_sha = str(entry.get("lean_sha256", ""))
    if not expected_sha or cert.lean_sha256 != expected_sha:
        return False
    if cert.lean_commit != LEAN_PROVENANCE_COMMIT or cert.lean_toolchain != LEAN_TOOLCHAIN:
        return False
    rel_files = entry.get("vendored_files", [])
    if not rel_files:
        return False
    live_hashes: list[str] = []
    for rel in rel_files:
        p = _LEAN_PROOFS_DIR / rel
        if not p.is_file():
            return False
        raw = p.read_bytes()
        live_hashes.append(hashlib.sha256(raw).hexdigest())
        if not _lean_source_is_clean(raw.decode("utf-8")):
            return False
    live_combined = (
        live_hashes[0]
        if len(live_hashes) == 1
        else hashlib.sha256("|".join(live_hashes).encode("utf-8")).hexdigest()
    )
    if live_combined != cert.lean_sha256:
        return False

    # MS-13: Asymmetric computation-bound attestation check
    if require_attested or ed25519_public_key is not None:
        if cert.dsse_envelope is None or ed25519_public_key is None:
            return False
        ok, payload, _reason = verify_dsse_envelope(
            cert.dsse_envelope,
            public_key=ed25519_public_key,
            expected_artifact_domain=THEOREM_CERT_CRYPTO_DOMAIN,
        )
        if not ok or payload is None:
            return False
        try:
            body = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return False
        if (
            body.get("theorem_id") != cert.theorem_id
            or body.get("certificate_content_sha256") != cert.certificate_content_sha256
            or body.get("lean_sha256") != cert.lean_sha256
            or body.get("computation_context") != cert.computation_context
        ):
            return False
    return True


def verify_all_vendored_lean_proofs() -> dict[str, object]:
    """Audit ``lean_manifest.json`` against ``LEAN_MANIFEST_SHA256`` and all 68+ vendored Lean 4.34.1 files."""
    checked = 0
    failed: list[str] = []
    total_theorems = 0
    total_lemmas = 0
    manifest_pinned = _manifest_file_pinned_ok()
    if not manifest_pinned:
        failed.append("lean_manifest.json SHA-256 does not match code-pinned LEAN_MANIFEST_SHA256")

    for tid, ref in sorted(THEOREM_REGISTRY.items()):
        entry = LEAN_MANIFEST.get(tid)
        if not entry:
            failed.append(f"{tid}: missing from lean_manifest.json")
            continue
        dummy = TheoremCertificate(
            theorem_id=tid,
            lean_module=ref.lean_module,
            verdict="certified",
            headline_metric="provenance_check",
            bound_value=0.0,
            exact_rational=None,
            summary="provenance check",
            actionable_fix="none",
        )
        if not verify_theorem_certificate_provenance(dummy):
            failed.append(f"{tid}: SHA-256 or forbidden-token verification failed")
        else:
            checked += 1
            total_theorems += int(entry.get("n_theorems", 0))
            total_lemmas += int(entry.get("n_lemmas", 0))

    # Also verify vendored support files (Formal/Stats/Divergence.lean, DemoticInvariants.lean, toolchain, lakefile)
    support_checked = 0
    for srel, expected_sha in sorted(LEAN_SUPPORT_FILES.items()):
        sp = _LEAN_PROOFS_DIR / srel
        if not sp.is_file():
            failed.append(f"support:{srel}: missing")
            continue
        raw = sp.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            failed.append(f"support:{srel}: SHA-256 mismatch")
            continue
        if srel.endswith(".lean") and not _lean_source_is_clean(raw.decode("utf-8")):
            failed.append(f"support:{srel}: forbidden Lean token or unterminated comment detected")
            continue
        support_checked += 1

    return {
        "all_verified": len(failed) == 0 and manifest_pinned and checked == len(THEOREM_REGISTRY),
        "manifest_sha256_pinned": manifest_pinned,
        "manifest_sha256": LEAN_MANIFEST_SHA256,
        "n_families_verified": checked,
        "n_families_total": len(THEOREM_REGISTRY),
        "n_support_files_verified": support_checked,
        "total_theorems_verified": total_theorems,
        "total_lemmas_verified": total_lemmas,
        "total_declarations_verified": total_theorems + total_lemmas,
        "lean_upstream_url": LEAN_UPSTREAM_URL,
        "lean_commit": LEAN_PROVENANCE_COMMIT,
        "lean_toolchain": LEAN_TOOLCHAIN,
        "verification_scope": "sha256_pinned_sources_kernel_checked_upstream_plus_local_invariants",
        "failed": failed,
    }


def _find_lean_binary() -> str | None:
    """Locate an installed Lean 4 binary on PATH or under ``~/.elan/bin/lean``."""
    found = shutil.which("lean")
    if found:
        return found
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.is_file() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    return None


def _parse_print_axioms_output(
    stdout: str, expected_qualified: Sequence[str]
) -> tuple[bool, dict[str, list[str]], list[str]]:
    """Parse Lean 4 ``#print axioms`` output; return ``(axioms_ok, axioms_by_thm, errors)``."""
    axioms_by_thm: dict[str, list[str]] = {}
    errors: list[str] = []
    dep_re = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
    none_re = re.compile(r"^'([^']+)'\s+does not depend on any axioms\s*$")
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_dep = dep_re.match(line)
        if m_dep:
            name = m_dep.group(1)
            ax_list = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            axioms_by_thm[name] = ax_list
            disallowed = [a for a in ax_list if a not in _ALLOWED_LEAN_STANDARD_AXIOMS]
            if disallowed:
                errors.append(f"{name}: disallowed axiom(s) {disallowed}")
            continue
        m_none = none_re.match(line)
        if m_none:
            axioms_by_thm[m_none.group(1)] = []
            continue
    for qname in expected_qualified:
        if qname not in axioms_by_thm:
            errors.append(f"Missing #print axioms output for {qname}")
    return len(errors) == 0 and len(axioms_by_thm) >= len(expected_qualified), axioms_by_thm, errors


def verify_local_lean_invariants(
    *, require_lean: bool = False, timeout_s: float = 60.0
) -> dict[str, object]:
    """Live kernel-check ``DemoticInvariants.lean`` (SHA-256 + tokens BEFORE execution + ``#print axioms``)."""
    inv_path = _LEAN_PROOFS_DIR / "DemoticInvariants.lean"
    if not inv_path.is_file():
        return {
            "checked_by_lean_kernel": False,
            "verified": False,
            "error": f"Missing {inv_path}",
        }
    raw = inv_path.read_bytes()
    src = raw.decode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    expected_sha = LEAN_SUPPORT_FILES.get("DemoticInvariants.lean", "")
    sha_ok = bool(expected_sha) and (sha == expected_sha) and _manifest_file_pinned_ok()
    clean_tokens = _lean_source_is_clean(src)

    # CRITICAL SECURITY GATE: verify pinned SHA-256 and clean tokens BEFORE invoking the Lean subprocess!
    if not sha_ok or not clean_tokens:
        return {
            "checked_by_lean_kernel": False,
            "lean_available": _find_lean_binary() is not None,
            "sha256_ok": sha_ok,
            "clean_tokens": clean_tokens,
            "axioms_ok": False,
            "version_ok": False,
            "verified": False,
            "file": str(inv_path),
            "sha256": sha,
            "error": (
                "Refused to execute Lean on DemoticInvariants.lean: "
                f"sha256_ok={sha_ok}, clean_tokens={clean_tokens}."
            ),
        }

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        if require_lean:
            raise RuntimeError(
                "Lean 4 binary not found on PATH or ~/.elan/bin/lean (require_lean=True)."
            )
        return {
            "checked_by_lean_kernel": False,
            "lean_available": False,
            "sha256_ok": sha_ok,
            "clean_tokens": clean_tokens,
            "axioms_ok": False,
            "version_ok": False,
            "verified": False,
            "file": str(inv_path),
            "sha256": sha,
            "note": "Lean 4 binary not installed locally; SHA-256 and forbidden-token checks ran only.",
        }

    try:
        ver_proc = subprocess.run(
            [lean_bin, "--version"],
            cwd=str(_LEAN_PROOFS_DIR),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "checked_by_lean_kernel": False,
            "lean_available": True,
            "lean_binary": lean_bin,
            "sha256_ok": sha_ok,
            "clean_tokens": clean_tokens,
            "axioms_ok": False,
            "version_ok": False,
            "verified": False,
            "file": str(inv_path),
            "sha256": sha,
            "error": "Timed out querying `lean --version`.",
        }

    lean_version = ver_proc.stdout.strip()
    expected_ver_tag = LEAN_TOOLCHAIN.split(":v")[-1] if ":v" in LEAN_TOOLCHAIN else "4.34.1"
    version_ok = ver_proc.returncode == 0 and expected_ver_tag in lean_version

    ns_match = re.search(r"^\s*namespace\s+([A-Za-z0-9_.]+)", src, re.MULTILINE)
    ns = ns_match.group(1) if ns_match else ""
    expected_thms = list(_MANIFEST_RAW.get("local_invariants_theorems", []))
    if not expected_thms:
        expected_thms = re.findall(r"^(?:theorem|lemma)\s+([A-Za-z0-9_']+)\b", src, re.MULTILINE)
    qualified = [f"{ns}.{t}" if ns else t for t in expected_thms]
    check_src = src + "\n\n" + "\n".join(f"#print axioms {q}" for q in qualified) + "\n"

    try:
        with tempfile.TemporaryDirectory(prefix="demotic_lean_check_") as td:
            check_file = Path(td) / "CheckDemoticInvariants.lean"
            check_file.write_text(check_src, encoding="utf-8")
            proc = subprocess.run(
                [lean_bin, str(check_file)],
                cwd=str(_LEAN_PROOFS_DIR),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return {
            "checked_by_lean_kernel": False,
            "lean_available": True,
            "lean_binary": lean_bin,
            "lean_version": lean_version,
            "sha256_ok": sha_ok,
            "clean_tokens": clean_tokens,
            "axioms_ok": False,
            "version_ok": version_ok,
            "verified": False,
            "file": str(inv_path),
            "sha256": sha,
            "error": f"Lean kernel check timed out after {timeout_s}s.",
        }

    kernel_ok = proc.returncode == 0
    axioms_ok, axioms_by_thm, axiom_errors = _parse_print_axioms_output(proc.stdout, qualified)
    unique_axioms = sorted({a for axs in axioms_by_thm.values() for a in axs})
    return {
        "checked_by_lean_kernel": True,
        "lean_available": True,
        "lean_binary": lean_bin,
        "lean_version": lean_version,
        "version_ok": version_ok,
        "sha256_ok": sha_ok,
        "clean_tokens": clean_tokens,
        "axioms_ok": axioms_ok,
        "axioms_used": unique_axioms,
        "axiom_errors": axiom_errors,
        "kernel_exit_code": proc.returncode,
        "kernel_stdout": proc.stdout.strip(),
        "kernel_stderr": proc.stderr.strip(),
        "verified": bool(kernel_ok and sha_ok and clean_tokens and axioms_ok and version_ok),
        "file": str(inv_path),
        "sha256": sha,
        "n_invariants": len(expected_thms),
    }
