"""Core types, exact rational arithmetic, and Lean 4 (v4.8.0) / Mathlib cryptographic provenance registry for ``demotic.theorems``.

Every certificate produced by ``demotic.theorems`` is **self-contained** (zero external runtime
dependency beyond Python stdlib + NumPy) and maps 1-to-1 to a vendored, SHA-256 hash-pinned,
kernel-checked Lean 4 (``leanprover/lean4:v4.8.0``) / Mathlib proof file (zero ``sorry``,
zero ``admit``). Where exact rational boundaries matter (e.g., ``(1 - alpha)^n <= delta``,
spherical dispersion, Pearson chi-squared, Kish ESS, exchangeable portfolio bounds, Hopfield
valency), exact ``fractions.Fraction`` arithmetic is used so floating-point rounding can never
flip a boundary verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

TheoremVerdict = Literal["certified", "warning", "refused", "impossible", "obstruction"]

_THEOREMS_DIR = Path(__file__).resolve().parent
_LEAN_PROOFS_DIR = _THEOREMS_DIR / "lean_proofs"
_LEAN_MANIFEST_PATH = _THEOREMS_DIR / "lean_manifest.json"
_MANIFEST_RAW: dict[str, Any] = (
    json.loads(_LEAN_MANIFEST_PATH.read_text(encoding="utf-8"))
    if _LEAN_MANIFEST_PATH.is_file()
    else {"lean_commit": "", "lean_toolchain": "leanprover/lean4:v4.8.0", "families": {}}
)
LEAN_PROVENANCE_COMMIT: str = str(_MANIFEST_RAW.get("lean_commit", ""))
LEAN_TOOLCHAIN: str = str(_MANIFEST_RAW.get("lean_toolchain", "leanprover/lean4:v4.8.0"))
LEAN_MANIFEST: dict[str, dict[str, Any]] = dict(_MANIFEST_RAW.get("families", {}))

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


def check_finite_float(name: str, value: float, *, low: float | None = None, high: float | None = None, strict_low: bool = False, strict_high: bool = False) -> float:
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
    """Cryptographically hash-pinned provenance pointer to the vendored Lean 4 (v4.8.0) proof file."""

    theorem_id: str
    lean_module: str
    title: str
    domain: Literal["statistics", "geometry", "biophysics", "physics"]
    lean_commit: str = ""
    lean_toolchain: str = ""
    lean_sha256: str = ""
    lean_theorem_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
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
        title="Walsh-Hadamard epistasis barriers, wild-type extrapolation bias, and spectral ruggedness",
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
        title="TV-chi^2 L2 bridge, spectral mixing-time ceiling ln(1/(2*eps*sqrt(pi_min)))/gamma, and Cheeger relaxation-time sandwich",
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
}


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
    metrics: dict[str, object] = field(default_factory=dict)
    lean_commit: str = ""
    lean_toolchain: str = ""
    lean_sha256: str = ""
    lean_theorem_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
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
            "lean_commit": self.lean_commit,
            "lean_toolchain": self.lean_toolchain,
            "lean_sha256": self.lean_sha256,
            "lean_theorem_names": list(self.lean_theorem_names),
            "verdict": self.verdict,
            "headline_metric": self.headline_metric,
            "bound_value": round(float(self.bound_value), 6) if math.isfinite(float(self.bound_value)) else None,
            "exact_rational": self.exact_rational,
            "summary": self.summary,
            "actionable_fix": self.actionable_fix,
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
        }

    def to_markdown(self) -> str:
        return (
            f"**[{self.verdict.upper()}] `{self.theorem_id}`** (`{self.lean_module}`, "
            f"`sha256:{self.lean_sha256[:12]}`): {self.summary} — *Action:* {self.actionable_fix}"
        )


def verify_theorem_certificate_provenance(cert: TheoremCertificate) -> bool:
    """Verify that ``cert`` matches the live SHA-256 of its vendored Lean 4 (v4.8.0) proof file (zero sorry/admit)."""
    if cert.theorem_id not in THEOREM_REGISTRY or cert.theorem_id not in LEAN_MANIFEST:
        return False
    entry = LEAN_MANIFEST[cert.theorem_id]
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
        code = "\n".join(ln.split("--", 1)[0] for ln in raw.decode("utf-8").splitlines())
        if re.search(r"\b(sorry|admit)\b", code):
            return False
    live_combined = (
        live_hashes[0]
        if len(live_hashes) == 1
        else hashlib.sha256("|".join(live_hashes).encode("utf-8")).hexdigest()
    )
    return live_combined == cert.lean_sha256


def verify_all_vendored_lean_proofs() -> dict[str, object]:
    """Audit all 56 vendored Lean 4 (v4.8.0) proof files against ``lean_manifest.json`` (SHA-256 + zero sorry/admit)."""
    checked = 0
    failed: list[str] = []
    total_theorems = 0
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
            failed.append(f"{tid}: SHA-256 or sorry/admit verification failed")
        else:
            checked += 1
            total_theorems += int(entry.get("n_theorems", 0))
    return {
        "all_verified": len(failed) == 0 and checked == len(THEOREM_REGISTRY),
        "n_families_verified": checked,
        "n_families_total": len(THEOREM_REGISTRY),
        "total_theorems_verified": total_theorems,
        "lean_commit": LEAN_PROVENANCE_COMMIT,
        "lean_toolchain": LEAN_TOOLCHAIN,
        "failed": failed,
    }
