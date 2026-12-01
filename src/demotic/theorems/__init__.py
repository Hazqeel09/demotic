"""Proof-Carrying Obstruction & Certificate Engine (`demotic.theorems`, Layer 1).

Native, zero-dependency implementation of ALL 23 Lean 4.34.1 / Mathlib kernel-verified theorem
families covering statistical certification, cohort FWER screening, TV ranking ceilings,
correlated portfolio saturation, variational Goodhart bounds, Kiefer-Wolfowitz D-optimal
design, distribution-shift & active anchoring, spherical epitope separation, Hopfield
selectivity barriers, kinetic proofreading, nonequilibrium response, Jarzynski/BAR FEP
overlap, Feynman-Kac / SMC steering collapse, Wyman pH-switch barriers, conformational
pre-organization & CS/IF kinetics, allosteric coupling, Walsh-Hadamard epistasis,
multi-drug resistance & broad-spectrum minimax, discrete-time TUR, weighted conformal
prediction under covariate shift, probabilistic consensus scoring, reliability attenuation &
anytime-valid e-values, and Pareto scalarization & Procrustes geometry.
"""

from .base import (
    THEOREM_REGISTRY,
    LeanTheoremRef,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    exact_clopper_pearson_upper,
    to_fraction,
)
from .biophysics import (
    certify_fep_bar_overlap,
    certify_selectivity_barrier,
    certify_smc_steering,
    certify_spherical_separation,
)
from .biophysics_extended import (
    certify_allosteric_coupling,
    certify_discrete_tur,
    certify_drug_resistance,
    certify_epistasis,
    certify_preorganization,
    certify_wyman_ph_switch,
)
from .geometry_ml import (
    certify_backbone_kinematics,
    certify_generator_selector,
    certify_precision_drift,
    certify_se3_frames,
    certify_steric_packing,
    certify_structural_metrics,
)
from .statistics import (
    certify_d_optimal_batch,
    certify_distribution_shift,
    certify_fwer_draws,
    certify_goodhart_risk,
    certify_portfolio_correlation,
    certify_sample_complexity,
    certify_separability_ceiling,
)
from .statistics_extended import (
    certify_conformal_shift,
    certify_consensus_scoring,
    certify_pareto_and_procrustes,
    certify_reliability_and_evalue,
)

__all__ = [
    "THEOREM_REGISTRY",
    "LeanTheoremRef",
    "RationalLike",
    "TheoremCertificate",
    "TheoremVerdict",
    "certify_allosteric_coupling",
    "certify_backbone_kinematics",
    "certify_conformal_shift",
    "certify_consensus_scoring",
    "certify_d_optimal_batch",
    "certify_discrete_tur",
    "certify_distribution_shift",
    "certify_drug_resistance",
    "certify_epistasis",
    "certify_fep_bar_overlap",
    "certify_fwer_draws",
    "certify_generator_selector",
    "certify_goodhart_risk",
    "certify_pareto_and_procrustes",
    "certify_portfolio_correlation",
    "certify_precision_drift",
    "certify_preorganization",
    "certify_reliability_and_evalue",
    "certify_sample_complexity",
    "certify_se3_frames",
    "certify_selectivity_barrier",
    "certify_separability_ceiling",
    "certify_smc_steering",
    "certify_spherical_separation",
    "certify_steric_packing",
    "certify_structural_metrics",
    "certify_wyman_ph_switch",
    "exact_clopper_pearson_upper",
    "to_fraction",
]
