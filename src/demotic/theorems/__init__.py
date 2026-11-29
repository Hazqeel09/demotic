"""Proof-Carrying Obstruction & Certificate Engine (`demotic.theorems`, Layer 1).

Native, zero-dependency implementation of 13 Lean 4.34.1 / Mathlib kernel-verified theorem
families covering statistical certification, cohort FWER screening, TV ranking ceilings,
correlated portfolio saturation, variational Goodhart bounds, Kiefer-Wolfowitz D-optimal
design, distribution-shift & active anchoring, spherical epitope separation, Hopfield
selectivity barriers, kinetic proofreading, nonequilibrium response, Jarzynski/BAR FEP
overlap, and Feynman-Kac / SMC steering collapse.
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
from .statistics import (
    certify_d_optimal_batch,
    certify_distribution_shift,
    certify_fwer_draws,
    certify_goodhart_risk,
    certify_portfolio_correlation,
    certify_sample_complexity,
    certify_separability_ceiling,
)

__all__ = [
    "THEOREM_REGISTRY",
    "LeanTheoremRef",
    "RationalLike",
    "TheoremCertificate",
    "TheoremVerdict",
    "certify_d_optimal_batch",
    "certify_distribution_shift",
    "certify_fep_bar_overlap",
    "certify_fwer_draws",
    "certify_goodhart_risk",
    "certify_portfolio_correlation",
    "certify_sample_complexity",
    "certify_selectivity_barrier",
    "certify_separability_ceiling",
    "certify_smc_steering",
    "certify_spherical_separation",
    "exact_clopper_pearson_upper",
    "to_fraction",
]
