"""Proof-Carrying Obstruction & Certificate Engine (`demotic.theorems`, Layer 1).

Native, zero-dependency Python exact-rational (``fractions.Fraction``) certifiers paired with
all 68 vendored, SHA-256 hash-pinned Lean 4 (``v4.34.1``) / Mathlib proof families (kernel-checked
upstream in ``https://github.com/Hazqeel09/solved``) plus Demotic's standalone
``DemoticInvariants.lean`` file live-verified by the Lean 4.34.1 kernel covering statistical
certification, cohort FWER screening, TV ranking ceilings,
correlated portfolio saturation, variational Goodhart bounds, Kiefer-Wolfowitz D-optimal
design, distribution-shift & active anchoring, spherical epitope separation, Hopfield
selectivity barriers, kinetic proofreading, nonequilibrium response, Jarzynski/BAR FEP
overlap, Feynman-Kac / SMC steering collapse, Wyman pH-switch barriers, conformational
pre-organization & CS/IF kinetics, allosteric coupling, Walsh-Hadamard epistasis,
multi-drug resistance & broad-spectrum minimax, discrete-time TUR, weighted conformal
prediction under covariate shift, probabilistic consensus scoring, reliability attenuation &
anytime-valid e-values, Pareto scalarization & Procrustes geometry, backbone kinematics,
SE(3) local-frame equivariance, steric packing, structural metrics, generator-vs-selector,
precision drift, flow-matching straightness, clinical PK dosing windows, Kabsch chiral
rigidity, distance-geometry closure, docking funnel barriers, strictly proper calibration,
Krogh-Vedelsby ensemble diversity, scaffold split leakage, multi-fidelity & surrogate-paradox
barriers, diffusion log-SNR schedules, Hessian/GPTQ quantization barriers, POCS Fejer
projection, symplectic Velocity-Verlet MD, glycan solid-angle shielding, Cheng-Prusoff enzyme
bioavailability, MSA covariation depth, Jacobson-Stockmayer loop entropy, Debye-Huckel &
Manning electrostatics, Turing/Fisher-KPP spatial transport, 3-axis noise scaling, Common
Random Numbers variance reduction, anytime lockstep stopping, Ledoit-Wolf shrinkage, Le Cam /
Fano minimax indistinguishability, Markov spectral mixing, Landauer / Sagawa-Ueda
info-thermodynamics, and InfoNCE / Fuchs-van de Graaf bounds.
"""

from .base import (
    LEAN_MANIFEST,
    LEAN_MANIFEST_SHA256,
    LEAN_PROVENANCE_COMMIT,
    LEAN_TOOLCHAIN,
    LEAN_UPSTREAM_URL,
    THEOREM_CERT_CRYPTO_DOMAIN,
    THEOREM_REGISTRY,
    LeanTheoremRef,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    attest_theorem_certificate,
    exact_clopper_pearson_upper,
    tag_certificate_input_epistemics,
    to_fraction,
    verify_all_vendored_lean_proofs,
    verify_local_lean_invariants,
    verify_theorem_certificate_provenance,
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
from .biophysics_v15 import (
    certify_debye_huckel,
    certify_enzyme_bioavailability,
    certify_glycan_shield_lean,
    certify_loop_entropy,
    certify_msa_covariation,
    certify_pocs_projection,
    certify_symplectic_md,
    certify_turing_fisher,
)
from .frontier_ml import (
    certify_diffusion_snr,
    certify_distance_geometry,
    certify_docking_funnel,
    certify_ensemble_diversity,
    certify_flow_matching,
    certify_hessian_quantization,
    certify_kabsch_rigidity,
    certify_multifidelity_surrogate,
    certify_pk_compartment,
    certify_proper_calibration,
    certify_split_leakage,
)
from .geometry_ml import (
    certify_backbone_kinematics,
    certify_generator_selector,
    certify_precision_drift,
    certify_se3_frames,
    certify_steric_packing,
    certify_structural_metrics,
)
from .metrology_v15 import (
    certify_anytime_lockstep,
    certify_contrastive_and_quantum,
    certify_crn_variance,
    certify_info_thermo,
    certify_markov_mixing,
    certify_minimax_indistinguishability,
    certify_noise_scaling,
    certify_shrinkage_estimation,
)
from .moonshot_v171 import (
    EBHDiscoveryReport,
    certify_attainability,
    certify_bivalent_avidity_hook,
    certify_information_ceiling,
    certify_online_elond,
    certify_potts_gauge,
    certify_surrogate_paradox_gate,
    e_bh_discoveries,
    min_detectable_effect_size,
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
    "LEAN_MANIFEST",
    "LEAN_MANIFEST_SHA256",
    "LEAN_PROVENANCE_COMMIT",
    "LEAN_TOOLCHAIN",
    "LEAN_UPSTREAM_URL",
    "THEOREM_CERT_CRYPTO_DOMAIN",
    "THEOREM_REGISTRY",
    "EBHDiscoveryReport",
    "LeanTheoremRef",
    "RationalLike",
    "TheoremCertificate",
    "TheoremVerdict",
    "attest_theorem_certificate",
    "certify_allosteric_coupling",
    "certify_anytime_lockstep",
    "certify_attainability",
    "certify_backbone_kinematics",
    "certify_bivalent_avidity_hook",
    "certify_conformal_shift",
    "certify_consensus_scoring",
    "certify_contrastive_and_quantum",
    "certify_crn_variance",
    "certify_d_optimal_batch",
    "certify_debye_huckel",
    "certify_diffusion_snr",
    "certify_discrete_tur",
    "certify_distance_geometry",
    "certify_distribution_shift",
    "certify_docking_funnel",
    "certify_drug_resistance",
    "certify_ensemble_diversity",
    "certify_enzyme_bioavailability",
    "certify_epistasis",
    "certify_fep_bar_overlap",
    "certify_flow_matching",
    "certify_fwer_draws",
    "certify_generator_selector",
    "certify_glycan_shield_lean",
    "certify_goodhart_risk",
    "certify_hessian_quantization",
    "certify_info_thermo",
    "certify_information_ceiling",
    "certify_kabsch_rigidity",
    "certify_loop_entropy",
    "certify_markov_mixing",
    "certify_minimax_indistinguishability",
    "certify_msa_covariation",
    "certify_multifidelity_surrogate",
    "certify_noise_scaling",
    "certify_online_elond",
    "certify_pareto_and_procrustes",
    "certify_pk_compartment",
    "certify_pocs_projection",
    "certify_portfolio_correlation",
    "certify_potts_gauge",
    "certify_precision_drift",
    "certify_preorganization",
    "certify_proper_calibration",
    "certify_reliability_and_evalue",
    "certify_sample_complexity",
    "certify_se3_frames",
    "certify_selectivity_barrier",
    "certify_separability_ceiling",
    "certify_shrinkage_estimation",
    "certify_smc_steering",
    "certify_spherical_separation",
    "certify_split_leakage",
    "certify_steric_packing",
    "certify_structural_metrics",
    "certify_surrogate_paradox_gate",
    "certify_symplectic_md",
    "certify_turing_fisher",
    "certify_wyman_ph_switch",
    "e_bh_discoveries",
    "exact_clopper_pearson_upper",
    "min_detectable_effect_size",
    "tag_certificate_input_epistemics",
    "to_fraction",
    "verify_all_vendored_lean_proofs",
    "verify_local_lean_invariants",
    "verify_theorem_certificate_provenance",
]
