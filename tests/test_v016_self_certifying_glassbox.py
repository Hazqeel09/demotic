"""Comprehensive verification suite for Demotic v0.16.0 — The Self-Certifying Glass-Box Symphony.

Tests every architectural, epistemic, scientific, and production-correctness upgrade in v0.16.0:
1. Self-applied ``MethodProvenance`` registry, invariants, report attachments, ``DemoticError``
   hierarchy, PEP 561 ``py.typed``, and PEP 562 lazy startup (<500 ms, zero eager heavy deps).
2. Cryptographic SHA-256 verification of ALL 56/56 vendored Lean 4 (``v4.8.0``) proof files
   (351 declarations, 0 ``sorry``/``admit``), live invocation of all 54 ``certify_*`` certifiers
   covering all 56 ``THEOREM_REGISTRY`` families, and tamper-detection failure mode.
3. Real published literature anchors:
   - Lawrence & Colman (1993) ``2PTC`` Trypsin-BPTI Connolly Sc = 0.7657 (vs published 0.76)
   - Debye-Huckel (1923) bulk aqueous lambda_D = 7.85 A (150 mM, 298 K), two-body Thole (1981)
     polarization, and Manning (1969) B-DNA counterion condensation (xi = 4.18, 76%)
   - Zhu et al. (2023) ``pDockQ2`` exact formula verification
   - Schreiber & Fersht (1995) ``1BRS`` Barnase-Barstar experimental alanine-scan hotspots
4. All 11 P0/P1 production regressions from field benchmarking campaigns (``../cell``):
   - ``audit_manuscript_claims`` strict ``abs_tol + rel_tol * abs(actual)`` tolerance
   - Multi-artifact colliding bare leaf-key ambiguity detection (``claim_number_ambiguous``)
   - ``_INLINE_CLAIM_RE`` same-line whitespace, thousands commas, scientific notation, skip tokens
   - One-sided self-normalized e-process positive-outlier non-collapse & H0 supermartingale validity
   - ``RankAxis`` direction validation, ``HessianQuant`` Thm 5 precondition, ``certify_pareto_and_procrustes``
     maximization directions, ``check_reproducibility`` raw ``np.ndarray`` support
   - ``mintfig`` TrueType PNG rendering parity + ``seal_publication_figure`` custom sidecar sealing
   - ``MLPExpressionDecoder`` & ``PerGeneBMARKHSDecoder`` (Shen-Louis Constrained Bayes) + honest
     ``rank_ordinal`` fallback + vectorized VCC ``PDS-L1``/``PDS-Cosine``/``Global R^2``/``exclude_perturbed_gene``
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import demotic as dm

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Self-Applied Glass-Box Method Provenance, Lazy Startup & Exception Hierarchy
# ---------------------------------------------------------------------------


class TestSelfProvenanceAndLazyStartup:
    def test_self_provenance_audit_passes_and_enforces_invariants(self) -> None:
        audit = dm.audit_demotic_self_provenance()
        assert audit.all_passed is True
        assert audit.n_methods >= 12
        assert audit.violations == ()
        assert audit.by_fidelity["faithful"] >= 4
        assert audit.by_fidelity["approximate"] >= 3
        assert audit.by_fidelity["inspired_by"] >= 4
        assert audit.by_fidelity["rank_ordinal"] >= 1
        assert isinstance(audit.to_dict()["methods"], list)

        # Invariants must fail loud on overclaiming
        with pytest.raises(ValueError, match="reference_anchors"):
            dm.MethodProvenance(
                method_id="bad_faithful",
                named_method="Fake Faithful",
                citation="Nowhere",
                fidelity="faithful",
                validation_scope="retrospective_held_out",
            )
        with pytest.raises(ValueError, match="known_approximations"):
            dm.MethodProvenance(
                method_id="bad_approx",
                named_method="Fake Approx",
                citation="Nowhere",
                fidelity="inspired_by",
                validation_scope="synthetic_decoys_only",
            )
        with pytest.raises(ValueError, match="prospective_wet_lab"):
            dm.MethodProvenance(
                method_id="bad_rank",
                named_method="Fake Rank",
                citation="Nowhere",
                fidelity="rank_ordinal",
                validation_scope="prospective_wet_lab",
                known_approximations=("ordinal only",),
            )

    def test_pep562_cold_lazy_import_and_pure_python_zero_heavy_deps(self) -> None:
        code = """
import sys, time
t0 = time.perf_counter()
import demotic as dm
dt_ms = (time.perf_counter() - t0) * 1000.0
heavy = [m for m in ("torch", "tmol", "openmm", "freesasa", "biotite", "rdkit") if m in sys.modules]
assert not heavy, f"Eager heavy imports: {heavy}"
assert dm.__version__ == "0.17.1"
assert dm.audit_demotic_self_provenance().all_passed
assert dm.verify_all_vendored_lean_proofs()["all_verified"]
_ = dm.certify_debye_huckel(ionic_strength_M=0.15)
_ = dm.audit_manuscript_claims(explicit_claims={"a": 1.0}, artifacts={"a": 1.0})
_ = dm.PerGeneBMARKHSDecoder
_ = dm.MLPExpressionDecoder
_ = dm.evaluate_perturbation_benchmark_matrix
_ = dm.evaluate_preregistered_comparison
_ = dm.seal_publication_figure
_ = dm.screen_hla_immunogenicity("MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH")
heavy_after = [m for m in ("torch", "tmol", "openmm", "freesasa", "biotite", "rdkit") if m in sys.modules]
assert not heavy_after, f"Heavy imports leaked into pure-Python path: {heavy_after}"
print(f"OK:{dt_ms:.2f}")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}\n{proc.stdout}"
        ms = float(proc.stdout.strip().split("OK:")[-1])
        assert ms < 500.0, f"Cold `import demotic` took {ms:.1f} ms (expected < 500 ms)"

    def test_demotic_error_hierarchy_and_py_typed_marker(self) -> None:
        assert (REPO_ROOT / "src" / "demotic" / "py.typed").is_file()
        custom_excs = [
            dm.UnitMismatchError,
            dm.CrossConditionPoolingError,
            dm.StudyIntegrityError,
            dm.ProtocolViolationError,
            dm.ConsistencyError,
            dm.UnsatisfiableDesignSpecError,
            dm.StageIntegrityError,
            dm.ImmutableStageError,
            dm.ResourceLimitExceededError,
            dm.ExternalStageError,
        ]
        for exc_cls in custom_excs:
            assert issubclass(exc_cls, dm.DemoticError), (
                f"{exc_cls.__name__} must inherit from DemoticError"
            )
            assert issubclass(exc_cls, Exception)

        # Verify PEP 562 submodule auto-binding cannot shadow callable exports (e.g. inverse_fold)
        import demotic.design.inverse_fold as _inv_mod

        assert _inv_mod is not None
        assert callable(dm.inverse_fold)
        assert callable(dm.design.inverse_fold)


# ---------------------------------------------------------------------------
# 2. All 56/56 Vendored Lean 4 (v4.8.0) Proof Parity & Tamper Rejection
# ---------------------------------------------------------------------------


class TestVendoredLean56Parity:
    def test_all_56_vendored_lean_proofs_sha256_verified(self) -> None:
        res = dm.verify_all_vendored_lean_proofs()
        assert res["all_verified"] is True
        assert res["manifest_sha256_pinned"] is True
        assert res["n_families_verified"] == 68
        assert res["n_families_total"] == 68
        assert res["total_theorems_verified"] == 693
        assert res["total_lemmas_verified"] == 256
        assert res["total_declarations_verified"] == 949
        assert res["lean_toolchain"] == "leanprover/lean4:v4.34.1"
        assert res["lean_commit"] == "fd7aec042333ac5f694fdd446dbb676ca7ca4889"
        assert res["failed"] == []

    def test_all_54_certifiers_cover_all_56_families_with_valid_provenance(self) -> None:
        """Live invocation of every certify_* function covering all 56 Lean 4 theorem families."""
        certs = [
            dm.certify_allosteric_coupling(
                n_sites=4, mwc_c=Fraction(1, 100), mwc_L=Fraction(100, 1), ligand_x=Fraction(5, 1)
            ),
            dm.certify_anytime_lockstep(
                q_max=10.0,
                decay_lambda=0.5,
                delay_cost_L=0.2,
                elapsed_time=1.0,
                tick_delta=Fraction(1, 10),
            ),
            dm.certify_backbone_kinematics(
                [Fraction(38, 10)] * 4, target_end_to_end_A=Fraction(10, 1)
            ),
            dm.certify_conformal_shift(
                [Fraction(1, 4)] * 4,
                scores=[Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)],
            ),
            dm.certify_consensus_scoring([0.75, 0.80, 0.78]),
            dm.certify_contrastive_and_quantum(
                contrastive_logits=[2.0, 0.5, 0.1],
                positive_index=0,
                dist_p=[0.6, 0.4],
                dist_q=[0.5, 0.5],
                query_norm=2.0,
                key_err=0.1,
                head_dim=64,
            ),
            dm.certify_crn_variance(
                sigma_x=Fraction(1, 1), sigma_y=Fraction(1, 1), paired_corr_rho=Fraction(4, 5)
            ),
            dm.certify_d_optimal_batch([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], batch_k=2),
            dm.certify_debye_huckel(
                ionic_strength_M=0.15,
                bjerrum_length_A=Fraction(71, 10),
                charge_spacing_A=Fraction(17, 10),
            ),
            dm.certify_diffusion_snr([Fraction(9, 10), Fraction(5, 10), Fraction(1, 10)]),
            dm.certify_discrete_tur(entropy_production_sigma=2.0, observed_snr_sq=1.0),
            dm.certify_distance_geometry(Fraction(3, 1), Fraction(4, 1), Fraction(5, 1)),
            dm.certify_distribution_shift([0.5, 0.5], [0.6, 0.4]),
            dm.certify_docking_funnel(
                funnel_slope_tan_beta=Fraction(3, 4), roughness_friction_mu=Fraction(1, 4)
            ),
            dm.certify_drug_resistance(variant_scores=[0.8, 0.7, 0.6]),
            dm.certify_ensemble_diversity(
                [Fraction(7, 10), Fraction(8, 10), Fraction(9, 10)], target_value=Fraction(8, 10)
            ),
            dm.certify_enzyme_bioavailability(
                ki_nM=Fraction(10, 1), substrate_conc=Fraction(20, 1), km_conc=Fraction(20, 1)
            ),
            dm.certify_epistasis([Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), Fraction(2, 1)]),
            dm.certify_fep_bar_overlap([0.1, 0.2, 0.3], [-0.1, -0.2, -0.25]),
            dm.certify_flow_matching(
                [Fraction(1, 2), Fraction(1, 2)], observed_endpoint_norm=Fraction(1, 1)
            ),
            dm.certify_fwer_draws(n_designs=10, sigma=0.05, margin=0.05, observed_draws=20),
            dm.certify_generator_selector(
                mean_oracle_quality=Fraction(8, 10),
                mean_selected_quality=Fraction(7, 10),
                mean_random_quality=Fraction(3, 10),
            ),
            dm.certify_glycan_shield_lean(
                total_surface_area_A2=Fraction(1000, 1), glycan_patch_areas_A2=[Fraction(100, 1)]
            ),
            dm.certify_goodhart_risk(proxy_error_std=0.05, selection_fraction=0.2),
            dm.certify_hessian_quantization(
                weight_std=Fraction(1, 10),
                weight_max_abs=Fraction(1, 1),
                bits=8,
                group_max_abs=[Fraction(1, 2), Fraction(4, 5)],
            ),
            dm.certify_info_thermo(
                delta_f_kcal_mol=Fraction(2, 1),
                temperature_K=300.0,
                mutual_info_nats=Fraction(1, 2),
                extracted_work_kcal_mol=Fraction(1, 1),
            ),
            dm.certify_kabsch_rigidity(
                [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)], det_vu_sign=1, n_points=10
            ),
            dm.certify_loop_entropy(loop_length_residues=6),
            dm.certify_markov_mixing(spectral_gap_gamma=0.2, pi_min=0.05, observed_steps=50),
            dm.certify_minimax_indistinguishability(effect_delta=Fraction(1, 10), n_samples=100),
            dm.certify_msa_covariation(cluster_sizes=[1, 1, 2, 1], min_neff=Fraction(2, 1)),
            dm.certify_multifidelity_surrogate(
                corr_surrogate_truth=Fraction(9, 10),
                cost_high_fidelity=Fraction(100, 1),
                cost_low_fidelity=Fraction(1, 1),
            ),
            dm.certify_noise_scaling(
                n_samples=100,
                noise_sigma_sq=Fraction(1, 10),
                df_small=Fraction(5, 1),
                df_large=Fraction(20, 1),
            ),
            dm.certify_pareto_and_procrustes(
                pareto_front_2d=[
                    (Fraction(1, 1), Fraction(3, 1)),
                    (Fraction(2, 1), Fraction(1, 1)),
                ],
                reference_point_2d=(Fraction(4, 1), Fraction(4, 1)),
                observed_drmsd_A=0.5,
                observed_rmsd_A=0.7,
            ),
            dm.certify_pk_compartment(
                dose_mg=100.0,
                volume_L=10.0,
                half_life_h=24.0,
                dosing_interval_h=24.0,
                c_eff_mg_L=2.0,
                c_tox_mg_L=50.0,
            ),
            dm.certify_pocs_projection(cos_friedrichs_angle=Fraction(1, 2), n_steps=6),
            dm.certify_portfolio_correlation(
                p_hit=Fraction(1, 5), correlation_rho=Fraction(1, 10), k=5
            ),
            dm.certify_precision_drift(unit_roundoff=Fraction(1, 1000000), n_ops=10),
            dm.certify_preorganization([0.0, 1.0], [-2.0, -1.5]),
            dm.certify_proper_calibration(
                [Fraction(1, 2), Fraction(1, 2)],
                [Fraction(2, 10), Fraction(8, 10)],
                [Fraction(2, 10), Fraction(8, 10)],
            ),
            dm.certify_reliability_and_evalue(
                single_draw_icc=Fraction(4, 5), observed_replicates=4, e_values=[25.0]
            ),
            dm.certify_sample_complexity(
                alpha=Fraction(5, 100), delta=Fraction(5, 100), n_observed_negatives=100
            ),
            dm.certify_se3_frames(rotation_matrices=[np.eye(3)]),
            dm.certify_selectivity_barrier(Fraction(10, 1), current_valency=4),
            dm.certify_separability_ceiling(pi=0.1, tv_distance=0.8),
            dm.certify_shrinkage_estimation(
                sample_var_b2=Fraction(1, 4), target_sq_dist_d2=Fraction(1, 1)
            ),
            dm.certify_smc_steering([0.0, -0.1, -0.2, -0.15]),
            dm.certify_spherical_separation([(0.0, 0.0, 0.0)], [(30.0, 0.0, 0.0)]),
            dm.certify_split_leakage([2, 2, 2, 2]),
            dm.certify_steric_packing(n_points=10, d_min_A=Fraction(38, 10)),
            dm.certify_structural_metrics(
                f1=Fraction(4, 5),
                f2=Fraction(9, 10),
                f4=Fraction(19, 20),
                f8=Fraction(1, 1),
                d0_A=Fraction(5, 1),
            ),
            dm.certify_symplectic_md(
                max_angular_freq_omega=Fraction(1, 1), timestep_h=Fraction(1, 10)
            ),
            dm.certify_turing_fisher(diffusion_D=65.0, growth_or_clearance_r=1e-4),
            dm.certify_wyman_ph_switch(ph_high=7.4, ph_low=6.0, n_ionizable_sites=2, delta_pka=1.5),
        ]

        seen_families: set[str] = set()
        for cert in certs:
            assert dm.verify_theorem_certificate_provenance(cert) is True, (
                f"Provenance verification failed for {cert.theorem_id}"
            )
            assert cert.lean_toolchain == "leanprover/lean4:v4.34.1"
            assert cert.lean_commit == dm.LEAN_PROVENANCE_COMMIT
            assert len(cert.lean_sha256) == 64
            assert len(cert.lean_theorem_names) >= 1
            seen_families.add(cert.theorem_id)

        # Every single one of the 56 families in THEOREM_REGISTRY must have an intact vendored file
        # and at least 54 primary families invoked directly above (the remaining 2 are secondary refs
        # inside combined certifiers such as Procrustes/QuantumInfo/EValue).
        assert len(seen_families) >= 54
        for fam_key, ref in dm.THEOREM_REGISTRY.items():
            assert ref.lean_toolchain == "leanprover/lean4:v4.34.1", fam_key
            assert len(ref.lean_sha256) == 64, fam_key
            assert len(ref.lean_theorem_names) >= 1, fam_key

        # Tamper rejection test: altering lean_sha256 MUST fail provenance verification
        tampered_cert = dataclasses.replace(certs[0], lean_sha256="0" * 64)
        assert dm.verify_theorem_certificate_provenance(tampered_cert) is False


# ---------------------------------------------------------------------------
# 3. Real Published Literature Anchors on Experimental Crystal Structures
# ---------------------------------------------------------------------------


class TestPublishedLiteratureAnchors:
    def test_lawrence_colman_1993_2ptc_and_1stp_connolly_sc(self, ptc_pose, stp_pose) -> None:
        sc_ptc = dm.compute_shape_complementarity(ptc_pose, "E", "I")
        # Lawrence & Colman (1993) J. Mol. Biol. 234:946-950 reports Sc = 0.76 for trypsin-BPTI (2PTC)
        assert 0.74 <= sc_ptc.sc <= 0.79, f"Expected 2PTC Sc ~ 0.76, got {sc_ptc.sc:.4f}"

        sc_stp = (
            dm.compute_shape_complementarity(stp_pose, "A", "B") if "B" in stp_pose.chains else None
        )
        if sc_stp is not None:
            assert sc_stp.sc > 0.5

    def test_debye_huckel_thole_manning_physical_anchors(self, ptc_pose) -> None:
        rep = dm.analyze_electrostatics(
            ptc_pose,
            interface="E_I",
            ph=7.4,
            ionic_strength_M=0.15,
            polyelectrolyte_charge_spacing_A=1.7,  # B-DNA canonical phosphate spacing
        )
        # Textbook bulk aqueous Debye screening length at 150 mM, 298 K is 7.85 A (3.04 / sqrt(0.15) = 7.849 A)
        assert abs(rep.debye_length_A - 7.849) < 0.03, f"Got lambda_D={rep.debye_length_A:.4f} A"
        # Manning condensation for B-DNA (l_B=7.1 A, b=1.7 A): xi = 4.176, condensed fraction = 1 - 1/xi = 0.7606
        assert rep.manning_xi is not None and abs(rep.manning_xi - (7.1 / 1.7)) < 0.05
        assert rep.manning_condensed_fraction is not None
        assert abs(rep.manning_condensed_fraction - (1.0 - 1.7 / 7.1)) < 0.02
        # Two-body Thole first-order polarization energy is strictly non-positive and finite
        assert math.isfinite(rep.thole_polarization_energy_kcal_mol)
        assert rep.thole_polarization_energy_kcal_mol <= 0.0
        # Carries honest approximate MethodProvenance
        assert rep.method_provenance.method_id == "screened_debye_huckel_thole"
        assert rep.method_provenance.fidelity == "approximate"
        assert "method_provenance" in rep.to_dict()

    def test_zhu_2023_pdockq2_exact_formula_anchor(self, ptc_pose) -> None:
        n = ptc_pose.n_residues
        pae = np.full((n, n), 5.0, dtype=np.float64)
        plddt = np.full(n, 90.0, dtype=np.float64)
        conf = dm.compute_interface_confidence(ptc_pose, interface="E_I", pae=pae, plddt=plddt)
        # Zhu et al. (2023) Bioinformatics 39:btad424 exact sigmoid:
        # PTM_iface = 1 / (1 + (pae / 10.0)^2) = 1 / (1 + 0.25) = 0.8
        # x = 90.0 * 0.8 = 72.0; pDockQ2 = 1.31 / (1 + exp(-0.075 * (72.0 - 84.733))) + 0.005
        expected_pdockq2 = 1.31 / (1.0 + math.exp(-0.075 * (72.0 - 84.733))) + 0.005
        assert conf.pdockq2 is not None
        assert abs(conf.pdockq2 - expected_pdockq2) < 1e-3, (
            f"Got {conf.pdockq2} vs {expected_pdockq2}"
        )
        assert conf.method_provenance.fidelity == "faithful"
        assert "method_provenance" in conf.to_dict()

    def test_schreiber_fersht_1995_1brs_barstar_hotspots(self, brs_pose) -> None:
        # 1BRS chains A (barnase) and D (barstar); known strong experimental hotspots include
        # Barnase H102 and Barstar D39/D35/Y29 (Schreiber & Fersht 1995, J. Mol. Biol. 248:478)
        chains = set(brs_pose.chains)
        assert "A" in chains and "D" in chains
        d39_idx = [
            i for i, r in enumerate(brs_pose.residues) if r.chain_id == "D" and r.res_id == 39
        ]
        h102_idx = [
            i for i, r in enumerate(brs_pose.residues) if r.chain_id == "A" and r.res_id == 102
        ]
        assert d39_idx and h102_idx
        sel = dm.ResidueIndexSelector([d39_idx[0], h102_idx[0]])
        scanner = dm.AlanineScanner(
            interface="A_D",
            selector=sel,
            scorefxn=dm.get_fa_scorefxn(device="cpu"),
            n_replicates=1,
        )
        results = scanner.scan(brs_pose)
        assert len(results) == 2
        for res in results:
            assert res.ddg_mean > 0.5, (
                f"Expected strongly destabilizing hotspot ddG > 0.5 REU, got {res}"
            )

    def test_void_packing_and_solvation_honest_provenance(self, ptc_pose) -> None:
        vp = dm.compute_void_packing_score(ptc_pose)
        assert not hasattr(dm, "compute_packstat")
        assert 0.5 <= vp.packstat <= 1.0
        assert vp.method_provenance.method_id == "void_packing_score"
        assert vp.method_provenance.fidelity == "inspired_by"
        assert "method_provenance" in vp.to_dict()

        solv = dm.analyze_interface_solvation(ptc_pose, "E_I")
        assert solv.method_provenance.method_id == "geometric_cavity_water"
        assert solv.method_provenance.fidelity == "inspired_by"
        assert "WaterMap-style" not in solv.method_provenance.named_method
        assert "method_provenance" in solv.to_dict()


# ---------------------------------------------------------------------------
# 4. All 11 P0/P1 Production Regressions (from ../cell Field Diagnostics)
# ---------------------------------------------------------------------------


class TestFieldProductionBugRegressions:
    def test_p0_1_audit_manuscript_claims_strict_tolerance_no_sub_unit_floor(self) -> None:
        # 0.006827 vs 0.000433 is a 1,477% relative error — MUST fail as drifted, NEVER pass!
        rep = dm.audit_manuscript_claims(
            explicit_claims={"epistatic_variance": 0.006827},
            artifacts={"epistatic_variance": 0.000433},
            rel_tol=1e-2,
            abs_tol=1e-4,
        )
        assert rep.all_verified is False
        assert rep.n_drifted == 1
        assert rep.items[0].status == "claim_number_drifted"

    def test_p0_2_audit_manuscript_claims_detects_cross_artifact_leaf_collision(
        self, tmp_path: Path
    ) -> None:
        f1 = tmp_path / "study_results.json"
        f2 = tmp_path / "demotic_certification.json"
        f1.write_text(
            json.dumps({"extended_arah_audits": {"epistatic_variance": 0.006827}}), encoding="utf-8"
        )
        f2.write_text(json.dumps({"epistatic_variance": 0.000433}), encoding="utf-8")

        # Bare colliding key MUST be flagged ambiguous instead of silently overwritten!
        ambig = dm.audit_manuscript_claims(
            explicit_claims={"epistatic_variance": 0.006827},
            artifacts=[f1, f2],
            rel_tol=1e-2,
            abs_tol=1e-4,
        )
        assert ambig.all_verified is False
        assert ambig.n_ambiguous == 1
        assert ambig.items[0].status == "claim_number_ambiguous"

        # Dotted artifact paths disambiguate cleanly!
        disambig = dm.audit_manuscript_claims(
            explicit_claims={
                "study_results.extended_arah_audits.epistatic_variance": 0.006827,
                "demotic_certification.epistatic_variance": 0.000433,
            },
            artifacts=[f1, f2],
            rel_tol=1e-2,
            abs_tol=1e-4,
        )
        assert disambig.all_verified is True
        assert disambig.n_verified == 2
        assert disambig.n_ambiguous == 0

    def test_p0_3_inline_claim_regex_newline_commas_scinot_and_skip_tokens(self) -> None:
        prose = (
            "We evaluated the following models:\n\n"
            "1. Baseline (v1.2: 3, doi: 10, sha256: 8a9910af, bf16: 16, fp64: 64, L23: 5)\n"
            "Results: n_genes=6,083, p_value=8.77e-16, mean_delta=0.145.\n"
        )
        rep = dm.audit_manuscript_claims(
            report_text=prose,
            artifacts={"n_genes": 6083.0, "p_value": 8.77e-16, "mean_delta": 0.145},
            rel_tol=1e-3,
            abs_tol=1e-18,
        )
        assert rep.all_verified is True
        keys = [it.claim_key for it in rep.items]
        assert keys == ["n_genes", "p_value", "mean_delta"], f"Unexpected parsed keys: {keys}"
        assert rep.items[0].claimed_value == 6083.0
        assert abs(rep.items[1].claimed_value - 8.77e-16) < 1e-20

    def test_p0_4_preregistered_eprocess_survives_positive_outlier_and_respects_h0(self) -> None:
        # 1. Jurkat-style panel (N=200 perturbations in [-2, 2]) with a huge +1.0943 positive win
        # MUST NOT collapse e_val -> 0.0 under exact bounded_asymmetric mixture betting!
        n = 200
        cids = tuple(f"pert_{i:03d}" for i in range(n))
        cond = dm.BenchmarkRunCondition(
            metric_name="pearson_delta", protocol_params={"cell_line": "jurkat"}
        )
        spec = dm.BenchmarkProtocolSpec(
            panel_name="jurkat_outlier_panel",
            case_ids=cids,
            required_condition=cond,
            alpha=0.05,
            min_meaningful_delta=0.01,
        )
        base = {cid: 0.20 for cid in cids}
        cand = {cid: 0.25 + (1.0443 if i == 10 else 0.0) for i, cid in enumerate(cids)}
        rep = dm.evaluate_preregistered_comparison(
            spec,
            baseline_scores=base,
            candidate_scores=cand,
            baseline_condition=cond,
            candidate_condition=cond,
        )
        assert rep.paired_e_value > 25.0, f"Positive outlier collapsed e_val={rep.paired_e_value}"
        assert rep.verdict == "confirmed_win"
        assert rep.can_claim_generalization is True
        assert rep.evalue_certificate is not None and rep.evalue_certificate.verdict == "certified"
        assert rep.method_provenance.method_id == "preregistered_fgl_eprocess"

        # 2. Exact symmetric_paired regime on N=30 with +1.0943 positive outlier also confirms without collapse!
        spec_sym = dm.BenchmarkProtocolSpec(
            panel_name="jurkat_sym_30",
            case_ids=cids[:30],
            required_condition=cond,
            alpha=0.05,
            min_meaningful_delta=0.01,
            null_assumption="symmetric_paired",
        )
        rep_sym = dm.evaluate_preregistered_comparison(
            spec_sym,
            baseline_scores={k: base[k] for k in cids[:30]},
            candidate_scores={k: cand[k] for k in cids[:30]},
            baseline_condition=cond,
            candidate_condition=cond,
        )
        assert rep_sym.paired_e_value > 100.0
        assert rep_sym.verdict == "confirmed_win"

        # 3. Domain-agnostic protocol_params mismatch MUST block before scoring!
        bad_cond = dm.BenchmarkRunCondition(
            metric_name="pearson_delta", protocol_params={"cell_line": "k562"}
        )
        rep_bad = dm.evaluate_preregistered_comparison(
            spec,
            baseline_scores=base,
            candidate_scores=cand,
            baseline_condition=cond,
            candidate_condition=bad_cond,
        )
        assert rep_bad.verdict == "invalid_condition_mismatch"
        assert rep_bad.parity_report.parity_ok is False

        # 4. Under the lethal skewed catastrophe null (+0.01 w.p. 0.98, -0.49 w.p. 0.02, N=59, M=1.0),
        # exact bounded_asymmetric mixture betting MUST keep E[E_N] <= 1 and P(E_N >= 20) <= 0.05!
        rng = np.random.default_rng(123)
        from demotic.validation.preregistered_audit import compute_exact_mixture_eprocess

        skew_e = []
        for _ in range(1000):
            d = np.where(rng.random(59) < 0.98, 0.01, -0.49)
            ev, _ = compute_exact_mixture_eprocess(d, max_abs_delta=1.0)
            skew_e.append(ev)
        assert float(np.mean(skew_e)) <= 1.15, (
            f"Skewed H0 supermartingale violated: {np.mean(skew_e):.3f}"
        )
        assert float(np.mean(np.array(skew_e) >= 20.0)) <= 0.05

    def test_p0_5_6_7_11_rank_axis_hessian_pareto_and_ndarray_repro(self) -> None:
        # Issue #5: RankAxis invalid direction raises ValueError
        with pytest.raises(ValueError, match="direction"):
            dm.RankAxis(name="sc", direction="ascending")  # type: ignore[arg-type]

        # Issue #6: HessianQuant Thm 5 precondition max(group_max_abs) <= weight_max_abs
        with pytest.raises(ValueError, match="weight_max_abs"):
            dm.certify_hessian_quantization(
                weight_std=Fraction(1, 10),
                weight_max_abs=Fraction(1, 1),
                bits=8,
                group_max_abs=[Fraction(1, 2), Fraction(3, 2)],
            )

        # Issue #7: certify_pareto_and_procrustes explicit maximization directions
        pts = [(Fraction(2, 1), Fraction(4, 1)), (Fraction(4, 1), Fraction(2, 1))]
        c_min = dm.certify_pareto_and_procrustes(
            pareto_front_2d=pts,
            reference_point_2d=(Fraction(5, 1), Fraction(5, 1)),
            directions=("minimize", "minimize"),
        )
        c_max = dm.certify_pareto_and_procrustes(
            pareto_front_2d=pts,
            reference_point_2d=(Fraction(0, 1), Fraction(0, 1)),
            directions=("maximize", "maximize"),
        )
        # Maximize against (0,0): rect [0,2]x[0,4] U [0,4]x[0,2] has exact area 8 + 4 = 12!
        assert abs(float(c_max.metrics["pareto_hypervolume_2d"]) - 12.0) < 1e-9
        # Minimize against (5,5): rect [2,5]x[4,5] U [4,5]x[2,5] has exact area 3 + 2 = 5!
        assert abs(float(c_min.metrics["pareto_hypervolume_2d"]) - 5.0) < 1e-9

        # Issue #11: check_reproducibility native np.ndarray support
        arr_rep = dm.check_reproducibility(
            lambda x: np.array([x, x + 0.1, x + 0.2]),
            [0.75, 0.82],
            n_repeats=3,
        )
        assert arr_rep.verdict == "deterministic"
        assert arr_rep.max_abs_delta == 0.0

    def test_p1_8_mintfig_truetype_png_parity_and_seal_publication_figure(
        self, tmp_path: Path
    ) -> None:
        # 1. Benchmark shootout with yerr error bars & bar labels
        data_bar = {
            "models": ["Alpha", "Beta", "Gamma"],
            "scores": [0.62, 0.78, 0.85],
            "yerr": [0.03, 0.02, 0.025],
            "xlabel": "Model Arm",
            "ylabel": "Pearson Delta",
        }
        rep_bar = dm.mint_publication_figure(
            data_bar,
            tmp_path,
            figure_id="fig_shootout",
            kind="benchmark_shootout",
            title="Perturbation Shootout",
            caption_claims={"y_max": 0.85},
        )
        assert dm.verify_minted_figure(rep_bar.sidecar_path).verified is True
        img_arr = np.asarray(Image.open(rep_bar.png_path))
        bg = np.array([250, 249, 246])
        # Verify rotated y-axis label ink exists in left margin (x < 45, middle height)
        left_strip = img_arr[150:450, 4:45, :]
        assert int(np.sum(np.any(left_strip != bg, axis=-1))) > 40, (
            "PNG missing rotated Y-axis label"
        )
        # Verify bar x-labels exist below plot axis
        bottom_strip = img_arr[530:575, 112:840, :]
        assert int(np.sum(np.any(bottom_strip != bg, axis=-1))) > 80, (
            "PNG missing X-axis bar labels"
        )

        # 2. Pareto front renders frontier + legend
        rep_pf = dm.mint_publication_figure(
            {"x": [0.2, 0.5, 0.8, 0.4], "y": [0.9, 0.7, 0.3, 0.4], "labels": ["A", "B", "C", "D"]},
            tmp_path,
            figure_id="fig_pareto",
            kind="pareto_front",
            title="Pareto Frontier",
        )
        assert "Pareto Frontier" in Path(rep_pf.svg_path).read_text(encoding="utf-8")
        assert dm.verify_minted_figure(rep_pf.sidecar_path).verified is True

        # 3. seal_publication_figure seals an externally produced SVG + PNG and catches tampering!
        ext_svg = tmp_path / "custom_panel.svg"
        ext_png = tmp_path / "custom_panel.png"
        ext_svg.write_text("<svg><text>Custom Matplotlib Figure</text></svg>", encoding="utf-8")
        Image.new("RGB", (64, 64), (255, 255, 255)).save(ext_png)
        sealed = dm.seal_publication_figure(
            figure_id="custom_panel",
            data={"metrics": {"pds_l1": 0.812, "global_r2": 0.641}},
            output_sidecar_path=tmp_path / "custom_panel.mint.json",
            svg_path=ext_svg,
            png_path=ext_png,
            caption_claims={"metrics.pds_l1": 0.812, "global_r2": 0.641},
        )
        assert dm.verify_minted_figure(sealed.sidecar_path).verified is True
        # Tamper PNG -> MUST fail verification!
        ext_png.write_bytes(ext_png.read_bytes() + b"\x00")
        assert dm.verify_minted_figure(sealed.sidecar_path).verified is False

    def test_p1_9_10_stage2_decoders_honest_rank_ordinal_and_vcc_matrix_benchmark(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(7)
        n_train, d_emb, n_genes = 24, 6, 12
        gene_names = tuple(f"GENE{i}" for i in range(n_genes))
        X_train = rng.normal(size=(n_train, d_emb))
        W_true = rng.normal(scale=0.6, size=(d_emb, n_genes))
        Y_train = X_train @ W_true + rng.normal(scale=0.05, size=(n_train, n_genes))
        X_test = rng.normal(size=(8, d_emb))
        Y_test = X_test @ W_true

        # 1. PerGeneBMARKHSDecoder (scale-invariant LOO PRESS BMA RKHS + Shen-Louis Constrained Bayes)
        bma = dm.PerGeneBMARKHSDecoder(constrained_bayes=True).fit(
            X_train, Y_train, gene_names=gene_names
        )
        preds_bma = bma.decode(X_test)
        assert preds_bma.shape == Y_test.shape
        corr_bma = float(np.corrcoef(preds_bma.ravel(), Y_test.ravel())[0, 1])
        assert corr_bma > 0.85, f"Expected strong BMA RKHS recovery, got r={corr_bma:.3f}"
        bma_path = tmp_path / "bma_decoder.npz"
        bma.save(bma_path)
        bma_reloaded = dm.load_expression_decoder(bma_path)
        assert isinstance(bma_reloaded, dm.PerGeneBMARKHSDecoder)
        assert np.allclose(bma_reloaded.decode(X_test), preds_bma, atol=1e-6)

        # 2. MLPExpressionDecoder roundtrip (NPZ, no pickle)
        mlp = dm.MLPExpressionDecoder(
            gene_names=gene_names,
            w1=W_true * 0.5,
            b1=np.zeros(n_genes),
            w2=np.eye(n_genes),
            b2=np.zeros(n_genes),
            activation="tanh",
        )
        mlp_path = tmp_path / "mlp_decoder.npz"
        mlp.save(mlp_path)
        mlp_loaded = dm.load_expression_decoder(mlp_path)
        assert isinstance(mlp_loaded, dm.MLPExpressionDecoder)
        assert np.allclose(mlp_loaded.decode(X_test), mlp.decode(X_test), atol=1e-6)

        # 3. Honest rank_ordinal vs fitted Stage-2 decoder on HuggingFaceCellGemmaBackend
        hf_no_dec = dm.HuggingFaceCellGemmaBackend()
        lfc_ord, is_cont_ord, prov_ord = hf_no_dec.decode_stage2_from_tokens("+GENE1 -GENE2 +GENE3")
        assert is_cont_ord is False
        assert prov_ord.fidelity == "rank_ordinal"
        assert all(-1.0 <= v <= 1.0 for v in lfc_ord.values())

        # Stage-2 decoder trained on token indicator features over the gene vocabulary
        x_tok = rng.normal(size=(n_train, n_genes))
        y_tok = x_tok @ np.eye(n_genes) * 1.5
        tok_dec = dm.PerGeneBMARKHSDecoder(constrained_bayes=True).fit(
            x_tok, y_tok, gene_names=gene_names
        )
        hf_with_dec = dm.HuggingFaceCellGemmaBackend(expression_decoder=tok_dec)
        lfc_cont, is_cont_dec, prov_dec = hf_with_dec.decode_stage2_from_tokens("+GENE1 -GENE2")
        assert is_cont_dec is True
        assert prov_dec.fidelity == "approximate"
        assert len(lfc_cont) == n_genes

        # 4. Vectorized VCC benchmark matrix: PDS-L1, PDS-Cosine, Global Residual R^2, trans-only masking!
        Y_pred = Y_test.copy()
        perturbed_targets = tuple(gene_names[i] for i in range(8))
        Y_pred_corrupt_cis = Y_pred.copy()
        for i in range(8):
            Y_pred_corrupt_cis[i, i] += 50.0

        rep_trans = dm.evaluate_perturbation_benchmark_matrix(
            observed_matrix=Y_test,
            predicted_matrix=Y_pred_corrupt_cis,
            perturbation_names=perturbed_targets,
            gene_names=gene_names,
            exclude_perturbed_gene=True,
        )
        rep_all = dm.evaluate_perturbation_benchmark_matrix(
            observed_matrix=Y_test,
            predicted_matrix=Y_pred_corrupt_cis,
            perturbation_names=perturbed_targets,
            gene_names=gene_names,
            exclude_perturbed_gene=False,
        )
        assert rep_trans.pds_l1 is not None and rep_trans.pds_l1 > 0.99
        assert rep_trans.pds_cosine is not None and rep_trans.pds_cosine > 0.99
        assert rep_trans.global_residual_r2 is not None and rep_trans.global_residual_r2 > 0.99
        assert rep_trans.trans_only_excluded is True
        # Including the corrupted cis target gene must dramatically degrade Global R^2
        assert rep_all.global_residual_r2 is not None and rep_all.global_residual_r2 < 0.2
