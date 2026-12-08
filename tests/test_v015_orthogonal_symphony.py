"""Comprehensive verification suite for Demotic v0.15.0 Orthogonal Moonshot Symphony:
1. DEMOTIC-0004 (7B21_AAA disulfide-HG sanitization + hydrogen-only block recovery + loud heavy-atom errors)
2. All 16 new Lean-4 theorem families from ../solved 47d3a1e (56 total in THEOREM_REGISTRY)
3. OrthogonalPhysicsSelector & rerank_multimodel_candidates (overturns distorted neural top-1)
4. PreRegisteredComparisonReport (condition-parity block, minimax wall, exposure tainting, confirmed win)
5. Screened Debye-Huckel electrostatics, Thole polarization, and Manning condensation
6. Spatial TME cell-graph immune infiltration & Krogh/Thiele binding-site barrier penetration
7. Conformational ensemble Markov spectral gap, constraint adherence, and Sagawa-Ueda audit
8. Mintmatter-inspired automated manuscript claim-number drift & hallucination auditor
9. 13 Domain Oracles, 95 MCP Tools (incl. OpenBox Autopilot Brief), and 6 new CLI commands
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app
from demotic.core.pose import _is_hydrogen_only_block_error

FIXTURES = Path(__file__).resolve().parent / "fixtures"
UBQ_PDB = FIXTURES / "1UBQ.pdb"
PTC_PDB = FIXTURES / "2PTC.pdb"


# ---------------------------------------------------------------------------
# 1. DEMOTIC-0004 Core Hardening (7B21_AAA Disulfide-HG & Hydrogen Block Recovery)
# ---------------------------------------------------------------------------


class TestDemotic0004Hardening:
    def test_disulfide_thiol_hg_sanitized_cleanly_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        arr = ptc.to_atom_array()
        cys_sg = np.flatnonzero((arr.res_name == "CYS") & (arr.atom_name == "SG"))
        assert len(cys_sg) >= 6  # 2PTC has real disulfide bonds
        extra = []
        for idx in cys_sg:
            a = arr[idx].copy()
            a.atom_name = "HG"
            a.element = "H"
            a.coord = a.coord + np.array([1.3, 0.0, 0.0], dtype=np.float32)
            extra.append(a)
        corrupted = struc.concatenate([arr, struc.array(extra)])
        reloaded = dm.Pose.from_atom_array(corrupted, device="cpu")
        assert reloaded.n_residues == ptc.n_residues

    def test_hydrogen_only_error_classifier_matches_exact_7b21_traceback(self) -> None:
        exact_7b21_err = RuntimeError(
            "failed to resolve a block type from the candidates available\n"
            " Failed to resolve block type for 0 0 GLY\n"
            "  atom H1 provided but absent from candidate GLY\n"
            "  atom H2 provided but absent from candidate GLY\n"
            "  atom H3 provided but absent from candidate GLY\n"
            "  atom H missing but present in candidate GLY\n"
            " Failed to resolve block type for 0 67 CYS\n"
            "  atom HG provided but absent from candidate CYD"
        )
        assert _is_hydrogen_only_block_error(exact_7b21_err) is True

        heavy_err = RuntimeError(
            "failed to resolve a block type from the candidates available\n"
            "  atom CG provided but absent from candidate ALA\n"
            "  atom H missing but present in candidate ALA"
        )
        assert _is_hydrogen_only_block_error(heavy_err) is False


# ---------------------------------------------------------------------------
# 2. All 16 New Lean-4 Theorem Families (56 Total in THEOREM_REGISTRY)
# ---------------------------------------------------------------------------


class TestV015LeanTheorems:
    def test_registry_has_all_56_theorem_families(self) -> None:
        assert dm.__version__ == "0.18.1"
        assert len(dm.THEOREM_REGISTRY) == 68

    def test_8_new_biophysics_certifiers(self) -> None:
        # 41. POCSProject.lean
        c_pocs = dm.certify_pocs_projection(
            cos_friedrichs_angle=Fraction(1, 2),
            n_steps=6,
            x_before=[0, 2],
            x_projected=[0, 0],
            feasible_ref=[0, 0],
        )
        assert c_pocs.verdict == "certified"
        assert c_pocs.exact_rational == "1/4096"
        c_pocs_bad = dm.certify_pocs_projection(
            x_before=[0, 1], x_projected=[0, 3], feasible_ref=[0, 0]
        )
        assert c_pocs_bad.verdict == "obstruction"

        # 42. SymplecticMD.lean
        c_md_ok = dm.certify_symplectic_md(
            max_angular_freq_omega=Fraction(1, 2),
            timestep_h=Fraction(1, 1),
            langevin_gamma=Fraction(4, 5),
            thermal_vel_var=Fraction(1, 1),
        )
        assert c_md_ok.verdict == "certified"
        assert c_md_ok.metrics["shadow_hamiltonian_conserved"] is True
        assert c_md_ok.metrics["langevin_fdt_noise_var_exact"] == "9/25"
        c_md_bad = dm.certify_symplectic_md(max_angular_freq_omega=2, timestep_h=1)
        assert c_md_bad.verdict == "obstruction"

        # 43. GlycanShield.lean
        c_gly_ok = dm.certify_glycan_shield_lean(
            total_surface_area_A2=1000,
            glycan_patch_areas_A2=[100, 150],
            cleft_center_dist_A=10,
            cleft_r1_A=2,
            cleft_r2_A=2,
        )
        assert c_gly_ok.verdict == "certified"
        c_gly_bad = dm.certify_glycan_shield_lean(
            total_surface_area_A2=500, glycan_patch_areas_A2=[300, 250]
        )
        assert c_gly_bad.verdict == "obstruction"

        # 44. EnzymeBioavail.lean
        c_enz_ok = dm.certify_enzyme_bioavailability(
            ki_nM=10,
            substrate_conc=20,
            km_conc=10,
            fa=Fraction(4, 5),
            fg=Fraction(9, 10),
            hepatic_extraction_eh=Fraction(1, 4),
        )
        assert c_enz_ok.verdict == "certified"
        assert c_enz_ok.metrics["cheng_prusoff_ic50_exact"] == "30"
        c_enz_bad = dm.certify_enzyme_bioavailability(
            fa=Fraction(1, 4), fg=Fraction(1, 2), hepatic_extraction_eh=Fraction(4, 5)
        )
        assert c_enz_bad.verdict == "obstruction"

        # 45. MSACovariation.lean
        c_msa_ok = dm.certify_msa_covariation(
            cluster_sizes=[1] * 40, true_contacts=50, bg_fp=10, trans_fp=40
        )
        assert c_msa_ok.verdict == "certified"
        assert c_msa_ok.metrics["ppv_direct"] > c_msa_ok.metrics["ppv_full"]
        c_msa_bad = dm.certify_msa_covariation(cluster_sizes=[5, 5, 5], min_neff=32)
        assert c_msa_bad.verdict == "obstruction"

        # 46. LoopEntropy.lean
        c_loop_ok = dm.certify_loop_entropy(
            loop_length_residues=6, ddg_kcal_mol=Fraction(2, 1), dsm_kcal_mol_K=Fraction(1, 10)
        )
        assert c_loop_ok.verdict == "certified"
        assert c_loop_ok.exact_rational == "20"
        c_loop_bad = dm.certify_loop_entropy(
            loop_length_residues=10,
            temperature_K=350.0,
            dhm_kcal_mol=40.0,
            tm_K=330.0,
            dcp_kcal_mol_K=1.0,
        )
        assert c_loop_bad.verdict == "obstruction"

        # 47. DebyeHuckel.lean
        c_dh = dm.certify_debye_huckel(
            ionic_strength_M=0.15, cutoff_r_A=16.0, charge_spacing_A=Fraction(17, 10)
        )
        assert c_dh.verdict == "certified"
        assert c_dh.metrics["manning_effective_charge_fraction"] == pytest.approx(17.0 / 71.0)

        # 48. TuringFisher.lean
        c_tf = dm.certify_turing_fisher(
            diffusion_D=65.0, growth_or_clearance_r=1e-4, min_penetration_speed=0.05
        )
        assert c_tf.verdict == "certified"
        c_tf_bad = dm.certify_turing_fisher(
            diffusion_D=1.0, growth_or_clearance_r=1e-6, min_penetration_speed=1.0
        )
        assert c_tf_bad.verdict == "obstruction"

    def test_8_new_metrology_certifiers(self) -> None:
        # 49. NoiseScaling.lean (reproduces medicine size_readout_41.md!)
        c_ns_bad = dm.certify_noise_scaling(
            n_samples=41,
            noise_sigma_sq=Fraction(1, 100),
            df_small=771,
            df_large=2211,
            observed_gain=Fraction(1, 1000),
        )
        assert c_ns_bad.verdict == "obstruction"
        c_ns_ok = dm.certify_noise_scaling(
            n_samples=200,
            noise_sigma_sq=Fraction(1, 100),
            df_small=10,
            df_large=20,
            observed_gain=Fraction(1, 10),
        )
        assert c_ns_ok.verdict == "certified"

        # 50. CRNVariance.lean
        c_crn = dm.certify_crn_variance(sigma_x=1, sigma_y=1, paired_corr_rho=Fraction(9, 10))
        assert c_crn.verdict == "certified"
        assert c_crn.exact_rational == "1/10"

        # 51. AnytimeLockstep.lean
        c_at = dm.certify_anytime_lockstep(
            q_max=1.0,
            decay_lambda=0.5,
            delay_cost_L=0.05,
            elapsed_time=1.0,
            tick_delta=Fraction(1, 2),
        )
        assert c_at.verdict == "certified"
        c_at_stop = dm.certify_anytime_lockstep(q_max=0.01, decay_lambda=0.5, delay_cost_L=0.1)
        assert c_at_stop.verdict == "obstruction"

        # 52. LedoitWolf.lean
        c_lw_sing = dm.certify_shrinkage_estimation(
            sample_var_b2=1, target_sq_dist_d2=3, n_features_p=256, n_samples_n=41
        )
        assert c_lw_sing.verdict == "obstruction"
        assert c_lw_sing.exact_rational == "1/4"

        # 53. FanoLeCam.lean (reproduces medicine fresh59 +0.00103 indistinguishability wall!)
        c_mm_bad = dm.certify_minimax_indistinguishability(
            effect_delta=Fraction(1, 1000), n_samples=59, per_sample_kl_kappa=Fraction(10, 1)
        )
        assert c_mm_bad.verdict == "obstruction"
        c_mm_ok = dm.certify_minimax_indistinguishability(
            effect_delta=Fraction(1, 5), n_samples=200, per_sample_kl_kappa=Fraction(2, 1)
        )
        assert c_mm_ok.verdict == "certified"

        # 54. MarkovMixing.lean
        c_mk = dm.certify_markov_mixing(
            spectral_gap_gamma=0.25, pi_min=0.1, observed_steps=50, conductance_phi=Fraction(1, 2)
        )
        assert c_mk.verdict == "certified"
        c_mk_warn = dm.certify_markov_mixing(spectral_gap_gamma=0.01, pi_min=0.01, observed_steps=5)
        assert c_mk_warn.verdict == "warning"

        # 55. InfoThermo.lean
        c_it_ok = dm.certify_info_thermo(
            delta_f_kcal_mol=-2, temperature_K=300.0, extracted_work_kcal_mol=1
        )
        assert c_it_ok.verdict == "certified"
        c_it_bad = dm.certify_info_thermo(
            delta_f_kcal_mol=-2, temperature_K=300.0, mutual_info_nats=0, extracted_work_kcal_mol=5
        )
        assert c_it_bad.verdict == "obstruction"

        # 56. ContrastiveInfo.lean & QuantumBounds.lean
        c_cq = dm.certify_contrastive_and_quantum(
            contrastive_logits=[5.0, 0.1, -0.2, 0.0],
            positive_index=0,
            dist_p=[0.7, 0.3],
            dist_q=[0.2, 0.8],
            query_norm=4.0,
            key_err=0.05,
            head_dim=64,
        )
        assert c_cq.verdict == "certified"
        assert (
            c_cq.metrics["fvg_tv_lower"]
            <= c_cq.metrics["tv_distance"]
            <= c_cq.metrics["fvg_tv_upper"]
        )


# ---------------------------------------------------------------------------
# 3. Orthogonal Physics Multi-Model Reranker (Breaks Correlated-Donor Ceiling)
# ---------------------------------------------------------------------------


class TestOrthogonalPhysicsSelector:
    def test_physics_overturns_distorted_high_confidence_neural_top1(self) -> None:
        ubq = dm.Pose.from_file(UBQ_PDB, device="cpu")
        # Create a distorted neural hallucination decoy (severe bond distortion & clashes)
        rng = np.random.default_rng(7)
        coords_bad = ubq.coords.clone()
        offsets = ubq.pose_stack.block_coord_offset[0].detach().cpu().numpy()
        n_res = ubq.n_residues
        for r in range(n_res):
            s = int(offsets[r])
            e = int(offsets[r + 1]) if r + 1 < n_res else int(coords_bad.shape[0])
            coords_bad[s:e] += coords_bad.new_tensor(rng.normal(0.0, 0.45, size=(3,)))
        bad_pose = ubq.with_coords(coords_bad)

        # Mildly perturbed second rival
        coords_mid = ubq.coords.clone()
        for r in range(n_res):
            s = int(offsets[r])
            e = int(offsets[r + 1]) if r + 1 < n_res else int(coords_mid.shape[0])
            coords_mid[s:e] += coords_mid.new_tensor(rng.normal(0.0, 0.04, size=(3,)))
        mid_pose = ubq.with_coords(coords_mid)

        # Neural predictor mistakenly gives the distorted hallucination the highest pLDDT (0.96 vs 0.87)!
        rep = dm.rerank_multimodel_candidates(
            {"af3_hallucinated": bad_pose, "opendde_mid": mid_pose, "protenix_clean": ubq},
            neural_confidences={
                "af3_hallucinated": 0.96,
                "opendde_mid": 0.90,
                "protenix_clean": 0.87,
            },
            source_models={
                "af3_hallucinated": "AF3",
                "opendde_mid": "OpenDDE",
                "protenix_clean": "Protenix",
            },
        )
        assert rep.neural_top1_id == "af3_hallucinated"
        assert rep.winner_id == "protenix_clean"
        assert rep.overturned_neural_top1 is True
        assert rep.winner_feasible is True
        assert rep.physics_stream_orthogonal is True
        assert len(rep.winner_vs_rivals) == 2


# ---------------------------------------------------------------------------
# 4. Pre-Registered Condition-Parity & Exposure-Safe Benchmark Guard
# ---------------------------------------------------------------------------


class TestPreRegisteredBenchmarkGuard:
    def test_blocks_msa_vs_single_sequence_mismatch_and_fresh59_noise(self) -> None:
        cases = [f"case_{i:02d}" for i in range(59)]
        req = dm.BenchmarkRunCondition(msa_mode="official_msa", n_samples=5, n_recycles=10)
        ss_bad = dm.BenchmarkRunCondition(msa_mode="single_sequence", n_samples=5, n_recycles=10)
        spec = dm.BenchmarkProtocolSpec(
            panel_name="fresh59", case_ids=tuple(cases), required_condition=req
        )

        # 1. Reproduces fresh59_baseline_correction.md: blocks BEFORE scoring!
        scores_b = {k: 0.31 for k in cases}
        scores_c = {k: 0.84 for k in cases}
        r_mismatch = dm.evaluate_preregistered_comparison(
            spec,
            baseline_scores=scores_b,
            candidate_scores=scores_c,
            baseline_condition=ss_bad,
            candidate_condition=req,
        )
        assert r_mismatch.verdict == "invalid_condition_mismatch"
        assert r_mismatch.can_claim_generalization is False
        assert r_mismatch.parity_report.parity_ok is False

        # 2. Reproduces fresh59_corrected_result.md (+0.00103 noisy delta on N=59 -> inconclusive!)
        rng = np.random.default_rng(123)
        base_v = np.clip(rng.normal(0.844, 0.08, size=59), 0.1, 0.99)
        cand_v = np.clip(base_v + rng.normal(0.001, 0.025, size=59), 0.1, 0.99)
        r_inc = dm.evaluate_preregistered_comparison(
            spec,
            baseline_scores=dict(zip(cases, base_v.tolist(), strict=True)),
            candidate_scores=dict(zip(cases, cand_v.tolist(), strict=True)),
            baseline_condition=req,
            candidate_condition=req,
        )
        assert r_inc.verdict == "inconclusive_underpowered"
        assert r_inc.can_claim_generalization is False
        assert r_inc.crn_certificate is not None and r_inc.minimax_certificate is not None

        # 3. Genuine strong paired win (+0.09 TM on N=59, clearing the exact Bahadur-Savage bounded wall!)
        cand_win = np.clip(base_v + 0.09 + rng.normal(0.0, 0.01, size=59), 0.1, 0.999)
        r_win = dm.evaluate_preregistered_comparison(
            spec,
            baseline_scores=dict(zip(cases, base_v.tolist(), strict=True)),
            candidate_scores=dict(zip(cases, cand_win.tolist(), strict=True)),
            baseline_condition=req,
            candidate_condition=req,
        )
        assert r_win.verdict == "confirmed_win"
        assert r_win.can_claim_generalization is True
        assert (
            r_win.evalue_certificate is not None and r_win.evalue_certificate.verdict == "certified"
        )

        # 4. Same strong win on a TAINTED panel (prior_exposures=1) -> exploratory_only_tainted!
        spec_tainted = dm.BenchmarkProtocolSpec(
            panel_name="discovery59",
            case_ids=tuple(cases),
            required_condition=req,
            prior_exposures=1,
        )
        r_taint = dm.evaluate_preregistered_comparison(
            spec_tainted,
            baseline_scores=dict(zip(cases, base_v.tolist(), strict=True)),
            candidate_scores=dict(zip(cases, cand_win.tolist(), strict=True)),
            baseline_condition=req,
            candidate_condition=req,
        )
        assert r_taint.verdict == "exploratory_only_tainted"
        assert r_taint.can_claim_generalization is False


# ---------------------------------------------------------------------------
# 5. Electrostatics, Spatial TME, Conformational Mixing & Manuscript Claim Audit
# ---------------------------------------------------------------------------


class TestFrontierAnalysisAndClaimAudit:
    def test_electrostatics_polarization_and_manning(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        rep = dm.analyze_electrostatics(
            ptc,
            interface="E_I",
            ph=7.4,
            ionic_strength_M=0.15,
            polyelectrolyte_charge_spacing_A=1.7,
        )
        assert rep.n_charged_sites > 20
        assert rep.thole_polarization_energy_kcal_mol < 0.0
        assert rep.interface_screened_coulomb_kcal_mol is not None
        assert rep.debye_certificate.metrics["manning_effective_charge_fraction"] < 0.25

    def test_spatial_tme_infiltration_and_binding_site_barrier(self) -> None:
        # Inflamed TME with nearby T-cells and vessels ~150 um away
        coords = [
            [0.0, 0.0],
            [10.0, 5.0],
            [15.0, -5.0],
            [20.0, 8.0],  # tumor
            [5.0, 8.0],
            [18.0, 2.0],
            [12.0, -8.0],  # t_cells infiltrating
            [160.0, 0.0],
            [170.0, 10.0],  # vessels
        ]
        types = ["tumor"] * 4 + ["t_cell"] * 3 + ["vessel"] * 2
        rep_mini = dm.analyze_spatial_tme(
            coords, types, modality="miniprotein", oral_fa=0.8, oral_fg=0.9, hepatic_eh=0.2
        )
        rep_igg = dm.analyze_spatial_tme(coords, types, modality="igg_antibody")
        assert rep_mini.phenotype == "immune_inflamed"
        assert rep_mini.thiele_penetration_depth_um > rep_igg.thiele_penetration_depth_um
        assert rep_mini.bioavailability_certificate is not None

    def test_conformational_ensemble_mixing_and_gibbs_constraints(self) -> None:
        rng = np.random.default_rng(42)
        base = np.stack([np.arange(20) * 3.8, np.zeros(20), np.zeros(20)], axis=-1)
        frames = [base.copy()]
        for i in range(1, 8):
            f = base.copy()
            # Keep residues 0..5 frozen (constraint!), move flexible tail 6..19
            f[6:] += rng.normal(0.0, 2.5 if i >= 4 else 0.5, size=(14, 3))
            frames.append(f)
        rep = dm.analyze_conformational_ensemble(
            frames,
            energies_kcal_mol=[-10.0, -9.8, -9.7, -9.6, -9.4, -9.2, -9.1, -9.0],
            cluster_cutoff_A=1.5,
            constrained_indices_0based=[0, 1, 2, 3, 4, 5],
            max_constraint_rmsd_A=0.1,
        )
        assert rep.n_frames == 8
        assert rep.n_clusters >= 2
        assert rep.constraints_satisfied is True
        assert rep.boltzmann_report is not None
        assert rep.info_thermo_certificate is not None

    def test_manuscript_claim_auditor_catches_drift_and_hallucination(self) -> None:
        sealed = {"sc_value": 0.7657, "dG_separated": -24.92, "mean_delta": 0.00103}
        ok_rep = dm.audit_manuscript_claims(
            report_text="On 2PTC we measure sc_value=0.766 and dG_separated=-24.92 REU.",
            artifacts=sealed,
        )
        assert ok_rep.all_verified is True
        assert ok_rep.n_verified == 2

        bad_rep = dm.audit_manuscript_claims(
            report_text="We report sc_value=0.950 and hallucinated_auc=0.99.",
            artifacts=sealed,
        )
        assert bad_rep.all_verified is False
        assert bad_rep.n_drifted == 1
        assert bad_rep.n_unverified == 1


# ---------------------------------------------------------------------------
# 6. 13 Domain Oracles, 95 MCP Tools (Autopilot Brief) & 6 New CLI Commands
# ---------------------------------------------------------------------------


class TestV015OraclesMCPAndCLI:
    def test_14_oracles_98_mcp_tools_and_autopilot_brief(self) -> None:
        assert len(dm.ORACLE_REGISTRY) == 14
        ob_claim = dm.run_domain_oracle(
            "manuscript_claim_audit",
            config={
                "report_text": "sc_value=0.766",
                "artifacts": {"sc_value": 0.7657},
            },
        )
        assert ob_claim.passed is True
        assert dm.verify_oracle_bundle_digest(ob_claim) is True

        ubq_o = dm.Pose.from_file(UBQ_PDB, device="cpu")
        ob_orth = dm.run_domain_oracle(
            "orthogonal_selector",
            config={
                "candidates": {"clean": ubq_o, "copy": ubq_o},
                "neural_confidences": {"clean": 0.9, "copy": 0.8},
            },
        )
        assert ob_orth.passed is True and dm.verify_oracle_bundle_digest(ob_orth) is True

        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        assert len(tb.tool_names) == 106

        man = tb.call("get_capability_manifest", {})
        assert man.ok is True
        assert man.data["demotic_version"] == "0.18.1"
        assert man.data["n_tools"] == 106
        assert man.data["n_lean4_theorems"] == 68
        assert man.data["n_domain_oracles"] == 14

        assert tb.call("load_pose", {"path": str(PTC_PDB), "pose_id": "ptc"}).ok
        assert tb.call("load_pose", {"path": str(UBQ_PDB), "pose_id": "ubq"}).ok

        r_brief = tb.call(
            "openbox_autopilot_brief",
            {"pose_id": "ptc", "interface": "E_I", "preset": "peptide_relaxed"},
        )
        assert r_brief.ok is True
        assert "recommended_next_tool_call" in r_brief.data
        assert len(r_brief.data["protected_disulfides"]) >= 1

        r_elec = tb.call("analyze_electrostatics", {"pose_id": "ptc", "interface": "E_I"})
        assert r_elec.ok is True and r_elec.data["thole_polarization_energy_kcal_mol"] < 0.0

        r_scale = tb.call(
            "diagnose_scaling_and_msa",
            {
                "n_samples": 41,
                "noise_sigma_sq": 0.01,
                "df_small": 771,
                "df_large": 2211,
                "observed_gain": 0.001,
                "msa_cluster_sizes": [5, 5, 5],
                "n_features_p": 256,
            },
        )
        assert r_scale.ok is True
        assert r_scale.data["noise_scaling_certificate"]["verdict"] == "obstruction"
        assert r_scale.data["msa_covariation_certificate"]["verdict"] == "obstruction"
        assert r_scale.data["shrinkage_certificate"]["verdict"] == "obstruction"

        r_bio = tb.call(
            "certify_biophysics_barrier",
            {
                "family": "symplectic_md",
                "params": {"max_angular_freq_omega": 0.5, "timestep_h": 1.0},
            },
        )
        assert r_bio.ok is True and r_bio.data["verdict"] == "certified"

        r_met = tb.call(
            "certify_metrology_barrier",
            {
                "family": "crn_variance",
                "params": {"sigma_x": 1.0, "sigma_y": 1.0, "paired_corr_rho": 0.9},
            },
        )
        assert r_met.ok is True and r_met.data["verdict"] == "certified"

    def test_v015_cli_commands(self, tmp_path: Path) -> None:
        runner = CliRunner()

        r_el = runner.invoke(app, ["electrostatics", str(PTC_PDB), "-i", "E_I", "--json"])
        assert r_el.exit_code == 0, r_el.output
        assert json.loads(r_el.output)["thole_polarization_energy_kcal_mol"] < 0.0

        r_ab = runner.invoke(
            app, ["autopilot-brief", str(PTC_PDB), "-i", "E_I", "--preset", "peptide_relaxed"]
        )
        assert r_ab.exit_code == 0, r_ab.output
        assert json.loads(r_ab.output)["ok"] is True

        art_p = tmp_path / "art.json"
        art_p.write_text(json.dumps({"sc_value": 0.7657}), encoding="utf-8")
        rep_p = tmp_path / "rep.md"
        rep_p.write_text("Measured sc_value=0.766 on 2PTC.", encoding="utf-8")
        r_ac = runner.invoke(app, ["audit-claims", str(rep_p), "-a", str(art_p)])
        assert r_ac.exit_code == 0, r_ac.output
        assert json.loads(r_ac.output)["all_verified"] is True

        tme_p = tmp_path / "tme.json"
        tme_p.write_text(
            json.dumps(
                {
                    "cell_coords_um": [[0, 0], [10, 5], [15, -5], [5, 8], [18, 2], [120, 0]],
                    "cell_types": ["tumor", "tumor", "tumor", "t_cell", "t_cell", "vessel"],
                    "modality": "miniprotein",
                }
            ),
            encoding="utf-8",
        )
        r_tme = runner.invoke(app, ["spatial-tme", str(tme_p)])
        assert r_tme.exit_code == 0, r_tme.output
        assert json.loads(r_tme.output)["phenotype"] == "immune_inflamed"

        vc_p = tmp_path / "vc.json"
        vc_p.write_text(
            json.dumps(
                {
                    "target_gene": "GPNMB",
                    "tumor_expression_tpm": {
                        "GPNMB": 2.0,
                        "BRAF": 40.0,
                        "MAP2K1": 35.0,
                        "MAPK1": 45.0,
                        "MITF": 18.0,
                        "TFEB": 15.0,
                    },
                    "healthy_vital_expression_tpm": {
                        "heart": {
                            "GPNMB": 0.5,
                            "BRAF": 2.0,
                            "MAP2K1": 4.0,
                            "MAPK1": 5.0,
                            "MITF": 0.0,
                            "TFEB": 0.1,
                        },
                        "liver": {
                            "GPNMB": 0.6,
                            "BRAF": 2.0,
                            "MAP2K1": 4.0,
                            "MAPK1": 5.0,
                            "MITF": 0.0,
                            "TFEB": 0.1,
                        },
                    },
                    "priming_perturbation": {
                        "name": "trametinib",
                        "perturbation_class": "small_molecule",
                        "dose_uM": 1.0,
                    },
                    "preferred_modality": "igg_antibody",
                    "median_vessel_distance_um": 140.0,
                }
            ),
            encoding="utf-8",
        )
        r_vc = runner.invoke(app, ["virtual-cell", str(vc_p), "-s", str(PTC_PDB), "-i", "E_I"])
        assert r_vc.exit_code == 0, r_vc.output
        vc_out = json.loads(r_vc.output)
        assert vc_out["target_fold_lift"] > 2.0
        assert vc_out["acidic_tme_electrostatic_shift_kcal_mol"] is not None


# ---------------------------------------------------------------------------
# 7. Closed-Loop CellGemma Virtual-Cell-to-Structure Co-Design & Benchmark
# ---------------------------------------------------------------------------


class TestCellGemmaVirtualCellCoDesign:
    def test_cell_sentence_encoding_decoding_and_hf_prompt_parser(self) -> None:
        cs = dm.encode_cell_sentence(
            {"gpnmb": 2.0, "BRAF": 50.0, "MITF": 20.0, "HLA-A": 20.0},
            cell_type="thyroid_carcinoma",
            tissue="thyroid",
            donor_id="PT01",
        )
        # Expression descending; equal-TPM tie broken lexicographically (HLA-A < MITF)
        assert cs.ordered_genes == ("BRAF", "HLA-A", "MITF", "GPNMB")
        ct, ti, genes = dm.decode_cell_sentence(cs.as_text())
        assert ct == "thyroid_carcinoma" and ti == "thyroid" and genes == cs.ordered_genes

        pert = dm.PerturbationSpec(
            name="trametinib",
            perturbation_class="small_molecule",
            smiles="CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
            dose_uM=1.0,
            ppi_neighbors={"MAP2K1": ("MAPK1", "MITF")},
        )
        prompt = dm.HuggingFaceCellGemmaBackend.format_prompt(cs, pert)
        assert "CELL_SENTENCE:" in prompt and "SMILES:" in prompt and "PPI_CONTEXT:" in prompt
        parsed = dm.HuggingFaceCellGemmaBackend.parse_residual_tokens("+GPNMB +MITF -MAPK1 +HLA-A")
        assert parsed["GPNMB"] > parsed["MITF"] > 0.0 and parsed["MAPK1"] < 0.0

        disc = dm.discover_cellgemma_backend()
        assert disc["model_id"] == "google/cellgemma-e4b"

        # Backward compatibility with translational.evaluate_cellular_tissue_context
        vc = dm.MechanisticPathwayVirtualCell()
        assert isinstance(vc, dm.CellGemmaBackend)
        tctx = dm.evaluate_cellular_tissue_context(
            target_gene="EGFR",
            tumor_expression_tpm=80.0,
            healthy_tissue_tpm={"heart": 2.0, "liver": 3.0},
            cellgemma_backend=vc,
        )
        assert "efficacy_score" in tctx.perturbation_metrics
        assert tctx.perturbation_metrics["bypass_escape_pressure_lfc"] > 0.0

    def test_antigen_sensitization_vs_bsb_paradox_gpnmb_thyroid(self) -> None:
        # Antigen-low thyroid tumor (GPNMB=2.5 TPM) vs healthy vital organs (zero MITF/TFEB!)
        tumor = dm.encode_cell_sentence(
            {
                "GPNMB": 2.5,
                "BRAF": 45.0,
                "MAP2K1": 40.0,
                "MAPK1": 50.0,
                "MITF": 22.0,
                "TFEB": 18.0,
                "HLA-A": 15.0,
            },
            cell_type="thyroid_tumor",
            tissue="thyroid",
        )
        healthy = {
            "heart": dm.encode_cell_sentence(
                {"GPNMB": 0.4, "BRAF": 2.0, "MAP2K1": 4.0, "MAPK1": 5.0, "MITF": 0.0, "TFEB": 0.0},
                cell_type="cardiomyocyte",
                tissue="heart",
            ),
            "brain": dm.encode_cell_sentence(
                {"GPNMB": 0.5, "BRAF": 2.0, "MAP2K1": 3.0, "MAPK1": 4.0, "MITF": 0.0, "TFEB": 0.0},
                cell_type="neuron",
                tissue="brain",
            ),
            "liver": dm.encode_cell_sentence(
                {"GPNMB": 0.6, "BRAF": 1.5, "MAP2K1": 3.0, "MAPK1": 4.0, "MITF": 0.0, "TFEB": 0.0},
                cell_type="hepatocyte",
                tissue="liver",
            ),
        }
        tram = dm.PerturbationSpec(
            name="trametinib", perturbation_class="small_molecule", dose_uM=1.0
        )
        rep = dm.codesign_virtual_cell_to_structure(
            target_gene="GPNMB",
            tumor_cell=tumor,
            healthy_vital_cells=healthy,
            priming_perturbation=tram,
            preferred_modality="igg_antibody",
            median_vessel_distance_um=145.0,
        )
        # Selective tumor antigen sensitization achieved without Trojan-horse vital organ lift
        assert rep.post_tumor_tpm > rep.pre_tumor_tpm * 3.0
        assert rep.post_selectivity_ratio > rep.pre_selectivity_ratio
        assert rep.trojan_horse_off_tumor_flag is False
        # BSB PARADOX CAUGHT: priming lifted GPNMB density -> trapped IgG (<145 um) -> auto-switched modality!
        assert rep.bsb_collapse_detected is True
        assert rep.post_penetration_um_by_modality["igg_antibody"] < 145.0
        assert rep.recommended_modality in ("vhh_nanobody", "miniprotein", "small_molecule")
        assert rep.post_penetration_um_by_modality[rep.recommended_modality] >= 145.0
        assert rep.epistasis_certificate is not None
        assert rep.turing_fisher_certificate is not None

    def test_preemptive_bispecific_escape_hla_amplification_and_trojan_horse(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        tumor = dm.encode_cell_sentence(
            {
                "EGFR": 60.0,
                "MET": 8.0,
                "AXL": 6.0,
                "ERBB3": 7.0,
                "STAT1": 25.0,
                "JAK1": 25.0,
                "JAK2": 20.0,
                "HLA-A": 20.0,
                "B2M": 25.0,
                "CD274": 4.0,
            },
            cell_type="nsclc_tumor",
            tissue="lung_tumor",
        )
        healthy = {
            "heart": dm.encode_cell_sentence(
                {"EGFR": 1.0, "STAT1": 5.0, "HLA-A": 10.0}, cell_type="heart", tissue="heart"
            ),
            "liver": dm.encode_cell_sentence(
                {"EGFR": 2.0, "STAT1": 5.0, "HLA-A": 10.0}, cell_type="liver", tissue="liver"
            ),
        }
        ifng = dm.PerturbationSpec(
            name="IFNG", perturbation_class="cytokine", edit_mode="stimulation"
        )
        rep = dm.codesign_virtual_cell_to_structure(
            target_gene="EGFR",
            tumor_cell=tumor,
            healthy_vital_cells=healthy,
            priming_perturbation=ifng,
            pose=ptc,
            interface="E_I",
            preferred_modality="miniprotein",
            median_vessel_distance_um=110.0,
        )
        # Pre-emptive bispecific catches MET / AXL / ERBB3 / CD274 escape receptors!
        assert rep.strategy == "preemptive_bispecific_interception"
        assert len(rep.preemptive_bispecific_partners) >= 1
        assert any(
            g in ("MET", "AXL", "ERBB3", "CD274") for g in rep.preemptive_bispecific_partners
        )
        # Priming-amplified immunogenicity coupling + real acidic-TME electrostatic shift on 2PTC
        assert rep.mhc1_presentation_lift_lfc > 0.5
        assert rep.immunogenicity_amplification_factor > 1.4
        assert rep.hla_report is not None and rep.effective_amplified_hla_burden is not None
        assert rep.effective_amplified_hla_burden >= rep.hla_report.population_weighted_burden
        assert rep.acidic_tme_electrostatic_shift_kcal_mol is not None

        # Trojan-horse rejection when healthy heart expresses high target (off-tumor toxicity!)
        toxic_healthy = {
            "heart": dm.encode_cell_sentence(
                {"EGFR": 35.0, "STAT1": 20.0}, cell_type="heart", tissue="heart"
            ),
        }
        rep_tox = dm.codesign_virtual_cell_to_structure(
            target_gene="EGFR",
            tumor_cell=tumor,
            healthy_vital_cells=toxic_healthy,
            preferred_modality="miniprotein",
        )
        assert rep_tox.trojan_horse_off_tumor_flag is True
        assert rep_tox.strategy == "abort_off_tumor_toxicity"

        # Combinatorial screen ranks single + pairwise combinations
        cands = dm.screen_combinatorial_perturbations(
            target_gene="GPNMB",
            tumor_cell=dm.encode_cell_sentence(
                {"GPNMB": 2.0, "MAP2K1": 40.0, "MAPK1": 45.0, "MITF": 20.0, "HDAC1": 35.0}
            ),
            healthy_vital_cells={
                "heart": dm.encode_cell_sentence({"GPNMB": 0.4, "MITF": 0.0, "HDAC1": 5.0})
            },
            candidate_perturbations=[
                dm.PerturbationSpec(name="trametinib", perturbation_class="small_molecule"),
                dm.PerturbationSpec(name="vorinostat", perturbation_class="small_molecule"),
            ],
            include_pairwise_combinations=True,
        )
        assert len(cands) == 3  # 2 singles + 1 pairwise combination
        assert cands[0].target_fold_lift > 2.0

    def test_pearson_delta_benchmark_oracle_and_mcp_tools(self) -> None:
        rng = np.random.default_rng(19)
        genes = [f"G{i:02d}" for i in range(40)]
        pop_mean = rng.normal(0.0, 0.3, size=40)
        obs: dict[str, dict[str, float]] = {}
        pred_good: dict[str, dict[str, float]] = {}
        pred_pop_only: dict[str, dict[str, float]] = {}
        for k in range(12):
            spec_delta = rng.normal(0.0, 1.0, size=40)
            y = pop_mean + spec_delta
            p_good = pop_mean + 0.85 * spec_delta + rng.normal(0.0, 0.2, size=40)
            p_base = pop_mean + rng.normal(0.0, 0.02, size=40)
            obs[f"pert_{k}"] = dict(zip(genes, y.tolist(), strict=True))
            pred_good[f"pert_{k}"] = dict(zip(genes, p_good.tolist(), strict=True))
            pred_pop_only[f"pert_{k}"] = dict(zip(genes, p_base.tolist(), strict=True))

        # 1. Strong model clears Pearson-Delta benchmark & Lean-4 minimax/fidelity proofs
        b_good = dm.evaluate_perturbation_benchmark(
            observed_deltas=obs,
            predicted_deltas=pred_good,
            donor_or_cellline_cluster_sizes=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        )
        assert b_good.beats_population_baseline is True
        assert b_good.mean_pearson_delta > 0.80
        assert b_good.pearson_delta_lift > 0.30
        assert b_good.split_leakage_certificate is not None
        assert b_good.split_leakage_certificate.verdict == "certified"

        # 2. Population-average-only model fails to beat baseline
        b_pop = dm.evaluate_perturbation_benchmark(
            observed_deltas=obs, predicted_deltas=pred_pop_only
        )
        assert b_pop.beats_population_baseline is False

        # 3. Leaked donor/cell-line cluster sizes REFUSED by Lean-4 SplitLeakage.lean!
        b_leak = dm.evaluate_perturbation_benchmark(
            observed_deltas=obs,
            predicted_deltas=pred_good,
            donor_or_cellline_cluster_sizes=[10, 10, 10],
        )
        assert b_leak.split_leakage_certificate is not None
        assert b_leak.split_leakage_certificate.verdict == "refused"
        assert b_leak.beats_population_baseline is False

        # 4. 14th Domain Oracle (`virtual_cell_codesign`) in BOTH benchmark & codesign modes + digest verification
        ob_bench = dm.run_domain_oracle(
            "virtual_cell_codesign",
            config={"observed_deltas": obs, "predicted_deltas": pred_good},
        )
        assert ob_bench.passed is True and dm.verify_oracle_bundle_digest(ob_bench) is True

        ob_code = dm.run_domain_oracle(
            "virtual_cell_codesign",
            config={
                "target_gene": "GPNMB",
                "tumor_expression_tpm": {
                    "GPNMB": 4.5,
                    "BRAF": 45.0,
                    "MAP2K1": 40.0,
                    "MAPK1": 50.0,
                    "MITF": 22.0,
                    "TFEB": 18.0,
                },
                "healthy_vital_expression_tpm": {"heart": {"GPNMB": 0.4, "MITF": 0.0, "TFEB": 0.0}},
                "priming_perturbation": {
                    "name": "trametinib",
                    "perturbation_class": "small_molecule",
                    "dose_uM": 1.0,
                },
                "preferred_modality": "igg_antibody",
                "median_vessel_distance_um": 145.0,
                "min_engageable_tpm": 15.0,
            },
        )
        assert ob_code.passed is True and dm.verify_oracle_bundle_digest(ob_code) is True
        assert ob_code.metrics["bsb_collapse_detected"] is True

        # 5. All 3 new MCP tools work end-to-end
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        assert tb.call("load_pose", {"path": str(PTC_PDB), "pose_id": "ptc"}).ok
        r_sh = tb.call(
            "predict_virtual_cell_shift",
            {
                "expression_tpm": {"GPNMB": 2.0, "MAP2K1": 40.0, "MAPK1": 45.0, "MITF": 20.0},
                "perturbation_name": "trametinib",
                "perturbation_class": "small_molecule",
            },
        )
        assert r_sh.ok is True and r_sh.data["residual_lfc"]["GPNMB"] > 0.5

        r_cd = tb.call(
            "codesign_virtual_cell_to_structure",
            {
                "target_gene": "GPNMB",
                "tumor_expression_tpm": {
                    "GPNMB": 2.5,
                    "MAP2K1": 40.0,
                    "MAPK1": 45.0,
                    "MITF": 20.0,
                    "TFEB": 15.0,
                },
                "healthy_vital_expression_tpm": {"heart": {"GPNMB": 0.4, "MITF": 0.0, "TFEB": 0.0}},
                "priming_name": "trametinib",
                "pose_id": "ptc",
                "interface": "E_I",
                "preferred_modality": "igg_antibody",
                "median_vessel_distance_um": 145.0,
            },
        )
        assert r_cd.ok is True and r_cd.data["bsb_collapse_detected"] is True

        r_bm = tb.call(
            "evaluate_perturbation_benchmark",
            {"observed_deltas": obs, "predicted_deltas": pred_good},
        )
        assert r_bm.ok is True and r_bm.data["beats_population_baseline"] is True
