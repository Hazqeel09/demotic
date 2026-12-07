"""Comprehensive test suite for Demotic v0.11 — Complete 23/23 Lean-4 Symphony,
Causal Autopilot, Anytime-Valid Monitoring, Directional Reachability, Chain Reconciliation,
and Machine-Checked Tool-Schema Parity.
"""

from __future__ import annotations

import pathlib
import re
from fractions import Fraction

import numpy as np
import pytest

import demotic as dm
from demotic.agent import AgentToolbox, AgentWorkspace
from demotic.planning.proof_audit import _TOOL_BY_CERT

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"


# ---------------------------------------------------------------------------
# 1. All 23/23 Lean-4 Kernel-Verified Theorem Families
# ---------------------------------------------------------------------------


class TestComplete23LeanTheorems:
    """Verify all 23 core registered Lean 4 (v4.8.0) / Mathlib theorem families & edge cases."""

    def test_registry_has_all_23_theorem_families(self) -> None:
        assert len(dm.THEOREM_REGISTRY) >= 23
        expected = {
            "certification_samples",
            "cohort_classification_cost",
            "separability_ceiling",
            "correlated_portfolio_bounds",
            "variational_goodhart_bounds",
            "active_design_optimality",
            "distribution_shift_barriers",
            "spherical_epitope_separation",
            "equilibrium_hopfield_barrier",
            "kinetic_proofreading_barriers",
            "nonequilibrium_nonlinear_response",
            "jarzynski_fep_barriers",
            "feynman_kac_smc_barriers",
            "wyman_ph_switch_barriers",
            "preorganization_binding_barriers",
            "allosteric_coupling_barriers",
            "epistasis_fourier_barriers",
            "drug_resistance_barriers",
            "discrete_tur_barriers",
            "conformal_shift_barriers",
            "consensus_scoring_barriers",
            "reliability_attenuation_barriers",
            "pareto_procrustes_geometry",
        }
        assert expected.issubset(set(dm.THEOREM_REGISTRY.keys()))

    def test_wyman_ph_switch_impossibility_and_optimality(self) -> None:
        # 1 site across pH 7.4 -> 6.0 (Delta pH = 1.4, r = 25.12): at 50% retention, S_max ~ 13.06
        cert_ok = dm.certify_wyman_ph_switch(
            ph_high=7.4,
            ph_low=6.0,
            n_ionizable_sites=1,
            delta_pka=2.0,
            min_neutral_retention=0.5,
            target_switch_ratio=5.0,
        )
        assert cert_ok.verdict == "certified"
        assert cert_ok.lean_module == "Formal/Biophysics/WymanLinkage.lean"

        # Requesting 100x switch from 1 site across Delta pH=1.4 is thermodynamically IMPOSSIBLE!
        cert_imp = dm.certify_wyman_ph_switch(
            ph_high=7.4,
            ph_low=6.0,
            n_ionizable_sites=1,
            delta_pka=2.0,
            min_neutral_retention=0.5,
            target_switch_ratio=100.0,
        )
        assert cert_imp.verdict == "impossible"
        assert cert_imp.metrics["min_sites_for_target"] == 2

        with pytest.raises(ValueError):
            dm.certify_wyman_ph_switch(ph_high=6.0, ph_low=7.4)

    def test_preorganization_identity_rigidification_and_cs_if(self) -> None:
        e0 = [0.0, 2.0, 4.0]
        v_int = [-5.0, -1.0, 0.0]
        cert = dm.certify_preorganization(
            e0,
            v_int,
            beta=1.0,
            rigidify_subset=[0],
            cs_if_rates=(2, 3, 1, 4, 2),
        )
        assert cert.metrics["identity_residual"] == pytest.approx(0.0, abs=1e-9)
        assert cert.metrics["rigidification_beneficial"] is True
        assert cert.exact_rational == "4/3"

        # High reorganization penalty refused when exceeding cap
        cert_high = dm.certify_preorganization([0.0, 5.0], [0.0, -12.0], max_reorg_penalty=1.0)
        assert cert_high.verdict == "refused"

    def test_allosteric_coupling_ceilings_and_negative_cooperativity(self) -> None:
        cert = dm.certify_allosteric_coupling(
            n_sites=4,
            mwc_c=Fraction(1, 100),
            mwc_L=Fraction(100),
            ligand_x=Fraction(2),
            eam_gamma=Fraction(16),
            cascade_couplings_kbt=[4.0, 4.0],
        )
        assert cert.verdict == "certified"
        assert cert.metrics["eam_link_shift_ceiling"] == pytest.approx(0.6, abs=1e-6)

        # Negative cooperativity (Hill < 1) impossible in MWC
        cert_neg = dm.certify_allosteric_coupling(n_sites=4, mwc_c=0.01, target_hill_slope=0.8)
        assert cert_neg.verdict == "impossible"

        # Exceeding MWC Hill ceiling impossible
        cert_over = dm.certify_allosteric_coupling(n_sites=2, mwc_c=0.25, target_hill_slope=1.9)
        assert cert_over.verdict == "impossible"

    def test_walsh_hadamard_epistasis_additive_vs_sign_epistatic(self) -> None:
        # Purely additive 2-locus landscape: f00=0, f10=2, f01=3, f11=5
        c_add = dm.certify_epistasis([0, 2, 3, 5])
        assert c_add.verdict == "certified"
        assert c_add.exact_rational == "0/1"
        assert c_add.metrics["has_sign_epistasis"] is False

        # Reciprocal sign epistasis (double mutant collapses below singles!): f00=0, f10=2, f01=3, f11=-2
        c_epi = dm.certify_epistasis([0, 2, 3, -2], max_epistatic_fraction=0.20)
        assert c_epi.verdict == "refused"
        assert c_epi.metrics["has_sign_epistasis"] is True
        assert c_epi.metrics["wt_additive_extrapolation_mse"] > 0.0

        with pytest.raises(ValueError):
            dm.certify_epistasis([1.0, 2.0, 3.0])  # not power of 2

    def test_drug_resistance_broad_spectrum_cross_resistance_and_window(self) -> None:
        # Broad-spectrum minimax fails if one serotype/isoform collapses
        cert_fail = dm.certify_drug_resistance(
            variant_scores=[0.85, 0.80, 0.78, 0.05],
            minimax_beta=4.0,
            min_breadth_floor=0.50,
            n_pop=10_000,
            n_drugs=2,
            mutation_rate=Fraction(1, 1000),
            cross_resistance_rho=Fraction(1, 10),
        )
        assert cert_fail.verdict == "refused"
        assert cert_fail.metrics["worst_variant_index"] == 3
        assert cert_fail.metrics["cross_resistance_amplification"] > 50.0

        # Therapeutic window impossibility
        cert_win = dm.certify_drug_resistance(
            hill_eff=1.0,
            hill_tox=1.0,
            eps_eff=0.10,
            delta_tox=0.10,
            observed_selectivity_ratio=10.0,
        )
        assert cert_win.verdict == "impossible"
        assert cert_win.metrics["min_selectivity_ratio"] == pytest.approx(81.0, abs=1e-4)

    def test_discrete_tur_tight_ft_bound(self) -> None:
        c_ok = dm.certify_discrete_tur(2.0, observed_snr_sq=0.5, n_orthogonal_currents=3)
        assert c_ok.verdict == "certified"
        assert c_ok.exact_rational == "1/2"

        c_imp = dm.certify_discrete_tur(1.0, observed_snr_sq=100.0)
        assert c_imp.verdict == "impossible"

    def test_conformal_shift_kish_ess_triviality_collapse(self) -> None:
        # Extreme covariate shift: 1 weight dominates -> Kish ESS < 1/alpha -> impossible triviality collapse!
        c_col = dm.certify_conformal_shift(
            [Fraction(90, 100), Fraction(5, 100), Fraction(5, 100)],
            scores=[1, 2, 3],
            alpha=Fraction(1, 10),
        )
        assert c_col.verdict == "impossible"
        assert c_col.metrics["trivial_mass_lower_bound"] > 0.0

        # Well-conditioned uniform calibration (n=150 > 1/alpha^2=100)
        c_ok = dm.certify_conformal_shift([1] * 150, alpha=Fraction(1, 10))
        assert c_ok.verdict == "certified"

    def test_consensus_scoring_chernoff_and_prior_shift(self) -> None:
        c_agree = dm.certify_consensus_scoring([0.82, 0.85], source_prior=0.50, target_prior=0.05)
        assert c_agree.verdict == "certified"
        assert c_agree.metrics["prior_recalibrated_log_pool"] < c_agree.metrics["p_log_odds_pool"]

        c_conflict = dm.certify_consensus_scoring([0.99, 0.01], max_chernoff_disagreement=0.20)
        assert c_conflict.verdict == "refused"
        assert c_conflict.metrics["chernoff_disagreement"] > 0.20

    def test_reliability_attenuation_and_ville_evalue(self) -> None:
        # ICC=0.09 (exact ../medicine Boltz-2 measured ICC!) requires k=91 replicates for 0.90 reliability!
        c_under = dm.certify_reliability_and_evalue(
            single_draw_icc=Fraction(9, 100),
            target_reliability=Fraction(9, 10),
            observed_replicates=5,
        )
        assert c_under.verdict == "refused"
        assert c_under.metrics["min_replicates_k"] == 91

        # Default (arbitrary dependence) averages dependent e-values safely rather than multiplying
        c_ev_safe = dm.certify_reliability_and_evalue(
            e_values=[2.0, 3.0, 4.0], alpha=Fraction(1, 20), n_peeks=3
        )
        assert c_ev_safe.metrics["anytime_valid_reject"] is False
        assert c_ev_safe.metrics["max_e_process"] == pytest.approx(3.0)

        # Conditional martingale increments crossing 1/0.05 = 20 when explicitly attested
        c_ev = dm.certify_reliability_and_evalue(
            e_values=[2.0, 3.0, 4.0],
            e_values_are_conditional_increments=True,
            alpha=Fraction(1, 20),
            n_peeks=3,
        )
        assert c_ev.verdict == "certified"
        assert c_ev.metrics["anytime_valid_reject"] is True
        assert c_ev.metrics["max_e_process"] == pytest.approx(24.0)

    def test_pareto_nonconvex_blindness_and_procrustes_chirality(self) -> None:
        # (0, 1), (0.6, 0.6), (1, 0): middle point sits above chord (t=0.6 > 0.5) -> blind to linear weights!
        c_nc = dm.certify_pareto_and_procrustes(
            pareto_front_2d=[(0, 1), (Fraction(3, 5), Fraction(3, 5)), (1, 0)],
            reference_point_2d=(2, 2),
        )
        assert c_nc.verdict == "warning"
        assert c_nc.metrics["n_linearly_unreachable"] == 1
        assert c_nc.metrics["chebychev_recovery_weights_example"] is not None

        # Impossible dRMSD > sqrt(2) * RMSD
        c_imp = dm.certify_pareto_and_procrustes(observed_drmsd_A=5.0, observed_rmsd_A=1.0)
        assert c_imp.verdict == "impossible"

        # Chiral mirror blindness: dRMSD ~ 0 while SO(3)-RMSD = 3.0 A
        c_chiral = dm.certify_pareto_and_procrustes(observed_drmsd_A=0.01, observed_rmsd_A=3.0)
        assert c_chiral.verdict == "warning"
        assert c_chiral.metrics["chiral_mirror_blindness_warning"] is True


# ---------------------------------------------------------------------------
# 2. Phase 1 Symphony Bugfixes & ../medicine Structural Unblockers
# ---------------------------------------------------------------------------


class TestPhase1SymphonyFixesAndMedicineUnblockers:
    def test_design_doctor_check_stability_and_fold_collapse_guard(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        doc = dm.DesignDoctor(check_stability=True)
        rep = doc.diagnose(ubq)
        stab_gate = next(g for g in rep.gates if g.name == "monomer_energy_per_res")
        # Previously broken ("stable" != "stable_folded") always returned "fail"!
        assert rep.stability_report is not None
        expected_status = (
            "pass"
            if rep.stability_report.verdict == "stable_folded"
            else ("warn" if rep.stability_report.verdict == "marginal_stability" else "fail")
        )
        assert stab_gate.status == expected_status

        # Collapsed single-sequence chain pLDDT (0-1 scale like Boltz-2: 0.52) MUST trigger fold-collapse fail!
        collapsed_plddt = np.full(ubq.n_residues, 0.52, dtype=np.float64)
        rep_col = doc.diagnose(ubq, plddt=collapsed_plddt)
        assert any(
            g.name == "chain_fold_integrity_plddt" and g.status == "fail" for g in rep_col.gates
        )
        assert any("FOLD-COLLAPSE GUARDRAIL" in w for w in rep_col.warnings)

    def test_check_monomer_collapse_normalizes_boltz_0_to_1_plddt(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        chain_i = ptc.extract_chains(["I"], no_opt_h=True)
        # Boltz-2 outputs pLDDT in [0, 1] (0.94 -> 94.0); previously compared 0.94 >= 75.0 -> FALSE!
        pc_unbound = dm.PredictedComplex(
            pose=chain_i,
            plddt=np.full(chain_i.n_residues, 0.94, dtype=np.float64),
            pae=None,
            source="boltz2_test",
        )
        rep = dm.check_monomer_collapse(ptc, binder_chains="I", unbound_prediction=pc_unbound)
        assert rep.unbound_mean_plddt == pytest.approx(94.0, abs=0.1)
        assert rep.verdict == "folds_autonomously"

    def test_repair_spec_three_tier_precedence_and_ubiquitin_attractor_warning(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        # Audit flags 65..85 aa overlapping 73..76 aa ubiquitin attractor; 50..64 aa does not
        aud_bad = dm.audit_design_spec(
            ptc, required_epitope=["E:60", "E:61"], binder_length_range=(65, 85)
        )
        assert any(c.kind == "generative_attractor_overlap" for c in aud_bad.conflicts)
        aud_ok = dm.audit_design_spec(
            ptc, required_epitope=["E:60", "E:61"], binder_length_range=(50, 64)
        )
        assert not any(c.kind == "generative_attractor_overlap" for c in aud_ok.conflicts)

        # True 3-tier precedence: hard_forbidden > required > soft forbidden_patches
        # E:192 is hard_forbidden (must stay & drop required E:192), E:60 is required & ALSO soft forbidden
        # -> with reconcile_soft_forbidden=True, E:60 STAYS required and is dropped from soft forbidden!
        rep = dm.repair_design_spec(
            ptc,
            required_epitope=["E:192", "E:60", "E:61"],
            forbidden_patches=["E:60"],
            hard_forbidden=["E:192"],
            min_sep_A=8.0,
            reconcile_soft_forbidden=True,
        )
        assert "E:192" in rep.spec.hard_forbidden
        assert "E:192" not in rep.spec.required_epitope
        assert "E:60" in rep.spec.required_epitope
        assert "E:60" not in rep.spec.forbidden_patches
        assert any(c.change_kind == "dropped_soft_forbidden_conflict" for c in rep.changelog)
        assert rep.satisfiable is True

    def test_fibonacci_epitope_reachability_sensitivity_and_chain_reconciliation(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        chain_e = ptc.extract_chains(["E"], no_opt_h=True)

        # 6 A Fibonacci-sphere reachability on exposed vs glycan-occluded residues
        e_asns = [r.pdb_label for r in chain_e.residues if r.aa1 == "N"]
        reach = dm.check_epitope_reachability(
            chain_e,
            required_epitope=["E:60", "E:61"],
            explicit_glycan_sites=[e_asns[0]] if e_asns else (),
            n_directions=32,
        )
        assert reach.verdict in ("feasible", "partially_occluded", "infeasible")
        assert reach.n_required == 2
        assert len(reach.per_residue) == 2

        # Multi-radius glycan sensitivity sweep
        sens = dm.sweep_glycan_cone_sensitivity(
            ptc,
            target_chains=["E"],
            binder_chains=["I"],
            core_radii_A=(5.0, 7.0, 10.0),
            explicit_sites=["E:192"],
        )
        assert sens.radii_A == (5.0, 7.0, 10.0)
        assert sens.robust_clashing is True

        # Sequence-aligned chain reconciliation (target chain E vs full complex 2ptc)
        rec = dm.reconcile_chain_residue_numbering(
            chain_e,
            ptc,
            ref_chain="E",
            query_chain="E",
            labels_to_map=["E:60", "E:192"],
        )
        assert rec.alignment_identity == pytest.approx(1.0)
        assert rec.remapped_labels == ("E:60", "E:192")
        assert rec.unmapped_labels == ()


# ---------------------------------------------------------------------------
# 3. Phase 3 Native Certificate Wirings & Anytime-Valid Monitor
# ---------------------------------------------------------------------------


class TestPhase3NativeCertificateWirings:
    def test_consensus_and_prefilter_nan_guards_and_certificates(self) -> None:
        # Consensus NaN rejection
        with pytest.raises(ValueError, match="finite"):
            dm.aggregate_predictor_consensus({"boltz": float("nan"), "chai": 0.8})

        # Calibrated consensus attaches Lean-4 Consensus.lean certificate
        rng = np.random.default_rng(7)
        s_pos = rng.normal(0.8, 0.08, 30)
        s_neg = rng.normal(0.2, 0.08, 30)
        cal_a = dm.fit_score_calibrator(
            np.concatenate([s_pos, s_neg]), np.array([1] * 30 + [0] * 30)
        )
        cal_b = dm.fit_score_calibrator(
            np.concatenate([s_pos, s_neg]), np.array([1] * 30 + [0] * 30)
        )
        crep = dm.aggregate_predictor_consensus(
            {"boltz": 0.82, "af3": 0.80},
            calibrators={"boltz": cal_a, "af3": cal_b},
            predictor_families={"boltz": "boltz", "af3": "alphafold3"},
        )
        assert crep.consensus_certificate is not None
        assert crep.consensus_certificate.theorem_id == "consensus_scoring_barriers"

        # PrefilterLadder WCP importance weights + ConformalShift.lean certificate + NaN rejection
        ladder = dm.PrefilterLadder(
            [dm.PrefilterTier("score", lambda x: float(x), higher_is_better=True)]
        )
        pos = [0.7 + 0.01 * i for i in range(25)]
        neg = [0.2 + 0.01 * i for i in range(25)]
        cal_rep = ladder.calibrate(pos, neg, min_recall=0.90, importance_weights=[1.0] * 25)
        assert cal_rep.conformal_shift_certificate is not None
        assert cal_rep.conformal_shift_certificate.theorem_id == "conformal_shift_barriers"

        with pytest.raises(ValueError, match="non-finite"):
            ladder.calibrate([float("nan"), 0.8], [0.2, 0.3], min_recall=0.90)

    def test_anytime_sequential_monitor_and_reproducibility_cert(self) -> None:
        mon = dm.AnytimeSequentialMonitor(name="cohort_yield", alpha=0.05)
        # Cohort 1: 0/12 (does not reject H0: p <= 0.02)
        st1 = mon.update_binomial_cohort(0, 12, null_rate=0.02, alt_rate=0.15)
        assert st1.rejected_null is False
        # Subsequent enriched cohorts cross Ville threshold 1/0.05 = 20 safely under unlimited peeking!
        st2 = mon.update_binomial_cohort(5, 12, null_rate=0.02, alt_rate=0.15)
        assert st2.rejected_null is True
        assert st2.anytime_p_value <= 0.05
        assert st2.certificate.theorem_id == "reliability_attenuation_barriers"

        # Sub-Gaussian draw monitor
        mon_g = dm.AnytimeSequentialMonitor(name="candidate_r02", alpha=0.05)
        st_g = mon_g.update_subgaussian_draws(
            [0.76, 0.77, 0.75, 0.78, 0.76, 0.77], null_threshold=0.70, sigma=0.04, alt_margin=0.06
        )
        assert st_g.rejected_null is True

        # check_reproducibility attaches reliability_certificate
        rng = np.random.default_rng(11)
        det = dm.check_reproducibility(
            lambda x: float(x + rng.normal(0.0, 0.05)), [0.2, 0.5, 0.8], n_repeats=4
        )
        assert det.reliability_certificate is not None
        assert det.reliability_certificate.theorem_id == "reliability_attenuation_barriers"

    def test_landscape_stability_and_campaign_certificates(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        ph_rep = dm.analyze_ph_switch(ptc, "E_I", ph_high=7.4, ph_low=5.5)
        assert ph_rep.wyman_certificate is not None
        assert ph_rep.wyman_certificate.theorem_id == "wyman_ph_switch_barriers"

        chain_i = ptc.extract_chains(["I"], no_opt_h=True)
        bvu = dm.analyze_bound_vs_unbound(ptc, chain_i, binder_chains="I")
        assert bvu.preorganization_certificate is not None
        assert bvu.preorganization_certificate.theorem_id == "preorganization_binding_barriers"


# ---------------------------------------------------------------------------
# 4. Proof-Carrying Causal Autopilot v2 & Machine-Checked Tool-Schema Parity
# ---------------------------------------------------------------------------


class TestCausalAutopilotAndToolSchemaParity:
    def test_proof_carrying_audit_three_causal_strata_and_do_not_do_vetoes(self) -> None:
        # 1. Measurement invalidity: collapsed target fold + under-replicated ICC + raw clash
        rep_meas = dm.proof_carrying_audit(
            target_mean_plddt=0.549,
            single_draw_icc=0.09,
            observed_replicates=5,
            geometry_source="raw",
            raw_clashscore=28.0,
        )
        assert rep_meas.verdict == "refused"
        assert rep_meas.causal_stratum == "measurement_invalidity"
        assert len(rep_meas.do_not_do) >= 2
        assert any("collapsed target fold" in v for v in rep_meas.do_not_do)

        # 2. Mathematical impossibility: impossible Wyman switch + sign epistasis
        rep_imp = dm.proof_carrying_audit(
            wyman_ph_high=7.4,
            wyman_ph_low=6.0,
            wyman_n_sites=1,
            wyman_target_switch=100.0,
            epistasis_fitness_values=[0.0, 2.0, 3.0, -2.0],
        )
        assert rep_imp.verdict == "impossible"
        assert rep_imp.causal_stratum == "mathematical_impossibility"
        assert "wyman_ph_switch" in rep_imp.certificates
        assert "epistasis" in rep_imp.certificates

        # 3. Clean certified state -> ready_to_advance
        rep_ok = dm.proof_carrying_audit(
            target_mean_plddt=88.0,
            wyman_ph_high=7.4,
            wyman_ph_low=6.0,
            wyman_n_sites=2,
            wyman_target_switch=10.0,
            epistasis_fitness_values=[0.0, 2.0, 3.0, 5.0],
            consensus_member_probs=[0.84, 0.86],
            conformal_weights=[1.0] * 120,
            conformal_alpha=0.10,
        )
        assert rep_ok.certified is True
        assert rep_ok.causal_stratum == "ready_to_advance"
        assert rep_ok.do_not_do == ()

    def test_machine_checked_tool_schema_parity_across_entire_platform(self) -> None:
        """EVERY recommended tool in proof_audit, decision, and toolbox MUST exist in AgentToolbox!"""
        tb = AgentToolbox(AgentWorkspace())
        valid_tools = set(tb.tool_names)
        mcp_schemas = {t["name"]: t["inputSchema"] for t in tb.mcp_tools()}
        assert len(valid_tools) >= 64

        # 1. Every entry in proof_audit._TOOL_BY_CERT exists in AgentToolbox
        assert len(_TOOL_BY_CERT) >= 10
        for cert_key, tool_name in _TOOL_BY_CERT.items():
            assert tool_name in valid_tools, (
                f"_TOOL_BY_CERT[{cert_key!r}] -> {tool_name!r} missing from AgentToolbox!"
            )

        # 2. Every next_suggested_tools string in toolbox.py exists in AgentToolbox
        tb_src = (pathlib.Path(__file__).parents[1] / "src/demotic/agent/toolbox.py").read_text(
            encoding="utf-8"
        )
        n_suggested_checked = 0
        for m in re.finditer(r"next_suggested_tools\s*=\s*\(([^)]*)\)", tb_src, re.S):
            for tname in re.findall(r"\"([a-z0-9_]+)\"", m.group(1)):
                n_suggested_checked += 1
                assert tname in valid_tools, (
                    f"Invalid next_suggested_tools entry {tname!r} in toolbox.py!"
                )
        assert n_suggested_checked >= 50

        # 3. Every CampaignDecisionReport.next_tool_call tool exists AND every emitted argument is a valid schema property!
        states = [
            dm.CampaignDecisionState(spec_satisfiable=False),
            dm.CampaignDecisionState(
                n_confirmed_pass=3, n_cross_family_verified=3, confirmed_hit_probs=(0.7, 0.7, 0.7)
            ),
            dm.CampaignDecisionState(n_under_measured_pass_or_near=4, remaining_budget_usd=500.0),
            dm.CampaignDecisionState(n_repairable_packing_or_dev=3, remaining_budget_usd=500.0),
            dm.CampaignDecisionState(
                n_designs_evaluated=24, n_confirmed_pass=1, remaining_budget_usd=500.0
            ),
            dm.CampaignDecisionState(consecutive_zero_yield_cohorts=3, remaining_budget_usd=500.0),
            dm.CampaignDecisionState(remaining_budget_usd=0.0),
        ]
        for st in states:
            dec = dm.recommend_campaign_action(st)
            tname = str(dec.next_tool_call["tool"])
            assert tname in valid_tools
            args = dec.next_tool_call.get("arguments", {})
            assert isinstance(args, dict)
            allowed_props = set(mcp_schemas[tname].get("properties", {}).keys())
            for arg_k in args:
                assert arg_k in allowed_props, (
                    f"decision.py emitted unknown arg {arg_k!r} for tool {tname!r}!"
                )

    def test_new_mcp_tools_end_to_end(self) -> None:
        ws = AgentWorkspace(default_device="cpu")
        tb = AgentToolbox(ws)
        tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})

        r_reach = tb.call(
            "check_epitope_reachability",
            {"pose_id": "ptc", "required_epitope": ["E:60", "E:61"], "n_directions": 32},
        )
        assert r_reach.ok is True
        assert r_reach.data["n_required"] == 2

        r_rec = tb.call(
            "reconcile_chain_numbering",
            {
                "reference_pose_id": "ptc",
                "query_pose_id": "ptc",
                "ref_chain": "E",
                "query_chain": "E",
                "labels_to_map": ["E:60"],
            },
        )
        assert r_rec.ok is True
        assert r_rec.data["remapped_labels"] == ["E:60"]

        r_any = tb.call(
            "certify_anytime_sequential",
            {
                "cohort_pass_counts": [[0, 12], [5, 12]],
                "single_draw_icc": 0.09,
                "observed_replicates": 5,
            },
        )
        assert r_any.ok is True
        assert r_any.data["anytime_status"]["rejected_null"] is True
        assert r_any.data["reliability_certificate"]["verdict"] == "refused"

        r_epi = tb.call(
            "certify_epistasis_and_resistance",
            {
                "epistasis_fitness_values": [0.0, 2.0, 3.0, -2.0],
                "variant_scores": [0.8, 0.7, 0.1],
                "min_breadth_floor": 0.5,
            },
        )
        assert r_epi.ok is True
        assert r_epi.data["epistasis_certificate"]["verdict"] == "refused"
        assert r_epi.data["resistance_certificate"]["verdict"] == "refused"

        r_gly = tb.call(
            "check_glycan_shield",
            {
                "pose_id": "ptc",
                "target_chains": ["E"],
                "binder_chains": ["I"],
                "explicit_sites": ["E:192"],
                "sweep_radii_A": [5.0, 7.0, 10.0],
            },
        )
        assert r_gly.ok is True
        assert r_gly.data["sensitivity_sweep"]["robust_clashing"] is True
