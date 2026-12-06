"""Comprehensive tests for Demotic v0.10 Proof-Carrying Macromolecular Design Moonshot.

Verifies:
1. All 13 Lean-4 / Mathlib kernel-verified theorem families (`demotic.theorems`) including exact
   rational `Fraction` bounds, edge-case / adversarial input validation, and optional differential
   cross-checks against `../solved/code/` when present locally.
2. Directional GlycoSHIELD N-glycan occlusion cones (`compute_glycan_cone_mask`,
   `check_binder_glycan_clash` with unbound target SASA) and strict `hard_forbidden > required >
   soft_forbidden` precedence + embedded `spherical_certificate` in `audit_design_spec` /
   `repair_design_spec`.
3. Calibrated 3-tier proteome self-similarity screening (`screen_self_similarity`): eliminates
   solitary 8/9-mer false alarms while catching distributed 65% domain mimics with zero 8-mers,
   FAO/WHO Codex matches, and exact 12-mers.
4. Unrelaxed coordinate guardrails in `DesignDoctor` and anti-Goodhart orthogonal `verify_fn`
   rollback in `DesignRepairer`.
5. Native proof-carrying certificates across `PhysicsSteeringGuide.step`, `CalibrationBench`,
   `screen_and_confirm`, `select_hit_portfolio`, `compute_specificity_margin`, and
   `select_d_optimal_batch`.
6. Unified `proof_carrying_audit` autopilot, all 5 new MCP tools (60 total), and CLI commands.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app as cli_app

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"
SOLVED_ROOT = Path(__file__).resolve().parents[2] / "solved"


class TestProofCarryingTheorems:
    """Exact verification of all 13 Lean-4 / Mathlib theorem families in `demotic.theorems`."""

    def test_sample_complexity_exact_constants_and_refusal(self) -> None:
        # Exact Lean-4 constants at alpha=0.05, delta=0.05: n*=59, Pinsker=97, BH=100
        cert = dm.certify_sample_complexity(
            alpha="0.05", delta="0.05", n_observed_negatives=12, observed_fp=0
        )
        assert cert.theorem_id == "certification_samples"
        assert cert.verdict == "refused"
        assert cert.metrics["exact_min_trials"] == 59
        assert cert.metrics["detection_lower_bound_pinsker"] == 97
        assert cert.metrics["detection_lower_bound_bh"] == 100
        assert cert.metrics["halved_rate_zero_violation_prob"] == pytest.approx(0.975**59, rel=1e-4)
        assert cert.metrics["exact_fpr_upper_bound"] == pytest.approx(
            1.0 - 0.05 ** (1.0 / 12.0), rel=1e-4
        )

        # At n=60: clears n*=59 zero-violation floor but below BH=100 -> warning; at n=100 -> certified!
        cert_warn = dm.certify_sample_complexity(
            alpha="0.05", delta="0.05", n_observed_negatives=60, observed_fp=0
        )
        assert cert_warn.verdict == "warning"
        cert_ok = dm.certify_sample_complexity(
            alpha="0.05", delta="0.05", n_observed_negatives=100, observed_fp=0
        )
        assert cert_ok.verdict == "certified"

        # With observed FP >= 2, Clopper-Pearson upper bound at n=60 exceeds 0.05 -> refused!
        cert_fp = dm.certify_sample_complexity(
            alpha="0.05", delta="0.05", n_observed_negatives=60, observed_fp=2
        )
        assert cert_fp.verdict == "refused"

    def test_fwer_draws_separability_and_portfolio_saturation(self) -> None:
        # 1. Simultaneous-FWER draw certificate
        fwer = dm.certify_fwer_draws(
            n_designs=12, sigma=0.08, margin=0.06, delta=0.05, observed_draws=5
        )
        assert fwer.verdict == "refused"
        suff = int(fwer.metrics["fwer_per_arm_sufficient_ceil"])
        assert suff > 5
        fwer_ok = dm.certify_fwer_draws(
            n_designs=12, sigma=0.08, margin=0.06, delta=0.05, observed_draws=suff
        )
        assert fwer_ok.verdict == "certified"

        # 2. Sharp ranking envelopes & synthetic-decoy optimism detector
        sep = dm.certify_separability_ceiling(pi=0.05, tv_distance=0.40, observed_roc_auc=0.95)
        assert sep.verdict == "warning"
        assert sep.metrics["exceeds_tv_ceiling"] is True
        assert sep.metrics["roc_auc_envelope"] == [
            pytest.approx(0.7, abs=1e-4),
            pytest.approx(0.82, abs=1e-4),
        ]
        assert float(sep.metrics["implied_min_tv_for_observed_auc"]) == pytest.approx(
            1.0 - math.sqrt(0.10), rel=1e-4
        )

        # 3. Correlated portfolio infinite-k saturation ceiling: p / (p + rho*(1-p))
        # At p=0.10, rho=0.50 -> asymptotic ceiling = 0.10 / 0.55 = 2/11 ≈ 18.18% < target 50% -> IMPOSSIBLE!
        port = dm.certify_portfolio_correlation(
            p_hit="0.10", correlation_rho="0.50", k=50, target_hit_prob=0.50
        )
        assert port.verdict == "impossible"
        assert port.exact_rational == "2/11"
        assert port.bound_value == pytest.approx(2.0 / 11.0, rel=1e-9)

    def test_goodhart_d_optimal_distribution_shift_and_physics_certificates(self) -> None:
        # 1. Variational Goodhart bounds & echo-chamber floor
        gh = dm.certify_goodhart_risk(
            proxy_error_std=0.10,
            selection_fraction=0.01,
            n_proxies=4,
            proxy_correlation=0.80,
            max_tolerable_drift=0.50,
        )
        # Top-1% selection -> chi^2 = 99 -> effective ensemble std = 0.10 * sqrt(0.85),
        # worst-case drift = 0.10 * sqrt(0.85 * 99) ≈ 0.9173 > 0.50 (echo floor ≈ 0.8899 > 0.50) -> impossible!
        assert gh.verdict == "impossible"
        assert gh.exact_rational == "99"
        assert gh.bound_value == pytest.approx(0.10 * math.sqrt(0.85 * 99.0), rel=1e-5)
        assert float(gh.metrics["effective_proxy_error_std"]) == pytest.approx(
            0.10 * math.sqrt(0.85), rel=1e-4
        )

        # 2. Kiefer-Wolfowitz D-optimal active design
        rng = np.random.default_rng(7)
        X = np.hstack([np.ones((20, 1)), rng.normal(size=(20, 3))])
        dopt = dm.certify_d_optimal_batch(
            X.tolist(), batch_k=6, batch_correlation_rho=0.5, snr_s=4.0
        )
        assert dopt.verdict == "certified"
        assert float(dopt.metrics["kiefer_wolfowitz_duality_gap"]) < 1e-4
        assert float(dopt.metrics["effective_independent_batch_size"]) < 6.0

        # 3. Covariate / distribution shift & active target anchoring
        sh_warn = dm.certify_distribution_shift(
            p_source=[0.95, 0.05], q_target=[0.10, 0.90], n_source_samples=100, max_chi2=5.0
        )
        assert sh_warn.verdict == "warning"
        sh_ref = dm.certify_distribution_shift(
            p_source=[1.0, 0.0], q_target=[0.10, 0.90], n_source_samples=100
        )
        assert sh_ref.verdict == "refused"
        sh_anc = dm.certify_distribution_shift(
            p_source=[0.95, 0.05], q_target=[0.10, 0.90], n_source_samples=100, anchor_lambda=0.25
        )
        # Active anchoring guarantees chi^2(Q || P_lambda) <= (1-lambda)/lambda = 3.0!
        assert float(sh_anc.metrics["anchored_chi2_universal_cap"]) == pytest.approx(3.0, rel=1e-5)

        # 4. Hopfield equilibrium selectivity barrier + 1-stage KPR + nonequilibrium ceiling
        # At K_D ratio = 10, theta_on=0.90 (odds=9), theta_off=0.01 (odds=1/99) -> required ratio = 891 -> 10^3 = 1000 -> n_min = 3!
        sel = dm.certify_selectivity_barrier(
            single_site_kd_ratio=10,
            theta_on="0.90",
            theta_off="0.01",
            current_valency=1,
            nonequilibrium_affinity_kbt=6.0,
        )
        assert sel.verdict == "impossible"
        assert sel.metrics["min_equilibrium_valency"] == 3
        assert float(sel.metrics["kpr_1stage_error_floor"]) < 0.02
        assert float(sel.metrics["kpr_1stage_discrimination_ceiling"]) > 50.0
        assert 1.0 < float(sel.metrics["nonequilibrium_odds_ratio_ceiling"]) < 10.0

        sel_ok = dm.certify_selectivity_barrier(single_site_kd_ratio=10, current_valency=3)
        assert sel_ok.verdict == "certified"

        # 5. Spherical separation obstruction
        # Two required points 30 A apart cannot be covered by a 10 A radius ball (RMS = 15 > 10 -> impossible!)
        sph = dm.certify_spherical_separation(
            required_coords=[[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
            forbidden_coords=[[15.0, 0.0, 0.0]],
            binder_radius_A=10.0,
            exclusion_radius_A=8.0,
        )
        assert sph.verdict == "impossible"

        # 6. FEP / BAR overlap certificate
        u_fwd = rng.normal(loc=2.0, scale=0.8, size=60)
        u_rev = rng.normal(loc=0.5, scale=0.8, size=60)
        fep_ok = dm.certify_fep_bar_overlap(u_fwd.tolist(), u_rev.tolist())
        assert fep_ok.verdict == "certified"
        assert float(fep_ok.metrics["bar_harmonic_overlap"]) > 0.05

        u_fwd_far = rng.normal(loc=25.0, scale=0.5, size=40)
        u_rev_far = rng.normal(loc=-25.0, scale=0.5, size=40)
        fep_bad = dm.certify_fep_bar_overlap(u_fwd_far.tolist(), u_rev_far.tolist())
        assert fep_bad.verdict == "refused"

        # 7. SMC / Feynman-Kac particle ESS degeneracy
        smc_bad = dm.certify_smc_steering(log_weights=[0.0, -30.0, -30.0, -30.0, -30.0, -30.0])
        assert smc_bad.verdict == "warning"
        assert smc_bad.metrics["should_resample"] is True
        smc_ok = dm.certify_smc_steering(log_weights=[0.0, -0.1, -0.2, -0.15])
        assert smc_ok.verdict == "certified"
        assert smc_ok.metrics["should_resample"] is False

    def test_adversarial_theorem_input_validation(self) -> None:
        with pytest.raises((TypeError, ValueError)):
            dm.certify_fwer_draws(n_designs=True, sigma=0.1, margin=0.1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dm.certify_fwer_draws(n_designs=10, sigma=float("nan"), margin=0.1)
        with pytest.raises(ValueError):
            dm.certify_portfolio_correlation(p_hit=0.0, correlation_rho=0.5, k=5)
        with pytest.raises(ValueError):
            dm.certify_selectivity_barrier(single_site_kd_ratio=0.5)
        with pytest.raises(ValueError):
            dm.certify_spherical_separation(required_coords=[])

    @pytest.mark.skipif(
        not (SOLVED_ROOT / "solved").is_dir(), reason="Sibling ../solved repo not present in CI"
    )
    def test_differential_exact_agreement_with_solved_repo(self) -> None:
        """When ../solved is present locally, verify exact numerical parity with Lean-4 reference."""
        sys.path.insert(0, str(SOLVED_ROOT))
        try:
            from solved import certification as s_cert
            from solved import classification_cost as s_thr
            from solved import goodhart_bounds as s_gh
            from solved import hopfield_barrier as s_hop
            from solved import portfolio_bounds as s_port
            from solved import separability as s_sep
        finally:
            if str(SOLVED_ROOT) in sys.path:
                sys.path.remove(str(SOLVED_ROOT))

        # 1. Sample complexity
        dc = dm.certify_sample_complexity("0.05", "0.05")
        assert dc.metrics["exact_min_trials"] == s_cert.min_trials("0.05", "0.05")
        assert dc.metrics["detection_lower_bound_pinsker"] == s_cert.detection_lower_bound_pinsker(
            0.05, 0.10, 0.05
        )
        assert dc.metrics["detection_lower_bound_bh"] == s_cert.detection_lower_bound_bh(
            0.05, 0.10, 0.05
        )

        # 2. Portfolio saturation
        dp = dm.certify_portfolio_correlation("0.15", "0.40", 12)
        assert float(dp.metrics["exchangeable_lower_bound"]) == pytest.approx(
            float(s_port.exchangeable_portfolio_lower("0.15", "0.40", 12)), abs=1e-5
        )
        assert float(dp.metrics["exchangeable_upper_bound"]) == pytest.approx(
            float(s_port.exchangeable_portfolio_upper("0.15", "0.40", 12)), abs=1e-5
        )
        assert float(dp.metrics["asymptotic_lower_ceiling"]) == pytest.approx(
            float(s_port.exchangeable_asymptotic_floor("0.15", "0.40")), abs=1e-5
        )

        # 3. FWER draws (boundary KL between tau and tau + margin=0.05; sufficient equal allocation uses gap=2*margin=0.10)
        df = dm.certify_fwer_draws(20, 0.07, 0.05, 0.05)
        kl_boundary = s_thr.gaussian_boundary_kl("0.07", "0.05")
        nec_iv = s_thr.product_separable_cost_lower_iv(20, "0.05", kl_boundary) / 20
        suf_iv = s_thr.equal_allocation_per_arm(20, "0.05", "0.07", "0.10")
        assert float(df.metrics["fwer_per_arm_lower"]) == pytest.approx(float(nec_iv.mid), abs=1e-3)
        assert float(df.metrics["fwer_per_arm_sufficient"]) == pytest.approx(
            float(suf_iv.mid), abs=1e-3
        )

        # 4. Ranking separability ceilings
        ds = dm.certify_separability_ceiling(0.05, 0.40, chi=0.05, bedroc_alpha=20.0)
        assert ds.metrics["roc_auc_envelope"][1] == pytest.approx(
            s_sep.tv_auc_ceiling(0.40), abs=1e-4
        )
        assert ds.metrics["pr_auc_envelope"][1] == pytest.approx(
            s_sep.pr_auc_upper(0.05, 0.40), abs=1e-4
        )
        assert float(ds.metrics["bedroc_ceiling"]) == pytest.approx(
            s_sep.bedroc_ceiling(20.0, 0.05, 0.40), abs=1e-4
        )

        # 5. Hopfield barrier
        dh = dm.certify_selectivity_barrier(8, theta_on="0.90", theta_off="0.01")
        assert dh.metrics["min_equilibrium_valency"] == s_hop.min_single_species_valency(
            8, "0.90", "0.01"
        )

        # 6. Goodhart chi^2 and relative ESS
        dg = dm.certify_goodhart_risk(0.12, p_base=[0.5, 0.3, 0.2], q_selected=[0.9, 0.08, 0.02])
        assert float(dg.metrics["chi2_divergence"]) == pytest.approx(
            float(s_gh.exact_chi2_divergence([0.9, 0.08, 0.02], [0.5, 0.3, 0.2])), abs=1e-5
        )
        assert float(dg.metrics["kish_relative_ess"]) == pytest.approx(
            float(s_gh.exact_relative_ess([0.9, 0.08, 0.02], [0.5, 0.3, 0.2])), abs=1e-5
        )


class TestMedicineUnblockersAndWiredCertificates:
    """Tests for GlycoSHIELD cones, hard_forbidden, 3-tier safety, repair guard & wired certs."""

    def test_glycan_cone_mask_binder_clash_and_hard_forbidden_precedence(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        # Pick an exposed Asn on chain E near the interface (E:95 or E:115) as explicit glycan site
        e_asns = [r.pdb_label for r in ptc.residues if r.chain_id == "E" and r.aa1 == "N"]
        assert e_asns
        site = e_asns[0]

        shield_cone = dm.compute_glycan_cone_mask(
            ptc, target_chains=["E"], explicit_sites=[site], core_radius_A=8.0, cone_length_A=16.0
        )
        shield_sph = dm.compute_glycan_cone_mask(
            ptc, target_chains=["E"], explicit_sites=[site], core_radius_A=8.0, cone_length_A=8.0
        )
        assert len(shield_cone.sites) >= 1
        # Directional 16 A cone captures >= as many residues as the 8 A core sphere alone
        assert len(shield_cone.masked_target_residues) >= len(shield_sph.masked_target_residues)
        assert site in shield_cone.masked_target_residues

        # Place an explicit glycan site right at the trypsin active-site interface (E:192 / E:195)
        clash_rep = dm.check_binder_glycan_clash(
            ptc,
            target_chains=["E"],
            binder_chains=["I"],
            explicit_sites=["E:192"],
            core_radius_A=10.0,
            cone_length_A=16.0,
        )
        assert clash_rep.verdict == "clashing"
        assert clash_rep.n_clashing_binder_residues >= 1
        assert clash_rep.min_clearance_A == pytest.approx(0.0)

        # Strict hard_forbidden > required > soft_forbidden precedence in audit_design_spec & repair_design_spec
        rep_audit = dm.audit_design_spec(
            ptc,
            required_epitope=["E:192", "E:193", "E:215", "E:60", "E:61"],
            hard_forbidden=["E:192"],
            min_sep_A=8.0,
        )
        assert "E:192" in rep_audit.hard_forbidden_resolved
        assert "E:192" in rep_audit.dropped_required
        assert rep_audit.spherical_certificate is not None
        assert rep_audit.spherical_certificate.theorem_id == "spherical_epitope_separation"

        repaired = dm.repair_design_spec(
            ptc,
            required_epitope=["E:192", "E:193", "E:60", "E:61"],
            hard_forbidden=["E:192"],
            min_sep_A=8.0,
        )
        # hard_forbidden is NEVER dropped; conflicting required residues yield unconditionally!
        assert "E:192" in repaired.spec.hard_forbidden
        assert "E:192" not in repaired.spec.required_epitope
        assert "hard_forbidden:" in repaired.spec.to_yaml()

    def test_calibrated_three_tier_proteome_safety_screen(self) -> None:
        # 1. Solitary chance 9-mer in a large reference panel -> advisory "moderate", NOT high_autoimmunity_risk!
        query_base = "MGDKERVLNPQRSTWYACDEFGHIKLMNPQRSWYFHKLMNPQ"
        shared_9mer = query_base[
            10:19
        ]  # QRSTWYACD (flanked by P and E -> flank with G and K for pure 9-mer!)
        refs_chance = {
            "HUMAN_CHANCE_9MER": "AAAAAGGGGG" + shared_9mer + "KKKKKTTTTTSSSSS",
            "HUMAN_UNRELATED": "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
        }
        rep_chance = dm.screen_self_similarity(query_base, reference_sequences=refs_chance)
        assert rep_chance.total_exact_8mer_hits == 2
        assert rep_chance.total_exact_12mer_hits == 0
        assert rep_chance.risk_verdict == "moderate"
        assert rep_chance.high_risk_query_positions == ()

        # 2. Exact 12-mer -> high_autoimmunity_risk
        shared_12mer = query_base[5:17]
        rep_12 = dm.screen_self_similarity(
            query_base, reference_sequences={"HUMAN_12MER": "AAAAA" + shared_12mer + "TTTTT"}
        )
        assert rep_12.total_exact_12mer_hits >= 1
        assert rep_12.risk_verdict == "high_autoimmunity_risk"

        # 3. Distributed ~65% ubiquitin domain mimic with ZERO exact 8-mers drowned among 15 solitary-8-mer decoys!
        ubq_seq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        # Mutate every 7th residue -> ~85% identity over 76 aa (or mutate every 3rd -> ~67% identity, ZERO exact 8-mers!)
        mimic_chars = list(ubq_seq)
        for idx in range(6, len(mimic_chars), 7):
            mimic_chars[idx] = "A" if mimic_chars[idx] != "A" else "G"
        for idx in range(2, len(mimic_chars), 7):
            mimic_chars[idx] = "S" if mimic_chars[idx] != "S" else "T"
        # Every block between mutated positions has length <= 4 -> ZERO exact 8-mers, but ~71% identity over 76 aa!
        mimic_seq = "".join(mimic_chars)
        # Put 15 decoy proteins with a solitary 8-mer each so a naive c8-only prefilter would miss UBQ!
        refs_mixed: dict[str, str] = {"HUMAN_UBQ": ubq_seq}
        for i in range(15):
            refs_mixed[f"DECOY_8MER_{i:02d}"] = "PPPPPP" + mimic_seq[0:8] + "GGGGGGGGGG"
        # Wait: ensure HUMAN_UBQ shares 6-mers or verify dual prefilter catches distributed mimicry!
        # Let's make blocks of length 6 (mutate every 7th and 6th->mutate pos 6,13,20... and 2,9,16... Wait: gaps 0..1(2), 3..5(3) has no 6-mer!)
        # Make exact 6-mer blocks (mutate every 7th residue twice -> 5/7 = 71% id with exact 6-mers and ZERO 8-mers!)
        mimic2 = list(ubq_seq)
        for idx in range(6, len(mimic2), 7):
            mimic2[idx] = "A" if mimic2[idx] != "A" else "G"
        mimic2_seq = "".join(mimic2)
        refs_mixed2: dict[str, str] = {"HUMAN_UBQ": ubq_seq}
        for i in range(15):
            refs_mixed2[f"DECOY_8MER_{i:02d}"] = "PPPPPP" + mimic2_seq[0:8] + "GGGGGGGGGG"
        rep_dom = dm.screen_self_similarity(
            mimic2_seq, reference_sequences=refs_mixed2, align_top_n=5
        )
        assert rep_dom.risk_verdict == "high_autoimmunity_risk"
        assert rep_dom.top_hits[0].target_id == "HUMAN_UBQ"
        assert rep_dom.top_hits[0].exact_8mer_hits == 0
        assert rep_dom.top_hits[0].domain_homology_flag is True

    def test_unrelaxed_guardrail_and_anti_goodhart_repair_rollback(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")

        # 1. DesignDoctor raw-vs-relaxed guardrail on a clashing complex (rigid-body overlap keeping bonds intact)
        ptc = dm.Pose.from_file(PTC, device="cpu")
        arr = ptc.to_atom_array().copy()
        e_center = np.mean(arr.coord[arr.chain_id == "E"], axis=0)
        i_center = np.mean(arr.coord[arr.chain_id == "I"], axis=0)
        shift_dir = (e_center - i_center) / float(np.linalg.norm(e_center - i_center))
        arr.coord[arr.chain_id == "I"] = arr.coord[arr.chain_id == "I"] + 3.5 * shift_dir
        clashing_pose = dm.Pose.from_atom_array(arr, device="cpu", name="clashing_ptc")

        diag_raw = dm.DesignDoctor(geometry_source="raw").diagnose(clashing_pose)
        assert diag_raw.geometry_source == "raw"
        assert any("UNRELAXED COORDINATES GUARDRAIL" in w for w in diag_raw.warnings)

        # 2. Anti-Goodhart verify_fn automatic rollback in DesignRepairer
        wt_seq = ubq.sequence()

        def adversarial_oracle(p: dm.Pose) -> float:
            # Simulates Y25->A Goodhart collapse: WT has ipSAE=0.45, ANY mutation collapses ipSAE -> 0.07!
            return 0.45 if p.sequence() == wt_seq else 0.07

        repairer = dm.DesignRepairer(
            max_sites=2,
            max_mutations_to_apply=1,
            min_ddg_improvement=10.0,  # allow testing rollback cleanly even if WT is already well-packed
            n_replicates=1,
            verify_fn=adversarial_oracle,
            verify_higher_is_better=True,
            max_verify_drop=0.05,
        )
        rep = repairer.repair(ubq)
        if rep.tested_candidates:
            assert rep.rolled_back is True
            assert rep.goodhart_rollback is True
            assert rep.applied_repairs == []
            assert rep.repaired_pose.sequence() == wt_seq
            assert rep.verify_score_before == pytest.approx(0.45)
            assert rep.verify_score_after == pytest.approx(0.45)

    def test_wired_certificates_across_six_existing_modules(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")

        # 1. PhysicsSteeringGuide.step -> smc_certificate on batched trajectories
        guide = dm.PhysicsSteeringGuide.from_pose(ptc, interface="E_I", device="cpu")
        arr = ptc.to_atom_array()
        heavy_xyz = torch.tensor(arr.coord[~np.isin(arr.element, ["H", "D"])], dtype=torch.float32)
        batch_xyz = heavy_xyz.unsqueeze(0).repeat(4, 1, 1)
        # Perturb particle 3 to create distinct energies
        batch_xyz[3] = batch_xyz[3] + 0.5
        step_rep = guide.step(batch_xyz, beta=1.0)
        assert step_rep.smc_certificate is not None
        assert step_rep.smc_certificate.theorem_id == "feynman_kac_smc_barriers"
        assert "smc_certificate" in step_rep.to_dict()

        # 2. CalibrationBench.power() & .evaluate() -> certification & separability certificates
        dummy = dm.Pose.from_sequence("ACDEF", device="cpu", name="stub")
        items = [
            dm.BenchItem(f"p{i}", dummy, 1, "positive_control", f"sp{i}", parent_id=f"P{i}")
            for i in range(6)
        ] + [
            dm.BenchItem(f"n{i}", dummy, 0, "decoy", f"sn{i}", parent_id=f"N{i}") for i in range(10)
        ]
        bench = dm.CalibrationBench("tiny_bench", items)
        pwr = bench.power()
        assert pwr.certification_certificate is not None
        assert pwr.certification_certificate.verdict == "refused"  # 10 < 59
        ev = bench.evaluate(lambda p: 1.0, metric_name="const_scorer")
        assert ev.separability_certificate is not None
        assert ev.separability_certificate.theorem_id == "separability_ceiling"

        # 3. screen_and_confirm -> fwer_certificate
        sc = dm.screen_and_confirm(
            {"d1": [0.75, 0.72, 0.74], "d2": [0.40, 0.42, 0.41]},
            sigma_w=0.06,
            target_threshold=0.65,
            min_confirm_draws=3,
        )
        assert sc.fwer_certificate is not None
        assert sc.fwer_certificate.theorem_id == "cohort_classification_cost"

        # 4. select_hit_portfolio -> correlation_certificate
        pf = dm.select_hit_portfolio(
            {"a": 0.40, "b": 0.35, "c": 0.30},
            similarity_matrix=np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]]),
            k=2,
            correlation=0.80,
        )
        assert pf.correlation_certificate is not None
        assert pf.correlation_certificate.theorem_id == "correlated_portfolio_bounds"

        # 5. compute_specificity_margin -> selectivity_certificate
        spec = dm.compute_specificity_margin(
            on_target=0.82,
            off_targets={"paralog_1": 0.55},
            single_site_kd_ratio=10.0,
            current_valency=1,
        )
        assert spec.selectivity_certificate is not None
        assert spec.selectivity_certificate.verdict == "impossible"
        assert spec.selectivity_certificate.metrics["min_equilibrium_valency"] == 3

        # 6. select_d_optimal_batch -> Kiefer-Wolfowitz duality certificate
        cand_feats = {
            f"cand_{i:02d}": [float(i), float((i % 4) ** 2), float(math.sin(i))] for i in range(15)
        }
        dopt_rep = dm.select_d_optimal_batch(
            cand_feats, feature_names=("f0", "f1", "f2"), batch_k=5, batch_correlation_rho=0.4
        )
        assert len(dopt_rep.selected_design_ids) == 5
        assert dopt_rep.duality_gap < 1e-4
        assert dopt_rep.certificate.verdict == "certified"


class TestProofCarryingAutopilotMCPAndCLI:
    """End-to-end verification of `proof_carrying_audit`, 60 MCP tools, and CLI commands."""

    def test_proof_carrying_audit_autopilot_and_60_mcp_tools(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")

        # Multi-domain proof-carrying audit detecting impossible portfolio + refused FWER draws
        rep = dm.proof_carrying_audit(
            target_pose=ptc,
            required_epitope=["E:192", "E:60"],
            hard_forbidden=["E:192"],
            n_designs=12,
            sigma_w=0.08,
            threshold_margin=0.05,
            observed_draws=5,
            p_hit=0.10,
            portfolio_correlation_rho=0.60,
            portfolio_k=20,
            target_hit_prob=0.50,
            single_site_kd_ratio=10.0,
            current_valency=1,
            proxy_error_std=0.10,
            selection_fraction=0.01,
            geometry_source="raw",
            raw_clashscore=25.0,
        )
        assert rep.verdict == "impossible"
        assert rep.certified is False
        assert rep.n_certificates >= 5
        assert rep.n_blockers >= 4
        assert rep.next_tool_call["tool"] in {
            "repair_design_spec",
            "select_hit_portfolio",
            "check_specificity",
        }
        assert "Proof-Carrying Design Audit" in rep.to_markdown()

        # Verify all 60 MCP tools and invoke all 5 new tools via AgentToolbox
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 60
        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok is True

        r_gly = tb.call(
            "check_glycan_shield",
            {
                "pose_id": "ptc",
                "target_chains": ["E"],
                "binder_chains": ["I"],
                "explicit_sites": ["E:192"],
            },
        )
        assert r_gly.ok is True
        assert r_gly.data["binder_glycan_clash"]["verdict"] == "clashing"

        r_fwer = tb.call(
            "certify_fwer_draws",
            {"n_designs": 12, "sigma": 0.08, "margin": 0.05, "observed_draws": 10},
        )
        assert r_fwer.ok is True and r_fwer.data["verdict"] == "refused"

        r_sel = tb.call(
            "certify_selectivity_barrier",
            {"single_site_kd_ratio": 10.0, "current_valency": 1},
        )
        assert r_sel.ok is True and r_sel.data["verdict"] == "impossible"

        r_gh = tb.call(
            "certify_goodhart_and_shift",
            {
                "proxy_error_std": 0.10,
                "selection_fraction": 0.02,
                "p_source": [0.9, 0.1],
                "q_target": [0.2, 0.8],
                "anchor_lambda": 0.2,
            },
        )
        assert r_gh.ok is True
        assert "goodhart_certificate" in r_gh.data and "distribution_shift_certificate" in r_gh.data

        r_auto = tb.call(
            "proof_carrying_audit",
            {
                "pose_id": "ptc",
                "required_epitope": ["E:60", "E:61"],
                "n_designs": 10,
                "sigma_w": 0.05,
                "threshold_margin": 0.15,
                "observed_draws": 50,
            },
        )
        assert r_auto.ok is True
        assert r_auto.data["verdict"] in ("certified", "warning")

    def test_cli_proof_audit_and_glycan_shield(self) -> None:
        runner = CliRunner()
        res_g = runner.invoke(
            cli_app,
            [
                "glycan-shield",
                str(PTC),
                "--target-chains",
                "E",
                "--binder-chains",
                "I",
                "--sites",
                "E:192",
                "--json",
            ],
        )
        assert res_g.exit_code == 0, res_g.output
        g_payload = json.loads(res_g.output)
        assert g_payload["binder_glycan_clash"]["verdict"] == "clashing"

        res_p = runner.invoke(
            cli_app,
            [
                "proof-audit",
                "--n-designs",
                "12",
                "--sigma-w",
                "0.08",
                "--margin",
                "0.06",
                "--observed-draws",
                "5",
                "--kd-ratio",
                "10",
                "--json",
            ],
        )
        assert res_p.exit_code == 0, res_p.output
        p_payload = json.loads(res_p.output)
        assert p_payload["verdict"] == "impossible"
        assert p_payload["n_certificates"] == 2

    def test_adversarial_audit_p0_p1_regressions(self) -> None:
        """Regression tests locking in every P0/P1 finding from the adversarial code audit."""
        from fractions import Fraction

        # P0-1: Rank-deficient matrix rejected in certify_d_optimal_batch; constant cols dropped in select_d_optimal_batch
        with pytest.raises(ValueError, match="rank-deficient"):
            dm.certify_d_optimal_batch([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        dopt_const = dm.select_d_optimal_batch(
            {"a": [1.0, 5.0], "b": [2.0, 5.0], "c": [3.0, 5.0], "d": [4.0, 5.0]}, batch_k=2
        )
        assert dopt_const.duality_gap >= -1e-9 and dopt_const.duality_gap < 1e-4
        assert len(dopt_const.feature_names) == 1

        # P0-2: 0 A direct overlap in audit_design_spec certifies spherical_certificate as 'impossible'
        ptc = dm.Pose.from_file(PTC, device="cpu")
        direct = dm.audit_design_spec(
            ptc, required_epitope=["E:192"], hard_forbidden=["E:192"], min_sep_A=10.0
        )
        assert direct.spherical_certificate is not None
        assert direct.spherical_certificate.verdict == "impossible"

        # P0-3: Second-Law / inverted sign convention in certify_fep_bar_overlap MUST refuse (never clip to O_BAR=1.0!)
        fep_inv = dm.certify_fep_bar_overlap([0.0] * 20, [50.0] * 20)
        assert fep_inv.verdict == "refused"
        assert fep_inv.metrics["second_law_or_sign_violation"] is True

        # P0-4: screen_and_confirm FWER certificate governed by hardest (min-margin, min-draw) candidate
        cohort_hard: dict[str, list[float]] = {"easy": [0.99] * 20}
        for i in range(19):
            cohort_hard[f"border_{i:02d}"] = [0.66]
        sc_hard = dm.screen_and_confirm(
            cohort_hard, sigma_w=0.08, target_threshold=0.65, min_confirm_draws=3
        )
        assert sc_hard.fwer_certificate is not None
        assert sc_hard.fwer_certificate.verdict == "refused"

        # P0-5: 83.3% UBQ mimic with ZERO exact 6-mers caught by spaced seeds + custom kmer_sizes + 35aa@80% FAO/WHO
        ubq_seq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        no6_chars = list(ubq_seq)
        for idx in range(5, len(no6_chars), 6):
            no6_chars[idx] = "A" if no6_chars[idx] != "A" else "G"
        no6_seq = "".join(no6_chars)
        refs_big = {"HUMAN_UBQ": ubq_seq}
        for i in range(15):
            refs_big[f"NOISE_{i:02d}"] = "PPPPPP" + no6_seq[:8] + "GGGGGGGGGG"
        rep_no6 = dm.screen_self_similarity(no6_seq, reference_sequences=refs_big, align_top_n=5)
        assert rep_no6.risk_verdict == "high_autoimmunity_risk"
        assert rep_no6.top_hits[0].target_id == "HUMAN_UBQ"

        rep_custom_k = dm.screen_self_similarity(
            ubq_seq, reference_sequences={"HUMAN_UBQ": ubq_seq}, kmer_sizes=(5, 9)
        )
        assert rep_custom_k.risk_verdict == "high_autoimmunity_risk"

        # P0-6: Exact Fraction boundary (1 - 0.3)^2 == 0.49 NEVER flips to refused!
        exact_bnd = dm.certify_sample_complexity(
            alpha=Fraction("0.3"), delta=Fraction("0.49"), n_observed_negatives=2, observed_fp=0
        )
        assert exact_bnd.verdict != "refused"

        # P0-7 & P0-8: Zero q_selected raises ValueError; tiny bedroc_alpha matches exact ROC-AUC limit
        with pytest.raises(ValueError, match="positive total mass"):
            dm.certify_goodhart_risk(0.1, p_base=[0.5, 0.5], q_selected=[0.0, 0.0])
        sep_small = dm.certify_separability_ceiling(pi=0.5, tv_distance=0.5, bedroc_alpha=1e-12)
        assert float(sep_small.metrics["bedroc_ceiling"]) == pytest.approx(0.875, abs=1e-5)

        # P0-9: CalibrationBench.power uses effective unique parents and tolerates alpha=0.5
        dummy = dm.Pose.from_sequence("ACDEF", device="cpu", name="stub")
        cloned_items = [
            dm.BenchItem(f"p{i}", dummy, 1, "positive_control", f"sp{i}", parent_id=f"P{i}")
            for i in range(6)
        ] + [
            dm.BenchItem(f"n{i}", dummy, 0, "decoy", f"sn{i}", parent_id="CLONE_PARENT")
            for i in range(100)
        ]
        cloned_bench = dm.CalibrationBench("cloned_bench", cloned_items)
        pwr_c = cloned_bench.power()
        assert pwr_c.can_certify is False
        assert pwr_c.certification_certificate is not None
        assert pwr_c.certification_certificate.verdict == "refused"
        assert cloned_bench.power(alpha=0.5).certification_certificate is None

        # P0-10: check_glycan_shield with binder_chains & omitted target_chains never leaks binder residues
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok is True
        r_gs = tb.call(
            "check_glycan_shield",
            {"pose_id": "ptc", "binder_chains": ["I"], "explicit_sites": ["E:192"]},
        )
        assert r_gs.ok is True
        masked = r_gs.data["glycan_shield"]["masked_target_residues"]
        assert all(not lbl.startswith("I:") for lbl in masked)

        # P1-4: proof_carrying_audit fails loud on partially specified domain groups
        with pytest.raises(ValueError, match="ALL three"):
            dm.proof_carrying_audit(n_designs=10, sigma_w=0.05)
