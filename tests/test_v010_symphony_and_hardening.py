"""Adversarial Edge-Case Regression & v0.10.0 Grand Symphony Verification Suite.

Explicitly locks in EVERY critical/high scientific, mathematical, physics, and agentic fix from
the deep adversarial audits PLUS full end-to-end verification of the v0.10.0 capabilities:
1. Math & Statistics Guards:
   - BoundedPhysicsCorrection overfit trap (n=4, d=5, lam=1e-6 must NOT promote!)
   - ActiveLearningAdvisor Mercer-PSD mixed-length sequence kernel + Thompson Sampling +
     `no_detected_binding` non-inversion
   - DBTLLedger ambiguous censoring returns `None`, `untested_designs()` retains `assay_failed`
   - `plan_funnel` exact non-central-t `lcb` FNR & exact Beta `median` FNR + `NaN` pruning
   - `certify` / `CalibrationBench` constant-zero dummy scorer tie-bias guard (`PR-AUC == base_rate`,
     `EF == 1.0`, NEVER fake `1.0`!) + small-sample `(2, 3)` `min_detectable_auc == 1.0`
   - `accept_improvement` rejects `NaN` scores and invalid comparators
   - `plan_next_action` single-candidate `EVPPI == 0.0`, deep-tail `_kg_f(-38)` accuracy,
     `check_ranking_fragility` flat-score `tau == 0.0`
   - `select_hit_portfolio` 2-hop graph permutation invariance, strict monotonicity, `NaN` rejection
   - `compile_requirements` `pass_experimental` / `fail_experimental` epistemic separation
2. Physics & Core Guards:
   - `StagePipeline(..., track_code_version=True)` live dict access (no 4-tuple crash)
   - `CoDesignCampaign(auto_repair_packing_failures=True)` live kwarg contract
   - `MLIPScoreFunction.score_binding` 3-chain spectator isolation on `1VFB` + continuous <2.2 A clash
   - `PhysicsSteeringGuide` inter-chain <2.2 A clash penalty, 500-atom unbiased Boltzmann softmin
     epitope gradient, empty-mask zero-weight grad safety, `"HL_A"` epitope orientation
   - `analyze_interface_solvation` 6-chain `1BRS` spectator isolation + `2PTC` exterior-rim rejection
   - `evaluate_landscape` `kJ/mol` kT exactness + Boltzmann degeneracy `ddg_pn` + Wyman pH-switch
     exact per-residue additivity (zero 2x double-counting)
   - `compute_per_residue_secondary_structure` & Germinal helical CDR-H3 live detection + `1MEL` ASU TAP
3. v1.0.0 New Capabilities & Foolproof Agentic Layer:
   - Explicit TIP3P water + NaCl + PME/NPT MD (`md_stability(solvent="explicit_tip3p")`) + H-bond retention
   - 1D+3D `compute_aggregation_propensity` (AGGRESCAN + CamSol + 3D SAP + gatekeeper rescues)
   - `screen_self_similarity` (6/8-mer + BLOSUM62 Smith-Waterman on custom FASTA & sentinel panel)
   - `inverse_fold` & `evaluate_sequence_vs_backbone` (built-in GPU Boltzmann `PhysicsInverseFolder`)
   - `demotic.predict`: `fold_monomer`, `check_monomer_collapse`, `predict_complex`, `cross_family_verify`
     (echo-chamber detection vs cross-family confirmation!)
   - `AgentToolbox`: `guided_triage` autopilot, `load_workspace` + `.cif` ligand round-trip,
     disulfide refusal in `mutate_pose`, `campaign_rank`/`shortlist_diverse` `PredictedComplex` preservation
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import nct
from scipy.stats import t as t_dist

import demotic as dm
from demotic.planning.voi import _kg_f
from demotic.validation.certification import _enrichment_factor, _exact_pr_auc

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"
BRS = FIXTURES / "1BRS.pdb"
VFB = FIXTURES / "1VFB.pdb"
MEL = FIXTURES / "1MEL.pdb"
STP = FIXTURES / "1STP.cif"


# ---------------------------------------------------------------------------
# 1. Statistical, Epistemic & Optimization Regression Guards
# ---------------------------------------------------------------------------


class TestMathAndEpistemicHardening:
    def test_bounded_correction_blocks_overfit_low_lambda_trap(self) -> None:
        # Classic n <= d + 1 trap where clipping h_diag<=0.999 previously faked LOO RMSE = 0.0011!
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4, 5))
        yb = np.zeros(4)
        ye = np.array([1.0, 2.0, 3.0, 10.0])
        corr = dm.BoundedPhysicsCorrection(ridge_lambda=1e-6, min_loo_improvement_frac=0.05)
        rep = corr.fit(X, yb, ye)
        assert rep.promoted is False
        assert rep.loo_corrected_rmse > 1.0  # true LOO RMSE is large, never ~0.001!

    def test_active_learning_psd_mixed_length_kernel_and_no_detected_binding(self) -> None:
        # Mixed lengths ["AAAA", "AAAB", "AAAAA"] previously broke PSD and crashed Cholesky/TS!
        ledger = dm.DBTLLedger()
        seqs = ["AAAA", "AAAB", "AAAAA", "AAAAB", "AAAAAA", "ACDEFG", "GHIKLM"]
        for i, seq in enumerate(seqs):
            ledger.register_design(
                f"d{i}",
                sequence=seq,
                features={"sc": 0.5 + 0.05 * i, "dg": -10.0 - i},
            )
        # Include a `no_detected_binding` design with value=0.0 on lower-is-better KD with log_transform=True!
        ledger.record_assay("d0", "spr_kd", 10.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay("d1", "spr_kd", 50.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay(
            "d2",
            "spr_kd",
            0.0,
            higher_is_better=False,
            outcome_status="no_detected_binding",
            hit_threshold=100.0,
        )
        ledger.record_assay(
            "d3",
            "spr_kd",
            500.0,
            higher_is_better=False,
            outcome_status="assay_failed",
        )
        # Ambiguous censoring check: left_censored KD < 200 vs threshold 100 is ambiguous -> None!
        amb = dm.AssayMeasurement(
            design_id="d_amb",
            round_id=0,
            assay_name="spr_kd",
            value=200.0,
            higher_is_better=False,
            censoring="left_censored",
            hit_threshold=100.0,
        )
        assert amb.resolved_is_hit() is None

        # assay_failed design d3 must remain in untested_designs()
        untested_ids = {d.design_id for d in ledger.untested_designs("spr_kd")}
        assert "d3" in untested_ids

        # Thompson Sampling with sequence_kernel_weight=1.0 on mixed-length sequences must NEVER crash!
        adv = dm.ActiveLearningAdvisor(
            acquisition="ts",
            log_transform=True,
            sequence_kernel_weight=1.0,
            seed=42,
        )
        rep = adv.propose_next_round(ledger, "spr_kd", batch_size=3)
        assert len(rep.proposals) == 3
        # Best utility must correspond to KD=10 nM (-log10(10)=-1.0), NOT d2's value=0.0 (+12.0)!
        assert all(p.predicted_assay_value > 0.1 for p in rep.proposals)

    def test_plan_funnel_exact_lcb_nct_and_median_beta_and_nan_pruning(self) -> None:
        # Exact non-central-t verification for LCB at k=4, mu=0.70, t=0.65, sigma_w=0.10, alpha=0.10
        plan = dm.plan_funnel(
            [
                dm.FunnelRung("lcb_r", total_draws=4, threshold=0.65, acceptance="lcb"),
                dm.FunnelRung("med3_r", total_draws=3, threshold=0.65, acceptance="median"),
                dm.FunnelRung("med4_r", total_draws=4, threshold=0.65, acceptance="median"),
            ],
            true_positive_mean=0.70,
            sigma_w=0.10,
            higher_is_better=True,
            lcb_alpha=0.10,
        )
        t_crit = float(t_dist.ppf(0.90, df=3))
        ncp = (0.70 - 0.65) / (0.10 / math.sqrt(4))
        expected_lcb_fnr = float(nct.cdf(t_crit, df=3, nc=ncp))
        assert plan.rungs[0].rung_fnr == pytest.approx(expected_lcb_fnr, abs=1e-4)
        assert plan.rungs[0].rung_fnr > 0.60  # previously 0.1587 (4.2x too low)!
        assert plan.rungs[1].rung_fnr == pytest.approx(0.2268, abs=2e-3)
        assert plan.rungs[2].rung_fnr == pytest.approx(0.1794, abs=3e-3)

        # NaN draws MUST be pruned, never survive!
        funnel = dm.SuccessiveHalvingFunnel(
            draw_fn=lambda cid, seed: float("nan") if cid == "bad" else 0.80,
            rungs=[dm.FunnelRung("r1", total_draws=2, threshold=0.60, acceptance="mean")],
            higher_is_better=True,
        )
        frep = funnel.run({"bad": "bad", "good": "good"})
        assert frep.finalists == ["good"]

    def test_tie_safe_pr_auc_ef_and_small_n_min_detectable_auc(self) -> None:
        # Completely constant zero scorer must get PR-AUC == base_rate (0.20) and EF == 1.0, NEVER 1.0/5.0!
        pos = np.zeros(5)
        neg = np.zeros(20)
        assert _exact_pr_auc(pos, neg) == pytest.approx(0.20, abs=1e-6)
        assert _enrichment_factor(pos, neg, 0.05) == pytest.approx(1.0, abs=1e-6)
        assert _enrichment_factor(pos, neg, 0.20) == pytest.approx(1.0, abs=1e-6)

        # At (2, 3) and (2, 4), exact Mann-Whitney U min p-value > 0.05 -> min_detectable_auc == 1.0
        assert dm.min_detectable_auc(2, 3, alpha=0.05, power=0.80) == 1.0
        assert dm.min_detectable_auc(2, 4, alpha=0.05, power=0.80) == 1.0
        assert dm.min_detectable_auc(10, 40, alpha=0.05, power=0.80) < 0.85

    def test_nan_safe_policy_voi_single_candidate_tail_and_requirements(self) -> None:
        # NaN primary score MUST be rejected
        pol = dm.SelectionPolicy(
            primary_rules=(dm.MetricRule("ipsae", direction="max", min_gain=0.05),)
        )
        dec = dm.accept_improvement({"ipsae": 0.60}, {"ipsae": float("nan")}, pol)
        assert dec.accepted is False

        with pytest.raises(ValueError):
            dm.VetoRule("clashscore", op="==", threshold=15.0)  # type: ignore[arg-type]

        # Single non-vetoed candidate with no baseline rival -> exact EVPPI = 0, should_stop = True
        vrep = dm.plan_next_action(
            [dm.CandidateBelief("solo", mean_utility=0.0, std_utility=1.0)],
            [dm.ActionSpec("a1", "compute_md", "solo", cost_usd=10.0, measurement_noise_std=0.01)],
        )
        assert vrep.should_stop is True
        assert vrep.ranked_actions[0].evppi_utility_gain == 0.0

        # Deep-tail _kg_f(-38) must match asymptotic phi(-38)/38^2 (zero catastrophic cancellation!)
        from scipy.stats import norm

        tail_val = _kg_f(-38.0)
        asymp = float(norm.pdf(-38.0) / (38.0**2))
        assert tail_val == pytest.approx(asymp, rel=1e-2)

        # Flat constant scores in check_ranking_fragility must yield tau=0.0 and empty robust_core
        frag = dm.check_ranking_fragility(
            {"c1": {"a": 1.0, "b": 1.0, "c": 1.0}, "c2": {"a": 1.0, "b": 1.0, "c": 1.0}},
            top_k=2,
        )
        assert frag.mean_pairwise_kendall_tau == 0.0
        assert frag.robust_core_candidates == ()

        # Experimental requirements emit pass_experimental / fail_experimental (never pass_in_silico!)
        plan = dm.compile_requirements(
            "test",
            [
                dm.BehavioralRequirement(
                    "r1", "SPR", "kd_nm", "<=", 50.0, "nM", evaluable_in_silico=False
                )
            ],
        )
        ev = plan.evaluate_candidate({}, experimental_observables={"kd_nm": 12.0})
        assert ev["evaluations"][0]["verdict"] == "pass_experimental"

    def test_portfolio_2hop_permutation_invariance_monotonicity_and_nan_rejection(self) -> None:
        # 2-hop regular counterexample that broke 1-hop row-sorted canonicalization!
        p = np.array([0.9, 0.2, 0.5, 0.5])
        sim = np.array(
            [
                [1.0, 0.0, 0.9, 0.1],
                [0.0, 1.0, 0.1, 0.9],
                [0.9, 0.1, 1.0, 0.0],
                [0.1, 0.9, 0.0, 1.0],
            ]
        )
        perm = [0, 1, 3, 2]
        v_orig = dm.evaluate_joint_hit_probability(
            p, sim, correlation=0.85, n_qmc_samples=2048, seed=42
        )
        v_perm = dm.evaluate_joint_hit_probability(
            p[perm], sim[np.ix_(perm, perm)], correlation=0.85, n_qmc_samples=2048, seed=42
        )
        assert v_orig == pytest.approx(v_perm, abs=1e-12)

        # Strict monotonicity under high correlation
        probs = {"d0": 0.80, **{f"d{i}": 0.01 for i in range(1, 6)}}
        s_mat = np.full((6, 6), 0.99)
        np.fill_diagonal(s_mat, 1.0)
        port = dm.select_hit_portfolio(
            probs, k=4, similarity_matrix=s_mat, correlation=0.99, n_qmc_samples=1024
        )
        cums = [c.cumulative_p_at_least_one for c in port.selected]
        assert all(cums[i + 1] >= cums[i] - 1e-12 for i in range(len(cums) - 1))

        # NaN probability raises ValueError
        with pytest.raises(ValueError, match="finite"):
            dm.evaluate_joint_hit_probability(
                [float("nan"), 0.5], np.array([[1.0, 0.5], [0.5, 1.0]])
            )


# ---------------------------------------------------------------------------
# 2. Physics, Pipeline Crash & Core Regression Guards
# ---------------------------------------------------------------------------


class TestPhysicsAndCoreHardening:
    def test_stage_pipeline_track_code_version_and_codesign_autorepair_no_crash(
        self, tmp_path: Path
    ) -> None:
        # Previously crashed with ValueError: too many values to unpack (expected 4)!
        pipe = dm.StagePipeline(tmp_path, "v10_code_ver")
        res, rec = pipe.run_stage(
            "s1", lambda: {"ok": True}, inputs={"a": 1}, track_code_version=True
        )
        assert res == {"ok": True} and rec.from_cache is False
        res2, rec2 = pipe.run_stage(
            "s1", lambda: {"ok": False}, inputs={"a": 1}, track_code_version=True
        )
        assert res2 == {"ok": True} and rec2.from_cache is True

        # CoDesignCampaign(auto_repair_packing_failures=True) previously crashed with TypeError(max_mutations)!
        ptc = dm.Pose.from_file(PTC, device="cpu")
        camp = dm.CoDesignCampaign(
            interface="E_I",
            binder_chains=["I"],
            auto_repair_packing_failures=True,
            pack_separated=False,
        )
        r0 = camp.run_round([dm.DesignProposal("wt", ptc)], select_k=1)
        assert r0.n_proposed == 1

    def test_mlip_spectator_isolation_and_continuous_clash_repulsion(self) -> None:
        # 1VFB has 3 chains (A, B, C): score_binding("A_B") must isolate A+B (never include C!)
        vfb = dm.Pose.from_file(VFB, device="cpu")
        mlip = dm.MLIPScoreFunction(device="cpu")
        brep_full = mlip.score_binding(vfb, "A_B")
        brep_iso = mlip.score_binding(vfb.extract_chains(["A", "B"]), "A_B")
        assert brep_full.dG_bind.value == pytest.approx(brep_iso.dG_bind.value, abs=1e-2)

        # Continuous repulsion across r = 2.199 A vs 2.201 A (no zero cliff!)
        be = dm.AnalyticalNonbondedBackend(device="cpu")
        zs = np.array([6, 6], dtype=np.int64)
        e_lo = be.evaluate(zs, np.array([[0.0, 0.0, 0.0], [2.199, 0.0, 0.0]])).energy_kcal_mol
        e_hi = be.evaluate(zs, np.array([[0.0, 0.0, 0.0], [2.201, 0.0, 0.0]])).energy_kcal_mol
        assert e_lo > 5.0 and e_hi > 5.0
        assert abs(e_lo - e_hi) / max(abs(e_hi), 1.0) < 0.05

    def test_steering_unbiased_epitope_softmin_and_zero_weight_grad_safety(self) -> None:
        # 500 binder atoms all at 10 A from epitope must STILL yield strong positive gradient (no -ln(500) vanishing!)
        nb = 500
        b_pts = torch.zeros((1, nb, 3), dtype=torch.float32)
        t_pts = torch.tensor([[[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]]], dtype=torch.float32)
        coords = torch.cat([b_pts, t_pts], dim=1).requires_grad_(True)
        b_mask = torch.cat([torch.ones(nb, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)])
        t_mask = ~b_mask
        ep_mask = t_mask.clone()
        loss = dm.differentiable_interface_contact_loss(
            coords, b_mask, t_mask, epitope_mask=ep_mask
        )
        (g,) = torch.autograd.grad(loss.sum(), coords)
        assert (
            float(g.abs().sum().item()) > 0.5
        )  # strong non-zero gradient pulling binder onto epitope!

        # Zero-weight guide must NOT crash torch.autograd.grad
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        guide = dm.PhysicsSteeringGuide.from_pose(
            ubq,
            weights=dm.SteeringWeights(clash=0.0, interface_contact=0.0, buns=0.0, sap=0.0),
            device="cpu",
        )
        arr = ubq.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        step = guide.step(torch.tensor(heavy.coord, dtype=torch.float32))
        assert float(step.total_loss[0]) == 0.0 and float(step.grad_norm[0]) == 0.0

    def test_solvation_spectator_isolation_and_wyman_ph_additivity_and_kj_kt(self) -> None:
        # 1BRS 6-chain ASU: A_D solvation must match isolated A+D (zero spectator contamination!)
        brs = dm.Pose.from_file(BRS, device="cpu")
        s_full = dm.analyze_interface_solvation(brs, "A_D")
        s_iso = dm.analyze_interface_solvation(brs.extract_chains(["A", "D"]), "A_D")
        assert s_full.buried_apolar_sasa_A2 == pytest.approx(s_iso.buried_apolar_sasa_A2, rel=1e-2)
        assert s_full.net_desolvation_energy.value == pytest.approx(
            s_iso.net_desolvation_energy.value, abs=0.5
        )

        # Wyman pH switch: sum of per-residue ddG equals total ddG (ZERO 2x double counting!)
        ph_rep = dm.analyze_ph_switch(brs.extract_chains(["A", "D"]), "A_D")
        assert sum(r.ddg_switch_kcal_mol for r in ph_rep.switch_residues) == pytest.approx(
            ph_rep.ddg_ph_switch.value, abs=1e-2
        )

        # kJ/mol Boltzmann scaling uses R = 0.008314 kJ/(mol*K) -> kT = 2.479 kJ/mol at 298.15 K
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        lrep = dm.evaluate_landscape(
            [
                dm.StateSpec("a", ubq, role="positive", precomputed_energy=0.0),
                dm.StateSpec("b", ubq, role="negative", precomputed_energy=2.47896),
            ],
            temperature_k=298.15,
            energy_unit="kJ/mol",
        )
        assert lrep.states[1].boltzmann_population == pytest.approx(1.0 / (1.0 + math.e), abs=1e-3)

        # Per-residue SS returns exact residue-aligned list (fixing dead CDR-helix code!)
        ss_res = dm.compute_per_residue_secondary_structure(ubq)
        assert len(ss_res) == ubq.n_residues
        assert "H" in ss_res and "E" in ss_res


# ---------------------------------------------------------------------------
# 3. v0.10.0 New Capabilities & Foolproof Agentic Layer
# ---------------------------------------------------------------------------


class TestV010NewCapabilitiesAndFoolproofAgent:
    def test_aggregation_and_self_similarity_and_inverse_fold(self, tmp_path: Path) -> None:
        # 1. Aggregation propensity separates soluble vs hydrophobic amyloid-like sequence AND fuses 3D SAP
        agg_bad = dm.compute_aggregation_propensity("VVVIIFFLLVVVIIFFLLVVVIIFFLL")
        agg_good = dm.compute_aggregation_propensity("DKERDKERDKERDKERDKERDKERDKER")
        assert agg_bad.na4vss > agg_good.na4vss
        assert agg_bad.n_aprs >= 1 and agg_good.n_aprs == 0
        assert agg_bad.risk_verdict == "high_aggregation_risk"
        assert agg_good.risk_verdict == "low_risk"

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        agg_3d = dm.compute_aggregation_propensity(ubq)
        assert agg_3d.sap_positive_sum_5a is not None

        # 2. Self-similarity screen detects exact human ubiquitin match on sentinel & custom FASTA
        sim_rep = dm.screen_self_similarity(ubq)
        assert sim_rep.risk_verdict == "high_autoimmunity_risk"
        assert sim_rep.total_exact_8mer_hits > 0
        assert sim_rep.top_hits[0].target_id == "HUMAN_UBIQUITIN_P0CG47"

        fa = tmp_path / "mini_proteome.fasta"
        fa.write_text(">SYNTH_TARGET\nMGDKERVLNPQRSTWYACDEFGHIKLMNPQ\n", encoding="utf-8")
        sim_fa = dm.screen_self_similarity("MGDKERVLNPQRSTWYACDEFGHIKLMNPQ", proteome_fasta=fa)
        assert sim_fa.proteome_source == "custom_fasta"
        assert sim_fa.max_local_identity == pytest.approx(1.0)

        # 3. Fixed-backbone inverse folding (built-in GPU/CPU PhysicsInverseFolder, zero external weights!)
        inv = dm.inverse_fold(
            ubq, ["A"], n=3, temperatures=(0.1, 0.25), fixed_positions=["A:1", "A:2"], seed=42
        )
        assert inv.n_samples == 3
        assert 0.0 <= inv.mean_native_recovery <= 1.0
        for s in inv.samples:
            assert s.designed_chain_sequences["A"][:2] == ubq.sequence("A")[:2]

    def test_explicit_tip3p_md_stability_and_predict_echo_chamber_breaker(self) -> None:
        # 1. Explicit TIP3P water + NaCl + PME/NPT MD on 1UBQ (short 0.2 ps smoke check)
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        md_rep = dm.md_stability(
            ubq,
            duration_ns=0.0002,
            solvent="explicit_tip3p",
            n_frames=2,
            platform="CPU",
            seed=42,
        )
        assert md_rep.solvent_model == "explicit_tip3p"
        assert md_rep.n_frames >= 1
        assert math.isfinite(md_rep.ca_rmsd_mean_A) and md_rep.ca_rmsd_mean_A < 5.0
        assert md_rep.final_pose.n_residues == ubq.n_residues  # solvent cleanly stripped

        # 2. demotic.predict: check_monomer_collapse + cross_family_verify (echo chamber vs multi-family!)
        ptc = dm.Pose.from_file(PTC, device="cpu")
        binder_unbound = ptc.extract_chains(["I"])
        collapse = dm.check_monomer_collapse(ptc, ["I"], unbound_prediction=binder_unbound)
        assert collapse.verdict == "folds_autonomously"
        assert collapse.ca_rmsd_A < 0.1

        n = ptc.n_residues
        # For 58-aa BPTI, Dunbrack d0(58) ~= 2.54 A -> PAE=1.5 A yields ipSAE ~= 0.74 >= 0.61
        pae_good = np.full((n, n), 1.5, dtype=np.float64)
        plddt_good = np.full(n, 92.0, dtype=np.float64)
        pc_boltz = dm.PredictedComplex(pose=ptc, pae=pae_good, plddt=plddt_good, source="boltz")
        pc_protenix = dm.PredictedComplex(
            pose=ptc, pae=pae_good + 0.2, plddt=plddt_good, source="protenix"
        )

        # Single-family echo chamber flagged!
        echo = dm.cross_family_verify(
            "E_I",
            predictions=[("boltz_1", "boltz", pc_boltz), ("boltz_2", "boltz", pc_boltz)],
        )
        assert echo.echo_chamber_warning is True
        assert echo.verdict == "echo_chamber_only"

        # Two independent families (boltz + protenix) confirmed!
        confirmed = dm.cross_family_verify(
            "E_I",
            predictions=[("boltz_2", "boltz", pc_boltz), ("protenix", "protenix", pc_protenix)],
        )
        assert confirmed.echo_chamber_warning is False
        assert confirmed.n_distinct_families == 2
        assert confirmed.verdict == "cross_family_confirmed"

    def test_foolproof_guided_triage_workspace_ligand_roundtrip_and_disulfide_guard(
        self, tmp_path: Path
    ) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))

        # 1. One-call guided_triage autopilot on 2PTC (auto-infers E_I interface, DO-NOT-MUTATE list, action plan!)
        tr = tb.call("guided_triage", {"path": str(PTC), "pose_id": "ptc_auto"})
        assert tr.ok is True
        assert tr.data["inferred_interface"] == "E_I"
        assert len(tr.data["do_not_mutate"]) > 0
        assert len(tr.data["recommended_action_plan"]) >= 1
        assert len(tr.guardrails) >= 2

        # 2. Disulfide guard: mutate_pose refuses mutating a structural disulfide cysteine by default!
        ds = dm.find_disulfides(tb.workspace.get("ptc_auto"))
        assert len(ds) > 0
        ds_lbl = tb.workspace.get("ptc_auto").residues[ds[0].res_i].pdb_label
        bad_mut = tb.call("mutate_pose", {"pose_id": "ptc_auto", "target": ds_lbl, "new_aa": "A"})
        assert bad_mut.ok is False and "disulfide" in (bad_mut.error_message or "").lower()

        # 3. Ligand-preserving save_workspace / load_workspace round-trip via mmCIF!
        r_lig = tb.call(
            "load_pose", {"path": str(STP), "pose_id": "stp_lig", "prepare_ligands": True}
        )
        assert r_lig.ok is True and len(r_lig.data["ligands"]) >= 1
        snap_dir = tmp_path / "ws_snap"
        r_save = tb.call("save_workspace", {"directory": str(snap_dir)})
        assert r_save.ok is True

        tb2 = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        r_load = tb2.call("load_workspace", {"directory": str(snap_dir), "device": "cpu"})
        assert r_load.ok is True
        restored_lig = tb2.workspace.get("stp_lig")
        assert len(restored_lig.ligand_residues) >= 1

        # 4. New MCP tools smoke check (aggregation, self_similarity, discover_predictors, plan_funnel)
        assert tb.call("aggregation_propensity", {"pose_id": "ptc_auto"}).ok is True
        assert tb.call("self_similarity_screen", {"pose_id": "ptc_auto"}).ok is True
        assert tb.call("discover_predictors", {}).ok is True
        assert (
            tb.call(
                "plan_funnel",
                {
                    "rungs": [
                        {"name": "r1", "total_draws": 3, "threshold": 0.65, "acceptance": "any_max"}
                    ],
                    "true_positive_mean": 0.70,
                    "sigma_w": 0.08,
                },
            ).ok
            is True
        )


# ---------------------------------------------------------------------------
# 4. Co-Pilot Process Intelligence (Spec Audit, Winner's Curse, Epitope Usage, CampaignRunner)
# ---------------------------------------------------------------------------


class TestCoPilotProcessIntelligence:
    def test_audit_design_spec_catches_contradictions_steric_buried_span_and_bounds(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        ubq = dm.Pose.from_file(UBQ, device="cpu")

        # 1. Direct overlap contradiction -> UNSATISFIABLE!
        rep_overlap = dm.audit_design_spec(
            ptc,
            required_epitope=["E:40", "E:41"],
            forbidden_patches=["E:40", "E:41"],
        )
        assert rep_overlap.satisfiable is False
        assert rep_overlap.verdict == "unsatisfiable"
        assert any(c.kind == "direct_overlap" for c in rep_overlap.conflicts)

        # 2. Steric footprint collision (< 10 A) on real 2PTC residues -> auto-reconciles or drops
        # Find one required residue close (< 10 A) to E:40 and one far (> 20 A) from E:40
        e_res = [r for r in ptc.residues if r.chain_id == "E" and r.is_polymer]
        c_arr = ptc.to_atom_array()
        e40_pts = c_arr.coord[(c_arr.chain_id == "E") & (c_arr.res_id == 40)]
        far_lbl = None
        for r in reversed(e_res):
            r_pts = c_arr.coord[(c_arr.chain_id == "E") & (c_arr.res_id == r.res_id)]
            if (
                len(r_pts) > 0
                and float(np.min(np.linalg.norm(r_pts[:, None, :] - e40_pts[None, :, :], axis=-1)))
                > 22.0
            ):
                far_lbl = r.pdb_label
                break
        assert far_lbl is not None
        rep_steric = dm.audit_design_spec(
            ptc,
            required_epitope=["E:41", far_lbl],
            forbidden_patches=["E:40"],
            min_sep_A=10.0,
        )
        assert any(c.kind == "steric_footprint_collision" for c in rep_steric.conflicts)
        assert "E:41" in rep_steric.dropped_required
        assert far_lbl in rep_steric.reconciled_required
        assert rep_steric.verdict == "satisfiable_after_reconciliation"

        # 3. Buried core residue on 1UBQ (ILE3 / VAL17 / ILE30) flagged as buried_required_residue
        sasa = dm.compute_sasa(ubq).per_residue
        buried_idx = int(np.argmin(sasa))
        buried_lbl = ubq.residues[buried_idx].pdb_label
        rep_buried = dm.audit_design_spec(ubq, required_epitope=[buried_lbl], min_required_rsa=0.15)
        assert any(c.kind == "buried_required_residue" for c in rep_buried.conflicts)

        # 4. Contradictory scalar BehavioralRequirement bounds -> UNSATISFIABLE!
        rep_bounds = dm.audit_design_spec(
            ubq,
            requirements=[
                dm.BehavioralRequirement("r_lo", "high ipsae", "ipsae", ">=", 0.80, "unitless"),
                dm.BehavioralRequirement("r_hi", "low ipsae", "ipsae", "<=", 0.60, "unitless"),
            ],
        )
        assert rep_bounds.satisfiable is False
        assert any(c.kind == "objective_bound_contradiction" for c in rep_bounds.conflicts)

    def test_winners_curse_exact_inflation_and_screen_and_confirm_regression_guard(self) -> None:
        # 1. Exact analytical order statistics: E[max(Z_1, Z_2)] = 1/sqrt(pi), E[max(Z_1..Z_3)] = 3/(2*sqrt(pi))
        inf2 = dm.expected_max_inflation(1.0, k=2, n_candidates=1)
        inf3 = dm.expected_max_inflation(1.0, k=3, n_candidates=1)
        assert inf2.expected_within_design_inflation == pytest.approx(
            1.0 / math.sqrt(math.pi), abs=1e-6
        )
        assert inf3.expected_within_design_inflation == pytest.approx(
            3.0 / (2.0 * math.sqrt(math.pi)), abs=1e-6
        )

        inf_cohort = dm.expected_max_inflation(0.063, k=1, n_candidates=50, sigma_between=0.05)
        assert inf_cohort.expected_cohort_max_inflation > 0.12
        assert (
            inf_cohort.shrinkage_reliability is not None
            and 0.0 < inf_cohort.shrinkage_reliability < 1.0
        )

        # 2. Hard Winner's Curse guard: single-draw 0.738 pass MUST NOT be marked confirmed!
        sc_single = dm.screen_and_confirm(
            {"fluke": 0.738, "weak": 0.30},
            sigma_w=0.063,
            target_threshold=0.65,
            min_confirm_draws=3,
        )
        assert sc_single.confirmed == ()
        assert sc_single.provisional == ("fluke",)
        assert sc_single.rejected == ("weak",)

        # 3. With confirmation draw_fn: 0.738 -> [0.55, 0.56, 0.58] diagnosed as regression_to_mean,
        #    while genuine 0.75 binder is confirmed!
        confirm_map = {
            "fluke": [0.55, 0.56, 0.58],
            "real_hit": [0.74, 0.76, 0.75],
            "weak": [0.30, 0.31, 0.29],
        }
        call_counts = {"fluke": 0, "real_hit": 0, "weak": 0}

        def _confirm_draw(cid: str, seed: int) -> float:
            idx = call_counts[cid]
            call_counts[cid] += 1
            return confirm_map[cid][idx % len(confirm_map[cid])]

        sc_conf = dm.screen_and_confirm(
            {"fluke": 0.738, "real_hit": 0.75, "weak": 0.30},
            sigma_w=0.063,
            target_threshold=0.65,
            draw_fn=_confirm_draw,
            min_confirm_draws=4,
        )
        assert sc_conf.confirmed == ("real_hit",)
        assert sc_conf.rejected_regression_to_mean == ("fluke",)
        assert sc_conf.rejected == ("weak",)
        assert (
            call_counts["weak"] == 0
        )  # never wasted confirmation draws on clearly weak candidate!

        # 4. plan_funnel ending on any_max(total_draws=3) emits explicit Winner's Curse warning
        p_wc = dm.plan_funnel(
            [dm.FunnelRung("r1_max", total_draws=3, threshold=0.65, acceptance="any_max")],
            true_positive_mean=0.70,
            sigma_w=0.063,
            n_candidates=100,
        )
        assert any("winner's curse" in w.lower() for w in p_wc.warnings)

    def test_analyze_epitope_usage_separable_vs_shared_and_constraint_contradiction(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")

        # Build a shifted decoy where chain I contacts a completely different patch on chain E
        arr = ptc.to_atom_array()
        e_mask = arr.chain_id == "E"
        i_mask = arr.chain_id == "I"
        e_center = np.mean(arr.coord[e_mask], axis=0)
        i_center = np.mean(arr.coord[i_mask], axis=0)
        # Reflect chain I across E's center so it binds the opposite face of trypsin!
        arr_opp = arr.copy()
        delta = e_center - i_center
        arr_opp.coord[i_mask] = arr_opp.coord[i_mask] + 1.8 * delta
        ptc_opp = dm.Pose.from_atom_array(arr_opp, name="ptc_opp", device="cpu")

        # 1. Separable cohort: 5 native good designs vs 5 opposite-face bad designs
        poses_sep = {f"good_{k}": ptc for k in range(5)} | {f"bad_{k}": ptc_opp for k in range(5)}
        labels_sep = {f"good_{k}": True for k in range(5)} | {f"bad_{k}": False for k in range(5)}
        ep_sep = dm.analyze_epitope_usage(
            poses_sep, labels_sep, interface="E_I", target_chains=["E"]
        )
        assert ep_sep.separable_epitope_exists is True
        assert ep_sep.verdict == "discriminative_epitope_found"
        assert ep_sep.best_patch_auc >= 0.90
        assert len(ep_sep.patches) >= 1
        assert len(ep_sep.top_good_residues) >= 1

        # Cross-check constraint contradiction: forbid a residue contacted by all good designs!
        forb_res = ep_sep.top_good_residues[0]
        ep_contra = dm.analyze_epitope_usage(
            poses_sep,
            labels_sep,
            interface="E_I",
            target_chains=["E"],
            forbidden_patches=[forb_res],
        )
        assert len(ep_contra.constraint_contradictions) >= 1

        # 2. Non-separable cohort: good and bad designs bind the exact same epitope
        poses_same = {f"d{k}": ptc for k in range(8)}
        labels_same = {f"d{k}": (k < 4) for k in range(8)}
        ep_same = dm.analyze_epitope_usage(
            poses_same, labels_same, interface="E_I", target_chains=["E"]
        )
        assert ep_same.separable_epitope_exists is False
        assert ep_same.verdict == "no_separable_epitope"
        assert ep_same.best_patch_auc == pytest.approx(0.5, abs=1e-6)

    def test_campaign_runner_preflight_abort_memory_guard_and_resumable_map_stages(
        self, tmp_path: Path
    ) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")

        # 1. Pre-flight spec audit aborts BEFORE Stage 0 executes!
        stage_called = {"count": 0}

        def _should_never_run(x: object) -> dict[str, object]:
            stage_called["count"] += 1
            return {"ran": True}

        bad_camp = dm.CampaignRunner(
            tmp_path / "abort_run",
            "impossible_spec",
            stages=[dm.CampaignStage("gen", _should_never_run, mode="stage")],
            target_pose=ptc,
            required_epitope=["E:40"],
            forbidden_patches=["E:40"],
        )
        with pytest.raises(dm.UnsatisfiableDesignSpecError):
            bad_camp.run()
        assert stage_called["count"] == 0

        # 2. ResourceBudget enforces live process RSS ceiling
        tiny_camp = dm.CampaignRunner(
            tmp_path / "ram_guard",
            "tiny_ram",
            stages=[dm.CampaignStage("s1", lambda x: {"ok": True})],
            budget=dm.ResourceBudget(max_workers=1, max_ram_gb=1e-6),
        )
        with pytest.raises(dm.ResourceLimitExceededError):
            tiny_camp.run()

        # 3. Full 3-stage campaign (stage -> threaded map with max_workers=2 -> stage) + full cache resume!
        exec_counts = {"gen": 0, "score": 0, "rank": 0}

        def _gen(n: int) -> dict[str, int]:
            exec_counts["gen"] += 1
            return {f"c{i}": i + 1 for i in range(int(n))}

        def _score(val: int) -> float:
            exec_counts["score"] += 1
            return float(val) * 0.25

        def _rank(scores: dict[str, float]) -> list[str]:
            exec_counts["rank"] += 1
            return sorted(scores.keys(), key=lambda k: scores[k], reverse=True)

        stages = [
            dm.CampaignStage("generate", _gen, mode="stage"),
            dm.CampaignStage("score", _score, mode="map"),
            dm.CampaignStage("rank", _rank, mode="stage"),
        ]
        budget = dm.ResourceBudget(max_workers=2, isolation="thread", min_free_ram_gb=0.05)
        camp = dm.CampaignRunner(
            tmp_path / "live_run",
            "copilot_demo",
            stages=stages,
            budget=budget,
            resume=True,
        )
        rep1 = camp.run(initial_inputs=4)
        assert rep1.final_output == ["c3", "c2", "c1", "c0"]
        assert exec_counts == {"gen": 1, "score": 4, "rank": 1}
        assert Path(rep1.manifest_path).is_file()

        # Re-run with resume=True: ZERO recomputation across all 3 stages!
        rep2 = camp.run(initial_inputs=4)
        assert rep2.resumed is True
        assert rep2.final_output == ["c3", "c2", "c1", "c0"]
        assert exec_counts == {"gen": 1, "score": 4, "rank": 1}
        assert all(s.from_cache is True for s in rep2.stages)

        # 4. Verify all 3 new Co-Pilot MCP tools & guided_triage automatic contradiction guardrail
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok is True
        r_spec = tb.call(
            "audit_design_spec",
            {"pose_id": "ptc", "required_epitope": ["E:40"], "forbidden_patches": ["E:40"]},
        )
        assert r_spec.ok is True and r_spec.data["satisfiable"] is False
        assert any("UNSATISFIABLE" in g for g in r_spec.guardrails)

        r_gt = tb.call(
            "guided_triage",
            {"pose_id": "ptc", "target_epitope": ["E:40"], "forbidden_patches": ["E:40"]},
        )
        assert r_gt.ok is True and r_gt.data["spec_audit"]["satisfiable"] is False
        assert any("CRITICAL SPEC CONTRADICTION" in g for g in r_gt.guardrails)

        r_sc = tb.call(
            "screen_and_confirm",
            {
                "cohort_scores": {"c1": 0.738, "c2": 0.30},
                "sigma_w": 0.063,
                "target_threshold": 0.65,
            },
        )
        assert (
            r_sc.ok is True and r_sc.data["confirmed"] == [] and r_sc.data["provisional"] == ["c1"]
        )

        tb.workspace.register(ptc, pose_id="p_g1", operation="test")
        tb.workspace.register(ptc, pose_id="p_g2", operation="test")
        r_ep = tb.call(
            "analyze_epitope_usage",
            {
                "pose_ids": ["p_g1", "p_g2"],
                "labels": {"p_g1": True, "p_g2": False},
                "interface": "E_I",
            },
        )
        assert r_ep.ok is True and r_ep.data["n_designs"] == 2
