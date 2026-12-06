"""Comprehensive v0.9.0 Epistemic Precision, Joint-Verified Repair, Order-Invariant Copula,
VoI Planning, Noise-Aware Funnels, Ceiling Probes, Mutant Panels, and Assay Routing Tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"
MEL = FIXTURES / "1MEL.pdb"
VFB = FIXTURES / "1VFB.pdb"


class TestOrderInvariantCopulaAndVerifiedRepair:
    """Tests for exact order-invariant Gaussian copula portfolio & joint-verified repair."""

    def test_gaussian_copula_joint_probability_is_strictly_order_invariant(self) -> None:
        probs = np.array([0.62, 0.48, 0.35, 0.25])
        sim = np.array(
            [
                [1.0, 0.85, 0.20, 0.10],
                [0.85, 1.0, 0.25, 0.15],
                [0.20, 0.25, 1.0, 0.70],
                [0.10, 0.15, 0.70, 1.0],
            ]
        )
        p_orig = dm.evaluate_joint_hit_probability(probs, sim, correlation=0.85)
        for perm in ([3, 1, 0, 2], [2, 3, 1, 0], [1, 0, 3, 2]):
            p_perm = dm.evaluate_joint_hit_probability(
                probs[perm], sim[np.ix_(perm, perm)], correlation=0.85
            )
            assert p_perm == pytest.approx(p_orig, abs=1e-12)

        # Exact analytical boundary checks: rho=0 -> independent, rho=1 & sim=1 -> max(p)
        p_ind = dm.evaluate_joint_hit_probability(probs, sim, correlation=0.0)
        assert p_ind == pytest.approx(1.0 - float(np.prod(1.0 - probs)), abs=1e-12)
        p_clone = dm.evaluate_joint_hit_probability(probs, np.ones((4, 4)), correlation=1.0)
        assert p_clone == pytest.approx(0.62, abs=1e-12)

        # Portfolio selector explicitly declares Gaussian copula model & expected hits = sum(p_i)
        rep = dm.select_hit_portfolio(
            {"a": 0.62, "b_clone": 0.60, "c_distinct": 0.55},
            k=2,
            similarity_matrix=np.array([[1.0, 0.98, 0.05], [0.98, 1.0, 0.05], [0.05, 0.05, 1.0]]),
            correlation=0.90,
        )
        assert [s.name for s in rep.selected] == ["a", "c_distinct"]
        assert rep.joint_model == "gaussian_copula_sobol_qmc"
        assert rep.expected_hits == pytest.approx(0.62 + 0.55)

    def test_design_repairer_joint_verification_and_provenance(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        rep = dm.DesignRepairer(max_sites=2, max_mutations_to_apply=2, n_replicates=1).repair(ubq)
        assert rep.joint_verified is True
        assert rep.provenance is not None
        assert rep.after_diagnosis.n_fail <= rep.before_diagnosis.n_fail
        assert "joint_verified" in rep.to_dict()


class TestDurableStateIntegrityAndMolecularSystem:
    """Tests for StagePipeline output integrity, Workspace snapshots, EvidenceClaim & MolecularSystem."""

    def test_stage_pipeline_composite_dependency_and_tamper_detection(self, tmp_path: Path) -> None:
        pipe = dm.StagePipeline(tmp_path, tag="exp_v09")
        calls = 0

        def _compute() -> dict[str, int]:
            nonlocal calls
            calls += 1
            return {"score": 42}

        val1, rec1 = pipe.run_stage("s1", _compute, inputs={"x": 1}, params={"lr": 0.01})
        assert val1 == {"score": 42} and not rec1.from_cache and calls == 1

        # Same inputs + same params -> cache hit
        val2, rec2 = pipe.run_stage("s1", _compute, inputs={"x": 1}, params={"lr": 0.01})
        assert rec2.from_cache and calls == 1

        # Changed params -> cache miss (re-runs!)
        val3, rec3 = pipe.run_stage("s1", _compute, inputs={"x": 1}, params={"lr": 0.05})
        assert not rec3.from_cache and calls == 2

        # Tamper with cached JSON on disk -> MUST raise StageIntegrityError!
        Path(rec3.output_path).write_text(json.dumps({"score": 9999}), encoding="utf-8")
        with pytest.raises(dm.StageIntegrityError):
            pipe.run_stage("s1", _compute, inputs={"x": 1}, params={"lr": 0.05})

    def test_workspace_save_and_load_snapshot_roundtrip(self, tmp_path: Path) -> None:
        ws = dm.AgentWorkspace(default_device="cpu")
        ptc = dm.Pose.from_file(PTC, device="cpu")
        n = ptc.n_residues
        pred = dm.PredictedComplex(
            pose=ptc,
            pae=np.full((n, n), 4.0, dtype=np.float32),
            plddt=np.full(n, 88.0, dtype=np.float32),
            source="boltz2",
            iptm=0.82,
        )
        ws.register(pred, pose_id="ptc_pred", operation="load_boltz")
        snap_dir = ws.save_snapshot(tmp_path / "ws_snap")

        restored = dm.AgentWorkspace.load_snapshot(snap_dir, device="cpu")
        assert len(restored.list_poses()) == 1
        assert len(restored.ledger()) == 1
        r_pred = restored.get_prediction("ptc_pred")
        assert r_pred is not None and r_pred.pae is not None and r_pred.iptm == pytest.approx(0.82)

    def test_evidence_claims_and_molecular_system_semantics(self) -> None:
        # All-optimized claims trigger Goodhart's Law warning
        c1 = dm.EvidenceClaim(
            "ipsae_min",
            0.82,
            "score",
            kind="predictor_confidence",
            validation_scope="synthetic_decoys_only",
            status="supported",
            optimized_by_generator=True,
        )
        audit1 = dm.audit_evidence_claims([c1])
        assert audit1.n_independent_claims == 0
        assert any("Goodhart" in w for w in audit1.warnings)
        assert not c1.supports_prospective_probability

        c2 = dm.EvidenceClaim(
            "spr_pred",
            0.75,
            "prob",
            kind="calibrated_assay_prediction",
            validation_scope="prospective_wet_lab",
            status="supported",
            optimized_by_generator=False,
        )
        assert c2.supports_prospective_probability
        audit2 = dm.audit_evidence_claims([c1, c2])
        assert audit2.overall_status == "supported"

        # MolecularSystem distinguishes uncalibrated structure collections from validated distributions
        ptc = dm.Pose.from_file(PTC, device="cpu")
        sys_obj = dm.MolecularSystem(
            "trypsin_bpti",
            [
                dm.MolecularState("ph74", ptc, role="bound", condition=dm.AssayCondition(ph=7.4)),
                dm.MolecularState(
                    "ph55", ptc, role="endosomal", condition=dm.AssayCondition(ph=5.5)
                ),
            ],
        )
        srep = sys_obj.audit()
        assert srep.distribution_status == "uncalibrated_structure_collection"
        assert srep.has_multiple_conditions is True
        assert srep.backend_support["mlip_universal"]["supported"] is True


class TestVoIPlannerPolicyRequirementsAndDBTL:
    """Tests for VoI Knowledge Gradient planner, Goodhart SelectionPolicy, Requirements, DBTL & Correction."""

    def test_voi_planner_rejects_irrelevant_uncertain_candidate_and_stops(self) -> None:
        # weak_uncertain has HUGE uncertainty (0.40) but is far below leader -> EVPPI ~ 0!
        beliefs = [
            dm.CandidateBelief("leader", mean_utility=0.72, std_utility=0.10),
            dm.CandidateBelief("contender", mean_utility=0.69, std_utility=0.14),
            dm.CandidateBelief("weak_uncertain", mean_utility=0.05, std_utility=0.40),
        ]
        actions = [
            dm.ActionSpec(
                "a_leader", "compute_md", "leader", cost_usd=5.0, measurement_noise_std=0.04
            ),
            dm.ActionSpec(
                "a_contender", "compute_md", "contender", cost_usd=5.0, measurement_noise_std=0.04
            ),
            dm.ActionSpec(
                "a_weak", "compute_md", "weak_uncertain", cost_usd=5.0, measurement_noise_std=0.04
            ),
        ]
        plan = dm.plan_next_action(beliefs, actions, budget_usd=50.0)
        assert plan.should_stop is False
        assert plan.recommended_action is not None
        assert plan.recommended_action.action.candidate_id == "contender"
        # Weak uncertain candidate ranks LAST despite having the largest raw std!
        assert plan.ranked_actions[-1].action.candidate_id == "weak_uncertain"

        # Stopping rule triggers cleanly when cost is prohibitive relative to VoI
        stop_plan = dm.plan_next_action(
            beliefs, actions, budget_usd=50.0, min_voi_per_effective_cost=10.0
        )
        assert stop_plan.should_stop is True and stop_plan.stop_reason is not None

    def test_condition_fragility_and_orthogonal_acceptance_policy(self) -> None:
        frag = dm.check_ranking_fragility(
            {
                "pH_7.4": {"robust_1": 0.90, "fragile_2": 0.85, "mid_3": 0.60, "low_4": 0.20},
                "pH_5.5": {"robust_1": 0.88, "fragile_2": 0.25, "mid_3": 0.78, "low_4": 0.22},
            },
            top_k=2,
        )
        assert "robust_1" in frag.robust_core_candidates
        assert "fragile_2" in frag.fragile_candidates

        # Orthogonal acceptance policy rejects +0.10 ipSAE that regresses Sc (Goodhart guard!)
        policy = dm.SelectionPolicy(
            primary_rules=(dm.MetricRule("ipsae_min", "max", min_gain=0.05),),
            orthogonal_rules=(
                dm.MetricRule("sc_value", "max", max_regression=0.02),
                dm.MetricRule("dG_separated", "min", max_regression=1.0),
            ),
            vetoes=(dm.VetoRule("clashscore", "<=", 15.0),),
            require_n_orthogonal_non_regressing=2,
        )
        bad_dec = dm.accept_improvement(
            baseline={
                "ipsae_min": 0.70,
                "sc_value": 0.72,
                "dG_separated": -28.0,
                "clashscore": 4.0,
            },
            candidate={
                "ipsae_min": 0.81,
                "sc_value": 0.58,
                "dG_separated": -27.5,
                "clashscore": 4.5,
            },
            policy=policy,
        )
        assert bad_dec.accepted is False
        assert bad_dec.goodhart_warning is True

        good_dec = dm.accept_improvement(
            baseline={
                "ipsae_min": 0.70,
                "sc_value": 0.72,
                "dG_separated": -28.0,
                "clashscore": 4.0,
            },
            candidate={
                "ipsae_min": 0.78,
                "sc_value": 0.74,
                "dG_separated": -30.5,
                "clashscore": 4.2,
            },
            policy=policy,
        )
        assert good_dec.accepted is True and good_dec.goodhart_warning is False

    def test_requirement_compiler_frozen_dbtl_hypotheses_and_bounded_correction(
        self, tmp_path: Path
    ) -> None:
        # 1. Requirement compiler separates computable vs experimental-only endpoints
        plan = dm.compile_requirements(
            "recycling_ab",
            [
                dm.BehavioralRequirement(
                    "r1",
                    "Bind tightly at pH 7.4",
                    "dG_separated",
                    "<=",
                    -25.0,
                    "REU",
                    recommended_engine="InterfaceAnalyzer",
                ),
                dm.BehavioralRequirement(
                    "r2",
                    "Release at pH 5.5",
                    "ddg_ph_switch",
                    ">=",
                    0.5,
                    "kcal/mol",
                    recommended_engine="analyze_ph_switch",
                ),
                dm.BehavioralRequirement(
                    "r3",
                    "In-vivo serum half-life",
                    "half_life_days",
                    ">=",
                    14.0,
                    "days",
                    evaluable_in_silico=False,
                    required_experiment="FcRn_PK_study",
                ),
            ],
        )
        ev = plan.evaluate_candidate({"dG_separated": -30.0, "ddg_ph_switch": 1.2})
        assert ev["overall_status"] == "ready_for_experiment"
        assert ev["n_needs_experiment"] == 1

        # 2. Rich DBTL outcomes exclude failed_expression & evaluate frozen zero-leakage snapshot
        ledger = dm.DBTLLedger(tmp_path / "rich_dbtl.jsonl")
        for did, feat in [("d1", 0.8), ("d2", 0.75), ("d3", 0.25), ("d4", 0.20)]:
            ledger.register_design(did, features={"score": feat})
        snap = ledger.freeze_predictions(
            round_id=0,
            assay_name="spr_kd",
            predicted_hit_probabilities={"d1": 0.90, "d2": 0.80, "d3": 0.15, "d4": 0.10},
        )
        ledger.record_assay("d1", "spr_kd", 10.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay("d2", "spr_kd", 25.0, higher_is_better=False, hit_threshold=100.0)
        ledger.record_assay(
            "d3",
            "spr_kd",
            10000.0,
            higher_is_better=False,
            censoring="right_censored",
            hit_threshold=100.0,
        )
        ledger.record_assay(
            "d4", "spr_kd", 0.0, outcome_status="failed_expression", higher_is_better=False
        )
        feval = ledger.evaluate_frozen_predictions(snap.snapshot_id)
        assert feval.n_evaluated == 3 and feval.n_excluded_non_binding == 1
        assert feval.brier_score < 0.05

        # 3. Bayesian competing failure hypotheses update cleanly
        hyps = [
            dm.FailureHypothesis(
                "poor_expr", "Failed expression", 0.5, discriminating_test="SDS-PAGE"
            ),
            dm.FailureHypothesis("weak_bind", "Weak binding", 0.5, discriminating_test="SPR"),
        ]
        post = dm.update_hypotheses(
            hyps, {"poor_expr": 0.9, "weak_bind": 0.1}, observation_label="No band on SDS-PAGE"
        )
        assert post[0].hypothesis_id == "poor_expr" and post[0].probability == pytest.approx(0.9)

        # 4. BoundedPhysicsCorrection promotes when LOO improves & reverts outside domain
        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(20, 2))
        y_base = rng.normal(-20.0, 2.0, size=20)
        y_exp = y_base + 2.5 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.15, size=20)
        corr = dm.BoundedPhysicsCorrection(ridge_lambda=0.5)
        fit_rep = corr.fit(X, y_base, y_exp, feature_names=("f0", "f1"))
        assert fit_rep.promoted is True and fit_rep.loo_corrected_rmse < fit_rep.baseline_rmse
        in_pred = corr.predict_one([0.5, -0.5], baseline_value=-20.0)
        assert in_pred.in_applicability_domain and not in_pred.used_baseline_fallback
        ood_pred = corr.predict_one([50.0, -50.0], baseline_value=-20.0)
        assert (
            not ood_pred.in_applicability_domain
            and ood_pred.used_baseline_fallback
            and ood_pred.correction_delta == 0.0
        )


class TestNoiseAwareFunnelCeilingMutantPanelAndRouting:
    """Tests for P0-1 noise-aware funnel, P1-3 ceiling probe, P1-4 mutant panel, P2-5/6 bench, P3-7 routing."""

    def test_noise_aware_funnel_plan_exposes_1draw_wipeout_and_fixes_it(self) -> None:
        # Naive 1-draw triage with theta=0.70, true_mean=0.74, sigma_w=0.063 -> high FNR (~26%)!
        naive_plan = dm.plan_funnel(
            [dm.FunnelRung("naive_r1", total_draws=1, threshold=0.70, acceptance="mean")],
            true_positive_mean=0.74,
            sigma_w=0.063,
        )
        assert naive_plan.rungs[0].rung_fnr > 0.22
        assert len(naive_plan.warnings) >= 1

        # Noise-aware rung: threshold - 1.65 * sigma_w under any_max cuts FNR to < 2%!
        safe_plan = dm.plan_funnel(
            [
                dm.FunnelRung(
                    "r1_any",
                    total_draws=2,
                    threshold=0.70,
                    acceptance="any_max",
                    sigma_w=0.063,
                    z_margin=1.65,
                ),
                dm.FunnelRung(
                    "r2_mean",
                    total_draws=5,
                    threshold=0.70,
                    acceptance="mean",
                    sigma_w=0.063,
                    z_margin=0.5,
                ),
            ],
            true_positive_mean=0.74,
            sigma_w=0.063,
        )
        assert safe_plan.rungs[0].rung_fnr < 0.02
        assert safe_plan.expected_cumulative_recall > 0.90

    def test_ceiling_probe_small_sample_bench_and_difficulty_strata(self) -> None:
        # Positive control only reaches 0.61 -> flags assay_ceiling_limited!
        probe_lim = dm.ceiling_probe([0.58, 0.61, 0.63, 0.60, 0.62], target_threshold=0.75)
        assert probe_lim.verdict == "assay_ceiling_limited"
        assert probe_lim.achievable_threshold < 0.65

        probe_ok = dm.ceiling_probe(
            [0.81, 0.84, 0.82, 0.83], target_threshold=0.75, target_plddt=[92.0, 90.0]
        )
        assert probe_ok.verdict == "assay_ready"

        # Small-sample bench (2 positives) MUST report underpowered & high min_detectable_auc!
        assert dm.min_detectable_auc(2, 10) >= 0.95
        assert dm.min_detectable_auc(30, 30) < 0.72

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        items = [
            dm.BenchItem("p1", ubq, label=1, kind="pos", sha256="a1", stratum="design_vs_design"),
            dm.BenchItem("p2", ubq, label=1, kind="pos", sha256="a2", stratum="design_vs_design"),
            dm.BenchItem("n1", ubq, label=0, kind="neg", sha256="b1", stratum="design_vs_design"),
            dm.BenchItem("n2", ubq, label=0, kind="neg", sha256="b2", stratum="design_vs_design"),
            dm.BenchItem("n3", ubq, label=0, kind="neg", sha256="b3", stratum="native_vs_native"),
        ]
        bench = dm.CalibrationBench("tiny_stratified", items)
        ev = bench.evaluate(lambda p: float(p.n_residues), higher_is_better=True)
        assert ev.is_underpowered is True
        assert ev.to_dict()["verdict"] == "underpowered"
        assert "design_vs_design" in ev.per_stratum

    def test_mutant_depth_panel_and_predictor_sensitivity_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        panel = dm.mutant_panel(
            ptc,
            interface="E_I",
            depths=(1, 3),
            kinds=("ala", "charge_reversal"),
            repack=False,
        )
        assert len(panel) == 4
        # Synthetic predictor exhibiting single-mutant insensitivity artifact (depth-1 drops 0.01, depth-3 drops 0.35)
        scores_by_name = {
            ptc.name: 0.82,
            **{it.pose.name: (0.81 if it.depth == 1 else 0.45) for it in panel},
        }
        sens = dm.predictor_sensitivity(
            lambda p: scores_by_name[p.name], ptc, panel, higher_is_better=True
        )
        assert sens.single_mutant_insensitive is True
        assert sens.collapse_depth == 3
        assert sens.depth_monotonicity_spearman > 0.70

    def test_assay_routing_advisor_and_four_new_v09_agent_tools(self, tmp_path: Path) -> None:
        # 1. 75-aa miniprotein MUST route to oligo_pool_display (NOT SPPS!)
        r_mini = dm.route_to_assay("A" * 75)
        assert (
            r_mini.modality == "miniprotein_binder" and r_mini.primary_route == "oligo_pool_display"
        )

        # 2. 20-aa cyclic peptide -> SPPS
        r_pep = dm.route_to_assay("ACDEFGHIKLMNPQRSTVWC", is_cyclic=True)
        assert r_pep.primary_route == "spps_chemical"

        # 3. Real 1MEL VHH & 1VFB Fv crystal poses
        r_vhh = dm.route_to_assay(dm.Pose.from_file(MEL, chains=["A"], device="cpu"))
        assert r_vhh.modality == "vhh_nanobody"
        r_fv = dm.route_to_assay(dm.Pose.from_file(VFB, chains=["A", "B"], device="cpu"))
        assert (
            r_fv.modality == "paired_antibody_fv_igg" and r_fv.primary_route == "mammalian_cho_hek"
        )

        # 4. Verify all 4 v0.9.0 MCP/Agent tools are present in the toolbox
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 32
        assert tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"}).ok
        assert tb.call("route_to_assay", {"pose_id": "ubq"}).ok
        assert tb.call(
            "plan_next_action",
            {
                "candidates": [
                    {"candidate_id": "c1", "mean_utility": 0.70, "std_utility": 0.12},
                    {"candidate_id": "c2", "mean_utility": 0.68, "std_utility": 0.15},
                ],
                "actions": [
                    {
                        "action_id": "m2",
                        "action_kind": "compute_md",
                        "candidate_id": "c2",
                        "cost_usd": 4.0,
                    }
                ],
            },
        ).ok
        assert (
            tb.call(
                "accept_improvement",
                {
                    "baseline": {"ipsae": 0.70, "sc": 0.70},
                    "candidate": {"ipsae": 0.78, "sc": 0.73},
                    "primary_rules": [{"name": "ipsae", "direction": "max", "min_gain": 0.05}],
                    "orthogonal_rules": [
                        {"name": "sc", "direction": "max", "max_regression": 0.01}
                    ],
                },
            ).data["accepted"]
            is True
        )
        r_save = tb.call("save_workspace", {"directory": str(tmp_path / "agent_snap")})
        assert r_save.ok and (tmp_path / "agent_snap" / "workspace.json").is_file()
