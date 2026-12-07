"""Comprehensive tests for Demotic v0.6.0 campaign-decision capabilities:
1. Standardized CalibrationBench with SHA-256 manifest, AP, EF@k, tail precision
2. Self-declaring @metric taxonomy & role-aware veto vs rank certification
3. Target-calibrated Z-score, Empirical-Bayes hierarchical shrinkage, and LCB
4. Length-aware ConfidenceReport regime diagnostics (d0 floor & partner asymmetry)
5. Specificity margin (Delta_spec + bootstrap 95% CI + verdict)
6. Structured failure-mode bucketing & cohort bucket summary
7. Correlated-cluster submodular hit portfolio maximization P(>= 1 hit)
8. Successive-halving adaptive draw-allocation funnel (zero wasted draws)
9. Calibrated cross-predictor consensus (log-odds pooling + JS disagreement)
10. Monomer & bound-vs-unbound conformational pre-organization stability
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
BRS = FIXTURES / "1BRS.pdb"


class TestLengthAwareConfidenceAndSpecificity:
    def test_length_aware_confidence_regime_detects_d0_floor_and_asymmetry(self) -> None:
        # 1. Direct regime classifier checks
        reg_floor, hit, expl = dm.classify_confidence_regime(
            n_iface_a=6, n_iface_b=6, d0_ab=1.0, d0_ba=1.0, ipsae_ab=0.35, ipsae_ba=0.36
        )
        assert reg_floor == "d0_floor_biased" and hit is True and "floor" in expl

        reg_asym, hit_a, _ = dm.classify_confidence_regime(
            n_iface_a=20, n_iface_b=20, d0_ab=2.5, d0_ba=5.5, ipsae_ab=0.24, ipsae_ba=0.60
        )
        assert reg_asym == "asymmetric_length_biased" and hit_a is False

        reg_ok, hit_ok, _ = dm.classify_confidence_regime(
            n_iface_a=25, n_iface_b=25, d0_ab=3.5, d0_ba=3.8, ipsae_ab=0.72, ipsae_ba=0.74
        )
        assert reg_ok == "reliable" and hit_ok is False

        # 2. Real 2PTC complex (chain E=223 aa vs chain I=58 aa -> partner-length asymmetry)
        ptc = dm.Pose.from_file(PTC, device="cpu")
        n = ptc.n_residues
        pae = np.full((n, n), 4.5, dtype=np.float64)
        plddt = np.full(n, 88.0, dtype=np.float64)
        rep = dm.compute_interface_confidence(ptc, pae, plddt, "E_I")
        assert rep.n_interface_residues > 20
        assert rep.asymmetry_gap > 0.25
        assert rep.regime == "asymmetric_length_biased"

    def test_specificity_margin_with_bootstrap_ci_and_verdicts(self) -> None:
        # Selective binder with multi-draw samples
        rep_spec = dm.compute_specificity_margin(
            on_target=[0.81, 0.79, 0.83, 0.80, 0.82],
            off_targets={
                "paralog_1": [0.42, 0.45, 0.40, 0.44, 0.41],
                "paralog_2": [0.51, 0.49, 0.53, 0.50, 0.52],
            },
            metric_name="ipsae",
            higher_is_better=True,
            min_margin=0.15,
        )
        assert rep_spec.verdict == "specific"
        assert rep_spec.worst_off_target == "paralog_2"
        assert rep_spec.delta_spec == pytest.approx(0.30, abs=0.02)
        assert rep_spec.delta_spec_ci95 is not None and rep_spec.delta_spec_ci95[0] > 0.20

        # Promiscuous / off-target binder (lower-is-better dG example)
        rep_prom = dm.compute_specificity_margin(
            on_target=-18.0,
            off_targets={"off_A": -24.0, "off_B": -10.0},
            metric_name="dG_separated",
            higher_is_better=False,
        )
        assert rep_prom.verdict == "promiscuous_or_off_target"
        assert rep_prom.worst_off_target == "off_A"
        assert rep_prom.delta_spec == pytest.approx(-6.0)


class TestMonomerAndBoundVsUnboundStability:
    def test_bound_vs_unbound_preorganization_and_strain(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        # Identical extracted chain I as pre-organized unbound monomer -> CA RMSD == 0, dE_reorg == 0
        mono_exact = ptc.extract_chains(["I"], no_opt_h=True)
        mono_exact.name = "bpti_unbound"
        rep_pre = dm.analyze_bound_vs_unbound(ptc, mono_exact, "I")
        assert rep_pre.ca_rmsd_A == pytest.approx(0.0, abs=1e-4)
        assert rep_pre.tm_score == pytest.approx(1.0, abs=1e-4)
        assert rep_pre.reorganization_strain.unit == "REU"
        assert abs(rep_pre.reorganization_strain.value) < 1e-3

        # Perturbed unbound monomer (large induced fit -> high CA RMSD -> 'induced_fit_strain')
        mono_pert = mono_exact.clone()
        coords = mono_pert.coords.clone()
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 2.5, size=coords.shape).astype(np.float32)
        import torch

        mono_pert = mono_pert.with_coords(coords + torch.from_numpy(noise))
        mono_pert.name = "bpti_deformed"
        rep_def = dm.analyze_bound_vs_unbound(ptc, mono_pert, "I")
        assert rep_def.ca_rmsd_A > 2.0
        assert rep_def.verdict in {"induced_fit_strain", "unstable_monomer"}


class TestTaxonomyTargetCalibrationBenchAndConsensus:
    def test_metric_taxonomy_and_role_aware_veto_certification(self) -> None:
        # Built-in registry prevents BUNS misuse: delta_unsat_hbonds is declared role='veto'
        buns_spec = dm.METRIC_REGISTRY.get("delta_unsat_hbonds")
        assert buns_spec.tier == "binding" and buns_spec.role == "veto"

        local_reg = dm.MetricRegistry()

        @dm.metric(
            name="test_custom_buns_veto",
            tier="binding",
            role="veto",
            higher_is_better=False,
            default_veto_threshold=2.0,
            registry=local_reg,
        )
        def my_buns(x: float) -> float:
            return x

        # Controls all <= 2 (safe pass rate 100%); half of decoys have high BUNS (>2)
        veto_ok = dm.certify_metric(
            my_buns,
            controls=[0, 1, 1, 2, 0, 1, 2, 1],
            decoys=[1, 2, 4, 5, 6, 3, 2, 5],
        )
        assert isinstance(veto_ok, dm.VetoCertificationReport)
        assert veto_ok.verdict == "certified_veto"
        assert veto_ok.control_pass_rate == pytest.approx(1.0)
        assert veto_ok.decoy_reject_rate >= 0.50

        # Unsafe threshold that falsely kills >50% of true controls -> rejected!
        veto_unsafe = dm.certify_metric(
            my_buns,
            controls=[1, 2, 2, 2, 1, 2],
            decoys=[3, 4, 5, 6, 4, 5],
            veto_threshold=0.5,
        )
        assert isinstance(veto_unsafe, dm.VetoCertificationReport)
        assert veto_unsafe.verdict == "unsafe_high_false_veto"

    def test_target_z_hierarchical_shrinkage_and_lcb(self) -> None:
        rng = np.random.default_rng(42)
        decoys = rng.normal(0.35, 0.08, size=40)
        tz = dm.target_z_score(0.68, decoys, higher_is_better=True)
        assert tz.z_score > 3.5 and tz.robust_z_score > 3.0
        assert tz.empirical_p_value == pytest.approx(1.0 / 41.0)
        assert tz.verdict == "strong_hit"

        # Hierarchical shrinkage pulls high-SE estimate closer to prior than low-SE estimate
        shrunk = dm.hierarchical_shrinkage(
            {
                "well_measured": (0.80, 0.01),
                "noisy_single": (0.80, 0.25),
                "average_target": (0.50, 0.02),
                "weak_target": (0.30, 0.02),
            }
        )
        assert shrunk["well_measured"].shrinkage_weight > shrunk["noisy_single"].shrinkage_weight
        assert shrunk["noisy_single"].shrunk_mean < shrunk["well_measured"].shrunk_mean

        # LCB penalizes noisy candidate vs steady candidate with same mean
        steady = dm.lower_confidence_bound([0.70, 0.71, 0.69, 0.70, 0.70], higher_is_better=True)
        noisy = dm.lower_confidence_bound([0.45, 0.95, 0.50, 0.90, 0.70], higher_is_better=True)
        assert steady.mean == pytest.approx(noisy.mean, abs=1e-6)
        assert steady.bound > noisy.bound

    def test_calibration_bench_build_evaluate_and_manifest(self, tmp_path: Path) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        bench = dm.CalibrationBench.build(
            ptc,
            name="ptc_mini_bench",
            interface="E_I",
            kinds=("greasy_interface", "rigid_body"),
            n_per_kind=2,
            repack=False,
            seed=42,
        )
        assert len(bench.controls) == 1 and len(bench.decoys) == 4
        assert len(bench.bench_sha256) == 16

        ev = bench.evaluate(
            lambda p: dm.compute_shape_complementarity(p, ["E"], ["I"]).sc,
            metric_name="sc_value",
            higher_is_better=True,
            min_samples_per_class=1,
            n_bootstrap=200,
        )
        assert ev.bench_sha256 == bench.bench_sha256
        assert 0.0 <= ev.average_precision <= 1.0
        # Real physics proof: Sc separates rigid_body decoys cleanly (AUC == 1.0),
        # while greasy_interface decoys expose Sc's hydrophobicity blind spot!
        assert ev.certification.per_decoy_kind["rigid_body"].auc == pytest.approx(1.0)
        assert ev.top_k_hits[5] == 1

        m_path = bench.save_manifest(tmp_path / "bench_manifest.json")
        loaded = json.loads(m_path.read_text(encoding="utf-8"))
        assert loaded["bench_sha256"] == bench.bench_sha256

    def test_cross_predictor_consensus_calibrated_and_disagreement_flag(self) -> None:
        rng = np.random.default_rng(11)
        # Boltz-2 is systematically optimistic (+0.20 shift) vs AF3!
        cal_boltz = dm.fit_score_calibrator(rng.normal(0.85, 0.05, 30), rng.normal(0.55, 0.08, 30))
        cal_af3 = dm.fit_score_calibrator(rng.normal(0.65, 0.05, 30), rng.normal(0.35, 0.08, 30))

        # Both predictors agree this is a strong hit on their respective calibrated scales
        agree = dm.aggregate_predictor_consensus(
            {"boltz2": 0.86, "af3": 0.66},
            calibrators={"boltz2": cal_boltz, "af3": cal_af3},
            design_name="hit_1",
        )
        assert agree.mode == "calibrated_log_odds"
        assert agree.verdict == "consensus_high"
        assert agree.disagreement_flag is False
        assert agree.consensus_probability is not None and agree.consensus_probability > 0.80

        # Severe conflict: Boltz-2 loves it (0.88), AF3 hates it (0.30) -> MUST flag disagreement!
        conflict = dm.aggregate_predictor_consensus(
            {"boltz2": 0.88, "af3": 0.30},
            calibrators={"boltz2": cal_boltz, "af3": cal_af3},
            design_name="conflict_1",
        )
        assert conflict.disagreement_flag is True
        assert conflict.verdict == "predictor_disagreement"
        assert conflict.js_divergence is not None and conflict.js_divergence > 0.15


class TestFailureBucketsPortfolioAndFunnel:
    def test_failure_mode_bucketing_and_cohort_summary(self) -> None:
        # 1. Drifts off epitope
        b_drift = dm.diagnose_failure_bucket(design_name="d_drift", epitope_rmsd_A=7.5)
        assert b_drift.primary_bucket == "drifts_off_epitope"

        # 2. High variance unstable
        b_var = dm.diagnose_failure_bucket(
            design_name="d_var",
            epitope_rmsd_A=1.2,
            confidence_samples=[0.40, 0.78, 0.45, 0.82, 0.50],
        )
        assert b_var.primary_bucket == "high_variance_unstable"

        # 3. Specificity veto
        spec_bad = dm.compute_specificity_margin(0.50, {"off1": 0.70})
        b_spec = dm.diagnose_failure_bucket(
            design_name="d_spec",
            epitope_rmsd_A=1.0,
            specificity=spec_bad,
        )
        assert b_spec.primary_bucket == "developability_or_specificity_veto"

        # 4. Passes all
        b_ok = dm.diagnose_failure_bucket(
            design_name="d_ok",
            epitope_rmsd_A=1.1,
            confidence_samples=[0.78, 0.79, 0.77, 0.80],
        )
        assert b_ok.primary_bucket == "passes_all"

        summary = dm.summarize_cohort_buckets([b_drift, b_var, b_spec, b_ok])
        assert summary["n_designs"] == 4 and summary["n_passing"] == 1

    def test_correlated_submodular_hit_portfolio_beats_clone_selection(self) -> None:
        # 3 near-clones (sim=0.95) with p=0.55 vs 2 orthogonal scaffolds (sim=0.10) with p=0.45 & 0.40
        p_hit = {"c1_a": 0.55, "c1_b": 0.54, "c1_c": 0.53, "c2": 0.45, "c3": 0.40}
        sim = np.array(
            [
                [1.00, 0.95, 0.95, 0.10, 0.10],
                [0.95, 1.00, 0.95, 0.10, 0.10],
                [0.95, 0.95, 1.00, 0.10, 0.10],
                [0.10, 0.10, 0.10, 1.00, 0.10],
                [0.10, 0.10, 0.10, 0.10, 1.00],
            ]
        )
        port = dm.select_hit_portfolio(
            p_hit, k=3, similarity_matrix=sim, cluster_threshold=0.60, correlation=0.90
        )
        assert port.n_clusters == 3
        chosen = [s.name for s in port.selected]
        # Portfolio MUST pick one from each distinct cluster (c1_a, c2, c3) instead of 3 clones of c1!
        assert chosen == ["c1_a", "c2", "c3"]
        assert port.prob_at_least_one_hit > 0.80
        assert "Wet-Lab Hit Portfolio" in port.to_markdown()

    def test_successive_halving_funnel_reuses_draws_and_saves_compute(self) -> None:
        # 16 candidates with true quality 0.1..0.95 + small deterministic noise per seed
        true_q = {f"d{i:02d}": 0.10 + 0.055 * i for i in range(16)}

        def draw_fn(q: float, seed: int) -> float:
            r = np.random.default_rng(seed)
            return float(q + r.normal(0.0, 0.02))

        funnel = dm.SuccessiveHalvingFunnel(
            draw_fn,
            rungs=[
                dm.FunnelRung("coarse", total_draws=1),
                dm.FunnelRung("medium", total_draws=3),
                dm.FunnelRung("fine", total_draws=8, keep_top_k=3),
            ],
            eta=2.0,
            higher_is_better=True,
            rank_by="lcb",
        )
        res = funnel.run(true_q)
        assert len(res.finalists) == 3
        # Top candidate d15 must survive into final 3!
        assert "d15" in res.finalists
        # Finalists have exactly 8 draws (reused earlier draws, never re-computed!)
        assert all(len(res.all_draws[cid]) == 8 for cid in res.finalists)
        # Massive compute savings vs 16 * 8 = 128 uniform draws
        assert res.uniform_draws_equivalent == 128
        assert res.total_draws_used < 60
        assert res.compute_savings_factor > 2.0
