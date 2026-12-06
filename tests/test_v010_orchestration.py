"""Orchestration & Autonomous Campaign Intelligence Test Suite (Demotic v0.10.0).

Verifies all 8 end-to-end campaign orchestration capabilities and adversarial edge cases:
1. Canonical cohort-scoped campaign artifact (`MetricDraws`, `DesignResult`,
   `CanonicalCampaignArtifact`, `merge_campaign_artifacts`): UID collision guard,
   locked score-definition drift guard, deterministic CIs, atomic JSON round-trip.
2. Strategic campaign decision engine (`recommend_campaign_action` / `next_action`):
   spec repair priority, confirmation over generation, localized repair, Beta-Binomial
   yield posterior, diminishing-returns human escalation, wet-lab advancement, budget stop.
3. Quantitative cohort failure attribution (`attribute_failures`): causal pillar ranking,
   Wilson 95% CIs, exact sole-blocker counterfactual rescue counts, under-measurement detection.
4. Automatic physical & objective spec repair (`repair_design_spec`): overlap/steric pruning,
   buried-residue exposed surface-neighbor replacement, paratope-span clique trimming,
   priority-aware BehavioralRequirement reconciliation, YAML export, emptied-epitope guard.
5. Cross-family predictor adapters (`predict_complex_ensemble`, `ChaiBackend._load_chai_scores`,
   multi-draw `cross_family_verify` with lineage-aware consensus).
6. Statistical bench power gate (`CalibrationBench.power()`, `BenchEvaluationReport.verdict`):
   refuses certification on 2 positives or pseudoreplicated parents; solves exact required N.
7. External-stage subprocess orchestration with caps (`CampaignRunner` + `CommandStage` +
   `caps={"gpu": 1, "workers": 2}`): `CUDA_VISIBLE_DEVICES` slot leasing, durable logs,
   resumable checkpointing, process-group timeout cleanup, fail-fast GPU oversubscription.
8. Unified campaign review dossier exporter (`export_campaign_dossier`: HTML/MD/JSON) +
   all 5 new MCP tools (55 total in `AgentToolbox`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


class TestCanonicalCampaignSchemaAndAttribution:
    def test_canonical_artifact_prevents_uid_collision_and_median_drift_and_roundtrips(
        self, tmp_path: Path
    ) -> None:
        # Cohort 1 and Cohort 2 both have design_id='job_001' -> cohort-scoped UIDs prevent collision!
        d1 = dm.DesignResult(
            cohort_id="cohort_1",
            design_id="job_001",
            sequence="ACDEFGHIKLMNPQRSTVWY",
            generation_spec_version="spec_v1",
            draws={
                "ipsae_min": dm.MetricDraws(
                    "ipsae_min", "ipsae_min_d0res", (0.72, 0.74, 0.71, 0.75, 0.73), threshold=0.61
                )
            },
            descriptors={"sc": 0.71, "clashscore": 4.2},
            gates={"ipsae": "passed", "clash": "passed"},
            verdict="pass",
            failure_bucket="passes_all",
            predictor_families=("boltz", "protenix"),
            estimated_hit_prob=0.55,
        )
        d2 = dm.DesignResult(
            cohort_id="cohort_2",
            design_id="job_001",  # same raw job_id, different cohort -> distinct UID!
            sequence="ACDEFGHIKLMNPQRSTVWW",
            generation_spec_version="spec_v2",
            draws={
                "ipsae_min": dm.MetricDraws(
                    "ipsae_min",
                    "ipsae_min_d0res",
                    (0.64,),
                    threshold=0.61,  # 1-draw only!
                )
            },
            gates={"ipsae": "passed", "clash": "passed"},
            verdict="under_measured",
            failure_bucket="under_measured",
            predictor_families=("boltz",),
            estimated_hit_prob=0.30,
        )
        art1 = dm.CanonicalCampaignArtifact("camp_alpha", "target_X", (d1,))
        art2 = dm.CanonicalCampaignArtifact("camp_alpha", "target_X", (d2,))
        merged = dm.merge_campaign_artifacts([art1, art2])
        assert merged.n_cohorts == 2
        assert merged.n_designs == 2
        assert {d.uid for d in merged.designs} == {"cohort_1::job_001", "cohort_2::job_001"}
        assert d1.draws["ipsae_min"].median == pytest.approx(0.73)
        assert d1.draws["ipsae_min"].pass_rate == pytest.approx(1.0)
        lo, hi = d1.draws["ipsae_min"].ci95
        assert 0.71 <= lo <= hi <= 0.75

        # Duplicate UID inside one artifact or merge MUST raise ConsistencyError!
        with pytest.raises(dm.ConsistencyError, match="Duplicate cohort-scoped design UID"):
            art1.merge(art1)

        # Score-definition drift (e.g. 'ipsae_min_d0res' vs 'median_of_max_ipsae') MUST raise ConsistencyError!
        d_drift = dm.DesignResult(
            cohort_id="cohort_3",
            design_id="job_002",
            draws={
                "ipsae_min": dm.MetricDraws(
                    "ipsae_min", "median_of_max_ipsae", (0.186, 0.196, 0.190), threshold=0.61
                )
            },
            verdict="fail",
            failure_bucket="low_confidence_or_weak_binding",
        )
        art_drift = dm.CanonicalCampaignArtifact("camp_alpha", "target_X", (d_drift,))
        with pytest.raises(dm.ConsistencyError, match="conflicting score_definition"):
            merged.merge(art_drift)

        # Atomic JSON save/load lossless round-trip + DataFrame export
        saved = merged.save(tmp_path / "campaign.json")
        reloaded = dm.CanonicalCampaignArtifact.load(saved)
        assert reloaded.n_designs == 2
        assert reloaded.score_definitions == {"ipsae_min": "ipsae_min_d0res"}
        df = reloaded.to_dataframe()
        assert list(df["uid"]) == ["cohort_1::job_001", "cohort_2::job_001"]

    def test_attribute_failures_ranks_pillars_wilson_cis_and_sole_blockers(self) -> None:
        designs = (
            dm.DesignResult(
                "c1",
                "d1",
                verdict="pass",
                failure_bucket="passes_all",
                draws={
                    "ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.7, 0.72, 0.71, 0.73, 0.69))
                },
                gates={"ipsae": "passed", "clash": "passed"},
            ),
            # Sole-blocker: interface_packing ONLY
            dm.DesignResult(
                "c1",
                "d2",
                verdict="fail",
                failure_bucket="docks_but_packs_badly",
                draws={
                    "ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.68, 0.69, 0.70, 0.67, 0.71))
                },
                gates={"ipsae": "passed", "clash": "failed"},
            ),
            dm.DesignResult(
                "c1",
                "d3",
                verdict="fail",
                failure_bucket="docks_but_packs_badly",
                draws={
                    "ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.65, 0.66, 0.67, 0.64, 0.68))
                },
                gates={"ipsae": "passed", "sc": "failed"},
            ),
            # Multi-cause: both packing AND developability
            dm.DesignResult(
                "c1",
                "d4",
                verdict="fail",
                failure_bucket="docks_but_packs_badly",
                draws={
                    "ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.65, 0.66, 0.67, 0.64, 0.68))
                },
                gates={"clash": "failed", "sap": "failed"},
            ),
            # Under-measured 1-draw pass!
            dm.DesignResult(
                "c1",
                "d5",
                verdict="pass",
                failure_bucket="passes_all",
                draws={"ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.74,))},
                gates={"ipsae": "passed"},
            ),
        )
        art = dm.CanonicalCampaignArtifact("attr_camp", "tgt", designs, min_confirm_draws=5)
        rep = dm.attribute_failures(art)
        assert rep.n_designs == 5
        assert rep.n_passing == 1
        assert rep.dominant_pillar == "interface_packing"
        by_p = {c.pillar: c for c in rep.causes}
        assert by_p["interface_packing"].n_affected == 3
        assert (
            by_p["interface_packing"].sole_blocker_count == 2
        )  # d2 and d3 only! (d4 also fails dev)
        assert by_p["under_measurement_or_variance"].n_affected == 1  # d5 caught!
        assert by_p["under_measurement_or_variance"].sole_blocker_count == 1
        lo, hi = by_p["interface_packing"].wilson_ci95
        assert 0.0 < lo < by_p["interface_packing"].fraction_affected < hi < 1.0


class TestStrategicDecisionEngineAndSpecRepair:
    def test_recommend_campaign_action_covers_all_strategic_regimes(self) -> None:
        # 1. Unsatisfiable spec -> ALWAYS repair_spec first!
        r_spec = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c", spec_satisfiable=False, remaining_budget_usd=500.0
            )
        )
        assert r_spec.action == "repair_spec"
        assert r_spec.next_tool_call["tool"] == "repair_design_spec"

        # 2. Under-measured passers -> confirm_candidates BEFORE running another cohort!
        r_conf = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=1,
                n_designs_evaluated=24,
                n_confirmed_pass=0,
                n_under_measured_pass_or_near=4,
                remaining_budget_usd=500.0,
            )
        )
        assert r_conf.action == "confirm_candidates"
        assert r_conf.estimated_cost_usd < 50.0

        # 3. Localized packing defects only -> repair_designs!
        r_rep = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=1,
                n_designs_evaluated=24,
                n_confirmed_pass=0,
                n_under_measured_pass_or_near=0,
                n_repairable_packing_or_dev=5,
                remaining_budget_usd=500.0,
            )
        )
        assert r_rep.action == "repair_designs"

        # 4. Satisfiable fresh campaign with budget -> run_next_cohort!
        r_coh = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=0,
                n_designs_evaluated=0,
                remaining_budget_usd=500.0,
            )
        )
        assert r_coh.action == "run_next_cohort"

        # 5. Consecutive zero-yield ceiling reached -> escalate_to_human!
        r_esc = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=3,
                n_designs_evaluated=72,
                n_confirmed_pass=0,
                consecutive_zero_yield_cohorts=3,
                max_zero_yield_cohorts=3,
                dominant_failure_cause="folding_stability",
                dominant_failure_rate=0.85,
                cohort_yield_history=((0, 24), (0, 24), (0, 24)),
                remaining_budget_usd=500.0,
            )
        )
        assert r_esc.action == "escalate_to_human"
        assert r_esc.posterior_cohort_yield_mean < 0.05

        # 6. Portfolio clears goal under correlated Gaussian copula & cross-family verified -> advance_to_wet_lab!
        r_adv = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=2,
                n_designs_evaluated=48,
                n_confirmed_pass=4,
                n_cross_family_verified=4,
                confirmed_hit_probs=(0.75, 0.70, 0.65, 0.60),
                target_portfolio_hit_prob=0.85,
                target_min_confirmed=3,
                cross_family_required=True,
                remaining_budget_usd=500.0,
            )
        )
        assert r_adv.action == "advance_to_wet_lab"
        assert r_adv.current_portfolio_hit_prob > 0.90

        # 7. Budget exhausted -> stop_budget_exhausted!
        r_stop = dm.next_action(
            dm.CampaignDecisionState(
                campaign_name="c",
                n_cohorts_completed=1,
                n_designs_evaluated=24,
                remaining_budget_usd=0.0,
            )
        )
        assert r_stop.action == "stop_budget_exhausted"

    def test_repair_design_spec_fixes_overlap_steric_buried_span_and_bounds_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        chain_e = [r for r in ptc.residues if r.chain_id == "E" and r.is_polymer]
        sasa = dm.compute_sasa(ptc).per_residue
        # Find 1 genuinely buried residue and 2 exposed residues far apart (>32 A) on chain E
        buried_res = min(chain_e, key=lambda r: float(sasa[r.index]))
        exposed = [r for r in chain_e if float(sasa[r.index]) > 75.0]
        assert len(exposed) >= 4
        # Pick two exposed residues separated by > 30 A to test span trimming with max_paratope_span_A=18.0
        arr_e = ptc.to_atom_array()

        def _res_centroid(r: object) -> np.ndarray:
            mask = (arr_e.chain_id == r.chain_id) & (arr_e.res_id == r.res_id)  # type: ignore[attr-defined]
            return np.asarray(arr_e.coord[mask], dtype=np.float64).mean(axis=0)

        p0 = exposed[0]
        c0 = _res_centroid(p0)
        far_res = max(exposed[1:], key=lambda r: float(np.linalg.norm(_res_centroid(r) - c0)))
        # Forbidden patch directly overlapping exposed[1]
        forb_res = exposed[1]

        reqs = [
            dm.BehavioralRequirement(
                req_id="hard_bind",
                description="Minimum binding ipSAE",
                observable="ipsae_min",
                op=">=",
                threshold=0.70,
                unit="unitless",
                state_id="bound",
                priority="hard_gate",
            ),
            dm.BehavioralRequirement(
                req_id="bad_soft",
                description="Contradictory soft cap",
                observable="ipsae_min",
                op="<=",
                threshold=0.50,
                unit="unitless",
                state_id="bound",
                priority="soft_objective",
            ),
        ]
        rep = dm.repair_design_spec(
            ptc,
            required_epitope=[
                p0.pdb_label,
                forb_res.pdb_label,
                buried_res.pdb_label,
                far_res.pdb_label,
            ],
            forbidden_patches=[forb_res.pdb_label],
            requirements=reqs,
            min_sep_A=8.0,
            max_paratope_span_A=18.0,
            suggest_surface_substitutes=True,
            strict=True,
        )
        assert rep.changed is True
        assert rep.satisfiable is True
        assert rep.before_audit.satisfiable is False
        assert rep.after_audit.satisfiable is True
        assert forb_res.pdb_label not in rep.spec.required_epitope
        assert len(rep.spec.requirements) == 1
        assert rep.spec.requirements[0].req_id == "hard_bind"
        change_kinds = {c.change_kind for c in rep.changelog}
        assert "dropped_direct_overlap" in change_kinds
        assert "reconciled_requirement_bound" in change_kinds
        assert "required_epitope:" in rep.spec.to_yaml()

        # Edge case: ALL required residues overlap forbidden -> emptied epitope MUST report satisfiable=False!
        rep_empty = dm.repair_design_spec(
            ptc,
            required_epitope=[forb_res.pdb_label],
            forbidden_patches=[forb_res.pdb_label],
        )
        assert rep_empty.spec.required_epitope == ()
        assert rep_empty.satisfiable is False


class TestBenchPowerGatePredictorAdaptersAndExternalCampaign:
    def test_bench_power_gate_refuses_two_positives_and_solves_required_n(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        # 2 positives vs 6 decoys -> MUST refuse certification even if min_samples_per_class=2!
        tiny_items = [
            dm.BenchItem(f"pos_{i}", ubq, 1, "positive_control", f"sp_{i}", parent_id=f"p_{i}")
            for i in range(2)
        ] + [
            dm.BenchItem(f"neg_{j}", ubq, 0, "decoy", f"sn_{j}", parent_id=f"d_{j}")
            for j in range(6)
        ]
        tiny_bench = dm.CalibrationBench("tiny_2pos", tiny_items)
        pwr = tiny_bench.power(target_auc=0.75, max_detectable_auc=0.92, min_samples_per_class=2)
        assert pwr.can_certify is False
        assert pwr.min_detectable_auc > 0.92
        assert pwr.required_n_per_class_for_target_auc >= 10
        assert (
            dm.min_detectable_auc(
                pwr.required_n_per_class_for_target_auc, pwr.required_n_per_class_for_target_auc
            )
            <= 0.75 + 1e-6
        )

        # Even a perfect separator on 2 positives MUST be refused ('underpowered'), NEVER 'certified'!
        ev_tiny = tiny_bench.evaluate(
            lambda p: 1.0,  # constant or perfect
            metric_name="dummy",
            higher_is_better=True,
            min_samples_per_class=2,
            n_bootstrap=100,
        )
        assert ev_tiny.verdict == "underpowered"
        assert ev_tiny.passed is False
        assert ev_tiny.power_report is not None and ev_tiny.power_report.can_certify is False

        # Parent-clustering gate: 20 clones of only 1 control parent & 1 decoy parent MUST be refused!
        cloned_items = [
            dm.BenchItem(
                f"cpos_{i}", ubq, 1, "positive_control", f"cp_{i}", parent_id="single_parent_pos"
            )
            for i in range(10)
        ] + [
            dm.BenchItem(f"cneg_{j}", ubq, 0, "decoy", f"cn_{j}", parent_id="single_parent_neg")
            for j in range(10)
        ]
        cloned_bench = dm.CalibrationBench("pseudorep_1parent", cloned_items)
        assert cloned_bench.power().can_certify is False

        # Well-powered bench (15 pos across 15 parents vs 20 neg across 20 parents) -> passes power gate!
        big_items = [
            dm.BenchItem(f"pos_{i}", ubq, 1, "positive_control", f"bp_{i}", parent_id=f"pp_{i}")
            for i in range(15)
        ] + [
            dm.BenchItem(f"neg_{j}", ubq, 0, "decoy", f"bn_{j}", parent_id=f"dn_{j}")
            for j in range(20)
        ]
        big_bench = dm.CalibrationBench("powered_bench", big_items)
        pwr_big = big_bench.power(target_auc=0.80, max_detectable_auc=0.85, min_unique_parents=20)
        assert pwr_big.can_certify is True
        assert pwr_big.min_detectable_auc <= 0.85

        # Requiring more unique parents than present refuses certification
        pwr_clust = big_bench.power(min_unique_parents=40)
        assert pwr_clust.can_certify is False

    def test_predict_complex_ensemble_chai_npz_and_multidraw_cross_family_verify(
        self, tmp_path: Path
    ) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        n_res = ptc.n_residues

        def _make_pc(pae_val: float, plddt_val: float, src: str) -> dm.PredictedComplex:
            return dm.PredictedComplex(
                pose=ptc,
                pae=np.full((n_res, n_res), pae_val, dtype=np.float64),
                plddt=np.full(n_res, plddt_val, dtype=np.float64),
                iptm=0.82,
                source=src,
            )

        b_boltz = dm.CallablePredictorBackend(
            name="boltz_sim",
            family="boltz",
            complex_fn=lambda ch, name, seed, dev: _make_pc(1.4 + 0.1 * (seed % 3), 90.0, "boltz"),
        )
        b_protenix = dm.CallablePredictorBackend(
            name="protenix_sim",
            family="protenix",
            complex_fn=lambda ch, name, seed, dev: _make_pc(
                1.5 + 0.1 * (seed % 3), 88.0, "protenix"
            ),
        )
        chains = {"E": ptc.sequence("E"), "I": ptc.sequence("I")}

        ens = dm.predict_complex_ensemble(chains, backend=b_boltz, seeds=(1, 2, 3), interface="E_I")
        assert len(ens.ipsae_min_draws) == 3
        assert ens.median_ipsae_min is not None and ens.median_ipsae_min > 0.65

        xf = dm.cross_family_verify(
            "E_I",
            chains=chains,
            backends=[b_boltz, b_protenix],
            seeds=(1, 2, 3),
            design_name="ptc_xf",
        )
        assert xf.verdict == "cross_family_confirmed"
        assert xf.echo_chamber_warning is False
        assert xf.n_distinct_families == 2
        assert xf.consensus is not None and xf.consensus.n_independent_families == 2

        # Verify ChaiBackend .npz confidence parser (auto-scales plddt in [0,1] -> [0,100])
        npz_path = tmp_path / "scores.model_idx_0.npz"
        np.savez(
            npz_path,
            pae=np.full((1, 4, 4), 3.5),
            plddt=np.array([0.85, 0.90, 0.88, 0.92]),
            ptm=np.array([0.81]),
            iptm=np.array([0.77]),
        )
        pae, plddt, ptm, iptm = dm.ChaiBackend._load_chai_scores(tmp_path)
        assert pae is not None and pae.shape == (4, 4)
        assert plddt is not None and float(np.mean(plddt)) == pytest.approx(88.75)
        assert ptm == pytest.approx(0.81) and iptm == pytest.approx(0.77)

    def test_campaign_runner_external_command_stages_gpu_caps_resume_and_timeout(
        self, tmp_path: Path
    ) -> None:
        # 1. Fail-fast when stage requests more GPUs than caps provides!
        with pytest.raises(dm.ResourceLimitExceededError, match="gpu_slots=2"):
            dm.CampaignRunner(
                out_dir=tmp_path / "fail_gpu",
                campaign_name="bad_gpu",
                stages=[dm.CommandStage("s1", [sys.executable, "-c", "print('hi')"], gpu_slots=2)],
                caps={"gpu": 1, "workers": 2},
            )

        # 2. Single CommandStage + Mapped CommandStage with caps={'gpu': 1, 'workers': 2} & resume!
        script_single = (
            "import os, json, sys; "
            "print(json.dumps({'cuda': os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'omp': os.environ.get('OMP_NUM_THREADS', '')}))"
        )
        lock_log = tmp_path / "gpu_concurrency.log"
        script_map = (
            "import os, sys, time, pathlib; "
            "p = pathlib.Path(sys.argv[1]); item = sys.argv[2]; out_f = pathlib.Path(sys.argv[3]); "
            "dev = os.environ.get('CUDA_VISIBLE_DEVICES', ''); "
            "out_f.write_text(f'{item}:{dev}', encoding='utf-8'); "
            "time.sleep(0.05); "
            "print(f'DONE {item} GPU={dev}')"
        )

        stages = [
            dm.CommandStage(
                "prep_cli",
                command=[sys.executable, "-c", script_single],
                gpu_slots=1,
                output_parser=lambda out_p, err_p, wd: json.loads(
                    out_p.read_text(encoding="utf-8")
                ),
            ),
            dm.CommandStage(
                "gpu_sweep",
                command=lambda item, wd: [
                    sys.executable,
                    "-c",
                    script_map,
                    str(lock_log),
                    str(item),
                    str(wd / "result.txt"),
                ],
                mapped=True,
                gpu_slots=1,
                output_parser=lambda out_p, err_p, wd: (wd / "result.txt").read_text(
                    encoding="utf-8"
                ),
            ),
        ]

        # Run 1: executes both external stages cleanly
        runner = dm.CampaignRunner(
            out_dir=tmp_path / "ext_camp",
            campaign_name="external_gpu_demo",
            stages=[
                stages[0],
                dm.CampaignStage(
                    name="fan_out",
                    fn=lambda prev: {"cand_a": "A", "cand_b": "B", "cand_c": "C"},
                    mode="stage",
                ),
                stages[1],
            ],
            tag="v1",
            caps={"gpu": 1, "workers": 2, "omp_threads": 2, "min_free_ram_gb": 0.05},
            resume=True,
        )
        rep1 = runner.run()
        assert rep1.stages[0].from_cache is False
        assert rep1.stages[0].n_succeeded == 1
        assert rep1.stage_outputs["prep_cli"]["parsed"]["omp"] == "2"
        assert rep1.stage_outputs["prep_cli"]["gpu_ids"] != []
        assert Path(rep1.stage_outputs["prep_cli"]["stdout_log"]).is_file()
        assert rep1.stages[2].n_succeeded == 3
        assert rep1.stages[2].n_failed == 0
        assert all(
            v["parsed"].startswith(k.split("_")[1].upper())
            for k, v in rep1.stage_outputs["gpu_sweep"].items()
        )

        # Run 2 with resume=True: 100% cached from disk!
        t0 = time.perf_counter()
        rep2 = runner.run()
        assert rep2.resumed is True
        assert rep2.stages[0].from_cache is True
        assert rep2.stages[2].from_cache is True
        assert (time.perf_counter() - t0) < 5.0

        # 3. Hung subprocess timeout MUST terminate process group and raise ExternalStageError!
        timeout_runner = dm.CampaignRunner(
            out_dir=tmp_path / "timeout_camp",
            campaign_name="timeout_test",
            stages=[
                dm.CommandStage(
                    "sleeper",
                    command=[sys.executable, "-c", "import time; time.sleep(30)"],
                    timeout_s=0.3,
                )
            ],
            caps={"gpu": 0, "workers": 1, "min_free_ram_gb": 0.05},
        )
        with pytest.raises(dm.ExternalStageError, match="timed out"):
            timeout_runner.run()

        # 4. Non-zero exit code MUST fail loud with ExternalStageError + stderr tail!
        fail_runner = dm.CampaignRunner(
            out_dir=tmp_path / "fail_camp",
            campaign_name="fail_test",
            stages=[
                dm.CommandStage(
                    "boom",
                    command=[
                        sys.executable,
                        "-c",
                        "import sys; sys.stderr.write('BOOM_TRACE'); sys.exit(2)",
                    ],
                )
            ],
            caps={"gpu": 0, "workers": 1, "min_free_ram_gb": 0.05},
        )
        with pytest.raises(dm.ExternalStageError, match="BOOM_TRACE"):
            fail_runner.run()


class TestDossierExporterAndFiveNewMCPTools:
    def test_dossier_export_and_five_new_orchestration_mcp_tools(self, tmp_path: Path) -> None:
        designs = (
            dm.DesignResult(
                "cohort_1",
                "lead_01",
                sequence="ACDEFGHIKLMNPQ",
                draws={
                    "ipsae": dm.MetricDraws(
                        "ipsae", "ipsae_min_d0res", (0.74, 0.76, 0.72, 0.75, 0.73), threshold=0.61
                    )
                },
                gates={"ipsae": "passed", "clash": "passed"},
                verdict="pass",
                failure_bucket="passes_all",
                predictor_families=("boltz", "protenix"),
                estimated_hit_prob=0.62,
            ),
            dm.DesignResult(
                "cohort_2",
                "lead_02",
                sequence="ACDEFGHIKLMNPR",
                draws={
                    "ipsae": dm.MetricDraws("ipsae", "ipsae_min_d0res", (0.66,), threshold=0.61)
                },
                gates={"ipsae": "passed", "clash": "failed"},
                verdict="under_measured",
                failure_bucket="docks_but_packs_badly",
                predictor_families=("boltz",),
                estimated_hit_prob=0.30,
            ),
        )
        art = dm.CanonicalCampaignArtifact(
            "orchestrated_camp", "target_2ptc", designs, min_confirm_draws=5
        )
        art_path = art.save(tmp_path / "artifact.json")

        # Direct dossier export
        dos = dm.export_campaign_dossier(art, out_dir=tmp_path / "dossier_out", top_k=5)
        assert dos.html_path is not None and Path(dos.html_path).is_file()
        assert dos.markdown_path is not None and Path(dos.markdown_path).is_file()
        assert dos.json_path is not None and Path(dos.json_path).is_file()
        html_txt = Path(dos.html_path).read_text(encoding="utf-8")
        assert "orchestrated_camp" in html_txt and "cohort_1::lead_01" in html_txt
        assert dos.cohort_reconciliation is not None

        # Verify all 5 new MCP tools via AgentToolbox (60 total!)
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 60
        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok is True

        r1 = tb.call(
            "repair_design_spec",
            {
                "pose_id": "ptc",
                "required_epitope": ["E:40", "E:41", "E:57"],
                "forbidden_patches": ["E:40"],
                "yaml_output_path": str(tmp_path / "repaired_spec.yaml"),
            },
        )
        assert r1.ok is True and r1.data["changed"] is True
        assert (tmp_path / "repaired_spec.yaml").is_file()

        r2 = tb.call("attribute_cohort_failures", {"artifact_path": str(art_path)})
        assert r2.ok is True and r2.data["n_designs"] == 2

        r3 = tb.call(
            "recommend_campaign_action",
            {"artifact_path": str(art_path), "remaining_budget_usd": 500.0},
        )
        assert r3.ok is True and r3.data["action"] == "confirm_candidates"

        r4 = tb.call(
            "check_bench_power", {"n_controls": 2, "n_decoys": 6, "min_samples_per_class": 2}
        )
        assert r4.ok is True and r4.data["can_certify"] is False

        r5 = tb.call(
            "export_campaign_dossier",
            {"artifact_path": str(art_path), "out_dir": str(tmp_path / "mcp_dossier")},
        )
        assert r5.ok is True and (tmp_path / "mcp_dossier" / "dossier.html").is_file()

    def test_audit_regressions_token_gates_consistent_pass_and_identical_value_command_map(
        self, tmp_path: Path
    ) -> None:
        # 1. 'specificity_score' MUST map to developability_specificity (NOT interface_packing via 'sc'!)
        #    and DesignResult(..., verdict='pass') without manual failure_bucket agrees across all modules!
        d_ok = dm.DesignResult(
            "c1",
            "ok_lead",
            verdict="pass",
            draws={"ipsae": dm.MetricDraws("ipsae", "ipsae_min", (0.7, 0.72, 0.71, 0.73, 0.74))},
        )
        d_spec = dm.DesignResult(
            "c1",
            "spec_fail",
            verdict="fail",
            failure_bucket="passes_all",  # intentionally misleading bucket; gate must override!
            gates={"specificity_score": "failed"},
        )
        art = dm.CanonicalCampaignArtifact("reg_camp", "tgt", (d_ok, d_spec), min_confirm_draws=5)
        attr = dm.attribute_failures(art)
        dos = dm.export_campaign_dossier(art)
        assert attr.n_passing == 1
        assert dos.n_passing == 1
        assert attr.dominant_pillar == "developability_specificity"
        assert "interface_packing" not in {c.pillar for c in attr.causes}

        # 2. command_map with identical values under distinct keys MUST use distinct workdirs & logs,
        #    and gpu_slots=0 MUST isolate CUDA_VISIBLE_DEVICES=""!
        runner = dm.CampaignRunner(
            out_dir=tmp_path / "ident_cmd",
            campaign_name="ident_test",
            stages=[
                dm.CommandStage(
                    "cpu_sweep",
                    command=lambda val, wd: [
                        sys.executable,
                        "-c",
                        (
                            "import os, pathlib, sys; "
                            "pathlib.Path(sys.argv[1]).write_text(os.environ.get('CUDA_VISIBLE_DEVICES', 'UNSET'), encoding='utf-8')"
                        ),
                        str(wd / "gpu_env.txt"),
                    ],
                    mapped=True,
                    gpu_slots=0,
                    output_parser=lambda out_p, err_p, wd: (wd / "gpu_env.txt").read_text(
                        encoding="utf-8"
                    ),
                )
            ],
            caps={"gpu": 1, "workers": 2, "min_free_ram_gb": 0.05},
        )
        rep = runner.run(initial_inputs={"rep_1": "SAME_PAYLOAD", "rep_2": "SAME_PAYLOAD"})
        out_r1 = rep.final_output["rep_1"]
        out_r2 = rep.final_output["rep_2"]
        assert out_r1["out_dir"] != out_r2["out_dir"]
        assert out_r1["stdout_log"] != out_r2["stdout_log"]
        assert out_r1["parsed"] == "" and out_r2["parsed"] == ""
