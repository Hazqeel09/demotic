"""University-Collaboration & Independent Validation Verification Suite (Demotic v0.10.0).

Verifies all six collaboration-grade workflows & consistency invariants:
1. Independent reference-agreement benchmarks (`run_reference_validation_suite`: stats incl.
   all-tied zero-scorer, Dunbrack ipSAE v4 / Zhu pDockQ2, DockQ v2 rigid-body identities,
   Lawrence & Colman 1993 Connolly S_c & FreeSASA) + lineage-aware `CalibrationBench.group_split`.
2. Enforced three-tier prediction claim scopes (`classify_claim_tier`, `BoundedPhysicsCorrection`
   fallback abstention, `aggregate_predictor_consensus` family independence, and
   `evaluate_selective_prediction` risk-coverage).
3. Condition- & replicate-preserving experimental CSV imports (`preview_experimental_csv`,
   `import_experimental_csv`, `DBTLLedger.condition_grouped_assays`, and
   `CrossConditionPoolingError` guard on `latest_assays`).
4. Enforced prospective validation study workflow (`ProspectiveStudyManager`: pre-existing
   outcome refusal at seal, lab receipt SHA-256 verification, tamper-evident `StudyIntegrityError`,
   primary-endpoint immutability, blinded ID ingestion, pre-registration timestamp rejection,
   and CONSORT-style denominator accounting).
5. Consistency-enforced Candidate Evidence Reports (`build_candidate_evidence_report` refusing
   sequence/spec/score-definition/partial-pass conflation, HTML/Markdown/JSON export, and
   `reconcile_cohort_summaries` for 0/40 vs 3/24 reconciliation).
6. Independently runnable Workflow Run RO-Crate reproduction packages (`export_reproduction_package`,
   `verify_reproduction_package`, input-tamper detection, and 4 new MCP tools -> 50 total).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


class TestReferenceValidationAndGroupBenchmarks:
    def test_independent_reference_validation_suite_passes_all_four_domains(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        suite = dm.run_reference_validation_suite(ptc, interface="E_I", timing_repeats=2)
        assert suite.all_passed is True
        assert suite.n_domains == 4
        assert suite.n_cases_failed == 0
        domains = {r.domain: r for r in suite.reports}
        assert set(domains.keys()) == {
            "statistical_metrics",
            "confidence_ipsae_pdockq2",
            "dockq_v2",
            "surface_geometry",
        }
        # Confirm all-tied zero-scorer AP and EF checks ran and passed!
        stat_cases = {(c.case_id, c.metric_name): c for c in domains["statistical_metrics"].cases}
        assert stat_cases[("all_tied_zero_scorer", "average_precision")].within_tolerance is True
        assert stat_cases[
            ("all_tied_zero_scorer", "average_precision")
        ].demotic_value == pytest.approx(0.20, abs=1e-6)
        assert stat_cases[
            ("all_tied_zero_scorer", "ef_20pct_tied_null")
        ].demotic_value == pytest.approx(1.0, abs=1e-6)
        assert "Demotic Independent Reference-Agreement Validation Suite" in suite.to_markdown()

    def test_lineage_aware_calibration_bench_and_leak_free_group_split(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        # 20 items derived from only 2 parents -> MUST visibly report n_unique_parents == 2 and warn!
        items_2p = [
            dm.BenchItem(
                item_id=f"p{i % 2}_var{i}",
                pose=ubq,
                label=1 if i % 2 == 0 else 0,
                kind="positive_control" if i % 2 == 0 else "mutant_negative",
                sha256=f"sha_{i}",
                parent_id=f"parent_{i % 2}",
                target_family=f"fam_{i % 2}",
                study_id="study_univ_1",
                lab_id="lab_alpha",
                endpoint="spr_kd_nm",
                label_evidence="SKEMPI_2.0_SPR",
            )
            for i in range(20)
        ]
        bench_2p = dm.CalibrationBench("clustered_2parents", items_2p)
        ev = bench_2p.evaluate(
            lambda p: 1.0, metric_name="const_dummy", higher_is_better=True, n_bootstrap=100
        )
        assert ev.n_unique_parents == 2
        assert ev.n_unique_families == 2
        assert ev.n_unique_labs == 1
        assert any("parent" in w.lower() for w in ev.lineage_warnings)

        # 6 distinct target families -> leak-free Development / Calibration / Evaluation group split!
        items_6f = [
            dm.BenchItem(
                item_id=f"fam{f}_v{v}",
                pose=ubq,
                label=1 if v == 0 else 0,
                kind="positive_control" if v == 0 else "decoy",
                sha256=f"s_{f}_{v}",
                parent_id=f"parent_{f}",
                target_family=f"family_{f}",
            )
            for f in range(6)
            for v in range(3)
        ]
        bench_6f = dm.CalibrationBench("six_families", items_6f)
        split = bench_6f.group_split(
            group_by="target_family", dev_frac=0.5, cal_frac=0.25, eval_frac=0.25, seed=7
        )
        assert split.zero_group_overlap_verified is True
        assert (
            split.development is not None
            and split.calibration is not None
            and split.evaluation is not None
        )
        g_dev = set(split.groups_by_partition["development"])
        g_cal = set(split.groups_by_partition["calibration"])
        g_eval = set(split.groups_by_partition["evaluation"])
        assert not (g_dev & g_cal) and not (g_dev & g_eval) and not (g_cal & g_eval)
        assert len(g_dev | g_cal | g_eval) == 6
        assert all(it.partition == "evaluation" for it in split.evaluation.items)


class TestClaimScopeAndSelectivePrediction:
    def test_enforced_claim_tiers_fallback_abstention_consensus_lineage_and_risk_coverage(
        self,
    ) -> None:
        # 1. Three-tier claim classification enforces calibrated_probability=None outside supported scope
        raw_claim = dm.EvidenceClaim(
            name="beta2016_dg",
            value=-14.2,
            unit="REU",
            kind="force_field_energy",
            validation_scope="unvalidated",
        )
        scoped_desc = dm.classify_claim_tier(raw_claim)
        assert scoped_desc.tier == "descriptive_score"
        assert scoped_desc.calibrated_probability is None

        cal_claim = dm.EvidenceClaim(
            name="calibrated_p_bind",
            value=0.82,
            unit="probability",
            kind="calibrated_assay_prediction",
            validation_scope="prospective_wet_lab",
            status="supported",
        )
        scope = dm.PredictionScope(
            endpoint="spr_kd_lt_100nm",
            validation_dataset="univ_pilot_v1",
            target_classes=("vhh_nanobody",),
            model_version="demotic==0.10.0",
        )
        scoped_sup = dm.classify_claim_tier(cal_claim, scope=scope, in_applicability_domain=True)
        assert scoped_sup.tier == "supported_prediction"
        assert scoped_sup.calibrated_probability == pytest.approx(0.82)

        scoped_ood = dm.classify_claim_tier(cal_claim, scope=scope, in_applicability_domain=False)
        assert scoped_ood.tier == "no_supported_prediction"
        assert scoped_ood.calibrated_probability is None

        # 2. BoundedPhysicsCorrection fallback MUST NOT claim supported_prediction!
        rng = np.random.default_rng(123)
        X = rng.normal(0.0, 1.0, size=(24, 2))
        yb = np.zeros(24)
        ye = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.1, size=24)
        corr = dm.BoundedPhysicsCorrection(ridge_lambda=0.5, min_loo_improvement_frac=0.05)
        fit_rep = corr.fit(X, yb, ye)
        assert fit_rep.promoted is True
        p_in = corr.predict_one([0.1, -0.1], baseline_value=0.0)
        p_out = corr.predict_one([25.0, -25.0], baseline_value=0.0)
        assert p_in.claim_tier == "supported_prediction"
        assert p_out.used_baseline_fallback is True
        assert p_out.claim_tier == "no_supported_prediction"
        assert p_out.abstention_reason is not None

        # 3. Consensus shared-lineage detection
        cons_same = dm.aggregate_predictor_consensus(
            {"boltz_seed1": 0.85, "boltz_seed2": 0.87},
            predictor_families={"boltz_seed1": "boltz", "boltz_seed2": "boltz"},
            shared_data_notes="Both checkpoints trained on identical PDB+MSA pipeline.",
        )
        assert cons_same.n_independent_families == 1
        assert cons_same.shared_lineage_warning is True
        assert any("shared-lineage" in w.lower() for w in cons_same.warnings)

        # 4. Selective prediction utility (abstaining on high-error out-of-domain cases improves Brier!)
        sel = dm.evaluate_selective_prediction(
            predictions=[0.90, 0.10, 0.85, 0.15, 0.90, 0.90],
            outcomes=[1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            supported_mask=[True, True, True, True, False, False],
            groups=["fam_A", "fam_A", "fam_B", "fam_B", "fam_C", "fam_C"],
            metric="brier",
        )
        assert sel.abstention_useful is True
        assert sel.coverage == pytest.approx(4.0 / 6.0)
        assert sel.error_supported is not None and sel.error_supported < sel.error_all
        assert sel.abstention_gain is not None and sel.abstention_gain > 0.20
        assert set(sel.per_group.keys()) == {"fam_A", "fam_B", "fam_C"}


class TestConditionAwareImportsAndProspectiveStudy:
    def test_two_lab_different_condition_csv_imports_never_silently_pooled(
        self, tmp_path: Path
    ) -> None:
        ledger = dm.DBTLLedger(tmp_path / "ledger.jsonl")
        ledger.register_design("cand_1", sequence="ACDEFGHIK", features={"sc": 0.72})
        ledger.register_design("cand_2", sequence="ACDEFGHIL", features={"sc": 0.65})
        ledger.register_design("cand_3", sequence="ACDEFGHIM", features={"sc": 0.60})

        csv_a = tmp_path / "lab_a_ph74.csv"
        csv_a.write_text(
            "design_id,value,assay_name,unit,outcome_status,ph,temperature_k,buffer,lab_id,replicate_id\n"
            "cand_1,12.5,spr_kd,nM,,7.4,298.15,PBS,Lab_Alpha,rep1\n"
            "cand_2,>10000,spr_kd,nM,,7.4,298.15,PBS,Lab_Alpha,rep1\n"
            "cand_3,,spr_kd,nM,failed_expression,7.4,298.15,PBS,Lab_Alpha,rep1\n",
            encoding="utf-8",
        )
        csv_b = tmp_path / "lab_b_ph55_and_unknown.csv"
        csv_b.write_text(
            "design_id,value,assay_name,unit,outcome_status,ph,temperature_k,buffer,lab_id,replicate_id\n"
            "cand_1,240.0,spr_kd,nM,,5.5,298.15,MES,Lab_Beta,rep1\n"
            "cand_2,NDB,spr_kd,nM,,,, ,Lab_Beta,rep2\n",
            encoding="utf-8",
        )

        prev_a = dm.preview_experimental_csv(csv_a, ledger=ledger)
        assert prev_a.n_valid == 3 and prev_a.n_invalid == 0
        c_a = dm.import_experimental_csv(csv_a, ledger)
        assert c_a.n_committed == 3

        prev_b = dm.preview_experimental_csv(csv_b, ledger=ledger)
        assert prev_b.n_valid == 2
        assert (
            prev_b.n_unknown_condition_rows == 1
        )  # unrecorded condition stays explicitly 'unknown'!
        c_b = dm.import_experimental_csv(csv_b, ledger)
        assert c_b.n_committed == 2

        # latest_assays MUST refuse silent cross-condition flattening across pH 7.4 and pH 5.5!
        with pytest.raises(dm.CrossConditionPoolingError):
            ledger.latest_assays("spr_kd")

        # condition_grouped_assays preserves BOTH labs and BOTH conditions cleanly!
        grouped = ledger.condition_grouped_assays("spr_kd", aggregation="all_observations")
        cand1_keys = [k for k in grouped if k[0] == "cand_1"]
        assert len(cand1_keys) == 2
        assert {k[2] for k in cand1_keys} == {"Lab_Alpha", "Lab_Beta"}

        # Round-trip reload from disk preserves condition_fingerprint and raw_file_sha256!
        reloaded = dm.DBTLLedger(tmp_path / "ledger.jsonl")
        assert len(reloaded.assays) == 5
        assert all(m.raw_file_sha256 for m in reloaded.assays)

    def test_enforced_prospective_study_sealing_blinding_tamper_and_denominators(
        self, tmp_path: Path
    ) -> None:
        # 1. Pre-existing outcome MUST be rejected when sealing a strict prospective study!
        dirty_ledger = dm.DBTLLedger()
        dirty_ledger.record_assay("d1", "spr_kd", 10.0, hit_threshold=100.0)
        dirty_mgr = dm.ProspectiveStudyManager(tmp_path / "dirty_study", dirty_ledger)
        proto_dirty = dm.ProspectiveStudyProtocol(
            study_id="pilot_dirty",
            round_id=1,
            candidate_ids=("d1", "d2"),
            selection_rule="top_k_portfolio",
            primary_endpoint="spr_kd",
            comparator_baseline="unranked_random",
        )
        with pytest.raises(dm.ProtocolViolationError, match="already exist"):
            dirty_mgr.register_and_seal(
                proto_dirty, {"d1": 0.9, "d2": 0.2}, strict_prospective=True
            )

        # 2. Clean prospective study lifecycle: register -> seal -> lab ack -> blinded ingest -> evaluate
        ledger = dm.DBTLLedger(tmp_path / "study_ledger.jsonl")
        mgr = dm.ProspectiveStudyManager(tmp_path / "clean_study", ledger)
        proto = dm.ProspectiveStudyProtocol(
            study_id="univ_pilot_01",
            round_id=1,
            candidate_ids=("d1", "d2", "d3", "d4"),
            selection_rule="Demotic correlated Gaussian-copula portfolio k=4",
            primary_endpoint="spr_kd",
            comparator_baseline="baseline_ipsae_rank",
            blinded_id_map={"BLIND_A": "d1", "BLIND_B": "d2", "BLIND_C": "d3", "BLIND_D": "d4"},
        )
        seal = mgr.register_and_seal(proto, {"d1": 0.90, "d2": 0.75, "d3": 0.20, "d4": 0.60})

        # Lab receipt rejects wrong hash, accepts exact sealed hash
        with pytest.raises(dm.ProtocolViolationError, match="SHA-256 mismatch"):
            mgr.acknowledge_receipt("Univ_BioLab", "Dr. Smith", "wrong_hash")
        ack = mgr.acknowledge_receipt("Univ_BioLab", "Dr. Smith", str(seal["package_sha256"]))
        assert ack.lab_id == "Univ_BioLab"

        # Cannot alter primary_endpoint via amendment!
        with pytest.raises(dm.ProtocolViolationError, match="Cannot alter sealed primary_endpoint"):
            mgr.record_amendment("PI", "try switch", new_primary_endpoint="bli_koff")
        mgr.record_amendment("PI", "Documented 2-day shipping delay (no endpoint change).")

        # Reject outcome timestamp predating sealing!
        with pytest.raises(dm.ProtocolViolationError, match="Pre-registration outcome rejected"):
            mgr.ingest_result(
                "BLIND_A",
                12.0,
                hit_threshold=100.0,
                measurement_timestamp_utc="2020-01-01T00:00:00+00:00",
                strict_timing=True,
            )

        # Ingest valid blinded outcomes: 2 hits (d1, d2), 1 NDB (d3), 1 failed_expression (d4)
        mgr.ingest_result(
            "BLIND_A", 15.0, hit_threshold=100.0, lab_id="Univ_BioLab", replicate_kind="primary"
        )
        mgr.ingest_result(
            "BLIND_A",
            18.0,
            hit_threshold=100.0,
            lab_id="Univ_BioLab",
            replicate_kind="repeat_confirmation",
        )
        mgr.ingest_result(
            "BLIND_B", 45.0, hit_threshold=100.0, lab_id="Univ_BioLab", replicate_kind="primary"
        )
        mgr.ingest_result(
            "BLIND_C",
            0.0,
            outcome_status="no_detected_binding",
            hit_threshold=100.0,
            lab_id="Univ_BioLab",
        )
        mgr.ingest_result(
            "BLIND_D",
            0.0,
            outcome_status="failed_expression",
            hit_threshold=100.0,
            lab_id="Univ_BioLab",
        )

        rep = mgr.evaluate_study(comparator_hits=[True, False, False, False])
        assert rep.integrity_verified is True
        assert rep.n_lab_acknowledgements == 1
        assert rep.n_selected == 4
        assert rep.n_failed_expression == 1
        assert rep.n_measured_valid == 3
        assert rep.n_no_detected_binding == 1
        assert rep.n_hits == 2
        assert rep.overall_process_yield == pytest.approx(2.0 / 4.0)
        assert rep.assay_evaluable_hit_rate == pytest.approx(2.0 / 3.0)
        assert rep.n_primary_measurements == 4 and rep.n_repeat_measurements == 1
        assert rep.lift_over_comparator == pytest.approx(0.25)

        # Tamper with sealed predictions on disk -> verify_integrity MUST raise StudyIntegrityError!
        pkg = json.loads(mgr.package_path.read_text(encoding="utf-8"))
        pkg["predicted_hit_probabilities"]["d1"] = 0.99
        mgr.package_path.write_text(json.dumps(pkg), encoding="utf-8")
        with pytest.raises(dm.StudyIntegrityError):
            mgr.verify_integrity()


class TestCandidateEvidenceReportAndROCrateRepro:
    def test_candidate_evidence_report_consistency_guards_and_cohort_reconciliation(
        self, tmp_path: Path
    ) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        seq = ubq.sequence("A")

        # 1. Refuse mismatched sequence under one candidate_id
        with pytest.raises(dm.ConsistencyError, match="Sequence mismatch"):
            dm.build_candidate_evidence_report(
                candidate_id="cand_01",
                sequence=seq,
                pose=ubq,
                target_id="target_X",
                cohort_id="cohort_2",
                generation_spec_version="spec_v2",
                checks=[
                    dm.CandidateCheckResult(
                        "ipsae_min", "passed", "ipsae_min (Dunbrack d0res)", value=0.72
                    )
                ],
                expected_sequence_sha256="deadbeef",
            )

        # 2. Refuse incompatible score definitions (ipsae_min vs median_ipsae)!
        with pytest.raises(dm.ConsistencyError, match="Score definition conflict"):
            dm.build_candidate_evidence_report(
                candidate_id="cand_01",
                sequence=seq,
                target_id="target_X",
                cohort_id="cohort_2",
                generation_spec_version="spec_v2",
                checks=[
                    dm.CandidateCheckResult(
                        "ipsae", "passed", "ipsae_min (single draw)", value=0.74
                    )
                ],
                repeated_predictions=[
                    dm.RepeatedPredictionSummary(
                        "ipsae", "median_ipsae (5 draws)", 5, 0.57, 0.08, 0.50, 0.74
                    )
                ],
            )

        # 3. Partial screening pass (1 passed, 1 missing) MUST NOT report all_required_checks_passed=True!
        cohorts = [
            dm.CohortSummary(
                cohort_id="historical_40",
                generation_spec_version="spec_v1",
                gate_set_name="full_biophysical_gates",
                n_candidates=40,
                n_passed=0,
                required_gates=("ipsae_min", "clashscore", "monomer_collapse", "md_stability"),
                score_definitions={"ipsae": "ipsae_min"},
            ),
            dm.CohortSummary(
                cohort_id="screening_24",
                generation_spec_version="spec_v2",
                gate_set_name="screening_ipsae_only",
                n_candidates=24,
                n_passed=3,
                required_gates=("ipsae_min",),
                score_definitions={"ipsae": "median_ipsae"},
                parent_cohort_id=None,
            ),
        ]
        ev_rep = dm.build_candidate_evidence_report(
            candidate_id="cand_01",
            pose=ubq,
            target_id="target_X",
            cohort_id="screening_24",
            generation_spec_version="spec_v2",
            checks=[
                dm.CandidateCheckResult(
                    "ipsae_min",
                    "passed",
                    "ipsae_min (Dunbrack d0res)",
                    value=0.72,
                    threshold_desc=">= 0.61",
                ),
                dm.CandidateCheckResult(
                    "md_stability", "missing", "explicit_tip3p_rmsd_A", threshold_desc="<= 2.5 A"
                ),
            ],
            cohort_summaries=cohorts,
        )
        assert ev_rep.all_required_checks_passed is False
        assert ev_rep.n_passed == 1 and ev_rep.n_missing == 1
        assert ev_rep.cohort_reconciliation is not None
        assert ev_rep.cohort_reconciliation.directly_comparable is False
        assert len(ev_rep.cohort_reconciliation.differences) >= 2
        assert len(ev_rep.cohort_reconciliation.missing_linkage) >= 1
        html_out = ev_rep.to_html()
        assert "Candidate Evidence Report" in html_out and "cand_01" in html_out
        assert "Partial screening pass only" in ev_rep.strongest_supported_conclusion

    def test_workflow_run_ro_crate_export_verify_tamper_and_four_new_mcp_tools(
        self, tmp_path: Path
    ) -> None:
        pkg_dir = tmp_path / "repro_2ptc"
        exp = dm.export_reproduction_package(
            pkg_dir,
            structure_path=PTC,
            interface="E_I",
            device="cpu",
            run_reference_checks=True,
            package_name="demotic_2ptc_cpu_repro",
        )
        assert Path(exp.ro_crate_path).is_file()
        assert Path(exp.replay_script_path).is_file()

        ver = dm.verify_reproduction_package(pkg_dir)
        assert ver.reproduced is True
        assert ver.ro_crate_valid is True
        assert ver.all_inputs_verified is True
        assert ver.n_metrics_failed == 0

        # Test all 4 new MCP tools via AgentToolbox (60 total!)
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 60
        assert tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"}).ok is True
        r_ref = tb.call(
            "run_reference_validation", {"pose_id": "ptc", "interface": "E_I", "timing_repeats": 1}
        )
        assert r_ref.ok is True and r_ref.data["all_passed"] is True

        html_path = tmp_path / "cand_report.html"
        r_ev = tb.call(
            "build_candidate_evidence_report",
            {
                "candidate_id": "ptc_cand",
                "pose_id": "ptc",
                "target_id": "trypsin",
                "cohort_id": "cohort_a",
                "generation_spec_version": "v1",
                "checks": [
                    {
                        "check_name": "sc",
                        "status": "passed",
                        "score_definition": "connolly_sc",
                        "value": 0.76,
                    }
                ],
                "html_output_path": str(html_path),
            },
        )
        assert r_ev.ok is True and html_path.is_file()

        csv_p = tmp_path / "mini_exp.csv"
        csv_p.write_text("design_id,value,ph\nptc_cand,25.0,7.4\n", encoding="utf-8")
        r_imp = tb.call("preview_experimental_import", {"csv_path": str(csv_p)})
        assert r_imp.ok is True and r_imp.data["n_valid"] == 1

        r_ver = tb.call("verify_reproduction_package", {"package_dir": str(pkg_dir)})
        assert r_ver.ok is True and r_ver.data["reproduced"] is True

        # Tamper with bundled PDB input -> verification MUST catch SHA-256 mismatch!
        bundled_pdb = pkg_dir / "inputs" / "2PTC.pdb"
        bundled_pdb.write_text(
            bundled_pdb.read_text(encoding="utf-8") + "\nREMARK TAMPERED\n", encoding="utf-8"
        )
        ver_bad = dm.verify_reproduction_package(pkg_dir)
        assert ver_bad.all_inputs_verified is False
        assert ver_bad.reproduced is False
        assert len(ver_bad.input_mismatches) == 1


class TestAdversarialAuditP0Regressions:
    def test_condition_grouped_assays_excludes_ndb_and_censored_from_numeric_median(
        self, tmp_path: Path
    ) -> None:
        ledger = dm.DBTLLedger(tmp_path / "ndb_ledger.jsonl")
        cond = dm.AssayCondition(ph=7.4, temperature_k=298.15, buffer="PBS")
        ledger.record_assay(
            "d1", "spr_kd", 20.0, unit="nM", condition=cond, lab_id="LabA", replicate_id="r1"
        )
        ledger.record_assay(
            "d1", "spr_kd", 40.0, unit="nM", condition=cond, lab_id="LabA", replicate_id="r2"
        )
        # NDB (value=0.0) and right-censored (>10000) MUST NOT contaminate numeric median/mean!
        ledger.record_assay(
            "d1",
            "spr_kd",
            0.0,
            unit="nM",
            outcome_status="no_detected_binding",
            condition=cond,
            lab_id="LabA",
            replicate_id="r3",
        )
        ledger.record_assay(
            "d1",
            "spr_kd",
            10000.0,
            unit="nM",
            censoring="right_censored",
            condition=cond,
            lab_id="LabA",
            replicate_id="r4",
        )

        med = ledger.condition_grouped_assays("spr_kd", aggregation="median")
        assert len(med) == 1
        summary = next(iter(med.values()))
        assert isinstance(summary, dict)
        assert summary["n_observations"] == 4
        assert summary["n_quantitative"] == 2
        assert summary["n_no_detected_binding"] == 1
        assert summary["n_censored"] == 1
        assert summary["aggregated_value"] == pytest.approx(30.0)

        mean = ledger.condition_grouped_assays("spr_kd", aggregation="mean")
        mean_sum = next(iter(mean.values()))
        assert isinstance(mean_sum, dict)
        assert mean_sum["aggregated_value"] == pytest.approx(30.0)

    def test_prospective_study_backdated_seal_timezone_bypass_and_median_replicate_policy(
        self, tmp_path: Path
    ) -> None:
        from datetime import datetime, timedelta, timezone

        ledger = dm.DBTLLedger(tmp_path / "study_p0.jsonl")
        mgr = dm.ProspectiveStudyManager(tmp_path / "study_p0_dir", ledger)
        proto = dm.ProspectiveStudyProtocol(
            study_id="univ_p0_median",
            round_id=1,
            candidate_ids=("d1", "d2"),
            selection_rule="top_2",
            primary_endpoint="spr_kd",
            comparator_baseline="random",
            replicate_policy="median_by_condition",
        )
        mgr.register_and_seal(proto, {"d1": 0.85, "d2": 0.30})

        # 1. Timezone bypass check: a +05:00 wall-clock string that looks lexically LATER than UTC
        #    but actually occurred 2 hours BEFORE sealed_utc MUST be rejected!
        pkg = json.loads(mgr.package_path.read_text(encoding="utf-8"))
        sealed_dt = datetime.fromisoformat(str(pkg["sealed_utc"]))
        earlier_plus5 = (sealed_dt - timedelta(hours=2)).astimezone(timezone(timedelta(hours=5)))
        with pytest.raises(dm.ProtocolViolationError, match="Pre-registration outcome rejected"):
            mgr.ingest_result(
                "d1",
                12.0,
                hit_threshold=100.0,
                measurement_timestamp_utc=earlier_plus5.isoformat(),
                strict_timing=True,
            )

        # 2. replicate_policy="median_by_condition": primary=120 (miss), repeats=20 & 30 -> median=30 (HIT!)
        cond = dm.AssayCondition(ph=7.4, temperature_k=298.15, buffer="PBS")
        mgr.ingest_result(
            "d1", 120.0, hit_threshold=100.0, condition=cond, replicate_kind="primary"
        )
        mgr.ingest_result(
            "d1", 20.0, hit_threshold=100.0, condition=cond, replicate_kind="repeat_confirmation"
        )
        mgr.ingest_result(
            "d1", 30.0, hit_threshold=100.0, condition=cond, replicate_kind="technical_replicate"
        )
        mgr.ingest_result(
            "d2", 500.0, hit_threshold=100.0, condition=cond, replicate_kind="primary"
        )

        rep = mgr.evaluate_study()
        assert rep.n_hits == 1
        assert rep.candidate_accounting["d1"]["is_hit"] is True
        assert rep.candidate_accounting["d1"]["value"] == pytest.approx(30.0)
        assert rep.candidate_accounting["d2"]["is_hit"] is False

        # 3. Backdating sealed_utc on disk MUST trigger StudyIntegrityError!
        pkg["sealed_utc"] = "2019-01-01T00:00:00+00:00"
        mgr.package_path.write_text(json.dumps(pkg), encoding="utf-8")
        with pytest.raises(dm.StudyIntegrityError):
            mgr.verify_integrity()

    def test_campaign_runner_refuses_overwrite_of_committed_tag_when_resume_false(
        self, tmp_path: Path
    ) -> None:
        stages = [
            dm.CampaignStage(
                name="step1",
                fn=lambda inp: {"ok": True, "val": inp},
                mode="stage",
            ),
        ]
        budget = dm.ResourceBudget(max_workers=1, omp_threads=1, min_free_ram_gb=0.05)
        runner = dm.CampaignRunner(
            out_dir=tmp_path / "camp",
            campaign_name="immutable_test",
            stages=stages,
            tag="sealed_v1",
            budget=budget,
            resume=True,
            commit_on_success=True,
        )
        rep = runner.run(initial_inputs=42)
        assert rep.committed is True
        assert rep.final_output == {"ok": True, "val": 42}

        # Re-running with resume=False on a committed tag MUST raise ImmutableStageError upfront!
        runner_overwrite = dm.CampaignRunner(
            out_dir=tmp_path / "camp",
            campaign_name="immutable_test",
            stages=stages,
            tag="sealed_v1",
            budget=budget,
            resume=False,
            commit_on_success=True,
        )
        with pytest.raises(dm.ImmutableStageError):
            runner_overwrite.run(initial_inputs=99)

        # And the committed manifest/output must remain completely intact!
        assert Path(rep.manifest_path).is_file()

    def test_reproduction_package_catches_expected_outputs_tamper_and_path_traversal(
        self, tmp_path: Path
    ) -> None:
        pkg_dir = tmp_path / "repro_p0"
        dm.export_reproduction_package(
            pkg_dir,
            structure_path=PTC,
            interface="E_I",
            device="cpu",
            run_reference_checks=False,
            package_name="demotic_p0_tamper",
        )
        assert dm.verify_reproduction_package(pkg_dir).reproduced is True

        # 1. Tamper with expected_outputs.json (e.g., altering expected n_residues)
        exp_path = pkg_dir / "expected_outputs.json"
        orig_exp = exp_path.read_text(encoding="utf-8")
        exp_data = json.loads(orig_exp)
        exp_data["n_residues"] = 999999
        exp_path.write_text(json.dumps(exp_data, indent=2), encoding="utf-8")
        ver_tampered = dm.verify_reproduction_package(pkg_dir)
        assert ver_tampered.reproduced is False
        assert ver_tampered.all_inputs_verified is False
        assert any("expected_outputs" in m for m in ver_tampered.input_mismatches)

        # 2. Restore expected_outputs.json, then attempt path traversal in manifest.json
        exp_path.write_text(orig_exp, encoding="utf-8")
        manifest_path = pkg_dir / "manifest.json"
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        man["input_files_sha256"] = {"../../etc/passwd": "0" * 64}
        manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="escapes|traversal|outside"):
            dm.verify_reproduction_package(pkg_dir)
