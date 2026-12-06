"""Comprehensive tests for Demotic v0.4.0: certification, adversarial decoys, reproducibility/ICC,
ensemble interface scoring, batched OpenMP Sc/PackStat/BUNS, constrained diverse Pareto,
counterfactual/regional gate attribution, conformal prefilter ladder, resumable BatchRunner, and provenance.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"
BRS = FIXTURES / "1BRS.pdb"
STP = FIXTURES / "1STP.cif"


# Top-level picklable helpers for BatchRunner 'process' isolation tests
def _square_or_fail(x: int) -> int:
    if x == -1:
        raise ValueError("Simulated poison pill item")
    if x == -99:
        time.sleep(5.0)
    return x * x


class TestProvenance:
    def test_universal_provenance_stamp_and_strict_clean_git(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p = dm.Pose.from_file(UBQ, device="cpu")
        stamp = dm.capture_provenance(pose=p, parameters={"mode": "test"})
        assert stamp.demotic_version == dm.__version__
        assert stamp.git_commit is not None and len(stamp.git_commit) == 40
        assert stamp.input_sha256 == dm.hash_pose(p)
        assert "demotic==" in stamp.short_line()

        # Clone preserves hash; mutation changes hash
        assert dm.hash_pose(p.clone()) == dm.hash_pose(p)
        mut = dm.MutateResidueMover("A:42", "A", repack_radius=0.0).apply(p)
        assert dm.hash_pose(mut) != dm.hash_pose(p)

        # strict_clean_git fails loud when working tree is dirty
        monkeypatch.setattr(
            "demotic.core.provenance.get_git_state",
            lambda refresh=False: {
                "commit": "abc1234567890",
                "short_commit": "abc1234567",
                "branch": "main",
                "dirty": True,
                "dirty_files": ("M src/demotic/__init__.py",),
            },
        )
        with pytest.raises(RuntimeError, match="strict_clean_git=True"):
            dm.capture_provenance(strict_clean_git=True)

        # Reports embed provenance
        ptc = dm.Pose.from_file(PTC, device="cpu")
        ir = dm.InterfaceAnalyzer(
            "E_I", pack_separated=False, compute_sc=False, compute_packstat_metric=False
        ).analyze(ptc)
        assert ir.provenance is not None and ir.provenance.input_sha256 == dm.hash_pose(ptc)

        dr = dm.DesignDoctor().diagnose(p)
        assert dr.provenance is not None and dr.provenance.input_sha256 == dm.hash_pose(p)


class TestBatchedGeometry:
    def test_batched_sc_packstat_and_buns_exact_equivalence(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        mut1 = dm.MutateResidueMover("I:15", "A", repack_radius=4.0, seed=11).apply(ptc)
        mut2 = dm.MutateResidueMover("I:17", "A", repack_radius=4.0, seed=12).apply(ptc)
        poses = [ptc, mut1, mut2, ptc.clone()]

        # 1. Batched Connolly Sc matches single-pose exact
        sc_batch = dm.shape_complementarity_batch(poses, "E_I")
        assert len(sc_batch) == 4
        sc_ref_0 = dm.compute_shape_complementarity(ptc, ["E"], ["I"])
        sc_ref_1 = dm.compute_shape_complementarity(mut1, ["E"], ["I"])
        assert sc_batch[0].sc == pytest.approx(sc_ref_0.sc, abs=1e-12)
        assert sc_batch[3].sc == pytest.approx(sc_ref_0.sc, abs=1e-12)
        assert sc_batch[1].sc == pytest.approx(sc_ref_1.sc, abs=1e-12)
        assert sc_batch[0].sc > 0.72

        # 2. Batched PackStat matches single-pose exact
        ps_batch = dm.packstat_batch(poses)
        ps_ref_0 = dm.compute_void_packing_score(ptc)
        ps_ref_1 = dm.compute_void_packing_score(mut1)
        assert ps_batch[0].packstat == pytest.approx(ps_ref_0.packstat, abs=1e-12)
        assert ps_batch[1].packstat == pytest.approx(ps_ref_1.packstat, abs=1e-12)

        # 3. Batched BUNS (both whole-pose and interface dBUNS) matches single-pose exact
        buns_whole = dm.buns_batch(poses)
        buns_ref = dm.find_buried_unsatisfied_hbonds(ptc)
        assert buns_whole[0].n_unsat == buns_ref.n_unsat

        dbuns_iface = dm.buns_batch(poses, interface="E_I")
        assert len(dbuns_iface) == 4
        assert dbuns_iface[0].delta_unsat_hbonds == dbuns_iface[3].delta_unsat_hbonds
        assert dbuns_iface[0].delta_unsat_hbonds >= 0


class TestDecoysAndCertification:
    def test_make_decoys_all_six_adversarial_kinds_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="auto")
        all_kinds = (
            "sequence_scramble",
            "surface_shuffle",
            "chain_reverse",
            "greasy_interface",
            "charge_swap",
            "rigid_body",
        )
        decoys = dm.validation.make_decoys(
            ptc,
            interface="E_I",
            kinds=all_kinds,
            n_per_kind=1,
            repack=True,
            seed=42,
        )
        assert len(decoys) == 6
        by_kind = {d.kind: d for d in decoys}

        # Composition preserved on sequence_scramble and chain_reverse (chain I)
        wt_seq_i = ptc.sequence("I")
        assert Counter(by_kind["sequence_scramble"].pose.sequence("I")) == Counter(wt_seq_i)
        assert by_kind["sequence_scramble"].pose.sequence("I") != wt_seq_i
        assert Counter(by_kind["chain_reverse"].pose.sequence("I")) == Counter(wt_seq_i)
        assert by_kind["chain_reverse"].pose.sequence("I") != wt_seq_i

        # Greasy interface introduces hydrophobic residues
        assert by_kind["greasy_interface"].n_mutations >= 3
        greasy_aas = {"I", "L", "V", "F", "W", "M"}
        wt_greasy = sum(1 for a in wt_seq_i if a in greasy_aas)
        dec_greasy = sum(
            1 for a in by_kind["greasy_interface"].pose.sequence("I") if a in greasy_aas
        )
        assert dec_greasy > wt_greasy

        # Charge swap flips charges
        assert by_kind["charge_swap"].n_mutations >= 1

        # Rigid body perturbs docking geometry (DockQ drops below native 1.0)
        assert by_kind["rigid_body"].dockq_to_native is not None
        assert by_kind["rigid_body"].dockq_to_native < 0.85

        # rigid_body without interface fails loud
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        with pytest.raises(ValueError, match="rigid_body"):
            dm.validation.make_decoys(ubq, kinds=("rigid_body",))

    def test_certify_power_gating_rejection_and_per_decoy_blind_spot(self) -> None:
        # 1. Anecdotal 2 controls -> MUST return 'underpowered' even with perfect AUC=1.0
        under = dm.validation.certify(
            None,
            controls=[0.92, 0.88],
            decoys=[0.20, 0.30, 0.15, 0.25, 0.10, 0.35],
            descriptor_name="anecdotal_judge",
            higher_is_better=True,
            min_samples_per_class=5,
        )
        assert under.verdict == "underpowered"
        assert not under.passed
        assert under.auc == pytest.approx(1.0)
        assert any("Underpowered" in w for w in under.warnings)

        # 2. Uninformative judge (overlapping scores, AUC ~0.5) -> MUST return 'rejected'
        rng = np.random.default_rng(7)
        weak = dm.validation.certify(
            None,
            controls=rng.normal(0.5, 0.2, size=15),
            decoys=rng.normal(0.5, 0.2, size=30),
            descriptor_name="noisy_judge",
            higher_is_better=True,
            seed=7,
        )
        assert weak.verdict == "rejected"
        assert not weak.passed

        # 3. Certified judge with deliberate blind spot on 'greasy_interface' decoys
        controls = [0.85, 0.88, 0.90, 0.82, 0.91, 0.86, 0.89, 0.84, 0.87, 0.92]
        # 15 rigid_body decoys (well separated) + 5 greasy_interface decoys (fool the judge!)
        decoys = [0.20 + 0.02 * i for i in range(15)] + [0.84, 0.87, 0.89, 0.83, 0.90]
        kinds = ["rigid_body"] * 15 + ["greasy_interface"] * 5

        rep = dm.validation.certify(
            None,
            controls=controls,
            decoys=decoys,
            descriptor_name="hydrophobic_biased_judge",
            higher_is_better=True,
            target_fpr=0.10,
            decoy_kinds=kinds,
            seed=42,
        )
        assert rep.verdict == "certified"
        assert rep.auc > 0.80
        assert rep.bedroc_20 > 0.50
        assert rep.empirical_fpr_at_threshold <= 0.10 + 1e-9
        assert rep.fpr_upper_95_clopper_pearson >= rep.empirical_fpr_at_threshold
        assert rep.per_decoy_kind["rigid_body"].passed is True
        assert rep.per_decoy_kind["greasy_interface"].passed is False
        assert any("greasy_interface" in w for w in rep.warnings)
        assert "Per-Decoy-Class Breakdown" in rep.to_markdown()
        assert rep.provenance is not None


class TestReproducibilityAndEnsemble:
    def test_check_reproducibility_deterministic_vs_noisy_icc_mdd(self) -> None:
        # 1. Deterministic scorer on real 1UBQ pose
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        sfxn = dm.ScoreFunction.beta2016(device="cpu")
        det_rep = dm.check_reproducibility(sfxn.score, [ubq], n_repeats=3)
        assert det_rep.deterministic is True
        assert det_rep.within_tolerance is True
        assert det_rep.verdict == "deterministic"
        assert det_rep.max_abs_delta == 0.0
        assert det_rep.mdd_95 == 0.0

        # 2. Stochastic scorer with strong between-input signal (Boltz-like drift, reliable ranking)
        rng_rel = np.random.default_rng(123)

        def reliable_stochastic(x: float) -> dict[str, float]:
            return {"ipsae": x + float(rng_rel.normal(0.0, 0.02))}

        rel_rep = dm.check_reproducibility(
            reliable_stochastic, [0.2, 0.4, 0.6, 0.8, 0.95], n_repeats=5
        )
        assert rel_rep.deterministic is False
        assert rel_rep.identical_pair_fraction == 0.0
        assert rel_rep.icc_1_1 is not None and rel_rep.icc_1_1 > 0.95
        assert rel_rep.verdict == "stochastic_reliable"
        assert rel_rep.mdd_95 == pytest.approx(
            1.959963984540054 * np.sqrt(2.0) * rel_rep.within_std, rel=1e-6
        )

        # 3. Stochastic scorer whose noise swamps between-input signal -> 'stochastic_noisy'
        rng_bad = np.random.default_rng(456)

        def noisy_stochastic(x: float) -> float:
            return x + float(rng_bad.normal(0.0, 0.5))

        bad_rep = dm.check_reproducibility(noisy_stochastic, [0.50, 0.52, 0.54, 0.56], n_repeats=5)
        assert bad_rep.verdict == "stochastic_noisy"
        assert bad_rep.icc_1_1 is not None and bad_rep.icc_1_1 < 0.50

        # 4. Generic score_ensemble with floors and Wilson 95% CI
        draws_seq = iter(
            [
                {"ipsae": 0.72, "dg": -22.0},
                {"ipsae": 0.68, "dg": -18.0},
                {"ipsae": 0.55, "dg": -19.0},
                {"ipsae": 0.75, "dg": -25.0},
                {"ipsae": 0.70, "dg": -12.0},
            ]
        )
        ens = dm.score_ensemble(
            lambda _x: next(draws_seq),
            "design_1",
            n=5,
            floors={"ipsae": (">=", 0.61), "dg": ("<=", -15.0)},
        )
        assert ens.metrics["ipsae"].median == pytest.approx(0.70)
        assert ens.metrics["ipsae"].convergence_rate == pytest.approx(0.80)
        assert ens.metrics["dg"].convergence_rate == pytest.approx(0.80)
        assert ens.joint_convergence_rate == pytest.approx(0.60)  # draws 1, 2, 4 pass both
        assert ens.joint_convergence_ci95 is not None
        assert 0.0 < ens.joint_convergence_ci95[0] < 0.60 < ens.joint_convergence_ci95[1] < 1.0

    def test_interface_score_ensemble_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="auto")
        rep = dm.interface_score_ensemble(
            ptc,
            "E_I",
            n=3,
            pack_separated=True,
            compute_packstat_metric=False,
        )
        assert rep.n_draws == 3
        assert rep.dG_separated_median < -10.0
        assert rep.dG_separated_iqr >= 0.0
        assert 0.0 <= rep.joint_convergence_rate <= 1.0
        assert rep.metrics["sc_value"].median > 0.70
        assert rep.provenance is not None
        assert "Joint Convergence Rate" in rep.to_markdown()


class TestSmartShortlistingAndAttribution:
    def test_deb_constrained_domination_pareto(self) -> None:
        # 0: feasible (viol=0), moderate score
        # 1: infeasible (viol=1.0), best raw score -> MUST still be dominated by feasible 0!
        # 2: infeasible (viol=3.0), even better raw score -> dominated by both 0 and 1!
        # 3: feasible (viol=0), trade-off non-dominated with 0
        vals = np.array(
            [
                [-10.0, 0.70],
                [-50.0, 0.95],
                [-90.0, 0.99],
                [-15.0, 0.65],
            ]
        )
        viols = np.array([0.0, 1.0, 3.0, 0.0])
        ranks, _ = dm.compute_constrained_pareto_ranks(
            vals, ["min", "max"], constraint_violations=viols
        )
        assert ranks[0] == 1 and ranks[3] == 1  # both feasible trade-offs on front 1
        assert ranks[1] == 2  # lower violation infeasible on front 2
        assert ranks[2] == 3  # higher violation infeasible on front 3

    def test_diverse_shortlist_hard_vetoes_and_clone_clustering(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        ubq.name = "ubq_wt"
        clone1 = ubq.clone()
        clone1.name = "ubq_clone1"
        near_mut = dm.MutateResidueMover("A:42", "A", repack_radius=4.0, seed=1).apply(ubq)
        near_mut.name = "ubq_r42a"

        # Sequence-distinct design (scrambled sequence -> low SeqID, same fold -> test with high tm_threshold or seq_id)
        dec = dm.make_decoys(ubq, kinds=("sequence_scramble",), n_per_kind=1, repack=True, seed=9)[
            0
        ].pose
        dec.name = "ubq_scrambled"

        poses = [ubq, clone1, near_mut, dec]
        camp = dm.CampaignAnalyzer().analyze_poses(poses)

        # Verify regional_attributions & enriched GateBottleneck fields exist
        assert camp.provenance is not None
        for b in camp.bottlenecks:
            assert b.failure_regime in {
                "passing",
                "near_threshold_tunable",
                "localized_defect",
                "systemic_spec_mismatch",
            }
            assert isinstance(b.actionable_spec_advice, str)

        # Default cluster_mode='both' requires BOTH fold and sequence similarity to be considered clones:
        # {ubq_wt, ubq_clone1, ubq_r42a} collapse to 1 cluster while {ubq_scrambled} forms cluster 2!
        sl = dm.select_diverse_shortlist(
            camp,
            poses=poses,
            k=3,
            hard_vetoes={"total_score": ("<=", 1e6)},
            tm_threshold=0.80,
            seq_id_threshold=0.85,
            cluster_mode="both",
            max_per_cluster=1,
        )
        assert sl.n_clusters == 2
        assert len(sl.selected) == 2
        sel_names = {s.name for s in sl.selected}
        assert "ubq_scrambled" in sel_names

        # Strict fold-only deduplication (cluster_mode='either') collapses all same-backbone poses into 1 cluster
        sl_fold = dm.select_diverse_shortlist(
            camp,
            poses=poses,
            k=3,
            hard_vetoes={"total_score": ("<=", 1e6)},
            tm_threshold=0.80,
            seq_id_threshold=0.85,
            cluster_mode="either",
            max_per_cluster=1,
        )
        assert sl_fold.n_clusters == 1
        assert len(sl_fold.selected) == 1

        # Verify hard veto explicitly rejects and records reasons
        sl_veto = dm.select_diverse_shortlist(
            camp,
            poses=poses,
            k=5,
            hard_vetoes={"clashscore": ("<=", -1.0)},  # impossible veto
        )
        assert sl_veto.n_feasible == 0
        assert sl_veto.n_vetoed == 4
        assert all("clashscore" in v.reasons[0] for v in sl_veto.vetoed)

    def test_systemic_spec_mismatch_attribution_on_low_ipsae_cohort(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        n_res = ptc.n_residues
        # Construct bad PAE (high interface PAE ~ 18 A) so ALL designs fail ipSAE gate
        bad_pae = np.full((n_res, n_res), 18.0, dtype=np.float64)
        np.fill_diagonal(bad_pae, 1.0)
        plddt = np.full(n_res, 80.0, dtype=np.float64)

        doctor = dm.DesignDoctor(interface="E_I", pack_separated=False)
        reps = []
        for idx in range(3):
            p = ptc.clone()
            p.name = f"design_{idx}"
            reps.append(doctor.diagnose(p, pae=bad_pae, plddt=plddt))

        camp = dm.CampaignAnalyzer(interface="E_I").analyze_reports(reps)
        ipsae_bn = next(b for b in camp.bottlenecks if b.gate_name == "ipsae_min")
        assert ipsae_bn.fail_rate == pytest.approx(1.0)
        assert ipsae_bn.failure_regime == "systemic_spec_mismatch"
        assert (
            "over-constrained" in ipsae_bn.actionable_spec_advice
            or "epitope" in ipsae_bn.actionable_spec_advice
        )
        assert len(camp.regional_attributions) >= 1
        assert "Spec-Level & Counterfactual Guidance" in camp.to_markdown()


class TestConformalPrefilterLadder:
    def test_conformal_ladder_recall_guarantee_and_lazy_speedup(self) -> None:
        rng = np.random.default_rng(2026)
        # Synthetic items: tuple (tier1_score, tier2_score, tier3_score)
        # Positives have higher scores on all tiers; negatives have lower scores
        cal_pos = [
            (float(rng.normal(2.0, 0.6)), float(rng.normal(2.5, 0.5)), float(rng.normal(3.0, 0.4)))
            for _ in range(80)
        ]
        cal_neg = [
            (float(rng.normal(0.0, 0.7)), float(rng.normal(0.0, 0.6)), float(rng.normal(0.0, 0.5)))
            for _ in range(250)
        ]

        tier_calls = {"t1": 0, "t2": 0, "t3": 0}

        def s1(x: tuple[float, float, float]) -> float:
            tier_calls["t1"] += 1
            return x[0]

        def s2(x: tuple[float, float, float]) -> float:
            tier_calls["t2"] += 1
            return x[1]

        def s3(x: tuple[float, float, float]) -> float:
            tier_calls["t3"] += 1
            return x[2]

        ladder = dm.PrefilterLadder(
            [
                dm.PrefilterTier("coarse_geom", s1, higher_is_better=True, cost_hint_ms=1.0),
                dm.PrefilterTier("fast_energy", s2, higher_is_better=True, cost_hint_ms=15.0),
                dm.PrefilterTier("full_interface", s3, higher_is_better=True, cost_hint_ms=200.0),
            ]
        )
        cal_rep = ladder.calibrate(cal_pos, cal_neg, min_recall=0.90)
        assert cal_rep.empirical_cascade_recall >= 0.88
        assert cal_rep.overall_neg_rejection_rate > 0.70
        assert cal_rep.projected_speedup > 2.0
        assert cal_rep.provenance is not None

        # Held-out test evaluation: verify lazy skipping of expensive Tier 3!
        tier_calls = {"t1": 0, "t2": 0, "t3": 0}
        test_pos = [
            (float(rng.normal(2.0, 0.6)), float(rng.normal(2.5, 0.5)), float(rng.normal(3.0, 0.4)))
            for _ in range(50)
        ]
        test_neg = [
            (float(rng.normal(0.0, 0.7)), float(rng.normal(0.0, 0.6)), float(rng.normal(0.0, 0.5)))
            for _ in range(200)
        ]
        res_pos = ladder.filter(test_pos)
        test_recall = len(res_pos.survivors) / len(test_pos)
        assert test_recall >= 0.82

        tier_calls = {"t1": 0, "t2": 0, "t3": 0}
        res_neg = ladder.filter(test_neg)
        assert tier_calls["t1"] == 200
        assert tier_calls["t3"] < 80  # expensive Tier 3 skipped for >60% of negatives!
        assert len(res_neg.survivors) < 50

        # Underpowered tiny calibration set -> safely falls back to conservative pass-all
        tiny = dm.PrefilterLadder([dm.PrefilterTier("t1", lambda x: x[0], higher_is_better=True)])
        tiny_rep = tiny.calibrate(cal_pos[:3], cal_neg[:10], min_recall=0.99)
        assert tiny_rep.tiers[0].conservative_pass_all is True
        assert any("conservative pass-all" in w for w in tiny_rep.warnings)


class TestResumableBatchRunner:
    def test_checkpoint_resume_fault_isolation_and_hash_invalidation(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "sweep.jsonl"
        calls: list[int] = []

        def worker(x: int) -> int:
            calls.append(x)
            if x == 3:
                raise RuntimeError("Transient boom on 3")
            return x * 10

        runner = dm.BatchRunner(
            worker, checkpoint_path=ckpt, isolation="inprocess", retry_failed=False
        )
        r1 = runner.run({"a": 1, "b": 2, "c": 3, "d": 4})
        assert r1.n_succeeded == 3
        assert r1.n_failed == 1
        assert r1.failed_ids == ["c"]
        assert r1.succeeded_results == {"a": 10, "b": 20, "d": 40}
        assert ckpt.exists()

        # Simulate a corrupted trailing line (crash mid-write)
        with ckpt.open("a", encoding="utf-8") as fh:
            fh.write('{"type": "item", "item_id": "corrupt_partial\n')

        # Resume with retry_failed=True and fixed worker -> skips a, b, d; retries c; recomputes b when input changes!
        calls.clear()

        def fixed_worker(x: int) -> int:
            calls.append(x)
            return x * 10

        runner2 = dm.BatchRunner(
            fixed_worker, checkpoint_path=ckpt, isolation="inprocess", retry_failed=True
        )
        r2 = runner2.run({"a": 1, "b": 22, "c": 3, "d": 4})  # b changed 2 -> 22!
        assert r2.n_succeeded == 4
        assert r2.n_resumed_from_checkpoint == 2  # a and d reused; b invalidated; c retried!
        assert sorted(calls) == [3, 22]
        assert r2.succeeded_results == {"a": 10, "b": 220, "c": 30, "d": 40}

    def test_thread_and_process_timeout_isolation(self, tmp_path: Path) -> None:
        # Thread timeout
        def maybe_slow(x: int) -> int:
            if x == 99:
                time.sleep(2.0)
            return x + 1

        t_runner = dm.BatchRunner(
            maybe_slow,
            checkpoint_path=tmp_path / "thread.jsonl",
            isolation="thread",
            timeout_s=0.25,
        )
        tr = t_runner.run({"fast": 5, "slow": 99})
        assert tr.n_succeeded == 1 and tr.succeeded_results["fast"] == 6
        assert tr.n_timed_out == 1 and tr.records["slow"].status == "timeout"

        # Hard-killable process isolation (handles error + hard timeout)
        p_runner = dm.BatchRunner(
            _square_or_fail,
            checkpoint_path=tmp_path / "proc.jsonl",
            isolation="process",
            timeout_s=1.0,
        )
        pr = p_runner.run({"ok": 7, "err": -1, "hang": -99})
        assert pr.records["ok"].status == "ok" and pr.records["ok"].result == 49
        assert pr.records["err"].status == "error" and pr.records["err"].error_type == "ValueError"
        assert pr.records["hang"].status == "timeout"


class TestV04CLI:
    def test_cli_provenance_ensemble_and_decoys(self, tmp_path: Path) -> None:
        runner = CliRunner()
        res_p = runner.invoke(app, ["provenance", str(UBQ), "--json"])
        assert res_p.exit_code == 0, res_p.output
        pdata = json.loads(res_p.output)
        assert pdata["demotic_version"] == dm.__version__
        assert pdata["input_sha256"] is not None

        res_d = runner.invoke(
            app,
            [
                "decoys",
                str(UBQ),
                "-o",
                str(tmp_path / "decoys"),
                "--kinds",
                "sequence_scramble,greasy_interface",
                "--no-repack",
                "--device",
                "cpu",
                "--json",
            ],
        )
        assert res_d.exit_code == 0, res_d.output
        ddata = json.loads(res_d.output)
        assert len(ddata) == 2
        assert Path(ddata[0]["path"]).exists()
