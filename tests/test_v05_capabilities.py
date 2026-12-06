"""Comprehensive tests for Demotic v0.5.0 capabilities:
- Units-typed EnergyValue / UnitMismatchError
- Boltz & AlphaFold PredictedComplex adapters (Pose.from_boltz / Pose.from_alphafold)
- Native PDBFixer prepare_structure
- Score-space posterior calibration (Platt + Isotonic PAVA + Bayes prior-shift)
- Spearman-Brown ICC variance decomposition advisor
- Certified-axis rank aggregation + LOAO stability + bootstrap rank CIs
- Tagged, idempotent, immutable StagePipeline
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
UBQ = FIXTURES / "1UBQ.pdb"
PTC = FIXTURES / "2PTC.pdb"


class TestUnitsTypedEnergy:
    def test_energy_value_units_conversion_and_cross_unit_refusal(self) -> None:
        e_reu1 = dm.EnergyValue(-25.0, "REU")
        e_reu2 = dm.EnergyValue(-10.0, "REU")
        assert (e_reu1 + e_reu2) == dm.EnergyValue(-35.0, "REU")
        assert e_reu1 < e_reu2

        # Exact SI conversion kcal/mol <-> kJ/mol (4.184)
        e_kcal = dm.EnergyValue(-10.0, "kcal/mol")
        e_kj = e_kcal.to("kJ/mol")
        assert e_kj.unit == "kJ/mol"
        assert e_kj.value == pytest.approx(-41.84, abs=1e-9)
        assert e_kj.to("kcal/mol").value == pytest.approx(-10.0, abs=1e-9)

        # Physical kcal/mol and kJ/mol can be compared safely via exact SI conversion
        assert dm.EnergyValue(-10.0, "kcal/mol") < dm.EnergyValue(-30.0, "kJ/mol")

        # Cross-unit REU vs kcal/mol or kJ/mol MUST fail loud with UnitMismatchError!
        with pytest.raises(dm.UnitMismatchError):
            _ = e_reu1 + e_kcal
        with pytest.raises(dm.UnitMismatchError):
            _ = e_reu1 < e_kj
        with pytest.raises(dm.UnitMismatchError):
            e_reu1.to("kcal/mol")
        with pytest.raises(dm.UnitMismatchError):
            e_kcal.to("REU")
        with pytest.raises(dm.UnitMismatchError):
            _ = e_reu1 < -20.0  # untyped float refused

        # Wired onto ScoreBreakdown and InterfaceReport
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        bd = dm.ScoreFunction.beta2016(device="cpu").score_breakdown(ubq)
        assert bd.total_energy.unit == "REU"
        assert bd.total_energy.value == pytest.approx(bd.total)


class TestAdaptersAndPrep:
    def test_boltz_and_alphafold_adapters_directory_and_alignment(self, tmp_path: Path) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        n_res = ptc.n_residues

        # 1. Boltz directory layout with [0, 1] pLDDT scale
        boltz_dir = tmp_path / "boltz_out"
        boltz_dir.mkdir()
        shutil.copy(PTC, boltz_dir / "pred_model_0.pdb")
        pae = np.full((n_res, n_res), 4.5, dtype=np.float32)
        np.fill_diagonal(pae, 0.5)
        plddt_01 = np.full(n_res, 0.88, dtype=np.float32)
        np.savez(boltz_dir / "pae_pred_model_0.npz", pae=pae)
        np.savez(boltz_dir / "plddt_pred_model_0.npz", plddt=plddt_01)
        (boltz_dir / "confidence_pred_model_0.json").write_text(
            json.dumps(
                {
                    "iptm": 0.82,
                    "ptm": 0.87,
                    "confidence_score": 0.84,
                    "pair_chains_iptm": {"0": {"1": 0.82}},
                }
            ),
            encoding="utf-8",
        )

        bc = dm.Pose.from_boltz(boltz_dir, device="cpu")
        assert bc.source == "boltz"
        assert bc.pose.n_residues == n_res
        assert bc.pae is not None and bc.pae.shape == (n_res, n_res)
        assert bc.plddt is not None and bc.mean_plddt == pytest.approx(
            88.0, abs=1e-4
        )  # auto-scaled to [0, 100]!
        assert bc.iptm == pytest.approx(0.82)
        conf = dm.compute_interface_confidence(bc.pose, bc.pae, bc.plddt, "E_I")
        assert conf.ipsae_max > 0.60
        assert conf.lis == pytest.approx((12.0 - 4.5) / 12.0, abs=1e-4)

        # 2. AlphaFold3 directory layout with JSON PAE & [0, 100] pLDDT
        af_dir = tmp_path / "af3_out"
        af_dir.mkdir()
        shutil.copy(PTC, af_dir / "complex_model_0.pdb")
        (af_dir / "complex_full_data_0.json").write_text(
            json.dumps({"pae": pae.tolist(), "token_plddts": [91.0] * n_res}),
            encoding="utf-8",
        )
        (af_dir / "complex_summary_confidences_0.json").write_text(
            json.dumps({"iptm": 0.79, "ptm": 0.85, "ranking_score": 0.81}),
            encoding="utf-8",
        )
        ac = dm.Pose.from_alphafold(af_dir, device="cpu")
        assert ac.source == "alphafold"
        assert ac.mean_plddt == pytest.approx(91.0, abs=1e-4)
        assert ac.iptm == pytest.approx(0.79)
        assert ac.confidence_score == pytest.approx(0.81)

        # 3. Misaligned PAE dimension fails loud
        bad_pae_path = tmp_path / "bad_pae.npz"
        np.savez(bad_pae_path, pae=np.zeros((10, 10), dtype=np.float32))
        with pytest.raises(ValueError, match="does not match Pose residue count"):
            dm.Pose.from_boltz(PTC, pae_path=bad_pae_path, device="cpu")

    def test_pdbfixer_prepare_structure_repairs_missing_heavy_atoms(self, tmp_path: Path) -> None:
        # Strip side-chain heavy atoms (NZ, CE, CD) from LYS 6 in 1UBQ to simulate dirty RCSB PDB
        raw_lines = UBQ.read_text(encoding="utf-8").splitlines()
        stripped_lines = [
            ln
            for ln in raw_lines
            if not (
                ln.startswith("ATOM")
                and ln[22:26].strip() == "6"
                and ln[12:16].strip() in {"NZ", "CE", "CD"}
            )
        ]
        dirty_pdb = tmp_path / "dirty_1ubq.pdb"
        dirty_pdb.write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")

        prep = dm.prepare_structure(dirty_pdb, ph=7.4, device="cpu")
        assert prep.missing_heavy_atoms_added >= 3
        assert prep.pose.n_residues == 76
        score = dm.ScoreFunction.beta2016(device="cpu").score(prep.pose)
        assert np.isfinite(score)


class TestPosteriorCalibrationAndSpearmanBrown:
    def test_score_calibrator_platt_isotonic_and_bayes_prior_shift(self) -> None:
        rng = np.random.default_rng(42)
        pos = rng.normal(0.80, 0.08, size=40)
        neg = rng.normal(0.35, 0.12, size=40)

        cal_platt = dm.fit_score_calibrator(pos, neg, higher_is_better=True, method="platt")
        cal_iso = dm.fit_score_calibrator(pos, neg, higher_is_better=True, method="isotonic")

        # Monotone probabilities
        p_low = float(cal_platt.predict_proba(0.25))
        p_mid = float(cal_platt.predict_proba(0.58))
        p_high = float(cal_platt.predict_proba(0.85))
        assert 0.0 < p_low < p_mid < p_high < 1.0
        assert cal_platt.brier_score < 0.08

        assert float(cal_iso.predict_proba(0.25)) < float(cal_iso.predict_proba(0.85))
        assert cal_iso.brier_score < 0.08

        # Bayes prior shift: at 2% true binder prevalence, P(binder | score=0.58) MUST drop dramatically vs 50%
        p_mid_rare = float(cal_platt.predict_proba(0.58, prior_positive=0.02))
        assert p_mid_rare < p_mid * 0.25

        # Threshold for target posterior P(binder | s) >= 0.80 is stricter under rare prior
        t_50 = cal_platt.threshold_for_posterior(0.80)
        t_02 = cal_platt.threshold_for_posterior(0.80, prior_positive=0.02)
        assert t_02 > t_50
        assert float(cal_platt.predict_proba(t_02, prior_positive=0.02)) == pytest.approx(
            0.80, abs=1e-4
        )

        # Attached directly on CertificationReport
        cert = dm.certify(None, pos, neg, higher_is_better=True)
        assert cert.calibrator is not None
        assert float(cert.predict_proba(0.85)) > 0.85

    def test_spearman_brown_variance_decomposition_advisor(self) -> None:
        # Exact Spearman-Brown check: ICC(1,1) = 0.50 -> needs k = ceil(0.9 * 0.5 / (0.5 * 0.1)) = 9 draws for 0.90!
        assert dm.spearman_brown_draws_needed(0.50, target_reliability=0.90) == 9
        assert dm.spearman_brown_draws_needed(0.95, target_reliability=0.90) == 1
        assert dm.spearman_brown_draws_needed(-0.1, target_reliability=0.90) is None

        # End-to-end inside check_reproducibility
        rng = np.random.default_rng(99)
        rep = dm.check_reproducibility(
            lambda x: {"ipsae": x + float(rng.normal(0.0, 0.15))},
            [0.3, 0.45, 0.60, 0.75, 0.90],
            n_repeats=5,
        )
        assert "ipsae" in rep.variance_decomposition
        vd = rep.variance_decomposition["ipsae"]
        assert 0.0 <= vd.between_fraction <= 1.0
        assert vd.between_fraction + vd.within_fraction == pytest.approx(1.0)
        assert (
            vd.recommended_draws_for_090_icc is not None and vd.recommended_draws_for_090_icc >= 2
        )


class TestCertifiedRankingAndStagePipeline:
    def test_certified_rank_aggregation_loao_and_bootstrap_rank_ci(self) -> None:
        # Build one certified axis and one rejected AUC~0.5 axis
        rng = np.random.default_rng(10)
        cert_good = dm.certify(
            None,
            controls=rng.normal(0.80, 0.05, 12),
            decoys=rng.normal(0.30, 0.05, 20),
            descriptor_name="ipsae",
            higher_is_better=True,
        )
        cert_bad = dm.certify(
            None,
            controls=rng.normal(0.50, 0.20, 12),
            decoys=rng.normal(0.50, 0.20, 20),
            descriptor_name="useless_metric",
            higher_is_better=True,
        )
        assert cert_good.passed and not cert_bad.passed

        # 6 candidates where top-3 have close ipsae scores relative to Boltz noise sigma=0.06
        candidates = {
            "d1": {"ipsae": 0.72, "dg": -28.0, "useless_metric": 0.1},
            "d2": {"ipsae": 0.70, "dg": -27.0, "useless_metric": 0.9},
            "d3": {"ipsae": 0.69, "dg": -26.5, "useless_metric": 0.8},
            "d4": {"ipsae": 0.45, "dg": -18.0, "useless_metric": 0.5},
            "d5": {"ipsae": 0.30, "dg": -10.0, "useless_metric": 0.9},
            "d6_missing": {"ipsae": 0.65, "dg": None, "useless_metric": 0.2},
        }
        axes = [
            dm.RankAxis(
                "ipsae", direction="max", weight=1.0, certification=cert_good, noise_std=0.06
            ),
            dm.RankAxis("dg", direction="min", weight=1.0, noise_std=2.0),
            dm.RankAxis("useless_metric", direction="max", weight=2.0, certification=cert_bad),
        ]

        rep = dm.aggregate_certified_ranks(
            candidates,
            axes,
            require_certified=True,
            missing_policy="penalize_worst",
            top_k=3,
            n_bootstrap=800,
            seed=42,
        )
        # Rejected axis MUST be automatically excluded
        assert "useless_metric" in rep.excluded_axes
        assert rep.active_axes == ("ipsae", "dg")

        # Point rank 1 is d1, but with sigma=0.06 & dg_noise=2.0, top-3 MUST be statistically indistinguishable!
        assert rep.rankings[0].name == "d1"
        assert len(rep.indistinguishable_top_set) >= 2
        assert {"d1", "d2"}.issubset(set(rep.indistinguishable_top_set))
        assert rep.rankings[0].rank_ci95_low == 1 and rep.rankings[0].rank_ci95_high >= 2

        # Missing dg candidate was handled explicitly (not NaN!)
        d6 = next(r for r in rep.rankings if r.name == "d6_missing")
        assert d6.n_missing_axes == 1 and np.isfinite(d6.composite_score)

        # LOAO stability computed for all 2 active axes
        assert len(rep.loao_stability) == 2
        assert rep.most_influential_axis in {"ipsae", "dg"}
        assert "Leave-One-Axis-Out" in rep.to_markdown()

    def test_stage_pipeline_idempotent_and_immutable_after_commit(self, tmp_path: Path) -> None:
        calls = {"s1": 0, "s2": 0}

        pipe = dm.StagePipeline(tmp_path / "runs", tag="round2_batchA")
        out1, rec1 = pipe.run_stage(
            "prefilter",
            lambda: calls.__setitem__("s1", calls["s1"] + 1) or {"kept": ["d1", "d2"]},
            inputs={"n": 100},
        )
        assert out1 == {"kept": ["d1", "d2"]} and rec1.from_cache is False and calls["s1"] == 1

        # Re-running with identical inputs is idempotent (hits cache, does not re-execute)
        out1_b, rec1_b = pipe.run_stage(
            "prefilter",
            lambda: calls.__setitem__("s1", calls["s1"] + 1) or {"kept": ["SHOULD_NOT_RUN"]},
            inputs={"n": 100},
        )
        assert out1_b == {"kept": ["d1", "d2"]} and rec1_b.from_cache is True and calls["s1"] == 1

        # Commit seals the tag permanently
        stamp = pipe.commit(note="verified round2 batch")
        assert pipe.is_committed is True
        assert stamp.demotic_version == dm.__version__

        # Reloading the same tag from disk still enforces immutability
        pipe_reloaded = dm.StagePipeline(tmp_path / "runs", tag="round2_batchA")
        assert pipe_reloaded.is_committed is True

        # Cached read with identical inputs still works safely
        out1_c, rec1_c = pipe_reloaded.run_stage("prefilter", lambda: {}, inputs={"n": 100})
        assert out1_c == {"kept": ["d1", "d2"]} and rec1_c.from_cache is True

        # Attempting to overwrite a committed stage with changed inputs MUST raise ImmutableStageError!
        with pytest.raises(dm.ImmutableStageError):
            pipe_reloaded.run_stage("prefilter", lambda: {"kept": []}, inputs={"n": 200})

        # Attempting to add a new stage to a committed tag MUST raise ImmutableStageError!
        with pytest.raises(dm.ImmutableStageError):
            pipe_reloaded.run_stage("extra_stage", lambda: {"x": 1}, inputs={"k": 1})

        # Double-commit raises ImmutableStageError
        with pytest.raises(dm.ImmutableStageError):
            pipe_reloaded.commit()
