"""Comprehensive v0.7.0 tests: Antibody/VHH IMGT + TAP + Germinal physics, DBTL Active Learning,
Model-Agnostic CoDesignCampaign, and 24-Tool Agentic Interface.

Validated directly on real experimental RCSB crystal structures:
- ``tests/fixtures/1MEL.pdb``: Camelid VHH nanobody cAb-Lys3 bound to lysozyme
- ``tests/fixtures/1VFB.pdb``: D1.3 Fv (VH + VL kappa) bound to lysozyme (1.8 A)
- ``tests/fixtures/2PTC.pdb``: Trypsin-BPTI protease-inhibitor complex
- ``tests/fixtures/1UBQ.pdb``: Ubiquitin monomer (non-antibody negative control)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
MEL = FIXTURES / "1MEL.pdb"
VFB = FIXTURES / "1VFB.pdb"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


class TestAntibodyVHHAndEpitopePhysics:
    """Real crystal-structure validation of IMGT annotation, Germinal paratope/helix, TAP, and epitope audit."""

    def test_vhh_nanobody_1mel_imgt_paratope_and_tap(self) -> None:
        pose = dm.Pose.from_file(MEL, chains=["A", "L"], device="cpu")
        rep = dm.analyze_antibody_interface(pose)

        assert rep.modality == "VHH"
        assert rep.antibody_chains == ("A",)
        assert rep.antigen_chains == ("L",)

        ann_a = rep.annotations["A"]
        assert ann_a.domain_type == "VHH"
        assert ann_a.disulfide_verified_3d is True
        assert ann_a.vhh_hallmark_score >= 3  # F37, E44, R45, G47 camelid FR2 hallmarks
        assert ann_a.region_sequences["CDR1"] == "GYTIGPYC"
        assert ann_a.region_sequences["CDR2"] == "INMGGGIT"
        assert len(ann_a.region_sequences["CDR3"]) == 26  # extended camelid CDR-H3

        # cAb-Lys3 binds lysozyme strictly via CDRs with zero helical collapse
        assert rep.cdr_contact_fraction == pytest.approx(1.0)
        assert rep.n_cdr_contacts >= 15
        assert rep.per_cdr_contacts["A:CDR3"] >= 8
        assert rep.cdr_helical_collapse_flag is False
        assert rep.tap.n_red_flags == 0
        assert rep.tap.sfvcsp is None  # single-domain VHH has no VH-VL charge asymmetry
        assert rep.provenance is not None

        # JSON + Markdown round-trip
        d = rep.to_dict()
        assert json.loads(json.dumps(d))["modality"] == "VHH"
        assert "Demotic Antibody / VHH Audit" in rep.to_markdown()

    def test_fv_antibody_1vfb_imgt_his_pos_fix_tap_and_epitope_targeting(self) -> None:
        pose = dm.Pose.from_file(VFB, device="cpu")
        # Verify proactive Pose._strip_terminal_variants fix: HIS_POS is properly 'H' & is_polymer=True
        a30 = next(r for r in pose.residues if r.pdb_label == "A:30")
        assert a30.res_name == "HIS" and a30.aa1 == "H" and a30.is_polymer is True

        rep = dm.analyze_antibody_interface(pose)
        assert rep.modality == "Fv"
        assert rep.annotations["A"].domain_type == "VL_kappa"
        assert rep.annotations["B"].domain_type == "VH"
        assert rep.annotations["A"].disulfide_verified_3d is True
        assert rep.annotations["B"].disulfide_verified_3d is True
        # With HIS_POS fixed, VL CDR1 = GNIHNY (6) and CDR3 = QHFWSTPRT (9) — exact D1.3 sequences!
        assert rep.annotations["A"].region_sequences["CDR1"] == "GNIHNY"
        assert rep.annotations["A"].region_sequences["CDR3"] == "QHFWSTPRT"
        assert rep.annotations["B"].region_sequences["CDR1"] == "GFSLTGYG"
        assert rep.annotations["B"].region_sequences["CDR3"] == "ARERDYRLDY"

        # Paratope + Raybould (2019) TAP metrics on real clinical-like D1.3 Fv
        assert rep.cdr_contact_fraction >= 0.80
        assert rep.cdr_helical_collapse_flag is False
        assert 85.0 <= rep.tap.psh_cdr <= 165.0
        assert rep.tap.psh_flag in ("green", "amber")
        assert rep.tap.n_red_flags == 0
        assert rep.tap.sfvcsp is not None and rep.tap.sfvcsp_flag == "green"
        assert rep.tap.n_red_flags == 0

        # Composable CDRSelector & EpitopeSelector algebra
        cdr_sel = dm.CDRSelector(chains="B", regions=("CDR3",))
        iface_sel = dm.InterfaceSelector(["A", "B"], ["C"], cutoff=5.0)
        h3_contacts = (cdr_sel & iface_sel).count(pose)
        assert h3_contacts >= 4

        # Epitope-targeting audit: verify ON-epitope vs OFF-epitope drift detection
        # First get true contacted lysozyme residues (chain C) around D1.3 epitope (C:116-125)
        ep_on = dm.analyze_epitope_targeting(
            pose, binder_chains=["A", "B"], target_chains=["C"], target_epitope=["C:116-125"]
        )
        assert ep_on.on_epitope is True
        assert ep_on.epitope_recall >= 0.40
        assert ep_on.min_distance_to_epitope_A < 4.0

        # Opposite face of lysozyme (far from D1.3 binding site) -> off-epitope drift!
        ep_off = dm.analyze_epitope_targeting(
            pose, binder_chains=["A", "B"], target_chains=["C"], target_epitope=["C:40-46"]
        )
        assert ep_off.on_epitope is False
        assert ep_off.epitope_recall == 0.0

        # EpitopeSelector selects exact requested patch
        ep_sel = dm.EpitopeSelector(["C:116-120"], patch_radius=0.0)
        assert ep_sel.count(pose) == 5

    def test_non_antibody_protein_classified_cleanly(self) -> None:
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        ann = dm.annotate_antibody(ubq)
        assert ann["A"].is_antibody is False
        assert ann["A"].domain_type == "non_antibody"
        with pytest.raises(ValueError, match="No immunoglobulin"):
            dm.analyze_antibody_interface(ubq)


class TestDBTLClosedLoopAndActiveLearning:
    """Prospective wet-lab judge audit, autonomous rule updates, censoring-aware GP & Kriging Believer."""

    def test_dbtl_ledger_persistence_prospective_audit_and_rule_rewriting(
        self, tmp_path: Path
    ) -> None:
        ledger_path = tmp_path / "campaign_dbtl.jsonl"
        ledger = dm.DBTLLedger(ledger_path)
        rng = np.random.default_rng(7)

        # 10 wet-lab hits: high sc_value (~0.76), good dG (~-32), noisy decoy_metric (~0.5)
        # 12 wet-lab failures (including right-censored KD > 10000 nM & in-silico-passed FP traps!)
        for i in range(10):
            did = f"hit_{i}"
            ledger.register_design(
                did,
                round_id=0,
                sequence="ACDEFGHIKL" + chr(65 + i),
                features={
                    "sc_value": float(rng.normal(0.76, 0.03)),
                    "dG_separated": float(rng.normal(-32.0, 2.5)),
                    "hallucinated_score": float(rng.normal(0.50, 0.15)),
                },
                failure_bucket="passes_all",
                in_silico_passed=True,
            )
            ledger.record_assay(
                did,
                "spr_kd_nm",
                float(rng.uniform(2.0, 45.0)),
                unit="nM",
                higher_is_better=False,
                censoring="exact",
                hit_threshold=100.0,
            )

        for i in range(12):
            did = f"fail_{i}"
            is_censored = i % 2 == 0
            ledger.register_design(
                did,
                round_id=0,
                sequence="WXYZABCDEF" + chr(65 + i),
                features={
                    "sc_value": float(rng.normal(0.54, 0.04)),
                    "dG_separated": float(rng.normal(-16.0, 3.0)),
                    "hallucinated_score": float(rng.normal(0.52, 0.15)),
                },
                failure_bucket="docks_but_packs_badly" if i < 6 else "passes_all",
                in_silico_passed=(i >= 6),  # 6 false-positive traps!
            )
            ledger.record_assay(
                did,
                "spr_kd_nm",
                10000.0 if is_censored else float(rng.uniform(400.0, 3000.0)),
                unit="nM",
                higher_is_better=False,
                censoring="right_censored" if is_censored else "exact",
                hit_threshold=100.0,
            )

        # Reload from atomic JSONL disk persistence
        reloaded = dm.DBTLLedger(ledger_path)
        assert len(reloaded.designs) == 22
        assert len(reloaded.assays) == 22

        audit = reloaded.audit_in_silico_judges("spr_kd_nm", n_bootstrap=300, seed=42)
        assert audit.n_tested == 22
        assert audit.n_hits == 10
        assert audit.n_failures == 12
        assert audit.n_in_silico_passed_wet_lab_failed == 6

        by_feat = {u.feature_name: u for u in audit.rule_updates}
        assert by_feat["sc_value"].action == "tighten_gate"
        assert by_feat["sc_value"].wet_lab_auc >= 0.90
        assert by_feat["dG_separated"].action == "tighten_gate"
        assert by_feat["hallucinated_score"].action == "downweight_or_drop"
        assert "Prospective Wet-Lab Audit" in audit.to_markdown()

    def test_censoring_aware_gp_and_kriging_believer_batch_diversity(self) -> None:
        ledger = dm.DBTLLedger()
        rng = np.random.default_rng(123)

        # Ground-truth landscape: pKD = 6 + 3 * x1 - 1.5 * x2 (lower KD = better)
        for i in range(16):
            x1 = float(rng.uniform(-1.0, 1.5))
            x2 = float(rng.uniform(-1.0, 1.0))
            pkd = 6.5 + 2.2 * x1 - 1.2 * x2 + float(rng.normal(0.0, 0.12))
            kd_nm = float(10.0 ** (9.0 - pkd))  # nM
            censored = kd_nm > 10000.0
            did = f"train_{i}"
            ledger.register_design(
                did,
                sequence=f"SEQ{i:02d}" + ("A" * 15),
                features={"x1": x1, "x2": x2},
            )
            ledger.record_assay(
                did,
                "spr_kd_nm",
                10000.0 if censored else kd_nm,
                higher_is_better=False,
                censoring="right_censored" if censored else "exact",
                hit_threshold=100.0,
            )

        # Untested pool: 1 true elite + 2 near-clones of elite + 1 distinct elite + 4 weak decoys
        pool_specs = [
            ("elite_a", "GGGGGGGGGGAAAAAAAAAA", 1.8, -0.9),
            ("elite_a_clone1", "GGGGGGGGGGAAAAAAAAAB", 1.79, -0.89),  # 95% identical clone
            ("elite_a_clone2", "GGGGGGGGGGAAAAAAAAAC", 1.78, -0.88),
            ("elite_b_diverse", "TTTTTTTTTTCCCCCCCCCC", 1.65, -0.85),  # distinct sequence!
            ("weak_1", "DDDDDDDDDDEEEEEEEEEE", -0.8, 0.9),
            ("weak_2", "KKKKKKKKKKRRRRRRRRRR", -0.5, 0.8),
            ("uncertain_far", "WWWWWWWWWWYYYYYYYYYY", 0.5, -1.8),
        ]
        for did, seq, x1, x2 in pool_specs:
            ledger.register_design(did, round_id=1, sequence=seq, features={"x1": x1, "x2": x2})

        for acq in ("ei", "ucb", "pi", "ts"):
            advisor = dm.ActiveLearningAdvisor(
                acquisition=acq,  # type: ignore[arg-type]
                log_transform=True,
                max_sequence_identity_in_batch=0.90,
                seed=42,
            )
            rep = advisor.propose_next_round(ledger, "spr_kd_nm", batch_size=3)
            assert len(rep.proposals) == 3
            assert rep.surrogate_loo_spearman >= 0.75
            picked = [p.design_id for p in rep.proposals]
            # Top batch MUST diversify away from picking all 3 near-clones of elite_a!
            assert set(picked) != {"elite_a", "elite_a_clone1", "elite_a_clone2"}
            if acq == "ei":
                assert any(x.startswith("elite_a") for x in picked) and "elite_b_diverse" in picked
            assert rep.provenance is not None
            assert json.loads(json.dumps(rep.to_dict()))["acquisition"] == acq


class TestCoDesignCampaignAnd24ToolAgent:
    """End-to-end model-agnostic CoDesignCampaign (Round 0 Portfolio -> Round 1 AL) + 4 new MCP tools."""

    def test_codesign_campaign_round0_to_round1_transition_and_directory_adapter(
        self, tmp_path: Path
    ) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        ledger = dm.DBTLLedger(tmp_path / "codesign_ledger.jsonl")

        campaign = dm.CoDesignCampaign(
            interface="E_I",
            binder_chains=["I"],
            target_chains=["E"],
            target_epitope=["E:189-195"],
            ledger=ledger,
            assay_name="spr_kd_nm",
            seed=42,
        )

        # Round 0: PhysicsMutagenesisGenerator -> zero wet-lab data -> Portfolio selection!
        gen0 = dm.PhysicsMutagenesisGenerator(
            ptc,
            designable_chains=["I"],
            interface="E_I",
            protected_labels=["I:15"],  # protect P1 Lys15 catalytic anchor
            mutations_per_variant=1,
            repack_radius=0.0,
        )
        r0 = campaign.run_round([gen0], round_id=0, n_per_generator=3, select_k=2)
        assert r0.selection_mode == "portfolio"
        assert len(r0.selected_design_ids) == 2
        assert r0.portfolio_report is not None
        assert len(r0.epitope_reports) == 3
        assert "dominant_failure_bucket" in r0.campaign_report.failure_bucket_summary
        assert "buckets" in r0.campaign_report.failure_bucket_summary
        assert len(ledger.designs) == 3

        # Feed wet-lab SPR assays back into the campaign's DBTL ledger
        for idx, did in enumerate(ledger.designs):
            ledger.record_assay(
                did,
                "spr_kd_nm",
                12.0 if idx == 0 else 450.0 * (idx + 1),
                higher_is_better=False,
                hit_threshold=100.0,
            )

        # Round 1: DirectoryProposalAdapter (simulating Boltz/OpenGerminal output dir) -> Active Learning!
        ext_dir = tmp_path / "boltz_candidate"
        ext_dir.mkdir()
        shutil.copy(PTC, ext_dir / "design_model_0.pdb")
        n_res = ptc.n_residues
        np.savez(
            ext_dir / "pae_design_model_0.npz", pae=np.full((n_res, n_res), 4.0, dtype=np.float32)
        )
        np.savez(ext_dir / "plddt_design_model_0.npz", plddt=np.full(n_res, 0.90, dtype=np.float32))
        (ext_dir / "confidence_design_model_0.json").write_text(
            json.dumps({"iptm": 0.85, "ptm": 0.88}), encoding="utf-8"
        )
        adapter = dm.DirectoryProposalAdapter(
            [ext_dir, PTC], generator_name="boltz_ext", device="cpu"
        )
        r1 = campaign.run_round([adapter], round_id=1, n_per_generator=2, select_k=2)
        assert r1.selection_mode == "active_learning"
        assert r1.active_learning_report is not None
        assert len(r1.selected_design_ids) == 2
        assert "Demotic Co-Design Campaign — Round 1" in r1.to_markdown()

    def test_agent_toolbox_four_new_future_tools(self) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        assert len(tb.tool_names) >= 24

        # 1. analyze_antibody on real 1MEL VHH crystal structure
        r_load = tb.call(
            "load_pose", {"path": str(MEL), "chains": ["A", "L"], "pose_id": "vhh_1mel"}
        )
        assert r_load.ok
        r_ab = tb.call("analyze_antibody", {"pose_id": "vhh_1mel"})
        assert r_ab.ok
        assert r_ab.data["modality"] == "VHH"
        assert r_ab.data["paratope"]["cdr_contact_fraction"] == pytest.approx(1.0)

        # 2. analyze_stability on 1UBQ monomer
        assert tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"}).ok
        r_stab = tb.call("analyze_stability", {"pose_id": "ubq"})
        assert r_stab.ok
        assert "energy_per_residue_reu" in r_stab.data

        # 3. check_specificity
        r_spec = tb.call(
            "check_specificity",
            {
                "design_name": "vhh_lead",
                "on_target_scores": [-34.0, -33.5, -34.2],
                "off_target_scores": {"homolog_a": [-18.0, -19.2, -17.5]},
                "metric_name": "dG_separated",
                "higher_is_better": False,
                "margin_threshold": 5.0,
            },
        )
        assert r_spec.ok
        assert r_spec.data["verdict"] == "specific"

        # 4. dbtl_advise
        r_dbtl = tb.call(
            "dbtl_advise",
            {
                "assay_name": "spr_kd_nm",
                "designs": [
                    {"design_id": "d1", "features": {"sc": 0.78, "dg": -35.0}},
                    {"design_id": "d2", "features": {"sc": 0.74, "dg": -31.0}},
                    {"design_id": "d3", "features": {"sc": 0.52, "dg": -14.0}},
                    {"design_id": "d4", "features": {"sc": 0.50, "dg": -12.0}},
                    {"design_id": "cand_good", "features": {"sc": 0.80, "dg": -36.0}},
                    {"design_id": "cand_bad", "features": {"sc": 0.48, "dg": -10.0}},
                ],
                "assays": [
                    {"design_id": "d1", "value": 8.0, "higher_is_better": False, "is_hit": True},
                    {"design_id": "d2", "value": 25.0, "higher_is_better": False, "is_hit": True},
                    {
                        "design_id": "d3",
                        "value": 5000.0,
                        "higher_is_better": False,
                        "is_hit": False,
                    },
                    {
                        "design_id": "d4",
                        "value": 10000.0,
                        "higher_is_better": False,
                        "censoring": "right_censored",
                        "is_hit": False,
                    },
                ],
                "batch_size": 1,
                "acquisition": "ei",
                "log_transform": True,
            },
        )
        assert r_dbtl.ok
        assert r_dbtl.data["active_learning"]["proposals"][0]["design_id"] == "cand_good"
