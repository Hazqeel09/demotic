"""Demotic v0.18.0 Comprehensive Verification & Adversarial Falsification Suite (MS-21..MS-30).

Tests all 10 new-paradigm moonshots from the deep ``tmol 1.0.0`` + ``chaperone`` fusion on
experimental crystal structures (``tests/fixtures/``), pairing positive physics/cryptography
verification with explicit adversarial/negative falsification guards, plus live coverage for
all 8 new MCP tools (completing 106/106 live MCP tool coverage).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import demotic as dm
from demotic.core.crypto import generate_ed25519_keypair, verify_dsse_envelope

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PDB_1UBQ = FIXTURES / "1UBQ.pdb"
PDB_2PTC = FIXTURES / "2PTC.pdb"
PDB_1BRS = FIXTURES / "1BRS.pdb"
CIF_1STP = FIXTURES / "1STP.cif"
CIF_1HSG = FIXTURES / "1HSG.cif"


# ---------------------------------------------------------------------------
# MS-21: Kinematic FoldForest / MoveMap Optimization
# ---------------------------------------------------------------------------


class TestMS21KinematicOptimization:
    def test_fold_forest_inspection_and_float64_kin_opt_preserves_bonds_and_frozen_atoms(
        self,
    ) -> None:
        pose = dm.Pose.from_file(PDB_1UBQ, device="cpu")
        topo = dm.inspect_fold_forest(pose)
        assert topo.n_residues == pose.n_residues
        assert topo.n_chains >= 1
        assert len(topo.edges) >= 1

        # Optimize ONLY first 10 residues' sidechains in float64 -> rest MUST have 0.0 A drift!
        mobile = dm.ResidueIndexSelector(list(range(10)))
        opt_pose, rep = dm.kin_optimize_pose(
            pose,
            bb=False,
            chi=True,
            mobile_selector=mobile,
            max_iter=15,
            kin_dtype="float64",
        )
        assert rep.energy_after_reu <= rep.energy_before_reu + 1e-4
        assert rep.max_backbone_bond_drift_A < 1e-5
        assert rep.unselected_max_displacement_A < 1e-5
        assert rep.n_mobile_residues == 10
        assert rep.n_frozen_residues == pose.n_residues - 10
        assert rep.kinematics_certificate is not None
        assert rep.kinematics_certificate.verdict == "certified"
        assert opt_pose.n_atoms == pose.n_atoms

    def test_invalid_kin_params_fail_loud(self) -> None:
        pose = dm.Pose.from_file(PDB_1UBQ, device="cpu")
        with pytest.raises(ValueError):
            dm.kin_optimize_pose(pose, bb=False, chi=False, jump=False)


# ---------------------------------------------------------------------------
# MS-22: Sub-Ligand R-Group Fragmentation & Differentiable Attribution
# ---------------------------------------------------------------------------


class TestMS22LigandFragmentation:
    def test_1stp_biotin_exact_conservation_gradients_and_recombination(self) -> None:
        rep = dm.decompose_ligand_fragments(
            CIF_1STP,
            device="cpu",
            max_fragments=3,
            compute_gradients=True,
        )
        assert rep.ligand_resname == "BTN"
        assert rep.n_fragments == 3
        assert rep.n_cut_bonds == 2
        assert rep.additivity_verified is True
        assert abs(rep.additivity_residual_reu) < 1e-4
        assert rep.recombination_verified is True
        assert rep.recombined_atom_count == sum(f.n_atoms for f in rep.fragments)
        # Bicyclic ureido warhead dominates binding energy
        assert rep.total_fragment_interaction_reu < -25.0
        assert all(
            f.grad_norm_reu_per_A is not None and f.grad_norm_reu_per_A > 0.0 for f in rep.fragments
        )

    def test_1hsg_indinavir_multi_fragment_and_catcif_composition(self, tmp_path: Path) -> None:
        arch = dm.write_catcif_archive(tmp_path / "lig.catcif", {"hsg": CIF_1HSG})
        rep = dm.decompose_ligand_fragments(
            arch.uri_for("hsg"),
            device="cpu",
            max_fragments=3,
            compute_gradients=False,
        )
        assert rep.ligand_resname == "MK1"
        assert rep.n_fragments == 3
        assert rep.additivity_verified is True
        assert rep.recombination_verified is True
        assert all(f.grad_norm_reu_per_A is None for f in rep.fragments)
        assert len(rep.fragment_pair_coupling_reu) == 3

    def test_adversarial_invalid_fragment_params_fail_loud(self) -> None:
        with pytest.raises(ValueError, match="max_fragments"):
            dm.decompose_ligand_fragments(CIF_1STP, device="cpu", max_fragments=1)
        with pytest.raises(ValueError, match="min_heavy_atoms"):
            dm.decompose_ligand_fragments(CIF_1STP, device="cpu", min_heavy_atoms=2)
        with pytest.raises(ValueError, match="No eligible small-molecule ligand"):
            dm.decompose_ligand_fragments(PDB_1UBQ, device="cpu")


# ---------------------------------------------------------------------------
# MS-23: Native Metal Coordination & Nucleic-Acid Physics
# ---------------------------------------------------------------------------


class TestMS23MetalAndNAPhysics:
    def test_2ptc_crystallographic_calcium_coordination_and_gradients(self) -> None:
        pose = dm.Pose.from_file(PDB_2PTC, remove_heterogens=False, device="cpu")
        rep = dm.analyze_metal_and_na_physics(pose, compute_gradients=True)
        assert rep.n_metal_ions >= 1
        ca_site = rep.metal_sites[0]
        assert ca_site.element == "CA"
        assert ca_site.res_name.startswith("CA")
        assert ca_site.n_coordinating_donors >= 3
        assert rep.total_metal_coordination_reu >= 0.0
        assert ca_site.grad_norm_reu_per_A is not None and ca_site.grad_norm_reu_per_A >= 0.0
        assert rep.metal_grad_rms is not None and rep.metal_grad_rms >= 0.0


# ---------------------------------------------------------------------------
# MS-24: Conjugate Lockstep Packing & Disulfide CYD Protection
# ---------------------------------------------------------------------------


class TestMS24ConjugateLockstepPacking:
    def test_2ptc_protects_all_disulfide_cysteines_zero_sg_drift(self) -> None:
        pose = dm.Pose.from_file(PDB_2PTC, device="cpu")
        groups = dm.inspect_conjugated_groups(pose)
        assert isinstance(groups, list)
        packed, rep = dm.pack_conjugated_groups(pose, protect_disulfides=True, seed=7)
        assert rep.n_disulfide_residues >= 12
        assert len(rep.protected_disulfide_labels) >= 12
        assert rep.max_disulfide_sg_drift_A < 1e-5
        assert rep.energy_after_reu < rep.energy_before_reu
        assert packed.n_atoms == pose.n_atoms


# ---------------------------------------------------------------------------
# MS-26: CatCIF Cryptographic Archive Engine + Fail-Closed Tamper Rejection
# ---------------------------------------------------------------------------


class TestMS26CatCIFArchive:
    def test_ed25519_signed_round_trip_pose_loading_and_1byte_tamper_rejection(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()
        arch_path = tmp_path / "cohort.catcif"
        arch = dm.write_catcif_archive(
            arch_path,
            {"ubq": PDB_1UBQ, "ptc": PDB_2PTC, "stp": CIF_1STP},
            ed25519_private_key=priv,
        )
        assert arch.n_entries == 3
        ver = dm.verify_catcif_archive(arch_path, ed25519_public_key=pub)
        assert ver.verified is True
        assert ver.verification_status == "attested_asymmetric"
        assert ver.merkle_root_sha256 == arch.merkle_root_sha256

        # Transparent Pose.from_file("archive.catcif:entry_id")
        pose_ubq = dm.Pose.from_file(arch.uri_for("ubq"), device="cpu")
        assert pose_ubq.n_residues == 76

        # Adversarial 1-byte tamper MUST fail closed on BOTH verify AND Pose.from_file!
        raw = bytearray(arch_path.read_bytes())
        raw[len(raw) // 2] ^= 0x01
        arch_path.write_bytes(bytes(raw))

        ver_bad = dm.verify_catcif_archive(arch_path, ed25519_public_key=pub)
        assert ver_bad.verified is False
        assert ver_bad.verification_status == "failed"
        assert len(ver_bad.corrupted_entries) >= 1
        corrupted_id = ver_bad.corrupted_entries[0]
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(arch.uri_for(corrupted_id), device="cpu")


# ---------------------------------------------------------------------------
# MS-27: Heterogeneous Batched GPU/CPU Physics Engine & Native Constraints
# ---------------------------------------------------------------------------


class TestMS27BatchedPhysicsEngine:
    def test_heterogeneous_batch_score_constraints_and_interface_ddg(self) -> None:
        p_ubq = dm.Pose.from_file(PDB_1UBQ, device="cpu")
        p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
        rep = dm.batch_score_poses([p_ubq, p_ptc], verify_top_k_on_cpu=1)
        assert rep.n_poses == 2
        assert rep.heterogeneous_lengths is True
        assert rep.n_cpu_verified_top_k == 1
        assert rep.entries[0].cpu_vs_batch_delta_reu is not None
        assert rep.entries[0].cpu_vs_batch_delta_reu <= rep.entries[0].noise_floor_reu

        # Native CA constraints apply strictly non-negative energy contribution
        rep_cst = dm.BatchedPhysicsEngine().batch_score(
            [p_ubq],
            constraints=[dm.NativeConstraintSpec(kind="ca_harmonic", sd_A=0.5, weight=1.0)],
        )
        assert rep_cst.constraints_applied is True

        # Batched rigid interface dG_separated
        ddg_rep = dm.batch_interface_ddg([p_ptc], "E_I", verify_top_k_on_cpu=1)
        assert ddg_rep.mode == "rigid_interface_ddg"
        assert ddg_rep.entries[0].energy_reu < 0.0
        assert ddg_rep.entries[0].cpu_vs_batch_delta_reu is not None
        assert ddg_rep.entries[0].cpu_vs_batch_delta_reu <= ddg_rep.entries[0].noise_floor_reu


# ---------------------------------------------------------------------------
# MS-25 & Chaperone Bridge: VerifiedBlockPipeline + Bidirectional Adapter
# ---------------------------------------------------------------------------


class TestMS25VerifiedBlocksAndChaperoneBridge:
    def test_verified_pipeline_caching_dsse_and_chaperone_round_trip(self, tmp_path: Path) -> None:
        priv, pub = generate_ed25519_keypair()
        tbl = dm.DesignTable.from_paths([PDB_1UBQ, PDB_2PTC, PDB_1BRS])

        pipe = (
            dm.DemoticPhysicsBlock(device="cpu", verify_top_k_cpu=1)
            >> dm.DemoticProofGateBlock(
                max_metrics={"total_score_reu": 1e6},
                required_structure_steps=("tmol_physics",),
            )
            >> dm.DemoticSelectBlock(
                metric_col="total_score_reu",
                max_seq_identity=0.5,
                target_count=2,
                required_structure_steps=("tmol_physics",),
            )
        )
        rep1 = pipe.run(tbl, signing_key=priv)
        assert rep1.n_steps == 3
        assert rep1.n_output_rows == 2
        assert rep1.dsse_envelope is not None
        ok, _, _ = verify_dsse_envelope(
            rep1.dsse_envelope,
            public_key=pub,
            expected_artifact_domain=dm.PIPELINE_RECEIPT_DOMAIN,
        )
        assert ok is True

        # Second run hits content-addressed cache on all 3 steps
        rep2 = pipe.run(tbl)
        assert all(s.cache_hit for s in rep2.steps)
        assert rep2.output_table_sha256 == rep1.output_table_sha256

        # Chaperone schema bidirectional bridge + adapters
        rt = dm.detect_chaperone_runtime()
        assert rt.bridge_mode in ("standalone_schema_bridge", "live_chaperone_handler")
        chap_recs = dm.to_chaperone_records(rep1.output_table)
        back = dm.from_chaperone_handler(chap_recs)
        assert back.design_ids == rep1.output_table.design_ids

        def _chap_tagger(records: list[dict[str, object]]) -> list[dict[str, object]]:
            return [{**r, "chap_score": 1.25} for r in records]

        adapted = dm.ChaperoneBlockAdapter(_chap_tagger, step_name="chap_tag").run(back)
        assert all(r.metrics.get("chap_score") == 1.25 for r in adapted.rows)

        step_fn = dm.wrap_as_chaperone_step(
            dm.DemoticProofGateBlock(max_metrics={"total_score_reu": 1e6})
        )
        out_recs = step_fn(chap_recs)
        assert isinstance(out_recs, list) and len(out_recs) == 2

    def test_step_provenance_guard_fails_loud_on_missing_upstream_step(self) -> None:
        tbl = dm.DesignTable.from_paths([PDB_1UBQ])
        gate = dm.DemoticProofGateBlock(required_structure_steps=("oracle_refold",))
        with pytest.raises(ValueError, match="Structure provenance guard failed"):
            dm.VerifiedBlockPipeline([gate]).run(tbl)


# ---------------------------------------------------------------------------
# MS-28: Certified Diverse MIS + Gaussian-Copula Orderable Portfolio
# ---------------------------------------------------------------------------


class TestMS28CertifiedDiversePortfolio:
    def test_mis_diversity_guarantee_noise_ambiguity_and_fail_loud_shortfall(self) -> None:
        s_a = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        s_a_clone = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGA"
        s_b = "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADI"
        s_c = "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSY"

        rows = [
            dm.DesignRow(
                "a1",
                s_a,
                (dm.StructureStepRecord("a1", str(PDB_1UBQ), "physics"),),
                {"score": -50.0, "cuda_noise_floor_reu": 0.05},
            ),
            dm.DesignRow(
                "a2_clone",
                s_a_clone,
                (dm.StructureStepRecord("a2_clone", str(PDB_1UBQ), "physics"),),
                {"score": -49.9, "cuda_noise_floor_reu": 0.05},
            ),
            dm.DesignRow(
                "b1",
                s_b,
                (dm.StructureStepRecord("b1", str(PDB_1BRS), "physics"),),
                {"score": -49.96, "cuda_noise_floor_reu": 0.05},
            ),
            dm.DesignRow(
                "c1",
                s_c,
                (dm.StructureStepRecord("c1", str(PDB_2PTC), "physics"),),
                {"score": -35.0, "cuda_noise_floor_reu": 0.05},
            ),
        ]
        tbl = dm.DesignTable(rows)
        rep = dm.select_certified_diverse_portfolio(
            tbl,
            metric_col="score",
            direction="min",
            max_seq_identity=0.50,
            target_count=3,
            required_structure_steps=("physics",),
            require_target=True,
        )
        assert rep.n_selected == 3
        assert "a2_clone" not in [c.design_id for c in rep.selected]
        assert rep.max_selected_pairwise_seq_identity <= 0.50
        # a1 (-50.0) and b1 (-49.96) differ by 0.04 <= 2 * 0.05 -> flagged as noise-ambiguous!
        assert len(rep.noise_ambiguous_pairs) >= 1
        assert rep.correlation_certificate.verdict in ("certified", "warning", "impossible")
        assert 0.0 < rep.joint_prob_at_least_one_hit < 1.0

        # Requesting 4 independent designs from only 3 distinct clusters MUST fail loud!
        with pytest.raises(ValueError, match="Undersized independent portfolio"):
            dm.select_certified_diverse_portfolio(
                tbl,
                metric_col="score",
                max_seq_identity=0.50,
                target_count=4,
                require_target=True,
            )


# ---------------------------------------------------------------------------
# MS-29 & MS-30: Bounded Monitor, Anytime Gate, 6 Iron Laws & Order Bundle
# ---------------------------------------------------------------------------


class TestMS29AndMS30MonitorAndAutoResearch:
    def test_bounded_artifact_sandbox_refusal_and_campaign_gate(self, tmp_path: Path) -> None:
        doc = tmp_path / "notes.md"
        doc.write_text("# Intro\nHello\n## Failure Analysis\nClash on chain B\n## Next\nFix\n")
        secs = dm.read_bounded_artifact(doc, sandbox_root=tmp_path, view="sections")
        assert secs.sections == ("Intro", "Failure Analysis", "Next")
        body = dm.read_bounded_artifact(
            doc, sandbox_root=tmp_path, view="section", section="Failure Analysis"
        )
        assert "Clash on chain B" in body.content

        # Adversarial path traversal MUST be refused!
        with pytest.raises(PermissionError, match="outside sandbox_root"):
            dm.read_bounded_artifact(
                tmp_path / ".." / ".." / "etc" / "passwd", sandbox_root=tmp_path
            )

        # Zero-pass circuit breaker: 0/12 -> diagnose_once (1st), then halt_futile (2nd)
        g1 = dm.evaluate_campaign_gate("arm_zero", n_passed=0, n_total=12, diagnostic_rounds_used=0)
        assert g1.circuit_breaker_triggered is True and g1.decision == "diagnose_once"
        g2 = dm.evaluate_campaign_gate("arm_zero", n_passed=0, n_total=12, diagnostic_rounds_used=1)
        assert g2.circuit_breaker_triggered is True and g2.decision == "halt_futile"

        # Strong sequential arm with GRAPA e-process rejects null & promotes
        g_win = dm.evaluate_campaign_gate(
            "arm_win",
            n_passed=17,
            n_total=20,
            baseline_rate=0.05,
            target_rate=0.20,
            sequential_diffs=[0.6] * 20,
        )
        assert g_win.decision == "promote"
        assert g_win.rejected_null is True
        assert g_win.e_process is not None and g_win.e_process > 20.0

    def test_autoresearch_enforces_iron_laws_and_packages_signed_order_bundle(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()
        spec = dm.FrozenScorerSpec(
            name="binder_v1",
            target_id="EGFR_D3",
            metric_col="score",
            direction="min",
            pass_threshold=-20.0,
            required_structure_steps=("tmol_physics",),
            max_seq_identity=0.50,
        )
        camp = dm.AutoResearchCampaign("egfr_campaign", spec)

        s1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        s2 = "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADI"
        good_tbl = dm.DesignTable(
            [
                dm.DesignRow(
                    "d1",
                    s1,
                    (dm.StructureStepRecord("d1", str(PDB_1UBQ), "tmol_physics"),),
                    {"score": -45.0},
                ),
                dm.DesignRow(
                    "d2",
                    s2,
                    (dm.StructureStepRecord("d2", str(PDB_1BRS), "tmol_physics"),),
                    {"score": -38.0},
                ),
            ]
        )
        base_rec = camp.evaluate_arm("baseline", good_tbl, phase="baseline")
        assert base_rec.n_passed == 2
        assert camp.ledger.size == 1

        # Iron Law 1: Scorer threshold drift MUST fail loud!
        cheated_spec = dm.FrozenScorerSpec(
            name="binder_v1",
            target_id="EGFR_D3",
            metric_col="score",
            direction="min",
            pass_threshold=0.0,
            required_structure_steps=("tmol_physics",),
        )
        with pytest.raises(ValueError, match="Iron Law 1"):
            camp.evaluate_arm("drift_arm", good_tbl, scorer_spec=cheated_spec)

        # Iron Law 3: Zero-pass scaling MUST fail loud!
        dead_tbl = dm.DesignTable(
            [
                dm.DesignRow(
                    f"dead_{i}",
                    s1,
                    (dm.StructureStepRecord(f"dead_{i}", str(PDB_1UBQ), "tmol_physics"),),
                    {"score": 50.0},
                )
                for i in range(6)
            ]
        )
        with pytest.raises(ValueError, match="Iron Law 3"):
            camp.evaluate_arm("dead_arm", dead_tbl, phase="scale")

        # Iron Law 6: Emit tamper-evident order bundle (CatCIF + FASTA + CSV + Certs + DSSE)
        bundle = dm.package_order_bundle(
            good_tbl,
            tmp_path / "order_bundle",
            scorer_spec=spec,
            target_count=2,
            require_target=True,
            campaign=camp,
            signing_key=priv,
        )
        assert bundle.n_ordered == 2
        assert Path(bundle.fasta_path).is_file()
        assert Path(bundle.metrics_csv_path).is_file()
        assert Path(bundle.certificates_path).is_file()
        assert bundle.dsse_envelope is not None
        ok_b, _, _ = verify_dsse_envelope(
            bundle.dsse_envelope,
            public_key=pub,
            expected_artifact_domain=dm.ORDER_BUNDLE_CRYPTO_DOMAIN,
        )
        assert ok_b is True
        cat_ver = dm.verify_catcif_archive(bundle.catcif_path, ed25519_public_key=pub)
        assert cat_ver.verified is True and cat_ver.verification_status == "attested_asymmetric"

        # Bounded campaign inspector over emitted directory
        good_tbl.to_jsonl(tmp_path / "order_bundle" / "table.jsonl")
        cview = dm.inspect_campaign(tmp_path / "order_bundle", view="candidates")
        assert cview.n_designs_total == 2
        assert cview.n_artifacts >= 5


# ---------------------------------------------------------------------------
# Live MCP Coverage for ALL 8 New v0.18.0 Tools (106/106 Live MCP Coverage!)
# ---------------------------------------------------------------------------


class TestV0180LiveMCPTools:
    def test_all_8_new_mcp_tools_live_and_schema_clean(self, tmp_path: Path) -> None:
        ws = dm.AgentWorkspace(default_device="cpu", sandbox_root=FIXTURES.parent.parent)
        tb = dm.AgentToolbox(ws)
        assert len(tb.tool_names) == 106

        # Load fixtures into workspace
        assert tb.call("load_pose", {"path": str(PDB_1UBQ), "pose_id": "ubq"}).ok
        assert tb.call("load_pose", {"path": str(PDB_2PTC), "pose_id": "ptc"}).ok
        assert tb.call("load_pose", {"path": str(PDB_1BRS), "pose_id": "brs"}).ok
        assert tb.call(
            "load_pose",
            {"path": str(CIF_1STP), "pose_id": "stp", "prepare_ligands": True},
        ).ok

        # 1. kin_optimize_pose
        r1 = tb.call(
            "kin_optimize_pose", {"pose_id": "ubq", "max_iter": 8, "output_pose_id": "ubq_kin"}
        )
        assert r1.ok and r1.data["output_pose_id"] == "ubq_kin"

        # 2. decompose_ligand_fragments
        r2 = tb.call(
            "decompose_ligand_fragments",
            {"pose_id": "stp", "max_fragments": 2, "compute_gradients": False},
        )
        assert r2.ok and r2.data["additivity_verified"] is True

        # 3. analyze_metal_na_physics
        r3 = tb.call("analyze_metal_na_physics", {"pose_id": "ubq", "compute_gradients": False})
        assert r3.ok and "n_metal_ions" in r3.data

        # 4. pack_conjugated_groups
        r4 = tb.call(
            "pack_conjugated_groups",
            {"pose_id": "ptc", "protect_disulfides": True, "output_pose_id": "ptc_pack"},
        )
        assert r4.ok and r4.data["n_disulfide_residues"] >= 12

        # 5. catcif_archive (create -> list -> verify) in sandboxed tmp workspace
        ws2 = dm.AgentWorkspace(default_device="cpu", sandbox_root=tmp_path)
        tb2 = dm.AgentToolbox(ws2)
        ws2.register(ws.get("ubq"), pose_id="ubq")
        priv, pub = generate_ed25519_keypair()
        arch_file = str(tmp_path / "mcp.catcif")
        r5a = tb2.call(
            "catcif_archive",
            {
                "action": "create",
                "archive_path": arch_file,
                "pose_ids": ["ubq"],
                "ed25519_private_key": priv,
            },
        )
        assert r5a.ok and r5a.data["n_entries"] == 1
        r5b = tb2.call("catcif_archive", {"action": "list", "archive_path": arch_file})
        assert r5b.ok and r5b.data["entries"] == ["ubq"]
        r5c = tb2.call(
            "catcif_archive",
            {"action": "verify", "archive_path": arch_file, "ed25519_public_key": pub},
        )
        assert r5c.ok and r5c.data["verification"]["verified"] is True
        # Also verify load_pose natively loads sandboxed CatCIF URI!
        r5d = tb2.call("load_pose", {"path": f"{arch_file}:ubq", "pose_id": "ubq_from_catcif"})
        assert r5d.ok and r5d.pose_id == "ubq_from_catcif"

        # 6. batch_score_poses
        r6 = tb.call("batch_score_poses", {"pose_ids": ["ubq", "ptc"], "verify_top_k_on_cpu": 1})
        assert r6.ok and r6.data["n_poses"] == 2

        # 7. select_diverse_portfolio
        r7 = tb.call(
            "select_diverse_portfolio",
            {
                "pose_ids": ["ubq", "ptc", "brs"],
                "metric_values": [-10.0, -20.0, -15.0],
                "target_count": 2,
            },
        )
        assert r7.ok and r7.data["n_selected"] == 2

        # 8. evaluate_campaign_gate
        r8 = tb.call(
            "evaluate_campaign_gate",
            {"arm_name": "mcp_arm", "n_passed": 0, "n_total": 10},
        )
        assert r8.ok and r8.data["decision"] == "diagnose_once"

        # Verify wire budgets across all 3 MCP protocol revisions
        for rev, limit in (
            ("2024-11-05", 100_000),
            ("2025-03-26", 100_000),
            ("2025-06-18", 48_000),
        ):
            srv = dm.DemoticMCPServer(tb)
            srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": rev,
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                }
            )
            tl = srv.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
            )
            assert tl is not None
            sz = len(json.dumps(tl, separators=(",", ":"), default=str).encode("utf-8"))
            assert sz <= limit, f"{rev} tools/list exceeded budget: {sz} > {limit}"
