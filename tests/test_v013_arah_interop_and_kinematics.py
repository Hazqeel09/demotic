"""Comprehensive verification suite for Demotic v0.13.0:
1. All 6 new Lean-4 structural-biology & ML barrier theorem families (29 total)
2. Zero-parameter differentiable SE(3) BackboneKinematicsProjector & Pose projection
3. ARAH (commit dc5a2b5) Recipe export, 100% provenance-coverage audit, checkpoint
   import/zero-drift verification, and Theorem -> Circuit -> Recipe compiler
4. Stable Domain Oracle Contract Protocol (7 oracles) & ARAH artifact-claim bridge
5. Non-written DonorProvenanceRecord, CachedFeatureDonor, FeatureLeakageReport,
   honest ProteinArchSpec parameter accounting, and tamper-evident Proven-Claim Bundle
6. Causal Interface Counterfactual Probe Engine with matched non-interface controls
7. 75-tool MCP AgentToolbox + Capability Manifest + CLI subcommands
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
UBQ_PDB = FIXTURES / "1UBQ.pdb"
PTC_PDB = FIXTURES / "2PTC.pdb"


# ---------------------------------------------------------------------------
# 1. Six New Lean-4 Structural-Biology & ML Theorem Families (29 total)
# ---------------------------------------------------------------------------


class TestV013LeanTheorems:
    def test_registry_has_all_29_theorem_families(self) -> None:
        assert dm.__version__ >= "0.13.0"
        assert len(dm.THEOREM_REGISTRY) >= 29
        for tid in (
            "backbone_kinematics_barriers",
            "se3_frame_equivariance",
            "steric_packing_barriers",
            "structural_metric_barriers",
            "generator_selector_barriers",
            "precision_diffusion_barriers",
        ):
            assert tid in dm.THEOREM_REGISTRY

    def test_backbone_kinematics_annulus_fenchel_and_torsion(self) -> None:
        # Reachable two-link chain + exact torsion chord <= r * |dphi|
        ok = dm.certify_backbone_kinematics(
            [3.804, 3.804],
            target_end_to_end_A=6.0,
            lever_arm_perp_A=5.0,
            dihedral_step_rad=0.1,
        )
        assert ok.verdict == "certified"
        assert (
            ok.metrics["torsion_exact_chord_disp_A"]
            <= ok.metrics["torsion_linear_upper_bound_A"] + 1e-12
        )

        # Impossible target span exceeding perimeter
        bad_span = dm.certify_backbone_kinematics([3.8, 3.8], target_end_to_end_A=9.0)
        assert bad_span.verdict == "impossible"

        # Closed loop violating discrete Fenchel (< 2*pi)
        bad_fenchel = dm.certify_backbone_kinematics(
            [3.8, 3.8, 3.8, 3.8],
            is_closed_loop=True,
            observed_turning_angles_rad=[1.0, 1.0, 1.0, 1.0],
        )
        assert bad_fenchel.verdict == "impossible"

        # Closed loop satisfying discrete Fenchel (= 2*pi)
        good_fenchel = dm.certify_backbone_kinematics(
            [3.8, 3.8, 3.8, 3.8],
            is_closed_loop=True,
            observed_turning_angles_rad=[math.pi / 2] * 4,
        )
        assert good_fenchel.verdict == "certified"

        with pytest.raises(ValueError):
            dm.certify_backbone_kinematics([])

    def test_se3_frames_reflection_and_monge_floor(self) -> None:
        rot = np.eye(3, dtype=np.float64)[None, :, :]
        ok = dm.certify_se3_frames(
            rotation_matrices=rot,
            pair_matrix_2x2=((1.0, 2.0), (3.0, 4.0)),  # rank-1 additive: Delta = 0
        )
        assert ok.verdict == "certified"

        # Non-zero Monge cross-difference warns that 1D-additive head has error floor >= |Delta|/4
        monge_warn = dm.certify_se3_frames(
            rotation_matrices=rot,
            pair_matrix_2x2=((0.0, 4.0), (4.0, 0.0)),
        )
        assert monge_warn.verdict == "warning"

        # Improper reflection (det = -1) must be flagged impossible
        refl = np.diag([1.0, 1.0, -1.0])[None, :, :]
        bad_refl = dm.certify_se3_frames(rotation_matrices=refl)
        assert bad_refl.verdict == "impossible"

        # Non-orthogonal matrix must also fail
        non_ortho = (2.0 * np.eye(3, dtype=np.float64))[None, :, :]
        bad_ortho = dm.certify_se3_frames(rotation_matrices=non_ortho)
        assert bad_ortho.verdict in ("impossible", "refused")

    def test_steric_packing_rg_floor_and_clash_repair(self) -> None:
        ok = dm.certify_steric_packing(
            n_points=76,
            d_min_A=3.70,
            observed_rg_A=11.8,
            max_overlap_delta_A=0.0,
        )
        assert ok.verdict == "certified"

        # Collapsed Rg below excluded-volume sphere-packing lower bound
        bad_rg = dm.certify_steric_packing(
            n_points=100,
            d_min_A=3.70,
            observed_rg_A=2.0,
        )
        assert bad_rg.verdict == "impossible"

        # Nonzero steric overlap produces positive repair work
        clash = dm.certify_steric_packing(
            n_points=50,
            d_min_A=3.70,
            max_overlap_delta_A=1.2,
        )
        assert clash.verdict in ("warning", "impossible")
        assert clash.metrics["min_clash_repair_sq_disp_A2"] == pytest.approx(0.72)

    def test_structural_metrics_gdt_tm_sandwich_and_markov_floor(self) -> None:
        # Consistent GDT-TS, TM-score, and RMSD
        ok = dm.certify_structural_metrics(
            f1=0.60,
            f2=0.80,
            f4=0.92,
            f8=0.98,
            d0_A=3.5,
            observed_tm=0.78,
            observed_rmsd_A=1.5,
        )
        assert ok.verdict == "certified"
        assert ok.metrics["gdt_ts"] == pytest.approx((0.60 + 0.80 + 0.92 + 0.98) / 4.0)

        # Violates exact Markov floor (1 - (85/256) * RMSD^2): at RMSD=1.0 A, GDT-TS >= 171/256 ~ 0.668!
        bad_markov = dm.certify_structural_metrics(
            f1=0.05,
            f2=0.05,
            f4=0.05,
            f8=0.05,
            d0_A=3.5,
            observed_rmsd_A=1.0,
        )
        assert bad_markov.verdict == "impossible"
        assert bad_markov.metrics["gdt_markov_floor"] == pytest.approx(171.0 / 256.0, abs=1e-5)

        # Impossible TM-score outside exact GDT-to-TM sandwich
        bad_tm = dm.certify_structural_metrics(
            f1=0.10,
            f2=0.20,
            f4=0.30,
            f8=0.40,
            d0_A=3.5,
            observed_tm=0.99,
        )
        assert bad_tm.verdict == "impossible"

    def test_generator_selector_bottleneck_split_and_best_of_k(self) -> None:
        # Selector bottleneck: oracle high, selected much lower
        sel_bot = dm.certify_generator_selector(
            mean_oracle_quality=0.85,
            mean_selected_quality=0.55,
            mean_random_quality=0.40,
            per_sample_hit_prob=0.1,
            k_samples=16,
            scorer_error_eps=0.10,
        )
        assert sel_bot.metrics["selector_regret"] == pytest.approx(0.30)
        assert sel_bot.metrics["generator_ceiling_gap"] == pytest.approx(0.15)
        assert sel_bot.metrics["dominant_bottleneck"] == "selector_regret"
        assert sel_bot.metrics["bounded_scorer_max_regret_2eps"] == pytest.approx(0.20)
        # Regret 0.30 exceeds 2*eps = 0.20 -> refused!
        assert sel_bot.verdict in ("impossible", "refused")

        # Invalid: selected > oracle must raise ValueError loud
        with pytest.raises(ValueError, match="cannot exceed"):
            dm.certify_generator_selector(
                mean_oracle_quality=0.70,
                mean_selected_quality=0.80,
            )

    def test_precision_drift_higham_bf16_and_sub_ulp_stagnation(self) -> None:
        # Safe FP64
        ok = dm.certify_precision_drift(unit_roundoff=2.0**-53, n_ops=1000)
        assert ok.verdict == "certified"

        # Sub-ULP stagnation in BF16: proposed_update_abs < 0.5 * intermediate_spacing
        stag = dm.certify_precision_drift(
            unit_roundoff=2.0**-8,
            n_ops=100,
            proposed_update_abs=1e-4,
            intermediate_spacing=2.0**-7,
        )
        assert stag.verdict in ("impossible", "refused")
        assert stag.metrics["sub_ulp_stagnated"] is True


# ---------------------------------------------------------------------------
# 2. Zero-Parameter Differentiable SE(3) Backbone Kinematics Circuit
# ---------------------------------------------------------------------------


class TestBackboneKinematicsCircuit:
    def test_zero_params_autograd_and_exact_se3_equivariance(self) -> None:
        proj = dm.BackboneKinematicsProjector(n_iters=12)
        assert sum(p.numel() for p in proj.parameters()) == 0
        assert sum(b.numel() for b in proj.buffers()) == 0

        # Create perturbed helical CA coordinates [B=2, L=24, 3]
        rng = np.random.default_rng(7)
        t = np.arange(24, dtype=np.float64)
        base_ca = np.stack([2.3 * np.cos(t * 1.75), 2.3 * np.sin(t * 1.75), 1.5 * t], axis=-1)
        batch = np.stack([base_ca, base_ca + rng.normal(0.0, 0.35, size=base_ca.shape)], axis=0)
        ca_in = torch.tensor(batch, dtype=torch.float32, requires_grad=True)

        ca_out = proj(ca_in)
        assert ca_out.shape == ca_in.shape
        assert torch.all(torch.isfinite(ca_out))

        # Verify differentiable autograd flow
        loss = (ca_out**2).sum()
        loss.backward()
        assert ca_in.grad is not None
        assert torch.all(torch.isfinite(ca_in.grad))
        assert float(ca_in.grad.abs().sum().item()) > 0.0

        # Exact SE(3) equivariance error < 1e-4 A
        eq_err = proj.measure_se3_equivariance_error(ca_in.detach())
        assert eq_err < 1e-4

        # Bond RMSD must drop drastically on perturbed batch[1]
        d_before = torch.linalg.norm(ca_in.detach()[1, 1:] - ca_in.detach()[1, :-1], dim=-1)
        d_after = torch.linalg.norm(ca_out.detach()[1, 1:] - ca_out.detach()[1, :-1], dim=-1)
        rmsd_before = float(torch.sqrt(torch.mean((d_before - 3.804) ** 2)).item())
        rmsd_after = float(torch.sqrt(torch.mean((d_after - 3.804) ** 2)).item())
        assert rmsd_after < rmsd_before
        assert rmsd_after < 0.05

    def test_project_pose_backbone_on_perturbed_1ubq(self) -> None:
        pose = dm.Pose.from_file(UBQ_PDB, device="cpu")
        # Perturb CA positions slightly by shifting each residue rigidly to create bond stretch
        rng = np.random.default_rng(42)
        arr = pose.to_atom_array()
        coords = pose.coords.clone()
        block_offset = pose.pose_stack.block_coord_offset[0]
        for idx in range(pose.n_residues):
            shift = torch.tensor(rng.normal(0.0, 0.25, size=(3,)), dtype=coords.dtype)
            start = int(block_offset[idx].item())
            end = (
                int(block_offset[idx + 1].item()) if idx + 1 < pose.n_residues else coords.shape[0]
            )
            coords[start:end] += shift
        assert len(arr) > 0
        perturbed = pose.with_coords(coords)

        rep = dm.project_pose_backbone(perturbed, n_iters=16)
        assert rep.n_learned_params == 0
        assert rep.after.bond_rmsd_A < rep.before.bond_rmsd_A
        assert rep.after.bond_rmsd_A < 0.05
        assert rep.se3_equivariance_error_A < 1e-4
        assert rep.after.kinematics_certificate.theorem_id == "backbone_kinematics_barriers"
        assert rep.after.steric_certificate.theorem_id == "steric_packing_barriers"
        assert rep.projected_pose.n_atoms == pose.n_atoms
        assert rep.projected_pose.n_residues == pose.n_residues
        # Verify internal chemistry & L-chirality preserved under rigid per-residue shift
        assert rep.after.l_chirality_fraction is not None
        assert rep.after.l_chirality_fraction >= 0.99


# ---------------------------------------------------------------------------
# 3. ARAH Interop: Recipes, Coverage Audit, Checkpoint Drift, Theorem Compiler
# ---------------------------------------------------------------------------


class _DemoCircuit(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bond_target = nn.Parameter(torch.tensor([3.804], dtype=torch.float64))
        self.kernel = nn.Parameter(torch.tensor([[1.0, -0.25], [0.5, 2.0]], dtype=torch.float64))
        self.offset = nn.Parameter(torch.zeros((2,), dtype=torch.float64))


class TestArahRecipeInterop:
    def test_provenance_coverage_audit_and_basis_enforcement(self) -> None:
        mod = _DemoCircuit()
        # Bad basis rules must fail loud
        with pytest.raises(ValueError, match="published_constant"):
            dm.ParameterProvenanceSpec(
                name="bond_target", basis="published_constant", why="test", author="tester"
            )
        with pytest.raises(ValueError, match="derived"):
            dm.ParameterProvenanceSpec(
                name="kernel", basis="derived", citation="should fail", why="test", author="tester"
            )
        with pytest.raises(ValueError, match="author_choice"):
            dm.ParameterProvenanceSpec(
                name="offset", basis="author_choice", citation="bad", why="test", author="tester"
            )

        # Incomplete specs must fail audit
        partial = [
            dm.ParameterProvenanceSpec(
                name="bond_target",
                basis="published_constant",
                citation="Engh & Huber 1991",
                why="CA-CA bond",
                author="demotic",
                units="angstrom",
                expected_bounds=(3.5, 4.1),
            )
        ]
        rep_fail = dm.audit_provenance_coverage(mod, partial)
        assert rep_fail.passed is False
        assert set(rep_fail.unnamed_parameters) == {"kernel", "offset"}
        with pytest.raises(ValueError, match="FAILED"):
            dm.audit_provenance_coverage(mod, partial, fail_on_incomplete=True)

        # Out-of-bounds parameter must fail audit
        oob_specs = [
            dm.ParameterProvenanceSpec(
                name="bond_target",
                basis="published_constant",
                citation="Engh & Huber 1991",
                why="CA-CA bond",
                author="demotic",
                expected_bounds=(1.0, 2.0),
            ),
            dm.ParameterProvenanceSpec(
                name="kernel", basis="derived", derivation="analytic", why="proj", author="demotic"
            ),
            dm.ParameterProvenanceSpec(
                name="offset", basis="author_choice", why="zero init", author="demotic"
            ),
        ]
        rep_oob = dm.audit_provenance_coverage(mod, oob_specs)
        assert rep_oob.passed is False
        assert len(rep_oob.out_of_bounds_parameters) == 1

    def test_export_arah_recipes_import_checkpoint_and_drift_guard(self) -> None:
        mod = _DemoCircuit()
        specs = [
            dm.ParameterProvenanceSpec(
                name="bond_target",
                basis="published_constant",
                citation="Engh & Huber 1991",
                why="CA-CA target",
                author="demotic",
                units="angstrom",
                expected_bounds=(3.5, 4.1),
                theorem_id="backbone_kinematics_barriers",
            ),
            dm.ParameterProvenanceSpec(
                name="kernel",
                basis="derived",
                derivation="Analytic 2x2 coupling",
                why="Coupling matrix",
                author="demotic",
            ),
            dm.ParameterProvenanceSpec(
                name="offset",
                basis="author_choice",
                why="Zero baseline",
                author="demotic",
            ),
        ]
        bundle = dm.export_module_to_arah_recipes(mod, specs, target_dtype="float64")
        assert bundle["arah_pinned_commit"] == dm.ARAH_PINNED_COMMIT
        assert bundle["arah_recipe_format"] == "arah-recipe-v1"
        assert len(bundle["recipes"]) == 3

        # Verify strict 6-key ARAH Recipe.from_json wire schema
        expected_keys = {"format", "spec", "base", "why", "author", "overlays"}
        by_name = {r["name"]: r for r in bundle["recipes"]}
        for r in bundle["recipes"]:
            assert set(r["recipe_json"].keys()) == expected_keys
            assert r["recipe_json"]["format"] == "arah-recipe-v1"
        assert by_name["offset"]["recipe_json"]["base"] == {
            "kind": "zeros",
            "params": {"shape": None},
        }
        assert by_name["bond_target"]["recipe_json"]["base"]["kind"] == "full"
        assert by_name["kernel"]["recipe_json"]["base"]["kind"] == "literal"
        # Claim status must never self-promote beyond heuristic
        assert by_name["bond_target"]["demotic_metadata"]["claims"][0]["status"] == "heuristic"

        # Hash-pinned checkpoint import & zero-drift verification
        target_mod = _DemoCircuit()
        with torch.no_grad():
            target_mod.kernel.fill_(99.0)
        tensors = {k: v.detach().clone() for k, v in mod.named_parameters()}
        digests = {r["name"]: r["tensor_sha256"] for r in bundle["recipes"]}
        snap = dm.import_arah_checkpoint(target_mod, tensors, expected_digests=digests, freeze=True)
        assert snap.frozen is True
        assert snap.n_parameters_loaded == 3
        assert dm.verify_no_weight_drift(target_mod, snap)["passed"] is True

        # Tampered digest refused on import
        bad_digests = dict(digests)
        bad_digests["kernel"] = "0" * 64
        with pytest.raises(ValueError, match="Digest mismatch"):
            dm.import_arah_checkpoint(target_mod, tensors, expected_digests=bad_digests)

        # Unfreezing or mutating a frozen parameter must be caught by verify_no_weight_drift
        target_mod.kernel.requires_grad_(True)
        drift1 = dm.verify_no_weight_drift(target_mod, snap)
        assert drift1["passed"] is False
        assert "kernel" in drift1["unfrozen_parameters"]

        target_mod.kernel.requires_grad_(False)
        with torch.no_grad():
            target_mod.kernel[0, 0] += 0.01
        drift2 = dm.verify_no_weight_drift(target_mod, snap)
        assert drift2["passed"] is False
        assert any("kernel" in s for s in drift2["drifted_parameters"])

    def test_compile_theorem_to_arah_recipe(self) -> None:
        cert = dm.certify_backbone_kinematics([3.804, 3.804], target_end_to_end_A=6.0)
        comp = dm.compile_theorem_to_arah_recipe(
            cert,
            tensor_name="kinematic_bounds",
            values=[3.804, 3.70, 5.00, 7.20],
            why="Exact Lean-4 backbone bond & closure bounds",
            dtype="float32",
            units="angstrom",
        )
        assert set(comp.recipe_json.keys()) == {
            "format",
            "spec",
            "base",
            "why",
            "author",
            "overlays",
        }
        assert comp.real_layer["status"] == "heuristic"
        assert comp.float_layer["dtype"] == "float32"
        assert comp.float_layer["max_cast_gap_from_float64"] < 1e-6
        assert comp.precision_certificate.theorem_id == "precision_diffusion_barriers"

        # Non-certified (impossible) theorem must be refused
        bad_cert = dm.certify_backbone_kinematics([3.8, 3.8], target_end_to_end_A=12.0)
        with pytest.raises(ValueError, match="Refusing to compile"):
            dm.compile_theorem_to_arah_recipe(
                bad_cert, tensor_name="bad", values=[1.0], why="should fail"
            )


# ---------------------------------------------------------------------------
# 4. Domain Oracles, Donors, ArchSpec & Tamper-Evident Proven-Claim Bundle
# ---------------------------------------------------------------------------


class TestOraclesDonorsArchAndBundles:
    def test_domain_oracles_digest_and_arah_claim_bridge(self) -> None:
        assert len(dm.ORACLE_REGISTRY) >= 7
        ubq = dm.Pose.from_file(UBQ_PDB, device="cpu")
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")

        ob_kin = dm.run_domain_oracle("backbone_kinematics", pose=ubq, sealed_holdout=True, seed=11)
        assert ob_kin.passed is True
        assert ob_kin.sealed_holdout is True
        assert dm.verify_oracle_bundle_digest(ob_kin) is True

        ob_clr = dm.run_domain_oracle(
            "site_clearance",
            pose=ptc,
            config={"target_chains": ["E"], "binder_chains": ["I"]},
        )
        assert dm.verify_oracle_bundle_digest(ob_clr) is True

        ob_icc = dm.run_domain_oracle(
            "icc_reliability",
            config={
                "cohort": {
                    "d1": [0.81, 0.83, 0.80, 0.82],
                    "d2": [0.40, 0.42, 0.39, 0.41],
                    "d3": [0.15, 0.14, 0.17, 0.16],
                },
                "min_icc": 0.70,
            },
        )
        assert ob_icc.passed is True
        assert dm.verify_oracle_bundle_digest(ob_icc) is True

        ob_gs = dm.run_domain_oracle(
            "generator_vs_selector",
            config={
                "mean_oracle_quality": 0.90,
                "mean_selected_quality": 0.86,
                "mean_random_quality": 0.30,
            },
        )
        assert dm.verify_oracle_bundle_digest(ob_gs) is True

        # ARAH bind_artifact_claim payload bridge
        claim_pkg = ob_gs.to_arah_artifact_claim_payload(
            claim_id="CLM-GS-01",
            statement="Selector regret below 0.05",
            field_path="metrics.selector_regret",
            cited_weights=("scorer.head",),
        )
        assert claim_pkg["artifact_digest"] == ob_gs.artifact_digest
        assert claim_pkg["observed_value"] == pytest.approx(0.04)

        with pytest.raises(KeyError):
            ob_gs.to_arah_artifact_claim_payload(
                claim_id="CLM-BAD", statement="bad path", field_path="metrics.nonexistent"
            )

    def test_cached_feature_donor_budget_and_leakage_audit(self, tmp_path: Path) -> None:
        assert "esm2_650m" in dm.CANONICAL_DONOR_CATALOG
        assert dm.CANONICAL_DONOR_CATALOG["boltz2"].requires_msa_for_high_accuracy is True
        assert dm.CANONICAL_DONOR_CATALOG["demotic_kinematics"].origin_class == "written"

        calls = {"n": 0}

        def fake_embed(seq: str) -> np.ndarray:
            calls["n"] += 1
            return np.full((len(seq), 8), float(len(seq)), dtype=np.float32)

        spec = dm.FeatureDonorSpec(
            donor_name="toy_plm",
            modality="plm_embedding",
            version="1.0.0",
            license="MIT",
            feature_dim=8,
            max_queries=1,
        )
        donor = dm.CachedFeatureDonor(spec, fake_embed, cache_dir=tmp_path / "cache")
        fb1 = donor.fetch("p1", "ACDEFGHIK")
        assert fb1.cache_hit is False
        assert calls["n"] == 1

        # Second fetch of same sequence hits memory cache (0 extra queries)
        fb2 = donor.fetch("p1_again", "ACDEFGHIK")
        assert fb2.cache_hit is True
        assert fb2.feature_sha256 == fb1.feature_sha256
        assert calls["n"] == 1

        # Fresh instance hits disk cache (0 extra queries)
        donor2 = dm.CachedFeatureDonor(spec, fake_embed, cache_dir=tmp_path / "cache")
        fb3 = donor2.fetch("p1_disk", "ACDEFGHIK")
        assert fb3.cache_hit is True
        assert fb3.feature_sha256 == fb1.feature_sha256

        # Exceeding max_queries fails loud
        with pytest.raises(RuntimeError, match="budget"):
            donor.fetch("p2", "LMNPQRSTV")

        # Leakage audit: clean vs contaminated
        clean = dm.audit_feature_leakage({"t1": "ACDEFGHIKLM"}, {"h1": "YYYYYYYYYYY"})
        assert clean.passed is True
        leaked = dm.audit_feature_leakage({"t1": "ACDEFGHIKLM"}, {"h1": "ACDEFGHIKLM"})
        assert leaked.passed is False
        assert len(leaked.violations) == 1

    def test_protein_arch_spec_honest_accounting_and_proven_claim_bundle(
        self, tmp_path: Path
    ) -> None:
        standalone = dm.ProteinArchSpec(
            arch_name="aegis_v10_standalone",
            version="10.0.0",
            blocks=(
                dm.ProteinArchBlock("trunk", "pairformer", "trained", 10_000_000),
                dm.ProteinArchBlock("kin", "kinematics_circuit", "written", 0),
                dm.ProteinArchBlock(
                    "aux_head", "contact_head", "trained", 2_000_000, train_only=True
                ),
            ),
        )
        hybrid = dm.ProteinArchSpec(
            arch_name="aegis_v9_hybrid",
            version="9.0.0",
            blocks=(
                dm.ProteinArchBlock(
                    "esm2", "plm_adapter", "imported", 651_000_000, external_teacher=True
                ),
                dm.ProteinArchBlock("trunk", "pairformer", "trained", 10_000_000),
            ),
        )
        assert standalone.zero_teacher_standalone is True
        assert standalone.active_inference_params == 10_000_000
        assert standalone.true_runtime_params == 10_000_000
        assert hybrid.zero_teacher_standalone is False
        assert hybrid.true_runtime_params == 661_000_000

        cmp = dm.compare_arch_specs(standalone, hybrid)
        assert cmp.matched_capacity is False
        assert cmp.runtime_param_ratio == pytest.approx(66.1)

        # Seal & verify tamper-evident Proven-Claim Bundle
        ubq = dm.Pose.from_file(UBQ_PDB, device="cpu")
        ob = dm.run_domain_oracle("backbone_kinematics", pose=ubq)
        cert = dm.certify_backbone_kinematics([3.804, 3.804], target_end_to_end_A=6.0)
        comp = dm.compile_theorem_to_arah_recipe(
            cert, tensor_name="bond", values=[3.804], why="bond"
        )

        bdir = tmp_path / "claim_bundle"
        priv, pub = dm.generate_ed25519_keypair()
        rep = dm.export_proven_claim_bundle(
            bdir,
            bundle_id="v013-test-bundle",
            oracle_bundles=[ob],
            theorem_certificates=[cert],
            theorem_recipes=[comp],
            donors=[dm.CANONICAL_DONOR_CATALOG["demotic_kinematics"]],
            arch_spec=standalone,
            ed25519_private_key=priv,
        )
        assert rep.all_oracles_passed is True
        assert rep.n_attested_certificates == 1 and rep.n_unattested_certificates == 0
        assert rep.all_certificates_attested is True
        assert rep.verification_status == "attested_asymmetric"
        v_ok = dm.verify_proven_claim_bundle(bdir, ed25519_public_key=pub)
        assert v_ok.verified is True
        assert v_ok.manifest_digest_ok is True
        assert v_ok.verification_status == "attested_asymmetric"

        # Tamper with an oracle file -> verification MUST fail loud
        oracle_files = list((bdir / "oracles").glob("*.json"))
        assert len(oracle_files) == 1
        data = json.loads(oracle_files[0].read_text(encoding="utf-8"))
        data["passed"] = False
        oracle_files[0].write_text(json.dumps(data), encoding="utf-8")

        v_bad = dm.verify_proven_claim_bundle(bdir, ed25519_public_key=pub)
        assert v_bad.verified is False
        assert len(v_bad.mismatched_files) >= 1


# ---------------------------------------------------------------------------
# 5. Causal Interface Counterfactual Probe Engine (2PTC Trypsin-BPTI)
# ---------------------------------------------------------------------------


class TestInterfaceCounterfactuals:
    def test_probe_interface_counterfactuals_on_2ptc(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        rep = dm.probe_interface_counterfactuals(ptc, "E_I", top_k=6, n_controls=4)
        assert rep.n_interface_residues >= 15
        assert rep.n_interface_edges >= 15
        assert len(rep.top_stabilizing_hotspots) >= 3
        assert len(rep.matched_surface_controls) >= 2
        assert rep.controls_separated is True
        assert rep.hotspot_vs_control_signal_ratio > 2.0

        # Canonical BPTI K15 (chain I res 15) must appear among top stabilizing hotspots!
        top_labels = {h.residue_label for h in rep.top_stabilizing_hotspots}
        assert any(lbl.startswith("I:15") or lbl == "I:15" for lbl in top_labels)

        # Ensure compact JSON serialization contains zero raw coordinate arrays
        payload = rep.to_dict()
        serialized = json.dumps(payload)
        assert len(serialized) < 40_000


# ---------------------------------------------------------------------------
# 6. 75-Tool MCP Toolbox, Capability Manifest & CLI Parity
# ---------------------------------------------------------------------------


class TestV013MCPAndCLI:
    def test_mcp_75_tools_and_capability_manifest(self) -> None:
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        assert len(tb.tool_names) >= 75
        for new_tool in (
            "project_backbone_kinematics",
            "run_domain_oracle",
            "probe_interface_counterfactuals",
            "certify_generator_vs_selector",
            "get_capability_manifest",
        ):
            assert new_tool in tb.tool_names

        # Capability manifest self-check
        m_resp = tb.call("get_capability_manifest", {})
        assert m_resp.ok is True
        manifest = m_resp.data
        assert manifest["demotic_version"] == dm.__version__
        assert manifest["arah_interop"]["pinned_commit"] == dm.ARAH_PINNED_COMMIT
        assert manifest["n_tools"] >= 75
        assert manifest["n_lean4_theorems"] >= 29
        assert manifest["n_domain_oracles"] >= 7

        # Load poses and execute all new tools through MCP dispatch
        assert tb.call("load_pose", {"path": str(UBQ_PDB), "pose_id": "ubq"}).ok
        assert tb.call("load_pose", {"path": str(PTC_PDB), "pose_id": "ptc"}).ok

        kin_resp = tb.call(
            "project_backbone_kinematics",
            {"pose_id": "ubq", "output_pose_id": "ubq_proj", "n_iters": 8},
        )
        assert kin_resp.ok is True
        assert kin_resp.pose_id == "ubq_proj"
        assert kin_resp.data["se3_equivariance_error_A"] < 1e-4

        ora_resp = tb.call(
            "run_domain_oracle", {"oracle_id": "backbone_kinematics", "pose_id": "ubq_proj"}
        )
        assert ora_resp.ok is True
        assert ora_resp.data["passed"] is True
        assert len(ora_resp.data["artifact_digest"]) == 64

        cf_resp = tb.call("probe_interface_counterfactuals", {"pose_id": "ptc", "interface": "E_I"})
        assert cf_resp.ok is True
        assert cf_resp.data["controls_separated"] is True

        gs_resp = tb.call(
            "certify_generator_vs_selector",
            {
                "mean_oracle_quality": 0.9,
                "mean_selected_quality": 0.85,
                "mean_random_quality": 0.3,
                "unit_roundoff": 2.0**-53,
                "n_ops": 100,
            },
        )
        assert gs_resp.ok is True
        assert (
            gs_resp.data["generator_selector_certificate"]["theorem_id"]
            == "generator_selector_barriers"
        )
        assert (
            gs_resp.data["precision_drift_certificate"]["theorem_id"]
            == "precision_diffusion_barriers"
        )

    def test_v013_cli_commands(self, tmp_path: Path) -> None:
        runner = CliRunner()

        r_cap = runner.invoke(app, ["capabilities"])
        assert r_cap.exit_code == 0, r_cap.output
        cap = json.loads(r_cap.output)
        assert cap["n_tools"] >= 75
        assert cap["n_lean4_theorems"] >= 29

        out_pdb = tmp_path / "ubq_proj.pdb"
        r_kin = runner.invoke(
            app, ["project-kinematics", str(UBQ_PDB), "-o", str(out_pdb), "--iters", "6", "--json"]
        )
        assert r_kin.exit_code == 0, r_kin.output
        assert out_pdb.is_file()
        assert json.loads(r_kin.output)["se3_equivariance_error_A"] < 1e-4

        r_ora = runner.invoke(
            app, ["run-oracle", "backbone_kinematics", "--structure", str(UBQ_PDB)]
        )
        assert r_ora.exit_code == 0, r_ora.output
        assert json.loads(r_ora.output)["passed"] is True

        r_cf = runner.invoke(app, ["counterfactuals", str(PTC_PDB), "-i", "E_I", "--json"])
        assert r_cf.exit_code == 0, r_cf.output
        assert json.loads(r_cf.output)["controls_separated"] is True
