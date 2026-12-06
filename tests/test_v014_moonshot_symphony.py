"""Comprehensive verification suite for Demotic v0.14.0 Moonshot Symphony:
 1. DEMOTIC-0001 (.cif.gz/.pdb.gz magic-byte I/O), DEMOTIC-0002 (broken-backbone gap-safe
    in-place POCS + AtomArray POCS at sigma=0.40..1.50 A), DEMOTIC-0003 (warmup_demotic)
 2. All 11 new Lean-4 theorem families (40 total in THEOREM_REGISTRY)
 3. 83-element HyFF/OMol25 MLIP bridge, conservative-force audit, & multi-fidelity control variate
 4. Zero-Training Proof-Carrying PhysicsPortfolioRefiner + G4 hard feasibility gate
 5. Multimodal PoseBusters 2024 (symmetry-corrected RMSD + 9 checks), RNA/DNA, Ion, clean-vs-contam
 6. Boltzmann Ensemble Reweighting (Gibbs/PBG/MD thermodynamics + Kish ESS collapse detection)
 7. Glass-Box BindCraft-compatible filter presets & JSON import/export
 8. Translational HLA-I/II immunogenicity + de-immunization, CellGemma/LUNA tissue selectivity, & PK window
 9. Proof-Carrying Publication Figure Minter (mintfig SVG + PNG + SHA-256 tamper & claim-drift audit)
10. 10 Domain Oracles, 85 MCP tools, Capability Manifest, & 6 new CLI commands
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
UBQ_PDB = FIXTURES / "1UBQ.pdb"
PTC_PDB = FIXTURES / "2PTC.pdb"


# ---------------------------------------------------------------------------
# 1. Core Hardening: DEMOTIC-0001 (.gz), DEMOTIC-0002 (Broken POCS), DEMOTIC-0003 (Warmup)
# ---------------------------------------------------------------------------


class TestV014CoreHardening:
    def test_gzip_pdb_and_cif_transparent_roundtrip(self, tmp_path: Path) -> None:
        wt = dm.Pose.from_file(UBQ_PDB, device="cpu")

        # Write & read .pdb.gz and .cif.gz transparently
        pdb_gz = tmp_path / "1ubq.pdb.gz"
        cif_gz = tmp_path / "1ubq.cif.gz"
        with gzip.open(pdb_gz, "wb") as fh:
            fh.write(UBQ_PDB.read_bytes())
        wt.save(cif_gz)

        assert dm.is_gzip_file(pdb_gz) is True
        assert dm.is_gzip_file(cif_gz) is True
        assert dm.is_gzip_file(UBQ_PDB) is False

        p_pdb = dm.Pose.from_file(pdb_gz, device="cpu")
        p_cif = dm.Pose.from_file(cif_gz, device="cpu")
        assert p_pdb.n_residues == wt.n_residues == 76
        assert p_cif.n_residues == wt.n_residues == 76
        assert p_pdb.name == "1ubq"
        assert p_cif.name == "1ubq"

    def test_pocs_handles_severely_broken_backbones_without_gap_rejection(self) -> None:
        """Directly reproduces & fixes DEMOTIC-0002 (sigma=0.40 and sigma=1.50 A noise)."""
        pose = dm.Pose.from_file(UBQ_PDB, device="cpu")
        rng = np.random.default_rng(123)
        block_offset = pose.pose_stack.block_coord_offset[0]

        for sigma in (0.40, 1.50):
            coords = pose.coords.clone()
            for idx in range(pose.n_residues):
                shift = torch.tensor(rng.normal(0.0, sigma, size=(3,)), dtype=coords.dtype)
                s = int(block_offset[idx].item())
                e = (
                    int(block_offset[idx + 1].item())
                    if idx + 1 < pose.n_residues
                    else coords.shape[0]
                )
                coords[s:e] += shift
            broken = pose.with_coords(coords)

            # Must NOT crash with tmol's 2.4 A polymer-gap error!
            rep = dm.project_pose_backbone(broken, n_iters=20)
            assert rep.after.bond_rmsd_A < rep.before.bond_rmsd_A
            assert rep.after.bond_rmsd_A < 0.05
            assert rep.after.l_chirality_fraction == pytest.approx(1.0)

        # Also test raw AtomArray projection before Pose construction
        arr = pose.to_atom_array().copy()
        arr.coord += rng.normal(0.0, 0.45, size=arr.coord.shape).astype(np.float32)
        arr_proj, m_before, m_after = dm.project_atom_array_backbone(arr, n_iters=20)
        assert m_after.bond_rmsd_A < m_before.bond_rmsd_A
        assert m_after.bond_rmsd_A < 0.05
        # Loading with allow_chain_breaks=True succeeds cleanly
        p_rebuilt = dm.Pose.from_atom_array(arr_proj, device="cpu", allow_chain_breaks=True)
        assert p_rebuilt.n_residues == pose.n_residues

    def test_warmup_demotic_helper(self) -> None:
        info = dm.warmup_demotic(device="cpu")
        assert info["device"] == "cpu"
        assert int(info["n_block_types"]) > 20
        assert float(info["elapsed_ms"]) >= 0.0


# ---------------------------------------------------------------------------
# 2. All 11 New Lean-4 Theorem Families (40 total)
# ---------------------------------------------------------------------------


class TestV014FrontierLeanTheorems:
    def test_registry_has_all_40_theorem_families(self) -> None:
        assert dm.__version__ >= "0.14.0"
        assert len(dm.THEOREM_REGISTRY) >= 40

    def test_all_11_new_certifiers_certified_and_obstruction_modes(self) -> None:
        # 30. FlowMatching.lean
        fm_ok = dm.certify_flow_matching([1.0, 1.0, 1.0, 1.0])
        assert fm_ok.verdict == "certified"
        assert fm_ok.metrics["straightness_ratio"] == pytest.approx(1.0)
        fm_imp = dm.certify_flow_matching([1.0, 1.0], observed_endpoint_norm=3.0)
        assert fm_imp.verdict == "impossible"

        # 31. PKCompartment.lean
        pk_ok = dm.certify_pk_compartment(
            dose_mg=100.0,
            volume_L=10.0,
            half_life_h=12.0,
            dosing_interval_h=12.0,
            c_eff_mg_L=8.0,
            c_tox_mg_L=25.0,
        )
        assert pk_ok.verdict == "certified"
        assert pk_ok.metrics["loading_dose_mg"] == pytest.approx(200.0, rel=1e-4)
        pk_imp = dm.certify_pk_compartment(
            dose_mg=100.0,
            volume_L=10.0,
            half_life_h=4.0,
            dosing_interval_h=24.0,
            c_eff_mg_L=8.0,
            c_tox_mg_L=16.0,
        )
        assert pk_imp.verdict == "impossible"

        # 32. KabschRigid.lean
        kr_ok = dm.certify_kabsch_rigidity([10.0, 5.0, 2.0], det_vu_sign=1, n_points=50)
        assert kr_ok.verdict == "certified"
        kr_ref = dm.certify_kabsch_rigidity([10.0, 5.0, 2.0], det_vu_sign=-1, n_points=50)
        assert kr_ref.verdict == "warning"
        assert kr_ref.metrics["chiral_sse_gap_A2"] == pytest.approx(8.0)

        # 33. DistGeom + TriangleClosure.lean
        dg_ok = dm.certify_distance_geometry(3.0, 4.0, 5.0)
        assert dg_ok.verdict == "certified"
        dg_imp = dm.certify_distance_geometry(1.0, 1.0, 5.0)
        assert dg_imp.verdict == "impossible"
        assert dg_imp.metrics["min_l2_repair_sq_A2"] == pytest.approx(3.0)

        # 34. FunnelDocking.lean
        fd_ok = dm.certify_docking_funnel(funnel_slope_tan_beta=1.2, roughness_friction_mu=0.3)
        assert fd_ok.verdict == "certified"
        fd_jam = dm.certify_docking_funnel(funnel_slope_tan_beta=0.3, roughness_friction_mu=0.5)
        assert fd_jam.verdict == "impossible"

        # 35. ProperScoring.lean
        pc_ok = dm.certify_proper_calibration([0.5, 0.5], [0.2, 0.8], [0.22, 0.78])
        assert pc_ok.verdict == "certified"
        assert pc_ok.metrics["sandwich_verified"] is True

        # 36. EnsembleBlend.lean
        eb_ok = dm.certify_ensemble_diversity(
            [0.7, 0.8, 0.9], target_value=0.82, equicorrelation_rho=0.2, member_variance=0.04
        )
        assert eb_ok.verdict == "certified"
        assert eb_ok.metrics["ensemble_mse"] < eb_ok.metrics["member_weighted_mse"]

        # 37. SplitLeakage.lean
        sl_bad = dm.certify_split_leakage([5, 5, 5, 5], train_fraction=0.8)
        assert sl_bad.verdict == "refused"
        sl_ok = dm.certify_split_leakage([1, 1, 1, 1], train_fraction=0.8)
        assert sl_ok.verdict == "certified"

        # 38. MultiFidelity + SurrogateParadox.lean
        mf_ok = dm.certify_multifidelity_surrogate(
            corr_surrogate_truth=0.92,
            cost_high_fidelity=100.0,
            cost_low_fidelity=1.0,
            corr_treatment_surrogate=0.85,
        )
        assert mf_ok.verdict == "certified"
        assert mf_ok.metrics["mf_effective_speedup"] > 3.0
        mf_paradox = dm.certify_multifidelity_surrogate(
            corr_surrogate_truth=0.5,
            cost_high_fidelity=100.0,
            cost_low_fidelity=1.0,
            corr_treatment_surrogate=0.5,
        )
        assert mf_paradox.verdict == "refused"

        # 39. DiffusionSNR.lean
        ds_ok = dm.certify_diffusion_snr([0.95, 0.75, 0.50, 0.25, 0.05])
        assert ds_ok.verdict == "certified"
        ds_bad = dm.certify_diffusion_snr([0.5, 0.8, 0.2])
        assert ds_bad.verdict == "impossible"

        # 40. HessianQuant.lean
        hq_warn = dm.certify_hessian_quantization(weight_std=0.05, weight_max_abs=1.0, bits=8)
        assert hq_warn.verdict == "warning"
        assert hq_warn.metrics["outlier_mse_blowup"] == pytest.approx(400.0)
        hq_grp = dm.certify_hessian_quantization(
            weight_std=0.05, weight_max_abs=1.0, bits=8, group_max_abs=[0.1, 0.1, 0.1, 1.0]
        )
        assert hq_grp.verdict == "certified"
        assert hq_grp.metrics["group_quant_mse_ratio"] < 0.3


# ---------------------------------------------------------------------------
# 3. HyFF 83-Element MLIP, Conservative Force Audit & Multi-Fidelity CV
# ---------------------------------------------------------------------------


class TestHyFFAndMultiFidelity:
    def test_hyff_backend_conservative_forces_and_multifidelity_cv(self) -> None:
        assert "hyff" in dm.discover_mlip_backends()

        # Harmonic potential E = 0.5 * sum ||x||^2 -> exact conservative force F = -x
        def harmonic_eval(
            zs: np.ndarray, xyz: np.ndarray, charge: int, spin: int
        ) -> tuple[float, np.ndarray]:
            e = 0.5 * float(np.sum(xyz**2))
            f = -xyz.copy()
            return e, f

        hyff = dm.HyFFBackend(
            variant="andante", spin_multiplicity=1, evaluator=harmonic_eval, units="kcal/mol"
        )
        zs = np.array(
            [6, 7, 8, 78], dtype=np.int64
        )  # includes Pt (Z=78) from 83-element OMol25 table
        xyz = np.array(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.5], [1.2, -0.5, 0.8]], dtype=np.float64
        )
        audit_ok = dm.audit_conservative_forces(hyff, zs, xyz)
        assert audit_ok.passed is True
        assert audit_ok.max_abs_error_kcal_mol_A < 1e-6

        # Non-conservative direct force field must FAIL the conservative-force audit!
        def nonconservative_eval(
            zs: np.ndarray, xyz: np.ndarray, charge: int, spin: int
        ) -> tuple[float, np.ndarray]:
            return 0.5 * float(np.sum(xyz**2)), np.zeros_like(xyz)

        bad_hyff = dm.HyFFBackend(evaluator=nonconservative_eval, units="kcal/mol")
        audit_bad = dm.audit_conservative_forces(bad_hyff, zs, xyz)
        assert audit_bad.passed is False

        # Multi-fidelity control variate
        rng = np.random.default_rng(7)
        low_p = rng.normal(-20.0, 4.0, size=20)
        high_p = 1.05 * low_p + rng.normal(0.0, 0.5, size=20)
        low_all = np.concatenate([low_p, rng.normal(-19.0, 4.0, size=200)])
        mf = dm.evaluate_multifidelity_mlip(
            low_p,
            high_p,
            cost_low=1.0,
            cost_high=50.0,
            low_all=low_all,
            corr_treatment_surrogate=0.85,
        )
        assert mf.certificate.verdict == "certified"
        assert mf.estimated_variance_reduction > 5.0


# ---------------------------------------------------------------------------
# 4. PhysicsPortfolioRefiner & Multimodal PoseBusters / RNA / Ion
# ---------------------------------------------------------------------------


class TestPortfolioRefinerAndMultimodal:
    def test_physics_portfolio_refiner_on_perturbed_1ubq(self) -> None:
        pose = dm.Pose.from_file(UBQ_PDB, device="cpu")
        rng = np.random.default_rng(9)
        coords = pose.coords.clone()
        bo = pose.pose_stack.block_coord_offset[0]
        for i in range(pose.n_residues):
            shift = torch.tensor(rng.normal(0.0, 0.25, size=(3,)), dtype=coords.dtype)
            s = int(bo[i].item())
            e = int(bo[i + 1].item()) if i + 1 < pose.n_residues else coords.shape[0]
            coords[s:e] += shift
        perturbed = pose.with_coords(coords)

        rep = dm.refine_structure_portfolio(
            perturbed,
            arms=("raw", "pocs", "pack", "pocs_pack"),
            include_openmm=False,
            pack_trajectories=16,
        )
        assert rep.selected_arm in ("pocs", "pocs_pack")
        assert rep.kinematics_certificate.theorem_id == "backbone_kinematics_barriers"
        assert rep.rigidity_certificate.theorem_id == "kabsch_chiral_rigidity"
        assert len(rep.arm_results) == 4

    def test_posebusters_2024_rna_ion_and_clean_split(self) -> None:
        # Build real 3D benzene ligand with RDKit ETKDG to test graph-automorphism symmetry RMSD!
        mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol_no_h = Chem.RemoveHs(mol)
        conf = mol_no_h.GetConformer()
        ref_lig = np.array(
            [list(conf.GetAtomPosition(i)) for i in range(mol_no_h.GetNumAtoms())], dtype=np.float64
        )
        # Cyclic atom permutation (60 deg ring symmetry!) gives naive RMSD > 1 A, sym RMSD == 0 A!
        pred_lig_sym = np.roll(ref_lig, shift=1, axis=0)
        prot_ca = np.array(
            [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0], [-8.0, 0.0, 0.0]], dtype=np.float64
        )

        pb_ok = dm.evaluate_ligand_posebusters("c1ccccc1", pred_lig_sym, ref_lig, prot_ca, prot_ca)
        assert pb_ok.pocket_aligned_naive_rmsd_A > 1.0
        assert pb_ok.pocket_aligned_ligand_rmsd_A < 1e-3
        assert pb_ok.pb_chemical_valid is True
        assert pb_ok.rmsd_le_2A is True
        assert pb_ok.posebusters_pose_success is True

        # Displaced valid benzene (15 A away) MUST pass pb_chemical_valid but FAIL posebusters_pose_success!
        pb_far = dm.evaluate_ligand_posebusters(
            "c1ccccc1", ref_lig + np.array([15.0, 0.0, 0.0]), ref_lig, prot_ca, prot_ca
        )
        assert pb_far.pb_chemical_valid is True
        assert pb_far.rmsd_le_2A is False
        assert pb_far.posebusters_pose_success is False

        # RNA C1' evaluation
        t = np.arange(32, dtype=np.float64)
        ref_c1p = np.stack([5.0 * np.cos(t * 0.55), 5.0 * np.sin(t * 0.55), 2.8 * t], axis=-1)
        pred_c1p = ref_c1p + np.random.default_rng(1).normal(0.0, 0.4, size=ref_c1p.shape)
        rna_rep = dm.evaluate_nucleic_acid_structure(pred_c1p, ref_c1p, modality="rna")
        assert rna_rep.c1p_rmsd_A < 1.0
        assert rna_rep.c1p_lddt > 0.85
        # Exact US-align d0(L=32) = 0.6*sqrt(31.5)-2.5 = 0.867 A -> at ~0.59 A RMSD, TM ~ 0.734
        assert rna_rep.rna_tm_score > 0.70

        # Ion coordination evaluation
        ion_rep = dm.evaluate_ion_coordination(
            np.zeros(3),
            np.array([[2.1, 0, 0], [-2.1, 0, 0], [0, 2.1, 0], [0, -2.1, 0]], dtype=np.float64),
            np.zeros(3),
            np.array([[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0], [0, -2.0, 0]], dtype=np.float64),
        )
        assert ion_rep.coordination_recovery_fraction == pytest.approx(1.0)
        assert ion_rep.mean_distance_error_A == pytest.approx(0.1)

        # Clean-vs-contaminated summary
        rows = [
            {"case_id": "c1", "dockq": 0.4},
            {"case_id": "c2", "dockq": 0.5},
            {"case_id": "c3_leak", "dockq": 0.95},
        ]
        summary = dm.summarize_clean_vs_contaminated(rows, {"c3_leak"}, cluster_sizes=[1, 1, 4])
        assert summary["headline_clean_subset"]["n"] == 2
        assert summary["contaminated_subset_excluded"]["n"] == 1
        assert summary["full_panel_reference_only"]["is_contaminated"] is True


# ---------------------------------------------------------------------------
# 5. Boltzmann Ensemble Reweighting & BindCraft Presets
# ---------------------------------------------------------------------------


class TestBoltzmannAndBindCraft:
    def test_boltzmann_ensemble_reweighting_and_ess_collapse(self) -> None:
        # Healthy thermal ensemble near kT ~ 0.6 kcal/mol
        ens = dm.reweight_boltzmann_ensemble(
            [-10.0, -9.8, -9.6, -9.5, -9.2, -9.0],
            observables={"rg_A": [11.0, 11.2, 11.5, 11.8, 12.1, 12.4]},
            temperature_K=300.0,
        )
        assert ens.weight_collapsed is False
        assert ens.kish_ess > 3.0
        assert (
            ens.reweighted_observables["rg_A"]["boltzmann_mean"]
            < ens.reweighted_observables["rg_A"]["unweighted_mean"]
        )
        assert ens.smc_ess_certificate.theorem_id == "feynman_kac_smc_barriers"
        assert ens.diversity_certificate.theorem_id == "ensemble_diversity_barriers"

        # Single ultra-low energy outlier collapses Kish ESS -> flagged immediately!
        collapsed = dm.reweight_boltzmann_ensemble(
            [-50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        assert collapsed.weight_collapsed is True
        assert collapsed.kish_ess == pytest.approx(1.0, abs=1e-3)

    def test_bindcraft_presets_and_json_roundtrip(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        rep = dm.evaluate_bindcraft_filters(
            pose=ptc,
            interface="E_I",
            preset="miniprotein_default",
            metrics={"plddt": 92.0, "i_ptm": 0.85, "i_pae": 3.2},
        )
        assert rep.metrics_evaluated["sc_value"] > 0.70
        assert rep.funnel_certificate.theorem_id == "docking_funnel_barriers"

        # Sole-blocker identification
        sb = dm.evaluate_bindcraft_filters(
            preset="peptide_relaxed",
            metrics={
                "dG_separated": -12.0,
                "sc_value": 0.65,
                "dSASA_int": 500.0,
                "delta_unsat_hbonds": 9.0,
                "clashscore": 5.0,
            },
        )
        assert sb.passed is False
        assert sb.sole_blocker == "delta_unsat_hbonds"
        assert sb.recommended_next_tool == "steer_pose"

        # Export & re-import BindCraft JSON
        bc_json = dm.export_bindcraft_filter_json("miniprotein_default")
        assert "Average_ShapeComplementarity" in bc_json
        rules = dm.load_bindcraft_filter_json(bc_json)
        assert len(rules) == len(dm.BINDCRAFT_FILTER_PRESETS["miniprotein_default"])


# ---------------------------------------------------------------------------
# 6. Translational HLA / CellGemma-TME / Clinical PK & Proof-Carrying mintfig
# ---------------------------------------------------------------------------


class TestTranslationalAndMintFig:
    def test_hla_immunogenicity_cell_context_and_pk_window(self) -> None:
        # Sequence with strong canonical HLA-A*02:01 anchor motif (GILGFVFTL)
        seq = "GGGAGILGFVFTLGGGADDDDEEEE"
        hla = dm.screen_hla_immunogenicity(seq, protected_positions_1based=[6, 7])
        assert hla.n_strong_hits >= 1
        assert any(h.peptide == "GILGFVFTL" and h.allele == "HLA-A*02:01" for h in hla.top_hits)
        assert len(hla.deimmunization_proposals) >= 1
        # Protected positions must NEVER be proposed for mutation!
        assert all(p.position_1based not in {6, 7} for p in hla.deimmunization_proposals)

        # Cellular & spatial tissue context
        ctx = dm.evaluate_cellular_tissue_context(
            target_gene="CLDN18.2",
            tumor_expression_tpm=120.0,
            healthy_tissue_tpm={"heart": 0.1, "brain": 0.0, "lung": 0.5, "liver": 0.2},
        )
        assert ctx.on_target_off_tumor_risk == "low"
        assert ctx.tumor_to_healthy_selectivity_ratio > 100.0

        # Clinical PK window
        pk = dm.analyze_clinical_pk_window(
            dose_mg=100.0,
            volume_L=10.0,
            half_life_h=12.0,
            dosing_interval_h=12.0,
            c_eff_mg_L=8.0,
            c_tox_mg_L=25.0,
            use_loading_dose=True,
        )
        assert pk.regimen_feasible is True
        assert pk.trajectory_conc_mg_L[0] == pytest.approx(pk.c_ss_peak_mg_L, rel=1e-4)

    def test_mint_publication_figure_and_tamper_detection(self, tmp_path: Path) -> None:
        pk = dm.analyze_clinical_pk_window(
            dose_mg=100.0,
            volume_L=10.0,
            half_life_h=12.0,
            dosing_interval_h=12.0,
            c_eff_mg_L=8.0,
            c_tox_mg_L=25.0,
        )
        payload = pk.to_dict()

        # Refuses to mint if caption claim disagrees with underlying data!
        with pytest.raises(ValueError, match="drifted caption claims"):
            dm.mint_publication_figure(
                payload,
                tmp_path,
                figure_id="bad_pk",
                kind="pk_dosing_window",
                title="Drifted Claim Test",
                caption_claims={"c_ss_peak_mg_L": 999.0},
            )

        # Mints crisp SVG + PNG + .mint.json sidecar with verified claims
        rep = dm.mint_publication_figure(
            payload,
            tmp_path,
            figure_id="fig1_pk",
            kind="pk_dosing_window",
            title="Multi-Dose Clinical PK Window",
            journal_style="nature_single",
            caption_claims={
                "c_ss_peak_mg_L": round(pk.c_ss_peak_mg_L, 5),
                "tau_max_h": round(pk.tau_max_h, 4),
            },
        )
        assert Path(rep.svg_path).is_file()
        assert Path(rep.png_path).is_file()
        assert Path(rep.sidecar_path).is_file()
        assert "<svg" in Path(rep.svg_path).read_text(encoding="utf-8")

        v_ok = dm.verify_minted_figure(rep.sidecar_path)
        assert v_ok.verified is True

        # Tampering with SVG file MUST be caught by verify_minted_figure!
        svg_p = Path(rep.svg_path)
        svg_p.write_text(svg_p.read_text(encoding="utf-8") + "<!-- tampered -->", encoding="utf-8")
        v_bad = dm.verify_minted_figure(rep.sidecar_path)
        assert v_bad.verified is False
        assert v_bad.svg_hash_ok is False


# ---------------------------------------------------------------------------
# 7. 10 Domain Oracles, 85 MCP Tools & 6 New CLI Commands
# ---------------------------------------------------------------------------


class TestV014OraclesMCPAndCLI:
    def test_10_domain_oracles_and_85_mcp_tools(self, tmp_path: Path) -> None:
        assert len(dm.ORACLE_REGISTRY) >= 10
        ob_pk = dm.run_domain_oracle(
            "clinical_pk_window",
            config={
                "dose_mg": 100.0,
                "volume_L": 10.0,
                "half_life_h": 12.0,
                "dosing_interval_h": 12.0,
                "c_eff_mg_L": 8.0,
                "c_tox_mg_L": 25.0,
            },
        )
        assert ob_pk.passed is True
        assert dm.verify_oracle_bundle_digest(ob_pk) is True

        ob_boltz = dm.run_domain_oracle(
            "boltzmann_ensemble",
            config={"energies_kcal_mol": [-10.0, -9.8, -9.6, -9.5]},
        )
        assert ob_boltz.passed is True
        assert dm.verify_oracle_bundle_digest(ob_boltz) is True

        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        assert len(tb.tool_names) >= 85

        man = tb.call("get_capability_manifest", {})
        assert man.ok is True
        assert man.data["demotic_version"] >= "0.14.0"
        assert man.data["n_tools"] >= 85
        assert man.data["n_lean4_theorems"] >= 40
        assert man.data["n_domain_oracles"] >= 10

        # Exercise new MCP tools end-to-end
        assert tb.call("load_pose", {"path": str(UBQ_PDB), "pose_id": "ubq"}).ok
        assert tb.call("load_pose", {"path": str(PTC_PDB), "pose_id": "ptc"}).ok

        r_ref = tb.call("refine_structure_portfolio", {"pose_id": "ubq", "arms": ["raw", "pocs"]})
        assert r_ref.ok is True
        assert r_ref.data["selected_arm"] in ("raw", "pocs")

        r_hla = tb.call("screen_hla_immunogenicity", {"sequence": "GGGAGILGFVFTLGGGADDDDEEEE"})
        assert r_hla.ok is True
        assert r_hla.data["n_strong_hits"] >= 1

        r_pk = tb.call(
            "analyze_clinical_pk_window",
            {
                "dose_mg": 100.0,
                "volume_L": 10.0,
                "half_life_h": 12.0,
                "dosing_interval_h": 12.0,
                "c_eff_mg_L": 8.0,
                "c_tox_mg_L": 25.0,
            },
        )
        assert r_pk.ok is True and r_pk.data["regimen_feasible"] is True

        r_bc = tb.call(
            "evaluate_bindcraft_filters",
            {"pose_id": "ptc", "interface": "E_I", "preset": "peptide_relaxed"},
        )
        assert r_bc.ok is True

        r_bolt = tb.call(
            "reweight_boltzmann_ensemble", {"energies_kcal_mol": [-10.0, -9.7, -9.5, -9.3]}
        )
        assert r_bolt.ok is True and r_bolt.data["weight_collapsed"] is False

        r_fig = tb.call(
            "mint_publication_figure",
            {
                "data": {"models": ["Arm3", "Arm6", "Boltz2"], "scores": [0.515, 0.677, 0.577]},
                "output_dir": str(tmp_path),
                "figure_id": "shootout",
                "kind": "benchmark_shootout",
                "title": "Monomer TM Shootout",
                "caption_claims": {"y_max": 0.677},
            },
        )
        assert r_fig.ok is True
        r_ver = tb.call("verify_minted_figure", {"sidecar_path": r_fig.data["sidecar_path"]})
        assert r_ver.ok is True and r_ver.data["verified"] is True

        r_fr = tb.call(
            "certify_frontier_barrier",
            {"family": "flow_matching", "params": {"step_displacements": [1.0, 1.0, 1.0]}},
        )
        assert r_fr.ok is True and r_fr.data["verdict"] == "certified"

    def test_v014_cli_commands(self, tmp_path: Path) -> None:
        runner = CliRunner()

        r_pk = runner.invoke(
            app,
            [
                "pk-window",
                "--dose",
                "100",
                "--volume",
                "10",
                "--half-life",
                "12",
                "--tau",
                "12",
                "--c-eff",
                "8",
                "--c-tox",
                "25",
                "--json",
            ],
        )
        assert r_pk.exit_code == 0, r_pk.output
        pk_data = json.loads(r_pk.output)
        assert pk_data["regimen_feasible"] is True

        data_file = tmp_path / "pk.json"
        data_file.write_text(json.dumps(pk_data), encoding="utf-8")

        r_mint = runner.invoke(
            app,
            [
                "mint-figure",
                str(data_file),
                "-o",
                str(tmp_path / "figs"),
                "--id",
                "cli_pk",
                "--kind",
                "pk_dosing_window",
                "--title",
                "CLI PK",
            ],
        )
        assert r_mint.exit_code == 0, r_mint.output
        mint_out = json.loads(r_mint.output)

        r_ver = runner.invoke(app, ["verify-figure", mint_out["sidecar_path"]])
        assert r_ver.exit_code == 0, r_ver.output
        assert json.loads(r_ver.output)["verified"] is True

        r_hla = runner.invoke(app, ["hla-screen", "GGGAGILGFVFTLGGGADDDDEEEE", "--json"])
        assert r_hla.exit_code == 0, r_hla.output
        assert json.loads(r_hla.output)["n_strong_hits"] >= 1

        r_bc = runner.invoke(
            app,
            ["bindcraft-eval", str(PTC_PDB), "-i", "E_I", "--preset", "peptide_relaxed", "--json"],
        )
        assert r_bc.exit_code == 0, r_bc.output
        assert "metrics_evaluated" in json.loads(r_bc.output)
