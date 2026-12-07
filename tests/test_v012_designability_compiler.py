"""Comprehensive v0.12 tests: Designability-First Campaign Compiler, Volumetric Glycan Rescue,
SNR-Regime Draw Optimizer, Bondi Site Steric Clearance, Batched Confidence,
Unbalanced ICC(1) Variance Decomposition, Two-Stage Subset Confirmation, & 70-Tool MCP Parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
from typer.testing import CliRunner

import demotic as dm
from demotic.cli import app

FIXTURES = Path(__file__).parent / "fixtures"
PTC_PDB = FIXTURES / "2PTC.pdb"
UBQ_PDB = FIXTURES / "1UBQ.pdb"


def _make_two_residue_contact_pose(
    contact_pair: str,
    distance_A: float,
) -> dm.Pose:
    """Build a valid 2-chain all-backbone ALA dimer whose closest cross-chain pair has exact ``distance_A``.

    ``contact_pair`` selects which elements face each other across the interface:
      - ``"O_N"``: chain A backbone O faces chain B backbone N at ``distance_A`` (polar H-bond test).
      - ``"C_C"``: chain A CB faces chain B CB at ``distance_A`` (hydrophobic clash / nuclear test).
    """
    # Standard idealized ALA geometry (N, CA, C, O, CB); all other atoms positioned well away from contact
    if contact_pair == "O_N":
        # Chain A: O at (0, 0, 0), rest extending along -x
        coords_a = np.array(
            [
                [-3.20, 0.90, 0.0],  # N
                [-2.40, -0.30, 0.0],  # CA
                [-1.23, 0.00, 0.0],  # C
                [0.00, 0.00, 0.0],  # O (closest!)
                [-2.60, -1.50, 0.90],  # CB
            ],
            dtype=np.float32,
        )
        # Chain B: N at (distance_A, 0, 0), rest extending along +x
        d = float(distance_A)
        coords_b = np.array(
            [
                [d, 0.00, 0.0],  # N (closest!)
                [d + 1.46, 0.00, 0.0],  # CA
                [d + 2.20, 1.30, 0.0],  # C
                [d + 3.43, 1.30, 0.0],  # O
                [d + 2.00, -1.20, 0.90],  # CB
            ],
            dtype=np.float32,
        )
    else:
        # Chain A: CB at (0, 0, 0), rest extending along -x
        coords_a = np.array(
            [
                [-2.80, 1.00, 0.0],  # N
                [-1.53, 0.00, 0.0],  # CA
                [-2.20, -1.30, 0.0],  # C
                [-3.43, -1.30, 0.0],  # O
                [0.00, 0.00, 0.0],  # CB (closest!)
            ],
            dtype=np.float32,
        )
        # Chain B: CB at (distance_A, 0, 0), rest extending along +x
        d = float(distance_A)
        coords_b = np.array(
            [
                [d + 2.80, 1.00, 0.0],  # N
                [d + 1.53, 0.00, 0.0],  # CA
                [d + 2.20, -1.30, 0.0],  # C
                [d + 3.43, -1.30, 0.0],  # O
                [d, 0.00, 0.0],  # CB (closest!)
            ],
            dtype=np.float32,
        )

    names = ["N", "CA", "C", "O", "CB"]
    elems = ["N", "C", "C", "O", "C"]
    arr = struc.AtomArray(10)
    arr.chain_id = np.array(["A"] * 5 + ["B"] * 5, dtype="U4")
    arr.res_id = np.array([1] * 5 + [1] * 5, dtype=int)
    arr.ins_code = np.array([""] * 10, dtype="U1")
    arr.res_name = np.array(["ALA"] * 10, dtype="U5")
    arr.hetero = np.array([False] * 10, dtype=bool)
    arr.atom_name = np.array(names + names, dtype="U6")
    arr.element = np.array(elems + elems, dtype="U2")
    arr.coord = np.vstack([coords_a, coords_b])
    return dm.Pose.from_atom_array(arr, name=f"dimer_{contact_pair}_{distance_A:.2f}", device="cpu")


# ---------------------------------------------------------------------------
# 1. Volumetric vs Contact Glycan Separation & Spec Rescue
# ---------------------------------------------------------------------------
class TestVolumetricGlycanAndRescue:
    def test_rescue_design_spec_recovers_blanket_glycan_collapse(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, chains=["E"], device="cpu")
        asn_res = next(r for r in ptc.residues if r.res_name == "ASN")
        shield = dm.compute_glycan_cone_mask(ptc, explicit_sites=[asn_res.pdb_label])
        assert len(shield.masked_target_residues) >= 3

        reach_all = dm.check_epitope_reachability(
            ptc,
            required_epitope=[r.pdb_label for r in ptc.residues[:50]],
            explicit_glycan_sites=[asn_res.pdb_label],
            n_directions=24,
        )
        reachable_labels = list(reach_all.reachable_residues)
        assert len(reachable_labels) >= 4

        blanket_forb = list(shield.masked_target_residues)
        req_near: list[str] = []
        for lbl in reachable_labels:
            aud_single = dm.audit_design_spec(
                ptc,
                required_epitope=[lbl],
                forbidden_patches=blanket_forb,
                min_sep_A=10.0,
            )
            if aud_single.verdict == "unsatisfiable":
                req_near.append(lbl)
            if len(req_near) >= 4:
                break

        assert len(req_near) >= 2, (
            "Expected reachable residues near glycan cone to collide under 10 A blanket mask."
        )

        rescued = dm.rescue_design_spec(
            ptc,
            required_epitope=req_near,
            forbidden_patches=blanket_forb,
            explicit_glycan_sites=[asn_res.pdb_label],
            min_sep_A=10.0,
        )
        assert rescued.before_audit.verdict == "unsatisfiable"
        assert rescued.rescued is True
        assert rescued.after_audit.verdict in {"satisfiable", "satisfiable_with_warnings"}
        assert len(rescued.dropped_blanket_forbidden) >= 1
        assert len(rescued.reconciled_required) >= 1
        assert rescued.to_dict()["rescued"] is True
        assert rescued.provenance is not None
        assert rescued.provenance.demotic_version == dm.__version__

    def test_proof_carrying_audit_glycan_constraint_modes(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, chains=["E"], device="cpu")
        asn_res = next(r for r in ptc.residues if r.res_name == "ASN")

        # Default volumetric_reachability avoids double-inflating the 16 A cone by +10 A -> certified!
        rep_vol = dm.proof_carrying_audit(
            target_pose=ptc,
            required_epitope=["E:60", "E:61", "E:62"],
            explicit_glycan_sites=[asn_res.pdb_label],
            glycan_constraint_mode="volumetric_reachability",
            min_families_exercised=1,
        )
        # Legacy contact_prohibition promotes all 54 cone-masked residues to hard_forbidden -> impossible!
        rep_con = dm.proof_carrying_audit(
            target_pose=ptc,
            required_epitope=["E:60", "E:61", "E:62"],
            explicit_glycan_sites=[asn_res.pdb_label],
            glycan_constraint_mode="contact_prohibition",
        )
        assert rep_vol.verdict == "certified"
        assert rep_con.verdict == "impossible"
        assert rep_vol.to_dict()["verdict"] == rep_vol.verdict

        with pytest.raises(ValueError, match="glycan_constraint_mode"):
            dm.proof_carrying_audit(
                target_pose=ptc,
                required_epitope=["E:60"],
                glycan_constraint_mode="invalid_mode",  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 2. Designability-First Epitope Discovery & Target Portfolio Gate
# ---------------------------------------------------------------------------
class TestDesignabilityCompiler:
    def test_discover_designable_epitopes_on_2ptc_and_1ubq(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, chains=["E"], device="cpu")
        disc = dm.discover_designable_epitopes(
            ptc,
            patch_size=6,
            max_paratope_span_A=26.0,
            top_k=3,
            n_directions=24,
        )
        assert len(disc.epitopes) >= 1
        top = disc.epitopes[0]
        assert top.rank == 1
        assert len(top.residues) >= 3
        assert top.span_A <= 26.0 + 1e-6
        assert top.reachable_fraction > 0.0
        assert top.spec_verdict in {"satisfiable", "warning"}
        assert top.spherical_certificate is None or top.spherical_certificate.verdict == "certified"
        scores = [e.patch_score for e in disc.epitopes]
        assert scores == sorted(scores, reverse=True)
        assert "epitopes" in disc.to_dict()

        # Respects hard_forbidden exclusion
        forb = list(top.residues[:2])
        disc_excl = dm.discover_designable_epitopes(
            ptc,
            hard_forbidden=forb,
            patch_size=6,
            max_paratope_span_A=26.0,
            top_k=2,
            n_directions=24,
        )
        assert len(disc_excl.epitopes) > 0
        for ep in disc_excl.epitopes:
            assert not (set(ep.residues) & set(forb))

        # Validation errors on bad parameters
        ubq = dm.Pose.from_file(UBQ_PDB, device="cpu")
        with pytest.raises(ValueError, match="patch_size"):
            dm.discover_designable_epitopes(ubq, patch_size=2)
        with pytest.raises(ValueError, match="top_k"):
            dm.discover_designable_epitopes(ubq, top_k=0)
        with pytest.raises(ValueError, match="min_rsa"):
            dm.discover_designable_epitopes(ubq, min_rsa=1.5)
        with pytest.raises(ValueError, match="target_chains"):
            dm.discover_designable_epitopes(ubq, target_chains=["Z"])

    def test_assess_target_designability_and_portfolio_ranking(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, chains=["E"], device="cpu")
        ubq = dm.Pose.from_file(UBQ_PDB, device="cpu")

        rep_auto = dm.assess_target_designability(
            ptc,
            target_id="trypsin_auto",
            n_directions=24,
        )
        assert rep_auto.verdict == "eligible"
        assert rep_auto.eligible is True
        assert rep_auto.epitope_source == "auto_discovered"
        assert len(rep_auto.reconciled_epitope or rep_auto.required_epitope) >= 3

        ubq_lbls = [r.pdb_label for r in ubq.residues[:5]]
        rep_blocked = dm.assess_target_designability(
            ubq,
            target_id="ubq_blocked",
            required_epitope=ubq_lbls,
            hard_forbidden=ubq_lbls,
            auto_discover_fallback=False,
            n_directions=24,
        )
        assert rep_blocked.verdict == "blocked"
        assert rep_blocked.eligible is False

        ranked = dm.rank_target_portfolio([rep_blocked, rep_auto])
        assert [r.target_id for r in ranked] == ["trypsin_auto", "ubq_blocked"]

    def test_optimize_draw_schedule_low_vs_high_snr_phase_transition(self) -> None:
        # Empirical low-SNR regime (sigma_w=0.063, margin=0.026, N=136)
        low_snr = dm.optimize_draw_schedule(
            n_designs=136,
            sigma_w=0.063,
            threshold=0.70,
            margin=0.026,
            target_recall=0.95,
        )
        assert low_snr.snr == pytest.approx(0.026 / 0.063, rel=1e-4)
        halving_139 = next(c for c in low_snr.candidates if c.name == "halving-mean-1/3/9")
        assert halving_139.expected_recall < 0.60
        assert halving_139.meets_recall is False
        assert low_snr.chosen is not None
        assert low_snr.chosen.expected_recall >= 0.95
        assert low_snr.chosen.total_evaluations < low_snr.fwer_uniform_evaluations
        assert low_snr.chosen.speedup_vs_fwer_uniform > 2.0

        # Moderate-SNR regime (sigma_w=0.05, margin=0.06, SNR=1.2): uniform-1 fails recall, staged halving wins!
        mod_snr = dm.optimize_draw_schedule(
            n_designs=136,
            sigma_w=0.05,
            threshold=0.70,
            margin=0.06,
            target_recall=0.95,
        )
        assert mod_snr.snr == pytest.approx(1.2, rel=1e-4)
        assert mod_snr.chosen is not None
        assert mod_snr.chosen.expected_recall >= 0.95
        assert mod_snr.chosen.family != "uniform"

        # ICC reliability binding constraint (single_draw_icc=0.09, target_reliability=0.90)
        icc_opt = dm.optimize_draw_schedule(
            n_designs=48,
            sigma_w=0.02,
            threshold=0.70,
            margin=0.10,
            single_draw_icc=0.09,
            target_reliability=0.90,
        )
        assert icc_opt.reliability_certificate is not None
        assert (
            icc_opt.min_reliability_replicates is not None
            and icc_opt.min_reliability_replicates >= 50
        )
        assert icc_opt.chosen is not None
        assert icc_opt.chosen.draws_per_rung[-1] >= icc_opt.min_reliability_replicates
        assert icc_opt.binding_constraint == "reliability_icc"

        with pytest.raises(ValueError, match="n_designs"):
            dm.optimize_draw_schedule(0, 0.05, 0.7, 0.03)
        with pytest.raises(ValueError, match="sigma_w"):
            dm.optimize_draw_schedule(10, 0.0, 0.7, 0.03)
        with pytest.raises(ValueError, match="margin"):
            dm.optimize_draw_schedule(10, 0.05, 0.7, -0.1)
        with pytest.raises(ValueError, match="target_recall"):
            dm.optimize_draw_schedule(10, 0.05, 0.7, 0.03, target_recall=1.0)

    def test_compile_campaign_plan_emits_attractor_safe_yaml(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, chains=["E"], device="cpu")
        plan_mini = dm.compile_campaign_plan(
            ptc,
            target_id="trypsin_e",
            n_designs=48,
            sigma_w=0.063,
            threshold=0.70,
            margin=0.03,
            modality="miniprotein",
            cost_per_eval_usd=0.02,
        )
        assert plan_mini.launch_approved is True
        assert plan_mini.recommended_binder_length_range == (50, 64)
        yml = plan_mini.to_yaml()
        assert "binder_length_range: [50, 64]" in yml
        assert "schedule:" in yml
        assert len(plan_mini.do_not_do) >= 1
        assert "Campaign Plan" in plan_mini.to_markdown()
        assert plan_mini.to_dict()["launch_approved"] is True

        plan_vhh = dm.compile_campaign_plan(
            ptc,
            target_id="trypsin_vhh",
            n_designs=24,
            modality="vhh_nanobody",
        )
        assert plan_vhh.recommended_binder_length_range == (112, 130)


# ---------------------------------------------------------------------------
# 3. Element-Aware Site Steric Clearance & Batched Interface Confidence
# ---------------------------------------------------------------------------
class TestSiteClearanceAndBatchedConfidence:
    def test_bondi_vdw_distinguishes_hbond_clash_and_nuclear_overlap(self) -> None:
        # O...N at 2.80 A: r_O (1.52) + r_N (1.55) = 3.07 A -> interpenetration 0.27 A <= 0.40 A -> CLEAR
        hbond_pose = _make_two_residue_contact_pose("O_N", 2.80)
        rep_hb = dm.check_site_steric_clearance(hbond_pose, "A", "B", geometry_source="relaxed")
        assert rep_hb.verdict == "clear"
        assert rep_hb.clash is False
        assert rep_hb.physically_impossible is False
        assert rep_hb.max_interpenetration_A == pytest.approx(0.27, abs=1e-2)

        # C...C at 2.90 A: r_C (1.70) + r_C (1.70) = 3.40 A -> interpenetration 0.50 A > 0.40 A -> CLASH
        cc_clash_pose = _make_two_residue_contact_pose("C_C", 2.90)
        rep_cc = dm.check_site_steric_clearance(cc_clash_pose, "A", "B", geometry_source="raw")
        assert rep_cc.verdict == "clash"
        assert rep_cc.clash is True
        assert rep_cc.physically_impossible is False
        assert rep_cc.n_vdw_clashes >= 1
        assert rep_cc.max_interpenetration_A == pytest.approx(0.50, abs=1e-2)
        assert any("raw unrelaxed" in w.lower() for w in rep_cc.warnings)

        # Heavy atoms at 1.85 A (< 2.20 A hard floor) -> PHYSICALLY_IMPOSSIBLE
        nuc_pose = _make_two_residue_contact_pose("C_C", 1.85)
        rep_nuc = dm.check_site_steric_clearance(nuc_pose, "A", "B", geometry_source="raw")
        assert rep_nuc.verdict == "physically_impossible"
        assert rep_nuc.physically_impossible is True
        assert rep_nuc.n_hard_overlaps >= 1

    def test_site_clearance_on_crystal_2ptc_and_forbidden_contacts(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        rep = dm.check_site_steric_clearance(
            ptc,
            target_chains=["E"],
            binder_chains=["I"],
            forbidden_residues=["E:189", "E:195"],
            geometry_source="crystal",
        )
        assert rep.physically_impossible is False
        assert rep.n_contacted_forbidden_residues >= 1
        assert rep.n_forbidden_contacts >= 1
        assert rep.min_forbidden_distance_A is not None and rep.min_forbidden_distance_A < 4.5
        assert "Site Steric Clearance" in rep.to_markdown()
        assert rep.to_dict()["geometry_source"] == "crystal"

        with pytest.raises(ValueError, match="disjoint"):
            dm.check_site_steric_clearance(ptc, ["E"], ["E"])
        with pytest.raises(ValueError, match="not found"):
            dm.check_site_steric_clearance(ptc, ["E"], ["Z"])
        with pytest.raises(ValueError, match="target_chains"):
            dm.check_site_steric_clearance(ptc, ["E"], ["I"], site_residues=["I:15"])
        with pytest.raises(ValueError, match="geometry_source"):
            dm.check_site_steric_clearance(ptc, ["E"], ["I"], geometry_source="bogus")  # type: ignore[arg-type]

    def test_compute_interface_confidence_batch_bit_identical(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        n = ptc.n_residues
        rng = np.random.default_rng(42)

        items_tuples: list[tuple[dm.Pose, np.ndarray, np.ndarray]] = []
        items_pred: list[dm.PredictedComplex] = []
        for _ in range(4):
            pae = rng.uniform(1.5, 14.0, size=(n, n))
            plddt = rng.uniform(0.75, 0.98, size=(n,))
            items_tuples.append((ptc, pae, plddt))
            items_pred.append(dm.PredictedComplex(pose=ptc, pae=pae, plddt=plddt, source="boltz"))

        ref = [
            dm.compute_interface_confidence(p, pae, plddt, interface="E_I")
            for p, pae, plddt in items_tuples
        ]
        seq = dm.compute_interface_confidence_batch(items_tuples, "E_I", max_workers=1)
        par = dm.compute_interface_confidence_batch(items_pred, "E_I", max_workers=2)

        assert len(seq) == 4 and len(par) == 4
        for r0, r1, r2 in zip(ref, seq, par, strict=True):
            assert r1.ipsae_max == r0.ipsae_max
            assert r2.ipsae_max == r0.ipsae_max
            assert r2.pdockq2 == r0.pdockq2
            assert r2.ilis == r0.ilis
            assert r2.regime == r0.regime

        assert dm.compute_interface_confidence_batch([], "E_I") == []
        with pytest.raises(ValueError, match="max_workers"):
            dm.compute_interface_confidence_batch(items_tuples, "E_I", max_workers=0)
        with pytest.raises(TypeError, match=r"items\[0\]"):
            dm.compute_interface_confidence_batch(["not_a_complex"], "E_I")  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 4. Data-Driven Unbalanced ICC(1) & Seed-vs-Sample Variance Decomposition
# ---------------------------------------------------------------------------
class TestIccVarianceDecomposition:
    def test_unbalanced_variance_components_sampling_vs_seed_dominated(self) -> None:
        # Unbalanced groups (5, 3, 4) where within-seed spread dominates (seed means nearly identical)
        sampling_dom = [
            [0.52, 0.61, 0.68, 0.55, 0.64],
            [0.54, 0.66, 0.59],
            [0.53, 0.67, 0.60, 0.62],
        ]
        vc_samp = dm.compute_variance_components(sampling_dom)
        # Check exact Bliese k0 = (12 - (25+9+16)/12) / 2 = (12 - 50/12)/2 = 3.9167
        assert vc_samp.k0 == pytest.approx((12.0 - 50.0 / 12.0) / 2.0, abs=1e-4)
        assert vc_samp.icc1 < 0.25
        assert vc_samp.variance_owner == "sampling_dominated"
        assert vc_samp.recommended_action == "add_samples_per_seed"
        assert vc_samp.icc1_ci_low <= vc_samp.icc1_raw <= vc_samp.icc1_ci_high
        assert vc_samp.reliability_certificate is not None

        # Seed-dominated groups (distinct basins per seed)
        seed_dom = [
            [0.20, 0.22, 0.21, 0.19],
            [0.55, 0.56, 0.54, 0.57],
            [0.82, 0.84, 0.83, 0.81],
        ]
        vc_seed = dm.compute_variance_components(seed_dom)
        assert vc_seed.icc1 > 0.90
        assert vc_seed.koo_li_tier == "excellent"
        assert vc_seed.variance_owner == "seed_dominated"
        assert vc_seed.recommended_action == "add_seeds"
        assert vc_seed.recommended_draws_for_target_reliability == 1

        # Validation guards
        with pytest.raises(ValueError, match=">= 2"):
            dm.compute_variance_components([[0.5, 0.6]])
        with pytest.raises(ValueError, match="finite"):
            dm.compute_variance_components([[0.5, float("nan")], [0.6, 0.7]])
        with pytest.raises(TypeError, match="bool"):
            dm.compute_variance_components([[True, 0.6], [0.5, 0.7]])  # type: ignore[list-item]

    def test_analyze_ensemble_variance_nested_seeds_and_convergence(self) -> None:
        # Nested {design_id: {seed_id: [draws...]}} simulating 3 Boltz-2 seeds x 4 diffusion samples
        cohort = {
            "d_strong": {
                "1": [0.71, 0.74, 0.66, 0.73],
                "2": [0.69, 0.75, 0.72, 0.67],
                "3": [0.70, 0.73, 0.68, 0.74],
            },
            "d_weak": {
                "1": [0.35, 0.42, 0.39, 0.44],
                "2": [0.37, 0.41, 0.43, 0.38],
                "3": [0.36, 0.43, 0.40, 0.39],
            },
        }
        sec = {
            "d_strong": {"epitope_recall": [0.80] * 12},
            "d_weak": {"epitope_recall": [0.30] * 12},
        }
        rep = dm.analyze_ensemble_variance(
            cohort,
            primary_floor=0.65,
            secondary_draws=sec,
            secondary_floors={"epitope_recall": 0.50},
            target_reliability=0.90,
        )
        assert rep.n_designs == 2
        assert rep.n_samples_total == 24
        # Within-seed sampling dominates each design (seed ICC < 0.25) -> add_samples_per_seed!
        assert rep.mean_seed_icc1 is not None and rep.mean_seed_icc1 < 0.25
        assert rep.sampling_recommendation == "add_samples_per_seed"
        # Meanwhile between-design cohort single_draw_icc is HIGH (d_strong ~0.71 vs d_weak ~0.40)
        assert rep.cohort_single_draw_icc is not None and rep.cohort_single_draw_icc > 0.85
        assert rep.reliability_certificate is not None
        assert rep.designs[0].design_id == "d_strong"
        assert rep.designs[0].convergence_rate == pytest.approx(1.0)
        assert rep.designs[1].convergence_rate == pytest.approx(0.0)
        assert "Ensemble ICC" in rep.to_markdown()
        assert rep.to_dict()["variance_split"]["sampling_recommendation"] == "add_samples_per_seed"


# ---------------------------------------------------------------------------
# 5. Two-Stage Confirmation Subset Selection, Manifest & Subset Co-Folding
# ---------------------------------------------------------------------------
class TestTwoStageSubsetConfirmation:
    def test_select_confirmation_subset_modes_and_manifest(self, tmp_path: Path) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        chains = {"E": ptc.sequence("E"), "I": ptc.sequence("I")}
        cands = [
            dm.SubsetCandidateSpec(
                "d_top", chains, "E_I", stage1_draws=(0.76,), stage1_seeds=(42,), target_id="t1"
            ),
            dm.SubsetCandidateSpec(
                "d_mid", chains, "E_I", stage1_draws=(0.64,), stage1_seeds=(42,), target_id="t1"
            ),
            dm.SubsetCandidateSpec(
                "d_fluke", chains, "E_I", stage1_draws=(0.74,), stage1_seeds=(42,), target_id="t2"
            ),
            dm.SubsetCandidateSpec(
                "d_low", chains, "E_I", stage1_draws=(0.30,), stage1_seeds=(42,), target_id="t2"
            ),
        ]

        # 1. provisional_and_borderline selects d_top, d_fluke, d_mid (skips d_low!)
        plan_auto = dm.select_confirmation_subset(
            cands,
            target_threshold=0.70,
            sigma_w=0.06,
            stage2_total_draws=5,
            selection_mode="provisional_and_borderline",
            max_per_target=1,
            base_seed=42,  # verify seed 42 is NOT re-allocated!
        )
        sel_ids = [s.candidate_id for s in plan_auto.selected]
        assert sel_ids == ["d_top", "d_fluke"]
        assert "d_low" in plan_auto.skipped_ids
        assert plan_auto.compute_saved_pct == pytest.approx(50.0)
        for item in plan_auto.selected:
            assert 42 not in item.stage2_seeds
            assert len(item.stage2_seeds) == 4  # 5 total - 1 stage1

        # 2. explicit_subset folds ONLY explicitly chosen IDs (e.g. prep-ortho chosen subset!)
        plan_exp = dm.select_confirmation_subset(
            cands,
            target_threshold=0.70,
            sigma_w=0.06,
            stage2_total_draws=4,
            selection_mode="explicit_subset",
            include_ids=["d_mid"],
        )
        assert [s.candidate_id for s in plan_exp.selected] == ["d_mid"]
        assert len(plan_exp.skipped_ids) == 3

        # Write portable JSON manifest and verify schema
        mpath = plan_exp.write_manifest(tmp_path / "subset_manifest.json")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == "demotic.subset_confirmation_manifest.v1"
        assert manifest["selected_ids"] == ["d_mid"]
        assert len(manifest["jobs"]) == 1
        assert manifest["jobs"][0]["additional_draws_needed"] == 3

        # Fail loud on unknown include_ids
        with pytest.raises(ValueError, match="not found"):
            dm.select_confirmation_subset(
                cands,
                target_threshold=0.70,
                sigma_w=0.06,
                selection_mode="explicit_subset",
                include_ids=["nonexistent_id"],
            )

    def test_run_two_stage_confirmation_folds_only_subset_and_detects_regression(self) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        n = ptc.n_residues
        chains = {"E": ptc.sequence("E"), "I": ptc.sequence("I")}

        cands = [
            dm.SubsetCandidateSpec(
                "true_hit", chains, "E_I", stage1_draws=(0.79,), stage1_seeds=(1,)
            ),
            dm.SubsetCandidateSpec(
                "fluke_hit", chains, "E_I", stage1_draws=(0.74,), stage1_seeds=(1,)
            ),
            dm.SubsetCandidateSpec(
                "clear_fail", chains, "E_I", stage1_draws=(0.20,), stage1_seeds=(1,)
            ),
        ]
        plan = dm.select_confirmation_subset(
            cands,
            target_threshold=0.70,
            sigma_w=0.05,
            stage2_total_draws=4,
            selection_mode="provisional_and_borderline",
        )
        assert [s.candidate_id for s in plan.selected] == ["true_hit", "fluke_hit"]

        folded_names: list[str] = []

        def _mock_fold(
            ch_map: dict[str, str], name: str, seed: int, device: object
        ) -> dm.PredictedComplex:
            folded_names.append(name)
            # Low PAE (~1.0 A) -> high ipSAE (> 0.85) for true_hit; high PAE (~9.0 A) -> low ipSAE for fluke_hit
            if name.startswith("true_hit"):
                pae = np.full((n, n), 1.2 + 0.05 * (seed % 3), dtype=np.float64)
            else:
                pae = np.full((n, n), 8.5 + 0.1 * (seed % 3), dtype=np.float64)
            plddt = np.full(n, 0.92, dtype=np.float64)
            return dm.PredictedComplex(pose=ptc, pae=pae, plddt=plddt, source="boltz")

        backend = dm.CallablePredictorBackend(
            name="test_boltz",
            family="boltz",
            complex_fn=_mock_fold,
        )
        # Supply 1 existing Stage-2 draw for true_hit to verify resumable skipping!
        res = dm.run_two_stage_confirmation(
            plan,
            backend=backend,
            score_metric="ipsae_min",
            existing_stage2_draws={"true_hit": [0.86]},
            max_workers=2,
            device="cpu",
        )
        # clear_fail was NEVER folded; true_hit folded 2 new (+1 reused = 3); fluke_hit folded 3 new
        assert all(not nm.startswith("clear_fail") for nm in folded_names)
        assert res.n_newly_folded_draws == 5
        assert res.n_reused_draws == 1
        assert "true_hit" in res.confirmed_ids
        assert "fluke_hit" in res.regressed_ids
        assert res.subset_variance is not None
        assert res.subset_variance.cohort_single_draw_icc is not None
        assert "Two-Stage Confirmation" in res.to_markdown()
        assert res.to_dict()["n_newly_folded_draws"] == 5


# ---------------------------------------------------------------------------
# 6. 70 MCP Tools, CLI & Version Synchronization
# ---------------------------------------------------------------------------
class TestV012MCPAndCLI:
    def test_mcp_70_tools_and_all_new_handlers(self, tmp_path: Path) -> None:
        assert dm.__version__ >= "0.12.0"

        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        valid_tools = set(tb.tool_names)
        assert len(valid_tools) >= 70
        for expected in (
            "discover_epitopes",
            "plan_design_campaign",
            "optimize_draw_schedule",
            "check_site_clearance",
            "analyze_icc_variance",
            "plan_confirmation_subset",
        ):
            assert expected in valid_tools

        load_r = tb.call("load_pose", {"path": str(PTC_PDB), "pose_id": "ptc", "device": "cpu"})
        assert load_r.ok

        r_disc = tb.call(
            "discover_epitopes",
            {
                "pose_id": "ptc",
                "target_chains": ["E"],
                "patch_size": 6,
                "top_k": 2,
                "n_directions": 24,
            },
        )
        assert r_disc.ok
        assert len(r_disc.data["epitopes"]) >= 1
        assert set(r_disc.next_suggested_tools).issubset(valid_tools)

        r_plan = tb.call(
            "plan_design_campaign",
            {"pose_id": "ptc", "target_chains": ["E"], "n_designs": 48, "modality": "miniprotein"},
        )
        assert r_plan.ok
        assert r_plan.data["launch_approved"] is True
        assert set(r_plan.next_suggested_tools).issubset(valid_tools)

        r_sched = tb.call(
            "optimize_draw_schedule",
            {"n_designs": 136, "sigma_w": 0.063, "threshold": 0.70, "margin": 0.026},
        )
        assert r_sched.ok
        assert r_sched.data["chosen"]["expected_recall"] >= 0.95
        assert set(r_sched.next_suggested_tools).issubset(valid_tools)

        r_clear = tb.call(
            "check_site_clearance",
            {
                "pose_id": "ptc",
                "target_chains": ["E"],
                "binder_chains": ["I"],
                "forbidden_residues": ["E:195"],
                "geometry_source": "crystal",
            },
        )
        assert r_clear.ok
        assert r_clear.data["physically_impossible"] is False
        assert set(r_clear.next_suggested_tools).issubset(valid_tools)

        r_icc = tb.call(
            "analyze_icc_variance",
            {
                "cohort": {
                    "d1": {"1": [0.70, 0.74, 0.68], "2": [0.71, 0.69, 0.73]},
                    "d2": {"1": [0.40, 0.44, 0.38], "2": [0.41, 0.39, 0.43]},
                },
                "primary_floor": 0.65,
            },
        )
        assert r_icc.ok
        assert r_icc.data["variance_split"]["sampling_recommendation"] == "add_samples_per_seed"
        assert set(r_icc.next_suggested_tools).issubset(valid_tools)

        manifest_p = tmp_path / "mcp_subset.json"
        r_sub = tb.call(
            "plan_confirmation_subset",
            {
                "candidates": [
                    {
                        "candidate_id": "c1",
                        "chains": {"A": "ACDE", "B": "FGHI"},
                        "interface": "A_B",
                        "stage1_draws": [0.75],
                    },
                    {
                        "candidate_id": "c2",
                        "chains": {"A": "ACDE", "B": "KLMN"},
                        "interface": "A_B",
                        "stage1_draws": [0.25],
                    },
                ],
                "target_threshold": 0.70,
                "sigma_w": 0.05,
                "stage2_total_draws": 5,
                "selection_mode": "explicit_subset",
                "include_ids": ["c1"],
                "manifest_output_path": str(manifest_p),
            },
        )
        assert r_sub.ok
        assert r_sub.data["selected_ids"] == ["c1"]
        assert manifest_p.is_file()
        assert set(r_sub.next_suggested_tools).issubset(valid_tools)

    def test_cli_v012_commands_emit_valid_json(self, tmp_path: Path) -> None:
        runner = CliRunner()

        res_disc = runner.invoke(
            app,
            [
                "discover-epitopes",
                str(PTC_PDB),
                "--target-chains",
                "E",
                "--patch-size",
                "6",
                "--top-k",
                "2",
                "--json",
            ],
        )
        assert res_disc.exit_code == 0, res_disc.output
        assert len(json.loads(res_disc.output)["epitopes"]) >= 1

        res_plan = runner.invoke(
            app,
            [
                "plan-campaign",
                str(PTC_PDB),
                "--n-designs",
                "32",
                "--modality",
                "miniprotein",
                "--json",
            ],
        )
        assert res_plan.exit_code == 0, res_plan.output
        assert json.loads(res_plan.output)["recommended_binder_length_range"] == [50, 64]

        res_clr = runner.invoke(
            app,
            [
                "site-clearance",
                str(PTC_PDB),
                "--target-chains",
                "E",
                "--binder-chains",
                "I",
                "--forbidden",
                "E:195",
                "--geometry-source",
                "crystal",
                "--json",
            ],
        )
        assert res_clr.exit_code == 0, res_clr.output
        assert json.loads(res_clr.output)["physically_impossible"] is False

        cohort_file = tmp_path / "cohort.json"
        cohort_file.write_text(
            json.dumps(
                {
                    "d1": {"1": [0.70, 0.74, 0.68], "2": [0.71, 0.69, 0.73]},
                    "d2": {"1": [0.40, 0.44, 0.38], "2": [0.41, 0.39, 0.43]},
                }
            ),
            encoding="utf-8",
        )
        res_icc = runner.invoke(
            app, ["icc-variance", str(cohort_file), "--floor", "0.65", "--json"]
        )
        assert res_icc.exit_code == 0, res_icc.output
        assert (
            json.loads(res_icc.output)["variance_split"]["sampling_recommendation"]
            == "add_samples_per_seed"
        )

        cands_file = tmp_path / "cands.json"
        cands_file.write_text(
            json.dumps(
                [
                    {
                        "candidate_id": "c1",
                        "chains": {"A": "ACDE", "B": "FGHI"},
                        "interface": "A_B",
                        "stage1_draws": [0.75],
                    },
                    {
                        "candidate_id": "c2",
                        "chains": {"A": "ACDE", "B": "KLMN"},
                        "interface": "A_B",
                        "stage1_draws": [0.25],
                    },
                ]
            ),
            encoding="utf-8",
        )
        out_manifest = tmp_path / "cli_manifest.json"
        res_sub = runner.invoke(
            app,
            [
                "confirm-subset",
                str(cands_file),
                "--threshold",
                "0.70",
                "--sigma-w",
                "0.05",
                "--mode",
                "explicit_subset",
                "--include",
                "c1",
                "--manifest-out",
                str(out_manifest),
                "--json",
            ],
        )
        assert res_sub.exit_code == 0, res_sub.output
        assert json.loads(res_sub.output)["selected_ids"] == ["c1"]
        assert out_manifest.is_file()


# ---------------------------------------------------------------------------
# 7. Native Chai-1 PAE/pLDDT Adapter, CIF B-Factor Fallback & Python API Script
# ---------------------------------------------------------------------------
class TestChaiFullConfidenceSupport:
    def test_load_chai_complex_with_saved_pae_plddt_and_bfactor_fallback(
        self, tmp_path: Path
    ) -> None:
        ptc = dm.Pose.from_file(PTC_PDB, device="cpu")
        n = ptc.n_residues
        chai_dir = tmp_path / "chai_run"
        chai_dir.mkdir()

        # Save a Chai-style mmCIF with pLDDT encoded in B-factors (0..100)
        arr = ptc.to_atom_array()
        arr.set_annotation("b_factor", np.full(len(arr), 88.5, dtype=np.float32))
        cif_path = chai_dir / "pred.model_idx_0.cif"
        dm.write_atom_array(arr, cif_path)

        # Save standard Chai CLI scores.model_idx_0.npz (no PAE/pLDDT inside!)
        np.savez_compressed(
            chai_dir / "scores.model_idx_0.npz",
            ptm=np.array([0.84], dtype=np.float32),
            iptm=np.array([0.79], dtype=np.float32),
            aggregate_score=np.array([0.81], dtype=np.float32),
            per_chain_pair_iptm=np.array([[[0.85, 0.79], [0.78, 0.88]]], dtype=np.float32),
        )

        # 1. Without companion pae/plddt files: extracts pLDDT from CIF B-factors automatically!
        pc_bf = dm.Pose.from_chai(chai_dir, device="cpu")
        assert pc_bf.source == "chai"
        assert pc_bf.ptm == pytest.approx(0.84, abs=1e-4)
        assert pc_bf.iptm == pytest.approx(0.79, abs=1e-4)
        assert pc_bf.confidence_score == pytest.approx(0.81, abs=1e-4)
        assert pc_bf.chain_pair_iptm["E_I"] == pytest.approx(0.79, abs=1e-4)
        assert pc_bf.pae is None
        assert pc_bf.plddt is not None and pc_bf.plddt.shape == (n,)
        assert pc_bf.mean_plddt == pytest.approx(88.5, abs=0.5)
        assert pc_bf.metadata.get("plddt_source") == "cif_b_factor"

        # 2. Persist full PAE + pLDDT via ChaiBackend.save_candidates_confidence
        class _DummyCandidates:
            pae = np.full((1, n, n), 1.8, dtype=np.float32)
            plddt = np.full((1, n), 0.93, dtype=np.float32)  # [0,1] auto-normalized to 93.0

        written = dm.ChaiBackend.save_candidates_confidence(_DummyCandidates(), chai_dir)
        assert len(written) == 2

        pc_full = dm.load_chai_complex(chai_dir, device="cpu")
        assert pc_full.pae is not None and pc_full.pae.shape == (n, n)
        assert pc_full.plddt is not None and pc_full.mean_plddt == pytest.approx(93.0, abs=1e-2)

        # Exact Dunbrack ipSAE v4 works directly on Chai PredictedComplex!
        conf = dm.compute_interface_confidence(pc_full, interface="E_I")
        assert conf.ipsae_min > 0.60 and conf.ipsae_max > 0.85 and conf.pdockq2 > 0.75

        # DirectoryPredictorBackend(source_format="chai", family="chai") plugs directly into cross_family_verify!
        chai_dir_backend = dm.DirectoryPredictorBackend(
            chai_dir, source_format="chai", family="chai"
        )
        assert chai_dir_backend.family == "chai"
        pc_via_dir = chai_dir_backend.predict_complex(
            {"E": ptc.sequence("E"), "I": ptc.sequence("I")}, device="cpu"
        )
        assert pc_via_dir.source == "chai" and pc_via_dir.pae is not None

        # AgentToolbox load_pose(chai_dir=...) works cleanly
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        r_load = tb.call(
            "load_pose", {"chai_dir": str(chai_dir), "pose_id": "chai_ptc", "device": "cpu"}
        )
        assert r_load.ok and r_load.pose_id == "chai_ptc"

        # Python API fold script compiles cleanly & forwards seed + saves pae/plddt
        script = dm.ChaiBackend.build_python_fold_script(
            tmp_path / "in.fasta", chai_dir, seed=123, num_trunk_recycles=3
        )
        compile(script, "<chai_fold_script>", "exec")
        assert (
            "run_inference" in script
            and "pae.model_idx_" in script
            and "plddt.model_idx_" in script
        )
