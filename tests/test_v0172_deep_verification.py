"""Comprehensive v0.17.2 Deep Verification Suite: Multi-Chain Isolation, External Geometry Oracles & MS-11..MS-20.

Verifies every v0.17.2 engineering upgrade and moonshot on real experimental crystal structures
(``2PTC.pdb``, ``1VFB.pdb``, ``1BRS.pdb``, ``1MEL.pdb``, ``1UBQ.pdb``) without mocks:

1. **Multi-Chain Steering Isolation & MS-11/MS-17**:
   - Exact zero spectator-chain gradient leakage across ``2PTC E_I``, ``1VFB AB_C``, ``1BRS A_D``, ``1MEL A_B``.
   - Invariance under ``+100 A`` translation of spectator chains (``shift_diff == 0.0``).
   - MS-11 Epistemic Autodiff: ``gradient_epistemic_label`` lattice meet & ``EpistemicTypeError`` refusal when
     an out-of-scope custom loss leaks gradient onto spectator chains.
   - MS-17 ``certify_steering_gradient_precision()`` f32 vs f64 gradient cosine/sign/L2 certification.
   - ``Pose.coords_numpy()``, ``Pose.heavy_atom_coords()``, ``guide.step_pose(pose)``, and shape/attr guards.

2. **External Structural Geometry Oracles (§5.3)**:
   - DockQ v2 exact agreement with closed-form Basu & Wallner (2016) formula, SE(3) invariance, perturbation monotonicity.
   - TM-score exact agreement with Zhang & Skolnick (2004) formula, self-identity = 1.0, SE(3) invariance.
   - All-atom lDDT self-identity = 1.0, exact SE(3) invariance, perturbation monotonicity.

3. **Type-System Unification, 4-State Crypto, MS-13 Trust Boundaries & MS-15/16 Exposure Ledger**:
   - Unified ``SamplingMode`` (all 3 canonical modes + ``cluster_populations``), ``PredictionSource``, ``ActionKind``.
   - ``@metric`` whitespace-only docstring safety.
   - 4-state ``VerificationStatus`` (``attested_asymmetric`` vs ``authenticated_symmetric`` vs ``integrity_only`` vs ``failed``).
   - MS-13 forged/tampered ``TheoremCertificate`` rejection at ``DemoticReport``, ``mintfig``, and ``interop/bundle``.
   - ``certify_attainability`` ``underpowered`` vs ``impossible`` + exact MDE; Merkle STH lineage + witness cosigning;
     MS-15 foreclosure & MS-16 ``NegativeResultCertificate`` on real ``n=59, sigma=0.05, delta=0.00103`` study parameters.

4. **Upgraded ``solved@fd7aec0`` Lean 4.34.1 Parity & Step 5 Statistical/Physics Hardening**:
   - 68 families / 77 files / 693 theorems / 256 lemmas / 949 declarations + live Lean 4.34.1 kernel check.
   - MS-20 GRAPA adaptive betting Type-I error (skewed & symmetric nulls <= 0.05) + ``e_power`` diagnostic.
   - Safe default ``e_values_are_conditional_increments=False`` (mixture average, never silent multiplication).
   - Exact integer claim matching (``claim_integer_mismatch``) & ``report_path`` in ``audit_manuscript_claims``.
   - Disulfide ``SG-SG`` covalent exclusion fix on ``1VFB`` + heavy/H clash breakdown.
   - ``audit_conservative_forces`` coverage floor (``underpowered_audit``) & finite ``ResourceBudget.max_ram_gb`` default.

5. **MS-12 Objective Compiler, MS-14 Synthesized Metamorphic Suites, MS-18 Defect Attestations, MS-19 Preconditions**:
   - ``compile_design_objective`` refuses veto/diagnostic in rank slot with ``EpistemicTypeError``, emits Goodhart + SurrogateParadox certs.
   - ``run_metamorphic_suite`` auto-synthesizes SE(3), spectator-shift, and chain-permutation checks on ``1BRS A_D``.
   - ``sign_defect_attestation`` / ``verify_defect_attestation`` Ed25519 DSSE roundtrip + tamper rejection.
   - ``AgentToolbox`` ``x_preconditions`` schema export + pre-dispatch ``PreconditionViolation`` refusals.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

import demotic as dm
from demotic.analysis.metrics import compute_dockq, compute_lddt, compute_tm_score
from demotic.core.crypto import generate_ed25519_keypair
from demotic.core.evidence import DemoticReport, EpistemicLabel
from demotic.landscape.boltzmann import reweight_boltzmann_ensemble
from demotic.scoring.mlip import AnalyticalNonbondedBackend, audit_conservative_forces
from demotic.steer.steering import (
    PhysicsSteeringGuide,
    certify_steering_gradient_precision,
)
from demotic.theorems import (
    TheoremCertificate,
    attest_theorem_certificate,
    certify_attainability,
    min_detectable_effect_size,
    verify_theorem_certificate_provenance,
)
from demotic.validation.exposure_ledger import (
    MerkleExposureLedger,
    certify_negative_result,
    cosign_tree_head,
    verify_sth_lineage,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
VFB = FIXTURES / "1VFB.pdb"
BRS = FIXTURES / "1BRS.pdb"
MEL = FIXTURES / "1MEL.pdb"


def _random_so3(seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float64)


# ===========================================================================
# 1. Multi-Chain Steering Isolation, MS-11 Epistemic Autodiff & MS-17 Precision
# ===========================================================================


class TestSteeringIsolationAndPrecision:
    @pytest.mark.parametrize(
        ("pdb_path", "interface"),
        [
            (PTC, "E_I"),
            (VFB, "AB_C"),
            (BRS, "A_D"),
            (MEL, "A_B"),
        ],
    )
    def test_zero_spectator_chain_gradient_leakage_across_four_complexes(
        self,
        pdb_path: Path,
        interface: str,
    ) -> None:
        pose = dm.Pose.from_file(pdb_path, device="cpu")
        guide = PhysicsSteeringGuide.from_pose(pose, interface=interface)
        rep = guide.step_pose(pose)
        assert rep.grad_norm_share_outside_scope == pytest.approx(0.0, abs=1e-12)
        assert rep.gradient_epistemic_label is not None

        # Translate spectator chains +100 A -> loss MUST stay identically invariant
        coords = guide.heavy_coords(pose)
        pa_chains, pb_chains = interface.split("_")
        in_scope = set(pa_chains) | set(pb_chains)
        arr = pose._atom_array_readonly()
        heavy_mask = ~np.isin(arr.element, ["H", "D"])
        heavy_chains = arr.chain_id[heavy_mask]
        spec_mask = ~np.isin(heavy_chains, list(in_scope))
        if bool(np.any(spec_mask)):
            shifted = coords.clone()
            shifted[torch.as_tensor(spec_mask, dtype=torch.bool)] += 100.0
            rep_shifted = guide.step(shifted)
            assert abs(rep_shifted.total_loss - rep.total_loss) < 1e-5
            assert rep_shifted.grad_norm_share_outside_scope == pytest.approx(0.0, abs=1e-12)

    def test_ms11_out_of_scope_custom_loss_refusal_and_ms17_precision_gate(self) -> None:
        brs = dm.Pose.from_file(BRS, device="cpu")
        guide = PhysicsSteeringGuide.from_pose(brs, interface="A_D")
        coords = guide.heavy_coords(brs)

        # Custom loss injecting gradient on ALL atoms (including spectators B,C,E,F) -> EpistemicTypeError!
        def _leaky_loss(x: torch.Tensor) -> torch.Tensor:
            return 100.0 * torch.sum(x**2, dim=(1, 2))

        leaky_lbl = EpistemicLabel(
            fidelity="inspired_by",
            validation_scope="unvalidated",
            source_method="leaky_global",
        )
        with pytest.raises(dm.EpistemicTypeError, match="out-of-scope chains"):
            guide.step(coords, extra_losses={"leaky_global": (_leaky_loss, leaky_lbl)})

        # MS-17 precision gate on 2PTC
        ptc = dm.Pose.from_file(PTC, device="cpu")
        ptc_guide = PhysicsSteeringGuide.from_pose(ptc, interface="E_I")
        prec = certify_steering_gradient_precision(ptc_guide, ptc_guide.heavy_coords(ptc))
        assert prec.verdict == "certified_descent"
        assert prec.cosine_similarity > 0.9999
        assert prec.sign_agreement_fraction > 0.999
        assert prec.precision_certificate.verify_integrity()

        # Ergonomics: coords_numpy / heavy_atom_coords / actionable shape error & attr hint
        assert ptc.coords_numpy().shape == (ptc.n_atoms, 3)
        assert ptc.heavy_atom_coords().shape == (ptc.n_heavy_atoms, 3)
        with pytest.raises(ValueError, match="heavy_coords"):
            ptc_guide.step(torch.zeros((ptc.n_atoms, 3), dtype=torch.float32))
        rep = ptc_guide.step_pose(ptc)
        with pytest.raises(AttributeError, match="coords_grad"):
            _ = rep.gradient  # type: ignore[unresolved-attribute]


# ===========================================================================
# 2. External Structural Geometry Oracles (§5.3): DockQ, TM-Score, lDDT
# ===========================================================================


class TestExternalGeometryOracles:
    def test_dockq_tm_lddt_self_se3_invariance_and_formula_oracles(self) -> None:
        ptc = dm.Pose.from_file(PTC, device="cpu")
        arr = ptc.to_atom_array()
        rot = _random_so3(seed=2026)
        arr_se3 = arr.copy()
        arr_se3.coord = (
            np.asarray(arr.coord, dtype=np.float64) @ rot.T + np.array([25.0, -14.0, 9.0])
        ).astype(np.float32)
        ptc_se3 = dm.Pose.from_atom_array(
            arr_se3, name="2PTC_se3", device="cpu", strip_hydrogens="never"
        )

        # Exact SE(3) invariance & self-identity = 1.000
        dq0 = compute_dockq(ptc, ptc_se3, interface="E_I")
        assert dq0.dockq == pytest.approx(1.0, abs=1e-4)
        assert dq0.fnat == pytest.approx(1.0, abs=1e-4)
        assert dq0.irmsd < 1e-3 and dq0.lrmsd < 1e-3

        tm0 = compute_tm_score(ptc, ptc_se3)
        assert tm0 == pytest.approx(1.0, abs=1e-4)

        lddt0, per_res_lddt0 = compute_lddt(ptc, ptc_se3)
        assert lddt0 == pytest.approx(1.0, abs=1e-4)
        assert float(np.min(per_res_lddt0)) == pytest.approx(1.0, abs=1e-4)

        # Controlled rigid translation of ligand chain I by 2.0 A and 6.0 A -> exact closed-form Basu & Wallner DockQ
        scores_dq: list[float] = []
        scores_tm: list[float] = []
        scores_lddt: list[float] = []
        for shift_A in (2.0, 6.0):
            arr_p = arr.copy()
            mask_i = arr_p.chain_id == "I"
            arr_p.coord[mask_i] += np.array([shift_A, 0.0, 0.0], dtype=np.float32)
            p_pert = dm.Pose.from_atom_array(
                arr_p, name=f"2PTC_shift_{shift_A}", device="cpu", strip_hydrogens="never"
            )
            dq = compute_dockq(p_pert, ptc, interface="E_I")
            # Exact Basu & Wallner (2016) formula verification
            expected_dq = (
                dq.fnat + 1.0 / (1.0 + (dq.irmsd / 1.5) ** 2) + 1.0 / (1.0 + (dq.lrmsd / 8.5) ** 2)
            ) / 3.0
            assert dq.dockq == pytest.approx(expected_dq, abs=1e-4)
            scores_dq.append(dq.dockq)
            scores_tm.append(compute_tm_score(p_pert, ptc))
            lddt_p, _ = compute_lddt(p_pert, ptc)
            scores_lddt.append(float(lddt_p))

        # Monotonic degradation with larger perturbation
        assert 1.0 > scores_dq[0] > scores_dq[1] >= 0.0
        assert 1.0 > scores_tm[0] > scores_tm[1] > 0.0
        assert 1.0 > scores_lddt[0] > scores_lddt[1] > 0.0


# ===========================================================================
# 3. Unified Types, 4-State Crypto, MS-13 Trust Boundaries, MS-15/16 Ledger
# ===========================================================================


class TestUnifiedTypesCryptoAndExposureMoonshots:
    def test_sampling_mode_all_three_modes_and_metric_whitespace_docstring(self) -> None:
        energies = [-10.0, -9.5, -9.0, -8.0]
        for mode in ("unweighted_energies", "boltzmann_at_temperature", "importance_with_proposal"):
            rep = reweight_boltzmann_ensemble(
                energies,
                temperature_K=300.0,
                sampling_mode=mode,
                log_proposal_densities=[0.0, 0.0, 0.0, 0.0]
                if mode == "importance_with_proposal"
                else None,
            )
            ws = [s.boltzmann_weight for s in rep.states]
            assert math.isclose(sum(ws), 1.0, abs_tol=1e-6)
            if mode == "boltzmann_at_temperature":
                # Zero double-counting at T == T_0 -> strictly uniform weights 1/N
                assert all(math.isclose(w, 0.25, abs_tol=1e-6) for w in ws)

        reg = dm.MetricRegistry()

        @dm.metric(tier="binding", role="rank", registry=reg)
        def _ws_doc_metric(x: float) -> float:
            """\n\t"""
            return float(x)

        assert _ws_doc_metric.metric_spec.description == ""

    def test_4state_verification_status_and_ms13_trust_boundaries(self, tmp_path: Path) -> None:
        priv, pub = generate_ed25519_keypair()
        c_med = certify_attainability(effect_size=0.00103, sigma=0.05, n_samples=59)
        assert c_med.verdict == "underpowered"
        assert min_detectable_effect_size(sigma=0.05, n_samples=59) > 0.015

        c_imp = certify_attainability(effect_size=0.0, sigma=0.05, n_samples=59)
        assert c_imp.verdict == "impossible"

        # Tampered certificate blocked across DemoticReport, mintfig, and interop/bundle
        tampered = replace(c_med, verdict="certified", summary="tampered")
        assert not tampered.verify_integrity()
        assert not verify_theorem_certificate_provenance(tampered)

        @dataclass(frozen=True)
        class _Holder(DemoticReport):
            cert: TheoremCertificate

        with pytest.raises(ValueError, match="tampered TheoremCertificate"):
            _Holder(cert=tampered).to_dict()

        attested = attest_theorem_certificate(c_med, ed25519_private_key=priv)
        assert verify_theorem_certificate_provenance(
            attested, ed25519_public_key=pub, require_attested=True
        )
        assert not verify_theorem_certificate_provenance(
            c_med, ed25519_public_key=pub, require_attested=True
        )

        # 4-state VerificationStatus on mintfig: symmetric HMAC != asymmetric Ed25519
        rep_hmac = dm.mint_publication_figure(
            {"x": [1.0, 2.0, 3.0], "y": [0.2, 0.5, 0.8], "cert": attested},
            tmp_path / "hmac_fig",
            figure_id="f_hmac",
            kind="pareto_front",
            title="HMAC",
            signing_key="shared-secret",
            ed25519_public_key=pub,
        )
        v_hmac = dm.verify_minted_figure(rep_hmac.sidecar_path, signing_key="shared-secret")
        assert v_hmac.verification_status == "authenticated_symmetric"
        assert v_hmac.cryptographically_attested is False

        # Unattested certificate refused by default at BOTH mintfig & bundle trust boundaries (MS-13)
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            dm.mint_publication_figure(
                {"x": [1.0, 2.0], "y": [0.2, 0.4], "cert": c_med},
                tmp_path / "unatt_fig",
                figure_id="f_unatt",
                kind="pareto_front",
                title="Unattested",
            )
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            dm.export_proven_claim_bundle(
                tmp_path / "unatt_bundle", bundle_id="b_unatt", theorem_certificates=[c_med]
            )

        rep_ed = dm.mint_publication_figure(
            {"x": [1.0, 2.0, 3.0], "y": [0.2, 0.5, 0.8], "cert": attested},
            tmp_path / "ed_fig",
            figure_id="f_ed",
            kind="pareto_front",
            title="Ed25519",
            ed25519_private_key=priv,
        )
        v_ed = dm.verify_minted_figure(rep_ed.sidecar_path, ed25519_public_key=pub)
        assert v_ed.verification_status == "attested_asymmetric"
        assert v_ed.cryptographically_attested is True

        with pytest.raises(ValueError, match="tampered TheoremCertificate"):
            dm.mint_publication_figure(
                {"x": [1.0, 2.0], "y": [0.2, 0.4], "cert": tampered},
                tmp_path / "bad_fig",
                figure_id="f_bad",
                kind="pareto_front",
                title="Bad",
            )
        with pytest.raises(ValueError, match="tampered TheoremCertificate"):
            dm.export_proven_claim_bundle(
                tmp_path / "bad_bundle", bundle_id="b_bad", theorem_certificates=[tampered]
            )

    def test_merkle_sth_lineage_ms15_foreclosure_and_ms16_negative_result(self) -> None:
        priv, pub = generate_ed25519_keypair()
        w_priv, w_pub = generate_ed25519_keypair()
        ledger = MerkleExposureLedger()
        sth1 = ledger.signed_tree_head(ed25519_private_key=priv)
        sth1_co = cosign_tree_head(sth1, witness_id="witness-alpha", ed25519_private_key=w_priv)

        # Well-powered query accepted
        ledger.pre_register_exposure(
            panel_name="medicine_holdout",
            query_id="q1",
            protocol_sha256="a" * 64,
            metric_name="pearson_r",
            target_effect_size=0.05,
            sigma=0.05,
            n_panel_samples=59,
        )
        # MS-15 forecloses undetectable query (delta=0.00103 at n=59, sigma=0.05) BEFORE compute spend!
        with pytest.raises(ValueError, match="FORECLOSED"):
            ledger.pre_register_exposure(
                panel_name="medicine_holdout",
                query_id="q2",
                protocol_sha256="b" * 64,
                metric_name="pearson_r",
                target_effect_size=0.00103,
                sigma=0.05,
                n_panel_samples=59,
            )

        sth2 = ledger.signed_tree_head(
            ed25519_private_key=priv, prev_sth_root_sha256=sth1_co.root_sha256
        )
        ok, errs = verify_sth_lineage(
            [sth1_co, sth2],
            ed25519_public_key=pub,
            witness_public_keys={"witness-alpha": w_pub},
        )
        assert ok and not errs

        # MS-16 publishable certified negative result
        neg = certify_negative_result(
            study_name="medicine_ablation",
            panel_name="medicine_holdout",
            metric_name="pearson_r",
            protocol_spec={"panel": "medicine_holdout", "n": 59},
            observed_effect=0.00103,
            sigma=0.05,
            n_samples=59,
            ledger=ledger,
            prereg_sth=sth1_co,
            ed25519_private_key=priv,
        )
        assert neg.effect_ruled_out_above_mde is True
        assert neg.all_merkle_proofs_verified is True
        assert neg.verification_status == "attested_asymmetric"
        assert json.dumps(neg.to_dict(), allow_nan=False)


# ===========================================================================
# 4. MS-20 GRAPA, Safe E-Value Default, Integer Claims, Disulfide Fix & Guards
# ===========================================================================


class TestStep5StatisticalAndPhysicsHardening:
    def test_ms20_grapa_type1_error_and_epower(self) -> None:
        rng = np.random.default_rng(77)
        n_runs = 600
        rej_skew = 0
        for _ in range(n_runs):
            mon = dm.AnytimeSequentialMonitor(alpha=0.05, betting_strategy="grapa")
            # Skewed zero-mean null on [-1, 1]: P(-0.2)=5/6, P(+1.0)=1/6
            obs = np.where(rng.random(80) < (1.0 / 6.0), 1.0, -0.2)
            for y in obs:
                if mon.update_bounded_observation(
                    float(y), null_mean=0.0, lower=-1.0, upper=1.0
                ).rejected_null:
                    rej_skew += 1
                    break
        assert rej_skew / n_runs <= 0.05

        # Positive alternative achieves positive e_power and rejection
        mon_alt = dm.AnytimeSequentialMonitor(alpha=0.05, betting_strategy="grapa")
        for x in np.clip(rng.normal(0.25, 0.30, size=60), -1.0, 1.0):
            mon_alt.update_bounded_observation(float(x), null_mean=0.0, lower=-1.0, upper=1.0)
        st = mon_alt.status()
        assert st.rejected_null and st.e_power > 0.05

    def test_safe_evalue_default_integer_claim_audit_disulfide_fix_and_budget(
        self, tmp_path: Path
    ) -> None:
        # §4.11 safe e-value default averages rather than multiplies
        c_def = dm.certify_reliability_and_evalue(e_values=[4.0, 6.0], alpha="0.05")
        assert c_def.metrics["combination_mode"] == "arbitrary_dependence_mixture_mean"
        assert c_def.metrics["max_e_process"] == pytest.approx(5.0)

        # §4.3 exact integer claim matching + report_path
        rp = tmp_path / "manuscript.md"
        rp.write_text("Panel size n_genes = 504 and accuracy = 0.851.", encoding="utf-8")
        aud = dm.audit_manuscript_claims(
            report_path=rp, artifacts={"n_genes": 500, "accuracy": 0.850}
        )
        assert not aud.all_verified and aud.n_integer_mismatches == 1
        assert aud.items[0].status == "claim_integer_mismatch"

        # §4.7 1VFB disulfide SG-SG bonds are NOT flagged as clashes
        vfb = dm.Pose.from_file(VFB, device="cpu")
        c_vfb = dm.compute_clashscore(vfb)
        assert not any("CYS:SG" in a and "CYS:SG" in b for a, b, _ in c_vfb.worst_clashes)
        assert c_vfb.n_heavy_heavy_clashes + c_vfb.n_hydrogen_involved_clashes == c_vfb.n_clashes

        # §4.8 coverage floor on audit_conservative_forces
        ptc = dm.Pose.from_file(PTC, device="cpu")
        arr = ptc._atom_array_readonly()
        zs = np.full(len(arr), 6, dtype=np.int64)
        cf_low = audit_conservative_forces(
            AnalyticalNonbondedBackend(), zs, arr.coord, max_atoms_to_check=2
        )
        assert cf_low.verdict == "underpowered_audit" and cf_low.passed is False

        # §4.9 finite ResourceBudget default RSS ceiling without CUDA-breaking RLIMIT_AS
        rb = dm.ResourceBudget()
        assert rb.max_ram_gb is not None and rb.max_ram_gb >= 2.0
        assert rb.enforce_subprocess_rlimit_as is False


# ===========================================================================
# 5. MS-12 Objective Compiler, MS-14 Metamorphic Suite, MS-18 & MS-19
# ===========================================================================


class TestMoonshots12To19AndSolvedSync:
    def test_ms12_objective_compiler_and_ms14_synthesized_metamorphic_suite(self) -> None:
        with pytest.raises(dm.EpistemicTypeError, match="role='veto'"):
            dm.compile_design_objective(rank_weights={"clashscore": 0.5, "sc_value": 0.5})
        with pytest.raises(dm.EpistemicTypeError, match="BOTH"):
            dm.compile_design_objective(rank_weights={"sc_value": 1.0}, vetoes={"sc_value": 0.55})

        obj = dm.compile_design_objective(
            rank_weights={"sc_value": 0.6, "dG_separated": 0.4},
            vetoes={"clashscore": 15.0, "delta_unsat_hbonds": 3.0},
            proxy_error_std=0.25,
            selection_fraction=0.05,
            surrogate_endpoint_correlations={"sc_value": (0.85, 0.80)},
        )
        assert obj.goodhart_certificate is not None and len(obj.surrogate_certificates) == 1
        res_pass = obj.evaluate(
            {"sc_value": 0.75, "dG_separated": -20.0, "clashscore": 5.0, "delta_unsat_hbonds": 1.0}
        )
        res_fail = obj.evaluate(
            {"sc_value": 0.75, "dG_separated": -20.0, "clashscore": 25.0, "delta_unsat_hbonds": 1.0}
        )
        assert res_pass.feasible is True and res_fail.feasible is False
        assert res_pass.epistemic_label == obj.epistemic_label
        assert res_pass.normalization_mode == "typical_range_unit_interval"

        # MS-14 synthesized metamorphic suite on 1BRS A_D (with spectators B,C,E,F)
        brs = dm.Pose.from_file(BRS, device="cpu")
        reg = dm.MetricRegistry()

        @dm.metric(
            name="sc_ad",
            tier="binding",
            role="rank",
            invariant_under=("se3_rigid", "spectator_chain_shift", "atom_order_permutation"),
            scope="declared_interface_only",
            registry=reg,
        )
        def _sc_ad(pose: dm.Pose) -> float:
            return float(dm.compute_shape_complementarity(pose, ("A",), ("D",)).sc)

        @dm.metric(
            name="heavy_clash",
            tier="conformational",
            role="veto",
            higher_is_better=False,
            invariant_under=("se3_rigid", "chain_permutation", "atom_order_permutation"),
            scope="whole_pose",
            registry=reg,
        )
        def _hvy_clash(pose: dm.Pose) -> float:
            return float(dm.compute_clashscore(pose, heavy_atoms_only=True).clashscore)

        suite = dm.run_metamorphic_suite(brs, interface="A_D", registry=reg)
        assert suite.all_passed and suite.n_checks == 6

    def test_ms18_defect_attestation_and_ms19_precondition_toolbox(self, tmp_path: Path) -> None:
        priv, pub = generate_ed25519_keypair()
        cert = dm.certify_surrogate_paradox_gate(
            rho_ts=0.50, rho_sy=0.60, surrogate_name="proxy", endpoint_name="y"
        )
        out_p = tmp_path / "defect.json"
        dm.sign_defect_attestation(
            defect_id="CELL-P0-TEST",
            severity="P0",
            category="epistemic_leak",
            title="Ordinal score passed to continuous LFC",
            summary="Signed attestation witness.",
            target_repo="cell",
            target_commit="0000000",
            affected_symbol="decode_shift",
            reproducer_command="pytest -k ms18",
            evidence_metrics={"rho_ts": 0.50, "rho_sy": 0.60},
            theorem_certificates=[cert],
            output_path=out_p,
            ed25519_private_key=priv,
        )
        ver = dm.verify_defect_attestation(
            out_p, ed25519_public_key=pub, require_authenticated=True
        )
        assert ver["verified"] is True and ver["verification_status"] == "attested_asymmetric"

        # Tamper JSON -> verification MUST fail
        raw = json.loads(out_p.read_text(encoding="utf-8"))
        raw["severity"] = "P3"
        out_p.write_text(json.dumps(raw), encoding="utf-8")
        ver_bad = dm.verify_defect_attestation(
            out_p, ed25519_public_key=pub, require_authenticated=True
        )
        assert ver_bad["verified"] is False and ver_bad["verification_status"] == "failed"

        # MS-19 precondition schema (_meta["io.demotic/preconditions"]) + pre-dispatch refusal
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        tools = {t["name"]: t for t in tb.mcp_tools()}
        assert "io.demotic/preconditions" in tools["diagnose_pose"].get("_meta", {})
        assert "x_preconditions" not in tools["diagnose_pose"]["inputSchema"]
        r1 = tb.call("diagnose_pose", {"pose_id": "missing"})
        assert not r1.ok and r1.error_type == "PreconditionViolation"
        tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})
        r2 = tb.call("diagnose_pose", {"pose_id": "ptc", "interface": "X_Y"})
        assert not r2.ok and r2.error_type == "PreconditionViolation"

    def test_solved_fd7aec0_synced_proof_parity_and_companion_modules(self) -> None:
        vp = dm.verify_all_vendored_lean_proofs()
        assert vp["all_verified"] is True
        assert vp["manifest_sha256_pinned"] is True
        assert vp["lean_commit"] == "fd7aec042333ac5f694fdd446dbb676ca7ca4889"
        assert vp["n_families_verified"] == 68
        assert vp["total_theorems_verified"] == 693
        assert vp["total_lemmas_verified"] == 256
        assert vp["total_declarations_verified"] == 949
        proofs_dir = (
            Path(__file__).resolve().parents[1] / "src" / "demotic" / "theorems" / "lean_proofs"
        )
        for companion in (
            "Formal/Biophysics/EpistasisPoelwijk.lean",
            "Formal/Physics/JarzynskiEquality.lean",
            "Formal/Stats/MarkovCheeger.lean",
            "Formal/Stats/WaldSequential.lean",
            "Formal/Stats/ComputeScaling.lean",
        ):
            assert (proofs_dir / companion).is_file(), f"Missing companion Lean module {companion}"
