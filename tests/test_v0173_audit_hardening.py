"""Comprehensive v0.17.3 Audit Hardening & Edge-Case Verification Suite.

Exercises every v0.17.3 security, epistemic, numerical, packaging, and agent-ergonomics upgrade
on real experimental crystal structures (`1BRS`, `2PTC`, `1UBQ`), real RFC 8032 Ed25519 keys,
and real Lean/CI/wheel hooks:

1. Empty-set audit refusal (`insufficient_evidence`, 0/68 family coverage, `interface=` support).
2. Fail-closed MS-13 trust boundaries across `bundle`, `sign_defect_attestation`, `mintfig`,
   and `seal_publication_figure` (unattested refusal by default, auto-attestation with key,
   tamper refusal even with key, `ProvenClaimBundleReport` verification counters).
3. 5-state `VerificationStatus` (`unknown_integrity_mode`) + auto-enforcement of present seals.
4. `MerkleExposureLedger` persisted `last_sth_root_sha256` & `sth_log`, rollback/scrub refusal
   on `load()`, non-forking `certify_negative_result`, and `verify_sth_lineage` default refusal
   of single-STH logs.
5. Live 14/14 executable `METRIC_REGISTRY` MS-14 metamorphic suite on `1BRS A_D` with
   SE(3)-canonical FreeSASA (exact `0.0` `delta_unsat_hbonds` diff), 0-check raise, and
   `unexpected_skips` tracking.
6. MS-12 dimensional standardization (`typical_range` / `evaluate_cohort` rank-percentile),
   `UnitMismatchError` on raw mixed units, frozen `VetoGate`, and `ObjectiveEvaluationReport`
   (`DemoticReport` subclass failing loud on missing declared diagnostics).
7. Unit-aware `audit_manuscript_claims` tolerances for bounded `[0, 1]` scores & percentages.
8. `SteeringStepReport` plain Python `float` scalars at `B == 1` & `B > 1` + bit-exact `0.0`
   `batch_row_max_loss_spread` across identical batch items.
9. Agent UX & preconditions: all 4 schema exporters embed `Preconditions:`, enforced `pose_ids`,
   statistical invariants, per-tool inline allowlist, `recommend_campaign_action` prior-only
   honesty & empty-call refusal, `load_pose` top-level `pose_id`, unified `interface=` on all 7
   entry-point tools, 14/14 oracles raising explicit `ValueError`, and `difflib` did-you-mean hints.
10. Calibrated GRAPA `(max_bet=0.85, prior_weight=0.10)`, fail-closed Lean CI gate, universal
    `py3-none-any` default wheel build hook, and Modified MIT attribution license parity.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import demotic as dm
from demotic.core.crypto import (
    compute_verification_status,
    generate_ed25519_keypair,
    sign_dsse_envelope,
    verify_sealed_bytes,
)
from demotic.core.evidence import DemoticReport
from demotic.interop.bundle import (
    ProvenClaimBundleReport,
    ProvenClaimVerificationReport,
    export_proven_claim_bundle,
    sign_defect_attestation,
    verify_defect_attestation,
    verify_proven_claim_bundle,
)
from demotic.interop.oracles import ORACLE_REGISTRY, run_domain_oracle
from demotic.planning.decision import CampaignDecisionReport, CampaignDecisionState
from demotic.planning.proof_audit import ProofCarryingAuditReport
from demotic.steer.steering import (
    PhysicsSteeringGuide,
    certify_steering_gradient_precision,
)
from demotic.theorems import (
    attest_theorem_certificate,
    certify_attainability,
)
from demotic.validation.exposure_ledger import (
    MerkleExposureLedger,
    certify_negative_result,
    verify_sth_lineage,
)
from demotic.validation.metrics_registry import (
    METRIC_REGISTRY,
    MetricRegistry,
    ObjectiveEvaluationReport,
    VetoCertificationReport,
    VetoGate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
BRS = FIXTURES / "1BRS.pdb"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"


# ===========================================================================
# 1. Audit Verdicts, MS-13 Trust Boundaries, 5-State Crypto & Ledger Lineage
# ===========================================================================


class TestAuditVerdictsAndTrustBoundaries:
    def test_proof_carrying_audit_refuses_empty_set_and_tracks_coverage(self) -> None:
        # Completely empty invocation fails loud
        with pytest.raises(ValueError, match="at least one audit domain"):
            dm.proof_carrying_audit()

        # Structure-only invocation produces 0 theorem certificates -> MUST refuse to certify (§3.1)
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        empty = dm.proof_carrying_audit(target_pose=ubq)
        assert isinstance(empty, ProofCarryingAuditReport)
        assert isinstance(empty, DemoticReport)
        assert empty.verdict == "insufficient_evidence"
        assert empty.certified is False
        assert empty.causal_stratum == "insufficient_evidence"
        assert empty.n_certificates == 0
        assert empty.n_families_exercised == 0
        assert empty.n_families_total == 68
        assert len(empty.families_skipped) == 68
        assert empty.next_tool_call is not None
        assert json.dumps(empty.to_dict(), allow_nan=False)

        # Providing real structure + interface + 1 theorem family is below default min_families_exercised=2
        ptc = dm.Pose.from_file(PTC, device="cpu")
        rep_one = dm.proof_carrying_audit(
            complex_pose=ptc,
            interface="E_I",
            n_designs=48,
            sigma_w=0.06,
            threshold_margin=0.04,
        )
        assert rep_one.n_certificates == 1
        assert rep_one.n_families_exercised == 1
        assert rep_one.min_families_exercised == 2
        assert rep_one.coverage_fraction == pytest.approx(1.0 / 68.0, abs=1e-6)
        assert rep_one.n_families_exercised + len(rep_one.families_skipped) == 68
        assert rep_one.certified is False
        assert rep_one.verdict == "insufficient_evidence"
        assert rep_one.causal_stratum == "actionable_optimization"
        assert rep_one.next_tool_call["blocker"] == "insufficient_theorem_coverage"

        # Explicit min_families_exercised=1 OR >=2 orthogonal families certifies cleanly
        rep_scoped = dm.proof_carrying_audit(
            complex_pose=ptc,
            interface="E_I",
            n_designs=48,
            sigma_w=0.06,
            threshold_margin=0.04,
            min_families_exercised=1,
        )
        assert rep_scoped.certified is True
        assert rep_scoped.causal_stratum == "ready_to_advance"

        rep_two = dm.proof_carrying_audit(
            complex_pose=ptc,
            interface="E_I",
            n_designs=48,
            sigma_w=0.06,
            threshold_margin=0.04,
            p_hit=0.35,
            portfolio_correlation_rho=0.05,
            portfolio_k=12,
        )
        assert rep_two.n_families_exercised == 2
        assert rep_two.coverage_fraction == pytest.approx(2.0 / 68.0, abs=1e-6)
        assert rep_two.certified is True
        assert rep_two.verdict == "certified"
        assert rep_two.causal_stratum == "ready_to_advance"

        with pytest.raises(ValueError, match="Conflicting"):
            dm.proof_carrying_audit(
                complex_pose=ptc,
                interface="E_I",
                target_chains=("A",),
                binder_chains=("I",),
            )

    def test_ms13_trust_boundaries_refuse_unattested_and_auto_attest_with_key(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()
        unatt = certify_attainability(effect_size=0.05, sigma=0.05, n_samples=200)
        assert unatt.dsse_envelope is None
        tampered = replace(unatt, verdict="impossible", summary="tampered")

        # 1. All 4 trust boundaries refuse unattested certificates by default (MS-13)
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            export_proven_claim_bundle(
                tmp_path / "b_unatt", bundle_id="b_unatt", theorem_certificates=[unatt]
            )
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            sign_defect_attestation(
                defect_id="D-1",
                severity="P1",
                category="audit",
                title="Test",
                summary="Test",
                target_repo="demotic",
                target_commit="0000000",
                affected_symbol="fn",
                reproducer_command="pytest",
                evidence_metrics={"x": 1.0},
                theorem_certificates=[unatt],
            )
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            dm.mint_publication_figure(
                {"x": [1.0, 2.0], "y": [0.2, 0.5], "cert": unatt},
                tmp_path / "f_unatt",
                figure_id="f_unatt",
                kind="pareto_front",
                title="Unattested",
            )
        with pytest.raises(ValueError, match="unattested TheoremCertificate"):
            dm.seal_publication_figure(
                figure_id="s_unatt",
                data={"x": 1.0, "cert": unatt},
                output_sidecar_path=tmp_path / "s_unatt.mint.json",
            )

        # 2. Supplying ed25519_private_key auto-attests non-tampered certs at all 4 boundaries
        b_rep = export_proven_claim_bundle(
            tmp_path / "b_att",
            bundle_id="b_att",
            theorem_certificates=[unatt],
            ed25519_private_key=priv,
        )
        assert isinstance(b_rep, ProvenClaimBundleReport)
        assert isinstance(b_rep, DemoticReport)
        assert b_rep.n_attested_certificates == 1
        assert b_rep.n_unattested_certificates == 0
        assert b_rep.all_certificates_attested is True
        assert b_rep.verification_status == "attested_asymmetric"
        b_ver = verify_proven_claim_bundle(
            tmp_path / "b_att", ed25519_public_key=pub, require_authenticated=True
        )
        assert isinstance(b_ver, ProvenClaimVerificationReport)
        assert isinstance(b_ver, DemoticReport)
        assert b_ver.verified is True
        assert b_ver.verification_status == "attested_asymmetric"

        d_path = tmp_path / "def_att.json"
        sign_defect_attestation(
            defect_id="D-2",
            severity="P1",
            category="audit",
            title="Auto-attested",
            summary="Signed",
            target_repo="demotic",
            target_commit="0000000",
            affected_symbol="fn",
            reproducer_command="pytest",
            evidence_metrics={"x": 1.0},
            theorem_certificates=[unatt],
            output_path=d_path,
            ed25519_private_key=priv,
        )
        d_ver = verify_defect_attestation(
            d_path, ed25519_public_key=pub, require_authenticated=True
        )
        assert d_ver["verified"] is True
        assert d_ver["verification_status"] == "attested_asymmetric"

        f_rep = dm.mint_publication_figure(
            {"x": [1.0, 2.0, 3.0], "y": [0.2, 0.5, 0.8], "cert": unatt},
            tmp_path / "f_att",
            figure_id="f_att",
            kind="pareto_front",
            title="Auto-attested",
            ed25519_private_key=priv,
        )
        f_ver = dm.verify_minted_figure(
            f_rep.sidecar_path, ed25519_public_key=pub, require_authenticated=True
        )
        assert f_ver.verified is True
        assert f_ver.verification_status == "attested_asymmetric"

        s_path = tmp_path / "s_att.mint.json"
        svg_p = tmp_path / "s_att.svg"
        svg_p.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>', encoding="utf-8"
        )
        dm.seal_publication_figure(
            figure_id="s_att",
            data={"x": 1.0, "cert": unatt},
            output_sidecar_path=s_path,
            svg_path=svg_p,
            ed25519_private_key=priv,
        )
        s_ver = dm.verify_minted_figure(s_path, ed25519_public_key=pub, require_authenticated=True)
        assert s_ver.verified is True
        assert s_ver.verification_status == "attested_asymmetric"

        # 3. Tampered certificate is NEVER auto-attested even when private key is supplied
        with pytest.raises(ValueError, match="tampered TheoremCertificate"):
            export_proven_claim_bundle(
                tmp_path / "b_tamp",
                bundle_id="b_tamp",
                theorem_certificates=[tampered],
                ed25519_private_key=priv,
            )

        # 4. Explicit opt-out records unattested count honestly
        b_opt = export_proven_claim_bundle(
            tmp_path / "b_opt",
            bundle_id="b_opt",
            theorem_certificates=[unatt],
            require_attested_certificates=False,
        )
        assert b_opt.n_attested_certificates == 0
        assert b_opt.n_unattested_certificates == 1
        assert b_opt.all_certificates_attested is False

    def test_crypto_5state_unknown_integrity_mode_and_auto_seal_verification(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()

        # Unknown integrity mode MUST yield 5th state, never silently downgrade to integrity_only
        st = compute_verification_status(True, "future_pq_sig_v9")
        assert st == "unknown_integrity_mode"

        payload = b'{"hello": "world"}'
        import hashlib

        sha_hex = hashlib.sha256(payload).hexdigest()
        dsse_env = sign_dsse_envelope(
            payload,
            private_key=priv,
            artifact_domain="demotic.test.v1",
        )
        # Present DSSE seal MUST NOT silently pass without public key!
        ok_nk, mode_nk, err_nk = verify_sealed_bytes(
            payload,
            expected_sha256=sha_hex,
            domain="demotic.test.v1",
            dsse_envelope=dsse_env,
            declared_integrity_mode="attested_ed25519",
        )
        assert ok_nk is False and err_nk is not None
        assert compute_verification_status(ok_nk, mode_nk) == "failed"

        # Unrecognized declared_integrity_mode fails closed with unknown_integrity_mode
        ok_unk, mode_unk, err_unk = verify_sealed_bytes(
            payload,
            expected_sha256=sha_hex,
            domain="demotic.test.v1",
            declared_integrity_mode="future_ml_dsa_87",
        )
        assert ok_unk is False and err_unk is not None
        assert compute_verification_status(True, mode_unk) == "unknown_integrity_mode"

        # Valid key succeeds as attested_asymmetric
        ok_v, mode_v, err_v = verify_sealed_bytes(
            payload,
            expected_sha256=sha_hex,
            domain="demotic.test.v1",
            dsse_envelope=dsse_env,
            ed25519_public_key=pub,
            declared_integrity_mode="attested_ed25519",
        )
        assert ok_v is True and err_v is None
        assert compute_verification_status(ok_v, mode_v) == "attested_asymmetric"

        # Mutating bundle manifest integrity_mode to an unknown string fails closed
        b_dir = tmp_path / "b_unk"
        attested = attest_theorem_certificate(
            certify_attainability(effect_size=0.05, sigma=0.05, n_samples=200),
            ed25519_private_key=priv,
        )
        b_unk_rep = export_proven_claim_bundle(
            b_dir,
            bundle_id="b_unk",
            theorem_certificates=[attested],
            ed25519_private_key=priv,
        )
        mpath = Path(b_unk_rep.manifest_path)
        mraw = json.loads(mpath.read_text(encoding="utf-8"))
        mraw["integrity_mode"] = "future_unknown_mode_v99"
        mpath.write_text(json.dumps(mraw, indent=2), encoding="utf-8")
        ver_unk = verify_proven_claim_bundle(b_dir, ed25519_public_key=pub)
        assert ver_unk.verified is False
        assert ver_unk.verification_status == "unknown_integrity_mode"

    def test_merkle_ledger_persisted_sth_lineage_anti_rollback_and_single_sth_refusal(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()
        ledger = MerkleExposureLedger()
        sth1 = ledger.signed_tree_head(ed25519_private_key=priv)

        # Single-STH lineage is refused by default (allow_single_sth=False)
        ok_single, errs_single = verify_sth_lineage([sth1], ed25519_public_key=pub)
        assert ok_single is False
        assert any("allow_single_sth" in e or "at least 2" in e for e in errs_single)
        ok_opt, _ = verify_sth_lineage([sth1], ed25519_public_key=pub, allow_single_sth=True)
        assert ok_opt is True

        ledger.pre_register_exposure(
            panel_name="holdout_a",
            query_id="q1",
            protocol_sha256="a" * 64,
            metric_name="pearson_r",
            target_effect_size=0.08,
            sigma=0.05,
            n_panel_samples=100,
        )
        sth2 = ledger.signed_tree_head(ed25519_private_key=priv)
        assert sth2.prev_sth_root_sha256 == sth1.root_sha256

        # Save & reload preserves STH lineage and chains sth3 automatically
        lpath = tmp_path / "ledger.json"
        ledger.save(lpath)
        raw = json.loads(lpath.read_text(encoding="utf-8"))
        assert raw["last_sth_root_sha256"] == sth2.root_sha256
        assert len(raw["sth_log"]) == 2

        reloaded = MerkleExposureLedger.load(lpath)
        assert reloaded.size == 1
        assert len(reloaded.records) == 1
        reloaded.pre_register_exposure(
            panel_name="holdout_a",
            query_id="q2",
            protocol_sha256="b" * 64,
            metric_name="pearson_r",
            target_effect_size=0.08,
            sigma=0.05,
            n_panel_samples=100,
        )
        sth3 = reloaded.signed_tree_head(ed25519_private_key=priv)
        assert sth3.prev_sth_root_sha256 == sth2.root_sha256
        ok_chain, errs_chain = verify_sth_lineage([sth1, sth2, sth3], ed25519_public_key=pub)
        assert ok_chain is True and not errs_chain

        # Rollback / scrubbed STH log tampering MUST be rejected on load()
        tampered_path = tmp_path / "ledger_rollback.json"
        tampered_raw = json.loads(lpath.read_text(encoding="utf-8"))
        tampered_raw["last_sth_root_sha256"] = sth1.root_sha256
        tampered_path.write_text(json.dumps(tampered_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="last_sth_root_sha256|lineage|tamper"):
            MerkleExposureLedger.load(tampered_path)

        scrubbed_path = tmp_path / "ledger_scrub.json"
        scrubbed_raw = json.loads(lpath.read_text(encoding="utf-8"))
        scrubbed_raw["sth_log"] = []
        scrubbed_path.write_text(json.dumps(scrubbed_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="sth_log|lineage|last_sth_root"):
            MerkleExposureLedger.load(scrubbed_path)

        # Scrubbing BOTH sth_log and last_sth_root_sha256 is STILL caught via record prev_sth_root_sha256
        scrubbed_both_path = tmp_path / "ledger_scrub_both.json"
        scrubbed_both_raw = json.loads(lpath.read_text(encoding="utf-8"))
        scrubbed_both_raw["sth_log"] = []
        scrubbed_both_raw["last_sth_root_sha256"] = ""
        scrubbed_both_path.write_text(json.dumps(scrubbed_both_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="prev_sth_root_sha256|sth_log"):
            MerkleExposureLedger.load(scrubbed_both_path)

        # certify_negative_result chains cleanly onto latest STH without forking
        neg = certify_negative_result(
            study_name="ablation_no_fork",
            panel_name="holdout_a",
            metric_name="pearson_r",
            protocol_spec={"panel": "holdout_a", "n": 59},
            observed_effect=0.001,
            sigma=0.05,
            n_samples=59,
            ledger=reloaded,
            prereg_sth=sth1,
            ed25519_private_key=priv,
        )
        assert neg.all_merkle_proofs_verified is True
        assert neg.final_sth.prev_sth_root_sha256 == sth3.root_sha256


# ===========================================================================
# 2. Live 14/14 MS-14 Registry, SE(3) FreeSASA, MS-12 Units & Claim Audit
# ===========================================================================


class TestLiveMetamorphicRegistryAndMS12Units:
    def test_live_14_of_14_metamorphic_registry_on_1brs_and_canonical_se3_freesasa(self) -> None:
        specs = METRIC_REGISTRY.list()
        assert len(specs) == 14
        for spec in specs:
            assert spec.fn is not None, f"Shipped metric {spec.name!r} missing executable fn"
            assert spec.typical_range is not None, (
                f"Shipped metric {spec.name!r} missing typical_range"
            )

        brs = dm.Pose.from_file(BRS, device="cpu")
        # Must pass at the exact shipped default tolerance (rtol=1e-3, never loosened in CI!)
        suite = dm.run_metamorphic_suite(brs, interface="A_D")
        assert suite.n_checks == 22
        assert suite.all_passed is True
        assert suite.all_applicable_passed is True
        assert suite.unexpected_skips == ()
        from collections import Counter
        from typing import get_args

        from demotic.validation.metrics_registry import InvarianceKind

        by_kind = Counter(c.invariance for c in suite.results)
        for kind in get_args(InvarianceKind):
            assert by_kind[kind] > 0, f"InvarianceKind {kind!r} declared but never exercised!"

        by_key = {(c.metric_name, c.invariance): c for c in suite.results}
        assert by_key[("delta_unsat_hbonds", "se3_rigid")].abs_diff == 0.0
        assert by_key[("sc_value", "se3_rigid")].abs_diff < 1e-4
        assert by_key[("packstat", "se3_rigid")].abs_diff < 1e-4
        sap_res = by_key[("sap_positive_sum_5a", "se3_rigid")]
        assert sap_res.abs_diff / max(abs(sap_res.base_value), 1e-12) < 1e-3

        # Empty registry MUST raise instead of reporting 0/0
        with pytest.raises(ValueError, match="executed 0 checks"):
            dm.run_metamorphic_suite(brs, interface="A_D", registry=MetricRegistry())

        # Omitting interface records unexpected_skips for interface-scoped metrics
        suite_no_iface = dm.run_metamorphic_suite(brs, interface=None)
        assert len(suite_no_iface.unexpected_skips) > 0
        assert suite_no_iface.all_applicable_passed is True
        assert suite_no_iface.all_passed is False

    def test_ms12_dimensional_standardization_veto_gates_and_objective_report(self) -> None:
        # Mixed units MUST standardize by default so dG_separated (REU) does not swamp sc_value ([0, 1])
        obj = dm.compile_design_objective(
            rank_weights={"sc_value": 0.5, "dG_separated": 0.5},
            vetoes={"clashscore": 15.0},
            diagnostics=["delta_unsat_hbonds", "rama_favored_pct"],
        )
        assert all(isinstance(g, VetoGate) for g in obj.veto_gates)

        # Raw mixed units MUST raise UnitMismatchError
        with pytest.raises(dm.UnitMismatchError):
            dm.compile_design_objective(
                rank_weights={"sc_value": 0.5, "dG_separated": 0.5},
                normalization="raw",
            )

        # Missing declared diagnostic MUST fail loud by default
        with pytest.raises(KeyError, match="delta_unsat_hbonds"):
            obj.evaluate({"sc_value": 0.72, "dG_separated": -30.0, "clashscore": 4.0})

        # Explicit allow_missing_diagnostics=True records them on frozen DemoticReport
        rep_partial = obj.evaluate(
            {"sc_value": 0.72, "dG_separated": -30.0, "clashscore": 4.0},
            allow_missing_diagnostics=True,
        )
        assert isinstance(rep_partial, ObjectiveEvaluationReport)
        assert isinstance(rep_partial, DemoticReport)
        assert rep_partial.epistemic_label == obj.epistemic_label
        assert rep_partial.missing_diagnostics == ("delta_unsat_hbonds", "rama_favored_pct")
        assert rep_partial.feasible is True
        # Balanced unit contributions (both on O(0.5) scale, neither dominating by 50x)
        c_sc = abs(rep_partial.rank_contributions["sc_value"])
        c_dg = abs(rep_partial.rank_contributions["dG_separated"])
        assert max(c_sc, c_dg) / max(min(c_sc, c_dg), 1e-6) < 4.0

        # Cohort rank-percentile normalization is strictly scale-free
        cohort = obj.evaluate_cohort(
            {
                "cand_a": {
                    "sc_value": 0.78,
                    "dG_separated": -35.0,
                    "clashscore": 3.0,
                    "delta_unsat_hbonds": 1.0,
                    "rama_favored_pct": 98.0,
                },
                "cand_b": {
                    "sc_value": 0.62,
                    "dG_separated": -15.0,
                    "clashscore": 4.0,
                    "delta_unsat_hbonds": 2.0,
                    "rama_favored_pct": 96.0,
                },
            },
            mode="rank_percentile",
        )
        assert len(cohort) == 2
        assert cohort[0].candidate_id == "cand_a"
        assert cohort[0].rank_score > cohort[1].rank_score
        assert issubclass(VetoCertificationReport, DemoticReport)

    def test_unit_aware_manuscript_claim_audit_tolerances(self) -> None:
        # Bounded score sc: 0.765 vs 0.7612 (diff=0.0038 > 0.002) MUST be flagged as DRIFT
        drift = dm.audit_manuscript_claims(
            explicit_claims={"sc": 0.765},
            artifacts={"sc": 0.7612},
        )
        assert drift.all_verified is False
        assert drift.n_drifted == 1
        assert "bounded_score" in drift.items[0].detail or "abs_tol" in drift.items[0].detail

        # Bounded score sc within 0.002 passes
        ok_sc = dm.audit_manuscript_claims(
            explicit_claims={"sc": 0.761},
            artifacts={"sc": 0.7612},
        )
        assert ok_sc.all_verified is True

        # Bounded percent rama_favored_pct uses percentage-point tolerance (0.1 pp)
        drift_pct = dm.audit_manuscript_claims(
            explicit_claims={"rama_favored_pct": 98.9},
            artifacts={"rama_favored_pct": 98.6},
        )
        assert drift_pct.all_verified is False and drift_pct.n_drifted == 1
        ok_pct = dm.audit_manuscript_claims(
            explicit_claims={"rama_favored_pct": 98.65},
            artifacts={"rama_favored_pct": 98.6},
        )
        assert ok_pct.all_verified is True


# ===========================================================================
# 3. SteeringStepReport Scalar Ergonomics & Bit-Exact Batch Determinism
# ===========================================================================


class TestSteeringScalarAndBatchDeterminism:
    def test_steering_step_report_scalar_fields_and_bit_exact_batch_determinism(self) -> None:
        brs = dm.Pose.from_file(BRS, device="cpu")
        guide = PhysicsSteeringGuide.from_pose(brs, interface="A_D")
        coords1 = guide.heavy_coords(brs)
        rep1 = guide.step(coords1)
        assert isinstance(rep1.total_loss, float)
        assert isinstance(rep1.fk_log_weight, float)
        assert isinstance(rep1.grad_norm, float)
        assert isinstance(rep1.grad_norm_share_outside_scope, float)
        assert all(isinstance(v, float) for v in rep1.term_losses.values())
        assert rep1.batch_size == 1
        assert len(rep1.per_item_total_losses) == 1
        assert math.isfinite(float(rep1.total_loss))
        assert json.dumps(rep1.to_dict(), allow_nan=False)

        coords3 = coords1.unsqueeze(0).expand(3, -1, -1).clone()
        rep3 = guide.step(coords3)
        assert isinstance(rep3.total_loss, float)
        assert rep3.batch_size == 3
        assert len(rep3.per_item_total_losses) == 3
        assert max(rep3.per_item_total_losses) - min(rep3.per_item_total_losses) == 0.0

        prec = certify_steering_gradient_precision(guide, brs)
        assert prec.batch_row_max_loss_spread == 0.0
        assert prec.batch_row_deterministic is True
        assert prec.verdict == "certified_descent"


# ===========================================================================
# 4. Agent Preconditions, Unified Interface, 14/14 Oracles & UX Hints
# ===========================================================================


class TestAgentPreconditionsInterfaceOraclesAndHints:
    def test_all_four_schema_exporters_embed_preconditions(self) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        mcp = {t["name"]: t for t in tb.mcp_tools()}
        oai = {t["function"]["name"]: t["function"] for t in tb.openai_tools()}
        ant = {t["name"]: t for t in tb.anthropic_tools()}
        gem = {t["name"]: t for t in tb.gemini_tools()}

        n_with_pre = 0
        for name, spec in mcp.items():
            pre = spec.get("_meta", {}).get("io.demotic/preconditions")
            assert "x_preconditions" not in spec["inputSchema"], name
            if pre:
                n_with_pre += 1
                assert "Preconditions:" in spec["description"], name
                assert "Preconditions:" in oai[name]["description"], name
                assert "Preconditions:" in ant[name]["description"], name
                assert "Preconditions:" in gem[name]["description"], name
        assert n_with_pre >= 60

    def test_enforced_preconditions_and_honest_prior_only_decision(self) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))

        # Plural pose_ids precondition enforced
        r_plural = tb.call("campaign_rank", {"pose_ids": ["nonexistent_a", "nonexistent_b"]})
        assert not r_plural.ok and r_plural.error_type == "PreconditionViolation"

        # Statistical invariant precondition enforced
        r_stat = tb.call(
            "plan_funnel",
            {"rungs": [{"name": "r1", "cost": 1.0, "sigma_w": -0.5, "keep_fraction": 0.5}]},
        )
        assert not r_stat.ok

        # recommend_campaign_action refuses empty {} with PreconditionViolation
        r_empty_dec = tb.call("recommend_campaign_action", {})
        assert not r_empty_dec.ok and r_empty_dec.error_type == "PreconditionViolation"

        # Direct Python API with 0 observations reports evidence_basis='prior_only' and None posterior
        dec0 = dm.recommend_campaign_action(
            CampaignDecisionState(n_cohorts_completed=0, n_designs_evaluated=0, n_confirmed_pass=0)
        )
        assert isinstance(dec0, CampaignDecisionReport)
        assert isinstance(dec0, DemoticReport)
        assert dec0.evidence_basis == "prior_only"
        assert dec0.posterior_cohort_yield_mean is None
        assert dec0.posterior_cohort_yield_ci95 is None
        assert dec0.prior_cohort_yield_mean is not None
        assert any("prior" in b.lower() for b in dec0.blocking_evidence)

        dec1 = dm.recommend_campaign_action(
            CampaignDecisionState(n_cohorts_completed=1, n_designs_evaluated=24, n_confirmed_pass=3)
        )
        assert dec1.evidence_basis == "empirical_posterior"
        assert dec1.posterior_cohort_yield_mean is not None

    def test_load_pose_surfaces_pose_id_and_seven_entry_tools_accept_interface(self) -> None:
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        r_load = tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})
        assert r_load.ok is True
        assert r_load.data["pose_id"] == "ptc"
        assert r_load.data["ledger_entry"]["pose_id"] == "ptc"

        # All 7 entry-point tools accept unified interface="E_I"
        for tool_name, extra_args in (
            ("plan_design_campaign", {"pose_id": "ptc", "interface": "E_I"}),
            ("proof_carrying_audit", {"pose_id": "ptc", "interface": "E_I"}),
            ("discover_epitopes", {"pose_id": "ptc", "interface": "E_I"}),
            ("check_site_clearance", {"pose_id": "ptc", "interface": "E_I"}),
            ("check_glycan_shield", {"pose_id": "ptc", "interface": "E_I"}),
            (
                "check_epitope_reachability",
                {"pose_id": "ptc", "interface": "E_I", "required_epitope": ["E:40"]},
            ),
            ("analyze_stability", {"pose_id": "ptc", "interface": "E_I"}),
        ):
            resp = tb.call(tool_name, extra_args)
            assert resp.ok is True, f"{tool_name} failed with interface='E_I': {resp.summary}"

        # Conflicting interface + target_chains raises clean refusal
        r_conflict = tb.call(
            "check_site_clearance",
            {"pose_id": "ptc", "interface": "E_I", "target_chains": ["I"], "binder_chains": ["E"]},
        )
        assert not r_conflict.ok

    def test_all_14_oracles_raise_explicit_value_error_not_bare_key_error(self) -> None:
        assert len(ORACLE_REGISTRY) == 14
        for oid in sorted(ORACLE_REGISTRY):
            with pytest.raises(ValueError) as exc_info:
                run_domain_oracle(oid, config={})
            # Explicitly confirm it is NOT a bare KeyError (KeyError does not inherit ValueError)
            assert isinstance(exc_info.value, ValueError)
            assert len(str(exc_info.value)) > 15

    def test_did_you_mean_hints_on_demotic_report_and_toolbox(self) -> None:
        aud = dm.audit_manuscript_claims(explicit_claims={"x": 1.0}, artifacts={"x": 1.0})
        typo_attr = "all_claims_verified"
        with pytest.raises(AttributeError, match="all_verified"):
            getattr(aud, typo_attr)

        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})
        r_typo_field = tb.call("diagnose_pose", {"pose_id": "ptc", "interfce": "E_I"})
        assert not r_typo_field.ok
        assert (
            "interface" in (r_typo_field.recovery_hint or "") or "interface" in r_typo_field.summary
        )

        r_typo_tool = tb.call("diagnose_pos", {})
        assert not r_typo_tool.ok
        assert (
            "diagnose_pose" in (r_typo_tool.recovery_hint or "")
            or "diagnose_pose" in r_typo_tool.summary
        )


# ===========================================================================
# 5. Calibrated GRAPA, Fail-Closed Lean Gate, Universal Wheel & License Parity
# ===========================================================================


class TestCalibratedGRAPAWheelAndLeanCIGate:
    def test_calibrated_grapa_defaults_and_validity(self) -> None:
        mon_def = dm.AnytimeSequentialMonitor()
        assert mon_def.max_bet == pytest.approx(0.85)
        assert mon_def.prior_weight == pytest.approx(0.10)
        with pytest.raises(ValueError, match="prior_weight"):
            dm.AnytimeSequentialMonitor(prior_weight=-0.1)

        # Adversarial rare-loss skewed null (+0.01 w.p. 0.98, -0.49 w.p. 0.02; mean = 0)
        rng = np.random.default_rng(2026)
        n_runs = 300
        rej = 0
        for _ in range(n_runs):
            m = dm.AnytimeSequentialMonitor(alpha=0.05, betting_strategy="grapa")
            obs = np.where(rng.random(100) < 0.02, -0.49, 0.01)
            for y in obs:
                if m.update_bounded_observation(
                    float(y), null_mean=0.0, lower=-1.0, upper=1.0
                ).rejected_null:
                    rej += 1
                    break
        assert rej / n_runs <= 0.05

        # Alternative delta=0.20 rejects promptly
        m_alt = dm.AnytimeSequentialMonitor(alpha=0.05, betting_strategy="grapa")
        for x in np.clip(rng.normal(0.20, 0.30, size=60), -1.0, 1.0):
            m_alt.update_bounded_observation(float(x), null_mean=0.0, lower=-1.0, upper=1.0)
        assert m_alt.status().rejected_null is True

    def test_verify_ci_local_lean_gate_fails_closed_when_lean_missing(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location(
            "verify_ci_local_mod", REPO_ROOT / "scripts" / "verify_ci_local.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with pytest.raises(SystemExit) as exc_info:
            mod._enforce_lean_toolchain_gate(require_lean=True, has_lean=False)
        assert "DEMOTIC_REQUIRE_LEAN=0" in str(exc_info.value)

        mod._enforce_lean_toolchain_gate(require_lean=False, has_lean=False)
        out = capsys.readouterr().out
        assert "kernel_checked=False" in out

    def test_hatch_build_default_is_universal_py3_none_any(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DEMOTIC_BUILD_NATIVE_WHEEL", raising=False)
        # Provide minimal BuildHookInterface stub when hatchling is only in uv's build env
        if "hatchling" not in sys.modules:
            h_mod = types.ModuleType("hatchling")
            hb_mod = types.ModuleType("hatchling.builders")
            hbh_mod = types.ModuleType("hatchling.builders.hooks")
            hbhp_mod = types.ModuleType("hatchling.builders.hooks.plugin")
            hbhpi_mod = types.ModuleType("hatchling.builders.hooks.plugin.interface")

            class _StubBuildHookInterface:
                def __init__(
                    self,
                    root: str,
                    config: dict[str, Any],
                    build_config: Any,
                    metadata: Any,
                    directory: str,
                    target_name: str,
                ) -> None:
                    self.root = root
                    self.target_name = target_name

            hbhpi_mod.__dict__["BuildHookInterface"] = _StubBuildHookInterface
            for mname, mobj in (
                ("hatchling", h_mod),
                ("hatchling.builders", hb_mod),
                ("hatchling.builders.hooks", hbh_mod),
                ("hatchling.builders.hooks.plugin", hbhp_mod),
                ("hatchling.builders.hooks.plugin.interface", hbhpi_mod),
            ):
                monkeypatch.setitem(sys.modules, mname, mobj)

        spec = importlib.util.spec_from_file_location(
            "hatch_build_mod", REPO_ROOT / "hatch_build.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        hook = mod.DemoticBuildHook(str(REPO_ROOT), {}, None, None, str(REPO_ROOT), "wheel")
        build_data: dict[str, Any] = {}
        hook.initialize("standard", build_data)
        assert build_data["pure_python"] is True
        assert build_data["tag"] == "py3-none-any"

    def test_modified_mit_attribution_license_parity(self) -> None:
        license_files = (
            "LICENSE",
            "NOTICE",
            "pyproject.toml",
            "CITATION.cff",
            "CONTRIBUTING.md",
            "AGENTS.md",
            "README.md",
        )
        for rel in license_files:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            low = txt.lower()
            assert "5% profit-sharing" not in low, f"Stale 5% profit-sharing found in {rel}"
            assert "profit-sharing agreement" not in low, f"Stale profit-sharing clause in {rel}"
            assert "attribution" in low, f"Missing attribution wording in {rel}"
            if rel != "LICENSE":
                assert "source-available" in low, (
                    f"Missing honest 'source-available' wording in {rel}"
                )
        lic_norm = " ".join((REPO_ROOT / "LICENSE").read_text(encoding="utf-8").split())
        assert "parent, subsidiaries, and affiliates under common control" in lic_norm
        assert "no particular size, placement, or logo is required" in lic_norm


# ===========================================================================
# 6. Part VII Regression Guards: Pose Alignment, Canonical Surface, MCP Diet,
#    98-Tool Handle Parity, Zero-Arg Certifiers & Strict Merkle Load
# ===========================================================================


class TestPartVIIAuditFixesAndRegressionGuards:
    def test_pose_coords_and_atom_array_are_the_same_atoms(self) -> None:
        """All Pose coordinate views and with_coords() index identical atoms on CPU, batch, and CUDA."""
        import torch

        fixtures = [
            "1UBQ.pdb",
            "1UBQ.cif",
            "2PTC.pdb",
            "1BRS.pdb",
            "1MEL.pdb",
            "1VFB.pdb",
            "1STP.cif",
            "1HSG.cif",
        ]
        poses: list[tuple[str, dm.Pose]] = [
            (fname, dm.Pose.from_file(FIXTURES / fname, device="cpu")) for fname in fixtures
        ]
        poses.append(("from_sequence", dm.Pose.from_sequence("ACDEFGHIKLM", device="cpu")))
        pb = dm.PoseBatch.from_poses([poses[0][1], poses[2][1]])
        poses.append(("padded_batch_0", pb[0]))

        for label, p in poses:
            a = p.coords.detach().cpu().numpy()
            b = p.to_atom_array().coord
            c = p.coords_numpy()
            d = p.coords_batched[0].detach().cpu().numpy()
            assert a.shape == b.shape == c.shape == d.shape, label
            assert float(np.max(np.abs(a - b))) == 0.0, label
            assert float(np.max(np.abs(a - c))) == 0.0, label
            assert float(np.max(np.abs(a - d))) == 0.0, label

        # Two-call public no-op on 1BRS must move zero atoms and preserve beta2016 score
        brs = poses[3][1]
        sfxn = dm.get_fa_scorefxn(device="cpu")
        e_base = sfxn.score(brs)
        e0, g0 = sfxn.score_and_grad(brs)
        brs2 = brs.with_coords(brs.to_atom_array().coord)
        assert float(np.max(np.abs(brs2.coords.numpy() - brs.coords.numpy()))) == 0.0
        assert float(np.max(np.abs(brs2.to_atom_array().coord - brs.to_atom_array().coord))) == 0.0
        assert sfxn.score(brs2) == pytest.approx(e_base, abs=1e-5)
        assert sfxn.score(brs2) == pytest.approx(e0, rel=1e-6)

        # Autograd gradient routing matches finite differences on formerly shifted 1BRS A:110:ARG
        arr = brs.to_atom_array()
        eps = 5e-3
        base_c = brs.coords.detach().clone()
        for atom_name in ("O", "CB", "NH2"):
            idxs = np.where(
                (arr.chain_id == "A") & (arr.res_id == 110) & (arr.atom_name == atom_name)
            )[0]
            assert len(idxs) == 1
            idx = int(idxs[0])
            c_plus = base_c.clone()
            c_plus[idx, 0] += eps
            c_minus = base_c.clone()
            c_minus[idx, 0] -= eps
            fd = (sfxn.score(brs.with_coords(c_plus)) - sfxn.score(brs.with_coords(c_minus))) / (
                2.0 * eps
            )
            ag = float(g0[idx, 0])
            assert abs(fd - ag) <= max(0.25, 0.05 * abs(ag)), (atom_name, fd, ag)

        if torch.cuda.is_available():
            brs_gpu = dm.Pose.from_file(BRS, device="cuda")
            assert (
                float(np.max(np.abs(brs_gpu.coords.cpu().numpy() - brs_gpu.to_atom_array().coord)))
                == 0.0
            )
            pb_gpu = dm.PoseBatch.from_poses(
                [dm.Pose.from_file(UBQ, device="cuda"), dm.Pose.from_file(PTC, device="cuda")]
            )
            assert (
                float(
                    np.max(np.abs(pb_gpu[0].coords.cpu().numpy() - pb_gpu[0].to_atom_array().coord))
                )
                == 0.0
            )

    def test_surface_se3_exact_rotations_and_single_vs_batch_parity(self) -> None:
        """All 5 Connolly/packstat entry points are SE(3)-canonical and single==batch bit-exact."""
        from demotic.analysis.surface import (
            certify_sc_interval,
            compute_shape_complementarity,
            compute_void_packing_score,
            packstat_batch,
            shape_complementarity_batch,
        )

        brs = dm.Pose.from_file(BRS, device="cpu")
        base_sc = compute_shape_complementarity(brs, ["A"], ["D"]).sc
        base_ps = compute_void_packing_score(brs).packstat
        base_iv = certify_sc_interval(brs, "A", "D")

        rotations = [
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),  # 90 deg z
            np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),  # 180 deg z
            np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),  # 90 deg y
        ]
        shift = np.array([17.25, -42.5, 9.75], dtype=np.float64)
        base_xyz = brs.coords_numpy().astype(np.float64)

        rotated_poses = [brs]
        for rot in rotations:
            p_rot = brs.with_coords((base_xyz @ rot.T + shift).astype(np.float32))
            rotated_poses.append(p_rot)
            sc_r = compute_shape_complementarity(p_rot, ["A"], ["D"]).sc
            ps_r = compute_void_packing_score(p_rot).packstat
            assert abs(sc_r - base_sc) / max(abs(base_sc), 1e-9) < 1e-5
            assert abs(ps_r - base_ps) / max(abs(base_ps), 1e-9) < 1e-5

        iv_rot = certify_sc_interval(rotated_poses[1], "A", "D")
        assert abs(iv_rot.sc_point - base_iv.sc_point) < 1e-5

        batch_sc = shape_complementarity_batch(rotated_poses, ["A"], ["D"])
        batch_ps = packstat_batch(rotated_poses)
        for p_item, b_sc, b_ps in zip(rotated_poses, batch_sc, batch_ps, strict=True):
            assert b_sc.sc == compute_shape_complementarity(p_item, ["A"], ["D"]).sc
            assert b_ps.packstat == compute_void_packing_score(p_item).packstat

    def test_1mel_agent_payload_byte_budgets_and_mcp_outbound_elision(self) -> None:
        """diagnose_pose and get_capability_manifest stay compact; MCP server caps outbound bytes."""
        from demotic.agent.mcp_server import DemoticMCPServer

        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        mel_path = FIXTURES / "1MEL.pdb"
        assert tb.call("load_pose", {"path": str(mel_path), "pose_id": "mel"}).ok is True

        r_diag = tb.call("diagnose_pose", {"pose_id": "mel", "interface": "A_B"})
        assert r_diag.ok is True
        diag_bytes = len(
            json.dumps({"ok": r_diag.ok, "summary": r_diag.summary, "data": r_diag.data}).encode(
                "utf-8"
            )
        )
        assert diag_bytes <= 30_000, f"diagnose_pose summary bloated to {diag_bytes} bytes"
        for alias in (
            "interface",
            "ligand",
            "confidence",
            "developability",
            "solvation",
            "antibody",
            "stability",
        ):
            assert alias not in r_diag.data, f"Stale duplicate alias key {alias!r} returned"
        art_meta = r_diag.data.get("full_tables_artifact")
        assert isinstance(art_meta, dict)
        art_id = art_meta.get("artifact_id")
        assert isinstance(art_id, str) and any(
            a["artifact_id"] == art_id for a in ws.list_artifacts()
        )
        art_tables = ws.get_artifact(art_id)
        assert isinstance(art_tables, dict) and isinstance(art_tables.get("payload"), dict)
        assert "residue_energy_attribution" in art_tables["payload"]

        r_man_sum = tb.call("get_capability_manifest", {})
        r_man_full = tb.call("get_capability_manifest", {"detail": "full"})
        assert r_man_sum.ok is True and r_man_full.ok is True
        man_bytes = len(
            json.dumps(
                {"ok": r_man_sum.ok, "summary": r_man_sum.summary, "data": r_man_sum.data}
            ).encode("utf-8")
        )
        assert man_bytes <= 10_000, f"get_capability_manifest summary bloated to {man_bytes} bytes"
        assert r_man_sum.data["manifest_sha256"] == r_man_full.data["manifest_sha256"]

        # Outbound wire response budget on DemoticMCPServer caps full JSON-RPC wire <= max_response_bytes
        srv = DemoticMCPServer(tb, max_response_bytes=32768)
        resp = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "diagnose_pose",
                    "arguments": {"pose_id": "mel", "interface": "A_B", "detail": "full"},
                },
            }
        )
        assert resp is not None
        wire_bytes = len(json.dumps(resp, default=str).encode("utf-8"))
        assert wire_bytes <= 32768, f"Full JSON-RPC wire {wire_bytes:,} B exceeded 32768 B cap"
        text_out = resp["result"]["content"][0]["text"]
        assert len(text_out.encode("utf-8")) <= 32768
        parsed = json.loads(text_out)
        assert "_elided" in parsed and parsed["_elided"]["max_response_bytes"] == 32768

        # Artifact listing MCP resource exposes offloaded tables
        res_art = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": {"uri": "demotic://workspace/artifacts"},
            }
        )
        assert res_art is not None
        art_listing = json.loads(res_art["result"]["contents"][0]["text"])
        assert isinstance(art_listing, list)
        assert any(a["artifact_id"] == art_id for a in art_listing)

    def test_all_98_tools_precondition_and_handle_vocabulary_parity(self) -> None:
        """All pose-handle fields use single-source vocabulary and declare/enforce preconditions."""
        from demotic.agent.toolbox import (
            _PLURAL_POSE_HANDLE_FIELDS,
            _SINGLE_POSE_HANDLE_FIELDS,
        )

        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        tb.call("load_pose", {"path": str(PTC), "pose_id": "ptc"})
        input_handles = (
            {"pose_id"} | set(_SINGLE_POSE_HANDLE_FIELDS) | set(_PLURAL_POSE_HANDLE_FIELDS)
        )
        known_pose_fields = input_handles | {"output_pose_id"}
        preconds_by_name = {
            t["name"]: t.get("_meta", {}).get("io.demotic/preconditions", [])
            for t in tb.mcp_tools()
        }

        for tname in tb.tool_names:
            schema = tb._specs[tname].input_model
            fields = list(schema.model_fields.keys())
            for fname in fields:
                if "pose_id" in fname or "pose_" in fname:
                    assert fname in known_pose_fields, (
                        f"Tool {tname!r} uses non-canonical pose-handle field {fname!r}"
                    )
            if tname != "load_pose" and any(f in input_handles for f in fields):
                assert preconds_by_name[tname], (
                    f"Tool {tname!r} takes workspace pose handle(s) but declares empty preconditions"
                )

        # Explicitly verify previously unguarded tools now emit precondition_violation
        for tool_name, args in (
            ("explain_diff", {"before_pose_id": "NOPE_A", "after_pose_id": "NOPE_B"}),
            (
                "reconcile_chain_numbering",
                {"reference_pose_id": "ptc", "query_pose_id": "NOPE_Q"},
            ),
            (
                "certify_descriptor",
                {
                    "control_pose_ids": ["NOPE_C"],
                    "decoy_pose_ids": ["ptc"],
                    "metric": "dG_separated",
                },
            ),
            ("rerank_multimodel_candidates", {"candidate_pose_ids": {"a": "NOPE_M"}}),
        ):
            r = tb.call(tool_name, args)
            assert not r.ok and r.error_type == "PreconditionViolation", (tool_name, r)
            assert r.data.get("error_category") == "precondition_violation", (tool_name, r)

    def test_zero_arg_certifiers_never_return_certified(self) -> None:
        """All 65 exported certify_* functions refuse zero-arg default evaluations."""
        cert_fns = [
            n for n in sorted(dm.__all__) if n.startswith("certify_") and callable(getattr(dm, n))
        ]
        assert len(cert_fns) == 65
        for name in cert_fns:
            fn = getattr(dm, name)
            with pytest.raises((TypeError, ValueError)):
                fn()

        # Partial evidence triples also fail loud
        with pytest.raises(ValueError, match="mwc_L and ligand_x"):
            dm.certify_allosteric_coupling(mwc_L=10)
        with pytest.raises(ValueError, match="x_before, x_projected, feasible_ref"):
            dm.certify_pocs_projection(x_before=[0, 1])
        with pytest.raises(ValueError, match="cleft_center_dist_A, cleft_r1_A, cleft_r2_A"):
            dm.certify_glycan_shield_lean(cleft_center_dist_A=10)
        with pytest.raises(ValueError, match="ki_nM, substrate_conc, km_conc"):
            dm.certify_enzyme_bioavailability(ki_nM=10)

    def test_merkle_ledger_strict_empty_sth_refusal_two_arg_consistency_and_fraction_units(
        self, tmp_path: Path
    ) -> None:
        """MerkleExposureLedger.load() refuses uncheckpointed non-empty ledgers; RFC 6962 two-arg proofs & fraction_0_1 units work."""
        _priv, pub = generate_ed25519_keypair()
        rebuilt = MerkleExposureLedger(ledger_id="rebuilt_scrub")
        for i in range(1, 4):
            rebuilt.record_exposure(panel_name="p", query_id=f"q{i}", observed_delta=0.01 * i)

        # Two-arg RFC 6962 §2.1.2 consistency proofs between arbitrary valid tree sizes
        cp_1_2 = rebuilt.consistency_proof(1, 2)
        cp_2_3 = rebuilt.consistency_proof(2, 3)
        assert cp_1_2.old_size == 1 and cp_1_2.new_size == 2
        assert cp_2_3.old_size == 2 and cp_2_3.new_size == 3
        assert dm.verify_merkle_consistency_proof(cp_1_2) is True
        assert dm.verify_merkle_consistency_proof(cp_2_3) is True
        with pytest.raises(ValueError):
            rebuilt.consistency_proof(3, 2)
        with pytest.raises(ValueError):
            rebuilt.consistency_proof(1, 99)

        # Non-empty records with empty sth_log MUST be refused by default AND with public key
        scrub_path = rebuilt.save(tmp_path / "scrub.json")
        with pytest.raises(ValueError, match="empty sth_log"):
            MerkleExposureLedger.load(scrub_path)
        with pytest.raises(ValueError, match="empty sth_log"):
            MerkleExposureLedger.load(scrub_path, ed25519_public_key=pub)
        with pytest.raises(ValueError, match="empty sth_log"):
            MerkleExposureLedger.load(
                scrub_path,
                ed25519_public_key=pub,
                integrity_mode="allow_unsigned_empty_sth_log",
            )
        scratch_ok = MerkleExposureLedger.load(
            scrub_path, integrity_mode="allow_unsigned_empty_sth_log"
        )
        assert scratch_ok.size == 3

        # Bounded [0, 1] metrics declare unit='fraction_0_1' and get tight 0.002 claim-audit tolerance
        for mname in ("ipsae_min", "ipsae_max", "pdockq2", "ilis", "sc_value", "packstat"):
            assert METRIC_REGISTRY.get(mname).unit == "fraction_0_1"
        claim_drift = dm.audit_manuscript_claims(
            explicit_claims={"sc_value": 0.775},
            artifacts={"sc_value": 0.768},
        )
        assert claim_drift.all_verified is False


# ===========================================================================
# 7. Part VIII Deep Audit Regression Guards (Device Independence, Real CA
#    Restraints, Native Mobile Freezing, MS-14 Axis Enumeration, MCP 2025-06-18
#    + Byte Budgets, hash_pose/poses_equivalent, & Ignored-Parameter Refusals)
# ===========================================================================


class TestPartVIIIAuditFixesAndRegressionGuards:
    def test_pose_loading_and_oracles_are_device_independent(self) -> None:
        """All fixtures, Pose.from_sequence, Pose.to, and run_domain_oracle are bit-identical CPU vs CUDA."""
        import torch

        fixtures = sorted(FIXTURES.glob("*.pdb")) + sorted(FIXTURES.glob("*.cif"))
        assert len(fixtures) >= 8

        seq_cpu = dm.Pose.from_sequence("ACDEFGHIKLMNPQRSTVWY", device="cpu")
        seq_cpu2 = dm.Pose.from_sequence("ACDEFGHIKLMNPQRSTVWY", device="cpu")
        assert np.array_equal(seq_cpu.coords_numpy(), seq_cpu2.coords_numpy())
        assert dm.hash_pose(seq_cpu) == dm.hash_pose(seq_cpu2)

        brs_cpu = dm.Pose.from_file(BRS, device="cpu")
        ora_cpu = run_domain_oracle("interface_quality", pose=brs_cpu, config={"interface": "A_D"})
        ora_cpu2 = run_domain_oracle(
            "interface_quality", pose=brs_cpu.to("cpu"), config={"interface": "A_D"}
        )
        assert ora_cpu.input_digest == ora_cpu2.input_digest
        assert ora_cpu.artifact_digest == ora_cpu2.artifact_digest

        if not torch.cuda.is_available():
            return

        # Every experimental fixture matches bit-exactly across CPU and CUDA
        for path in fixtures:
            p_cpu = dm.Pose.from_file(path, device="cpu")
            p_gpu = dm.Pose.from_file(path, device="cuda")
            diff = float(np.abs(p_cpu.coords_numpy() - p_gpu.coords_numpy()).max())
            assert diff == 0.0, f"{path.name}: CPU vs CUDA max coord diff {diff}"
            assert list(p_cpu.to_atom_array().atom_name) == list(p_gpu.to_atom_array().atom_name)
            assert dm.hash_pose(p_cpu) == dm.hash_pose(p_gpu), f"{path.name}: hash_pose diverged"

        # from_sequence + Pose.to("cuda") -> Pose.to("cpu") bit-exact
        seq_gpu = dm.Pose.from_sequence("ACDEFGHIKLMNPQRSTVWY", device="cuda")
        assert float(np.abs(seq_cpu.coords_numpy() - seq_gpu.coords_numpy()).max()) == 0.0
        assert dm.hash_pose(seq_cpu) == dm.hash_pose(seq_gpu)
        seq_back = seq_gpu.to("cpu")
        assert np.array_equal(seq_cpu.coords_numpy(), seq_back.coords_numpy())
        assert dm.hash_pose(seq_cpu) == dm.hash_pose(seq_back)

        # Domain oracle input_digest and artifact_digest bit-exact across CPU and CUDA
        brs_gpu = dm.Pose.from_file(BRS, device="cuda")
        ora_gpu = run_domain_oracle("interface_quality", pose=brs_gpu, config={"interface": "A_D"})
        assert ora_cpu.input_digest == ora_gpu.input_digest
        assert ora_cpu.artifact_digest == ora_gpu.artifact_digest

    @pytest.mark.parametrize("engine", ["fastrelax", "openmm"])
    def test_ca_restraint_actually_restrains_in_every_engine_and_ledger_records_verified_state(
        self, engine: str, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        """constrain_ca=True must measurably restrain CA RMSD (<0.75x unrestrained) and log verified state."""
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        base = ubq.coords_numpy()
        ca_mask = np.asarray(ubq.to_atom_array().atom_name) == "CA"

        def _ca_rmsd(out: dm.Pose) -> float:
            d = np.linalg.norm(out.coords_numpy() - base, axis=1)
            return float(np.sqrt(np.mean(d[ca_mask] ** 2)))

        if engine == "fastrelax":
            m_on = dm.FastRelaxMover(
                num_repeats=1, cartesian=True, constrain_ca=True, ramp_constraints=False
            )
            m_off = dm.FastRelaxMover(num_repeats=1, cartesian=True, constrain_ca=False)
            out_on = m_on.apply(ubq)
            out_off = m_off.apply(ubq)
            assert m_on.last_constrain_ca_applied is True
            assert m_on.last_constraint_weight == pytest.approx(1.0)
            assert m_off.last_constrain_ca_applied is False
        else:
            capsys.readouterr()
            caplog.clear()
            m_on_omm = dm.OpenMMRelaxMover(
                restraint_atoms="ca",
                restraint_k_kcal_mol_a2=10.0,
                max_iterations=500,
                platform="CPU",
            )
            m_off_omm = dm.OpenMMRelaxMover(
                restraint_atoms="none", max_iterations=500, platform="CPU"
            )
            out_on = m_on_omm.apply(ubq)
            out_off = m_off_omm.apply(ubq)
            captured = capsys.readouterr()
            assert "Failed to resolve block type" not in captured.out + captured.err
            assert "Failed to resolve block type" not in caplog.text
            assert m_on_omm.last_restraint_applied is True
            assert m_on_omm.last_restraint_atom_count == int(ca_mask.sum())
            assert m_off_omm.last_restraint_applied is False

        rmsd_on = _ca_rmsd(out_on)
        rmsd_off = _ca_rmsd(out_off)
        assert rmsd_on < 0.75 * rmsd_off, (engine, rmsd_on, rmsd_off)

        # AgentToolbox.relax_pose records verified restraint metadata in the ledger
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        tb.call("load_pose", {"path": str(UBQ), "pose_id": "ubq"})
        r_rel = tb.call(
            "relax_pose",
            {
                "pose_id": "ubq",
                "engine": engine,
                "constrain_ca": True,
                "repeats": 1,
                "output_pose_id": f"ubq_{engine}",
            },
        )
        assert r_rel.ok is True
        assert r_rel.data["ledger_entry"]["params"]["constrain_ca_applied"] is True
        ledger_entry = [e for e in ws.ledger() if e["pose_id"] == f"ubq_{engine}"][-1]
        assert ledger_entry["params"]["constrain_ca_applied"] is True
        assert ledger_entry["params"]["constraint_weight"] > 0.0

    def test_mobile_selector_freezes_everything_outside_it(self) -> None:
        """mobile_selector must freeze unselected atoms (<1e-3 A) on single & batched Cartesian movers and refuse torsion FastRelax."""
        from demotic.movers.relax import _atom_mask_for_selector

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        sel = dm.ResidueIndexSelector(list(range(10)))
        mobile_mask = _atom_mask_for_selector(ubq, sel).cpu().numpy().astype(bool)
        assert mobile_mask.any() and (~mobile_mask).any()
        before = ubq.coords_numpy()

        # 1. CartesianMinMover
        out_min = dm.CartesianMinMover(max_iter=20, mobile_selector=sel).apply(ubq)
        d_min = np.linalg.norm(out_min.coords_numpy() - before, axis=1)
        assert float(d_min[~mobile_mask].max()) < 1e-3

        # 2. FastRelaxMover(cartesian=True) single AND batched
        fr = dm.FastRelaxMover(num_repeats=1, cartesian=True, mobile_selector=sel)
        out_fr = fr.apply(ubq)
        d_fr = np.linalg.norm(out_fr.coords_numpy() - before, axis=1)
        assert float(d_fr[~mobile_mask].max()) < 1e-3
        assert float(d_fr[mobile_mask].max()) > 1e-3

        batch = dm.PoseBatch.from_poses([ubq, ubq.clone()])
        out_batch = fr.apply_batch(batch).to_poses()
        for bp in out_batch:
            d_b = np.linalg.norm(bp.coords_numpy() - before, axis=1)
            assert float(d_b[~mobile_mask].max()) < 1e-3

        # 3. FastRelaxMover(cartesian=False, mobile_selector=...) refuses loudly
        with pytest.raises(ValueError, match="cartesian=True"):
            dm.FastRelaxMover(num_repeats=1, cartesian=False, mobile_selector=sel)

        # 4. DifferentiableOptimizeMover
        out_diff = dm.DifferentiableOptimizeMover(steps=5, lr=0.05, mobile_selector=sel).apply(ubq)
        d_diff = np.linalg.norm(out_diff.coords_numpy() - before, axis=1)
        assert float(d_diff[~mobile_mask].max()) < 1e-3

    def test_ms14_axis_enumeration_strict_metric_spec_and_canonical_void_packing(self) -> None:
        """MetricSpec refuses vacuous/invalid declarations, all 4 MS-14 axes execute, and canonical_frame toggles."""
        from collections import Counter
        from typing import get_args

        from demotic.validation.metrics_registry import InvarianceKind

        brs = dm.Pose.from_file(BRS, device="cpu")
        suite = dm.run_metamorphic_suite(brs, interface="A_D")
        assert suite.all_passed is True
        assert suite.n_unexpected_skips == 0
        assert suite.n_checks == 22
        kinds = Counter(r.invariance for r in suite.results)
        for kind in get_args(InvarianceKind):
            assert kinds[kind] > 0, f"InvarianceKind {kind!r} never exercised"

        base = METRIC_REGISTRY.get("clashscore")
        with pytest.raises(ValueError, match="universal invariances"):
            replace(base, name="bad_empty", invariant_under=())
        with pytest.raises(ValueError, match="universal invariances"):
            replace(base, name="bad_no_se3", invariant_under=("chain_permutation",))
        with pytest.raises(ValueError, match="spectator_chain_shift"):
            replace(
                base,
                name="bad_whole_pose_shift",
                scope="whole_pose",
                invariant_under=("se3_rigid", "spectator_chain_shift"),
            )
        with pytest.raises(ValueError, match="fraction_0_1"):
            replace(base, name="bad_unit", unit="fraction_0_1", typical_range=(0.0, 100.0))
        with pytest.raises(ValueError, match="default_veto_threshold"):
            replace(base, name="bad_veto", typical_range=(0.0, 10.0), default_veto_threshold=50.0)

        # compute_void_packing_score supports explicit canonical_frame=True/False
        vp_canon = dm.compute_void_packing_score(brs, canonical_frame=True)
        vp_raw = dm.compute_void_packing_score(brs, canonical_frame=False)
        assert 0.0 <= vp_canon.packstat <= 1.0 and 0.0 <= vp_raw.packstat <= 1.0

    def test_mcp_2025_06_18_protocol_pagination_structured_content_resource_links_and_byte_budgets(
        self,
    ) -> None:
        """Verify MCP 2025-06-18 negotiation, cursor pagination, outputSchema/structuredContent, resource_link, and byte budgets."""
        from demotic.agent.mcp_server import (
            MAX_MCP_RESPONSE_BYTES,
            MCP_PROTOCOL_VERSION,
            DemoticMCPServer,
        )

        assert MCP_PROTOCOL_VERSION == "2025-06-18"
        ws = dm.AgentWorkspace(default_device="cpu")
        tb = dm.AgentToolbox(ws)
        srv = DemoticMCPServer(tb)

        # 1. Protocol version negotiation (2025-06-18, 2025-03-26, 2024-11-05, unknown -> 2025-06-18)
        srv_2506 = DemoticMCPServer(tb)
        init_2506 = srv_2506.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        srv_2503 = DemoticMCPServer(tb)
        init_2503 = srv_2503.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            }
        )
        srv_2411 = DemoticMCPServer(tb)
        init_2411 = srv_2411.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        init_old = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "initialize",
                "params": {"protocolVersion": "2024-01-01"},
            }
        )
        assert init_2506 is not None and init_2506["result"]["protocolVersion"] == "2025-06-18"
        assert init_2503 is not None and init_2503["result"]["protocolVersion"] == "2025-03-26"
        assert init_2411 is not None and init_2411["result"]["protocolVersion"] == "2024-11-05"
        assert init_old is not None and init_old["result"]["protocolVersion"] == "2025-06-18"

        # 2. 2025-06-18 paginates by default (25 tools/page <= 48 KB compact, with outputSchema/_meta);
        #    legacy 2025-03-26 / 2024-11-05 strip 2025-06-18-only fields (unpaginated <= 100 KB compact).
        tl_p1 = srv_2506.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
        )
        assert tl_p1 is not None
        assert len(tl_p1["result"]["tools"]) == 25 and "nextCursor" in tl_p1["result"]
        assert len(json.dumps(tl_p1, separators=(",", ":"), default=str).encode("utf-8")) <= 48_000
        assert all("outputSchema" in t for t in tl_p1["result"]["tools"])

        for legacy_srv, req_id in ((srv_2503, 6), (srv_2411, 7)):
            tl_leg = legacy_srv.handle_message(
                {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}}
            )
            assert tl_leg is not None
            tl_leg_bytes = len(
                json.dumps(tl_leg, separators=(",", ":"), default=str).encode("utf-8")
            )
            assert tl_leg_bytes <= 100_000, (
                f"Legacy tools/list compact wire bloated to {tl_leg_bytes:,} B"
            )
            assert "nextCursor" not in tl_leg["result"]
            assert len(tl_leg["result"]["tools"]) == len(tb.tool_names)
            assert all(
                "outputSchema" not in t and "_meta" not in t for t in tl_leg["result"]["tools"]
            )

        # Full 2025-06-18 catalog (unpaginated opt-in via default_page_size=None)
        tl = DemoticMCPServer(tb, default_page_size=None).handle_message(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/list", "params": {}}
        )
        assert tl is not None
        tl_bytes = len(json.dumps(tl, separators=(",", ":"), default=str).encode("utf-8"))
        assert tl_bytes <= 235_000, f"2025-06-18 tools/list compact wire bloated to {tl_bytes:,} B"
        tools = tl["result"]["tools"]
        assert len(tools) == len(tb.tool_names)
        distinct_data_schemas = {
            json.dumps(t["outputSchema"]["properties"]["data"], sort_keys=True) for t in tools
        }
        assert len(distinct_data_schemas) >= 80, (
            f"outputSchema only has {len(distinct_data_schemas)} distinct data schemas"
        )
        by_name = {t["name"]: t for t in tools}
        assert "outputSchema" in by_name["diagnose_pose"]
        assert "io.demotic/preconditions" in by_name["diagnose_pose"]["_meta"]
        assert "title" in by_name["mint_publication_figure"]["inputSchema"]["properties"]
        assert (
            f"{len(ORACLE_REGISTRY)} registered domain oracles"
            in by_name["run_domain_oracle"]["description"]
        )
        assert "virtual_cell_codesign" in by_name["run_domain_oracle"]["description"]
        assert (
            f"{len(dm.THEOREM_REGISTRY)} Lean-4 theorem families"
            in by_name["get_capability_manifest"]["description"]
        )

        # 3. Cursor pagination walks every tool disjointly; bad cursor -> -32602
        seen: list[str] = []
        cursor: str | None = "0"
        while cursor is not None:
            pg = srv.handle_message(
                {"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {"cursor": cursor}}
            )
            assert pg is not None
            seen.extend(t["name"] for t in pg["result"]["tools"])
            cursor = pg["result"].get("nextCursor")
        assert seen == [t["name"] for t in tools]
        bad_cur = srv.handle_message(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/list", "params": {"cursor": "invalid!!"}}
        )
        assert bad_cur is not None and bad_cur["error"]["code"] == -32602

        # 4. Byte-budget ratchets on 1MEL
        tb.call("load_pose", {"path": str(FIXTURES / "1MEL.pdb"), "pose_id": "1MEL"})
        budgets = {
            "diagnose_pose": 30_000,
            "inspect_pose": 4_000,
            "score_pose": 4_000,
            "list_poses": 4_000,
            "analyze_interface": 24_000,
            "get_capability_manifest": 8_000,
        }
        for tool_name, budget in budgets.items():
            if tool_name in ("list_poses", "get_capability_manifest"):
                args: dict[str, object] = {}
            elif tool_name == "analyze_interface":
                args = {"pose_id": "1MEL", "interface": "A_B"}
            else:
                args = {"pose_id": "1MEL"}
            resp = tb.call(tool_name, args)
            assert resp.ok is True, f"{tool_name} failed: {resp.error_message}"
            sz = len(json.dumps(resp.to_dict(), default=str).encode("utf-8"))
            assert sz <= budget, f"{tool_name}: {sz:,} B exceeds {budget:,} B budget"

        # 5. structuredContent + wire cap <= max_response_bytes + sized resource_link + ranged resources/read
        sum_msg = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {"name": "diagnose_pose", "arguments": {"pose_id": "1MEL"}},
            }
        )
        assert sum_msg is not None and "structuredContent" in sum_msg["result"]
        assert len(json.dumps(sum_msg, default=str).encode("utf-8")) <= MAX_MCP_RESPONSE_BYTES
        sum_links = [b for b in sum_msg["result"]["content"] if b.get("type") == "resource_link"]
        assert len(sum_links) >= 1 and sum_links[0]["uri"].startswith(
            "demotic://workspace/artifacts/"
        )
        assert isinstance(sum_links[0].get("size"), int) and sum_links[0]["size"] > 0

        big = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "diagnose_pose",
                    "arguments": {"pose_id": "1MEL", "detail": "full"},
                },
            }
        )
        assert big is not None
        assert len(json.dumps(big, default=str).encode("utf-8")) <= MAX_MCP_RESPONSE_BYTES
        parsed_big = json.loads(big["result"]["content"][0]["text"])
        assert parsed_big["_elided"]["fields"], "elision must name dropped fields"
        assert (
            big["result"]["structuredContent"]["_elided"]["fields"]
            == parsed_big["_elided"]["fields"]
        )
        big_links = [b for b in big["result"]["content"] if b.get("type") == "resource_link"]
        assert len(big_links) >= 1 and isinstance(big_links[0].get("size"), int)
        # Reassemble elided artifact losslessly via bounded ranged resources/read
        chunks: list[str] = []
        off = 0
        while True:
            deref = srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "resources/read",
                    "params": {"uri": big_links[0]["uri"], "offset": off},
                }
            )
            assert deref is not None
            rres = deref["result"]
            assert rres["returnedBytes"] <= MAX_MCP_RESPONSE_BYTES
            chunks.append(rres["contents"][0]["text"])
            if rres["nextOffset"] is None:
                break
            off = int(rres["nextOffset"])
        art_doc = json.loads("".join(chunks))
        assert (
            art_doc["kind"] == "mcp_elided_field" and art_doc["payload"]["tool"] == "diagnose_pose"
        )

        tmpl = srv.handle_message(
            {"jsonrpc": "2.0", "id": 23, "method": "resources/templates/list", "params": {}}
        )
        assert tmpl is not None
        assert (
            tmpl["result"]["resourceTemplates"][0]["uriTemplate"]
            == "demotic://workspace/artifacts/{artifact_id}"
        )

    def test_hash_pose_poses_equivalent_fallback_bijection_and_ignored_param_guards(
        self, tmp_path: Path
    ) -> None:
        """Verify hash_pose/poses_equivalent, coordinate-matching fallback bijection, ignored-param refusals, and LICENSE."""
        import shutil

        import torch

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        # 1. hash_pose decimals salt + poses_equivalent tolerance semantics
        assert dm.hash_pose(ubq, decimals=3) != dm.hash_pose(ubq, decimals=4)
        jitter_small = ubq.with_coords(ubq.coords + 5e-4)
        jitter_large = ubq.with_coords(ubq.coords + 2e-3)
        assert dm.poses_equivalent(ubq, jitter_small, atol=1e-3) is True
        assert dm.poses_equivalent(ubq, jitter_large, atol=1e-3) is False

        # 2. Synthetic renamed-atom triggers coordinate-matching fallback bijection with exact counter == 1
        ubq_fb = ubq.clone()
        arr_mut = ubq_fb.to_atom_array()
        arr_mut.atom_name[0] = "ZZ9"
        ubq_fb._cached_atom_array = arr_mut
        ubq_fb._cached_atom_to_stack = None
        ubq_fb._cached_stack_to_atom = None
        ubq_fb._cached_is_identity_order = None
        ubq_fb._n_atoms_matched_by_coord = 0
        ubq_fb._ensure_atom_order_maps()
        assert ubq_fb.n_atoms_matched_by_coordinate == 1
        assert float(np.abs(ubq_fb.coords_numpy() - ubq.coords_numpy()).max()) == 0.0

        # 3. DirectoryPredictorBackend refuses mismatched monomer/complex sequences and warns on seed != 42
        pred_dir = tmp_path / "cached_ubq"
        pred_dir.mkdir()
        shutil.copy(UBQ, pred_dir / "model_0.pdb")
        dir_be = dm.DirectoryPredictorBackend(pred_dir, source_format="boltz", family="boltz")
        with pytest.raises(ValueError, match="first mismatch at 1-based position"):
            dir_be.predict_monomer("A" * 20, device="cpu")
        with pytest.raises(ValueError, match="does not match requested chains"):
            dir_be.predict_complex({"Z": ubq.sequence("A")}, device="cpu")
        with pytest.warns(UserWarning, match="seed=7"):
            ok_pc = dir_be.predict_monomer(ubq.sequence("A"), seed=7, device="cpu")
        assert ok_pc.pose.n_residues == ubq.n_residues

        # 4. DirectoryProposalAdapter refuses non-empty constraints and warns on seed != 42
        adapter = dm.DirectoryProposalAdapter([UBQ], device="cpu")
        with pytest.raises(ValueError, match="cannot enforce constraints"):
            adapter.generate(round_id=0, n_candidates=1, constraints={"protected": ["A:1"]})
        with pytest.warns(UserWarning, match="seed=9"):
            props = adapter.generate(round_id=0, n_candidates=1, seed=9)
        assert len(props) == 1

        # 5. TorchCallableMLIPBackend refuses nonzero total_charge
        tbe = dm.TorchCallableMLIPBackend(
            lambda _z, x: 0.5 * torch.sum(x * x), name="neutral_only", device="cpu"
        )
        with pytest.raises(ValueError, match="total_charge=2"):
            tbe.evaluate(
                np.array([6, 6], dtype=np.int64),
                np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float64),
                total_charge=2,
            )

        # 6. MerkleExposureLedger.load type-checks expected_prior_sth (rejects raw hex strings with TypeError)
        ledger = MerkleExposureLedger(ledger_id="type_guard")
        ledger.record_exposure(panel_name="p", query_id="q1", observed_delta=0.1)
        ledger.signed_tree_head()
        lpath = ledger.save(tmp_path / "ledger.json")
        bad_sth: Any = "deadbeef"
        with pytest.raises(TypeError, match="SignedTreeHead"):
            MerkleExposureLedger.load(lpath, expected_prior_sth=bad_sth)

        # 7. LICENSE carries the preceding-month revenue measurement clause
        lic_text = (Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8")
        assert (
            "immediately preceding" in lic_text
            and "below the threshold in the preceding month" in lic_text
        )
