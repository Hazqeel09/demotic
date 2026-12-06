"""Demotic v0.17.1 External-Oracle, Metamorphic (MS-7), Cryptographic, Epistemic, and Moonshot Test Suite.

Non-tautological verification suite covering:
1. External independent oracles (IETF RFC 8032 §7.1 Ed25519 test vectors, FreeSASA direct API,
   SciPy `nct`/`t`/`fisher_exact`/`false_discovery_control`, Lawrence & Colman 2PTC tight anchor).
2. MS-7 declared metamorphic contracts (SE(3) rotation/translation, atom/CSR permutation,
   chain-order symmetry, distant-chain decoupling, PDB<->mmCIF<->.pdb.gz round-trip).
3. Step 1-6 security, sandbox, Ed25519 DSSE tri-state attestation, MS-4 epistemic lattice,
   MS-9 CellGemma baselines & LOTO, 68/68 Lean 4.34.1 + 20 live `#print axioms` invariants,
   MS-1/2/5/6/8/10 capabilities, and physics/steering/electrostatics/stability/MD fixes.
"""

from __future__ import annotations

import gzip
import io
import json
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import nct
from scipy.stats import t as t_dist

import demotic as dm
from demotic.agent.mcp_server import DemoticMCPServer
from demotic.analysis.solvation import _asp_for_atom
from demotic.design.cellgemma import (
    CellSentence,
    DifferentialExpressionShift,
    PerturbationSpec,
    codesign_virtual_cell_to_structure,
    evaluate_perturbation_benchmark_matrix,
)
from demotic.dynamics.md import DynamicsRunner
from demotic.planning.policy import SelectionPolicy, accept_improvement
from demotic.scoring.mlip import AnalyticalNonbondedBackend, audit_conservative_forces
from demotic.steer.steering import PhysicsSteeringGuide, differentiable_sap_loss
from demotic.theorems.base import _lean_source_is_clean, _strip_lean_comments
from demotic.theorems.moonshot_v171 import _noncentral_t_power, _student_t_ppf_upper
from demotic.validation.consensus import PredictorConsensusReport

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
UBQ = FIXTURES / "1UBQ.pdb"
BRS = FIXTURES / "1BRS.pdb"
HSG = FIXTURES / "1HSG.cif"


# ===========================================================================
# 1. External Independent Oracles
# ===========================================================================


class TestExternalOracles:
    def test_rfc8032_section_7_1_ed25519_vectors_and_dsse_domain_separation(self) -> None:
        """Bit-exact verification against official IETF RFC 8032 §7.1 test vectors 1, 2, and 3."""
        # Vector 1 (empty message)
        sk1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        pk1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        sig1 = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        assert dm.ed25519_public_key_from_private(sk1) == pk1.hex()
        assert dm.ed25519_sign(b"", sk1) == sig1
        assert dm.ed25519_verify(b"", sig1, pk1) is True
        assert dm.ed25519_verify(b"x", sig1, pk1) is False

        # Vector 2 (1-byte message 0x72)
        sk2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        pk2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        sig2 = bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )
        assert dm.ed25519_public_key_from_private(sk2) == pk2.hex()
        assert dm.ed25519_sign(b"\x72", sk2) == sig2
        assert dm.ed25519_verify(b"\x72", sig2, pk2) is True

        # Vector 3 (2-byte message 0xaf82)
        sk3 = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
        pk3 = bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
        sig3 = bytes.fromhex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        )
        assert dm.ed25519_public_key_from_private(sk3) == pk3.hex()
        assert dm.ed25519_sign(b"\xaf\x82", sk3) == sig3
        assert dm.ed25519_verify(b"\xaf\x82", sig3, pk3) is True

        # Cross-artifact DSSE domain separation prevents replay between artifact types
        env = dm.sign_dsse_envelope(
            b'{"ok":true}', private_key=sk1, artifact_domain="demotic.mintfig.v1"
        )
        ok_same, _, _ = dm.verify_dsse_envelope(
            env, public_key=pk1, expected_artifact_domain="demotic.mintfig.v1"
        )
        ok_cross, _, _ = dm.verify_dsse_envelope(
            env, public_key=pk1, expected_artifact_domain="demotic.ro_crate.v1"
        )
        assert ok_same is True and ok_cross is False

    def test_freesasa_direct_oracle_and_scipy_nct_oracle(self) -> None:
        """Cross-check Demotic SASA vs raw FreeSASA and pure-NumPy nct power vs scipy.stats.nct."""
        import freesasa

        freesasa.setVerbosity(freesasa.nowarnings)
        ubq = dm.Pose.from_file(UBQ, device="cpu")
        dm_sasa = dm.compute_sasa(ubq)
        raw_res = freesasa.calc(freesasa.Structure(str(UBQ)))
        raw_total = float(raw_res.totalArea())
        rel_diff = abs(dm_sasa.total - raw_total) / max(raw_total, 1.0)
        assert rel_diff < 0.05, (
            f"SASA mismatch vs direct FreeSASA: demotic={dm_sasa.total}, raw={raw_total}"
        )

        # Pure-NumPy noncentral-t power & Student-t critical value vs SciPy
        for df in (1, 2, 5, 29, 58):
            for alpha in (0.05, 0.005):
                c_ours = _student_t_ppf_upper(alpha, df)
                c_sp = float(t_dist.isf(alpha, df))
                assert abs(c_ours - c_sp) / max(1.0, abs(c_sp)) < 1e-10
                p_ours = _noncentral_t_power(3.2, df, c_ours)
                p_sp = float(nct.sf(c_sp, df, 3.2))
                assert abs(p_ours - p_sp) < 1e-7

    def test_lawrence_colman_2ptc_tight_anchor_and_ms6_interval_containment(self) -> None:
        """2PTC Sc tight literature anchor [0.755, 0.775] + MS-6 outward-rounded interval enclosure."""
        ptc = dm.Pose.from_file(PTC, device="cpu")
        sci = dm.certify_sc_interval(
            ptc, "E", "I", coord_precision_A=1e-3, n_perturbations=4, seed=42
        )
        assert 0.755 <= sci.sc_point <= 0.775
        assert sci.sc_lower <= sci.sc_point <= sci.sc_upper
        assert sci.clears_threshold(0.65) == "certified_above"
        assert sci.clears_threshold(0.95) == "certified_below"
        assert dm.verify_theorem_certificate_provenance(sci.precision_certificate) is True
        rng = np.random.default_rng(101)
        for _ in range(3):
            pert = ptc.coords + torch.tensor(
                rng.uniform(-1e-3, 1e-3, tuple(ptc.coords.shape)), dtype=ptc.coords.dtype
            )
            sc_p = dm.compute_shape_complementarity(ptc.with_coords(pert), "E", "I").sc
            assert sci.sc_lower <= sc_p <= sci.sc_upper


# ===========================================================================
# 2. MS-7 Declared Metamorphic Contracts
# ===========================================================================


class TestMetamorphicContractsMS7:
    def test_se3_rigid_motion_invariance_across_core_physics(self) -> None:
        """Proper rotation R in SO(3) + translation t leaves Sc, SASA, RMSD, TM, lDDT, H-bonds, electrostatics, beta2016 invariant."""
        ptc = dm.Pose.from_file(PTC, device="cpu")
        # Construct deterministic proper rotation matrix det(R) = +1 via QR
        rng = np.random.default_rng(2026)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t_vec = np.array([47.3, -19.2, 83.1], dtype=np.float64)

        coords_np = ptc.coords.detach().cpu().numpy().astype(np.float64)
        rot_coords = coords_np @ q.T + t_vec
        ptc_se3 = ptc.with_coords(torch.tensor(rot_coords, dtype=ptc.coords.dtype))

        assert dm.compute_rmsd(ptc, ptc_se3) < 1e-4
        assert dm.compute_tm_score(ptc, ptc_se3) > 0.9999
        lddt_val, _ = dm.compute_lddt(ptc, ptc_se3)
        assert lddt_val > 0.9999
        assert (
            abs(
                dm.compute_shape_complementarity(ptc, "E", "I").sc
                - dm.compute_shape_complementarity(ptc_se3, "E", "I").sc
            )
            < 2e-3
        )
        assert (
            abs(dm.compute_sasa(ptc).total - dm.compute_sasa(ptc_se3).total)
            / dm.compute_sasa(ptc).total
            < 2e-3
        )
        assert len(dm.find_hbonds(ptc)) == len(dm.find_hbonds(ptc_se3))
        el0 = dm.analyze_electrostatics(ptc, interface="E_I")
        el1 = dm.analyze_electrostatics(ptc_se3, interface="E_I")
        assert abs(el0.total_screened_coulomb_kcal_mol - el1.total_screened_coulomb_kcal_mol) < 1e-4
        sfxn = dm.ScoreFunction.beta2016(device="cpu", param_db=ptc.param_db)
        assert abs(sfxn.score(ptc) - sfxn.score(ptc_se3)) < 1e-2

    def test_chain_order_symmetry_and_distant_chain_decoupling(self) -> None:
        """Swapping E_I <-> I_E is exact; shifting chain I by +100 A zeroes interface interactions."""
        ptc = dm.Pose.from_file(PTC, device="cpu")
        assert (
            abs(
                dm.compute_shape_complementarity(ptc, "E", "I").sc
                - dm.compute_shape_complementarity(ptc, "I", "E").sc
            )
            < 1e-9
        )
        el_ei = dm.analyze_electrostatics(ptc, interface="E_I")
        el_ie = dm.analyze_electrostatics(ptc, interface="I_E")
        assert el_ei.interface_screened_coulomb_kcal_mol is not None
        assert el_ie.interface_screened_coulomb_kcal_mol is not None
        assert (
            abs(
                el_ei.interface_screened_coulomb_kcal_mol
                - el_ie.interface_screened_coulomb_kcal_mol
            )
            < 1e-9
        )

        # Translate chain I by +100 A
        arr = ptc.to_atom_array()
        shifted = arr.copy()
        shifted.coord[shifted.chain_id == "I"] += np.array([100.0, 0.0, 0.0], dtype=np.float32)
        ptc_far = dm.Pose.from_atom_array(shifted, device="cpu", no_opt_h=True)
        el_far = dm.analyze_electrostatics(ptc_far, interface="E_I")
        assert el_far.interface_screened_coulomb_kcal_mol == pytest.approx(0.0, abs=1e-9)

    def test_unsorted_csr_canonicalization_and_format_roundtrip(self, tmp_path: Path) -> None:
        """Unsorted CSR exclusions match sorted CSR identically; PDB -> mmCIF -> .pdb.gz round-trip preserves geometry."""
        from demotic.native import compute_native_clashscore

        coords = np.array(
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.5, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64
        )
        radii = np.array([1.7, 1.7, 1.7, 1.7], dtype=np.float64)
        is_ph = np.zeros(4, dtype=bool)
        is_pa = np.zeros(4, dtype=bool)
        indptr = np.array([0, 2, 3, 4, 4], dtype=np.int32)
        idx_sorted = np.array([1, 2, 0, 0], dtype=np.int32)
        idx_unsorted = np.array([2, 1, 0, 0], dtype=np.int32)
        r_s = compute_native_clashscore(coords, radii, is_ph, is_pa, indptr, idx_sorted)
        r_u = compute_native_clashscore(coords, radii, is_ph, is_pa, indptr, idx_unsorted)
        assert r_s.n_clashes == r_u.n_clashes and r_s.clashscore == r_u.clashscore

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        cif_p = tmp_path / "ubq.cif"
        ubq.save(cif_p)
        ubq_cif = dm.Pose.from_file(cif_p, device="cpu", no_opt_h=True)
        pdb_gz = tmp_path / "ubq.pdb.gz"
        with gzip.open(pdb_gz, "wt", encoding="utf-8") as fh:
            fh.write(ubq_cif.to_pdb_string())
        ubq_gz = dm.Pose.from_file(pdb_gz, device="cpu", no_opt_h=True)
        assert ubq.n_residues == ubq_cif.n_residues == ubq_gz.n_residues
        assert dm.compute_rmsd(ubq, ubq_gz) < 2e-3


# ===========================================================================
# 3. Security, Sandbox, C++, and Crash Hardening
# ===========================================================================


class TestSecurityAndHardening:
    def test_snapshot_sandbox_tamper_and_mcp_json_dos_guards(self, tmp_path: Path) -> None:
        """Snapshot refuses non-empty non-snapshot dirs and detects ledger tampering; MCP handles NaN/deep JSON."""
        ws = dm.AgentWorkspace(default_device="cpu", sandbox_root=tmp_path)
        ws.register(dm.Pose.from_file(UBQ, device="cpu"), pose_id="ubq")

        # Refuse overwriting non-empty non-snapshot dir
        rogue = tmp_path / "important_data"
        rogue.mkdir()
        (rogue / "notes.txt").write_text("keep me", encoding="utf-8")
        with pytest.raises((PermissionError, ValueError), match="non-empty"):
            ws.save_snapshot(rogue)

        # Refuse targeting sandbox_root itself
        with pytest.raises((PermissionError, ValueError), match="sandbox"):
            ws.save_snapshot(tmp_path)

        # Valid save -> tamper ledger -> load(verify_hashes=True) MUST fail
        snap_dir = tmp_path / "snap_ok"
        ws.save_snapshot(snap_dir)
        meta_p = snap_dir / "workspace.json"
        meta_orig = json.loads(meta_p.read_text(encoding="utf-8"))
        meta = json.loads(json.dumps(meta_orig))
        meta["ledger"][0]["operation"] = "tampered_op"
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="chain|integrity|tamper|hash"):
            dm.AgentWorkspace.load_snapshot(snap_dir, sandbox_root=tmp_path, verify_hashes=True)

        # Stripping ledger_head_sha256 MUST ALSO fail (no legacy escape hatch)
        meta_stripped = {k: v for k, v in meta_orig.items() if k != "ledger_head_sha256"}
        meta_p.write_text(json.dumps(meta_stripped), encoding="utf-8")
        with pytest.raises(ValueError, match="ledger_head_sha256"):
            dm.AgentWorkspace.load_snapshot(snap_dir, sandbox_root=tmp_path, verify_hashes=True)

        # MCP JSON-RPC rejects NaN and huge integer DoS cleanly with -32700 (no uncaught crash!)
        tb = dm.AgentToolbox(ws)
        srv = DemoticMCPServer(tb)
        raw_in = (
            '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"x":NaN}}\n'
            '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"x":' + ("9" * 5000) + "}}\n"
        )
        out_buf = io.StringIO()
        srv.serve_stdio(in_stream=io.StringIO(raw_in), out_stream=out_buf)
        resps = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
        assert len(resps) == 2
        assert all(r["error"]["code"] == -32700 for r in resps)

    def test_native_validation_cyd_scanner_and_cli_module_entrypoint(self) -> None:
        """C++ guards reject bad mol_ids/probes; AlanineScanner skips disulfide CYD; `python -m demotic info` works."""
        from demotic.native import compute_connolly_sc

        coords = np.array([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]], dtype=np.float64)
        radii = np.array([1.7, 1.7], dtype=np.float64)
        with pytest.raises(ValueError, match="mol_ids"):
            compute_connolly_sc(coords, radii, np.array([0, 2], dtype=np.int32))
        with pytest.raises(ValueError, match="separation_cutoff"):
            compute_connolly_sc(
                coords, radii, np.array([0, 1], dtype=np.int32), separation_cutoff=50.0
            )

        ptc = dm.Pose.from_file(PTC, device="cpu")
        scanner = dm.AlanineScanner(interface="E_I", n_replicates=1)
        res = scanner.scan(ptc)
        assert len(res) >= 1 and len(scanner.last_skipped_disulfides) >= 1

        proc = subprocess.run(
            [sys.executable, "-m", "demotic", "info"], capture_output=True, text=True, timeout=30
        )
        assert proc.returncode == 0 and dm.__version__ in proc.stdout


# ===========================================================================
# 4. Epistemic Lattice (MS-4), Attestation (MS-3), CellGemma & LOTO (MS-9)
# ===========================================================================


class TestEpistemicAttestationAndCellGemma:
    def test_ms4_epistemic_lattice_and_anti_proof_laundering(self) -> None:
        """Evidence lattice obeys meet laws, blocks ordinal->continuous arithmetic, and downgrades laundered certs."""
        e_ord = dm.Evidence(
            value=1.5,
            label=dm.EpistemicLabel(
                fidelity="rank_ordinal",
                validation_scope="unvalidated",
                unit="rank_ordinal",
                source_method="rank_only",
            ),
        )
        with pytest.raises(dm.EpistemicTypeError):
            e_ord.exp2_fold_change(10.0)

        e_faith = dm.Evidence(
            value=2.0,
            label=dm.EpistemicLabel(
                fidelity="faithful",
                validation_scope="retrospective_held_out",
                unit="log2fc",
                source_method="exp_ctrl",
            ),
        )
        # Continuous arithmetic on rank_ordinal Evidence MUST fail loud
        with pytest.raises(dm.EpistemicTypeError):
            e_faith.combine(e_ord, lambda a, b: a + b)

        e_approx = dm.Evidence(
            value=1.5,
            label=dm.EpistemicLabel(
                fidelity="approximate",
                validation_scope="unvalidated",
                unit="log2fc",
                source_method="approx_model",
            ),
        )
        combined = e_faith.combine(e_approx, lambda a, b: a + b)
        assert combined.label.fidelity == "approximate"
        assert combined.label.validation_scope == "unvalidated"
        assert combined.label.unit == "log2fc"

        # Incompatible physical units MUST ALSO fail loud
        e_reu = dm.Evidence(
            value=1.0,
            label=dm.EpistemicLabel(
                fidelity="faithful",
                validation_scope="retrospective_held_out",
                unit="REU",
                source_method="beta2016",
            ),
        )
        with pytest.raises(dm.EpistemicTypeError):
            e_faith.combine(e_reu, lambda a, b: a + b)

        # Anti-proof-laundering + tamper-evident certificate content hash
        c = dm.certify_fwer_draws(n_designs=10, sigma=0.1, margin=0.25, observed_draws=6)
        assert c.verdict == "certified" and dm.verify_theorem_certificate_provenance(c) is True
        forged = replace(c, verdict="impossible", bound_value=-1.0)
        assert dm.verify_theorem_certificate_provenance(forged) is False
        retagged = dm.tag_certificate_input_epistemics(
            c, input_fidelity="approximate", reason="proxy"
        )
        assert (
            retagged.verdict == "warning" and retagged.epistemic_status == "heuristic_input_bound"
        )
        assert dm.verify_theorem_certificate_provenance(retagged) is True

    def test_ms9_cellgemma_ordinal_guard_mandatory_baselines_and_loto(self, tmp_path: Path) -> None:
        """Rank-only shifts cannot enter continuous codesign; VCC benchmark includes mandatory baselines; LOTO detects dominance."""
        rank_shift = DifferentialExpressionShift(
            perturbation_name="MYC_KO",
            perturbation_class="genetic_ko",
            cell_type="tumor",
            backend_name="cellgemma_rank_only",
            ranked_residual_tokens=("MYC", "TP53"),
            residual_lfc={"MYC": -1.2, "TP53": 0.4},
            baseline_mean_shift_lfc={},
            total_lfc={"MYC": -1.2, "TP53": 0.4},
            post_expression_tpm={},
            upregulated_genes=(("TP53", 0.4),),
            downregulated_genes=(("MYC", -1.2),),
            activated_resistance_pathways=(),
            antigen_presentation_delta_lfc=0.0,
            summary="rank-only shift",
            is_continuous_lfc=False,
        )
        with pytest.raises(dm.EpistemicTypeError):
            rank_shift.require_continuous_lfc(context="codesign_virtual_cell_to_structure")

        class _RankOnlyVC:
            def predict_shift(
                self, cell: CellSentence, pert: PerturbationSpec
            ) -> DifferentialExpressionShift:
                return rank_shift

        cell = CellSentence(
            cell_type="tumor",
            tissue="lung",
            donor_id="d1",
            ordered_genes=("MYC", "TP53"),
            expression_tpm={"MYC": 50.0, "TP53": 20.0},
        )
        healthy = {
            "heart": CellSentence(
                cell_type="cardiomyocyte",
                tissue="heart",
                donor_id="d1",
                ordered_genes=("MYC", "TP53"),
                expression_tpm={"MYC": 5.0, "TP53": 20.0},
            )
        }
        with pytest.raises(dm.EpistemicTypeError):
            codesign_virtual_cell_to_structure(
                target_gene="MYC",
                tumor_cell=cell,
                healthy_vital_cells=healthy,
                target_blockade_perturbation=PerturbationSpec(
                    name="MYC_KO", perturbation_class="genetic_ko", target_genes=("MYC",)
                ),
                backend=_RankOnlyVC(),
            )

        # Matrix benchmark with mandatory baselines + additive combo baseline
        rng = np.random.default_rng(17)
        true_m = rng.normal(0.0, 1.0, size=(8, 12))
        pred_m = true_m + rng.normal(0.0, 0.15, size=(8, 12))
        perts = ["A", "B", "A+B", "C", "D", "E", "F", "G"]
        feats = rng.normal(size=(8, 4))
        rep = evaluate_perturbation_benchmark_matrix(
            observed_matrix=true_m,
            predicted_matrix=pred_m,
            perturbation_names=perts,
            gene_names=[f"G{i}" for i in range(12)],
            perturbation_features=feats,
        )
        assert "population_mean_loo" in rep.baseline_raw_pearson
        assert "zero_change" in rep.baseline_raw_pearson
        assert "additive_combination" in rep.baseline_raw_pearson
        assert "ridge_linear_loo" in rep.baseline_raw_pearson
        assert rep.beats_strongest_baseline is True

        # MS-9 Leave-One-Target-Out dominance audit (catches 1-target benchmark dominance)
        loto = dm.audit_leave_one_target_out(
            {"t_giant": (25, 30), "t2": (1, 20), "t3": (1, 20), "t4": (0, 20)}
        )
        assert loto.passed is False and loto.dominant_target == "t_giant"
        assert loto.dominant_target_pass_share > 0.90 and loto.min_loto_pass_rate < 0.05

        # MS-3 Ed25519 DSSE tri-state attestation + extra-file rejection on RO-Crate
        priv, pub = dm.generate_ed25519_keypair()
        pkg = dm.export_reproduction_package(
            tmp_path / "study",
            structure_path=UBQ,
            interface=None,
            run_reference_checks=False,
            package_name="test_ed",
            ed25519_private_key=priv,
        )
        pkg_dir = Path(pkg.package_dir)
        ver_ok = dm.verify_reproduction_package(pkg_dir, ed25519_public_key=pub)
        assert ver_ok.verification_status == "attested_asymmetric" and ver_ok.reproduced is True
        # Inject unrecorded extra file -> MUST fail verification!
        (pkg_dir / "evil.sh").write_text("echo pwn", encoding="utf-8")
        ver_bad = dm.verify_reproduction_package(pkg_dir, ed25519_public_key=pub)
        assert ver_bad.reproduced is False and ver_bad.verification_status == "failed"
        (pkg_dir / "evil.sh").unlink()

        # Stripping ro_crate_sha256 from manifest -> MUST fail verification (no legacy skip)!
        mp = pkg_dir / "manifest.json"
        mobj = json.loads(mp.read_text(encoding="utf-8"))
        mobj.pop("ro_crate_sha256", None)
        mp.write_text(json.dumps(mobj), encoding="utf-8")
        ver_nocrate = dm.verify_reproduction_package(pkg_dir)
        assert ver_nocrate.reproduced is False and ver_nocrate.verification_status == "failed"


# ===========================================================================
# 5. 68 Vendored Lean Proofs, MS-1/2/5/8/10 & Statistical Fixes
# ===========================================================================


class TestLean68AndStatisticalMoonshots:
    def test_68_vendored_lean_20_live_invariants_and_scanner_hardening(self) -> None:
        """68/68 Lean proofs + 20 live `#print axioms` invariants + comment/escape scanner hardening."""
        vp = dm.verify_all_vendored_lean_proofs()
        assert vp["all_verified"] is True and vp["n_families_verified"] == 68
        assert vp["total_theorems_verified"] == 693 and vp["total_declarations_verified"] == 949

        lk = dm.verify_local_lean_invariants()
        assert lk["sha256_ok"] is True and lk["clean_tokens"] is True and lk["n_invariants"] == 20
        if lk.get("lean_available"):
            assert lk["verified"] is True and lk["axioms_ok"] is True and lk["version_ok"] is True

        # Scanner hardening: unterminated block comment & escape tokens rejected; string-literal "--" allowed
        with pytest.raises(ValueError, match="Unterminated"):
            _strip_lean_comments("theorem x : True := by /- never closed")
        assert (
            _lean_source_is_clean(
                'def s := "-- not a comment" /- comment -/ \n theorem ok : True := trivial'
            )
            is True
        )
        for bad in (
            "theorem t : True := by decide +native",
            "opaque bad : Nat",
            "import Lean\ntheorem t : True := trivial",
            '@[extern "c_fn"] def f : Nat := 0',
        ):
            assert _lean_source_is_clean(bad) is False, f"Scanner failed to catch: {bad}"

    def test_ms1_ms2_ms5_ms8_ms10_certifiers_and_merkle_ledger(self, tmp_path: Path) -> None:
        """End-to-end verification of MS-1, MS-2 (Merkle + Ed25519 STH), MS-5, MS-8, MS-10."""
        # MS-1: fresh-59 impossible at M=1.0, delta=0.05; Jurkat n=280 attainable
        c59 = dm.certify_attainability(
            effect_size=0.05, sigma=0.05, n_samples=59, alpha="0.05", max_abs_delta=1.0
        )
        assert c59.verdict == "impossible" and dm.verify_theorem_certificate_provenance(c59)
        cj = dm.certify_attainability(
            effect_size=0.0699, sigma=0.18, n_samples=280, alpha="0.05", max_abs_delta=2.0
        )
        assert cj.verdict == "certified" and dm.verify_theorem_certificate_provenance(cj)

        # MS-2: RFC 6962 Merkle inclusion & consistency proofs + Ed25519 STH + rewrite rejection
        priv, pub = dm.generate_ed25519_keypair()
        ledger = dm.MerkleExposureLedger(ledger_id="holdout_v171")
        for i in range(1, 10):
            ledger.record_exposure(panel_name="fresh59", query_id=f"q{i}", observed_delta=0.002 * i)
        sth9 = ledger.signed_tree_head(ed25519_private_key=priv)
        ok_sth, status_sth = sth9.verify_signature(pub)
        assert ok_sth is True and status_sth == "attested_asymmetric"
        for idx in range(9):
            assert dm.verify_merkle_inclusion_proof(ledger.inclusion_proof(idx)) is True
        ledger.record_exposure(panel_name="fresh59", query_id="q10", observed_delta=0.02)
        assert dm.verify_merkle_consistency_proof(ledger.consistency_proof(9)) is True
        lpath = ledger.save(tmp_path / "exp_ledger.json")
        reloaded = dm.MerkleExposureLedger.load(lpath, expected_prior_sth=sth9)
        assert reloaded.size == 10

        # MS-5: Surrogate paradox refusal + 4-pt reversal witness + e-BH
        sp_ref = dm.certify_surrogate_paradox_gate(0.7, 0.7)
        assert sp_ref.verdict == "refused" and sp_ref.metrics["reversal_witness_4pt"] is not None
        sp_ok = dm.certify_surrogate_paradox_gate(0.8, 0.8)
        assert sp_ok.verdict == "certified" and sp_ok.bound_value > 0.27
        ebh = dm.e_bh_discoveries({"h1": 50.0, "h2": 42.0, "h3": 1.0, "h4": 0.5}, alpha="0.05")
        assert ebh.discovered_ids == ("h1", "h2") and dm.verify_theorem_certificate_provenance(
            ebh.certificate
        )

        # MS-8: Information ceiling refutes impossible MSE
        ic = dm.certify_information_ceiling(
            prior_variance=1.0, sensor_variances=[0.5, 0.5], p_seen=0.5, r_ood=0.4, claimed_mse=0.05
        )
        assert ic.verdict == "impossible" and dm.verify_theorem_certificate_provenance(ic)

        # MS-10: AvidityHook, OnlineELOND, PottsGauge
        assert (
            dm.certify_bivalent_avidity_hook(
                kd1_m=1e-8, kd2_m=1e-6, c_eff_m=1e-4, ligand_conc_m=1e-7
            ).verdict
            == "certified"
        )
        assert dm.certify_online_elond([50.0, 25.0, 1.0], alpha="0.05").verdict == "certified"
        assert (
            dm.certify_potts_gauge([[1.0, 2.0], [3.0, 4.0]]).metrics["zero_sum_frobenius_norm"]
            == 0.0
        )

    def test_evalue_guard_holm_screen_clone_continuity_dbtl_and_policy(self) -> None:
        """Critical #3 e-value guard, Holm-Bonferroni power, smooth clone kernel, DBTL FDR, and policy None JS."""
        mon = dm.AnytimeSequentialMonitor(alpha=0.05)
        with pytest.raises(ValueError, match="AnytimeEValue.lean"):
            mon.update_e_value(10.0, is_conditional_increment=False)
        st_b = mon.update_bounded_observation(0.5, null_mean=0.0, lower=-1.0, upper=1.0)
        assert st_b.n_steps == 1

        c_avg = dm.certify_reliability_and_evalue(
            e_values=[5.0, 5.0, 5.0], e_values_are_conditional_increments=False, alpha="0.05"
        )
        assert c_avg.metrics["max_e_process"] == 5.0

        # Smooth Schur-product clone continuity (no cliff at 0.9999999 vs 1.0) + independence warning
        p1 = dm.evaluate_joint_hit_probability([0.5, 0.5, 0.5], np.ones((3, 3)), correlation=0.65)
        sim_near = np.full((3, 3), 0.9999999)
        np.fill_diagonal(sim_near, 1.0)
        p_near = dm.evaluate_joint_hit_probability([0.5, 0.5, 0.5], sim_near, correlation=0.65)
        assert abs(p_near - p1) < 0.01
        pf_ind = dm.select_hit_portfolio({"a": 0.5, "b": 0.5}, k=2)
        assert any("independence" in w.lower() for w in pf_ind.warnings)

        # 6 identical clones do NOT advance_to_wet_lab
        dec = dm.recommend_campaign_action(
            dm.CampaignDecisionState(
                n_confirmed_pass=6,
                n_cross_family_verified=6,
                confirmed_hit_probs=(0.5,) * 6,
                confirmed_sequences=("ACDEFGHIKLM",) * 6,
                target_portfolio_hit_prob=0.85,
            )
        )
        assert dec.current_portfolio_hit_prob == pytest.approx(0.5, abs=1e-4)
        assert dec.action != "advance_to_wet_lab"

        # policy.py None js_divergence guard
        cons = PredictorConsensusReport(
            design_name="c",
            mode="calibrated_log_odds",
            consensus_probability=0.7,
            consensus_score=0.7,
            per_predictor_raw={"a": 0.6, "b": 0.8},
            per_predictor_calibrated={"a": 0.6, "b": 0.8},
            predictor_weights={"a": 0.5, "b": 0.5},
            max_spread=0.2,
            js_divergence=None,
            disagreement_flag=True,
            verdict="predictor_disagreement",
            explanation="disagreement",
        )
        ev = accept_improvement({"ipsae": 0.6}, {"ipsae": 0.7}, SelectionPolicy(), consensus=cons)
        assert ev.accepted is False and any("None" in r for r in ev.reasons)


# ===========================================================================
# 6. Physics, Steering, Electrostatics, Stability, MD, and Analysis Fixes
# ===========================================================================


class TestPhysicsAndAnalysisFixes:
    def test_steering_dbuns_sap_electrostatics_stability_mlip_and_md_probe(self) -> None:
        """Verify all Step 5 physical corrections on experimental structures."""
        ptc = dm.Pose.from_file(PTC, device="cpu")
        guide = PhysicsSteeringGuide.from_pose(ptc, interface="E_I", device="cpu")
        arr = ptc.to_atom_array()
        heavy_xyz = torch.tensor(arr.coord[~np.isin(arr.element, ["H", "D"])], dtype=torch.float32)
        step = guide.step(heavy_xyz)
        assert float(step.term_losses["buns"][0]) < 20.0
        assert float(differentiable_sap_loss(heavy_xyz, torch.zeros(heavy_xyz.shape[0]))[0]) == 0.0

        el = dm.analyze_electrostatics(ptc, interface="E_I")
        assert el.n_charged_sites == 40  # excludes all 18 disulfide cystines!

        ubq = dm.Pose.from_file(UBQ, device="cpu")
        assert dm.analyze_monomer_stability(ubq).verdict == "stable_folded"

        bk = AnalyticalNonbondedBackend(device="cpu")
        zs = np.array([6, 7, 8, 6, 1, 1], dtype=np.int64)
        xyz = np.array(
            [
                [0, 0, 0],
                [3.0, 0, 0],
                [0, 3.2, 0],
                [3.1, 3.1, 0.5],
                [0.5, 3.8, 0.2],
                [3.5, -0.6, 0.3],
            ],
            dtype=np.float64,
        )
        cf = audit_conservative_forces(bk, zs, xyz, max_atoms_to_check=3)
        assert cf.passed and cf.fraction_components_checked == pytest.approx(0.5)
        assert (
            dm.MLIPScoreFunction(bk).score_binding(ptc, "E_I").energy_semantics
            == "classical_proxy_interaction_energy_estimate"
        )

        # Heterogen drop warning + Rama with ligand + ASP unknown element + no S H-bond acceptors
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always")
            _ = dm.Pose.from_file(HSG, device="cpu")
            assert any("MK1" in str(w.message) for w in wlog)
        hsg_lig = dm.Pose.from_file(HSG, remove_heterogens=False, device="cpu")
        assert dm.compute_ramachandran(hsg_lig).favored_pct > 90.0
        assert _asp_for_atom("ZN", "ZN", "ZN") == (0.0, False)
        hbs = dm.find_hbonds(ptc)
        assert all(str(arr.element[hb.acceptor_atom_idx]).upper() != "S" for hb in hbs)

        # Short MD probe verdict downgraded to inconclusive_short_probe
        md_rep = DynamicsRunner(
            n_steps=20,
            equilibration_steps=10,
            report_interval=10,
            minimize_max_iter=20,
            restraint_k_kcal_mol_a2=5.0,
            platform="CPU",
        ).run(ubq)
        assert (
            md_rep.is_short_probe is True and md_rep.stability_verdict == "inconclusive_short_probe"
        )
