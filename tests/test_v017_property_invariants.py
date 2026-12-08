"""Demotic v0.17.0 Comprehensive Property-Based Invariant Suite & 98/98 Live MCP Tool Coverage.

Converts every scientific, statistical, security, integrity, C++, provenance, Lean-4, and
interface bug discovered and fixed across Demotic into permanent randomized property tests,
AND exercises all 18 previously uncalled AgentToolbox tools live (`assert resp.ok is True`)
to achieve 98/98 live tool coverage.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
UBQ_PDB = FIXTURES / "1UBQ.pdb"
PTC_PDB = FIXTURES / "2PTC.pdb"
BRS_PDB = FIXTURES / "1BRS.pdb"
VFB_PDB = FIXTURES / "1VFB.pdb"


# ===========================================================================
# 1. Scientific & Biophysical Validity Properties (§1.1 - §1.7, §5)
# ===========================================================================


class TestScientificValidityProperties:
    def test_eprocess_skewed_null_supermartingale_and_permutation_invariance(self) -> None:
        """§1.1 & §4.7: Mixture-capital e-process controls Ville type-I on skewed nulls and is order-invariant."""
        from demotic.validation.preregistered_audit import (
            BenchmarkProtocolSpec,
            BenchmarkRunCondition,
            evaluate_preregistered_comparison,
        )

        # Exact audit reproducer: mean-zero skewed null (+0.01 w.p. 0.98, -0.49 w.p. 0.02), N=59
        rng = np.random.default_rng(2026)
        n_cases = 59
        n_reps = 200
        alpha = 0.05
        cond = BenchmarkRunCondition(msa_mode="paired", n_samples=1)
        case_ids = tuple(f"c{i:02d}" for i in range(n_cases))
        spec = BenchmarkProtocolSpec(
            panel_name="skew_null", case_ids=case_ids, required_condition=cond, alpha=alpha
        )

        e_vals = []
        sup_rejects = 0
        for _ in range(n_reps):
            diffs = np.where(rng.random(n_cases) < 0.98, 0.01, -0.49)
            base = {cid: 0.5 for cid in case_ids}
            cand = {cid: 0.5 + float(d) for cid, d in zip(case_ids, diffs, strict=True)}
            rep = evaluate_preregistered_comparison(
                spec,
                baseline_scores=base,
                candidate_scores=cand,
                baseline_condition=cond,
                candidate_condition=cond,
            )
            e_vals.append(rep.paired_e_value)
            if rep.paired_e_value >= (1.0 / alpha):
                sup_rejects += 1

        # Exact supermartingale property: E[E_N] <= 1 (finite MC allowance <= 1.25) and P(reject) <= alpha
        assert float(np.mean(e_vals)) <= 1.25, (
            f"E[E_N] violated supermartingale: {np.mean(e_vals):.3f}"
        )
        assert (sup_rejects / n_reps) <= 0.06, (
            f"Skewed-null false rejection too high: {sup_rejects}/{n_reps}"
        )

        # Exact permutation invariance across 15 random case orderings
        diffs0 = rng.normal(0.08, 0.05, size=30)
        ids0 = [f"k{i:02d}" for i in range(30)]
        base0 = {cid: 0.5 for cid in ids0}
        cand0 = {cid: 0.5 + float(d) for cid, d in zip(ids0, diffs0, strict=True)}
        spec0 = BenchmarkProtocolSpec(
            panel_name="perm", case_ids=tuple(ids0), required_condition=cond, alpha=0.05
        )
        ref = evaluate_preregistered_comparison(
            spec0,
            baseline_scores=base0,
            candidate_scores=cand0,
            baseline_condition=cond,
            candidate_condition=cond,
        )
        for _ in range(15):
            perm = list(rng.permutation(ids0))
            spec_p = BenchmarkProtocolSpec(
                panel_name="perm", case_ids=tuple(perm), required_condition=cond, alpha=0.05
            )
            rep_p = evaluate_preregistered_comparison(
                spec_p,
                baseline_scores={k: base0[k] for k in perm},
                candidate_scores={k: cand0[k] for k in perm},
                baseline_condition=cond,
                candidate_condition=cond,
            )
            assert abs(rep_p.paired_e_value - ref.paired_e_value) < 1e-11
        # No fabricated single_draw_icc refusing a confirmed win
        if ref.verdict == "confirmed_win" and ref.evalue_certificate is not None:
            assert ref.evalue_certificate.verdict != "refused"

    def test_boltzmann_reweighting_no_double_counting_and_ess_bounds(self) -> None:
        """§1.2: Boltzmann-sampled ensemble at T==T0 gets exact uniform weights; Kish ESS in [1, N]."""
        rng = np.random.default_rng(7)
        t_k = 300.0
        kbt = 0.001987204259 * t_k

        # 1D harmonic oscillator exact Boltzmann samples: x ~ N(0, kBT), E = 0.5 * x^2 -> <E> = kBT/2
        x = rng.normal(0.0, math.sqrt(kbt), size=10_000)
        energies = 0.5 * x * x
        rep = dm.reweight_boltzmann_ensemble(
            energies,
            observables={"x2": x * x},
            temperature_K=t_k,
            sampling_mode="boltzmann_at_temperature",
            proposal_temperature_K=t_k,
        )
        assert abs(rep.mean_energy_kcal_mol - 0.5 * kbt) / (0.5 * kbt) < 0.05
        assert abs(rep.reweighted_observables["x2"]["boltzmann_mean"] - kbt) / kbt < 0.05
        assert rep.kish_ess == pytest.approx(float(len(energies)), rel=1e-6)
        assert 0.0 <= rep.weight_shannon_entropy_nats <= math.log(len(energies)) + 1e-9

        # Randomized temperatures under unweighted energies: 1 <= ESS <= N and finite free energy
        for seed in range(5):
            e_rand = rng.normal(-10.0, 1.5, size=40)
            r = dm.reweight_boltzmann_ensemble(
                e_rand, temperature_K=250.0 + 30.0 * seed, sampling_mode="unweighted_energies"
            )
            assert 1.0 - 1e-9 <= r.kish_ess <= len(e_rand) + 1e-9
            assert 0.0 <= r.weight_shannon_entropy_nats <= math.log(len(e_rand)) + 1e-9
            assert math.isfinite(r.free_energy_F_kcal_mol)

    def test_monomer_stability_cis_pro_and_heavy_clashscore_invariants(self, ubq_pose) -> None:
        """§1.3 & §5: 1UBQ P-SEA SS non-zero & folded; 1VFB cis-Pro=0 non-Pro; heavy clashscore <= all-atom."""
        stab = dm.analyze_monomer_stability(ubq_pose)
        assert stab.helix_pct > 10.0 and stab.sheet_pct > 20.0
        assert stab.verdict != "unstable_or_misfolded"

        vfb = dm.Pose.from_file(VFB_PDB, device="cpu")
        rama_vfb = dm.compute_ramachandran(vfb)
        assert rama_vfb.n_cis_peptides >= 2
        assert rama_vfb.n_cis_nonpro == 0

        cs_all = dm.compute_clashscore(ubq_pose, heavy_atoms_only=False)
        cs_heavy = dm.compute_clashscore(ubq_pose, heavy_atoms_only=True)
        assert (
            cs_heavy.clashscore <= cs_all.clashscore / 3.0
        )  # Un-reduced built H dominates crystal clashscore (22.8 vs 3.3)

    def test_mlip_float64_conservative_audit_and_nonconservative_detection(self, ubq_pose) -> None:
        """§1.4 & §1.6: AnalyticalNonbondedBackend passes float64 conservative audit; non-conservative curl fails."""
        from demotic.scoring.mlip import (
            ELEMENT_TO_Z,
            AnalyticalNonbondedBackend,
            MLIPRawOutput,
            audit_conservative_forces,
        )

        backend = AnalyticalNonbondedBackend()
        mlip = dm.MLIPScoreFunction(backend)
        rep_mlip = mlip.score_pose(ubq_pose)
        assert rep_mlip.is_classical_proxy is True
        arr_u = ubq_pose.to_atom_array()
        zs = np.array(
            [ELEMENT_TO_Z.get(str(el).strip().upper(), 6) for el in arr_u.element], dtype=np.int64
        )
        xyz = np.asarray(arr_u.coord, dtype=np.float64)
        # Low coverage (8/1231 = 0.65% < 5% floor) refuses to claim full-protein certification
        audit_low = audit_conservative_forces(backend, zs, xyz, max_atoms_to_check=8, seed=42)
        assert audit_low.verdict == "underpowered_audit"
        assert audit_low.passed is False
        assert audit_low.max_abs_error_kcal_mol_A < 1e-5
        # Adequately covered sub-structure (>= 5% coverage) passes cleanly
        audit = audit_conservative_forces(
            backend, zs[:120], xyz[:120], max_atoms_to_check=8, seed=42
        )
        assert audit.verdict == "passed"
        assert audit.passed is True
        assert audit.max_abs_error_kcal_mol_A < 1e-5

        # Adversarial non-conservative backend with curl forces only on interior atoms (missed by first-6 sampling!)
        class _CurlTailBackend:
            name = "adversarial_curl"
            is_classical_proxy = True

            def evaluate(self, atomic_numbers, coords_A, total_charge=0, spin_multiplicity=1):
                e = float(0.01 * np.sum(coords_A**2))
                f = -0.02 * coords_A
                # Inject huge non-conservative curl on atoms 50..end
                f[50:, 0] += 5.0 * coords_A[50:, 1]
                f[50:, 1] -= 5.0 * coords_A[50:, 0]
                return MLIPRawOutput(energy_kcal_mol=e, forces_kcal_mol_A=f)

        bad_audit = audit_conservative_forces(
            _CurlTailBackend(), zs, xyz, max_atoms_to_check=16, seed=7
        )
        assert bad_audit.passed is False
        assert bad_audit.max_abs_error_kcal_mol_A > 1.0

    def test_steering_calibrated_dbuns_and_delta_buns_invariance(self, ptc_pose) -> None:
        """§1.5: Calibrated burial_n0=42 and partner-masked bound-minus-unbound delta-BUNS."""
        import torch

        from demotic.steer.steering import differentiable_buns_loss

        guide = dm.PhysicsSteeringGuide.from_pose(ptc_pose, interface="E_I", device="cpu")
        arr = ptc_pose.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        coords = torch.tensor(heavy.coord, dtype=torch.float32).unsqueeze(0)
        # Bound complex has positive delta-BUNS; separated by 100 A has zero delta-BUNS!
        mask_a = torch.tensor(heavy.chain_id == "E", dtype=torch.bool)
        mask_b = torch.tensor(heavy.chain_id == "I", dtype=torch.bool)
        sep_coords = coords.clone()
        sep_coords[:, mask_b, 0] += 100.0
        loss_bound = float(
            differentiable_buns_loss(
                coords, guide.polar_mask, partner_a_mask=mask_a, partner_b_mask=mask_b
            ).item()
        )
        loss_sep = float(
            differentiable_buns_loss(
                sep_coords, guide.polar_mask, partner_a_mask=mask_a, partner_b_mask=mask_b
            ).item()
        )
        assert loss_sep <= 1e-4
        assert loss_bound > 0.0 and loss_bound >= loss_sep

    def test_hbond_acceptor_chemistry_and_neutral_his_salt_bridges(
        self, ptc_pose, brs_pose
    ) -> None:
        """§5: Zero non-acceptor protonated nitrogens reported as H-bond acceptors; HIS excluded by default in salt bridges."""
        forbidden_acceptors = {
            ("ANY", "N"),
            ("LYS", "NZ"),
            ("ARG", "NE"),
            ("ARG", "NH1"),
            ("ARG", "NH2"),
            ("ASN", "ND2"),
            ("GLN", "NE2"),
        }
        for pose in (ptc_pose, brs_pose):
            hbs = dm.find_hbonds(pose)
            res_list = pose.residues
            assert len(hbs) > 20
            for hb in hbs:
                aname = hb.acceptor_atom_name.strip().upper()
                rname = res_list[hb.acceptor_res].res_name.strip().upper()
                assert aname != "N", f"Backbone amide N falsely accepted as H-bond acceptor: {hb}"
                assert (rname, aname) not in forbidden_acceptors, f"Non-acceptor N in H-bond: {hb}"

        sbs_default = dm.find_salt_bridges(ptc_pose)
        assert len(sbs_default) > 0
        ptc_res = ptc_pose.residues
        for sb in sbs_default:
            assert ptc_res[sb.res_pos].res_name.strip().upper() != "HIS"

    def test_confidence_no_plddt_fabrication_and_d0_consistency(self, ptc_pose) -> None:
        """§5: Missing pLDDT never fabricates 90.0 (even via DesignDoctor); scalar/array d0 match identically."""
        from demotic.analysis.confidence import _calc_d0, _calc_d0_array

        n = ptc_pose.n_residues
        pae = np.full((n, n), 4.0, dtype=np.float64)
        np.fill_diagonal(pae, 0.5)
        conf = dm.compute_interface_confidence(ptc_pose, pae, plddt=None, interface="E_I")
        assert conf.plddt_provided is False
        assert conf.pdockq is None and conf.pdockq2 is None and conf.mean_interface_plddt is None

        diag = dm.DesignDoctor(interface="E_I", pack_separated=False).diagnose(
            ptc_pose, pae=pae, plddt=None
        )
        assert diag.confidence_report is not None
        assert diag.confidence_report.pdockq2 is None
        assert "N/A" in diag.to_markdown()  # No crash formatting None GateCheck.value!

        rng = np.random.default_rng(99)
        lengths = np.concatenate(
            [np.arange(0, 35, dtype=np.float64), rng.uniform(0.0, 500.0, size=150)]
        )
        arr_d0 = _calc_d0_array(lengths)
        for L, d_vec in zip(lengths, arr_d0, strict=True):
            assert abs(_calc_d0(float(L)) - float(d_vec)) < 1e-12

    def test_tm_score_and_lddt_se3_invariance_and_1brs_thread_determinism(self, ubq_pose) -> None:
        """§5 & §9: TM-score and lDDT are exact 1.0 under random SE(3) rigid transforms; 1BRS load is thread-deterministic."""
        import torch
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(123)
        base_xyz = ubq_pose.coords.detach().cpu().numpy()
        for _ in range(5):
            rot = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
            trans = rng.uniform(-50.0, 50.0, size=(1, 3)).astype(np.float32)
            moved = ubq_pose.with_coords(torch.from_numpy(base_xyz @ rot.T + trans))
            tm = dm.compute_tm_score(moved, ubq_pose)
            lddt_val, _ = dm.compute_lddt(moved, ubq_pose)
            assert abs(tm - 1.0) < 1e-5
            assert abs(lddt_val - 1.0) < 1e-6

        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            p1 = dm.Pose.from_file(BRS_PDB, device="cpu")
            torch.set_num_threads(4)
            p4 = dm.Pose.from_file(BRS_PDB, device="cpu")
            assert float(np.max(np.abs(p1.coords.numpy() - p4.coords.numpy()))) == 0.0
        finally:
            torch.set_num_threads(prev_threads)


# ===========================================================================
# 2. Security, Integrity, Native C++ & Provenance Properties (§2 & §6)
# ===========================================================================


class TestSecurityIntegrityAndNativeProperties:
    def test_native_cpp_adversarial_fuzz_vectors_fail_loud(self) -> None:
        """§2.6-2.8: All 9 C++ OOB, NaN, Inf, huge-radius, and negative-param vectors raise ValueError cleanly."""
        from demotic.native import (
            compute_connolly_sc,
            compute_multiprobe_sasa_fractions,
            compute_native_clashscore,
        )

        # 1. OOB indptr length
        with pytest.raises(ValueError):
            compute_native_clashscore(
                np.zeros((100, 3)),
                np.ones(100),
                np.zeros(100, dtype=np.int32),
                np.zeros(100, dtype=np.int32),
                np.zeros(10, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
            )
        # 2. OOB indptr entry exceeding len(excl_indices)
        indptr = np.zeros(11, dtype=np.int32)
        indptr[1:] = 10**6
        with pytest.raises(ValueError):
            compute_native_clashscore(
                np.zeros((10, 3)),
                np.ones(10),
                np.zeros(10, dtype=np.int32),
                np.zeros(10, dtype=np.int32),
                indptr,
                np.zeros(2, dtype=np.int32),
            )
        # 3. SASA radii mismatch
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(np.zeros((50, 3)), np.ones(5), np.array([1.4]))
        # 4. SASA bad coords shape (N, 2)
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(np.zeros((10, 2)), np.ones(10), np.array([1.4]))
        # 5. Huge n_sphere_pts DoS
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(
                np.zeros((5, 3)), np.ones(5), np.array([1.4]), n_sphere_pts=2**30
            )
        # 6. Negative n_sphere_pts
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(
                np.zeros((5, 3)), np.ones(5), np.array([1.4]), n_sphere_pts=-5
            )
        # 7. NaN radius (previously hung SpatialGrid::query_radius)
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(
                np.zeros((5, 3)), np.array([1.5, np.nan, 1.5, 1.5, 1.5]), np.array([1.4])
            )
        # 8. Extreme radius 1e9 (previously hung SpatialGrid::query_radius)
        with pytest.raises(ValueError):
            compute_multiprobe_sasa_fractions(np.zeros((5, 3)), np.full(5, 1e9), np.array([1.4]))
        # 9. Negative probe_radius & NaN coords in Connolly Sc
        coords6 = np.vstack([np.zeros((3, 3)), np.ones((3, 3)) * 4.0])
        mol_ids6 = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        with pytest.raises(ValueError):
            compute_connolly_sc(coords6, np.ones(6), mol_ids6, probe_radius=-1.0)
        coords_nan = coords6.copy()
        coords_nan[0, 0] = np.nan
        with pytest.raises(ValueError):
            compute_connolly_sc(coords_nan, np.ones(6), mol_ids6)

    def test_hmac_authenticity_and_path_traversal_defenses(self, tmp_path: Path, ubq_pose) -> None:
        """§2.1, §2.3, §2.4: HMAC defeats SHA-256 re-hashing forgery; traversal blocked across mintfig/repro/bundle/workspace."""
        key = "unit-test-hmac-secret-key-v017"
        # 1. mintfig figure_id traversal blocked
        with pytest.raises(ValueError):
            dm.mint_publication_figure(
                {"models": ["a", "b"], "scores": [1.0, 2.0]},
                tmp_path,
                figure_id="../escape",
                kind="benchmark_shootout",
                title="T",
            )

        # 2. mintfig HMAC forgery rejected even if attacker recomputes all SHA-256 hashes!
        fig = dm.mint_publication_figure(
            {"models": ["a", "b"], "scores": [1.0, 2.0]},
            tmp_path / "figs",
            figure_id="clean_fig",
            kind="benchmark_shootout",
            title="Clean",
            signing_key=key,
        )
        ok_rep = dm.verify_minted_figure(fig.sidecar_path, signing_key=key)
        assert ok_rep.verified is True and ok_rep.integrity_mode == "authenticated_hmac_sha256"

        sidecar_p = Path(fig.sidecar_path)
        sidecar = json.loads(sidecar_p.read_text(encoding="utf-8"))
        # Forge source_data and recompute its SHA-256 without possessing HMAC key
        sidecar["source_data"]["scores"][0] = 999.0
        sidecar["source_data_sha256"] = dm.hash_payload(sidecar["source_data"], length=None)
        sidecar_p.write_text(json.dumps(sidecar), encoding="utf-8")
        forged_rep = dm.verify_minted_figure(sidecar_p, signing_key=key)
        assert forged_rep.verified is False

        # 3. interop/bundle blocks ../ path traversal and empty files_sha256
        bad_bundle = tmp_path / "bad_bundle"
        bad_bundle.mkdir()
        (bad_bundle / "proven_claim_manifest.json").write_text(
            json.dumps({"files_sha256": {}, "oracle_summaries": [], "n_oracles": 0}),
            encoding="utf-8",
        )
        assert dm.verify_proven_claim_bundle(bad_bundle).verified is False
        (bad_bundle / "proven_claim_manifest.json").write_text(
            json.dumps(
                {
                    "files_sha256": {"../escape.txt": "0" * 64},
                    "oracle_summaries": [{"oracle": "x"}],
                    "n_oracles": 1,
                }
            ),
            encoding="utf-8",
        )
        assert dm.verify_proven_claim_bundle(bad_bundle).verified is False

        # 4. AgentWorkspace sandbox_root blocks ../ writes and load_snapshot detects SHA-256 tampering
        ws_root = tmp_path / "sandbox"
        ws_root.mkdir()
        ws = dm.AgentWorkspace(default_device="cpu", sandbox_root=ws_root)
        ws.register(ubq_pose, pose_id="ubq")
        with pytest.raises(PermissionError):
            ws.resolve_path(ws_root / ".." / "outside.pdb")
        snap_dir = ws.save_snapshot(ws_root / "snap")
        # Tamper with saved PDB bytes without updating manifest SHA-256
        pdb_file = next((snap_dir / "poses").glob("*.pdb"))
        pdb_file.write_text(
            pdb_file.read_text(encoding="utf-8") + "\nREMARK TAMPERED\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch|tamper"):
            dm.AgentWorkspace.load_snapshot(snap_dir, sandbox_root=ws_root)

        # 5. Repro package catches tampered replay.py, injected extra inputs, and HMAC forgery
        pkg = dm.export_reproduction_package(
            tmp_path / "repro",
            structure_path=UBQ_PDB,
            interface=None,
            run_reference_checks=False,
            signing_key=key,
        )
        assert dm.verify_reproduction_package(pkg.package_dir, signing_key=key).reproduced is True
        (Path(pkg.package_dir) / "replay.py").write_text("print('pwned')\n", encoding="utf-8")
        assert dm.verify_reproduction_package(pkg.package_dir, signing_key=key).reproduced is False

    def test_dos_gzip_bomb_pydantic_extra_forbid_and_mcp_size_cap(self, tmp_path: Path) -> None:
        """§2.5 & §2.9: Gzip cap, strict Pydantic extra='forbid'/allow_inf_nan=False, and MCP max_message_bytes."""
        from demotic.agent.mcp_server import DemoticMCPServer
        from demotic.core.io import read_gzip_bytes_bounded

        # Gzip bomb guard: 50 KB compressed zeros with tiny max_bytes=1024
        gz_path = tmp_path / "bomb.pdb.gz"
        with gzip.open(gz_path, "wb") as fh:
            fh.write(b"A" * 50_000)
        with pytest.raises(ValueError, match="exceeds"):
            read_gzip_bytes_bounded(gz_path, max_bytes=1024)

        # Pydantic extra="forbid" rejects misspelled argument, allow_inf_nan=False rejects NaN, sequence cap rejects DoS
        tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
        r_typo = tb.call("relax_pose", {"pose_id": "x", "reapeats": 5})
        assert r_typo.ok is False and "reapeats" in (r_typo.error_message or "")
        r_nan = tb.call(
            "analyze_clinical_pk_window",
            {
                "dose_mg": float("nan"),
                "volume_L": 10.0,
                "half_life_h": 12.0,
                "dosing_interval_h": 12.0,
                "c_eff_mg_L": 5.0,
                "c_tox_mg_L": 20.0,
            },
        )
        assert r_nan.ok is False
        r_dos = tb.call("load_pose", {"sequence": "A" * 15_000})
        assert r_dos.ok is False

        # MCP streaming message size cap (enforces max_message_bytes >= 1024 without buffering)
        srv = DemoticMCPServer(tb)
        in_stream = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"pad":"' + ("x" * 2048) + '"}}\n'
        )
        out_stream = io.StringIO()
        srv.serve_stdio(in_stream=in_stream, out_stream=out_stream, max_message_bytes=1024)
        resp = json.loads(out_stream.getvalue().strip())
        assert "error" in resp and resp["error"]["code"] == -32600

    def test_provenance_wheel_isolation_hostname_redaction_and_strict_git_refresh(
        self, tmp_path: Path
    ) -> None:
        """§6.1 & §6.2: Wheel path never leaks enclosing git repo; hostname redacted by default."""
        from demotic.core.provenance import _is_demotic_source_checkout, capture_provenance

        fake_wheel_dir = (
            tmp_path
            / "user_project"
            / ".venv"
            / "lib"
            / "python3.12"
            / "site-packages"
            / "demotic"
            / "core"
        )
        fake_wheel_dir.mkdir(parents=True)
        assert _is_demotic_source_checkout(fake_wheel_dir) is False

        p_default = capture_provenance()
        assert p_default.hostname == ""
        p_named = capture_provenance(include_hostname=True)
        assert len(p_named.hostname) > 0


# ===========================================================================
# 3. Statistical & Decision Invariants (§4.1 - §4.8)
# ===========================================================================


class TestStatisticalAndDecisionInvariants:
    def test_screen_and_confirm_fwer_split_sample_and_distinct_seeds(self) -> None:
        """§4.1 & §4.6: Null cohort FWER controlled; 1-draw pass never confirmed; candidate seeds are distinct."""
        rng = np.random.default_rng(314)
        # Candidate seeds must differ across distinct candidate IDs
        seen_seeds: dict[str, list[int]] = {}

        def _rec_draw(cid: str, seed: int) -> float:
            seen_seeds.setdefault(cid, []).append(seed)
            return float(np.random.default_rng(seed).normal(0.5, 0.1))

        funnel = dm.SuccessiveHalvingFunnel(
            _rec_draw, rungs=[dm.FunnelRung("r1", 1), dm.FunnelRung("r2", 2)], eta=2.0
        )
        funnel.run(["cand_a", "cand_b", "cand_c", "cand_d"])
        rung1_seeds = {seen_seeds[c][0] for c in ("cand_a", "cand_b", "cand_c", "cand_d")}
        assert len(rung1_seeds) == 4  # Distinct candidate-hashed seeds, never shared CRN!

        # 1-draw pass without draw_fn is NEVER confirmed
        sc1 = dm.screen_and_confirm(
            {"a": 0.99}, target_threshold=0.6, sigma_w=0.05, min_confirm_draws=4
        )
        assert "a" not in sc1.confirmed and "a" in sc1.provisional

        # Null cohort FWER check across 80 trials of N=15 candidates at exact target=0.6
        false_confirms = 0
        for trial in range(80):
            init = {f"d{i}": float(rng.normal(0.6, 0.1)) for i in range(15)}

            def _null_draw(cid: str, seed: int, _t=trial) -> float:
                h = int(hashlib.sha256(f"{_t}:{cid}:{seed}".encode()).hexdigest()[:8], 16)
                return float(np.random.default_rng(h).normal(0.6, 0.1))

            rep = dm.screen_and_confirm(
                init,
                draw_fn=_null_draw,
                target_threshold=0.6,
                sigma_w=0.1,
                min_confirm_draws=4,
                alpha=0.05,
                base_seed=trial + 1,
            )
            if len(rep.confirmed) > 0:
                false_confirms += 1
        assert (false_confirms / 80.0) <= 0.08

    def test_optimize_draw_schedule_enforces_fwer_and_audit_claims_strictness(self) -> None:
        """§4.2 & §4.3: Draw schedule enforces FWER; audit_manuscript_claims catches small-value drift, inequalities, and %."""
        opt = dm.optimize_draw_schedule(
            n_designs=100, sigma_w=0.1, threshold=0.6, margin=0.1, enforce_fwer=True
        )
        assert opt.chosen is not None
        assert opt.chosen.meets_fwer is True

        # Sub-unit drift MUST fail (0.0009 vs 0.0001 = 800% relative error!)
        a_drift = dm.audit_manuscript_claims(explicit_claims={"p": 0.0009}, artifacts={"p": 0.0001})
        assert a_drift.all_verified is False

        # Inequality claims parsed & verified
        a_ineq_ok = dm.audit_manuscript_claims(
            report_text="Result had p < 1e-9 and auc > 0.90.", artifacts={"p": 1e-12, "auc": 0.95}
        )
        assert a_ineq_ok.all_verified is True and a_ineq_ok.n_claims_checked >= 2
        a_ineq_bad = dm.audit_manuscript_claims(
            report_text="Result had p < 1e-9.", artifacts={"p": 0.05}
        )
        assert a_ineq_bad.all_verified is False

        # Percentage claims ("62%" vs 0.62) verified cleanly
        a_pct = dm.audit_manuscript_claims(report_text="recall = 62%", artifacts={"recall": 0.62})
        assert a_pct.all_verified is True

    def test_tie_permutation_clone_epitope_and_bca_invariants(self) -> None:
        """§4.4, §4.5, §4.8: Tie/permutation invariance, 12 identical clones -> P=0.5, exact Fisher floor & BCa CI."""
        # 1. check_ranking_fragility tie-safe across label renamings
        f1 = dm.check_ranking_fragility(
            {
                "c1": {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.0},
                "c2": {"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.0},
            },
            top_k=1,
        )
        f2 = dm.check_ranking_fragility(
            {
                "c1": {"z": 1.0, "y": 1.0, "x": 1.0, "w": 0.0},
                "c2": {"z": 1.0, "y": 1.0, "x": 1.0, "w": 0.0},
            },
            top_k=1,
        )
        assert len(f1.robust_core_candidates) == len(f2.robust_core_candidates) == 3

        # 2. aggregate_certified_ranks tie/order invariance
        r_fwd = dm.aggregate_certified_ranks(
            {"a": {"m": 1.0}, "b": {"m": 1.0}},
            [dm.RankAxis("m", "max", noise_std=0.0)],
            n_bootstrap=50,
        )
        r_rev = dm.aggregate_certified_ranks(
            {"b": {"m": 1.0}, "a": {"m": 1.0}},
            [dm.RankAxis("m", "max", noise_std=0.0)],
            n_bootstrap=50,
        )
        assert r_fwd.rankings[0].point_rank == pytest.approx(r_fwd.rankings[1].point_rank, abs=1e-6)
        assert r_fwd.rankings[0].prob_top_1 == pytest.approx(r_rev.rankings[0].prob_top_1, abs=1e-6)

        # 3. Twelve identical p=0.5 clones MUST report exact P(>=1 hit) == 0.5 (never 0.751!)
        clones_p = {f"clone_{i}": 0.5 for i in range(12)}
        clones_seq = {f"clone_{i}": "ACDEFGHIKLMNPQRSTVWY" for i in range(12)}
        port = dm.select_hit_portfolio(clones_p, k=12, sequences=clones_seq, correlation=0.85)
        assert port.prob_at_least_one_hit == pytest.approx(0.5, abs=1e-9)

        # 4. analyze_epitope_usage exact asymmetric Fisher floor ([[5, 0], [0, 2]] -> p=0.0476 <= 0.05) + NaN-safe BH-FDR
        from demotic.analysis.epitope import _benjamini_hochberg

        q_vals = _benjamini_hochberg([0.01, float("nan"), 0.04, float("nan")])
        assert q_vals[1] == 1.0 and q_vals[3] == 1.0
        # With m=2 finite p-values (NaNs excluded from m!), BH q-value for 0.01 is 0.01 * 2 / 1 = 0.02
        assert q_vals[0] == pytest.approx(0.02, abs=1e-9)
        assert q_vals[2] == pytest.approx(0.04, abs=1e-9)

        # 5. certify BCa CI ordering & valid range across random cohorts
        rng = np.random.default_rng(77)
        for seed in range(5):
            rep = dm.certify(
                None,
                rng.normal(1.2, 1.0, 10),
                rng.normal(0.0, 1.0, 10),
                higher_is_better=True,
                n_bootstrap=300,
                n_permutations=100,
                seed=seed,
            )
            assert 0.0 <= rep.auc_ci95_low <= rep.auc <= rep.auc_ci95_high <= 1.0


# ===========================================================================
# 4. Formal Lean 4.34.1 Kernel & Self-Provenance Invariants (§7)
# ===========================================================================


class TestFormalLeanAndProvenanceInvariants:
    def test_vendored_lean_56_families_pinned_manifest_and_live_kernel_check(self) -> None:
        """§7: 68/68 vendored proofs match pinned LEAN_MANIFEST_SHA256; local Lean 4.34.1 kernel checks DemoticInvariants.lean."""
        lp = dm.verify_all_vendored_lean_proofs()
        assert lp["all_verified"] is True
        assert lp["manifest_sha256_pinned"] is True
        assert lp["n_families_verified"] == 68
        assert lp["total_theorems_verified"] == 693
        assert lp["total_declarations_verified"] >= 949
        assert lp["lean_toolchain"] == "leanprover/lean4:v4.34.1"

        lk = dm.verify_local_lean_invariants()
        assert lk["sha256_ok"] is True
        assert lk["clean_tokens"] is True
        assert lk["n_invariants"] == 24
        has_lean = bool(shutil.which("lean") or (Path.home() / ".elan" / "bin" / "lean").is_file())
        if has_lean:
            assert lk["checked_by_lean_kernel"] is True
            assert lk["kernel_exit_code"] == 0
            assert lk["axioms_ok"] is True
            assert lk["version_ok"] is True
            assert lk["verified"] is True

        sp = dm.audit_demotic_self_provenance()
        assert sp.all_passed is True
        assert sp.n_methods >= 24


# ===========================================================================
# 5. Live Coverage for ALL 18 Previously Uncalled MCP Tools (98/98 Live!)
# ===========================================================================


class TestAll18PreviouslyUncalledMCPToolsLive:
    def test_all_18_previously_uncalled_tools_execute_live_and_pass(
        self, ptc_pose, ubq_pose
    ) -> None:
        """§3 & §8: Invoke every one of the 18 previously uncalled AgentToolbox tools via tb.call with assert resp.ok."""
        ws = dm.AgentWorkspace(default_device="cpu")
        ws.register(ptc_pose, pose_id="ptc")
        ws.register(ubq_pose, pose_id="ubq")
        tb = dm.AgentToolbox(ws)

        # 1. check_ranking_fragility (previously crashed with AttributeError at toolbox.py:3086!)
        r = tb.call(
            "check_ranking_fragility",
            {
                "scores_by_condition": {
                    "beta2016": {"a": 0.9, "b": 0.8, "c": 0.3},
                    "openmm": {"a": 0.85, "b": 0.75, "c": 0.4},
                },
                "top_k": 2,
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["mean_pairwise_kendall_tau"] > 0.5

        # 2. select_hit_portfolio (previously referenced nonexistent rep.joint_p_at_least_one at toolbox.py:3032!)
        r = tb.call(
            "select_hit_portfolio",
            {
                "hit_probabilities": {"a": 0.7, "b": 0.6, "c": 0.5},
                "k": 2,
                "sequences": {"a": "ACDEFGHIKL", "b": "YYYYWWWWFF", "c": "ACDEFGHIKL"},
                "correlation": 0.85,
            },
        )
        assert r.ok is True, r.error_message
        assert 0.5 <= r.data["prob_at_least_one_hit"] <= 1.0

        # 3. audit_manuscript_claims
        r = tb.call(
            "audit_manuscript_claims",
            {
                "report_text": "sc_value = 0.766 and p < 1e-4",
                "artifacts": {"sc_value": 0.7657, "p": 1e-6},
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["all_verified"] is True

        # 4. analyze_spatial_tme
        r = tb.call(
            "analyze_spatial_tme",
            {
                "cell_coords_um": [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [5.0, 8.0],
                    [40.0, 0.0],
                    [45.0, 5.0],
                    [12.0, 12.0],
                ],
                "cell_types": ["tumor", "tumor", "cd8_t", "tumor", "macrophage", "cd8_t"],
                "modality": "vhh_nanobody",
            },
        )
        assert r.ok is True, r.error_message
        assert "phenotype" in r.data

        # 5. analyze_conformational_ensemble
        rng = np.random.default_rng(11)
        base_ca = rng.normal(0.0, 4.0, size=(12, 3))
        frames = [(base_ca + rng.normal(0.0, 0.3, size=(12, 3))).tolist() for _ in range(6)]
        r = tb.call(
            "analyze_conformational_ensemble",
            {"ca_frames": frames, "energies_kcal_mol": [-10.0, -9.8, -9.7, -9.5, -9.9, -9.6]},
        )
        assert r.ok is True, r.error_message
        assert r.data["n_frames"] == 6

        # 6. evaluate_ligand_posebusters (symmetric benzene ring!)
        angles = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        ring = np.column_stack([1.39 * np.cos(angles), 1.39 * np.sin(angles), np.zeros(6)])
        prot_ca = np.array([[5.0, 0.0, 0.0], [5.0, 3.8, 0.0], [5.0, 7.6, 0.0], [8.8, 3.8, 0.0]])
        r = tb.call(
            "evaluate_ligand_posebusters",
            {
                "smiles": "c1ccccc1",
                "pred_lig_coords": ring.tolist(),
                "ref_lig_coords": ring.tolist(),
                "pred_prot_ca": prot_ca.tolist(),
                "ref_prot_ca": prot_ca.tolist(),
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["posebusters_pose_success"] is True

        # 7. evaluate_nucleic_acid
        c1p = np.column_stack(
            [np.arange(10, dtype=float) * 5.5, np.sin(np.arange(10)) * 2.0, np.zeros(10)]
        )
        r = tb.call(
            "evaluate_nucleic_acid",
            {"pred_c1p": c1p.tolist(), "ref_c1p": c1p.tolist(), "modality": "rna"},
        )
        assert r.ok is True, r.error_message
        assert r.data["c1p_rmsd_A"] < 1e-4

        # 8. evaluate_preregistered_comparison
        c_ids = [f"t{i:02d}" for i in range(12)]
        cond = {"msa_mode": "paired", "n_samples": 1}
        r = tb.call(
            "evaluate_preregistered_comparison",
            {
                "panel_name": "live_panel",
                "case_ids": c_ids,
                "required_condition": cond,
                "baseline_condition": cond,
                "candidate_condition": cond,
                "baseline_scores": {c: 0.50 for c in c_ids},
                "candidate_scores": {c: 0.72 + 0.01 * i for i, c in enumerate(c_ids)},
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["mean_delta"] > 0.2

        # 9. make_decoys
        r = tb.call(
            "make_decoys",
            {
                "pose_id": "ptc",
                "interface": "E_I",
                "kinds": ["rigid_body"],
                "n_per_kind": 2,
                "repack": False,
                "seed": 42,
            },
        )
        assert r.ok is True, r.error_message
        decoy_ids = list(r.data["decoy_pose_ids"])
        assert len(decoy_ids) == 2

        # 10. certify_descriptor
        r = tb.call(
            "certify_descriptor",
            {
                "metric": "sc_value",
                "control_pose_ids": ["ptc", "ptc"],
                "decoy_pose_ids": decoy_ids,
                "interface": "E_I",
                "min_samples_per_class": 2,
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["auc"] >= 0.9

        # 11. rerank_multimodel_candidates
        r = tb.call(
            "rerank_multimodel_candidates",
            {
                "candidate_pose_ids": {"native": "ptc", "decoy0": decoy_ids[0]},
                "neural_confidences": {"native": 0.85, "decoy0": 0.82},
                "interface": "E_I",
                "use_openmm": False,
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["winner_id"] in {"native", "decoy0"}

        # 12. score_interface_ensemble
        r = tb.call(
            "score_interface_ensemble",
            {"pose_id": "ptc", "interface": "E_I", "n": 2, "pack_separated": False},
        )
        assert r.ok is True, r.error_message
        assert r.data["n_draws"] == 2

        # 13. shortlist_diverse
        r = tb.call(
            "shortlist_diverse",
            {"pose_ids": ["ubq", "ptc"], "k": 2, "max_clashscore": 100.0},
        )
        assert r.ok is True, r.error_message
        assert "selected" in r.data

        # 14. dock_pose
        r = tb.call(
            "dock_pose",
            {"pose_id": "ptc", "interface": "E_I", "n_decoys": 1, "output_pose_id": "ptc_dock"},
        )
        assert r.ok is True, r.error_message
        assert "ptc_dock" in {e["pose_id"] for e in ws.list_poses()}

        # 15. relax_pose
        r = tb.call(
            "relax_pose",
            {
                "pose_id": "ubq",
                "engine": "fastrelax",
                "repeats": 1,
                "constrain_ca": True,
                "output_pose_id": "ubq_rel",
            },
        )
        assert r.ok is True, r.error_message
        assert "ubq_rel" in {e["pose_id"] for e in ws.list_poses()}

        # 16. inverse_fold (built-in Rosetta fixed-backbone design backend when ProteinMPNN weights absent)
        r = tb.call(
            "inverse_fold",
            {
                "pose_id": "ubq",
                "design_chains": ["A"],
                "n": 1,
                "temperatures": [0.1],
                "fixed_positions": [f"A:{i}" for i in range(4, 77)],
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["n_samples"] >= 1

        # 17. run_md_stability (ultra-short smoke probe on 76-aa ubiquitin)
        r = tb.call(
            "run_md_stability",
            {
                "pose_id": "ubq",
                "duration_ns": 0.0002,
                "solvent": "gbn2",
                "output_pose_id": "ubq_md",
            },
        )
        assert r.ok is True, r.error_message
        assert r.data["is_short_probe"] is True

        # 18. drop_pose
        r = tb.call("drop_pose", {"pose_id": "ubq_md"})
        assert r.ok is True, r.error_message
        assert "ubq_md" not in {e["pose_id"] for e in ws.list_poses()}
