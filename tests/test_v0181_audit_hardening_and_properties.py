"""Demotic v0.18.1 external-audit hardening, falsifiable property invariants & coverage guards.

Turns every Part XIV audit finding (and proactive sibling discoveries) into parametrized,
adversarially falsifiable property tests:
  1. §1.1 CatCIF fail-closed reads (Attacks A/B/C/D across Pose.from_file, CatCIFArchive,
     decompose_ligand_fragments, DesignTable.from_catcif, and AgentToolbox) + MS-30
     fail-closed `verify_order_bundle`.
  2. §1.2 Sealed domain oracle thread-count invariance across `torch.set_num_threads` in
     {1, 2, 4, 8} + `ProvenanceStamp.torch_num_threads` (with zero eager torch import).
  3. §1.3 Calibrated CPU multi-pose/multi-thread `BatchedPhysicsEngine` noise floors and
     canonical single-threaded CPU verification across `n_threads` in {1, 2, 4, 8}.
  4. §1.4 Collision-free `DesignBlock.config_dict()` (custom subclasses, closure-capturing
     predicates, Chaperone adapters, and opaque-state cache bypass).
  5. §1.5 Cryptographically authenticated `VerifiedBlockPipeline` on-disk cache refusing
     raw edits, deleted sidecars, unkeyed re-hashes under signing, and wrong-key caches.
  6. §1.6 Deep branch coverage across MS-21..MS-30 modules (DNA 4-mer MS-23 physics,
     MS-27 interchain anchors & CUDA-graph verification, MS-29 bounded pagination/gates,
     Chaperone duck-typed bridges, and MS-30 order-bundle verification).
"""

from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import attr
import numpy as np
import pytest
import tmol
import torch
from tmol.chemical._restypes import ResidueTypeSet
from tmol.io._pose_stack_from_sequence import _ideal_chained_coords
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.pose._pose_stack_builder import PoseStackBuilder

import demotic as dm
from demotic.agent.toolbox import AgentToolbox
from demotic.agent.workspace import AgentWorkspace
from demotic.core.catcif import catcif_index_path
from demotic.core.crypto import generate_ed25519_keypair, verify_dsse_envelope

FIXTURES = Path(__file__).parent / "fixtures"
CIF_1UBQ = FIXTURES / "1UBQ.cif"
PDB_1UBQ = FIXTURES / "1UBQ.pdb"
PDB_2PTC = FIXTURES / "2PTC.pdb"
PDB_1BRS = FIXTURES / "1BRS.pdb"
CIF_1HSG = FIXTURES / "1HSG.cif"
PDB_1MEL = FIXTURES / "1MEL.pdb"


def _tamper_catcif_entry_and_reindex(
    archive_path: Path,
    entry_id: str,
    *,
    attacker_private_key: str | None = None,
    downgrade_mode: bool = False,
) -> None:
    """Mutate one entry inside ``archive_path`` and rewrite ``.idx.json`` with matching hashes."""
    arch = dm.CatCIFArchive.open(archive_path)
    orig_bytes = arch.read_entry_bytes(entry_id, verify_hash=False)
    # Non-vacuous coordinate edit inside an ATOM coordinate line
    orig_text = orig_bytes.decode("utf-8")
    idx_atom = orig_text.find("ATOM ")
    assert idx_atom >= 0
    line_end = orig_text.find("\n", idx_atom)
    line = orig_text[idx_atom:line_end]
    parts = line.split()
    # Perturb X coordinate column cleanly
    mutated_line = line
    for tok in parts:
        try:
            val = float(tok)
            if abs(val) > 1.0 and "." in tok:
                mutated_line = line.replace(tok, f"{val + 5.0:.3f}", 1)
                break
        except ValueError:
            continue
    assert mutated_line != line, "Anti-vacuity guard: tamper must alter coordinates"
    tampered_text = orig_text[:idx_atom] + mutated_line + orig_text[line_end:]
    assert tampered_text != orig_text

    entries: dict[str, str] = {}
    for eid in arch.list_entries():
        if eid == entry_id:
            entries[eid] = tampered_text
        else:
            entries[eid] = arch.read_entry_bytes(eid, verify_hash=False).decode("utf-8")

    # Preserve original DSSE envelope if not re-signing with attacker key and not downgrading
    idx_p = catcif_index_path(archive_path)
    orig_idx_doc = json.loads(idx_p.read_text(encoding="utf-8"))
    dm.write_catcif_archive(
        archive_path,
        entries,
        ed25519_private_key=attacker_private_key,
    )
    if attacker_private_key is None and not downgrade_mode:
        # Attack A: rewrite hashes/offsets while leaving original Ed25519 DSSE envelope stale
        new_idx = json.loads(idx_p.read_text(encoding="utf-8"))
        new_idx["integrity_mode"] = orig_idx_doc["integrity_mode"]
        if "dsse_envelope" in orig_idx_doc:
            new_idx["dsse_envelope"] = orig_idx_doc["dsse_envelope"]
        idx_p.write_text(json.dumps(new_idx, indent=2, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------------------
# §1.1 HIGH: CatCIF Fail-Closed Read Path (Attacks A–D) & MS-30 verify_order_bundle
# ---------------------------------------------------------------------------


class TestPartXIVCatCIFFailClosedAndOrderBundle:
    def test_catcif_attacks_a_b_c_d_fail_closed_across_all_readers(self, tmp_path: Path) -> None:
        priv, pub = generate_ed25519_keypair()
        att_priv, _ = generate_ed25519_keypair()

        arch_path = tmp_path / "signed.catcif"
        arch = dm.write_catcif_archive(
            arch_path,
            {"ubq": CIF_1UBQ, "hsg": CIF_1HSG},
            ed25519_private_key=priv,
        )
        good_root = arch.merkle_root_sha256

        # Baseline attested reads succeed across Pose.from_file, DesignTable.from_catcif, and toolbox
        pose_ok = dm.Pose.from_file(
            f"{arch_path}:ubq",
            device="cpu",
            catcif_public_key=pub,
            catcif_require_attested=True,
            catcif_expected_merkle_root=good_root,
        )
        assert pose_ok.n_residues == 76
        tbl_ok = dm.DesignTable.from_catcif(
            arch_path,
            ed25519_public_key=pub,
            require_attested=True,
            expected_merkle_root=good_root,
        )
        assert set(tbl_ok.design_ids) == {"ubq", "hsg"}

        # Wrong expected_merkle_root MUST fail closed
        with pytest.raises(RuntimeError, match="expected_merkle_root"):
            dm.Pose.from_file(
                f"{arch_path}:ubq",
                device="cpu",
                catcif_public_key=pub,
                catcif_expected_merkle_root="0" * 64,
            )

        # Attack A: tamper coordinates + re-hash index (stale DSSE envelope) -> blocked EVEN on default read!
        arch_a = tmp_path / "attack_a.catcif"
        dm.write_catcif_archive(
            arch_a, {"ubq": CIF_1UBQ, "hsg": CIF_1HSG}, ed25519_private_key=priv
        )
        _tamper_catcif_entry_and_reindex(arch_a, "ubq")
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(f"{arch_a}:ubq", device="cpu")
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(
                f"{arch_a}:ubq", device="cpu", catcif_public_key=pub, catcif_require_attested=True
            )
        with pytest.raises(RuntimeError):
            dm.DesignTable.from_catcif(arch_a)

        # Attack C: tamper + downgrade integrity_mode to integrity_only_unkeyed_sha256 -> blocked when key/require_attested supplied!
        arch_c = tmp_path / "attack_c.catcif"
        dm.write_catcif_archive(
            arch_c, {"ubq": CIF_1UBQ, "hsg": CIF_1HSG}, ed25519_private_key=priv
        )
        _tamper_catcif_entry_and_reindex(arch_c, "ubq", downgrade_mode=True)
        ver_c = dm.verify_catcif_archive(arch_c, ed25519_public_key=pub)
        assert ver_c.verified is False
        assert ver_c.verification_status == "failed"
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(f"{arch_c}:ubq", device="cpu", catcif_public_key=pub)
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(f"{arch_c}:ubq", device="cpu", catcif_require_attested=True)

        # Attack D: tamper + re-sign with attacker keypair -> blocked against trusted pubkey!
        arch_d = tmp_path / "attack_d.catcif"
        dm.write_catcif_archive(
            arch_d, {"ubq": CIF_1UBQ, "hsg": CIF_1HSG}, ed25519_private_key=priv
        )
        _tamper_catcif_entry_and_reindex(arch_d, "ubq", attacker_private_key=att_priv)
        ver_d = dm.verify_catcif_archive(arch_d, ed25519_public_key=pub)
        assert ver_d.verified is False and ver_d.verification_status == "failed"
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.Pose.from_file(
                f"{arch_d}:ubq", device="cpu", catcif_public_key=pub, catcif_require_attested=True
            )
        # Sibling CatCIF reader: decompose_ligand_fragments must ALSO refuse Attack D!
        with pytest.raises(RuntimeError, match="integrity failure"):
            dm.decompose_ligand_fragments(
                f"{arch_d}:hsg",
                ligand_resname="MK1",
                catcif_public_key=pub,
                catcif_require_attested=True,
            )

        # Attack B: delete .idx.json (index scrubbing) -> blocked under key or require_attested, loud warning on default!
        arch_b = tmp_path / "attack_b.catcif"
        dm.write_catcif_archive(arch_b, {"ubq": CIF_1UBQ}, ed25519_private_key=priv)
        catcif_index_path(arch_b).unlink()
        ver_b = dm.verify_catcif_archive(arch_b, ed25519_public_key=pub)
        assert ver_b.verified is False
        assert ver_b.index_loaded is False
        assert ver_b.verification_status == "failed"
        with pytest.raises(RuntimeError, match="no companion|integrity failure"):
            dm.Pose.from_file(f"{arch_b}:ubq", device="cpu", catcif_require_attested=True)
        with pytest.raises(RuntimeError, match="no companion|integrity failure"):
            dm.Pose.from_file(f"{arch_b}:ubq", device="cpu", catcif_public_key=pub)
        with pytest.raises(RuntimeError, match="no companion"):
            dm.DesignTable.from_catcif(arch_b, require_attested=True)
        # Default raw-scan without keys emits explicit UserWarning (never silent downgrade)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p_raw = dm.Pose.from_file(f"{arch_b}:ubq", device="cpu")
        assert p_raw.n_residues == 76
        assert any("has no signed" in str(w.message) for w in caught)

        # Live AgentToolbox load_pose & catcif_archive enforce pubkey + require_attested
        ws = AgentWorkspace(default_device="cpu", sandbox_root=tmp_path)
        tb = AgentToolbox(ws)
        ok_res = tb.call(
            "load_pose",
            {
                "path": f"{arch_path}:ubq",
                "pose_id": "ubq_attested",
                "device": "cpu",
                "catcif_public_key": pub,
                "catcif_require_attested": True,
            },
        )
        assert ok_res.ok is True
        bad_res = tb.call(
            "load_pose",
            {
                "path": f"{arch_d}:ubq",
                "pose_id": "ubq_forged",
                "device": "cpu",
                "catcif_public_key": pub,
                "catcif_require_attested": True,
            },
        )
        assert bad_res.ok is False
        ver_tool = tb.call(
            "catcif_archive",
            {
                "action": "verify",
                "archive_path": str(arch_path),
                "ed25519_public_key": pub,
                "require_attested": True,
                "expected_merkle_root": good_root,
            },
        )
        assert ver_tool.ok is True
        assert isinstance(ver_tool.data["verification"], dict)
        assert ver_tool.data["verification"]["verified"] is True

    def test_catcif_hmac_round_trip_and_error_paths(self, tmp_path: Path) -> None:
        hk = b"catcif-secret-hmac-key"
        arch_path = tmp_path / "hmac.catcif"
        arch = dm.write_catcif_archive(arch_path, {"ubq": CIF_1UBQ}, hmac_key=hk)
        assert arch.has_entry("ubq") is True
        assert arch.has_entry("nope") is False
        ver_ok = dm.verify_catcif_archive(
            arch_path, hmac_key=hk, require_status="authenticated_symmetric"
        )
        assert ver_ok.verified is True and ver_ok.verification_status == "authenticated_symmetric"
        ver_bad = dm.verify_catcif_archive(arch_path, hmac_key=b"wrong-key")
        assert ver_bad.verified is False and ver_bad.verification_status == "failed"
        with pytest.raises(KeyError):
            arch.entry_meta("missing")
        with pytest.raises(ValueError, match="at least one entry"):
            dm.write_catcif_archive(tmp_path / "empty.catcif", {})
        with pytest.raises(ValueError, match="at most one"):
            priv, _ = generate_ed25519_keypair()
            dm.write_catcif_archive(
                tmp_path / "both.catcif", {"ubq": CIF_1UBQ}, ed25519_private_key=priv, hmac_key=hk
            )

    def test_verify_order_bundle_ed25519_hmac_and_tamper_attacks(self, tmp_path: Path) -> None:
        priv, pub = generate_ed25519_keypair()
        att_priv, att_pub = generate_ed25519_keypair()
        s1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        s2 = "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADI"
        tbl = dm.DesignTable(
            [
                dm.DesignRow(
                    "d1",
                    s1,
                    (dm.StructureStepRecord("d1", str(PDB_1UBQ), "tmol_physics"),),
                    {"score": -42.0},
                ),
                dm.DesignRow(
                    "d2",
                    s2,
                    (dm.StructureStepRecord("d2", str(PDB_1BRS), "tmol_physics"),),
                    {"score": -39.0},
                ),
            ]
        )
        spec = dm.FrozenScorerSpec(
            name="order_spec",
            target_id="T1",
            metric_col="score",
            direction="min",
            pass_threshold=-20.0,
            required_structure_steps=("tmol_physics",),
        )
        # 1. Valid Ed25519 order bundle
        b_ed = tmp_path / "bundle_ed"
        rep_ed = dm.package_order_bundle(tbl, b_ed, scorer_spec=spec, signing_key=priv)
        assert rep_ed.to_dict()["n_ordered"] == 2
        v_ok = dm.verify_order_bundle(b_ed, ed25519_public_key=pub, require_attested=True)
        assert v_ok.verified is True
        assert v_ok.verification_status == "attested_asymmetric"
        assert v_ok.catcif_merkle_root_sha256 == rep_ed.catcif_merkle_root_sha256
        assert v_ok.to_dict()["verified"] is True

        # Wrong public key fails closed
        v_wrong = dm.verify_order_bundle(b_ed, ed25519_public_key=att_pub)
        assert v_wrong.verified is False and v_wrong.verification_status == "failed"

        # Extra-file injection fails closed
        (b_ed / "injected_evil.txt").write_text("evil", encoding="utf-8")
        v_extra = dm.verify_order_bundle(b_ed, ed25519_public_key=pub)
        assert v_extra.verified is False and "injected_evil.txt" in v_extra.extra_files
        (b_ed / "injected_evil.txt").unlink()

        # 1-byte tamper in ordered FASTA fails closed
        fasta = Path(rep_ed.fasta_path)
        orig_fasta = fasta.read_text(encoding="utf-8")
        fasta.write_text(orig_fasta.replace("MQIF", "AAAA", 1), encoding="utf-8")
        v_tamp = dm.verify_order_bundle(b_ed, ed25519_public_key=pub)
        assert v_tamp.verified is False and fasta.name in v_tamp.corrupted_files
        fasta.write_text(orig_fasta, encoding="utf-8")

        # Missing manifest file fails closed
        csv_path = Path(rep_ed.metrics_csv_path)
        csv_path.unlink()
        v_miss = dm.verify_order_bundle(b_ed, ed25519_public_key=pub)
        assert v_miss.verified is False and csv_path.name in v_miss.missing_files

        # 2. Valid HMAC order bundle + wrong key rejection
        b_hm = tmp_path / "bundle_hmac"
        hk = b"order-bundle-hmac-secret"
        dm.package_order_bundle(tbl, b_hm, scorer_spec=spec, hmac_key=hk)
        vh_ok = dm.verify_order_bundle(b_hm, hmac_key=hk, require_attested=True)
        assert vh_ok.verified is True and vh_ok.verification_status == "authenticated_symmetric"
        vh_bad = dm.verify_order_bundle(b_hm, hmac_key=b"wrong-hmac")
        assert vh_bad.verified is False

        # 3. Unsigned bundle rejected under require_attested=True, accepted as integrity_only otherwise
        b_uns = tmp_path / "bundle_unsigned"
        dm.package_order_bundle(tbl, b_uns, scorer_spec=spec)
        vu_ok = dm.verify_order_bundle(b_uns)
        assert vu_ok.verified is True and vu_ok.verification_status == "integrity_only"
        vu_req = dm.verify_order_bundle(b_uns, require_attested=True)
        assert vu_req.verified is False


# ---------------------------------------------------------------------------
# §1.2 & §1.3: Oracle Thread-Count Invariance, Provenance & CPU Batch Floors
# ---------------------------------------------------------------------------


class TestPartXIVOracleThreadPinningAndProvenance:
    def test_pure_python_capture_provenance_does_not_import_torch(self) -> None:
        code = (
            "import sys, demotic as dm; "
            "p = dm.capture_provenance(); "
            "assert 'torch' not in sys.modules; "
            "assert p.torch_num_threads is None; "
            "assert p.to_dict()['torch_num_threads'] is None"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    def test_sealed_oracles_are_bit_identical_across_thread_counts(self) -> None:
        prev_nt = torch.get_num_threads()
        try:
            p_brs = dm.Pose.from_file(PDB_1BRS, device="cpu")
            p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
            digests_bc: set[str] = set()
            digests_iq: set[str] = set()
            digests_os: set[str] = set()

            for nt in (1, 2, 4, 8):
                torch.set_num_threads(nt)
                assert dm.capture_provenance(pose=p_brs).torch_num_threads == nt

                b_bc = dm.run_domain_oracle(
                    "bindcraft_filters", pose=p_brs, config={"interface": "A_D"}
                )
                assert torch.get_num_threads() == nt
                assert b_bc.provenance is not None
                assert b_bc.provenance.torch_num_threads == 1
                assert b_bc.provenance.parameters["caller_torch_num_threads"] == nt
                digests_bc.add(b_bc.artifact_digest)

                b_iq = dm.run_domain_oracle(
                    "interface_quality", pose=p_brs, config={"interface": "A_D"}
                )
                assert torch.get_num_threads() == nt
                digests_iq.add(b_iq.artifact_digest)

                b_os = dm.run_domain_oracle(
                    "orthogonal_selector",
                    config={"candidates": {"brs": p_brs, "ptc": p_ptc}, "device": "cpu"},
                )
                assert torch.get_num_threads() == nt
                digests_os.add(b_os.artifact_digest)

            assert len(digests_bc) == 1
            assert len(digests_iq) == 1
            assert len(digests_os) == 1
        finally:
            torch.set_num_threads(prev_nt)

    @pytest.mark.parametrize("n_threads", [1, 2, 8])
    def test_batched_physics_engine_cpu_noise_floor_bounds_every_thread_count(
        self, n_threads: int
    ) -> None:
        prev_nt = torch.get_num_threads()
        try:
            torch.set_num_threads(n_threads)
            p_ubq = dm.Pose.from_file(PDB_1UBQ, device="cpu")
            p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
            p_brs = dm.Pose.from_file(PDB_1BRS, device="cpu")

            for plist in ([p_ubq], [p_brs, p_brs], [p_ubq, p_ptc], [p_ubq, p_brs]):
                rep = dm.batch_score_poses(plist, verify_top_k_on_cpu=len(plist))
                for e in rep.entries:
                    assert e.cpu_vs_batch_delta_reu is not None
                    assert e.cpu_vs_batch_delta_reu <= e.noise_floor_reu
                    if n_threads == 1 or len(plist) == 1:
                        assert e.noise_floor_reu == 0.0
                        assert e.cpu_vs_batch_delta_reu == 0.0

            ddg = dm.batch_interface_ddg([p_ptc, p_ptc], "E_I", verify_top_k_on_cpu=2)
            for e in ddg.entries:
                assert e.cpu_vs_batch_delta_reu is not None
                assert e.cpu_vs_batch_delta_reu <= e.noise_floor_reu
                if n_threads == 1:
                    assert e.noise_floor_reu == 0.0
                    assert e.cpu_vs_batch_delta_reu == 0.0
        finally:
            torch.set_num_threads(prev_nt)

    def test_cpu_noise_floor_helper_properties_and_validation(self) -> None:
        assert dm.cpu_batch_noise_floor_reu(5000, n_poses=1, n_threads=8) == 0.0
        assert dm.cpu_batch_noise_floor_reu(5000, n_poses=4, n_threads=1) == 0.0
        assert dm.cpu_batch_noise_floor_reu(
            5000, n_poses=4, n_threads=8
        ) == dm.cpu_cross_thread_noise_floor_reu(5000)
        assert dm.cpu_cross_thread_noise_floor_reu(2000) > dm.cpu_cross_thread_noise_floor_reu(1000)
        with pytest.raises(ValueError):
            dm.cpu_cross_thread_noise_floor_reu(0)
        with pytest.raises(ValueError):
            dm.cpu_batch_noise_floor_reu(1000, n_poses=0, n_threads=2)
        with pytest.raises(ValueError):
            dm.cpu_batch_noise_floor_reu(1000, n_poses=2, n_threads=0)


# ---------------------------------------------------------------------------
# §1.4 & §1.5: Safe DesignBlock Config Hashing & Authenticated Disk Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ThresholdCfg:
    cutoff: float
    tags: frozenset[str]


class TestPartXIVPipelineBlockConfigAndAuthenticatedCache:
    def test_custom_subclass_closure_predicates_and_opaque_blocks_never_collide(
        self, tmp_path: Path
    ) -> None:
        t = dm.DesignTable([dm.DesignRow(design_id="d1", metrics={"x": 2.0})])

        class ScaleBlock(dm.DesignBlock):
            name = "scale"

            def __init__(self, k: int, cfg: _ThresholdCfg, out_dir: Path) -> None:
                self.k = k
                self.cfg = cfg
                self.out_dir = out_dir
                self.extras = {"weights": [1.0, float(k)], "blob": b"abc"}

            def run(self, table: dm.DesignTable) -> dm.DesignTable:
                return dm.DesignTable(
                    [
                        r.with_update(add_metrics={"y": float(r.metrics["x"]) * self.k})
                        for r in table.rows
                    ]
                )

        b1 = ScaleBlock(10, _ThresholdCfg(1.0, frozenset({"a", "b"})), tmp_path / "p1")
        b2 = ScaleBlock(1000, _ThresholdCfg(1.0, frozenset({"a", "b"})), tmp_path / "p1")
        b3 = ScaleBlock(10, _ThresholdCfg(2.0, frozenset({"a", "b"})), tmp_path / "p1")
        b4 = ScaleBlock(10, _ThresholdCfg(1.0, frozenset({"a", "b"})), tmp_path / "p2")
        assert len({b1.config_sha256, b2.config_sha256, b3.config_sha256, b4.config_sha256}) == 4

        r1 = dm.VerifiedBlockPipeline([b1], cache_dir=tmp_path / "c").run(t)
        r2 = dm.VerifiedBlockPipeline([b2], cache_dir=tmp_path / "c").run(t)
        assert r1.output_table[0].metrics["y"] == 20.0
        assert r2.output_table[0].metrics["y"] == 2000.0
        assert r2.steps[0].cache_hit is False

        # DemoticProofGateBlock with closure-capturing predicates & functools.partial
        def _make_gate(cut: float) -> dm.DemoticProofGateBlock:
            return dm.DemoticProofGateBlock(
                predicate=lambda r: (float(r.metrics["x"]) < cut, "cut"),
                drop_failed=False,
            )

        g1, g2 = _make_gate(1.0), _make_gate(5.0)
        assert g1.is_cacheable() and g2.is_cacheable() and g1.config_sha256 != g2.config_sha256
        rg1 = dm.VerifiedBlockPipeline([g1], cache_dir=tmp_path / "cg").run(t)
        rg2 = dm.VerifiedBlockPipeline([g2], cache_dir=tmp_path / "cg").run(t)
        assert rg1.output_table[0].metrics["proof_gate_passed"] is False
        assert rg2.output_table[0].metrics["proof_gate_passed"] is True

        def _pred_fn(row: dm.DesignRow, *, limit: float) -> tuple[bool, str]:
            return float(row.metrics["x"]) <= limit, "lim"

        gp1 = dm.DemoticProofGateBlock(predicate=functools.partial(_pred_fn, limit=1.0))
        gp2 = dm.DemoticProofGateBlock(predicate=functools.partial(_pred_fn, limit=5.0))
        assert gp1.config_sha256 != gp2.config_sha256

        # Opaque stateful callable in ChaperoneBlockAdapter must bypass cache cleanly
        class _OpaqueAdapterObj:
            def __init__(self, v: int) -> None:
                self._hidden = v

            def run(self, records: list[dict[str, object]]) -> list[dict[str, object]]:
                return [{**r, "v": self._hidden} for r in records]

        ao1 = dm.ChaperoneBlockAdapter(_OpaqueAdapterObj(1), step_name="opaque")
        ao2 = dm.ChaperoneBlockAdapter(_OpaqueAdapterObj(2), step_name="opaque")
        assert ao1.is_cacheable() is False and ao2.is_cacheable() is False
        ro1 = dm.VerifiedBlockPipeline([ao1], cache_dir=tmp_path / "co").run(t)
        ro2 = dm.VerifiedBlockPipeline([ao2], cache_dir=tmp_path / "co").run(t)
        assert ro1.output_table[0].metrics["v"] == 1 and ro2.output_table[0].metrics["v"] == 2
        assert ro1.steps[0].note == "uncacheable_opaque_config"

    def test_disk_cache_tamper_deleted_sidecar_and_unauthenticated_signing_refusal(
        self, tmp_path: Path
    ) -> None:
        priv, pub = generate_ed25519_keypair()
        att_priv, _ = generate_ed25519_keypair()
        t = dm.DesignTable([dm.DesignRow(design_id="d1", metrics={"x": 3.0})])

        class DoubleBlock(dm.DesignBlock):
            name = "double"

            def run(self, table: dm.DesignTable) -> dm.DesignTable:
                return dm.DesignTable(
                    [
                        r.with_update(add_metrics={"y": float(r.metrics["x"]) * 2.0})
                        for r in table.rows
                    ]
                )

        blk = DoubleBlock()
        cdir = tmp_path / "cache_ed"
        rep1 = dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, signing_key=priv)
        assert rep1.steps[0].cache_integrity == "recomputed"
        assert rep1.dsse_envelope is not None
        ok_sig, _, _ = verify_dsse_envelope(
            rep1.dsse_envelope, public_key=pub, expected_artifact_domain=dm.PIPELINE_RECEIPT_DOMAIN
        )
        assert ok_sig is True

        # Legitimate signed reuse works with signing_key or cache_public_key
        rep2 = dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, signing_key=priv)
        assert rep2.steps[0].cache_hit is True
        assert rep2.steps[0].cache_integrity == "cryptographically_verified"
        rep3 = dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, cache_public_key=pub)
        assert rep3.steps[0].cache_hit is True
        assert rep3.steps[0].cache_integrity == "cryptographically_verified"
        # Unsigned read over signed cache auto-verifies embedded DSSE
        rep4 = dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t)
        assert (
            rep4.steps[0].cache_hit is True and rep4.steps[0].cache_integrity == "digest_verified"
        )

        # Wrong key refused
        with pytest.raises(RuntimeError, match="DSSE verification failed"):
            dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, signing_key=att_priv)

        # Attack 1: raw JSONL tamper refused on both unsigned and signed runs
        jpath = next(cdir.glob("*.jsonl"))
        mpath = next(cdir.glob("*.cache_meta.json"))
        orig_j = jpath.read_text(encoding="utf-8")
        orig_m = mpath.read_text(encoding="utf-8")
        jpath.write_text(orig_j.replace("6.0", "-9999.0"), encoding="utf-8")
        with pytest.raises(RuntimeError, match="tamper"):
            dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t)
        with pytest.raises(RuntimeError, match="tamper"):
            dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, signing_key=priv)

        # Attack 3: re-hash unkeyed sidecar after tamper -> REFUSED under signing_key=priv!
        forged_tbl = dm.DesignTable.from_jsonl(jpath)
        meta_doc = json.loads(orig_m)
        meta_doc["file_sha256"] = hashlib.sha256(jpath.read_bytes()).hexdigest()
        meta_doc["table_sha256"] = forged_tbl.table_sha256
        meta_doc["integrity_mode"] = "integrity_only"
        meta_doc.pop("dsse_envelope", None)
        mpath.write_text(json.dumps(meta_doc), encoding="utf-8")
        with pytest.raises(RuntimeError, match="unauthenticated disk cache"):
            dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t, signing_key=priv)

        # Attack 2: delete sidecar -> REFUSED even on unsigned read
        mpath.unlink()
        with pytest.raises(RuntimeError, match="missing companion"):
            dm.VerifiedBlockPipeline([blk], cache_dir=cdir).run(t)

        # HMAC cache round-trip & wrong-key refusal
        hdir = tmp_path / "cache_hmac"
        hk = b"pipeline-hmac-key"
        rh1 = dm.VerifiedBlockPipeline([blk], cache_dir=hdir).run(t, hmac_key=hk)
        assert rh1.hmac_hex is not None
        rh2 = dm.VerifiedBlockPipeline([blk], cache_dir=hdir).run(t, hmac_key=hk)
        assert rh2.steps[0].cache_hit is True
        assert rh2.steps[0].cache_integrity == "cryptographically_verified"
        with pytest.raises(RuntimeError, match="HMAC-SHA256 verification failed"):
            dm.VerifiedBlockPipeline([blk], cache_dir=hdir).run(t, hmac_key=b"bad-key")

    def test_design_table_operations_and_kin_relax_block(self, tmp_path: Path) -> None:
        tbl = dm.DesignTable.from_paths([PDB_1UBQ, PDB_2PTC])
        assert tbl.get("1UBQ") is not None and tbl.get("missing") is None
        tbl_m = dm.DesignTable(
            [
                tbl[0].with_update(add_metrics={"score": -10.0, "ok": True}),
                tbl[1].with_update(add_metrics={"score": float("nan")}),
            ]
        )
        filt = tbl_m.filter_by_metric("score", min_val=-20.0, max_val=0.0)
        assert len(filt) == 1 and filt[0].design_id == "1UBQ"
        s_min = tbl_m.sorted_by("score", direction="min")
        assert s_min[0].design_id == "1UBQ"
        merged = dm.DesignTable.merge(tbl, tbl_m)
        assert merged[0].metrics["score"] == -10.0
        rebuilt = dm.DesignTable.from_records(merged.to_records())
        assert rebuilt.table_sha256 == merged.table_sha256

        # to_catcif + from_catcif round-trip
        sealed_tbl, arch = tbl.to_catcif(tmp_path / "tbl.catcif")
        assert arch.n_entries == 2
        from_arch = dm.DesignTable.from_catcif(arch.archive_path)
        assert set(from_arch.design_ids) == set(sealed_tbl.design_ids)

        # DemoticKinRelaxBlock end-to-end
        kin_blk = dm.DemoticKinRelaxBlock(tmp_path / "kin.catcif", device="cpu", max_iter=5)
        rep = dm.VerifiedBlockPipeline([kin_blk]).run(dm.DesignTable.from_paths([PDB_1UBQ]))
        assert rep.n_output_rows == 1
        assert "kin_final_energy_reu" in rep.output_table[0].metrics

        # DemoticProofGateBlock min_metrics + missing/nonfinite rejection
        gate = dm.DemoticProofGateBlock(
            max_metrics={"score": -5.0}, min_metrics={"min_req": 1.0}, drop_failed=False
        )
        gated = gate.run(tbl_m)
        assert all(r.metrics["proof_gate_passed"] is False for r in gated.rows)
        assert "missing:min_req" in str(gated[0].metrics["proof_gate_reasons"])

        with pytest.raises(ValueError, match="Duplicate design_id"):
            dm.DesignTable([tbl[0], tbl[0]])


# ---------------------------------------------------------------------------
# §1.6 Deep Branch Coverage Across v0.18.0 Modules
# ---------------------------------------------------------------------------


class TestV0180DeepBranchCoverage:
    def test_ms23_dna_4mer_pucker_glycosidic_and_gradients(self) -> None:
        db = tmol.ParameterDatabase.get_default()
        rts = ResidueTypeSet.from_database(db.chemical)
        names = ["DA:na5prime", "DC", "DG", "DT:na3prime"]
        bt_map = {bt.name: bt for bt in rts.residue_types}
        pbt = PackedBlockTypes.from_restype_list(
            db.chemical, rts, [bt_map[n] for n in names], torch.device("cpu")
        )
        ps = PoseStackBuilder.from_block_type_names(pbt, [names], [[4]])
        ps = attr.evolve(ps, coords=_ideal_chained_coords(ps))
        dna_pose = dm.Pose(ps, name="dna_4mer")

        rep = dm.analyze_metal_and_na_physics(dna_pose, compute_gradients=True)
        assert rep.n_nucleotides == 4
        assert rep.n_metal_ions == 0
        assert (
            rep.na_grad_rms is not None and np.isfinite(rep.na_grad_rms) and rep.na_grad_rms > 0.0
        )
        for s in rep.nucleic_acid_strains:
            assert s.sugar_pucker_delta_deg is not None
            assert s.pucker_state == "C2'-endo"
            assert s.glycosidic_chi_deg is not None
            assert s.glycosidic_state == "anti"
            assert s.grad_norm_reu_per_A is not None and np.isfinite(s.grad_norm_reu_per_A)

        rep_nograd = dm.analyze_metal_and_na_physics(dna_pose, compute_gradients=False)
        assert rep_nograd.na_grad_rms is None
        with pytest.raises(ValueError, match="donor_cutoff_A"):
            dm.analyze_metal_and_na_physics(dna_pose, donor_cutoff_A=0.0)

    def test_ms27_interchain_anchor_validation_and_cuda_graph(self) -> None:
        p_ubq = dm.Pose.from_file(PDB_1UBQ, device="cpu")
        p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
        eng = dm.BatchedPhysicsEngine()

        # Interchain CA anchor constraint + constrained CPU verification
        rep_anch = eng.batch_score(
            [p_ptc],
            constraints=[
                dm.NativeConstraintSpec(
                    kind="interchain_ca_anchor", sd_A=0.5, weight=1.0, chain_a="E", chain_b="I"
                )
            ],
            verify_top_k_on_cpu=1,
        )
        assert rep_anch.constraints_applied is True
        assert rep_anch.entries[0].cpu_vs_batch_delta_reu == 0.0

        # Validation error paths
        with pytest.raises(ValueError, match="at least one Pose"):
            eng.batch_score([])
        with pytest.raises(ValueError, match="verify_top_k_on_cpu"):
            eng.batch_score([p_ubq], verify_top_k_on_cpu=-1)
        with pytest.raises(ValueError, match="sd_A"):
            eng.batch_score([p_ubq], constraints=[dm.NativeConstraintSpec(sd_A=0.0)])
        with pytest.raises(ValueError, match="weight"):
            eng.batch_score([p_ubq], constraints=[dm.NativeConstraintSpec(weight=-1.0)])
        with pytest.raises(ValueError, match="chain_a and chain_b"):
            eng.batch_score(
                [p_ptc], constraints=[dm.NativeConstraintSpec(kind="interchain_ca_anchor")]
            )
        with pytest.raises(RuntimeError, match="requires a CUDA Pose"):
            eng.capture_cuda_graph_scorer(p_ubq)

        # Live CUDA-graph capture verification when GPU is present
        if torch.cuda.is_available():
            p_gpu = p_ubq.to("cuda")
            _, ver = eng.capture_cuda_graph_scorer(p_gpu)
            assert ver.within_cuda_noise_floor is True
            assert ver.grad_cosine_similarity > 0.9999

    def test_ms29_monitor_bounded_views_campaign_inspector_and_gates(self, tmp_path: Path) -> None:
        # Multi-line + multi-byte UTF-8 artifact testing raw cursor, start_line, tail, summary
        doc = tmp_path / "campaign_log.md"
        lines = ["# Header\n", "alpha βγδ line\n"] + [
            f"log entry {i}: ΔG=-{i}.5\n" for i in range(40)
        ]
        doc.write_text("".join(lines), encoding="utf-8")

        s_raw1 = dm.read_bounded_artifact(
            doc, sandbox_root=tmp_path, view="raw", cursor=0, max_bytes=120
        )
        assert s_raw1.truncated is True and s_raw1.next_cursor is not None
        assert s_raw1.to_dict()["view"] == "raw"
        s_raw2 = dm.read_bounded_artifact(
            doc, sandbox_root=tmp_path, view="raw", cursor=s_raw1.next_cursor, max_bytes=120
        )
        assert s_raw2.start_byte == s_raw1.end_byte

        s_line = dm.read_bounded_artifact(
            doc, sandbox_root=tmp_path, view="raw", start_line=5, max_lines=5
        )
        assert "log entry 2" in s_line.content
        s_tail = dm.read_bounded_artifact(
            doc, sandbox_root=tmp_path, view="raw", tail=True, max_lines=5
        )
        assert "log entry 39" in s_tail.content
        s_sum = dm.read_bounded_artifact(doc, sandbox_root=tmp_path, view="summary", max_lines=10)
        assert "omitted" in s_sum.content

        with pytest.raises(ValueError, match="not found"):
            dm.read_bounded_artifact(doc, sandbox_root=tmp_path, view="section", section="NoSuch")
        with pytest.raises(ValueError, match="start_line"):
            dm.read_bounded_artifact(doc, sandbox_root=tmp_path, view="raw", start_line=0)
        with pytest.raises(IsADirectoryError):
            dm.read_bounded_artifact(tmp_path, sandbox_root=tmp_path)

        # inspect_campaign across valid JSONL, failed rows, malformed JSONL, and failures JSON
        camp_dir = tmp_path / "camp"
        camp_dir.mkdir()
        tbl = dm.DesignTable(
            [
                dm.DesignRow("ok1", "ACDE", (), {"score": -20.0, "proof_gate_passed": True}),
                dm.DesignRow(
                    "bad1",
                    "ACDF",
                    (),
                    {"score": 5.0, "proof_gate_passed": False, "proof_gate_reasons": "clash"},
                ),
            ]
        )
        tbl.to_jsonl(camp_dir / "stage1.jsonl")
        (camp_dir / "broken.jsonl").write_text("{not-json\n", encoding="utf-8")
        (camp_dir / "meta.json").write_text(
            json.dumps({"failures": {"timeout": 2}}), encoding="utf-8"
        )
        for vmode in ("summary", "failures", "funnel", "candidates"):
            cv = dm.inspect_campaign(camp_dir, view=vmode)
            assert cv.n_designs_total == 2 and cv.n_passed == 1 and cv.n_failed == 1
            assert cv.failure_reasons.get("clash") == 1
            assert cv.failure_reasons.get("timeout") == 2
            assert cv.failure_reasons.get("unparseable_jsonl") == 1
            assert cv.to_dict()["view"] == vmode

        # wilson_confidence_interval & evaluate_campaign_gate branches
        assert dm.wilson_confidence_interval(0, 0) == (0.0, 1.0)
        with pytest.raises(ValueError):
            dm.wilson_confidence_interval(5, 3)

        g_futile = dm.evaluate_campaign_gate(
            "weak", n_passed=1, n_total=60, baseline_rate=0.05, target_rate=0.25
        )
        assert (
            g_futile.decision == "halt_futile" and g_futile.to_dict()["decision"] == "halt_futile"
        )
        g_cont = dm.evaluate_campaign_gate(
            "pilot", n_passed=2, n_total=10, baseline_rate=0.05, target_rate=0.25
        )
        assert g_cont.decision == "continue_pilot"
        with pytest.raises(ValueError, match="sequential_diffs"):
            dm.evaluate_campaign_gate("bad_seq", n_passed=2, n_total=5, sequential_diffs=[2.5])

    def test_chaperone_duck_typed_bridges_and_error_paths(self) -> None:
        raw_rows = [
            {
                "design_id": "d1",
                "structures": [{"name": "d1", "path": str(PDB_1UBQ), "metadata": {"step": "gen"}}],
                "metrics": json.dumps({"score": -12.5, "nested": [1, 2]}),
                "sequences": json.dumps({"A": "MQIFVK"}),
                "extra_col": 42,
            },
            {
                "structures": [{"name": "", "path": str(PDB_2PTC)}],
                "sequences": json.dumps(["IVGGYT"]),
            },
            {
                "design_id": "d1",  # duplicate ID -> disambiguated cleanly
                "structures": [{"name": "d1", "path": str(PDB_1BRS)}],
                "sequences": "AQVINT",
            },
        ]

        class _FakePolarsDF:
            def to_dicts(self) -> list[dict[str, object]]:
                return raw_rows

        class _FakeHandler:
            df = _FakePolarsDF()

        class _FakePandasDF:
            columns = ["design_id", "structures", "metrics"]

            def to_dict(self, *, orient: str = "records") -> list[dict[str, object]]:
                assert orient == "records"
                return raw_rows

        t_handler = dm.from_chaperone_handler(_FakeHandler())
        t_polars = dm.from_chaperone_handler(_FakePolarsDF())
        t_pandas = dm.from_chaperone_handler(_FakePandasDF())
        assert t_handler.table_sha256 == t_polars.table_sha256 == t_pandas.table_sha256
        assert len(t_handler) == 3
        assert t_handler[0].sequence == "MQIFVK"
        assert t_handler[1].sequence == "IVGGYT"
        assert t_handler[2].design_id == "d1_2" and t_handler[2].sequence == "AQVINT"

        assert "bridge_mode" in dm.detect_chaperone_runtime().to_dict()
        with pytest.raises(TypeError):
            dm.from_chaperone_handler(12345)
        with pytest.raises(TypeError):
            dm.ChaperoneBlockAdapter(12345).run(t_handler)
        if not dm.detect_chaperone_runtime().chaperone_installed:
            with pytest.raises(ImportError, match="chaperone-pipelines is not installed"):
                dm.to_chaperone_handler(t_handler)


# ---------------------------------------------------------------------------
# MS-31..MS-35: Minimal-Intervention Paradigm Property & Falsification Suite
# ---------------------------------------------------------------------------


def _make_local_ca_clash(pose: dm.Pose, idx_a: int, idx_b: int, dist_A: float = 1.2) -> dm.Pose:
    arr = pose.to_atom_array()
    c = np.asarray(arr.coord, dtype=np.float64).copy()
    ca_idx = np.where(arr.atom_name == "CA")[0]
    ai_ca = ca_idx[idx_a]
    bi_ca = ca_idx[idx_b]
    vec = c[ai_ca] - c[bi_ca]
    nrm = float(np.linalg.norm(vec))
    unit = vec / nrm if nrm > 1e-8 else np.array([1.0, 0.0, 0.0])
    target_ca = c[bi_ca] + dist_A * unit
    delta = target_ca - c[ai_ca]
    # Shift the entire residue rigidly so covalent intra-residue geometry stays intact!
    res_mask = (arr.chain_id == arr.chain_id[ai_ca]) & (arr.res_id == arr.res_id[ai_ca])
    c[res_mask] += delta
    return pose.with_coords(c)


class TestMS31MinimalInterventionProperties:
    def test_primal_dual_soundness_and_cis_proline_preservation(self) -> None:
        # 1UBQ local clash -> exact rational L <= U, L_dual >= L_match, low rho, certifies_accuracy=False
        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        p_bad = _make_local_ca_clash(p_ubq, 10, 11, dist_A=1.2)
        rep_pose, cert = dm.project_minimal_intervention(p_bad)
        assert cert.feasible is True
        assert cert.certifies_accuracy is False
        assert cert.irreparable_within_budget is False
        assert cert.lagrangian_dual_lower_bound_A2 >= cert.matching_lower_bound_A2 - 1e-9
        assert cert.displacement_sq_lower_bound_A2 > 0.0
        assert cert.displacement_sq_achieved_A2 >= cert.displacement_sq_lower_bound_A2 - 1e-6
        assert cert.optimality_ratio is not None and 1.0 <= cert.optimality_ratio <= 1.6
        assert cert.bound_coverage_fraction == pytest.approx(1.0)
        assert cert.n_violations_after == 0
        assert len(cert.per_atom_blame) >= cert.n_displaced_atoms
        assert len(cert.lean_certificates) >= 1
        d = cert.to_dict()
        assert d["certifies_accuracy"] is False and d["feasible"] is True
        assert "/" in cert.lower_bound_exact_fraction or cert.lower_bound_exact_fraction.isdigit()

        # Zero-violation input must refuse vacuous optimality & coverage claims (§8.3 / §8.6.3)
        c_self = dm.certify_minimal_intervention(rep_pose, rep_pose)
        assert c_self.feasible is True and c_self.displacement_sq_achieved_A2 == pytest.approx(0.0)
        assert c_self.optimality_ratio is None
        assert c_self.exactly_minimal is None
        assert c_self.bound_coverage_fraction is None
        assert c_self.stop_reason == "already_feasible"
        assert "no optimality claim is made" in c_self.summary

        # Moving an already-feasible pose yields optimality_ratio = inf (never falsely optimal!)
        p_mv = rep_pose.with_coords(
            rep_pose.coords_numpy().astype(np.float64) + np.array([0.05, 0.0, 0.0])
        )
        c_mv = dm.certify_minimal_intervention(rep_pose, p_mv)
        assert c_mv.feasible is True
        assert c_mv.optimality_ratio is not None and not np.isfinite(c_mv.optimality_ratio)
        assert c_mv.exactly_minimal is False

        # 1MEL has native cis-Prolines (~2.95 A): must be preserved cleanly with tight rho!
        p_mel = dm.Pose.from_file(PDB_1MEL, device="cpu")
        p_mel_bad = _make_local_ca_clash(p_mel, 5, 6, dist_A=1.8)
        _, c_mel = dm.project_minimal_intervention(p_mel_bad)
        assert c_mel.feasible is True
        assert c_mel.optimality_ratio is not None and c_mel.optimality_ratio <= 1.5
        assert c_mel.displacement_sq_achieved_A2 >= c_mel.displacement_sq_lower_bound_A2 - 1e-6

    def test_star_triangle_dual_dominates_matching_and_heavy_atom_scope(self) -> None:
        # Triangle/star defect: pull CA 10 close to CA 11, 12, and 30 -> dual strictly beats matching!
        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        arr = p_ubq.to_atom_array()
        c = np.asarray(arr.coord, dtype=np.float64).copy()
        ca_idx = np.where(arr.atom_name == "CA")[0]
        # Collapse 3 non-adjacent CAs toward one cluster center to create overlapping clash graph
        center = c[ca_idx[10]].copy()
        c[ca_idx[25]] = center + np.array([1.2, 0.0, 0.0])
        c[ca_idx[40]] = center + np.array([0.0, 1.2, 0.0])
        c[ca_idx[55]] = center + np.array([0.0, 0.0, 1.2])
        arr_star = arr.copy()
        arr_star.coord = c.astype(np.float32)
        p_star = dm.Pose.from_atom_array(arr_star)
        fl = dm.compute_lean_displacement_floor(p_star)
        assert fl.lagrangian_dual_lower_bound_A2 > fl.matching_lower_bound_A2
        assert fl.lower_bound_A2 == pytest.approx(fl.lagrangian_dual_lower_bound_A2)
        assert len(fl.shadow_prices) >= 3
        assert (
            fl.to_dict()["lagrangian_dual_lower_bound_A2"] > fl.to_dict()["matching_lower_bound_A2"]
        )

        _, cert_star = dm.project_minimal_intervention(p_star)
        assert cert_star.feasible is True
        assert (
            cert_star.displacement_sq_achieved_A2 >= cert_star.displacement_sq_lower_bound_A2 - 1e-6
        )

        # Heavy-atom scope on local heavy-atom clash
        p_ha_bad = _make_local_ca_clash(p_ubq, 10, 11, dist_A=1.5)
        spec_ha = dm.MinimalConstraintSpec(scope="heavy_atoms")
        _, cert_ha = dm.project_minimal_intervention(
            p_ha_bad, constraints=spec_ha, max_outer_iters=6
        )
        assert cert_ha.scope == "heavy_atoms"
        assert cert_ha.displacement_sq_lower_bound_A2 > 0.0
        assert cert_ha.displacement_sq_achieved_A2 >= cert_ha.displacement_sq_lower_bound_A2 - 1e-5

    def test_chirality_drops_bound_coverage_honestly_and_input_validation(self) -> None:
        # Mirror-reflecting 1UBQ makes all L-amino acids D-chiral -> bound_coverage_fraction < 1.0!
        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        arr = p_ubq.to_atom_array()
        c_mir = np.asarray(arr.coord, dtype=np.float64).copy()
        c_mir[:, 0] = -c_mir[:, 0]
        arr_mir = arr.copy()
        arr_mir.coord = c_mir.astype(np.float32)
        p_mir = dm.Pose.from_atom_array(arr_mir)
        fl_mir = dm.compute_lean_displacement_floor(p_mir)
        assert fl_mir.n_uncovered_violations > 0
        assert fl_mir.bound_coverage_fraction < 1.0

        # Validation error paths
        with pytest.raises(ValueError, match="bond_min_A < bond_max_A"):
            dm.MinimalConstraintSpec(bond_min_A=4.0, bond_max_A=3.5)
        with pytest.raises(ValueError, match="steric_min_A"):
            dm.MinimalConstraintSpec(steric_min_A=0.0)
        with pytest.raises(ValueError, match="budget_A2"):
            dm.certify_minimal_intervention(p_ubq, p_ubq, budget_A2=-1.0)
        with pytest.raises(ValueError, match="budget_A2"):
            dm.project_minimal_intervention(p_ubq, budget_A2=-0.1)
        p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
        with pytest.raises(ValueError, match="identical atom counts"):
            dm.certify_minimal_intervention(p_ubq, p_ptc)


class TestMS32BlameCatCIFCryptographicTamper:
    def test_ed25519_hmac_unsigned_sealing_and_fail_closed_tamper_matrix(
        self, tmp_path: Path
    ) -> None:
        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        p_bad = _make_local_ca_clash(p_ubq, 10, 11, dist_A=1.2)
        p_rep, cert = dm.project_minimal_intervention(p_bad)

        priv, pub = generate_ed25519_keypair()
        _, wrong_pub = generate_ed25519_keypair()
        hkey = b"demotic-ms32-hmac-secret-key-01"

        # 1. Ed25519 DSSE attested bundle
        arch_ed = tmp_path / "ed.catcif"
        _, m_ed = dm.seal_minimal_intervention_catcif(
            p_bad, p_rep, cert, arch_ed, ed25519_private_key=priv
        )
        ver_ok = dm.verify_minimal_intervention_catcif(
            arch_ed, ed25519_public_key=pub, require_attested=True
        )
        assert ver_ok.verified is True and ver_ok.verification_status == "attested_asymmetric"
        assert ver_ok.n_blame_entries == len(cert.per_atom_blame)
        assert ver_ok.to_dict()["verified"] is True

        # Wrong public key -> fails closed
        ver_wrong = dm.verify_minimal_intervention_catcif(
            arch_ed, ed25519_public_key=wrong_pub, require_attested=True
        )
        assert ver_wrong.verified is False and ver_wrong.verification_status == "failed"

        # 1-byte tamper inside .blame.json -> fails closed
        tampered_txt = m_ed.read_text(encoding="utf-8").replace(
            '"feasible": true', '"feasible": false', 1
        )
        m_ed.write_text(tampered_txt, encoding="utf-8")
        ver_tamper = dm.verify_minimal_intervention_catcif(arch_ed, ed25519_public_key=pub)
        assert ver_tamper.verified is False and ver_tamper.verification_status == "failed"

        # 2. HMAC-SHA256 authenticated bundle + wrong HMAC key refusal
        arch_hm = tmp_path / "hm.catcif"
        dm.seal_minimal_intervention_catcif(p_bad, p_rep, cert, arch_hm, hmac_key=hkey)
        ver_hm = dm.verify_minimal_intervention_catcif(
            arch_hm, hmac_key=hkey, require_attested=True
        )
        assert ver_hm.verified is True and ver_hm.verification_status == "authenticated_symmetric"
        ver_hm_bad = dm.verify_minimal_intervention_catcif(arch_hm, hmac_key=b"wrong-key")
        assert ver_hm_bad.verified is False and ver_hm_bad.verification_status == "failed"

        # 3. Unsigned bundle: passes unkeyed integrity, refused when require_attested=True
        arch_un = tmp_path / "un.catcif"
        _, m_un = dm.seal_minimal_intervention_catcif(p_bad, p_rep, cert, arch_un)
        ver_un = dm.verify_minimal_intervention_catcif(arch_un)
        assert ver_un.verified is True
        ver_un_strict = dm.verify_minimal_intervention_catcif(arch_un, require_attested=True)
        assert ver_un_strict.verified is False

        # Missing & corrupted manifest -> fail closed
        m_un.write_text("{broken json", encoding="utf-8")
        assert dm.verify_minimal_intervention_catcif(arch_un).verified is False
        m_un.unlink()
        assert dm.verify_minimal_intervention_catcif(arch_un).verified is False

        with pytest.raises(ValueError, match="at most one"):
            dm.seal_minimal_intervention_catcif(
                p_bad,
                p_rep,
                cert,
                tmp_path / "both.catcif",
                ed25519_private_key=priv,
                hmac_key=hkey,
            )


class TestMS33StructuralReachProperties:
    def test_interface_reach_taxonomy_noise_ambiguity_disulfides_and_monomer(self) -> None:
        p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")
        rep_cuda = dm.analyze_structural_reach(
            p_ptc, interface="E_I", max_ablations=4, noise_floor_policy="cuda_bound"
        )
        assert rep_cuda.n_never_scored > 100
        assert rep_cuda.n_not_ablated > 0
        assert rep_cuda.noise_floor_reu > 0.0
        assert len(rep_cuda.inputs_digest) == 64
        assert "NOT" in rep_cuda.honesty_caveat or "not" in rep_cuda.honesty_caveat.lower()
        assert len(rep_cuda.do_not_mutate_residues) >= 12  # protects 2PTC disulfides!
        assert rep_cuda.to_dict()["inputs_digest"] == rep_cuda.inputs_digest

        # Tight threshold triggers real load_bearing hotspot (I:39 ARG) + changes inputs_digest
        rep_tight = dm.analyze_structural_reach(
            p_ptc,
            interface="E_I",
            max_dG_separated=rep_cuda.baseline_energy_reu + 1.5,
            max_ablations=4,
            noise_floor_policy="cuda_bound",
        )
        assert rep_tight.n_load_bearing >= 1
        assert rep_tight.inputs_digest != rep_cuda.inputs_digest

        # Gate within 0.5 * noise_floor triggers noise_ambiguous instead of false certainty
        rep_ambig = dm.analyze_structural_reach(
            p_ptc,
            interface="E_I",
            max_dG_separated=rep_cuda.baseline_energy_reu + 0.5 * rep_cuda.noise_floor_reu,
            min_sc=None,
            min_dSASA=None,
            max_ablations=3,
            noise_floor_policy="cuda_bound",
        )
        assert rep_ambig.n_noise_ambiguous >= 1
        assert len(rep_ambig.noise_ambiguous_residues) == rep_ambig.n_noise_ambiguous

        # Monomer mode with explicit residue_labels + cpu_cross_thread & exact policies
        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        rep_mono = dm.analyze_structural_reach(
            p_ubq,
            interface=None,
            residue_labels=["A:1", "A:2"],
            max_ablations=2,
            noise_floor_policy="cpu_cross_thread",
        )
        assert rep_mono.interface is None and rep_mono.noise_floor_reu > 0.0
        assert rep_mono.n_never_scored == 0
        rep_exact = dm.analyze_structural_reach(
            p_ubq,
            interface=None,
            residue_labels=["A:1"],
            max_ablations=1,
            noise_floor_policy="exact",
        )
        assert rep_exact.noise_floor_reu == 0.0

        # Error paths
        with pytest.raises(ValueError, match="interaction_shell_A"):
            dm.analyze_structural_reach(p_ubq, interaction_shell_A=-1.0)
        with pytest.raises(ValueError, match="max_ablations"):
            dm.analyze_structural_reach(p_ubq, max_ablations=-1)


class TestMS34KinematicPathDisagreement:
    def test_soft_continuous_vs_chirality_incompatible_and_cross_family_integration(self) -> None:
        p1 = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        arr1 = p1.to_atom_array()
        c1 = np.asarray(arr1.coord, dtype=np.float64)

        # 1. Soft shear -> conformational_continuous + safe consensus_midpoint_pose
        arr_soft = arr1.copy()
        z_norm = (c1[:, 2] - c1[:, 2].mean()) / max(float(c1[:, 2].std()), 1.0)
        arr_soft.coord = (
            c1 + np.column_stack([0.35 * z_norm, np.zeros_like(z_norm), np.zeros_like(z_norm)])
        ).astype(np.float32)
        p_soft = dm.Pose.from_atom_array(arr_soft)
        g_soft = dm.assess_kinematic_path_disagreement(p1, p_soft, n_waypoints=5)
        assert g_soft.verdict == "conformational_continuous"
        assert g_soft.consensus_safe is True and g_soft.consensus_midpoint_pose is not None
        assert g_soft.chirality_conflict is False
        assert g_soft.to_dict()["has_consensus_midpoint_pose"] is True

        # 2. Mirror reflection -> topologically_incompatible + chirality_conflict + midpoint refused
        arr_mir = arr1.copy()
        c_mir = c1.copy()
        c_mir[:, 0] = -c_mir[:, 0]
        arr_mir.coord = c_mir.astype(np.float32)
        p_mir = dm.Pose.from_atom_array(arr_mir)
        g_mir = dm.assess_kinematic_path_disagreement(p1, p_mir, n_waypoints=5)
        assert g_mir.verdict == "topologically_incompatible"
        assert g_mir.chirality_conflict is True
        assert g_mir.consensus_safe is False and g_mir.consensus_midpoint_pose is None
        assert g_mir.to_dict()["has_consensus_midpoint_pose"] is False

        # 3. cross_family_verify(..., check_path_feasibility=True) integration
        from demotic.predict.backends import PredictedComplex

        p2 = dm.Pose.from_file(PDB_2PTC, device="cpu")
        arr2 = p2.to_atom_array()
        c2 = np.asarray(arr2.coord, dtype=np.float64)
        arr2_mir = arr2.copy()
        c2_mir = c2.copy()
        c2_mir[:, 0] = -c2_mir[:, 0]
        arr2_mir.coord = c2_mir.astype(np.float32)
        p2_mir = dm.Pose.from_atom_array(arr2_mir)
        cf = dm.cross_family_verify(
            interface="E_I",
            predictions=[
                (
                    "boltz_sim",
                    "boltz",
                    PredictedComplex(
                        pose=p2,
                        pae=None,
                        plddt=np.full(p2.n_residues, 90.0),
                        source="boltz",
                        iptm=0.88,
                        ptm=0.88,
                    ),
                ),
                (
                    "chai_sim",
                    "chai",
                    PredictedComplex(
                        pose=p2_mir,
                        pae=None,
                        plddt=np.full(p2.n_residues, 90.0),
                        source="chai",
                        iptm=0.88,
                        ptm=0.88,
                    ),
                ),
            ],
            check_path_feasibility=True,
        )
        assert cf.path_disagreement is not None
        assert cf.path_disagreement.verdict == "topologically_incompatible"
        assert cf.path_disagreement.chirality_conflict is True

        # Validation errors
        with pytest.raises(ValueError, match="n_waypoints"):
            dm.assess_kinematic_path_disagreement(p1, p_soft, n_waypoints=0)
        with pytest.raises(ValueError, match="identical non-zero CA counts"):
            dm.assess_kinematic_path_disagreement(p1, p2)


class TestMS35IrreparabilityPipelineMCPAndCLI:
    def test_certified_irreparability_and_end_to_end_predict_repair_gate_pipeline(
        self, tmp_path: Path
    ) -> None:
        from demotic.predict.backends import CallablePredictorBackend, PredictedComplex

        p_ubq = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        p_bad = _make_local_ca_clash(p_ubq, 10, 11, dist_A=1.2)
        fl = dm.compute_lean_displacement_floor(p_bad)
        assert fl.lower_bound_A2 > 1.0

        # Direct MS-35 refusal when budget_A2 < L (U = 0.0, zero wasted repair work)
        unmoved, ir_cert = dm.project_minimal_intervention(p_bad, budget_A2=0.5 * fl.lower_bound_A2)
        assert ir_cert.irreparable_within_budget is True
        assert ir_cert.feasible is False
        assert ir_cert.displacement_sq_achieved_A2 == pytest.approx(0.0)
        assert dm.hash_pose(unmoved) == dm.hash_pose(p_bad)

        # End-to-end DemoticPredictBlock >> DemoticMinimalRepairBlock >> DemoticProofGateBlock
        priv, pub = generate_ed25519_keypair()

        def _pred_bad(seq: str, name: str, seed: int, dev: object) -> PredictedComplex:
            return PredictedComplex(
                pose=p_bad,
                pae=None,
                plddt=np.full(p_bad.n_residues, 91.0),
                source="custom",
                ptm=0.90,
            )

        def _pred_ref(seq: str, name: str, seed: int, dev: object) -> PredictedComplex:
            return PredictedComplex(
                pose=p_ubq,
                pae=None,
                plddt=np.full(p_ubq.n_residues, 94.0),
                source="custom",
                ptm=0.95,
            )

        blk_pred_bad = dm.DemoticPredictBlock(
            CallablePredictorBackend(name="sim_bad", family="custom", monomer_fn=_pred_bad),
            output_archive=tmp_path / "preds_bad.catcif",
            ed25519_private_key=priv,
        )
        blk_pred_ref = dm.DemoticPredictBlock(
            CallablePredictorBackend(name="sim_ref", family="custom", monomer_fn=_pred_ref),
            output_archive=tmp_path / "preds_ref.catcif",
            ed25519_private_key=priv,
        )
        assert blk_pred_bad.config_sha256 != blk_pred_ref.config_sha256

        blk_repair = dm.DemoticMinimalRepairBlock(
            output_dir=tmp_path / "repairs",
            budget_A2=50.0,
            max_optimality_ratio=2.0,
            ed25519_private_key=priv,
        )
        blk_gate = dm.DemoticProofGateBlock(min_metrics={"minimal_repair_coverage": 0.99})
        tbl = dm.DesignTable([dm.DesignRow(design_id="d1", sequence=p_ubq.sequence())])
        rep = (blk_pred_bad >> blk_repair >> blk_gate).run(tbl, signing_key=priv)
        assert rep.n_output_rows == 1
        row0 = rep.output_table.rows[0]
        assert row0.metrics["minimal_repair_accepted"] is True
        assert row0.metrics["minimal_repair_certifies_accuracy"] is False
        ver_b = dm.verify_minimal_intervention_catcif(
            tmp_path / "repairs" / "d1.catcif", ed25519_public_key=pub, require_attested=True
        )
        assert ver_b.verified is True and ver_b.verification_status == "attested_asymmetric"

        # MS-35 Irreparable branch with HMAC signing + drop_unaccepted=True
        hkey = b"demotic-ms35-pipeline-hmac-key!"
        blk_irrep = dm.DemoticMinimalRepairBlock(
            output_dir=tmp_path / "irrep",
            budget_A2=0.05,
            drop_unaccepted=False,
            hmac_key=hkey,
        )
        rep_ir = (blk_pred_bad >> blk_irrep).run(tbl, hmac_key=hkey)
        assert rep_ir.output_table.rows[0].metrics["minimal_repair_irreparable"] is True
        assert rep_ir.output_table.rows[0].metrics["minimal_repair_accepted"] is False
        ir_file = tmp_path / "irrep" / "irreparable_certificates.json"
        assert ir_file.is_file()
        ir_doc = json.loads(ir_file.read_text(encoding="utf-8"))
        assert ir_doc["n_irreparable"] == 1 and "hmac_sha256" in ir_doc["receipts"][0]

        # Multi-chain complex prediction in DemoticPredictBlock
        p_ptc = dm.Pose.from_file(PDB_2PTC, device="cpu")

        def _pred_cplx(seqs: dict[str, str], name: str, seed: int, dev: object) -> PredictedComplex:
            return PredictedComplex(
                pose=p_ptc,
                pae=None,
                plddt=np.full(p_ptc.n_residues, 89.0),
                source="custom",
                iptm=0.85,
                ptm=0.88,
            )

        blk_cplx = dm.DemoticPredictBlock(
            CallablePredictorBackend(name="sim_cplx", family="custom", complex_fn=_pred_cplx),
            output_archive=tmp_path / "cplx.catcif",
            chain_ids=("E", "I"),
        )
        tbl_cplx = dm.DesignTable(
            [dm.DesignRow(design_id="c1", sequence=f"{p_ptc.sequence('E')}/{p_ptc.sequence('I')}")]
        )
        out_cplx = blk_cplx.run(tbl_cplx)
        assert out_cplx.rows[0].metrics["pred_iptm"] == pytest.approx(0.85)

    def test_mcp_3_new_tools_live_schema_clean_and_wire_budgets(self, tmp_path: Path) -> None:
        from demotic.agent.mcp_server import DemoticMCPServer

        ws = AgentWorkspace(sandbox_root=tmp_path, default_device="cpu")
        tb = AgentToolbox(workspace=ws)
        assert len(tb.tool_names) == 109

        # Verify wire budgets across all 3 MCP protocol revisions
        for rev, max_b in [
            ("2025-06-18", 48_000),
            ("2025-03-26", 100_000),
            ("2024-11-05", 100_000),
        ]:
            srv = DemoticMCPServer(toolbox=tb)
            srv.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": rev,
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1"},
                    },
                }
            )
            res = srv.handle_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
            )
            assert res is not None
            wire = len(json.dumps(res, separators=(",", ":")).encode("utf-8"))
            assert wire <= max_b, f"MCP {rev} wire budget exceeded: {wire} > {max_b}"

        p1 = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        p_bad = _make_local_ca_clash(p1, 10, 11, dist_A=1.2)
        ws.register(p1, pose_id="ubq_ref", operation="test")
        ws.register(p_bad, pose_id="ubq_bad", operation="test")

        schemas = {t["name"]: t["outputSchema"] for t in tb.mcp_tools()}

        def _assert_clean(name: str, resp: dm.ToolResponse) -> None:
            assert resp.ok is True, resp
            decl = set(schemas[name]["properties"]["data"]["properties"].keys())
            extra = set(resp.data.keys()) - decl
            assert not extra, f"{name} emitted undeclared data keys: {extra}"

        r_min = tb.call(
            "certify_minimal_repair",
            {"pose_id": "ubq_bad", "seal_catcif_path": str(tmp_path / "mcp_rep.catcif")},
        )
        _assert_clean("certify_minimal_repair", r_min)
        assert r_min.data["feasible"] is True and r_min.data["catcif_archive_path"] is not None

        # Certify mode with explicit after_pose_id
        r_cert = tb.call(
            "certify_minimal_repair",
            {"pose_id": "ubq_bad", "after_pose_id": r_min.data["output_pose_id"]},
        )
        _assert_clean("certify_minimal_repair", r_cert)

        r_reach = tb.call(
            "analyze_structural_reach",
            {"pose_id": "ubq_ref", "max_ablations": 1, "noise_floor_policy": "exact"},
        )
        _assert_clean("analyze_structural_reach", r_reach)

        r_path = tb.call(
            "assess_path_disagreement",
            {
                "reference_pose_id": "ubq_ref",
                "query_pose_id": r_min.data["output_pose_id"],
                "n_waypoints": 5,
                "output_pose_id": "ubq_mid",
            },
        )
        _assert_clean("assess_path_disagreement", r_path)
        assert r_path.data["output_pose_id"] == "ubq_mid"

        for tname in (
            "certify_minimal_repair",
            "analyze_structural_reach",
            "assess_path_disagreement",
        ):
            er = tb.call(tname, {})
            assert er.ok is False and er.recovery_hint


# ---------------------------------------------------------------------------
# Part XV External-Audit Hardening & Property Invariants (§8.3–§8.6)
# ---------------------------------------------------------------------------


class TestPartXVAuditHardeningAndInvariants:
    def test_ms31_zero_violation_vacuity_refusal_across_all_8_fixtures(self) -> None:
        all_fixtures = [
            FIXTURES / "1UBQ.cif",
            FIXTURES / "1UBQ.pdb",
            FIXTURES / "1STP.cif",
            FIXTURES / "1HSG.cif",
            FIXTURES / "1VFB.pdb",
            FIXTURES / "1MEL.pdb",
            FIXTURES / "2PTC.pdb",
            FIXTURES / "1BRS.pdb",
        ]
        n_zero_viol = 0
        for fpath in all_fixtures:
            p = dm.Pose.from_file(fpath, device="cpu")
            fl = dm.compute_lean_displacement_floor(p)
            c = dm.certify_minimal_intervention(p, p)
            if fl.n_distance_violations + fl.n_chiral_violations == 0:
                n_zero_viol += 1
                assert fl.bound_coverage_fraction is None
                assert c.feasible is True
                assert c.optimality_ratio is None
                assert c.exactly_minimal is None
                assert c.bound_coverage_fraction is None
                assert c.stop_reason == "already_feasible"
                # Pointless displacement on already-feasible pose -> rho=inf, exactly_minimal=False
                p_mv = p.with_coords(
                    p.coords_numpy().astype(np.float64) + np.array([0.04, 0.0, 0.0])
                )
                c_mv = dm.certify_minimal_intervention(p, p_mv)
                assert c_mv.feasible is True
                assert c_mv.optimality_ratio is not None and not np.isfinite(c_mv.optimality_ratio)
                assert c_mv.exactly_minimal is False
            else:
                # Crystal structures with genuine tiny native bond deviations yield real non-vacuous L > 0
                assert fl.lower_bound_A2 > 0.0
                assert fl.bound_coverage_fraction is not None
                _, c_rep = dm.project_minimal_intervention(p)
                assert c_rep.feasible is True
                assert c_rep.optimality_ratio is not None and c_rep.optimality_ratio >= 1.0
        assert n_zero_viol >= 4

    def test_ms31_diffuse_diagnostics_and_eckart_young_heavy_atom_chirality_repair(self) -> None:
        # 1. Property test: Eckart-Young sigma_3^2 lower bound holds over 200 random D->L flips
        rng = np.random.default_rng(123)
        for _ in range(200):
            x4 = rng.normal(0.0, 1.5, size=(4, 3))
            if np.dot(np.cross(x4[0] - x4[1], x4[2] - x4[1]), x4[3] - x4[1]) >= 0.0:
                x4[:, 0] = -x4[:, 0]
            m4 = x4 - np.mean(x4, axis=0, keepdims=True)
            _, svals, _ = np.linalg.svd(m4, full_matrices=False)
            l_ey = float(svals[2] ** 2)
            y4 = rng.normal(0.0, 1.5, size=(4, 3))
            if np.dot(np.cross(y4[0] - y4[1], y4[2] - y4[1]), y4[3] - y4[1]) <= 0.0:
                y4[:, 0] = -y4[:, 0]
            assert float(np.sum((y4 - x4) ** 2)) >= l_ey - 1e-11

        p = dm.Pose.from_file(CIF_1UBQ, device="cpu")
        c0 = p.coords_numpy().astype(np.float64)

        # 2. Diffuse rigid-residue noise (L-chirality preserved) -> ca_backbone feasible at low rho
        arr = p.to_atom_array()
        c_diff = c0.copy()
        for rk in sorted({(str(arr.chain_id[i]), int(arr.res_id[i])) for i in range(len(arr))}):
            rm = (arr.chain_id == rk[0]) & (arr.res_id == rk[1])
            c_diff[rm] += rng.normal(0.0, 0.5, size=(1, 3))
        _, c_rig = dm.project_minimal_intervention(p.with_coords(c_diff))
        assert c_rig.feasible is True and c_rig.stop_reason == "feasible"
        assert c_rig.converged is True and c_rig.n_outer_iters_used >= 1
        assert c_rig.residual_violation_counts == {}
        assert c_rig.optimality_ratio is not None and 1.0 <= c_rig.optimality_ratio <= 1.5

        # 3. Diffuse per-atom sigma=0.5 A noise (distance clashes + D-chiral flips):
        #    ca_backbone diagnoses fixed-point D-chirality cleanly; heavy_atoms repairs ALL to 100%!
        p_noisy = p.with_coords(c0 + rng.normal(0.0, 0.5, size=c0.shape))
        _, c_ca = dm.project_minimal_intervention(
            p_noisy, constraints=dm.MinimalConstraintSpec(scope="ca_backbone")
        )
        assert c_ca.feasible is False
        assert c_ca.stop_reason == "fixed_point_infeasible"
        assert c_ca.converged is True
        assert c_ca.residual_violation_classes == ("chirality_d_isomer",)
        assert c_ca.residual_violation_counts["chirality_d_isomer"] > 0
        assert "heavy_atoms" in c_ca.summary

        _, c_ha = dm.project_minimal_intervention(
            p_noisy,
            constraints=dm.MinimalConstraintSpec(scope="heavy_atoms"),
            max_outer_iters=12,
        )
        assert c_ha.feasible is True and c_ha.stop_reason == "feasible"
        assert c_ha.chiral_lower_bound_A2 > 0.0
        assert c_ha.bound_coverage_fraction == pytest.approx(1.0)
        assert c_ha.displacement_sq_achieved_A2 >= c_ha.displacement_sq_lower_bound_A2 - 1e-6
        assert c_ha.residual_violation_counts == {}
        assert any("coplanar_projection_lower_bound" in b.licensed_by for b in c_ha.per_atom_blame)

        # 4. Full mirror-reflected 1UBQ (all 70 non-GLY residues D-chiral) -> heavy_atoms rho ~ 1.05x!
        c_mir = c0.copy()
        c_mir[:, 0] = -c_mir[:, 0]
        _, c_m = dm.project_minimal_intervention(
            p.with_coords(c_mir),
            constraints=dm.MinimalConstraintSpec(scope="heavy_atoms"),
            max_outer_iters=12,
        )
        assert c_m.feasible is True and c_m.bound_coverage_fraction == pytest.approx(1.0)
        assert c_m.chiral_lower_bound_A2 > 10.0
        assert c_m.optimality_ratio is not None and 1.0 <= c_m.optimality_ratio <= 1.2

    def test_ms33_graded_reach_1brs_hotspots_noise_ambiguous_and_api_polish(self) -> None:
        # §8.6.1 symmetric device= parameter on CPU noise-floor functions
        assert dm.cpu_cross_thread_noise_floor_reu(4000, device="cpu") > 0.0
        assert dm.cpu_cross_thread_noise_floor_reu(4000, device="cuda") == 0.0
        assert dm.cpu_batch_noise_floor_reu(4000, n_poses=2, n_threads=4, device="cpu") > 0.0
        assert dm.cpu_batch_noise_floor_reu(4000, n_poses=2, n_threads=4, device="cuda") == 0.0

        # §8.5 graded structural reach on canonical barnase-barstar (1BRS A_D)
        brs = dm.Pose.from_file(PDB_1BRS, device="cpu")
        rr = dm.analyze_structural_reach(brs, interface="A_D")
        counts = rr.counts_by_class()
        assert sum(counts.values()) == rr.n_residues_total
        assert rr.n_load_bearing >= 5, f"Expected >=5 1BRS hot spots, got {rr.n_load_bearing}"
        assert rr.n_noise_ambiguous >= 1, (
            "noise_ambiguous must be reachable on CPU via cross-thread floor"
        )
        assert rr.noise_floor_reu > 0.0
        assert {"A:102", "D:39", "D:29", "D:35"}.issubset(set(rr.do_not_mutate_residues))
        ablated = [e for e in rr.entries if e.ablated_to is not None]
        assert all(
            e.floor_multiples is not None and e.margin_fraction_consumed is not None
            for e in ablated
        )

        # §8.6.2 rr.residues did-you-mean suggests 'entries'
        with pytest.raises(AttributeError, match="'entries'"):
            _ = rr.residues

        # Validation error paths for graded parameters
        with pytest.raises(ValueError, match="load_bearing_ddg_reu"):
            dm.analyze_structural_reach(brs, interface="A_D", load_bearing_ddg_reu=0.0)
        with pytest.raises(ValueError, match="margin_fraction_threshold"):
            dm.analyze_structural_reach(brs, interface="A_D", margin_fraction_threshold=1.5)
