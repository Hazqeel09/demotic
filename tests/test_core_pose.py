"""Comprehensive tests for core structure IO, Pose, and PoseBatch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from openrose.core import Pose, PoseBatch, load_atom_array

FIXTURES = Path(__file__).parent / "fixtures"


class TestStructureIO:
    def test_load_pdb_and_cif_consistency(self):
        arr_pdb = load_atom_array(FIXTURES / "1UBQ.pdb")
        arr_cif = load_atom_array(FIXTURES / "1UBQ.cif")
        assert len(arr_pdb) == len(arr_cif)
        assert np.allclose(arr_pdb.coord, arr_cif.coord, atol=1e-2)

    def test_water_removal_and_chain_filtering(self):
        arr_clean = load_atom_array(FIXTURES / "1UBQ.pdb", remove_waters=True)
        arr_with_wat = load_atom_array(
            FIXTURES / "1UBQ.pdb", remove_waters=False, remove_heterogens=False
        )
        assert len(arr_with_wat) > len(arr_clean)
        assert not np.any(arr_clean.res_name == "HOH")

    def test_missing_file_fails_loud(self):
        with pytest.raises(FileNotFoundError):
            load_atom_array(FIXTURES / "does_not_exist.pdb")

    def test_missing_chain_fails_loud(self):
        with pytest.raises(ValueError, match="not found"):
            load_atom_array(FIXTURES / "1UBQ.pdb", chains=["Z"])

    def test_empty_chains_filter_fails_loud(self):
        with pytest.raises(ValueError, match="empty"):
            load_atom_array(FIXTURES / "1UBQ.pdb", chains=[])


class TestPose:
    def test_load_1ubq_pdb_and_cif(self):
        pose_pdb = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        pose_cif = Pose.from_file(FIXTURES / "1UBQ.cif", device="cpu")
        assert pose_pdb.n_residues == 76
        assert pose_cif.n_residues == 76
        assert pose_pdb.chains == ["A"]
        assert pose_pdb.sequence("A") == pose_cif.sequence("A")
        assert pose_pdb.sequence("A").startswith("MQIFVKTLTG")
        assert pose_pdb.sequence("A").endswith("RLRGG")

    def test_load_2ptc_insertion_codes_preserved(self):
        """2PTC Trypsin uses chymotrypsin numbering with insertion codes (e.g. 184A, 188A)."""
        pose = Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
        assert pose.chains == ["E", "I"]
        assert pose.n_residues == 223 + 58
        ins_residues = [r for r in pose.residues if r.ins_code]
        assert len(ins_residues) > 0
        sample = ins_residues[0]
        idx = pose.residue_index(sample.chain_id, sample.res_id, sample.ins_code)
        assert pose.residues[idx] == sample

    def test_load_1brs_subset_chains_and_split(self):
        pose = Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device="cpu")
        assert pose.chains == ["A", "D"]
        parts = pose.split_chains()
        assert set(parts.keys()) == {"A", "D"}
        assert parts["A"].n_residues + parts["D"].n_residues == pose.n_residues

    def test_from_sequence_single_and_multichain(self):
        p1 = Pose.from_sequence("ACDEFGHIK", device="cpu")
        assert p1.n_residues == 9
        assert p1.sequence("A") == "ACDEFGHIK"

        p2 = Pose.from_sequence("ACDEF/GHIKL", device="cpu")
        assert p2.chains == ["A", "B"]
        assert p2.sequence() == "ACDEF/GHIKL"

    def test_from_sequence_invalid_aa_fails_loud(self):
        with pytest.raises(ValueError, match="non-canonical"):
            Pose.from_sequence("ACDEFZ")

    def test_clone_does_not_alias_coords(self):
        p = Pose.from_sequence("ACDEF", device="cpu")
        q = p.clone()
        new_coords = q.coords + 10.0
        q2 = q.with_coords(new_coords)
        assert not torch.allclose(p.coords, q2.coords)
        assert torch.allclose(p.coords, q.coords)

    def test_save_and_reload_roundtrip(self, tmp_path: Path):
        p = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cpu")
        out_pdb = tmp_path / "roundtrip.pdb"
        out_cif = tmp_path / "roundtrip.cif"
        p.save(out_pdb)
        p.save(out_cif)
        p_re = Pose.from_file(out_pdb, device="cpu", no_opt_h=True)
        p_cif = Pose.from_file(out_cif, device="cpu", no_opt_h=True)
        assert p_re.sequence() == p.sequence()
        assert p_cif.sequence() == p.sequence()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_transfer_and_pose_batch(self):
        p = Pose.from_file(FIXTURES / "1UBQ.pdb", device="cuda")
        assert p.device.type == "cuda"
        p_cpu = p.to("cpu")
        assert p_cpu.device.type == "cpu"
        assert p_cpu.sequence() == p.sequence()

    def test_pose_batch_from_poses_and_unstack(self):
        # Heterogeneous sequences AND heterogeneous lengths
        p1 = Pose.from_sequence("ACDEFGH", device="cpu", name="p1")
        p2 = Pose.from_sequence("IKLMNPQRSTV", device="cpu", name="p2")
        batch = PoseBatch.from_poses([p1, p2], device="cpu")
        assert len(batch) == 2
        assert batch.names == ["p1", "p2"]
        unstacked = batch.to_poses()
        assert len(unstacked) == 2
        assert unstacked[0].sequence() == "ACDEFGH"
        assert unstacked[1].sequence() == "IKLMNPQRSTV"
        assert batch[-1].name == "p2"
        assert batch[-1].sequence() == "IKLMNPQRSTV"

    def test_pose_batch_repeat(self):
        p = Pose.from_sequence("ACDEF", device="cpu", name="pep")
        batch = PoseBatch.repeat(p, 4)
        assert batch.n_poses == 4
        poses = batch.to_poses()
        assert len(poses) == 4
        assert all(x.sequence() == "ACDEF" for x in poses)
