"""Ergonomic, GPU-native, PyTorch-differentiable Pose representation.

``Pose`` unifies ``tmol.PoseStack`` (single-pose GPU/CPU physics representation)
with ``biotite.structure.AtomArray`` (rich structural metadata & fast geometry).
Unlike legacy PyRosetta, ``Pose`` has:
- Explicit device management (CPU / CUDA RTX 3090)
- Zero-copy access to PyTorch coordinate tensors for autograd
- Safe copy-on-write cloning (``.clone()``)
- Clean chain/residue indexing with full insertion-code awareness
- Seamless round-tripping to PDB, mmCIF, Biotite AtomArray, and OpenMM Topology
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import tmol
import torch
from tmol import ParameterDatabase, PoseStack

from demotic.core.io import (
    StructureFormat,
    atom_array_to_pdb_string,
    clean_atom_array,
    load_atom_array,
    load_atom_array_from_string,
    write_atom_array,
)
from demotic.types import AA3_TO_AA1, CANONICAL_AA3, DeviceLike, ResidueInfo, resolve_device


@contextlib.contextmanager
def _quiet_atomworks():
    """Suppress noisy non-actionable atomworks environment-variable warnings."""
    logger_names = ("atomworks", "atomworks.io", "atomworks.constants")
    prev_levels: dict[str, int] = {}
    for name in logger_names:
        lg = logging.getLogger(name)
        prev_levels[name] = lg.level
        lg.setLevel(logging.ERROR)
    # Also ensure env defaults don't trigger repeated print chatter if already handled
    try:
        yield
    finally:
        for name, level in prev_levels.items():
            logging.getLogger(name).setLevel(level)


def _strip_terminal_variants(block_name: str) -> str:
    """Normalize tmol block names like 'MET:nterm', 'GLY:cterm', 'CYS:disulfide', 'HIS_D', 'HIS_POS'."""
    base = block_name.split(":")[0]
    if base in {"HIS_D", "HIS_E", "HIS_POS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}:
        return "HIS"
    if base in {"CYD", "CYX", "CYS_D", "CYM"}:
        return "CYS"
    if base == "ASH":
        return "ASP"
    if base == "GLH":
        return "GLU"
    if base == "LYN":
        return "LYS"
    if base == "MSE":
        return "MET"
    return base


class Pose:
    """Primary macromolecular structure container in Demotic.

    Wraps a single-entry ``tmol.PoseStack`` alongside its ``ParameterDatabase``
    and synchronized ``biotite.structure.AtomArray``.
    """

    def __init__(
        self,
        pose_stack: PoseStack,
        *,
        param_db: ParameterDatabase | None = None,
        build_context: Any | None = None,
        name: str = "pose",
        scores: dict[str, float] | None = None,
    ) -> None:
        if pose_stack.n_poses != 1:
            raise ValueError(
                f"Pose wraps exactly 1 structure; got PoseStack with n_poses={pose_stack.n_poses}. "
                "Use PoseBatch for multi-structure batches."
            )
        self._pose_stack: PoseStack = pose_stack
        self._param_db: ParameterDatabase = (
            param_db if param_db is not None else ParameterDatabase.get_default()
        )
        self._build_context = build_context
        self.name: str = name
        self.scores: dict[str, float] = dict(scores) if scores else {}
        self._cached_atom_array: struc.AtomArray | None = None
        self._cached_residues: list[ResidueInfo] | None = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        device: DeviceLike = "auto",
        format: StructureFormat | None = None,
        model: int = 1,
        altloc: str = "occupancy",
        chains: Sequence[str] | None = None,
        remove_waters: bool = True,
        remove_heterogens: bool = True,
        prepare_ligands: bool = False,
        ligand_ph: float = 7.4,
        no_opt_h: bool = False,
        seed: int | None = 42,
        name: str | None = None,
    ) -> Pose:
        """Load a PDB or mmCIF file into an Demotic ``Pose``.

        Automatically cleans waters/altlocs/heterogens as requested, adds/optimizes
        explicit hydrogens via ``tmol`` (deterministically seeded by default), and
        places tensors on the target device (CUDA if available when ``device='auto'``).
        """
        file_path = Path(path)
        if prepare_ligands:
            # tmol.atom_array_from_file preserves mmCIF/SDF/MOL2 covalent bond tables
            # required by RosettaGenFF ligand parameterization.
            with _quiet_atomworks():
                raw_arr = tmol.atom_array_from_file(str(file_path), model=model)
            arr = clean_atom_array(
                raw_arr,
                chains=chains,
                remove_waters=remove_waters,
                remove_heterogens=False,
                convert_mse_to_met=True,
            )
        else:
            arr = load_atom_array(
                file_path,
                format=format,
                model=model,
                altloc=altloc,
                chains=chains,
                remove_waters=remove_waters,
                remove_heterogens=remove_heterogens,
            )
        return cls.from_atom_array(
            arr,
            device=device,
            prepare_ligands=prepare_ligands,
            ligand_ph=ligand_ph,
            no_opt_h=no_opt_h,
            seed=seed,
            name=name or file_path.stem,
        )

    @classmethod
    def from_chai(
        cls,
        structure_or_dir: str | Path,
        *,
        pae_path: str | Path | None = None,
        plddt_path: str | Path | None = None,
        scores_npz: str | Path | None = None,
        model_index: int = 0,
        chains: Sequence[str] | None = None,
        prepare_ligands: bool = False,
        extract_bfactor_plddt: bool = True,
        device: DeviceLike = "auto",
        name: str | None = None,
    ) -> Any:
        """Load a Chai-1 output directory or file bundle (with PAE/pLDDT & CIF B-factor fallback)."""
        from demotic.core.adapters import load_chai_complex

        return load_chai_complex(
            structure_or_dir,
            pae_path=pae_path,
            plddt_path=plddt_path,
            scores_npz=scores_npz,
            model_index=model_index,
            chains=chains,
            prepare_ligands=prepare_ligands,
            extract_bfactor_plddt=extract_bfactor_plddt,
            device=device,
            name=name,
        )

    @classmethod
    def from_boltz(
        cls,
        structure_or_dir: str | Path,
        *,
        pae_path: str | Path | None = None,
        plddt_path: str | Path | None = None,
        confidence_json: str | Path | None = None,
        model_index: int = 0,
        chains: Sequence[str] | None = None,
        prepare_ligands: bool = False,
        device: DeviceLike = "auto",
        name: str | None = None,
    ) -> Any:
        """Load a Boltz-1 / Boltz-2 / BoltzGen output directory or files into a ``PredictedComplex``."""
        from demotic.core.adapters import load_boltz_complex

        return load_boltz_complex(
            structure_or_dir,
            pae_path=pae_path,
            plddt_path=plddt_path,
            confidence_json=confidence_json,
            model_index=model_index,
            chains=chains,
            prepare_ligands=prepare_ligands,
            device=device,
            name=name,
        )

    @classmethod
    def from_alphafold(
        cls,
        structure_or_dir: str | Path,
        *,
        full_data_json: str | Path | None = None,
        summary_json: str | Path | None = None,
        chains: Sequence[str] | None = None,
        prepare_ligands: bool = False,
        device: DeviceLike = "auto",
        name: str | None = None,
    ) -> Any:
        """Load an AlphaFold3 / AlphaFold2 / ColabFold output directory or files into a ``PredictedComplex``."""
        from demotic.core.adapters import load_alphafold_complex

        return load_alphafold_complex(
            structure_or_dir,
            full_data_json=full_data_json,
            summary_json=summary_json,
            chains=chains,
            prepare_ligands=prepare_ligands,
            device=device,
            name=name,
        )

    @classmethod
    def from_pdb_string(
        cls,
        pdb_text: str,
        *,
        device: DeviceLike = "auto",
        chains: Sequence[str] | None = None,
        remove_waters: bool = True,
        remove_heterogens: bool = True,
        no_opt_h: bool = False,
        seed: int | None = 42,
        name: str = "pose",
    ) -> Pose:
        """Construct a ``Pose`` from an in-memory PDB string."""
        arr = load_atom_array_from_string(
            pdb_text,
            format="pdb",
            chains=chains,
            remove_waters=remove_waters,
            remove_heterogens=remove_heterogens,
        )
        return cls.from_atom_array(
            arr,
            device=device,
            no_opt_h=no_opt_h,
            seed=seed,
            name=name,
        )

    @classmethod
    def from_atom_array(
        cls,
        atom_array: struc.AtomArray,
        *,
        device: DeviceLike = "auto",
        prepare_ligands: bool = False,
        ligand_ph: float = 7.4,
        no_opt_h: bool = False,
        seed: int | None = 42,
        param_db: ParameterDatabase | None = None,
        name: str = "pose",
    ) -> Pose:
        """Construct a ``Pose`` from a Biotite ``AtomArray``."""
        dev = resolve_device(device)
        db = param_db if param_db is not None else ParameterDatabase.get_default()

        with _quiet_atomworks():
            res = tmol.pose_stack_from_atom_array(
                atom_array,
                dev,
                param_db=db,
                no_optH=no_opt_h,
                prepare_ligands=prepare_ligands,
                ligand_ph=ligand_ph,
                packer_seed=seed,
                return_context=True,
            )
        pose_stack, context = res
        eff_db = getattr(context, "parameter_database", db) if context is not None else db
        return cls(
            pose_stack,
            param_db=eff_db,
            build_context=context,
            name=name,
        )

    @classmethod
    def from_sequence(
        cls,
        sequence: str | Sequence[str],
        *,
        device: DeviceLike = "auto",
        name: str = "extended_pose",
    ) -> Pose:
        """Build an idealized extended all-atom polypeptide ``Pose`` from 1-letter sequence(s).

        Parameters
        ----------
        sequence:
            Either a single chain 1-letter string (e.g. ``'ACDEFGHIK'``) or a
            sequence of chain strings (e.g. ``['ACDEF', 'GHIKL']``) or a
            ``'/'``-separated multi-chain string.
        """
        dev = resolve_device(device)
        if isinstance(sequence, str):
            chains = [s.strip().upper() for s in sequence.split("/") if s.strip()]
        else:
            chains = [s.strip().upper() for s in sequence if s.strip()]

        if not chains:
            raise ValueError("Sequence must contain at least one residue.")

        valid_aa = set(AA3_TO_AA1.values())
        for ch in chains:
            bad = sorted(set(ch) - valid_aa)
            if bad:
                raise ValueError(
                    f"Sequence contains non-canonical amino acid letter(s): {bad}. "
                    f"Expected standard 20 amino acids."
                )

        if len(chains) == 1:
            ps = tmol.extended_pose_stack_from_sequences([chains[0]], device=dev)
        else:
            # Build each chain separately and merge via AtomArray with distinct chain IDs & offset
            chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            if len(chains) > len(chain_letters):
                raise ValueError(f"Too many chains ({len(chains)}); max {len(chain_letters)}.")
            arrays: list[struc.AtomArray] = []
            for idx, seq in enumerate(chains):
                single_ps = tmol.extended_pose_stack_from_sequences([seq], device=torch.device("cpu"))
                arr = tmol.atom_array_from_pose_stack(single_ps)
                if isinstance(arr, struc.AtomArrayStack):
                    arr = arr[0]
                arr.chain_id[:] = chain_letters[idx]
                # Separate chains by 20 Å along Z to prevent initial overlap
                arr.coord[:, 2] += 20.0 * idx
                arrays.append(arr)
            merged = struc.concatenate(arrays)
            return cls.from_atom_array(merged, device=dev, no_opt_h=True, name=name)

        return cls(ps, name=name)

    # ------------------------------------------------------------------
    # Properties & Inspection
    # ------------------------------------------------------------------
    @property
    def pose_stack(self) -> PoseStack:
        """Underlying single-pose ``tmol.PoseStack``."""
        return self._pose_stack

    @property
    def param_db(self) -> ParameterDatabase:
        """``tmol.database.ParameterDatabase`` matching this Pose's block types."""
        return self._param_db

    @property
    def device(self) -> torch.device:
        return self._pose_stack.device

    @property
    def coords(self) -> torch.Tensor:
        """Atomic coordinates tensor of shape ``(n_atoms, 3)`` on ``self.device``."""
        return self._pose_stack.coords[0]

    @property
    def coords_batched(self) -> torch.Tensor:
        """Atomic coordinates tensor of shape ``(1, n_atoms, 3)`` on ``self.device``."""
        return self._pose_stack.coords

    @property
    def n_residues(self) -> int:
        valid = self._pose_stack.block_type_ind[0] >= 0
        return int(valid.sum().item())

    @property
    def n_atoms(self) -> int:
        return len(self.to_atom_array())

    @property
    def residues(self) -> list[ResidueInfo]:
        """Ordered metadata list of all residues (0-based pose indices)."""
        if self._cached_residues is None:
            ps = self._pose_stack
            pbt = ps.packed_block_types
            bt_inds = ps.block_type_ind[0].detach().cpu().numpy()
            pdb_info = ps.pdb_info
            chain_labels = pdb_info.chain_labels[0]
            res_labels = pdb_info.residue_labels[0]
            ins_codes = pdb_info.residue_insertion_codes[0]

            out: list[ResidueInfo] = []
            for idx, bt_ind in enumerate(bt_inds):
                if bt_ind < 0:
                    continue
                raw_name = pbt.active_block_types[int(bt_ind)].name
                res3 = _strip_terminal_variants(raw_name)
                aa1 = AA3_TO_AA1.get(res3, "X")
                ch = str(chain_labels[idx]).strip() or "A"
                rnum = int(res_labels[idx])
                ic = str(ins_codes[idx]).strip()
                out.append(
                    ResidueInfo(
                        index=idx,
                        chain_id=ch,
                        res_id=rnum,
                        ins_code=ic,
                        res_name=res3,
                        aa1=aa1,
                        is_polymer=(res3 in CANONICAL_AA3),
                    )
                )
            self._cached_residues = out
        return list(self._cached_residues)

    @property
    def ligand_mask(self) -> np.ndarray:
        """Boolean mask of shape ``(n_residues,)`` identifying small-molecule ligand blocks."""
        mask_t = tmol.get_ligand_mask(self._pose_stack)[0, : self.n_residues]
        return mask_t.detach().cpu().numpy().astype(bool)

    @property
    def ligand_residues(self) -> list[ResidueInfo]:
        """List of small-molecule ligand ``ResidueInfo`` entries in this Pose."""
        lmask = self.ligand_mask
        return [r for r in self.residues if lmask[r.index]]

    def ligand_smiles(self, block_index: int | None = None) -> dict[str, str]:
        """Return canonical SMILES for ligand block(s) in this Pose via tmol/RDKit."""
        import tmol.ligand as tl

        out: dict[str, str] = {}
        lmask = self.ligand_mask
        indices = (
            [block_index]
            if block_index is not None
            else [int(i) for i in np.flatnonzero(lmask)]
        )
        for idx in indices:
            res = self.residues[idx]
            smi = tl.smiles_from_pose_stack(self._pose_stack, 0, idx)
            out[f"{res.pdb_label}:{res.res_name}"] = str(smi)
        return out

    def extract_residues(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        no_opt_h: bool = True,
        prepare_ligands: bool = False,
        name: str | None = None,
    ) -> Pose:
        """Extract an arbitrary subset of 0-based residue indices into a standalone ``Pose``."""
        idx_list = [int(i) for i in indices]
        if not idx_list:
            raise ValueError("extract_residues requires at least one residue index.")
        residues = self.residues
        n_res = len(residues)
        bad = [i for i in idx_list if i < 0 or i >= n_res]
        if bad:
            raise IndexError(
                f"extract_residues received out-of-range index(es) {bad} for Pose with {n_res} residues."
            )
        idx_set = set(idx_list)
        keep_keys = {
            (residues[i].chain_id, residues[i].res_id, residues[i].ins_code) for i in idx_set
        }
        arr = self.to_atom_array()
        mask = np.array(
            [
                (str(ch).strip() or "A", int(rnum), str(ic).strip()) in keep_keys
                for ch, rnum, ic in zip(arr.chain_id, arr.res_id, arr.ins_code, strict=True)
            ],
            dtype=bool,
        )
        if not np.any(mask):
            raise ValueError("No atoms matched the requested residue indices.")
        return Pose.from_atom_array(
            arr[mask].copy(),
            device=self.device,
            no_opt_h=no_opt_h,
            prepare_ligands=prepare_ligands,
            param_db=self._param_db,
            name=name or f"{self.name}_subset",
        )

    @property
    def chains(self) -> list[str]:
        """Unique chain IDs in order of first appearance."""
        seen: dict[str, None] = {}
        for r in self.residues:
            seen.setdefault(r.chain_id, None)
        return list(seen.keys())

    def sequence(self, chain: str | None = None) -> str:
        """Return 1-letter sequence (for a single chain, or ``'/'``-joined across chains)."""
        if chain is not None:
            res = [r for r in self.residues if r.chain_id == chain]
            if not res:
                raise KeyError(f"Chain {chain!r} not found. Available chains: {self.chains}")
            return "".join(r.aa1 for r in res)

        by_chain: dict[str, list[str]] = {}
        for r in self.residues:
            by_chain.setdefault(r.chain_id, []).append(r.aa1)
        return "/".join("".join(chars) for chars in by_chain.values())

    def residue_index(self, chain_id: str, res_id: int, ins_code: str = "") -> int:
        """Map PDB ``(chain_id, res_id, ins_code)`` to 0-based Pose residue index."""
        ic = ins_code.strip()
        for r in self.residues:
            if r.chain_id == chain_id and r.res_id == res_id and r.ins_code == ic:
                return r.index
        raise KeyError(
            f"Residue {chain_id}:{res_id}{ic} not found in Pose {self.name!r}."
        )

    def chain_mask(self, chains: str | Sequence[str]) -> np.ndarray:
        """Return a boolean mask of shape ``(n_residues,)`` for the specified chain(s)."""
        target = {chains} if isinstance(chains, str) else set(chains)
        present = set(self.chains)
        missing = sorted(target - present)
        if missing:
            raise ValueError(
                f"Chain(s) {missing} not present in Pose {self.name!r} (available: {self.chains})."
            )
        return np.array([r.chain_id in target for r in self.residues], dtype=bool)

    # ------------------------------------------------------------------
    # Mutation / Coordinate Update / Device / Subsetting
    # ------------------------------------------------------------------
    def _invalidate_cache(self) -> None:
        self._cached_atom_array = None
        self._cached_residues = None

    def with_pose_stack(
        self,
        new_pose_stack: PoseStack,
        *,
        param_db: ParameterDatabase | None = None,
        name: str | None = None,
    ) -> Pose:
        """Return a new ``Pose`` wrapping ``new_pose_stack`` (immutable-friendly)."""
        return Pose(
            new_pose_stack,
            param_db=param_db if param_db is not None else self._param_db,
            build_context=self._build_context,
            name=name or self.name,
            scores=dict(self.scores),
        )

    def with_coords(self, new_coords: torch.Tensor) -> Pose:
        """Return a new ``Pose`` with updated atomic coordinates.

        Accepts shape ``(n_atoms, 3)`` or ``(1, n_atoms, 3)``. Preserves autograd
        graph if ``new_coords.requires_grad`` is True.
        """
        if new_coords.ndim == 2:
            new_coords = new_coords.unsqueeze(0)
        if tuple(new_coords.shape) != tuple(self._pose_stack.coords.shape):
            raise ValueError(
                f"Coordinate shape mismatch: expected {tuple(self._pose_stack.coords.shape)}, "
                f"got {tuple(new_coords.shape)}."
            )
        ps = self._pose_stack
        updated_ps = PoseStack(
            packed_block_types=ps.packed_block_types,
            coords=new_coords.to(device=ps.device, dtype=ps.coords.dtype),
            block_coord_offset=ps.block_coord_offset,
            block_coord_offset64=ps.block_coord_offset64,
            inter_residue_connections=ps.inter_residue_connections,
            inter_residue_connections64=ps.inter_residue_connections64,
            inter_block_bondsep=ps.inter_block_bondsep,
            block_type_ind=ps.block_type_ind,
            block_type_ind64=ps.block_type_ind64,
            chain_id=ps.chain_id,
            chain_id64=ps.chain_id64,
            pdb_info=ps.pdb_info,
            constraint_set=ps.constraint_set,
            device=ps.device,
            split_block_mapping=ps.split_block_mapping,
        )
        return self.with_pose_stack(updated_ps)

    def clone(self) -> Pose:
        """Deep-copy coordinates and metadata so in-place edits never alias."""
        return Pose(
            self._pose_stack.clone(),
            param_db=self._param_db,
            build_context=self._build_context,
            name=self.name,
            scores=dict(self.scores),
        )

    def to(self, device: DeviceLike) -> Pose:
        """Move the Pose to ``device`` ('cpu', 'cuda', etc.)."""
        target = resolve_device(device)
        if target == self.device:
            return self.clone()
        arr = self.to_atom_array()
        moved = Pose.from_atom_array(
            arr,
            device=target,
            no_opt_h=True,
            param_db=self._param_db,
            name=self.name,
        )
        moved.scores.update(self.scores)
        return moved

    def extract_chains(
        self,
        chains: str | Sequence[str],
        *,
        no_opt_h: bool = True,
        name: str | None = None,
    ) -> Pose:
        """Extract a subset of chain(s) as a standalone ``Pose``."""
        chain_list = [chains] if isinstance(chains, str) else list(chains)
        arr = clean_atom_array(
            self.to_atom_array(),
            chains=chain_list,
            remove_waters=False,
            remove_heterogens=False,
            convert_mse_to_met=False,
        )
        return Pose.from_atom_array(
            arr,
            device=self.device,
            no_opt_h=no_opt_h,
            param_db=self._param_db,
            name=name or f"{self.name}_{''.join(chain_list)}",
        )

    def split_chains(self) -> dict[str, Pose]:
        """Return a mapping ``{chain_id: Pose}`` for every chain in this Pose."""
        return {ch: self.extract_chains([ch]) for ch in self.chains}

    # ------------------------------------------------------------------
    # Export / Conversion
    # ------------------------------------------------------------------
    def to_atom_array(self, *, include_virtual_atoms: bool = False) -> struc.AtomArray:
        """Convert to a synchronized ``biotite.structure.AtomArray`` (cached)."""
        if not include_virtual_atoms and self._cached_atom_array is not None:
            return self._cached_atom_array.copy()
        arr = tmol.atom_array_from_pose_stack(
            self._pose_stack,
            include_virtual_atoms=include_virtual_atoms,
        )
        if isinstance(arr, struc.AtomArrayStack):
            arr = arr[0]
        if not include_virtual_atoms:
            self._cached_atom_array = arr.copy()
        return arr

    def to_pdb_string(self) -> str:
        """Serialize this Pose to a PDB-format string."""
        return atom_array_to_pdb_string(self.to_atom_array())

    def save(self, path: str | Path, *, format: StructureFormat | None = None) -> Path:
        """Save this Pose to a PDB or mmCIF file."""
        return write_atom_array(self.to_atom_array(), path, format=format)

    def dump_pdb(self, path: str | Path) -> Path:
        """PyRosetta-familiar alias for ``save(path, format='pdb')``."""
        return self.save(path, format="pdb")

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.n_residues

    def __repr__(self) -> str:
        return (
            f"Pose(name={self.name!r}, chains={self.chains}, "
            f"n_residues={self.n_residues}, device={str(self.device)!r})"
        )
