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
import io
import logging
import re
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import biotite.structure as struc
import numpy as np
import tmol
import torch
from tmol import ParameterDatabase, PoseStack
from tmol.pose._constraint_set import ConstraintSet
from tmol.pose._inter_block_bondsep import InterBlockBondsep
from tmol.pose._packed_block_types import PackedBlockTypes

from demotic.core.catcif import CatCIFArchive, is_catcif_path, split_catcif_path
from demotic.core.io import (
    StructureFormat,
    atom_array_to_pdb_string,
    clean_atom_array,
    is_gzip_file,
    load_atom_array,
    load_atom_array_from_string,
    read_gzip_bytes_bounded,
    write_atom_array,
)
from demotic.types import AA3_TO_AA1, CANONICAL_AA3, DeviceLike, ResidueInfo, resolve_device


@contextlib.contextmanager
def _quiet_atomworks():
    """Suppress noisy non-actionable atomworks environment-variable and protonation warnings."""
    logger_names = (
        "atomworks",
        "atomworks.io",
        "atomworks.constants",
        "atomworks.experimental",
        "atomworks.experimental.protonation",
        "atomworks.experimental.protonation._assign",
    )
    prev_levels: dict[str, int] = {}
    for name in logger_names:
        lg = logging.getLogger(name)
        prev_levels[name] = lg.level
        lg.setLevel(logging.ERROR)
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


def _sanitize_disulfide_thiol_hydrogens(
    atom_array: struc.AtomArray, sg_cutoff_A: float = 2.6
) -> struc.AtomArray:
    """Remove physically invalid thiol HG/HG1 protons on CYS pairs within disulfide SG-SG distance.

    When protonated structures (e.g. OpenMM, NMR, Track-2 predicted models like 7B21_AAA) retain
    thiol HG atoms on cysteines whose SG atoms lie within covalent disulfide range (<= 2.6 A),
    tmol resolves those residues as disulfide CYD (no HG) and fails block-type resolution.
    """
    is_cys_sg = (
        (~atom_array.hetero) & (atom_array.res_name == "CYS") & (atom_array.atom_name == "SG")
    )
    sg_idx = np.flatnonzero(is_cys_sg)
    if sg_idx.size < 2:
        return atom_array
    sg_coords = atom_array.coord[sg_idx].astype(np.float64)
    diff = sg_coords[:, None, :] - sg_coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    bonded_mask = np.any(dist <= float(sg_cutoff_A), axis=1)
    if not np.any(bonded_mask):
        return atom_array
    bonded_keys = {
        (
            str(atom_array.chain_id[i]),
            int(atom_array.res_id[i]),
            str(atom_array.ins_code[i]),
        )
        for i in sg_idx[bonded_mask]
    }
    keep = np.ones(len(atom_array), dtype=bool)
    for idx in range(len(atom_array)):
        if (
            not atom_array.hetero[idx]
            and str(atom_array.res_name[idx]) == "CYS"
            and str(atom_array.atom_name[idx]).strip() in ("HG", "HG1")
            and (
                str(atom_array.chain_id[idx]),
                int(atom_array.res_id[idx]),
                str(atom_array.ins_code[idx]),
            )
            in bonded_keys
        ):
            keep[idx] = False
    return atom_array if bool(np.all(keep)) else atom_array[keep].copy()


def _strip_protein_hydrogens(atom_array: struc.AtomArray) -> struc.AtomArray:
    """Remove hydrogen/deuterium atoms from standard protein residues while preserving all heavy & ligand atoms."""
    is_prot = (~atom_array.hetero) & np.isin(atom_array.res_name, list(CANONICAL_AA3))
    elems = np.char.upper(np.char.strip(atom_array.element.astype(str)))
    names = np.char.upper(np.char.strip(atom_array.atom_name.astype(str)))
    is_h = (elems == "H") | (elems == "D") | np.char.startswith(names, "H")
    keep = ~(is_prot & is_h)
    return atom_array if bool(np.all(keep)) else atom_array[keep].copy()


def _is_hydrogen_only_block_error(exc: Exception) -> bool:
    """Return True iff a tmol block-type resolution error lists exclusively hydrogen/deuterium atom mismatches."""
    msg = str(exc)
    if "failed to resolve a block type" not in msg.lower():
        return False
    mismatched = re.findall(r"atom\s+([A-Za-z0-9_']+)\s+(?:provided|missing)", msg)
    if not mismatched:
        return False
    return all(
        a.upper().startswith(("H", "D")) or bool(re.match(r"^[123]H", a.upper()))
        for a in mismatched
    )


_BUILD_LOCK = threading.RLock()

_POSE_STACK_TRANSFERRED_FIELDS: frozenset[str] = frozenset(
    {
        "packed_block_types",
        "coords",
        "block_coord_offset",
        "block_coord_offset64",
        "inter_residue_connections",
        "inter_residue_connections64",
        "inter_block_bondsep",
        "block_type_ind",
        "block_type_ind64",
        "chain_id",
        "chain_id64",
        "pdb_info",
        "constraint_set",
        "device",
        "split_block_mapping",
    }
)
_POSE_STACK_DERIVED_FIELDS: frozenset[str] = frozenset(
    {
        "block_ind_for_rot",
        "block_type_ind_for_rot",
        "first_rot_block_type",
        "first_rot_for_block",
        "max_n_rots_per_pose",
        "n_rots_for_block",
        "n_rots_for_pose",
        "pose_ind_for_atom",
        "pose_ind_for_rot",
        "rot_coord_offset",
        "rot_offset_for_block",
        "rot_offset_for_pose",
    }
)


_POSE_STACK_EPHEMERAL_CACHE_FIELDS: frozenset[str] = frozenset(
    {
        # Lazy per-device score-term caches attached dynamically by tmol.score.* during scoring;
        # safely dropped on cross-device transfer and recomputed on the target device.
        "_fragment_interaction_mapping_data",
        "_hbond_allow_split_pairs",
        "_lk_ball_allow_split_backward",
        "_lk_ball_no_lockstep",
        "_na_torsion_annotation",
        "na_torsion_has_na",
        "na_torsion_pose_params",
    }
)


def _move_pose_stack_to_device(ps: PoseStack, target_device: torch.device) -> PoseStack:
    """Losslessly transfer a ``tmol.PoseStack`` to ``target_device`` without re-running topology/optH."""
    unknown_attrs = sorted(
        a
        for a in vars(ps)
        if a not in _POSE_STACK_TRANSFERRED_FIELDS
        and a not in _POSE_STACK_DERIVED_FIELDS
        and a not in _POSE_STACK_EPHEMERAL_CACHE_FIELDS
    )
    if unknown_attrs:
        raise RuntimeError(
            f"tmol.PoseStack contains attribute(s) {unknown_attrs} that _move_pose_stack_to_device "
            "neither transfers nor recognizes as derived by PoseStack.__init__; update "
            "_move_pose_stack_to_device before upgrading tmol."
        )
    coords_dev = ps.coords.to(target_device)
    eff_device = coords_dev.device  # concrete indexed device (e.g. cuda:0, never unindexed cuda)
    if ps.device == eff_device:
        return ps
    pbt = ps.packed_block_types
    new_pbt = PackedBlockTypes.from_restype_list(
        pbt.chem_db,
        pbt.restype_set,
        list(pbt.active_block_types),
        eff_device,
    )
    ibs = ps.inter_block_bondsep
    new_ibs = InterBlockBondsep(
        near_blocks=ibs.near_blocks.to(eff_device),
        bondsep=ibs.bondsep.to(eff_device),
    )
    cs = ps.constraint_set
    new_cs: ConstraintSet | None = None
    if cs is not None:
        new_cs = ConstraintSet(
            device=eff_device,
            n_poses=cs.n_poses,
            constraint_function_inds=cs.constraint_function_inds.to(eff_device),
            constraint_atoms=cs.constraint_atoms.to(eff_device),
            constraint_params=cs.constraint_params.to(eff_device),
            constraint_num_unique_blocks=cs.constraint_num_unique_blocks.to(eff_device),
            constraint_unique_blocks=cs.constraint_unique_blocks.to(eff_device),
            constraint_functions=cs.constraint_functions,
        )
    return PoseStack(
        packed_block_types=new_pbt,
        coords=coords_dev,
        block_coord_offset=ps.block_coord_offset.to(eff_device),
        block_coord_offset64=ps.block_coord_offset64.to(eff_device),
        inter_residue_connections=ps.inter_residue_connections.to(eff_device),
        inter_residue_connections64=ps.inter_residue_connections64.to(eff_device),
        inter_block_bondsep=new_ibs,
        block_type_ind=ps.block_type_ind.to(eff_device),
        block_type_ind64=ps.block_type_ind64.to(eff_device),
        chain_id=ps.chain_id.to(eff_device),
        chain_id64=ps.chain_id64.to(eff_device),
        pdb_info=ps.pdb_info,
        constraint_set=new_cs,
        device=eff_device,
        split_block_mapping=ps.split_block_mapping,
    )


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
        metadata: Mapping[str, object] | None = None,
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
        self.metadata: dict[str, object] = dict(metadata) if metadata else {}
        self._cached_atom_array: struc.AtomArray | None = None
        self._cached_residues: list[ResidueInfo] | None = None
        self._cached_atom_to_stack: torch.Tensor | None = None
        self._cached_stack_to_atom: torch.Tensor | None = None
        self._cached_is_identity_order: bool | None = None
        self._n_atoms_matched_by_coordinate: int = 0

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
        altloc: Literal["first", "occupancy", "all"] = "occupancy",
        chains: Sequence[str] | None = None,
        remove_waters: bool = True,
        remove_heterogens: bool = True,
        prepare_ligands: bool = False,
        ligand_ph: float = 7.4,
        no_opt_h: bool = False,
        allow_chain_breaks: bool = False,
        strip_hydrogens: Literal["auto", "never", "always"] = "auto",
        seed: int | None = 42,
        name: str | None = None,
        catcif_public_key: str | bytes | None = None,
        catcif_hmac_key: str | bytes | None = None,
        catcif_require_attested: bool = False,
        catcif_expected_merkle_root: str | None = None,
    ) -> Pose:
        """Load a PDB, mmCIF, ``.pdb.gz``, ``.cif.gz``, or ``archive.catcif:entry_id`` into a ``Pose``.

        Automatically cleans waters/altlocs/heterogens as requested, handles gzipped
        RCSB containers and Chaperone-compatible CatCIF archives transparently (verifying
        entry SHA-256 and any Ed25519/HMAC index attestation on CatCIF reads, and failing
        closed when ``catcif_require_attested=True`` or a key/Merkle root is supplied),
        adds/optimizes explicit hydrogens via ``tmol`` (deterministically seeded by
        default), and places tensors on the target device (CUDA if available when
        ``device='auto'``). Set ``allow_chain_breaks=True`` when loading severely
        distorted or broken backbones prior to geometric repair.
        """
        if is_catcif_path(path):
            archive_path, entry_id = split_catcif_path(path)
            arch = CatCIFArchive.open(archive_path)
            if not arch.index_loaded and not (
                catcif_require_attested
                or catcif_public_key is not None
                or catcif_hmac_key is not None
            ):
                warnings.warn(
                    f"CatCIF archive {archive_path} has no signed *.catcif.idx.json; "
                    "entry hashes were recomputed from the archive itself and cannot detect "
                    "tampering or index scrubbing. Pass catcif_public_key=... and "
                    "catcif_require_attested=True to require cryptographic attestation.",
                    UserWarning,
                    stacklevel=2,
                )
            cif_bytes = arch.read_entry_bytes(
                entry_id,
                verify_hash=True,
                ed25519_public_key=catcif_public_key,
                hmac_key=catcif_hmac_key,
                require_attested=catcif_require_attested,
                expected_merkle_root=catcif_expected_merkle_root,
            )
            if prepare_ligands:
                tmp_cif: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tf:
                        tf.write(cif_bytes)
                        tmp_cif = Path(tf.name)
                    with _quiet_atomworks():
                        raw_arr = tmol.atom_array_from_file(str(tmp_cif), model=model)
                finally:
                    if tmp_cif is not None:
                        tmp_cif.unlink(missing_ok=True)
                arr = clean_atom_array(
                    raw_arr,
                    chains=chains,
                    remove_waters=remove_waters,
                    remove_heterogens=False,
                    convert_mse_to_met=True,
                )
            else:
                arr = load_atom_array_from_string(
                    cif_bytes.decode("utf-8"),
                    format="cif",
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
                allow_chain_breaks=allow_chain_breaks,
                strip_hydrogens=strip_hydrogens,
                seed=seed,
                name=name or entry_id,
            )

        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Structure file not found: {file_path}")
        if prepare_ligands:
            # tmol.atom_array_from_file preserves mmCIF/SDF/MOL2 covalent bond tables
            # required by RosettaGenFF ligand parameterization. Decompress .gz transparently.
            tmp_decomp: Path | None = None
            try:
                read_path = file_path
                if is_gzip_file(file_path):
                    inner_suffixes = [s for s in file_path.suffixes if s.lower() != ".gz"]
                    inner_ext = (
                        inner_suffixes[-1]
                        if inner_suffixes
                        else (f".{format}" if format else ".cif")
                    )
                    decompressed = read_gzip_bytes_bounded(file_path)
                    with tempfile.NamedTemporaryFile(suffix=inner_ext, delete=False) as tf:
                        tf.write(decompressed)
                        tmp_decomp = Path(tf.name)
                    read_path = tmp_decomp
                with _quiet_atomworks():
                    raw_arr = tmol.atom_array_from_file(str(read_path), model=model)
            finally:
                if tmp_decomp is not None:
                    tmp_decomp.unlink(missing_ok=True)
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
        default_name = file_path.name
        for sfx in (".gz", ".cif", ".mmcif", ".pdb", ".ent"):
            if default_name.lower().endswith(sfx):
                default_name = default_name[: -len(sfx)]
        return cls.from_atom_array(
            arr,
            device=device,
            prepare_ligands=prepare_ligands,
            ligand_ph=ligand_ph,
            no_opt_h=no_opt_h,
            allow_chain_breaks=allow_chain_breaks,
            strip_hydrogens=strip_hydrogens,
            seed=seed,
            name=name or default_name or file_path.stem,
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
        allow_chain_breaks: bool = False,
        strip_hydrogens: Literal["auto", "never", "always"] = "auto",
        missing_density_distance_threshold: float | None = None,
        seed: int | None = 42,
        param_db: ParameterDatabase | None = None,
        name: str = "pose",
    ) -> Pose:
        """Construct a ``Pose`` from a Biotite ``AtomArray``.

        Set ``allow_chain_breaks=True`` (equivalent to ``missing_density_distance_threshold=0.0``)
        when loading severely distorted or broken backbones so ``tmol`` retains declared polymer
        topology prior to geometric repair. ``strip_hydrogens='auto'`` (default) sanitizes
        physically invalid disulfide thiol HG protons and transparently rebuilds canonical Rosetta
        hydrogens if input protonation naming (e.g. N-terminal H1/H2/H3) causes a hydrogen-only
        ``tmol`` block-resolution failure, while still failing loud on any heavy-atom defect.
        ``strip_hydrogens='always'`` discards input protein protonation and rebuilds canonical
        Rosetta hydrogens from scratch (the resulting Pose is still all-atom with hydrogens).

        PoseStack construction and hydrogen/tautomer optimization always run deterministically on
        single-threaded CPU before transferring tensors to ``device``, guaranteeing bit-identical
        coordinates, atom names, and SHA-256 digests across CPU and CUDA.
        """
        if strip_hydrogens not in ("auto", "never", "always"):
            raise ValueError(
                f"strip_hydrogens must be 'auto', 'never', or 'always', got {strip_hydrogens!r}."
            )
        dev = resolve_device(device)
        db = param_db if param_db is not None else ParameterDatabase.get_default()
        gap_thresh = (
            0.0
            if allow_chain_breaks
            else (
                2.4
                if missing_density_distance_threshold is None
                else float(missing_density_distance_threshold)
            )
        )

        clean_arr = _sanitize_disulfide_thiol_hydrogens(atom_array)
        if strip_hydrogens == "always":
            clean_arr = _strip_protein_hydrogens(clean_arr)

        def _build(
            arr_in: struc.AtomArray, *, suppress_recoverable_io: bool = False
        ) -> tuple[PoseStack, object]:
            # Always build PoseStack on single-threaded CPU under _BUILD_LOCK, then transfer to `dev`.
            # Serializing the thread pin + logger/stdio capture guarantees thread-safe, device-independent
            # construction even under concurrent CampaignRunner(isolation="thread", max_workers>1).
            with _BUILD_LOCK:
                prev_threads = torch.get_num_threads()
                if prev_threads != 1:
                    torch.set_num_threads(1)
                out_buf = io.StringIO() if suppress_recoverable_io else None
                err_buf = io.StringIO() if suppress_recoverable_io else None
                tmol_logger = logging.getLogger("tmol")
                buffered_records: list[logging.LogRecord] = []

                class _BufferHandler(logging.Handler):
                    def emit(self, record: logging.LogRecord) -> None:
                        buffered_records.append(record)

                buf_handler: _BufferHandler | None = None
                prev_tmol_prop = tmol_logger.propagate
                prev_tmol_handlers = list(tmol_logger.handlers)
                try:
                    with _quiet_atomworks():
                        if out_buf is not None and err_buf is not None:
                            buf_handler = _BufferHandler()
                            tmol_logger.handlers = [buf_handler]
                            tmol_logger.propagate = False
                            with (
                                contextlib.redirect_stdout(out_buf),
                                contextlib.redirect_stderr(err_buf),
                            ):
                                built_ps, built_ctx = tmol.pose_stack_from_atom_array(
                                    arr_in,
                                    torch.device("cpu"),
                                    param_db=db,
                                    missing_density_distance_threshold=gap_thresh,
                                    no_optH=no_opt_h,
                                    prepare_ligands=prepare_ligands,
                                    ligand_ph=ligand_ph,
                                    packer_seed=seed,
                                    return_context=True,
                                )
                        else:
                            built_ps, built_ctx = tmol.pose_stack_from_atom_array(
                                arr_in,
                                torch.device("cpu"),
                                param_db=db,
                                missing_density_distance_threshold=gap_thresh,
                                no_optH=no_opt_h,
                                prepare_ligands=prepare_ligands,
                                ligand_ph=ligand_ph,
                                packer_seed=seed,
                                return_context=True,
                            )
                except Exception as exc:
                    # Re-emit captured diagnostics if this is NOT a recoverable H-only retry error.
                    if out_buf is not None and err_buf is not None:
                        tmol_logger.handlers = prev_tmol_handlers
                        tmol_logger.propagate = prev_tmol_prop
                        will_retry = (
                            strip_hydrogens == "auto"
                            and isinstance(exc, RuntimeError)
                            and _is_hydrogen_only_block_error(exc)
                        )
                        if not will_retry:
                            if out_buf.getvalue():
                                sys.stdout.write(out_buf.getvalue())
                            if err_buf.getvalue():
                                sys.stderr.write(err_buf.getvalue())
                            for rec in buffered_records:
                                logging.getLogger(rec.name).handle(rec)
                    raise
                finally:
                    if buf_handler is not None:
                        tmol_logger.handlers = prev_tmol_handlers
                        tmol_logger.propagate = prev_tmol_prop
                    if prev_threads != 1:
                        torch.set_num_threads(prev_threads)
            final_ps = built_ps if dev.type == "cpu" else _move_pose_stack_to_device(built_ps, dev)
            return final_ps, built_ctx

        try:
            pose_stack, context = _build(
                clean_arr, suppress_recoverable_io=(strip_hydrogens == "auto")
            )
        except RuntimeError as exc:
            if strip_hydrogens == "auto" and _is_hydrogen_only_block_error(exc):
                stripped = _strip_protein_hydrogens(clean_arr)
                if len(stripped) < len(clean_arr):
                    pose_stack, context = _build(stripped, suppress_recoverable_io=False)
                else:
                    raise
            else:
                raise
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
            with _BUILD_LOCK:
                prev_threads = torch.get_num_threads()
                if prev_threads != 1:
                    torch.set_num_threads(1)
                try:
                    ps_cpu = tmol.extended_pose_stack_from_sequences(
                        [chains[0]], device=torch.device("cpu")
                    )
                finally:
                    if prev_threads != 1:
                        torch.set_num_threads(prev_threads)
            ps = ps_cpu if dev.type == "cpu" else _move_pose_stack_to_device(ps_cpu, dev)
        else:
            # Build each chain separately and merge via AtomArray with distinct chain IDs & offset
            chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            if len(chains) > len(chain_letters):
                raise ValueError(f"Too many chains ({len(chains)}); max {len(chain_letters)}.")
            arrays: list[struc.AtomArray] = []
            with _BUILD_LOCK:
                prev_threads = torch.get_num_threads()
                if prev_threads != 1:
                    torch.set_num_threads(1)
                try:
                    for idx, seq in enumerate(chains):
                        single_ps = tmol.extended_pose_stack_from_sequences(
                            [seq], device=torch.device("cpu")
                        )
                        arr = tmol.atom_array_from_pose_stack(single_ps)
                        if isinstance(arr, struc.AtomArrayStack):
                            arr = arr[0]
                        arr.chain_id[:] = chain_letters[idx]
                        # Separate chains by 20 Å along Z to prevent initial overlap
                        arr.coord[:, 2] += 20.0 * idx
                        arrays.append(arr)
                finally:
                    if prev_threads != 1:
                        torch.set_num_threads(prev_threads)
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

    def _ensure_atom_order_maps(self) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        """Compute and cache exact structural ``AtomArray <-> PoseStack`` atom index maps.

        ``tmol`` block templates reorder atoms within terminal variants (OXT insertion) and
        histidine tautomers, and ``PoseBatch.to_poses()`` / ``PoseBatch[i]`` retains trailing
        padding slots. Computing the structural ``(chain_id, res_id, ins_code, atom_name)``
        bijection once guarantees that ``pose.coords``, ``pose.coords_batched``,
        ``pose.coords_numpy()``, ``pose.with_coords()``, and ``pose.to_atom_array()`` index the
        exact same atom at every index ``i``.
        """
        if self._cached_atom_to_stack is not None and self._cached_is_identity_order is not None:
            return (
                self._cached_atom_to_stack,
                self._cached_stack_to_atom,
                self._cached_is_identity_order,
            )

        from collections import deque

        ps = self._pose_stack
        pbt = ps.packed_block_types
        bt_inds = ps.block_type_ind[0].detach().cpu().numpy()
        offsets = ps.block_coord_offset[0].detach().cpu().numpy()
        pdb_info = ps.pdb_info
        ch_labels = pdb_info.chain_labels[0]
        res_labels = pdb_info.residue_labels[0]
        ins_codes = pdb_info.residue_insertion_codes[0]

        key_to_stack: dict[tuple[str, int, str, str], deque[int]] = {}
        n_stack = int(ps.coords.shape[1])
        for r_idx, (bt_i, off) in enumerate(zip(bt_inds, offsets, strict=True)):
            if int(bt_i) < 0:
                continue
            bt = pbt.active_block_types[int(bt_i)]
            ch = str(ch_labels[r_idx]).strip() or "A"
            rid = int(res_labels[r_idx])
            ic = str(ins_codes[r_idx]).strip()
            base_off = int(off)
            for local_i, atom in enumerate(bt.atoms):
                key = (ch, rid, ic, atom.name.strip())
                slot = base_off + local_i
                bucket = key_to_stack.get(key)
                if bucket is None:
                    key_to_stack[key] = deque([slot])
                else:
                    bucket.append(slot)

        arr = self._atom_array_readonly()
        n_arr = len(arr)
        perm_list: list[int] = []
        used_stack: set[int] = set()
        unmatched_arr_indices: list[int] = []

        for arr_i, (ch, rid, ic, aname) in enumerate(
            zip(arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, strict=True)
        ):
            key = (str(ch).strip() or "A", int(rid), str(ic).strip(), str(aname).strip())
            bucket = key_to_stack.get(key)
            if bucket:
                slot = bucket.popleft()
                perm_list.append(slot)
                used_stack.add(slot)
            else:
                perm_list.append(-1)
                unmatched_arr_indices.append(arr_i)

        if unmatched_arr_indices:
            # Rare fallback (e.g., fragmented/recombined ligand atoms renamed by tmol):
            # match uniquely by exact coordinate equality (< 1e-3 A) against remaining stack slots.
            stack_np = ps.coords[0].detach().cpu().numpy().astype(np.float64)
            rem_slots = [s for s in range(n_stack) if s not in used_stack]
            for arr_i in unmatched_arr_indices:
                if not rem_slots:
                    raise RuntimeError(
                        f"Failed to map AtomArray atom #{arr_i} into PoseStack (n_arr={n_arr}, n_stack={n_stack})."
                    )
                target_xyz = np.asarray(arr.coord[arr_i], dtype=np.float64)
                rem_arr = np.asarray(rem_slots, dtype=np.int64)
                dists = np.linalg.norm(stack_np[rem_arr] - target_xyz[None, :], axis=1)
                best_pos = int(np.argmin(dists))
                if not np.isfinite(dists[best_pos]) or float(dists[best_pos]) > 1e-3:
                    raise RuntimeError(
                        f"Failed to reconcile AtomArray atom #{arr_i} ({arr.chain_id[arr_i]}:"
                        f"{arr.res_id[arr_i]}:{arr.atom_name[arr_i]}) with PoseStack "
                        f"(nearest unused slot dist={float(dists[best_pos]):.4f} A)."
                    )
                slot = int(rem_slots.pop(best_pos))
                perm_list[arr_i] = slot
                used_stack.add(slot)

        perm_np = np.asarray(perm_list, dtype=np.int64)
        is_identity = bool(
            n_arr == n_stack and np.array_equal(perm_np, np.arange(n_stack, dtype=np.int64))
        )
        atom_to_stack = torch.as_tensor(perm_np, dtype=torch.long, device=ps.device)

        stack_to_atom: torch.Tensor | None = None
        if n_arr == n_stack and len(used_stack) == n_stack:
            inv_np = np.empty(n_stack, dtype=np.int64)
            inv_np[perm_np] = np.arange(n_stack, dtype=np.int64)
            stack_to_atom = torch.as_tensor(inv_np, dtype=torch.long, device=ps.device)

        self._n_atoms_matched_by_coordinate = len(unmatched_arr_indices)
        self._cached_atom_to_stack = atom_to_stack
        self._cached_stack_to_atom = stack_to_atom
        self._cached_is_identity_order = is_identity
        return atom_to_stack, stack_to_atom, is_identity

    @property
    def n_atoms_matched_by_coordinate(self) -> int:
        """Number of atoms reconciled via the coordinate-proximity fallback (0 on exact structural match)."""
        self._ensure_atom_order_maps()
        return self._n_atoms_matched_by_coordinate

    def _stack_coords_from_atom_coords(self, atom_coords: torch.Tensor) -> torch.Tensor:
        """Differentiably map canonical ``AtomArray``-ordered coords ``(B, n_atoms, 3)`` to ``PoseStack`` order."""
        if atom_coords.ndim == 2:
            atom_coords = atom_coords.unsqueeze(0)
        if atom_coords.ndim != 3 or atom_coords.shape[2] != 3:
            raise ValueError(
                f"Expected coordinates of shape (n_atoms, 3) or (B, n_atoms, 3), got {tuple(atom_coords.shape)}."
            )
        atom_to_stack, stack_to_atom, is_identity = self._ensure_atom_order_maps()
        n_arr = int(atom_to_stack.shape[0])
        if int(atom_coords.shape[1]) != n_arr:
            raise ValueError(
                f"Coordinate shape mismatch: expected {n_arr} atoms matching Pose.to_atom_array(), "
                f"got {int(atom_coords.shape[1])}."
            )
        ps = self._pose_stack
        c = atom_coords.to(device=ps.device, dtype=ps.coords.dtype)
        if is_identity:
            return c
        if stack_to_atom is not None:
            return c.index_select(1, stack_to_atom)
        # Padded / virtual-atom PoseStack: update real atom slots differentiably via index_copy
        batch_sz = int(c.shape[0])
        base = ps.coords.to(device=c.device, dtype=c.dtype)
        if batch_sz != int(base.shape[0]):
            base = base.expand(batch_sz, -1, -1).clone()
        else:
            base = base.clone()
        return base.index_copy(1, atom_to_stack, c)

    @property
    def coords(self) -> torch.Tensor:
        """Atomic coordinates tensor of shape ``(n_atoms, 3)`` on ``self.device``, aligned with ``to_atom_array()``."""
        atom_to_stack, _, is_identity = self._ensure_atom_order_maps()
        if is_identity:
            return self._pose_stack.coords[0]
        return self._pose_stack.coords[0].index_select(0, atom_to_stack)

    @property
    def coords_batched(self) -> torch.Tensor:
        """Atomic coordinates tensor of shape ``(1, n_atoms, 3)`` on ``self.device``, aligned with ``to_atom_array()``."""
        atom_to_stack, _, is_identity = self._ensure_atom_order_maps()
        if is_identity:
            return self._pose_stack.coords
        return self._pose_stack.coords.index_select(1, atom_to_stack)

    def coords_numpy(self) -> np.ndarray:
        """Return a safe CPU ``float64`` NumPy copy of all-atom coordinates ``(n_atoms, 3)`` aligned with ``to_atom_array()``."""
        return np.asarray(self.coords.detach().cpu().numpy(), dtype=np.float64).copy()

    def heavy_atom_coords(
        self,
        *,
        device: DeviceLike | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return heavy-atom coordinates ``(n_heavy_atoms, 3)`` in exact ``PhysicsSteeringGuide`` / geometry order."""
        arr = self._atom_array_readonly()
        heavy_mask = ~np.isin(arr.element, ["H", "D"])
        target_dev = self.device if device is None else resolve_device(device)
        return torch.as_tensor(
            np.asarray(arr.coord[heavy_mask], dtype=np.float64), dtype=dtype, device=target_dev
        )

    @property
    def n_heavy_atoms(self) -> int:
        """Number of non-hydrogen (heavy) atoms in this Pose."""
        arr = self._atom_array_readonly()
        return int(np.count_nonzero(~np.isin(arr.element, ["H", "D"])))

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
            [block_index] if block_index is not None else [int(i) for i in np.flatnonzero(lmask)]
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
        raise KeyError(f"Residue {chain_id}:{res_id}{ic} not found in Pose {self.name!r}.")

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
        self._cached_atom_to_stack = None
        self._cached_stack_to_atom = None
        self._cached_is_identity_order = None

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

    def with_coords(self, new_coords: torch.Tensor | np.ndarray) -> Pose:
        """Return a new ``Pose`` with updated atomic coordinates in ``to_atom_array()`` order.

        Accepts a ``torch.Tensor`` or ``np.ndarray`` of shape ``(n_atoms, 3)`` or ``(1, n_atoms, 3)``
        aligned with ``self.coords`` and ``self.to_atom_array()``. Preserves the autograd graph if
        ``new_coords`` is a tensor with ``requires_grad=True``.
        """
        if not isinstance(new_coords, torch.Tensor):
            new_coords = torch.as_tensor(
                new_coords,
                device=self._pose_stack.device,
                dtype=self._pose_stack.coords.dtype,
            )
        if new_coords.ndim == 2:
            new_coords = new_coords.unsqueeze(0)
        if new_coords.ndim != 3 or new_coords.shape[0] != 1 or new_coords.shape[2] != 3:
            raise ValueError(
                f"Coordinate shape mismatch: expected (n_atoms, 3) or (1, n_atoms, 3), "
                f"got {tuple(new_coords.shape)}."
            )
        stack_coords = self._stack_coords_from_atom_coords(new_coords)
        ps = self._pose_stack
        updated_ps = PoseStack(
            packed_block_types=ps.packed_block_types,
            coords=stack_coords,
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
        out = self.with_pose_stack(updated_ps)
        # Same topology/block layout -> reuse exact precomputed atom-order maps without recomputing
        out._cached_atom_to_stack = self._cached_atom_to_stack
        out._cached_stack_to_atom = self._cached_stack_to_atom
        out._cached_is_identity_order = self._cached_is_identity_order
        out._n_atoms_matched_by_coordinate = self._n_atoms_matched_by_coordinate
        return out

    def clone(self) -> Pose:
        """Deep-copy coordinates and metadata so in-place edits never alias."""
        return Pose(
            self._pose_stack.clone(),
            param_db=self._param_db,
            build_context=self._build_context,
            name=self.name,
            scores=dict(self.scores),
            metadata=dict(self.metadata),
        )

    def to(self, device: DeviceLike) -> Pose:
        """Move the Pose losslessly to ``device`` ('cpu', 'cuda', etc.) without re-running optH."""
        target = resolve_device(device)
        if target == self.device:
            return self.clone()
        moved_ps = _move_pose_stack_to_device(self._pose_stack, target)
        return Pose(
            moved_ps,
            param_db=self._param_db,
            build_context=self._build_context,
            name=self.name,
            scores=dict(self.scores),
            metadata=dict(self.metadata),
        )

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
    def _atom_array_readonly(self) -> struc.AtomArray:
        """Internal cached read-only ``AtomArray`` reference for fast zero-copy read-only analyzers."""
        if self._cached_atom_array is None:
            arr = tmol.atom_array_from_pose_stack(
                self._pose_stack,
                include_virtual_atoms=False,
            )
            if isinstance(arr, struc.AtomArrayStack):
                arr = arr[0]
            arr.coord.flags.writeable = False
            self._cached_atom_array = arr
        return self._cached_atom_array

    def to_atom_array(self, *, include_virtual_atoms: bool = False) -> struc.AtomArray:
        """Convert to a synchronized ``biotite.structure.AtomArray`` (cached)."""
        if not include_virtual_atoms:
            return self._atom_array_readonly().copy()
        arr = tmol.atom_array_from_pose_stack(
            self._pose_stack,
            include_virtual_atoms=True,
        )
        if isinstance(arr, struc.AtomArrayStack):
            arr = arr[0]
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


def warmup_demotic(
    *,
    device: DeviceLike = "auto",
) -> dict[str, object]:
    """Pre-initialize ``tmol`` parameter database and PyTorch/CUDA kernels once per process.

    Eliminates the ~5 s first-call cold-start latency observed when launching per-structure
    loaders (addresses ``DEMOTIC-0003``). Returns exact initialization timing telemetry.
    """
    t0 = time.perf_counter()
    dev = resolve_device(device)
    with _quiet_atomworks():
        db = ParameterDatabase.get_default()
        warm_pose = Pose.from_sequence("ACDEF", device=dev, name="_demotic_warmup")
        _ = warm_pose.to_atom_array()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "device": str(dev),
        "n_block_types": len(db.chemical.residues),
        "elapsed_ms": round(elapsed_ms, 2),
    }
