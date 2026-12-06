"""Robust PDB / mmCIF / string structure I/O and sanitization.

Handles real-world crystal structure edge cases proactively:
- Alternate conformations (selects highest occupancy or specified altloc, never duplicates atoms)
- Crystal waters (HOH/WAT/DOD) and non-polymer heterogens
- Multi-model files (NMR/ensembles)
- Chain subsetting
- Non-standard residue aliases (e.g., MSE -> MET optional conversion)
- Insertion codes preserved cleanly
"""

from __future__ import annotations

import gzip
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import biotite.structure.io.pdbx as pdbx_io
import numpy as np

from demotic.types import CANONICAL_AA3, WATER_RESNAMES

StructureFormat = Literal["pdb", "cif"]

_GZIP_MAGIC = b"\x1f\x8b"
MAX_DECOMPRESSED_STRUCTURE_BYTES = 256 * 1024 * 1024  # 256 MiB guard against gzip bombs


def read_gzip_bytes_bounded(
    path: str | Path,
    *,
    max_bytes: int = MAX_DECOMPRESSED_STRUCTURE_BYTES,
) -> bytes:
    """Stream-decompress a gzip file with a hard byte limit to defend against decompression bombs."""
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}.")
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    with gzip.open(path, "rb") as fh:
        while True:
            chunk = fh.read(min(chunk_size, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"Decompressed gzip structure {str(path)!r} exceeds safety cap of "
                    f"{max_bytes} bytes (potential decompression bomb)."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def is_gzip_file(path: str | Path) -> bool:
    """Sniff gzip magic bytes (``0x1f 0x8b``) or ``.gz`` suffix cleanly."""
    p = Path(path)
    if p.is_file():
        with p.open("rb") as fh:
            if fh.read(2) == _GZIP_MAGIC:
                return True
    return p.suffix.lower() == ".gz"


def _infer_format(source: str | Path, fmt: StructureFormat | None = None) -> StructureFormat:
    if fmt is not None:
        return fmt
    p = Path(source)
    suffixes = [s.lower() for s in p.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    suffix = suffixes[-1] if suffixes else ""
    if suffix in {".cif", ".mmcif"}:
        return "cif"
    if suffix in {".pdb", ".ent"}:
        return "pdb"
    raise ValueError(
        f"Cannot infer structure format from extension {p.suffix!r} for {source!r}; "
        "pass format='pdb' or format='cif'."
    )


def load_atom_array(
    source: str | Path,
    *,
    format: StructureFormat | None = None,
    model: int = 1,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    chains: Sequence[str] | None = None,
    remove_waters: bool = True,
    remove_heterogens: bool = True,
    remove_hydrogens: bool = False,
    convert_mse_to_met: bool = True,
) -> struc.AtomArray:
    """Load a PDB or mmCIF structure into a clean ``biotite.structure.AtomArray``.

    Parameters
    ----------
    source:
        Path to a ``.pdb`` / ``.cif`` / ``.mmcif`` file.
    format:
        Explicit file format (``'pdb'`` or ``'cif'``). Inferred from extension if omitted.
    model:
        1-based model index for multi-model structures (default: 1).
    altloc:
        Alternate-location resolution strategy passed to Biotite
        (``'occupancy'`` [default], ``'first'``, ``'all'``, or a specific char like ``'A'``).
    chains:
        Optional whitelist of chain IDs to keep (in their original order).
        Raises ``ValueError`` if any requested chain is absent.
    remove_waters:
        Drop crystallographic water residues (HOH/WAT/DOD).
    remove_heterogens:
        Drop non-polymer HETATM residues (ions, buffers, ligands). Set to ``False``
        for protein–ligand or metalloprotein complexes.
    remove_hydrogens:
        Drop hydrogen atoms (useful before re-protonating at a target pH).
    convert_mse_to_met:
        Convert selenomethionine (MSE, atom SE) to standard MET (atom SD).
    """
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")

    resolved_fmt = _infer_format(path, format)
    gz = is_gzip_file(path)
    if gz:
        raw_bytes = read_gzip_bytes_bounded(path)
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        source_handle: str | io.StringIO = io.StringIO(raw_text)
    else:
        file_size = path.stat().st_size
        if file_size > MAX_DECOMPRESSED_STRUCTURE_BYTES:
            raise ValueError(
                f"Structure file {str(path)!r} size ({file_size} bytes) exceeds safety cap of "
                f"{MAX_DECOMPRESSED_STRUCTURE_BYTES} bytes."
            )
        source_handle = str(path)

    if resolved_fmt == "pdb":
        pdb_file = pdb_io.PDBFile.read(source_handle)
        arr = pdb_file.get_structure(
            model=model,
            altloc=altloc,
            extra_fields=["b_factor", "occupancy", "charge"],
        )
    else:
        cif_file = pdbx_io.CIFFile.read(source_handle)
        arr = pdbx_io.get_structure(
            cif_file,
            model=model,
            altloc=altloc,
            extra_fields=["b_factor", "occupancy", "charge"],
            use_author_fields=True,
        )

    if isinstance(arr, struc.AtomArrayStack):
        arr = arr[0]

    return clean_atom_array(
        arr,
        chains=chains,
        remove_waters=remove_waters,
        remove_heterogens=remove_heterogens,
        remove_hydrogens=remove_hydrogens,
        convert_mse_to_met=convert_mse_to_met,
    )


def load_atom_array_from_string(
    content: str,
    *,
    format: StructureFormat = "pdb",
    model: int = 1,
    altloc: Literal["first", "occupancy", "all"] = "occupancy",
    chains: Sequence[str] | None = None,
    remove_waters: bool = True,
    remove_heterogens: bool = True,
    remove_hydrogens: bool = False,
    convert_mse_to_met: bool = True,
) -> struc.AtomArray:
    """Parse an in-memory PDB or mmCIF string into a cleaned ``AtomArray``."""
    raw_len = len(content.encode("utf-8"))
    if raw_len > MAX_DECOMPRESSED_STRUCTURE_BYTES:
        raise ValueError(
            f"In-memory structure string ({raw_len} bytes) exceeds safety cap of "
            f"{MAX_DECOMPRESSED_STRUCTURE_BYTES} bytes."
        )
    buf = io.StringIO(content)
    if format == "pdb":
        pdb_file = pdb_io.PDBFile.read(buf)
        arr = pdb_file.get_structure(
            model=model,
            altloc=altloc,
            extra_fields=["b_factor", "occupancy", "charge"],
        )
    elif format == "cif":
        cif_file = pdbx_io.CIFFile.read(buf)
        arr = pdbx_io.get_structure(
            cif_file,
            model=model,
            altloc=altloc,
            extra_fields=["b_factor", "occupancy", "charge"],
            use_author_fields=True,
        )
    else:
        raise ValueError(f"Unsupported format {format!r}; expected 'pdb' or 'cif'.")

    if isinstance(arr, struc.AtomArrayStack):
        arr = arr[0]

    return clean_atom_array(
        arr,
        chains=chains,
        remove_waters=remove_waters,
        remove_heterogens=remove_heterogens,
        remove_hydrogens=remove_hydrogens,
        convert_mse_to_met=convert_mse_to_met,
    )


def clean_atom_array(
    arr: struc.AtomArray,
    *,
    chains: Sequence[str] | None = None,
    remove_waters: bool = True,
    remove_heterogens: bool = True,
    remove_hydrogens: bool = False,
    convert_mse_to_met: bool = True,
) -> struc.AtomArray:
    """Sanitize a Biotite ``AtomArray`` with strict fail-loud validation."""
    if len(arr) == 0:
        raise ValueError("Input AtomArray contains zero atoms.")

    out = arr.copy()

    # Optional MSE -> MET conversion before heterogen filtering so MSE polymers are preserved
    if convert_mse_to_met:
        mse_mask = out.res_name == "MSE"
        if np.any(mse_mask):
            out.res_name[mse_mask] = "MET"
            out.hetero[mse_mask] = False
            se_mask = mse_mask & ((out.atom_name == "SE") | (out.element == "SE"))
            out.atom_name[se_mask] = "SD"
            out.element[se_mask] = "S"

    mask = np.ones(len(out), dtype=bool)

    if remove_waters:
        mask &= ~np.isin(out.res_name, list(WATER_RESNAMES))

    if remove_heterogens:
        # Keep canonical amino acids (and polymer nucleic acids marked hetero=False)
        is_canonical_aa = np.isin(out.res_name, list(CANONICAL_AA3))
        keep_non_het = (~out.hetero) | is_canonical_aa
        dropped_het_mask = mask & (~keep_non_het)
        if np.any(dropped_het_mask):
            dropped_res = sorted(
                {str(rn).strip() for rn in out.res_name[dropped_het_mask] if str(rn).strip()}
            )
            if dropped_res:
                import warnings as _warnings

                _warnings.warn(
                    f"clean_atom_array(remove_heterogens=True) dropped {int(dropped_het_mask.sum())} "
                    f"non-water heterogen atom(s) from residue(s) {dropped_res[:8]} "
                    "(pass remove_heterogens=False or prepare_ligands=True to retain bound ligands/cofactors).",
                    UserWarning,
                    stacklevel=3,
                )
        mask &= keep_non_het

    if remove_hydrogens:
        mask &= ~np.isin(out.element, ["H", "D"])

    if chains is not None:
        requested = list(chains)
        if not requested:
            raise ValueError("chains filter cannot be an empty sequence.")
        present = set(np.unique(out.chain_id[mask]).tolist())
        missing = [c for c in requested if c not in present]
        if missing:
            raise ValueError(
                f"Requested chain(s) {missing} not found in structure. "
                f"Available chains after filtering: {sorted(present)}"
            )
        mask &= np.isin(out.chain_id, requested)

    out = out[mask]
    if len(out) == 0:
        raise ValueError("No atoms remain after applying structure filters.")

    # Validate coordinates are finite (no NaN/Inf silent corruption)
    if not np.all(np.isfinite(out.coord)):
        n_bad = int(np.sum(~np.all(np.isfinite(out.coord), axis=1)))
        raise ValueError(f"Structure contains {n_bad} atom(s) with non-finite coordinates.")

    return out


def write_atom_array(
    arr: struc.AtomArray,
    path: str | Path,
    *,
    format: StructureFormat | None = None,
) -> Path:
    """Crash-safe atomic write of an ``AtomArray`` to PDB, mmCIF, ``.pdb.gz``, or ``.cif.gz``."""
    from demotic.core.utils import atomic_write_bytes, atomic_write_text

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = _infer_format(out_path, format)
    want_gz = out_path.suffix.lower() == ".gz"

    buf = io.StringIO()
    if resolved_fmt == "pdb":
        pdb_file = pdb_io.PDBFile()
        pdb_file.set_structure(arr)
        pdb_file.write(buf)
    else:
        cif_file = pdbx_io.CIFFile()
        pdbx_io.set_structure(cif_file, arr)
        cif_file.write(buf)

    if want_gz:
        gz_bytes = gzip.compress(buf.getvalue().encode("utf-8"))
        return atomic_write_bytes(out_path, gz_bytes)
    return atomic_write_text(out_path, buf.getvalue())


def atom_array_to_pdb_string(arr: struc.AtomArray) -> str:
    """Serialize an ``AtomArray`` to a PDB-format string."""
    pdb_file = pdb_io.PDBFile()
    pdb_file.set_structure(arr)
    buf = io.StringIO()
    pdb_file.write(buf)
    return buf.getvalue()
