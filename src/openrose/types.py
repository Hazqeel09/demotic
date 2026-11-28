"""Core types, amino acid tables, and device utilities for OpenRose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

DeviceLike = str | torch.device | None

AA3_TO_AA1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Common protonation / tautomeric aliases
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "CYX": "C",
    "CYM": "C",
    "ASH": "D",
    "GLH": "E",
    "LYN": "K",
    "MSE": "M",
}

AA1_TO_AA3: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

CANONICAL_AA3: frozenset[str] = frozenset(AA1_TO_AA3.values())
CANONICAL_AA1: tuple[str, ...] = tuple(sorted(AA1_TO_AA3.keys()))

HYDROPHOBIC_AA1: frozenset[str] = frozenset("ACFGILMPVWY")
POLAR_UNCHARGED_AA1: frozenset[str] = frozenset("NQST")
POSITIVE_AA1: frozenset[str] = frozenset("KRH")
NEGATIVE_AA1: frozenset[str] = frozenset("DE")
AROMATIC_AA1: frozenset[str] = frozenset("FWY")

WATER_RESNAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD", "H2O", "SOL", "TIP", "TP3"})

BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O"})
BACKBONE_WITH_CB: frozenset[str] = frozenset({"N", "CA", "C", "O", "CB"})


@dataclass(frozen=True, slots=True)
class ResidueInfo:
    """Metadata for a single residue (block) in a Pose."""

    index: int  # 0-based contiguous pose index
    chain_id: str
    res_id: int
    ins_code: str
    res_name: str  # 3-letter code (or ligand code)
    aa1: str  # 1-letter code ('X' for non-canonical/ligand)
    is_polymer: bool = True

    @property
    def pdb_label(self) -> str:
        """Human-readable PDB label such as 'A:42' or 'E:184A'."""
        return f"{self.chain_id}:{self.res_id}{self.ins_code}"


def resolve_device(device: DeviceLike = None) -> torch.device:
    """Resolve device specification ('auto', 'cuda', 'cpu', torch.device, or None).

    When ``device`` is ``None`` or ``'auto'``, automatically selects CUDA if both
    PyTorch CUDA and ``tmol.has_cuda()`` are available, otherwise CPU.
    """
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        if torch.cuda.is_available():
            try:
                import tmol

                if tmol.has_cuda():
                    return torch.device("cuda")
            except Exception:
                pass
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested, but torch.cuda.is_available() is False on this system."
        )
    return resolved


SecondaryStructureCode = Literal["H", "E", "C"]
