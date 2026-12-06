"""Core types, amino acid tables, and device utilities for Demotic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

type DeviceLike = str | torch.device | None


class DemoticError(Exception):
    """Base exception class for all Demotic-specific runtime, validation, and integrity errors."""


# Single source of truth for Demotic's strict acyclic layered architecture.
# Every cross-package import ``pkg -> target_pkg`` must satisfy ``PACKAGE_LAYERS[target_pkg] < PACKAGE_LAYERS[pkg]``.
# Sub-layers 60..64 decompose the workflow tier into an explicit acyclic partial order:
#   60 (6a): domain physics, dynamics, design, landscape, validation
#   61 (6b): dbtl, planning, predict
#   62 (6c): diagnostics
#   63 (6d): pipeline
#   64 (6e): interop
PACKAGE_LAYERS: dict[str, int] = {
    "_version": 0,
    "types": 0,
    "core": 1,
    "native": 1,
    "theorems": 1,
    "scoring": 2,
    "selectors": 3,
    "movers": 4,
    "analysis": 5,
    "steer": 5,
    "ligand": 60,
    "dynamics": 60,
    "design": 60,
    "landscape": 60,
    "validation": 60,
    "dbtl": 61,
    "planning": 61,
    "predict": 61,
    "diagnostics": 62,
    "pipeline": 63,
    "interop": 64,
    "agent": 70,
    "cli": 70,
    "__main__": 70,
}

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
    import torch

    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        if torch.cuda.is_available():
            try:
                import tmol

                if tmol.has_cuda():
                    return torch.device("cuda")
            except (ImportError, RuntimeError):
                import warnings

                warnings.warn(
                    "tmol CUDA probe failed during auto device resolution; falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested, but torch.cuda.is_available() is False on this system."
        )
    return resolved


SecondaryStructureCode = Literal["H", "E", "C"]

EnergyUnit = Literal["REU", "kcal/mol", "kJ/mol"]
KCAL_TO_KJ: float = 4.184  # Exact thermochemical calorie (NIST / IUPAC)


class UnitMismatchError(DemoticError, TypeError):
    """Raised when attempting to compare, add, or convert incompatible energy units (e.g. REU vs kJ/mol)."""


class EpistemicTypeError(DemoticError, TypeError):
    """Raised when an operation violates Demotic's Epistemic Information-Flow Lattice.

    Examples:
    - Exponentiating a ``rank_ordinal`` score as a continuous log2 fold-change into TPM.
    - Feeding an ``in_sample`` or ``rank_ordinal`` quantity into a formal out-of-sample guarantee.
    - Attempting to combine ``Evidence[T]`` values with incompatible physical units.
    """


MethodFidelity = Literal["faithful", "approximate", "inspired_by", "rank_ordinal"]

ValidationScope = Literal[
    "unvalidated",
    "synthetic_decoys_only",
    "retrospective_held_out",
    "prospective_wet_lab",
]


@dataclass(frozen=True, slots=True)
class EnergyValue:
    """Units-typed energy value preventing silent conflation of Rosetta REU, kcal/mol, and kJ/mol.

    - Supports exact SI conversion between physical units ``'kcal/mol'`` and ``'kJ/mol'``
      via ``.to('kcal/mol')`` / ``.to('kJ/mol')`` (factor ``4.184``).
    - Explicitly refuses conversion or direct arithmetic/comparison between statistical
      Rosetta Energy Units (``'REU'``) and physical force-field units (``'kcal/mol'`` / ``'kJ/mol'``).
    """

    value: float
    unit: EnergyUnit

    def __post_init__(self) -> None:
        if self.unit not in ("REU", "kcal/mol", "kJ/mol"):
            raise ValueError(
                f"Invalid EnergyUnit {self.unit!r}; expected 'REU', 'kcal/mol', or 'kJ/mol'."
            )
        object.__setattr__(self, "value", float(self.value))

    def to(self, target_unit: EnergyUnit) -> EnergyValue:
        """Convert to ``target_unit`` (exact physical kcal/mol <-> kJ/mol only; REU refuses conversion)."""
        if target_unit == self.unit:
            return self
        if self.unit == "REU" or target_unit == "REU":
            raise UnitMismatchError(
                f"Cannot convert between statistical Rosetta Energy Units ('REU') and physical unit "
                f"{target_unit if self.unit == 'REU' else self.unit!r}. Keep Rosetta REU and "
                "OpenMM physical energies separate."
            )
        if self.unit == "kcal/mol" and target_unit == "kJ/mol":
            return EnergyValue(self.value * KCAL_TO_KJ, "kJ/mol")
        if self.unit == "kJ/mol" and target_unit == "kcal/mol":
            return EnergyValue(self.value / KCAL_TO_KJ, "kcal/mol")
        raise UnitMismatchError(f"Unsupported energy conversion: {self.unit!r} -> {target_unit!r}.")

    def _align_other(self, other: object) -> EnergyValue:
        if not isinstance(other, EnergyValue):
            raise UnitMismatchError(
                f"Cannot combine or compare EnergyValue({self.unit!r}) with untyped {type(other).__name__}; "
                "wrap with EnergyValue(..., unit=...) to make units explicit."
            )
        if other.unit == self.unit:
            return other
        if self.unit != "REU" and other.unit != "REU":
            return other.to(self.unit)
        raise UnitMismatchError(
            f"Incompatible energy units: {self.unit!r} vs {other.unit!r}. "
            "Never compare or add Rosetta REU with OpenMM kcal/mol or kJ/mol."
        )

    def __add__(self, other: object) -> EnergyValue:
        rhs = self._align_other(other)
        return EnergyValue(self.value + rhs.value, self.unit)

    def __sub__(self, other: object) -> EnergyValue:
        rhs = self._align_other(other)
        return EnergyValue(self.value - rhs.value, self.unit)

    def __neg__(self) -> EnergyValue:
        return EnergyValue(-self.value, self.unit)

    def __mul__(self, scalar: float) -> EnergyValue:
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            return EnergyValue(self.value * float(scalar), self.unit)
        return NotImplemented

    def __rmul__(self, scalar: float) -> EnergyValue:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> EnergyValue:
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            return EnergyValue(self.value / float(scalar), self.unit)
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        rhs = self._align_other(other)
        return self.value < rhs.value

    def __le__(self, other: object) -> bool:
        rhs = self._align_other(other)
        return self.value <= rhs.value

    def __gt__(self, other: object) -> bool:
        rhs = self._align_other(other)
        return self.value > rhs.value

    def __ge__(self, other: object) -> bool:
        rhs = self._align_other(other)
        return self.value >= rhs.value

    def to_dict(self) -> dict[str, object]:
        return {"value": round(self.value, 6), "unit": self.unit}

    def __str__(self) -> str:
        return f"{self.value:.3f} {self.unit}"
