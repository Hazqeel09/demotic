"""Composable residue selector algebra (&, |, ~, -) for Demotic."""

from .selectors import (
    AllSelector,
    AndSelector,
    BuriedSelector,
    ChainSelector,
    EpitopeSelector,
    InterfaceSelector,
    NeighborhoodSelector,
    NoneSelector,
    NotSelector,
    OrSelector,
    ResidueIndexSelector,
    ResidueNameSelector,
    ResidueSelector,
    SecondaryStructureSelector,
    SurfaceSelector,
)

__all__ = [
    "AllSelector",
    "AndSelector",
    "BuriedSelector",
    "ChainSelector",
    "EpitopeSelector",
    "InterfaceSelector",
    "NeighborhoodSelector",
    "NoneSelector",
    "NotSelector",
    "OrSelector",
    "ResidueIndexSelector",
    "ResidueNameSelector",
    "ResidueSelector",
    "SecondaryStructureSelector",
    "SurfaceSelector",
]
