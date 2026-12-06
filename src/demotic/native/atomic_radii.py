"""Standard atomic radii tables for Connolly SC, MolProbity clashscore, and SASA.

Sources:
- Lawrence & Colman (1993) / CCP4 ``sc`` / sc-rs (MIT) residue-specific united-atom radii
- Richardson / MolProbity (Word et al. 1999; Williams et al. 2018) all-atom vdW radii
- Chothia / NACCESS heavy-atom SASA radii
"""

from __future__ import annotations

import numpy as np

# Exact CCP4 / Lawrence & Colman (1993) atomic radii table (Angstroms).
# Ordered from most specific (residue, atom_pattern) to generic wildcard ("***", pattern).
CONNOLLY_SC_RADII: tuple[tuple[str, str, float], ...] = (
    ("ALA", "CB", 1.95),
    ("ARG", "NH*", 1.70),
    ("ARG", "CZ", 1.80),
    ("ARG", "NE", 1.65),
    ("ARG", "CD", 1.90),
    ("ARG", "CG", 1.90),
    ("ASN", "ND2", 1.70),
    ("ASN", "OD1", 1.60),
    ("ASN", "CG", 1.80),
    ("ASP", "OD*", 1.60),
    ("ASP", "CG", 1.80),
    ("GLN", "NE2", 1.70),
    ("GLN", "OE1", 1.60),
    ("GLN", "CD", 1.80),
    ("GLN", "CG", 1.90),
    ("GLU", "OE*", 1.60),
    ("GLU", "CD", 1.80),
    ("GLU", "CG", 1.90),
    ("GLY", "CA", 1.90),
    ("HIS", "CD2", 1.90),
    ("HIS", "NE2", 1.65),
    ("HIS", "CE1", 1.90),
    ("HIS", "ND1", 1.65),
    ("HIS", "CG", 1.80),
    ("ILE", "CD1", 1.95),
    ("ILE", "CG1", 1.90),
    ("ILE", "CB", 1.85),
    ("ILE", "CG2", 1.95),
    ("LEU", "CD*", 1.95),
    ("LEU", "CG", 1.85),
    ("LYS", "NZ", 1.75),
    ("LYS", "CE", 1.90),
    ("LYS", "CD", 1.90),
    ("LYS", "CG", 1.90),
    ("MET", "CE", 1.95),
    ("MET", "CG", 1.90),
    ("PHE", "CD*", 1.90),
    ("PHE", "CE*", 1.90),
    ("PHE", "CZ", 1.90),
    ("PHE", "CG", 1.80),
    ("PRO", "CD", 1.90),
    ("PRO", "CG", 1.90),
    ("SER", "OG", 1.70),
    ("THR", "CG2", 1.95),
    ("THR", "OG1", 1.70),
    ("THR", "CB", 1.85),
    ("TRP", "CE2", 1.80),
    ("TRP", "CE3", 1.90),
    ("TRP", "CD1", 1.90),
    ("TRP", "CD2", 1.80),
    ("TRP", "CZ*", 1.90),
    ("TRP", "CH2", 1.90),
    ("TRP", "NE1", 1.65),
    ("TRP", "CG", 1.80),
    ("TYR", "OH", 1.70),
    ("TYR", "CD*", 1.90),
    ("TYR", "CE*", 1.90),
    ("TYR", "CZ", 1.80),
    ("TYR", "CG", 1.80),
    ("VAL", "CG*", 1.95),
    ("VAL", "CB", 1.85),
    # Generic backbone / element fallbacks
    ("***", "H", 0.50),
    ("***", "H*", 0.50),
    ("***", "CA", 1.85),
    ("***", "C", 1.80),
    ("***", "O", 1.60),
    ("***", "N", 1.65),
    ("***", "CB", 1.90),
    ("***", "OT*", 1.60),
    ("***", "OXT", 1.60),
    ("***", "S*", 1.90),
    ("***", "P*", 1.90),
)

ELEMENT_FALLBACK_SC_RADII: dict[str, float] = {
    "C": 1.80,
    "N": 1.65,
    "O": 1.60,
    "S": 1.90,
    "P": 1.90,
    "H": 0.50,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 1.74,
    "FE": 1.40,
    "SE": 1.90,
}

# MolProbity / Probe all-atom van der Waals radii (Word et al. 1999, JMB 285:1711-1733)
MOLPROBITY_VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.40,
    "S": 1.80,
    "P": 1.80,
    "SE": 1.90,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "H_POLAR": 1.00,
    "H_NONPOLAR": 1.17,
}

# Aromatic carbon atoms (slightly larger in MolProbity: 1.75 Å vs 1.65-1.70 Å)
_AROMATIC_CARBONS: set[tuple[str, str]] = {
    ("PHE", "CG"),
    ("PHE", "CD1"),
    ("PHE", "CD2"),
    ("PHE", "CE1"),
    ("PHE", "CE2"),
    ("PHE", "CZ"),
    ("TYR", "CG"),
    ("TYR", "CD1"),
    ("TYR", "CD2"),
    ("TYR", "CE1"),
    ("TYR", "CE2"),
    ("TYR", "CZ"),
    ("TRP", "CG"),
    ("TRP", "CD1"),
    ("TRP", "CD2"),
    ("TRP", "CE2"),
    ("TRP", "CE3"),
    ("TRP", "CZ2"),
    ("TRP", "CZ3"),
    ("TRP", "CH2"),
    ("HIS", "CG"),
    ("HIS", "CD2"),
    ("HIS", "CE1"),
}

# Polar hydrogen names (bonded to N, O, or S)
_POLAR_H_PREFIXES: tuple[str, ...] = (
    "H",
    "HN",
    "H1",
    "H2",
    "H3",
    "HT1",
    "HT2",
    "HT3",
    "HE",
    "HH",
    "HD1",
    "HD2",
    "HE1",
    "HE2",
    "HG",
    "HG1",
    "HZ",
    "HZ1",
    "HZ2",
    "HZ3",
)


def _match_pattern(value: str, pattern: str) -> bool:
    if pattern == "***":
        return True
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return value == pattern


def assign_connolly_sc_radii(
    res_names: np.ndarray,
    atom_names: np.ndarray,
    elements: np.ndarray,
) -> np.ndarray:
    """Assign CCP4 / Lawrence-Colman (1993) atomic radii for Shape Complementarity."""
    n = len(res_names)
    radii = np.empty(n, dtype=np.float64)
    cache: dict[tuple[str, str, str], float] = {}

    for i in range(n):
        res = str(res_names[i]).strip().upper()
        atom = str(atom_names[i]).strip().upper()
        elem = str(elements[i]).strip().upper()
        key = (res, atom, elem)
        r = cache.get(key)
        if r is None:
            for p_res, p_atom, p_rad in CONNOLLY_SC_RADII:
                if _match_pattern(res, p_res) and _match_pattern(atom, p_atom):
                    r = p_rad
                    break
            if r is None:
                r = ELEMENT_FALLBACK_SC_RADII.get(elem, 1.80)
            cache[key] = r
        radii[i] = r
    return radii


def assign_molprobity_radii(
    res_names: np.ndarray,
    atom_names: np.ndarray,
    elements: np.ndarray,
    is_polar_h: np.ndarray | None = None,
) -> np.ndarray:
    """Assign MolProbity/Probe (Word et al. 1999) all-atom vdW radii (vectorized)."""
    n = len(res_names)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    elems = np.asarray(elements)
    anames = np.asarray(atom_names)
    rnames = np.asarray(res_names)

    radii = np.full(n, 1.70, dtype=np.float64)
    for sym, val in MOLPROBITY_VDW_RADII.items():
        if sym in {"H_POLAR", "H_NONPOLAR", "C"}:
            continue
        m = elems == sym
        if np.any(m):
            radii[m] = val

    # Hydrogens
    is_h = (elems == "H") | (elems == "D")
    if np.any(is_h):
        if is_polar_h is not None:
            pol_m = np.asarray(is_polar_h, dtype=bool)
            radii[is_h & pol_m] = MOLPROBITY_VDW_RADII["H_POLAR"]
            radii[is_h & ~pol_m] = MOLPROBITY_VDW_RADII["H_NONPOLAR"]
        else:
            pol_h = is_h & np.isin(
                anames, ["H", "HN", "H1", "H2", "H3", "HG", "HG1", "HH", "HE", "HE1"]
            )
            radii[pol_h] = MOLPROBITY_VDW_RADII["H_POLAR"]
            radii[is_h & ~pol_h] = MOLPROBITY_VDW_RADII["H_NONPOLAR"]

    # Carbons: sp2/aromatic 1.75 A, sp3 aliphatic 1.65 A
    is_c = elems == "C"
    if np.any(is_c):
        radii[is_c] = 1.65
        c_idx = np.flatnonzero(is_c)
        c_an = anames[c_idx]
        c_rn = rnames[c_idx]
        is_arom = c_an == "C"
        # Check aromatic residues only (PHE/TYR/TRP/HIS/ASP/ASN/GLU/GLN/ARG)
        arom_res_mask = np.isin(
            c_rn, ["PHE", "TYR", "TRP", "HIS", "ASP", "ASN", "GLU", "GLN", "ARG"]
        )
        if np.any(arom_res_mask):
            sub_pos = np.flatnonzero(arom_res_mask)
            for p in sub_pos:
                if (str(c_rn[p]), str(c_an[p])) in _AROMATIC_CARBONS:
                    is_arom[p] = True
        radii[c_idx[is_arom]] = 1.75
    return radii
