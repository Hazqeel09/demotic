"""Composable ResidueSelector DSL with Pythonic boolean set algebra.

Replaces Rosetta's verbose C++ / XML ``ResidueSelector`` hierarchy with clean
composable Python objects supporting ``&`` (AND), ``|`` (OR), ``~`` (NOT), and
``-`` (difference).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

import biotite.structure as struc
import freesasa
import numpy as np
from scipy.spatial import cKDTree

from demotic.core.pose import Pose
from demotic.types import AA1_TO_AA3, AA3_TO_AA1


def _heavy_coords_by_residue(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(heavy_coords [M, 3], atom_to_res_idx [M])`` for all heavy atoms in ``pose``."""
    arr = pose.to_atom_array()
    residues = pose.residues
    res_lookup: dict[tuple[str, int, str], int] = {
        (r.chain_id, r.res_id, r.ins_code): r.index for r in residues
    }
    is_heavy = ~np.isin(arr.element, ["H", "D"])
    heavy = arr[is_heavy]

    coords_list: list[np.ndarray] = []
    res_idx_list: list[int] = []
    for ch, rnum, ic, xyz in zip(
        heavy.chain_id, heavy.res_id, heavy.ins_code, heavy.coord, strict=True
    ):
        key = (str(ch).strip() or "A", int(rnum), str(ic).strip())
        idx = res_lookup.get(key)
        if idx is not None:
            coords_list.append(xyz)
            res_idx_list.append(idx)

    if not coords_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(coords_list, dtype=np.float64), np.asarray(res_idx_list, dtype=np.int64)


def _pdb_atom_name(atom_name: str) -> str:
    """Format an atom name to 4-char PDB column alignment expected by FreeSASA classifier."""
    s = atom_name.strip()
    if len(s) >= 4:
        return s[:4]
    return f" {s:<3s}"


def _residue_sasa(pose: Pose, probe_radius: float = 1.4) -> np.ndarray:
    """Compute per-residue total SASA (A^2) via FreeSASA Lee-Richards."""
    freesasa.setVerbosity(freesasa.nowarnings)
    arr = pose.to_atom_array()
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    residues = pose.residues
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}

    struct = freesasa.Structure()
    atom_res_idx: list[int] = []
    for ch, rnum, ic, rname, aname, xyz in zip(
        heavy.chain_id,
        heavy.res_id,
        heavy.ins_code,
        heavy.res_name,
        heavy.atom_name,
        heavy.coord,
        strict=True,
    ):
        ch_s = str(ch).strip() or "A"
        ic_s = str(ic).strip()
        key = (ch_s, int(rnum), ic_s)
        idx = res_lookup.get(key)
        if idx is None:
            continue
        struct.addAtom(
            _pdb_atom_name(str(aname)),
            str(rname).strip(),
            f"{int(rnum)}{ic_s}",
            ch_s[0],
            float(xyz[0]),
            float(xyz[1]),
            float(xyz[2]),
        )
        atom_res_idx.append(idx)

    params = freesasa.Parameters()
    params.setProbeRadius(float(probe_radius))
    result = freesasa.calc(struct, params)
    sasa = np.zeros(pose.n_residues, dtype=np.float64)
    for atom_i, res_i in enumerate(atom_res_idx):
        sasa[res_i] += float(result.atomArea(atom_i))
    return sasa


class ResidueSelector(ABC):
    """Abstract base class for selecting residue subsets on a ``Pose``."""

    @abstractmethod
    def apply(self, pose: Pose) -> np.ndarray:
        """Return boolean mask of shape ``(pose.n_residues,)``."""

    def __call__(self, pose: Pose) -> np.ndarray:
        return self.apply(pose)

    def indices(self, pose: Pose) -> list[int]:
        return np.flatnonzero(self.apply(pose)).tolist()

    def count(self, pose: Pose) -> int:
        return int(self.apply(pose).sum())

    def __and__(self, other: ResidueSelector) -> ResidueSelector:
        return AndSelector(self, other)

    def __or__(self, other: ResidueSelector) -> ResidueSelector:
        return OrSelector(self, other)

    def __invert__(self) -> ResidueSelector:
        return NotSelector(self)

    def __sub__(self, other: ResidueSelector) -> ResidueSelector:
        return AndSelector(self, NotSelector(other))


class AllSelector(ResidueSelector):
    """Selects every residue in the Pose."""

    def apply(self, pose: Pose) -> np.ndarray:
        return np.ones(pose.n_residues, dtype=bool)


class NoneSelector(ResidueSelector):
    """Selects no residues."""

    def apply(self, pose: Pose) -> np.ndarray:
        return np.zeros(pose.n_residues, dtype=bool)


class AndSelector(ResidueSelector):
    def __init__(self, left: ResidueSelector, right: ResidueSelector) -> None:
        self.left = left
        self.right = right

    def apply(self, pose: Pose) -> np.ndarray:
        return self.left.apply(pose) & self.right.apply(pose)


class OrSelector(ResidueSelector):
    def __init__(self, left: ResidueSelector, right: ResidueSelector) -> None:
        self.left = left
        self.right = right

    def apply(self, pose: Pose) -> np.ndarray:
        return self.left.apply(pose) | self.right.apply(pose)


class NotSelector(ResidueSelector):
    def __init__(self, inner: ResidueSelector) -> None:
        self.inner = inner

    def apply(self, pose: Pose) -> np.ndarray:
        return ~self.inner.apply(pose)


class ChainSelector(ResidueSelector):
    """Selects all residues belonging to one or more chain IDs."""

    def __init__(self, chains: str | Sequence[str], *, strict: bool = True) -> None:
        self.chains = [chains] if isinstance(chains, str) else list(chains)
        if not self.chains:
            raise ValueError("ChainSelector requires at least one chain ID.")
        self.strict = strict

    def apply(self, pose: Pose) -> np.ndarray:
        if self.strict:
            return pose.chain_mask(self.chains)
        target = set(self.chains)
        return np.array([r.chain_id in target for r in pose.residues], dtype=bool)


class ResidueIndexSelector(ResidueSelector):
    """Selects residues by 0-based Pose indices or PDB labels (e.g. ``'A:42'``, ``'E:184A'``)."""

    def __init__(self, items: Iterable[int | str]) -> None:
        self.items = list(items)

    @staticmethod
    def _parse_pdb_label(label: str) -> tuple[str, int, str]:
        if ":" not in label:
            raise ValueError(
                f"Invalid PDB residue label {label!r}; expected 'CHAIN:RESNUM[INSCODE]' (e.g. 'A:42')."
            )
        chain, rest = label.split(":", 1)
        chain = chain.strip()
        rest = rest.strip()
        # Separate optional trailing insertion code letter(s)
        i = 0
        if rest and rest[0] in "+-":
            i = 1
        while i < len(rest) and rest[i].isdigit():
            i += 1
        if i == 0 or (i == 1 and rest[0] in "+-"):
            raise ValueError(f"Invalid residue number in label {label!r}.")
        return chain, int(rest[:i]), rest[i:].strip()

    def apply(self, pose: Pose) -> np.ndarray:
        mask = np.zeros(pose.n_residues, dtype=bool)
        for item in self.items:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0:
                    idx += pose.n_residues
                if not (0 <= idx < pose.n_residues):
                    raise IndexError(
                        f"Residue index {item} out of bounds for pose with {pose.n_residues} residues."
                    )
                mask[idx] = True
            elif isinstance(item, str):
                ch, rnum, ic = self._parse_pdb_label(item)
                mask[pose.residue_index(ch, rnum, ic)] = True
            else:
                raise TypeError(f"Unsupported residue specifier type: {type(item).__name__}")
        return mask


class ResidueNameSelector(ResidueSelector):
    """Selects residues by 1-letter or 3-letter amino acid code(s)."""

    def __init__(self, names: str | Sequence[str]) -> None:
        tokens = [t.strip().upper() for t in names.split(",")] if isinstance(names, str) else [
            str(t).strip().upper() for t in names
        ]
        resolved: set[str] = set()
        for tok in tokens:
            if not tok:
                continue
            if len(tok) == 1 and tok in AA1_TO_AA3:
                resolved.add(AA1_TO_AA3[tok])
            elif tok in AA3_TO_AA1:
                resolved.add(tok)
            else:
                raise ValueError(f"Unknown amino acid identifier {tok!r}.")
        if not resolved:
            raise ValueError("ResidueNameSelector requires at least one valid residue name.")
        self.res_names = frozenset(resolved)

    def apply(self, pose: Pose) -> np.ndarray:
        return np.array([r.res_name in self.res_names for r in pose.residues], dtype=bool)


class InterfaceSelector(ResidueSelector):
    """Selects residues across two interacting partners within a heavy-atom distance cutoff."""

    def __init__(
        self,
        partner_a: str | Sequence[str] | ResidueSelector,
        partner_b: str | Sequence[str] | ResidueSelector,
        *,
        cutoff: float = 8.0,
        side: str = "both",
    ) -> None:
        if cutoff <= 0.0:
            raise ValueError(f"Interface cutoff must be > 0, got {cutoff}.")
        if side not in {"both", "a", "b"}:
            raise ValueError(f"side must be 'both', 'a', or 'b', got {side!r}.")
        self.sel_a = (
            partner_a if isinstance(partner_a, ResidueSelector) else ChainSelector(partner_a)
        )
        self.sel_b = (
            partner_b if isinstance(partner_b, ResidueSelector) else ChainSelector(partner_b)
        )
        self.cutoff = float(cutoff)
        self.side = side

    def apply(self, pose: Pose) -> np.ndarray:
        mask_a = self.sel_a.apply(pose)
        mask_b = self.sel_b.apply(pose)
        if np.any(mask_a & mask_b):
            raise ValueError("InterfaceSelector partner_a and partner_b must be disjoint.")

        coords, atom_res = _heavy_coords_by_residue(pose)
        a_atoms = mask_a[atom_res]
        b_atoms = mask_b[atom_res]

        out = np.zeros(pose.n_residues, dtype=bool)
        if not np.any(a_atoms) or not np.any(b_atoms):
            return out

        tree_a = cKDTree(coords[a_atoms])
        tree_b = cKDTree(coords[b_atoms])
        pairs = tree_a.query_ball_tree(tree_b, r=self.cutoff)

        res_a = atom_res[a_atoms]
        res_b = atom_res[b_atoms]
        for idx_a, nbrs_b in enumerate(pairs):
            if nbrs_b:
                if self.side in {"both", "a"}:
                    out[res_a[idx_a]] = True
                if self.side in {"both", "b"}:
                    out[res_b[nbrs_b]] = True
        return out


class NeighborhoodSelector(ResidueSelector):
    """Selects all residues with any heavy atom within ``radius`` A of ``focus``."""

    def __init__(
        self,
        focus: ResidueSelector,
        *,
        radius: float = 8.0,
        include_focus: bool = True,
    ) -> None:
        if radius <= 0.0:
            raise ValueError(f"radius must be > 0, got {radius}.")
        self.focus = focus
        self.radius = float(radius)
        self.include_focus = include_focus

    def apply(self, pose: Pose) -> np.ndarray:
        focus_mask = self.focus.apply(pose)
        out = np.zeros(pose.n_residues, dtype=bool)
        if not np.any(focus_mask):
            return out

        coords, atom_res = _heavy_coords_by_residue(pose)
        focus_atoms = focus_mask[atom_res]
        if not np.any(focus_atoms):
            return out

        tree_focus = cKDTree(coords[focus_atoms])
        tree_all = cKDTree(coords)
        hits = tree_focus.query_ball_tree(tree_all, r=self.radius)
        for nbrs in hits:
            if nbrs:
                out[atom_res[nbrs]] = True
        if not self.include_focus:
            out &= ~focus_mask
        return out


class BuriedSelector(ResidueSelector):
    """Selects buried residues with FreeSASA total SASA <= ``sasa_cutoff`` (A^2)."""

    def __init__(self, sasa_cutoff: float = 20.0, *, probe_radius: float = 1.4) -> None:
        self.sasa_cutoff = float(sasa_cutoff)
        self.probe_radius = float(probe_radius)

    def apply(self, pose: Pose) -> np.ndarray:
        return _residue_sasa(pose, probe_radius=self.probe_radius) <= self.sasa_cutoff


class SurfaceSelector(ResidueSelector):
    """Selects solvent-exposed residues with FreeSASA total SASA > ``sasa_cutoff`` (A^2)."""

    def __init__(self, sasa_cutoff: float = 20.0, *, probe_radius: float = 1.4) -> None:
        self.sasa_cutoff = float(sasa_cutoff)
        self.probe_radius = float(probe_radius)

    def apply(self, pose: Pose) -> np.ndarray:
        return _residue_sasa(pose, probe_radius=self.probe_radius) > self.sasa_cutoff


class SecondaryStructureSelector(ResidueSelector):
    """Selects residues by secondary structure class: ``'H'`` (helix), ``'E'`` (sheet), ``'C'`` (coil)."""

    def __init__(self, ss_types: str | Sequence[str]) -> None:
        chars = set(ss_types.upper()) if isinstance(ss_types, str) else {
            str(s).upper() for s in ss_types
        }
        # Map Biotite P-SEA codes ('a', 'b', 'c') <-> DSSP-like ('H', 'E', 'C')
        valid = {"H", "E", "C"}
        bad = chars - valid
        if bad:
            raise ValueError(f"Invalid secondary structure code(s) {sorted(bad)}; expected H/E/C.")
        self.ss_types = frozenset(chars)

    def apply(self, pose: Pose) -> np.ndarray:
        arr = pose.to_atom_array()
        # Biotite 2.0 returns integer codes (0=coil, 1=alpha-helix, 2=beta-sheet, -1=none);
        # Biotite 1.x returned ('a', 'b', 'c'). Support both cleanly.
        sse_raw = struc.annotate_sse(arr)
        code_map: dict[object, str] = {
            1: "H",
            2: "E",
            0: "C",
            -1: "C",
            "a": "H",
            "b": "E",
            "c": "C",
            "": "C",
        }
        sse = np.array([code_map.get(x.item() if hasattr(x, "item") else x, "C") for x in sse_raw])
        if len(sse) != pose.n_residues:
            out = np.zeros(pose.n_residues, dtype=bool)
            poly_idx = [r.index for r in pose.residues if r.is_polymer]
            for i, code in zip(poly_idx[: len(sse)], sse, strict=False):
                out[i] = code in self.ss_types
            return out
        return np.array([c in self.ss_types for c in sse], dtype=bool)


class EpitopeSelector(ResidueSelector):
    """Selects target epitope residues specified by PDB labels (e.g. ``'C:45'`` or ``'C:45-52'``).

    Optionally expands the selection to include neighboring target residues within ``patch_radius``
    Angstroms (useful for defining epitope neighborhoods or excluding non-epitope contacts).
    """

    def __init__(
        self,
        residues: Sequence[str],
        *,
        patch_radius: float = 0.0,
        same_chain_only: bool = True,
    ) -> None:
        if not residues:
            raise ValueError("EpitopeSelector requires at least one residue label (e.g. 'C:45').")
        if patch_radius < 0.0:
            raise ValueError(f"patch_radius must be >= 0, got {patch_radius}.")
        self.residues = tuple(str(r).strip() for r in residues)
        self.patch_radius = float(patch_radius)
        self.same_chain_only = bool(same_chain_only)

    def _seed_mask(self, pose: Pose) -> tuple[np.ndarray, set[str]]:
        out = np.zeros(pose.n_residues, dtype=bool)
        seed_chains: set[str] = set()
        # Support exact PDB labels ('C:45', 'C:45A') and integer ranges ('C:45-52')
        exact_labels: set[str] = set()
        ranges: list[tuple[str, int, int]] = []
        for spec in self.residues:
            if ":" not in spec:
                raise ValueError(
                    f"Epitope residue specifier {spec!r} must include chain prefix, e.g. 'C:45' or 'C:45-52'."
                )
            ch, rest = spec.split(":", 1)
            ch = ch.strip()
            rest = rest.strip()
            seed_chains.add(ch)
            if "-" in rest and not rest.startswith("-"):
                a_s, b_s = rest.split("-", 1)
                ranges.append((ch, int(a_s), int(b_s)))
            else:
                exact_labels.add(f"{ch}:{rest}")

        for r in pose.residues:
            if r.pdb_label in exact_labels:
                out[r.index] = True
                continue
            for ch, lo, hi in ranges:
                if r.chain_id == ch and lo <= r.res_id <= hi:
                    out[r.index] = True
                    break
        return out, seed_chains

    def apply(self, pose: Pose) -> np.ndarray:
        seed_mask, seed_chains = self._seed_mask(pose)
        if self.patch_radius <= 0.0 or not np.any(seed_mask):
            return seed_mask
        coords, atom_res = _heavy_coords_by_residue(pose)
        seed_atoms = seed_mask[atom_res]
        if not np.any(seed_atoms):
            return seed_mask
        tree_seed = cKDTree(coords[seed_atoms])
        tree_all = cKDTree(coords)
        hits = tree_seed.query_ball_tree(tree_all, r=self.patch_radius)
        out = seed_mask.copy()
        for nbrs in hits:
            if nbrs:
                out[atom_res[nbrs]] = True
        if self.same_chain_only:
            chain_mask = np.array([r.chain_id in seed_chains for r in pose.residues], dtype=bool)
            out &= chain_mask
        return out
