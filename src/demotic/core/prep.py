"""Native PDBFixer structure preparation (`prepare_structure`) for dirty experimental PDB/mmCIF inputs.

Repairs missing heavy atoms, terminal oxygens, nonstandard residues (e.g. MSE -> MET),
and protonation states at physiological pH before physics scoring or MD, returning both
the clean ``Pose`` and an explicit ``StructurePrepReport`` audit trail.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openmm.app import PDBFile
from pdbfixer import PDBFixer

from demotic.core.pose import Pose
from demotic.types import DeviceLike


@dataclass(frozen=True)
class StructurePrepReport:
    """Audit trail of all structural repairs performed by PDBFixer."""

    pose: Pose
    ph: float
    nonstandard_replaced: dict[str, str] = field(default_factory=dict)
    missing_residues_detected: int = 0
    missing_residues_modeled: bool = False
    missing_heavy_atoms_added: int = 0
    missing_terminals_added: int = 0
    hydrogens_added: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose.name,
            "n_residues": self.pose.n_residues,
            "n_atoms": self.pose.n_atoms,
            "chains": list(self.pose.chains),
            "ph": self.ph,
            "nonstandard_replaced": dict(self.nonstandard_replaced),
            "missing_residues_detected": self.missing_residues_detected,
            "missing_residues_modeled": self.missing_residues_modeled,
            "missing_heavy_atoms_added": self.missing_heavy_atoms_added,
            "missing_terminals_added": self.missing_terminals_added,
            "hydrogens_added": self.hydrogens_added,
        }


def prepare_structure(
    source: str | Path | Pose,
    *,
    chains: Sequence[str] | None = None,
    ph: float = 7.4,
    replace_nonstandard: bool = True,
    remove_heterogens: bool = True,
    keep_water: bool = False,
    add_missing_heavy_atoms: bool = True,
    add_missing_residues: bool = False,
    add_hydrogens: bool = True,
    device: DeviceLike = "auto",
    name: str | None = None,
) -> StructurePrepReport:
    """Repair missing heavy atoms, nonstandard residues, and protonation states via PDBFixer.

    Parameters
    ----------
    source:
        Path to a PDB/mmCIF file or an existing ``Pose``.
    add_missing_residues:
        Defaults to ``False`` so missing terminal/loop regions are NOT silently hallucinated;
        missing side-chain/backbone heavy atoms on present residues ARE repaired when
        ``add_missing_heavy_atoms=True``.
    """
    if isinstance(source, Pose):
        fixer = PDBFixer(pdbfile=io.StringIO(source.to_pdb_string()))
        default_name = source.name
    else:
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Structure file not found: {p}")
        fixer = PDBFixer(filename=str(p))
        default_name = p.stem

    if chains is not None:
        keep_set = {str(c).strip() for c in chains}
        present = [ch.id for ch in fixer.topology.chains()]
        missing_ch = sorted(keep_set - set(present))
        if missing_ch:
            raise ValueError(
                f"Requested chain(s) {missing_ch} not found in structure (present: {present})."
            )
        to_remove = [i for i, ch in enumerate(fixer.topology.chains()) if ch.id not in keep_set]
        if to_remove:
            fixer.removeChains(to_remove)

    nonstd_map: dict[str, str] = {}
    if replace_nonstandard:
        fixer.findNonstandardResidues()
        for res, repl in fixer.nonstandardResidues:
            nonstd_map[f"{res.chain.id}:{res.id}:{res.name}"] = str(repl)
        if fixer.nonstandardResidues:
            fixer.replaceNonstandardResidues()

    if keep_water:
        raise ValueError(
            "keep_water=True is not supported by tmol Pose construction (tmol canonical blocks exclude HOH). "
            "Use keep_water=False for Pose construction or analyze crystallographic waters via demotic.analysis.solvation."
        )

    if remove_heterogens:
        fixer.removeHeterogens(keepWater=False)

    fixer.findMissingResidues()
    n_missing_res = sum(len(v) for v in fixer.missingResidues.values())
    if not add_missing_residues:
        fixer.missingResidues = {}

    n_heavy_added = 0
    n_term_added = 0
    did_model_missing = False
    if add_missing_heavy_atoms or (add_missing_residues and n_missing_res > 0):
        fixer.findMissingAtoms()
        if not add_missing_heavy_atoms:
            fixer.missingAtoms = {}
            fixer.missingTerminals = {}
        n_heavy_added = sum(len(v) for v in fixer.missingAtoms.values())
        n_term_added = sum(len(v) for v in fixer.missingTerminals.values())
        if n_heavy_added > 0 or n_term_added > 0 or (add_missing_residues and n_missing_res > 0):
            fixer.addMissingAtoms()
            did_model_missing = bool(add_missing_residues and n_missing_res > 0)

    if add_hydrogens:
        fixer.addMissingHydrogens(ph)

    buf = io.StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buf, keepIds=True)
    # Preserve PDBFixer's pH-specific protonation when add_hydrogens=True, and do NOT silently
    # re-add hydrogens via tmol optH when add_hydrogens=False.
    pose = Pose.from_pdb_string(
        buf.getvalue(),
        device=device,
        remove_waters=True,
        remove_heterogens=remove_heterogens,
        no_opt_h=True,
        name=name or default_name,
    )
    return StructurePrepReport(
        pose=pose,
        ph=ph,
        nonstandard_replaced=nonstd_map,
        missing_residues_detected=n_missing_res,
        missing_residues_modeled=did_model_missing,
        missing_heavy_atoms_added=n_heavy_added,
        missing_terminals_added=n_term_added,
        hydrogens_added=add_hydrogens,
    )
