"""RDKit small-molecule physicochemical descriptors and drug-likeness (QED, Lipinski Ro5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors
from rdkit.Chem import Descriptors as _Descriptors
from rdkit.Chem import Lipinski as _Lipinski

Descriptors: Any = cast(Any, _Descriptors)
Lipinski: Any = cast(Any, _Lipinski)


@dataclass(frozen=True)
class LigandProperties:
    """Medicinal-chemistry physicochemical profile of a small-molecule ligand."""

    canonical_smiles: str
    molecular_weight: float
    clogp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    n_heavy_atoms: int
    n_aromatic_rings: int
    formal_charge: int
    fsp3: float
    qed: float
    lipinski_violations: int
    passes_ro5: bool

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return {
            "canonical_smiles": self.canonical_smiles,
            "molecular_weight": self.molecular_weight,
            "clogp": self.clogp,
            "tpsa": self.tpsa,
            "hbd": self.hbd,
            "hba": self.hba,
            "rotatable_bonds": self.rotatable_bonds,
            "n_heavy_atoms": self.n_heavy_atoms,
            "n_aromatic_rings": self.n_aromatic_rings,
            "formal_charge": self.formal_charge,
            "fsp3": self.fsp3,
            "qed": self.qed,
            "lipinski_violations": self.lipinski_violations,
            "passes_ro5": self.passes_ro5,
        }


def compute_ligand_properties(smiles: str) -> LigandProperties:
    """Compute RDKit physicochemical descriptors, QED (Bickerton et al. 2012), and Lipinski Ro5."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))
    n_heavy = int(mol.GetNumHeavyAtoms())
    n_arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    charge = int(Chem.GetFormalCharge(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_val = float(QED.qed(mol))

    violations = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    return LigandProperties(
        canonical_smiles=Chem.MolToSmiles(mol, canonical=True),
        molecular_weight=mw,
        clogp=clogp,
        tpsa=tpsa,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rot,
        n_heavy_atoms=n_heavy,
        n_aromatic_rings=n_arom,
        formal_charge=charge,
        fsp3=fsp3,
        qed=qed_val,
        lipinski_violations=violations,
        passes_ro5=(violations <= 1),
    )
