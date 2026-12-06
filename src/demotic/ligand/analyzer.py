"""GPU-accelerated Protein–Ligand Interface Analyzer (RosettaGenFF + PLIP + RDKit + Strain + Connolly Sc)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from demotic.analysis.surface import compute_sasa, compute_shape_complementarity
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.ligand.interactions import LigandInteractionProfile, profile_ligand_interactions
from demotic.ligand.properties import LigandProperties, compute_ligand_properties
from demotic.movers.relax import CartesianMinMover
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import ResidueIndexSelector
from demotic.types import EnergyValue


@dataclass(frozen=True)
class LigandInterfaceReport:
    """Comprehensive biophysical & medicinal-chemistry report for a protein–ligand complex."""

    ligand_index: int
    ligand_label: str
    ligand_resname: str
    # Energetics (RosettaGenFF / beta2016 REU)
    dG_cross: float
    dG_separated: float
    ligand_efficiency: float  # -dG_cross / n_heavy_atoms
    ligand_strain_reu: float  # E(bound_geom_in_isolation) - E(free_minimized)
    # Burial & shape fit
    ligand_sasa_free: float
    ligand_sasa_bound: float
    ligand_buried_sasa: float
    ligand_buried_fraction: float
    sc_value: float
    # Interactions & physicochemical properties
    interactions: LigandInteractionProfile
    properties: LigandProperties | None
    dG_terms: dict[str, float] = field(default_factory=dict)
    per_residue_dG: dict[str, float] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    @property
    def dG_cross_energy(self) -> EnergyValue:
        """Units-typed cross-interface RosettaGenFF binding energy (``REU``)."""
        return EnergyValue(self.dG_cross, "REU")

    @property
    def dG_separated_energy(self) -> EnergyValue:
        """Units-typed separated RosettaGenFF binding energy (``REU``)."""
        return EnergyValue(self.dG_separated, "REU")

    @property
    def ligand_strain_energy(self) -> EnergyValue:
        """Units-typed internal ligand conformational strain energy (``REU``)."""
        return EnergyValue(self.ligand_strain_reu, "REU")

    def to_dict(self) -> dict[str, object]:
        return {
            "ligand_index": self.ligand_index,
            "ligand_label": self.ligand_label,
            "ligand_resname": self.ligand_resname,
            "dG_cross": self.dG_cross,
            "dG_separated": self.dG_separated,
            "ligand_efficiency": self.ligand_efficiency,
            "ligand_strain_reu": self.ligand_strain_reu,
            "ligand_sasa_free": self.ligand_sasa_free,
            "ligand_sasa_bound": self.ligand_sasa_bound,
            "ligand_buried_sasa": self.ligand_buried_sasa,
            "ligand_buried_fraction": self.ligand_buried_fraction,
            "sc_value": self.sc_value,
            "dG_terms": self.dG_terms,
            "per_residue_dG": self.per_residue_dG,
            "interactions": self.interactions.to_dict(),
            "properties": self.properties.to_dict() if self.properties else None,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


class LigandInterfaceAnalyzer:
    """Analyzes small-molecule binding energetics, strain, burial, Sc, PLIP interactions, and RDKit properties."""

    def __init__(
        self,
        *,
        ligand_index: int | None = None,
        ligand_resname: str | None = None,
        scorefxn: ScoreFunction | None = None,
        compute_strain: bool = True,
        compute_sc: bool = True,
    ) -> None:
        self.ligand_index = ligand_index
        self.ligand_resname = ligand_resname
        self.scorefxn = scorefxn
        self.compute_strain = compute_strain
        self.compute_sc = compute_sc

    def _resolve_ligand_index(self, pose: Pose) -> int:
        if self.ligand_index is not None:
            return self.ligand_index
        ligs = pose.ligand_residues
        if self.ligand_resname is not None:
            target = self.ligand_resname.strip().upper()
            matches = [r.index for r in ligs if r.res_name.upper() == target]
            if not matches:
                raise ValueError(
                    f"Ligand {self.ligand_resname!r} not found. "
                    f"Detected ligands: {[f'{r.pdb_label}:{r.res_name}' for r in ligs]}"
                )
            return matches[0]
        if not ligs:
            raise ValueError(
                "No small-molecule ligand detected in Pose. Load with Pose.from_file(..., prepare_ligands=True)."
            )
        return ligs[0].index

    def analyze(self, pose: Pose) -> LigandInterfaceReport:
        lig_idx = self._resolve_ligand_index(pose)
        residues = pose.residues
        lig_res = residues[lig_idx]
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)

        # 1. Exact single-pass RosettaGenFF cross-interface & per-residue pocket decomposition
        term_mats = sfxn.residue_pair_energies_by_term(pose)
        rec_indices = np.array([r.index for r in residues if r.index != lig_idx], dtype=np.int64)
        n_res = pose.n_residues
        pair_mat = np.zeros((n_res, n_res), dtype=np.float64)
        dG_terms: dict[str, float] = {}
        for tname, tmat in term_mats.items():
            pair_mat += tmat
            val = float(tmat[rec_indices, lig_idx].sum())
            if abs(val) > 1e-6:
                dG_terms[tname] = val

        per_res_vals = pair_mat[rec_indices, lig_idx]
        dG_cross = float(per_res_vals.sum())
        per_res_dg = {
            residues[int(r_i)].pdb_label: float(e_val)
            for r_i, e_val in zip(rec_indices, per_res_vals, strict=True)
            if abs(e_val) > 0.05
        }
        per_res_dg = dict(sorted(per_res_dg.items(), key=lambda kv: kv[1]))

        # 2. Separated receptor + free ligand pose -> dG_separated & conformational strain energy
        rec_pose = pose.extract_residues(rec_indices.tolist(), no_opt_h=True)
        lig_pose = pose.extract_residues([lig_idx], no_opt_h=True, prepare_ligands=False)

        e_complex = sfxn.score(pose)
        e_rec = sfxn.score(rec_pose)
        e_lig_bound_geom = sfxn.score(lig_pose)

        if self.compute_strain:
            lig_min = CartesianMinMover(sfxn, max_iter=150).apply(lig_pose)
            e_lig_free_min = sfxn.score(lig_min)
            strain = max(0.0, e_lig_bound_geom - e_lig_free_min)
            dG_separated = e_complex - (e_rec + e_lig_free_min)
        else:
            strain = 0.0
            dG_separated = e_complex - (e_rec + e_lig_bound_geom)

        # 3. Buried ligand SASA via FreeSASA (shared SE(3)-canonical frame across bound & free ligand)
        from demotic.core.utils import canonical_se3_frame

        sasa_frame = canonical_se3_frame(pose.heavy_atom_coords())
        sasa_complex = compute_sasa(pose, frame=sasa_frame)
        sasa_lig_free = compute_sasa(lig_pose, frame=sasa_frame)
        lig_sasa_free = float(sasa_lig_free.total)
        lig_sasa_bound = float(sasa_complex.per_residue[lig_idx])
        buried_sasa = max(0.0, lig_sasa_free - lig_sasa_bound)
        buried_frac = (buried_sasa / lig_sasa_free) if lig_sasa_free > 1e-3 else 0.0

        # 4. Exact Connolly Shape Complementarity between pocket & ligand
        if self.compute_sc:
            lig_sel = ResidueIndexSelector([lig_idx])
            sc_res = compute_shape_complementarity(pose, ~lig_sel, lig_sel)
            sc_val = sc_res.sc
        else:
            sc_val = 0.0

        # 5. PLIP non-covalent interactions & RDKit properties
        interactions = profile_ligand_interactions(pose, lig_idx)
        props: LigandProperties | None = None
        try:
            smi_map = pose.ligand_smiles(lig_idx)
            smi = next(iter(smi_map.values()))
            props = compute_ligand_properties(smi)
            n_heavy = max(props.n_heavy_atoms, 1)
        except Exception as exc:
            warnings.warn(
                f"Ligand SMILES/RDKit property extraction failed for {lig_res.pdb_label} ({lig_res.res_name}): "
                f"{exc}; falling back to coordinate heavy-atom count for ligand_efficiency.",
                RuntimeWarning,
                stacklevel=2,
            )
            arr = lig_pose.to_atom_array()
            n_heavy = max(int(np.sum(~np.isin(arr.element, ["H", "D"]))), 1)

        le = -dG_cross / float(n_heavy)

        return LigandInterfaceReport(
            ligand_index=lig_idx,
            ligand_label=lig_res.pdb_label,
            ligand_resname=lig_res.res_name,
            dG_cross=dG_cross,
            dG_separated=dG_separated,
            ligand_efficiency=le,
            ligand_strain_reu=strain,
            ligand_sasa_free=lig_sasa_free,
            ligand_sasa_bound=lig_sasa_bound,
            ligand_buried_sasa=buried_sasa,
            ligand_buried_fraction=buried_frac,
            sc_value=sc_val,
            interactions=interactions,
            properties=props,
            dG_terms=dG_terms,
            per_residue_dG=per_res_dg,
            provenance=capture_provenance(
                pose=pose,
                parameters={
                    "ligand_resname": lig_res.res_name,
                    "compute_strain": self.compute_strain,
                    "compute_sc": self.compute_sc,
                },
            ),
        )
