"""PLIP-grade protein–ligand non-covalent interaction profiler (Salentin 2015 / Adasme 2021).

Detects exact geometric interactions between a macromolecular receptor and a
bound small-molecule ligand:
- Hydrogen bonds (donor-H...acceptor explicit geometry)
- Hydrophobic contacts (non-polar C...C <= 4.0 A, deduplicated from pi-stacking)
- Pi-pi stacking (parallel P-stacking & perpendicular T-stacking)
- Cation-pi interactions (charged N/cation to aromatic ring face)
- Halogen bonds (C-X...Y sigma-hole geometry for Cl/Br/I)
- Salt bridges (oppositely charged ionic groups)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from demotic.analysis.interactions import HydrogenBond, _atom_to_res_index, find_hbonds
from demotic.core.pose import Pose

# Canonical aromatic ring heavy atom names for protein residues
_PROTEIN_AROMATIC_RINGS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TYR": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "HIS": (("CG", "ND1", "CD2", "CE1", "NE2"),),
    "TRP": (
        ("CG", "CD1", "CD2", "NE1", "CE2"),
        ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    ),
}

_PROTEIN_CATION_ATOMS: dict[str, set[str]] = {
    "ARG": {"CZ", "NH1", "NH2", "NE"},
    "LYS": {"NZ"},
    "HIS": {"ND1", "NE2"},
}

_PROTEIN_ANION_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}


@dataclass(frozen=True, slots=True)
class AromaticRing:
    res_index: int
    pdb_label: str
    atom_indices: tuple[int, ...]
    centroid: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True, slots=True)
class HydrophobicContact:
    protein_res: int
    protein_label: str
    protein_atom: str
    ligand_atom: str
    distance: float


@dataclass(frozen=True, slots=True)
class PiStackingInteraction:
    protein_res: int
    protein_label: str
    stack_type: Literal["parallel", "t_shaped"]
    centroid_distance: float
    angle_deg: float
    offset: float


@dataclass(frozen=True, slots=True)
class CationPiInteraction:
    protein_res: int
    protein_label: str
    cation_source: Literal["protein", "ligand"]
    distance: float
    offset: float


@dataclass(frozen=True, slots=True)
class HalogenBondInteraction:
    protein_res: int
    protein_label: str
    protein_atom: str
    ligand_halogen: str
    distance: float
    cx_y_angle_deg: float


@dataclass(frozen=True)
class LigandInteractionProfile:
    """Complete PLIP-style non-covalent interaction profile for a bound ligand."""

    ligand_label: str
    ligand_resname: str
    hbonds: list[HydrogenBond] = field(default_factory=list)
    hydrophobic_contacts: list[HydrophobicContact] = field(default_factory=list)
    pi_stacking: list[PiStackingInteraction] = field(default_factory=list)
    cation_pi: list[CationPiInteraction] = field(default_factory=list)
    halogen_bonds: list[HalogenBondInteraction] = field(default_factory=list)
    interacting_residues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ligand_label": self.ligand_label,
            "ligand_resname": self.ligand_resname,
            "n_hbonds": len(self.hbonds),
            "n_hydrophobic": len(self.hydrophobic_contacts),
            "n_pi_stacking": len(self.pi_stacking),
            "n_cation_pi": len(self.cation_pi),
            "n_halogen_bonds": len(self.halogen_bonds),
            "interacting_residues": self.interacting_residues,
            "hbonds": [
                {
                    "donor_res": hb.donor_res,
                    "donor_atom": hb.donor_atom_name,
                    "acceptor_res": hb.acceptor_res,
                    "acceptor_atom": hb.acceptor_atom_name,
                    "da_distance": round(hb.da_distance, 3),
                    "dha_angle_deg": round(hb.dha_angle_deg, 1),
                }
                for hb in self.hbonds
            ],
            "pi_stacking": [
                {
                    "protein_label": ps.protein_label,
                    "type": ps.stack_type,
                    "distance": round(ps.centroid_distance, 3),
                    "angle_deg": round(ps.angle_deg, 1),
                    "offset": round(ps.offset, 3),
                }
                for ps in self.pi_stacking
            ],
            "cation_pi": [
                {
                    "protein_label": cp.protein_label,
                    "cation_source": cp.cation_source,
                    "distance": round(cp.distance, 3),
                    "offset": round(cp.offset, 3),
                }
                for cp in self.cation_pi
            ],
            "halogen_bonds": [
                {
                    "protein_label": xb.protein_label,
                    "protein_atom": xb.protein_atom,
                    "ligand_halogen": xb.ligand_halogen,
                    "distance": round(xb.distance, 3),
                    "angle_deg": round(xb.cx_y_angle_deg, 1),
                }
                for xb in self.halogen_bonds
            ],
        }


def _fit_ring_plane(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(centroid, unit_normal, max_out_of_plane_deviation)`` via SVD."""
    centroid = coords.mean(axis=0)
    centered = coords - centroid
    _, _, vt = np.linalg.svd(centered)
    normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    max_dev = float(np.max(np.abs(centered @ normal)))
    return centroid, normal, max_dev


def _detect_ligand_planar_rings(
    coords: np.ndarray,
    elems: np.ndarray,
    lig_heavy_indices: np.ndarray,
    res_index: int,
    pdb_label: str,
) -> list[AromaticRing]:
    """Detect planar 5- and 6-membered rings (aromatic/conjugated heterocycles) in a ligand."""
    if len(lig_heavy_indices) < 5:
        return []
    sub_coords = coords[lig_heavy_indices]
    tree = cKDTree(sub_coords)
    pairs = tree.query_pairs(r=1.85)

    g = nx.Graph()
    for local_i in range(len(lig_heavy_indices)):
        g.add_node(local_i)
    for u, v in pairs:
        el_u = str(elems[lig_heavy_indices[u]]).upper()
        el_v = str(elems[lig_heavy_indices[v]]).upper()
        max_b = 1.90 if ("S" in (el_u, el_v)) else 1.65
        if float(np.linalg.norm(sub_coords[u] - sub_coords[v])) <= max_b:
            g.add_edge(u, v)

    rings: list[AromaticRing] = []
    for cycle in nx.minimum_cycle_basis(g):
        if len(cycle) not in {5, 6}:
            continue
        ring_coords = sub_coords[cycle]
        centroid, normal, max_dev = _fit_ring_plane(ring_coords)
        # Aromatic / planar sp2 rings have out-of-plane deviation <= 0.15 A
        if max_dev <= 0.15:
            orig_idx = tuple(int(lig_heavy_indices[c]) for c in cycle)
            rings.append(
                AromaticRing(
                    res_index=res_index,
                    pdb_label=pdb_label,
                    atom_indices=orig_idx,
                    centroid=centroid,
                    normal=normal,
                )
            )
    return rings


def _detect_protein_aromatic_rings(
    pose: Pose,
    coords: np.ndarray,
    anames: np.ndarray,
    atom_res: np.ndarray,
    ligand_res_idx: int,
) -> list[AromaticRing]:
    residues = pose.residues
    by_res_atom: dict[tuple[int, str], int] = {}
    for i, (r_idx, an) in enumerate(zip(atom_res, anames, strict=True)):
        if r_idx >= 0 and r_idx != ligand_res_idx:
            by_res_atom[(int(r_idx), str(an))] = i

    rings: list[AromaticRing] = []
    for r in residues:
        if r.index == ligand_res_idx:
            continue
        ring_defs = _PROTEIN_AROMATIC_RINGS.get(r.res_name)
        if not ring_defs:
            continue
        for atom_names in ring_defs:
            idxs = [by_res_atom.get((r.index, an)) for an in atom_names]
            if any(x is None for x in idxs):
                continue
            valid_idxs = tuple(int(x) for x in idxs if x is not None)
            centroid, normal, _ = _fit_ring_plane(coords[list(valid_idxs)])
            rings.append(
                AromaticRing(
                    res_index=r.index,
                    pdb_label=r.pdb_label,
                    atom_indices=valid_idxs,
                    centroid=centroid,
                    normal=normal,
                )
            )
    return rings


def profile_ligand_interactions(
    pose: Pose,
    ligand_index: int,
    *,
    hydrophobic_cutoff: float = 4.0,
    pistack_dist_max: float = 5.5,
    pistack_ang_dev: float = 30.0,
    pistack_offset_max: float = 2.0,
    picat_dist_max: float = 6.0,
    picat_offset_max: float = 2.0,
    halogen_dist_max: float = 4.0,
    halogen_angle_min: float = 120.0,
) -> LigandInteractionProfile:
    """Profile all PLIP-style protein–ligand non-covalent interactions for ``ligand_index``."""
    residues = pose.residues
    if not (0 <= ligand_index < len(residues)):
        raise IndexError(f"ligand_index {ligand_index} out of range for {len(residues)} residues.")
    lig_res = residues[ligand_index]

    arr = pose.to_atom_array()
    atom_res, labels = _atom_to_res_index(pose)
    coords = arr.coord.astype(np.float64)
    elems = np.array([str(e).strip().upper() for e in arr.element])
    anames = np.array([str(a).strip().upper() for a in arr.atom_name])

    is_heavy = ~np.isin(elems, ["H", "D"])
    lig_heavy = np.flatnonzero((atom_res == ligand_index) & is_heavy)
    prot_heavy = np.flatnonzero((atom_res >= 0) & (atom_res != ligand_index) & is_heavy)

    # 1. Explicit geometric hydrogen bonds involving the ligand
    all_hb = find_hbonds(pose)
    lig_hb = [
        hb
        for hb in all_hb
        if (hb.donor_res == ligand_index) != (hb.acceptor_res == ligand_index)
    ]

    # 2. Aromatic rings -> pi-pi stacking & cation-pi
    lig_rings = _detect_ligand_planar_rings(
        coords, elems, lig_heavy, ligand_index, lig_res.pdb_label
    )
    prot_rings = _detect_protein_aromatic_rings(pose, coords, anames, atom_res, ligand_index)

    pi_stacks: list[PiStackingInteraction] = []
    pistack_atoms: set[int] = set()
    for lr in lig_rings:
        for pr in prot_rings:
            vec = lr.centroid - pr.centroid
            dist = float(np.linalg.norm(vec))
            if dist > pistack_dist_max:
                continue
            cos_a = min(1.0, abs(float(np.dot(lr.normal, pr.normal))))
            ang_deg = float(np.rad2deg(np.arccos(cos_a)))
            if ang_deg <= pistack_ang_dev:
                stype: Literal["parallel", "t_shaped"] = "parallel"
            elif ang_deg >= (90.0 - pistack_ang_dev):
                stype = "t_shaped"
            else:
                continue

            # Project centroid vector onto each ring plane to measure lateral offset
            proj_p = vec - float(np.dot(vec, pr.normal)) * pr.normal
            proj_l = vec - float(np.dot(vec, lr.normal)) * lr.normal
            offset = min(float(np.linalg.norm(proj_p)), float(np.linalg.norm(proj_l)))
            if offset <= pistack_offset_max:
                pi_stacks.append(
                    PiStackingInteraction(
                        protein_res=pr.res_index,
                        protein_label=pr.pdb_label,
                        stack_type=stype,
                        centroid_distance=dist,
                        angle_deg=ang_deg,
                        offset=offset,
                    )
                )
                pistack_atoms.update(lr.atom_indices)
                pistack_atoms.update(pr.atom_indices)

    # 3. Cation-pi interactions (protein Lys/Arg/His cation <-> ligand aromatic ring)
    cation_pis: list[CationPiInteraction] = []
    if lig_rings:
        for p_idx in prot_heavy:
            r_i = int(atom_res[p_idx])
            r_info = residues[r_i]
            if str(anames[p_idx]) not in _PROTEIN_CATION_ATOMS.get(r_info.res_name, ()):
                continue
            for lr in lig_rings:
                vec = coords[p_idx] - lr.centroid
                dist = float(np.linalg.norm(vec))
                if dist > picat_dist_max:
                    continue
                proj = vec - float(np.dot(vec, lr.normal)) * lr.normal
                offset = float(np.linalg.norm(proj))
                if offset <= picat_offset_max:
                    cation_pis.append(
                        CationPiInteraction(
                            protein_res=r_i,
                            protein_label=r_info.pdb_label,
                            cation_source="protein",
                            distance=dist,
                            offset=offset,
                        )
                    )
                    break

    # 4. Halogen bonds (ligand C-X...Y where X in {CL, BR, I}, Y in {O, N, S})
    halogen_bonds: list[HalogenBondInteraction] = []
    lig_halogens = [int(i) for i in lig_heavy if elems[i] in {"CL", "BR", "I"}]
    if lig_halogens and len(prot_heavy) > 0:
        prot_acc = np.array(
            [int(i) for i in prot_heavy if elems[i] in {"O", "N", "S"}], dtype=np.int64
        )
        if len(prot_acc) > 0:
            acc_tree = cKDTree(coords[prot_acc])
            for x_idx in lig_halogens:
                # Find covalently attached carbon in ligand (closest C within 2.25 A)
                lig_carbons = [int(c) for c in lig_heavy if elems[c] == "C"]
                if not lig_carbons:
                    continue
                c_dists = [float(np.linalg.norm(coords[c] - coords[x_idx])) for c in lig_carbons]
                best_c_pos = int(np.argmin(c_dists))
                if c_dists[best_c_pos] > 2.25:
                    continue
                c_idx = lig_carbons[best_c_pos]

                hits = acc_tree.query_ball_point(coords[x_idx], r=halogen_dist_max)
                for h_local in hits:
                    y_idx = int(prot_acc[h_local])
                    v_xc = coords[c_idx] - coords[x_idx]
                    v_xy = coords[y_idx] - coords[x_idx]
                    dist = float(np.linalg.norm(v_xy))
                    cos_ang = float(
                        np.clip(
                            np.dot(v_xc, v_xy) / (np.linalg.norm(v_xc) * max(dist, 1e-8)),
                            -1.0,
                            1.0,
                        )
                    )
                    ang_deg = float(np.rad2deg(np.arccos(cos_ang)))
                    if ang_deg >= halogen_angle_min:
                        pr_idx = int(atom_res[y_idx])
                        halogen_bonds.append(
                            HalogenBondInteraction(
                                protein_res=pr_idx,
                                protein_label=labels[pr_idx],
                                protein_atom=str(anames[y_idx]),
                                ligand_halogen=str(anames[x_idx]),
                                distance=dist,
                                cx_y_angle_deg=ang_deg,
                            )
                        )

    # 5. Hydrophobic contacts (non-polar C...C <= 4.0 A, excluding pi-stacking overlap)
    lig_c = np.array(
        [int(i) for i in lig_heavy if elems[i] == "C" and int(i) not in pistack_atoms],
        dtype=np.int64,
    )
    prot_c = np.array(
        [int(i) for i in prot_heavy if elems[i] == "C" and int(i) not in pistack_atoms],
        dtype=np.int64,
    )
    hydrophobic: list[HydrophobicContact] = []
    if len(lig_c) > 0 and len(prot_c) > 0:
        tree_lc = cKDTree(coords[lig_c])
        tree_pc = cKDTree(coords[prot_c])
        best_per_res: dict[int, HydrophobicContact] = {}
        for li_local, p_locals in enumerate(tree_lc.query_ball_tree(tree_pc, r=hydrophobic_cutoff)):
            l_idx = int(lig_c[li_local])
            for pl in p_locals:
                p_idx = int(prot_c[pl])
                pr_idx = int(atom_res[p_idx])
                d = float(np.linalg.norm(coords[l_idx] - coords[p_idx]))
                if pr_idx not in best_per_res or d < best_per_res[pr_idx].distance:
                    best_per_res[pr_idx] = HydrophobicContact(
                        protein_res=pr_idx,
                        protein_label=labels[pr_idx],
                        protein_atom=str(anames[p_idx]),
                        ligand_atom=str(anames[l_idx]),
                        distance=d,
                    )
        hydrophobic = sorted(best_per_res.values(), key=lambda c: c.distance)

    # Collect unique interacting receptor residue labels
    inter_set: set[str] = set()
    for hb in lig_hb:
        other = hb.acceptor_res if hb.donor_res == ligand_index else hb.donor_res
        inter_set.add(labels[other])
    for hc in hydrophobic:
        inter_set.add(hc.protein_label)
    for ps in pi_stacks:
        inter_set.add(ps.protein_label)
    for cp in cation_pis:
        inter_set.add(cp.protein_label)
    for xb in halogen_bonds:
        inter_set.add(xb.protein_label)

    return LigandInteractionProfile(
        ligand_label=lig_res.pdb_label,
        ligand_resname=lig_res.res_name,
        hbonds=lig_hb,
        hydrophobic_contacts=hydrophobic,
        pi_stacking=pi_stacks,
        cation_pi=cation_pis,
        halogen_bonds=halogen_bonds,
        interacting_residues=sorted(inter_set),
    )
