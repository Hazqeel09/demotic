"""Native tmol 1.0 metal-coordination and nucleic-acid torsion physics (MS-23).

Exposes ``tmol 1.0``'s differentiable ``MetalCoordinationEnergyTerm``,
``NaTorsionEnergyTerm`` (``na_torsion`` + ``na_torsion_well``), and
``gen_torsions`` directly on Demotic ``Pose`` objects with per-ion coordination
geometry, per-nucleotide sugar-pucker/glycosidic strain, and PyTorch coordinate
gradient norms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.scoring.score_function import ScoreFunction

_METAL_ELEMENTS: frozenset[str] = frozenset(
    {"ZN", "MG", "CA", "FE", "MN", "CU", "CO", "NI", "NA", "K", "CD", "HG"}
)
_DONOR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S"})
_PURINE_RES: frozenset[str] = frozenset({"A", "G", "DA", "DG", "ADE", "GUA"})
_PYRIMIDINE_RES: frozenset[str] = frozenset({"C", "U", "T", "DC", "DT", "DU", "CYT", "URA", "THY"})
_NA_RESIDUES: frozenset[str] = _PURINE_RES | _PYRIMIDINE_RES


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed dihedral angle in degrees in ``[-180, 180]``."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 < 1e-8:
        return float("nan")
    b1 = b1 / norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(math.degrees(math.atan2(y, x)))


@dataclass(frozen=True)
class MetalSiteEnergy:
    """Per-metal-ion ``tmol`` coordination energy, donor shell geometry, and force norm."""

    residue_label: str
    res_name: str
    chain_id: str
    element: str
    coordination_energy_reu: float
    n_coordinating_donors: int
    donor_residues: tuple[str, ...]
    mean_donor_distance_A: float | None
    max_donor_distance_A: float | None
    grad_norm_reu_per_A: float | None


@dataclass(frozen=True)
class NucleicAcidResidueStrain:
    """Per-nucleotide ``tmol`` NA torsion strain, sugar pucker, glycosidic state, and force norm."""

    residue_label: str
    res_name: str
    chain_id: str
    na_torsion_reu: float
    na_torsion_well_reu: float
    total_na_reu: float
    sugar_pucker_delta_deg: float | None
    pucker_state: str
    glycosidic_chi_deg: float | None
    glycosidic_state: str
    grad_norm_reu_per_A: float | None


@dataclass(frozen=True)
class MetalNAPhysicsReport(DemoticReport):
    """Unified multi-modal ``beta2016`` metal-coordination and nucleic-acid torsion report."""

    pose_name: str
    device: str
    n_metal_ions: int
    n_nucleotides: int
    total_metal_coordination_reu: float
    total_na_torsion_reu: float
    total_na_torsion_well_reu: float
    total_gen_torsions_reu: float
    cuda_noise_floor_reu: float
    metal_sites: tuple[MetalSiteEnergy, ...]
    nucleic_acid_strains: tuple[NucleicAcidResidueStrain, ...]
    metal_grad_rms: float | None
    na_grad_rms: float | None
    provenance: ProvenanceStamp | None = None
    summary: str = ""


def _per_residue_term_totals(mat: np.ndarray | None, n_res: int) -> np.ndarray:
    if mat is None or mat.shape != (n_res, n_res):
        return np.zeros(n_res, dtype=np.float64)
    diag = np.diag(mat)
    off = mat.sum(axis=1) - diag
    return diag + 0.5 * off


def analyze_metal_and_na_physics(
    pose: Pose,
    *,
    scorefxn: ScoreFunction | None = None,
    compute_gradients: bool = True,
    donor_cutoff_A: float = 2.8,
) -> MetalNAPhysicsReport:
    """Evaluate native ``tmol 1.0`` metal-coordination and nucleic-acid torsion physics on ``pose``."""
    if (
        isinstance(donor_cutoff_A, bool)
        or not math.isfinite(float(donor_cutoff_A))
        or float(donor_cutoff_A) <= 0.0
    ):
        raise ValueError(f"donor_cutoff_A must be a finite positive float, got {donor_cutoff_A!r}.")

    sfxn = scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
    bd = sfxn.score_breakdown(pose)
    term_mats = sfxn.residue_pair_energies_by_term(pose)

    n_res = pose.n_residues
    metal_res_e = _per_residue_term_totals(term_mats.get("metal_coordination"), n_res)
    na_tor_res_e = _per_residue_term_totals(term_mats.get("na_torsion"), n_res)
    na_well_res_e = _per_residue_term_totals(term_mats.get("na_torsion_well"), n_res)

    grad_np: np.ndarray | None = None
    if compute_gradients:
        _, grad_t = sfxn.score_and_grad(pose)
        grad_np = grad_t.detach().cpu().numpy().astype(np.float64)

    arr = pose._atom_array_readonly()
    coords = pose.coords_numpy()
    residues = pose.residues

    # Pre-index atom indices per residue
    res_atom_indices: list[list[int]] = [[] for _ in range(n_res)]
    key_to_idx: dict[tuple[str, int, str], int] = {
        (r.chain_id, r.res_id, r.ins_code): r.index for r in residues
    }
    for ai in range(len(arr)):
        rk = (str(arr.chain_id[ai]), int(arr.res_id[ai]), str(arr.ins_code[ai]))
        ridx = key_to_idx.get(rk)
        if ridx is not None:
            res_atom_indices[ridx].append(ai)

    # Identify donor atoms across pose for metal coordination shell readout
    donor_indices = [
        ai for ai in range(len(arr)) if str(arr.element[ai]).strip().upper() in _DONOR_ELEMENTS
    ]
    donor_coords = coords[donor_indices] if donor_indices else np.zeros((0, 3), dtype=np.float64)

    metal_sites: list[MetalSiteEnergy] = []
    na_strains: list[NucleicAcidResidueStrain] = []
    metal_grad_norms: list[float] = []
    na_grad_norms: list[float] = []

    cutoff = float(donor_cutoff_A)
    for r in residues:
        a_idxs = res_atom_indices[r.index]
        if not a_idxs:
            continue
        rname_clean = r.res_name.strip().upper()
        base_rname = rname_clean.split("_", 1)[0]
        elems = [str(arr.element[ai]).strip().upper() for ai in a_idxs]

        # 1. Metal ion check (single-atom ion or tmol metal block like CA_irregular, ZN_tetrahedral)
        metal_atom_idxs = [
            ai for ai, el in zip(a_idxs, elems, strict=True) if el in _METAL_ELEMENTS
        ]
        if metal_atom_idxs and len(a_idxs) <= 4 and base_rname in _METAL_ELEMENTS:
            m_ai = metal_atom_idxs[0]
            m_el = str(arr.element[m_ai]).strip().upper()
            m_coord = coords[m_ai]
            donor_res_labels: list[str] = []
            donor_dists: list[float] = []
            if len(donor_indices) > 0:
                dists = np.linalg.norm(donor_coords - m_coord[None, :], axis=-1)
                near = np.flatnonzero((dists > 1e-4) & (dists <= cutoff))
                seen_donors: set[str] = set()
                for ni in near:
                    d_ai = donor_indices[int(ni)]
                    d_rk = (str(arr.chain_id[d_ai]), int(arr.res_id[d_ai]), str(arr.ins_code[d_ai]))
                    d_ridx = key_to_idx.get(d_rk)
                    if d_ridx == r.index:
                        continue
                    d_label = (
                        f"{residues[d_ridx].pdb_label}:{arr.atom_name[d_ai]}"
                        if d_ridx is not None
                        else f"{arr.chain_id[d_ai]}:{arr.res_id[d_ai]}:{arr.atom_name[d_ai]}"
                    )
                    if d_label not in seen_donors:
                        seen_donors.add(d_label)
                        donor_res_labels.append(d_label)
                        donor_dists.append(float(dists[int(ni)]))
            gnorm: float | None = None
            if grad_np is not None:
                gnorm = float(np.linalg.norm(grad_np[m_ai]))
                metal_grad_norms.append(gnorm)
            metal_sites.append(
                MetalSiteEnergy(
                    residue_label=r.pdb_label,
                    res_name=r.res_name,
                    chain_id=r.chain_id,
                    element=m_el,
                    coordination_energy_reu=float(metal_res_e[r.index]),
                    n_coordinating_donors=len(donor_dists),
                    donor_residues=tuple(donor_res_labels),
                    mean_donor_distance_A=float(np.mean(donor_dists)) if donor_dists else None,
                    max_donor_distance_A=float(np.max(donor_dists)) if donor_dists else None,
                    grad_norm_reu_per_A=gnorm,
                )
            )
            continue

        # 2. Nucleic-acid residue check
        if base_rname in _NA_RESIDUES:
            atom_map = {str(arr.atom_name[ai]).strip(): coords[ai] for ai in a_idxs}
            delta_deg: float | None = None
            pucker_state = "unknown"
            if all(k in atom_map for k in ("C5'", "C4'", "C3'", "O3'")):
                d_val = _dihedral_deg(
                    atom_map["C5'"], atom_map["C4'"], atom_map["C3'"], atom_map["O3'"]
                )
                if math.isfinite(d_val):
                    delta_deg = d_val
                    if 65.0 <= d_val <= 105.0:
                        pucker_state = "C3'-endo"
                    elif 125.0 <= d_val <= 165.0:
                        pucker_state = "C2'-endo"
                    else:
                        pucker_state = "other"

            chi_deg: float | None = None
            chi_state = "unknown"
            if base_rname in _PURINE_RES and all(k in atom_map for k in ("O4'", "C1'", "N9", "C4")):
                c_val = _dihedral_deg(
                    atom_map["O4'"], atom_map["C1'"], atom_map["N9"], atom_map["C4"]
                )
                if math.isfinite(c_val):
                    chi_deg = c_val
            elif base_rname in _PYRIMIDINE_RES and all(
                k in atom_map for k in ("O4'", "C1'", "N1", "C2")
            ):
                c_val = _dihedral_deg(
                    atom_map["O4'"], atom_map["C1'"], atom_map["N1"], atom_map["C2"]
                )
                if math.isfinite(c_val):
                    chi_deg = c_val
            if chi_deg is not None:
                # Standard IUPAC syn (-90..+90) vs anti (|chi| > 90)
                chi_state = "syn" if abs(chi_deg) <= 90.0 else "anti"

            na_gnorm: float | None = None
            if grad_np is not None:
                na_gnorm = float(np.sqrt(np.mean(np.sum(grad_np[a_idxs] ** 2, axis=-1))))
                na_grad_norms.append(na_gnorm)
            nt_e = float(na_tor_res_e[r.index])
            nw_e = float(na_well_res_e[r.index])
            na_strains.append(
                NucleicAcidResidueStrain(
                    residue_label=r.pdb_label,
                    res_name=r.res_name,
                    chain_id=r.chain_id,
                    na_torsion_reu=nt_e,
                    na_torsion_well_reu=nw_e,
                    total_na_reu=nt_e + nw_e,
                    sugar_pucker_delta_deg=delta_deg,
                    pucker_state=pucker_state,
                    glycosidic_chi_deg=chi_deg,
                    glycosidic_state=chi_state,
                    grad_norm_reu_per_A=na_gnorm,
                )
            )

    tot_metal = float(bd.terms.get("metal_coordination", 0.0))
    tot_na = float(bd.terms.get("na_torsion", 0.0))
    tot_na_well = float(bd.terms.get("na_torsion_well", 0.0))
    tot_gen = float(bd.terms.get("gen_torsions", 0.0))
    floor = sfxn.noise_floor_reu(pose)

    metal_rms = float(np.sqrt(np.mean(np.square(metal_grad_norms)))) if metal_grad_norms else None
    na_rms = float(np.sqrt(np.mean(np.square(na_grad_norms)))) if na_grad_norms else None

    prov = capture_provenance(
        pose=pose,
        parameters={"compute_gradients": compute_gradients, "donor_cutoff_A": cutoff},
    )
    summary = (
        f"Metal/NA Physics `{pose.name}` ({pose.device}): "
        f"metals={len(metal_sites)} (E_metal={tot_metal:.3f} REU), "
        f"nucleotides={len(na_strains)} (E_na={tot_na + tot_na_well:.3f} REU), "
        f"E_gen_torsions={tot_gen:.3f} REU."
    )
    return MetalNAPhysicsReport(
        pose_name=pose.name,
        device=str(pose.device),
        n_metal_ions=len(metal_sites),
        n_nucleotides=len(na_strains),
        total_metal_coordination_reu=tot_metal,
        total_na_torsion_reu=tot_na,
        total_na_torsion_well_reu=tot_na_well,
        total_gen_torsions_reu=tot_gen,
        cuda_noise_floor_reu=floor,
        metal_sites=tuple(metal_sites),
        nucleic_acid_strains=tuple(na_strains),
        metal_grad_rms=metal_rms,
        na_grad_rms=na_rms,
        provenance=prov,
        summary=summary,
    )


__all__ = [
    "MetalNAPhysicsReport",
    "MetalSiteEnergy",
    "NucleicAcidResidueStrain",
    "analyze_metal_and_na_physics",
]
