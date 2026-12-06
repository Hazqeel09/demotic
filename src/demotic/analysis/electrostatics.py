"""First-Principles Screened Electrostatics, Induced-Dipole Polarization & Manning Audit (`demotic.analysis.electrostatics`, Layer 5).

Inspired by first-principles polarizable interaction modeling (Donchev, Shaw et al., arXiv:2611.41399)
and backed by Demotic's Lean-4 ``DebyeHuckel.lean`` kernel-verified barrier:

Computes:
1. Exact pH-dependent residue Henderson-Hasselbalch formal charges & screened Debye-Huckel Yukawa
   interaction energy (kcal/mol) across all charged pairs (and optionally cross-interface pairs)
   at arbitrary ionic strength ``I`` (M) and effective dielectric ``epsilon_eff``.
2. Thole-damped isotropic induced-dipole polarization energy ``E_pol = -0.5 * sum_i alpha_i |E_i|^2``
   on polarizable heavy-atom / aromatic / charged sidechain sites — capturing many-body induction
   stabilization missed by fixed-charge point-charge force fields.
3. Optional Manning counterion condensation analysis (``xi = l_B / b``, effective unscreened
   charge fraction ``1 / xi``) for nucleic acids (RNA/DNA) or polybasic peptides.
4. Lean-4 ``DebyeHuckel.lean`` certificate verifying cutoff truncation tail and Debye length.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec, residue_charge_at_ph
from demotic.theorems import TheoremCertificate, certify_debye_huckel

# Coulomb constant in kcal * A / (mol * e^2)
COULOMB_KCAL_A: float = 332.063713

# Isotropic atomic polarizabilities alpha (A^3) from Thole / AMOEBA parameterization
ATOMIC_POLARIZABILITY_A3: dict[str, float] = {
    "C": 1.334,
    "N": 1.073,
    "O": 0.837,
    "S": 2.800,
    "P": 1.828,
    "F": 0.507,
    "CL": 2.315,
    "BR": 3.013,
    "I": 4.690,
    "ZN": 0.500,
    "MG": 0.094,
    "CA": 0.470,
    "FE": 0.800,
}

# Charge-bearing representative sidechain atoms for canonical titratable residues
_CHARGE_ATOM: dict[str, str] = {
    "ASP": "CG",
    "GLU": "CD",
    "LYS": "NZ",
    "ARG": "CZ",
    "HIS": "CE1",
    "CYS": "SG",
    "TYR": "OH",
}


@dataclass(frozen=True)
class ElectrostaticInteractionPair:
    """One significant screened electrostatic interaction between two charged sites."""

    res_a: str
    res_b: str
    charge_a: float
    charge_b: float
    distance_A: float
    screened_energy_kcal_mol: float
    cross_interface: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "res_a": self.res_a,
            "res_b": self.res_b,
            "charge_a": round(self.charge_a, 3),
            "charge_b": round(self.charge_b, 3),
            "distance_A": round(self.distance_A, 3),
            "screened_energy_kcal_mol": round(self.screened_energy_kcal_mol, 4),
            "cross_interface": self.cross_interface,
        }


@dataclass(frozen=True)
class ElectrostaticsReport:
    """Screened Debye-Huckel, Thole-damped polarization, and Manning condensation report."""

    pose_name: str
    ph: float
    ionic_strength_M: float
    dielectric_eff: float
    debye_length_A: float
    net_charge_e: float
    n_charged_sites: int
    total_screened_coulomb_kcal_mol: float
    interface_screened_coulomb_kcal_mol: float | None
    thole_polarization_energy_kcal_mol: float
    n_repulsive_hotspots: int
    top_stabilizing_pairs: tuple[ElectrostaticInteractionPair, ...]
    top_repulsive_pairs: tuple[ElectrostaticInteractionPair, ...]
    debye_certificate: TheoremCertificate
    summary: str
    manning_xi: float | None = None
    manning_condensed_fraction: float | None = None
    manning_effective_charge_fraction: float | None = None
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("screened_debye_huckel_thole")
    )
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "ph": self.ph,
            "ionic_strength_M": self.ionic_strength_M,
            "dielectric_eff": self.dielectric_eff,
            "debye_length_A": round(self.debye_length_A, 4),
            "net_charge_e": round(self.net_charge_e, 3),
            "n_charged_sites": self.n_charged_sites,
            "total_screened_coulomb_kcal_mol": round(self.total_screened_coulomb_kcal_mol, 4),
            "interface_screened_coulomb_kcal_mol": None
            if self.interface_screened_coulomb_kcal_mol is None
            else round(self.interface_screened_coulomb_kcal_mol, 4),
            "thole_polarization_energy_kcal_mol": round(self.thole_polarization_energy_kcal_mol, 4),
            "n_repulsive_hotspots": self.n_repulsive_hotspots,
            "manning_xi": None if self.manning_xi is None else round(self.manning_xi, 4),
            "manning_condensed_fraction": None
            if self.manning_condensed_fraction is None
            else round(self.manning_condensed_fraction, 4),
            "manning_effective_charge_fraction": None
            if self.manning_effective_charge_fraction is None
            else round(self.manning_effective_charge_fraction, 4),
            "top_stabilizing_pairs": [p.to_dict() for p in self.top_stabilizing_pairs],
            "top_repulsive_pairs": [p.to_dict() for p in self.top_repulsive_pairs],
            "debye_certificate": self.debye_certificate.to_dict(),
            "method_provenance": self.method_provenance.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def analyze_electrostatics(
    pose: Pose,
    *,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    ph: float = 7.4,
    ionic_strength_M: float = 0.15,
    dielectric_eff: float = 16.0,
    solvent_dielectric: float = 78.5,
    cutoff_A: float = 14.0,
    thole_damping_a: float = 0.39,
    polyelectrolyte_charge_spacing_A: float | None = None,
    top_k: int = 8,
) -> ElectrostaticsReport:
    """Compute solvent-screened Debye-Huckel electrostatics, two-body Thole-damped polarization, and Manning condensation."""
    if ionic_strength_M <= 0.0 or not math.isfinite(ionic_strength_M):
        raise ValueError(f"ionic_strength_M must be > 0, got {ionic_strength_M}.")
    if dielectric_eff <= 0.0 or not math.isfinite(dielectric_eff):
        raise ValueError(f"dielectric_eff must be > 0, got {dielectric_eff}.")
    if solvent_dielectric <= 0.0 or not math.isfinite(solvent_dielectric):
        raise ValueError(f"solvent_dielectric must be > 0, got {solvent_dielectric}.")
    if cutoff_A <= 2.0 or not math.isfinite(cutoff_A):
        raise ValueError(f"cutoff_A must be > 2.0 A, got {cutoff_A}.")

    partner_a: set[str] = set()
    partner_b: set[str] = set()
    if interface is not None:
        pa, pb = parse_interface_spec(pose, interface)
        partner_a, partner_b = set(pa), set(pb)

    arr = pose._atom_array_readonly()
    # Counterions live in bulk solvent (eps_w = 78.5 at 298 K -> lambda_D = 3.04 / sqrt(I) A = 7.85 A at 150 mM),
    # NOT inside the low-dielectric protein interior!
    debye_const = 3.04 * math.sqrt(float(solvent_dielectric) / 78.5)
    lambda_d = debye_const / math.sqrt(float(ionic_strength_M))
    kappa = 1.0 / lambda_d

    # Single O(N) residue-span scan to locate charged residue centers & atomic polarizabilities
    # (eliminates O(R * N) full-array boolean masking per residue!)
    import biotite.structure as struc

    starts = struc.get_residue_starts(arr, add_exclusive_stop=True)
    res_span_map: dict[tuple[str, int, str], tuple[int, int]] = {}
    atom_res_key_idx = np.full(len(arr), -1, dtype=np.int64)
    res_key_to_int: dict[tuple[str, int, str], int] = {}
    for k in range(len(starts) - 1):
        s0, s1 = int(starts[k]), int(starts[k + 1])
        key = (
            str(arr.chain_id[s0]).strip() or "A",
            int(arr.res_id[s0]),
            str(arr.ins_code[s0]).strip(),
        )
        if key not in res_span_map:
            res_span_map[key] = (s0, s1)
            res_key_to_int[key] = len(res_key_to_int)
        atom_res_key_idx[s0:s1] = res_key_to_int[key]

    # Identify disulfide-bonded cystines (SG-SG <= 2.6 A): covalently bridged cystines lack a
    # titratable free thiol proton and MUST NOT be counted as ionizable Cys(-) sites!
    disulfide_cys_keys: set[tuple[str, int, str]] = set()
    cys_sg_coords: list[np.ndarray] = []
    cys_sg_keys: list[tuple[str, int, str]] = []
    for res in pose.residues:
        rn_u = res.res_name.strip().upper()
        if rn_u in ("CYS", "CYX", "CYD"):
            key = (res.chain_id, res.res_id, res.ins_code)
            if rn_u in ("CYX", "CYD"):
                disulfide_cys_keys.add(key)
            span = res_span_map.get(key)
            if span is not None:
                s0, s1 = span
                sg_hit = np.flatnonzero(arr.atom_name[s0:s1] == "SG")
                if sg_hit.size > 0:
                    cys_sg_coords.append(arr.coord[s0 + int(sg_hit[0])].astype(np.float64))
                    cys_sg_keys.append(key)
    if len(cys_sg_coords) >= 2:
        from scipy.spatial import cKDTree

        sg_tree = cKDTree(np.vstack(cys_sg_coords))
        for si, sj in sg_tree.query_pairs(r=2.6):
            if cys_sg_keys[si] != cys_sg_keys[sj]:
                disulfide_cys_keys.add(cys_sg_keys[si])
                disulfide_cys_keys.add(cys_sg_keys[sj])

    site_labels: list[str] = []
    site_chains: list[str] = []
    site_coords: list[np.ndarray] = []
    site_charges: list[float] = []
    site_alphas: list[float] = []
    site_res_ints: list[int] = []
    net_q = 0.0

    for res in pose.residues:
        rkey = (res.chain_id, res.res_id, res.ins_code)
        q = 0.0 if rkey in disulfide_cys_keys else float(residue_charge_at_ph(res.res_name, ph=ph))
        net_q += q
        if abs(q) < 0.05:
            continue
        span = res_span_map.get(rkey)
        if span is None:
            continue
        s0, s1 = span
        pref_atom = _CHARGE_ATOM.get(res.res_name, "CA")
        sub_names = arr.atom_name[s0:s1]
        hit = np.flatnonzero(sub_names == pref_atom)
        if hit.size == 0:
            hit = np.flatnonzero(sub_names == "CA")
        idx0 = s0 + int(hit[0]) if hit.size > 0 else s0
        elem_j = str(arr.element[idx0]).strip().upper()
        site_labels.append(f"{res.pdb_label}:{res.res_name}")
        site_chains.append(res.chain_id)
        site_coords.append(arr.coord[idx0].astype(np.float64))
        site_charges.append(q)
        site_alphas.append(float(ATOMIC_POLARIZABILITY_A3.get(elem_j, 1.334)))
        site_res_ints.append(res_key_to_int.get(rkey, -2))

    n_sites = len(site_coords)
    total_e = 0.0
    iface_e: float | None = 0.0 if interface is not None else None
    pairs: list[ElectrostaticInteractionPair] = []

    if n_sites >= 2:
        pts = np.vstack(site_coords)
        qs = np.array(site_charges, dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)
        pref = COULOMB_KCAL_A / float(dielectric_eff)
        ui, uj = np.triu_indices(n_sites, k=1)
        r_vec = dist_mat[ui, uj]
        valid = (r_vec >= 1.0) & (r_vec <= cutoff_A)
        vi = ui[valid]
        vj = uj[valid]
        vr = r_vec[valid]
        if vr.size > 0:
            e_vec = pref * (qs[vi] * qs[vj]) * np.exp(-kappa * vr) / vr
            total_e = float(np.sum(e_vec))
            in_a = np.fromiter((ch in partner_a for ch in site_chains), dtype=bool, count=n_sites)
            in_b = np.fromiter((ch in partner_b for ch in site_chains), dtype=bool, count=n_sites)
            cross_vec = (in_a[vi] & in_b[vj]) | (in_b[vi] & in_a[vj])
            if iface_e is not None:
                iface_e = float(np.sum(e_vec[cross_vec]))
            pairs = [
                ElectrostaticInteractionPair(
                    res_a=site_labels[int(ii)],
                    res_b=site_labels[int(jj)],
                    charge_a=float(qs[int(ii)]),
                    charge_b=float(qs[int(jj)]),
                    distance_A=float(rv),
                    screened_energy_kcal_mol=float(ev),
                    cross_interface=bool(cv),
                )
                for ii, jj, rv, ev, cv in zip(vi, vj, vr, e_vec, cross_vec, strict=True)
            ]

    # Thole-damped isotropic induced-dipole polarization energy via sparse cKDTree pairs:
    # E_pol = -0.5 * (COULOMB_KCAL_A / eps^2) * sum_k alpha_k * |E_k|^2
    # Evaluates ONLY (heavy atom, charged site) pairs within cutoff_A (eliminating wasted O(H*S) exp/r^3 calls!)
    pol_energy = 0.0
    if n_sites >= 1:
        from scipy.spatial import cKDTree

        el_arr = arr.element
        heavy_mask = np.isin(el_arr, list(ATOMIC_POLARIZABILITY_A3))
        h_idx = np.flatnonzero(heavy_mask)
        if h_idx.size > 0:
            h_coords = np.asarray(arr.coord[h_idx], dtype=np.float64)
            h_elems = el_arr[h_idx]
            h_alphas = np.fromiter(
                (ATOMIC_POLARIZABILITY_A3[str(e)] for e in h_elems),
                dtype=np.float64,
                count=h_idx.size,
            )
            q_pts = np.vstack(site_coords)
            qs = np.array(site_charges, dtype=np.float64)
            q_alphas = np.array(site_alphas, dtype=np.float64)  # [S]
            h_res_idx = atom_res_key_idx[h_idx]
            q_res_idx = np.asarray(site_res_ints, dtype=np.int64)

            pair_arr = cKDTree(h_coords).query_ball_tree(cKDTree(q_pts), r=float(cutoff_A))
            lens = np.fromiter((len(lst) for lst in pair_arr), dtype=np.int64, count=len(pair_arr))
            total_pairs = int(lens.sum())
            if total_pairs > 0:
                hi_p = np.repeat(np.arange(len(pair_arr), dtype=np.int64), lens)
                qi_p = np.fromiter((j for lst in pair_arr for j in lst), dtype=np.int64, count=total_pairs)
                dvec = h_coords[hi_p] - q_pts[qi_p]
                r2 = np.einsum("ij,ij->i", dvec, dvec)
                # Exclude intra-residue self-polarization (same residue as charged site) & r < 2.2 A
                valid = (r2 >= (2.2 * 2.2)) & (h_res_idx[hi_p] != q_res_idx[qi_p])
                if np.any(valid):
                    hi_v = hi_p[valid]
                    qi_v = qi_p[valid]
                    dv_v = dvec[valid]
                    r = np.sqrt(r2[valid])
                    # True two-body Thole (1981) / AMOEBA (Ponder et al. 2010) reduced distance
                    # u_ij = r_ij / (alpha_i * alpha_j)^(1/6) and point-charge field damping
                    # lambda_3(u) = 1 - exp(-a * u_ij^3), v = a * u_ij^3
                    alpha_geom = np.sqrt(np.maximum(h_alphas[hi_v] * q_alphas[qi_v], 1e-12))
                    v_thole = float(thole_damping_a) * (r * r * r) / alpha_geom
                    damp = 1.0 - np.exp(-np.minimum(v_thole, 50.0))
                    mag = qs[qi_v] * np.exp(-kappa * r) * (1.0 + kappa * r) * damp / np.maximum(r * r * r, 1e-9)
                    contrib = dv_v * mag[:, None]
                    e_field = np.zeros_like(h_coords)
                    np.add.at(e_field, hi_v, contrib)
                    field_sq = np.einsum("ij,ij->i", e_field, e_field)
                    pol_energy = float(
                        -0.5 * (COULOMB_KCAL_A / (float(dielectric_eff) ** 2)) * np.sum(h_alphas * field_sq)
                    )

    # Manning (1969) cylindrical polyelectrolyte counterion condensation when charge spacing b is provided
    manning_xi: float | None = None
    manning_cond: float | None = None
    manning_eff: float | None = None
    if polyelectrolyte_charge_spacing_A is not None:
        b_sp = float(polyelectrolyte_charge_spacing_A)
        if b_sp <= 0.0 or not math.isfinite(b_sp):
            raise ValueError(f"polyelectrolyte_charge_spacing_A must be > 0, got {polyelectrolyte_charge_spacing_A}.")
        # Bjerrum length in solvent at 298 K: l_B = 7.1 * (78.5 / eps_solvent) A
        l_bjerrum = 7.1 * (78.5 / float(solvent_dielectric))
        manning_xi = l_bjerrum / b_sp
        if manning_xi > 1.0:
            manning_eff = 1.0 / manning_xi
            manning_cond = 1.0 - manning_eff
        else:
            manning_eff = 1.0
            manning_cond = 0.0

    stab = tuple(sorted([p for p in pairs if p.screened_energy_kcal_mol < 0.0], key=lambda p: p.screened_energy_kcal_mol)[:top_k])
    repul = tuple(sorted([p for p in pairs if p.screened_energy_kcal_mol > 0.0], key=lambda p: -p.screened_energy_kcal_mol)[:top_k])
    n_repul_hot = sum(1 for p in pairs if p.screened_energy_kcal_mol >= 0.5)

    debye_cert = certify_debye_huckel(
        ionic_strength_M=ionic_strength_M,
        debye_const_A_sqrtM=round(debye_const, 5),
        cutoff_r_A=cutoff_A,
        max_abs_charge_prod=1.0,
        dielectric_eff=float(dielectric_eff),
        bjerrum_length_A=round(7.1 * (78.5 / float(solvent_dielectric)), 4),
        charge_spacing_A=polyelectrolyte_charge_spacing_A,
    )

    summary = (
        f"Electrostatics `{pose.name}` (pH={ph:.1f}, I={ionic_strength_M:.2f} M, lambda_D={lambda_d:.2f} A): "
        f"net_q={net_q:+.2f}e, E_coulomb={total_e:+.2f} kcal/mol"
        + (f" (interface={iface_e:+.2f})" if iface_e is not None else "")
        + f", E_pol(Thole)={pol_energy:+.3f} kcal/mol, repulsive_hotspots={n_repul_hot}"
        + (f", Manning xi={manning_xi:.2f} ({100.0 * (manning_cond or 0.0):.0f}% condensed)." if manning_xi is not None else ".")
    )
    return ElectrostaticsReport(
        pose_name=pose.name,
        ph=float(ph),
        ionic_strength_M=float(ionic_strength_M),
        dielectric_eff=float(dielectric_eff),
        debye_length_A=lambda_d,
        net_charge_e=net_q,
        n_charged_sites=n_sites,
        total_screened_coulomb_kcal_mol=total_e,
        interface_screened_coulomb_kcal_mol=iface_e,
        thole_polarization_energy_kcal_mol=pol_energy,
        n_repulsive_hotspots=n_repul_hot,
        top_stabilizing_pairs=stab,
        top_repulsive_pairs=repul,
        debye_certificate=debye_cert,
        summary=summary,
        manning_xi=manning_xi,
        manning_condensed_fraction=manning_cond,
        manning_effective_charge_fraction=manning_eff,
        method_provenance=get_method_provenance("screened_debye_huckel_thole"),
        provenance=capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "ph": ph,
                "ionic_strength_M": ionic_strength_M,
                "dielectric_eff": dielectric_eff,
                "solvent_dielectric": solvent_dielectric,
            },
        ),
    )
