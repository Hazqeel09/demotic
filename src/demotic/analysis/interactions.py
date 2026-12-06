"""Non-covalent interaction analysis: H-bonds, Buried Unsatisfied Polar Atoms (BUNS), salt bridges, disulfides."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from demotic.analysis.surface import compute_sasa
from demotic.core.pose import Pose
from demotic.selectors.selectors import ChainSelector, InterfaceSelector

# Charged side-chain heavy atoms for ionic salt-bridge detection (Barlow & Thornton 1983).
# Note: neutral His (pKa ~ 6.0) is excluded by default at physiological pH 7.4 unless explicitly
# doubly protonated (HIP/HSP or both ND1-HD1 & NE2-HE2 present) or ``include_his=True``.
_POSITIVE_ATOMS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "LYS": {"NZ"},
    "HIP": {"ND1", "NE2"},
    "HSP": {"ND1", "NE2"},
}
_HIS_POSITIVE_ATOMS: set[str] = {"ND1", "NE2"}
_NEGATIVE_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}
_POLAR_ELEMENTS = {"N", "O", "S"}
# Chemically non-acceptor protein nitrogen atoms:
# - Backbone amide N (delocalized lone pair), Lys NZ (NH3+), Arg guanidinium (NE/NH1/NH2), Trp indole NE1
_NON_ACCEPTOR_NITROGENS = {"N", "NZ", "NE", "NH1", "NH2", "NE1"}


@dataclass(frozen=True, slots=True)
class HydrogenBond:
    """Explicit geometric hydrogen bond D-H...A."""

    donor_res: int
    donor_atom_idx: int
    donor_atom_name: str
    h_atom_idx: int
    acceptor_res: int
    acceptor_atom_idx: int
    acceptor_atom_name: str
    da_distance: float
    ha_distance: float
    dha_angle_deg: float


@dataclass(frozen=True, slots=True)
class SaltBridge:
    """Ionic salt bridge between oppositely charged side-chain groups."""

    res_pos: int
    atom_pos: str
    res_neg: int
    atom_neg: str
    distance: float


@dataclass(frozen=True, slots=True)
class DisulfideBond:
    """Covalent Cys-SG to Cys-SG disulfide bridge."""

    res_i: int
    res_j: int
    distance: float


@dataclass(frozen=True)
class BuriedUnsatResult:
    """Buried Unsatisfied Polar Atoms (BUNS) analysis."""

    n_buried_polar: int
    n_unsat: int
    unsat_atoms: list[tuple[int, str, str, float]]  # (res_idx, pdb_label, atom_name, sasa)


def _atom_to_res_index(pose: Pose) -> tuple[np.ndarray, list[str]]:
    arr = pose.to_atom_array()
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    atom_res = np.full(len(arr), -1, dtype=np.int64)
    for i, (ch, rnum, ic) in enumerate(zip(arr.chain_id, arr.res_id, arr.ins_code, strict=True)):
        atom_res[i] = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()), -1)
    labels = [r.pdb_label for r in pose.residues]
    return atom_res, labels


def find_hbonds(
    pose: Pose,
    *,
    max_da_distance: float = 3.5,
    max_ha_distance: float = 2.5,
    min_dha_angle_deg: float = 120.0,
) -> list[HydrogenBond]:
    """Detect all geometric hydrogen bonds (Baker & Hubbard 1984 / Rosetta criteria).

    Requires explicit hydrogens (automatically present in all Demotic ``Pose`` objects).
    """
    arr = pose.to_atom_array()
    atom_res, _ = _atom_to_res_index(pose)
    coords = arr.coord.astype(np.float64)
    elems = np.array([str(e).strip().upper() for e in arr.element])
    anames = np.array([str(a).strip().upper() for a in arr.atom_name])
    rnames = np.array([str(r).strip().upper() for r in arr.res_name])

    is_h = np.isin(elems, ["H", "D"])
    is_polar = np.isin(elems, list(_POLAR_ELEMENTS))
    h_indices = np.flatnonzero(is_h)
    polar_indices = np.flatnonzero(is_polar)

    if len(h_indices) == 0 or len(polar_indices) == 0:
        return []

    # Map each hydrogen to its covalently bonded heavy polar donor (within 1.25 A, same residue)
    polar_tree = cKDTree(coords[polar_indices])

    donors: list[tuple[int, int]] = []  # (donor_atom_idx, h_atom_idx)
    n_bonded_h = np.zeros(len(arr), dtype=np.int32)
    d_dists, d_pos = polar_tree.query(coords[h_indices], k=1, distance_upper_bound=1.25)
    for hi_local, (dist, p_local) in enumerate(zip(d_dists, d_pos, strict=True)):
        if not np.isfinite(dist) or p_local >= len(polar_indices):
            continue
        h_idx = int(h_indices[hi_local])
        d_idx = int(polar_indices[p_local])
        if atom_res[h_idx] == atom_res[d_idx] and atom_res[d_idx] >= 0:
            donors.append((d_idx, h_idx))
            n_bonded_h[d_idx] += 1

    if not donors:
        return []

    # Chemically valid H-bond acceptor mask: excludes non-acceptor protein nitrogens
    # (backbone N, Lys NZ, Arg NE/NH1/NH2, Trp NE1, Asn ND2, Gln NE2, and protonated His ND1/NE2).
    is_acc_polar = np.ones(len(polar_indices), dtype=bool)
    for p_local, a_idx in enumerate(polar_indices):
        if elems[a_idx] == "N":
            an = str(anames[a_idx])
            rn = str(rnames[a_idx])
            if (
                an in _NON_ACCEPTOR_NITROGENS
                or (rn in {"ASN", "GLN"} and an in {"ND2", "NE2"})
                or (rn in {"HIS", "HID", "HIE", "HIP", "HSP"} and an in {"ND1", "NE2"} and n_bonded_h[a_idx] > 0)
            ):
                is_acc_polar[p_local] = False
    acc_indices = polar_indices[is_acc_polar]
    if len(acc_indices) == 0:
        return []

    donor_h_coords = np.array([coords[h_idx] for _, h_idx in donors], dtype=np.float64)
    dh_tree = cKDTree(donor_h_coords)
    acc_tree = cKDTree(coords[acc_indices])
    cand_lists = dh_tree.query_ball_tree(acc_tree, r=max_ha_distance)

    hbonds: list[HydrogenBond] = []
    cos_min = np.cos(np.deg2rad(min_dha_angle_deg))

    for dh_i, acc_locals in enumerate(cand_lists):
        if not acc_locals:
            continue
        d_idx, h_idx = donors[dh_i]
        d_res = int(atom_res[d_idx])
        c_d = coords[d_idx]
        c_h = coords[h_idx]
        v_hd = c_d - c_h
        norm_hd = float(np.linalg.norm(v_hd))
        if norm_hd < 1e-8:
            continue

        for p_local in acc_locals:
            a_idx = int(acc_indices[p_local])
            if a_idx == d_idx:
                continue
            a_res = int(atom_res[a_idx])
            if a_res < 0 or a_res == d_res:
                continue
            c_a = coords[a_idx]
            da_dist = float(np.linalg.norm(c_a - c_d))
            if da_dist > max_da_distance:
                continue
            v_ha = c_a - c_h
            ha_dist = float(np.linalg.norm(v_ha))
            if ha_dist > max_ha_distance or ha_dist < 1e-8:
                continue

            cos_ang = float(np.dot(v_hd, v_ha) / (norm_hd * ha_dist))
            cos_ang = float(np.clip(cos_ang, -1.0, 1.0))
            # Note: D-H...A angle >= 120 deg <=> cos(angle) <= cos(120 deg) = -0.5
            if cos_ang <= cos_min:
                ang_deg = float(np.rad2deg(np.arccos(cos_ang)))
                hbonds.append(
                    HydrogenBond(
                        donor_res=d_res,
                        donor_atom_idx=d_idx,
                        donor_atom_name=str(anames[d_idx]),
                        h_atom_idx=h_idx,
                        acceptor_res=a_res,
                        acceptor_atom_idx=a_idx,
                        acceptor_atom_name=str(anames[a_idx]),
                        da_distance=da_dist,
                        ha_distance=ha_dist,
                        dha_angle_deg=ang_deg,
                    )
                )

    return hbonds


def find_salt_bridges(
    pose: Pose,
    *,
    cutoff: float = 4.0,
    include_his: bool = False,
) -> list[SaltBridge]:
    """Detect oppositely charged side-chain salt bridges within ``cutoff`` A.

    Always includes Arg/Lys/Asp/Glu and explicitly doubly-protonated His (HIP/HSP or HIS
    residues with both ``HD1`` and ``HE2`` protons). Neutral histidine (pKa ~ 6.0) is excluded
    at physiological pH unless ``include_his=True``.
    """
    arr = pose.to_atom_array()
    atom_res, _ = _atom_to_res_index(pose)

    # Detect HIS residues that explicitly carry both HD1 and HE2 protons (positively charged)
    his_protons_by_res: dict[int, set[str]] = {}
    for i, (rname, aname) in enumerate(zip(arr.res_name, arr.atom_name, strict=True)):
        if atom_res[i] < 0:
            continue
        rn = str(rname).strip().upper()
        an = str(aname).strip().upper()
        if rn == "HIS" and an in {"HD1", "HE2"}:
            his_protons_by_res.setdefault(int(atom_res[i]), set()).add(an)
    protonated_his_res = {r for r, hs in his_protons_by_res.items() if len(hs) == 2}

    pos_idx: list[int] = []
    neg_idx: list[int] = []
    for i, (rname, aname) in enumerate(zip(arr.res_name, arr.atom_name, strict=True)):
        r_idx = int(atom_res[i])
        if r_idx < 0:
            continue
        rn = str(rname).strip().upper()
        an = str(aname).strip().upper()
        if an in _POSITIVE_ATOMS.get(rn, ()) or (
            rn == "HIS"
            and an in _HIS_POSITIVE_ATOMS
            and (include_his or r_idx in protonated_his_res)
        ):
            pos_idx.append(i)
        elif an in _NEGATIVE_ATOMS.get(rn, ()):
            neg_idx.append(i)

    if not pos_idx or not neg_idx:
        return []

    coords = arr.coord.astype(np.float64)
    p_coords = coords[pos_idx]
    n_coords = coords[neg_idx]
    tree_p = cKDTree(p_coords)
    tree_n = cKDTree(n_coords)
    hits = tree_p.query_ball_tree(tree_n, r=cutoff)

    best_by_pair: dict[tuple[int, int], SaltBridge] = {}
    for pi, nbrs in enumerate(hits):
        for ni in nbrs:
            ai = pos_idx[pi]
            aj = neg_idx[ni]
            rp = int(atom_res[ai])
            rn = int(atom_res[aj])
            if rp == rn:
                continue
            dist = float(np.linalg.norm(coords[ai] - coords[aj]))
            key = (rp, rn)
            if key not in best_by_pair or dist < best_by_pair[key].distance:
                best_by_pair[key] = SaltBridge(
                    res_pos=rp,
                    atom_pos=str(arr.atom_name[ai]).strip(),
                    res_neg=rn,
                    atom_neg=str(arr.atom_name[aj]).strip(),
                    distance=dist,
                )

    return sorted(best_by_pair.values(), key=lambda sb: (sb.res_pos, sb.res_neg))


def find_disulfides(pose: Pose, *, cutoff: float = 2.3) -> list[DisulfideBond]:
    """Detect covalent CYS SG-SG disulfide bonds within ``cutoff`` A."""
    arr = pose.to_atom_array()
    atom_res, _ = _atom_to_res_index(pose)
    sg_idx = [
        i
        for i, (rn, an) in enumerate(zip(arr.res_name, arr.atom_name, strict=True))
        if str(rn).strip().upper() in {"CYS", "CYX", "CYD"}
        and str(an).strip().upper() == "SG"
        and atom_res[i] >= 0
    ]
    if len(sg_idx) < 2:
        return []

    coords = arr.coord.astype(np.float64)
    bonds: list[DisulfideBond] = []
    for a in range(len(sg_idx)):
        for b in range(a + 1, len(sg_idx)):
            i, j = sg_idx[a], sg_idx[b]
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d <= cutoff:
                bonds.append(
                    DisulfideBond(res_i=int(atom_res[i]), res_j=int(atom_res[j]), distance=d)
                )
    return bonds


def find_buried_unsatisfied_hbonds(
    pose: Pose,
    *,
    sasa_burial_cutoff: float = 0.5,
    probe_radius: float = 1.4,
    residue_mask: np.ndarray | None = None,
) -> BuriedUnsatResult:
    """Identify buried polar heavy atoms (N/O) lacking any geometric H-bond or salt bridge.

    Follows the Rosetta ``BuriedUnsatHbonds`` / McDonald-Thornton physical criterion:
    a heavy N or O atom (excluding Proline backbone N, which has no amide proton) with
    Lee-Richards atomic SASA <= ``sasa_burial_cutoff`` A^2 must participate in at least
    one hydrogen bond or salt bridge, otherwise it is counted as a buried unsatisfied polar atom.
    """
    arr = pose.to_atom_array()
    atom_res, labels = _atom_to_res_index(pose)
    sasa_res = compute_sasa(pose, probe_radius=probe_radius)
    hbonds = find_hbonds(pose)
    salt_bridges = find_salt_bridges(pose)

    satisfied_atoms: set[int] = set()
    for hb in hbonds:
        satisfied_atoms.add(hb.donor_atom_idx)
        satisfied_atoms.add(hb.acceptor_atom_idx)

    # Treat only tight ionic salt-bridge contacts (<= 3.5 A) as satisfying buried polar atoms;
    # loose 3.5-4.0 A charge proximity without a geometric H-bond does not satisfy desolvation penalty.
    salt_res_atoms: set[tuple[int, str]] = set()
    for sb in salt_bridges:
        if sb.distance <= 3.5:
            salt_res_atoms.add((sb.res_pos, sb.atom_pos))
            salt_res_atoms.add((sb.res_neg, sb.atom_neg))

    n_buried_polar = 0
    unsat: list[tuple[int, str, str, float]] = []

    for i, (elem, rname, aname) in enumerate(
        zip(arr.element, arr.res_name, arr.atom_name, strict=True)
    ):
        r_idx = int(atom_res[i])
        if r_idx < 0:
            continue
        if residue_mask is not None and not residue_mask[r_idx]:
            continue
        el = str(elem).strip().upper()
        if el not in {"N", "O"}:
            continue
        rn = str(rname).strip().upper()
        an = str(aname).strip().upper()
        # Proline backbone N has no donor H and is not a standard BUNS donor
        if rn == "PRO" and an == "N":
            continue

        atom_sasa = float(sasa_res.per_atom[i])
        if atom_sasa <= sasa_burial_cutoff:
            n_buried_polar += 1
            if i not in satisfied_atoms and (r_idx, an) not in salt_res_atoms:
                unsat.append((r_idx, labels[r_idx], an, atom_sasa))

    return BuriedUnsatResult(
        n_buried_polar=n_buried_polar,
        n_unsat=len(unsat),
        unsat_atoms=unsat,
    )


@dataclass(frozen=True)
class DeltaBunsResult:
    """Interface-specific Buried Unsatisfied Polar Atoms (dBUNS = bound - unbound)."""

    bound_buns: int
    unbound_buns: int
    delta_unsat_hbonds: int
    bound_result: BuriedUnsatResult


def _compute_single_buns(
    pose: Pose,
    interface: str | tuple[Sequence[str], Sequence[str]] | None,
    sasa_burial_cutoff: float,
    probe_radius: float,
    interface_cutoff: float,
) -> BuriedUnsatResult | DeltaBunsResult:
    if interface is None:
        return find_buried_unsatisfied_hbonds(
            pose,
            sasa_burial_cutoff=sasa_burial_cutoff,
            probe_radius=probe_radius,
        )

    from demotic.core.utils import parse_interface_spec

    pa, pb = parse_interface_spec(pose, interface)
    chains_a = list(pa)
    chains_b = list(pb)

    iface_mask = InterfaceSelector(
        ChainSelector(chains_a), ChainSelector(chains_b), cutoff=interface_cutoff
    ).apply(pose)
    bound_res = find_buried_unsatisfied_hbonds(
        pose,
        sasa_burial_cutoff=sasa_burial_cutoff,
        probe_radius=probe_radius,
        residue_mask=iface_mask,
    )
    bound_keys = {(lbl, aname) for _, lbl, aname, _ in bound_res.unsat_atoms}

    pose_a = pose.extract_chains(chains_a, no_opt_h=True)
    pose_b = pose.extract_chains(chains_b, no_opt_h=True)
    unb_a = find_buried_unsatisfied_hbonds(
        pose_a, sasa_burial_cutoff=sasa_burial_cutoff, probe_radius=probe_radius
    )
    unb_b = find_buried_unsatisfied_hbonds(
        pose_b, sasa_burial_cutoff=sasa_burial_cutoff, probe_radius=probe_radius
    )
    unbound_keys = {
        (lbl, aname) for _, lbl, aname, _ in (unb_a.unsat_atoms + unb_b.unsat_atoms)
    }
    newly_unsat = bound_keys - unbound_keys
    return DeltaBunsResult(
        bound_buns=bound_res.n_unsat,
        unbound_buns=len(bound_keys & unbound_keys),
        delta_unsat_hbonds=len(newly_unsat),
        bound_result=bound_res,
    )


def buns_batch(
    poses: Sequence[Pose],
    *,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    sasa_burial_cutoff: float = 0.5,
    probe_radius: float = 1.4,
    interface_cutoff: float = 8.0,
    max_workers: int | None = None,
) -> list[BuriedUnsatResult] | list[DeltaBunsResult]:
    """High-throughput parallel BUNS / interface dBUNS evaluation across a batch of poses.

    Leverages GIL-releasing C/C++ FreeSASA and cKDTree kernels across worker threads.
    When ``interface`` is provided (e.g. ``'E_I'``), returns exact interface ``DeltaBunsResult``
    objects (newly buried unsatisfied polar atoms upon binding); otherwise returns whole-pose
    ``BuriedUnsatResult`` objects.
    """
    if not poses:
        return []
    import freesasa

    freesasa.setVerbosity(freesasa.nowarnings)
    # Pre-warm lazy atom-array / residue caches on main thread to avoid cross-thread races
    for p in poses:
        _ = p.to_atom_array()
        _ = p.residues

    workers = max_workers or min(len(poses), max(1, os.cpu_count() or 1))
    if workers <= 1 or len(poses) == 1:
        return [
            _compute_single_buns(p, interface, sasa_burial_cutoff, probe_radius, interface_cutoff)
            for p in poses
        ]  # type: ignore[return-value]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(
                _compute_single_buns,
                p,
                interface,
                sasa_burial_cutoff,
                probe_radius,
                interface_cutoff,
            )
            for p in poses
        ]
        return [f.result() for f in futs]  # type: ignore[return-value]
