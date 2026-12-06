"""Non-covalent interaction analysis: H-bonds, Buried Unsatisfied Polar Atoms (BUNS), salt bridges, disulfides."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree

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
    import biotite.structure as struc

    arr = pose._atom_array_readonly()
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    atom_res = np.full(len(arr), -1, dtype=np.int64)
    starts = struc.get_residue_starts(arr, add_exclusive_stop=True)
    ch_arr = arr.chain_id
    rid_arr = arr.res_id
    ic_arr = arr.ins_code
    for k in range(len(starts) - 1):
        s0, s1 = int(starts[k]), int(starts[k + 1])
        key = (
            str(ch_arr[s0]).strip() or "A",
            int(rid_arr[s0]),
            str(ic_arr[s0]).strip(),
        )
        r_idx = res_lookup.get(key, -1)
        if r_idx >= 0:
            atom_res[s0:s1] = r_idx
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
    arr = pose._atom_array_readonly()
    atom_res, _ = _atom_to_res_index(pose)
    coords = np.asarray(arr.coord, dtype=np.float64)
    elems = arr.element
    anames = arr.atom_name
    rnames = arr.res_name

    is_h = np.isin(elems, ["H", "D"])
    is_polar = np.isin(elems, ["N", "O", "S"])
    h_indices = np.flatnonzero(is_h)
    polar_indices = np.flatnonzero(is_polar)

    if len(h_indices) == 0 or len(polar_indices) == 0:
        return []

    # Map each hydrogen to its covalently bonded heavy polar donor (within 1.25 A, same residue)
    polar_tree = KDTree(coords[polar_indices])
    d_dists, d_pos = polar_tree.query(coords[h_indices], k=1, distance_upper_bound=1.25)
    valid_dh = np.isfinite(d_dists) & (d_pos < len(polar_indices))
    if not np.any(valid_dh):
        return []
    h_cand = h_indices[valid_dh]
    d_cand = polar_indices[d_pos[valid_dh]]
    same_res = (atom_res[h_cand] == atom_res[d_cand]) & (atom_res[d_cand] >= 0)
    h_don = h_cand[same_res]
    d_don = d_cand[same_res]
    if d_don.size == 0:
        return []

    n_bonded_h = np.bincount(d_don, minlength=len(arr))
    donors = list(zip(d_don.tolist(), h_don.tolist(), strict=True))

    # Chemically valid H-bond acceptor mask (vectorized over polar atoms only!):
    # Exclude non-acceptor nitrogens AND exclude sulfur (MET SD / CYS SG) from standard H-bond acceptors
    # per Baker & Hubbard (1984) / Rosetta conventions.
    p_elems = elems[polar_indices]
    p_anames = anames[polar_indices]
    p_rnames = rnames[polar_indices]
    is_n = p_elems == "N"
    is_s = p_elems == "S"
    bad_acc = is_s | (
        is_n
        & (
            np.isin(p_anames, list(_NON_ACCEPTOR_NITROGENS))
            | (np.isin(p_rnames, ["ASN", "GLN"]) & np.isin(p_anames, ["ND2", "NE2"]))
            | (
                np.isin(p_rnames, ["HIS", "HID", "HIE", "HIP", "HSP"])
                & np.isin(p_anames, ["ND1", "NE2"])
                & (n_bonded_h[polar_indices] > 0)
            )
        )
    )
    acc_indices = polar_indices[~bad_acc]
    if len(acc_indices) == 0:
        return []

    donor_h_coords = coords[h_don]
    dh_tree = KDTree(donor_h_coords)
    acc_tree = KDTree(coords[acc_indices])
    cand_lists = dh_tree.query_ball_tree(acc_tree, r=max_ha_distance)

    # Batch-vectorize all candidate (D, H, A) geometry checks in one NumPy pass
    cand_d: list[int] = []
    cand_h: list[int] = []
    cand_a: list[int] = []
    for dh_i, acc_locals in enumerate(cand_lists):
        if not acc_locals:
            continue
        d_idx, h_idx = donors[dh_i]
        d_res = int(atom_res[d_idx])
        for p_local in acc_locals:
            a_idx = int(acc_indices[p_local])
            if a_idx == d_idx:
                continue
            a_res = int(atom_res[a_idx])
            if a_res < 0 or a_res == d_res:
                continue
            cand_d.append(d_idx)
            cand_h.append(h_idx)
            cand_a.append(a_idx)

    if not cand_d:
        return []

    d_arr = np.asarray(cand_d, dtype=np.int64)
    h_arr = np.asarray(cand_h, dtype=np.int64)
    a_arr = np.asarray(cand_a, dtype=np.int64)

    c_d = coords[d_arr]
    c_h = coords[h_arr]
    c_a = coords[a_arr]

    v_hd = c_d - c_h
    v_ha = c_a - c_h
    da_dist = np.linalg.norm(c_a - c_d, axis=-1)
    norm_hd = np.linalg.norm(v_hd, axis=-1)
    ha_dist = np.linalg.norm(v_ha, axis=-1)

    cos_min = float(np.cos(np.deg2rad(min_dha_angle_deg)))
    denom = norm_hd * ha_dist
    geom_ok = (
        (norm_hd >= 1e-8)
        & (ha_dist >= 1e-8)
        & (ha_dist <= max_ha_distance)
        & (da_dist <= max_da_distance)
    )
    if not np.any(geom_ok):
        return []

    d_ok = d_arr[geom_ok]
    h_ok = h_arr[geom_ok]
    a_ok = a_arr[geom_ok]
    da_ok = da_dist[geom_ok]
    ha_ok = ha_dist[geom_ok]
    cos_ang = np.clip(
        np.einsum("ij,ij->i", v_hd[geom_ok], v_ha[geom_ok]) / denom[geom_ok],
        -1.0,
        1.0,
    )
    ang_ok = cos_ang <= cos_min
    if not np.any(ang_ok):
        return []

    ang_deg = np.rad2deg(np.arccos(cos_ang[ang_ok]))
    hbonds: list[HydrogenBond] = [
        HydrogenBond(
            donor_res=int(atom_res[di]),
            donor_atom_idx=int(di),
            donor_atom_name=str(anames[di]),
            h_atom_idx=int(hi),
            acceptor_res=int(atom_res[ai]),
            acceptor_atom_idx=int(ai),
            acceptor_atom_name=str(anames[ai]),
            da_distance=float(dad),
            ha_distance=float(had),
            dha_angle_deg=float(ang),
        )
        for di, hi, ai, dad, had, ang in zip(
            d_ok[ang_ok],
            h_ok[ang_ok],
            a_ok[ang_ok],
            da_ok[ang_ok],
            ha_ok[ang_ok],
            ang_deg,
            strict=True,
        )
    ]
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
    arr = pose._atom_array_readonly()
    atom_res, _ = _atom_to_res_index(pose)
    valid_res = atom_res >= 0
    rnames = arr.res_name
    anames = arr.atom_name

    # Vectorized detection of Arg/Lys/Asp/Glu/HIP/HSP & doubly-protonated HIS
    pos_mask = valid_res & (
        ((rnames == "ARG") & np.isin(anames, ["NE", "NH1", "NH2"]))
        | ((rnames == "LYS") & (anames == "NZ"))
        | (np.isin(rnames, ["HIP", "HSP"]) & np.isin(anames, ["ND1", "NE2"]))
    )
    his_mask = valid_res & (rnames == "HIS")
    if np.any(his_mask):
        if include_his:
            pos_mask |= his_mask & np.isin(anames, ["ND1", "NE2"])
        else:
            hd1_res = set(atom_res[his_mask & (anames == "HD1")].tolist())
            he2_res = set(atom_res[his_mask & (anames == "HE2")].tolist())
            prot_his = hd1_res & he2_res
            if prot_his:
                pos_mask |= (
                    his_mask & np.isin(anames, ["ND1", "NE2"]) & np.isin(atom_res, list(prot_his))
                )

    neg_mask = valid_res & (
        ((rnames == "ASP") & np.isin(anames, ["OD1", "OD2"]))
        | ((rnames == "GLU") & np.isin(anames, ["OE1", "OE2"]))
    )
    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(neg_mask)

    if pos_idx.size == 0 or neg_idx.size == 0:
        return []

    coords = np.asarray(arr.coord, dtype=np.float64)
    p_coords = coords[pos_idx]
    n_coords = coords[neg_idx]
    tree_p = KDTree(p_coords)
    tree_n = KDTree(n_coords)
    hits = tree_p.query_ball_tree(tree_n, r=cutoff)

    best_by_pair: dict[tuple[int, int], SaltBridge] = {}
    for pi, nbrs in enumerate(hits):
        if not nbrs:
            continue
        ai = int(pos_idx[pi])
        rp = int(atom_res[ai])
        ci = coords[ai]
        for ni in nbrs:
            aj = int(neg_idx[ni])
            rn = int(atom_res[aj])
            if rp == rn:
                continue
            dist = float(np.linalg.norm(ci - coords[aj]))
            key = (rp, rn)
            if key not in best_by_pair or dist < best_by_pair[key].distance:
                best_by_pair[key] = SaltBridge(
                    res_pos=rp,
                    atom_pos=str(anames[ai]).strip(),
                    res_neg=rn,
                    atom_neg=str(anames[aj]).strip(),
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
    frame: tuple[np.ndarray, np.ndarray] | None = None,
) -> BuriedUnsatResult:
    """Identify buried polar heavy atoms (N/O) lacking any geometric H-bond or salt bridge.

    Follows the Rosetta ``BuriedUnsatHbonds`` / McDonald-Thornton physical criterion:
    a heavy N or O atom (excluding Proline backbone N, which has no amide proton) with
    Lee-Richards atomic SASA <= ``sasa_burial_cutoff`` A^2 must participate in at least
    one hydrogen bond or salt bridge, otherwise it is counted as a buried unsatisfied polar atom.
    """
    arr = pose.to_atom_array()
    atom_res, labels = _atom_to_res_index(pose)
    sasa_res = compute_sasa(pose, probe_radius=probe_radius, frame=frame)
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

    from demotic.core.utils import canonical_se3_frame, parse_interface_spec

    pa, pb = parse_interface_spec(pose, interface)
    chains_a = list(pa)
    chains_b = list(pb)
    active_chains = chains_a + chains_b
    pose_ab = (
        pose
        if set(active_chains) == set(pose.chains)
        else pose.extract_chains(active_chains, no_opt_h=True)
    )
    sasa_frame = canonical_se3_frame(pose_ab.heavy_atom_coords())

    iface_mask = InterfaceSelector(
        ChainSelector(chains_a), ChainSelector(chains_b), cutoff=interface_cutoff
    ).apply(pose_ab)
    bound_res = find_buried_unsatisfied_hbonds(
        pose_ab,
        sasa_burial_cutoff=sasa_burial_cutoff,
        probe_radius=probe_radius,
        residue_mask=iface_mask,
        frame=sasa_frame,
    )
    bound_keys = {(lbl, aname) for _, lbl, aname, _ in bound_res.unsat_atoms}

    pose_a = pose_ab.extract_chains(chains_a, no_opt_h=True)
    pose_b = pose_ab.extract_chains(chains_b, no_opt_h=True)
    unb_a = find_buried_unsatisfied_hbonds(
        pose_a,
        sasa_burial_cutoff=sasa_burial_cutoff,
        probe_radius=probe_radius,
        frame=sasa_frame,
    )
    unb_b = find_buried_unsatisfied_hbonds(
        pose_b,
        sasa_burial_cutoff=sasa_burial_cutoff,
        probe_radius=probe_radius,
        frame=sasa_frame,
    )
    unbound_keys = {(lbl, aname) for _, lbl, aname, _ in (unb_a.unsat_atoms + unb_b.unsat_atoms)}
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
) -> list[BuriedUnsatResult | DeltaBunsResult]:
    """High-throughput parallel BUNS / interface dBUNS evaluation across a batch of poses.

    Leverages GIL-releasing C/C++ FreeSASA and KDTree kernels across worker threads.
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
        ]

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
        return [f.result() for f in futs]
