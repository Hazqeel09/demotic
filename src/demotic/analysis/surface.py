"""Surface geometry analysis: FreeSASA Lee-Richards SASA, Connolly Sc, and multi-probe void packing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.pose import Pose
from demotic.native import (
    ShapeComplementarityResult,
    assign_connolly_sc_radii,
    compute_connolly_sc,
    compute_connolly_sc_batch,
    compute_multiprobe_sasa_fractions,
    compute_multiprobe_sasa_fractions_batch,
)
from demotic.selectors.selectors import ChainSelector, ResidueSelector, _pdb_atom_name

# Sheffler & Baker (2009) multi-probe radius grid spanning interstitial micro-voids to bulk solvent
_PACKSTAT_PROBES = np.array([0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 2.2, 3.0], dtype=np.float64)
_INTERSTITIAL_SLICE = slice(1, 5)  # 0.5, 0.7, 0.9, 1.1 A
_WATER_PROBE_IDX = 5  # 1.4 A
_BULK_PROBE_IDX = 6  # 2.2 A


@dataclass(frozen=True)
class SasaResult:
    """Solvent Accessible Surface Area breakdown (A^2) from FreeSASA Lee-Richards."""

    total: float
    polar: float
    apolar: float
    per_residue: np.ndarray
    per_atom: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "total_A2": round(float(self.total), 3),
            "polar_A2": round(float(self.polar), 3),
            "apolar_A2": round(float(self.apolar), 3),
            "n_residues": int(len(self.per_residue)),
            "n_atoms": int(len(self.per_atom)),
        }


@dataclass(frozen=True)
class PackStatResult:
    """Multi-probe interstitial void packing quality (inspired by Sheffler & Baker 2009 PackStat)."""

    packstat: float
    mean_void_fraction: float
    n_buried_atoms: int
    per_residue_packstat: np.ndarray
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("void_packing_score")
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "packstat": round(float(self.packstat), 4),
            "mean_void_fraction": round(float(self.mean_void_fraction), 4),
            "n_buried_atoms": int(self.n_buried_atoms),
            "method_provenance": self.method_provenance.to_dict(),
        }


def compute_sasa(pose: Pose, *, probe_radius: float = 1.4) -> SasaResult:
    """Compute exact Lee-Richards SASA (total, polar, apolar, per-residue, per-atom) via FreeSASA."""
    try:
        import freesasa
    except ImportError as exc:
        raise ImportError(
            "FreeSASA is required for compute_sasa(); install `freesasa>=2.2.1`."
        ) from exc
    freesasa.setVerbosity(freesasa.nowarnings)
    arr = pose.to_atom_array()
    is_heavy = ~np.isin(arr.element, ["H", "D"])
    heavy = arr[is_heavy]

    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    struct = freesasa.Structure()
    heavy_res_idx: list[int] = []
    heavy_is_polar: list[bool] = []
    heavy_orig_idx = np.flatnonzero(is_heavy)

    kept_orig_idx: list[int] = []
    for pos_in_heavy, (ch, rnum, ic, rname, aname, elem, xyz) in enumerate(
        zip(
            heavy.chain_id,
            heavy.res_id,
            heavy.ins_code,
            heavy.res_name,
            heavy.atom_name,
            heavy.element,
            heavy.coord,
            strict=True,
        )
    ):
        ch_s = str(ch).strip() or "A"
        ic_s = str(ic).strip()
        r_idx = res_lookup.get((ch_s, int(rnum), ic_s))
        if r_idx is None:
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
        heavy_res_idx.append(r_idx)
        heavy_is_polar.append(str(elem).strip().upper() in {"N", "O", "S"})
        kept_orig_idx.append(int(heavy_orig_idx[pos_in_heavy]))

    params = freesasa.Parameters()
    params.setProbeRadius(float(probe_radius))
    res = freesasa.calc(struct, params)

    per_atom = np.zeros(len(arr), dtype=np.float64)
    per_residue = np.zeros(pose.n_residues, dtype=np.float64)
    polar = 0.0
    apolar = 0.0

    for fs_i, (orig_i, r_idx, is_pol) in enumerate(
        zip(kept_orig_idx, heavy_res_idx, heavy_is_polar, strict=True)
    ):
        area = float(res.atomArea(fs_i))
        per_atom[orig_i] = area
        per_residue[r_idx] += area
        if is_pol:
            polar += area
        else:
            apolar += area

    return SasaResult(
        total=polar + apolar,
        polar=polar,
        apolar=apolar,
        per_residue=per_residue,
        per_atom=per_atom,
    )


def compute_shape_complementarity(
    pose: Pose,
    partner_a: str | Sequence[str] | ResidueSelector,
    partner_b: str | Sequence[str] | ResidueSelector,
    *,
    probe_radius: float = 1.7,
    dot_density: float = 15.0,
    peripheral_band: float = 1.5,
    separation_cutoff: float = 8.0,
    gaussian_w: float = 0.5,
) -> ShapeComplementarityResult:
    """Compute exact Lawrence & Colman (1993) Connolly Shape Complementarity (Sc)."""
    sel_a = partner_a if isinstance(partner_a, ResidueSelector) else ChainSelector(partner_a)
    sel_b = partner_b if isinstance(partner_b, ResidueSelector) else ChainSelector(partner_b)
    mask_a = sel_a.apply(pose)
    mask_b = sel_b.apply(pose)
    if np.any(mask_a & mask_b):
        raise ValueError("Shape complementarity partners A and B must be disjoint.")

    arr = pose.to_atom_array()
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}

    coords_list: list[np.ndarray] = []
    res_names_list: list[str] = []
    atom_names_list: list[str] = []
    elems_list: list[str] = []
    mol_ids_list: list[int] = []

    for ch, rnum, ic, rname, aname, elem, xyz in zip(
        heavy.chain_id,
        heavy.res_id,
        heavy.ins_code,
        heavy.res_name,
        heavy.atom_name,
        heavy.element,
        heavy.coord,
        strict=True,
    ):
        r_idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if r_idx is None:
            continue
        if mask_a[r_idx]:
            mol = 0
        elif mask_b[r_idx]:
            mol = 1
        else:
            continue
        coords_list.append(xyz)
        res_names_list.append(str(rname))
        atom_names_list.append(str(aname))
        elems_list.append(str(elem))
        mol_ids_list.append(mol)

    if not coords_list:
        raise ValueError("No heavy atoms selected for shape complementarity partners.")

    coords = np.asarray(coords_list, dtype=np.float64)
    radii = assign_connolly_sc_radii(
        np.asarray(res_names_list),
        np.asarray(atom_names_list),
        np.asarray(elems_list),
    )
    mol_ids = np.asarray(mol_ids_list, dtype=np.int32)
    return compute_connolly_sc(
        coords,
        radii,
        mol_ids,
        probe_radius=probe_radius,
        dot_density=dot_density,
        peripheral_band=peripheral_band,
        separation_cutoff=separation_cutoff,
        gaussian_w=gaussian_w,
    )


def compute_void_packing_score(
    pose: Pose,
    *,
    residue_mask: np.ndarray | None = None,
    n_sphere_pts: int = 162,
) -> PackStatResult:
    """Compute a multi-probe interstitial void packing score in ``[0, 1]`` (inspired by Sheffler & Baker 2009).

    Evaluates accessible surface fractions across 8 probe radii from 0.3 A to 3.0 A
    using our C++17+OpenMP spherical quadrature kernel. Atoms buried from bulk water
    (r_p = 1.4 A) yet accessible to small interstitial probes (0.5 - 1.1 A) indicate
    internal underpacking / cavities, mapped via an analytical exponential transform
    ``exp(-5 * void_frac)`` (distinct from Rosetta's 30-probe SVM-trained PackStat;
    see ``result.method_provenance``).
    """
    arr = pose.to_atom_array()
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}

    atom_res_idx = np.full(len(heavy), -1, dtype=np.int64)
    for i, (ch, rnum, ic) in enumerate(
        zip(heavy.chain_id, heavy.res_id, heavy.ins_code, strict=True)
    ):
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()), -1)
        atom_res_idx[i] = idx

    radii = assign_connolly_sc_radii(heavy.res_name, heavy.atom_name, heavy.element)
    fracs = compute_multiprobe_sasa_fractions(
        heavy.coord, radii, _PACKSTAT_PROBES, n_sphere_pts=n_sphere_pts
    )

    # Burial weight: strongly focuses on solvent-occluded atoms (water probe 1.4 A & bulk 2.2 A)
    water_exp = fracs[:, _WATER_PROBE_IDX]
    bulk_burial = 1.0 - fracs[:, _BULK_PROBE_IDX]
    is_buried = (water_exp < 0.08) & (bulk_burial > 0.75)

    # Interstitial void exposure across r_p in {0.5, 0.7, 0.9, 1.1} A
    void_frac = fracs[:, _INTERSTITIAL_SLICE].mean(axis=1)
    # Smooth exponential void-exposure decay map in [0, 1] (higher = fewer interstitial micro-voids;
    # native tightly packed crystal cores typically score near 0.9+ under this uncalibrated exponential map).
    atom_pack = np.exp(-5.0 * void_frac)

    if residue_mask is not None:
        in_region = np.array(
            [bool(residue_mask[r]) if r >= 0 else False for r in atom_res_idx], dtype=bool
        )
    else:
        in_region = atom_res_idx >= 0

    sel_buried = is_buried & in_region
    n_buried = int(sel_buried.sum())

    if n_buried > 0:
        w = bulk_burial[sel_buried]
        overall_packstat = float(np.average(atom_pack[sel_buried], weights=w))
        mean_void = float(np.average(void_frac[sel_buried], weights=w))
    elif int(in_region.sum()) > 0:
        # Small/completely exposed peptide fallback: weight by burial smoothly
        w = np.clip(bulk_burial[in_region], 1e-4, 1.0)
        overall_packstat = float(np.average(atom_pack[in_region], weights=w))
        mean_void = float(np.average(void_frac[in_region], weights=w))
    else:
        overall_packstat = 0.0
        mean_void = 1.0

    # Per-residue packing score
    per_res = np.zeros(pose.n_residues, dtype=np.float64)
    for r_idx in range(pose.n_residues):
        rm = atom_res_idx == r_idx
        if not np.any(rm):
            continue
        rb = rm & is_buried
        if np.any(rb):
            per_res[r_idx] = float(np.average(atom_pack[rb], weights=bulk_burial[rb]))
        else:
            per_res[r_idx] = float(atom_pack[rm].mean())

    return PackStatResult(
        packstat=float(np.clip(overall_packstat, 0.0, 1.0)),
        mean_void_fraction=mean_void,
        n_buried_atoms=n_buried,
        per_residue_packstat=per_res,
        method_provenance=get_method_provenance("void_packing_score"),
    )


def compute_packstat(
    pose: Pose,
    *,
    residue_mask: np.ndarray | None = None,
    n_sphere_pts: int = 162,
) -> PackStatResult:
    """Backward-compatible alias for :func:`compute_void_packing_score` (inspired by Sheffler & Baker 2009)."""
    return compute_void_packing_score(pose, residue_mask=residue_mask, n_sphere_pts=n_sphere_pts)


def _extract_sc_inputs(
    pose: Pose,
    partner_a: str | Sequence[str] | ResidueSelector,
    partner_b: str | Sequence[str] | ResidueSelector,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sel_a = partner_a if isinstance(partner_a, ResidueSelector) else ChainSelector(partner_a)
    sel_b = partner_b if isinstance(partner_b, ResidueSelector) else ChainSelector(partner_b)
    mask_a = sel_a.apply(pose)
    mask_b = sel_b.apply(pose)
    if np.any(mask_a & mask_b):
        raise ValueError("Shape complementarity partners A and B must be disjoint.")

    arr = pose.to_atom_array()
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}

    coords_list: list[np.ndarray] = []
    res_names_list: list[str] = []
    atom_names_list: list[str] = []
    elems_list: list[str] = []
    mol_ids_list: list[int] = []

    for ch, rnum, ic, rname, aname, elem, xyz in zip(
        heavy.chain_id,
        heavy.res_id,
        heavy.ins_code,
        heavy.res_name,
        heavy.atom_name,
        heavy.element,
        heavy.coord,
        strict=True,
    ):
        r_idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if r_idx is None:
            continue
        if mask_a[r_idx]:
            mol = 0
        elif mask_b[r_idx]:
            mol = 1
        else:
            continue
        coords_list.append(xyz)
        res_names_list.append(str(rname))
        atom_names_list.append(str(aname))
        elems_list.append(str(elem))
        mol_ids_list.append(mol)

    if not coords_list:
        raise ValueError("No heavy atoms selected for shape complementarity partners.")

    coords = np.asarray(coords_list, dtype=np.float64)
    radii = assign_connolly_sc_radii(
        np.asarray(res_names_list),
        np.asarray(atom_names_list),
        np.asarray(elems_list),
    )
    mol_ids = np.asarray(mol_ids_list, dtype=np.int32)
    return coords, radii, mol_ids


def shape_complementarity_batch(
    poses: Sequence[Pose],
    partner_a: str | Sequence[str] | ResidueSelector,
    partner_b: str | Sequence[str] | ResidueSelector | None = None,
    *,
    probe_radius: float = 1.7,
    dot_density: float = 15.0,
    peripheral_band: float = 1.5,
    separation_cutoff: float = 8.0,
    gaussian_w: float = 0.5,
) -> list[ShapeComplementarityResult]:
    """High-throughput batched Connolly Sc across many complexes in a single GIL-free OpenMP C++17 call.

    Accepts either ``(poses, partner_a, partner_b)`` or an interface spec string like
    ``shape_complementarity_batch(poses, "E_I")`` when ``partner_b is None``.
    """
    if not poses:
        return []
    if partner_b is None:
        if isinstance(partner_a, str) and "_" in partner_a:
            from demotic.core.utils import parse_interface_spec

            pa_t, pb_t = parse_interface_spec(poses[0], partner_a)
            pa: str | Sequence[str] | ResidueSelector = list(pa_t)
            pb: str | Sequence[str] | ResidueSelector = list(pb_t)
        else:
            raise ValueError(
                "Provide both partner_a and partner_b, or an interface spec string like 'E_I'."
            )
    else:
        pa, pb = partner_a, partner_b

    coords_list: list[np.ndarray] = []
    radii_list: list[np.ndarray] = []
    mol_ids_list: list[np.ndarray] = []
    for pose in poses:
        c, r, m = _extract_sc_inputs(pose, pa, pb)
        coords_list.append(c)
        radii_list.append(r)
        mol_ids_list.append(m)

    return compute_connolly_sc_batch(
        coords_list,
        radii_list,
        mol_ids_list,
        probe_radius=probe_radius,
        dot_density=dot_density,
        peripheral_band=peripheral_band,
        separation_cutoff=separation_cutoff,
        gaussian_w=gaussian_w,
    )


def packstat_batch(
    poses: Sequence[Pose],
    *,
    residue_masks: Sequence[np.ndarray | None] | None = None,
    n_sphere_pts: int = 162,
) -> list[PackStatResult]:
    """High-throughput batched multi-probe Sheffler-Baker PackStat in a single GIL-free OpenMP call."""
    if not poses:
        return []
    if residue_masks is not None and len(residue_masks) != len(poses):
        raise ValueError("residue_masks length must match len(poses).")

    coords_list: list[np.ndarray] = []
    radii_list: list[np.ndarray] = []
    atom_res_list: list[np.ndarray] = []

    for pose in poses:
        arr = pose.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
        atom_res_idx = np.full(len(heavy), -1, dtype=np.int64)
        for i, (ch, rnum, ic) in enumerate(
            zip(heavy.chain_id, heavy.res_id, heavy.ins_code, strict=True)
        ):
            atom_res_idx[i] = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()), -1)
        coords_list.append(heavy.coord.astype(np.float64))
        radii_list.append(assign_connolly_sc_radii(heavy.res_name, heavy.atom_name, heavy.element))
        atom_res_list.append(atom_res_idx)

    fracs_list = compute_multiprobe_sasa_fractions_batch(
        coords_list, radii_list, _PACKSTAT_PROBES, n_sphere_pts=n_sphere_pts
    )

    results: list[PackStatResult] = []
    for idx, (pose, fracs, atom_res_idx) in enumerate(
        zip(poses, fracs_list, atom_res_list, strict=True)
    ):
        rmask = residue_masks[idx] if residue_masks is not None else None
        water_exp = fracs[:, _WATER_PROBE_IDX]
        bulk_burial = 1.0 - fracs[:, _BULK_PROBE_IDX]
        is_buried = (water_exp < 0.08) & (bulk_burial > 0.75)
        void_frac = fracs[:, _INTERSTITIAL_SLICE].mean(axis=1)
        atom_pack = np.exp(-5.0 * void_frac)

        if rmask is not None:
            in_region = np.array(
                [bool(rmask[r]) if r >= 0 else False for r in atom_res_idx], dtype=bool
            )
        else:
            in_region = atom_res_idx >= 0

        sel_buried = is_buried & in_region
        n_buried = int(sel_buried.sum())
        if n_buried > 0:
            w = bulk_burial[sel_buried]
            overall_packstat = float(np.average(atom_pack[sel_buried], weights=w))
            mean_void = float(np.average(void_frac[sel_buried], weights=w))
        elif int(in_region.sum()) > 0:
            w = np.clip(bulk_burial[in_region], 1e-4, 1.0)
            overall_packstat = float(np.average(atom_pack[in_region], weights=w))
            mean_void = float(np.average(void_frac[in_region], weights=w))
        else:
            overall_packstat = 0.0
            mean_void = 1.0

        per_res = np.zeros(pose.n_residues, dtype=np.float64)
        for r_idx in range(pose.n_residues):
            rm = atom_res_idx == r_idx
            if not np.any(rm):
                continue
            rb = rm & is_buried
            if np.any(rb):
                per_res[r_idx] = float(np.average(atom_pack[rb], weights=bulk_burial[rb]))
            else:
                per_res[r_idx] = float(atom_pack[rm].mean())

        results.append(
            PackStatResult(
                packstat=float(np.clip(overall_packstat, 0.0, 1.0)),
                mean_void_fraction=mean_void,
                n_buried_atoms=n_buried,
                per_residue_packstat=per_res,
            )
        )
    return results
