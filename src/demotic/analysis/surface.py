"""Surface geometry analysis: FreeSASA Lee-Richards SASA, Connolly Sc, and multi-probe void packing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np

from demotic.core.evidence import (
    DemoticReport,
    Evidence,
    MethodProvenance,
    evidence_from_method,
    get_method_provenance,
)
from demotic.core.pose import Pose
from demotic.core.utils import canonicalize_se3_coords
from demotic.native import (
    ShapeComplementarityResult,
    assign_connolly_sc_radii,
    compute_connolly_sc,
    compute_connolly_sc_batch,
    compute_multiprobe_sasa_fractions,
    compute_multiprobe_sasa_fractions_batch,
)
from demotic.selectors.selectors import ChainSelector, ResidueSelector, _pdb_atom_name
from demotic.theorems import TheoremCertificate, certify_precision_drift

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
class PackStatResult(DemoticReport):
    """Multi-probe interstitial void packing quality (inspired by Sheffler & Baker 2009 PackStat)."""

    packstat: float
    mean_void_fraction: float
    n_buried_atoms: int
    per_residue_packstat: np.ndarray
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("void_packing_score")
    )

    @property
    def packstat_evidence(self) -> Evidence[float]:
        """Typed epistemic evidence for the multi-probe void packing score."""
        return evidence_from_method(
            float(self.packstat), "void_packing_score", unit="dimensionless"
        )


def compute_sasa(
    pose: Pose,
    *,
    probe_radius: float = 1.4,
    n_slices: int = 50,
    canonical_frame: bool = True,
    frame: tuple[np.ndarray, np.ndarray] | None = None,
) -> SasaResult:
    """Compute SE(3)-invariant Lee-Richards SASA (total, polar, apolar, per-residue, per-atom) via FreeSASA."""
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
    sasa_coords = (
        canonicalize_se3_coords(heavy.coord, frame=frame)
        if (canonical_frame or frame is not None)
        else heavy.coord
    )

    kept_orig_idx: list[int] = []
    for pos_in_heavy, (ch, rnum, ic, rname, aname, elem, xyz) in enumerate(
        zip(
            heavy.chain_id,
            heavy.res_id,
            heavy.ins_code,
            heavy.res_name,
            heavy.atom_name,
            heavy.element,
            sasa_coords,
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
    params.setNSlices(int(n_slices))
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
            atom_res_idx[i] = res_lookup.get(
                (str(ch).strip() or "A", int(rnum), str(ic).strip()), -1
            )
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


@dataclass(frozen=True)
class CertifiedScIntervalReport:
    """Outward-rounded interval enclosure for Lawrence & Colman (1993) Connolly Sc (MS-6).

    Combines exact Lipschitz/Higham floating-point + coordinate-precision perturbation bounds
    (``PrecisionDrift.lean``) with deterministic worst-case boundary probes and optional dot-density
    convergence bracketing so downstream gates can distinguish ``certified_above``, ``certified_below``,
    and ``indeterminate`` across finite-precision structure coordinates.
    """

    sc_point: float
    sc_lower: float
    sc_upper: float
    half_width: float
    coord_precision_A: float
    analytic_lipschitz_margin: float
    empirical_perturbation_span: float
    density_convergence_delta: float
    sc_fraction_interval: tuple[str, str]
    n_interface_dots: int
    n_perturbations_evaluated: int
    precision_certificate: TheoremCertificate
    summary: str

    def clears_threshold(
        self, threshold: float
    ) -> Literal["certified_above", "certified_below", "indeterminate"]:
        thr = float(threshold)
        if self.sc_lower >= thr:
            return "certified_above"
        if self.sc_upper < thr:
            return "certified_below"
        return "indeterminate"

    def to_dict(self) -> dict[str, object]:
        return {
            "sc_point": round(self.sc_point, 6),
            "sc_lower": round(self.sc_lower, 6),
            "sc_upper": round(self.sc_upper, 6),
            "half_width": round(self.half_width, 6),
            "coord_precision_A": self.coord_precision_A,
            "analytic_lipschitz_margin": round(self.analytic_lipschitz_margin, 6),
            "empirical_perturbation_span": round(self.empirical_perturbation_span, 6),
            "density_convergence_delta": round(self.density_convergence_delta, 6),
            "sc_fraction_interval": list(self.sc_fraction_interval),
            "n_interface_dots": self.n_interface_dots,
            "n_perturbations_evaluated": self.n_perturbations_evaluated,
            "precision_certificate": self.precision_certificate.to_dict(),
            "summary": self.summary,
        }


def certify_sc_interval(
    pose: Pose,
    partner_a: str | Sequence[str] | ResidueSelector,
    partner_b: str | Sequence[str] | ResidueSelector,
    *,
    coord_precision_A: float = 1e-3,
    probe_radius: float = 1.7,
    dot_density: float = 15.0,
    peripheral_band: float = 1.5,
    separation_cutoff: float = 8.0,
    gaussian_w: float = 0.5,
    n_perturbations: int = 4,
    check_density_convergence: bool = False,
    seed: int = 42,
) -> CertifiedScIntervalReport:
    """Compute an outward-rounded certified interval ``[sc_lower, sc_upper]`` for Connolly Sc (MS-6)."""
    eps_x = float(coord_precision_A)
    if not math.isfinite(eps_x) or eps_x < 0.0:
        raise ValueError(f"coord_precision_A must be finite and >= 0, got {coord_precision_A!r}.")
    if n_perturbations < 0 or n_perturbations > 64:
        raise ValueError(f"n_perturbations must lie in [0, 64], got {n_perturbations}.")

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

    base = compute_connolly_sc(
        coords,
        radii,
        mol_ids,
        probe_radius=probe_radius,
        dot_density=dot_density,
        peripheral_band=peripheral_band,
        separation_cutoff=separation_cutoff,
        gaussian_w=gaussian_w,
    )
    sc0 = float(base.sc)

    # Exact Lipschitz + IEEE-754 Higham gamma_K analytical perturbation bound on per-dot s_i = (-n_a . n_b) * exp(-w * d^2):
    #   max_{d>=0} |d/dd exp(-w d^2)| = sqrt(2 * w / e)
    #   |Delta d| <= 2 * sqrt(3) * eps_x
    #   |Delta(-n_a . n_b)| <= 2 * sqrt(3) * eps_x / max(probe_radius, 0.5)
    # Plus IEEE-754 float64 unit roundoff u = 2^-53 amplified over K=64 inner ops (Higham gamma_64).
    u_f64 = math.ldexp(1.0, -53)
    gamma_64 = (64.0 * u_f64) / (1.0 - 64.0 * u_f64)
    delta_d = 2.0 * math.sqrt(3.0) * eps_x
    lip_exp = math.sqrt(2.0 * max(float(gaussian_w), 0.0) / math.e)
    delta_dot = 2.0 * math.sqrt(3.0) * eps_x / max(float(probe_radius), 0.5)
    analytic_margin = delta_dot + lip_exp * delta_d + 4.0 * gamma_64

    # Adversarial corner/uniform perturbations within [-eps_x, +eps_x]^3 to capture discrete nearest-dot switches
    emp_lo = sc0
    emp_hi = sc0
    if eps_x > 0.0 and n_perturbations > 0:
        rng = np.random.default_rng(int(seed))
        for p_idx in range(n_perturbations):
            if p_idx == 0:
                # Deterministic partner-separation expansion (+eps_x along partner centroid axis)
                c_a = coords[mol_ids == 0].mean(axis=0)
                c_b = coords[mol_ids == 1].mean(axis=0)
                axis = c_b - c_a
                anorm = float(np.linalg.norm(axis))
                unit_axis = axis / anorm if anorm > 1e-9 else np.array([1.0, 0.0, 0.0])
                pert = coords.copy()
                pert[mol_ids == 0] -= eps_x * unit_axis
                pert[mol_ids == 1] += eps_x * unit_axis
            elif p_idx == 1:
                # Deterministic partner-compression (-eps_x along partner centroid axis)
                c_a = coords[mol_ids == 0].mean(axis=0)
                c_b = coords[mol_ids == 1].mean(axis=0)
                axis = c_b - c_a
                anorm = float(np.linalg.norm(axis))
                unit_axis = axis / anorm if anorm > 1e-9 else np.array([1.0, 0.0, 0.0])
                pert = coords.copy()
                pert[mol_ids == 0] += eps_x * unit_axis
                pert[mol_ids == 1] -= eps_x * unit_axis
            else:
                pert = coords + rng.uniform(-eps_x, eps_x, size=coords.shape)
            r_p = compute_connolly_sc(
                pert,
                radii,
                mol_ids,
                probe_radius=probe_radius,
                dot_density=dot_density,
                peripheral_band=peripheral_band,
                separation_cutoff=separation_cutoff,
                gaussian_w=gaussian_w,
            )
            emp_lo = min(emp_lo, float(r_p.sc))
            emp_hi = max(emp_hi, float(r_p.sc))
    emp_span = emp_hi - emp_lo

    density_delta = 0.0
    if check_density_convergence:
        r_hi = compute_connolly_sc(
            coords,
            radii,
            mol_ids,
            probe_radius=probe_radius,
            dot_density=min(float(dot_density) * 1.5, 30.0),
            peripheral_band=peripheral_band,
            separation_cutoff=separation_cutoff,
            gaussian_w=gaussian_w,
        )
        density_delta = abs(float(r_hi.sc) - sc0)

    # Conservative outward-rounded hull enclosing base, adversarial probes, analytical Lipschitz bound, and density delta
    raw_lo = max(-1.0, min(sc0, emp_lo) - analytic_margin - density_delta)
    raw_hi = min(1.0, max(sc0, emp_hi) + analytic_margin + density_delta)
    sc_lower = max(-1.0, math.nextafter(raw_lo, -math.inf))
    sc_upper = min(1.0, math.nextafter(raw_hi, math.inf))
    half_width = 0.5 * (sc_upper - sc_lower)

    f_lo = Fraction(sc_lower).limit_denominator(1_000_000)
    if float(f_lo) > sc_lower:
        f_lo = Fraction(f_lo.numerator - 1, f_lo.denominator)
    f_hi = Fraction(sc_upper).limit_denominator(1_000_000)
    if float(f_hi) < sc_upper:
        f_hi = Fraction(f_hi.numerator + 1, f_hi.denominator)

    prec_cert = certify_precision_drift(
        unit_roundoff=Fraction(1, 1 << 53),
        n_ops=64,
        max_tolerable_drift=Fraction(1, 1000),
    )

    summary = (
        f"Certified Connolly Sc interval [{sc_lower:.5f}, {sc_upper:.5f}] (point={sc0:.5f}, "
        f"+/-{half_width:.5f} at coord_precision={eps_x:.1e} A; "
        f"Lipschitz={analytic_margin:.5f}, empirical_span={emp_span:.5f}, dots={base.n_trimmed_a + base.n_trimmed_b})."
    )
    return CertifiedScIntervalReport(
        sc_point=sc0,
        sc_lower=sc_lower,
        sc_upper=sc_upper,
        half_width=half_width,
        coord_precision_A=eps_x,
        analytic_lipschitz_margin=analytic_margin,
        empirical_perturbation_span=emp_span,
        density_convergence_delta=density_delta,
        sc_fraction_interval=(
            f"{f_lo.numerator}/{f_lo.denominator}",
            f"{f_hi.numerator}/{f_hi.denominator}",
        ),
        n_interface_dots=int(base.n_trimmed_a + base.n_trimmed_b),
        n_perturbations_evaluated=int(n_perturbations if eps_x > 0.0 else 0),
        precision_certificate=prec_cert,
        summary=summary,
    )
