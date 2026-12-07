"""Explicit-Grid Interface Hydration, Polar Desolvation & Frustrated Cavity-Water Analysis.

Directly addresses the #1 physical blind spot of vacuum/implicit scoring functions and neural
structure predictors:
1. **Wesson & Eisenberg (1992) Atomic Solvation Parameter (ASP) Desolvation Free Energy**:
   Computes exact per-atom ``dSASA_i = SASA_bound(i) - SASA_unbound(i)`` via FreeSASA Lee-Richards
   and decomposes ``dG_desolv`` (strict ``kcal/mol`` ``EnergyValue``) into:
   - **Apolar Hydrophobic Burial Gain** (favorable ``< 0`` when carbon atoms are buried)
   - **Polar & Charged Desolvation Penalty** (unfavorable ``> 0`` when polar N/O or charged
     Asp/Glu/Lys/Arg atoms lose water without full compensation)
   - **Per-Residue Desolvation Hotspots** pinpointing exact residues paying the highest cost.
2. **3D Grid Interfacial Cavity & Trapped-Water Heuristic Classifier** (inspired by Young et al. 2007 *PNAS*):
   Scans the interface slab on a 3D grid to detect water-sized interfacial voids enclosed by
   BOTH binding partners, clusters contiguous void voxels into discrete ``InterfacialWaterSite``s,
   and classifies each site via fast geometric polar H-bond-contact heuristics (distinct from
   explicit-MD WaterMap/GIST inhomogeneous solvation thermodynamics; see ``method_provenance``):
   - ``bridging_favorable``: forms H-bond contacts with BOTH partners A and B (structural water bridge)
   - ``polar_satisfied``: >= 2 polar H-bond partners on one side
   - ``frustrated_apolar_cavity``: trapped in a hydrophobic/polar-poor cavity (<= 1 polar contact)

References
----------
- Wesson, L. & Eisenberg, D. (1992). *Atomic solvation parameters applied to molecular dynamics
  of proteins in solution*, Protein Science 1(2):227-235.
- Young, T. et al. (2007). *Motifs for molecular recognition exploiting hydrophobic enclosure in
  protein-ligand binding* (WaterMap), PNAS 104(3):808-813.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

from demotic.core.adapters import PredictedComplex
from demotic.core.evidence import (
    DemoticReport,
    Evidence,
    MethodProvenance,
    evidence_from_method,
    get_method_provenance,
)
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import canonical_se3_frame, canonicalize_se3_coords, parse_interface_spec
from demotic.types import EnergyValue

WaterSiteClass = Literal["bridging_favorable", "polar_satisfied", "frustrated_apolar_cavity"]

# Wesson & Eisenberg (1992) Protein Sci. 1:227 Atomic Solvation Parameters in cal / (mol * A^2)
# Core protein atom types (C, S, N, O, N_POS, O_NEG) follow Wesson & Eisenberg (1992) Table 1.
# Organic ligand extensions (P, F, CL, BR, I) are heuristic polar/lipophilic approximations.
# IMPORTANT: ASP desolvation computes the solvent-transfer free energy term ONLY and does NOT
# subtract compensating intermolecular H-bond or electrostatic stabilization across the interface.
_ASP_CAL_MOL_A2: dict[str, float] = {
    "C": 12.0,  # Wesson & Eisenberg (1992)
    "S": -18.0,  # Wesson & Eisenberg (1992)
    "N": -116.0,  # Wesson & Eisenberg (1992)
    "O": -116.0,  # Wesson & Eisenberg (1992)
    "N_POS": -186.0,  # Wesson & Eisenberg (1992): Lys NZ, Arg NH1/NH2/NE
    "O_NEG": -175.0,  # Wesson & Eisenberg (1992): Asp OD1/OD2, Glu OE1/OE2
    # Heuristic ligand heteroatom extensions (not in original W&E 1992 protein table):
    "P": -116.0,
    "F": -20.0,
    "CL": 8.0,
    "BR": 8.0,
    "I": 10.0,
}

_VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}

# 14 unit rays (6 octahedral axes + 8 cubic diagonals) for solid-angle cavity enclosure verification
_INV_SQRT3 = 1.0 / np.sqrt(3.0)
_ENCLOSURE_RAYS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [_INV_SQRT3, _INV_SQRT3, _INV_SQRT3],
        [_INV_SQRT3, _INV_SQRT3, -_INV_SQRT3],
        [_INV_SQRT3, -_INV_SQRT3, _INV_SQRT3],
        [_INV_SQRT3, -_INV_SQRT3, -_INV_SQRT3],
        [-_INV_SQRT3, _INV_SQRT3, _INV_SQRT3],
        [-_INV_SQRT3, _INV_SQRT3, -_INV_SQRT3],
        [-_INV_SQRT3, -_INV_SQRT3, _INV_SQRT3],
        [-_INV_SQRT3, -_INV_SQRT3, -_INV_SQRT3],
    ],
    dtype=np.float64,
)


def _asp_for_atom(res_name: str, atom_name: str, element: str) -> tuple[float, bool]:
    """Return ``(asp_cal_per_mol_A2, is_polar)`` for a heavy atom (is_polar iff ASP < 0)."""
    el = element.strip().upper()
    rn = res_name.split(":", 1)[0].strip().upper()
    an = atom_name.strip().upper()
    if el == "O":
        if (rn == "ASP" and an in {"OD1", "OD2"}) or (rn == "GLU" and an in {"OE1", "OE2"}):
            return _ASP_CAL_MOL_A2["O_NEG"], True
        return _ASP_CAL_MOL_A2["O"], True
    if el == "N":
        if (rn == "LYS" and an == "NZ") or (rn == "ARG" and an in {"NE", "NH1", "NH2"}):
            return _ASP_CAL_MOL_A2["N_POS"], True
        return _ASP_CAL_MOL_A2["N"], True
    if el in {"S", "P", "F"}:
        return _ASP_CAL_MOL_A2[el], True
    # Unknown elements (e.g. metals / non-standard heteroatoms) receive neutral ASP=0.0 rather than
    # pretending to be hydrophobic carbon (+12.0 cal/mol/A^2)!
    asp = _ASP_CAL_MOL_A2.get(el, 0.0)
    return asp, (asp < 0.0)


def _pdb_atom_fmt(name: str) -> str:
    s = name.strip()
    return s[:4] if len(s) >= 4 else f" {s:<3s}"


def _per_heavy_atom_sasa(
    pose: Pose,
    probe_radius: float = 1.4,
    *,
    frame: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[tuple[str, str, str, str, np.ndarray]]]:
    """Return ``(sasa [M], meta[(pdb_label, res_name, atom_name, element, xyz)])`` for heavy atoms."""
    try:
        import freesasa
    except ImportError as exc:
        raise ImportError(
            "FreeSASA is required for analyze_interface_solvation(); install `freesasa>=2.2.1`."
        ) from exc
    freesasa.setVerbosity(freesasa.nowarnings)
    arr = pose.to_atom_array()
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    struct = freesasa.Structure()
    meta: list[tuple[str, str, str, str, np.ndarray]] = []
    # Map arbitrary (including multi-char mmCIF) chain IDs uniquely to single-char FreeSASA slots
    chain_slot_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
    chain_slot_map: dict[str, str] = {}
    sasa_coords = canonicalize_se3_coords(heavy.coord, frame=frame)
    for ch, rnum, ic, rname, aname, el, xyz, xyz_canon in zip(
        heavy.chain_id,
        heavy.res_id,
        heavy.ins_code,
        heavy.res_name,
        heavy.atom_name,
        heavy.element,
        heavy.coord,
        sasa_coords,
        strict=True,
    ):
        ch_s = str(ch).strip() or "A"
        if ch_s not in chain_slot_map:
            slot = (
                ch_s
                if len(ch_s) == 1
                else chain_slot_chars[len(chain_slot_map) % len(chain_slot_chars)]
            )
            chain_slot_map[ch_s] = slot
        ic_s = str(ic).strip()
        rn_s = str(rname).strip()
        an_s = str(aname).strip()
        el_s = str(el).strip().upper()
        struct.addAtom(
            _pdb_atom_fmt(an_s),
            rn_s,
            f"{int(rnum)}{ic_s}",
            chain_slot_map[ch_s],
            float(xyz_canon[0]),
            float(xyz_canon[1]),
            float(xyz_canon[2]),
        )
        meta.append(
            (f"{ch_s}:{int(rnum)}{ic_s}", rn_s, an_s, el_s, np.asarray(xyz, dtype=np.float64))
        )
    params = freesasa.Parameters()
    params.setProbeRadius(float(probe_radius))
    params.setNSlices(50)
    res = freesasa.calc(struct, params)
    sasa = np.array([float(res.atomArea(i)) for i in range(len(meta))], dtype=np.float64)
    return sasa, meta


@dataclass(frozen=True)
class InterfacialWaterSite:
    """Detected water-sized interfacial cavity site classified by bridging vs frustrated solvation."""

    site_id: int
    center_xyz: tuple[float, float, float]
    volume_A3: float
    n_voxels: int
    n_polar_contacts_a: int
    n_polar_contacts_b: int
    classification: WaterSiteClass
    estimated_penalty_kcal_mol: float  # < 0 favorable bridge, > 0 frustrated cavity water

    def to_dict(self) -> dict[str, object]:
        return {
            "site_id": self.site_id,
            "center_xyz": [round(c, 3) for c in self.center_xyz],
            "volume_A3": round(self.volume_A3, 2),
            "n_voxels": self.n_voxels,
            "n_polar_contacts_a": self.n_polar_contacts_a,
            "n_polar_contacts_b": self.n_polar_contacts_b,
            "classification": self.classification,
            "estimated_penalty_kcal_mol": round(self.estimated_penalty_kcal_mol, 3),
        }


@dataclass(frozen=True)
class SolvationReport(DemoticReport):
    """Interface hydration, Wesson-Eisenberg ASP desolvation, and cavity-water audit report."""

    pose_name: str
    interface: str
    apolar_burial_gain: EnergyValue  # kcal/mol (< 0 favorable hydrophobic burial)
    polar_desolvation_penalty: EnergyValue  # kcal/mol (> 0 unfavorable polar water-stripping)
    net_desolvation_energy: EnergyValue  # kcal/mol (apolar + polar)
    buried_apolar_sasa_A2: float
    buried_polar_sasa_A2: float
    top_desolvation_penalties: list[tuple[str, float]]  # (pdb_label, kcal/mol penalty)
    water_sites: list[InterfacialWaterSite] = field(default_factory=list)
    n_bridging_waters: int = 0
    n_frustrated_cavity_waters: int = 0
    total_cavity_volume_A3: float = 0.0
    estimated_water_network_kcal_mol: float = 0.0
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("geometric_cavity_water")
    )
    provenance: ProvenanceStamp | None = None

    @property
    def solvation_evidence(self) -> Evidence[float]:
        """Typed epistemic evidence for interfacial desolvation + cavity-water estimate."""
        return evidence_from_method(
            float(self.net_desolvation_energy.value),
            "geometric_cavity_water",
            unit="kcal/mol",
        )

    def to_dict(self) -> dict[str, object]:
        d = super().to_dict()
        d["top_desolvation_penalties"] = [
            {"residue": r, "penalty_kcal_mol": round(v, 3)}
            for r, v in self.top_desolvation_penalties
        ]
        d["epistemic_label"] = self.solvation_evidence.label.to_dict()
        return d

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Interface Solvation & Hydration Audit: `{self.pose_name}` (`{self.interface}`)",
            "",
            f"- **Apolar Hydrophobic Burial Gain:** `{self.apolar_burial_gain.value:+.2f} kcal/mol` "
            f"(`{self.buried_apolar_sasa_A2:.1f} A^2` buried)",
            f"- **Polar Desolvation Penalty:** `{self.polar_desolvation_penalty.value:+.2f} kcal/mol` "
            f"(`{self.buried_polar_sasa_A2:.1f} A^2` buried)",
            f"- **Net ASP Desolvation Free Energy:** `{self.net_desolvation_energy.value:+.2f} kcal/mol`",
            f"- **Interfacial Water Sites:** `{len(self.water_sites)}` total "
            f"(`{self.n_bridging_waters}` bridging favorable, `{self.n_frustrated_cavity_waters}` frustrated cavities, "
            f"total void=`{self.total_cavity_volume_A3:.1f} A^3`)",
        ]
        if self.top_desolvation_penalties:
            lines.extend(["", "## Top Polar Desolvation Penalty Residues", ""])
            for lbl, val in self.top_desolvation_penalties[:6]:
                lines.append(f"- `{lbl}`: `{val:+.2f} kcal/mol`")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _cluster_void_points(pts: np.ndarray, cluster_cutoff: float) -> list[np.ndarray]:
    """Connected-component clustering of 3D grid void voxels via KDTree."""
    if len(pts) == 0:
        return []
    tree = KDTree(pts)
    adj = tree.query_ball_point(pts, r=cluster_cutoff)
    visited = np.zeros(len(pts), dtype=bool)
    clusters: list[np.ndarray] = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        clusters.append(pts[comp])
    return clusters


def analyze_interface_solvation(
    pose: Pose | PredictedComplex,
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    grid_spacing: float = 0.85,
    probe_radius: float = 1.4,
) -> SolvationReport:
    """Compute Wesson-Eisenberg ASP desolvation decomposition and 3D interfacial cavity-water sites."""
    if float(grid_spacing) <= 0.0:
        raise ValueError(f"grid_spacing must be > 0, got {grid_spacing}.")
    if float(probe_radius) <= 0.0:
        raise ValueError(f"probe_radius must be > 0, got {probe_radius}.")

    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose
    pa, pb = parse_interface_spec(actual_pose, interface)
    chains_a, chains_b = list(pa), list(pb)
    iface_label = (
        interface if isinstance(interface, str) else f"{''.join(chains_a)}_{''.join(chains_b)}"
    )

    # Isolate strictly the A+B complex for bound SASA so spectator chains in multi-chain ASUs
    # never contaminate buried SASA or ASP desolvation energies!
    all_iface_chains = chains_a + chains_b
    pose_ab = (
        actual_pose
        if set(all_iface_chains) == set(actual_pose.chains)
        else actual_pose.extract_chains(all_iface_chains, no_opt_h=True)
    )
    pose_a = actual_pose.extract_chains(chains_a, no_opt_h=True)
    pose_b = actual_pose.extract_chains(chains_b, no_opt_h=True)

    sasa_frame = canonical_se3_frame(pose_ab.heavy_atom_coords())
    sasa_ab, meta_ab = _per_heavy_atom_sasa(pose_ab, probe_radius=probe_radius, frame=sasa_frame)
    sasa_a, meta_a = _per_heavy_atom_sasa(pose_a, probe_radius=probe_radius, frame=sasa_frame)
    sasa_b, meta_b = _per_heavy_atom_sasa(pose_b, probe_radius=probe_radius, frame=sasa_frame)

    unbound_sasa: dict[tuple[str, str], float] = {}
    for s_val, (lbl, _rn, an, _el, _xyz) in zip(sasa_a, meta_a, strict=True):
        unbound_sasa[(lbl, an)] = float(s_val)
    for s_val, (lbl, _rn, an, _el, _xyz) in zip(sasa_b, meta_b, strict=True):
        unbound_sasa[(lbl, an)] = float(s_val)

    apolar_kcal = 0.0
    polar_kcal = 0.0
    buried_apolar = 0.0
    buried_polar = 0.0
    res_polar_pen: dict[str, float] = defaultdict(float)

    set_a = set(chains_a)
    set_b = set(chains_b)
    coords_a_list: list[np.ndarray] = []
    coords_b_list: list[np.ndarray] = []
    polar_a_list: list[np.ndarray] = []
    polar_b_list: list[np.ndarray] = []

    for s_bound, (lbl, rn, an, el, xyz) in zip(sasa_ab, meta_ab, strict=True):
        ch = lbl.split(":", 1)[0]
        asp, is_polar = _asp_for_atom(rn, an, el)
        if ch in set_a:
            coords_a_list.append(xyz)
            if is_polar and el in {"N", "O"}:
                polar_a_list.append(xyz)
        elif ch in set_b:
            coords_b_list.append(xyz)
            if is_polar and el in {"N", "O"}:
                polar_b_list.append(xyz)

        s_unb = unbound_sasa.get((lbl, an), float(s_bound))
        dsasa = float(s_bound) - s_unb  # negative when atom becomes buried at interface
        if dsasa < -1e-4:
            dg_atom = (asp * dsasa) / 1000.0  # cal -> kcal/mol
            if is_polar:
                polar_kcal += dg_atom
                buried_polar += -dsasa
                res_polar_pen[lbl] += dg_atom
            else:
                apolar_kcal += dg_atom
                buried_apolar += -dsasa

    # Include ALL heavy atoms from the full complex (including any spectator chains) for steric void clearance
    full_arr = actual_pose.to_atom_array()
    full_heavy = full_arr[~np.isin(full_arr.element, ["H", "D"])]
    all_pts = np.asarray(full_heavy.coord, dtype=np.float64)
    all_r = np.array(
        [_VDW_RADII.get(str(el).strip().upper(), 1.70) for el in full_heavy.element],
        dtype=np.float64,
    )

    top_penalties = sorted(
        [(lbl, val) for lbl, val in res_polar_pen.items() if val > 0.25],
        key=lambda kv: -kv[1],
    )[:10]

    # 2. 3D Grid Interfacial Cavity & Water-Site Detection (with solid-angle burial verification!)
    water_sites: list[InterfacialWaterSite] = []
    if coords_a_list and coords_b_list and len(all_pts) > 0:
        pts_a = np.asarray(coords_a_list, dtype=np.float64)
        pts_b = np.asarray(coords_b_list, dtype=np.float64)
        tree_a = KDTree(pts_a)
        tree_b = KDTree(pts_b)
        tree_all = KDTree(all_pts)

        # Restrict grid strictly to the interface contact slab (atoms within 7.5 A of partner)
        da_to_b, _ = tree_b.query(pts_a, k=1)
        db_to_a, _ = tree_a.query(pts_b, k=1)
        iface_pts = np.vstack([pts_a[da_to_b <= 7.5], pts_b[db_to_a <= 7.5]])

        if len(iface_pts) > 0:
            lo = np.min(iface_pts, axis=0) - 1.5
            hi = np.max(iface_pts, axis=0) + 1.5
            step = max(float(grid_spacing), 0.5)
            # Guard against huge disjoint bounding boxes (> 250k voxels) by coarsening only when needed
            span = np.maximum(hi - lo, step)
            est_voxels = float(np.prod(np.ceil(span / step) + 1.0))
            if est_voxels > 250_000:
                step = float(step * (est_voxels / 250_000) ** (1.0 / 3.0))

            xs = np.arange(lo[0], hi[0] + step * 0.5, step)
            ys = np.arange(lo[1], hi[1] + step * 0.5, step)
            zs = np.arange(lo[2], hi[2] + step * 0.5, step)
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

            # Step 2a: Candidate voxels near BOTH partners (<= 5.2 A of A AND <= 5.2 A of B)
            d_ga, _ = tree_a.query(grid, k=1)
            d_gb, _ = tree_b.query(grid, k=1)
            cand_grid = grid[(d_ga <= 5.2) & (d_gb <= 5.2)]

            if len(cand_grid) > 0:
                # Step 2b: Multi-neighbor VdW clearance check (k=min(8, N) prevents missing larger-VdW atoms like S)
                k_nbr = min(8, len(all_pts))
                d_k, idx_k = tree_all.query(cand_grid, k=k_nbr)
                if k_nbr == 1:
                    d_k = d_k[:, None]
                    idx_k = idx_k[:, None]
                void_mask = np.all(d_k >= (all_r[idx_k] + 1.15), axis=1)
                void_cand = cand_grid[void_mask]

                # Step 2c: Solid-angle ray-occlusion burial filter — rejects the open exterior bulk-solvent
                # rim so ONLY genuine enclosed interfacial pockets remain!
                if len(void_cand) > 0:
                    ray_steps = np.array([2.2, 3.8, 5.4], dtype=np.float64)
                    # Shape: (M, 14, 3, 3)
                    probes = (
                        void_cand[:, None, None, :]
                        + _ENCLOSURE_RAYS[None, :, None, :] * ray_steps[None, None, :, None]
                    )
                    d_probes, _ = tree_all.query(probes.reshape(-1, 3), k=1)
                    d_probes = d_probes.reshape(
                        len(void_cand), len(_ENCLOSURE_RAYS), len(ray_steps)
                    )
                    ray_hit = np.any(d_probes <= 2.35, axis=2)  # (M, 14)
                    buried_mask = (
                        np.sum(ray_hit, axis=1) >= 9
                    )  # >= 64% of 4*pi solid angle enclosed
                    void_pts = void_cand[buried_mask]
                else:
                    void_pts = void_cand

                clusters = _cluster_void_points(void_pts, cluster_cutoff=step * 1.85)
                tree_pol_a = KDTree(np.asarray(polar_a_list)) if polar_a_list else None
                tree_pol_b = KDTree(np.asarray(polar_b_list)) if polar_b_list else None
                voxel_vol = step**3

                site_id = 0
                for comp in clusters:
                    vol = len(comp) * voxel_vol
                    if vol < 4.5:  # ignore tiny sub-water numerical slivers
                        continue
                    site_id += 1
                    center = np.mean(comp, axis=0)
                    # Ensure center_xyz actually resides inside the physical void (never inside protein core!)
                    d_c, idx_c = tree_all.query(center, k=1)
                    if float(d_c) < float(all_r[int(idx_c)]) + 1.0:
                        # Snap to the medoid void voxel closest to centroid
                        med_i = int(np.argmin(np.linalg.norm(comp - center, axis=1)))
                        center = comp[med_i]

                    # Scale energy by effective water count in multi-water cavities (~29.9 A^3 per bulk water)
                    n_waters_est = max(1, int(round(vol / 29.9)))
                    na = len(tree_pol_a.query_ball_point(center, r=3.6)) if tree_pol_a else 0
                    nb = len(tree_pol_b.query_ball_point(center, r=3.6)) if tree_pol_b else 0
                    if na >= 1 and nb >= 1:
                        wclass: WaterSiteClass = "bridging_favorable"
                        pen = -1.25 * min(
                            n_waters_est, 3
                        )  # stabilizing H-bond bridge across interface
                    elif (na + nb) >= 2:
                        wclass = "polar_satisfied"
                        pen = -0.25 * min(n_waters_est, 3)
                    else:
                        wclass = "frustrated_apolar_cavity"
                        pen = +1.85 * min(
                            n_waters_est, 4
                        )  # geometric heuristic penalty for apolar enclosed cavity
                    water_sites.append(
                        InterfacialWaterSite(
                            site_id=site_id,
                            center_xyz=(float(center[0]), float(center[1]), float(center[2])),
                            volume_A3=float(vol),
                            n_voxels=len(comp),
                            n_polar_contacts_a=na,
                            n_polar_contacts_b=nb,
                            classification=wclass,
                            estimated_penalty_kcal_mol=float(pen),
                        )
                    )

    n_bridge = sum(1 for w in water_sites if w.classification == "bridging_favorable")
    n_frust = sum(1 for w in water_sites if w.classification == "frustrated_apolar_cavity")
    total_vol = sum(w.volume_A3 for w in water_sites)
    water_net = sum(w.estimated_penalty_kcal_mol for w in water_sites)

    apolar_ev = EnergyValue(apolar_kcal, "kcal/mol")
    polar_ev = EnergyValue(polar_kcal, "kcal/mol")
    net_ev = apolar_ev + polar_ev

    prov = capture_provenance(
        input_sha256=hash_pose(actual_pose),
        parameters={
            "interface": iface_label,
            "grid_spacing": grid_spacing,
            "probe_radius": probe_radius,
        },
        device="cpu",
    )
    return SolvationReport(
        pose_name=actual_pose.name,
        interface=iface_label,
        apolar_burial_gain=apolar_ev,
        polar_desolvation_penalty=polar_ev,
        net_desolvation_energy=net_ev,
        buried_apolar_sasa_A2=float(buried_apolar),
        buried_polar_sasa_A2=float(buried_polar),
        top_desolvation_penalties=top_penalties,
        water_sites=water_sites,
        n_bridging_waters=n_bridge,
        n_frustrated_cavity_waters=n_frust,
        total_cavity_volume_A3=float(total_vol),
        estimated_water_network_kcal_mol=float(water_net),
        provenance=prov,
    )
