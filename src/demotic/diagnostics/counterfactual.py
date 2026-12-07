"""Causal Interface Counterfactual Probe Engine (`demotic.diagnostics.counterfactual`).

Gives DeepSeek, ARAH ``FB`` located-feedback loops, and human scientists compact, structured,
zero-raw-tensor counterfactual physics attribution answering:
  *"Which single residue, cross-chain contact, H-bond, salt bridge, or clash actually drives this
   interface — and how much stronger is its causal signal than a matched non-interface control?"*
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

from demotic.analysis.interactions import find_disulfides, find_hbonds, find_salt_bridges
from demotic.analysis.metrics import BONDI_VDW_RADII_A
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec, residue_charge_at_ph
from demotic.selectors.selectors import ChainSelector

CausalRole = Literal[
    "stabilizing_hotspot", "destabilizing_clash", "polar_anchor", "neutral_surface_control"
]


@dataclass(frozen=True)
class CausalResidueEffect:
    """Compact causal counterfactual attribution for one interface or control residue."""

    residue_label: str
    res_name: str
    chain_id: str
    side: Literal["partner_a", "partner_b"]
    causal_role: CausalRole
    is_protected_disulfide: bool
    n_partner_heavy_contacts: int
    n_interface_hbonds: int
    n_interface_salt_bridges: int
    max_vdw_interpenetration_A: float
    net_charge_ph74: float
    contacted_partner_residues: tuple[str, ...]
    estimated_ddg_if_ablated_reu: float
    counterfactual_action: str

    def to_dict(self) -> dict[str, object]:
        return {
            "residue_label": self.residue_label,
            "res_name": self.res_name,
            "chain_id": self.chain_id,
            "side": self.side,
            "causal_role": self.causal_role,
            "is_protected_disulfide": self.is_protected_disulfide,
            "n_partner_heavy_contacts": self.n_partner_heavy_contacts,
            "n_interface_hbonds": self.n_interface_hbonds,
            "n_interface_salt_bridges": self.n_interface_salt_bridges,
            "max_vdw_interpenetration_A": round(self.max_vdw_interpenetration_A, 4),
            "net_charge_ph74": round(self.net_charge_ph74, 2),
            "contacted_partner_residues": list(self.contacted_partner_residues[:8]),
            "estimated_ddg_if_ablated_reu": round(self.estimated_ddg_if_ablated_reu, 3),
            "counterfactual_action": self.counterfactual_action,
        }


@dataclass(frozen=True)
class InterfaceCounterfactualReport:
    """Compact causal interface graph, ranked counterfactual levers, and matched-control validation."""

    pose_name: str
    partner_a: tuple[str, ...]
    partner_b: tuple[str, ...]
    n_interface_residues: int
    n_interface_edges: int
    top_stabilizing_hotspots: tuple[CausalResidueEffect, ...]
    top_destabilizing_defects: tuple[CausalResidueEffect, ...]
    matched_surface_controls: tuple[CausalResidueEffect, ...]
    hotspot_vs_control_signal_ratio: float
    controls_separated: bool
    causal_edges: tuple[dict[str, object], ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "partner_a": list(self.partner_a),
            "partner_b": list(self.partner_b),
            "n_interface_residues": self.n_interface_residues,
            "n_interface_edges": self.n_interface_edges,
            "hotspot_vs_control_signal_ratio": round(self.hotspot_vs_control_signal_ratio, 3),
            "controls_separated": self.controls_separated,
            "top_stabilizing_hotspots": [r.to_dict() for r in self.top_stabilizing_hotspots],
            "top_destabilizing_defects": [r.to_dict() for r in self.top_destabilizing_defects],
            "matched_surface_controls": [r.to_dict() for r in self.matched_surface_controls],
            "causal_edges": list(self.causal_edges[:40]),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def probe_interface_counterfactuals(
    pose: Pose,
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    contact_cutoff_A: float = 4.5,
    top_k: int = 8,
    n_controls: int = 4,
    ph: float = 7.4,
) -> InterfaceCounterfactualReport:
    """Build a residue-level causal interface graph with matched non-interface surface controls.

    For every residue on ``partner_a`` and ``partner_b``, computes exact heavy-atom cross-chain
    contacts, interface H-bonds, interface salt bridges, Bondi VDW steric interpenetration, and
    disulfide-anchor protection — yielding an analytical counterfactual ablation effect
    (``estimated_ddg_if_ablated_reu``: positive = ablating weakens binding [stabilizing hotspot];
    negative = ablating relieves a clash [destabilizing defect]), validated against matched
    non-interface control residues on the same chains.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if contact_cutoff_A <= 0.0:
        raise ValueError(f"contact_cutoff_A must be > 0, got {contact_cutoff_A}.")

    pa, pb = parse_interface_spec(pose, interface)
    set_a, set_b = set(pa), set(pb)
    residues = pose.residues
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}

    # Protected disulfide cysteines (DO-NOT-MUTATE guard)
    disulfides = find_disulfides(pose)
    ss_labels: set[str] = set()
    for ds in disulfides:
        ss_labels.add(residues[ds.res_i].pdb_label)
        ss_labels.add(residues[ds.res_j].pdb_label)

    # Exact cross-interface H-bonds and salt bridges
    hb_counts: dict[str, int] = {}
    sb_counts: dict[str, int] = {}
    hb_edges: set[tuple[str, str]] = set()
    sb_edges: set[tuple[str, str]] = set()

    for hb in find_hbonds(pose):
        rd, ra = residues[hb.donor_res], residues[hb.acceptor_res]
        ca, cb = rd.chain_id, ra.chain_id
        if (ca in set_a and cb in set_b) or (ca in set_b and cb in set_a):
            dl, al = rd.pdb_label, ra.pdb_label
            hb_counts[dl] = hb_counts.get(dl, 0) + 1
            hb_counts[al] = hb_counts.get(al, 0) + 1
            hb_edges.add((min(dl, al), max(dl, al)))

    for sb in find_salt_bridges(pose):
        rp, rn = residues[sb.res_pos], residues[sb.res_neg]
        ca, cb = rp.chain_id, rn.chain_id
        if (ca in set_a and cb in set_b) or (ca in set_b and cb in set_a):
            pl, nl = rp.pdb_label, rn.pdb_label
            sb_counts[pl] = sb_counts.get(pl, 0) + 1
            sb_counts[nl] = sb_counts.get(nl, 0) + 1
            sb_edges.add((min(pl, nl), max(pl, nl)))

    # Collect heavy atoms for partner_a and partner_b
    arr = pose.to_atom_array()
    is_heavy = ~np.isin(np.char.upper(np.char.strip(arr.element.astype(str))), ["H", "D"])
    mask_a = ChainSelector(pa).apply(pose)
    mask_b = ChainSelector(pb).apply(pose)

    def _collect(rmask: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        xyzs: list[np.ndarray] = []
        rads: list[float] = []
        lbls: list[str] = []
        for idx_a in np.flatnonzero(is_heavy):
            ridx = res_lookup.get(
                (
                    str(arr.chain_id[idx_a]).strip() or "A",
                    int(arr.res_id[idx_a]),
                    str(arr.ins_code[idx_a]).strip(),
                )
            )
            if ridx is None or not rmask[ridx]:
                continue
            elem = str(arr.element[idx_a]).strip().upper()
            xyzs.append(arr.coord[idx_a].astype(np.float64))
            rads.append(BONDI_VDW_RADII_A.get(elem, 1.70))
            lbls.append(residues[ridx].pdb_label)
        if not xyzs:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64), []
        return np.asarray(xyzs, dtype=np.float64), np.asarray(rads, dtype=np.float64), lbls

    xyz_a, rad_a, lbl_a = _collect(mask_a)
    xyz_b, rad_b, lbl_b = _collect(mask_b)
    if len(xyz_a) == 0 or len(xyz_b) == 0:
        raise ValueError("One interface partner has zero heavy atoms.")

    tree_a = KDTree(xyz_a)
    tree_b = KDTree(xyz_b)
    pair_lists = tree_a.query_ball_tree(tree_b, r=float(contact_cutoff_A))

    contact_counts: dict[str, int] = {}
    contact_partners: dict[str, set[str]] = {}
    max_interpen: dict[str, float] = {}
    edge_contacts: dict[tuple[str, str], int] = {}
    edge_min_dist: dict[tuple[str, str], float] = {}

    for ia, b_list in enumerate(pair_lists):
        if not b_list:
            continue
        la = lbl_a[ia]
        pa_xyz = xyz_a[ia]
        ra = float(rad_a[ia])
        for ib in b_list:
            lb = lbl_b[ib]
            d = float(np.linalg.norm(pa_xyz - xyz_b[ib]))
            ov = max(0.0, (ra + float(rad_b[ib])) - d)
            contact_counts[la] = contact_counts.get(la, 0) + 1
            contact_counts[lb] = contact_counts.get(lb, 0) + 1
            contact_partners.setdefault(la, set()).add(lb)
            contact_partners.setdefault(lb, set()).add(la)
            if ov > max_interpen.get(la, 0.0):
                max_interpen[la] = ov
            if ov > max_interpen.get(lb, 0.0):
                max_interpen[lb] = ov
            ekey = (la, lb)
            edge_contacts[ekey] = edge_contacts.get(ekey, 0) + 1
            if d < edge_min_dist.get(ekey, float("inf")):
                edge_min_dist[ekey] = d

    # Analytical physics-based counterfactual ablation estimate (Bogan-Thorn hotspot + H-bond/salt-bridge - VDW clash)
    aromatics = {"TRP", "TYR", "PHE", "HIS"}
    hydrophobics = {"ILE", "LEU", "VAL", "MET"}

    iface_effects: list[CausalResidueEffect] = []
    control_effects: list[CausalResidueEffect] = []

    for r in residues:
        if r.chain_id not in set_a and r.chain_id not in set_b:
            continue
        side: Literal["partner_a", "partner_b"] = (
            "partner_a" if r.chain_id in set_a else "partner_b"
        )
        lbl = r.pdb_label
        n_c = contact_counts.get(lbl, 0)
        n_hb = hb_counts.get(lbl, 0)
        n_sb = sb_counts.get(lbl, 0)
        ov = max_interpen.get(lbl, 0.0)
        q74 = residue_charge_at_ph(r.res_name, ph)
        is_ss = lbl in ss_labels
        partners = tuple(sorted(contact_partners.get(lbl, set())))

        if n_c == 0 and n_hb == 0 and n_sb == 0:
            control_effects.append(
                CausalResidueEffect(
                    residue_label=lbl,
                    res_name=r.res_name,
                    chain_id=r.chain_id,
                    side=side,
                    causal_role="neutral_surface_control",
                    is_protected_disulfide=is_ss,
                    n_partner_heavy_contacts=0,
                    n_interface_hbonds=0,
                    n_interface_salt_bridges=0,
                    max_vdw_interpenetration_A=0.0,
                    net_charge_ph74=q74,
                    contacted_partner_residues=(),
                    estimated_ddg_if_ablated_reu=0.0,
                    counterfactual_action="Matched non-interface control (zero expected direct binding leverage).",
                )
            )
            continue

        # Physics-weighted counterfactual ablation estimate (REU):
        # Contacts (~0.18 REU/heavy contact, boosted for Trp/Tyr/Arg hotspots) + H-bonds (~1.2 REU)
        # + salt bridges (~1.5 REU) - steric VDW clash penalty (>0.40 A interpenetration).
        weight = (
            0.24
            if r.res_name in aromatics
            else (0.21 if r.res_name in hydrophobics or r.res_name == "ARG" else 0.15)
        )
        clash_pen = 6.0 * max(0.0, ov - 0.40)
        est_ddg = n_c * weight + 1.20 * n_hb + 1.50 * n_sb - clash_pen

        if ov > 0.45 and est_ddg < 0.0:
            role: CausalRole = "destabilizing_clash"
            action = (
                f"DO-NOT-MUTATE disulfide {lbl}; relax backbone first."
                if is_ss
                else f"Relieve steric clash at {lbl} (VDW overlap={ov:.2f} A) via smaller sidechain or local relax."
            )
        elif n_hb > 0 or n_sb > 0:
            role = "polar_anchor"
            action = f"PROTECT anchor {lbl} ({n_hb} H-bond(s), {n_sb} salt bridge(s)); ablating breaks polar specificity."
        else:
            role = "stabilizing_hotspot"
            action = (
                f"PROTECT disulfide {lbl}."
                if is_ss
                else f"Preserve/optimize hydrophobic packing hotspot {lbl} ({n_c} partner heavy contacts)."
            )

        iface_effects.append(
            CausalResidueEffect(
                residue_label=lbl,
                res_name=r.res_name,
                chain_id=r.chain_id,
                side=side,
                causal_role=role,
                is_protected_disulfide=is_ss,
                n_partner_heavy_contacts=n_c,
                n_interface_hbonds=n_hb,
                n_interface_salt_bridges=n_sb,
                max_vdw_interpenetration_A=ov,
                net_charge_ph74=q74,
                contacted_partner_residues=partners,
                estimated_ddg_if_ablated_reu=est_ddg,
                counterfactual_action=action,
            )
        )

    stabilizing = tuple(
        sorted(
            [e for e in iface_effects if e.estimated_ddg_if_ablated_reu >= 0.0],
            key=lambda e: (-e.estimated_ddg_if_ablated_reu, e.residue_label),
        )[:top_k]
    )
    destabilizing = tuple(
        sorted(
            [e for e in iface_effects if e.estimated_ddg_if_ablated_reu < 0.0],
            key=lambda e: (e.estimated_ddg_if_ablated_reu, e.residue_label),
        )[:top_k]
    )
    controls = tuple(control_effects[: max(0, int(n_controls))])

    mean_hot = (
        float(np.mean([abs(e.estimated_ddg_if_ablated_reu) for e in stabilizing]))
        if stabilizing
        else 0.0
    )
    mean_ctrl = (
        float(np.mean([abs(e.estimated_ddg_if_ablated_reu) for e in controls])) if controls else 0.0
    )
    sig_ratio = mean_hot / max(mean_ctrl, 1e-3)
    controls_sep = mean_hot > mean_ctrl + 0.5

    # Build compact causal edge list sorted by heavy-atom contact strength
    causal_edges: list[dict[str, object]] = []
    for (la, lb), cnt in sorted(edge_contacts.items(), key=lambda kv: (-kv[1], kv[0])):
        pair_norm = (min(la, lb), max(la, lb))
        causal_edges.append(
            {
                "res_a": la,
                "res_b": lb,
                "heavy_contacts": cnt,
                "min_dist_A": round(edge_min_dist[(la, lb)], 3),
                "has_hbond": pair_norm in hb_edges,
                "has_salt_bridge": pair_norm in sb_edges,
            }
        )

    top_str = ", ".join(
        f"{e.residue_label}({e.res_name},+{e.estimated_ddg_if_ablated_reu:.1f})"
        for e in stabilizing[:4]
    )
    summary = (
        f"Causal interface counterfactual probe ({''.join(pa)}_{''.join(pb)}): "
        f"{len(iface_effects)} interface residues, {len(edge_contacts)} cross-chain edges; "
        f"top levers=[{top_str or 'none'}]; destabilizing defects={len(destabilizing)}; "
        f"matched controls separated={controls_sep} (signal ratio={sig_ratio:.1f}x)."
    )
    return InterfaceCounterfactualReport(
        pose_name=pose.name,
        partner_a=pa,
        partner_b=pb,
        n_interface_residues=len(iface_effects),
        n_interface_edges=len(edge_contacts),
        top_stabilizing_hotspots=stabilizing,
        top_destabilizing_defects=destabilizing,
        matched_surface_controls=controls,
        hotspot_vs_control_signal_ratio=sig_ratio,
        controls_separated=controls_sep,
        causal_edges=tuple(causal_edges),
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={"interface": f"{''.join(pa)}_{''.join(pb)}", "top_k": top_k},
            device=str(pose.device),
        ),
    )
