"""Covalent conjugate & disulfide-safe lockstep sidechain packing (MS-24).

Exposes ``tmol 1.0``'s ``_find_conjugated_groups`` anchor+attachment detection
(N/O-linked glycans, covalent warheads, ADC linkers, sidechain PTMs) and wraps
rotamer packing so covalently attached groups are packed in lockstep with their
anchor sidechain while protecting disulfide cysteines (``CYD``) and auditing
covalent bond preservation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tmol.pose._conjugated_groups import _find_conjugated_groups

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.movers.base import Mover
from demotic.movers.packing import PackRotamersMover, TaskSpec
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import ResidueIndexSelector, ResidueSelector

_GLYCAN_RESNAMES: frozenset[str] = frozenset(
    {"NAG", "MAN", "BMA", "FUC", "GAL", "SIA", "NGA", "GLC", "XYP", "FUL"}
)


@dataclass(frozen=True)
class ConjugatedGroupInfo:
    """One anchor polymer residue plus all blocks covalently conjugated to its sidechain."""

    anchor_residue_idx: int
    anchor_residue_label: str
    anchor_res_name: str
    attached_residue_indices: tuple[int, ...]
    attached_residue_labels: tuple[str, ...]
    attached_res_names: tuple[str, ...]
    n_blocks: int
    n_internal_links: int
    n_external_links: int
    group_kind: str


@dataclass(frozen=True)
class ConjugatePackReport(DemoticReport):
    """Report for conjugate-aware lockstep repacking with covalent bond drift auditing."""

    pose_name: str
    device: str
    n_conjugated_groups: int
    n_disulfide_residues: int
    groups: tuple[ConjugatedGroupInfo, ...]
    protected_disulfide_labels: tuple[str, ...]
    energy_before_reu: float
    energy_after_reu: float
    energy_delta_reu: float
    cuda_noise_floor_reu: float
    max_disulfide_sg_drift_A: float
    provenance: ProvenanceStamp | None = None
    summary: str = ""


def inspect_conjugated_groups(pose: Pose) -> list[ConjugatedGroupInfo]:
    """Detect all covalently conjugated anchor+attachment groups via ``tmol 1.0``."""
    groups = _find_conjugated_groups(pose.pose_stack)
    residues = pose.residues
    out: list[ConjugatedGroupInfo] = []
    for g in groups:
        if g.pose != 0 or not g.blocks:
            continue
        anchor_i = int(g.anchor)
        if not (0 <= anchor_i < len(residues)):
            continue
        anchor_r = residues[anchor_i]
        att_indices = tuple(int(b) for b in g.blocks[1:] if 0 <= int(b) < len(residues))
        att_labels = tuple(residues[i].pdb_label for i in att_indices)
        att_names = tuple(residues[i].res_name for i in att_indices)
        upper_names = {n.strip().upper().split("_", 1)[0] for n in att_names}
        if upper_names & _GLYCAN_RESNAMES:
            kind = "glycan"
        elif upper_names:
            kind = "covalent_ligand_or_ptm"
        else:
            kind = "other"
        out.append(
            ConjugatedGroupInfo(
                anchor_residue_idx=anchor_i,
                anchor_residue_label=anchor_r.pdb_label,
                anchor_res_name=anchor_r.res_name,
                attached_residue_indices=att_indices,
                attached_residue_labels=att_labels,
                attached_res_names=att_names,
                n_blocks=len(g.blocks),
                n_internal_links=len(g.links),
                n_external_links=len(g.external_links),
                group_kind=kind,
            )
        )
    return out


def _disulfide_residue_indices(pose: Pose) -> list[int]:
    """Return 0-based indices of disulfide-bonded cysteines (``CYD`` / SG-SG <= 2.3 A)."""
    arr = pose._atom_array_readonly()
    residues = pose.residues
    sg_coords: list[tuple[int, np.ndarray]] = []
    key_to_idx = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}
    for ai in range(len(arr)):
        if str(arr.atom_name[ai]).strip() == "SG" and str(arr.res_name[ai]).strip() in (
            "CYS",
            "CYD",
        ):
            ridx = key_to_idx.get(
                (str(arr.chain_id[ai]), int(arr.res_id[ai]), str(arr.ins_code[ai]))
            )
            if ridx is not None:
                sg_coords.append((ridx, np.asarray(arr.coord[ai], dtype=np.float64)))
    bonded: set[int] = set()
    for i in range(len(sg_coords)):
        ri, ci = sg_coords[i]
        for j in range(i + 1, len(sg_coords)):
            rj, cj = sg_coords[j]
            if float(np.linalg.norm(ci - cj)) <= 2.35:
                bonded.add(ri)
                bonded.add(rj)
    return sorted(bonded)


def _sg_positions_map(pose: Pose, indices: list[int]) -> dict[int, np.ndarray]:
    if not indices:
        return {}
    wanted = set(indices)
    arr = pose._atom_array_readonly()
    key_to_idx = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    out: dict[int, np.ndarray] = {}
    for ai in range(len(arr)):
        if str(arr.atom_name[ai]).strip() == "SG":
            ridx = key_to_idx.get(
                (str(arr.chain_id[ai]), int(arr.res_id[ai]), str(arr.ins_code[ai]))
            )
            if ridx is not None and ridx in wanted:
                out[ridx] = np.asarray(arr.coord[ai], dtype=np.float64)
    return out


class ConjugateLockstepPacker(Mover):
    """Conjugate-aware and disulfide-preserving rotamer packer powered by ``tmol 1.0``."""

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        repack_selector: ResidueSelector | None = None,
        protect_disulfides: bool = True,
        seed: int = 42,
    ) -> None:
        self.scorefxn = scorefxn
        self.repack_selector = repack_selector
        self.protect_disulfides = bool(protect_disulfides)
        self.seed = int(seed)
        self.last_report: ConjugatePackReport | None = None

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        groups = inspect_conjugated_groups(pose)
        ss_indices = _disulfide_residue_indices(pose)
        ss_labels = tuple(pose.residues[i].pdb_label for i in ss_indices)
        sg_before = _sg_positions_map(pose, ss_indices)

        e_before = float(sfxn.score(pose))
        if self.repack_selector is not None:
            mask = np.asarray(self.repack_selector.apply(pose), dtype=bool).copy()
        else:
            mask = np.ones(pose.n_residues, dtype=bool)

        # Ensure any selected member of a conjugated group brings its entire lockstep unit
        for g in groups:
            unit = [g.anchor_residue_idx, *g.attached_residue_indices]
            if any(mask[i] for i in unit):
                for i in unit:
                    mask[i] = True

        if self.protect_disulfides:
            for i in ss_indices:
                mask[i] = False

        active_idx = [int(i) for i in np.flatnonzero(mask)]
        if active_idx:
            packer = PackRotamersMover(
                sfxn,
                task_spec=TaskSpec(
                    repack_only=True,
                    repack_selector=ResidueIndexSelector(active_idx),
                ),
                seed=self.seed,
            )
            out_pose = packer.apply(pose)
        else:
            out_pose = pose.clone()

        e_after = float(sfxn.score(out_pose))
        sg_after = _sg_positions_map(out_pose, ss_indices)
        max_sg_drift = 0.0
        for ridx, c0 in sg_before.items():
            if ridx in sg_after:
                max_sg_drift = max(max_sg_drift, float(np.linalg.norm(sg_after[ridx] - c0)))

        floor = sfxn.noise_floor_reu(pose)
        prov = capture_provenance(
            pose=pose,
            parameters={
                "protect_disulfides": self.protect_disulfides,
                "seed": self.seed,
                "n_active_residues": len(active_idx),
            },
        )
        self.last_report = ConjugatePackReport(
            pose_name=pose.name,
            device=str(pose.device),
            n_conjugated_groups=len(groups),
            n_disulfide_residues=len(ss_indices),
            groups=tuple(groups),
            protected_disulfide_labels=ss_labels,
            energy_before_reu=e_before,
            energy_after_reu=e_after,
            energy_delta_reu=e_after - e_before,
            cuda_noise_floor_reu=floor,
            max_disulfide_sg_drift_A=max_sg_drift,
            provenance=prov,
            summary=(
                f"ConjugateLockstepPack `{pose.name}` ({pose.device}): "
                f"groups={len(groups)}, protected_disulfides={len(ss_indices)}, "
                f"{e_before:.2f} -> {e_after:.2f} REU (dE={e_after - e_before:+.2f}, "
                f"max_SG_drift={max_sg_drift:.4f} A)."
            ),
        )
        return out_pose


def pack_conjugated_groups(
    pose: Pose,
    *,
    scorefxn: ScoreFunction | None = None,
    repack_selector: ResidueSelector | None = None,
    protect_disulfides: bool = True,
    seed: int = 42,
) -> tuple[Pose, ConjugatePackReport]:
    """Run ``ConjugateLockstepPacker`` and return ``(packed_pose, ConjugatePackReport)``."""
    packer = ConjugateLockstepPacker(
        scorefxn=scorefxn,
        repack_selector=repack_selector,
        protect_disulfides=protect_disulfides,
        seed=seed,
    )
    out = packer.apply(pose)
    if packer.last_report is None:
        raise RuntimeError("ConjugateLockstepPacker.apply() did not populate last_report.")
    return out, packer.last_report


__all__ = [
    "ConjugateLockstepPacker",
    "ConjugatePackReport",
    "ConjugatedGroupInfo",
    "inspect_conjugated_groups",
    "pack_conjugated_groups",
]
