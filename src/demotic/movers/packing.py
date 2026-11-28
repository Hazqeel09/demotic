"""Side-chain rotamer packing and mutagenesis movers backed by tmol's Dunbrack 2010 packer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import tmol
import torch
from tmol import PackerPalette, PackerTask
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)

from demotic.core.batch import PoseBatch
from demotic.core.pose import Pose
from demotic.movers.base import Mover
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import (
    NeighborhoodSelector,
    ResidueIndexSelector,
    ResidueSelector,
)
from demotic.types import AA1_TO_AA3, CANONICAL_AA3


def _to_aa3(aa: str) -> str:
    tok = aa.strip().upper()
    if len(tok) == 1 and tok in AA1_TO_AA3:
        return AA1_TO_AA3[tok]
    if tok in CANONICAL_AA3:
        return tok
    raise ValueError(
        f"Invalid amino acid {aa!r}; expected a canonical 1-letter or 3-letter code."
    )


def _resolve_residue_index(pose: Pose, target: int | str) -> int:
    if isinstance(target, (int, np.integer)):
        idx = int(target)
        if idx < 0:
            idx += pose.n_residues
        if not (0 <= idx < pose.n_residues):
            raise IndexError(
                f"Residue index {target} out of range for pose with {pose.n_residues} residues."
            )
        return idx
    if isinstance(target, str):
        ch, rnum, ic = ResidueIndexSelector._parse_pdb_label(target)
        return pose.residue_index(ch, rnum, ic)
    raise TypeError(f"Unsupported residue specifier type: {type(target).__name__}")


@dataclass
class TaskSpec:
    """Declarative specification for side-chain packing and sequence design.

    Replaces Rosetta's imperative ``TaskFactory`` + ``TaskOperation`` boilerplate
    with clean selector-based configuration.
    """

    repack_only: bool = True
    design_selector: ResidueSelector | None = None
    repack_selector: ResidueSelector | None = None
    fixed_selector: ResidueSelector | None = None
    allowed_aas: Mapping[int | str, Sequence[str]] | None = None
    include_current: bool = True
    expand_chi1: bool = False
    expand_chi2: bool = False

    def build_task(self, pose: Pose) -> PackerTask:
        """Build a configured ``tmol.PackerTask`` for a single ``Pose``."""
        ps = pose.pose_stack
        dev = pose.device
        palette = PackerPalette()
        task = PackerTask(ps, palette)

        n_res = pose.n_residues
        max_blocks = ps.max_n_blocks

        # Determine per-residue state: design vs repack vs fixed
        design_mask = np.zeros(n_res, dtype=bool)
        if not self.repack_only:
            design_mask = (
                self.design_selector.apply(pose)
                if self.design_selector is not None
                else np.ones(n_res, dtype=bool)
            )
        elif self.design_selector is not None:
            design_mask = self.design_selector.apply(pose)

        if self.repack_selector is not None:
            repack_mask = self.repack_selector.apply(pose) & (~design_mask)
        else:
            repack_mask = ~design_mask

        fixed_mask = (
            self.fixed_selector.apply(pose)
            if self.fixed_selector is not None
            else np.zeros(n_res, dtype=bool)
        )
        design_mask = design_mask & (~fixed_mask)
        repack_mask = repack_mask & (~fixed_mask)
        disable_mask = (~design_mask) & (~repack_mask)

        # Apply monotonic tmol task restrictions
        if np.any(disable_mask):
            t_dis = torch.zeros((1, max_blocks), dtype=torch.bool, device=dev)
            t_dis[0, :n_res] = torch.as_tensor(disable_mask, device=dev)
            task.disable_packing_by_block_mask(t_dis)

        if not np.any(design_mask):
            task.restrict_to_repacking()
        elif np.any(repack_mask):
            t_rep = torch.zeros((1, max_blocks), dtype=torch.bool, device=dev)
            t_rep[0, :n_res] = torch.as_tensor(repack_mask, device=dev)
            task.restrict_to_repacking(t_rep)

        if self.allowed_aas:
            for target, aas in self.allowed_aas.items():
                idx = _resolve_residue_index(pose, target)
                allowed3 = {_to_aa3(a) for a in aas}
                t_pos = torch.zeros((1, max_blocks), dtype=torch.bool, device=dev)
                t_pos[0, idx] = True
                task.restrict_absent_name3s(allowed3, t_pos)

        # Attach rotamer conformer samplers
        dun_sampler = create_dunbrack_sampler_from_database(pose.param_db, dev)
        task.add_conformer_sampler(dun_sampler)
        task.add_conformer_sampler(FixedAAChiSampler())
        if self.include_current:
            task.add_conformer_sampler(IncludeCurrentSampler())

        if self.expand_chi1:
            task.or_expand_chi(1)
        if self.expand_chi2:
            task.or_expand_chi(2)

        return task


class PackRotamersMover(Mover):
    """GPU/CPU Dunbrack 2010 rotamer packer and fixed-backbone sequence designer."""

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        task_spec: TaskSpec | None = None,
        seed: int | None = 42,
        n_trajectories: int = 128,
    ) -> None:
        self.scorefxn = scorefxn
        self.task_spec = task_spec or TaskSpec(repack_only=True)
        self.seed = seed
        self.n_trajectories = int(n_trajectories)

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        task = self.task_spec.build_task(pose)
        packed_ps = tmol.pack_rotamers(
            pose.pose_stack,
            sfxn._sfxn_for(pose),
            task,
            seed=self.seed,
            n_anneal_trajectories=self.n_trajectories,
        )
        return pose.with_pose_stack(packed_ps)

    def apply_batch(self, batch: PoseBatch) -> PoseBatch:
        """Repack an entire ``PoseBatch`` simultaneously when task is uniform repacking."""
        if (
            self.task_spec.repack_only
            and self.task_spec.design_selector is None
            and self.task_spec.repack_selector is None
            and self.task_spec.fixed_selector is None
            and not self.task_spec.allowed_aas
        ):
            sfxn = self.scorefxn or ScoreFunction.beta2016(
                device=batch.device, param_db=batch.param_db
            )
            ps = batch.pose_stack
            palette = PackerPalette()
            task = PackerTask(ps, palette)
            task.restrict_to_repacking()
            task.add_conformer_sampler(
                create_dunbrack_sampler_from_database(batch.param_db, batch.device)
            )
            task.add_conformer_sampler(FixedAAChiSampler())
            if self.task_spec.include_current:
                task.add_conformer_sampler(IncludeCurrentSampler())
            packed_ps = tmol.pack_rotamers(
                ps,
                sfxn._sfxn_for(batch),
                task,
                seed=self.seed,
                n_anneal_trajectories=self.n_trajectories,
            )
            return PoseBatch(packed_ps, names=batch.names, param_db=batch.param_db)
        return super().apply_batch(batch)


class MutateResidueMover(Mover):
    """Point mutation at a single site with optional local shell repacking."""

    def __init__(
        self,
        target: int | str,
        new_aa: str,
        *,
        repack_radius: float = 0.0,
        scorefxn: ScoreFunction | None = None,
        seed: int | None = 42,
    ) -> None:
        self.target = target
        self.new_aa3 = _to_aa3(new_aa)
        self.repack_radius = float(repack_radius)
        self.scorefxn = scorefxn
        self.seed = seed

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        idx = _resolve_residue_index(pose, self.target)
        mut_ps = tmol.mutate_residue(
            pose.pose_stack,
            0,
            idx,
            self.new_aa3,
            score_function=sfxn._sfxn_for(pose),
            param_db=pose.param_db,
            seed=self.seed,
        )
        mut_pose = pose.with_pose_stack(mut_ps)

        if self.repack_radius > 0.0:
            shell_sel = NeighborhoodSelector(
                ResidueIndexSelector([idx]),
                radius=self.repack_radius,
                include_focus=True,
            )
            packer = PackRotamersMover(
                scorefxn=sfxn,
                task_spec=TaskSpec(repack_only=True, repack_selector=shell_sel),
                seed=self.seed,
            )
            mut_pose = packer.apply(mut_pose)
        return mut_pose


class MutateSequenceMover(Mover):
    """Threads a complete 1-letter amino-acid sequence onto an existing backbone."""

    def __init__(
        self,
        sequence: str,
        *,
        scorefxn: ScoreFunction | None = None,
        seed: int | None = 42,
    ) -> None:
        cleaned = sequence.strip().upper().replace("/", "")
        if not cleaned:
            raise ValueError("Target sequence cannot be empty.")
        for ch in cleaned:
            _to_aa3(ch)
        self.sequence = cleaned
        self.scorefxn = scorefxn
        self.seed = seed

    def apply(self, pose: Pose) -> Pose:
        if len(self.sequence) != pose.n_residues:
            raise ValueError(
                f"Sequence length mismatch: target has {len(self.sequence)} residues, "
                f"pose has {pose.n_residues} residues."
            )
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        mut_ps = tmol.mutate_to_sequence(
            pose.pose_stack,
            0,
            self.sequence,
            score_function=sfxn._sfxn_for(pose),
            param_db=pose.param_db,
            seed=self.seed,
        )
        return pose.with_pose_stack(mut_ps)
