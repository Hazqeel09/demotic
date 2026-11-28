"""Symmetric homo-oligomer design: tied mutations & batched GPU symmetric alanine scanning.

Ensures identical sequence edits and symmetric packing shells across all subunits
of cyclic/dihedral homo-oligomers (C2, C3, Cn, Dn — e.g. HIV-1 protease dimer,
designed symmetric binders, nanocages).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import tmol
import torch
from tmol import PackerPalette, PackerTask, PoseStackBuilder
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)

from demotic.core.pose import Pose
from demotic.movers.base import Mover
from demotic.movers.packing import PackRotamersMover, TaskSpec, _to_aa3
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import NeighborhoodSelector, ResidueIndexSelector
from demotic.types import AA3_TO_AA1


@dataclass(frozen=True)
class SymmetrySpec:
    """Defines symmetry-equivalent residue groups across homo-oligomer subunits."""

    chains: tuple[str, ...]
    # groups[k] = tuple of 0-based Pose residue indices corresponding to subunit position k
    groups: tuple[tuple[int, ...], ...]

    @property
    def n_subunits(self) -> int:
        return len(self.chains)

    @property
    def subunit_length(self) -> int:
        return len(self.groups)

    @classmethod
    def from_pose(
        cls,
        pose: Pose,
        chains: Sequence[str] | None = None,
        *,
        require_identical_sequence: bool = True,
    ) -> SymmetrySpec:
        """Build a ``SymmetrySpec`` pairing polymer residues by relative position across chains."""
        target_chains = tuple(chains) if chains is not None else tuple(pose.chains)
        if len(target_chains) < 2:
            raise ValueError(
                f"Symmetry requires at least 2 chains; got {target_chains}."
            )

        by_chain: list[list[int]] = []
        seqs: list[str] = []
        for ch in target_chains:
            res = [r for r in pose.residues if r.chain_id == ch and r.is_polymer]
            if not res:
                raise ValueError(f"Chain {ch!r} has zero polymer residues in Pose.")
            by_chain.append([r.index for r in res])
            seqs.append("".join(r.aa1 for r in res))

        lengths = {len(lst) for lst in by_chain}
        if len(lengths) != 1:
            raise ValueError(
                f"Symmetric chains must have equal polymer lengths; got "
                f"{dict(zip(target_chains, [len(x) for x in by_chain], strict=True))}."
            )
        if require_identical_sequence and len(set(seqs)) != 1:
            raise ValueError(
                "Symmetric chains do not have identical sequences. "
                "Pass require_identical_sequence=False to align heteromeric positions explicitly."
            )

        n_pos = len(by_chain[0])
        groups = tuple(
            tuple(by_chain[c][pos] for c in range(len(target_chains)))
            for pos in range(n_pos)
        )
        return cls(chains=target_chains, groups=groups)


@dataclass(frozen=True)
class SymmetricScanResult:
    """Symmetric mutational ΔΔG across all tied subunits."""

    subunit_position: int
    pdb_labels: tuple[str, ...]
    wt_aa: str
    mut_aa: str
    n_subunits: int
    ddg_total_mean: float
    ddg_total_std: float
    ddg_per_subunit_mean: float
    n_replicates: int

    def to_dict(self) -> dict[str, object]:
        return {
            "subunit_position": self.subunit_position,
            "pdb_labels": list(self.pdb_labels),
            "wt_aa": self.wt_aa,
            "mut_aa": self.mut_aa,
            "n_subunits": self.n_subunits,
            "ddg_total_mean": round(self.ddg_total_mean, 3),
            "ddg_total_std": round(self.ddg_total_std, 3),
            "ddg_per_subunit_mean": round(self.ddg_per_subunit_mean, 3),
            "n_replicates": self.n_replicates,
        }


class SymmetricMutateMover(Mover):
    """Mutates a residue position identically across all symmetry-equivalent subunits."""

    def __init__(
        self,
        symmetry: SymmetrySpec,
        subunit_position: int,
        new_aa: str,
        *,
        repack_radius: float = 6.0,
        scorefxn: ScoreFunction | None = None,
        seed: int | None = 42,
    ) -> None:
        if not (0 <= subunit_position < symmetry.subunit_length):
            raise IndexError(
                f"subunit_position {subunit_position} out of range [0, {symmetry.subunit_length})."
            )
        self.symmetry = symmetry
        self.subunit_position = int(subunit_position)
        self.new_aa3 = _to_aa3(new_aa)
        self.repack_radius = float(repack_radius)
        self.scorefxn = scorefxn
        self.seed = seed

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        tied_indices = self.symmetry.groups[self.subunit_position]
        current_ps = pose.pose_stack
        tmol_sfxn = sfxn._sfxn_for(pose)

        for r_idx in tied_indices:
            current_ps = tmol.mutate_residue(
                current_ps,
                0,
                r_idx,
                self.new_aa3,
                score_function=tmol_sfxn,
                param_db=pose.param_db,
                seed=self.seed,
            )
        out_pose = pose.with_pose_stack(current_ps)

        if self.repack_radius > 0.0:
            shell = NeighborhoodSelector(
                ResidueIndexSelector(tied_indices),
                radius=self.repack_radius,
                include_focus=True,
            )
            out_pose = PackRotamersMover(
                sfxn,
                task_spec=TaskSpec(repack_only=True, repack_selector=shell),
                seed=self.seed,
            ).apply(out_pose)
        return out_pose


class SymmetricAlanineScanner:
    """Batched GPU symmetric alanine scanning across homo-oligomer positions with matched WT controls."""

    def __init__(
        self,
        symmetry: SymmetrySpec,
        *,
        subunit_positions: Sequence[int] | None = None,
        scorefxn: ScoreFunction | None = None,
        shell_radius: float = 6.0,
        n_replicates: int = 3,
        skip_gly_pro_ala: bool = True,
        seed: int = 42,
    ) -> None:
        self.symmetry = symmetry
        self.subunit_positions = (
            list(subunit_positions)
            if subunit_positions is not None
            else list(range(symmetry.subunit_length))
        )
        self.scorefxn = scorefxn
        self.shell_radius = float(shell_radius)
        self.n_replicates = max(1, int(n_replicates))
        self.skip_gly_pro_ala = skip_gly_pro_ala
        self.seed = int(seed)

    def scan(self, pose: Pose) -> list[SymmetricScanResult]:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        dev = pose.device
        residues = pose.residues
        skip_set = {"GLY", "PRO", "ALA"} if self.skip_gly_pro_ala else {"ALA"}

        active_positions: list[int] = []
        for pos in self.subunit_positions:
            grp = self.symmetry.groups[pos]
            if residues[grp[0]].res_name in skip_set:
                continue
            active_positions.append(pos)

        if not active_positions:
            return []

        n_pos = len(active_positions)
        # Batch layout: [WT_0..WT_{n-1}, MUT_0..MUT_{n-1}]
        n_total = 2 * n_pos
        base_stack = PoseStackBuilder.from_poses([pose.pose_stack] * n_total, dev)
        max_blocks = base_stack.max_n_blocks
        n_res = pose.n_residues

        shell_t = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)
        mut_t = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)

        for i, pos in enumerate(active_positions):
            grp = self.symmetry.groups[pos]
            shell_mask = NeighborhoodSelector(
                ResidueIndexSelector(grp),
                radius=self.shell_radius,
                include_focus=True,
            ).apply(pose)
            t_shell = torch.as_tensor(shell_mask, device=dev)
            shell_t[i, :n_res] = t_shell
            shell_t[n_pos + i, :n_res] = t_shell
            for r_idx in grp:
                mut_t[n_pos + i, r_idx] = True

        task = PackerTask(base_stack, PackerPalette())
        task.disable_packing_by_block_mask(~shell_t)
        task.restrict_to_repacking(~mut_t)
        task.restrict_absent_name3s({"ALA"}, mut_t)
        task.add_conformer_sampler(create_dunbrack_sampler_from_database(pose.param_db, dev))
        task.add_conformer_sampler(FixedAAChiSampler())
        task.add_conformer_sampler(IncludeCurrentSampler())

        tmol_sfxn = sfxn._sfxn_for(pose)
        ddg_reps = np.zeros((self.n_replicates, n_pos), dtype=np.float64)

        for rep in range(self.n_replicates):
            packed = tmol.pack_rotamers(
                base_stack,
                tmol_sfxn,
                task,
                seed=self.seed + 7919 * rep,
                n_anneal_trajectories=128,
            )
            with torch.no_grad():
                scorer = tmol_sfxn.render_whole_pose_scoring_module(packed)
                scores = scorer(packed.coords).detach().cpu().numpy().astype(np.float64)
            ddg_reps[rep] = scores[n_pos:] - scores[:n_pos]

        out: list[SymmetricScanResult] = []
        for i, pos in enumerate(active_positions):
            grp = self.symmetry.groups[pos]
            vals = ddg_reps[:, i]
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1)) if self.n_replicates > 1 else 0.0
            out.append(
                SymmetricScanResult(
                    subunit_position=pos,
                    pdb_labels=tuple(residues[r].pdb_label for r in grp),
                    wt_aa=residues[grp[0]].aa1,
                    mut_aa=AA3_TO_AA1["ALA"],
                    n_subunits=self.symmetry.n_subunits,
                    ddg_total_mean=mean_v,
                    ddg_total_std=std_v,
                    ddg_per_subunit_mean=mean_v / self.symmetry.n_subunits,
                    n_replicates=self.n_replicates,
                )
            )
        return sorted(out, key=lambda r: r.ddg_total_mean, reverse=True)
