"""Batched GPU Mutational Scanning: Computational Alanine Scanning & Site Saturation Mutagenesis.

Follows rigorous ΔΔG best practices (Kortemme & Baker 2002; Barlow et al. 2018;
tmol interface scanning workflow):
- Packs ALL requested mutations AND an independently repacked WT control for EVERY
  site simultaneously inside a single fused GPU ``PoseBatch`` using identical local
  repacking shells (preventing asymmetric-sampling bias!).
- Repeats across ``n_replicates`` stochastic packer seeds to report mean ΔΔG,
  standard deviation, and 95% confidence interval — never presenting a single
  stochastic pack as ground truth.
- Supports both ``mode='binding'`` (ΔΔG_bind across an interface) and
  ``mode='stability'`` (ΔΔG_fold monomer folding stability).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import tmol
import torch
from tmol import PackerPalette, PackerTask, PoseStackBuilder
from tmol.ops import calculate_block_pair_ddg
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import _parse_interface_spec
from demotic.core.pose import Pose
from demotic.movers.packing import _resolve_residue_index, _to_aa3
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import (
    ChainSelector,
    InterfaceSelector,
    NeighborhoodSelector,
    ResidueIndexSelector,
    ResidueSelector,
)
from demotic.types import AA3_TO_AA1, CANONICAL_AA1

ScanMode = Literal["binding", "stability"]


@dataclass(frozen=True)
class MutationScanResult:
    """Statistical ΔΔG result for a single point mutation (positive = destabilizing)."""

    residue_index: int
    pdb_label: str
    wt_aa: str
    mut_aa: str
    mode: ScanMode
    ddg_mean: float
    ddg_std: float
    ddg_ci95: float
    wt_mean: float
    mut_mean: float
    n_replicates: int

    @property
    def is_hotspot(self) -> bool:
        """Standard Kortemme & Baker hotspot threshold: ΔΔG >= +1.0 REU."""
        return self.ddg_mean >= 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "residue_index": self.residue_index,
            "pdb_label": self.pdb_label,
            "wt_aa": self.wt_aa,
            "mut_aa": self.mut_aa,
            "mode": self.mode,
            "ddg_mean": self.ddg_mean,
            "ddg_std": self.ddg_std,
            "ddg_ci95": self.ddg_ci95,
            "wt_mean": self.wt_mean,
            "mut_mean": self.mut_mean,
            "n_replicates": self.n_replicates,
            "is_hotspot": self.is_hotspot,
        }


def _disulfide_residue_indices(pose: Pose) -> set[int]:
    """Return 0-based residue indices involved in covalent disulfides (tmol CYD block or SG-SG bond)."""
    indices: set[int] = set()
    for bond in find_disulfides(pose):
        indices.add(int(bond.res_i))
        indices.add(int(bond.res_j))
    ps = pose.pose_stack
    pbt = ps.packed_block_types
    bt_inds = ps.block_type_ind[0].detach().cpu().tolist()
    for idx in range(min(pose.n_residues, len(bt_inds))):
        bt_i = int(bt_inds[idx])
        if 0 <= bt_i < len(pbt.active_block_types):
            bt = pbt.active_block_types[bt_i]
            if str(bt.name3).upper() == "CYD" or str(bt.name).upper().startswith("CYD"):
                indices.add(idx)
    return indices


def _run_batched_mutations(
    pose: Pose,
    requests: list[tuple[int, str]],  # list of (res_idx, target_aa3)
    *,
    mode: ScanMode,
    interface: str | tuple[Sequence[str], Sequence[str]] | None,
    scorefxn: ScoreFunction | None,
    shell_radius: float,
    n_replicates: int,
    seed: int,
) -> list[MutationScanResult]:
    """Execute batched GPU packing for ``requests`` + matched independent WT controls."""
    if not requests:
        return []
    if mode == "binding" and interface is None:
        raise ValueError("interface must be specified when mode='binding'.")

    # Fail loud with an actionable message if any requested mutation targets a covalent CYD disulfide
    disulfide_idxs = _disulfide_residue_indices(pose)
    bad_cyd = [
        f"{pose.residues[r_idx].pdb_label} (CYD -> {aa3})"
        for r_idx, aa3 in requests
        if r_idx in disulfide_idxs and aa3 != "CYS"
    ]
    if bad_cyd:
        raise ValueError(
            f"Cannot mutate disulfide-bonded cysteine(s) {bad_cyd[:8]} via PackerTask: "
            "covalent CYD blocks cannot switch residue identity without first reducing the disulfide bond. "
            "Pass skip_disulfides=True (default in AlanineScanner) or exclude these residues."
        )

    sfxn = scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
    dev = pose.device
    residues = pose.residues

    # Precompute partner masks if binding mode
    partner_a_mask: np.ndarray | None = None
    partner_b_mask: np.ndarray | None = None
    if mode == "binding":
        if interface is None:
            raise ValueError("mode='binding' requires an explicit `interface` specification.")
        pa, pb = _parse_interface_spec(pose, interface)
        partner_a_mask = ChainSelector(pa).apply(pose)
        partner_b_mask = ChainSelector(pb).apply(pose)

    # Precompute unique local packing shells per site index
    unique_sites = sorted({r_idx for r_idx, _ in requests})
    site_shells: dict[int, np.ndarray] = {}
    for r_idx in unique_sites:
        shell = NeighborhoodSelector(
            ResidueIndexSelector([r_idx]),
            radius=shell_radius,
            include_focus=True,
        ).apply(pose)
        site_shells[r_idx] = shell

    # Build batch layout: [WT_site_0, ..., WT_site_{U-1}, MUT_0, ..., MUT_{M-1}]
    site_to_wt_pose = {r_idx: i for i, r_idx in enumerate(unique_sites)}
    n_wt = len(unique_sites)
    n_mut = len(requests)
    n_total = n_wt + n_mut

    base_stack = PoseStackBuilder.from_poses([pose.pose_stack] * n_total, dev)
    max_blocks = base_stack.max_n_blocks
    n_res = pose.n_residues

    # Build local shell masks & mutation masks across the entire batch
    shell_tensor = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)
    mut_tensor = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)

    for wt_i, r_idx in enumerate(unique_sites):
        shell_tensor[wt_i, :n_res] = torch.as_tensor(site_shells[r_idx], device=dev)

    # Group mutations by target AA3 so we can apply restrict_absent_name3s cleanly per AA3
    by_aa3: dict[str, list[tuple[int, int]]] = {}
    for req_i, (r_idx, aa3) in enumerate(requests):
        p_idx = n_wt + req_i
        shell_tensor[p_idx, :n_res] = torch.as_tensor(site_shells[r_idx], device=dev)
        mut_tensor[p_idx, r_idx] = True
        by_aa3.setdefault(aa3, []).append((p_idx, r_idx))

    # Build tmol PackerTask once (re-used across replicates with distinct seeds)
    task = PackerTask(base_stack, PackerPalette())
    task.disable_packing_by_block_mask(~shell_tensor)
    task.restrict_to_repacking(~mut_tensor)
    for aa3, positions in by_aa3.items():
        aa_mask = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)
        for p_idx, r_idx in positions:
            aa_mask[p_idx, r_idx] = True
        task.restrict_absent_name3s({aa3}, aa_mask)

    task.add_conformer_sampler(create_dunbrack_sampler_from_database(pose.param_db, dev))
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())

    tmol_sfxn = sfxn._sfxn_for(pose)

    # Pre-build partner tensors for binding mode
    t_pa: torch.Tensor | None = None
    t_pb: torch.Tensor | None = None
    if mode == "binding":
        if partner_a_mask is None or partner_b_mask is None:
            raise RuntimeError("Partner masks were not initialized for mode='binding'.")
        t_pa = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)
        t_pb = torch.zeros((n_total, max_blocks), dtype=torch.bool, device=dev)
        t_pa[:, :n_res] = torch.as_tensor(partner_a_mask, device=dev)
        t_pb[:, :n_res] = torch.as_tensor(partner_b_mask, device=dev)

    rep_wt_vals = np.zeros((n_replicates, n_mut), dtype=np.float64)
    rep_mut_vals = np.zeros((n_replicates, n_mut), dtype=np.float64)

    for rep in range(n_replicates):
        packed_batch = tmol.pack_rotamers(
            base_stack,
            tmol_sfxn,
            task,
            seed=seed + 7919 * rep,
            n_anneal_trajectories=128,
        )
        with torch.no_grad():
            if mode == "binding" and t_pa is not None and t_pb is not None:
                scores_t = calculate_block_pair_ddg(
                    packed_batch,
                    t_pa,
                    t_pb,
                    sfxn=tmol_sfxn,
                    sum_terms=True,
                    minimize=False,
                    pack=False,
                )
            else:
                scorer = tmol_sfxn.render_whole_pose_scoring_module(packed_batch)
                scores_t = scorer(packed_batch.coords)

        if isinstance(scores_t, tuple):
            scores_t = scores_t[0]
        scores_np = scores_t.detach().cpu().numpy().astype(np.float64)
        for req_i, (r_idx, _) in enumerate(requests):
            rep_wt_vals[rep, req_i] = scores_np[site_to_wt_pose[r_idx]]
            rep_mut_vals[rep, req_i] = scores_np[n_wt + req_i]

    results: list[MutationScanResult] = []
    for req_i, (r_idx, aa3) in enumerate(requests):
        wt_arr = rep_wt_vals[:, req_i]
        mut_arr = rep_mut_vals[:, req_i]
        ddg_arr = mut_arr - wt_arr
        ddg_mean = float(ddg_arr.mean())
        ddg_std = float(ddg_arr.std(ddof=1)) if n_replicates > 1 else 0.0
        ddg_ci95 = 1.96 * ddg_std / float(np.sqrt(n_replicates)) if n_replicates > 1 else 0.0
        res_info = residues[r_idx]
        results.append(
            MutationScanResult(
                residue_index=r_idx,
                pdb_label=res_info.pdb_label,
                wt_aa=res_info.aa1,
                mut_aa=AA3_TO_AA1[aa3],
                mode=mode,
                ddg_mean=ddg_mean,
                ddg_std=ddg_std,
                ddg_ci95=ddg_ci95,
                wt_mean=float(wt_arr.mean()),
                mut_mean=float(mut_arr.mean()),
                n_replicates=n_replicates,
            )
        )
    return results


class AlanineScanner:
    """Batched GPU computational alanine scanning for hotspot discovery (ΔΔG_bind or ΔΔG_fold)."""

    def __init__(
        self,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        selector: ResidueSelector | None = None,
        mode: ScanMode = "binding",
        scorefxn: ScoreFunction | None = None,
        shell_radius: float = 6.0,
        n_replicates: int = 3,
        skip_gly_pro_ala: bool = True,
        skip_disulfides: bool = True,
        seed: int = 42,
    ) -> None:
        self.interface = interface
        self.selector = selector
        self.mode: ScanMode = mode
        self.scorefxn = scorefxn
        self.shell_radius = float(shell_radius)
        self.n_replicates = max(1, int(n_replicates))
        self.skip_gly_pro_ala = skip_gly_pro_ala
        self.skip_disulfides = skip_disulfides
        self.seed = int(seed)
        self.last_skipped_disulfides: tuple[str, ...] = ()

    def scan(self, pose: Pose) -> list[MutationScanResult]:
        """Run batched alanine scan and return results sorted by descending ΔΔG (hotspots first)."""
        if self.selector is not None:
            mask = self.selector.apply(pose)
        elif self.mode == "binding" and self.interface is not None:
            pa, pb = _parse_interface_spec(pose, self.interface)
            mask = InterfaceSelector(pa, pb, cutoff=8.0).apply(pose)
        else:
            mask = np.ones(pose.n_residues, dtype=bool)

        skip_set = {"GLY", "PRO", "ALA"} if self.skip_gly_pro_ala else {"ALA"}
        disulfide_idxs = _disulfide_residue_indices(pose) if self.skip_disulfides else set()
        skipped_ds: list[str] = []
        requests: list[tuple[int, str]] = []
        for idx in np.flatnonzero(mask):
            i = int(idx)
            res = pose.residues[i]
            if not res.is_polymer or res.res_name in skip_set:
                continue
            if i in disulfide_idxs:
                skipped_ds.append(res.pdb_label)
                continue
            requests.append((i, "ALA"))
        self.last_skipped_disulfides = tuple(skipped_ds)

        results = _run_batched_mutations(
            pose,
            requests,
            mode=self.mode,
            interface=self.interface,
            scorefxn=self.scorefxn,
            shell_radius=self.shell_radius,
            n_replicates=self.n_replicates,
            seed=self.seed,
        )
        return sorted(results, key=lambda r: r.ddg_mean, reverse=True)


class SiteSaturationScanner:
    """Batched GPU site-saturation mutagenesis (all 20 canonical AAs) at target site(s)."""

    def __init__(
        self,
        sites: Sequence[int | str],
        *,
        allowed_aas: Sequence[str] = CANONICAL_AA1,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        mode: ScanMode = "stability",
        scorefxn: ScoreFunction | None = None,
        shell_radius: float = 6.0,
        n_replicates: int = 3,
        seed: int = 42,
    ) -> None:
        self.sites = list(sites)
        self.allowed_aa3 = [_to_aa3(a) for a in allowed_aas]
        self.interface = interface
        self.mode: ScanMode = mode
        self.scorefxn = scorefxn
        self.shell_radius = float(shell_radius)
        self.n_replicates = max(1, int(n_replicates))
        self.seed = int(seed)

    def scan(self, pose: Pose) -> list[MutationScanResult]:
        """Evaluate every allowed mutation at every requested site in one GPU batch."""
        requests: list[tuple[int, str]] = []
        for site in self.sites:
            idx = _resolve_residue_index(pose, site)
            for aa3 in self.allowed_aa3:
                requests.append((idx, aa3))

        results = _run_batched_mutations(
            pose,
            requests,
            mode=self.mode,
            interface=self.interface,
            scorefxn=self.scorefxn,
            shell_radius=self.shell_radius,
            n_replicates=self.n_replicates,
            seed=self.seed,
        )
        # Sort by most stabilizing (lowest / most negative ΔΔG) first
        return sorted(results, key=lambda r: r.ddg_mean)
