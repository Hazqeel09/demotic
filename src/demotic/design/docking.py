"""GPU-accelerated local protein–protein docking refinement protocol (successor to RosettaDock local_refine)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from demotic.analysis.interface import InterfaceAnalyzer, _parse_interface_spec
from demotic.analysis.metrics import compute_dockq
from demotic.core.pose import Pose
from demotic.movers.base import MonteCarloMover
from demotic.movers.geometry import RigidBodyPerturbMover
from demotic.movers.packing import PackRotamersMover, TaskSpec
from demotic.movers.relax import CartesianMinMover
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import ChainSelector, InterfaceSelector


@dataclass(frozen=True)
class DockingDecoy:
    """Single refined docking trajectory output with energetic and structural quality metrics."""

    decoy_id: int
    pose: Pose
    total_score: float
    dG_separated: float
    dG_cross: float
    sc_value: float
    dSASA_int: float
    interface_hbonds: int
    irmsd_to_ref: float
    lrmsd_to_ref: float
    dockq_to_ref: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "decoy_id": self.decoy_id,
            "total_score": round(self.total_score, 3),
            "dG_separated": round(self.dG_separated, 3),
            "dG_cross": round(self.dG_cross, 3),
            "sc_value": round(self.sc_value, 4),
            "dSASA_int": round(self.dSASA_int, 1),
            "interface_hbonds": self.interface_hbonds,
            "irmsd_to_ref": round(self.irmsd_to_ref, 3),
            "lrmsd_to_ref": round(self.lrmsd_to_ref, 3),
            "dockq_to_ref": round(self.dockq_to_ref, 4),
        }


@dataclass(frozen=True)
class DockingResult:
    """Ranked multi-trajectory local docking refinement ensemble with binding-funnel diagnostics."""

    interface: str
    decoys: list[DockingDecoy]  # sorted by ascending dG_separated (best first)
    funnel_spearman_r: float | None  # Spearman correlation(iRMSD, dG_separated); positive = good funnel

    @property
    def best(self) -> DockingDecoy:
        return self.decoys[0]

    def to_dict(self) -> dict[str, object]:
        return {
            "interface": self.interface,
            "n_decoys": len(self.decoys),
            "funnel_spearman_r": (
                round(self.funnel_spearman_r, 4) if self.funnel_spearman_r is not None else None
            ),
            "decoys": [d.to_dict() for d in self.decoys],
        }


class DockingRefiner:
    """Local rigid-body Monte Carlo + interface side-chain repack + Cartesian minimization protocol."""

    def __init__(
        self,
        interface: str | tuple[Sequence[str], Sequence[str]],
        *,
        n_decoys: int = 4,
        init_translation_std: float = 0.8,
        init_rotation_deg: float = 5.0,
        mc_steps: int = 3,
        mc_translation_std: float = 0.25,
        mc_rotation_deg: float = 2.0,
        mc_temperature: float = 0.8,
        min_max_iter: int = 60,
        scorefxn: ScoreFunction | None = None,
        seed: int = 42,
    ) -> None:
        if n_decoys < 1:
            raise ValueError(f"n_decoys must be >= 1, got {n_decoys}.")
        self.interface = interface
        self.n_decoys = int(n_decoys)
        self.init_translation_std = float(init_translation_std)
        self.init_rotation_deg = float(init_rotation_deg)
        self.mc_steps = int(mc_steps)
        self.mc_translation_std = float(mc_translation_std)
        self.mc_rotation_deg = float(mc_rotation_deg)
        self.mc_temperature = float(mc_temperature)
        self.min_max_iter = int(min_max_iter)
        self.scorefxn = scorefxn
        self.seed = int(seed)

    def run(self, pose: Pose, *, reference: Pose | None = None) -> DockingResult:
        """Generate and rank ``n_decoys`` locally refined docked conformations."""
        pa, pb = _parse_interface_spec(pose, self.interface)
        iface_str = f"{''.join(pa)}_{''.join(pb)}"
        ref_pose = reference if reference is not None else pose
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)

        mobile_partner = ChainSelector(pb)
        iface_sel = InterfaceSelector(pa, pb, cutoff=8.0)

        decoys: list[DockingDecoy] = []
        for idx in range(self.n_decoys):
            decoy_seed = self.seed + 1009 * idx
            # 1. Initial local rigid-body kick on partner B
            perturbed = RigidBodyPerturbMover(
                selector=mobile_partner,
                translation_std=self.init_translation_std,
                rotation_deg=self.init_rotation_deg,
                seed=decoy_seed,
            ).apply(pose)

            # 2. High-resolution Monte Carlo: small rigid-body move -> interface repack -> interface min
            proposal = (
                RigidBodyPerturbMover(
                    selector=mobile_partner,
                    translation_std=self.mc_translation_std,
                    rotation_deg=self.mc_rotation_deg,
                    seed=decoy_seed + 37,
                )
                >> PackRotamersMover(
                    sfxn,
                    task_spec=TaskSpec(repack_only=True, repack_selector=iface_sel),
                    seed=decoy_seed + 71,
                )
                >> CartesianMinMover(
                    sfxn,
                    mobile_selector=iface_sel,
                    max_iter=self.min_max_iter,
                )
            )
            mc = MonteCarloMover(
                proposal,
                sfxn,
                n_steps=self.mc_steps,
                temperature=self.mc_temperature,
                final_temperature=max(0.2, 0.3 * self.mc_temperature),
                return_lowest=True,
                seed=decoy_seed + 101,
            )
            refined = mc.apply(perturbed)

            # 3. Full interface scoring & DockQ against reference
            ia = InterfaceAnalyzer(
                iface_str,
                scorefxn=sfxn,
                pack_separated=False,
                compute_sc=True,
                compute_packstat_metric=False,
            ).analyze(refined)
            dq = compute_dockq(refined, ref_pose, iface_str)

            decoys.append(
                DockingDecoy(
                    decoy_id=idx,
                    pose=refined,
                    total_score=ia.complex_score,
                    dG_separated=ia.dG_separated,
                    dG_cross=ia.dG_cross,
                    sc_value=ia.sc_value,
                    dSASA_int=ia.dSASA_int,
                    interface_hbonds=ia.interface_hbonds,
                    irmsd_to_ref=dq.irmsd,
                    lrmsd_to_ref=dq.lrmsd,
                    dockq_to_ref=dq.dockq,
                )
            )

        decoys.sort(key=lambda d: d.dG_separated)

        funnel_r: float | None = None
        if len(decoys) >= 4:
            irmsds = np.array([d.irmsd_to_ref for d in decoys])
            dgs = np.array([d.dG_separated for d in decoys])
            if np.std(irmsds) > 1e-6 and np.std(dgs) > 1e-6:
                corr = spearmanr(irmsds, dgs)
                if np.isfinite(corr.statistic):
                    funnel_r = float(corr.statistic)

        return DockingResult(interface=iface_str, decoys=decoys, funnel_spearman_r=funnel_r)
