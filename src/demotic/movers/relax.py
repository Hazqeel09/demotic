"""Relaxation and continuous optimization movers (FastRelax, CartMin, KinMin, OpenMM, PyTorch Autograd)."""

from __future__ import annotations

import io
from typing import Any, Literal, cast

import openmm
import tmol
import torch
from openmm import app
from openmm import unit as _openmm_unit
from tmol import (
    CartesianMoveMap,
    CartesianRelaxMinimizer,
    FoldForest,
    KinematicRelaxMinimizer,
    MoveMap,
)
from tmol.score import constrain_all_ca

from demotic.core.batch import PoseBatch
from demotic.core.pose import Pose
from demotic.movers.base import Mover
from demotic.movers.geometry import _atom_mask_for_selector, _stack_atom_mask_for_selector
from demotic.scoring.openmm_scoring import (
    OpenMMPlatformName,
    SolventModel,
    _get_forcefield,
    _select_platform,
    prepare_openmm_topology_and_positions,
)
from demotic.scoring.restraints import Restraint
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import ResidueSelector

unit: Any = cast(Any, _openmm_unit)


def _backbone_atom_mask(pose: Pose) -> torch.Tensor:
    """Boolean mask of shape ``(n_pose_atoms,)`` marking N, CA, C, O backbone atoms."""
    ps = pose.pose_stack
    n_atoms = ps.coords.shape[1]
    mask = torch.zeros(n_atoms, dtype=torch.bool, device=pose.device)
    offsets = ps.block_coord_offset[0].detach().cpu().numpy()
    bt_inds = ps.block_type_ind[0].detach().cpu().numpy()
    active_bts = ps.packed_block_types.active_block_types
    bb_names = {"N", "CA", "C", "O", "H", "HN"}

    for res_idx, bt_idx in enumerate(bt_inds):
        if bt_idx < 0:
            continue
        bt = active_bts[int(bt_idx)]
        start = int(offsets[res_idx])
        for local_i, atom in enumerate(bt.atoms):
            if atom.name.strip() in bb_names:
                mask[start + local_i] = True
    return mask


class CartesianMinMover(Mover):
    """Cartesian L-BFGS Armijo energy minimization via ``tmol.run_cart_min``."""

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        mobile_selector: ResidueSelector | None = None,
        sidechain_only: bool = False,
        max_iter: int = 200,
    ) -> None:
        self.scorefxn = scorefxn
        self.mobile_selector = mobile_selector
        self.sidechain_only = sidechain_only
        self.max_iter = int(max_iter)

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        coord_mask: torch.Tensor | None = None
        if self.mobile_selector is not None or self.sidechain_only:
            mask = _stack_atom_mask_for_selector(pose, self.mobile_selector)
            if self.sidechain_only:
                mask = mask & (~_backbone_atom_mask(pose))
            coord_mask = mask.unsqueeze(0)

        out_ps = tmol.run_cart_min(
            pose.pose_stack,
            sfxn._sfxn_for(pose),
            coord_mask=coord_mask,
            optimizer_kwargs={"max_iter": self.max_iter},
        )
        return pose.with_pose_stack(out_ps)


class KinematicMinMover(Mover):
    """Internal-coordinate (torsion + jump) minimization via ``tmol.run_kin_min``."""

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        bb: bool = True,
        chi: bool = True,
        jump: bool = True,
        mobile_selector: ResidueSelector | None = None,
        max_iter: int = 200,
    ) -> None:
        self.scorefxn = scorefxn
        self.bb = bb
        self.chi = chi
        self.jump = jump
        self.mobile_selector = mobile_selector
        self.max_iter = int(max_iter)

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        ps = pose.pose_stack
        ff = FoldForest.reasonable_fold_forest(ps)
        mm = MoveMap.from_pose_stack(ps)

        if self.mobile_selector is None:
            if self.bb:
                mm.move_all_mc = True
            if self.chi:
                mm.move_all_sc = True
        else:
            sel_mask = self.mobile_selector.apply(pose)
            block_mask = torch.zeros((1, ps.max_n_blocks), dtype=torch.bool, device=pose.device)
            block_mask[0, : len(sel_mask)] = torch.as_tensor(sel_mask, device=pose.device)
            if self.bb:
                mm.set_move_all_mc_tors_for_blocks(block_mask, True)
            if self.chi:
                mm.set_move_all_sc_tors_for_blocks(block_mask, True)
        if self.jump:
            mm.move_all_jumps = True

        out_ps = tmol.run_kin_min(
            ps,
            sfxn._sfxn_for(pose),
            ff,
            mm,
            optimizer_kwargs={"max_iter": self.max_iter},
        )
        return pose.with_pose_stack(out_ps)


class FastRelaxMover(Mover):
    """GPU/CPU-accelerated Rosetta FastRelax protocol (supports single Pose and PoseBatch)."""

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        num_repeats: int = 2,
        cartesian: bool = True,
        constrain_ca: bool = False,
        ramp_constraints: bool | None = None,
        mobile_selector: ResidueSelector | None = None,
    ) -> None:
        if num_repeats < 1:
            raise ValueError(f"num_repeats must be >= 1, got {num_repeats}.")
        self.scorefxn = scorefxn
        self.num_repeats = int(num_repeats)
        self.cartesian = cartesian
        self.constrain_ca = constrain_ca
        self.ramp_constraints = ramp_constraints
        self.mobile_selector = mobile_selector

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        ps = pose.pose_stack
        if self.constrain_ca:
            ps = constrain_all_ca(ps)

        minimizer = None
        if self.cartesian:
            if self.mobile_selector is not None:
                cmm = CartesianMoveMap(
                    coord_mask=_atom_mask_for_selector(pose, self.mobile_selector).unsqueeze(0)
                )
                minimizer = CartesianRelaxMinimizer(cmm)
            else:
                minimizer = CartesianRelaxMinimizer()
        else:
            minimizer = KinematicRelaxMinimizer()

        out_ps = tmol.fast_relax(
            ps,
            sfxn._sfxn_for(pose),
            minimizer=minimizer,
            num_repeats=self.num_repeats,
            ramp_constraints=self.ramp_constraints,
        )
        return pose.with_pose_stack(out_ps)

    def apply_batch(self, batch: PoseBatch) -> PoseBatch:
        """Relax an entire ``PoseBatch`` simultaneously in one fused GPU/CPU FastRelax pass."""
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=batch.device, param_db=batch.param_db)
        ps = batch.pose_stack
        if self.constrain_ca:
            ps = constrain_all_ca(ps)
        minimizer = CartesianRelaxMinimizer() if self.cartesian else KinematicRelaxMinimizer()
        out_ps = tmol.fast_relax(
            ps,
            sfxn._sfxn_for(batch),
            minimizer=minimizer,
            num_repeats=self.num_repeats,
            ramp_constraints=self.ramp_constraints,
        )
        return PoseBatch(out_ps, names=batch.names, param_db=batch.param_db)


class OpenMMRelaxMover(Mover):
    """AMBER ff14SB + GBn2 GPU-accelerated energy minimization and optional Langevin MD relaxation.

    Goes beyond PyRosetta by offering true molecular mechanics force-field relaxation
    with PDBFixer structure repair, harmonic C-alpha/heavy-atom positional restraints,
    and optional thermal Langevin MD equilibration.
    """

    def __init__(
        self,
        *,
        forcefield: str = "amber14/protein.ff14SB.xml",
        solvent: SolventModel = "gbn2",
        max_iterations: int = 500,
        tolerance_kj_mol_nm: float = 10.0,
        restraint_k_kcal_mol_a2: float = 10.0,
        restraint_atoms: Literal["ca", "backbone", "heavy", "none"] = "ca",
        md_steps: int = 0,
        temperature_k: float = 300.0,
        timestep_fs: float = 2.0,
        platform: OpenMMPlatformName = "auto",
        ph: float = 7.4,
        seed: int = 42,
    ) -> None:
        self.forcefield_name = forcefield
        self.solvent: SolventModel = solvent
        self.max_iterations = int(max_iterations)
        self.tolerance_kj_mol_nm = float(tolerance_kj_mol_nm)
        self.restraint_k_kcal_mol_a2 = float(restraint_k_kcal_mol_a2)
        self.restraint_atoms = restraint_atoms
        self.md_steps = int(md_steps)
        self.temperature_k = float(temperature_k)
        self.timestep_fs = float(timestep_fs)
        self.platform_name: OpenMMPlatformName = platform
        self.ph = float(ph)
        self.seed = int(seed)

    def apply(self, pose: Pose) -> Pose:
        ff = _get_forcefield(self.forcefield_name, self.solvent)
        topology, positions = prepare_openmm_topology_and_positions(
            pose, ph=self.ph, repair_missing_atoms=True
        )
        system = ff.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds if self.md_steps > 0 else None,
        )

        # Optional harmonic positional restraints to prevent backbone drift
        if self.restraint_atoms != "none" and self.restraint_k_kcal_mol_a2 > 0.0:
            restraint = openmm.CustomExternalForce(
                "0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
            )
            # Convert kcal/(mol*A^2) -> kJ/(mol*nm^2): * 4.184 * 100
            k_kj_nm2 = self.restraint_k_kcal_mol_a2 * 418.4
            restraint.addGlobalParameter("k", k_kj_nm2)
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")

            for atom in topology.atoms():
                name = atom.name.strip()
                elem = atom.element.symbol if atom.element is not None else ""
                keep = (
                    (self.restraint_atoms == "ca" and name == "CA")
                    or (self.restraint_atoms == "backbone" and name in {"N", "CA", "C", "O"})
                    or (self.restraint_atoms == "heavy" and elem != "H")
                )
                if keep:
                    pos_nm = positions[atom.index].value_in_unit(unit.nanometers)
                    restraint.addParticle(atom.index, [pos_nm.x, pos_nm.y, pos_nm.z])
            system.addForce(restraint)

        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature_k * unit.kelvin,
            1.0 / unit.picoseconds,
            self.timestep_fs * unit.femtoseconds,
        )
        integrator.setRandomNumberSeed(self.seed)
        platform = _select_platform(self.platform_name)
        simulation = app.Simulation(topology, system, integrator, platform)
        simulation.context.setPositions(positions)

        simulation.minimizeEnergy(
            tolerance=self.tolerance_kj_mol_nm * unit.kilojoules_per_mole / unit.nanometers,
            maxIterations=self.max_iterations,
        )

        if self.md_steps > 0:
            simulation.context.setVelocitiesToTemperature(
                self.temperature_k * unit.kelvin, self.seed
            )
            simulation.step(self.md_steps)
            simulation.minimizeEnergy(
                tolerance=self.tolerance_kj_mol_nm * unit.kilojoules_per_mole / unit.nanometers,
                maxIterations=max(100, self.max_iterations // 2),
            )

        state = simulation.context.getState(getPositions=True, getEnergy=True)
        final_e_kcal = float(state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        buf = io.StringIO()
        app.PDBFile.writeFile(topology, state.getPositions(), buf, keepIds=True)

        relaxed = Pose.from_pdb_string(
            buf.getvalue(),
            device=pose.device,
            remove_waters=False,
            remove_heterogens=False,
            no_opt_h=True,
            name=pose.name,
        )
        relaxed.scores["openmm_kcal_mol"] = final_e_kcal
        return relaxed


class DifferentiableOptimizeMover(Mover):
    """End-to-end PyTorch autograd optimization over Rosetta ``beta2016`` + differentiable restraints.

    Enables gradient-based coordinate optimization with arbitrary user PyTorch
    potentials (distance, coordinate, flat-bottom, dihedral, or neural rewards)
    using ``torch.optim.LBFGS`` or ``torch.optim.Adam``.
    """

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        restraint: Restraint | None = None,
        mobile_selector: ResidueSelector | None = None,
        optimizer: Literal["lbfgs", "adam"] = "lbfgs",
        steps: int = 30,
        lr: float = 0.05,
        grad_clip: float = 50.0,
    ) -> None:
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}.")
        self.scorefxn = scorefxn
        self.restraint = restraint
        self.mobile_selector = mobile_selector
        self.optimizer_name = optimizer
        self.steps = int(steps)
        self.lr = float(lr)
        self.grad_clip = float(grad_clip)
        self.last_trajectory: list[float] = []

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        energy_mod = sfxn.differentiable_module(pose, restraint=self.restraint)

        coords = pose.coords_batched.detach().clone().requires_grad_(True)
        mobile_mask: torch.Tensor | None = None
        if self.mobile_selector is not None:
            mobile_mask = (
                _atom_mask_for_selector(pose, self.mobile_selector)
                .unsqueeze(0)
                .unsqueeze(-1)
                .to(dtype=coords.dtype)
            )

        trajectory: list[float] = []

        if self.optimizer_name == "adam":
            opt = torch.optim.Adam([coords], lr=self.lr)
            for _ in range(self.steps):
                opt.zero_grad()
                loss = energy_mod(coords).sum()
                loss.backward()
                if coords.grad is not None:
                    coords.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                    if mobile_mask is not None:
                        coords.grad.mul_(mobile_mask)
                    torch.nn.utils.clip_grad_norm_([coords], self.grad_clip)
                opt.step()
                trajectory.append(float(loss.detach().item()))
        elif self.optimizer_name == "lbfgs":
            opt = torch.optim.LBFGS(
                [coords],
                lr=self.lr,
                max_iter=self.steps,
                line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                opt.zero_grad()
                loss = energy_mod(coords).sum()
                loss.backward()
                if coords.grad is not None:
                    coords.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                    if mobile_mask is not None:
                        coords.grad.mul_(mobile_mask)
                trajectory.append(float(loss.detach().item()))
                return loss

            opt.step(_closure)
        else:
            raise ValueError(
                f"Unknown optimizer {self.optimizer_name!r}; expected 'lbfgs' or 'adam'."
            )

        self.last_trajectory = trajectory
        out = pose.with_coords(coords.detach().clone())
        if trajectory:
            out.scores["differentiable_energy"] = trajectory[-1]
        return out
