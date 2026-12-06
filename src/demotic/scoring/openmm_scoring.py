"""OpenMM Molecular Mechanics (AMBER ff14SB + GBn2 implicit solvent) scoring engine.

Provides an independent physics force field alongside Rosetta ``beta2016`` for
dual-physics validation, missing-atom/loop repair via PDBFixer, and GPU-accelerated
molecular mechanics energy decomposition (in kcal/mol).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Literal, cast

import openmm
from openmm import app
from openmm import unit as _openmm_unit
from pdbfixer import PDBFixer

from demotic.core.pose import Pose
from demotic.types import EnergyValue

unit: Any = cast(Any, _openmm_unit)
SolventModel = Literal["gbn2", "obc2", "vacuum"]
OpenMMPlatformName = Literal["auto", "CUDA", "OpenCL", "CPU", "Reference"]

_SOLVENT_XML: dict[SolventModel, str | None] = {
    "gbn2": "implicit/gbn2.xml",
    "obc2": "implicit/obc2.xml",
    "vacuum": None,
}

_FORCEFIELD_CACHE: dict[tuple[str, ...], app.ForceField] = {}


def _get_forcefield(ff_xml: str, solvent: SolventModel) -> app.ForceField:
    xmls = [ff_xml]
    sol_xml = _SOLVENT_XML[solvent]
    if sol_xml is not None:
        xmls.append(sol_xml)
    key = tuple(xmls)
    ff = _FORCEFIELD_CACHE.get(key)
    if ff is None:
        ff = app.ForceField(*xmls)
        _FORCEFIELD_CACHE[key] = ff
    return ff


_VALIDATED_AUTO_PLATFORM: openmm.Platform | None = None


def _probe_openmm_platform(name: str) -> openmm.Platform | None:
    """Verify an OpenMM platform can actually compile kernels and create a Context on this host."""
    try:
        plat = openmm.Platform.getPlatformByName(name)
        sys = openmm.System()
        sys.addParticle(1.0)
        nb = openmm.NonbondedForce()
        nb.addParticle(0.0, 0.3, 0.0)
        sys.addForce(nb)
        integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        ctx = openmm.Context(sys, integ, plat)
        ctx.setPositions([openmm.Vec3(0.0, 0.0, 0.0)] * unit.nanometers)
        ctx.getState(getEnergy=True)
        del ctx
        del integ
        return plat
    except Exception:
        return None


def _select_platform(preferred: OpenMMPlatformName = "auto") -> openmm.Platform:
    global _VALIDATED_AUTO_PLATFORM
    available = [
        openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())
    ]
    if preferred != "auto":
        if preferred not in available:
            raise RuntimeError(
                f"Requested OpenMM platform {preferred!r} not available (found: {available})."
            )
        return openmm.Platform.getPlatformByName(preferred)

    if _VALIDATED_AUTO_PLATFORM is not None:
        return _VALIDATED_AUTO_PLATFORM

    for name in ("CUDA", "OpenCL", "CPU", "Reference"):
        if name in available:
            plat = _probe_openmm_platform(name)
            if plat is not None:
                _VALIDATED_AUTO_PLATFORM = plat
                return plat
    _VALIDATED_AUTO_PLATFORM = openmm.Platform.getPlatformByName("Reference")
    return _VALIDATED_AUTO_PLATFORM


def prepare_openmm_topology_and_positions(
    pose: Pose,
    *,
    ph: float = 7.4,
    repair_missing_atoms: bool = True,
) -> tuple[app.Topology, unit.Quantity]:
    """Convert an Demotic ``Pose`` to an OpenMM ``(Topology, positions)`` using PDBFixer."""
    pdb_str = pose.to_pdb_string()
    fixer = PDBFixer(pdbfile=io.StringIO(pdb_str))
    if repair_missing_atoms:
        fixer.findMissingResidues()
        # Do not synthesize missing terminal/loop residues unprompted; only repair missing atoms
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(ph)
    return fixer.topology, fixer.positions


def _assign_force_groups(system: openmm.System) -> dict[str, set[int]]:
    """Assign OpenMM forces to distinct evaluation groups for energy decomposition."""
    groups: dict[str, set[int]] = {
        "bonded": set(),
        "nonbonded": set(),
        "solvation": set(),
        "restraint": set(),
    }
    for force in system.getForces():
        cls_name = type(force).__name__
        if any(
            k in cls_name
            for k in (
                "HarmonicBond",
                "HarmonicAngle",
                "PeriodicTorsion",
                "CMAPTorsion",
                "RBTorsion",
            )
        ):
            force.setForceGroup(1)
            groups["bonded"].add(1)
        elif "GB" in cls_name or "CustomGB" in cls_name:
            force.setForceGroup(3)
            groups["solvation"].add(3)
        elif "CustomExternal" in cls_name:
            force.setForceGroup(4)
            groups["restraint"].add(4)
        elif "Nonbonded" in cls_name:
            force.setForceGroup(2)
            groups["nonbonded"].add(2)
        else:
            force.setForceGroup(5)
    return groups


@dataclass(frozen=True)
class OpenMMEnergyBreakdown:
    """Physical molecular mechanics potential energy decomposition (kcal/mol)."""

    total_kcal_mol: float
    bonded_kcal_mol: float
    nonbonded_kcal_mol: float
    gb_solvation_kcal_mol: float
    restraint_kcal_mol: float
    forcefield: str
    solvent: SolventModel
    platform: str

    @property
    def total_energy(self) -> EnergyValue:
        """Units-typed total physical potential energy (``kcal/mol``)."""
        return EnergyValue(self.total_kcal_mol, "kcal/mol")

    @property
    def gb_solvation_energy(self) -> EnergyValue:
        """Units-typed implicit-solvent GB solvation energy (``kcal/mol``)."""
        return EnergyValue(self.gb_solvation_kcal_mol, "kcal/mol")

    def to_dict(self) -> dict[str, float | str]:
        return {
            "total_kcal_mol": self.total_kcal_mol,
            "bonded_kcal_mol": self.bonded_kcal_mol,
            "nonbonded_kcal_mol": self.nonbonded_kcal_mol,
            "gb_solvation_kcal_mol": self.gb_solvation_kcal_mol,
            "restraint_kcal_mol": self.restraint_kcal_mol,
            "forcefield": self.forcefield,
            "solvent": self.solvent,
            "platform": self.platform,
        }


class OpenMMScoreFunction:
    """AMBER ff14SB + GBn2/OBC2 implicit solvent molecular mechanics evaluator."""

    def __init__(
        self,
        *,
        forcefield: str = "amber14/protein.ff14SB.xml",
        solvent: SolventModel = "gbn2",
        platform: OpenMMPlatformName = "auto",
        ph: float = 7.4,
    ) -> None:
        self.forcefield_name = forcefield
        self.solvent: SolventModel = solvent
        self.platform_name: OpenMMPlatformName = platform
        self.ph = float(ph)

    def score_breakdown(self, pose: Pose) -> OpenMMEnergyBreakdown:
        """Compute full physical potential energy breakdown in kcal/mol."""
        ff = _get_forcefield(self.forcefield_name, self.solvent)
        topology, positions = prepare_openmm_topology_and_positions(
            pose, ph=self.ph, repair_missing_atoms=True
        )
        system = ff.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff,
            constraints=None,
        )
        groups = _assign_force_groups(system)

        integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        platform = _select_platform(self.platform_name)
        context = openmm.Context(system, integrator, platform)
        context.setPositions(positions)

        def _eval_group(ctx: openmm.Context, grp_ids: set[int]) -> float:
            if not grp_ids:
                return 0.0
            st = ctx.getState(getEnergy=True, groups=grp_ids)
            return float(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))

        total = float(
            context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalories_per_mole)
        )
        bonded = _eval_group(context, groups["bonded"])
        nonbonded = _eval_group(context, groups["nonbonded"])
        solvation = _eval_group(context, groups["solvation"])
        restraint = _eval_group(context, groups["restraint"])

        del context
        del integrator

        return OpenMMEnergyBreakdown(
            total_kcal_mol=total,
            bonded_kcal_mol=bonded,
            nonbonded_kcal_mol=nonbonded,
            gb_solvation_kcal_mol=solvation,
            restraint_kcal_mol=restraint,
            forcefield=self.forcefield_name,
            solvent=self.solvent,
            platform=platform.getName(),
        )

    def score(self, pose: Pose) -> float:
        """Return total molecular mechanics potential energy in kcal/mol."""
        return self.score_breakdown(pose).total_kcal_mol
