"""GPU-accelerated OpenMM Langevin Molecular Dynamics for thermal stability & ensemble MM-GBSA.

Goes fundamentally beyond PyRosetta (which has no molecular dynamics engine):
- Runs deterministic Langevin MD on CUDA/CPU using AMBER ff14SB + GBn2 implicit solvent.
- Quantifies conformational stability via time-resolved Kabsch CA RMSD, per-residue RMSF,
  Radius of Gyration (Rg), and secondary-structure retention.
- For protein–protein complexes, tracks native interface contact persistence (Q_int) AND
  computes ensemble MM-GBSA binding free energy (mean ± std across MD snapshots).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import openmm
from openmm import app, unit

from demotic.analysis.metrics import compute_secondary_structure
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec
from demotic.movers.geometry import kabsch_transform
from demotic.scoring.openmm_scoring import (
    OpenMMPlatformName,
    SolventModel,
    _get_forcefield,
    _select_platform,
    prepare_openmm_topology_and_positions,
)
from demotic.types import EnergyValue

MDSolventModel = Literal["gbn2", "obc2", "vacuum", "explicit_tip3p"]
MDStabilityVerdict = Literal["stable", "marginal", "unstable_drift", "interface_dissociated"]


@dataclass(frozen=True)
class DynamicsReport:
    """Conformational stability & optional interface MM-GBSA ensemble report from Langevin MD."""

    n_frames: int
    total_time_ps: float
    temperature_k: float
    platform: str
    # Backbone & global stability
    ca_rmsd_trajectory_A: np.ndarray
    ca_rmsd_mean_A: float
    ca_rmsd_max_A: float
    ca_rmsd_final_A: float
    per_residue_rmsf_A: np.ndarray
    rg_trajectory_A: np.ndarray
    rg_mean_A: float
    potential_energy_kcal_mol: np.ndarray
    ss_initial_structured_pct: float
    ss_final_structured_pct: float
    # Interface stability (populated when `interface` is provided)
    interface_contact_persistence: float | None
    ensemble_mmgbsa_dG_mean_kcal_mol: float | None
    ensemble_mmgbsa_dG_std_kcal_mol: float | None
    final_pose: Pose
    solvent_model: str = "gbn2"
    interface_hbond_retention: float | None = None
    stability_verdict: MDStabilityVerdict = "stable"
    provenance: ProvenanceStamp | None = None

    @property
    def ensemble_mmgbsa_dG_energy(self) -> EnergyValue | None:
        """Units-typed ensemble MM-GBSA binding free energy (``kcal/mol``)."""
        if self.ensemble_mmgbsa_dG_mean_kcal_mol is None:
            return None
        return EnergyValue(self.ensemble_mmgbsa_dG_mean_kcal_mol, "kcal/mol")

    def to_dict(self) -> dict[str, object]:
        return {
            "n_frames": self.n_frames,
            "total_time_ps": round(self.total_time_ps, 3),
            "temperature_k": self.temperature_k,
            "platform": self.platform,
            "solvent_model": self.solvent_model,
            "stability_verdict": self.stability_verdict,
            "ca_rmsd_mean_A": round(self.ca_rmsd_mean_A, 3),
            "ca_rmsd_max_A": round(self.ca_rmsd_max_A, 3),
            "ca_rmsd_final_A": round(self.ca_rmsd_final_A, 3),
            "rg_mean_A": round(self.rg_mean_A, 3),
            "mean_rmsf_A": round(float(self.per_residue_rmsf_A.mean()), 3),
            "max_rmsf_A": round(float(self.per_residue_rmsf_A.max()), 3),
            "ss_initial_structured_pct": round(self.ss_initial_structured_pct, 1),
            "ss_final_structured_pct": round(self.ss_final_structured_pct, 1),
            "interface_contact_persistence": (
                round(self.interface_contact_persistence, 4)
                if self.interface_contact_persistence is not None
                else None
            ),
            "interface_hbond_retention": (
                round(self.interface_hbond_retention, 4)
                if self.interface_hbond_retention is not None
                else None
            ),
            "ensemble_mmgbsa_dG_mean_kcal_mol": (
                round(self.ensemble_mmgbsa_dG_mean_kcal_mol, 2)
                if self.ensemble_mmgbsa_dG_mean_kcal_mol is not None
                else None
            ),
            "ensemble_mmgbsa_dG_std_kcal_mol": (
                round(self.ensemble_mmgbsa_dG_std_kcal_mol, 2)
                if self.ensemble_mmgbsa_dG_std_kcal_mol is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _build_sub_context(
    topology: app.Topology,
    positions_nm: np.ndarray,
    keep_chains: set[str],
    ff: app.ForceField,
    platform: openmm.Platform,
) -> tuple[openmm.Context, list[int]]:
    """Build an isolated OpenMM Context for a chain subset (for fast ensemble MM-GBSA)."""
    modeller = app.Modeller(topology, positions_nm * unit.nanometers)
    delete_chains = [ch for ch in modeller.topology.chains() if ch.id not in keep_chains]
    if delete_chains:
        modeller.delete(delete_chains)

    orig_indices = [
        atom.index for atom in topology.atoms() if atom.residue.chain.id in keep_chains
    ]
    sub_sys = ff.createSystem(
        modeller.topology, nonbondedMethod=app.NoCutoff, constraints=None
    )
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    ctx = openmm.Context(sub_sys, integrator, platform)
    return ctx, orig_indices


class DynamicsRunner:
    """Runs GPU/CPU OpenMM Langevin MD and computes stability + ensemble MM-GBSA metrics."""

    def __init__(
        self,
        *,
        forcefield: str = "amber14/protein.ff14SB.xml",
        solvent: MDSolventModel = "gbn2",
        temperature_k: float = 300.0,
        friction_per_ps: float = 1.0,
        timestep_fs: float = 2.0,
        n_steps: int = 2000,
        report_interval: int = 200,
        minimize_max_iter: int = 250,
        restraint_k_kcal_mol_a2: float = 0.0,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        compute_ensemble_mmgbsa: bool = True,
        platform: OpenMMPlatformName = "auto",
        ph: float = 7.4,
        ionic_strength_m: float = 0.15,
        box_padding_nm: float = 0.9,
        seed: int = 42,
    ) -> None:
        if n_steps < 1 or report_interval < 1:
            raise ValueError("n_steps and report_interval must be >= 1.")
        self.forcefield_name = forcefield
        self.solvent: MDSolventModel = solvent
        self.temperature_k = float(temperature_k)
        self.friction_per_ps = float(friction_per_ps)
        self.timestep_fs = float(timestep_fs)
        self.n_steps = int(n_steps)
        self.report_interval = int(report_interval)
        self.minimize_max_iter = int(minimize_max_iter)
        self.restraint_k_kcal_mol_a2 = float(restraint_k_kcal_mol_a2)
        self.interface = interface
        self.compute_ensemble_mmgbsa = compute_ensemble_mmgbsa
        self.platform_name: OpenMMPlatformName = platform
        self.ph = float(ph)
        self.ionic_strength_m = float(ionic_strength_m)
        self.box_padding_nm = float(box_padding_nm)
        self.seed = int(seed)

    def run(self, pose: Pose) -> DynamicsReport:
        """Execute Langevin MD trajectory (implicit GBn2/OBC2 OR explicit TIP3P + NaCl + PME/NPT)."""
        pa_chains: set[str] | None = None
        pb_chains: set[str] | None = None
        if self.interface is not None:
            pa, pb = parse_interface_spec(pose, self.interface)
            pa_chains, pb_chains = set(pa), set(pb)

        ss_init = compute_secondary_structure(pose)
        ss_init_struct = ss_init["helix_pct"] + ss_init["sheet_pct"]

        protein_topology, protein_positions = prepare_openmm_topology_and_positions(
            pose, ph=self.ph, repair_missing_atoms=True
        )
        is_explicit = self.solvent == "explicit_tip3p"
        if is_explicit:
            ff = app.ForceField(self.forcefield_name, "amber14/tip3p.xml")
            modeller = app.Modeller(protein_topology, protein_positions)
            modeller.addSolvent(
                ff,
                model="tip3p",
                padding=self.box_padding_nm * unit.nanometers,
                ionicStrength=self.ionic_strength_m * unit.molar,
            )
            topology = modeller.topology
            positions = modeller.positions
            system = ff.createSystem(
                topology,
                nonbondedMethod=app.PME,
                nonbondedCutoff=0.9 * unit.nanometers,
                constraints=app.HBonds,
            )
            barostat = openmm.MonteCarloBarostat(
                1.0 * unit.bar, self.temperature_k * unit.kelvin, 25
            )
            barostat.setRandomNumberSeed(self.seed)
            system.addForce(barostat)
            # GBn2 forcefield for optional stripped-water MM-GBSA on explicit-solvent frames
            mmgbsa_ff: app.ForceField | None = (
                _get_forcefield(self.forcefield_name, "gbn2")
                if (pa_chains is not None and self.compute_ensemble_mmgbsa)
                else None
            )
        else:
            implicit_s: SolventModel = self.solvent  # type: ignore[assignment]
            ff = _get_forcefield(self.forcefield_name, implicit_s)
            topology = protein_topology
            positions = protein_positions
            system = ff.createSystem(
                topology,
                nonbondedMethod=app.NoCutoff,
                constraints=app.HBonds,
            )
            mmgbsa_ff = ff

        # Identify protein atom indices (excludes added TIP3P waters and Na+/Cl- ions in explicit MD)
        solvent_resnames = {"HOH", "WAT", "NA", "CL", "K", "MG", "CA"}
        protein_atom_indices = [
            a.index for a in topology.atoms() if a.residue.name.strip().upper() not in solvent_resnames
        ]

        # Optional CA harmonic restraints (e.g., restrained thermal equilibration)
        if self.restraint_k_kcal_mol_a2 > 0.0:
            restraint = openmm.CustomExternalForce(
                "0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
            )
            restraint.addGlobalParameter("k", self.restraint_k_kcal_mol_a2 * 418.4)
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")
            for atom in topology.atoms():
                if atom.name.strip() == "CA":
                    p_nm = positions[atom.index].value_in_unit(unit.nanometers)
                    restraint.addParticle(atom.index, [p_nm.x, p_nm.y, p_nm.z])
            system.addForce(restraint)

        integrator = openmm.LangevinMiddleIntegrator(
            self.temperature_k * unit.kelvin,
            self.friction_per_ps / unit.picoseconds,
            self.timestep_fs * unit.femtoseconds,
        )
        integrator.setRandomNumberSeed(self.seed)
        platform = _select_platform(self.platform_name)
        sim = app.Simulation(topology, system, integrator, platform)
        sim.context.setPositions(positions)

        if self.minimize_max_iter > 0:
            sim.minimizeEnergy(maxIterations=self.minimize_max_iter)

        # Capture minimized reference coordinates (in Angstroms)
        st0 = sim.context.getState(getPositions=True, getEnergy=True)
        ref_pos_nm = st0.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        ref_pos_A = ref_pos_nm * 10.0

        ca_indices = [
            atom.index
            for atom in topology.atoms()
            if atom.name.strip() == "CA"
            and atom.residue.name.strip().upper() not in solvent_resnames
        ]
        heavy_indices = [
            atom.index
            for atom in topology.atoms()
            if atom.element is not None
            and atom.element.symbol != "H"
            and atom.residue.name.strip().upper() not in solvent_resnames
        ]
        ref_ca = ref_pos_A[ca_indices]

        # Interface heavy-atom contacts, native interface H-bonds, & optional MM-GBSA contexts
        native_contact_pairs: list[tuple[int, int]] = []
        native_hbond_pairs: list[tuple[int, int]] = []
        ctx_ab: openmm.Context | None = None
        ctx_a: openmm.Context | None = None
        ctx_b: openmm.Context | None = None
        idx_ab_omm: list[int] = []
        idx_a_omm: list[int] = []
        idx_b_omm: list[int] = []

        if pa_chains is not None and pb_chains is not None:
            heavy_a = [
                a.index
                for a in topology.atoms()
                if a.residue.chain.id in pa_chains
                and a.residue.name.strip().upper() not in solvent_resnames
                and a.element is not None
                and a.element.symbol != "H"
            ]
            heavy_b = [
                a.index
                for a in topology.atoms()
                if a.residue.chain.id in pb_chains
                and a.residue.name.strip().upper() not in solvent_resnames
                and a.element is not None
                and a.element.symbol != "H"
            ]
            polar_a = [
                a.index
                for a in topology.atoms()
                if a.residue.chain.id in pa_chains
                and a.residue.name.strip().upper() not in solvent_resnames
                and a.element is not None
                and a.element.symbol in {"N", "O"}
            ]
            polar_b = [
                a.index
                for a in topology.atoms()
                if a.residue.chain.id in pb_chains
                and a.residue.name.strip().upper() not in solvent_resnames
                and a.element is not None
                and a.element.symbol in {"N", "O"}
            ]
            if heavy_a and heavy_b:
                da = ref_pos_A[heavy_a]
                db = ref_pos_A[heavy_b]
                dmat = np.linalg.norm(da[:, None, :] - db[None, :, :], axis=-1)
                pa_hits, pb_hits = np.where(dmat <= 5.0)
                native_contact_pairs = [
                    (heavy_a[int(i)], heavy_b[int(j)])
                    for i, j in zip(pa_hits, pb_hits, strict=True)
                ]
            if polar_a and polar_b:
                dpa = ref_pos_A[polar_a]
                dpb = ref_pos_A[polar_b]
                dpmat = np.linalg.norm(dpa[:, None, :] - dpb[None, :, :], axis=-1)
                hpa, hpb = np.where(dpmat <= 3.5)
                native_hbond_pairs = [
                    (polar_a[int(i)], polar_b[int(j)])
                    for i, j in zip(hpa, hpb, strict=True)
                ]
            if self.compute_ensemble_mmgbsa and mmgbsa_ff is not None:
                prot_pos_nm = ref_pos_nm[protein_atom_indices]
                if is_explicit:
                    ctx_ab, idx_ab_local = _build_sub_context(
                        protein_topology, prot_pos_nm, pa_chains | pb_chains, mmgbsa_ff, platform
                    )
                    ctx_a, idx_a_local = _build_sub_context(
                        protein_topology, prot_pos_nm, pa_chains, mmgbsa_ff, platform
                    )
                    ctx_b, idx_b_local = _build_sub_context(
                        protein_topology, prot_pos_nm, pb_chains, mmgbsa_ff, platform
                    )
                    idx_ab_omm = [protein_atom_indices[i] for i in idx_ab_local]
                    idx_a_omm = [protein_atom_indices[i] for i in idx_a_local]
                    idx_b_omm = [protein_atom_indices[i] for i in idx_b_local]
                else:
                    ctx_a, idx_a_omm = _build_sub_context(topology, ref_pos_nm, pa_chains, mmgbsa_ff, platform)
                    ctx_b, idx_b_omm = _build_sub_context(topology, ref_pos_nm, pb_chains, mmgbsa_ff, platform)

        # Initialize velocities & run MD collecting frames
        sim.context.setVelocitiesToTemperature(self.temperature_k * unit.kelvin, self.seed)

        n_frames = max(1, self.n_steps // self.report_interval)
        ca_frames = np.zeros((n_frames, len(ca_indices), 3), dtype=np.float64)
        rmsd_traj = np.zeros(n_frames, dtype=np.float64)
        rg_traj = np.zeros(n_frames, dtype=np.float64)
        energy_traj = np.zeros(n_frames, dtype=np.float64)
        contact_fracs: list[float] = []
        hbond_fracs: list[float] = []
        mmgbsa_vals: list[float] = []

        last_positions = st0.getPositions()
        for f_idx in range(n_frames):
            sim.step(self.report_interval)
            st = sim.context.getState(getPositions=True, getEnergy=True)
            last_positions = st.getPositions()
            pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
            pos_A = pos_nm * 10.0
            e_kcal = float(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
            energy_traj[f_idx] = e_kcal

            cur_ca = pos_A[ca_indices]
            if len(ca_indices) >= 3:
                r_mat, t_vec = kabsch_transform(cur_ca, ref_ca)
                aligned_ca = cur_ca @ r_mat.T + t_vec
            else:
                aligned_ca = cur_ca
            ca_frames[f_idx] = aligned_ca
            rmsd_traj[f_idx] = float(np.sqrt(np.mean(np.sum((aligned_ca - ref_ca) ** 2, axis=1))))

            heavy_pts = pos_A[heavy_indices]
            com = heavy_pts.mean(axis=0)
            rg_traj[f_idx] = float(np.sqrt(np.mean(np.sum((heavy_pts - com) ** 2, axis=1))))

            if native_contact_pairs:
                kept = sum(
                    1
                    for ai, aj in native_contact_pairs
                    if float(np.linalg.norm(pos_A[ai] - pos_A[aj])) <= 5.5
                )
                contact_fracs.append(kept / len(native_contact_pairs))

            if native_hbond_pairs:
                hb_kept = sum(
                    1
                    for ai, aj in native_hbond_pairs
                    if float(np.linalg.norm(pos_A[ai] - pos_A[aj])) <= 3.7
                )
                hbond_fracs.append(hb_kept / len(native_hbond_pairs))

            if ctx_a is not None and ctx_b is not None:
                ctx_a.setPositions(pos_nm[idx_a_omm] * unit.nanometers)
                ctx_b.setPositions(pos_nm[idx_b_omm] * unit.nanometers)
                ea = float(
                    ctx_a.getState(getEnergy=True)
                    .getPotentialEnergy()
                    .value_in_unit(unit.kilocalories_per_mole)
                )
                eb = float(
                    ctx_b.getState(getEnergy=True)
                    .getPotentialEnergy()
                    .value_in_unit(unit.kilocalories_per_mole)
                )
                if ctx_ab is not None:
                    ctx_ab.setPositions(pos_nm[idx_ab_omm] * unit.nanometers)
                    eab = float(
                        ctx_ab.getState(getEnergy=True)
                        .getPotentialEnergy()
                        .value_in_unit(unit.kilocalories_per_mole)
                    )
                else:
                    eab = e_kcal
                mmgbsa_vals.append(eab - (ea + eb))

        # Per-residue RMSF around mean aligned CA trajectory
        mean_ca = ca_frames.mean(axis=0)
        rmsf = np.sqrt(np.mean(np.sum((ca_frames - mean_ca[None, :, :]) ** 2, axis=2), axis=0))

        # Export final protein frame back into a Demotic Pose (stripping explicit solvent/ions cleanly)
        buf = io.StringIO()
        if is_explicit:
            final_prot_pos = last_positions.value_in_unit(unit.nanometers)
            prot_coords = [final_prot_pos[i] for i in protein_atom_indices] * unit.nanometers
            app.PDBFile.writeFile(protein_topology, prot_coords, buf, keepIds=True)
        else:
            app.PDBFile.writeFile(topology, last_positions, buf, keepIds=True)
        final_pose = Pose.from_pdb_string(
            buf.getvalue(),
            device=pose.device,
            remove_waters=True,
            remove_heterogens=False,
            no_opt_h=True,
            name=f"{pose.name}_md",
        )
        ss_final = compute_secondary_structure(final_pose)
        ss_final_struct = ss_final["helix_pct"] + ss_final["sheet_pct"]

        del ctx_ab
        del ctx_a
        del ctx_b
        del sim
        del integrator

        total_ps = (n_frames * self.report_interval * self.timestep_fs) / 1000.0
        mean_rmsd = float(rmsd_traj.mean())
        contact_pers = float(np.mean(contact_fracs)) if contact_fracs else None
        hbond_ret = float(np.mean(hbond_fracs)) if hbond_fracs else None

        if contact_pers is not None and contact_pers < 0.35:
            verdict: MDStabilityVerdict = "interface_dissociated"
        elif mean_rmsd > 3.5:
            verdict = "unstable_drift"
        elif mean_rmsd > 2.0 or (contact_pers is not None and contact_pers < 0.65):
            verdict = "marginal"
        else:
            verdict = "stable"

        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "solvent": self.solvent,
                "n_steps": self.n_steps,
                "temperature_k": self.temperature_k,
                "interface": str(self.interface) if self.interface else None,
            },
        )
        return DynamicsReport(
            n_frames=n_frames,
            total_time_ps=total_ps,
            temperature_k=self.temperature_k,
            platform=platform.getName(),
            solvent_model=self.solvent,
            stability_verdict=verdict,
            ca_rmsd_trajectory_A=rmsd_traj,
            ca_rmsd_mean_A=mean_rmsd,
            ca_rmsd_max_A=float(rmsd_traj.max()),
            ca_rmsd_final_A=float(rmsd_traj[-1]),
            per_residue_rmsf_A=rmsf,
            rg_trajectory_A=rg_traj,
            rg_mean_A=float(rg_traj.mean()),
            potential_energy_kcal_mol=energy_traj,
            ss_initial_structured_pct=ss_init_struct,
            ss_final_structured_pct=ss_final_struct,
            interface_contact_persistence=contact_pers,
            interface_hbond_retention=hbond_ret,
            ensemble_mmgbsa_dG_mean_kcal_mol=(
                float(np.mean(mmgbsa_vals)) if mmgbsa_vals else None
            ),
            ensemble_mmgbsa_dG_std_kcal_mol=(
                float(np.std(mmgbsa_vals, ddof=1))
                if len(mmgbsa_vals) > 1
                else (0.0 if mmgbsa_vals else None)
            ),
            final_pose=final_pose,
            provenance=prov,
        )


def md_stability(
    pose: Pose,
    *,
    duration_ns: float = 0.004,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    solvent: MDSolventModel = "gbn2",
    temperature_k: float = 300.0,
    timestep_fs: float = 2.0,
    n_frames: int = 10,
    platform: OpenMMPlatformName = "auto",
    seed: int = 42,
) -> DynamicsReport:
    """High-level MD stability & interface persistence test (supports implicit GBn2 and explicit TIP3P + NaCl)."""
    if duration_ns <= 0.0:
        raise ValueError(f"duration_ns must be > 0, got {duration_ns}.")
    total_steps = max(10, int(round((float(duration_ns) * 1e6) / float(timestep_fs))))
    interval = max(1, total_steps // max(1, int(n_frames)))
    return DynamicsRunner(
        solvent=solvent,
        temperature_k=temperature_k,
        timestep_fs=timestep_fs,
        n_steps=total_steps,
        report_interval=interval,
        interface=interface,
        platform=platform,
        seed=seed,
    ).run(pose)
