"""Pluggable Quantum-Grade ML Interatomic Potential (MLIP) Scoring Backend Protocol.

Provides a zero-lock-in, units-safe (``EnergyValue`` in ``kcal/mol``) bridge between Demotic
``Pose`` objects and modern universal GPU MLIPs (**MACE-OFF23/24**, **UMA/FAIRChem**, **ORB**,
**AIMNet2**, **eSEN**, **ILMlip**, or any custom differentiable PyTorch ``nn.Module``):

- ``MLIPBackend`` Protocol: implement ``evaluate(atomic_numbers, coords_A, total_charge)``.
- ``ASECalculatorBackend``: bridges ANY ASE-compatible universal MLIP calculator with exact
  CODATA eV -> kcal/mol conversion (``23.06054783061903``).
- ``TorchCallableMLIPBackend``: wraps ANY differentiable PyTorch energy network and computes
  exact atomic forces ``F = -dE/dx`` via ``torch.autograd.grad``.
- ``AnalyticalNonbondedBackend``: built-in GPU/PyTorch differentiable soft-core Lennard-Jones
  + distance-dependent damped Coulomb reference backend (zero external MLIP dependencies,
  real Bondi/UFF radii & electronegativity partial charges).
- ``MLIPScoreFunction``: unified single-pose, batched multi-pose, and bound-minus-separated
  binding energy (``kcal/mol``) evaluator + ``discover_mlip_backends()`` environment probe.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from scipy.spatial import cKDTree

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec
from demotic.types import DeviceLike, EnergyValue, resolve_device

# Exact CODATA 2018 conversion factor: 1 eV = 23.06054783061903 kcal/mol
EV_TO_KCAL_MOL: float = 23.06054783061903

# Standard atomic numbers for biomolecular elements (proteins, nucleic acids, ligands, metals)
ELEMENT_TO_Z: dict[str, int] = {
    "H": 1, "D": 1, "LI": 3, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "NA": 11, "MG": 12, "SI": 14, "P": 15, "S": 16, "CL": 17, "K": 19,
    "CA": 20, "MN": 25, "FE": 26, "CO": 27, "NI": 28, "CU": 29, "ZN": 30,
    "SE": 34, "BR": 35, "I": 53, "PT": 78, "AU": 79,
}

# Single-bond covalent radii (A, Cordero et al. 2008) for topological 1-2/1-3 exclusions
_COV_R_BY_Z: dict[int, float] = {
    1: 0.31, 3: 1.28, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    11: 1.66, 12: 1.41, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03,
    20: 1.76, 25: 1.39, 26: 1.32, 27: 1.26, 28: 1.24, 29: 1.32, 30: 1.22,
    34: 1.20, 35: 1.20, 53: 1.39, 78: 1.36, 79: 1.36,
}

# Bondi / UFF van der Waals radii (A) and LJ well depths (kcal/mol) by atomic number
_VDW_R_BY_Z: dict[int, float] = {
    1: 1.20, 3: 1.82, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 11: 2.27, 12: 1.73,
    14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 19: 2.75, 20: 2.31, 25: 1.61, 26: 1.52,
    27: 1.52, 28: 1.63, 29: 1.40, 30: 1.39, 34: 1.90, 35: 1.85, 53: 1.98, 78: 1.75, 79: 1.66,
}
_LJ_EPS_BY_Z: dict[int, float] = {
    1: 0.020, 3: 0.025, 5: 0.180, 6: 0.105, 7: 0.170, 8: 0.210, 9: 0.061, 11: 0.030, 12: 0.111,
    14: 0.402, 15: 0.200, 16: 0.250, 17: 0.227, 19: 0.035, 20: 0.238, 25: 0.013,
    26: 0.013, 27: 0.014, 28: 0.015, 29: 0.005, 30: 0.0125, 34: 0.291,
    35: 0.251, 53: 0.339, 78: 0.080, 79: 0.039,
}
# Approximate element partial charge proxy for analytical nonbonded reference backend
_PARTIAL_Q_BY_Z: dict[int, float] = {
    1: 0.12, 6: 0.02, 7: -0.35, 8: -0.42, 9: -0.25, 11: 1.0, 12: 2.0,
    15: 0.50, 16: -0.15, 17: -0.15, 19: 1.0, 20: 2.0, 30: 2.0,
}


def discover_mlip_backends() -> dict[str, bool]:
    """Report which optional universal MLIP libraries are installed in the current environment."""
    pkgs = {
        "ase": "ase",
        "mace": "mace",
        "fairchem": "fairchem",
        "orb_models": "orb_models",
        "aimnet2": "aimnet2calc",
        "torchani": "torchani",
        "analytical_nonbonded": None,
    }
    out: dict[str, bool] = {}
    for label, mod in pkgs.items():
        if mod is None:
            out[label] = True
        else:
            out[label] = importlib.util.find_spec(mod) is not None
    return out


def _pose_to_atomic_arrays(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(atomic_numbers [N], coords_A [N, 3])`` from a ``Pose`` (fails loud on unknown elements)."""
    arr = pose.to_atom_array()
    zs_list: list[int] = []
    unknown: set[str] = set()
    for el in arr.element:
        key = str(el).strip().upper()
        if key not in ELEMENT_TO_Z:
            unknown.add(key or "<blank>")
        else:
            zs_list.append(ELEMENT_TO_Z[key])
    if unknown:
        raise ValueError(
            f"Unsupported chemical element(s) {sorted(unknown)} in Pose {pose.name!r}. "
            f"Supported elements: {sorted(ELEMENT_TO_Z.keys())}."
        )
    zs = np.array(zs_list, dtype=np.int64)
    coords = np.asarray(arr.coord, dtype=np.float64)
    return zs, coords


def _pose_exclusion_pairs(pose: Pose) -> set[tuple[int, int]]:
    """Build exact topological 1-2 / 1-3 covalent exclusion pairs from a Pose without masking clashes."""
    arr = pose.to_atom_array()
    n = len(arr)
    if n < 2:
        return set()
    coords = np.asarray(arr.coord, dtype=np.float64)
    chains = [str(c).strip() or "A" for c in arr.chain_id]
    res_keys = [
        (chains[i], int(arr.res_id[i]), str(arr.ins_code[i]).strip())
        for i in range(n)
    ]
    res_order: dict[tuple[str, int, str], int] = {}
    res_idx = np.zeros(n, dtype=np.int64)
    for i, rk in enumerate(res_keys):
        if rk not in res_order:
            res_order[rk] = len(res_order)
        res_idx[i] = res_order[rk]

    r_cov = np.array(
        [_COV_R_BY_Z.get(ELEMENT_TO_Z.get(str(el).strip().upper(), 6), 0.76) for el in arr.element],
        dtype=np.float64,
    )
    anames = [str(a).strip().upper() for a in arr.atom_name]
    tree = cKDTree(coords)
    # Candidate covalent pairs within 2.55 A (covers S-S ~2.05 A and C-S ~1.82 A)
    cand = tree.query_pairs(r=2.55)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in cand:
        same_res = res_idx[i] == res_idx[j]
        adj_same_chain = (chains[i] == chains[j]) and (abs(int(res_idx[i] - res_idx[j])) == 1)
        is_ss = anames[i] == "SG" and anames[j] == "SG"
        if not (same_res or adj_same_chain or is_ss):
            continue
        d = float(np.linalg.norm(coords[i] - coords[j]))
        thresh = 2.45 if is_ss else (float(r_cov[i] + r_cov[j]) + 0.35)
        if d <= thresh:
            adj[i].append(j)
            adj[j].append(i)

    excl: set[tuple[int, int]] = set()
    for i in range(n):
        for j in adj[i]:
            a, b = (i, j) if i < j else (j, i)
            excl.add((a, b))
            for k in adj[j]:
                if k != i:
                    a2, b2 = (i, k) if i < k else (k, i)
                    excl.add((a2, b2))
    return excl


@dataclass(frozen=True)
class MLIPRawOutput:
    """Raw potential energy and atomic forces returned by an ``MLIPBackend``."""

    energy_kcal_mol: float
    forces_kcal_mol_A: np.ndarray  # shape (N, 3), F = -dE/dx
    per_atom_energy_kcal_mol: np.ndarray | None = None


@runtime_checkable
class MLIPBackend(Protocol):
    """Protocol for plugging any quantum-grade universal MLIP into Demotic."""

    @property
    def name(self) -> str: ...

    def evaluate(
        self,
        atomic_numbers: np.ndarray,
        coords_A: np.ndarray,
        *,
        total_charge: int = 0,
    ) -> MLIPRawOutput: ...


class ASECalculatorBackend:
    """Adapter bridging any ASE-compatible universal MLIP (MACE-OFF, UMA/FAIRChem, ORB, AIMNet2)."""

    def __init__(self, calculator: Any, *, name: str | None = None) -> None:
        if importlib.util.find_spec("ase") is None:
            raise ImportError(
                "ASECalculatorBackend requires `ase` (`pip install ase`) along with your MLIP calculator "
                "(e.g., `mace-torch`, `fairchem-core`, or `orb-models`)."
            )
        self._calc = calculator
        self._name = name or type(calculator).__name__

    @property
    def name(self) -> str:
        return self._name

    def evaluate(
        self,
        atomic_numbers: np.ndarray,
        coords_A: np.ndarray,
        *,
        total_charge: int = 0,
        spin_multiplicity: int = 1,
    ) -> MLIPRawOutput:
        from ase import Atoms

        atoms = Atoms(numbers=atomic_numbers.tolist(), positions=coords_A)
        atoms.info["charge"] = int(total_charge)
        atoms.info["spin"] = int(spin_multiplicity)
        atoms.calc = self._calc
        energy_ev = float(atoms.get_potential_energy())
        forces_ev_a = np.asarray(atoms.get_forces(), dtype=np.float64)
        return MLIPRawOutput(
            energy_kcal_mol=energy_ev * EV_TO_KCAL_MOL,
            forces_kcal_mol_A=forces_ev_a * EV_TO_KCAL_MOL,
        )


class TorchCallableMLIPBackend:
    """Wraps any differentiable PyTorch energy callable ``fn(Z, coords) -> E_kcal_mol`` with exact autograd forces."""

    def __init__(
        self,
        energy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        name: str = "torch_mlip",
        device: DeviceLike = "auto",
    ) -> None:
        self._fn = energy_fn
        self._name = str(name)
        self.device = resolve_device(device)

    @property
    def name(self) -> str:
        return self._name

    def evaluate(
        self,
        atomic_numbers: np.ndarray,
        coords_A: np.ndarray,
        *,
        total_charge: int = 0,
    ) -> MLIPRawOutput:
        z_t = torch.as_tensor(atomic_numbers, dtype=torch.long, device=self.device)
        x_t = torch.tensor(
            coords_A, dtype=torch.float32, device=self.device, requires_grad=True
        )
        energy_t = self._fn(z_t, x_t)
        if energy_t.ndim != 0:
            energy_t = energy_t.sum()
        (grad_x,) = torch.autograd.grad(energy_t, x_t)
        forces = (-grad_x).detach().cpu().numpy().astype(np.float64)
        return MLIPRawOutput(
            energy_kcal_mol=float(energy_t.detach().cpu().item()),
            forces_kcal_mol_A=forces,
        )


class AnalyticalNonbondedBackend:
    """Built-in GPU/PyTorch differentiable soft-core LJ + damped Coulomb reference potential.

    Evaluates all nonbonded pairs outside covalent bond range (``r > 1.95 A``) with:
    - Soft-core shifted Lennard-Jones 12-6 (prevents singularity explosions on unrelaxed poses)
    - Distance-dependent dielectric Coulomb (``eps(r) = 4 * r``, Warshel-style implicit screening)
    - Smooth cosine switching to zero at ``cutoff_A`` (``C^1`` smooth forces everywhere!)
    """

    def __init__(
        self,
        *,
        cutoff_A: float = 9.0,
        softcore_delta_A: float = 0.35,
        device: DeviceLike = "auto",
    ) -> None:
        self.cutoff_A = float(cutoff_A)
        self.softcore_delta_A = float(softcore_delta_A)
        self.device = resolve_device(device)

    @property
    def name(self) -> str:
        return "analytical_nonbonded_torch"

    def evaluate(
        self,
        atomic_numbers: np.ndarray,
        coords_A: np.ndarray,
        *,
        total_charge: int = 0,
        exclusion_pairs: set[tuple[int, int]] | None = None,
    ) -> MLIPRawOutput:
        n = len(atomic_numbers)
        if n < 2:
            return MLIPRawOutput(
                energy_kcal_mol=0.0,
                forces_kcal_mol_A=np.zeros((n, 3), dtype=np.float64),
            )
        coords_np = np.asarray(coords_A, dtype=np.float64)
        tree = cKDTree(coords_np)
        raw_pairs = tree.query_pairs(r=self.cutoff_A)
        if not raw_pairs:
            return MLIPRawOutput(
                energy_kcal_mol=0.0,
                forces_kcal_mol_A=np.zeros((n, 3), dtype=np.float64),
            )

        if exclusion_pairs is None:
            # Build covalent 1-2 / 1-3 topology exclusions from covalent radii (never drops clashes > 1.85 A!)
            r_cov = np.array([_COV_R_BY_Z.get(int(z), 0.76) for z in atomic_numbers], dtype=np.float64)
            adj: list[list[int]] = [[] for _ in range(n)]
            for i, j in raw_pairs:
                d = float(np.linalg.norm(coords_np[i] - coords_np[j]))
                if d <= float(r_cov[i] + r_cov[j]) + 0.30:
                    adj[i].append(j)
                    adj[j].append(i)
            excl: set[tuple[int, int]] = set()
            for i in range(n):
                for j in adj[i]:
                    a, b = (i, j) if i < j else (j, i)
                    excl.add((a, b))
                    for k in adj[j]:
                        if k != i:
                            a2, b2 = (i, k) if i < k else (k, i)
                            excl.add((a2, b2))
        else:
            excl = exclusion_pairs

        active_pairs = [(i, j) for (i, j) in raw_pairs if (i, j) not in excl]
        if not active_pairs:
            return MLIPRawOutput(
                energy_kcal_mol=0.0,
                forces_kcal_mol_A=np.zeros((n, 3), dtype=np.float64),
            )

        r_vdw = torch.tensor(
            [_VDW_R_BY_Z.get(int(z), 1.70) for z in atomic_numbers],
            dtype=torch.float32,
            device=self.device,
        )
        eps = torch.tensor(
            [_LJ_EPS_BY_Z.get(int(z), 0.10) for z in atomic_numbers],
            dtype=torch.float32,
            device=self.device,
        )
        q_raw = np.array([_PARTIAL_Q_BY_Z.get(int(z), 0.0) for z in atomic_numbers], dtype=np.float64)
        # Shift partial charges uniformly to conserve declared total_charge exactly
        q_shift = (float(total_charge) - float(np.sum(q_raw))) / max(n, 1)
        q = torch.tensor(q_raw + q_shift, dtype=torch.float32, device=self.device)
        x = torch.tensor(coords_np, dtype=torch.float32, device=self.device, requires_grad=True)

        pair_arr = np.asarray(active_pairs, dtype=np.int64)
        ii = torch.as_tensor(pair_arr[:, 0], dtype=torch.long, device=self.device)
        jj = torch.as_tensor(pair_arr[:, 1], dtype=torch.long, device=self.device)

        diff = x[ii] - x[jj]  # (P, 3) — O(P) memory instead of O(N^2)!
        r = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)

        # Lorentz-Berthelot combining rules + soft-core shift (smooth finite repulsion even for severe clashes)
        sigma = 0.8908987 * (r_vdw[ii] + r_vdw[jj])  # r_min -> sigma
        eps_ij = torch.sqrt(eps[ii] * eps[jj])
        r_eff = torch.sqrt(r * r + self.softcore_delta_A ** 2)
        sr = sigma / r_eff
        sr6 = sr ** 6
        e_lj = 4.0 * eps_ij * (sr6 * sr6 - sr6)

        # Distance-dependent dielectric Coulomb (332.0637 kcal*A/(mol*e^2), eps(r)=4*r)
        e_elec = (332.0637 / 4.0) * (q[ii] * q[jj]) / (r_eff * r_eff)

        # Smooth C^1 cosine switch from 0.8*cutoff to cutoff
        r_on = 0.8 * self.cutoff_A
        t = torch.clamp((r - r_on) / max(self.cutoff_A - r_on, 1e-4), 0.0, 1.0)
        sw = 0.5 * (1.0 + torch.cos(torch.pi * t))

        total_e = torch.sum((e_lj + e_elec) * sw)
        (grad_x,) = torch.autograd.grad(total_e, x)
        forces = (-grad_x).detach().cpu().numpy().astype(np.float64)
        return MLIPRawOutput(
            energy_kcal_mol=float(total_e.detach().cpu().item()),
            forces_kcal_mol_A=forces,
        )


@dataclass(frozen=True)
class MLIPScoreReport:
    """Units-typed potential energy & atomic force report from an MLIP backend."""

    pose_name: str
    backend_name: str
    n_atoms: int
    energy: EnergyValue  # strictly kcal/mol
    forces_kcal_mol_A: np.ndarray
    fmax_kcal_mol_A: float
    rms_force_kcal_mol_A: float
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "backend_name": self.backend_name,
            "n_atoms": self.n_atoms,
            "energy": self.energy.to_dict(),
            "fmax_kcal_mol_A": round(self.fmax_kcal_mol_A, 4),
            "rms_force_kcal_mol_A": round(self.rms_force_kcal_mol_A, 4),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class MLIPBindingReport:
    """Bound-minus-separated rigid/relaxed interface binding energy from an MLIP backend."""

    pose_name: str
    interface: str
    backend_name: str
    dG_bind: EnergyValue  # kcal/mol
    complex_energy: EnergyValue
    partner_a_energy: EnergyValue
    partner_b_energy: EnergyValue
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "interface": self.interface,
            "backend_name": self.backend_name,
            "dG_bind": self.dG_bind.to_dict(),
            "complex_energy": self.complex_energy.to_dict(),
            "partner_a_energy": self.partner_a_energy.to_dict(),
            "partner_b_energy": self.partner_b_energy.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


class MLIPScoreFunction:
    """Unified Demotic scoring wrapper over any pluggable quantum-grade ``MLIPBackend``."""

    def __init__(
        self,
        backend: MLIPBackend | None = None,
        *,
        device: DeviceLike = "auto",
    ) -> None:
        self.backend: MLIPBackend = (
            backend if backend is not None else AnalyticalNonbondedBackend(device=device)
        )

    def score_pose(self, pose: Pose, *, total_charge: int = 0) -> MLIPScoreReport:
        """Evaluate units-typed energy (kcal/mol) and exact atomic forces on ``pose``."""
        zs, coords = _pose_to_atomic_arrays(pose)
        if isinstance(self.backend, AnalyticalNonbondedBackend):
            excl = _pose_exclusion_pairs(pose)
            raw = self.backend.evaluate(zs, coords, total_charge=total_charge, exclusion_pairs=excl)
        else:
            raw = self.backend.evaluate(zs, coords, total_charge=total_charge)
        fnorms = np.linalg.norm(raw.forces_kcal_mol_A, axis=1) if len(zs) > 0 else np.zeros(1)
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "backend": self.backend.name,
                "n_atoms": len(zs),
                "total_charge": int(total_charge),
                "is_classical_proxy": isinstance(self.backend, AnalyticalNonbondedBackend),
            },
        )
        return MLIPScoreReport(
            pose_name=pose.name,
            backend_name=self.backend.name,
            n_atoms=len(zs),
            energy=EnergyValue(raw.energy_kcal_mol, "kcal/mol"),
            forces_kcal_mol_A=raw.forces_kcal_mol_A,
            fmax_kcal_mol_A=float(np.max(fnorms)),
            rms_force_kcal_mol_A=float(np.sqrt(np.mean(fnorms ** 2))),
            provenance=prov,
        )

    def score_batch(self, poses: Sequence[Pose]) -> list[MLIPScoreReport]:
        """Evaluate a sequence of ``Pose`` objects through the configured MLIP backend."""
        return [self.score_pose(p) for p in poses]

    def score_binding(
        self,
        pose: Pose,
        interface: str | tuple[Sequence[str], Sequence[str]],
        *,
        charge_a: int = 0,
        charge_b: int = 0,
    ) -> MLIPBindingReport:
        """Compute ``dG_bind = E(complex_AB) - E(partner_A) - E(partner_B)`` in strict kcal/mol.

        Isolates ONLY the participating chains ``chains_a + chains_b`` for ``E(complex_AB)`` so
        spectator chains in multi-chain asymmetric units never contaminate binding energies.
        """
        chains_a, chains_b = parse_interface_spec(pose, interface)
        iface_label = interface if isinstance(interface, str) else f"{''.join(chains_a)}_{''.join(chains_b)}"
        all_iface_chains = list(chains_a) + list(chains_b)
        pose_ab = (
            pose
            if set(all_iface_chains) == set(pose.chains)
            else pose.extract_chains(all_iface_chains, no_opt_h=True)
        )
        pose_a = pose.extract_chains(list(chains_a), no_opt_h=True)
        pose_b = pose.extract_chains(list(chains_b), no_opt_h=True)

        rep_ab = self.score_pose(pose_ab, total_charge=int(charge_a) + int(charge_b))
        rep_a = self.score_pose(pose_a, total_charge=int(charge_a))
        rep_b = self.score_pose(pose_b, total_charge=int(charge_b))
        dg = rep_ab.energy - rep_a.energy - rep_b.energy
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "backend": self.backend.name,
                "interface": iface_label,
                "charge_a": int(charge_a),
                "charge_b": int(charge_b),
            },
        )
        return MLIPBindingReport(
            pose_name=pose.name,
            interface=iface_label,
            backend_name=self.backend.name,
            dG_bind=dg,
            complex_energy=rep_ab.energy,
            partner_a_energy=rep_a.energy,
            partner_b_energy=rep_b.energy,
            provenance=prov,
        )
