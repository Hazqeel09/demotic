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
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
from scipy.spatial import KDTree

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec
from demotic.theorems import TheoremCertificate, certify_multifidelity_surrogate
from demotic.types import DeviceLike, EnergyValue, resolve_device

# Exact CODATA 2018 conversion factor: 1 eV = 23.06054783061903 kcal/mol
EV_TO_KCAL_MOL: float = 23.06054783061903

# Full 83-element OMol25 / HyFF periodic table (H..Bi, plus D=1) for proteins, nucleic acids, ligands & metals
ELEMENT_TO_Z: dict[str, int] = {
    "H": 1,
    "D": 1,
    "HE": 2,
    "LI": 3,
    "BE": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "NE": 10,
    "NA": 11,
    "MG": 12,
    "AL": 13,
    "SI": 14,
    "P": 15,
    "S": 16,
    "CL": 17,
    "AR": 18,
    "K": 19,
    "CA": 20,
    "SC": 21,
    "TI": 22,
    "V": 23,
    "CR": 24,
    "MN": 25,
    "FE": 26,
    "CO": 27,
    "NI": 28,
    "CU": 29,
    "ZN": 30,
    "GA": 31,
    "GE": 32,
    "AS": 33,
    "SE": 34,
    "BR": 35,
    "KR": 36,
    "RB": 37,
    "SR": 38,
    "Y": 39,
    "ZR": 40,
    "NB": 41,
    "MO": 42,
    "TC": 43,
    "RU": 44,
    "RH": 45,
    "PD": 46,
    "AG": 47,
    "CD": 48,
    "IN": 49,
    "SN": 50,
    "SB": 51,
    "TE": 52,
    "I": 53,
    "XE": 54,
    "CS": 55,
    "BA": 56,
    "LA": 57,
    "CE": 58,
    "PR": 59,
    "ND": 60,
    "PM": 61,
    "SM": 62,
    "EU": 63,
    "GD": 64,
    "TB": 65,
    "DY": 66,
    "HO": 67,
    "ER": 68,
    "TM": 69,
    "YB": 70,
    "LU": 71,
    "HF": 72,
    "TA": 73,
    "W": 74,
    "RE": 75,
    "OS": 76,
    "IR": 77,
    "PT": 78,
    "AU": 79,
    "HG": 80,
    "TL": 81,
    "PB": 82,
    "BI": 83,
}

# Single-bond covalent radii (A, Cordero et al. 2008) for topological 1-2/1-3 exclusions
_COV_R_BY_Z: dict[int, float] = {
    1: 0.31,
    3: 1.28,
    5: 0.84,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    11: 1.66,
    12: 1.41,
    14: 1.11,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    19: 2.03,
    20: 1.76,
    25: 1.39,
    26: 1.32,
    27: 1.26,
    28: 1.24,
    29: 1.32,
    30: 1.22,
    34: 1.20,
    35: 1.20,
    53: 1.39,
    78: 1.36,
    79: 1.36,
}

# Bondi / UFF van der Waals radii (A) and LJ well depths (kcal/mol) by atomic number
_VDW_R_BY_Z: dict[int, float] = {
    1: 1.20,
    3: 1.82,
    5: 1.92,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    11: 2.27,
    12: 1.73,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    19: 2.75,
    20: 2.31,
    25: 1.61,
    26: 1.52,
    27: 1.52,
    28: 1.63,
    29: 1.40,
    30: 1.39,
    34: 1.90,
    35: 1.85,
    53: 1.98,
    78: 1.75,
    79: 1.66,
}
_LJ_EPS_BY_Z: dict[int, float] = {
    1: 0.020,
    3: 0.025,
    5: 0.180,
    6: 0.105,
    7: 0.170,
    8: 0.210,
    9: 0.061,
    11: 0.030,
    12: 0.111,
    14: 0.402,
    15: 0.200,
    16: 0.250,
    17: 0.227,
    19: 0.035,
    20: 0.238,
    25: 0.013,
    26: 0.013,
    27: 0.014,
    28: 0.015,
    29: 0.005,
    30: 0.0125,
    34: 0.291,
    35: 0.251,
    53: 0.339,
    78: 0.080,
    79: 0.039,
}
# Approximate element partial charge proxy for analytical nonbonded reference backend
_PARTIAL_Q_BY_Z: dict[int, float] = {
    1: 0.12,
    6: 0.02,
    7: -0.35,
    8: -0.42,
    9: -0.25,
    11: 1.0,
    12: 2.0,
    15: 0.50,
    16: -0.15,
    17: -0.15,
    19: 1.0,
    20: 2.0,
    30: 2.0,
}


def discover_mlip_backends() -> dict[str, bool]:
    """Report which optional universal MLIP libraries are installed in the current environment."""
    pkgs = {
        "ase": "ase",
        "hyff": "hyff",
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
    res_keys = [(chains[i], int(arr.res_id[i]), str(arr.ins_code[i]).strip()) for i in range(n)]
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
    tree = KDTree(coords)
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
        if int(total_charge) != 0:
            raise ValueError(
                f"TorchCallableMLIPBackend({self._name!r}) wraps energy_fn(z, x), which has no "
                f"charge input channel; it cannot evaluate total_charge={total_charge}. "
                "Use HyFFBackend / ASEMLIPBackend or supply a charge-aware backend."
            )
        z_t = torch.as_tensor(atomic_numbers, dtype=torch.long, device=self.device)
        x_t = torch.tensor(coords_A, dtype=torch.float32, device=self.device, requires_grad=True)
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
        tree = KDTree(coords_np)
        raw_pairs = tree.query_pairs(r=self.cutoff_A)
        if not raw_pairs:
            return MLIPRawOutput(
                energy_kcal_mol=0.0,
                forces_kcal_mol_A=np.zeros((n, 3), dtype=np.float64),
            )

        if exclusion_pairs is None:
            # Build covalent 1-2 / 1-3 topology exclusions from covalent radii (never drops clashes > 1.85 A!)
            r_cov = np.array(
                [_COV_R_BY_Z.get(int(z), 0.76) for z in atomic_numbers], dtype=np.float64
            )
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
            dtype=torch.float64,
            device=self.device,
        )
        eps = torch.tensor(
            [_LJ_EPS_BY_Z.get(int(z), 0.10) for z in atomic_numbers],
            dtype=torch.float64,
            device=self.device,
        )
        q_raw = np.array(
            [_PARTIAL_Q_BY_Z.get(int(z), 0.0) for z in atomic_numbers], dtype=np.float64
        )
        # Shift partial charges uniformly to conserve declared total_charge exactly
        q_shift = (float(total_charge) - float(np.sum(q_raw))) / max(n, 1)
        q = torch.tensor(q_raw + q_shift, dtype=torch.float64, device=self.device)
        x = torch.tensor(coords_np, dtype=torch.float64, device=self.device, requires_grad=True)

        pair_arr = np.asarray(active_pairs, dtype=np.int64)
        ii = torch.as_tensor(pair_arr[:, 0], dtype=torch.long, device=self.device)
        jj = torch.as_tensor(pair_arr[:, 1], dtype=torch.long, device=self.device)

        diff = x[ii] - x[jj]  # (P, 3) — O(P) memory instead of O(N^2)!
        r = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)

        # Lorentz-Berthelot combining rules + soft-core shift (smooth finite repulsion even for severe clashes)
        sigma = 0.8908987 * (r_vdw[ii] + r_vdw[jj])  # r_min -> sigma
        eps_ij = torch.sqrt(eps[ii] * eps[jj])
        r_eff = torch.sqrt(r * r + self.softcore_delta_A**2)
        sr = sigma / r_eff
        sr6 = sr**6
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
class MLIPScoreReport(DemoticReport):
    """Units-typed potential energy & atomic force report from an MLIP backend."""

    pose_name: str
    backend_name: str
    n_atoms: int
    energy: EnergyValue  # strictly kcal/mol
    forces_kcal_mol_A: np.ndarray
    fmax_kcal_mol_A: float
    rms_force_kcal_mol_A: float
    is_classical_proxy: bool = False
    provenance: ProvenanceStamp | None = None


@dataclass(frozen=True)
class MLIPBindingReport:
    """Bound-minus-separated rigid/relaxed interface interaction energy from an MLIP or proxy backend.

    When ``is_classical_proxy=True`` (built-in ``AnalyticalNonbondedBackend``), ``dG_bind`` is an
    uncalibrated soft-core LJ + distance-dependent Coulomb proxy, NOT a solvated or quantum-grade
    experimental binding free energy.
    """

    pose_name: str
    interface: str
    backend_name: str
    dG_bind: EnergyValue  # rigid/relaxed interaction energy estimate (kcal/mol; NOT solvated experimental dG unless solvent+entropy included!)
    complex_energy: EnergyValue
    partner_a_energy: EnergyValue
    partner_b_energy: EnergyValue
    is_classical_proxy: bool = False
    energy_semantics: str = "mlip_interaction_energy_estimate"
    provenance: ProvenanceStamp | None = None

    @property
    def interaction_energy_estimate(self) -> EnergyValue:
        """Explicit physical alias clarifying ``dG_bind`` is an interaction-energy estimate (no entropy/bulk solvent)."""
        return self.dG_bind

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "interface": self.interface,
            "backend_name": self.backend_name,
            "dG_bind": self.dG_bind.to_dict(),
            "interaction_energy_estimate": self.dG_bind.to_dict(),
            "energy_semantics": self.energy_semantics,
            "complex_energy": self.complex_energy.to_dict(),
            "partner_a_energy": self.partner_a_energy.to_dict(),
            "partner_b_energy": self.partner_b_energy.to_dict(),
            "is_classical_proxy": self.is_classical_proxy,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _infer_pose_formal_charge(pose: Pose, ph: float = 7.4) -> int:
    """Estimate integer net formal charge of ``pose`` at physiological pH, excluding disulfide-bonded cystines."""
    from demotic.core.utils import residue_charge_at_ph

    arr = pose._atom_array_readonly()
    # Identify disulfide-bonded Cys (SG-SG <= 2.6 A) so cystines do NOT contribute free-thiol charge
    disulfide_keys: set[tuple[str, int, str]] = set()
    sg_mask = (arr.atom_name == "SG") & np.isin(arr.res_name, ["CYS", "CYX", "CYD"])
    sg_idxs = np.flatnonzero(sg_mask)
    if sg_idxs.size >= 2:
        sg_coords = np.asarray(arr.coord[sg_idxs], dtype=np.float64)
        sg_keys = [
            (str(arr.chain_id[i]).strip() or "A", int(arr.res_id[i]), str(arr.ins_code[i]).strip())
            for i in sg_idxs
        ]
        for a, b in KDTree(sg_coords).query_pairs(r=2.6):
            if sg_keys[a] != sg_keys[b]:
                disulfide_keys.add(sg_keys[a])
                disulfide_keys.add(sg_keys[b])

    q_sum = 0.0
    for r in pose.residues:
        if not r.is_polymer:
            continue
        rkey = (r.chain_id, r.res_id, r.ins_code)
        if r.res_name.strip().upper() in ("CYX", "CYD") or rkey in disulfide_keys:
            continue
        q_sum += residue_charge_at_ph(r.res_name, ph)
    return int(round(q_sum))


class MLIPScoreFunction:
    """Unified Demotic scoring wrapper over pluggable MLIP backends (or built-in classical proxy)."""

    def __init__(
        self,
        backend: MLIPBackend | None = None,
        *,
        device: DeviceLike = "auto",
    ) -> None:
        self.backend: MLIPBackend = (
            backend if backend is not None else AnalyticalNonbondedBackend(device=device)
        )

    def score_pose(self, pose: Pose, *, total_charge: int | None = None) -> MLIPScoreReport:
        """Evaluate units-typed energy (kcal/mol) and exact atomic forces on ``pose``."""
        zs, coords = _pose_to_atomic_arrays(pose)
        eff_charge = _infer_pose_formal_charge(pose) if total_charge is None else int(total_charge)
        is_proxy = isinstance(self.backend, AnalyticalNonbondedBackend)
        if isinstance(self.backend, AnalyticalNonbondedBackend):
            excl = _pose_exclusion_pairs(pose)
            raw = self.backend.evaluate(zs, coords, total_charge=eff_charge, exclusion_pairs=excl)
        else:
            raw = self.backend.evaluate(zs, coords, total_charge=eff_charge)
        fnorms = np.linalg.norm(raw.forces_kcal_mol_A, axis=1) if len(zs) > 0 else np.zeros(1)
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "backend": self.backend.name,
                "n_atoms": len(zs),
                "total_charge": eff_charge,
                "is_classical_proxy": is_proxy,
            },
            device=str(getattr(self.backend, "device", pose.device)),
        )
        return MLIPScoreReport(
            pose_name=pose.name,
            backend_name=self.backend.name,
            n_atoms=len(zs),
            energy=EnergyValue(raw.energy_kcal_mol, "kcal/mol"),
            forces_kcal_mol_A=raw.forces_kcal_mol_A,
            fmax_kcal_mol_A=float(np.max(fnorms)),
            rms_force_kcal_mol_A=float(np.sqrt(np.mean(fnorms**2))),
            is_classical_proxy=is_proxy,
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
        charge_a: int | None = None,
        charge_b: int | None = None,
    ) -> MLIPBindingReport:
        """Compute ``dG_bind = E(complex_AB) - E(partner_A) - E(partner_B)`` in strict kcal/mol.

        Isolates ONLY the participating chains ``chains_a + chains_b`` for ``E(complex_AB)`` so
        spectator chains in multi-chain asymmetric units never contaminate binding energies.
        """
        chains_a, chains_b = parse_interface_spec(pose, interface)
        iface_label = (
            interface if isinstance(interface, str) else f"{''.join(chains_a)}_{''.join(chains_b)}"
        )
        all_iface_chains = list(chains_a) + list(chains_b)
        pose_ab = (
            pose
            if set(all_iface_chains) == set(pose.chains)
            else pose.extract_chains(all_iface_chains, no_opt_h=True)
        )
        pose_a = pose.extract_chains(list(chains_a), no_opt_h=True)
        pose_b = pose.extract_chains(list(chains_b), no_opt_h=True)

        qa = _infer_pose_formal_charge(pose_a) if charge_a is None else int(charge_a)
        qb = _infer_pose_formal_charge(pose_b) if charge_b is None else int(charge_b)
        is_proxy = isinstance(self.backend, AnalyticalNonbondedBackend)
        rep_ab = self.score_pose(pose_ab, total_charge=qa + qb)
        rep_a = self.score_pose(pose_a, total_charge=qa)
        rep_b = self.score_pose(pose_b, total_charge=qb)
        dg = rep_ab.energy - rep_a.energy - rep_b.energy
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "backend": self.backend.name,
                "interface": iface_label,
                "charge_a": qa,
                "charge_b": qb,
                "is_classical_proxy": is_proxy,
            },
            device=str(getattr(self.backend, "device", pose.device)),
        )
        return MLIPBindingReport(
            pose_name=pose.name,
            interface=iface_label,
            backend_name=self.backend.name,
            dG_bind=dg,
            complex_energy=rep_ab.energy,
            partner_a_energy=rep_a.energy,
            partner_b_energy=rep_b.energy,
            is_classical_proxy=is_proxy,
            energy_semantics=(
                "classical_proxy_interaction_energy_estimate"
                if is_proxy
                else "mlip_interaction_energy_estimate"
            ),
            provenance=prov,
        )


# ---------------------------------------------------------------------------
# HyFF (83-Element OMol25 MLFF) Adapter, Conservative-Force Audit & Multi-Fidelity CV
# ---------------------------------------------------------------------------


class HyFFBackend:
    """Charge- and spin-aware bridge for Tencent Hunyuan HyFF / first-principles OMol25 MLFFs.

    Supports all 83 OMol25 elements (H..Bi) with explicit ``total_charge`` and
    ``spin_multiplicity``. Accepts either an injected ASE-compatible/callable evaluator
    (returning ``(energy_eV, forces_eV_A)`` or ``MLIPRawOutput``) or loads an installed
    ``hyff`` package checkpoint cleanly, failing loud with actionable install guidance
    when neither is present.
    """

    def __init__(
        self,
        *,
        variant: str = "andante",
        spin_multiplicity: int = 1,
        evaluator: Callable[[np.ndarray, np.ndarray, int, int], tuple[float, np.ndarray]]
        | None = None,
        units: str = "eV",
    ) -> None:
        if int(spin_multiplicity) < 1:
            raise ValueError(f"spin_multiplicity must be >= 1, got {spin_multiplicity}.")
        if units not in ("eV", "kcal/mol"):
            raise ValueError(f"units must be 'eV' or 'kcal/mol', got {units!r}.")
        self.variant = variant
        self.spin_multiplicity = int(spin_multiplicity)
        self._evaluator = evaluator
        self._units = units

    @property
    def name(self) -> str:
        return f"hyff:{self.variant}(spin={self.spin_multiplicity})"

    def evaluate(
        self,
        atomic_numbers: np.ndarray,
        coords_A: np.ndarray,
        *,
        total_charge: int = 0,
        spin_multiplicity: int | None = None,
    ) -> MLIPRawOutput:
        zs = np.asarray(atomic_numbers, dtype=np.int64)
        xyz = np.asarray(coords_A, dtype=np.float64)
        if np.any((zs < 1) | (zs > 83)):
            bad = sorted(set(zs[(zs < 1) | (zs > 83)].tolist()))
            raise ValueError(
                f"HyFF supports 83 OMol25 elements (1 <= Z <= 83); got unsupported Z={bad}."
            )
        spin = self.spin_multiplicity if spin_multiplicity is None else int(spin_multiplicity)
        if self._evaluator is not None:
            e_raw, f_raw = self._evaluator(zs, xyz, int(total_charge), spin)
            scale = EV_TO_KCAL_MOL if self._units == "eV" else 1.0
            return MLIPRawOutput(
                energy_kcal_mol=float(e_raw) * scale,
                forces_kcal_mol_A=np.asarray(f_raw, dtype=np.float64) * scale,
            )
        if importlib.util.find_spec("hyff") is None:
            raise ImportError(
                "Tencent Hunyuan `hyff` is not installed in this environment. "
                "Install from https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff "
                "or pass an explicit `evaluator=` callable to HyFFBackend."
            )
        import hyff

        calc = hyff.load_calculator(self.variant)
        e_ev, f_ev = calc.predict(zs, xyz, charge=int(total_charge), spin=spin)
        return MLIPRawOutput(
            energy_kcal_mol=float(e_ev) * EV_TO_KCAL_MOL,
            forces_kcal_mol_A=np.asarray(f_ev, dtype=np.float64) * EV_TO_KCAL_MOL,
        )


@dataclass(frozen=True)
class ConservativeForceAuditReport(DemoticReport):
    """Finite-difference verification of exact force conservativeness ``F == -dE/dx``."""

    backend_name: str
    passed: bool
    step_A: float
    n_components_checked: int
    max_abs_error_kcal_mol_A: float
    rms_error_kcal_mol_A: float
    tolerance_kcal_mol_A: float
    summary: str
    n_components_total: int = 0
    fraction_components_checked: float = 1.0
    verdict: Literal["passed", "failed", "underpowered_audit"] = "passed"


def audit_conservative_forces(
    backend: MLIPBackend,
    atomic_numbers: np.ndarray,
    coords_A: np.ndarray,
    *,
    total_charge: int = 0,
    step_A: float = 1e-4,
    tolerance_kcal_mol_A: float = 1e-2,
    max_atoms_to_check: int = 6,
    min_fraction_checked: float = 0.05,
    seed: int = 42,
) -> ConservativeForceAuditReport:
    """Verify via central finite differences that MLIP forces satisfy ``F == -grad E(x)``.

    Samples atoms uniformly across the full molecule (not only N-terminal atoms 0..k) and freezes
    topology exclusion pairs across finite-difference perturbations for ``AnalyticalNonbondedBackend``
    so pairs near the covalent-bond distance cutoff never jump discontinuously across ``+/- step_A``.
    """
    zs = np.asarray(atomic_numbers, dtype=np.int64)
    xyz = np.asarray(coords_A, dtype=np.float64)
    if step_A <= 0.0:
        raise ValueError(f"step_A must be > 0, got {step_A}.")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(zs) != xyz.shape[0] or len(zs) == 0:
        raise ValueError("Expected non-empty matching atomic_numbers [N] and coords_A [N, 3].")

    frozen_excl: set[tuple[int, int]] | None = None
    if isinstance(backend, AnalyticalNonbondedBackend):
        n_at = len(zs)
        tree = KDTree(xyz)
        raw_pairs = tree.query_pairs(r=backend.cutoff_A)
        r_cov = np.array([_COV_R_BY_Z.get(int(z), 0.76) for z in zs], dtype=np.float64)
        adj: list[list[int]] = [[] for _ in range(n_at)]
        for i, j in raw_pairs:
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if d <= float(r_cov[i] + r_cov[j]) + 0.30:
                adj[i].append(j)
                adj[j].append(i)
        frozen_excl = set()
        for i in range(n_at):
            for j in adj[i]:
                a, b = (i, j) if i < j else (j, i)
                frozen_excl.add((a, b))
                for k in adj[j]:
                    if k != i:
                        a2, b2 = (i, k) if i < k else (k, i)
                        frozen_excl.add((a2, b2))
        base = backend.evaluate(zs, xyz, total_charge=total_charge, exclusion_pairs=frozen_excl)
    else:
        base = backend.evaluate(zs, xyz, total_charge=total_charge)
    f_analytic = np.asarray(base.forces_kcal_mol_A, dtype=np.float64)
    n_atoms = len(zs)
    n_comp_total = 3 * n_atoms
    n_check = min(n_atoms, max(1, int(max_atoms_to_check)))
    if n_check == n_atoms:
        check_indices = list(range(n_atoms))
    else:
        rng = np.random.default_rng(int(seed))
        check_indices = sorted(int(i) for i in rng.choice(n_atoms, size=n_check, replace=False))

    errs: list[float] = []
    for i in check_indices:
        for axis in range(3):
            xp = xyz.copy()
            xm = xyz.copy()
            xp[i, axis] += step_A
            xm[i, axis] -= step_A
            if isinstance(backend, AnalyticalNonbondedBackend) and frozen_excl is not None:
                ep = backend.evaluate(
                    zs, xp, total_charge=total_charge, exclusion_pairs=frozen_excl
                ).energy_kcal_mol
                em = backend.evaluate(
                    zs, xm, total_charge=total_charge, exclusion_pairs=frozen_excl
                ).energy_kcal_mol
            else:
                ep = backend.evaluate(zs, xp, total_charge=total_charge).energy_kcal_mol
                em = backend.evaluate(zs, xm, total_charge=total_charge).energy_kcal_mol
            f_fd = -(ep - em) / (2.0 * step_A)
            errs.append(float(abs(f_analytic[i, axis] - f_fd)))

    max_err = max(errs)
    rms_err = float(np.sqrt(np.mean(np.square(errs))))
    frac_checked = float(len(errs)) / float(max(n_comp_total, 1))
    coverage_ok = (n_check == n_atoms) or (frac_checked >= float(min_fraction_checked))
    if max_err > float(tolerance_kcal_mol_A):
        verdict: Literal["passed", "failed", "underpowered_audit"] = "failed"
        passed = False
        summary = (
            f"Conservative-force audit ({backend.name}): FAILED — "
            f"max|F + grad E| = {max_err:.5f} > tol={tolerance_kcal_mol_A:.4g} kcal/(mol*A) "
            f"(checked {len(errs)}/{n_comp_total} components = {100.0 * frac_checked:.1f}%)."
        )
    elif not coverage_ok:
        verdict = "underpowered_audit"
        passed = False
        summary = (
            f"Conservative-force audit ({backend.name}): UNDERPOWERED_AUDIT — "
            f"max|F + grad E| = {max_err:.5f} <= tol={tolerance_kcal_mol_A:.4g} on sampled atoms, "
            f"but coverage {len(errs)}/{n_comp_total} ({100.0 * frac_checked:.2f}%) is below floor "
            f"({100.0 * float(min_fraction_checked):.1f}%). "
            f"Increase max_atoms_to_check >= {math.ceil(float(min_fraction_checked) * n_atoms)}."
        )
    else:
        verdict = "passed"
        passed = True
        summary = (
            f"Conservative-force audit ({backend.name}): PASSED — "
            f"max|F + grad E| = {max_err:.5f} kcal/(mol*A) (tol={tolerance_kcal_mol_A:.4g}, "
            f"checked {len(errs)}/{n_comp_total} components = {100.0 * frac_checked:.1f}%)."
        )
    return ConservativeForceAuditReport(
        backend_name=backend.name,
        passed=passed,
        step_A=float(step_A),
        n_components_checked=len(errs),
        n_components_total=n_comp_total,
        fraction_components_checked=frac_checked,
        max_abs_error_kcal_mol_A=max_err,
        rms_error_kcal_mol_A=rms_err,
        tolerance_kcal_mol_A=float(tolerance_kcal_mol_A),
        summary=summary,
        verdict=verdict,
    )


@dataclass(frozen=True)
class MultiFidelityMLIPReport:
    """Peherstorfer-Willcox multi-fidelity control-variate estimate with Lean-4 Surrogate-Paradox guard."""

    n_paired: int
    n_low_total: int
    pearson_r: float
    control_variate_alpha: float
    high_fidelity_naive_mean: float
    multifidelity_cv_mean: float
    estimated_variance_reduction: float
    certificate: TheoremCertificate
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n_paired": self.n_paired,
            "n_low_total": self.n_low_total,
            "pearson_r": round(self.pearson_r, 5),
            "control_variate_alpha": round(self.control_variate_alpha, 5),
            "high_fidelity_naive_mean": round(self.high_fidelity_naive_mean, 5),
            "multifidelity_cv_mean": round(self.multifidelity_cv_mean, 5),
            "estimated_variance_reduction": round(self.estimated_variance_reduction, 4),
            "certificate": self.certificate.to_dict(),
            "summary": self.summary,
        }


def evaluate_multifidelity_mlip(
    low_paired: Sequence[float],
    high_paired: Sequence[float],
    *,
    cost_low: float,
    cost_high: float,
    low_all: Sequence[float] | None = None,
    corr_treatment_surrogate: float | None = None,
) -> MultiFidelityMLIPReport:
    """Combine fast surrogate (HyFF/beta2016) + slow reference (QM/OpenMM) via optimal control variates.

    Attaches Lean-4 ``MultiFidelity.lean`` + ``SurrogateParadox.lean`` certificate so low-correlation
    surrogates or paradox-prone surrogates are caught before corrupting design decisions.
    """
    lo = np.asarray(low_paired, dtype=np.float64)
    hi = np.asarray(high_paired, dtype=np.float64)
    if lo.ndim != 1 or hi.ndim != 1 or lo.size != hi.size or lo.size < 3:
        raise ValueError("low_paired and high_paired must be 1D sequences of equal length >= 3.")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("low_paired and high_paired must contain only finite values.")

    var_lo = float(np.var(lo, ddof=1))
    var_hi = float(np.var(hi, ddof=1))
    cov = float(np.cov(lo, hi, ddof=1)[0, 1])
    rho = (cov / math.sqrt(var_lo * var_hi)) if (var_lo > 0.0 and var_hi > 0.0) else 0.0
    rho = max(-1.0, min(1.0, rho))
    alpha_opt = (cov / var_lo) if var_lo > 0.0 else 0.0

    lo_full = np.asarray(low_all, dtype=np.float64) if low_all is not None else lo
    hf_mean = float(np.mean(hi))
    cv_mean = hf_mean + alpha_opt * (float(np.mean(lo_full)) - float(np.mean(lo)))

    cert = certify_multifidelity_surrogate(
        corr_surrogate_truth=round(rho, 6),
        cost_high_fidelity=cost_high,
        cost_low_fidelity=cost_low,
        corr_treatment_surrogate=round(float(corr_treatment_surrogate), 6)
        if corr_treatment_surrogate is not None
        else None,
    )
    vr = float(cert.metrics["mf_effective_speedup"])
    summary = (
        f"Multi-fidelity CV (n_paired={lo.size}, n_low={lo_full.size}, r={rho:.3f}, alpha*={alpha_opt:.3f}): "
        f"HF mean={hf_mean:.4f} -> CV mean={cv_mean:.4f} ({vr:.2f}x speedup; cert={cert.verdict})."
    )
    return MultiFidelityMLIPReport(
        n_paired=int(lo.size),
        n_low_total=int(lo_full.size),
        pearson_r=rho,
        control_variate_alpha=alpha_opt,
        high_fidelity_naive_mean=hf_mean,
        multifidelity_cv_mean=cv_mean,
        estimated_variance_reduction=vr,
        certificate=cert,
        summary=summary,
    )
