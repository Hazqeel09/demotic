"""Differentiable PyTorch geometric restraint potentials.

All restraints operate directly on coordinate tensors of shape ``(B, N, 3)`` or
``(N, 3)`` and are smooth, numerically stable, and fully compatible with PyTorch
automatic differentiation (L-BFGS, Adam, or end-to-end ML backpropagation).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

import torch


def _ensure_batched(coords: torch.Tensor) -> torch.Tensor:
    if coords.ndim == 2:
        return coords.unsqueeze(0)
    if coords.ndim == 3:
        return coords
    raise ValueError(f"Expected coords of shape (N, 3) or (B, N, 3), got {tuple(coords.shape)}.")


class Restraint(ABC):
    """Abstract base class for differentiable coordinate restraints."""

    @abstractmethod
    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """Return per-pose restraint energy tensor of shape ``(B,)``."""


class HarmonicCoordinateRestraint(Restraint):
    """Harmonic positional tether: ``0.5 * k * sum_i ||x_i - x0_i||^2``."""

    def __init__(
        self,
        atom_indices: Sequence[int] | torch.Tensor,
        target_coords: torch.Tensor,
        *,
        k: float = 1.0,
    ) -> None:
        if k < 0.0:
            raise ValueError(f"Force constant k must be >= 0, got {k}.")
        self.atom_indices = torch.as_tensor(atom_indices, dtype=torch.long)
        target = target_coords.detach().clone()
        if target.ndim == 2:
            target = target.unsqueeze(0)
        if target.shape[1] != len(self.atom_indices) or target.shape[2] != 3:
            raise ValueError(
                f"target_coords shape {tuple(target.shape)} incompatible with "
                f"{len(self.atom_indices)} atom indices."
            )
        self.target_coords = target
        self.k = float(k)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        c = _ensure_batched(coords)
        idx = self.atom_indices.to(device=c.device)
        tgt = self.target_coords.to(device=c.device, dtype=c.dtype)
        diff = c[:, idx, :] - tgt
        return 0.5 * self.k * (diff * diff).sum(dim=(-1, -2))


class HarmonicDistanceRestraint(Restraint):
    """Harmonic pairwise distance restraint: ``0.5 * k * (d_ij - d0)^2``."""

    def __init__(
        self,
        atom_i: int,
        atom_j: int,
        target_distance: float,
        *,
        k: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        if atom_i == atom_j:
            raise ValueError("Distance restraint requires two distinct atom indices.")
        if target_distance < 0.0 or k < 0.0:
            raise ValueError("target_distance and k must be >= 0.")
        self.atom_i = int(atom_i)
        self.atom_j = int(atom_j)
        self.target_distance = float(target_distance)
        self.k = float(k)
        self.eps = float(eps)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        c = _ensure_batched(coords)
        diff = c[:, self.atom_i, :] - c[:, self.atom_j, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)
        delta = dist - self.target_distance
        return 0.5 * self.k * delta * delta


class FlatBottomDistanceRestraint(Restraint):
    """Zero penalty within ``[lower, upper]``, smooth harmonic wall outside."""

    def __init__(
        self,
        atom_i: int,
        atom_j: int,
        lower: float,
        upper: float,
        *,
        k: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        if atom_i == atom_j:
            raise ValueError("Distance restraint requires two distinct atom indices.")
        if lower < 0.0 or upper < lower or k < 0.0:
            raise ValueError(f"Invalid bounds [{lower}, {upper}] or k={k}.")
        self.atom_i = int(atom_i)
        self.atom_j = int(atom_j)
        self.lower = float(lower)
        self.upper = float(upper)
        self.k = float(k)
        self.eps = float(eps)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        c = _ensure_batched(coords)
        diff = c[:, self.atom_i, :] - c[:, self.atom_j, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)
        below = torch.relu(self.lower - dist)
        above = torch.relu(dist - self.upper)
        return 0.5 * self.k * (below * below + above * above)


class DihedralRestraint(Restraint):
    """Smooth periodic torsion restraint: ``k * (1 - cos(phi - target_rad))``."""

    def __init__(
        self,
        atom_i: int,
        atom_j: int,
        atom_k: int,
        atom_l: int,
        target_rad: float,
        *,
        k: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        if len({atom_i, atom_j, atom_k, atom_l}) != 4:
            raise ValueError("Dihedral restraint requires 4 distinct atom indices.")
        if k < 0.0:
            raise ValueError(f"Force constant k must be >= 0, got {k}.")
        self.atoms = (int(atom_i), int(atom_j), int(atom_k), int(atom_l))
        self.target_rad = float(target_rad)
        self.k = float(k)
        self.eps = float(eps)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        c = _ensure_batched(coords)
        i, j, k, l_idx = self.atoms
        p0, p1, p2, p3 = c[:, i], c[:, j], c[:, k], c[:, l_idx]
        b0 = p0 - p1
        b1 = p2 - p1
        b2 = p3 - p2
        b1_unit = b1 / torch.sqrt((b1 * b1).sum(dim=-1, keepdim=True) + self.eps)
        v = b0 - (b0 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
        w = b2 - (b2 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
        x = (v * w).sum(dim=-1)
        y = (torch.linalg.cross(b1_unit, v, dim=-1) * w).sum(dim=-1)
        phi = torch.atan2(y, x + self.eps)
        return self.k * (1.0 - torch.cos(phi - self.target_rad))


class RestraintSet(Restraint):
    """Additive collection of differentiable restraints."""

    def __init__(self, restraints: Iterable[Restraint] = ()) -> None:
        self.restraints: list[Restraint] = list(restraints)

    def add(self, restraint: Restraint) -> RestraintSet:
        self.restraints.append(restraint)
        return self

    def __len__(self) -> int:
        return len(self.restraints)

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        c = _ensure_batched(coords)
        if not self.restraints:
            return torch.zeros(c.shape[0], device=c.device, dtype=c.dtype)
        total = self.restraints[0](c)
        for r in self.restraints[1:]:
            total = total + r(c)
        return total
