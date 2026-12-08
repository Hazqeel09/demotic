"""GPU-native, PyTorch-differentiable Rosetta beta2016 ScoreFunction wrapper.

Wraps ``tmol.ScoreFunction`` with:
- Safe non-mutating score function instances (never corrupts tmol's global cache)
- PyRosetta-friendly aliases (``fa_atr``, ``fa_rep``, ``fa_sol``, ``fa_dun``)
- Per-pose, per-term, per-residue, and symmetric residue-pair energy matrices
- Native PyTorch autograd gradients and ``nn.Module`` integration with restraints
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import tmol
import torch
import torch.nn as nn
from tmol import ParameterDatabase, ScoreType
from tmol.score import _non_memoized_beta2016

from demotic.core.batch import PoseBatch
from demotic.core.pose import Pose
from demotic.scoring.determinism import cuda_score_noise_floor_reu
from demotic.scoring.restraints import Restraint
from demotic.types import DeviceLike, EnergyValue, resolve_device

# Convenient PyRosetta-familiar aliases mapped onto canonical tmol ScoreType names
SCORE_TERM_ALIASES: dict[str, str] = {
    "fa_atr": "fa_ljatr",
    "fa_rep": "fa_ljrep",
    "fa_sol": "fa_lk",
    "fa_dun": "dunbrack_rot",
    "rama_prepro": "rama",
}


def _resolve_score_type(name: str | ScoreType) -> ScoreType:
    if isinstance(name, ScoreType):
        return name
    key = SCORE_TERM_ALIASES.get(name.strip(), name.strip())
    try:
        return ScoreType[key]
    except KeyError as exc:
        valid = [st.name for st in ScoreType if st != ScoreType.n_score_types]
        raise KeyError(
            f"Unknown score term {name!r}. Valid canonical terms: {valid}; "
            f"aliases: {sorted(SCORE_TERM_ALIASES)}"
        ) from exc


@dataclass(frozen=True)
class ScoreBreakdown:
    """Weighted total energy and per-term decomposition (in Rosetta Energy Units, REU)."""

    total: float
    terms: dict[str, float]

    @property
    def total_energy(self) -> EnergyValue:
        """Units-typed total Rosetta energy (``REU``)."""
        return EnergyValue(self.total, "REU")

    def to_dict(self) -> dict[str, float]:
        out = {"total": self.total}
        out.update(self.terms)
        return out


class DifferentiableEnergyModule(nn.Module):
    """PyTorch ``nn.Module`` computing differentiable ``tmol`` energy + optional restraints.

    Accepts coordinates in Demotic's canonical ``AtomArray`` / ``Pose.coords`` atom order,
    evaluates ``restraint`` in that exact order, and differentiably maps coordinates into
    ``tmol``'s internal ``PoseStack`` slot order so ``dE/dx`` matches ``Pose.to_atom_array()``
    atom-for-atom.
    """

    def __init__(
        self,
        tmol_scorer: nn.Module,
        restraint: Restraint | None = None,
        *,
        to_stack_coords: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.tmol_scorer = tmol_scorer
        self.restraint = restraint
        self._to_stack_coords = to_stack_coords

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim == 2:
            coords = coords.unsqueeze(0)
        stack_coords = (
            self._to_stack_coords(coords) if self._to_stack_coords is not None else coords
        )
        energy = self.tmol_scorer(stack_coords)
        if self.restraint is not None:
            energy = energy + self.restraint(coords)
        return energy


class ScoreFunction:
    """Demotic all-atom differentiable score function (Rosetta ``beta2016`` / ``beta_nov2016_cart``)."""

    def __init__(
        self,
        *,
        device: DeviceLike = "auto",
        weights: Mapping[str | ScoreType, float] | None = None,
        param_db: ParameterDatabase | None = None,
    ) -> None:
        self._device = resolve_device(device)
        self._param_db = param_db if param_db is not None else ParameterDatabase.get_default()
        # Always construct a fresh ScoreFunction so caller weight edits never leak globally
        self._sfxn = _non_memoized_beta2016(self._device, self._param_db)
        if weights:
            for term, w in weights.items():
                self.set_weight(term, w)

    @classmethod
    def beta2016(
        cls,
        *,
        device: DeviceLike = "auto",
        weights: Mapping[str | ScoreType, float] | None = None,
        param_db: ParameterDatabase | None = None,
    ) -> ScoreFunction:
        """Create a fresh ``beta_nov2016_cart`` all-atom score function."""
        return cls(device=device, weights=weights, param_db=param_db)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tmol_sfxn(self) -> tmol.ScoreFunction:
        return self._sfxn

    def clone(self, *, device: DeviceLike = None) -> ScoreFunction:
        """Return an independent copy with identical term weights."""
        target_dev = resolve_device(device) if device is not None else self._device
        return ScoreFunction(
            device=target_dev,
            weights=self.weights(),
            param_db=self._param_db,
        )

    def set_weight(self, term: str | ScoreType, weight: float) -> ScoreFunction:
        st = _resolve_score_type(term)
        self._sfxn.set_weight(st, float(weight))
        return self

    def get_weight(self, term: str | ScoreType) -> float:
        st = _resolve_score_type(term)
        return float(self._sfxn.get_weight(st))

    def weights(self) -> dict[str, float]:
        return {st.name: float(self._sfxn.get_weight(st)) for st in self._sfxn.all_score_types()}

    def _sfxn_for(self, pose_or_batch: Pose | PoseBatch) -> tmol.ScoreFunction:
        """Ensure score function device & param_db match the target pose/batch."""
        if pose_or_batch.device == self._device and pose_or_batch.param_db is self._param_db:
            return self._sfxn
        return ScoreFunction(
            device=pose_or_batch.device,
            weights=self.weights(),
            param_db=pose_or_batch.param_db,
        ).tmol_sfxn

    def __call__(self, target: Pose | PoseBatch) -> float | np.ndarray:
        """Evaluate total energy (float for ``Pose``, 1D ndarray for ``PoseBatch``)."""
        if isinstance(target, Pose):
            return self.score(target)
        if isinstance(target, PoseBatch):
            return self.score_batch(target)
        raise TypeError(f"Expected Pose or PoseBatch, got {type(target).__name__}.")

    def score(self, pose: Pose) -> float:
        """Evaluate total weighted energy (REU) of a single ``Pose``."""
        sfxn = self._sfxn_for(pose)
        scorer = sfxn.render_whole_pose_scoring_module(pose.pose_stack)
        with torch.no_grad():
            val = float(scorer(pose.pose_stack.coords)[0].item())
        pose.scores["total_score"] = val
        return val

    def score_breakdown(self, pose: Pose) -> ScoreBreakdown:
        """Evaluate total energy and exact weighted contribution of every active term."""
        sfxn = self._sfxn_for(pose)
        scorer = sfxn.render_whole_pose_scoring_module(pose.pose_stack)
        with torch.no_grad():
            contribs = scorer(pose.pose_stack.coords, sum_terms=False)
        terms = {
            st.name: float(vals[0].item())
            for st, vals in zip(sfxn.all_score_types(), contribs, strict=True)
        }
        total = float(sum(terms.values()))
        pose.scores["total_score"] = total
        return ScoreBreakdown(total=total, terms=terms)

    def score_batch(self, batch: PoseBatch) -> np.ndarray:
        """Evaluate total energy for every structure in a ``PoseBatch`` in one pass."""
        sfxn = self._sfxn_for(batch)
        scorer = sfxn.render_whole_pose_scoring_module(batch.pose_stack)
        with torch.no_grad():
            vals = scorer(batch.coords)
        return vals.detach().cpu().numpy().astype(np.float64)

    def score_batch_breakdown(self, batch: PoseBatch) -> list[ScoreBreakdown]:
        """Evaluate full per-term energy breakdown for every pose in a ``PoseBatch``."""
        sfxn = self._sfxn_for(batch)
        scorer = sfxn.render_whole_pose_scoring_module(batch.pose_stack)
        with torch.no_grad():
            contribs = scorer(batch.coords, sum_terms=False)
        score_types = list(sfxn.all_score_types())
        contribs_np = [v.detach().cpu().numpy() for v in contribs]

        out: list[ScoreBreakdown] = []
        for p_idx in range(batch.n_poses):
            terms = {
                st.name: float(arr[p_idx]) for st, arr in zip(score_types, contribs_np, strict=True)
            }
            out.append(ScoreBreakdown(total=float(sum(terms.values())), terms=terms))
        return out

    def residue_pair_energies_by_term(
        self,
        pose: Pose,
    ) -> dict[str, np.ndarray]:
        """Compute symmetric ``(n_res, n_res)`` energy matrices for EVERY active score term in ONE pass.

        Avoids re-rendering the block-pair scoring module per term (5-10x faster for
        interface energy decomposition).
        """
        sfxn = self._sfxn_for(pose)
        bp_scorer = sfxn.render_block_pair_scoring_module(pose.pose_stack)
        n_res = pose.n_residues
        score_types = list(sfxn.all_score_types())

        with torch.no_grad():
            raw_all = bp_scorer(pose.pose_stack.coords, sum_terms=False)

        out: dict[str, np.ndarray] = {}
        for t_idx, st in enumerate(score_types):
            if float(sfxn.get_weight(st)) == 0.0:
                continue
            mat = raw_all[t_idx, 0, :n_res, :n_res].detach().cpu().numpy().astype(np.float64)
            diag = np.diag(np.diag(mat))
            off = mat - diag
            out[st.name] = diag + off + off.T
        return out

    def residue_pair_energies(
        self,
        pose: Pose,
        *,
        term: str | ScoreType | None = None,
    ) -> np.ndarray:
        """Compute symmetric residue-pair energy matrix of shape ``(n_res, n_res)``.

        Diagonal entries ``M[i, i]`` hold one-body + intra-residue energies;
        off-diagonal entries ``M[i, j] == M[j, i]`` hold the full two-body
        interaction energy between residue ``i`` and residue ``j`` (combining
        both stored orientations of tmol's block-pair tensor).
        """
        sfxn = self._sfxn_for(pose)
        bp_scorer = sfxn.render_block_pair_scoring_module(pose.pose_stack)
        n_res = pose.n_residues

        with torch.no_grad():
            if term is None:
                raw = bp_scorer(pose.pose_stack.coords, sum_terms=True)[0, :n_res, :n_res]
            else:
                target_st = _resolve_score_type(term)
                score_types = list(sfxn.all_score_types())
                if target_st not in score_types:
                    return np.zeros((n_res, n_res), dtype=np.float64)
                t_idx = score_types.index(target_st)
                raw = bp_scorer(pose.pose_stack.coords, sum_terms=False)[t_idx, 0, :n_res, :n_res]

        mat = raw.detach().cpu().numpy().astype(np.float64)
        diag = np.diag(np.diag(mat))
        off = mat - diag
        # tmol stores directed orientations; sum both directions symmetrically
        return diag + off + off.T

    def residue_energies(self, pose: Pose) -> np.ndarray:
        """Per-residue total energy of shape ``(n_res,)`` whose sum equals ``score(pose)``."""
        pair_mat = self.residue_pair_energies(pose)
        diag = np.diag(pair_mat)
        off_sum = pair_mat.sum(axis=1) - diag
        return diag + 0.5 * off_sum

    def differentiable_module(
        self,
        pose: Pose,
        *,
        restraint: Restraint | None = None,
    ) -> DifferentiableEnergyModule:
        """Return a differentiable PyTorch ``nn.Module`` operating in canonical ``Pose.coords`` order."""
        sfxn = self._sfxn_for(pose)
        tmol_scorer = sfxn.render_whole_pose_scoring_module(pose.pose_stack)
        return DifferentiableEnergyModule(
            tmol_scorer,
            restraint=restraint,
            to_stack_coords=pose._stack_coords_from_atom_coords,
        )

    def score_and_grad(
        self,
        pose: Pose,
        *,
        restraint: Restraint | None = None,
    ) -> tuple[float, torch.Tensor]:
        """Compute total energy and exact Cartesian gradient ``dE/dx`` of shape ``(n_atoms, 3)``."""
        mod = self.differentiable_module(pose, restraint=restraint)
        coords = pose.coords_batched.detach().clone().requires_grad_(True)
        energy = mod(coords).sum()
        energy.backward()
        if coords.grad is None:
            raise RuntimeError(
                "Autograd did not populate coordinate gradients during score_with_grad()."
            )
        return float(energy.item()), coords.grad[0].detach().clone()

    def noise_floor_reu(self, pose: Pose) -> float:
        """Published run-to-run beta2016 total-energy drift bound (``0.0`` on CPU at a fixed ``torch.get_num_threads()``, size-scaled on CUDA)."""
        return cuda_score_noise_floor_reu(pose.n_atoms, device=str(pose.device))


def get_fa_scorefxn(device: DeviceLike = "auto") -> ScoreFunction:
    """PyRosetta-familiar factory returning the default all-atom ``beta2016`` score function."""
    return ScoreFunction.beta2016(device=device)
