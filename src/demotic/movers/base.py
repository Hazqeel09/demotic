"""Composable Mover protocol, pipelines (``>>``), and Metropolis Monte Carlo."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from demotic.core.batch import PoseBatch
from demotic.core.pose import Pose
from demotic.scoring.score_function import ScoreFunction


class Mover(ABC):
    """Base protocol for all Demotic structural transformations.

    Movers are immutable-friendly: ``apply(pose)`` returns a new ``Pose``
    without silently mutating the caller's input. Movers can be composed into
    sequential pipelines using ``mover_a >> mover_b``.
    """

    @abstractmethod
    def apply(self, pose: Pose) -> Pose:
        """Transform ``pose`` and return the resulting ``Pose``."""

    def __call__(self, pose: Pose) -> Pose:
        return self.apply(pose)

    def apply_batch(self, batch: PoseBatch) -> PoseBatch:
        """Apply this mover to every pose in a ``PoseBatch``.

        Batch-native movers (``FastRelaxMover``, ``PackRotamersMover``, etc.)
        override this method to run a single fused GPU kernel over the full batch.
        """
        out_poses = [self.apply(p) for p in batch.to_poses()]
        return PoseBatch.from_poses(out_poses, device=batch.device)

    def __rshift__(self, other: Mover) -> SequenceMover:
        """Pipeline composition operator: ``mover_a >> mover_b``."""
        movers: list[Mover] = []
        if isinstance(self, SequenceMover):
            movers.extend(self.movers)
        else:
            movers.append(self)
        if isinstance(other, SequenceMover):
            movers.extend(other.movers)
        else:
            movers.append(other)
        return SequenceMover(movers)


class SequenceMover(Mover):
    """Executes an ordered sequence of movers end-to-end."""

    def __init__(self, movers: Sequence[Mover]) -> None:
        self.movers: list[Mover] = list(movers)

    def apply(self, pose: Pose) -> Pose:
        current = pose.clone()
        for mover in self.movers:
            current = mover.apply(current)
        return current

    def apply_batch(self, batch: PoseBatch) -> PoseBatch:
        current = batch
        for mover in self.movers:
            current = mover.apply_batch(current)
        return current


class RepeatMover(Mover):
    """Applies a mover ``n_repeats`` times sequentially."""

    def __init__(self, mover: Mover, n_repeats: int) -> None:
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")
        self.mover = mover
        self.n_repeats = int(n_repeats)

    def apply(self, pose: Pose) -> Pose:
        current = pose.clone()
        for _ in range(self.n_repeats):
            current = self.mover.apply(current)
        return current


class MonteCarloMover(Mover):
    """Metropolis-Hastings Monte Carlo sampler with optional temperature annealing.

    Proposes candidate states via ``proposal_mover``, evaluates energy with
    ``scorefxn``, accepts with probability ``min(1, exp(-dE / kT))``, and
    returns either the lowest-energy visited pose (``return_lowest=True``)
    or the final accepted state.
    """

    def __init__(
        self,
        proposal_mover: Mover,
        scorefxn: ScoreFunction | None = None,
        *,
        n_steps: int = 10,
        temperature: float = 0.8,
        final_temperature: float | None = None,
        return_lowest: bool = True,
        seed: int = 42,
    ) -> None:
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if final_temperature is not None and final_temperature <= 0.0:
            raise ValueError(f"final_temperature must be > 0, got {final_temperature}.")
        self.proposal_mover = proposal_mover
        self.scorefxn = scorefxn
        self.n_steps = int(n_steps)
        self.temperature = float(temperature)
        self.final_temperature = (
            float(final_temperature) if final_temperature is not None else float(temperature)
        )
        self.return_lowest = return_lowest
        self.seed = int(seed)
        self.last_history: list[dict[str, float | bool]] = []

    def apply(self, pose: Pose) -> Pose:
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        rng = np.random.default_rng(self.seed)

        current = pose.clone()
        current_e = sfxn.score(current)
        best = current.clone()
        best_e = current_e

        history: list[dict[str, float | bool]] = []
        for step in range(self.n_steps):
            frac = step / max(self.n_steps - 1, 1)
            kt = self.temperature + frac * (self.final_temperature - self.temperature)

            trial = self.proposal_mover.apply(current)
            trial_e = sfxn.score(trial)
            delta_e = trial_e - current_e

            if delta_e <= 0.0:
                accepted = True
            else:
                prob = math.exp(-delta_e / kt)
                accepted = bool(rng.random() < prob)

            if accepted:
                current = trial
                current_e = trial_e
                if current_e < best_e:
                    best = current.clone()
                    best_e = current_e

            history.append(
                {
                    "step": float(step),
                    "kT": kt,
                    "trial_energy": trial_e,
                    "current_energy": current_e,
                    "best_energy": best_e,
                    "accepted": accepted,
                }
            )

        self.last_history = history
        result = best if self.return_lowest else current
        result.scores["total_score"] = best_e if self.return_lowest else current_e
        return result
