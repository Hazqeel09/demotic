"""Batched GPU/CPU PoseStack container for high-throughput parallel modeling.

Unlike legacy PyRosetta (strictly 1 structure per CPU thread), ``PoseBatch``
executes scoring, rotamer packing, minimization, FastRelax, and mutational
scanning over ``B`` structures simultaneously in a single GPU kernel launch.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
from tmol import ParameterDatabase, PoseStack, PoseStackBuilder

from openrose.core.pose import Pose
from openrose.types import DeviceLike, resolve_device


class PoseBatch:
    """A batched collection of macromolecular poses backed by ``tmol.PoseStack``."""

    def __init__(
        self,
        pose_stack: PoseStack,
        *,
        names: Sequence[str] | None = None,
        param_db: ParameterDatabase | None = None,
    ) -> None:
        self._pose_stack = pose_stack
        self._param_db = (
            param_db if param_db is not None else ParameterDatabase.get_default()
        )
        n = pose_stack.n_poses
        if names is None:
            self.names: list[str] = [f"pose_{i}" for i in range(n)]
        else:
            if len(names) != n:
                raise ValueError(
                    f"Expected {n} names for PoseBatch, got {len(names)}."
                )
            self.names = list(names)

    @classmethod
    def from_poses(
        cls,
        poses: Sequence[Pose],
        *,
        device: DeviceLike = None,
    ) -> PoseBatch:
        """Pack multiple ``Pose`` instances into a single batched ``PoseBatch``."""
        if not poses:
            raise ValueError("Cannot build PoseBatch from an empty sequence of poses.")

        dev = resolve_device(device) if device is not None else poses[0].device
        stacks = [
            p.pose_stack if p.device == dev else p.to(dev).pose_stack for p in poses
        ]
        batched_ps = PoseStackBuilder.from_poses(stacks, dev)
        return cls(
            batched_ps,
            names=[p.name for p in poses],
            param_db=poses[0].param_db,
        )

    @classmethod
    def repeat(cls, pose: Pose, count: int) -> PoseBatch:
        """Create a batch of ``count`` identical copies of ``pose`` on ``pose.device``."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}.")
        batched_ps = PoseStackBuilder.from_poses([pose.pose_stack] * count, pose.device)
        return cls(
            batched_ps,
            names=[f"{pose.name}_{i}" for i in range(count)],
            param_db=pose.param_db,
        )

    @property
    def pose_stack(self) -> PoseStack:
        return self._pose_stack

    @property
    def param_db(self) -> ParameterDatabase:
        return self._param_db

    @property
    def device(self) -> torch.device:
        return self._pose_stack.device

    @property
    def n_poses(self) -> int:
        return self._pose_stack.n_poses

    @property
    def coords(self) -> torch.Tensor:
        """Batched coordinates tensor of shape ``(n_poses, max_n_atoms, 3)``."""
        return self._pose_stack.coords

    def __getitem__(self, index: int) -> Pose:
        """Extract a single ``Pose`` at ``index`` directly on-device without CPU round-trip."""
        if index < 0:
            index += self.n_poses
        if not (0 <= index < self.n_poses):
            raise IndexError(f"PoseBatch index {index} out of range for n_poses={self.n_poses}.")
        return Pose(
            self._pose_stack.split(index),
            param_db=self._param_db,
            name=self.names[index],
        )

    def to_poses(self) -> list[Pose]:
        """Unstack the batch back into individual ``Pose`` objects (supports heterogeneous lengths/sequences)."""
        return [self[i] for i in range(self.n_poses)]

    def __len__(self) -> int:
        return self.n_poses

    def __iter__(self) -> Iterator[Pose]:
        return iter(self.to_poses())

    def __repr__(self) -> str:
        return (
            f"PoseBatch(n_poses={self.n_poses}, device={str(self.device)!r}, "
            f"names={self.names[:4]}{'...' if len(self.names) > 4 else ''})"
        )
