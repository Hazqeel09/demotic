"""Rigid-body geometry movers: Kabsch Align, Translate, and RigidBodyPerturb."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from demotic.core.pose import Pose
from demotic.movers.base import Mover
from demotic.selectors.selectors import ResidueSelector


def kabsch_transform(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal rigid-body ``(R, t)`` minimizing ``||mobile @ R.T + t - target||_F``.

    Guarantees a proper rotation ``det(R) = +1`` (reflection-free).
    """
    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {p.shape} and {q.shape}.")
    if len(p) < 3:
        raise ValueError(f"Kabsch alignment requires >= 3 points, got {len(p)}.")

    p_mean = p.mean(axis=0)
    q_mean = q.mean(axis=0)
    p_c = p - p_mean
    q_c = q - q_mean

    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = q_mean - p_mean @ r.T
    return r, t


def _stack_atom_mask_for_selector(
    pose: Pose,
    selector: ResidueSelector | None,
) -> torch.Tensor:
    """Build boolean tensor of shape ``(n_stack_atoms,)`` in ``tmol.PoseStack`` order (for ``tmol.run_cart_min``)."""
    ps = pose.pose_stack
    n_atoms = ps.coords.shape[1]
    mask = torch.zeros(n_atoms, dtype=torch.bool, device=pose.device)
    res_mask = (
        selector.apply(pose) if selector is not None else np.ones(pose.n_residues, dtype=bool)
    )
    offsets = ps.block_coord_offset[0].detach().cpu().numpy()
    bt_inds = ps.block_type_ind[0].detach().cpu().numpy()
    n_ats_per_bt = ps.packed_block_types.n_atoms

    for res_idx, selected in enumerate(res_mask):
        if not selected:
            continue
        bt = int(bt_inds[res_idx])
        if bt < 0:
            continue
        start = int(offsets[res_idx])
        end = start + int(n_ats_per_bt[bt])
        mask[start:end] = True
    return mask


def _atom_mask_for_selector(
    pose: Pose,
    selector: ResidueSelector | None,
) -> torch.Tensor:
    """Build boolean tensor of shape ``(n_atoms,)`` in canonical ``Pose.coords`` / ``AtomArray`` order."""
    arr = pose._atom_array_readonly()
    n_atoms = len(arr)
    if selector is None:
        return torch.ones(n_atoms, dtype=torch.bool, device=pose.device)
    res_mask = selector.apply(pose)
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    mask_np = np.zeros(n_atoms, dtype=bool)
    for i, (ch, rnum, ic) in enumerate(zip(arr.chain_id, arr.res_id, arr.ins_code, strict=True)):
        r_idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if r_idx is not None and bool(res_mask[r_idx]):
            mask_np[i] = True
    return torch.as_tensor(mask_np, dtype=torch.bool, device=pose.device)


def _extract_selected_atom_coords(
    pose: Pose,
    selector: ResidueSelector | None,
    atom_names: Sequence[str],
) -> np.ndarray:
    arr = pose.to_atom_array()
    res_mask = (
        selector.apply(pose) if selector is not None else np.ones(pose.n_residues, dtype=bool)
    )
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    allowed = {a.strip().upper() for a in atom_names}
    coords: list[np.ndarray] = []
    for ch, rnum, ic, aname, xyz in zip(
        arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, arr.coord, strict=True
    ):
        if str(aname).strip().upper() not in allowed:
            continue
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None and res_mask[idx]:
            coords.append(xyz)
    return np.asarray(coords, dtype=np.float64).reshape(-1, 3)


class TranslateMover(Mover):
    """Rigidly translates selected residues (or entire Pose) by ``vector`` (Angstroms)."""

    def __init__(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        selector: ResidueSelector | None = None,
    ) -> None:
        vec = np.asarray(vector, dtype=np.float64)
        if vec.shape != (3,):
            raise ValueError(f"Translation vector must have shape (3,), got {vec.shape}.")
        self.vector = vec
        self.selector = selector

    def apply(self, pose: Pose) -> Pose:
        coords = pose.coords.detach().clone()
        delta = torch.as_tensor(self.vector, device=coords.device, dtype=coords.dtype)
        if self.selector is None:
            coords = coords + delta
        else:
            atom_mask = _atom_mask_for_selector(pose, self.selector)
            coords[atom_mask] = coords[atom_mask] + delta
        return pose.with_coords(coords)


class RigidBodyPerturbMover(Mover):
    """Applies a random Gaussian translation + Rodrigues rotation to selected residues."""

    def __init__(
        self,
        selector: ResidueSelector | None = None,
        *,
        translation_std: float = 0.5,
        rotation_deg: float = 3.0,
        seed: int | None = None,
    ) -> None:
        self.selector = selector
        self.translation_std = float(translation_std)
        self.rotation_deg = float(rotation_deg)
        self._rng = np.random.default_rng(seed)

    def apply(self, pose: Pose) -> Pose:
        coords = pose.coords.detach().clone()
        atom_mask = _atom_mask_for_selector(pose, self.selector)
        if not bool(atom_mask.any().item()):
            return pose.clone()

        sub = coords[atom_mask].detach().cpu().numpy().astype(np.float64)
        valid = np.all(np.isfinite(sub), axis=1)
        center = sub[valid].mean(axis=0)

        # Random unit axis + Gaussian angle (Rodrigues rotation formula)
        axis = self._rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            axis = np.array([0.0, 0.0, 1.0])
        else:
            axis /= norm
        angle = np.deg2rad(float(self._rng.normal(0.0, self.rotation_deg)))
        k_mat = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=np.float64,
        )
        rot = np.eye(3) + np.sin(angle) * k_mat + (1.0 - np.cos(angle)) * (k_mat @ k_mat)
        shift = self._rng.normal(0.0, self.translation_std, size=3)

        transformed = (sub - center) @ rot.T + center + shift
        coords[atom_mask] = torch.as_tensor(transformed, device=coords.device, dtype=coords.dtype)
        return pose.with_coords(coords)


class AlignMover(Mover):
    """Superimposes a Pose onto ``reference`` via exact Kabsch SVD alignment."""

    def __init__(
        self,
        reference: Pose,
        *,
        mobile_selector: ResidueSelector | None = None,
        reference_selector: ResidueSelector | None = None,
        atom_names: Sequence[str] = ("CA",),
    ) -> None:
        self.reference = reference
        self.mobile_selector = mobile_selector
        self.reference_selector = reference_selector
        self.atom_names = tuple(atom_names)

    def apply(self, pose: Pose) -> Pose:
        mob_pts = _extract_selected_atom_coords(pose, self.mobile_selector, self.atom_names)
        ref_pts = _extract_selected_atom_coords(
            self.reference, self.reference_selector, self.atom_names
        )
        if len(mob_pts) != len(ref_pts):
            raise ValueError(
                f"AlignMover atom count mismatch: mobile has {len(mob_pts)} atoms, "
                f"reference has {len(ref_pts)} atoms (atom_names={self.atom_names})."
            )
        r_mat, t_vec = kabsch_transform(mob_pts, ref_pts)
        r_t = torch.as_tensor(r_mat, device=pose.device, dtype=pose.coords.dtype)
        t_t = torch.as_tensor(t_vec, device=pose.device, dtype=pose.coords.dtype)
        new_coords = pose.coords @ r_t.T + t_t
        return pose.with_coords(new_coords)
