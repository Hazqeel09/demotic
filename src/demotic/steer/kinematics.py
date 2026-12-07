"""Zero-parameter differentiable SE(3)-equivariant backbone kinematics & POCS/SHAKE-RATTLE projection (`demotic.steer.kinematics`).

Promotes the Lean-4-backed alternating-projection kinematics circuit (``Formal/Geometry/BackboneKin.lean``
Theorems 1–2 and ``Formal/Geometry/StericPack.lean`` Theorem 4) into a first-class, reusable Layer-5
Demotic primitive usable both as:
  1. A batched ``[B, L, 3]`` PyTorch autograd ``nn.Module`` inside structure predictors, diffusion
     denoisers, or ARAH forward-only feedback loops (``BackboneKinematicsProjector``), and
  2. A pose-level physical validity projector & auditor (``project_pose_backbone``,
     ``check_backbone_kinematics``) attaching Lean-4 kinematics & steric certificates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.theorems import (
    TheoremCertificate,
    certify_backbone_kinematics,
    certify_steric_packing,
)


@dataclass(frozen=True)
class BackboneKinematicsMetrics:
    """Exact CA bond, two-link closure, steric clash, Rg, and L-chirality metrics for a structure."""

    n_residues: int
    n_chains: int
    bond_rmsd_A: float
    max_bond_error_A: float
    n_two_link_violations: int
    n_ca_clashes: int
    min_nonadj_ca_dist_A: float
    rg_A: float
    l_chirality_fraction: float | None
    n_chiral_residues_checked: int
    kinematics_certificate: TheoremCertificate
    steric_certificate: TheoremCertificate

    def to_dict(self) -> dict[str, object]:
        return {
            "n_residues": self.n_residues,
            "n_chains": self.n_chains,
            "bond_rmsd_A": round(self.bond_rmsd_A, 5),
            "max_bond_error_A": round(self.max_bond_error_A, 5),
            "n_two_link_violations": self.n_two_link_violations,
            "n_ca_clashes": self.n_ca_clashes,
            "min_nonadj_ca_dist_A": (
                round(self.min_nonadj_ca_dist_A, 4)
                if math.isfinite(self.min_nonadj_ca_dist_A)
                else None
            ),
            "rg_A": round(self.rg_A, 4),
            "l_chirality_fraction": (
                None if self.l_chirality_fraction is None else round(self.l_chirality_fraction, 4)
            ),
            "n_chiral_residues_checked": self.n_chiral_residues_checked,
            "kinematics_certificate": self.kinematics_certificate.to_dict(),
            "steric_certificate": self.steric_certificate.to_dict(),
        }


@dataclass(frozen=True)
class KinematicsProjectionReport(DemoticReport):
    """Before/after physical-validity report from zero-parameter SE(3) POCS/SHAKE-RATTLE projection."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"projected_pose"})

    pose_name: str
    n_iters: int
    n_learned_params: int
    before: BackboneKinematicsMetrics
    after: BackboneKinematicsMetrics
    ca_displacement_rmsd_A: float
    max_ca_displacement_A: float
    se3_equivariance_error_A: float
    projected_pose: Pose
    summary: str
    provenance: ProvenanceStamp | None = None


class BackboneKinematicsProjector(nn.Module):
    """Differentiable, zero-parameter SE(3)-equivariant POCS / SHAKE-RATTLE kinematics projection circuit.

    Enforces:
      - ``BackboneKin.lean`` Thm 1: sequential intra-chain CA(i)–CA(i+1) bond length = ``ca_bond_A`` (3.804 A).
      - ``BackboneKin.lean`` Thm 2: two-link intra-chain CA(i)–CA(i+2) span in ``[two_link_min_A, two_link_max_A]``
        (``[5.00, 7.20] A``).
      - ``StericPack.lean`` Thm 4: non-adjacent intra-chain (|i-j| >= 2) and inter-chain CA–CA steric clearance
        ``>= steric_min_A`` (3.70 A).

    Runs internally with autocast disabled (FP32 or FP64) to prevent BF16 sub-ULP stagnation
    (``PrecisionDrift.lean`` Thm 3). Contains exactly **0** learned parameters.
    """

    def __init__(
        self,
        *,
        n_iters: int = 12,
        ca_bond_A: float = 3.804,
        two_link_min_A: float = 5.00,
        two_link_max_A: float = 7.20,
        steric_min_A: float = 3.70,
        step_bond: float = 0.75,
        step_clash: float = 0.65,
        n_inner_bond_steps: int = 2,
        internal_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if n_iters < 0:
            raise ValueError(f"n_iters must be >= 0, got {n_iters}.")
        if ca_bond_A <= 0.0 or not math.isfinite(ca_bond_A):
            raise ValueError(f"ca_bond_A must be finite and > 0, got {ca_bond_A}.")
        if not (0.0 < two_link_min_A < two_link_max_A <= 2.0 * ca_bond_A + 1e-6):
            raise ValueError(
                f"Require 0 < two_link_min_A < two_link_max_A <= 2*ca_bond_A; "
                f"got [{two_link_min_A}, {two_link_max_A}] vs 2*{ca_bond_A}."
            )
        if steric_min_A <= 0.0 or not math.isfinite(steric_min_A):
            raise ValueError(f"steric_min_A must be finite and > 0, got {steric_min_A}.")
        if n_inner_bond_steps < 1:
            raise ValueError(f"n_inner_bond_steps must be >= 1, got {n_inner_bond_steps}.")
        if internal_dtype not in (torch.float32, torch.float64):
            raise ValueError(f"internal_dtype must be float32 or float64, got {internal_dtype}.")

        self.n_iters = int(n_iters)
        self.ca_bond_A = float(ca_bond_A)
        self.two_link_min_A = float(two_link_min_A)
        self.two_link_max_A = float(two_link_max_A)
        self.steric_min_A = float(steric_min_A)
        self.step_bond = float(step_bond)
        self.step_clash = float(step_clash)
        self.n_inner_bond_steps = int(n_inner_bond_steps)
        self.internal_dtype = internal_dtype

    def forward(
        self,
        coords: torch.Tensor,
        chain_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        *,
        n_iters: int | None = None,
        bond_mask: torch.Tensor | None = None,
        target_bond_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project batched CA coordinates ``[B, L, 3]`` (or ``[L, 3]``) toward kinematic & steric feasibility.

        Optional ``bond_mask`` (``[B, L-1]`` or ``[L-1]`` bool) disables covalent CA-CA and two-link
        projection across genuine missing-density chain breaks. Optional ``target_bond_lengths``
        (``[B, L-1]`` or ``[L-1]`` float) overrides ``ca_bond_A`` per bond (e.g., ``2.95 A`` for cis-Pro).
        """
        squeezed = False
        if coords.ndim == 2:
            coords = coords.unsqueeze(0)
            squeezed = True
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError(
                f"coords must have shape [B, L, 3] or [L, 3]; got {tuple(coords.shape)}."
            )

        B, L, _ = coords.shape
        iters = self.n_iters if n_iters is None else int(n_iters)
        if iters <= 0 or L < 2:
            return coords.squeeze(0) if squeezed else coords

        if chain_ids is None:
            ch = torch.zeros((B, L), dtype=torch.long, device=coords.device)
        else:
            ch = chain_ids.unsqueeze(0) if chain_ids.ndim == 1 else chain_ids
        if mask is None:
            m = torch.ones((B, L), dtype=torch.bool, device=coords.device)
        else:
            m = (mask.unsqueeze(0) if mask.ndim == 1 else mask).bool()

        orig_dtype = coords.dtype
        dev_type = coords.device.type if coords.device.type in {"cuda", "cpu"} else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            x = coords.to(self.internal_dtype)
            m_f = m.to(self.internal_dtype)
            adj_bool = (ch[:, 1:] == ch[:, :-1]) & m[:, 1:] & m[:, :-1]
            if bond_mask is not None:
                bm = (bond_mask.unsqueeze(0) if bond_mask.ndim == 1 else bond_mask).to(
                    device=coords.device, dtype=torch.bool
                )
                adj_bool = adj_bool & bm
            same_adj = adj_bool.to(self.internal_dtype)
            if L >= 3:
                two_bool = (
                    (ch[:, 2:] == ch[:, :-2])
                    & m[:, 2:]
                    & m[:, :-2]
                    & adj_bool[:, :-1]
                    & adj_bool[:, 1:]
                )
                same_2: torch.Tensor | None = two_bool.to(self.internal_dtype)
            else:
                same_2 = None
            if target_bond_lengths is not None:
                tb = (
                    (
                        target_bond_lengths.unsqueeze(0)
                        if target_bond_lengths.ndim == 1
                        else target_bond_lengths
                    )
                    .to(device=coords.device, dtype=self.internal_dtype)
                    .unsqueeze(-1)
                )
            else:
                tb = None
            pair_m = (m.unsqueeze(2) & m.unsqueeze(1)).to(self.internal_dtype)
            idx = torch.arange(L, device=x.device)
            sep = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)).unsqueeze(0)
            same_c = ch.unsqueeze(2) == ch.unsqueeze(1)
            # Treat broken adjacent pairs (missing loop) as non-adjacent for steric clash checking
            adj_pair = torch.zeros((B, L, L), dtype=torch.bool, device=x.device)
            ar = torch.arange(L - 1, device=x.device)
            adj_pair[:, ar, ar + 1] = adj_bool
            adj_pair[:, ar + 1, ar] = adj_bool
            diag_pair = sep == 0
            non_adj = ((~adj_pair) & (~diag_pair) | (~same_c)).to(self.internal_dtype) * pair_m

            for _ in range(iters):
                # Sub-step A: Steric separation + two-link cosine closure (Thm 2 & StericPack Thm 4)
                delta = torch.zeros_like(x)
                diff = x.unsqueeze(2) - x.unsqueeze(1)  # [B, L, L, 3]
                dist = torch.sqrt(torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8)
                overlap = F.relu(self.steric_min_A - dist) * non_adj.unsqueeze(-1)
                n_cl = (overlap > 0).to(self.internal_dtype).sum(dim=2).clamp_min(1.0)
                push = (overlap * (diff / dist)).sum(dim=2) / n_cl
                delta = delta + self.step_clash * push

                if same_2 is not None:
                    v2 = x[:, 2:] - x[:, :-2]
                    d2 = torch.sqrt(torch.sum(v2 * v2, dim=-1, keepdim=True) + 1e-10)
                    u2 = v2 / d2
                    too_short = F.relu(self.two_link_min_A - d2)
                    too_long = F.relu(d2 - self.two_link_max_A)
                    corr2 = 0.25 * (too_short - too_long) * u2 * same_2.unsqueeze(-1)
                    d_two = torch.zeros_like(x)
                    d_two[:, :-2] = d_two[:, :-2] - corr2
                    d_two[:, 2:] = d_two[:, 2:] + corr2
                    delta = delta + d_two

                x = x + delta * m_f.unsqueeze(-1)

                # Sub-step B: Exact sequential CA-CA bond projection (SHAKE-RATTLE inner steps)
                for _ in range(self.n_inner_bond_steps):
                    vb = x[:, 1:] - x[:, :-1]
                    db = torch.sqrt(torch.sum(vb * vb, dim=-1, keepdim=True) + 1e-10)
                    ub = vb / db
                    target_b = self.ca_bond_A if tb is None else tb
                    err_b = (target_b - db) * same_adj.unsqueeze(-1)
                    corr_b = (0.5 * self.step_bond) * err_b * ub
                    d_bond = torch.zeros_like(x)
                    d_bond[:, :-1] = d_bond[:, :-1] - corr_b
                    d_bond[:, 1:] = d_bond[:, 1:] + corr_b
                    x = x + d_bond * m_f.unsqueeze(-1)

        out = x.to(orig_dtype)
        return out.squeeze(0) if squeezed else out

    @torch.no_grad()
    def measure_se3_equivariance_error(
        self,
        coords: torch.Tensor,
        chain_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        *,
        seed: int = 42,
    ) -> float:
        """Empirically verify exact SE(3) equivariance ||P(Rx+t) - (R P(x)+t)||_max on ``coords``."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        # Generate random proper SO(3) rotation via QR with det = +1
        a = torch.randn((3, 3), generator=gen, dtype=torch.float64)
        q, _ = torch.linalg.qr(a)
        if float(torch.linalg.det(q)) < 0.0:
            q[:, 0] = -q[:, 0]
        r_mat = q.to(device=coords.device, dtype=coords.dtype)
        t_vec = (
            torch.randn((3,), generator=gen, dtype=torch.float64).to(
                device=coords.device, dtype=coords.dtype
            )
            * 10.0
        )

        y_orig = self.forward(coords, chain_ids, mask)
        y_rot_expected = y_orig @ r_mat.T + t_vec
        x_rot = coords @ r_mat.T + t_vec
        y_rot_actual = self.forward(x_rot, chain_ids, mask)
        return float(torch.max(torch.abs(y_rot_actual - y_rot_expected)).item())


def _extract_ca_and_chirality(
    pose: Pose,
) -> tuple[np.ndarray, np.ndarray, list[int], float | None, int, np.ndarray, np.ndarray]:
    """Return (ca_coords [M, 3], chain_int_ids [M], res_indices [M], l_chirality_frac, n_chiral, bond_mask [M-1], target_bonds [M-1])."""
    arr = pose.to_atom_array()
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    chain_to_int = {c: i for i, c in enumerate(pose.chains)}

    atoms_by_res: dict[int, dict[str, np.ndarray]] = {}
    for ch, rnum, ic, aname, xyz in zip(
        arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, arr.coord, strict=True
    ):
        ridx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if ridx is None:
            continue
        an = str(aname).strip().upper()
        if an in {"N", "CA", "C", "CB"}:
            atoms_by_res.setdefault(ridx, {})[an] = xyz.astype(np.float64)

    ca_pts: list[np.ndarray] = []
    ch_ids: list[int] = []
    res_indices: list[int] = []
    ca_res_objs = []
    n_l = 0
    n_chiral = 0
    for r in pose.residues:
        ad = atoms_by_res.get(r.index)
        if ad is None or "CA" not in ad:
            continue
        ca_pts.append(ad["CA"])
        ch_ids.append(chain_to_int[r.chain_id])
        res_indices.append(r.index)
        ca_res_objs.append(r)
        if r.res_name != "GLY" and {"N", "CA", "C", "CB"}.issubset(ad.keys()):
            # Standard L-amino-acid improper volume: dot(cross(N - CA, C - CA), CB - CA) > 0
            v_n = ad["N"] - ad["CA"]
            v_c = ad["C"] - ad["CA"]
            v_cb = ad["CB"] - ad["CA"]
            signed_vol = float(np.dot(np.cross(v_n, v_c), v_cb))
            n_chiral += 1
            if signed_vol > 0.0:
                n_l += 1

    if not ca_pts:
        raise ValueError(f"Pose {pose.name!r} has zero CA atoms for backbone kinematics analysis.")

    m = len(ca_pts)
    bond_mask = np.zeros(max(0, m - 1), dtype=bool)
    target_bonds = np.full(max(0, m - 1), 3.804, dtype=np.float64)
    for i in range(m - 1):
        r0, r1 = ca_res_objs[i], ca_res_objs[i + 1]
        if r0.chain_id != r1.chain_id:
            continue
        # Respect genuine missing-density sequence gaps (non-consecutive res_id with empty ins_code)
        if r0.ins_code == "" and r1.ins_code == "" and (r1.res_id - r0.res_id) > 1:
            continue
        bond_mask[i] = True
        # Preserve native cis-Proline CA-CA geometry (~2.95 A instead of trans 3.804 A)
        if r1.res_name == "PRO":
            d_ca = float(np.linalg.norm(ca_pts[i + 1] - ca_pts[i]))
            if d_ca < 3.25:
                target_bonds[i] = 2.95

    l_frac = (n_l / n_chiral) if n_chiral > 0 else None
    return (
        np.asarray(ca_pts, dtype=np.float64),
        np.asarray(ch_ids, dtype=np.int64),
        res_indices,
        l_frac,
        n_chiral,
        bond_mask,
        target_bonds,
    )


def _compute_kinematics_metrics(
    ca: np.ndarray,
    ch_ids: np.ndarray,
    *,
    ca_bond_A: float = 3.804,
    two_link_min_A: float = 5.00,
    two_link_max_A: float = 7.20,
    steric_min_A: float = 3.70,
    l_chirality_fraction: float | None = None,
    n_chiral_checked: int = 0,
    bond_mask: np.ndarray | None = None,
    target_bond_lengths: np.ndarray | None = None,
) -> BackboneKinematicsMetrics:
    m = len(ca)
    n_chains = int(len(np.unique(ch_ids)))

    # Sequential intra-chain bonds (skipping genuine missing-density chain breaks)
    bond_lens: list[float] = []
    bond_errs: list[float] = []
    for i in range(m - 1):
        is_bonded = (ch_ids[i] == ch_ids[i + 1]) and (bond_mask is None or bool(bond_mask[i]))
        if is_bonded:
            d = float(np.linalg.norm(ca[i + 1] - ca[i]))
            tgt = float(target_bond_lengths[i]) if target_bond_lengths is not None else ca_bond_A
            bond_lens.append(d)
            bond_errs.append(d - tgt)
    bond_rmsd = float(np.sqrt(np.mean(np.square(bond_errs)))) if bond_errs else 0.0
    max_bond_err = float(np.max(np.abs(bond_errs))) if bond_errs else 0.0

    # Two-link intra-chain spans (requiring both constituent bonds intact)
    n_two_viol = 0
    for i in range(m - 2):
        both_bonded = ch_ids[i] == ch_ids[i + 2] and (
            bond_mask is None or (bool(bond_mask[i]) and bool(bond_mask[i + 1]))
        )
        if both_bonded:
            d2 = float(np.linalg.norm(ca[i + 2] - ca[i]))
            if d2 < two_link_min_A or d2 > two_link_max_A:
                n_two_viol += 1

    # Non-adjacent steric clashes
    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    idx = np.arange(m)
    non_adj = (np.abs(idx[:, None] - idx[None, :]) >= 2) | (ch_ids[:, None] != ch_ids[None, :])
    upper_non_adj = non_adj & (idx[:, None] < idx[None, :])
    if bool(np.any(upper_non_adj)):
        non_adj_dists = dmat[upper_non_adj]
        n_clashes = int(np.sum(non_adj_dists < steric_min_A))
        min_nonadj = float(np.min(non_adj_dists))
    else:
        n_clashes = 0
        min_nonadj = float("inf")

    centroid = np.mean(ca, axis=0)
    rg = float(np.sqrt(np.mean(np.sum((ca - centroid) ** 2, axis=1))))

    # Attach Lean-4 certificates (BackboneKin.lean + StericPack.lean)
    sample_bonds = bond_lens[: min(len(bond_lens), 64)] or [ca_bond_A]
    end_to_end = (
        float(np.linalg.norm(ca[min(len(sample_bonds), m - 1)] - ca[0]))
        if len(bond_lens) > 0 and ch_ids[0] == ch_ids[min(len(sample_bonds), m - 1)]
        else None
    )
    kin_cert = certify_backbone_kinematics(
        [round(b, 5) for b in sample_bonds],
        target_end_to_end_A=round(end_to_end, 5) if end_to_end is not None else None,
    )
    max_ov = max(0.0, steric_min_A - min_nonadj) if math.isfinite(min_nonadj) else 0.0
    steric_cert = certify_steric_packing(
        n_points=m,
        d_min_A=steric_min_A,
        observed_rg_A=round(rg, 5),
        max_overlap_delta_A=round(max_ov, 5),
    )
    return BackboneKinematicsMetrics(
        n_residues=m,
        n_chains=n_chains,
        bond_rmsd_A=bond_rmsd,
        max_bond_error_A=max_bond_err,
        n_two_link_violations=n_two_viol,
        n_ca_clashes=n_clashes,
        min_nonadj_ca_dist_A=min_nonadj,
        rg_A=rg,
        l_chirality_fraction=l_chirality_fraction,
        n_chiral_residues_checked=n_chiral_checked,
        kinematics_certificate=kin_cert,
        steric_certificate=steric_cert,
    )


def check_backbone_kinematics(
    pose: Pose,
    *,
    ca_bond_A: float = 3.804,
    two_link_min_A: float = 5.00,
    two_link_max_A: float = 7.20,
    steric_min_A: float = 3.70,
) -> BackboneKinematicsMetrics:
    """Audit CA bond RMSD, two-link closure, CA steric clashes, Rg, L-chirality, and Lean-4 barriers on a ``Pose``."""
    ca, ch_ids, _res_idx, l_frac, n_chiral, bond_mask, target_bonds = _extract_ca_and_chirality(
        pose
    )
    # Scale trans target bond lengths if caller passed a non-default ca_bond_A (preserving cis-Pro 2.95 A)
    adj_targets = np.where(target_bonds < 3.25, target_bonds, ca_bond_A)
    return _compute_kinematics_metrics(
        ca,
        ch_ids,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        l_chirality_fraction=l_frac,
        n_chiral_checked=n_chiral,
        bond_mask=bond_mask,
        target_bond_lengths=adj_targets,
    )


def project_pose_backbone(
    pose: Pose,
    *,
    n_iters: int = 12,
    ca_bond_A: float = 3.804,
    two_link_min_A: float = 5.00,
    two_link_max_A: float = 7.20,
    steric_min_A: float = 3.70,
    step_bond: float = 0.75,
    step_clash: float = 0.65,
) -> KinematicsProjectionReport:
    """Project a ``Pose`` through Demotic's zero-parameter SE(3) POCS/SHAKE-RATTLE CA circuit.

    Shifts each residue rigidly by its projected CA displacement so internal intra-residue
    bond geometry and L-chirality remain exact while repairing CA-CA bond lengths and CA steric
    clashes. Automatically skips missing-density chain breaks (non-consecutive residue numbering)
    and preserves native cis-Proline CA-CA distances (~2.95 A). Because residues translate
    rigidly on CA displacements, follow with ``FastRelax`` or ``OpenMMRelax`` when exact
    inter-residue ``C(i)-N(i+1)`` peptide-bond refinement is required.
    """
    ca, ch_ids, res_indices, l_frac, n_chiral, bond_mask, target_bonds = _extract_ca_and_chirality(
        pose
    )
    adj_targets = np.where(target_bonds < 3.25, target_bonds, ca_bond_A)
    before = _compute_kinematics_metrics(
        ca,
        ch_ids,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        l_chirality_fraction=l_frac,
        n_chiral_checked=n_chiral,
        bond_mask=bond_mask,
        target_bond_lengths=adj_targets,
    )

    projector = BackboneKinematicsProjector(
        n_iters=n_iters,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        step_bond=step_bond,
        step_clash=step_clash,
        internal_dtype=torch.float64,
    )
    ca_t = torch.from_numpy(ca).to(dtype=torch.float64)
    ch_t = torch.from_numpy(ch_ids).to(dtype=torch.long)
    bm_t = torch.from_numpy(bond_mask).to(dtype=torch.bool)
    tb_t = torch.from_numpy(adj_targets).to(dtype=torch.float64)
    with torch.no_grad():
        ca_proj_t = projector(ca_t, ch_t, bond_mask=bm_t, target_bond_lengths=tb_t)
        equiv_err = projector.measure_se3_equivariance_error(ca_t, ch_t)
    ca_proj = ca_proj_t.cpu().numpy()

    disps = ca_proj - ca
    disp_norms = np.linalg.norm(disps, axis=-1)
    disp_rmsd = float(np.sqrt(np.mean(disp_norms**2)))
    max_disp = float(np.max(disp_norms))

    # Apply per-residue rigid translation directly onto canonical Pose.coords (sub-ms, preserves topology,
    # hydrogens, ligands, L-chirality, and avoids tmol 2.4 A bond-gap rejection on broken backbones!)
    disp_by_res = {ridx: disps[k] for k, ridx in enumerate(res_indices)}
    new_coords = pose.coords.detach().clone()
    arr_ro = pose._atom_array_readonly()
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    atom_disps_np = np.zeros((len(arr_ro), 3), dtype=np.float64)
    for ai, (ch, rnum, ic) in enumerate(
        zip(arr_ro.chain_id, arr_ro.res_id, arr_ro.ins_code, strict=True)
    ):
        ridx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if ridx is not None and ridx in disp_by_res:
            atom_disps_np[ai] = disp_by_res[ridx]
    new_coords = new_coords + torch.as_tensor(
        atom_disps_np, device=new_coords.device, dtype=new_coords.dtype
    )
    projected_pose = pose.with_coords(new_coords)
    projected_pose.name = f"{pose.name}_kinproj"

    after_ca, after_ch, _, after_l, after_nc, _, _ = _extract_ca_and_chirality(projected_pose)
    after = _compute_kinematics_metrics(
        after_ca,
        after_ch,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        l_chirality_fraction=after_l,
        n_chiral_checked=after_nc,
        bond_mask=bond_mask,
        target_bond_lengths=adj_targets,
    )
    summary = (
        f"SE(3) POCS kinematics projection ({n_iters} iters, 0 learned params): "
        f"CA bond RMSD {before.bond_rmsd_A:.4f} -> {after.bond_rmsd_A:.4f} A, "
        f"CA clashes {before.n_ca_clashes} -> {after.n_ca_clashes}, "
        f"displacement RMSD={disp_rmsd:.4f} A, SE(3) err={equiv_err:.2e} A."
    )
    return KinematicsProjectionReport(
        pose_name=pose.name,
        n_iters=int(n_iters),
        n_learned_params=sum(p.numel() for p in projector.parameters()),
        before=before,
        after=after,
        ca_displacement_rmsd_A=disp_rmsd,
        max_ca_displacement_A=max_disp,
        se3_equivariance_error_A=equiv_err,
        projected_pose=projected_pose,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "n_iters": int(n_iters),
                "ca_bond_A": ca_bond_A,
                "steric_min_A": steric_min_A,
            },
            device=str(pose.device),
        ),
    )


def project_atom_array_backbone(
    atom_array: Any,
    *,
    n_iters: int = 16,
    ca_bond_A: float = 3.804,
    two_link_min_A: float = 5.00,
    two_link_max_A: float = 7.20,
    steric_min_A: float = 3.70,
    step_bond: float = 0.75,
    step_clash: float = 0.65,
) -> tuple[Any, BackboneKinematicsMetrics, BackboneKinematicsMetrics]:
    """Project a raw Biotite ``AtomArray`` through SE(3) POCS before ``Pose`` construction.

    Accepts severely distorted or broken backbones (including ``sigma >= 0.20..1.50 A`` noise that
    would otherwise trip ``tmol``'s 2.4 A polymer-gap check) and shifts each residue rigidly to
    restore CA-CA bond lengths and clear steric clashes while preserving L-chirality.
    """
    arr = atom_array.copy()
    if len(arr) == 0:
        raise ValueError("Input AtomArray contains zero atoms.")

    res_order: list[tuple[str, int, str]] = []
    res_to_atoms: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    res_to_name: dict[tuple[str, int, str], str] = {}
    chain_to_int: dict[str, int] = {}
    atom_keys: list[tuple[str, int, str]] = []
    for ch, rnum, ic, rname, aname, xyz in zip(
        arr.chain_id, arr.res_id, arr.ins_code, arr.res_name, arr.atom_name, arr.coord, strict=True
    ):
        ch_s = str(ch).strip() or "A"
        key = (ch_s, int(rnum), str(ic).strip())
        atom_keys.append(key)
        if key not in res_to_atoms:
            res_order.append(key)
            res_to_atoms[key] = {}
            res_to_name[key] = str(rname).strip().upper()
        if ch_s not in chain_to_int:
            chain_to_int[ch_s] = len(chain_to_int)
        an = str(aname).strip().upper()
        if an in {"N", "CA", "C", "CB"}:
            res_to_atoms[key][an] = np.asarray(xyz, dtype=np.float64)

    ca_pts: list[np.ndarray] = []
    ch_ids: list[int] = []
    ca_keys: list[tuple[str, int, str]] = []
    n_l = 0
    n_chiral = 0
    for key in res_order:
        ad = res_to_atoms[key]
        if "CA" not in ad:
            continue
        ca_pts.append(ad["CA"])
        ch_ids.append(chain_to_int[key[0]])
        ca_keys.append(key)
        if {"N", "CA", "C", "CB"}.issubset(ad.keys()):
            vol = float(
                np.dot(np.cross(ad["N"] - ad["CA"], ad["C"] - ad["CA"]), ad["CB"] - ad["CA"])
            )
            n_chiral += 1
            if vol > 0.0:
                n_l += 1

    if not ca_pts:
        raise ValueError(
            "Input AtomArray contains zero CA atoms for backbone kinematics projection."
        )

    ca_np = np.asarray(ca_pts, dtype=np.float64)
    ch_np = np.asarray(ch_ids, dtype=np.int64)
    m = len(ca_np)
    bond_mask = np.zeros(max(0, m - 1), dtype=bool)
    target_bonds = np.full(max(0, m - 1), ca_bond_A, dtype=np.float64)
    for i in range(m - 1):
        k0, k1 = ca_keys[i], ca_keys[i + 1]
        if k0[0] != k1[0]:
            continue
        if k0[2] == "" and k1[2] == "" and (k1[1] - k0[1]) > 1:
            continue
        bond_mask[i] = True
        if res_to_name.get(k1) == "PRO" and float(np.linalg.norm(ca_np[i + 1] - ca_np[i])) < 3.25:
            target_bonds[i] = 2.95

    l_frac = (n_l / n_chiral) if n_chiral > 0 else None
    before = _compute_kinematics_metrics(
        ca_np,
        ch_np,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        l_chirality_fraction=l_frac,
        n_chiral_checked=n_chiral,
        bond_mask=bond_mask,
        target_bond_lengths=target_bonds,
    )

    projector = BackboneKinematicsProjector(
        n_iters=n_iters,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        step_bond=step_bond,
        step_clash=step_clash,
        internal_dtype=torch.float64,
    )
    with torch.no_grad():
        ca_proj = (
            projector(
                torch.from_numpy(ca_np).to(torch.float64),
                torch.from_numpy(ch_np).to(torch.long),
                bond_mask=torch.from_numpy(bond_mask).to(torch.bool),
                target_bond_lengths=torch.from_numpy(target_bonds).to(torch.float64),
            )
            .cpu()
            .numpy()
        )

    disp_by_key = {k: ca_proj[i] - ca_np[i] for i, k in enumerate(ca_keys)}
    coords_new = arr.coord.astype(np.float64).copy()
    for i_atom, key in enumerate(atom_keys):
        disp = disp_by_key.get(key)
        if disp is not None:
            coords_new[i_atom] += disp
    arr.coord = coords_new.astype(np.float32)

    after = _compute_kinematics_metrics(
        ca_proj,
        ch_np,
        ca_bond_A=ca_bond_A,
        two_link_min_A=two_link_min_A,
        two_link_max_A=two_link_max_A,
        steric_min_A=steric_min_A,
        l_chirality_fraction=l_frac,
        n_chiral_checked=n_chiral,
        bond_mask=bond_mask,
        target_bond_lengths=target_bonds,
    )
    return arr, before, after
