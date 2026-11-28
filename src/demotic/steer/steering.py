"""GPU-Native Batched Differentiable Physics Steering Potentials & Feynman-Kac / Twisted Diffusion Hook.

Every potential operates directly on batched PyTorch coordinate tensors ``coords`` of shape
``(B, N, 3)`` (or unbatched ``(N, 3)``) with exact, smooth ``C^1`` PyTorch autograd gradients
``dL/d(coords)`` so generative models (BoltzGen, RFdiffusion, Chai-2, BindCraft, Germinal)
can steer denoising trajectories away from physical failure basins BEFORE folding completes:

1. ``differentiable_clash_loss``: smooth quadratic soft-core VdW overlap repulsion.
2. ``differentiable_interface_contact_loss``: smooth attractive binder–target & epitope soft-min
   contact potential (pulls binder onto requested epitope hotspots without interpenetration).
3. ``differentiable_buns_loss``: smooth differentiable buried-unsatisfied-polar (dBUNS) surrogate:
   ``burial(i) = sigmoid((n_neighbors(i) - n0) / tau_b)``,
   ``unsat(i) = prod_{j in polar} (1 - sigmoid((d_hb - d_ij) / tau_h))``,
   penalizing polar N/O atoms that get buried without a hydrogen-bond partner!
4. ``differentiable_sap_loss``: smooth solvent-exposure-weighted 3D hydrophobic patch (dSAP)
   potential steering surfaces away from sticky aggregation hotspots during sampling.
5. ``PhysicsSteeringGuide``: unified controller returning ``SteeringStepReport`` (per-term loss,
   clipped ``coords_grad``, and **Feynman-Kac / SMC log-weight** ``-beta * loss``) plus
   ``steer_pose()`` for direct coordinate steering with harmonic backbone restraint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.types import DeviceLike, resolve_device

_VDW_BY_EL: dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47, "CL": 1.75,
}

# Black & Mould (1991) hydrophobicity shifted to Gly=0 (positive = hydrophobic)
_HYDRO_BY_RES: dict[str, float] = {
    "ILE": 0.442, "LEU": 0.442, "PHE": 0.499, "TRP": 0.377, "TYR": 0.379,
    "VAL": 0.338, "MET": 0.237, "PRO": 0.210, "CYS": 0.179, "ALA": 0.115,
    "GLY": 0.0, "THR": -0.051, "SER": -0.142, "LYS": -0.218, "GLN": -0.250,
    "ASN": -0.265, "HIS": -0.336, "GLU": -0.458, "ASP": -0.473, "ARG": -0.501,
}


def _ensure_batched(coords: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if coords.ndim == 2:
        return coords.unsqueeze(0), True
    if coords.ndim == 3:
        return coords, False
    raise ValueError(f"Expected coords shape (N, 3) or (B, N, 3), got {tuple(coords.shape)}.")


def _pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    """Smooth pairwise Euclidean distances ``(B, N, N)`` with finite gradient at zero."""
    diff = x.unsqueeze(2) - x.unsqueeze(1)  # (B, N, N, 3)
    return torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)


def differentiable_clash_loss(
    coords: torch.Tensor,
    radii: torch.Tensor,
    *,
    exclusion_mask: torch.Tensor | None = None,
    overlap_tolerance: float = 0.45,
) -> torch.Tensor:
    """Smooth quadratic soft-core steric clash penalty ``(B,)`` over non-excluded heavy-atom pairs."""
    x, _ = _ensure_batched(coords)
    b, n, _ = x.shape
    dists = _pairwise_distances(x)  # (B, N, N)
    r_sum = radii.unsqueeze(1) + radii.unsqueeze(0) - float(overlap_tolerance)  # (N, N)
    overlap = torch.relu(r_sum.unsqueeze(0) - dists)

    eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)
    valid = ~eye
    if exclusion_mask is not None:
        valid = valid & (~exclusion_mask.unsqueeze(0))

    clash_e = torch.where(valid, overlap * overlap, torch.zeros_like(overlap))
    return 0.5 * torch.sum(clash_e, dim=(1, 2))


def differentiable_interface_contact_loss(
    coords: torch.Tensor,
    binder_mask: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    epitope_mask: torch.Tensor | None = None,
    contact_dist: float = 5.5,
    steepness: float = 1.2,
) -> torch.Tensor:
    """Smooth attractive interface complementarity & optional epitope-targeting steering loss ``(B,)``."""
    x, _ = _ensure_batched(coords)
    b_pts = x[:, binder_mask, :]  # (B, Nb, 3)
    t_pts = x[:, target_mask, :]  # (B, Nt, 3)
    if b_pts.shape[1] == 0 or t_pts.shape[1] == 0:
        return torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

    diff = b_pts.unsqueeze(2) - t_pts.unsqueeze(1)
    d = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)  # (B, Nb, Nt)
    # Soft contact score in (0, 1); negative mean encourages tighter non-clashing contacts
    contacts = torch.sigmoid((float(contact_dist) - d) * float(steepness))
    # Cap per-binder-atom contact saturation at 4 so atoms don't collapse onto a single point
    per_atom_c = torch.tanh(torch.sum(contacts, dim=2) / 4.0)
    loss = -torch.mean(per_atom_c, dim=1)

    if epitope_mask is not None and torch.any(epitope_mask):
        e_pts = x[:, epitope_mask, :]  # (B, Ne, 3)
        diff_e = b_pts.unsqueeze(2) - e_pts.unsqueeze(1)
        d_e = torch.sqrt(torch.sum(diff_e * diff_e, dim=-1) + 1e-8)
        # Smooth soft-min distance from binder to each requested epitope atom
        tau = 1.0
        soft_min_d = -tau * torch.logsumexp(-d_e / tau, dim=1)  # (B, Ne)
        # Pull epitope atoms within 4.5 A of binder
        loss = loss + 0.5 * torch.mean(torch.relu(soft_min_d - 4.5), dim=1)
    return loss


def differentiable_buns_loss(
    coords: torch.Tensor,
    polar_mask: torch.Tensor,
    *,
    same_residue_mask: torch.Tensor | None = None,
    burial_cutoff: float = 6.5,
    burial_n0: float = 22.0,
    hbond_cutoff: float = 3.4,
) -> torch.Tensor:
    """Smooth differentiable buried-unsatisfied-polar (dBUNS) penalty ``(B,)``.

    For every polar heavy atom ``i`` (N/O):
    - ``burial(i) = sigmoid((n_heavy_neighbors(i) - burial_n0) / 4.0)``
    - ``hbond_sat(i) = 1 - prod_{j in polar, res(j)!=res(i)} (1 - sigmoid((hbond_cutoff - d_ij) / 0.35))``
    - ``dBUNS_loss = sum_i burial(i) * (1 - hbond_sat(i))``
    """
    x, _ = _ensure_batched(coords)
    n = x.shape[1]
    if not torch.any(polar_mask):
        return torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

    dists = _pairwise_distances(x)  # (B, N, N)
    eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)

    # Smooth neighbor count (burial proxy) for polar atoms
    p_dists = dists[:, polar_mask, :]  # (B, Np, N)
    p_eye = eye[:, polar_mask, :]
    nbr_w = torch.sigmoid((float(burial_cutoff) - p_dists) / 0.8)
    nbr_w = torch.where(p_eye, torch.zeros_like(nbr_w), nbr_w)
    n_nbrs = torch.sum(nbr_w, dim=-1)  # (B, Np)
    burial = torch.sigmoid((n_nbrs - float(burial_n0)) / 4.0)

    # Polar-polar H-bond satisfaction probability (excluding same-residue polar atoms)
    pp_dists = dists[:, polar_mask, :][:, :, polar_mask]  # (B, Np, Np)
    np_count = pp_dists.shape[1]
    pp_excl = torch.eye(np_count, dtype=torch.bool, device=x.device).unsqueeze(0)
    if same_residue_mask is not None:
        pp_same = same_residue_mask[polar_mask][:, polar_mask].unsqueeze(0)
        pp_excl = pp_excl | pp_same

    hb_prob = torch.sigmoid((float(hbond_cutoff) - pp_dists) / 0.35)
    hb_prob = torch.where(pp_excl, torch.zeros_like(hb_prob), hb_prob)
    # Stable log-space product for unsaturation probability: prod_j (1 - hb_prob_ij)
    unsat = torch.exp(torch.sum(torch.log(torch.clamp(1.0 - hb_prob, min=1e-6)), dim=-1))
    return torch.sum(burial * unsat, dim=1)


def differentiable_sap_loss(
    coords: torch.Tensor,
    hydro_weights: torch.Tensor,
    *,
    burial_cutoff: float = 6.5,
    burial_n0: float = 20.0,
    patch_radius: float = 5.0,
) -> torch.Tensor:
    """Smooth differentiable 3D Surface Aggregation Propensity (dSAP) penalty ``(B,)``.

    Penalizes solvent-exposed hydrophobic patches ``(1 - burial(i)) * hydro(i)`` clustered
    within ``patch_radius`` Angstroms — steering denoising trajectories away from aggregation traps.
    """
    x, _ = _ensure_batched(coords)
    n = x.shape[1]
    dists = _pairwise_distances(x)
    eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)

    nbr_w = torch.sigmoid((float(burial_cutoff) - dists) / 0.8)
    nbr_w = torch.where(eye, torch.zeros_like(nbr_w), nbr_w)
    exposure = 1.0 - torch.sigmoid((torch.sum(nbr_w, dim=-1) - float(burial_n0)) / 4.0)  # (B, N)

    # Smooth 5 A patch sum of exposure-weighted hydrophobicity
    patch_w = torch.sigmoid((float(patch_radius) - dists) / 0.6)
    atom_contrib = exposure * hydro_weights.unsqueeze(0)  # (B, N)
    patch_sap = torch.bmm(patch_w, atom_contrib.unsqueeze(-1)).squeeze(-1) / (
        torch.sum(patch_w, dim=-1) + 1e-6
    )
    return torch.sum(torch.relu(patch_sap), dim=1)


@dataclass(frozen=True)
class SteeringWeights:
    """Relative loss weights for ``PhysicsSteeringGuide``."""

    clash: float = 10.0
    interface_contact: float = 2.0
    buns: float = 1.0
    sap: float = 0.5


@dataclass(frozen=True)
class SteeringStepReport:
    """Output of a single differentiable physics steering step (compatible with SMC / FK / diffusion)."""

    total_loss: np.ndarray  # shape (B,)
    term_losses: dict[str, np.ndarray]  # name -> shape (B,)
    fk_log_weight: np.ndarray  # Feynman-Kac / SMC log potential = -beta * total_loss, shape (B,)
    grad_norm: np.ndarray  # per-batch L2 gradient norm before clipping, shape (B,)
    coords_grad: torch.Tensor  # clipped dL/d(coords), shape matching input coords

    def to_dict(self) -> dict[str, object]:
        return {
            "total_loss": [round(float(v), 5) for v in self.total_loss],
            "term_losses": {
                k: [round(float(v), 5) for v in arr] for k, arr in self.term_losses.items()
            },
            "fk_log_weight": [round(float(v), 5) for v in self.fk_log_weight],
            "grad_norm": [round(float(v), 5) for v in self.grad_norm],
        }


@dataclass(frozen=True)
class SteeredPoseReport:
    """Summary of direct differentiable coordinate steering on a ``Pose``."""

    pose_name: str
    n_steps: int
    initial_loss: float
    final_loss: float
    initial_terms: dict[str, float]
    final_terms: dict[str, float]
    max_atom_displacement_A: float
    steered_pose: Pose
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "n_steps": self.n_steps,
            "initial_loss": round(self.initial_loss, 5),
            "final_loss": round(self.final_loss, 5),
            "initial_terms": {k: round(v, 5) for k, v in self.initial_terms.items()},
            "final_terms": {k: round(v, 5) for k, v in self.final_terms.items()},
            "max_atom_displacement_A": round(self.max_atom_displacement_A, 4),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


class PhysicsSteeringGuide:
    """Composable GPU-native differentiable steering guide for generative models & pose refinement."""

    def __init__(
        self,
        *,
        radii: torch.Tensor,
        polar_mask: torch.Tensor,
        hydro_weights: torch.Tensor,
        exclusion_mask: torch.Tensor,
        same_residue_mask: torch.Tensor,
        binder_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
        weights: SteeringWeights | None = None,
    ) -> None:
        self.radii = radii
        self.polar_mask = polar_mask
        self.hydro_weights = hydro_weights
        self.exclusion_mask = exclusion_mask
        self.same_residue_mask = same_residue_mask
        self.binder_mask = binder_mask
        self.target_mask = target_mask
        self.epitope_mask = epitope_mask
        self.weights = weights if weights is not None else SteeringWeights()

    @classmethod
    def from_pose(
        cls,
        pose: Pose,
        *,
        interface: str | None = None,
        target_epitope: Sequence[str] | None = None,
        weights: SteeringWeights | None = None,
        device: DeviceLike = "auto",
    ) -> PhysicsSteeringGuide:
        """Compile all heavy-atom steering masks & exclusion graphs once from a template ``Pose``."""
        dev = resolve_device(device)
        arr = pose.to_atom_array()
        heavy = arr[~np.isin(arr.element, ["H", "D"])]
        n = len(heavy)
        res_keys = [
            f"{str(ch).strip() or 'A'}:{int(rn)}{str(ic).strip()}"
            for ch, rn, ic in zip(heavy.chain_id, heavy.res_id, heavy.ins_code, strict=True)
        ]
        res_id_ints: dict[str, int] = {}
        atom_res_idx = np.zeros(n, dtype=np.int64)
        for i, rk in enumerate(res_keys):
            if rk not in res_id_ints:
                res_id_ints[rk] = len(res_id_ints)
            atom_res_idx[i] = res_id_ints[rk]

        radii_np = np.array(
            [_VDW_BY_EL.get(str(el).strip().upper(), 1.70) for el in heavy.element],
            dtype=np.float32,
        )
        polar_np = np.array(
            [str(el).strip().upper() in {"N", "O"} for el in heavy.element], dtype=bool
        )
        hydro_np = np.array(
            [_HYDRO_BY_RES.get(str(rn).split(":", 1)[0].strip().upper(), 0.0) for rn in heavy.res_name],
            dtype=np.float32,
        )

        # Exclude same-residue and adjacent-residue (|res_i - res_j| <= 1 on same chain) pairs from clash
        same_res = atom_res_idx[:, None] == atom_res_idx[None, :]
        chains_arr = np.array([str(c).strip() or "A" for c in heavy.chain_id])
        same_chain = chains_arr[:, None] == chains_arr[None, :]
        adj_res = same_chain & (np.abs(atom_res_idx[:, None] - atom_res_idx[None, :]) <= 1)
        # Also exclude any initial disulfide/covalent close heavy pairs (< 2.2 A in template)
        xyz0 = np.asarray(heavy.coord, dtype=np.float64)
        d0 = np.linalg.norm(xyz0[:, None, :] - xyz0[None, :, :], axis=-1)
        excl = adj_res | (d0 < 2.2)

        binder_t: torch.Tensor | None = None
        target_t: torch.Tensor | None = None
        epitope_t: torch.Tensor | None = None
        if interface is not None:
            if "_" not in interface:
                raise ValueError(f"Interface must be '<chains_A>_<chains_B>', got {interface!r}.")
            lhs, rhs = interface.split("_", 1)
            set_a, set_b = set(lhs), set(rhs)
            binder_t = torch.tensor(
                [c in set_b for c in chains_arr], dtype=torch.bool, device=dev
            )
            target_t = torch.tensor(
                [c in set_a for c in chains_arr], dtype=torch.bool, device=dev
            )

        if target_epitope:
            ep_set = {str(s).strip() for s in target_epitope}
            epitope_t = torch.tensor(
                [rk in ep_set for rk in res_keys], dtype=torch.bool, device=dev
            )

        return cls(
            radii=torch.tensor(radii_np, dtype=torch.float32, device=dev),
            polar_mask=torch.tensor(polar_np, dtype=torch.bool, device=dev),
            hydro_weights=torch.tensor(hydro_np, dtype=torch.float32, device=dev),
            exclusion_mask=torch.tensor(excl, dtype=torch.bool, device=dev),
            same_residue_mask=torch.tensor(same_res, dtype=torch.bool, device=dev),
            binder_mask=binder_t,
            target_mask=target_t,
            epitope_mask=epitope_t,
            weights=weights,
        )

    def step(
        self,
        coords: torch.Tensor,
        *,
        beta: float = 1.0,
        max_grad_norm: float = 5.0,
    ) -> SteeringStepReport:
        """Compute batched differentiable physics losses, clipped gradients & Feynman-Kac log-weights."""
        x_in, was_unbatched = _ensure_batched(coords)
        x = x_in.detach().to(self.radii.device, dtype=torch.float32).requires_grad_(True)

        terms: dict[str, torch.Tensor] = {}
        total = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

        if self.weights.clash > 0.0:
            l_clash = differentiable_clash_loss(
                x, self.radii, exclusion_mask=self.exclusion_mask
            )
            terms["clash"] = l_clash
            total = total + self.weights.clash * l_clash

        if (
            self.weights.interface_contact > 0.0
            and self.binder_mask is not None
            and self.target_mask is not None
        ):
            l_int = differentiable_interface_contact_loss(
                x, self.binder_mask, self.target_mask, epitope_mask=self.epitope_mask
            )
            terms["interface_contact"] = l_int
            total = total + self.weights.interface_contact * l_int

        if self.weights.buns > 0.0:
            l_buns = differentiable_buns_loss(
                x, self.polar_mask, same_residue_mask=self.same_residue_mask
            )
            terms["buns"] = l_buns
            total = total + self.weights.buns * l_buns

        if self.weights.sap > 0.0:
            l_sap = differentiable_sap_loss(x, self.hydro_weights)
            terms["sap"] = l_sap
            total = total + self.weights.sap * l_sap

        (grad_x,) = torch.autograd.grad(total.sum(), x)
        # Per-batch gradient norm clipping for stable diffusion/SMC guidance
        g_norms = torch.sqrt(torch.sum(grad_x * grad_x, dim=(1, 2)) + 1e-12)
        scale = torch.clamp(float(max_grad_norm) / (g_norms + 1e-12), max=1.0)
        grad_clipped = grad_x * scale.view(-1, 1, 1)

        total_np = total.detach().cpu().numpy().astype(np.float64)
        terms_np = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in terms.items()}
        fk_np = -float(beta) * total_np
        out_grad = grad_clipped.squeeze(0) if was_unbatched else grad_clipped

        return SteeringStepReport(
            total_loss=total_np,
            term_losses=terms_np,
            fk_log_weight=fk_np,
            grad_norm=g_norms.detach().cpu().numpy().astype(np.float64),
            coords_grad=out_grad.detach(),
        )

    def steer_pose(
        self,
        pose: Pose,
        *,
        n_steps: int = 25,
        lr: float = 0.03,
        tether_weight: float = 0.5,
        max_grad_norm: float = 5.0,
    ) -> SteeredPoseReport:
        """Apply differentiable physics steering steps directly to ``pose`` heavy-atom coordinates."""
        arr = pose.to_atom_array().copy()
        heavy_mask = ~np.isin(arr.element, ["H", "D"])
        x0 = torch.tensor(
            arr.coord[heavy_mask], dtype=torch.float32, device=self.radii.device
        )
        x = x0.clone()

        first_step = self.step(x, max_grad_norm=max_grad_norm)
        init_loss = float(first_step.total_loss[0])
        init_terms = {k: float(v[0]) for k, v in first_step.term_losses.items()}

        cur_step = first_step
        for _ in range(int(n_steps)):
            tether_grad = 2.0 * float(tether_weight) * (x - x0)
            x = x - float(lr) * (cur_step.coords_grad + tether_grad)
            cur_step = self.step(x, max_grad_norm=max_grad_norm)

        final_loss = float(cur_step.total_loss[0])
        final_terms = {k: float(v[0]) for k, v in cur_step.term_losses.items()}
        x_np = x.detach().cpu().numpy()
        max_disp = float(np.max(np.linalg.norm(x_np - arr.coord[heavy_mask], axis=1)))

        arr.coord[heavy_mask] = x_np
        steered = Pose.from_atom_array(
            arr, device=pose.device, no_opt_h=True, name=f"{pose.name}_steered"
        )
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={"n_steps": n_steps, "lr": lr, "tether_weight": tether_weight},
        )
        return SteeredPoseReport(
            pose_name=pose.name,
            n_steps=int(n_steps),
            initial_loss=init_loss,
            final_loss=final_loss,
            initial_terms=init_terms,
            final_terms=final_terms,
            max_atom_displacement_A=max_disp,
            steered_pose=steered,
            provenance=prov,
        )
