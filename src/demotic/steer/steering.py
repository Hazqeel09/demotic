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

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import KDTree

from demotic.core.evidence import DemoticReport, EpistemicLabel, lattice_meet
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_epitope_spec, parse_interface_spec
from demotic.theorems import TheoremCertificate, certify_precision_drift, certify_smc_steering
from demotic.types import DeviceLike, EpistemicTypeError, resolve_device

# Built-in EpistemicLabels for each differentiable steering potential (MS-11 Epistemic Autodiff)
_TERM_EPISTEMIC_LABELS: dict[str, EpistemicLabel] = {
    "clash": EpistemicLabel(
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        unit="softcore_clash",
        source_method="differentiable_clash_loss",
    ),
    "interface_contact": EpistemicLabel(
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        unit="soft_contact",
        source_method="differentiable_interface_contact_loss",
    ),
    "buns": EpistemicLabel(
        fidelity="approximate",
        validation_scope="retrospective_held_out",
        unit="delta_buns_surrogate",
        source_method="differentiable_buns_loss",
    ),
    "sap": EpistemicLabel(
        fidelity="inspired_by",
        validation_scope="unvalidated",
        unit="sap_surrogate",
        source_method="differentiable_sap_loss",
    ),
}

_VDW_BY_EL: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
}

# Black & Mould (1991) hydrophobicity shifted to Gly=0 (positive = hydrophobic)
_HYDRO_BY_RES: dict[str, float] = {
    "ILE": 0.442,
    "LEU": 0.442,
    "PHE": 0.499,
    "TRP": 0.377,
    "TYR": 0.379,
    "VAL": 0.338,
    "MET": 0.237,
    "PRO": 0.210,
    "CYS": 0.179,
    "ALA": 0.115,
    "GLY": 0.0,
    "THR": -0.051,
    "SER": -0.142,
    "LYS": -0.218,
    "GLN": -0.250,
    "ASN": -0.265,
    "HIS": -0.336,
    "GLU": -0.458,
    "ASP": -0.473,
    "ARG": -0.501,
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
    scope_mask: torch.Tensor | None = None,
    overlap_tolerance: float = 0.45,
) -> torch.Tensor:
    """Smooth quadratic soft-core steric clash penalty ``(B,)`` over non-excluded heavy-atom pairs.

    When ``scope_mask`` is supplied, restricts computation strictly to the scoped atom subsystem
    so spectator chains outside the declared design/interface scope receive identically zero gradient.
    """
    x, _ = _ensure_batched(coords)
    r_dev = radii.to(device=x.device, dtype=x.dtype)
    excl_dev = exclusion_mask.to(device=x.device) if exclusion_mask is not None else None
    if scope_mask is not None:
        sc = scope_mask.to(device=x.device, dtype=torch.bool)
        if not torch.any(sc):
            return (x * 0.0).sum(dim=(1, 2))
        x = x[:, sc, :]
        r_dev = r_dev[sc]
        if excl_dev is not None:
            excl_dev = excl_dev[sc][:, sc]

    _, n, _ = x.shape
    if n < 2:
        return (x * 0.0).sum(dim=(1, 2))
    dists = _pairwise_distances(x)  # (B, N, N)
    r_sum = r_dev.unsqueeze(1) + r_dev.unsqueeze(0) - float(overlap_tolerance)  # (N, N)
    overlap = torch.relu(r_sum.unsqueeze(0) - dists)

    eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)
    valid = ~eye
    if excl_dev is not None:
        valid = valid & (~excl_dev.unsqueeze(0))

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
    """Smooth attractive interface complementarity & unbiased Boltzmann-softmin epitope steering loss ``(B,)``."""
    x, _ = _ensure_batched(coords)
    b_mask = binder_mask.to(device=x.device)
    t_mask = target_mask.to(device=x.device)
    b_pts = x[:, b_mask, :]  # (B, Nb, 3)
    t_pts = x[:, t_mask, :]  # (B, Nt, 3)
    if b_pts.shape[1] == 0 or t_pts.shape[1] == 0:
        return (x * 0.0).sum(dim=(1, 2))

    diff = b_pts.unsqueeze(2) - t_pts.unsqueeze(1)
    d = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)  # (B, Nb, Nt)
    # Soft contact score in (0, 1); negative mean encourages tighter non-clashing contacts
    contacts = torch.sigmoid((float(contact_dist) - d) * float(steepness))
    # Cap per-binder-atom contact saturation at 4 so atoms don't collapse onto a single point
    per_atom_c = torch.tanh(torch.sum(contacts, dim=2) / 4.0)
    loss = -torch.mean(per_atom_c, dim=1)

    if epitope_mask is not None:
        e_mask = epitope_mask.to(device=x.device)
        if torch.any(e_mask):
            e_pts = x[:, e_mask, :]  # (B, Ne, 3)
            diff_e = b_pts.unsqueeze(2) - e_pts.unsqueeze(1)
            d_e = torch.sqrt(torch.sum(diff_e * diff_e, dim=-1) + 1e-8)  # (B, Nb, Ne)
            # Unbiased Boltzmann-weighted softmin: ALWAYS bounded in [min(d_e), max(d_e)],
            # never shifts down by -tau * ln(Nb) on large binders!
            tau = 1.0
            weights = torch.softmax(-d_e / tau, dim=1)
            soft_min_d = torch.sum(weights * d_e, dim=1)  # (B, Ne)
            # Smooth C^inf pull bringing epitope atoms within 4.5 A of binder
            loss = loss + 0.5 * torch.mean(F.softplus(soft_min_d - 4.5, beta=4.0), dim=1)
    return loss


def differentiable_buns_loss(
    coords: torch.Tensor,
    polar_mask: torch.Tensor,
    *,
    same_residue_mask: torch.Tensor | None = None,
    donor_mask: torch.Tensor | None = None,
    acceptor_mask: torch.Tensor | None = None,
    burial_cutoff: float = 6.5,
    burial_n0: float = 42.0,
    hbond_cutoff: float = 3.4,
    partner_a_mask: torch.Tensor | None = None,
    partner_b_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth differentiable buried-unsatisfied-polar (BUNS / dBUNS) penalty ``(B,)``.

    Calibrated on experimental crystal structures (``2PTC`` median heavy-atom neighbor count
    ~50 in buried core vs ~20-32 on exposed surfaces -> ``burial_n0 = 42.0``) so exposed surface
    polar atoms are NOT falsely penalized as buried.

    When both ``partner_a_mask`` and ``partner_b_mask`` are supplied, computes a genuine smooth
    bound-minus-unbound **delta** BUNS loss ``relu(buns_bound - buns_unbound_A - buns_unbound_B)``;
    otherwise returns total smooth buried-unsatisfied polar count.
    """
    x, _ = _ensure_batched(coords)
    p_mask = polar_mask.to(device=x.device)
    if not torch.any(p_mask):
        return (x * 0.0).sum(dim=(1, 2))

    def _single_buns(
        sub_x: torch.Tensor,
        sub_p: torch.Tensor,
        sub_same: torch.Tensor | None,
        sub_d: torch.Tensor | None,
        sub_a: torch.Tensor | None,
    ) -> torch.Tensor:
        if not torch.any(sub_p):
            return (sub_x * 0.0).sum(dim=(1, 2))
        ns = sub_x.shape[1]
        dists = _pairwise_distances(sub_x)  # (B, Ns, Ns)
        eye = torch.eye(ns, dtype=torch.bool, device=sub_x.device).unsqueeze(0)

        p_dists = dists[:, sub_p, :]
        p_eye = eye[:, sub_p, :]
        nbr_w = torch.sigmoid((float(burial_cutoff) - p_dists) / 0.8)
        nbr_w = torch.where(p_eye, torch.zeros_like(nbr_w), nbr_w)
        n_nbrs = torch.sum(nbr_w, dim=-1, dtype=torch.float64).to(sub_x.dtype)
        burial = torch.sigmoid((n_nbrs - float(burial_n0)) / 4.0)

        pp_dists = dists[:, sub_p, :][:, :, sub_p]
        np_count = pp_dists.shape[1]
        pp_excl = torch.eye(np_count, dtype=torch.bool, device=sub_x.device).unsqueeze(0)
        if sub_same is not None:
            pp_same = sub_same.to(device=sub_x.device)[sub_p][:, sub_p].unsqueeze(0)
            pp_excl = pp_excl | pp_same
        if sub_d is not None and sub_a is not None:
            d_sub = sub_d.to(device=sub_x.device)[sub_p]
            a_sub = sub_a.to(device=sub_x.device)[sub_p]
            compatible = (d_sub.unsqueeze(1) & a_sub.unsqueeze(0)) | (
                a_sub.unsqueeze(1) & d_sub.unsqueeze(0)
            )
            pp_excl = pp_excl | (~compatible).unsqueeze(0)

        hb_prob = torch.sigmoid((float(hbond_cutoff) - pp_dists) / 0.35)
        hb_prob = torch.where(pp_excl, torch.zeros_like(hb_prob), hb_prob)
        unsat = torch.exp(
            torch.sum(torch.log(torch.clamp(1.0 - hb_prob, min=1e-6)), dim=-1, dtype=torch.float64)
        ).to(sub_x.dtype)
        return torch.sum(burial * unsat, dim=1, dtype=torch.float64).to(sub_x.dtype)

    if partner_a_mask is not None and partner_b_mask is not None:
        ma = partner_a_mask.to(device=x.device, dtype=torch.bool)
        mb = partner_b_mask.to(device=x.device, dtype=torch.bool)
        if torch.any(ma & mb):
            raise ValueError(
                "partner_a_mask and partner_b_mask must be disjoint in differentiable_buns_loss."
            )
        scope = ma | mb
        if not torch.any(ma) or not torch.any(mb):
            return (x * 0.0).sum(dim=(1, 2))
        same_s = same_residue_mask[scope][:, scope] if same_residue_mask is not None else None
        ds = donor_mask[scope] if donor_mask is not None else None
        as_ = acceptor_mask[scope] if acceptor_mask is not None else None
        buns_bound = _single_buns(x[:, scope, :], p_mask[scope], same_s, ds, as_)

        same_a = same_residue_mask[ma][:, ma] if same_residue_mask is not None else None
        same_b = same_residue_mask[mb][:, mb] if same_residue_mask is not None else None
        da = donor_mask[ma] if donor_mask is not None else None
        aa = acceptor_mask[ma] if acceptor_mask is not None else None
        db = donor_mask[mb] if donor_mask is not None else None
        ab = acceptor_mask[mb] if acceptor_mask is not None else None
        buns_a = _single_buns(x[:, ma, :], p_mask[ma], same_a, da, aa)
        buns_b = _single_buns(x[:, mb, :], p_mask[mb], same_b, db, ab)
        return F.relu(buns_bound - (buns_a + buns_b))
    return _single_buns(x, p_mask, same_residue_mask, donor_mask, acceptor_mask)


def differentiable_sap_loss(
    coords: torch.Tensor,
    hydro_weights: torch.Tensor,
    *,
    scope_mask: torch.Tensor | None = None,
    burial_cutoff: float = 6.5,
    burial_n0: float = 42.0,
    patch_radius: float = 5.0,
) -> torch.Tensor:
    """Smooth differentiable 3D Surface Aggregation Propensity (dSAP) penalty ``(B,)``.

    Penalizes solvent-exposed hydrophobic patches ``(1 - burial(i)) * hydro(i)`` clustered
    within ``patch_radius`` Angstroms — steering denoising trajectories away from aggregation traps.
    Calibrated with ``burial_n0 = 42.0`` (matching ``differentiable_buns_loss`` on experimental
    crystal structures) and zero-pedestal shifted softplus so purely hydrophilic surfaces yield ``0.0``.
    When ``scope_mask`` is supplied, restricts computation strictly to the scoped atom subsystem.
    """
    x, _ = _ensure_batched(coords)
    hw = hydro_weights.to(device=x.device, dtype=x.dtype)
    if scope_mask is not None:
        sc = scope_mask.to(device=x.device, dtype=torch.bool)
        if not torch.any(sc):
            return (x * 0.0).sum(dim=(1, 2))
        x = x[:, sc, :]
        hw = hw[sc]
    n = x.shape[1]
    if n < 2:
        return (x * 0.0).sum(dim=(1, 2))
    dists = _pairwise_distances(x)
    eye = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)

    nbr_w = torch.sigmoid((float(burial_cutoff) - dists) / 0.8)
    nbr_w = torch.where(eye, torch.zeros_like(nbr_w), nbr_w)
    exposure = 1.0 - torch.sigmoid(
        (torch.sum(nbr_w, dim=-1, dtype=torch.float64).to(x.dtype) - float(burial_n0)) / 4.0
    )  # (B, N)

    # Smooth 5 A patch sum of exposure-weighted hydrophobicity (float64 accumulation for bit-exact batch determinism)
    patch_w = torch.sigmoid((float(patch_radius) - dists) / 0.6)
    atom_contrib = exposure * hw.unsqueeze(0)  # (B, N)
    patch_sap = (
        torch.sum(patch_w * atom_contrib.unsqueeze(1), dim=-1, dtype=torch.float64)
        / (torch.sum(patch_w, dim=-1, dtype=torch.float64) + 1e-6)
    ).to(x.dtype)
    # Subtract the exact softplus(0, beta=6) = ln(2)/6 pedestal and clamp at 0 so hydrophilic
    # atoms (patch_sap <= 0) contribute strictly 0.0 instead of O(N * 0.1155) baseline drift!
    pedestal = math.log(2.0) / 6.0
    return torch.sum(
        torch.clamp(F.softplus(patch_sap, beta=6.0) - pedestal, min=0.0),
        dim=1,
        dtype=torch.float64,
    ).to(x.dtype)


@dataclass(frozen=True)
class SteeringWeights:
    """Relative loss weights for ``PhysicsSteeringGuide``."""

    clash: float = 10.0
    interface_contact: float = 2.0
    buns: float = 1.0
    sap: float = 0.5


@dataclass(frozen=True)
class SteeringStepReport(DemoticReport):
    """Output of a single differentiable physics steering step (compatible with SMC / FK / diffusion).

    Scalar summary fields (``total_loss``, ``term_losses``, ``fk_log_weight``, ``grad_norm``,
    ``grad_norm_share_outside_scope``) are always plain Python ``float``s (exact values at
    ``batch_size == 1``; batch means at ``batch_size > 1``, except ``grad_norm_share_outside_scope``
    which reports the conservative batch maximum) so ``float(r.total_loss)``, boolean comparisons,
    and JSON serialization work cleanly without NumPy-2 1-element array errors. Per-item batch
    vectors live under explicitly plural ``per_item_*`` fields.
    """

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"coords_grad"})

    total_loss: float
    term_losses: dict[str, float]
    fk_log_weight: float
    grad_norm: float
    coords_grad: torch.Tensor  # clipped dL/d(coords), shape matching input coords
    batch_size: int = 1
    per_item_total_losses: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    per_item_term_losses: dict[str, np.ndarray] = field(default_factory=dict)
    per_item_fk_log_weights: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    per_item_grad_norms: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    per_item_out_of_scope_shares: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    smc_certificate: TheoremCertificate | None = None
    grad_norm_share_outside_scope: float = 0.0
    out_of_scope_chains: tuple[str, ...] = ()
    gradient_epistemic_label: EpistemicLabel | None = (
        None  # MS-11 Lean-proven lattice_meet of active term labels
    )

    def __getattr__(self, name: str) -> object:
        if name in {"gradient", "gradient_wrt_coords", "grad"}:
            raise AttributeError(
                f"SteeringStepReport has no attribute {name!r}; coordinate gradients live in `coords_grad`."
            )
        return super().__getattr__(name)


@dataclass(frozen=True)
class GradientPrecisionReport(DemoticReport):
    """MS-17 float32-vs-float64 precision & batch-determinism audit of a differentiable steering gradient."""

    verdict: Literal["certified_descent", "indeterminate_at_this_precision"]
    cosine_similarity: float
    sign_agreement_fraction: float
    max_abs_grad_diff: float
    relative_l2_grad_diff: float
    loss_f32: float
    loss_f64: float
    loss_abs_diff: float
    n_atoms: int
    precision_certificate: TheoremCertificate
    summary: str
    batch_row_max_loss_spread: float = 0.0
    batch_row_deterministic: bool = True


@dataclass(frozen=True)
class SteeredPoseReport(DemoticReport):
    """Summary of direct differentiable coordinate steering on a ``Pose``."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"steered_pose"})

    pose_name: str
    n_steps: int
    initial_loss: float
    final_loss: float
    initial_terms: dict[str, float]
    final_terms: dict[str, float]
    max_atom_displacement_A: float
    steered_pose: Pose
    gradient_epistemic_label: EpistemicLabel | None = None
    max_out_of_scope_grad_share: float = 0.0
    provenance: ProvenanceStamp | None = None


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
        donor_mask: torch.Tensor | None = None,
        acceptor_mask: torch.Tensor | None = None,
        binder_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        epitope_mask: torch.Tensor | None = None,
        scope_mask: torch.Tensor | None = None,
        chain_ids: tuple[str, ...] | None = None,
        weights: SteeringWeights | None = None,
    ) -> None:
        self.radii = radii
        self.polar_mask = polar_mask
        self.hydro_weights = hydro_weights
        self.exclusion_mask = exclusion_mask
        self.same_residue_mask = same_residue_mask
        self.donor_mask = donor_mask
        self.acceptor_mask = acceptor_mask
        self.binder_mask = binder_mask
        self.target_mask = target_mask
        self.epitope_mask = epitope_mask
        if scope_mask is not None:
            self.scope_mask: torch.Tensor | None = scope_mask
        elif binder_mask is not None and target_mask is not None:
            self.scope_mask = binder_mask | target_mask
        else:
            self.scope_mask = None
        self.chain_ids = chain_ids
        self.weights = weights if weights is not None else SteeringWeights()

    @property
    def n_heavy_atoms(self) -> int:
        """Expected heavy-atom count ``N`` for ``step(coords)``."""
        return int(self.radii.shape[0])

    def heavy_coords(self, pose: Pose, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Extract heavy-atom coordinates ``(n_heavy, 3)`` from ``pose`` matching this guide's masks."""
        return pose.heavy_atom_coords(device=self.radii.device, dtype=dtype)

    def step_pose(
        self,
        pose: Pose,
        *,
        beta: float = 1.0,
        max_grad_norm: float = 5.0,
        max_out_of_scope_grad_share: float = 0.01,
        enforce_scope_gate: bool = True,
        extra_losses: Mapping[str, tuple[Callable[[torch.Tensor], torch.Tensor], EpistemicLabel]]
        | None = None,
    ) -> SteeringStepReport:
        """Convenience wrapper extracting heavy-atom coords from ``pose`` and executing ``step()``."""
        return self.step(
            self.heavy_coords(pose),
            beta=beta,
            max_grad_norm=max_grad_norm,
            max_out_of_scope_grad_share=max_out_of_scope_grad_share,
            enforce_scope_gate=enforce_scope_gate,
            extra_losses=extra_losses,
        )

    @classmethod
    def from_pose(
        cls,
        pose: Pose,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        target_epitope: Sequence[str] | None = None,
        weights: SteeringWeights | None = None,
        device: DeviceLike = "auto",
    ) -> PhysicsSteeringGuide:
        """Compile all heavy-atom steering masks & exact covalent exclusion graphs once from a template ``Pose``.

        ``interface`` accepts any ``parse_interface_spec`` format (e.g. ``'E_I'``, ``'HL_A'``, or
        ``(['A'], ['B'])``). When provided, all steering potentials are strictly scoped to the declared
        interface chains so spectator chains receive zero gradient.
        """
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

        els = [str(el).strip().upper() for el in heavy.element]
        anames = [str(a).strip().upper() for a in heavy.atom_name]
        rnames = [str(rn).split(":", 1)[0].strip().upper() for rn in heavy.res_name]

        radii_np = np.array([_VDW_BY_EL.get(el, 1.70) for el in els], dtype=np.float32)
        polar_np = np.array([el in {"N", "O"} for el in els], dtype=bool)
        # Chemistry-aware H-bond donor vs acceptor heavy-atom classification:
        #   Donors: backbone N (except PRO), sidechain NH/OH (SER/THR OG/OG1, TYR OH, ASN/GLN ND2/NE2,
        #           LYS NZ, ARG NE/NH1/NH2, HIS ND1/NE2, TRP NE1).
        #   Acceptors: all O atoms + HIS ND1/NE2 (sp2 N).
        donor_np = np.zeros(n, dtype=bool)
        acceptor_np = np.zeros(n, dtype=bool)
        for i, (el, an, rn) in enumerate(zip(els, anames, rnames, strict=True)):
            if el == "O":
                acceptor_np[i] = True
                if (
                    (rn == "SER" and an == "OG")
                    or (rn == "THR" and an == "OG1")
                    or (rn == "TYR" and an == "OH")
                ):
                    donor_np[i] = True
            elif el == "N":
                if an == "N":
                    if rn != "PRO":
                        donor_np[i] = True
                else:
                    donor_np[i] = True
                    if rn == "HIS" and an in {"ND1", "NE2"}:
                        acceptor_np[i] = True

        hydro_np = np.array([_HYDRO_BY_RES.get(rn, 0.0) for rn in rnames], dtype=np.float32)

        # Build true topological covalent exclusions via O(N) KDTree (never masks inter-chain <2.2 A clashes
        # or chain-break gaps!).
        same_res = atom_res_idx[:, None] == atom_res_idx[None, :]
        chains_arr = np.array([str(c).strip() or "A" for c in heavy.chain_id])
        xyz0 = np.asarray(heavy.coord, dtype=np.float64)

        # Detect covalently linked peptide neighbors (C(i)-N(i+1) < 2.0 A on same chain)
        bonded_adj_res: set[tuple[int, int]] = set()
        tree0 = KDTree(xyz0)
        for i, j in tree0.query_pairs(r=2.5):
            ri, rj = int(atom_res_idx[i]), int(atom_res_idx[j])
            if ri == rj:
                continue
            d = float(np.linalg.norm(xyz0[i] - xyz0[j]))
            if chains_arr[i] == chains_arr[j] and abs(ri - rj) == 1:
                pair_names = {anames[i], anames[j]}
                if pair_names == {"C", "N"} and d < 2.0:
                    a, b = (ri, rj) if ri < rj else (rj, ri)
                    bonded_adj_res.add((a, b))

        excl = same_res.copy()
        buns_excl = same_res.copy()
        for ra, rb in bonded_adj_res:
            ma = atom_res_idx == ra
            mb = atom_res_idx == rb
            excl[np.ix_(ma, mb)] = True
            excl[np.ix_(mb, ma)] = True
            buns_excl[np.ix_(ma, mb)] = True
            buns_excl[np.ix_(mb, ma)] = True

        # Also exclude genuine disulfide SG-SG bonds (< 2.5 A) from clash loss (never arbitrary clashes!)
        for i, j in tree0.query_pairs(r=2.5):
            if anames[i] == "SG" and anames[j] == "SG":
                excl[i, j] = True
                excl[j, i] = True

        binder_t: torch.Tensor | None = None
        target_t: torch.Tensor | None = None
        epitope_t: torch.Tensor | None = None
        if target_epitope:
            ep_res_mask = parse_epitope_spec(pose, target_epitope)
            ep_labels = {r.pdb_label for r in pose.residues if ep_res_mask[r.index]}
            epitope_t = torch.tensor(
                [rk in ep_labels for rk in res_keys], dtype=torch.bool, device=dev
            )

        if interface is not None:
            chains_a, chains_b = parse_interface_spec(pose, interface)
            set_a, set_b = set(chains_a), set(chains_b)
            mask_a = torch.tensor([c in set_a for c in chains_arr], dtype=torch.bool, device=dev)
            mask_b = torch.tensor([c in set_b for c in chains_arr], dtype=torch.bool, device=dev)
            # Auto-orient target vs binder when target_epitope is provided (supports both "Target_Binder"
            # and antibody-antigen "HL_A" conventions seamlessly!).
            if (
                epitope_t is not None
                and torch.any(epitope_t & mask_b)
                and not torch.any(epitope_t & mask_a)
            ):
                target_t, binder_t = mask_b, mask_a
            else:
                target_t, binder_t = mask_a, mask_b

        scope_t = (target_t | binder_t) if (target_t is not None and binder_t is not None) else None
        return cls(
            radii=torch.tensor(radii_np, dtype=torch.float32, device=dev),
            polar_mask=torch.tensor(polar_np, dtype=torch.bool, device=dev),
            hydro_weights=torch.tensor(hydro_np, dtype=torch.float32, device=dev),
            exclusion_mask=torch.tensor(excl, dtype=torch.bool, device=dev),
            same_residue_mask=torch.tensor(buns_excl, dtype=torch.bool, device=dev),
            donor_mask=torch.tensor(donor_np, dtype=torch.bool, device=dev),
            acceptor_mask=torch.tensor(acceptor_np, dtype=torch.bool, device=dev),
            binder_mask=binder_t,
            target_mask=target_t,
            epitope_mask=epitope_t,
            scope_mask=scope_t,
            chain_ids=tuple(str(c) for c in chains_arr.tolist()),
            weights=weights,
        )

    def _compute_terms(
        self,
        x: torch.Tensor,
        *,
        extra_losses: Mapping[str, tuple[Callable[[torch.Tensor], torch.Tensor], EpistemicLabel]]
        | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], EpistemicLabel]:
        """Evaluate all active loss terms on ``x`` (preserving ``x.dtype`` for f32/f64 precision checks)."""
        terms: dict[str, torch.Tensor] = {}
        active_labels: list[EpistemicLabel] = []
        total = (x * 0.0).sum(dim=(1, 2))
        r_cast = self.radii.to(device=x.device, dtype=x.dtype)
        hw_cast = self.hydro_weights.to(device=x.device, dtype=x.dtype)

        if self.weights.clash > 0.0:
            l_clash = differentiable_clash_loss(
                x, r_cast, exclusion_mask=self.exclusion_mask, scope_mask=self.scope_mask
            )
            terms["clash"] = l_clash
            active_labels.append(_TERM_EPISTEMIC_LABELS["clash"])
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
            active_labels.append(_TERM_EPISTEMIC_LABELS["interface_contact"])
            total = total + self.weights.interface_contact * l_int

        if self.weights.buns > 0.0:
            l_buns = differentiable_buns_loss(
                x,
                self.polar_mask,
                same_residue_mask=self.same_residue_mask,
                donor_mask=self.donor_mask,
                acceptor_mask=self.acceptor_mask,
                partner_a_mask=self.target_mask,
                partner_b_mask=self.binder_mask,
            )
            terms["buns"] = l_buns
            active_labels.append(_TERM_EPISTEMIC_LABELS["buns"])
            total = total + self.weights.buns * l_buns

        if self.weights.sap > 0.0:
            l_sap = differentiable_sap_loss(x, hw_cast, scope_mask=self.scope_mask)
            terms["sap"] = l_sap
            active_labels.append(_TERM_EPISTEMIC_LABELS["sap"])
            total = total + self.weights.sap * l_sap

        if extra_losses:
            for lname, (lfn, llabel) in extra_losses.items():
                lval = lfn(x)
                terms[str(lname)] = lval
                active_labels.append(llabel)
                total = total + lval

        grad_label = (
            lattice_meet(*active_labels, allow_mixed_units=True)
            if active_labels
            else EpistemicLabel(
                fidelity="faithful",
                validation_scope="retrospective_held_out",
                unit="zero_loss",
                source_method="zero_weights",
            )
        )
        return total, terms, grad_label

    def step(
        self,
        coords: torch.Tensor,
        *,
        beta: float = 1.0,
        max_grad_norm: float = 5.0,
        max_out_of_scope_grad_share: float = 0.01,
        enforce_scope_gate: bool = True,
        extra_losses: Mapping[str, tuple[Callable[[torch.Tensor], torch.Tensor], EpistemicLabel]]
        | None = None,
    ) -> SteeringStepReport:
        """Compute batched differentiable physics losses, epistemic-labelled clipped gradients & FK log-weights.

        Implements **MS-11 Epistemic Autodiff**:
        1. Validates ``coords.shape[-2] == self.n_heavy_atoms`` up front with an actionable error.
        2. Propagates per-term ``EpistemicLabel``s via the Lean-proven ``lattice_meet`` onto
           ``gradient_epistemic_label``.
        3. Measures the exact fraction of gradient norm landing outside ``self.scope_mask`` and
           raises ``EpistemicTypeError`` if ``enforce_scope_gate=True`` and out-of-scope leakage
           exceeds ``max_out_of_scope_grad_share``.
        """
        in_device = coords.device
        x_in, was_unbatched = _ensure_batched(coords)
        n_expected = int(self.radii.shape[0])
        if x_in.shape[1] != n_expected:
            raise ValueError(
                f"PhysicsSteeringGuide expects {n_expected} heavy-atom coordinates, got {x_in.shape[1]} "
                f"(shape {tuple(coords.shape)}). If you passed full-atom `pose.coords` (which includes hydrogens), "
                "use `pose.heavy_atom_coords()`, `guide.heavy_coords(pose)`, or `guide.step_pose(pose)` instead."
            )
        x = x_in.detach().to(self.radii.device, dtype=torch.float32).requires_grad_(True)
        total, terms, grad_label = self._compute_terms(x, extra_losses=extra_losses)

        (grad_x,) = torch.autograd.grad(total.sum(), x)
        # MS-11: Measure exact fraction of gradient L2 norm landing outside declared interface scope
        g_norms = torch.linalg.vector_norm(grad_x, dim=(1, 2))
        out_share_np = np.zeros(grad_x.shape[0], dtype=np.float64)
        out_chains: tuple[str, ...] = ()
        if self.scope_mask is not None:
            sc_dev = self.scope_mask.to(device=grad_x.device, dtype=torch.bool)
            out_mask = ~sc_dev
            if torch.any(out_mask):
                out_norms = torch.linalg.vector_norm(grad_x[:, out_mask, :], dim=(1, 2))
                denom = torch.clamp(g_norms, min=1e-12)
                share_t = torch.where(
                    g_norms > 1e-12, out_norms / denom, torch.zeros_like(out_norms)
                )
                out_share_np = share_t.detach().cpu().numpy().astype(np.float64)
                if self.chain_ids is not None:
                    out_idx = (
                        torch.nonzero(out_mask, as_tuple=False).squeeze(-1).detach().cpu().tolist()
                    )
                    out_chains = tuple(sorted({self.chain_ids[int(i)] for i in out_idx}))
                if enforce_scope_gate and float(np.max(out_share_np)) > float(
                    max_out_of_scope_grad_share
                ):
                    raise EpistemicTypeError(
                        f"Epistemic autodiff scope violation: {100.0 * float(np.max(out_share_np)):.2f}% of "
                        f"steering gradient norm acts on out-of-scope chains {list(out_chains)} "
                        f"(cap={100.0 * float(max_out_of_scope_grad_share):.2f}%). "
                        "Restrict custom losses to `guide.scope_mask` or pass `enforce_scope_gate=False` to inspect."
                    )

        # Per-batch gradient norm clipping for stable diffusion/SMC guidance
        scale = torch.clamp(float(max_grad_norm) / (g_norms + 1e-12), max=1.0)
        grad_clipped = grad_x * scale.view(-1, 1, 1)

        total_np = total.detach().cpu().numpy().astype(np.float64)
        terms_np = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in terms.items()}
        fk_np = -float(beta) * total_np
        g_norms_np = g_norms.detach().cpu().numpy().astype(np.float64)
        out_grad = grad_clipped.squeeze(0) if was_unbatched else grad_clipped
        batch_sz = int(total_np.shape[0])

        smc_cert: TheoremCertificate | None = None
        if len(fk_np) >= 2 and np.all(np.isfinite(fk_np)):
            smc_cert = certify_smc_steering(
                fk_np.tolist(),
                energies_for_annealing=total_np.tolist() if np.all(np.isfinite(total_np)) else None,
                target_beta=max(0.0, float(beta)),
            )

        scalar_total = float(total_np[0]) if batch_sz == 1 else float(np.mean(total_np))
        scalar_terms = {
            k: (float(v[0]) if batch_sz == 1 else float(np.mean(v))) for k, v in terms_np.items()
        }
        scalar_fk = float(fk_np[0]) if batch_sz == 1 else float(np.mean(fk_np))
        scalar_gnorm = float(g_norms_np[0]) if batch_sz == 1 else float(np.mean(g_norms_np))
        scalar_out_share = float(out_share_np[0]) if batch_sz == 1 else float(np.max(out_share_np))

        return SteeringStepReport(
            total_loss=scalar_total,
            term_losses=scalar_terms,
            fk_log_weight=scalar_fk,
            grad_norm=scalar_gnorm,
            coords_grad=out_grad.detach().to(in_device),
            batch_size=batch_sz,
            per_item_total_losses=total_np,
            per_item_term_losses=terms_np,
            per_item_fk_log_weights=fk_np,
            per_item_grad_norms=g_norms_np,
            per_item_out_of_scope_shares=out_share_np,
            smc_certificate=smc_cert,
            grad_norm_share_outside_scope=scalar_out_share,
            out_of_scope_chains=out_chains,
            gradient_epistemic_label=grad_label,
        )

    def steer_pose(
        self,
        pose: Pose,
        *,
        n_steps: int = 25,
        lr: float = 0.03,
        tether_weight: float = 0.5,
        max_grad_norm: float = 5.0,
        max_out_of_scope_grad_share: float = 0.01,
    ) -> SteeredPoseReport:
        """Apply differentiable physics steering steps directly to ``pose`` coordinates (co-moving H atoms)."""
        arr = pose.to_atom_array().copy()
        heavy_mask = ~np.isin(arr.element, ["H", "D"])
        h_mask = ~heavy_mask
        orig_heavy = np.asarray(arr.coord[heavy_mask], dtype=np.float64).copy()
        x0 = torch.tensor(orig_heavy, dtype=torch.float32, device=self.radii.device)
        x = x0.clone()

        first_step = self.step(
            x,
            max_grad_norm=max_grad_norm,
            max_out_of_scope_grad_share=max_out_of_scope_grad_share,
            enforce_scope_gate=True,
        )
        init_loss = float(first_step.total_loss)
        init_terms = {k: float(v) for k, v in first_step.term_losses.items()}
        max_out_share = float(first_step.grad_norm_share_outside_scope)

        cur_step = first_step
        for _ in range(int(n_steps)):
            tether_grad = 2.0 * float(tether_weight) * (x - x0)
            x = x - float(lr) * (cur_step.coords_grad + tether_grad)
            cur_step = self.step(
                x,
                max_grad_norm=max_grad_norm,
                max_out_of_scope_grad_share=max_out_of_scope_grad_share,
                enforce_scope_gate=True,
            )
            max_out_share = max(max_out_share, float(cur_step.grad_norm_share_outside_scope))

        final_loss = float(cur_step.total_loss)
        final_terms = {k: float(v) for k, v in cur_step.term_losses.items()}
        x_np = x.detach().cpu().numpy()
        heavy_delta = x_np - orig_heavy
        max_disp = float(np.max(np.linalg.norm(heavy_delta, axis=1))) if len(heavy_delta) else 0.0

        # Co-move each hydrogen atom by its nearest parent heavy atom's displacement so X-H bonds stay intact
        if np.any(h_mask) and len(orig_heavy) > 0:
            tree_orig = KDTree(orig_heavy)
            _, parent_idx = tree_orig.query(arr.coord[h_mask], k=1)
            arr.coord[h_mask] = arr.coord[h_mask] + heavy_delta[parent_idx]

        arr.coord[heavy_mask] = x_np
        steered = Pose.from_atom_array(
            arr, device=pose.device, no_opt_h=True, name=f"{pose.name}_steered"
        )
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={"n_steps": n_steps, "lr": lr, "tether_weight": tether_weight},
            device=str(pose.device),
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
            gradient_epistemic_label=cur_step.gradient_epistemic_label,
            max_out_of_scope_grad_share=max_out_share,
            provenance=prov,
        )


def certify_steering_gradient_precision(
    guide: PhysicsSteeringGuide,
    pose_or_coords: Pose | torch.Tensor,
    *,
    min_cosine_similarity: float = 0.999,
    max_relative_l2_diff: float = 1e-2,
) -> GradientPrecisionReport:
    """MS-17 precision gate: compare float32 vs float64 steering gradients to certify descent direction.

    Prevents float32 round-off from silently flipping steering steps or rankings by auditing cosine
    alignment, component sign agreement, and relative L2 discrepancy against float64, paired with
    a Lean-4 ``PrecisionDrift.lean`` unit-roundoff certificate.
    """
    coords = (
        guide.heavy_coords(pose_or_coords) if isinstance(pose_or_coords, Pose) else pose_or_coords
    )
    x_in, _ = _ensure_batched(coords)
    n_expected = guide.n_heavy_atoms
    if x_in.shape[1] != n_expected:
        raise ValueError(
            f"certify_steering_gradient_precision expects {n_expected} heavy atoms, got {x_in.shape[1]}."
        )

    x32 = x_in[:1].detach().to(guide.radii.device, dtype=torch.float32).requires_grad_(True)
    l32, _, _ = guide._compute_terms(x32)
    (g32_t,) = torch.autograd.grad(l32.sum(), x32)

    x64 = x_in[:1].detach().to(guide.radii.device, dtype=torch.float64).requires_grad_(True)
    l64, _, _ = guide._compute_terms(x64)
    (g64_t,) = torch.autograd.grad(l64.sum(), x64)

    g32 = g32_t.detach().cpu().numpy().astype(np.float64).ravel()
    g64 = g64_t.detach().cpu().numpy().astype(np.float64).ravel()
    n32 = float(np.linalg.norm(g32))
    n64 = float(np.linalg.norm(g64))
    diff = g32 - g64
    max_diff = float(np.max(np.abs(diff))) if diff.size else 0.0
    rel_l2 = float(np.linalg.norm(diff) / max(n64, 1e-12)) if n64 > 1e-12 else max_diff

    if n32 <= 1e-12 and n64 <= 1e-12:
        cos_sim = 1.0
        sign_agree = 1.0
    else:
        cos_sim = float(np.dot(g32, g64) / max(n32 * n64, 1e-18))
        active = np.abs(g64) > 1e-8
        sign_agree = (
            float(np.mean(np.sign(g32[active]) == np.sign(g64[active]))) if np.any(active) else 1.0
        )

    loss32 = float(l32.detach().cpu().item())
    loss64 = float(l64.detach().cpu().item())

    # Batch-row determinism check across 4 identical stacked copies (catches BLAS/SIMD batch drift)
    with torch.no_grad():
        x_b4 = x32.detach().repeat(4, 1, 1)
        l_b4, _, _ = guide._compute_terms(x_b4)
        l_b4_np = l_b4.detach().cpu().numpy().astype(np.float64)
        batch_spread = float(np.max(l_b4_np) - np.min(l_b4_np)) if l_b4_np.size else 0.0
        batch_det = batch_spread <= 1e-6 * max(1.0, abs(loss32))

    p_cert = certify_precision_drift(
        unit_roundoff=2.0**-24,
        n_ops=max(64, n_expected),
        max_tolerable_drift=max(1e-3, float(max_relative_l2_diff)),
    )
    ok = (
        cos_sim >= float(min_cosine_similarity)
        and rel_l2 <= float(max_relative_l2_diff)
        and batch_det
    )
    verdict: Literal["certified_descent", "indeterminate_at_this_precision"] = (
        "certified_descent" if ok else "indeterminate_at_this_precision"
    )
    summary = (
        f"Steering gradient precision [{verdict}]: f32-vs-f64 cos={cos_sim:.6f}, "
        f"rel_L2={rel_l2:.3e}, max_diff={max_diff:.3e}, sign_agree={100.0 * sign_agree:.2f}%, "
        f"batch4_spread={batch_spread:.3e} (N={n_expected} heavy atoms)."
    )
    return GradientPrecisionReport(
        verdict=verdict,
        cosine_similarity=cos_sim,
        sign_agreement_fraction=sign_agree,
        max_abs_grad_diff=max_diff,
        relative_l2_grad_diff=rel_l2,
        loss_f32=loss32,
        loss_f64=loss64,
        loss_abs_diff=abs(loss32 - loss64),
        n_atoms=n_expected,
        precision_certificate=p_cert,
        summary=summary,
        batch_row_max_loss_spread=batch_spread,
        batch_row_deterministic=batch_det,
    )
