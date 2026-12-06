"""Structure-prediction interface confidence suite: exact ipSAE (Dunbrack 2025/2026 v4), pDockQ, pDockQ2, and LIS.

Bridges generative / structure-prediction outputs (Boltz-2, AlphaFold3, AlphaFold-Multimer,
Chai-1) directly with Demotic's physics-based scoring and relaxation workflows.

References
----------
- Dunbrack, R. L. (2025/2026). *ipSAE v4: What's wrong with AlphaFold's ipTM score and how to fix it.*
- Bryant, P., Pozzati, G., & Elofsson, A. (2022). *pDockQ*, Nature Communications.
- Zhu, W. et al. (2023). *pDockQ2*, Bioinformatics 39(7):btad424.
- Kim, A.-R. et al. (2024). *Local Interaction Score (LIS / cLIS / iLIS)*.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from demotic.analysis.interface import _parse_interface_spec
from demotic.core.adapters import PredictedComplex
from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.selectors.selectors import ChainSelector

ConfidenceRegime = Literal[
    "reliable",
    "d0_floor_biased",
    "asymmetric_length_biased",
    "sparse_interface",
]


def classify_confidence_regime(
    n_iface_a: int,
    n_iface_b: int,
    d0_ab: float,
    d0_ba: float,
    ipsae_ab: float,
    ipsae_ba: float,
    *,
    nucleic_acid: bool = False,
) -> tuple[ConfidenceRegime, bool, str]:
    """Diagnose whether ipSAE is in a reliable, d0-floor-saturated, length-asymmetric, or sparse regime.

    Exposes the hidden length-scaling behavior of Dunbrack's ``d0(n0res)`` normalization so
    callers never silently compare a d0-floor-compressed peptide interface against a large
    globular interface on the same raw numeric scale.
    """
    d0_floor = 2.0 if nucleic_acid else 1.0
    d0_floor_hit = (d0_ab <= d0_floor + 1e-6) or (d0_ba <= d0_floor + 1e-6)
    n_tot = int(n_iface_a + n_iface_b)
    asym = abs(float(ipsae_ab) - float(ipsae_ba))

    if n_tot < 8 or min(n_iface_a, n_iface_b) < 3:
        return (
            "sparse_interface",
            d0_floor_hit,
            f"Very sparse physical interface ({n_iface_a}+{n_iface_b} residues): confidence metrics "
            "are dominated by a handful of contacts and should not be trusted alone.",
        )
    if d0_floor_hit:
        return (
            "d0_floor_biased",
            True,
            f"ipSAE hit the d0={d0_floor:.1f} A floor (d0_ab={d0_ab:.2f} A, d0_ba={d0_ba:.2f} A; "
            f"n_iface={n_iface_a}+{n_iface_b}). Small/peptide interfaces are systematically "
            "compressed relative to larger interfaces; use target-calibrated Z-scores rather than "
            "fixed global ipSAE cutoffs.",
        )
    if asym > 0.15:
        return (
            "asymmetric_length_biased",
            False,
            f"Strong directional ipSAE asymmetry (|ab - ba| = {asym:.3f}; ab={ipsae_ab:.3f}, "
            f"ba={ipsae_ba:.3f}, d0_ab={d0_ab:.2f} A, d0_ba={d0_ba:.2f} A) caused by unequal "
            "partner sizes or disordered tails. Inspect ipsae_min, ipsae_max, and d0dom separately.",
        )
    return (
        "reliable",
        False,
        f"Well-populated interface ({n_iface_a}+{n_iface_b} residues, d0_ab={d0_ab:.2f} A, "
        f"d0_ba={d0_ba:.2f} A, asymmetry={asym:.3f}) in the unbiased ipSAE operating regime.",
    )


def _calc_d0(length: float, *, nucleic_acid: bool = False) -> float:
    min_val = 2.0 if nucleic_acid else 1.0
    d0 = 1.24 * ((length - 15.0) ** (1.0 / 3.0)) - 1.8 if length > 27.0 else 1.0
    return max(min_val, d0)


def _calc_d0_array(lengths: np.ndarray, *, nucleic_acid: bool = False) -> np.ndarray:
    arr = np.asarray(lengths, dtype=np.float64)
    min_val = 2.0 if nucleic_acid else 1.0
    safe = np.maximum(arr, 27.0)
    d0 = np.where(arr > 27.0, 1.24 * np.cbrt(safe - 15.0) - 1.8, 1.0)
    return np.maximum(min_val, d0)


def _ptm_kernel(pae: np.ndarray, d0: float | np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (pae / d0) ** 2)


def _cb_or_ca_coords(pose: Pose) -> np.ndarray:
    """Return representative per-residue CB (or CA for GLY / fallback) coordinates of shape ``(n_res, 3)``."""
    arr = pose.to_atom_array()
    residues = pose.residues
    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}

    cb_coords: dict[int, np.ndarray] = {}
    ca_coords: dict[int, np.ndarray] = {}
    any_coords: dict[int, np.ndarray] = {}

    for ch, rnum, ic, aname, xyz in zip(
        arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, arr.coord, strict=True
    ):
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is None:
            continue
        an = str(aname).strip().upper()
        if an == "CB":
            cb_coords[idx] = xyz.astype(np.float64)
        elif an == "CA":
            ca_coords[idx] = xyz.astype(np.float64)
        elif idx not in any_coords:
            any_coords[idx] = xyz.astype(np.float64)

    out = np.zeros((len(residues), 3), dtype=np.float64)
    for i in range(len(residues)):
        if i in cb_coords:
            out[i] = cb_coords[i]
        elif i in ca_coords:
            out[i] = ca_coords[i]
        elif i in any_coords:
            out[i] = any_coords[i]
    return out


@dataclass(frozen=True)
class ConfidenceReport:
    """Full interface confidence report from PAE + pLDDT + 3D complex coordinates."""

    partner_a: tuple[str, ...]
    partner_b: tuple[str, ...]
    # Exact DunbrackLab/IPSAE v4 primary metric (d0res)
    ipsae_max: float
    ipsae_min: float
    ipsae_ab: float
    ipsae_ba: float
    # Auxiliary ipSAE variants (d0dom & d0chn) + PAE-derived ipTM
    ipsae_d0dom_max: float
    ipsae_d0dom_min: float
    ipsae_d0chn_max: float
    ipsae_d0chn_min: float
    iptm_pae_max: float
    iptm_pae_min: float
    # Bryant 2022 pDockQ & Zhu 2023 pDockQ2 (None when pLDDT is not provided — never fabricated!)
    pdockq: float | None
    pdockq2: float | None
    # Kim 2024 Local Interaction Score (LIS, contact-filtered cLIS, geometric mean iLIS)
    lis: float
    clis: float
    ilis: float
    # Summary interface confidence statistics
    mean_interface_pae: float
    min_interface_pae: float
    mean_interface_plddt: float | None
    n_interface_contacts: int
    pae_cutoff: float
    contact_cutoff: float
    plddt_provided: bool = True
    # Length-aware ipSAE regime diagnostics (exposes d0 floor & partner-length bias)
    n_interface_residues_a: int = 0
    n_interface_residues_b: int = 0
    n_interface_residues: int = 0
    d0_ab_used: float = 1.0
    d0_ba_used: float = 1.0
    d0_floor_hit: bool = False
    asymmetry_gap: float = 0.0
    regime: ConfidenceRegime = "reliable"
    regime_explanation: str = ""
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("interface_confidence_suite")
    )
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "partner_a": list(self.partner_a),
            "partner_b": list(self.partner_b),
            "ipsae_max": self.ipsae_max,
            "ipsae_min": self.ipsae_min,
            "ipsae_ab": self.ipsae_ab,
            "ipsae_ba": self.ipsae_ba,
            "ipsae_d0dom_max": self.ipsae_d0dom_max,
            "ipsae_d0dom_min": self.ipsae_d0dom_min,
            "ipsae_d0chn_max": self.ipsae_d0chn_max,
            "ipsae_d0chn_min": self.ipsae_d0chn_min,
            "iptm_pae_max": self.iptm_pae_max,
            "iptm_pae_min": self.iptm_pae_min,
            "pdockq": self.pdockq,
            "pdockq2": self.pdockq2,
            "lis": self.lis,
            "clis": self.clis,
            "ilis": self.ilis,
            "mean_interface_pae": self.mean_interface_pae,
            "min_interface_pae": self.min_interface_pae,
            "mean_interface_plddt": self.mean_interface_plddt,
            "plddt_provided": self.plddt_provided,
            "n_interface_contacts": self.n_interface_contacts,
            "n_interface_residues_a": self.n_interface_residues_a,
            "n_interface_residues_b": self.n_interface_residues_b,
            "n_interface_residues": self.n_interface_residues,
            "d0_ab_used": round(self.d0_ab_used, 4),
            "d0_ba_used": round(self.d0_ba_used, 4),
            "d0_floor_hit": self.d0_floor_hit,
            "asymmetry_gap": round(self.asymmetry_gap, 4),
            "regime": self.regime,
            "regime_explanation": self.regime_explanation,
            "pae_cutoff": self.pae_cutoff,
            "contact_cutoff": self.contact_cutoff,
            "method_provenance": self.method_provenance.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def compute_interface_confidence(
    pose: Pose | PredictedComplex,
    pae: np.ndarray | None = None,
    plddt: np.ndarray | None = None,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    *,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 8.0,
    lis_pae_cutoff: float = 12.0,
    nucleic_acid: bool = False,
) -> ConfidenceReport:
    """Compute exact Dunbrack ipSAE v4, pDockQ, pDockQ2, and LIS/cLIS/iLIS.

    Accepts either ``(pose, pae, plddt, interface)`` OR directly a ``PredictedComplex``
    (from ``Pose.from_boltz`` / ``Pose.from_alphafold``):
    ``compute_interface_confidence(predicted_complex, interface='E_I')``.
    """
    if isinstance(pose, PredictedComplex):
        if pae is None:
            pae = pose.pae
        if plddt is None:
            plddt = pose.plddt
        actual_pose = pose.pose
    else:
        actual_pose = pose

    if interface is None:
        raise ValueError("interface must be provided (e.g. 'E_I' or (['E'], ['I'])).")
    if pae is None:
        raise ValueError(
            "PAE matrix is required (pass `pae` or a PredictedComplex containing PAE)."
        )

    n_res = actual_pose.n_residues
    pae_mat = np.asarray(pae, dtype=np.float64)
    if pae_mat.shape != (n_res, n_res):
        raise ValueError(
            f"PAE matrix shape {pae_mat.shape} does not match Pose n_residues={n_res}."
        )
    if not np.all(np.isfinite(pae_mat)):
        raise ValueError("PAE array must contain only finite values.")

    plddt_provided = plddt is not None
    plddt_arr: np.ndarray | None = None
    if plddt is not None:
        plddt_arr = np.asarray(plddt, dtype=np.float64)
        if plddt_arr.shape != (n_res,):
            raise ValueError(
                f"pLDDT shape {plddt_arr.shape} does not match Pose n_residues={n_res}."
            )
        if not np.all(np.isfinite(plddt_arr)):
            raise ValueError("pLDDT array must contain only finite values.")
        # Auto-normalize [0, 1] pLDDT (Boltz-2) -> [0, 100]
        if plddt_arr.size > 0 and float(np.max(plddt_arr)) <= 1.0:
            plddt_arr = plddt_arr * 100.0

    pa, pb = _parse_interface_spec(actual_pose, interface)
    mask_a = ChainSelector(pa).apply(actual_pose)
    mask_b = ChainSelector(pb).apply(actual_pose)
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)

    cb = _cb_or_ca_coords(actual_pose)
    dist_ab = np.linalg.norm(cb[idx_a, None, :] - cb[None, idx_b, :], axis=-1)  # (na, nb)
    pae_ab = pae_mat[np.ix_(idx_a, idx_b)]  # (na, nb)
    pae_ba = pae_mat[np.ix_(idx_b, idx_a)]  # (nb, na)

    def _directional_ipsae(sub_pae: np.ndarray) -> tuple[float, float, float, float, float]:
        """Return (ipsae_d0res, ipsae_d0dom, ipsae_d0chn, iptm_d0chn, d0_at_best_row)."""
        na, nb = sub_pae.shape
        n0_chn = float(na + nb)
        d0_chn = _calc_d0(n0_chn, nucleic_acid=nucleic_acid)
        ptm_chn = _ptm_kernel(sub_pae, d0_chn)

        # Standard PAE-derived ipTM (no PAE cutoff)
        iptm_val = float(np.max(ptm_chn.mean(axis=1))) if nb > 0 else 0.0

        valid = sub_pae < pae_cutoff
        d0_floor = 2.0 if nucleic_acid else 1.0
        if not np.any(valid):
            return 0.0, 0.0, 0.0, iptm_val, d0_floor

        # ipsae_d0chn
        row_counts = valid.sum(axis=1)
        has_valid = row_counts > 0
        ipsae_chn_byres = np.zeros(na, dtype=np.float64)
        ipsae_chn_byres[has_valid] = (ptm_chn * valid).sum(axis=1)[has_valid] / row_counts[
            has_valid
        ]
        ipsae_chn = float(np.max(ipsae_chn_byres))

        # ipsae_d0dom: unique residues on both sides having at least one pair < pae_cutoff
        n0_dom = float(int(has_valid.sum()) + int(np.any(valid, axis=0).sum()))
        d0_dom = _calc_d0(n0_dom, nucleic_acid=nucleic_acid)
        ptm_dom = _ptm_kernel(sub_pae, d0_dom)
        ipsae_dom_byres = np.zeros(na, dtype=np.float64)
        ipsae_dom_byres[has_valid] = (ptm_dom * valid).sum(axis=1)[has_valid] / row_counts[
            has_valid
        ]
        ipsae_dom = float(np.max(ipsae_dom_byres))

        # ipsae_d0res (Dunbrack primary ipSAE): per-residue d0 from row_counts[i]
        d0_res = _calc_d0_array(row_counts, nucleic_acid=nucleic_acid)
        ptm_res = _ptm_kernel(sub_pae, d0_res[:, None])
        ipsae_res_byres = np.zeros(na, dtype=np.float64)
        ipsae_res_byres[has_valid] = (ptm_res * valid).sum(axis=1)[has_valid] / row_counts[
            has_valid
        ]
        best_row = int(np.argmax(ipsae_res_byres))
        ipsae_res = float(ipsae_res_byres[best_row])
        d0_best = float(d0_res[best_row])

        return ipsae_res, ipsae_dom, ipsae_chn, iptm_val, d0_best

    res_ab, dom_ab, chn_ab, iptm_ab, d0_ab = _directional_ipsae(pae_ab)
    res_ba, dom_ba, chn_ba, iptm_ba, d0_ba = _directional_ipsae(pae_ba)

    # Physical contact mask (CB-CB <= contact_cutoff = 8.0 A) for pDockQ, pDockQ2, cLIS
    contact_mask = dist_ab <= contact_cutoff
    n_contacts = int(contact_mask.sum())
    n_if_a = int(np.any(contact_mask, axis=1).sum())
    n_if_b = int(np.any(contact_mask, axis=0).sum())
    regime, d0_floor_hit, regime_expl = classify_confidence_regime(
        n_if_a, n_if_b, d0_ab, d0_ba, res_ab, res_ba, nucleic_acid=nucleic_acid
    )

    mean_if_plddt: float | None
    pdockq: float | None
    pdockq2: float | None
    if n_contacts > 0:
        a_if = idx_a[np.any(contact_mask, axis=1)]
        b_if = idx_b[np.any(contact_mask, axis=0)]
        iface_res_indices = np.concatenate([a_if, b_if])
        if plddt_arr is not None:
            mean_if_plddt = float(plddt_arr[iface_res_indices].mean())

            # pDockQ (Bryant et al. 2022, Nature Communications correction)
            x_pdockq = mean_if_plddt * math.log10(n_contacts)
            pdockq = float(0.724 / (1.0 + math.exp(-0.052 * (x_pdockq - 152.611))) + 0.018)

            # pDockQ2 (Zhu et al. 2023): symmetric average of A->B and B->A contact pTM
            ptm_contact_ab = float(_ptm_kernel(pae_ab[contact_mask], 10.0).mean())
            ptm_contact_ba = float(_ptm_kernel(pae_ba[contact_mask.T], 10.0).mean())
            mean_contact_ptm = 0.5 * (ptm_contact_ab + ptm_contact_ba)
            x_pdockq2 = mean_if_plddt * mean_contact_ptm
            pdockq2 = float(1.31 / (1.0 + math.exp(-0.075 * (x_pdockq2 - 84.733))) + 0.005)
        else:
            # Never fabricate synthetic pLDDT=90.0; pDockQ/pDockQ2 require observed pLDDT
            mean_if_plddt = None
            pdockq = None
            pdockq2 = None

        if_pae_vals = np.concatenate([pae_ab[contact_mask], pae_ba[contact_mask.T]])
        mean_if_pae = float(if_pae_vals.mean())
        min_if_pae = float(if_pae_vals.min())
    else:
        mean_if_plddt = 0.0 if plddt_arr is not None else None
        pdockq = 0.0 if plddt_arr is not None else None
        pdockq2 = 0.0 if plddt_arr is not None else None
        mean_if_pae = float(np.mean([pae_ab.mean(), pae_ba.mean()]))
        min_if_pae = float(min(pae_ab.min(), pae_ba.min()))

    # LIS, cLIS, iLIS (Kim et al. 2024)
    def _lis_from_mask(sub_pae: np.ndarray, extra_mask: np.ndarray | None = None) -> float:
        m = sub_pae < lis_pae_cutoff
        if extra_mask is not None:
            m = m & extra_mask
        if not np.any(m):
            return 0.0
        return float(((lis_pae_cutoff - sub_pae[m]) / lis_pae_cutoff).mean())

    lis = 0.5 * (_lis_from_mask(pae_ab) + _lis_from_mask(pae_ba))
    clis = 0.5 * (_lis_from_mask(pae_ab, contact_mask) + _lis_from_mask(pae_ba, contact_mask.T))
    ilis = float(math.sqrt(max(0.0, lis * clis)))

    return ConfidenceReport(
        partner_a=pa,
        partner_b=pb,
        ipsae_max=max(res_ab, res_ba),
        ipsae_min=min(res_ab, res_ba),
        ipsae_ab=res_ab,
        ipsae_ba=res_ba,
        ipsae_d0dom_max=max(dom_ab, dom_ba),
        ipsae_d0dom_min=min(dom_ab, dom_ba),
        ipsae_d0chn_max=max(chn_ab, chn_ba),
        ipsae_d0chn_min=min(chn_ab, chn_ba),
        iptm_pae_max=max(iptm_ab, iptm_ba),
        iptm_pae_min=min(iptm_ab, iptm_ba),
        pdockq=pdockq,
        pdockq2=pdockq2,
        lis=lis,
        clis=clis,
        ilis=ilis,
        mean_interface_pae=mean_if_pae,
        min_interface_pae=min_if_pae,
        mean_interface_plddt=mean_if_plddt,
        plddt_provided=plddt_provided,
        n_interface_contacts=n_contacts,
        pae_cutoff=float(pae_cutoff),
        contact_cutoff=float(contact_cutoff),
        n_interface_residues_a=n_if_a,
        n_interface_residues_b=n_if_b,
        n_interface_residues=n_if_a + n_if_b,
        d0_ab_used=d0_ab,
        d0_ba_used=d0_ba,
        d0_floor_hit=d0_floor_hit,
        asymmetry_gap=abs(res_ab - res_ba),
        regime=regime,
        regime_explanation=regime_expl,
        provenance=capture_provenance(
            pose=actual_pose,
            parameters={
                "interface": f"{''.join(pa)}_{''.join(pb)}",
                "pae_cutoff": pae_cutoff,
                "contact_cutoff": contact_cutoff,
                "nucleic_acid": nucleic_acid,
            },
        ),
    )


def load_confidence_arrays(
    pae_path: str | Path,
    *,
    plddt_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load PAE (and optional pLDDT) arrays from Boltz-2 ``.npz``, AF3 ``.json``, or AF2 ``.json``."""
    p = Path(pae_path)
    if not p.is_file():
        raise FileNotFoundError(f"Confidence file not found: {p}")

    pae: np.ndarray
    plddt: np.ndarray | None = None

    if p.suffix.lower() == ".npz":
        data = np.load(p, allow_pickle=False)
        if "pae" in data:
            pae = np.asarray(data["pae"], dtype=np.float64)
        elif "predicted_aligned_error" in data:
            pae = np.asarray(data["predicted_aligned_error"], dtype=np.float64)
        else:
            raise KeyError(f"No 'pae' key in {p}; found keys {list(data.keys())}.")
        if "plddt" in data:
            plddt = np.asarray(data["plddt"], dtype=np.float64)
    elif p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "pae" in data:
            pae = np.asarray(data["pae"], dtype=np.float64)
        elif "predicted_aligned_error" in data:
            pae = np.asarray(data["predicted_aligned_error"], dtype=np.float64)
        else:
            raise KeyError(f"No 'pae' or 'predicted_aligned_error' key in {p}.")
        if "plddt" in data:
            plddt = np.asarray(data["plddt"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported confidence format {p.suffix!r}; expected .npz or .json.")

    if plddt_path is not None:
        pp = Path(plddt_path)
        if not pp.is_file():
            raise FileNotFoundError(f"pLDDT file not found: {pp}")
        if pp.suffix.lower() == ".npz":
            pdata = np.load(pp, allow_pickle=False)
            plddt = np.asarray(pdata["plddt"], dtype=np.float64)
        else:
            with pp.open("r", encoding="utf-8") as fh:
                pdata = json.load(fh)
            plddt = np.asarray(pdata["plddt"], dtype=np.float64)

    return pae, plddt


def compute_interface_confidence_batch(
    items: Sequence[PredictedComplex | tuple[Pose, np.ndarray, np.ndarray | None]],
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    max_workers: int | None = None,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 8.0,
    lis_pae_cutoff: float = 12.0,
    nucleic_acid: bool = False,
) -> list[ConfidenceReport]:
    """Compute exact interface confidence reports across a batch of complexes with optional thread parallelism.

    Accepts a sequence of ``PredictedComplex`` instances or ``(pose, pae, plddt)`` tuples (where
    ``plddt`` may be ``None``). NumPy/SciPy operations release the GIL, giving near-linear multi-core
    speedup across large structure-prediction ensembles with zero pickling overhead and outputs
    bit-identical to sequential ``compute_interface_confidence`` calls.

    Parameters
    ----------
    items : Sequence[PredictedComplex | tuple[Pose, np.ndarray, np.ndarray | None]]
        Complexes to score in order.
    interface : str | tuple[Sequence[str], Sequence[str]]
        Interface split specification, e.g. ``"A_B"`` or ``(["A"], ["B"])``.
    max_workers : int | None
        Maximum worker threads. Defaults to ``min(4, cpu_count, len(items))`` to avoid oversubscribing
        shared hosts; pass ``1`` for strictly sequential execution.
    """
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1 or None; got {max_workers}.")
    if not items:
        return []

    def _eval_one(
        idx_and_item: tuple[int, PredictedComplex | tuple[Pose, np.ndarray, np.ndarray | None]],
    ) -> ConfidenceReport:
        idx, item = idx_and_item
        if isinstance(item, PredictedComplex):
            return compute_interface_confidence(
                item,
                interface=interface,
                pae_cutoff=pae_cutoff,
                contact_cutoff=contact_cutoff,
                lis_pae_cutoff=lis_pae_cutoff,
                nucleic_acid=nucleic_acid,
            )
        if isinstance(item, tuple) and len(item) == 3:
            pose_obj, pae_arr, plddt_arr = item
            if not isinstance(pose_obj, Pose):
                raise TypeError(
                    f"items[{idx}][0] must be a Pose when passing a 3-tuple; got {type(pose_obj).__name__}."
                )
            return compute_interface_confidence(
                pose_obj,
                pae_arr,
                plddt_arr,
                interface=interface,
                pae_cutoff=pae_cutoff,
                contact_cutoff=contact_cutoff,
                lis_pae_cutoff=lis_pae_cutoff,
                nucleic_acid=nucleic_acid,
            )
        raise TypeError(
            f"items[{idx}] must be PredictedComplex or (Pose, pae, plddt) 3-tuple; got {type(item).__name__}."
        )

    n_items = len(items)
    if max_workers is None:
        workers = min(4, max(1, os.cpu_count() or 1), n_items)
    else:
        workers = min(int(max_workers), n_items)

    indexed = list(enumerate(items))
    if workers <= 1 or n_items <= 1:
        return [_eval_one(pair) for pair in indexed]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_eval_one, indexed))
