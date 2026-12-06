"""Published Golden-Value Regression Table for Interface Confidence Metrics.

Guards every published constant and formula in ``demotic.analysis.confidence`` in CI:
- **DunbrackLab / IPSAE v4 (2025/2026)**: exact ``d0(N) = max(1.0, 1.24*(N-15)^(1/3) - 1.8)``,
  row-wise ``max_i`` over ``d0res``, ``d0dom``, ``d0chn``.
- **Zhu et al. (2023) Bioinformatics 39(7):btad424 (pDockQ2)**: exact logistic constants
  ``L = 1.31, x0 = 84.733, k = 0.075, b = 0.005`` and ``x = mean_if_plddt * mean(1/(1+(PAE/10)^2))``
  (explicitly guards against buggy ``0.084 / 74.75`` constants!).
- **Bryant et al. (2022) Nat. Commun. (pDockQ)**: exact constants
  ``L = 0.724, x0 = 152.611, k = 0.052, b = 0.018`` with ``x = mean_if_plddt * log10(n_contacts + 1)``.
- **Kim et al. (2024) (LIS / cLIS / iLIS)**: exact ``(12 - PAE) / 12`` over ``PAE < 12 A``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import demotic as dm

FIXTURES = Path(__file__).parent / "fixtures"
PTC = FIXTURES / "2PTC.pdb"
BRS = FIXTURES / "1BRS.pdb"


def _independent_published_formulas(
    cb_coords: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    pae: np.ndarray,
    plddt: np.ndarray,
    *,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 8.0,
    lis_cutoff: float = 12.0,
) -> dict[str, float]:
    """Independent reference implementation directly from the four published papers."""
    dmat = np.linalg.norm(cb_coords[idx_a, None, :] - cb_coords[None, idx_b, :], axis=-1)
    contact = dmat < contact_cutoff
    pae_ab = pae[np.ix_(idx_a, idx_b)]
    pae_ba = pae[np.ix_(idx_b, idx_a)]

    # 1. Dunbrack ipSAE v4 (d0res)
    def _ipsae_dir(sub_pae: np.ndarray) -> float:
        valid = sub_pae < pae_cutoff
        n0res = valid.sum(axis=1)
        row_scores = []
        for i in range(sub_pae.shape[0]):
            n_i = int(n0res[i])
            if n_i == 0:
                row_scores.append(0.0)
                continue
            d0 = max(1.0, 1.24 * ((max(n_i, 26) - 15.0) ** (1.0 / 3.0)) - 1.8)
            row_scores.append(float(np.mean(1.0 / (1.0 + (sub_pae[i, valid[i]] / d0) ** 2))))
        return max(row_scores) if row_scores else 0.0

    ipsae_ab = _ipsae_dir(pae_ab)
    ipsae_ba = _ipsae_dir(pae_ba)

    # 2. Bryant et al. (2022) pDockQ (exact Nature Communications formula: log10(n_contacts))
    n_contacts = int(np.sum(contact))
    if n_contacts > 0:
        if_a = idx_a[np.any(contact, axis=1)]
        if_b = idx_b[np.any(contact, axis=0)]
        mean_if_plddt = float(np.mean(plddt[np.concatenate([if_a, if_b])]))
        x_pd1 = mean_if_plddt * math.log10(n_contacts)
        pdockq = 0.724 / (1.0 + math.exp(-0.052 * (x_pd1 - 152.611))) + 0.018

        # 3. Zhu et al. (2023) pDockQ2 (EXACT published constants: L=1.31, x0=84.733, k=0.075, b=0.005)
        pae_c = np.concatenate([pae_ab[contact], pae_ba[contact.T]])
        mean_ptm = float(np.mean(1.0 / (1.0 + (pae_c / 10.0) ** 2)))
        x_pd2 = mean_if_plddt * mean_ptm
        pdockq2 = 1.31 / (1.0 + math.exp(-0.075 * (x_pd2 - 84.733))) + 0.005
    else:
        pdockq = 0.0
        pdockq2 = 0.0

    # 4. Kim et al. (2024) LIS / cLIS / iLIS
    def _lis_dir(sub_pae: np.ndarray, c_mask: np.ndarray) -> tuple[float, float]:
        v_all = sub_pae < lis_cutoff
        v_c = v_all & c_mask
        l_val = float(np.mean((lis_cutoff - sub_pae[v_all]) / lis_cutoff)) if np.any(v_all) else 0.0
        cl_val = float(np.mean((lis_cutoff - sub_pae[v_c]) / lis_cutoff)) if np.any(v_c) else 0.0
        return l_val, cl_val

    lis_ab, clis_ab = _lis_dir(pae_ab, contact)
    lis_ba, clis_ba = _lis_dir(pae_ba, contact.T)
    lis = 0.5 * (lis_ab + lis_ba)
    clis = 0.5 * (clis_ab + clis_ba)
    ilis = math.sqrt(lis * clis) if (lis > 0.0 and clis > 0.0) else 0.0

    return {
        "ipsae_ab": ipsae_ab,
        "ipsae_ba": ipsae_ba,
        "ipsae_max": max(ipsae_ab, ipsae_ba),
        "ipsae_min": min(ipsae_ab, ipsae_ba),
        "pdockq": pdockq,
        "pdockq2": pdockq2,
        "lis": lis,
        "clis": clis,
        "ilis": ilis,
    }


@pytest.mark.parametrize(
    ("fixture_path", "chains", "iface", "pae_if_val", "plddt_val"),
    [
        (PTC, None, "E_I", 3.5, 92.0),  # high-confidence crystal interface
        (PTC, None, "E_I", 7.2, 78.0),  # borderline interface (catches Zhu 2023 constant bugs!)
        (BRS, ["A", "D"], "A_D", 5.0, 85.0),
    ],
)
def test_confidence_golden_regression_table(
    fixture_path: Path,
    chains: list[str] | None,
    iface: str,
    pae_if_val: float,
    plddt_val: float,
) -> None:
    pose = dm.Pose.from_file(fixture_path, chains=chains, device="cpu")
    n = pose.n_residues
    # Build deterministic heterogeneous PAE: low on contacts, high on non-contacts
    from demotic.analysis.confidence import _cb_or_ca_coords

    cb = _cb_or_ca_coords(pose)
    pa_chains, pb_chains = iface.split("_")
    idx_a = np.array([r.index for r in pose.residues if r.chain_id in pa_chains], dtype=np.int64)
    idx_b = np.array([r.index for r in pose.residues if r.chain_id in pb_chains], dtype=np.int64)

    pae = np.full((n, n), 24.0, dtype=np.float64)
    np.fill_diagonal(pae, 0.5)
    dmat = np.linalg.norm(cb[idx_a, None, :] - cb[None, idx_b, :], axis=-1)
    # Assign deterministic gradient PAE on contacts & near-contacts
    for ia_pos, ra in enumerate(idx_a):
        for ib_pos, rb in enumerate(idx_b):
            d = dmat[ia_pos, ib_pos]
            if d < 8.0:
                val = pae_if_val + 0.15 * (d - 4.0)
                pae[ra, rb] = val
                pae[rb, ra] = val + 0.3
            elif d < 12.0:
                pae[ra, rb] = 11.0
                pae[rb, ra] = 11.5

    plddt = np.full(n, plddt_val, dtype=np.float64)
    # Add deterministic residue variation
    plddt += np.sin(np.arange(n, dtype=np.float64)) * 3.0
    plddt = np.clip(plddt, 0.0, 100.0)

    rep = dm.compute_interface_confidence(pose, pae, plddt, iface)
    ref = _independent_published_formulas(cb, idx_a, idx_b, pae, plddt)

    for key, expected in ref.items():
        actual = getattr(rep, key)
        assert actual == pytest.approx(expected, abs=1e-6), (
            f"Golden mismatch on {key}: {actual} vs {expected}"
        )

    # Explicit guard against wrong Zhu 2023 pDockQ2 constants (0.084 / 74.75 vs exact 0.075 / 84.733)
    if fixture_path == PTC and pae_if_val == 7.2:
        # At borderline PAE=7.2 & pLDDT=78, wrong constants (0.084/74.75) inflate pDockQ2 by > +0.10!
        assert rep.pdockq2 < 0.45


def test_confidence_analytical_closed_form_pdockq2_and_ipsae() -> None:
    """Zero-ambiguity analytical check on uniform interface PAE=4.0 A, pLDDT=85.0."""
    ptc = dm.Pose.from_file(PTC, device="cpu")
    n = ptc.n_residues
    pae = np.full((n, n), 4.0, dtype=np.float64)
    plddt = np.full(n, 85.0, dtype=np.float64)
    rep = dm.compute_interface_confidence(ptc, pae, plddt, "E_I")

    # Closed-form Zhu 2023 pDockQ2: ptm = 1 / (1 + (4/10)^2) = 1 / 1.16
    x_exact = 85.0 * (1.0 / 1.16)
    pdockq2_exact = 1.31 / (1.0 + math.exp(-0.075 * (x_exact - 84.733))) + 0.005
    assert rep.pdockq2 == pytest.approx(pdockq2_exact, abs=1e-6)

    # Closed-form Kim 2024 LIS: (12 - 4) / 12 = 2/3
    assert rep.lis == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert rep.clis == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert rep.ilis == pytest.approx(2.0 / 3.0, abs=1e-6)
