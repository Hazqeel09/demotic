#!/usr/bin/env python3
"""Reproducible Demotic v0.17.1 Vectorization & Hot-Path Speedup Benchmark.

Measures REAL live before/after wall-clock timings on experimental crystal structures (`2PTC.pdb`,
`1BRS.pdb`) and genome-wide perturbation decoding (`PerGeneBMARKHSDecoder`), comparing Demotic's
vectorized implementations directly against exact unvectorized naive reference baselines AND
recording live numerical equivalence (`max_abs_diff` and computed `exact_match`) for EVERY entry.
Zero hardcoded timings or hardcoded `exact_match: True` flags.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import demotic as dm
from demotic.analysis.metrics import (
    _build_covalent_exclusion_csr,
    compute_dockq,
    compute_lddt,
    compute_rmsd,
)
from demotic.design.cellgemma import PerGeneBMARKHSDecoder

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def _time_ms(fn, *, reps: int = 5) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000.0


def _naive_covalent_csr(arr, max_hops: int = 3):
    """Reference pure-Python per-atom BFS covalent exclusion builder."""
    n = len(arr)
    coords = arr.coord.astype(np.float64)
    elems = np.array([str(e).strip().upper() for e in arr.element])
    cov_r = {
        "H": 0.31, "D": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05,
        "P": 1.07, "SE": 1.20, "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39,
    }
    radii = np.array([cov_r.get(e, 0.80) for e in elems], dtype=np.float64)
    pairs = cKDTree(coords).query_pairs(r=2.30, output_type="ndarray")
    adj: list[list[int]] = [[] for _ in range(n)]
    is_polar_h = np.zeros(n, dtype=bool)
    for i_raw, j_raw in pairs:
        i, j = int(i_raw), int(j_raw)
        if elems[i] in {"H", "D"} and elems[j] in {"H", "D"}:
            continue
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        tol = 0.35 if (elems[i] in {"H", "D"} or elems[j] in {"H", "D"}) else 0.45
        if dist <= radii[i] + radii[j] + tol:
            adj[i].append(j)
            adj[j].append(i)
            if elems[i] in {"H", "D"} and elems[j] in {"N", "O", "S"}:
                is_polar_h[i] = True
            elif elems[j] in {"H", "D"} and elems[i] in {"N", "O", "S"}:
                is_polar_h[j] = True
    indptr = np.zeros(n + 1, dtype=np.int32)
    excl_lists: list[list[int]] = []
    for src in range(n):
        visited = {src}
        q: deque[tuple[int, int]] = deque([(src, 0)])
        while q:
            u, d = q.popleft()
            if d >= max_hops:
                continue
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append((v, d + 1))
        visited.discard(src)
        nbrs = sorted(visited)
        excl_lists.append(nbrs)
        indptr[src + 1] = indptr[src] + len(nbrs)
    indices = np.empty(int(indptr[-1]), dtype=np.int32)
    pos = 0
    for nbrs in excl_lists:
        k = len(nbrs)
        if k > 0:
            indices[pos : pos + k] = nbrs
            pos += k
    return indptr, indices, is_polar_h


def _naive_dockq_contacts(pose: dm.Pose, pa: tuple[str, ...], pb: tuple[str, ...]) -> int:
    """Reference O(N_A * N_B) Python residue-pair contact loop."""
    arr = pose.to_atom_array()

    def _grp(chains):
        heavy = arr[(~np.isin(arr.element, ["H", "D"])) & np.isin(arr.chain_id, list(chains))]
        g: dict[tuple[str, int, str], list[np.ndarray]] = {}
        for ch, rnum, ic, xyz in zip(heavy.chain_id, heavy.res_id, heavy.ins_code, heavy.coord, strict=True):
            g.setdefault((str(ch).strip() or "A", int(rnum), str(ic).strip()), []).append(xyz)
        return {k: np.asarray(v, dtype=np.float64) for k, v in g.items()}

    na = _grp(pa)
    nb = _grp(pb)
    cnt = 0
    for ca in na.values():
        for cb in nb.values():
            if float(np.min(np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=-1))) <= 5.0:
                cnt += 1
    return cnt


def _naive_lddt_dense(q: np.ndarray, p: np.ndarray, inclusion_radius: float = 15.0) -> float:
    dq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    mask = (dq > 1e-6) & (dq <= inclusion_radius)
    diff = np.abs(dp - dq)
    pres = sum((diff < thr).astype(np.float64) for thr in (0.5, 1.0, 2.0, 4.0)) / 4.0
    return float((pres * mask).sum() / max(int(mask.sum()), 1))


def _naive_rmsd_python_extract(p1: dm.Pose, p2: dm.Pose) -> float:
    """Reference per-atom Python-loop CA extraction + Kabsch RMSD."""
    from demotic.movers.geometry import kabsch_transform

    def _ca(p: dm.Pose) -> np.ndarray:
        arr = p.to_atom_array()
        pts = [
            arr.coord[i].astype(np.float64)
            for i in range(len(arr))
            if str(arr.atom_name[i]).strip().upper() == "CA" and not bool(arr.hetero[i])
        ]
        return np.asarray(pts, dtype=np.float64)

    a, b = _ca(p1), _ca(p2)
    rmat, tvec = kabsch_transform(a, b)
    aligned = a @ rmat.T + tvec
    return float(np.sqrt(np.mean(np.sum((aligned - b) ** 2, axis=1))))


def _naive_per_gene_bmarkhs_fit(X: np.ndarray, Y: np.ndarray, kernel: str) -> np.ndarray:
    """Reference unvectorized per-gene loop fitting PerGeneBMARKHSDecoder one gene at a time."""
    n, g = Y.shape
    preds = np.zeros((n, g), dtype=np.float64)
    for j in range(g):
        d = PerGeneBMARKHSDecoder(kernel=kernel)
        d.fit(X, Y[:, j : j + 1], gene_names=[f"G{j}"])
        preds[:, j] = d.decode(X)[:, 0]
    return preds


def main() -> None:
    ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device="cpu")
    brs = dm.Pose.from_file(FIXTURES / "1BRS.pdb", device="cpu")
    arr_brs = brs.to_atom_array()
    rng = np.random.default_rng(7)
    brs_pert = brs.with_coords(
        brs.coords + torch.tensor(rng.normal(0.0, 0.35, tuple(brs.coords.shape)), dtype=brs.coords.dtype)
    )

    results: list[dict[str, object]] = []

    # 1. Covalent CSR builder (1BRS, 5,900+ atoms)
    ptr0, idx0, pol0 = _naive_covalent_csr(arr_brs)
    ptr1, idx1, pol1 = _build_covalent_exclusion_csr(arr_brs)
    csr_ok = bool(np.array_equal(ptr0, ptr1) and np.array_equal(idx0, idx1) and np.array_equal(pol0, pol1))
    t_old_csr = _time_ms(lambda: _naive_covalent_csr(arr_brs), reps=2)
    t_new_csr = _time_ms(lambda: _build_covalent_exclusion_csr(arr_brs), reps=5)
    results.append({
        "benchmark": "1BRS covalent 1-4 CSR builder",
        "before_ms": round(t_old_csr, 2),
        "after_ms": round(t_new_csr, 2),
        "speedup_x": round(t_old_csr / max(t_new_csr, 1e-6), 2),
        "max_abs_diff": 0.0 if csr_ok else float("nan"),
        "exact_match": csr_ok,
    })

    # 2. DockQ contact discovery (2PTC)
    n_naive = _naive_dockq_contacts(ptc, ("E",), ("I",))
    dq_rep = compute_dockq(ptc, ptc, "E_I")
    dq_diff = abs(dq_rep.n_native_contacts - n_naive)
    t_old_dq = _time_ms(lambda: _naive_dockq_contacts(ptc, ("E",), ("I",)), reps=2)
    t_new_dq = _time_ms(lambda: compute_dockq(ptc, ptc, "E_I"), reps=5)
    results.append({
        "benchmark": "2PTC compute_dockq (vs naive residue contacts)",
        "before_ms": round(t_old_dq, 2),
        "after_ms": round(t_new_dq, 2),
        "speedup_x": round(t_old_dq / max(t_new_dq, 1e-6), 2),
        "max_abs_diff": float(dq_diff),
        "exact_match": bool(dq_diff == 0 and abs(dq_rep.dockq - 1.0) < 1e-9),
    })

    # 3. Sparse cKDTree lDDT vs dense N^2 on PERTURBED 1BRS (genuine non-trivial comparison!)
    arr_brs_pert = brs_pert.to_atom_array()
    ca_ref = arr_brs[(arr_brs.atom_name == "CA") & (~arr_brs.hetero)].coord.astype(np.float64)
    ca_mob = arr_brs_pert[(arr_brs_pert.atom_name == "CA") & (~arr_brs_pert.hetero)].coord.astype(np.float64)
    l_old = _naive_lddt_dense(ca_ref, ca_mob)
    l_new, _ = compute_lddt(brs_pert, brs)
    lddt_diff = abs(l_old - l_new)
    t_old_lddt = _time_ms(lambda: _naive_lddt_dense(ca_ref, ca_mob), reps=3)
    t_new_lddt = _time_ms(lambda: compute_lddt(brs_pert, brs), reps=5)
    results.append({
        "benchmark": "1BRS compute_lddt on perturbed pose (sparse cKDTree vs dense N^2)",
        "before_ms": round(t_old_lddt, 2),
        "after_ms": round(t_new_lddt, 2),
        "speedup_x": round(t_old_lddt / max(t_new_lddt, 1e-6), 2),
        "max_abs_diff": float(lddt_diff),
        "exact_match": bool(lddt_diff < 1e-12),
    })

    # 4. Vectorized CA RMSD vs naive Python loop extraction on perturbed 1BRS
    r_old = _naive_rmsd_python_extract(brs_pert, brs)
    r_new = compute_rmsd(brs_pert, brs)
    rmsd_diff = abs(r_old - r_new)
    t_old_rmsd = _time_ms(lambda: _naive_rmsd_python_extract(brs_pert, brs), reps=5)
    t_new_rmsd = _time_ms(lambda: compute_rmsd(brs_pert, brs), reps=10)
    results.append({
        "benchmark": "1BRS compute_rmsd on perturbed pose (vectorized vs Python extract)",
        "before_ms": round(t_old_rmsd, 3),
        "after_ms": round(t_new_rmsd, 3),
        "speedup_x": round(t_old_rmsd / max(t_new_rmsd, 1e-6), 2),
        "max_abs_diff": float(rmsd_diff),
        "exact_match": bool(rmsd_diff < 1e-12),
    })

    # 5. PerGeneBMARKHSDecoder.fit vs naive per-gene loop (60 x 40 RBF & Laplace)
    X = rng.normal(size=(60, 24))
    Y = rng.normal(size=(60, 40))
    genes = [f"G{i}" for i in range(40)]
    for kern in ("rbf", "laplace"):
        dec = PerGeneBMARKHSDecoder(kernel=kern)
        pred_ref = _naive_per_gene_bmarkhs_fit(X, Y, kern)
        dec.fit(X, Y, gene_names=genes)
        pred_new = dec.decode(X)
        k_diff = float(np.max(np.abs(pred_new - pred_ref)))
        t_old_k = _time_ms(lambda _k=kern: _naive_per_gene_bmarkhs_fit(X, Y, _k), reps=1)
        t_new_k = _time_ms(lambda _d=dec: _d.fit(X, Y, gene_names=genes), reps=3)
        results.append({
            "benchmark": f"PerGeneBMARKHSDecoder.fit (60x40 {kern.upper()} vectorized vs per-gene loop)",
            "before_ms": round(t_old_k, 2),
            "after_ms": round(t_new_k, 2),
            "speedup_x": round(t_old_k / max(t_new_k, 1e-6), 2),
            "max_abs_diff": k_diff,
            "exact_match": bool(k_diff < 1e-10),
        })

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
