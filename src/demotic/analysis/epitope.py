"""Epitope Usage & Discriminative Binding-Mode Analysis (`demotic.analysis.epitope`).

Answers the fundamental campaign-level structural question across a cohort of binder–target
complexes:

    *"Where do working designs actually bind, where do failing designs bind, does a physically
    separable discriminative epitope exist, and does any design constraint contradict the working
    binding mode?"*

Physics & Statistical Methodology:
- **Exact 3D Heavy-Atom Interface Contacts**: Computes pairwise heavy-atom distances between
  binder chains and target chains (default cutoff ``4.5 A``) per complex.
- **Per-Residue Enrichment & Multiple-Testing Control**: Exact two-sided Fisher's exact test
  (``scipy.stats.fisher_exact``) on the 2x2 contingency table ``(good/bad) x (contacted/not)``
  plus Benjamini–Hochberg FDR q-values, Haldane–Anscombe smoothed log2 odds ratios, and
  point-biserial / Spearman rank correlation when continuous quality scores are supplied.
- **3D Spatial Patch Clustering**: Single-linkage connected-component clustering of contacted
  target residues in Cartesian 3D space (CA/centroid cutoff ``8.0 A``) to identify coherent
  structural patches (``productive_epitope``, ``off_target_trap``, ``shared_non_discriminative``).
- **Epitope Separability Verdict**: Evaluates whether working vs. failing designs occupy
  statistically separable patches (``discriminative_epitope_found`` vs. ``no_separable_epitope``)
  and cross-checks against optional ``required_epitope`` / ``forbidden_patches`` specifications.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import fisher_exact, spearmanr

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import parse_epitope_spec, parse_interface_spec

ResidueRole = Literal["enriched_good", "enriched_bad", "shared", "rare"]
PatchRole = Literal["productive_epitope", "off_target_trap", "shared_non_discriminative"]
EpitopeSeparabilityVerdict = Literal[
    "discriminative_epitope_found",
    "no_separable_epitope",
    "insufficient_samples",
]


@dataclass(frozen=True)
class ResidueEpitopeUsage:
    """Per-target-residue contact statistics across good vs. bad designs."""

    pdb_label: str
    chain_id: str
    res_name: str
    n_good: int
    n_bad: int
    n_total: int
    good_rate: float
    bad_rate: float
    odds_ratio: float
    log2_enrichment: float
    fisher_p_value: float
    fdr_q_value: float
    spearman_rho: float | None
    role: ResidueRole
    centroid_xyz: tuple[float, float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "pdb_label": self.pdb_label,
            "chain_id": self.chain_id,
            "res_name": self.res_name,
            "n_good": self.n_good,
            "n_bad": self.n_bad,
            "n_total": self.n_total,
            "good_rate": round(self.good_rate, 4),
            "bad_rate": round(self.bad_rate, 4),
            "odds_ratio": round(self.odds_ratio, 4),
            "log2_enrichment": round(self.log2_enrichment, 4),
            "fisher_p_value": round(self.fisher_p_value, 6),
            "fdr_q_value": round(self.fdr_q_value, 6),
            "spearman_rho": None if self.spearman_rho is None else round(self.spearman_rho, 4),
            "role": self.role,
            "centroid_xyz": [round(c, 3) for c in self.centroid_xyz],
        }


@dataclass(frozen=True)
class EpitopePatchUsage:
    """Spatially clustered 3D target binding patch with good-vs-bad enrichment statistics."""

    patch_id: str
    residues: tuple[str, ...]
    centroid_xyz: tuple[float, float, float]
    n_good_designs: int
    n_bad_designs: int
    good_rate: float
    bad_rate: float
    purity: float  # n_good_designs / (n_good_designs + n_bad_designs)
    fisher_p_value: float
    fdr_q_value: float
    is_discriminative: bool
    dominant_role: PatchRole

    def to_dict(self) -> dict[str, object]:
        return {
            "patch_id": self.patch_id,
            "n_residues": len(self.residues),
            "residues": list(self.residues),
            "centroid_xyz": [round(c, 3) for c in self.centroid_xyz],
            "n_good_designs": self.n_good_designs,
            "n_bad_designs": self.n_bad_designs,
            "good_rate": round(self.good_rate, 4),
            "bad_rate": round(self.bad_rate, 4),
            "purity": round(self.purity, 4),
            "fisher_p_value": round(self.fisher_p_value, 6),
            "fdr_q_value": round(self.fdr_q_value, 6),
            "is_discriminative": self.is_discriminative,
            "dominant_role": self.dominant_role,
        }


@dataclass(frozen=True)
class EpitopeUsageReport:
    """Cohort-wide epitope usage, spatial patch clustering, and separability diagnosis."""

    interface: str
    target_chains: tuple[str, ...]
    binder_chains: tuple[str, ...]
    n_designs: int
    n_good: int
    n_bad: int
    contact_cutoff_A: float
    patch_cluster_cutoff_A: float
    separable_epitope_exists: bool
    best_patch_auc: float
    verdict: EpitopeSeparabilityVerdict
    residues: tuple[ResidueEpitopeUsage, ...]
    patches: tuple[EpitopePatchUsage, ...]
    top_good_residues: tuple[str, ...]
    top_bad_residues: tuple[str, ...]
    constraint_contradictions: tuple[str, ...] = ()
    summary: str = ""
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "interface": self.interface,
            "target_chains": list(self.target_chains),
            "binder_chains": list(self.binder_chains),
            "n_designs": self.n_designs,
            "n_good": self.n_good,
            "n_bad": self.n_bad,
            "contact_cutoff_A": self.contact_cutoff_A,
            "patch_cluster_cutoff_A": self.patch_cluster_cutoff_A,
            "separable_epitope_exists": self.separable_epitope_exists,
            "best_patch_auc": round(self.best_patch_auc, 4),
            "verdict": self.verdict,
            "top_good_residues": list(self.top_good_residues),
            "top_bad_residues": list(self.top_bad_residues),
            "constraint_contradictions": list(self.constraint_contradictions),
            "patches": [p.to_dict() for p in self.patches],
            "residues": [r.to_dict() for r in self.residues],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Epitope Usage Analysis (`{self.interface}`)",
            "",
            f"- **Cohort:** `{self.n_designs}` designs (`{self.n_good}` good, `{self.n_bad}` bad)",
            f"- **Verdict:** `{self.verdict}` | **Separable Epitope Exists:** `{self.separable_epitope_exists}` "
            f"| **Best Patch AUC:** `{self.best_patch_auc:.3f}`",
        ]
        if self.summary:
            lines.append(f"- **Summary:** {self.summary}")
        if self.constraint_contradictions:
            lines.extend(["", "## Constraint Contradictions Detected", ""])
            for c in self.constraint_contradictions:
                lines.append(f"- **WARNING:** {c}")
        if self.patches:
            lines.extend(
                [
                    "",
                    "## 3D Spatial Binding Patches",
                    "",
                    "| Patch | Role | #Res | Good | Bad | Purity | Fisher p | FDR q |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for p in self.patches:
                lines.append(
                    f"| `{p.patch_id}` | `{p.dominant_role}` | {len(p.residues)} | "
                    f"{p.n_good_designs} | {p.n_bad_designs} | {p.purity:.2f} | "
                    f"{p.fisher_p_value:.4g} | {p.fdr_q_value:.4g} |"
                )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Exact Benjamini–Hochberg step-up FDR q-values excluding NaNs from m and preserving order."""
    n = len(p_values)
    if n == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    m = int(np.sum(finite_mask))
    out = np.full(n, 1.0, dtype=np.float64)
    if m == 0:
        return [1.0] * n
    finite_idx = np.flatnonzero(finite_mask)
    finite_p = arr[finite_idx]
    order = np.argsort(finite_p, kind="mergesort")
    ranked_p = finite_p[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked_p[i] * m / rank
        running_min = min(running_min, val)
        q_ranked[i] = min(1.0, max(0.0, running_min))
    out[finite_idx[order]] = q_ranked
    return [float(x) for x in out]


def _extract_target_contact_residues(
    pose: Pose,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
    cutoff_A: float,
) -> tuple[set[str], dict[str, tuple[str, str, np.ndarray]]]:
    """Return contacted target residue pdb_labels and target residue metadata (chain, res_name, centroid)."""
    arr = pose.to_atom_array()
    elem = np.char.upper(arr.element.astype(str))
    heavy = ~np.isin(elem, ["H", "D"])
    t_set = set(target_chains)
    b_set = set(binder_chains)

    chain_arr = arr.chain_id.astype(str)
    t_mask = heavy & np.isin(chain_arr, list(t_set))
    b_mask = heavy & np.isin(chain_arr, list(b_set))

    t_coords = np.asarray(arr.coord[t_mask], dtype=np.float64)
    b_coords = np.asarray(arr.coord[b_mask], dtype=np.float64)
    t_chains = chain_arr[t_mask]
    t_res_ids = arr.res_id[t_mask]
    t_res_names = arr.res_name[t_mask].astype(str)
    t_ins = (
        arr.ins_code[t_mask].astype(str)
        if hasattr(arr, "ins_code")
        else np.full(len(t_res_ids), "")
    )

    # Group heavy atom indices by target residue label
    res_atoms: dict[str, list[int]] = defaultdict(list)
    res_meta_raw: dict[str, tuple[str, str]] = {}
    for idx in range(len(t_res_ids)):
        ins = t_ins[idx].strip()
        lbl = f"{t_chains[idx]}:{int(t_res_ids[idx])}{ins}"
        res_atoms[lbl].append(idx)
        if lbl not in res_meta_raw:
            res_meta_raw[lbl] = (str(t_chains[idx]), str(t_res_names[idx]))

    res_centroids: dict[str, tuple[str, str, np.ndarray]] = {}
    for lbl, idxs in res_atoms.items():
        ch, rn = res_meta_raw[lbl]
        res_centroids[lbl] = (ch, rn, np.mean(t_coords[idxs], axis=0))

    if len(t_coords) == 0 or len(b_coords) == 0:
        return set(), res_centroids

    # Chunked pairwise squared distance check to stay memory-bounded on large complexes
    cut2 = float(cutoff_A) ** 2
    atom_in_contact = np.zeros(len(t_coords), dtype=bool)
    chunk = 512
    for start in range(0, len(t_coords), chunk):
        end = min(start + chunk, len(t_coords))
        diff = t_coords[start:end, None, :] - b_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        atom_in_contact[start:end] = np.any(d2 <= cut2, axis=1)

    contacted: set[str] = set()
    for lbl, idxs in res_atoms.items():
        if any(atom_in_contact[i] for i in idxs):
            contacted.add(lbl)
    return contacted, res_centroids


def _cluster_residues_3d(
    labels: Sequence[str],
    centroids: Mapping[str, np.ndarray],
    cutoff_A: float,
) -> list[list[str]]:
    """Single-linkage 3D spatial connected components over target residue centroids."""
    n = len(labels)
    if n == 0:
        return []
    pts = np.stack([centroids[lbl] for lbl in labels], axis=0)
    cut2 = float(cutoff_A) ** 2
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    rows, cols = np.where(np.triu(d2 <= cut2, k=1))
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        _union(i, j)

    groups: dict[int, list[str]] = defaultdict(list)
    for i, lbl in enumerate(labels):
        groups[_find(i)].append(lbl)
    clusters = [sorted(v) for v in groups.values()]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


def _binary_auc(scores: np.ndarray, is_good: np.ndarray) -> float:
    """Exact tie-safe Mann-Whitney U ROC-AUC."""
    pos = scores[is_good]
    neg = scores[~is_good]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    u = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return u / float(len(pos) * len(neg))


def analyze_epitope_usage(
    poses: Mapping[str, Pose] | Sequence[Pose],
    labels: Mapping[str, bool | int | float] | Sequence[bool | int | float],
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    target_chains: Sequence[str] | None = None,
    good_threshold: float | None = None,
    higher_is_better: bool = True,
    contact_cutoff_A: float = 4.5,
    patch_cluster_cutoff_A: float = 8.0,
    required_epitope: Sequence[str] | None = None,
    forbidden_patches: Sequence[str] | None = None,
) -> EpitopeUsageReport:
    """Analyze per-residue and 3D patch epitope usage across working vs. failing designs.

    Parameters
    ----------
    poses : Mapping[str, Pose] or Sequence[Pose]
        Cohort of binder–target complex poses.
    labels : Mapping[str, bool | int | float] or Sequence[bool | int | float]
        Per-design quality labels. Accepts booleans / ``{0, 1}`` OR continuous scores
        (e.g. ``ipSAE`` or ``dG_separated``) together with ``good_threshold`` (if omitted for
        continuous values, the cohort median is used as a split with a note).
    interface : str or (chains_a, chains_b)
        Interface specification, e.g. ``"A_B"`` or ``"HL_A"``. By default, the first side is
        treated as target chains unless ``target_chains`` explicitly overrides it.
    target_chains : Sequence[str], optional
        Explicitly identify which side of ``interface`` is the target antigen/receptor.
    """
    if isinstance(poses, Mapping):
        design_ids = list(poses.keys())
        pose_list = [poses[k] for k in design_ids]
        if isinstance(labels, Mapping):
            missing = [k for k in design_ids if k not in labels]
            if missing:
                raise KeyError(f"Missing labels for design(s): {missing[:5]}")
            raw_labels = [labels[k] for k in design_ids]
        else:
            raw_labels = list(labels)
    else:
        pose_list = list(poses)
        design_ids = [p.name or f"design_{i}" for i, p in enumerate(pose_list)]
        if isinstance(labels, Mapping):
            raw_labels = [labels[k] for k in design_ids]
        else:
            raw_labels = list(labels)

    if len(pose_list) == 0:
        raise ValueError("analyze_epitope_usage requires at least one Pose.")
    if len(pose_list) != len(raw_labels):
        raise ValueError(
            f"Number of poses ({len(pose_list)}) must match number of labels ({len(raw_labels)})."
        )

    # Resolve binary good/bad flags and optional continuous scores
    # Only treat as boolean hits if strictly bools OR int {0,1} with higher_is_better=True & no threshold!
    is_bool_like = all(isinstance(v, (bool, np.bool_)) for v in raw_labels) or (
        good_threshold is None
        and higher_is_better
        and all(isinstance(v, (int, np.integer)) and int(v) in (0, 1) for v in raw_labels)
    )
    continuous_scores: np.ndarray | None = None
    if is_bool_like:
        good_flags = np.array([bool(v) for v in raw_labels], dtype=bool)
    else:
        vals = np.array([float(v) for v in raw_labels], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError("All continuous labels in analyze_epitope_usage must be finite.")
        continuous_scores = vals
        thr = float(good_threshold) if good_threshold is not None else float(np.median(vals))
        good_flags = (vals >= thr) if higher_is_better else (vals <= thr)

    # Resolve target vs binder chains from canonical interface parser (validate EVERY pose!)
    side_a, side_b = parse_interface_spec(pose_list[0], interface)
    for p in pose_list[1:]:
        parse_interface_spec(p, interface)
    if target_chains is not None:
        t_req = tuple(str(c).strip() for c in target_chains if str(c).strip())
        if not t_req:
            raise ValueError("target_chains cannot be empty when explicitly supplied.")
        if set(t_req).issubset(set(side_a)):
            t_chains, b_chains = side_a, side_b
        elif set(t_req).issubset(set(side_b)):
            t_chains, b_chains = side_b, side_a
        else:
            raise ValueError(
                f"target_chains {t_req} do not match either side of interface ({side_a} vs {side_b})."
            )
    else:
        t_chains, b_chains = side_a, side_b

    iface_str = f"{''.join(t_chains)}_{''.join(b_chains)}"

    # Extract per-design contacted target residues; preserve reference frame (pose_list[0]) centroids
    # so arbitrary rigid-body frames from Boltz/AF3/docking NEVER scramble 3D spatial clustering!
    per_design_contacts: list[set[str]] = []
    res_meta: dict[str, tuple[str, str]] = {}
    ref_centroids: dict[str, np.ndarray] = {}

    for p_idx, p in enumerate(pose_list):
        cset, cmeta = _extract_target_contact_residues(p, t_chains, b_chains, contact_cutoff_A)
        per_design_contacts.append(cset)
        for lbl, (ch, rn, xyz) in cmeta.items():
            if lbl not in res_meta:
                res_meta[lbl] = (ch, rn)
            if p_idx == 0 or lbl not in ref_centroids:
                ref_centroids[lbl] = xyz

    all_contacted_labels = sorted({lbl for s in per_design_contacts for lbl in s})
    n_designs = len(pose_list)
    n_good = int(np.sum(good_flags))
    n_bad = n_designs - n_good

    mean_centroids: dict[str, np.ndarray] = {
        lbl: ref_centroids[lbl] for lbl in all_contacted_labels
    }

    # Per-residue contingency table, Fisher's exact test, Haldane-Anscombe OR & Spearman
    raw_p: list[float] = []
    res_stats_pre: list[tuple[str, int, int, float, float, float, float, float, float | None]] = []

    for lbl in all_contacted_labels:
        hit = np.array([lbl in s for s in per_design_contacts], dtype=bool)
        g_hit = int(np.sum(hit & good_flags))
        b_hit = int(np.sum(hit & ~good_flags))
        g_miss = n_good - g_hit
        b_miss = n_bad - b_hit

        g_rate = g_hit / n_good if n_good > 0 else 0.0
        b_rate = b_hit / n_bad if n_bad > 0 else 0.0

        # Haldane-Anscombe (+0.5) smoothed odds ratio for numerical stability at 0 counts
        odds = ((g_hit + 0.5) * (b_miss + 0.5)) / ((b_hit + 0.5) * (g_miss + 0.5))
        log2_or = math.log2(odds)

        if n_good > 0 and n_bad > 0:
            _, pval = fisher_exact([[g_hit, b_hit], [g_miss, b_miss]], alternative="two-sided")
            pval_f = float(pval)
        else:
            pval_f = 1.0

        rho_f: float | None = None
        if continuous_scores is not None and 0 < (g_hit + b_hit) < n_designs:
            r_val = float(spearmanr(hit.astype(np.float64), continuous_scores).statistic)
            if math.isfinite(r_val):
                rho_f = r_val if higher_is_better else -r_val

        raw_p.append(pval_f)
        res_stats_pre.append((lbl, g_hit, b_hit, g_rate, b_rate, odds, log2_or, pval_f, rho_f))

    fdr_q = _benjamini_hochberg(raw_p)
    residue_reports: list[ResidueEpitopeUsage] = []
    for (lbl, g_hit, b_hit, g_rate, b_rate, odds, log2_or, pval_f, rho_f), qval in zip(
        res_stats_pre, fdr_q, strict=True
    ):
        ch, rn = res_meta[lbl]
        if (g_hit + b_hit) < max(2, int(0.05 * n_designs)):
            role: ResidueRole = "rare"
        elif qval <= 0.15 and (g_rate - b_rate) >= 0.20:
            role = "enriched_good"
        elif qval <= 0.15 and (b_rate - g_rate) >= 0.20:
            role = "enriched_bad"
        else:
            role = "shared"

        xyz = mean_centroids[lbl]
        residue_reports.append(
            ResidueEpitopeUsage(
                pdb_label=lbl,
                chain_id=ch,
                res_name=rn,
                n_good=g_hit,
                n_bad=b_hit,
                n_total=g_hit + b_hit,
                good_rate=g_rate,
                bad_rate=b_rate,
                odds_ratio=odds,
                log2_enrichment=log2_or,
                fisher_p_value=pval_f,
                fdr_q_value=qval,
                spearman_rho=rho_f,
                role=role,
                centroid_xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            )
        )

    residue_reports.sort(
        key=lambda r: (r.fisher_p_value, -abs(r.good_rate - r.bad_rate), r.pdb_label)
    )

    # 3D spatial patch clustering
    clusters = _cluster_residues_3d(all_contacted_labels, mean_centroids, patch_cluster_cutoff_A)
    patch_p_raw: list[float] = []
    patch_pre: list[
        tuple[
            str,
            tuple[str, ...],
            tuple[float, float, float],
            int,
            int,
            float,
            float,
            float,
            float,
            np.ndarray,
        ]
    ] = []

    for idx, cl in enumerate(clusters, start=1):
        cl_set = set(cl)
        # Design contacts patch if it contacts >= 1 residue in the patch; overlap fraction measures binding strength
        overlap = np.array(
            [len(s & cl_set) / len(cl_set) for s in per_design_contacts], dtype=np.float64
        )
        touches = overlap > 0.0
        pg = int(np.sum(touches & good_flags))
        pb = int(np.sum(touches & ~good_flags))
        p_g_rate = pg / n_good if n_good > 0 else 0.0
        p_b_rate = pb / n_bad if n_bad > 0 else 0.0
        purity = pg / (pg + pb) if (pg + pb) > 0 else 0.0

        if n_good > 0 and n_bad > 0:
            _, pp = fisher_exact([[pg, pb], [n_good - pg, n_bad - pb]], alternative="two-sided")
            pp_f = float(pp)
        else:
            pp_f = 1.0
        patch_p_raw.append(pp_f)
        p_xyz = np.mean(np.stack([mean_centroids[lbl] for lbl in cl], axis=0), axis=0)
        patch_pre.append(
            (
                f"patch_{idx}",
                tuple(cl),
                (float(p_xyz[0]), float(p_xyz[1]), float(p_xyz[2])),
                pg,
                pb,
                p_g_rate,
                p_b_rate,
                purity,
                pp_f,
                overlap,
            )
        )

    patch_fdr = _benjamini_hochberg(patch_p_raw)
    patch_reports: list[EpitopePatchUsage] = []
    best_auc = 0.5
    for (pid, res_tup, xyz_t, pg, pb, pgr, pbr, pur, pp_f, ov), pq in zip(
        patch_pre, patch_fdr, strict=True
    ):
        rate_gap = pgr - pbr
        auc_p = _binary_auc(ov, good_flags)
        best_auc = max(best_auc, auc_p, 1.0 - auc_p)
        is_disc = bool(pq <= 0.10 and abs(rate_gap) >= 0.25)
        if is_disc and rate_gap > 0.0:
            drole: PatchRole = "productive_epitope"
        elif is_disc and rate_gap < 0.0:
            drole = "off_target_trap"
        else:
            drole = "shared_non_discriminative"
        patch_reports.append(
            EpitopePatchUsage(
                patch_id=pid,
                residues=res_tup,
                centroid_xyz=xyz_t,
                n_good_designs=pg,
                n_bad_designs=pb,
                good_rate=pgr,
                bad_rate=pbr,
                purity=pur,
                fisher_p_value=pp_f,
                fdr_q_value=pq,
                is_discriminative=is_disc,
                dominant_role=drole,
            )
        )

    patch_reports.sort(key=lambda p: (p.fisher_p_value, -abs(p.good_rate - p.bad_rate), p.patch_id))

    # Determine separability verdict respecting exact Fisher's exact two-sided minimum p-value!
    # For a perfectly separated 2x2 table [[n_good, 0], [0, n_bad]]:
    #   - when n_good == n_bad: the opposite extreme table [[0, n_good], [n_bad, 0]] has identical
    #     probability -> exact two-sided p_min = 2 / C(n_good + n_bad, n_good).
    #   - when n_good != n_bad: the flipped table has different marginals, so only 1 table attains
    #     this probability -> exact two-sided p_min = 1 / C(n_good + n_bad, n_good).
    if n_good >= 1 and n_bad >= 1:
        denom = math.comb(n_good + n_bad, n_good)
        min_fisher_p = (2.0 / denom) if (n_good == n_bad) else (1.0 / denom)
    else:
        min_fisher_p = 1.0
    if n_good < 2 or n_bad < 2 or min_fisher_p > 0.05 or not all_contacted_labels:
        separable = False
        verdict: EpitopeSeparabilityVerdict = "insufficient_samples"
    else:
        any_disc_patch = any(p.is_discriminative for p in patch_reports)
        any_disc_res = any(r.role in ("enriched_good", "enriched_bad") for r in residue_reports)
        separable = bool(any_disc_patch or (any_disc_res and best_auc >= 0.70))
        verdict = "discriminative_epitope_found" if separable else "no_separable_epitope"

    # Cross-check optional required_epitope / forbidden_patches against observed working designs!
    contradictions: list[str] = []
    ref_pose = pose_list[0]
    if required_epitope and n_good > 0:
        req_idx = np.flatnonzero(parse_epitope_spec(ref_pose, required_epitope)).tolist()
        req_lbls = {ref_pose.residues[i].pdb_label for i in req_idx}
        good_hitting_req = sum(
            1
            for s, is_g in zip(per_design_contacts, good_flags, strict=True)
            if is_g and (s & req_lbls)
        )
        if good_hitting_req == 0:
            contradictions.append(
                f"0/{n_good} good designs contact ANY residue in required_epitope ({sorted(req_lbls)[:6]}): "
                "required epitope may be sterically unreachable or mis-specified."
            )
        elif good_hitting_req / n_good < 0.25:
            contradictions.append(
                f"Only {good_hitting_req}/{n_good} ({100.0 * good_hitting_req / n_good:.0f}%) good designs "
                "contact required_epitope; review whether the target constraint excludes productive poses."
            )
    if forbidden_patches and n_good > 0:
        forb_idx = np.flatnonzero(parse_epitope_spec(ref_pose, forbidden_patches)).tolist()
        forb_lbls = {ref_pose.residues[i].pdb_label for i in forb_idx}
        good_hitting_forb = sum(
            1
            for s, is_g in zip(per_design_contacts, good_flags, strict=True)
            if is_g and (s & forb_lbls)
        )
        if good_hitting_forb / n_good >= 0.50:
            contradictions.append(
                f"{good_hitting_forb}/{n_good} ({100.0 * good_hitting_forb / n_good:.0f}%) good designs "
                f"contact forbidden_patches ({sorted(forb_lbls)[:6]}): forbidden constraint directly "
                "contradicts the productive binding mode!"
            )

    top_good = tuple(r.pdb_label for r in residue_reports if r.good_rate > r.bad_rate)[:10]
    top_bad = tuple(r.pdb_label for r in residue_reports if r.bad_rate > r.good_rate)[:10]

    if verdict == "insufficient_samples":
        summary = (
            f"Insufficient class balance ({n_good} good, {n_bad} bad) to test epitope separability "
            f"across {len(patch_reports)} spatial patch(es)."
        )
    elif verdict == "discriminative_epitope_found":
        best_p = patch_reports[0] if patch_reports else None
        summary = f"Discriminative binding mode detected (best patch AUC={best_auc:.2f}): " + (
            f"`{best_p.patch_id}` ({best_p.dominant_role}, {best_p.n_good_designs} good vs "
            f"{best_p.n_bad_designs} bad, p={best_p.fisher_p_value:.3g})."
            if best_p is not None
            else "enriched residues separate good vs bad cohorts."
        )
    else:
        summary = (
            f"No separable epitope exists across {len(patch_reports)} spatial patch(es) "
            f"(best patch AUC={best_auc:.2f}): good and bad designs bind the same target surface, "
            "so sequence/packing/backbone quality—not epitope steering—is the primary bottleneck."
        )

    prov = capture_provenance(
        input_sha256=hash_payload([design_ids, [bool(x) for x in good_flags], iface_str]),
        parameters={
            "interface": iface_str,
            "n_designs": n_designs,
            "contact_cutoff_A": contact_cutoff_A,
            "patch_cluster_cutoff_A": patch_cluster_cutoff_A,
        },
        device="cpu",
    )
    return EpitopeUsageReport(
        interface=iface_str,
        target_chains=t_chains,
        binder_chains=b_chains,
        n_designs=n_designs,
        n_good=n_good,
        n_bad=n_bad,
        contact_cutoff_A=float(contact_cutoff_A),
        patch_cluster_cutoff_A=float(patch_cluster_cutoff_A),
        separable_epitope_exists=separable,
        best_patch_auc=float(best_auc),
        verdict=verdict,
        residues=tuple(residue_reports),
        patches=tuple(patch_reports),
        top_good_residues=top_good,
        top_bad_residues=top_bad,
        constraint_contradictions=tuple(contradictions),
        summary=summary,
        provenance=prov,
    )
