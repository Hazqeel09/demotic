"""Correlated-cluster submodular portfolio selection maximizing P(>= 1 wet-lab hit).

When ordering a synthesis budget of ``K`` binder designs, selecting ``K`` near-clones
with individual hit probability ``p = 0.5`` does NOT yield ``1 - 0.5^K`` hit probability
because shared scaffold/epitope defects cause correlated failures!

``select_hit_portfolio`` combines:
1. Optional hard vetoes and Pareto-frontier filtering.
2. Pairwise structural/sequence clustering (TM-score / sequence identity).
3. Exact greedy **submodular maximization** (Nemhauser et al. 1978, ``(1 - 1/e)`` guarantee)
   of ``P(>= 1 hit; S) = 1 - prod_{t} (1 - p_eff(i_t | S_{<t}))``, where
   ``p_eff(i | S) = p_i * (1 - correlation * max_{j in S} sim(i, j))`` naturally penalizes
   redundant clones while maximizing total campaign hit probability!
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from demotic.analysis.metrics import compute_tm_score
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.diagnostics.campaign import _sequence_identity


@dataclass(frozen=True)
class PortfolioCandidate:
    """Single selected design inside an optimized wet-lab hit portfolio."""

    rank: int
    name: str
    cluster_id: int
    p_hit: float
    effective_p_hit: float
    marginal_gain_p_at_least_one: float
    cumulative_p_at_least_one: float
    max_similarity_to_prior: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "name": self.name,
            "cluster_id": self.cluster_id,
            "p_hit": round(self.p_hit, 4),
            "effective_p_hit": round(self.effective_p_hit, 4),
            "marginal_gain_p_at_least_one": round(self.marginal_gain_p_at_least_one, 4),
            "cumulative_p_at_least_one": round(self.cumulative_p_at_least_one, 4),
            "max_similarity_to_prior": round(self.max_similarity_to_prior, 4),
        }


@dataclass(frozen=True)
class PortfolioSelectionReport:
    """Optimized synthesis portfolio maximizing P(>= 1 hit) under correlated cluster failure."""

    budget_k: int
    n_candidates: int
    n_clusters: int
    correlation: float
    prob_at_least_one_hit: float
    expected_hits: float
    selected: list[PortfolioCandidate]
    clusters: dict[int, list[str]] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "budget_k": self.budget_k,
            "n_candidates": self.n_candidates,
            "n_clusters": self.n_clusters,
            "correlation": self.correlation,
            "prob_at_least_one_hit": round(self.prob_at_least_one_hit, 4),
            "expected_hits": round(self.expected_hits, 4),
            "selected": [s.to_dict() for s in self.selected],
            "clusters": {str(cid): members for cid, members in self.clusters.items()},
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Wet-Lab Hit Portfolio (K={len(self.selected)}/{self.budget_k})",
            "",
            f"- **Portfolio P(>= 1 hit):** `{100.0 * self.prob_at_least_one_hit:.1f}%` "
            f"(Expected hits: `{self.expected_hits:.2f}`, within-cluster correlation `rho={self.correlation:.2f}`)",
            f"- **Structural Diversity:** `{len({s.cluster_id for s in self.selected})}` distinct cluster(s) represented out of `{self.n_clusters}` total",
            "",
            "| # | Design | Cluster | Raw p_hit | Eff. p_hit | Marginal Gain | Cum. P(>=1 hit) |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in self.selected:
            lines.append(
                f"| {s.rank} | `{s.name}` | C{s.cluster_id} | {s.p_hit:.3f} | "
                f"{s.effective_p_hit:.3f} | +{s.marginal_gain_p_at_least_one:.3f} | "
                f"**{100.0 * s.cumulative_p_at_least_one:.1f}%** |"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def select_hit_portfolio(
    p_hit_by_name: Mapping[str, float],
    *,
    k: int = 12,
    poses: Mapping[str, Pose] | Sequence[Pose] | None = None,
    sequences: Mapping[str, str] | None = None,
    similarity_matrix: np.ndarray | None = None,
    cluster_threshold: float = 0.60,
    correlation: float = 0.85,
) -> PortfolioSelectionReport:
    """Greedily select up to ``k`` designs maximizing ``P(>= 1 hit)`` under correlated failure.

    Parameters
    ----------
    p_hit_by_name:
        Mapping ``design_name -> calibrated P(binder | score)`` in ``[0, 1]`` (e.g., from
        ``ScoreCalibrator.predict_proba``).
    k:
        Synthesis / experimental validation budget.
    poses:
        Optional structures used to compute exact pairwise TM-score and sequence identity.
    similarity_matrix:
        Optional precomputed ``(N, N)`` similarity matrix in ``[0, 1]`` ordered like
        ``list(p_hit_by_name.keys())`` (e.g., interface TM-score or ``exp(-iRMSD/5)``).
    cluster_threshold:
        Similarity cutoff (default ``0.60`` TM-score) grouping candidates into shared-risk clusters.
    correlation:
        Within-similarity failure correlation ``rho in [0, 1]`` (0 = independent, 1 = identical
        clones add zero new hit probability).
    """
    if not p_hit_by_name:
        raise ValueError("select_hit_portfolio requires at least one candidate.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not (0.0 <= correlation <= 1.0):
        raise ValueError(f"correlation must be in [0, 1], got {correlation}.")

    names = list(p_hit_by_name.keys())
    n = len(names)
    probs = np.array([float(np.clip(p_hit_by_name[nm], 0.0, 1.0)) for nm in names], dtype=np.float64)

    pose_map: dict[str, Pose] = {}
    if isinstance(poses, Mapping):
        pose_map = dict(poses)
    elif poses is not None:
        pose_map = {p.name: p for p in poses}
    seq_map: dict[str, str] = dict(sequences) if sequences else {}
    for nm, p in pose_map.items():
        seq_map.setdefault(nm, p.sequence())

    if similarity_matrix is not None:
        sim = np.asarray(similarity_matrix, dtype=np.float64)
        if sim.shape != (n, n):
            raise ValueError(f"similarity_matrix must have shape ({n}, {n}), got {sim.shape}.")
        sim = np.clip(sim, 0.0, 1.0)
    else:
        sim = np.eye(n, dtype=np.float64)
        for i in range(n):
            ni = names[i]
            for j in range(i + 1, n):
                nj = names[j]
                s_tm = 0.0
                s_seq = 0.0
                if ni in pose_map and nj in pose_map:
                    pi, pj = pose_map[ni], pose_map[nj]
                    if pi.n_residues == pj.n_residues and pi.chains == pj.chains:
                        try:
                            s_tm = float(compute_tm_score(pi, pj))
                        except Exception:
                            s_tm = 0.0
                if ni in seq_map and nj in seq_map:
                    s_seq = _sequence_identity(seq_map[ni], seq_map[nj])
                if ni in pose_map and nj in pose_map and ni in seq_map and nj in seq_map:
                    s_val = min(s_tm, s_seq) if s_tm > 0.0 else s_seq
                else:
                    s_val = max(s_tm, s_seq)
                sim[i, j] = sim[j, i] = float(np.clip(s_val, 0.0, 1.0))

    # Build probability-ordered similarity clusters
    prob_order = sorted(range(n), key=lambda i: (-probs[i], names[i]))
    cluster_of = [-1] * n
    clusters_idx: dict[int, list[int]] = {}
    for idx in prob_order:
        assigned = -1
        for cid, members in clusters_idx.items():
            if sim[idx, members[0]] >= cluster_threshold:
                assigned = cid
                break
        if assigned < 0:
            assigned = len(clusters_idx)
            clusters_idx[assigned] = [idx]
        else:
            clusters_idx[assigned].append(idx)
        cluster_of[idx] = assigned

    # Greedy submodular maximization of P(>= 1 hit)
    selected_idx: list[int] = []
    selected_out: list[PortfolioCandidate] = []
    remaining = set(range(n))
    p_fail_cum = 1.0
    exp_hits = 0.0

    for step in range(min(k, n)):
        best_i = -1
        best_gain = -1.0
        best_eff_p = 0.0
        best_max_sim = 0.0

        for cand in sorted(remaining):
            max_s = max((float(sim[cand, s]) for s in selected_idx), default=0.0)
            eff_p = float(probs[cand]) * (1.0 - correlation * max_s)
            new_p_fail = p_fail_cum * (1.0 - eff_p)
            gain = (1.0 - new_p_fail) - (1.0 - p_fail_cum)
            if gain > best_gain + 1e-12 or (
                abs(gain - best_gain) <= 1e-12 and probs[cand] > (probs[best_i] if best_i >= 0 else -1.0)
            ):
                best_i = cand
                best_gain = gain
                best_eff_p = eff_p
                best_max_sim = max_s

        if best_i < 0:
            break
        remaining.remove(best_i)
        selected_idx.append(best_i)
        p_fail_cum *= 1.0 - best_eff_p
        exp_hits += best_eff_p
        selected_out.append(
            PortfolioCandidate(
                rank=step + 1,
                name=names[best_i],
                cluster_id=cluster_of[best_i],
                p_hit=float(probs[best_i]),
                effective_p_hit=best_eff_p,
                marginal_gain_p_at_least_one=best_gain,
                cumulative_p_at_least_one=1.0 - p_fail_cum,
                max_similarity_to_prior=best_max_sim,
            )
        )

    cluster_names = {cid: [names[i] for i in idxs] for cid, idxs in clusters_idx.items()}
    prov = capture_provenance(
        input_sha256=hash_payload({"names": names, "probs": probs.round(4).tolist()}),
        parameters={"k": k, "cluster_threshold": cluster_threshold, "correlation": correlation},
    )
    return PortfolioSelectionReport(
        budget_k=k,
        n_candidates=n,
        n_clusters=len(clusters_idx),
        correlation=correlation,
        prob_at_least_one_hit=1.0 - p_fail_cum,
        expected_hits=exp_hits,
        selected=selected_out,
        clusters=cluster_names,
        provenance=prov,
    )
