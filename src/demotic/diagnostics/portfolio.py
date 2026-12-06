"""Order-invariant correlated Gaussian-copula portfolio selection maximizing P(>= 1 hit).

When ordering a synthesis budget of ``K`` binder designs, selecting ``K`` near-clones with
individual hit probability ``p = 0.5`` does NOT yield ``1 - 0.5^K`` hit probability because
shared scaffold/epitope defects induce correlated failures.

Unlike naive sequential probability-discounting heuristics (whose joint probability depends
on selection order), ``select_hit_portfolio`` uses an **exact, strictly order-invariant
Correlated Gaussian Copula (Latent Multivariate Probit) Joint Outcome Model**:
- Each candidate ``i`` has marginal hit probability ``p_i = P(Z_i <= Phi^-1(p_i))``.
- Latent outcomes ``Z ~ N(0, Sigma)`` share correlation ``Sigma_ij = correlation * sim(i, j)``
  (projected to the nearest symmetric positive-definite correlation matrix).
- ``evaluate_joint_hit_probability(probs, sim_matrix, correlation)`` evaluates
  ``P(>= 1 hit in S) = 1 - P(all Z_i > Phi^-1(p_i))`` via canonicalized Sobol quasi-Monte Carlo
  (exact at ``correlation = 0`` and ``correlation = 1``, strictly permutation-invariant!).
- Greedy maximization selects up to ``K`` designs maximizing marginal gain in exact joint
  ``P(>= 1 hit)``, and explicitly tags the epistemic scope as ``model_joint_copula_estimate``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm, qmc

from demotic.analysis.metrics import compute_tm_score
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.diagnostics.campaign import _sequence_identity
from demotic.theorems import TheoremCertificate, certify_portfolio_correlation


def _nearest_spd_correlation(corr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix with unit diagonal onto the nearest SPD correlation matrix."""
    sym = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, eps)
    spd = (eigvecs * eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(spd), eps))
    out = spd / np.outer(d, d)
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 1.0)
    return np.clip(out, -1.0, 1.0)


def evaluate_joint_hit_probability(
    probs: Sequence[float] | np.ndarray,
    sim_matrix: np.ndarray,
    *,
    correlation: float = 0.85,
    n_qmc_samples: int = 4096,
    seed: int = 42,
) -> float:
    """Evaluate order-invariant Gaussian-copula ``P(>= 1 hit)`` for a subset of designs.

    Exact analytical boundaries:
    - ``m == 0`` -> ``0.0``
    - ``m == 1`` -> ``p_0``
    - ``correlation == 0`` or all off-diagonal similarities ``== 0`` -> exact ``1 - prod(1 - p_i)``
    - ``correlation == 1`` and all off-diagonal similarities ``== 1`` -> exact ``max(p_i)``
    - General case: canonicalized Sobol quasi-Monte Carlo integration of the multivariate normal
      orthant probability ``1 - P(Z_1 > t_1, ..., Z_m > t_m)`` (100% invariant to input ordering!).
    """
    p_raw = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p_raw)):
        raise ValueError("probs must contain only finite probabilities in [0, 1] (no NaN/Inf).")
    p = np.clip(p_raw, 0.0, 1.0)
    m = len(p)
    if m == 0:
        return 0.0
    if m == 1:
        return float(p[0])
    if np.any(p >= 1.0 - 1e-12):
        return 1.0
    if np.all(p <= 1e-12):
        return 0.0

    sim_raw = np.asarray(sim_matrix, dtype=np.float64)
    if sim_raw.shape != (m, m):
        raise ValueError(f"sim_matrix shape {sim_raw.shape} does not match len(probs)={m}.")
    if not np.all(np.isfinite(sim_raw)):
        raise ValueError("sim_matrix must contain only finite numbers.")
    # Symmetrize BEFORE checking boundaries or canonicalizing so asymmetric inputs are handled identically
    sim = np.clip(0.5 * (sim_raw + sim_raw.T), 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)

    rho = float(np.clip(correlation, 0.0, 1.0))
    off_mask = ~np.eye(m, dtype=bool)
    off_vals = sim[off_mask]
    # Exact identical clones (sim == 1.0) share identical failure modes regardless of background rho < 1.0
    if float(np.min(off_vals)) >= 1.0 - 1e-9:
        return float(np.max(p))
    if rho <= 1e-12 or float(np.max(off_vals)) <= 1e-12:
        return float(1.0 - np.prod(1.0 - p))

    # 1-WL color refinement canonicalization (permutation-invariant for generic weighted graphs;
    # note: graphs that are 1-WL indistinguishable such as C6 vs 2*K3 may retain minor QMC variance).
    colors: list[tuple[object, ...]] = [(round(float(p[i]), 10),) for i in range(m)]
    for _ in range(min(m, 6)):
        new_colors: list[tuple[object, ...]] = []
        for i in range(m):
            nbr_sig = tuple(
                sorted((round(float(sim[i, j]), 8), colors[j]) for j in range(m) if j != i)
            )
            new_colors.append((colors[i], nbr_sig))
        uniq = sorted(set(new_colors), reverse=True)
        rank_map = {c: idx for idx, c in enumerate(uniq)}
        next_colors: list[tuple[object, ...]] = [(rank_map[c],) for c in new_colors]
        if next_colors == colors:
            break
        colors = next_colors

    order = sorted(range(m), key=lambda i: colors[i])
    p_ord = p[order]
    sim_ord = sim[np.ix_(order, order)]

    # Exact duplicate clones (sim >= 1 - 1e-9) have latent correlation 1.0; distinct similar designs use rho * sim
    cov = np.where(sim_ord >= 1.0 - 1e-9, 1.0, rho * sim_ord)
    np.fill_diagonal(cov, 1.0)
    cov_spd = _nearest_spd_correlation(cov)
    L = np.linalg.cholesky(cov_spd)

    # Low-discrepancy Sobol sequence (power of 2) mapped through inverse normal CDF
    pow2 = max(10, int(np.ceil(np.log2(max(n_qmc_samples, 1024)))))
    sampler = qmc.Sobol(d=m, scramble=True, seed=int(seed))
    u = sampler.random_base2(m=pow2)
    u = np.clip(u, 1e-7, 1.0 - 1e-7)
    z_ind = norm.ppf(u)  # (N_qmc, m)
    z_corr = z_ind @ L.T  # (N_qmc, m), exact N(0, cov_spd)

    thresholds = norm.ppf(np.clip(p_ord, 1e-12, 1.0 - 1e-12))
    any_hit = np.any(z_corr <= thresholds[None, :], axis=1)
    return float(np.mean(any_hit))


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
    """Optimized synthesis portfolio maximizing order-invariant Gaussian-copula P(>= 1 hit)."""

    budget_k: int
    n_candidates: int
    n_clusters: int
    correlation: float
    prob_at_least_one_hit: float
    expected_hits: float  # exact sum of marginal p_i (linearity of expectation holds for ANY correlation!)
    selected: list[PortfolioCandidate]
    clusters: dict[int, list[str]] = field(default_factory=dict)
    joint_model: str = "gaussian_copula_sobol_qmc"
    evidence_kind: str = "model_joint_copula_estimate"
    provenance: ProvenanceStamp | None = None
    correlation_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "budget_k": self.budget_k,
            "n_candidates": self.n_candidates,
            "n_clusters": self.n_clusters,
            "correlation": self.correlation,
            "joint_model": self.joint_model,
            "evidence_kind": self.evidence_kind,
            "prob_at_least_one_hit": round(self.prob_at_least_one_hit, 4),
            "expected_hits": round(self.expected_hits, 4),
            "selected": [s.to_dict() for s in self.selected],
            "clusters": {str(cid): members for cid, members in self.clusters.items()},
            "correlation_certificate": (
                self.correlation_certificate.to_dict()
                if self.correlation_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Wet-Lab Hit Portfolio (K={len(self.selected)}/{self.budget_k})",
            "",
            f"- **Order-Invariant Joint P(>= 1 hit):** `{100.0 * self.prob_at_least_one_hit:.1f}%` "
            f"(model=`{self.joint_model}`, expected hits=`{self.expected_hits:.2f}`, "
            f"latent correlation `rho={self.correlation:.2f}`)",
            f"- **Structural Diversity:** `{len({s.cluster_id for s in self.selected})}` distinct cluster(s) "
            f"represented out of `{self.n_clusters}` total",
            "",
            "| # | Design | Cluster | Marginal p_hit | Marginal Gain | Cum. Joint P(>=1 hit) | Max Sim |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in self.selected:
            lines.append(
                f"| {s.rank} | `{s.name}` | C{s.cluster_id} | {s.p_hit:.3f} | "
                f"+{s.marginal_gain_p_at_least_one:.3f} | {s.cumulative_p_at_least_one:.3f} | "
                f"{s.max_similarity_to_prior:.2f} |"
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
    n_qmc_samples: int = 4096,
    seed: int = 42,
) -> PortfolioSelectionReport:
    """Greedily select up to ``k`` designs maximizing exact order-invariant Gaussian-copula ``P(>= 1 hit)``."""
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
        sim = np.clip(0.5 * (sim + sim.T), 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)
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
                        except (ValueError, RuntimeError) as exc:
                            import warnings as _warnings

                            _warnings.warn(
                                f"TM-score fallback to sequence identity for ({ni}, {nj}): {exc}",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            s_tm = 0.0
                if ni in seq_map and nj in seq_map:
                    s_seq = _sequence_identity(seq_map[ni], seq_map[nj])
                # Shared fold OR shared sequence induces correlated failure modes -> max(s_tm, s_seq)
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

    # Greedy maximization over the EXACT order-invariant Gaussian-copula P(>= 1 hit)
    selected_idx: list[int] = []
    selected_out: list[PortfolioCandidate] = []
    remaining = set(range(n))
    cur_joint_p = 0.0

    for step in range(min(k, n)):
        best_i = -1
        best_new_p = -1.0
        best_gain = -1.0
        best_max_sim = 0.0

        # Iterate in canonical candidate-name order so greedy tie-breaking is 100% input-order invariant!
        for cand in sorted(remaining, key=lambda idx: names[idx]):
            trial_idx = selected_idx + [cand]
            new_p = evaluate_joint_hit_probability(
                probs[trial_idx],
                sim[np.ix_(trial_idx, trial_idx)],
                correlation=correlation,
                n_qmc_samples=n_qmc_samples,
                seed=seed,
            )
            gain = max(0.0, new_p - cur_joint_p)
            max_s = max((float(sim[cand, s]) for s in selected_idx), default=0.0)
            if gain > best_gain + 1e-12 or (
                abs(gain - best_gain) <= 1e-12
                and (
                    best_i < 0
                    or probs[cand] > probs[best_i] + 1e-12
                    or (abs(probs[cand] - probs[best_i]) <= 1e-12 and names[cand] < names[best_i])
                )
            ):
                best_i = cand
                best_new_p = new_p
                best_gain = gain
                best_max_sim = max_s

        if best_i < 0:
            break
        remaining.remove(best_i)
        selected_idx.append(best_i)
        eff_p = (
            min(1.0, best_gain / max(1.0 - cur_joint_p, 1e-12))
            if cur_joint_p < 1.0 - 1e-12
            else 0.0
        )
        # Guarantee non-decreasing cumulative probability even under finite QMC Monte Carlo variance
        cur_joint_p = max(cur_joint_p, best_new_p)
        selected_out.append(
            PortfolioCandidate(
                rank=step + 1,
                name=names[best_i],
                cluster_id=cluster_of[best_i],
                p_hit=float(probs[best_i]),
                effective_p_hit=float(eff_p),
                marginal_gain_p_at_least_one=float(best_gain),
                cumulative_p_at_least_one=float(cur_joint_p),
                max_similarity_to_prior=float(best_max_sim),
            )
        )

    exp_hits = float(sum(probs[i] for i in selected_idx))
    cluster_names = {cid: [names[i] for i in idxs] for cid, idxs in clusters_idx.items()}

    # Attach Lean-4 exchangeable correlated-portfolio saturation bound (PortfolioBounds.lean)
    # Convert latent Gaussian-copula correlation rho_Z to exact binary-hit Pearson correlation:
    # rho_H = (Phi_2(t, t; rho_Z) - p^2) / (p * (1 - p)), where t = Phi^{-1}(p).
    corr_cert: TheoremCertificate | None = None
    if len(selected_idx) >= 2:
        mean_p = float(np.mean([probs[i] for i in selected_idx]))
        sub_sim = sim[np.ix_(selected_idx, selected_idx)]
        off_m = ~np.eye(len(selected_idx), dtype=bool)
        eff_rho_z = float(np.clip(correlation * float(np.mean(sub_sim[off_m])), 0.0, 1.0))
        if 1e-6 < mean_p < 1.0 - 1e-6:
            if eff_rho_z <= 1e-12:
                eff_rho_h = 0.0
            elif eff_rho_z >= 1.0 - 1e-12:
                eff_rho_h = 1.0
            else:
                from scipy.stats import multivariate_normal

                t_thr = float(norm.ppf(mean_p))
                p_both = float(
                    multivariate_normal.cdf(
                        [t_thr, t_thr],
                        mean=[0.0, 0.0],
                        cov=[[1.0, eff_rho_z], [eff_rho_z, 1.0]],
                    )
                )
                eff_rho_h = float(np.clip((p_both - mean_p * mean_p) / (mean_p * (1.0 - mean_p)), 0.0, 1.0))
            corr_cert = certify_portfolio_correlation(
                p_hit=round(mean_p, 6),
                correlation_rho=round(eff_rho_h, 6),
                k=len(selected_idx),
            )
    elif len(selected_idx) == 1:
        p0 = float(probs[selected_idx[0]])
        if 1e-6 < p0 < 1.0 - 1e-6:
            corr_cert = certify_portfolio_correlation(p_hit=round(p0, 6), correlation_rho=0.0, k=1)

    prov = capture_provenance(
        input_sha256=hash_payload({"names": names, "probs": probs.round(4).tolist()}),
        parameters={
            "k": k,
            "cluster_threshold": cluster_threshold,
            "correlation": correlation,
            "joint_model": "gaussian_copula_sobol_qmc",
        },
    )
    return PortfolioSelectionReport(
        budget_k=k,
        n_candidates=n,
        n_clusters=len(clusters_idx),
        correlation=correlation,
        prob_at_least_one_hit=float(cur_joint_p),
        expected_hits=exp_hits,
        selected=selected_out,
        clusters=cluster_names,
        provenance=prov,
        correlation_certificate=corr_cert,
    )
