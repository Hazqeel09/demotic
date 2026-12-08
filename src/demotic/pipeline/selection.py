"""MS-28: Certified Diverse MIS + Gaussian-Copula Orderable Portfolio (`demotic.pipeline.selection`, Layer 63).

Unifies Chaperone's conflict-graph diversity selection with Demotic's exact physics & formal
verification:
1. **Hard structure-provenance guard**: refuses to mix raw generator coordinates with
   oracle/physics-verified structures unless every candidate carries ``required_structure_steps``.
2. **Exact global sequence identity (Needleman-Wunsch BLOSUM62)** + optional **TM-score**
   structural similarity conflict graph solved via a deterministic quality-weighted
   minimum-degree Maximum Independent Set (MIS) heuristic — mathematically guaranteeing
   every selected pair obeys ``seq_id <= max_seq_identity`` (and ``tm <= max_tm_score``).
3. **Fail-loud shortfall guard**: when ``require_target=True`` and the screened pool cannot
   support ``target_count`` independent designs, raises ``ValueError`` instead of silently
   returning an undersized synthesis order.
4. **GPU noise-floor tie/ambiguity audit**: flags pairs whose score gap is below
   ``2 * noise_floor`` so CUDA scatter drift is never mistaken for a real ranking winner.
5. **Exact order-invariant Gaussian-Copula joint hit probability** + **Lean-4
   ``PortfolioCopula.lean`` correlation saturation certificate**.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.pipeline.blocks import DesignBlock, DesignRow, DesignTable
from demotic.theorems import TheoremCertificate, certify_portfolio_correlation
from demotic.validation.funnel import evaluate_joint_hit_probability


@dataclass(frozen=True)
class OrderableCandidate:
    """One selected design in a certified diverse synthesis portfolio."""

    rank: int
    design_id: str
    sequence: str
    metric_value: float
    p_hit: float
    structure_path: str | None
    step_provenance: tuple[str, ...]
    max_seq_identity_to_selected: float
    max_tm_to_selected: float | None
    marginal_gain_p_at_least_one: float
    cumulative_p_at_least_one: float
    noise_ambiguous_with: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "design_id": self.design_id,
            "sequence": self.sequence,
            "metric_value": round(self.metric_value, 6),
            "p_hit": round(self.p_hit, 6),
            "structure_path": self.structure_path,
            "step_provenance": list(self.step_provenance),
            "max_seq_identity_to_selected": round(self.max_seq_identity_to_selected, 6),
            "max_tm_to_selected": (
                round(self.max_tm_to_selected, 6) if self.max_tm_to_selected is not None else None
            ),
            "marginal_gain_p_at_least_one": round(self.marginal_gain_p_at_least_one, 6),
            "cumulative_p_at_least_one": round(self.cumulative_p_at_least_one, 6),
            "noise_ambiguous_with": list(self.noise_ambiguous_with),
        }


@dataclass(frozen=True)
class OrderablePortfolioReport(DemoticReport):
    """Proof-carrying certified diverse synthesis portfolio report (MS-28)."""

    n_input: int
    n_eligible: int
    n_selected: int
    target_count: int | None
    metric_col: str
    direction: Literal["min", "max"]
    max_seq_identity: float
    max_tm_score: float | None
    required_structure_steps: tuple[str, ...]
    provenance_guard_passed: bool
    joint_prob_at_least_one_hit: float
    expected_hits: float
    correlation: float
    max_selected_pairwise_seq_identity: float
    max_selected_pairwise_tm_score: float | None
    noise_ambiguous_pairs: tuple[tuple[str, str, float], ...]
    correlation_certificate: TheoremCertificate
    selected: tuple[OrderableCandidate, ...]
    selected_table: DesignTable
    dropped_counts: dict[str, int]
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n_input": self.n_input,
            "n_eligible": self.n_eligible,
            "n_selected": self.n_selected,
            "target_count": self.target_count,
            "metric_col": self.metric_col,
            "direction": self.direction,
            "max_seq_identity": self.max_seq_identity,
            "max_tm_score": self.max_tm_score,
            "required_structure_steps": list(self.required_structure_steps),
            "provenance_guard_passed": self.provenance_guard_passed,
            "joint_prob_at_least_one_hit": round(self.joint_prob_at_least_one_hit, 6),
            "expected_hits": round(self.expected_hits, 6),
            "correlation": self.correlation,
            "max_selected_pairwise_seq_identity": round(self.max_selected_pairwise_seq_identity, 6),
            "max_selected_pairwise_tm_score": (
                round(self.max_selected_pairwise_tm_score, 6)
                if self.max_selected_pairwise_tm_score is not None
                else None
            ),
            "noise_ambiguous_pairs": [
                [a, b, round(diff, 6)] for a, b, diff in self.noise_ambiguous_pairs
            ],
            "correlation_certificate": self.correlation_certificate.to_dict(),
            "selected": [c.to_dict() for c in self.selected],
            "selected_table": self.selected_table.to_records(),
            "dropped_counts": dict(self.dropped_counts),
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def _global_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Exact Needleman-Wunsch BLOSUM62 global sequence identity in ``[0, 1]``."""
    a = "".join(ch for ch in seq_a.strip().upper() if ch.isalpha())
    b = "".join(ch for ch in seq_b.strip().upper() if ch.isalpha())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    import biotite.sequence as seq
    import biotite.sequence.align as align

    # Sanitize non-standard letters to X so ProteinSequence never fails on selenomethionine etc.
    std = set("ACDEFGHIKLMNPQRSTVWYX")
    sa = seq.ProteinSequence("".join(c if c in std else "X" for c in a))
    sb = seq.ProteinSequence("".join(c if c in std else "X" for c in b))
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    alns = align.align_optimal(sa, sb, matrix, gap_penalty=(-10, -1), terminal_penalty=True)
    return float(align.get_sequence_identity(alns[0], mode="all"))


def compute_pairwise_seq_identity(sequences: Sequence[str]) -> np.ndarray:
    """Compute exact symmetric ``[N, N]`` Needleman-Wunsch BLOSUM62 identity matrix."""
    n = len(sequences)
    mat = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ident = _global_sequence_identity(sequences[i], sequences[j])
            mat[i, j] = ident
            mat[j, i] = ident
    return mat


def _compute_pairwise_tm_matrix(paths: Sequence[str | None]) -> np.ndarray:
    """Compute symmetric ``[N, N]`` TM-score matrix across structure paths."""
    from demotic.analysis.metrics import compute_tm_score
    from demotic.core.pose import Pose

    n = len(paths)
    mat = np.eye(n, dtype=np.float64)
    poses: list[Pose | None] = [
        Pose.from_file(p, device="cpu") if p is not None else None for p in paths
    ]
    for i in range(n):
        for j in range(i + 1, n):
            pi, pj = poses[i], poses[j]
            val = 0.0 if pi is None or pj is None else float(compute_tm_score(pi, pj))
            mat[i, j] = val
            mat[j, i] = val
    return mat


def _solve_quality_mis(
    quality_order: Sequence[int],
    conflict_adj: Sequence[set[int]],
    *,
    target_count: int | None,
) -> list[int]:
    """Deterministic quality-prioritized independent set with min-degree tie-aware pruning.

    Because greedy in pure quality order can get trapped by a single high-degree hub, we run
    both (a) strict quality-first greedy and (b) min-residual-degree with quality tie-break
    (maximizing independent set cardinality), then pick the solution that achieves
    ``target_count`` (if requested) with best total quality rank, or strictly larger size if
    quality-first fell short of ``target_count``.
    """
    rank_of = {idx: r for r, idx in enumerate(quality_order)}

    # Strategy A: strict quality-first greedy
    sel_a: list[int] = []
    blocked_a: set[int] = set()
    for idx in quality_order:
        if idx in blocked_a:
            continue
        sel_a.append(idx)
        blocked_a.add(idx)
        blocked_a.update(conflict_adj[idx])
        if target_count is not None and len(sel_a) >= target_count:
            break

    # Strategy B: min-residual-degree MIS (maximizes capacity when conflicts are dense)
    active: set[int] = set(quality_order)
    sel_b: list[int] = []
    while active:
        pick = min(
            active,
            key=lambda u: (len(conflict_adj[u] & active), rank_of[u]),
        )
        sel_b.append(pick)
        active.discard(pick)
        active.difference_update(conflict_adj[pick])
    sel_b.sort(key=lambda u: rank_of[u])
    if target_count is not None and len(sel_b) > target_count:
        sel_b = sel_b[:target_count]

    if target_count is not None:
        if len(sel_a) >= target_count:
            return sel_a[:target_count]
        if len(sel_b) > len(sel_a):
            return sel_b[:target_count]
        return sel_a
    # Without target_count, prefer higher cardinality; break ties by better summed quality rank
    if len(sel_b) > len(sel_a):
        return sel_b
    if len(sel_a) > len(sel_b):
        return sel_a
    return sel_a if sum(rank_of[u] for u in sel_a) <= sum(rank_of[u] for u in sel_b) else sel_b


def _infer_marginal_p_hit(
    metric_values: Sequence[float],
    *,
    direction: Literal["min", "max"],
    explicit_p_hits: Sequence[float | None],
) -> list[float]:
    """Use calibrated ``p_hit`` column when supplied, else rank-monotone logistic prior in (0.05, 0.70)."""
    if all(p is not None for p in explicit_p_hits):
        out: list[float] = []
        for p in explicit_p_hits:
            pv = float(p) if p is not None else 0.1
            if not math.isfinite(pv) or not (0.0 <= pv <= 1.0):
                raise ValueError(f"p_hit must lie in [0, 1]; got {pv!r}.")
            out.append(max(1e-6, min(1.0 - 1e-6, pv)))
        return out

    vals = np.asarray(metric_values, dtype=np.float64)
    signed = -vals if direction == "min" else vals
    med = float(np.median(signed))
    scale = float(np.std(signed))
    if scale < 1e-9:
        return [0.25 for _ in metric_values]
    probs: list[float] = []
    for s in signed.tolist():
        z = max(-4.0, min(4.0, (s - med) / scale))
        # Calibrated conservative binder prior centered around 0.25 in [0.05, 0.65]
        p = 0.05 + 0.60 / (1.0 + math.exp(-z))
        probs.append(p)
    return probs


def select_certified_diverse_portfolio(
    table: DesignTable,
    *,
    metric_col: str = "total_score_reu",
    direction: Literal["min", "max"] = "min",
    max_seq_identity: float = 0.50,
    max_tm_score: float | None = None,
    target_count: int | None = None,
    required_structure_steps: Sequence[str] = (),
    require_target: bool = False,
    noise_floor_col: str | None = "cuda_noise_floor_reu",
    p_hit_col: str | None = None,
    correlation: float = 0.50,
    deduplicate_exact_sequences: bool = True,
) -> OrderablePortfolioReport:
    """Select an order-ready, conflict-free diverse portfolio with Gaussian-copula & Lean-4 proofs.

    Args:
        table: Input ``DesignTable`` of candidate designs.
        metric_col: Numeric metric column to optimize.
        direction: ``"min"`` (lower is better, e.g. energy) or ``"max"`` (higher is better).
        max_seq_identity: Strict upper bound on pairwise Needleman-Wunsch sequence identity
            in ``[0, 1]`` for every pair in the selected portfolio.
        max_tm_score: Optional strict upper bound on pairwise TM-score in ``(0, 1]``.
        target_count: Desired portfolio size ``K`` (``None`` selects maximum independent set).
        required_structure_steps: Mandatory upstream provenance steps (e.g. ``("tmol_physics",)``);
            raises ``ValueError`` if ANY row in ``table`` lacks them.
        require_target: If ``True`` and fewer than ``target_count`` independent designs exist,
            raise ``ValueError`` instead of silently returning an undersized portfolio.
        noise_floor_col: Optional numeric column holding per-pose CUDA noise floor (REU) to
            flag noise-ambiguous adjacent pairs.
        p_hit_col: Optional calibrated marginal hit probability column in ``[0, 1]``.
        correlation: Latent Gaussian-copula failure correlation ``rho in [0, 1]``.
        deduplicate_exact_sequences: Keep only the highest-quality design per identical sequence
            before solving the conflict graph.

    Returns:
        ``OrderablePortfolioReport`` containing the selected ``DesignTable``, exact pairwise
        diversity verification, noise-ambiguity audit, Gaussian-copula joint hit probability,
        and Lean-4 ``PortfolioCopula.lean`` saturation certificate.
    """
    if direction not in ("min", "max"):
        raise ValueError(f"direction must be 'min' or 'max'; got {direction!r}.")
    if not (0.0 <= max_seq_identity <= 1.0):
        raise ValueError(f"max_seq_identity must lie in [0, 1]; got {max_seq_identity}.")
    if max_tm_score is not None and not (0.0 < max_tm_score <= 1.0):
        raise ValueError(f"max_tm_score must lie in (0, 1]; got {max_tm_score}.")
    if target_count is not None and target_count < 1:
        raise ValueError(f"target_count must be >= 1; got {target_count}.")
    if not (0.0 <= correlation <= 1.0):
        raise ValueError(f"correlation must lie in [0, 1]; got {correlation}.")

    # 1. Hard structure provenance guard (never silently mix generator & oracle coordinates!)
    req_steps = tuple(s.strip() for s in required_structure_steps if s.strip())
    table.require_structure_steps(*req_steps)

    dropped: dict[str, int] = {
        "missing_or_nonfinite_metric": 0,
        "missing_sequence": 0,
        "exact_sequence_duplicate": 0,
        "conflict_pruned": 0,
    }

    # 2. Extract eligible rows with finite metric & sequence
    eligible: list[tuple[DesignRow, float]] = []
    for r in table.rows:
        raw = r.metrics.get(metric_col)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            dropped["missing_or_nonfinite_metric"] += 1
            continue
        val = float(raw)
        if not math.isfinite(val):
            dropped["missing_or_nonfinite_metric"] += 1
            continue
        seq_str = r.sequence.strip().upper()
        if not seq_str:
            dropped["missing_sequence"] += 1
            continue
        eligible.append((r, val))

    if not eligible:
        raise ValueError(
            f"No eligible designs in table for metric_col={metric_col!r} (dropped={dropped})."
        )

    # Sort deterministically by quality
    eligible.sort(key=lambda item: (item[1] if direction == "min" else -item[1], item[0].design_id))

    if deduplicate_exact_sequences:
        deduped: list[tuple[DesignRow, float]] = []
        seen_seq: set[str] = set()
        for r, val in eligible:
            key = r.sequence.strip().upper()
            if key in seen_seq:
                dropped["exact_sequence_duplicate"] += 1
                continue
            seen_seq.add(key)
            deduped.append((r, val))
        eligible = deduped

    n_elig = len(eligible)
    seqs = [r.sequence.strip().upper() for r, _ in eligible]
    seq_mat = compute_pairwise_seq_identity(seqs)
    tm_mat: np.ndarray | None = None
    if max_tm_score is not None:
        tm_mat = _compute_pairwise_tm_matrix([r.latest_path for r, _ in eligible])

    # 3. Build conflict graph and solve quality-prioritized MIS
    conflict_adj: list[set[int]] = [set() for _ in range(n_elig)]
    for i in range(n_elig):
        for j in range(i + 1, n_elig):
            seq_conflict = bool(seq_mat[i, j] > max_seq_identity + 1e-12)
            tm_conflict = bool(
                tm_mat is not None
                and max_tm_score is not None
                and tm_mat[i, j] > max_tm_score + 1e-12
            )
            if seq_conflict or tm_conflict:
                conflict_adj[i].add(j)
                conflict_adj[j].add(i)

    selected_idx = _solve_quality_mis(
        list(range(n_elig)),
        conflict_adj,
        target_count=target_count,
    )
    dropped["conflict_pruned"] = n_elig - len(selected_idx)

    if require_target and target_count is not None and len(selected_idx) < target_count:
        raise ValueError(
            f"Undersized independent portfolio: requested target_count={target_count}, "
            f"but only {len(selected_idx)} conflict-free design(s) exist out of {n_elig} eligible "
            f"(max_seq_identity={max_seq_identity}, max_tm_score={max_tm_score})."
        )

    # 4. Audit GPU noise-floor ambiguities among selected designs
    noise_floors: list[float] = []
    for i in selected_idx:
        row = eligible[i][0]
        nf = 0.0
        if noise_floor_col is not None:
            raw_nf = row.metrics.get(noise_floor_col)
            if (
                isinstance(raw_nf, (int, float))
                and not isinstance(raw_nf, bool)
                and math.isfinite(float(raw_nf))
            ):
                nf = max(0.0, float(raw_nf))
        noise_floors.append(nf)

    ambiguous_pairs: list[tuple[str, str, float]] = []
    ambiguous_by_id: dict[str, list[str]] = {eligible[i][0].design_id: [] for i in selected_idx}
    for a_pos in range(len(selected_idx)):
        ia = selected_idx[a_pos]
        ra, va = eligible[ia]
        for b_pos in range(a_pos + 1, len(selected_idx)):
            ib = selected_idx[b_pos]
            rb, vb = eligible[ib]
            combined_nf = max(noise_floors[a_pos], noise_floors[b_pos])
            gap = abs(va - vb)
            if combined_nf > 0.0 and gap <= 2.0 * combined_nf:
                ambiguous_pairs.append((ra.design_id, rb.design_id, gap))
                ambiguous_by_id[ra.design_id].append(rb.design_id)
                ambiguous_by_id[rb.design_id].append(ra.design_id)

    # 5. Compute exact order-invariant Gaussian-copula joint hit probability + Lean-4 certificate
    explicit_ps: list[float | None] = []
    for i in selected_idx:
        row = eligible[i][0]
        if p_hit_col is not None and p_hit_col in row.metrics:
            raw_p = row.metrics[p_hit_col]
            if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
                explicit_ps.append(float(raw_p))
            else:
                explicit_ps.append(None)
        else:
            explicit_ps.append(None)

    sel_metrics = [eligible[i][1] for i in selected_idx]
    sel_probs = _infer_marginal_p_hit(sel_metrics, direction=direction, explicit_p_hits=explicit_ps)

    n_sel = len(selected_idx)
    sim_sub = np.eye(n_sel, dtype=np.float64)
    max_pair_seq = 0.0
    max_pair_tm: float | None = 0.0 if tm_mat is not None else None
    for a in range(n_sel):
        for b in range(a + 1, n_sel):
            s_val = float(seq_mat[selected_idx[a], selected_idx[b]])
            if s_val > max_pair_seq:
                max_pair_seq = s_val
            if tm_mat is not None:
                t_val = float(tm_mat[selected_idx[a], selected_idx[b]])
                if max_pair_tm is not None and t_val > max_pair_tm:
                    max_pair_tm = t_val
                comb_sim = max(s_val, t_val)
            else:
                comb_sim = s_val
            sim_sub[a, b] = comb_sim
            sim_sub[b, a] = comb_sim

    # Evaluate cumulative joint probability cleanly for each selected prefix
    cum_probs: list[float] = []
    for k in range(1, n_sel + 1):
        p_joint_k = float(
            evaluate_joint_hit_probability(
                sel_probs[:k],
                sim_sub[:k, :k],
                correlation=correlation,
            )
        )
        cum_probs.append(p_joint_k)

    joint_p = cum_probs[-1] if cum_probs else 0.0
    expected_hits = float(sum(sel_probs))
    mean_p = expected_hits / float(max(1, n_sel))
    off_diag_sims = [float(sim_sub[a, b]) for a in range(n_sel) for b in range(a + 1, n_sel)]
    eff_rho = correlation * (float(np.mean(off_diag_sims)) if off_diag_sims else 0.0)
    corr_cert = certify_portfolio_correlation(
        p_hit=max(1e-4, min(0.9999, mean_p)),
        correlation_rho=max(0.0, min(0.9999, eff_rho)),
        k=max(1, n_sel),
    )

    candidates: list[OrderableCandidate] = []
    selected_rows: list[DesignRow] = []
    prev_cum = 0.0
    for pos, idx in enumerate(selected_idx):
        row, mval = eligible[idx]
        max_s_other = max(
            (float(seq_mat[idx, selected_idx[o]]) for o in range(n_sel) if o != pos),
            default=0.0,
        )
        max_tm_other = (
            max(
                (float(tm_mat[idx, selected_idx[o]]) for o in range(n_sel) if o != pos),
                default=0.0,
            )
            if tm_mat is not None
            else None
        )
        cum_p = cum_probs[pos]
        marg_gain = max(0.0, cum_p - prev_cum)
        prev_cum = cum_p
        candidates.append(
            OrderableCandidate(
                rank=pos + 1,
                design_id=row.design_id,
                sequence=row.sequence,
                metric_value=mval,
                p_hit=sel_probs[pos],
                structure_path=row.latest_path,
                step_provenance=row.step_names,
                max_seq_identity_to_selected=max_s_other,
                max_tm_to_selected=max_tm_other,
                marginal_gain_p_at_least_one=marg_gain,
                cumulative_p_at_least_one=cum_p,
                noise_ambiguous_with=tuple(ambiguous_by_id[row.design_id]),
            )
        )
        selected_rows.append(
            row.with_update(
                add_metrics={
                    "portfolio_rank": pos + 1,
                    "portfolio_p_hit": round(sel_probs[pos], 6),
                    "portfolio_marginal_gain": round(marg_gain, 6),
                    "portfolio_max_seq_identity": round(max_s_other, 6),
                }
            )
        )

    selected_table = DesignTable(
        selected_rows,
        metadata={
            **table.metadata,
            "portfolio_metric_col": metric_col,
            "portfolio_joint_p_hit": round(joint_p, 6),
        },
    )
    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "select_certified_diverse_portfolio",
            "metric_col": metric_col,
            "direction": direction,
            "max_seq_identity": max_seq_identity,
            "max_tm_score": max_tm_score,
            "target_count": target_count,
            "n_selected": n_sel,
            "correlation": correlation,
        },
    )
    summary = (
        f"MS-28 certified diverse portfolio: selected {n_sel}/{n_elig} eligible "
        f"(from {len(table)} input) optimizing {direction}({metric_col}) with "
        f"max pairwise seq_id={max_pair_seq:.3f} <= {max_seq_identity:.3f}, "
        f"joint P(>=1 hit)={joint_p:.3f} (rho={correlation:.2f}, "
        f"Lean-4 verdict={corr_cert.verdict}), "
        f"noise-ambiguous pairs={len(ambiguous_pairs)}."
    )
    return OrderablePortfolioReport(
        n_input=len(table),
        n_eligible=n_elig,
        n_selected=n_sel,
        target_count=target_count,
        metric_col=metric_col,
        direction=direction,
        max_seq_identity=max_seq_identity,
        max_tm_score=max_tm_score,
        required_structure_steps=req_steps,
        provenance_guard_passed=True,
        joint_prob_at_least_one_hit=round(joint_p, 6),
        expected_hits=round(expected_hits, 6),
        correlation=correlation,
        max_selected_pairwise_seq_identity=round(max_pair_seq, 6),
        max_selected_pairwise_tm_score=(round(max_pair_tm, 6) if max_pair_tm is not None else None),
        noise_ambiguous_pairs=tuple(ambiguous_pairs),
        correlation_certificate=corr_cert,
        selected=tuple(candidates),
        selected_table=selected_table,
        dropped_counts=dropped,
        provenance=prov,
        summary=summary,
    )


class DemoticSelectBlock(DesignBlock):
    """Composable ``DesignBlock`` wrapping MS-28 ``select_certified_diverse_portfolio``."""

    def __init__(
        self,
        *,
        metric_col: str = "total_score_reu",
        direction: Literal["min", "max"] = "min",
        max_seq_identity: float = 0.50,
        max_tm_score: float | None = None,
        target_count: int | None = None,
        required_structure_steps: Sequence[str] = (),
        require_target: bool = False,
        correlation: float = 0.50,
        step_name: str = "certified_select",
    ) -> None:
        self.name = step_name
        self.metric_col = metric_col
        self.direction: Literal["min", "max"] = direction
        self.max_seq_identity = max_seq_identity
        self.max_tm_score = max_tm_score
        self.target_count = target_count
        self.required_structure_steps = tuple(required_structure_steps)
        self.require_target = require_target
        self.correlation = correlation
        self.last_report: OrderablePortfolioReport | None = None

    def config_dict(self) -> dict[str, object]:
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "metric_col": self.metric_col,
            "direction": self.direction,
            "max_seq_identity": self.max_seq_identity,
            "max_tm_score": self.max_tm_score,
            "target_count": self.target_count,
            "required_structure_steps": list(self.required_structure_steps),
            "require_target": self.require_target,
            "correlation": self.correlation,
        }

    def run(self, table: DesignTable) -> DesignTable:
        rep = select_certified_diverse_portfolio(
            table,
            metric_col=self.metric_col,
            direction=self.direction,
            max_seq_identity=self.max_seq_identity,
            max_tm_score=self.max_tm_score,
            target_count=self.target_count,
            required_structure_steps=self.required_structure_steps,
            require_target=self.require_target,
            correlation=self.correlation,
        )
        self.last_report = rep
        return rep.selected_table
