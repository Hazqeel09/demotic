"""Orthogonal All-Atom Physics Multi-Model Reranker & De-Correlated Selector (`demotic.pipeline.orthogonal_selector`, Layer 6).

Directly addresses the empirical correlated-predictor ceiling documented in multi-model structural
campaigns (e.g. AlphaFold3, OpenDDE v2, Protenix, Boltz-2, Chai-1 sharing 0.95-0.97 error
correlation while the per-case Oracle Best-of-N sits materially higher):

Rather than ensembling another correlated neural predictor from the same co-evolution manifold,
``OrthogonalPhysicsSelector`` evaluates an **independent all-atom physical & geometric stream**:
1. Rosetta ``beta2016`` per-residue energy (and optional OpenMM AMBER/GBn2 or MLIP energy),
2. MolProbity clashscore & severe steric overlap count (>= 1.0 A),
3. Backbone kinematics (CA bond RMSD, CA clashes, L-chirality fraction),
4. Ramachandran backbone quality (favored % & outlier %),
5. Optional protein-protein interface physics (Connolly Sc, dG_separated, delta_unsat_hbonds).

Hard physical feasibility gates reject hallucinated high-confidence structures with broken bonds,
inverted chirality, or severe clashes BEFORE ranking, while an explicit correlation audit
quantifies how orthogonal the physics stream is to the neural confidence stream (backed by
Lean-4 ``PortfolioBounds.lean`` / ``EnsembleBlend.lean`` certificates) and emits OpenBox
causal explanations of why the winning candidate defeated each rival.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from demotic.analysis.interface import InterfaceAnalyzer
from demotic.analysis.metrics import compute_clashscore, compute_ramachandran
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.scoring.openmm_scoring import OpenMMScoreFunction
from demotic.scoring.score_function import ScoreFunction, get_fa_scorefxn
from demotic.steer.kinematics import check_backbone_kinematics
from demotic.theorems import (
    TheoremCertificate,
    certify_ensemble_diversity,
    certify_portfolio_correlation,
    tag_certificate_input_epistemics,
)


@dataclass(frozen=True)
class CandidatePhysicsProfile:
    """Measured orthogonal all-atom physics, feasibility, and combined rank for one model candidate."""

    candidate_id: str
    source_model: str
    feasible: bool
    failure_reasons: tuple[str, ...]
    neural_confidence: float | None
    beta2016_per_res_reu: float
    openmm_per_res_kcal: float | None
    clashscore: float
    severe_clashes_1A: int
    ca_bond_rmsd_A: float
    l_chirality_fraction: float | None
    rama_favored_pct: float
    rama_outlier_pct: float
    interface_sc: float | None
    interface_dg_reu: float | None
    interface_dbuns: int | None
    physics_quality_score: float
    combined_selection_score: float
    rank: int
    rejection_explanation: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "source_model": self.source_model,
            "rank": self.rank,
            "feasible": self.feasible,
            "failure_reasons": list(self.failure_reasons),
            "neural_confidence": None
            if self.neural_confidence is None
            else round(self.neural_confidence, 5),
            "beta2016_per_res_reu": round(self.beta2016_per_res_reu, 4),
            "openmm_per_res_kcal": None
            if self.openmm_per_res_kcal is None
            else round(self.openmm_per_res_kcal, 4),
            "clashscore": round(self.clashscore, 3),
            "severe_clashes_1A": self.severe_clashes_1A,
            "ca_bond_rmsd_A": round(self.ca_bond_rmsd_A, 5),
            "l_chirality_fraction": None
            if self.l_chirality_fraction is None
            else round(self.l_chirality_fraction, 5),
            "rama_favored_pct": round(self.rama_favored_pct, 2),
            "rama_outlier_pct": round(self.rama_outlier_pct, 2),
            "interface_sc": None if self.interface_sc is None else round(self.interface_sc, 4),
            "interface_dg_reu": None
            if self.interface_dg_reu is None
            else round(self.interface_dg_reu, 3),
            "interface_dbuns": self.interface_dbuns,
            "physics_quality_score": round(self.physics_quality_score, 4),
            "combined_selection_score": round(self.combined_selection_score, 4),
            "rejection_explanation": self.rejection_explanation,
        }


@dataclass(frozen=True)
class OrthogonalSelectionReport:
    """OpenBox multi-model orthogonal physics reranking report with de-correlation audit."""

    winner_id: str
    winner_source_model: str
    winner_feasible: bool
    n_candidates: int
    n_feasible: int
    neural_top1_id: str | None
    overturned_neural_top1: bool
    neural_physics_pearson_r: float | None
    neural_physics_spearman_rho: float | None
    physics_stream_orthogonal: bool
    profiles: tuple[CandidatePhysicsProfile, ...]
    winner_vs_rivals: tuple[str, ...]
    correlation_certificate: TheoremCertificate
    diversity_certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "winner_id": self.winner_id,
            "winner_source_model": self.winner_source_model,
            "winner_feasible": self.winner_feasible,
            "n_candidates": self.n_candidates,
            "n_feasible": self.n_feasible,
            "neural_top1_id": self.neural_top1_id,
            "overturned_neural_top1": self.overturned_neural_top1,
            "neural_physics_pearson_r": None
            if self.neural_physics_pearson_r is None
            else round(self.neural_physics_pearson_r, 4),
            "neural_physics_spearman_rho": None
            if self.neural_physics_spearman_rho is None
            else round(self.neural_physics_spearman_rho, 4),
            "physics_stream_orthogonal": self.physics_stream_orthogonal,
            "profiles": [p.to_dict() for p in self.profiles],
            "winner_vs_rivals": list(self.winner_vs_rivals),
            "correlation_certificate": self.correlation_certificate.to_dict(),
            "diversity_certificate": self.diversity_certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _safe_zscore(
    values: np.ndarray,
    *,
    higher_is_better: bool = True,
    ref_mask: np.ndarray | None = None,
) -> np.ndarray:
    if values.size == 0:
        return values
    ref = values[ref_mask] if (ref_mask is not None and int(np.sum(ref_mask)) >= 2) else values
    std = float(np.std(ref))
    if std < 1e-9:
        std = float(np.std(values))
        if std < 1e-9:
            return np.zeros_like(values, dtype=np.float64)
        mean = float(np.mean(values))
    else:
        mean = float(np.mean(ref))
    z = np.clip((values - mean) / std, -6.0, 6.0)
    return z if higher_is_better else -z


@dataclass(frozen=True)
class _CandidateEvalRow:
    cid: str
    source_model: str
    feasible: bool
    fails: tuple[str, ...]
    nconf: float | None
    beta: float
    omm: float | None
    clash: float
    n_sev: int
    bond: float
    chiral: float | None
    rama_fav: float
    rama_out: float
    sc: float | None
    dg: float | None
    dbuns: int | None


def rerank_multimodel_candidates(
    candidates: Mapping[str, Pose | str | Path],
    *,
    neural_confidences: Mapping[str, float] | None = None,
    source_models: Mapping[str, str] | None = None,
    interface: str | None = None,
    physics_weight: float = 0.65,
    use_openmm: bool = False,
    max_bond_rmsd_A: float = 0.12,
    min_l_chirality: float = 0.99,
    max_severe_clashes: int = 2,
    max_rama_outlier_pct: float = 8.0,
    device: str = "cpu",
    scorefxn: ScoreFunction | None = None,
) -> OrthogonalSelectionReport:
    """Rerank multi-model structural candidates using an orthogonal all-atom physics stream.

    Hard physical feasibility gates strictly reject broken geometry before ranking, preventing
    hallucinated high-confidence predictions from beating physically valid models.
    """
    if len(candidates) < 2:
        raise ValueError(
            f"rerank_multimodel_candidates requires at least 2 candidates, got {len(candidates)}."
        )
    if not (0.0 <= float(physics_weight) <= 1.0):
        raise ValueError(f"physics_weight must lie in [0, 1], got {physics_weight}.")

    loaded: dict[str, Pose] = {}
    for cid, obj in candidates.items():
        if isinstance(obj, Pose):
            loaded[str(cid)] = obj
        else:
            loaded[str(cid)] = Pose.from_file(
                obj, device=device, allow_chain_breaks=True, name=str(cid)
            )

    first_pose = next(iter(loaded.values()))
    sfxn = scorefxn if scorefxn is not None else get_fa_scorefxn(device=first_pose.device)
    omm_sfxn = OpenMMScoreFunction(solvent="gbn2") if use_openmm else None
    ia_analyzer = (
        InterfaceAnalyzer(
            interface, pack_separated=False, compute_sc=True, compute_packstat_metric=False
        )
        if interface is not None
        else None
    )

    cids = list(loaded.keys())
    raw_rows: list[_CandidateEvalRow] = []
    for cid in cids:
        pose = loaded[cid]
        n_res = max(1, pose.n_residues)
        beta_per_res = float(sfxn(pose)) / float(n_res)
        omm_per_res = (
            float(omm_sfxn.score_breakdown(pose).total_energy.value) / float(n_res)
            if omm_sfxn is not None
            else None
        )
        crep = compute_clashscore(pose, clash_cutoff=0.4, max_report_pairs=500)
        n_sev = sum(1 for _a, _b, ov in crep.worst_clashes if float(ov) >= 1.0)
        kin = check_backbone_kinematics(pose)
        rama = compute_ramachandran(pose)

        sc_val: float | None = None
        dg_val: float | None = None
        dbuns_val: int | None = None
        if ia_analyzer is not None:
            irep = ia_analyzer.analyze(pose)
            sc_val = float(irep.sc_value)
            dg_val = float(irep.dG_separated)
            dbuns_val = int(irep.delta_unsat_hbonds)

        fails: list[str] = []
        if kin.bond_rmsd_A >= max_bond_rmsd_A:
            fails.append(f"ca_bond_rmsd={kin.bond_rmsd_A:.4f} >= {max_bond_rmsd_A}")
        if (
            kin.l_chirality_fraction is not None
            and kin.l_chirality_fraction < min_l_chirality - 1e-9
        ):
            fails.append(f"l_chirality={kin.l_chirality_fraction:.4f} < {min_l_chirality}")
        if n_sev > max_severe_clashes:
            fails.append(f"severe_clashes={n_sev} > {max_severe_clashes}")
        if rama.outlier_pct > max_rama_outlier_pct:
            fails.append(f"rama_outliers={rama.outlier_pct:.1f}% > {max_rama_outlier_pct}%")

        nconf = (
            float(neural_confidences[cid])
            if (neural_confidences is not None and cid in neural_confidences)
            else None
        )
        src = (
            str(source_models[cid]) if (source_models is not None and cid in source_models) else cid
        )
        raw_rows.append(
            _CandidateEvalRow(
                cid=cid,
                source_model=src,
                feasible=len(fails) == 0,
                fails=tuple(fails),
                nconf=nconf,
                beta=beta_per_res,
                omm=omm_per_res,
                clash=float(crep.clashscore),
                n_sev=int(n_sev),
                bond=float(kin.bond_rmsd_A),
                chiral=kin.l_chirality_fraction,
                rama_fav=float(rama.favored_pct),
                rama_out=float(rama.outlier_pct),
                sc=sc_val,
                dg=dg_val,
                dbuns=dbuns_val,
            )
        )

    # Standardize on feasible candidates when >= 2 are feasible so catastrophic infeasible outliers
    # cannot inflate variance and wash out physics resolution among valid finalists.
    feas_mask = np.array([r.feasible for r in raw_rows], dtype=bool)
    z_beta = _safe_zscore(
        np.array([r.beta for r in raw_rows]), higher_is_better=False, ref_mask=feas_mask
    )
    z_clash = _safe_zscore(
        np.array([r.clash for r in raw_rows]), higher_is_better=False, ref_mask=feas_mask
    )
    z_bond = _safe_zscore(
        np.array([r.bond for r in raw_rows]), higher_is_better=False, ref_mask=feas_mask
    )
    z_rama = _safe_zscore(
        np.array([r.rama_fav for r in raw_rows]), higher_is_better=True, ref_mask=feas_mask
    )

    phys_scores = 0.35 * z_beta + 0.30 * z_clash + 0.20 * z_bond + 0.15 * z_rama
    if use_openmm:
        z_omm = _safe_zscore(
            np.array([r.omm if r.omm is not None else 0.0 for r in raw_rows]),
            higher_is_better=False,
            ref_mask=feas_mask,
        )
        phys_scores = 0.75 * phys_scores + 0.25 * z_omm
    if interface is not None:
        z_sc = _safe_zscore(
            np.array([r.sc if r.sc is not None else 0.0 for r in raw_rows]),
            higher_is_better=True,
            ref_mask=feas_mask,
        )
        z_dg = _safe_zscore(
            np.array([r.dg if r.dg is not None else 0.0 for r in raw_rows]),
            higher_is_better=False,
            ref_mask=feas_mask,
        )
        z_db = _safe_zscore(
            np.array([float(r.dbuns) if r.dbuns is not None else 0.0 for r in raw_rows]),
            higher_is_better=False,
            ref_mask=feas_mask,
        )
        phys_scores = 0.65 * phys_scores + 0.15 * z_sc + 0.12 * z_dg + 0.08 * z_db

    # Penalize severe clashes directly on top of z-scores so single-atom blowups cannot hide
    for i, r in enumerate(raw_rows):
        phys_scores[i] -= 1.5 * float(r.n_sev)

    has_neural = all(r.nconf is not None for r in raw_rows)
    pearson_r: float | None = None
    spearman_val: float | None = None
    neural_top1_id: str | None = None

    if has_neural:
        n_arr = np.array(
            [float(r.nconf) for r in raw_rows if r.nconf is not None], dtype=np.float64
        )
        z_neural = _safe_zscore(n_arr, higher_is_better=True, ref_mask=feas_mask)
        comb_scores = float(physics_weight) * phys_scores + (1.0 - float(physics_weight)) * z_neural
        neural_top1_id = raw_rows[int(np.argmax(n_arr))].cid
        if float(np.std(n_arr)) > 1e-9 and float(np.std(phys_scores)) > 1e-9:
            pearson_r = float(np.corrcoef(n_arr, phys_scores)[0, 1])
            sp = spearmanr(n_arr, phys_scores)
            spearman_val = float(sp.statistic) if math.isfinite(float(sp.statistic)) else None
    else:
        comb_scores = phys_scores.copy()

    # Rank: feasible candidates strictly precede infeasible candidates, then higher combined_selection_score
    order = sorted(
        range(len(raw_rows)),
        key=lambda i: (0 if raw_rows[i].feasible else 1, -float(comb_scores[i])),
    )
    winner_idx = order[0]
    win_row = raw_rows[winner_idx]
    win_id = win_row.cid

    profiles: list[CandidatePhysicsProfile] = []
    comparisons: list[str] = []
    for rank_idx, i in enumerate(order, start=1):
        r = raw_rows[i]
        rej_msg: str | None = None
        if i != winner_idx:
            reasons: list[str] = []
            if not r.feasible and win_row.feasible:
                reasons.append(f"failed hard G4 physics gate ({'; '.join(r.fails)})")
            if r.clash > win_row.clash + 2.0:
                reasons.append(f"higher clashscore ({r.clash:.1f} vs {win_row.clash:.1f})")
            if r.beta > win_row.beta + 0.15:
                reasons.append(f"worse beta2016/res ({r.beta:.2f} vs {win_row.beta:.2f} REU)")
            if r.bond > win_row.bond + 0.02:
                reasons.append(f"larger CA bond distortion ({r.bond:.3f} vs {win_row.bond:.3f} A)")
            if not reasons:
                reasons.append(
                    f"lower combined orthogonal score ({float(comb_scores[i]):.3f} vs {float(comb_scores[winner_idx]):.3f})"
                )
            rej_msg = f"`{r.cid}` ranked #{rank_idx} behind `{win_id}`: " + "; ".join(reasons) + "."
            comparisons.append(rej_msg)

        profiles.append(
            CandidatePhysicsProfile(
                candidate_id=r.cid,
                source_model=r.source_model,
                feasible=r.feasible,
                failure_reasons=r.fails,
                neural_confidence=r.nconf,
                beta2016_per_res_reu=r.beta,
                openmm_per_res_kcal=r.omm,
                clashscore=r.clash,
                severe_clashes_1A=r.n_sev,
                ca_bond_rmsd_A=r.bond,
                l_chirality_fraction=r.chiral,
                rama_favored_pct=r.rama_fav,
                rama_outlier_pct=r.rama_out,
                interface_sc=r.sc,
                interface_dg_reu=r.dg,
                interface_dbuns=r.dbuns,
                physics_quality_score=float(phys_scores[i]),
                combined_selection_score=float(comb_scores[i]),
                rank=rank_idx,
                rejection_explanation=rej_msg,
            )
        )

    # Positive correlation (r >= 0.70) means physics is redundant with the neural donor;
    # near-zero or negative correlation means physics provides orthogonal / error-cancelling signal.
    eff_rho = max(0.0, min(0.99, pearson_r if pearson_r is not None else 0.0))
    orthogonal = (pearson_r is None) or (pearson_r < 0.70)
    corr_cert = tag_certificate_input_epistemics(
        certify_portfolio_correlation(
            p_hit=0.5,
            correlation_rho=round(eff_rho, 4),
            k=2,
            target_hit_prob=0.75,
        ),
        input_fidelity="inspired_by",
        reason="Illustrative sensitivity bound using placeholder marginal p_hit=0.5 and k=2, not empirical wet-lab hit probability.",
    )
    div_cert = tag_certificate_input_epistemics(
        certify_ensemble_diversity([round(float(x), 5) for x in phys_scores]),
        input_fidelity="approximate",
        reason="Evaluated on uncalibrated composite physics scores rather than held-out wet-lab targets.",
    )

    n_feas = sum(1 for r in raw_rows if r.feasible)
    overturned = (neural_top1_id is not None) and (neural_top1_id != win_id)
    summary = (
        f"OrthogonalPhysicsSelector picked `{win_id}` ({win_row.source_model}, "
        f"{'FEASIBLE' if win_row.feasible else 'INFEASIBLE'}; {n_feas}/{len(raw_rows)} feasible)"
        + (f" — OVERTURNED neural top-1 `{neural_top1_id}`" if overturned else "")
        + (
            f" (neural-vs-physics r={pearson_r:.2f}, {'ORTHOGONAL' if orthogonal else 'CORRELATED'} stream)."
            if pearson_r is not None
            else "."
        )
    )
    return OrthogonalSelectionReport(
        winner_id=win_id,
        winner_source_model=win_row.source_model,
        winner_feasible=win_row.feasible,
        n_candidates=len(raw_rows),
        n_feasible=n_feas,
        neural_top1_id=neural_top1_id,
        overturned_neural_top1=overturned,
        neural_physics_pearson_r=pearson_r,
        neural_physics_spearman_rho=spearman_val,
        physics_stream_orthogonal=orthogonal,
        profiles=tuple(profiles),
        winner_vs_rivals=tuple(comparisons),
        correlation_certificate=corr_cert,
        diversity_certificate=div_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload({"cids": cids, "winner": win_id, "r": pearson_r}),
            parameters={
                "n_candidates": len(cids),
                "physics_weight": physics_weight,
                "interface": interface,
            },
            device=str(first_pose.device),
        ),
    )


class OrthogonalPhysicsSelector:
    """Reusable orthogonal all-atom physics multi-model reranker & de-correlation auditor."""

    def __init__(
        self,
        *,
        interface: str | None = None,
        physics_weight: float = 0.65,
        use_openmm: bool = False,
        max_bond_rmsd_A: float = 0.12,
        min_l_chirality: float = 0.99,
        max_severe_clashes: int = 2,
        device: str = "cpu",
    ) -> None:
        self.interface = interface
        self.physics_weight = float(physics_weight)
        self.use_openmm = bool(use_openmm)
        self.max_bond_rmsd_A = float(max_bond_rmsd_A)
        self.min_l_chirality = float(min_l_chirality)
        self.max_severe_clashes = int(max_severe_clashes)
        self.device = device

    def select(
        self,
        candidates: Mapping[str, Pose | str | Path],
        *,
        neural_confidences: Mapping[str, float] | None = None,
        source_models: Mapping[str, str] | None = None,
        scorefxn: ScoreFunction | None = None,
    ) -> OrthogonalSelectionReport:
        return rerank_multimodel_candidates(
            candidates,
            neural_confidences=neural_confidences,
            source_models=source_models,
            interface=self.interface,
            physics_weight=self.physics_weight,
            use_openmm=self.use_openmm,
            max_bond_rmsd_A=self.max_bond_rmsd_A,
            min_l_chirality=self.min_l_chirality,
            max_severe_clashes=self.max_severe_clashes,
            device=self.device,
            scorefxn=scorefxn,
        )
