"""Designability-First Proof-Carrying Campaign Compiler (`demotic.planning.campaign_planner`).

Inverts the traditional "generate first, debug failure in post-mortem" binder-design loop into a
**pre-flight designability & compute-optimal pricing compiler**:

1. **Automatic Designable Epitope Discovery (`discover_designable_epitopes`)**:
   Given ONLY a target structure (with optional hard-forbidden catalytic/host patches and native
   N-glycans), finds the top-k surface patches that are simultaneously solvent-exposed (FreeSASA
   Tien-2013 RSA), glycan-cone-free, 6 A Fibonacci-sphere reachable, hotspot-enriched (Bogan &
   Thorn 1998; Cao et al. 2022), within single-binder paratope span, and Lean-4 spherically
   certified.
2. **Designability-First Portfolio Triage (`assess_target_designability`, `rank_target_portfolio`)**:
   Audits one or more targets BEFORE spending any GPU compute, classifying each target as
   ``eligible``, ``rescuable``, or ``blocked`` with exact geometric/biophysical explanations.
3. **Compute-Optimal Proof-Carrying Draw Scheduler (`optimize_draw_schedule`)**:
   Prices uniform vs. multi-rung successive-halving schedules using Demotic's exact finite-sample
   ``plan_funnel`` + Lean-4 ``certify_fwer_draws`` + ``certify_reliability_and_evalue`` +
   ``certify_goodhart_risk``. Captures the empirical low-SNR phase transition where early
   aggressive halving wipes out true positives and uniform sampling dominates.
4. **One-Call Campaign Compiler (`compile_campaign_plan`)**:
   Combines designability, epitope discovery/rescue, compute-optimal scheduling, ubiquitin-attractor
   length guards, and explicit ``do_not_do`` vetoes into a single ``launch_approved`` execution plan
   so even a weak LLM orchestrator cannot launch an impossible or underpowered GPU campaign.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.surface import compute_sasa
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.utils import parse_epitope_spec, residue_charge_at_ph
from demotic.planning.spec_audit import (
    DesignSpecAuditReport,
    EpitopeReachabilityReport,
    GlycanShieldReport,
    _compute_rsa_map,
    _min_heavy_dist,
    _residue_heavy_coords,
    audit_design_spec,
    check_epitope_reachability,
    compute_glycan_cone_mask,
    rescue_design_spec,
)
from demotic.theorems import (
    TheoremCertificate,
    certify_fwer_draws,
    certify_goodhart_risk,
    certify_reliability_and_evalue,
)
from demotic.validation.funnel import AcceptanceMode, FunnelRung, plan_funnel

DesignabilityVerdict = Literal["eligible", "rescuable", "blocked"]
ScheduleFamily = Literal["uniform", "staged_mean", "staged_any_max"]

# Bogan & Thorn (1998) JMB + Cao et al. (2022) Nature protein-interface hotspot propensity weights
_HOTSPOT_WEIGHT: dict[str, float] = {
    "W": 1.00,
    "Y": 0.92,
    "F": 0.85,
    "I": 0.78,
    "L": 0.75,
    "M": 0.72,
    "V": 0.68,
    "R": 0.65,
    "H": 0.62,
    "K": 0.45,
    "Q": 0.42,
    "N": 0.40,
    "T": 0.38,
    "S": 0.35,
    "E": 0.35,
    "D": 0.35,
    "A": 0.32,
    "P": 0.25,
    "G": 0.18,
    "C": 0.15,
}
_HYDROPHOBIC_HOTSPOTS: frozenset[str] = frozenset({"W", "Y", "F", "I", "L", "M", "V"})


# ---------------------------------------------------------------------------
# 1. Automatic Designable Epitope Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscoveredEpitope:
    """Single pre-certified, glycan-free, reachable target epitope patch."""

    rank: int
    residues: tuple[str, ...]
    chains: tuple[str, ...]
    n_residues: int
    span_A: float
    mean_rsa: float
    hydrophobic_hotspot_fraction: float
    net_charge_ph74: float
    reachable_fraction: float
    patch_score: float
    satisfiable: bool
    spec_verdict: str
    reachability_verdict: str
    spherical_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "residues": list(self.residues),
            "chains": list(self.chains),
            "n_residues": self.n_residues,
            "span_A": round(self.span_A, 3),
            "mean_rsa": round(self.mean_rsa, 4),
            "hydrophobic_hotspot_fraction": round(self.hydrophobic_hotspot_fraction, 4),
            "net_charge_ph74": round(self.net_charge_ph74, 2),
            "reachable_fraction": round(self.reachable_fraction, 4),
            "patch_score": round(self.patch_score, 4),
            "satisfiable": self.satisfiable,
            "spec_verdict": self.spec_verdict,
            "reachability_verdict": self.reachability_verdict,
            "spherical_certificate": (
                self.spherical_certificate.to_dict()
                if self.spherical_certificate is not None
                else None
            ),
        }


@dataclass(frozen=True)
class EpitopeDiscoveryReport:
    """Ranked pre-certified surface epitopes discovered automatically on a target structure."""

    target_name: str
    n_candidate_surface_residues: int
    n_glycan_masked_residues: int
    epitopes: tuple[DiscoveredEpitope, ...]
    glycan_shield: GlycanShieldReport
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "n_candidate_surface_residues": self.n_candidate_surface_residues,
            "n_glycan_masked_residues": self.n_glycan_masked_residues,
            "n_epitopes_found": len(self.epitopes),
            "epitopes": [e.to_dict() for e in self.epitopes],
            "glycan_shield": self.glycan_shield.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def discover_designable_epitopes(
    target_pose: Pose,
    *,
    target_chains: Sequence[str] | None = None,
    hard_forbidden: str | Sequence[str] = (),
    explicit_glycan_sites: Sequence[str] = (),
    min_rsa: float = 0.25,
    min_sep_A: float = 10.0,
    patch_size: int = 8,
    max_paratope_span_A: float = 26.0,
    top_k: int = 3,
    n_directions: int = 32,
) -> EpitopeDiscoveryReport:
    """Automatically discover top-k glycan-free, 6 A reachable, hotspot-enriched epitopes on any target."""
    if int(patch_size) < 3:
        raise ValueError(f"patch_size must be >= 3, got {patch_size}.")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if not math.isfinite(float(max_paratope_span_A)) or float(max_paratope_span_A) <= 5.0:
        raise ValueError(
            f"max_paratope_span_A must be finite and > 5.0, got {max_paratope_span_A}."
        )
    if not math.isfinite(float(min_rsa)) or not (0.0 <= float(min_rsa) <= 1.0):
        raise ValueError(f"min_rsa must be in [0, 1], got {min_rsa}.")

    all_chains = list(target_pose.chains)
    if target_chains is not None:
        t_chains = [str(c) for c in target_chains]
        missing = [c for c in t_chains if c not in all_chains]
        if missing:
            raise ValueError(f"target_chains {missing} not found in pose chains {all_chains}.")
        chain_set = set(t_chains)
    else:
        t_chains = all_chains
        chain_set = set(all_chains)

    hard_list = [hard_forbidden] if isinstance(hard_forbidden, str) else list(hard_forbidden)
    hard_idx = (
        set(np.flatnonzero(parse_epitope_spec(target_pose, hard_list)).tolist())
        if hard_list
        else set()
    )

    heavy_by_idx = _residue_heavy_coords(target_pose)
    per_res_sasa = compute_sasa(target_pose).per_residue
    rsa_map = _compute_rsa_map(target_pose, per_res_sasa)
    ds_bonds = find_disulfides(target_pose)
    ds_idxs = {b.res_i for b in ds_bonds} | {b.res_j for b in ds_bonds}

    shield = compute_glycan_cone_mask(
        target_pose,
        target_chains=t_chains,
        explicit_sites=explicit_glycan_sites,
    )
    glycan_lbls = set(shield.masked_target_residues)

    # Filter exposed, non-glycan-masked, hard-forbidden-clear surface residues
    candidates: list[int] = []
    centroids: dict[int, np.ndarray] = {}
    res_scores: dict[int, float] = {}
    for res in target_pose.residues:
        ri = res.index
        if not res.is_polymer or res.chain_id not in chain_set:
            continue
        if ri in hard_idx or res.pdb_label in glycan_lbls or ri not in heavy_by_idx:
            continue
        rsa = rsa_map.get(ri, 0.0)
        if rsa < float(min_rsa):
            continue
        if hard_idx:
            c_r = heavy_by_idx[ri]
            if any(
                hi in heavy_by_idx and _min_heavy_dist(c_r, heavy_by_idx[hi]) < float(min_sep_A)
                for hi in hard_idx
            ):
                continue
        centroids[ri] = np.mean(heavy_by_idx[ri], axis=0)
        aa1 = res.aa1.upper()
        hp = _HOTSPOT_WEIGHT.get(aa1, 0.35)
        ds_pen = 0.70 if ri in ds_idxs else 1.0
        # Balance binding hotspot chemistry with strong surface accessibility
        res_scores[ri] = ds_pen * (0.60 * hp + 0.40 * min(1.0, rsa))
        candidates.append(ri)

    if not candidates:
        return EpitopeDiscoveryReport(
            target_name=target_pose.name,
            n_candidate_surface_residues=0,
            n_glycan_masked_residues=len(glycan_lbls),
            epitopes=(),
            glycan_shield=shield,
            summary=(
                "No exposed, glycan-free, hard-forbidden-clear surface residues found "
                f"(min_rsa={min_rsa:.2f}, glycan_masked={len(glycan_lbls)})."
            ),
            provenance=capture_provenance(input_sha256=hash_pose(target_pose), device="cpu"),
        )

    # Precompute pairwise centroid distances across surface candidates
    cand_mat = np.stack([centroids[ri] for ri in candidates], axis=0)
    dmat = np.sqrt(np.sum((cand_mat[:, None, :] - cand_mat[None, :, :]) ** 2, axis=-1))

    # Grow contiguous diameter-bounded patches seeded by highest-scoring surface hotspots
    ranked_seeds = sorted(range(len(candidates)), key=lambda i: (-res_scores[candidates[i]], i))
    raw_patches: list[tuple[float, list[int]]] = []
    used_anchors: set[int] = set()
    target_n = min(int(patch_size), len(candidates))

    for seed_pos in ranked_seeds:
        seed_ri = candidates[seed_pos]
        if seed_ri in used_anchors:
            continue
        # Neighbors within max_paratope_span_A sorted by proximity + hotspot quality
        nbrs = [
            j
            for j in range(len(candidates))
            if j != seed_pos and float(dmat[seed_pos, j]) <= float(max_paratope_span_A)
        ]
        nbrs.sort(key=lambda j: (float(dmat[seed_pos, j]) - 6.0 * res_scores[candidates[j]], j))
        patch_pos = [seed_pos]
        for j in nbrs:
            if len(patch_pos) >= target_n:
                break
            if all(float(dmat[j, k]) <= float(max_paratope_span_A) for k in patch_pos):
                patch_pos.append(j)
        if len(patch_pos) < min(3, len(candidates)):
            continue
        patch_ris = [candidates[p] for p in patch_pos]
        # Avoid near-duplicate patches (>50% overlap with an already selected seed patch)
        if any(
            len(set(patch_ris) & set(prev)) / max(len(patch_ris), 1) > 0.50
            for _, prev in raw_patches
        ):
            continue
        used_anchors.add(seed_ri)
        mean_sc = float(np.mean([res_scores[ri] for ri in patch_ris]))
        raw_patches.append((mean_sc, patch_ris))
        if len(raw_patches) >= max(int(top_k) * 3, 6):
            break

    # Audit & directional-reachability-verify every candidate patch
    verified: list[DiscoveredEpitope] = []
    for base_sc, patch_ris in raw_patches:
        lbls = tuple(target_pose.residues[ri].pdb_label for ri in sorted(patch_ris))
        aud = audit_design_spec(
            target_pose,
            required_epitope=lbls,
            hard_forbidden=hard_list,
            min_sep_A=min_sep_A,
            max_paratope_span_A=max_paratope_span_A,
            min_required_rsa=min(float(min_rsa), 0.15),
        )
        reach = check_epitope_reachability(
            target_pose,
            required_epitope=lbls,
            target_chains=t_chains,
            explicit_glycan_sites=explicit_glycan_sites,
            n_directions=n_directions,
        )
        reach_frac = reach.n_reachable / max(reach.n_required, 1)
        mean_rsa = float(np.mean([rsa_map.get(ri, 0.0) for ri in patch_ris]))
        hp_frac = sum(
            1 for ri in patch_ris if target_pose.residues[ri].aa1.upper() in _HYDROPHOBIC_HOTSPOTS
        ) / max(len(patch_ris), 1)
        net_q = sum(
            residue_charge_at_ph(target_pose.residues[ri].res_name.split(":", 1)[0].upper(), 7.4)
            for ri in patch_ris
        )
        # Penalize strongly charged patches mildly (electrostatic desolvation barrier) & reward reachability
        charge_pen = 0.03 * max(0.0, abs(net_q) - 2.0)
        composite = max(
            0.0,
            min(
                1.0,
                (0.45 * reach_frac + 0.35 * base_sc + 0.20 * min(1.0, hp_frac * 2.0) - charge_pen)
                * (1.0 if aud.satisfiable else 0.5),
            ),
        )
        chains_here = tuple(sorted({target_pose.residues[ri].chain_id for ri in patch_ris}))
        verified.append(
            DiscoveredEpitope(
                rank=0,
                residues=lbls,
                chains=chains_here,
                n_residues=len(lbls),
                span_A=aud.required_span_A,
                mean_rsa=mean_rsa,
                hydrophobic_hotspot_fraction=hp_frac,
                net_charge_ph74=net_q,
                reachable_fraction=reach_frac,
                patch_score=composite,
                satisfiable=aud.satisfiable,
                spec_verdict=aud.verdict,
                reachability_verdict=reach.verdict,
                spherical_certificate=aud.spherical_certificate,
            )
        )

    verified.sort(
        key=lambda e: (
            not e.satisfiable,
            -(e.reachability_verdict == "feasible"),
            -e.reachable_fraction,
            -e.patch_score,
        )
    )
    top_eps = tuple(
        DiscoveredEpitope(
            rank=idx,
            residues=e.residues,
            chains=e.chains,
            n_residues=e.n_residues,
            span_A=e.span_A,
            mean_rsa=e.mean_rsa,
            hydrophobic_hotspot_fraction=e.hydrophobic_hotspot_fraction,
            net_charge_ph74=e.net_charge_ph74,
            reachable_fraction=e.reachable_fraction,
            patch_score=e.patch_score,
            satisfiable=e.satisfiable,
            spec_verdict=e.spec_verdict,
            reachability_verdict=e.reachability_verdict,
            spherical_certificate=e.spherical_certificate,
        )
        for idx, e in enumerate(verified[: int(top_k)], start=1)
    )

    if top_eps:
        best = top_eps[0]
        summary = (
            f"Discovered {len(top_eps)} pre-certified epitope(s) from {len(candidates)} exposed surface residues "
            f"(top patch: {best.n_residues} residues, span={best.span_A:.1f} A, "
            f"reachable={best.reachable_fraction:.0%}, hotspot={best.hydrophobic_hotspot_fraction:.0%}, "
            f"score={best.patch_score:.3f})."
        )
    else:
        summary = "Unable to form a satisfiable contiguous surface patch from exposed residues."

    return EpitopeDiscoveryReport(
        target_name=target_pose.name,
        n_candidate_surface_residues=len(candidates),
        n_glycan_masked_residues=len(glycan_lbls),
        epitopes=top_eps,
        glycan_shield=shield,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(target_pose),
            parameters={"n_found": len(top_eps), "patch_size": patch_size, "min_rsa": min_rsa},
            device="cpu",
        ),
    )


# ---------------------------------------------------------------------------
# 2. Designability-First Target Assessment & Portfolio Ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetDesignabilityReport:
    """Pre-flight biophysical & geometric designability gate for one target."""

    target_id: str
    verdict: DesignabilityVerdict
    eligible: bool
    designability_score: float
    epitope_source: Literal["provided", "rescued_from_blanket_mask", "auto_discovered", "none"]
    required_epitope: tuple[str, ...]
    reconciled_epitope: tuple[str, ...]
    n_required: int
    n_reachable: int
    reachable_fraction: float
    blocked_residues: tuple[str, ...]
    n_glycan_sites: int
    n_glycan_masked_residues: int
    hydrophobic_hotspot_fraction: float
    mean_rsa: float
    epitope_span_A: float
    spec_audit: DesignSpecAuditReport | None
    reachability: EpitopeReachabilityReport | None
    fallback_epitopes: tuple[DiscoveredEpitope, ...] = ()
    summary: str = ""
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "verdict": self.verdict,
            "eligible": self.eligible,
            "designability_score": round(self.designability_score, 4),
            "epitope_source": self.epitope_source,
            "required_epitope": list(self.required_epitope),
            "reconciled_epitope": list(self.reconciled_epitope),
            "n_required": self.n_required,
            "n_reachable": self.n_reachable,
            "reachable_fraction": round(self.reachable_fraction, 4),
            "blocked_residues": list(self.blocked_residues),
            "n_glycan_sites": self.n_glycan_sites,
            "n_glycan_masked_residues": self.n_glycan_masked_residues,
            "hydrophobic_hotspot_fraction": round(self.hydrophobic_hotspot_fraction, 4),
            "mean_rsa": round(self.mean_rsa, 4),
            "epitope_span_A": round(self.epitope_span_A, 3),
            "spec_verdict": self.spec_audit.verdict if self.spec_audit else "not_audited",
            "reachability_verdict": self.reachability.verdict
            if self.reachability
            else "not_checked",
            "fallback_epitopes": [e.to_dict() for e in self.fallback_epitopes],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def assess_target_designability(
    target_pose: Pose,
    *,
    target_id: str | None = None,
    required_epitope: str | Sequence[str] = (),
    forbidden_patches: str | Sequence[str] = (),
    hard_forbidden: str | Sequence[str] = (),
    explicit_glycan_sites: Sequence[str] = (),
    target_chains: Sequence[str] | None = None,
    min_sep_A: float = 10.0,
    max_paratope_span_A: float = 32.0,
    min_required_rsa: float = 0.15,
    binder_length_range: tuple[int, int] | None = (50, 64),
    auto_discover_fallback: bool = True,
    n_directions: int = 48,
    min_epitope_coverage: float = 0.50,
    allow_subset_rescue: bool = False,
) -> TargetDesignabilityReport:
    """Audit target designability BEFORE spending GPU hours (satisfiability + reachability + hotspots)."""
    if not math.isfinite(float(min_epitope_coverage)) or not (
        0.0 < float(min_epitope_coverage) <= 1.0
    ):
        raise ValueError(f"min_epitope_coverage must lie in (0, 1], got {min_epitope_coverage!r}.")
    tid = str(target_id or target_pose.name)
    req_list = [required_epitope] if isinstance(required_epitope, str) else list(required_epitope)
    forb_list = (
        [forbidden_patches] if isinstance(forbidden_patches, str) else list(forbidden_patches)
    )
    hard_list = [hard_forbidden] if isinstance(hard_forbidden, str) else list(hard_forbidden)

    shield = compute_glycan_cone_mask(
        target_pose, target_chains=target_chains, explicit_sites=explicit_glycan_sites
    )
    ep_source: Literal["provided", "rescued_from_blanket_mask", "auto_discovered", "none"] = (
        "provided"
    )
    fallback_eps: tuple[DiscoveredEpitope, ...] = ()

    if not req_list:
        if auto_discover_fallback:
            disc = discover_designable_epitopes(
                target_pose,
                target_chains=target_chains,
                hard_forbidden=hard_list,
                explicit_glycan_sites=explicit_glycan_sites,
                max_paratope_span_A=min(float(max_paratope_span_A), 28.0),
                top_k=3,
                n_directions=min(32, n_directions),
            )
            fallback_eps = disc.epitopes
            if disc.epitopes:
                req_list = list(disc.epitopes[0].residues)
                ep_source = "auto_discovered"
            else:
                ep_source = "none"
        else:
            ep_source = "none"

    if not req_list:
        return TargetDesignabilityReport(
            target_id=tid,
            verdict="blocked",
            eligible=False,
            designability_score=0.0,
            epitope_source="none",
            required_epitope=(),
            reconciled_epitope=(),
            n_required=0,
            n_reachable=0,
            reachable_fraction=0.0,
            blocked_residues=(),
            n_glycan_sites=len(shield.sites),
            n_glycan_masked_residues=len(shield.masked_target_residues),
            hydrophobic_hotspot_fraction=0.0,
            mean_rsa=0.0,
            epitope_span_A=0.0,
            spec_audit=None,
            reachability=None,
            summary=f"BLOCKED `{tid}`: no required epitope provided and no designable surface patch found.",
            provenance=capture_provenance(input_sha256=hash_pose(target_pose), device="cpu"),
        )

    spec = audit_design_spec(
        target_pose,
        required_epitope=req_list,
        forbidden_patches=forb_list,
        hard_forbidden=hard_list,
        min_sep_A=min_sep_A,
        max_paratope_span_A=max_paratope_span_A,
        min_required_rsa=min_required_rsa,
        binder_length_range=binder_length_range,
    )

    # Automatically test volumetric-glycan rescue if the original spec collapsed under a blanket mask
    rescued_from_blanket = False
    if not spec.satisfiable and forb_list:
        rescue = rescue_design_spec(
            target_pose,
            required_epitope=req_list,
            forbidden_patches=forb_list,
            hard_forbidden=hard_list,
            explicit_glycan_sites=explicit_glycan_sites,
            min_sep_A=min_sep_A,
            max_paratope_span_A=max_paratope_span_A,
            min_required_rsa=min_required_rsa,
        )
        if rescue.rescued and rescue.blanket_glycan_mask_detected:
            spec = rescue.after_audit
            rescued_from_blanket = True
            ep_source = "rescued_from_blanket_mask"

    req_chains = tuple(sorted({lbl.split(":", 1)[0] for lbl in spec.required_resolved})) or (
        tuple(target_chains) if target_chains else None
    )
    eval_lbls = spec.reconciled_required or spec.required_resolved
    reach = check_epitope_reachability(
        target_pose,
        required_epitope=eval_lbls,
        target_chains=req_chains,
        explicit_glycan_sites=explicit_glycan_sites,
        n_directions=n_directions,
    )
    reach_frac = reach.n_reachable / max(reach.n_required, 1)

    # Patch biophysics
    sasa_arr = compute_sasa(target_pose).per_residue
    rsa_map = _compute_rsa_map(target_pose, sasa_arr)
    lbl_to_res = {r.pdb_label: r for r in target_pose.residues if r.is_polymer}
    ep_objs = [lbl_to_res[lbl] for lbl in eval_lbls if lbl in lbl_to_res]
    mean_rsa = float(np.mean([rsa_map.get(r.index, 0.0) for r in ep_objs])) if ep_objs else 0.0
    hp_frac = (
        sum(1 for r in ep_objs if r.aa1.upper() in _HYDROPHOBIC_HOTSPOTS) / max(len(ep_objs), 1)
        if ep_objs
        else 0.0
    )

    # Determine eligibility and composite designability score.
    # Guard against vacuous subset reconciliation (e.g. dropping 3/4 catalytic residues and marking the
    # remaining 1 residue "100% reachable -> eligible"!): require surviving fraction >= min_epitope_coverage
    # unless the caller explicitly opts into allow_subset_rescue=True.
    n_orig_req = max(len(spec.required_resolved), 1)
    epitope_coverage = len(eval_lbls) / n_orig_req
    coverage_ok = bool(
        allow_subset_rescue or epitope_coverage + 1e-9 >= float(min_epitope_coverage)
    )
    is_eligible = bool(
        spec.satisfiable and reach.verdict == "feasible" and reach_frac >= 0.99 and coverage_ok
    )
    if is_eligible:
        verdict: DesignabilityVerdict = "eligible"
    elif spec.satisfiable and (
        reach.n_reachable >= 3 or (not coverage_ok and reach.n_reachable >= 1)
    ):
        verdict = "rescuable"
    else:
        verdict = "blocked"

    if not is_eligible and auto_discover_fallback and not fallback_eps:
        disc = discover_designable_epitopes(
            target_pose,
            target_chains=target_chains,
            hard_forbidden=hard_list,
            explicit_glycan_sites=explicit_glycan_sites,
            max_paratope_span_A=min(float(max_paratope_span_A), 28.0),
            top_k=2,
            n_directions=min(32, n_directions),
        )
        fallback_eps = disc.epitopes
        if verdict == "blocked" and any(
            e.satisfiable and e.reachability_verdict == "feasible" for e in fallback_eps
        ):
            verdict = "rescuable"

    glycan_burden = min(1.0, len(shield.masked_target_residues) / max(target_pose.n_residues, 1))
    designability_score = max(
        0.0,
        min(
            1.0,
            (
                0.45 * reach_frac
                + 0.25 * min(1.0, mean_rsa * 2.0)
                + 0.20 * min(1.0, hp_frac * 2.0)
                + 0.10 * (1.0 - glycan_burden)
            )
            * (1.0 if spec.satisfiable else 0.35),
        ),
    )

    rescue_note = (
        " (rescued by separating volumetric glycan cone from contact prohibition)"
        if rescued_from_blanket
        else ""
    )
    cov_note = (
        f" [COVERAGE WARNING: only {len(eval_lbls)}/{n_orig_req} ({epitope_coverage:.0%}) required epitope "
        f"residues survived reconciliation < min_epitope_coverage={float(min_epitope_coverage):.0%}]"
        if not coverage_ok
        else ""
    )
    summary = (
        f"{verdict.upper()} `{tid}` (score={designability_score:.3f}, source={ep_source}{rescue_note}): "
        f"spec={spec.verdict}, reachable={reach.n_reachable}/{reach.n_required} ({reach_frac:.0%}), "
        f"epitope_coverage={epitope_coverage:.0%}, "
        f"span={spec.required_span_A:.1f} A, mean_RSA={mean_rsa:.2f}, hotspots={hp_frac:.0%}, "
        f"glycan_sites={len(shield.sites)}.{cov_note}"
    )
    return TargetDesignabilityReport(
        target_id=tid,
        verdict=verdict,
        eligible=is_eligible,
        designability_score=designability_score,
        epitope_source=ep_source,
        required_epitope=spec.required_resolved,
        reconciled_epitope=spec.reconciled_required,
        n_required=reach.n_required,
        n_reachable=reach.n_reachable,
        reachable_fraction=reach_frac,
        blocked_residues=reach.blocked_residues,
        n_glycan_sites=len(shield.sites),
        n_glycan_masked_residues=len(shield.masked_target_residues),
        hydrophobic_hotspot_fraction=hp_frac,
        mean_rsa=mean_rsa,
        epitope_span_A=spec.required_span_A,
        spec_audit=spec,
        reachability=reach,
        fallback_epitopes=fallback_eps,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(target_pose),
            parameters={"target_id": tid, "verdict": verdict, "eligible": is_eligible},
            device="cpu",
        ),
    )


def rank_target_portfolio(
    assessments: Sequence[TargetDesignabilityReport],
) -> list[TargetDesignabilityReport]:
    """Rank targets designability-first: eligible -> rescuable -> blocked, then reachability & score."""
    order = {"eligible": 0, "rescuable": 1, "blocked": 2}
    return sorted(
        assessments,
        key=lambda r: (
            order[r.verdict],
            -r.reachable_fraction,
            -r.designability_score,
            r.n_required,
            r.target_id,
        ),
    )


# ---------------------------------------------------------------------------
# 3. Compute-Optimal Proof-Carrying Draw Scheduler (Uniform vs. Successive Halving)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluatedDrawSchedule:
    """Single priced and recall/reliability-audited draw schedule."""

    name: str
    family: ScheduleFamily
    draws_per_rung: tuple[int, ...]
    acceptance_per_rung: tuple[AcceptanceMode, ...]
    expected_recall: float
    expected_fnr: float
    total_evaluations: int
    estimated_cost_usd: float | None
    meets_recall: bool
    meets_reliability: bool | None
    meets_fwer: bool
    speedup_vs_fwer_uniform: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "draws_per_rung": list(self.draws_per_rung),
            "acceptance_per_rung": list(self.acceptance_per_rung),
            "expected_recall": round(self.expected_recall, 4),
            "expected_fnr": round(self.expected_fnr, 4),
            "total_evaluations": self.total_evaluations,
            "estimated_cost_usd": None
            if self.estimated_cost_usd is None
            else round(self.estimated_cost_usd, 2),
            "meets_recall": self.meets_recall,
            "meets_reliability": self.meets_reliability,
            "meets_fwer": self.meets_fwer,
            "speedup_vs_fwer_uniform": round(self.speedup_vs_fwer_uniform, 3),
        }


@dataclass(frozen=True)
class DrawScheduleOptimizationReport:
    """Proof-carrying schedule optimization exposing low-SNR halving wipeout vs. uniform efficiency."""

    n_designs: int
    sigma_w: float
    threshold: float
    margin: float
    snr: float
    target_recall: float
    target_reliability: float | None
    binding_constraint: Literal["recall", "reliability_icc", "fwer", "none_feasible"]
    recommended_regime: Literal["staged_halving", "uniform_sampling", "increase_snr_or_budget"]
    chosen: EvaluatedDrawSchedule | None
    fwer_uniform_evaluations: int
    min_reliability_replicates: int | None
    candidates: tuple[EvaluatedDrawSchedule, ...]
    fwer_certificate: TheoremCertificate
    reliability_certificate: TheoremCertificate | None
    goodhart_certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_designs": self.n_designs,
            "sigma_w": self.sigma_w,
            "threshold": self.threshold,
            "margin": self.margin,
            "snr": round(self.snr, 4),
            "target_recall": self.target_recall,
            "target_reliability": self.target_reliability,
            "binding_constraint": self.binding_constraint,
            "recommended_regime": self.recommended_regime,
            "chosen": self.chosen.to_dict() if self.chosen is not None else None,
            "fwer_uniform_evaluations": self.fwer_uniform_evaluations,
            "min_reliability_replicates": self.min_reliability_replicates,
            "candidates": [c.to_dict() for c in self.candidates],
            "fwer_certificate": self.fwer_certificate.to_dict(),
            "reliability_certificate": (
                self.reliability_certificate.to_dict()
                if self.reliability_certificate is not None
                else None
            ),
            "goodhart_certificate": self.goodhart_certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _halving_evaluations(draws_per_rung: Sequence[int], n_designs: int, eta: int = 2) -> int:
    """Exact total incremental evaluations when each rung reuses prior draws and halves the cohort."""
    total = 0
    remaining = int(n_designs)
    prev_draws = 0
    for idx, cum_draws in enumerate(draws_per_rung):
        delta = max(0, int(cum_draws) - prev_draws)
        total += delta * remaining
        prev_draws = int(cum_draws)
        if idx < len(draws_per_rung) - 1:
            remaining = max(1, remaining // eta)
    return total


def optimize_draw_schedule(
    n_designs: int,
    sigma_w: float,
    threshold: float,
    margin: float,
    *,
    delta: float = 0.05,
    target_recall: float = 0.95,
    single_draw_icc: float | None = None,
    target_reliability: float = 0.90,
    higher_is_better: bool = True,
    cost_per_eval_usd: float | None = None,
    selection_fraction: float = 0.05,
    enforce_fwer: bool = True,
    proxy_error_std: float | None = None,
) -> DrawScheduleOptimizationReport:
    """Choose the cheapest certified draw schedule balancing recall, ICC reliability, and FWER.

    Explicitly compares uniform schedules against multi-rung successive halving (both ``mean`` and
    noise-aware ``any_max`` early rungs) so low-SNR campaigns never silently wipe out true positives
    in an aggressive rung 1.
    """
    if isinstance(n_designs, bool) or int(n_designs) < 1:
        raise ValueError(f"n_designs must be integer >= 1, got {n_designs!r}.")
    if not math.isfinite(float(sigma_w)) or float(sigma_w) <= 0.0:
        raise ValueError(f"sigma_w must be finite and > 0, got {sigma_w!r}.")
    if not math.isfinite(float(margin)) or float(margin) <= 0.0:
        raise ValueError(f"margin must be finite and > 0, got {margin!r}.")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    if not (0.0 < float(target_recall) < 1.0):
        raise ValueError(f"target_recall must lie in (0, 1), got {target_recall!r}.")

    fwer_cert = certify_fwer_draws(
        n_designs=int(n_designs),
        sigma=float(sigma_w),
        margin=float(margin),
        delta=float(delta),
    )
    fwer_k = int(fwer_cert.metrics["fwer_per_arm_sufficient_ceil"])
    fwer_evals = int(n_designs) * fwer_k

    rel_cert: TheoremCertificate | None = None
    min_rel_k: int | None = None
    if single_draw_icc is not None:
        rel_cert = certify_reliability_and_evalue(
            single_draw_icc=float(single_draw_icc),
            target_reliability=float(target_reliability),
        )
        raw_k = rel_cert.metrics.get("min_replicates_k")
        min_rel_k = int(raw_k) if raw_k is not None else None

    eff_proxy_std = float(proxy_error_std) if proxy_error_std is not None else float(sigma_w)
    if not math.isfinite(eff_proxy_std) or eff_proxy_std <= 0.0:
        raise ValueError(f"proxy_error_std must be finite and > 0, got {proxy_error_std!r}.")
    gh_cert = certify_goodhart_risk(
        proxy_error_std=eff_proxy_std,
        selection_fraction=float(selection_fraction),
    )

    tp_mean = (
        (float(threshold) + float(margin))
        if higher_is_better
        else (float(threshold) - float(margin))
    )
    snr = float(margin) / float(sigma_w)

    # Build rich candidate set spanning uniform, standard halving, noise-aware halving, and FWER/ICC ceilings
    uniform_ks = sorted(
        {k for k in (4, 8, 12, 16, 24, 32, 48, 64, fwer_k, min_rel_k or 0) if k >= 1}
    )
    schedule_specs: list[
        tuple[str, ScheduleFamily, tuple[int, ...], tuple[AcceptanceMode, ...]]
    ] = []
    for k in uniform_ks:
        schedule_specs.append((f"uniform-{k}", "uniform", (k,), ("mean",)))

    staged_templates: list[tuple[int, ...]] = [
        (1, 3, 9),
        (2, 6, 16),
        (4, 8, 16),
        (4, 12, 24),
        (8, 16, 32),
        (16, 32),
    ]
    if fwer_k >= 4:
        r1 = max(1, fwer_k // 4)
        r2 = max(r1 + 1, fwer_k // 2)
        if r2 < fwer_k:
            staged_templates.append((r1, r2, fwer_k))
        elif r1 < fwer_k:
            staged_templates.append((r1, fwer_k))
    if min_rel_k is not None and min_rel_k > 16:
        staged_templates.append((max(4, min_rel_k // 4), max(8, min_rel_k // 2), min_rel_k))

    seen_staged: set[tuple[int, ...]] = set()
    for draws in staged_templates:
        if len(set(draws)) != len(draws) or list(draws) != sorted(draws) or draws in seen_staged:
            continue
        seen_staged.add(draws)
        tag = "/".join(str(d) for d in draws)
        schedule_specs.append(
            (f"halving-mean-{tag}", "staged_mean", draws, tuple("mean" for _ in draws))
        )
        acc_any: tuple[Literal["lcb", "median", "mean", "any_max"], ...] = (
            *(("any_max",) * (len(draws) - 1)),
            "mean",
        )
        schedule_specs.append((f"halving-anymax-{tag}", "staged_any_max", draws, acc_any))

    evaluated: list[EvaluatedDrawSchedule] = []
    for sname, fam, draws, accs in schedule_specs:
        rungs = [
            FunnelRung(
                name=f"{sname}-r{i}",
                total_draws=d,
                threshold=float(threshold),
                acceptance=acc,
                sigma_w=float(sigma_w) if acc == "any_max" else None,
                z_margin=1.645,
            )
            for i, (d, acc) in enumerate(zip(draws, accs, strict=True))
        ]
        fp = plan_funnel(
            rungs,
            true_positive_mean=tp_mean,
            sigma_w=float(sigma_w),
            default_threshold=float(threshold),
            n_candidates=int(n_designs),
            higher_is_better=higher_is_better,
        )
        evals = _halving_evaluations(draws, int(n_designs))
        est_cost = None if cost_per_eval_usd is None else float(evals) * float(cost_per_eval_usd)
        meets_rec = fp.expected_cumulative_recall >= float(target_recall)
        meets_rel = None if min_rel_k is None else (draws[-1] >= min_rel_k)
        meets_fwer = draws[-1] >= fwer_k
        evaluated.append(
            EvaluatedDrawSchedule(
                name=sname,
                family=fam,
                draws_per_rung=draws,
                acceptance_per_rung=accs,
                expected_recall=fp.expected_cumulative_recall,
                expected_fnr=fp.expected_false_negative_rate,
                total_evaluations=evals,
                estimated_cost_usd=est_cost,
                meets_recall=meets_rec,
                meets_reliability=meets_rel,
                meets_fwer=meets_fwer,
                speedup_vs_fwer_uniform=fwer_evals / max(evals, 1),
            )
        )

    evaluated.sort(key=lambda c: (c.total_evaluations, -c.expected_recall, c.name))
    feasible = [
        c
        for c in evaluated
        if c.meets_recall
        and c.meets_reliability in (None, True)
        and (not enforce_fwer or c.meets_fwer)
    ]
    chosen = feasible[0] if feasible else None

    # Determine binding constraint & regime
    if chosen is None:
        binding: Literal["recall", "reliability_icc", "fwer", "none_feasible"] = "none_feasible"
        regime: Literal["staged_halving", "uniform_sampling", "increase_snr_or_budget"] = (
            "increase_snr_or_budget"
        )
    else:
        recall_only = [c for c in evaluated if c.meets_recall]
        cheapest_rec = recall_only[0] if recall_only else chosen
        rec_and_rel = [
            c for c in evaluated if c.meets_recall and c.meets_reliability in (None, True)
        ]
        cheapest_rec_rel = rec_and_rel[0] if rec_and_rel else chosen
        if enforce_fwer and chosen.total_evaluations > cheapest_rec_rel.total_evaluations:
            binding = "fwer"
        elif min_rel_k is not None and chosen.total_evaluations > cheapest_rec.total_evaluations:
            binding = "reliability_icc"
        elif chosen.meets_fwer and chosen.draws_per_rung[-1] == fwer_k and enforce_fwer:
            binding = "fwer"
        else:
            binding = "recall"
        regime = "uniform_sampling" if chosen.family == "uniform" else "staged_halving"

    if chosen is not None:
        summary = (
            f"OPTIMAL SCHEDULE `{chosen.name}` ({regime}, SNR={snr:.2f}): "
            f"recall={chosen.expected_recall:.1%}, {chosen.total_evaluations:,} evals "
            f"({chosen.speedup_vs_fwer_uniform:.2f}x faster than uniform FWER={fwer_evals:,}; "
            f"binding={binding})."
        )
    else:
        summary = (
            f"NO SCHEDULE FEASIBLE at SNR={snr:.2f} (sigma_w={sigma_w:.4f}, margin={margin:.4f}): "
            "single-draw noise is too large relative to threshold margin; improve scorer or relax reliability target."
        )

    return DrawScheduleOptimizationReport(
        n_designs=int(n_designs),
        sigma_w=float(sigma_w),
        threshold=float(threshold),
        margin=float(margin),
        snr=snr,
        target_recall=float(target_recall),
        target_reliability=float(target_reliability) if single_draw_icc is not None else None,
        binding_constraint=binding,
        recommended_regime=regime,
        chosen=chosen,
        fwer_uniform_evaluations=fwer_evals,
        min_reliability_replicates=min_rel_k,
        candidates=tuple(evaluated),
        fwer_certificate=fwer_cert,
        reliability_certificate=rel_cert,
        goodhart_certificate=gh_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload(
                {
                    "n_designs": n_designs,
                    "sigma_w": sigma_w,
                    "threshold": threshold,
                    "margin": margin,
                }
            ),
            parameters={"chosen": chosen.name if chosen else None, "binding": binding},
            device="cpu",
        ),
    )


# ---------------------------------------------------------------------------
# 4. One-Call Foolproof Campaign Compiler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledCampaignPlan:
    """Complete pre-flight, designability-certified, compute-priced campaign execution plan."""

    target_id: str
    launch_approved: bool
    designability: TargetDesignabilityReport
    schedule_optimization: DrawScheduleOptimizationReport
    recommended_binder_length_range: tuple[int, int]
    do_not_do: tuple[str, ...]
    generator_spec_dict: dict[str, object]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "launch_approved": self.launch_approved,
            "recommended_binder_length_range": list(self.recommended_binder_length_range),
            "do_not_do": list(self.do_not_do),
            "generator_spec": dict(self.generator_spec_dict),
            "designability": self.designability.to_dict(),
            "schedule_optimization": self.schedule_optimization.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_yaml(self) -> str:
        """Render the compiled campaign spec as safe YAML 1.2 (valid JSON subset with readable keys)."""
        spec = self.generator_spec_dict
        lines = [
            f"target_id: {json.dumps(self.target_id)}",
            f"launch_approved: {'true' if self.launch_approved else 'false'}",
            f"binder_length_range: [{self.recommended_binder_length_range[0]}, {self.recommended_binder_length_range[1]}]",
            f"schedule: {json.dumps(spec.get('schedule'))}",
            f"draws_per_rung: {json.dumps(spec.get('draws_per_rung', []))}",
            "required_epitope:",
        ]
        req_raw = spec.get("required_epitope")
        req = list(req_raw) if isinstance(req_raw, (list, tuple)) else []
        if req:
            for lbl in req:
                lines.append(f"  - {json.dumps(str(lbl))}")
        else:
            lines[-1] = "required_epitope: []"
        lines.append("hard_forbidden:")
        hf_raw = spec.get("hard_forbidden")
        hf = list(hf_raw) if isinstance(hf_raw, (list, tuple)) else []
        if hf:
            for lbl in hf:
                lines.append(f"  - {json.dumps(str(lbl))}")
        else:
            lines[-1] = "hard_forbidden: []"
        return "\n".join(lines) + "\n"

    def to_markdown(self) -> str:
        """Render a concise human-readable Markdown campaign plan summary."""
        lines = [
            f"# Demotic Campaign Plan: `{self.target_id}` ({'APPROVED' if self.launch_approved else 'BLOCKED'})",
            "",
            self.summary,
            "",
            f"- **Designability:** `{self.designability.verdict}` "
            f"(`{self.designability.n_reachable}/{self.designability.n_required}` reachable, "
            f"score={self.designability.designability_score:.3f}, source=`{self.designability.epitope_source}`)",
            f"- **Binder length window:** `{self.recommended_binder_length_range[0]}..{self.recommended_binder_length_range[1]} aa`",
        ]
        if self.schedule_optimization.chosen is not None:
            ch = self.schedule_optimization.chosen
            lines.append(
                f"- **Optimal draw schedule:** `{ch.name}` (`{self.schedule_optimization.recommended_regime}`, "
                f"recall={ch.expected_recall:.1%}, {ch.total_evaluations:,} evals, "
                f"{ch.speedup_vs_fwer_uniform:.2f}x faster than uniform FWER)"
            )
        if self.do_not_do:
            lines.append("")
            lines.append("### DO-NOT-DO Vetoes")
            for v in self.do_not_do:
                lines.append(f"- DO NOT {v}")
        return "\n".join(lines)


def compile_campaign_plan(
    target_pose: Pose,
    *,
    target_id: str | None = None,
    required_epitope: str | Sequence[str] = (),
    forbidden_patches: str | Sequence[str] = (),
    hard_forbidden: str | Sequence[str] = (),
    explicit_glycan_sites: Sequence[str] = (),
    target_chains: Sequence[str] | None = None,
    n_designs: int = 48,
    sigma_w: float = 0.063,
    threshold: float = 0.70,
    margin: float = 0.03,
    delta: float = 0.05,
    target_recall: float = 0.95,
    single_draw_icc: float | None = None,
    modality: Literal["miniprotein", "vhh_nanobody"] = "miniprotein",
    cost_per_eval_usd: float | None = None,
) -> CompiledCampaignPlan:
    """Compile a complete, designability-certified, compute-priced campaign plan before spending GPU."""
    # Automatically choose attractor-safe binder length windows (avoiding 73..76 aa ubiquitin attractor!)
    len_range = (50, 64) if modality == "miniprotein" else (112, 130)
    des = assess_target_designability(
        target_pose,
        target_id=target_id,
        required_epitope=required_epitope,
        forbidden_patches=forbidden_patches,
        hard_forbidden=hard_forbidden,
        explicit_glycan_sites=explicit_glycan_sites,
        target_chains=target_chains,
        binder_length_range=len_range,
        auto_discover_fallback=True,
    )
    sched = optimize_draw_schedule(
        n_designs=n_designs,
        sigma_w=sigma_w,
        threshold=threshold,
        margin=margin,
        delta=delta,
        target_recall=target_recall,
        single_draw_icc=single_draw_icc,
        cost_per_eval_usd=cost_per_eval_usd,
    )

    vetoes: list[str] = []
    if not des.eligible:
        vetoes.append(
            f"launch GPU generation on `{des.target_id}` as specified (`{des.verdict}`): "
            "switch to a fallback discovered epitope or a higher-designability target first."
        )
    if des.n_glycan_sites > 0:
        vetoes.append(
            "put the full directional glycan cone mask into per-residue `not_binding` (double-inflates "
            "exclusion by +10 A); enforce glycan clearance via `check_epitope_reachability` + post-fold `check_binder_glycan_clash`."
        )
    if sched.recommended_regime == "uniform_sampling":
        vetoes.append(
            f"use aggressive 1-draw successive halving at SNR={sched.snr:.2f}; early rungs wipe out true positives."
        )
    vetoes.append(
        "fold natural target chains in single-sequence `msa: empty` mode or omit catalytic metal ions (ZN/CA)."
    )
    vetoes.append("promote candidates on raw unrelaxed geometry or single-family consensus alone.")

    launch_ok = bool(des.eligible and sched.chosen is not None)
    gen_spec: dict[str, object] = {
        "target_id": des.target_id,
        "modality": modality,
        "binder_length_range": list(len_range),
        "required_epitope": list(des.reconciled_epitope or des.required_epitope),
        "hard_forbidden": list(
            [hard_forbidden] if isinstance(hard_forbidden, str) else hard_forbidden
        ),
        "glycan_enforcement": "volumetric_reachability_and_postfold_cone_clash",
        "schedule": sched.chosen.name if sched.chosen else None,
        "draws_per_rung": list(sched.chosen.draws_per_rung) if sched.chosen else [],
        "expected_evaluations": sched.chosen.total_evaluations if sched.chosen else None,
    }
    summary = (
        f"{'APPROVED' if launch_ok else 'BLOCKED'} campaign plan for `{des.target_id}`: "
        f"designability={des.verdict} ({des.n_reachable}/{des.n_required} reachable, score={des.designability_score:.2f}), "
        f"schedule={sched.chosen.name if sched.chosen else 'NONE'} "
        f"({sched.chosen.total_evaluations:,} evals)"
        if sched.chosen
        else f"BLOCKED campaign plan for `{des.target_id}`: designability={des.verdict}, no feasible schedule."
    )
    return CompiledCampaignPlan(
        target_id=des.target_id,
        launch_approved=launch_ok,
        designability=des,
        schedule_optimization=sched,
        recommended_binder_length_range=len_range,
        do_not_do=tuple(vetoes),
        generator_spec_dict=gen_spec,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_pose(target_pose),
            parameters={
                "target_id": des.target_id,
                "launch_approved": launch_ok,
                "modality": modality,
            },
            device="cpu",
        ),
    )
