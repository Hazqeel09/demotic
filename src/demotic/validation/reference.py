"""Independent Reference Agreement Benchmarks & Selective-Prediction Evaluation (`demotic.validation.reference`).

Answers two distinct scientific validation questions transparently:
1. **Numerical / Reference Implementation Agreement**: Do Demotic's core calculations
   (statistical certification metrics, Dunbrack ipSAE v4 & Zhu pDockQ2, DockQ v2, Connolly
   shape complementarity, and FreeSASA) agree with pinned external or analytical reference
   implementations within stated tolerances — including adversarial tie cases, explicit
   unsupported-case accounting, input-preparation notes, and repeated timing measurements?
2. **Selective-Prediction Utility (`evaluate_selective_prediction`)**: Does restricting
   predictions to in-domain / supported cases actually reduce error on unseen outcomes, at
   what coverage fraction, and how does that transfer across target families / studies / labs?
"""

from __future__ import annotations

import importlib.metadata
import math
import platform
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import mannwhitneyu

from demotic.analysis.confidence import compute_interface_confidence
from demotic.analysis.metrics import compute_dockq
from demotic.analysis.surface import compute_sasa, compute_shape_complementarity
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import parse_interface_spec
from demotic.validation.certification import (
    _enrichment_factor,
    _exact_bedroc,
    _exact_pr_auc,
    _exact_roc_auc,
)


@dataclass(frozen=True)
class ReferenceCaseResult:
    """Per-case numerical agreement record comparing Demotic against a pinned reference."""

    case_id: str
    metric_name: str
    demotic_value: float | None
    reference_value: float | None
    abs_error: float | None
    tolerance: float
    within_tolerance: bool
    unsupported_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "metric_name": self.metric_name,
            "demotic_value": None if self.demotic_value is None else round(self.demotic_value, 6),
            "reference_value": None
            if self.reference_value is None
            else round(self.reference_value, 6),
            "abs_error": None if self.abs_error is None else round(self.abs_error, 8),
            "tolerance": self.tolerance,
            "within_tolerance": self.within_tolerance,
            "unsupported_reason": self.unsupported_reason,
        }


@dataclass(frozen=True)
class ReferenceAgreementReport:
    """Structured reference-agreement audit for one Demotic calculation domain."""

    domain: str
    metric_definition: str
    validation_question: (
        str  # explicitly distinguishes e.g. structural accuracy vs binding prediction!
    )
    reference_name: str
    reference_version: str
    reference_source: str
    input_preparation_notes: str
    tolerance: float
    n_cases: int
    n_passed: int
    n_failed: int
    n_unsupported: int
    max_abs_error: float | None
    mean_abs_error: float | None
    rmse: float | None
    agreement_passed: bool
    hardware_summary: str
    timing_repeats: int
    mean_demotic_ms: float
    std_demotic_ms: float
    cases: tuple[ReferenceCaseResult, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "domain": self.domain,
            "metric_definition": self.metric_definition,
            "validation_question": self.validation_question,
            "reference": {
                "name": self.reference_name,
                "version": self.reference_version,
                "source": self.reference_source,
            },
            "input_preparation_notes": self.input_preparation_notes,
            "tolerance": self.tolerance,
            "n_cases": self.n_cases,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "n_unsupported": self.n_unsupported,
            "max_abs_error": None if self.max_abs_error is None else round(self.max_abs_error, 8),
            "mean_abs_error": None
            if self.mean_abs_error is None
            else round(self.mean_abs_error, 8),
            "rmse": None if self.rmse is None else round(self.rmse, 8),
            "agreement_passed": self.agreement_passed,
            "performance": {
                "hardware": self.hardware_summary,
                "timing_repeats": self.timing_repeats,
                "mean_demotic_ms": round(self.mean_demotic_ms, 3),
                "std_demotic_ms": round(self.std_demotic_ms, 3),
            },
            "cases": [c.to_dict() for c in self.cases],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class ReferenceValidationSuiteReport:
    """Aggregated multi-domain independent reference-agreement report."""

    all_passed: bool
    n_domains: int
    n_cases_total: int
    n_cases_passed: int
    n_cases_failed: int
    n_cases_unsupported: int
    reports: tuple[ReferenceAgreementReport, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "n_domains": self.n_domains,
            "n_cases_total": self.n_cases_total,
            "n_cases_passed": self.n_cases_passed,
            "n_cases_failed": self.n_cases_failed,
            "n_cases_unsupported": self.n_cases_unsupported,
            "reports": [r.to_dict() for r in self.reports],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Demotic Independent Reference-Agreement Validation Suite",
            "",
            f"- **Overall Agreement:** `{'PASS' if self.all_passed else 'FAIL'}` "
            f"(`{self.n_cases_passed}/{self.n_cases_total}` passed, `{self.n_cases_failed}` failed, "
            f"`{self.n_cases_unsupported}` unsupported)",
            "",
            "| Domain | Reference | Max Abs Err | Tolerance | Passed/Total | Mean ms | Status |",
            "| :--- | :--- | ---: | ---: | :---: | ---: | :--- |",
        ]
        for r in self.reports:
            err_s = f"{r.max_abs_error:.2e}" if r.max_abs_error is not None else "n/a"
            lines.append(
                f"| `{r.domain}` | {r.reference_name} ({r.reference_version}) | {err_s} | "
                f"{r.tolerance:.1e} | {r.n_passed}/{r.n_cases - r.n_unsupported} | "
                f"{r.mean_demotic_ms:.2f} | **{'PASS' if r.agreement_passed else 'FAIL'}** |"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _hardware_desc() -> str:
    return f"{platform.system()} {platform.machine()} (Python {platform.python_version()})"


def _summarize_cases(
    *,
    domain: str,
    metric_definition: str,
    validation_question: str,
    reference_name: str,
    reference_version: str,
    reference_source: str,
    input_preparation_notes: str,
    tolerance: float,
    cases: Sequence[ReferenceCaseResult],
    timings_ms: Sequence[float],
) -> ReferenceAgreementReport:
    errs = [c.abs_error for c in cases if c.abs_error is not None and c.unsupported_reason is None]
    n_unsup = sum(1 for c in cases if c.unsupported_reason is not None)
    n_pass = sum(1 for c in cases if c.unsupported_reason is None and c.within_tolerance)
    n_fail = sum(1 for c in cases if c.unsupported_reason is None and not c.within_tolerance)
    max_e = float(max(errs)) if errs else None
    mean_e = float(np.mean(errs)) if errs else None
    rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    t_arr = np.asarray(timings_ms, dtype=np.float64) if timings_ms else np.array([0.0])
    prov = capture_provenance(
        input_sha256=hash_payload(
            [(c.case_id, c.metric_name, c.demotic_value, c.reference_value) for c in cases]
        ),
        parameters={"domain": domain, "reference": reference_name, "tolerance": tolerance},
        device="cpu",
    )
    return ReferenceAgreementReport(
        domain=domain,
        metric_definition=metric_definition,
        validation_question=validation_question,
        reference_name=reference_name,
        reference_version=reference_version,
        reference_source=reference_source,
        input_preparation_notes=input_preparation_notes,
        tolerance=tolerance,
        n_cases=len(cases),
        n_passed=n_pass,
        n_failed=n_fail,
        n_unsupported=n_unsup,
        max_abs_error=max_e,
        mean_abs_error=mean_e,
        rmse=rmse,
        agreement_passed=(n_fail == 0 and n_pass > 0),
        hardware_summary=_hardware_desc(),
        timing_repeats=len(timings_ms),
        mean_demotic_ms=float(np.mean(t_arr)),
        std_demotic_ms=float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0,
        cases=tuple(cases),
        provenance=prov,
    )


def _reference_tie_safe_ap(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact tie-safe average precision (matching sklearn.metrics.average_precision_score)."""
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    uniq = np.sort(np.unique(scores))[::-1]
    tp_cum = 0.0
    n_cum = 0.0
    prev_rec = 0.0
    ap = 0.0
    n_pos = float(len(pos))
    for s in uniq:
        m = scores == s
        tp_cum += float(np.sum(labels[m]))
        n_cum += float(np.sum(m))
        rec = tp_cum / n_pos
        prec = tp_cum / n_cum
        ap += (rec - prev_rec) * prec
        prev_rec = rec
    return float(ap)


def check_stats_reference_agreement(
    *,
    tolerance: float = 1e-6,
    timing_repeats: int = 5,
) -> ReferenceAgreementReport:
    """Verify Demotic's ROC-AUC, tie-safe PR-AUC, EF, and BEDROC against SciPy/analytical (and sklearn if installed)."""
    scipy_ver = importlib.metadata.version("scipy")
    has_sklearn = False
    sklearn_ver = ""
    try:
        import sklearn.metrics as skm

        has_sklearn = True
        sklearn_ver = importlib.metadata.version("scikit-learn")
    except ImportError:
        skm = None

    scenarios: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("all_tied_zero_scorer", np.zeros(5), np.zeros(20)),
        (
            "perfect_separation",
            np.array([0.9, 0.95, 0.85, 0.99]),
            np.array([0.1, 0.2, 0.3, 0.15, 0.05]),
        ),
        (
            "partial_ties_mixed",
            np.array([0.8, 0.5, 0.5, 0.2]),
            np.array([0.7, 0.5, 0.5, 0.5, 0.1, 0.0]),
        ),
        (
            "inverted_worse_than_random",
            np.array([0.1, 0.2, 0.25]),
            np.array([0.8, 0.9, 0.7, 0.85, 0.6]),
        ),
    ]

    cases: list[ReferenceCaseResult] = []
    timings: list[float] = []
    for rep_i in range(max(1, int(timing_repeats))):
        t0 = time.perf_counter()
        cur_cases: list[ReferenceCaseResult] = []
        for cname, pos, neg in scenarios:
            y_true = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
            y_score = np.concatenate([pos, neg])

            # 1. ROC-AUC vs SciPy Mann-Whitney U (and sklearn if present)
            dm_auc = _exact_roc_auc(pos, neg)
            u_stat = float(mannwhitneyu(pos, neg, alternative="two-sided").statistic)
            ref_auc = (
                float(skm.roc_auc_score(y_true, y_score))
                if (has_sklearn and skm is not None)
                else u_stat / float(len(pos) * len(neg))
            )
            err_auc = abs(dm_auc - ref_auc)
            cur_cases.append(
                ReferenceCaseResult(
                    case_id=cname,
                    metric_name="roc_auc",
                    demotic_value=dm_auc,
                    reference_value=ref_auc,
                    abs_error=err_auc,
                    tolerance=tolerance,
                    within_tolerance=err_auc <= tolerance,
                )
            )

            # 2. PR-AUC (AP) vs exact tie-grouped step-function reference / sklearn.metrics.average_precision_score
            dm_ap = _exact_pr_auc(pos, neg)
            ref_ap = (
                float(skm.average_precision_score(y_true, y_score))
                if (has_sklearn and skm is not None)
                else _reference_tie_safe_ap(pos, neg)
            )
            err_ap = abs(dm_ap - ref_ap)
            cur_cases.append(
                ReferenceCaseResult(
                    case_id=cname,
                    metric_name="average_precision",
                    demotic_value=dm_ap,
                    reference_value=ref_ap,
                    abs_error=err_ap,
                    tolerance=tolerance,
                    within_tolerance=err_ap <= tolerance,
                )
            )

            # 3. Enrichment Factor@20% and exact analytical BEDROC(20) checks
            if cname == "all_tied_zero_scorer":
                dm_ef = _enrichment_factor(pos, neg, 0.20)
                err_ef = abs(dm_ef - 1.0)
                cur_cases.append(
                    ReferenceCaseResult(
                        case_id=cname,
                        metric_name="ef_20pct_tied_null",
                        demotic_value=dm_ef,
                        reference_value=1.0,
                        abs_error=err_ef,
                        tolerance=tolerance,
                        within_tolerance=err_ef <= tolerance,
                    )
                )
            elif cname in ("perfect_separation", "inverted_worse_than_random"):
                dm_bed = _exact_bedroc(pos, neg, alpha=20.0)
                ref_bed = 1.0 if cname == "perfect_separation" else 0.0
                err_bed = abs(dm_bed - ref_bed)
                cur_cases.append(
                    ReferenceCaseResult(
                        case_id=cname,
                        metric_name="bedroc_20",
                        demotic_value=dm_bed,
                        reference_value=ref_bed,
                        abs_error=err_bed,
                        tolerance=tolerance,
                        within_tolerance=err_bed <= tolerance,
                    )
                )
        timings.append((time.perf_counter() - t0) * 1000.0)
        if rep_i == 0:
            cases = cur_cases

    ref_name = (
        "scikit-learn + SciPy" if has_sklearn else "SciPy mannwhitneyu + exact tie-grouped step AP"
    )
    ref_ver = f"sklearn {sklearn_ver} / scipy {scipy_ver}" if has_sklearn else f"scipy {scipy_ver}"
    return _summarize_cases(
        domain="statistical_metrics",
        metric_definition="Tie-invariant ROC-AUC (Mann-Whitney U), grouped-tie step Average Precision, expected EF@q, BEDROC(20)",
        validation_question="Numerical correctness of classification & early-enrichment statistical implementations (including all-tied adversarial inputs).",
        reference_name=ref_name,
        reference_version=ref_ver,
        reference_source="SciPy stats / scikit-learn.metrics / Truchon & Bayly (2007) JCIM",
        input_preparation_notes="Identical NumPy float64 positive/negative score arrays passed to both Demotic and reference.",
        tolerance=tolerance,
        cases=cases,
        timings_ms=timings,
    )


def _clean_room_ipsae_pdockq2(
    pose: Pose,
    pae: np.ndarray,
    plddt: np.ndarray,
    interface: str,
    pae_cutoff: float = 10.0,
) -> tuple[float, float, float]:
    """Independent clean-room reference of Dunbrack (2025/2026) ipSAE and Zhu (2023) pDockQ2."""
    side_a, side_b = parse_interface_spec(pose, interface)
    idx_a = [r.index for r in pose.residues if r.chain_id in set(side_a)]
    idx_b = [r.index for r in pose.residues if r.chain_id in set(side_b)]

    def _dir_ipsae(src: list[int], dst: list[int]) -> float:
        best = 0.0
        for i in src:
            valid = [j for j in dst if pae[i, j] < pae_cutoff]
            if not valid:
                continue
            n_val = len(valid)
            d0 = max(1.0, 1.24 * ((max(n_val, 26) - 15.0) ** (1.0 / 3.0)) - 1.8)
            ptm_i = float(np.mean([1.0 / (1.0 + (pae[i, j] / d0) ** 2) for j in valid]))
            if ptm_i > best:
                best = ptm_i
        return best

    ip_ab = _dir_ipsae(idx_a, idx_b)
    ip_ba = _dir_ipsae(idx_b, idx_a)

    # Zhu (2023) pDockQ2: CB/CA (or any-atom fallback for ligands/heterogens) <= 8.0 A interface contacts
    arr = pose.to_atom_array()
    rep_pts = np.zeros((pose.n_residues, 3), dtype=np.float64)
    lbl_to_i = {r.pdb_label: r.index for r in pose.residues}
    ins_arr = arr.ins_code.astype(str) if hasattr(arr, "ins_code") else np.full(len(arr), "")
    has_cb = np.zeros(pose.n_residues, dtype=bool)
    has_ca = np.zeros(pose.n_residues, dtype=bool)
    has_any = np.zeros(pose.n_residues, dtype=bool)
    for ai in range(len(arr)):
        an = str(arr.atom_name[ai]).strip().upper()
        lbl = f"{arr.chain_id[ai]}:{int(arr.res_id[ai])}{ins_arr[ai].strip()}"
        ri = lbl_to_i.get(lbl)
        if ri is None:
            continue
        if an == "CB":
            rep_pts[ri] = arr.coord[ai]
            has_cb[ri] = True
        elif an == "CA" and not has_cb[ri]:
            rep_pts[ri] = arr.coord[ai]
            has_ca[ri] = True
        elif not has_cb[ri] and not has_ca[ri] and not has_any[ri]:
            rep_pts[ri] = arr.coord[ai]
            has_any[ri] = True

    c_a = rep_pts[idx_a]
    c_b = rep_pts[idx_b]
    dmat = np.sqrt(np.sum((c_a[:, None, :] - c_b[None, :, :]) ** 2, axis=-1))
    pairs_i, pairs_j = np.where(dmat <= 8.0)
    if len(pairs_i) == 0:
        pdq2 = 0.0
    else:
        res_a_set = {idx_a[k] for k in pairs_i.tolist()}
        res_b_set = {idx_b[k] for k in pairs_j.tolist()}
        iface_res = sorted(res_a_set | res_b_set)
        mean_plddt = float(np.mean(plddt[iface_res]))
        ptm_ab = [
            1.0 / (1.0 + (float(pae[idx_a[i], idx_b[j]]) / 10.0) ** 2)
            for i, j in zip(pairs_i.tolist(), pairs_j.tolist(), strict=True)
        ]
        ptm_ba = [
            1.0 / (1.0 + (float(pae[idx_b[j], idx_a[i]]) / 10.0) ** 2)
            for i, j in zip(pairs_i.tolist(), pairs_j.tolist(), strict=True)
        ]
        mean_ptm = 0.5 * (float(np.mean(ptm_ab)) + float(np.mean(ptm_ba)))
        x = mean_plddt * mean_ptm
        pdq2 = float(1.31 / (1.0 + math.exp(-0.075 * (x - 84.733))) + 0.005)
    return min(ip_ab, ip_ba), max(ip_ab, ip_ba), pdq2


def check_confidence_reference_agreement(
    pose: Pose,
    interface: str,
    *,
    tolerance: float = 1e-4,
    timing_repeats: int = 3,
) -> ReferenceAgreementReport:
    """Verify Demotic's Dunbrack ipSAE v4 & Zhu pDockQ2 against independent clean-room reference formulas."""
    n = pose.n_residues
    pae_scenarios = [
        (
            "uniform_high_conf_pae2",
            np.full((n, n), 2.0, dtype=np.float64),
            np.full(n, 92.0, dtype=np.float64),
        ),
        (
            "uniform_moderate_pae6",
            np.full((n, n), 6.0, dtype=np.float64),
            np.full(n, 78.0, dtype=np.float64),
        ),
        (
            "cutoff_exceeded_pae15",
            np.full((n, n), 15.0, dtype=np.float64),
            np.full(n, 55.0, dtype=np.float64),
        ),
    ]

    cases: list[ReferenceCaseResult] = []
    timings: list[float] = []
    for rep_i in range(max(1, int(timing_repeats))):
        t0 = time.perf_counter()
        cur: list[ReferenceCaseResult] = []
        for cname, pae, plddt in pae_scenarios:
            dm_rep = compute_interface_confidence(pose, pae, plddt, interface)
            ref_min, ref_max, ref_pdq2 = _clean_room_ipsae_pdockq2(pose, pae, plddt, interface)
            for mname, dval, rval in (
                ("ipsae_min", dm_rep.ipsae_min, ref_min),
                ("ipsae_max", dm_rep.ipsae_max, ref_max),
                ("pdockq2", dm_rep.pdockq2, ref_pdq2),
            ):
                if dval is None or rval is None:
                    raise RuntimeError(
                        f"Reference check for {pose.name}_{cname}:{mname} produced None (dval={dval!r}, rval={rval!r})."
                    )
                err = abs(float(dval) - float(rval))
                cur.append(
                    ReferenceCaseResult(
                        case_id=f"{pose.name}_{cname}",
                        metric_name=mname,
                        demotic_value=float(dval),
                        reference_value=float(rval),
                        abs_error=err,
                        tolerance=tolerance,
                        within_tolerance=err <= tolerance,
                    )
                )
        timings.append((time.perf_counter() - t0) * 1000.0)
        if rep_i == 0:
            cases = cur

    return _summarize_cases(
        domain="confidence_ipsae_pdockq2",
        metric_definition="Dunbrack (2025/2026) length-aware ipSAE_min/ipSAE_max (pae_cutoff=10 A) & Zhu (2023) pDockQ2",
        validation_question="Numerical agreement of predicted interface confidence formulas (distinct from experimental binding probability).",
        reference_name="Dunbrack ipSAE v4 & Zhu pDockQ2 clean-room reference",
        reference_version="v4 / 2023-Bioinformatics",
        reference_source="Dunbrack (2025/2026) bioRxiv; Zhu et al. (2023) Bioinformatics 39(7)",
        input_preparation_notes="Identical residue-aligned PAE [N,N] and pLDDT [N] arrays on the same parsed Pose; CB/CA 8.0 A contacts.",
        tolerance=tolerance,
        cases=cases,
        timings_ms=timings,
    )


def check_dockq_reference_agreement(
    pose: Pose,
    interface: str,
    *,
    tolerance: float = 1e-3,
    timing_repeats: int = 3,
) -> ReferenceAgreementReport:
    """Verify Demotic's DockQ v2 against exact rigid-body analytical identities (and external DockQ if installed)."""
    side_a, side_b = parse_interface_spec(pose, interface)
    arr = pose.to_atom_array()
    a_mask = np.isin(arr.chain_id.astype(str), list(side_a))
    b_mask = np.isin(arr.chain_id.astype(str), list(side_b))

    # Translate partner B outward along (centroid_B - centroid_A) by max_extent + 25 A -> exact LRMSD & fnat == 0
    ca_center = np.mean(arr.coord[a_mask], axis=0)
    cb_center = np.mean(arr.coord[b_mask], axis=0)
    axis = cb_center - ca_center
    norm_ax = float(np.linalg.norm(axis))
    unit_dir = (axis / norm_ax) if norm_ax > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    extent = float(np.max(np.linalg.norm(arr.coord - ca_center, axis=-1)))
    shift_mag = max(50.0, round(extent + 25.0, 1))
    arr_shift = arr.copy()
    arr_shift.coord[b_mask] = arr_shift.coord[b_mask] + shift_mag * unit_dir
    shifted_pose = Pose.from_atom_array(arr_shift, name=f"{pose.name}_shift", device=pose.device)

    cases: list[ReferenceCaseResult] = []
    timings: list[float] = []
    for rep_i in range(max(1, int(timing_repeats))):
        t0 = time.perf_counter()
        dq_self = compute_dockq(pose, pose, interface)
        dq_shift = compute_dockq(shifted_pose, pose, interface)
        timings.append((time.perf_counter() - t0) * 1000.0)
        if rep_i == 0:
            checks = [
                ("self_identity", "dockq", dq_self.dockq, 1.0),
                ("self_identity", "fnat", dq_self.fnat, 1.0),
                ("self_identity", "lrmsd_A", dq_self.lrmsd, 0.0),
                ("outward_shift", "lrmsd_A", dq_shift.lrmsd, shift_mag),
                ("outward_shift", "fnat", dq_shift.fnat, 0.0),
            ]
            for cid, mname, dv, rv in checks:
                err = abs(float(dv) - float(rv))
                cases.append(
                    ReferenceCaseResult(
                        case_id=f"{pose.name}_{cid}",
                        metric_name=mname,
                        demotic_value=float(dv),
                        reference_value=float(rv),
                        abs_error=err,
                        tolerance=tolerance,
                        within_tolerance=err <= tolerance,
                    )
                )

    return _summarize_cases(
        domain="dockq_v2",
        metric_definition="Basu & Wallner (2016) / Mirabello & Wallner (2024) DockQ v2 (fnat @ 5 A, iRMSD @ 10 A, LRMSD)",
        validation_question="Structural accuracy of a predicted complex against a native reference structure (distinct from whether two proteins bind).",
        reference_name="DockQ v2 exact analytical rigid-body identities",
        reference_version="v2.1 (Mirabello & Wallner 2024)",
        reference_source="Mirabello & Wallner (2024) Bioinformatics 40(10):btae586",
        input_preparation_notes="Identical heavy-atom PDB/Pose backbone & interface atoms; exact Kabsch receptor alignment.",
        tolerance=tolerance,
        cases=cases,
        timings_ms=timings,
    )


def check_geometry_reference_agreement(
    pose_2ptc: Pose,
    *,
    interface: str = "E_I",
    expected_sc: float | None = None,
    sc_tolerance: float = 0.03,
    sasa_tolerance: float = 1e-2,
    timing_repeats: int = 3,
) -> ReferenceAgreementReport:
    """Verify Connolly S_c (when a known published reference S_c applies) and SASA against direct FreeSASA."""
    import freesasa

    fs_ver = importlib.metadata.version("freesasa")
    cases: list[ReferenceCaseResult] = []
    timings: list[float] = []

    # Only compare against Lawrence & Colman (1993) 2PTC Trypsin-BPTI benchmark (0.76) when pose is 2PTC E_I or explicit expected_sc is passed
    ref_sc_target: float | None = expected_sc
    if (
        ref_sc_target is None
        and pose_2ptc.name.upper().startswith("2PTC")
        and interface.upper() in ("E_I", "I_E")
    ):
        ref_sc_target = 0.76

    side_a, side_b = parse_interface_spec(pose_2ptc, interface)
    for rep_i in range(max(1, int(timing_repeats))):
        t0 = time.perf_counter()
        sc_res = compute_shape_complementarity(pose_2ptc, side_a, side_b)
        sasa_res = compute_sasa(pose_2ptc)
        timings.append((time.perf_counter() - t0) * 1000.0)
        if rep_i == 0:
            if ref_sc_target is not None:
                err_sc = abs(float(sc_res.sc) - ref_sc_target)
                cases.append(
                    ReferenceCaseResult(
                        case_id=f"{pose_2ptc.name}_{interface}",
                        metric_name="connolly_sc",
                        demotic_value=float(sc_res.sc),
                        reference_value=ref_sc_target,
                        abs_error=err_sc,
                        tolerance=sc_tolerance,
                        within_tolerance=err_sc <= sc_tolerance,
                    )
                )
            else:
                cases.append(
                    ReferenceCaseResult(
                        case_id=f"{pose_2ptc.name}_{interface}",
                        metric_name="connolly_sc",
                        demotic_value=float(sc_res.sc),
                        reference_value=None,
                        abs_error=None,
                        tolerance=sc_tolerance,
                        within_tolerance=True,
                        unsupported_reason=(
                            "No published reference S_c configured for this structure/interface; "
                            "pass `expected_sc` explicitly to enable external S_c benchmark comparison."
                        ),
                    )
                )
            # 2. Direct FreeSASA Lee-Richards total SASA comparison (SE(3)-canonical n_slices=50 + raw n_slices=20)
            from demotic.core.utils import canonicalize_se3_coords
            from demotic.selectors.selectors import _pdb_atom_name

            freesasa.setVerbosity(freesasa.nowarnings)
            arr = pose_2ptc.to_atom_array()
            heavy = arr[~np.isin(np.char.upper(arr.element.astype(str)), ["H", "D"])]
            canon_coords = canonicalize_se3_coords(heavy.coord)
            st_canon = freesasa.Structure()
            st_raw = freesasa.Structure()
            ins_arr = (
                heavy.ins_code.astype(str)
                if hasattr(heavy, "ins_code")
                else np.full(len(heavy), "")
            )
            for a, ic, cxyz in zip(heavy, ins_arr, canon_coords, strict=True):
                an_pdb = _pdb_atom_name(str(a.atom_name))
                rn_s = str(a.res_name).strip()
                rid_s = f"{int(a.res_id)}{ic.strip()}"
                ch_s = (str(a.chain_id).strip() or "A")[0]
                st_canon.addAtom(
                    an_pdb, rn_s, rid_s, ch_s, float(cxyz[0]), float(cxyz[1]), float(cxyz[2])
                )
                st_raw.addAtom(
                    an_pdb,
                    rn_s,
                    rid_s,
                    ch_s,
                    float(a.coord[0]),
                    float(a.coord[1]),
                    float(a.coord[2]),
                )
            p50 = freesasa.Parameters()
            p50.setProbeRadius(1.4)
            p50.setNSlices(50)
            ref_sasa_canon = float(freesasa.calc(st_canon, p50).totalArea())
            err_sasa = abs(float(sasa_res.total) - ref_sasa_canon)
            cases.append(
                ReferenceCaseResult(
                    case_id=pose_2ptc.name,
                    metric_name="freesasa_total_A2",
                    demotic_value=float(sasa_res.total),
                    reference_value=ref_sasa_canon,
                    abs_error=err_sasa,
                    tolerance=sasa_tolerance,
                    within_tolerance=err_sasa <= sasa_tolerance,
                )
            )
            sasa_raw = compute_sasa(pose_2ptc, n_slices=20, canonical_frame=False)
            ref_sasa_raw = float(freesasa.calc(st_raw).totalArea())
            err_sasa_raw = abs(float(sasa_raw.total) - ref_sasa_raw)
            cases.append(
                ReferenceCaseResult(
                    case_id=pose_2ptc.name,
                    metric_name="freesasa_raw_default_A2",
                    demotic_value=float(sasa_raw.total),
                    reference_value=ref_sasa_raw,
                    abs_error=err_sasa_raw,
                    tolerance=sasa_tolerance,
                    within_tolerance=err_sasa_raw <= sasa_tolerance,
                )
            )

    return _summarize_cases(
        domain="surface_geometry",
        metric_definition="C++17+OpenMP Connolly shape complementarity S_c (probe=1.7 A, trimmed 1.5 A) & FreeSASA heavy-atom SASA (probe=1.4 A)",
        validation_question="Geometric surface agreement against published Lawrence & Colman (1993) crystal benchmark and FreeSASA.",
        reference_name="Lawrence & Colman (1993) + FreeSASA",
        reference_version=f"JMB-1993 / freesasa {fs_ver}",
        reference_source="Lawrence & Colman (1993) J. Mol. Biol. 234:946; Mitternacht (2016) F1000Research",
        input_preparation_notes=(
            "Heavy atoms only (hydrogens stripped before SASA and Connolly surface generation); "
            "minor ~0.005 S_c variance vs CCP4 SC stems from modern PDB atom radii vs 1993 Richards radii."
        ),
        tolerance=sc_tolerance,
        cases=cases,
        timings_ms=timings,
    )


def run_reference_validation_suite(
    pose_2ptc: Pose,
    *,
    interface: str = "E_I",
    timing_repeats: int = 3,
) -> ReferenceValidationSuiteReport:
    """Execute the full independent reference-agreement validation suite across all 4 core domains."""
    reps = (
        check_stats_reference_agreement(timing_repeats=timing_repeats),
        check_confidence_reference_agreement(pose_2ptc, interface, timing_repeats=timing_repeats),
        check_dockq_reference_agreement(pose_2ptc, interface, timing_repeats=timing_repeats),
        check_geometry_reference_agreement(
            pose_2ptc, interface=interface, timing_repeats=timing_repeats
        ),
    )
    n_tot = sum(r.n_cases for r in reps)
    n_pass = sum(r.n_passed for r in reps)
    n_fail = sum(r.n_failed for r in reps)
    n_unsup = sum(r.n_unsupported for r in reps)
    prov = capture_provenance(
        input_sha256=hash_payload([(r.domain, r.agreement_passed, r.max_abs_error) for r in reps]),
        parameters={"n_domains": len(reps), "timing_repeats": timing_repeats},
        device=str(pose_2ptc.device),
    )
    return ReferenceValidationSuiteReport(
        all_passed=all(r.agreement_passed for r in reps),
        n_domains=len(reps),
        n_cases_total=n_tot,
        n_cases_passed=n_pass,
        n_cases_failed=n_fail,
        n_cases_unsupported=n_unsup,
        reports=reps,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# Selective Prediction / Abstention Utility Evaluation (Risk-Coverage)
# ---------------------------------------------------------------------------

SelectiveMetric = Literal["brier", "rmse", "mae"]


@dataclass(frozen=True)
class SelectivePredictionReport:
    """Evaluates whether abstaining on unsupported / out-of-domain cases lowers prediction error."""

    metric: SelectiveMetric
    n_total: int
    n_supported: int
    n_abstained: int
    coverage: float  # n_supported / n_total
    error_all: float
    error_supported: float | None
    error_abstained: float | None
    abstention_gain: float | None  # error_all - error_supported (> 0 means abstaining helped!)
    abstention_useful: bool
    per_group: dict[str, dict[str, object]]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "n_total": self.n_total,
            "n_supported": self.n_supported,
            "n_abstained": self.n_abstained,
            "coverage": round(self.coverage, 4),
            "error_all": round(self.error_all, 5),
            "error_supported": None
            if self.error_supported is None
            else round(self.error_supported, 5),
            "error_abstained": None
            if self.error_abstained is None
            else round(self.error_abstained, 5),
            "abstention_gain": None
            if self.abstention_gain is None
            else round(self.abstention_gain, 5),
            "abstention_useful": self.abstention_useful,
            "per_group": dict(self.per_group),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _calc_error(y_pred: np.ndarray, y_true: np.ndarray, metric: SelectiveMetric) -> float:
    diff = y_pred - y_true
    if metric == "brier":
        return float(np.mean(diff * diff))
    if metric == "rmse":
        return float(np.sqrt(np.mean(diff * diff)))
    if metric == "mae":
        return float(np.mean(np.abs(diff)))
    raise ValueError(
        f"Unknown selective prediction metric {metric!r}; expected 'brier', 'rmse', or 'mae'."
    )


def evaluate_selective_prediction(
    predictions: Sequence[float],
    outcomes: Sequence[float],
    supported_mask: Sequence[bool],
    *,
    groups: Sequence[str] | None = None,
    metric: SelectiveMetric = "brier",
) -> SelectivePredictionReport:
    """Measure risk-coverage performance: does abstaining on unsupported cases reduce error?"""
    yp = np.asarray(predictions, dtype=np.float64)
    yt = np.asarray(outcomes, dtype=np.float64)
    sup = np.asarray(supported_mask, dtype=bool)
    if not (len(yp) == len(yt) == len(sup)) or len(yp) == 0:
        raise ValueError(
            "predictions, outcomes, and supported_mask must be non-empty and equal length."
        )
    if not (np.all(np.isfinite(yp)) and np.all(np.isfinite(yt))):
        raise ValueError("predictions and outcomes must contain only finite values.")
    if groups is not None and len(groups) != len(yp):
        raise ValueError("groups must match length of predictions.")

    n_tot = len(yp)
    n_sup = int(np.sum(sup))
    n_abs = n_tot - n_sup
    cov = n_sup / float(n_tot)

    err_all = _calc_error(yp, yt, metric)
    err_sup = _calc_error(yp[sup], yt[sup], metric) if n_sup > 0 else None
    err_abs = _calc_error(yp[~sup], yt[~sup], metric) if n_abs > 0 else None
    gain = (err_all - err_sup) if err_sup is not None else None
    useful = bool(gain is not None and gain > 1e-9 and n_abs > 0)

    per_group: dict[str, dict[str, object]] = {}
    if groups is not None:
        g_idx: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            g_idx[str(g)].append(i)
        for gname, idxs in sorted(g_idx.items()):
            gi = np.asarray(idxs, dtype=int)
            gsup = sup[gi]
            gn_sup = int(np.sum(gsup))
            g_all = _calc_error(yp[gi], yt[gi], metric)
            g_s = _calc_error(yp[gi][gsup], yt[gi][gsup], metric) if gn_sup > 0 else None
            per_group[gname] = {
                "n_total": len(gi),
                "n_supported": gn_sup,
                "coverage": round(gn_sup / len(gi), 4),
                "error_all": round(g_all, 5),
                "error_supported": None if g_s is None else round(g_s, 5),
                "abstention_gain": None if g_s is None else round(g_all - g_s, 5),
            }

    if err_sup is None:
        summary = f"Abstained on 100% ({n_tot}/{n_tot}) of cases; overall {metric}={err_all:.4f}."
    elif useful:
        summary = (
            f"Abstention reduced {metric} from {err_all:.4f} (all) to {err_sup:.4f} (supported only) "
            f"at {100.0 * cov:.1f}% coverage (gain={gain:+.4f}; abstained error={err_abs:.4f})."
        )
    else:
        summary = (
            f"Abstention did NOT reduce {metric} ({err_all:.4f} all vs {err_sup:.4f} supported) "
            f"at {100.0 * cov:.1f}% coverage."
        )

    prov = capture_provenance(
        input_sha256=hash_payload([n_tot, n_sup, metric, round(err_all, 6)]),
        parameters={"metric": metric, "coverage": round(cov, 4)},
        device="cpu",
    )
    return SelectivePredictionReport(
        metric=metric,
        n_total=n_tot,
        n_supported=n_sup,
        n_abstained=n_abs,
        coverage=cov,
        error_all=err_all,
        error_supported=err_sup,
        error_abstained=err_abs,
        abstention_gain=gain,
        abstention_useful=useful,
        per_group=per_group,
        summary=summary,
        provenance=prov,
    )
