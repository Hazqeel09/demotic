"""Consistent Candidate Evidence Reports & Cohort Reconciliation (`demotic.diagnostics.evidence_report`).

Assembles candidate identity, sequence/structure fingerprints, generation specification version,
revision history, required biophysical/statistical checks, repeated-prediction distributions,
control-panel composition, and experimental wet-lab observations into ONE coherent, auditable
report suitable for principal investigators and computational collaborators.

Enforced Consistency Rules (Refuses Silent Mixing via ``ConsistencyError``):
1. Refuses to merge records under the same ``candidate_id`` that carry different amino-acid
   sequences (or conflicting ``sequence_sha256``).
2. Refuses to silently combine records produced under different ``generation_spec_version``s or
   unlabeled cohorts.
3. Refuses to silently pool incompatible score definitions (e.g. ``ipsae_min`` vs ``median_ipsae``)
   under the same metric slot without explicit distinction.
4. Refuses to emit ``all_required_checks_passed = True`` if ANY required check is ``failed`` or
   ``missing`` — preventing a single-metric screening pass from being presented as a full-gate pass.
5. Provides explicit ``reconcile_cohort_summaries(...)`` to explain cohort denominator and gate-set
   differences (e.g., ``0/40 historical full-gate passes`` vs ``3/24 later screening passes``) and
   identify any missing linkage transparently.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from demotic.core.evidence import ClaimTier, EvidenceClaim, audit_evidence_claims
from demotic.core.pose import Pose
from demotic.core.provenance import (
    ProvenanceStamp,
    _package_version,
    capture_provenance,
    hash_payload,
    hash_pose,
)
from demotic.dbtl.ledger import AssayMeasurement
from demotic.types import DemoticError

CheckStatus = Literal["passed", "failed", "missing", "not_applicable"]


class ConsistencyError(DemoticError, ValueError):
    """Raised when candidate evidence records violate identity, spec, score-definition, or gate consistency."""


@dataclass(frozen=True)
class CandidateCheckResult:
    """Single required check entry with exact score definition, optimization lineage & source link."""

    check_name: str
    status: CheckStatus
    score_definition: str  # e.g. 'ipsae_min (Dunbrack d0res)' vs 'median_ipsae_across_5_draws'
    value: float | None = None
    unit: str = ""
    threshold_desc: str = ""
    convergence_definition: str = ""
    optimized_by_generator: bool = False
    source_report_ref: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "check_name": self.check_name,
            "status": self.status,
            "score_definition": self.score_definition,
            "value": None if self.value is None else round(float(self.value), 5),
            "unit": self.unit,
            "threshold_desc": self.threshold_desc,
            "convergence_definition": self.convergence_definition,
            "optimized_by_generator": self.optimized_by_generator,
            "source_report_ref": self.source_report_ref,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RevisionRecord:
    """Historical revision entry with explicit superseded status."""

    revision_id: str
    sequence_sha256: str
    structure_sha256: str
    generation_spec_version: str
    cohort_id: str
    superseded: bool = False
    superseded_by: str | None = None
    timestamp_utc: str = ""
    summary: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "revision_id": self.revision_id,
            "sequence_sha256": self.sequence_sha256,
            "structure_sha256": self.structure_sha256,
            "generation_spec_version": self.generation_spec_version,
            "cohort_id": self.cohort_id,
            "superseded": self.superseded,
            "superseded_by": self.superseded_by,
            "timestamp_utc": self.timestamp_utc,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class RepeatedPredictionSummary:
    """Repeated-draw distribution summary with explicit score & convergence definitions."""

    metric_name: str
    score_definition: str  # e.g. 'ipsae_min_per_draw_median_over_draws'
    n_draws: int
    median: float
    iqr: float
    min_val: float
    max_val: float
    lcb: float | None = None
    convergence_definition: str = ""  # e.g. 'fraction_of_draws_clearing_0.61'
    convergence_rate: float | None = None
    source_report_ref: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_name": self.metric_name,
            "score_definition": self.score_definition,
            "n_draws": self.n_draws,
            "median": round(self.median, 4),
            "iqr": round(self.iqr, 4),
            "min_val": round(self.min_val, 4),
            "max_val": round(self.max_val, 4),
            "lcb": None if self.lcb is None else round(self.lcb, 4),
            "convergence_definition": self.convergence_definition,
            "convergence_rate": None
            if self.convergence_rate is None
            else round(self.convergence_rate, 4),
            "source_report_ref": self.source_report_ref,
        }


@dataclass(frozen=True)
class ControlPanelSummary:
    """Control-panel composition and effective independent sample counts."""

    panel_name: str
    n_positive_controls: int
    n_negative_controls: int
    n_independent_parents: int
    bench_sha256: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "panel_name": self.panel_name,
            "n_positive_controls": self.n_positive_controls,
            "n_negative_controls": self.n_negative_controls,
            "n_independent_parents": self.n_independent_parents,
            "bench_sha256": self.bench_sha256,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CohortSummary:
    """Summary of one cohort / screening batch for explicit cross-cohort reconciliation."""

    cohort_id: str
    generation_spec_version: str
    gate_set_name: str  # e.g. 'full_biophysical_gates' vs 'screening_ipsae_only'
    n_candidates: int
    n_passed: int
    required_gates: tuple[str, ...]
    score_definitions: dict[str, str] = field(default_factory=dict)
    parent_cohort_id: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.n_candidates < 0 or self.n_passed < 0 or self.n_passed > self.n_candidates:
            raise ConsistencyError(
                f"CohortSummary {self.cohort_id!r} invalid counts: n_passed={self.n_passed} vs n_candidates={self.n_candidates}."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "cohort_id": self.cohort_id,
            "generation_spec_version": self.generation_spec_version,
            "gate_set_name": self.gate_set_name,
            "n_candidates": self.n_candidates,
            "n_passed": self.n_passed,
            "pass_rate": round(self.n_passed / max(self.n_candidates, 1), 4),
            "required_gates": list(self.required_gates),
            "score_definitions": dict(self.score_definitions),
            "parent_cohort_id": self.parent_cohort_id,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CohortReconciliationReport:
    """Explains exact differences between historical vs newer cohorts and identifies missing links."""

    cohorts: tuple[CohortSummary, ...]
    directly_comparable: bool
    differences: tuple[str, ...]
    missing_linkage: tuple[str, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_cohorts": len(self.cohorts),
            "directly_comparable": self.directly_comparable,
            "differences": list(self.differences),
            "missing_linkage": list(self.missing_linkage),
            "summary": self.summary,
            "cohorts": [c.to_dict() for c in self.cohorts],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def reconcile_cohort_summaries(cohorts: Sequence[CohortSummary]) -> CohortReconciliationReport:
    """Reconcile multiple cohorts (e.g. 0/40 full-gate vs 3/24 screening) without hiding gaps."""
    if not cohorts:
        raise ValueError("reconcile_cohort_summaries requires at least one CohortSummary.")

    diffs: list[str] = []
    missing_links: list[str] = []
    known_ids = {c.cohort_id for c in cohorts}

    if len(cohorts) >= 2:
        specs = {c.generation_spec_version for c in cohorts}
        if len(specs) > 1:
            diffs.append(f"Different generation specifications across cohorts: {sorted(specs)}.")
        gate_sets = {c.gate_set_name for c in cohorts}
        if len(gate_sets) > 1:
            diffs.append(
                f"Different gate sets evaluated ({sorted(gate_sets)}): screening pass counts are NOT "
                "equivalent to full-gate pass counts."
            )
        all_req_sets = [set(c.required_gates) for c in cohorts]
        if any(s != all_req_sets[0] for s in all_req_sets[1:]):
            for c in cohorts:
                diffs.append(
                    f"Cohort `{c.cohort_id}` ({c.n_passed}/{c.n_candidates}) evaluated gates: {list(c.required_gates)}."
                )
        # Detect incompatible or asymmetrically missing score definitions across cohorts
        all_metrics = {m for c in cohorts for m in c.score_definitions}
        for m in sorted(all_metrics):
            defs = {c.score_definitions.get(m, "<undeclared>") for c in cohorts}
            if len(defs) > 1:
                diffs.append(
                    f"Incompatible or undeclared score definitions for `{m}` across cohorts: {sorted(defs)}."
                )
        for c in cohorts[1:]:
            if c.parent_cohort_id is None:
                missing_links.append(
                    f"Cohort `{c.cohort_id}` does not declare `parent_cohort_id`: provenance link to "
                    f"earlier cohort `{cohorts[0].cohort_id}` is not established in the records."
                )
            elif c.parent_cohort_id not in known_ids:
                missing_links.append(
                    f"Cohort `{c.cohort_id}` references parent `{c.parent_cohort_id}` which is missing from this bundle."
                )

    comparable = len(diffs) == 0
    parts = [f"{c.cohort_id}: {c.n_passed}/{c.n_candidates} ({c.gate_set_name})" for c in cohorts]
    summary = f"Reconciled {len(cohorts)} cohort(s) [{'; '.join(parts)}]: " + (
        "cohorts are directly comparable."
        if comparable
        else f"NOT directly comparable ({len(diffs)} difference(s), {len(missing_links)} missing link(s))."
    )
    prov = capture_provenance(
        input_sha256=hash_payload([c.to_dict() for c in cohorts]),
        parameters={"n_cohorts": len(cohorts), "directly_comparable": comparable},
        device="cpu",
    )
    return CohortReconciliationReport(
        cohorts=tuple(cohorts),
        directly_comparable=comparable,
        differences=tuple(diffs),
        missing_linkage=tuple(missing_links),
        summary=summary,
        provenance=prov,
    )


@dataclass(frozen=True)
class CandidateEvidenceReport:
    """Coherent, consistency-enforced scientific evidence report for one candidate design."""

    # Identity & lineage
    candidate_id: str
    sequence: str
    sequence_sha256: str
    structure_sha256: str
    target_id: str
    construct_id: str
    cohort_id: str
    generation_spec_version: str
    predictor_version: str
    scoring_version: str
    # Check matrix & gate accounting
    checks: tuple[CandidateCheckResult, ...]
    n_passed: int
    n_failed: int
    n_missing: int
    n_not_applicable: int
    all_required_checks_passed: bool
    # Distributions, controls, claims & experimental outcomes
    repeated_predictions: tuple[RepeatedPredictionSummary, ...]
    control_panel: ControlPanelSummary | None
    evidence_claims: tuple[EvidenceClaim, ...]
    experimental_observations: tuple[AssayMeasurement, ...]
    revision_history: tuple[RevisionRecord, ...]
    cohort_reconciliation: CohortReconciliationReport | None
    # Decision summary
    claim_tier: ClaimTier
    strongest_supported_conclusion: str
    unresolved_questions: tuple[str, ...]
    warnings: tuple[str, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": {
                "candidate_id": self.candidate_id,
                "sequence_length": len(self.sequence),
                "sequence_sha256": self.sequence_sha256,
                "structure_sha256": self.structure_sha256,
                "target_id": self.target_id,
                "construct_id": self.construct_id,
                "cohort_id": self.cohort_id,
                "generation_spec_version": self.generation_spec_version,
                "predictor_version": self.predictor_version,
                "scoring_version": self.scoring_version,
            },
            "gate_summary": {
                "all_required_checks_passed": self.all_required_checks_passed,
                "n_passed": self.n_passed,
                "n_failed": self.n_failed,
                "n_missing": self.n_missing,
                "n_not_applicable": self.n_not_applicable,
            },
            "claim_tier": self.claim_tier,
            "strongest_supported_conclusion": self.strongest_supported_conclusion,
            "unresolved_questions": list(self.unresolved_questions),
            "warnings": list(self.warnings),
            "checks": [c.to_dict() for c in self.checks],
            "repeated_predictions": [r.to_dict() for r in self.repeated_predictions],
            "control_panel": self.control_panel.to_dict() if self.control_panel else None,
            "evidence_claims": [e.to_dict() for e in self.evidence_claims],
            "experimental_observations": [m.to_dict() for m in self.experimental_observations],
            "revision_history": [r.to_dict() for r in self.revision_history],
            "cohort_reconciliation": (
                self.cohort_reconciliation.to_dict() if self.cohort_reconciliation else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Candidate Evidence Report: `{self.candidate_id}`",
            "",
            "## Executive Summary (PI Review)",
            "",
            f"- **All Required Checks Passed:** `{self.all_required_checks_passed}` "
            f"(`{self.n_passed}` passed, `{self.n_failed}` failed, `{self.n_missing}` missing, "
            f"`{self.n_not_applicable}` N/A)",
            f"- **Evidence Claim Tier:** `{self.claim_tier}`",
            f"- **Strongest Supported Conclusion:** {self.strongest_supported_conclusion}",
            "",
            "## 1. Identity & Provenance",
            "",
            f"- **Target / Construct:** `{self.target_id}` / `{self.construct_id}`",
            f"- **Cohort / Spec Version:** `{self.cohort_id}` / `{self.generation_spec_version}`",
            f"- **Predictor / Scoring Versions:** `{self.predictor_version}` / `{self.scoring_version}`",
            f"- **Fingerprints:** seq=`{self.sequence_sha256[:16]}...` | struct=`{self.structure_sha256[:16]}...`",
            "",
            "## 2. Required Checks Matrix",
            "",
            "| Check | Status | Value | Threshold | Score Definition | Optimized? | Source |",
            "| :--- | :--- | ---: | :--- | :--- | :---: | :--- |",
        ]
        for c in self.checks:
            v_s = f"{c.value:.4g} {c.unit}".strip() if c.value is not None else "n/a"
            lines.append(
                f"| `{c.check_name}` | **{c.status.upper()}** | {v_s} | {c.threshold_desc or '-'} | "
                f"{c.score_definition} | `{'yes' if c.optimized_by_generator else 'no'}` | "
                f"`{c.source_report_ref or '-'}` |"
            )
        if self.repeated_predictions:
            lines.extend(
                [
                    "",
                    "## 3. Repeated-Prediction Distributions",
                    "",
                    "| Metric | Definition | n | Median (IQR) | Range | LCB | Convergence |",
                    "| :--- | :--- | ---: | :--- | :--- | ---: | :--- |",
                ]
            )
            for r in self.repeated_predictions:
                lcb_s = f"{r.lcb:.3f}" if r.lcb is not None else "n/a"
                conv_s = (
                    f"{100.0 * r.convergence_rate:.0f}% ({r.convergence_definition})"
                    if r.convergence_rate is not None
                    else "n/a"
                )
                lines.append(
                    f"| `{r.metric_name}` | {r.score_definition} | {r.n_draws} | "
                    f"{r.median:.3f} ({r.iqr:.3f}) | [{r.min_val:.3f}, {r.max_val:.3f}] | "
                    f"{lcb_s} | {conv_s} |"
                )
        if self.control_panel is not None:
            cp = self.control_panel
            lines.extend(
                [
                    "",
                    "## 4. Control-Panel Composition",
                    "",
                    f"- **Panel:** `{cp.panel_name}` (`{cp.n_positive_controls}` positive, "
                    f"`{cp.n_negative_controls}` negative, `{cp.n_independent_parents}` independent parent(s))",
                ]
            )
        if self.experimental_observations:
            lines.extend(["", "## 5. Experimental Observations", ""])
            for m in self.experimental_observations:
                lines.append(
                    f"- `{m.assay_name}`: **{m.value} {m.unit}** (`{m.resolved_outcome_status}`, "
                    f"censoring=`{m.censoring}`, condition=`{m.condition_fingerprint}`, lab=`{m.lab_id or 'unknown'}`)"
                )
        if self.cohort_reconciliation is not None:
            lines.extend(
                ["", "## 6. Cohort Reconciliation", "", f"- {self.cohort_reconciliation.summary}"]
            )
            for d in self.cohort_reconciliation.differences:
                lines.append(f"  - Difference: {d}")
            for ml in self.cohort_reconciliation.missing_linkage:
                lines.append(f"  - Missing link: {ml}")
        if self.unresolved_questions:
            lines.extend(["", "## Unresolved Questions", ""])
            for q in self.unresolved_questions:
                lines.append(f"- {q}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)

    def to_html(self) -> str:
        """Render a self-contained PI-friendly HTML review dashboard with drill-down JSON provenance."""
        esc = html.escape
        badge_col = (
            "#16a34a"
            if self.all_required_checks_passed
            else ("#dc2626" if self.n_failed > 0 else "#d97706")
        )
        rows_html = []
        for c in self.checks:
            c_col = {
                "passed": "#16a34a",
                "failed": "#dc2626",
                "missing": "#d97706",
                "not_applicable": "#64748b",
            }[c.status]
            v_s = f"{c.value:.4g} {c.unit}".strip() if c.value is not None else "n/a"
            rows_html.append(
                f"<tr><td><code>{esc(c.check_name)}</code></td>"
                f"<td style='color:{c_col};font-weight:700'>{esc(c.status.upper())}</td>"
                f"<td>{esc(v_s)}</td><td>{esc(c.threshold_desc or '-')}</td>"
                f"<td>{esc(c.score_definition)}</td>"
                f"<td>{'yes' if c.optimized_by_generator else 'no'}</td>"
                f"<td><code>{esc(c.source_report_ref or '-')}</code></td></tr>"
            )
        unresolved_li = (
            "".join(f"<li>{esc(q)}</li>" for q in self.unresolved_questions) or "<li>None</li>"
        )
        json_blob = esc(json.dumps(self.to_dict(), indent=2))
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>Demotic Evidence Report — {esc(self.candidate_id)}</title>"
            "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1040px;margin:2rem auto;padding:0 1rem;color:#0f172a;line-height:1.5}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:0.9rem}th,td{border:1px solid #cbd5e1;padding:0.45rem 0.6rem;text-align:left}"
            "th{background:#f1f5f9}.card{background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:1rem;margin:1rem 0}"
            "pre{background:#0f172a;color:#e2e8f0;padding:1rem;border-radius:8px;overflow:auto;font-size:0.8rem}</style></head><body>"
            f"<h1>Candidate Evidence Report: <code>{esc(self.candidate_id)}</code></h1>"
            f"<div class='card'><p><strong style='color:{badge_col}'>All Required Checks Passed: {self.all_required_checks_passed}</strong> "
            f"({self.n_passed} passed / {self.n_failed} failed / {self.n_missing} missing / {self.n_not_applicable} N/A) | "
            f"Claim Tier: <code>{esc(self.claim_tier)}</code></p>"
            f"<p><strong>Strongest Supported Conclusion:</strong> {esc(self.strongest_supported_conclusion)}</p>"
            f"<p><strong>Identity:</strong> target=<code>{esc(self.target_id)}</code>, construct=<code>{esc(self.construct_id)}</code>, "
            f"cohort=<code>{esc(self.cohort_id)}</code>, spec=<code>{esc(self.generation_spec_version)}</code>, "
            f"seq_sha=<code>{esc(self.sequence_sha256[:16])}</code>, struct_sha=<code>{esc(self.structure_sha256[:16])}</code></p></div>"
            "<h2>Required Checks</h2><table><thead><tr><th>Check</th><th>Status</th><th>Value</th>"
            "<th>Threshold</th><th>Score Definition</th><th>Optimized?</th><th>Source Ref</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            f"<h2>Unresolved Questions</h2><ul>{unresolved_li}</ul>"
            "<details><summary><strong>Machine-Readable Provenance & Full Report JSON</strong></summary>"
            f"<pre>{json_blob}</pre></details></body></html>"
        )


def build_candidate_evidence_report(
    *,
    candidate_id: str,
    sequence: str | None = None,
    pose: Pose | None = None,
    target_id: str,
    construct_id: str = "wt",
    cohort_id: str,
    generation_spec_version: str,
    predictor_version: str = "unspecified",
    scoring_version: str | None = None,
    checks: Sequence[CandidateCheckResult],
    repeated_predictions: Sequence[RepeatedPredictionSummary] = (),
    control_panel: ControlPanelSummary | None = None,
    evidence_claims: Sequence[EvidenceClaim] = (),
    experimental_observations: Sequence[AssayMeasurement] = (),
    revision_history: Sequence[RevisionRecord] = (),
    cohort_summaries: Sequence[CohortSummary] = (),
    expected_sequence_sha256: str | None = None,
    expected_generation_spec_version: str | None = None,
) -> CandidateEvidenceReport:
    """Assemble a consistency-enforced CandidateEvidenceReport from Demotic artifacts.

    Refuses (``ConsistencyError``) to silently merge conflicting sequences, conflicting generation
    specifications, or incompatible score definitions under the same metric name.
    """
    if not candidate_id.strip():
        raise ConsistencyError("candidate_id must be non-empty.")
    if not cohort_id.strip() or not generation_spec_version.strip():
        raise ConsistencyError(
            "Both cohort_id and generation_spec_version must be explicitly labeled."
        )
    resolved_scoring_version = scoring_version or f"demotic=={_package_version('demotic')}"

    seq_raw = (
        sequence
        if sequence is not None
        else ("/".join(pose.sequence(c) for c in pose.chains) if pose is not None else "")
    )
    seq_str = "/".join(part.strip().upper() for part in seq_raw.split("/") if part.strip())
    if not seq_str:
        raise ConsistencyError(
            "Provide a non-empty `sequence` or `pose` so sequence_sha256 can be verified."
        )
    seq_sha = hash_payload({"sequence": seq_str}, length=None)
    struct_sha = hash_pose(pose) if pose is not None else "no_structure_attached"

    # Rule 1: Refuse silently combining different sequences under one candidate_id!
    if expected_sequence_sha256 is not None and seq_sha != expected_sequence_sha256:
        raise ConsistencyError(
            f"Sequence mismatch for candidate {candidate_id!r}: current sequence_sha256 "
            f"({seq_sha[:12]}) != expected ({expected_sequence_sha256[:12]}). "
            "Never combine different sequences under one candidate_id."
        )
    if pose is not None and sequence is not None:
        pose_chain_seqs = {pose.sequence(c).strip().upper() for c in pose.chains}
        seq_parts = {p for p in seq_str.split("/") if p}
        if not seq_parts.issubset(pose_chain_seqs):
            raise ConsistencyError(
                f"Provided `sequence` chain(s) do not match `pose` chains for {candidate_id!r}."
            )

    # Rule 2: Refuse silently mixing different generation specifications OR sequences in active revisions!
    if (
        expected_generation_spec_version is not None
        and generation_spec_version != expected_generation_spec_version
    ):
        raise ConsistencyError(
            f"Generation spec version mismatch for {candidate_id!r}: {generation_spec_version!r} "
            f"!= expected {expected_generation_spec_version!r}."
        )
    for rev in revision_history:
        if not rev.superseded:
            if rev.generation_spec_version != generation_spec_version:
                raise ConsistencyError(
                    f"Active (non-superseded) revision {rev.revision_id!r} has generation_spec_version "
                    f"{rev.generation_spec_version!r} != {generation_spec_version!r}; mark older revisions superseded."
                )
            if rev.sequence_sha256 and rev.sequence_sha256 != seq_sha:
                raise ConsistencyError(
                    f"Active (non-superseded) revision {rev.revision_id!r} has sequence_sha256 "
                    f"{rev.sequence_sha256[:12]} != current {seq_sha[:12]}; never merge distinct sequences."
                )

    # Rule 3: Refuse duplicate checks, non-finite values, or incompatible score definitions!
    seen_check_defs: dict[str, str] = {}
    for chk in checks:
        if not chk.score_definition.strip():
            raise ConsistencyError(
                f"Check {chk.check_name!r} must declare an explicit `score_definition`."
            )
        if chk.value is not None and not math.isfinite(float(chk.value)):
            raise ConsistencyError(f"Check {chk.check_name!r} has non-finite value {chk.value!r}.")
        if chk.check_name in seen_check_defs:
            raise ConsistencyError(
                f"Duplicate check_name {chk.check_name!r} in CandidateEvidenceReport; "
                "each required check must appear exactly once with a single unambiguous status."
            )
        seen_check_defs[chk.check_name] = chk.score_definition

    seen_rep_defs: dict[str, str] = {}
    for rp in repeated_predictions:
        if not rp.score_definition.strip():
            raise ConsistencyError(
                f"Repeated prediction {rp.metric_name!r} must declare `score_definition`."
            )
        for fname, fval in (
            ("median", rp.median),
            ("iqr", rp.iqr),
            ("min_val", rp.min_val),
            ("max_val", rp.max_val),
        ):
            if not math.isfinite(float(fval)):
                raise ConsistencyError(
                    f"Repeated prediction {rp.metric_name!r}.{fname} must be finite."
                )
        prev_r = seen_rep_defs.get(rp.metric_name)
        if prev_r is not None and prev_r != rp.score_definition:
            raise ConsistencyError(
                f"Incompatible score definitions for repeated prediction {rp.metric_name!r}: "
                f"{prev_r!r} vs {rp.score_definition!r}."
            )
        seen_rep_defs[rp.metric_name] = rp.score_definition
        if (
            rp.metric_name in seen_check_defs
            and seen_check_defs[rp.metric_name] != rp.score_definition
        ):
            raise ConsistencyError(
                f"Score definition conflict between check `{rp.metric_name}` ({seen_check_defs[rp.metric_name]!r}) "
                f"and repeated prediction ({rp.score_definition!r})."
            )

    # Rule 4: Exact gate accounting — all_required_checks_passed is True ONLY when 0 failed AND 0 missing!
    n_pass = sum(1 for c in checks if c.status == "passed")
    n_fail = sum(1 for c in checks if c.status == "failed")
    n_miss = sum(1 for c in checks if c.status == "missing")
    n_na = sum(1 for c in checks if c.status == "not_applicable")
    all_passed = n_pass > 0 and n_fail == 0 and n_miss == 0

    # Filter experimental observations strictly to this candidate_id
    for m in experimental_observations:
        if m.design_id != candidate_id:
            raise ConsistencyError(
                f"Experimental observation for {m.design_id!r} cannot be attached to candidate {candidate_id!r}."
            )

    warnings: list[str] = []
    unresolved: list[str] = []

    if n_miss > 0:
        miss_names = [c.check_name for c in checks if c.status == "missing"]
        unresolved.append(f"Missing required check(s): {miss_names}.")
    if n_fail > 0:
        fail_names = [c.check_name for c in checks if c.status == "failed"]
        unresolved.append(f"Failed required check(s): {fail_names}.")

    if evidence_claims:
        ev_audit = audit_evidence_claims(evidence_claims)
        warnings.extend(ev_audit.warnings)
    if not experimental_observations:
        unresolved.append("No wet-lab experimental assay observations recorded yet.")
    if control_panel is None:
        unresolved.append(
            "No benchmark control panel attached to establish metric calibration on this target."
        )
    elif control_panel.n_independent_parents < 3:
        warnings.append(
            f"Control panel `{control_panel.panel_name}` spans only {control_panel.n_independent_parents} "
            "independent parent structure(s)."
        )

    # Determine enforced three-tier claim level
    has_exp = any(m.is_binding_informative for m in experimental_observations)
    has_cal_claim = any(c.supports_prospective_probability for c in evidence_claims)
    has_oos = any(c.status == "outside_validated_scope" for c in evidence_claims)

    if has_oos and not has_exp:
        tier: ClaimTier = "no_supported_prediction"
    elif has_exp or has_cal_claim:
        tier = "supported_prediction"
    elif checks or repeated_predictions or evidence_claims:
        tier = "descriptive_score"
    else:
        tier = "no_supported_prediction"

    if has_exp:
        hits = [m for m in experimental_observations if m.resolved_is_hit() is True]
        conclusion = (
            f"Experimental evidence recorded ({len(experimental_observations)} observation(s), "
            f"{len(hits)} hit call(s)); in-silico required checks: {n_pass} passed, {n_fail} failed, {n_miss} missing."
        )
    elif all_passed:
        conclusion = (
            f"Passed all {n_pass} required in-silico checks (`{tier}`); ready for prospective "
            "experimental validation (not yet experimentally confirmed)."
        )
    elif n_fail == 0 and n_miss > 0:
        conclusion = (
            f"Partial screening pass only ({n_pass} passed, {n_miss} required check(s) still MISSING); "
            "DO NOT claim full-gate passage until missing checks are completed."
        )
    elif n_fail > 0:
        conclusion = (
            f"Failed {n_fail} required check(s) ({n_pass} passed, {n_miss} missing); "
            "requires targeted remediation before advancing."
        )
    else:
        conclusion = (
            f"No applicable required checks evaluated ({n_na} N/A); "
            "attach required biophysical/statistical checks before drawing a conclusion."
        )

    reconcile_rep = reconcile_cohort_summaries(cohort_summaries) if cohort_summaries else None
    prov = capture_provenance(
        input_sha256=hash_payload(
            [candidate_id, seq_sha, struct_sha, cohort_id, generation_spec_version]
        ),
        parameters={"candidate_id": candidate_id, "cohort_id": cohort_id, "all_passed": all_passed},
        device="cpu",
    )
    return CandidateEvidenceReport(
        candidate_id=candidate_id,
        sequence=seq_str,
        sequence_sha256=seq_sha,
        structure_sha256=struct_sha,
        target_id=target_id,
        construct_id=construct_id,
        cohort_id=cohort_id,
        generation_spec_version=generation_spec_version,
        predictor_version=predictor_version,
        scoring_version=resolved_scoring_version,
        checks=tuple(checks),
        n_passed=n_pass,
        n_failed=n_fail,
        n_missing=n_miss,
        n_not_applicable=n_na,
        all_required_checks_passed=all_passed,
        repeated_predictions=tuple(repeated_predictions),
        control_panel=control_panel,
        evidence_claims=tuple(evidence_claims),
        experimental_observations=tuple(experimental_observations),
        revision_history=tuple(revision_history),
        cohort_reconciliation=reconcile_rep,
        claim_tier=tier,
        strongest_supported_conclusion=conclusion,
        unresolved_questions=tuple(unresolved),
        warnings=tuple(warnings),
        provenance=prov,
    )
