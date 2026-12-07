"""Unified Campaign & Shortlist Review Dossier Exporter (`demotic.diagnostics.dossier`).

Composes Demotic's canonical campaign artifact, cohort reconciliation, causal failure
attribution, strategic next-action decision, pre-flight spec audit, and per-candidate
consistency-verified evidence reports into a **single self-contained HTML + Markdown + JSON
review dossier** ready for wet-lab handoff, PI review, or external university verification.
"""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.core.utils import atomic_write_json, atomic_write_text, sanitize_json_value
from demotic.diagnostics.campaign_schema import CanonicalCampaignArtifact, DesignResult
from demotic.diagnostics.evidence_report import (
    CandidateEvidenceReport,
    CohortReconciliationReport,
    reconcile_cohort_summaries,
)
from demotic.diagnostics.failure_modes import CohortFailureAttributionReport, attribute_failures
from demotic.planning.decision import CampaignDecisionReport, recommend_campaign_action
from demotic.planning.spec_audit import DesignSpecAuditReport


@dataclass(frozen=True)
class CampaignDossierReport:
    """Self-contained multi-cohort campaign & shortlist review dossier."""

    title: str
    campaign_name: str
    target_id: str
    n_cohorts: int
    n_designs: int
    n_passing: int
    shortlist_uids: tuple[str, ...]
    artifact: CanonicalCampaignArtifact
    failure_attribution: CohortFailureAttributionReport
    decision: CampaignDecisionReport
    cohort_reconciliation: CohortReconciliationReport | None = None
    spec_audit: DesignSpecAuditReport | None = None
    candidate_reports: tuple[CandidateEvidenceReport, ...] = ()
    html_path: str | None = None
    markdown_path: str | None = None
    json_path: str | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "demotic.dossier.v1",
            "title": self.title,
            "campaign_name": self.campaign_name,
            "target_id": self.target_id,
            "n_cohorts": self.n_cohorts,
            "n_designs": self.n_designs,
            "n_passing": self.n_passing,
            "shortlist_uids": list(self.shortlist_uids),
            "decision": self.decision.to_dict(),
            "failure_attribution": self.failure_attribution.to_dict(),
            "cohort_reconciliation": (
                self.cohort_reconciliation.to_dict()
                if self.cohort_reconciliation is not None
                else None
            ),
            "spec_audit": self.spec_audit.to_dict() if self.spec_audit is not None else None,
            "artifact": self.artifact.to_dict(),
            "candidate_reports": [r.to_dict() for r in self.candidate_reports],
            "files": {
                "html": self.html_path,
                "markdown": self.markdown_path,
                "json": self.json_path,
            },
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            f"- **Campaign:** `{self.campaign_name}` | **Target:** `{self.target_id}`",
            f"- **Cohorts:** `{self.n_cohorts}` | **Total Designs:** `{self.n_designs}` | **Confirmed Pass:** `{self.n_passing}`",
            f"- **Strategic Recommendation:** `{self.decision.action.upper()}` (`confidence={self.decision.confidence}`)",
            f"- **Decision Rationale:** {self.decision.rationale}",
            "",
            "## 1. Shortlist Candidates (Locked Multi-Draw Summaries)",
            "",
        ]
        short_map = {d.uid: d for d in self.artifact.designs}
        if self.shortlist_uids:
            lines.extend(
                [
                    "| Rank | UID | Verdict | Draws | Families | Est. P(hit) | Locked Metric Medians (95% CI) |",
                    "| ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
                ]
            )
            for idx, uid in enumerate(self.shortlist_uids, 1):
                d = short_map[uid]
                p_s = f"{d.estimated_hit_prob:.2f}" if d.estimated_hit_prob is not None else "n/a"
                m_parts = []
                for mname, md in list(d.draws.items())[:3]:
                    lo, hi = md.ci95
                    m_parts.append(
                        f"`{mname}`={md.median:.3f} [{lo:.3f}, {hi:.3f}] (n={md.n_draws})"
                    )
                lines.append(
                    f"| {idx} | `{d.uid}` | `{d.verdict}` | {d.min_draws_across_metrics} | "
                    f"{d.n_distinct_predictor_families} | {p_s} | {'; '.join(m_parts) or '-'} |"
                )
        else:
            lines.append("*No designs currently meet shortlist criteria.*")

        lines.extend(
            ["", "## 2. Cohort Failure Attribution", "", self.failure_attribution.to_markdown()]
        )

        if self.cohort_reconciliation is not None:
            lines.extend(
                [
                    "",
                    "## 3. Cross-Cohort Reconciliation",
                    "",
                    f"- **Directly Comparable:** `{self.cohort_reconciliation.directly_comparable}`",
                    f"- **Summary:** {self.cohort_reconciliation.summary}",
                ]
            )
            for diff in self.cohort_reconciliation.differences:
                lines.append(f"- Difference: {diff}")

        if self.spec_audit is not None:
            lines.extend(
                ["", "## 4. Pre-Flight Specification Audit", "", self.spec_audit.to_markdown()]
            )

        if self.candidate_reports:
            lines.extend(["", "## 5. Detailed Candidate Evidence Reports", ""])
            for cr in self.candidate_reports:
                lines.append(
                    f"- **`{cr.candidate_id}`** (`cohort={cr.cohort_id}`, "
                    f"passed={cr.n_passed}/{cr.n_passed + cr.n_failed + cr.n_missing}): "
                    f"{cr.strongest_supported_conclusion}"
                )

        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)

    def to_html(self) -> str:
        """Render a self-contained single-file HTML dossier with escaped tables & full JSON payload."""
        esc = html.escape
        short_map = {d.uid: d for d in self.artifact.designs}

        short_rows: list[str] = []
        for idx, uid in enumerate(self.shortlist_uids, 1):
            d = short_map[uid]
            p_s = f"{d.estimated_hit_prob:.2f}" if d.estimated_hit_prob is not None else "n/a"
            metrics_html = "<br/>".join(
                f"<code>{esc(mname)}</code>: {md.median:.3f} [{md.ci95[0]:.3f}, {md.ci95[1]:.3f}] (n={md.n_draws})"
                for mname, md in list(d.draws.items())[:4]
            )
            short_rows.append(
                f"<tr><td>{idx}</td><td><code>{esc(d.uid)}</code></td>"
                f"<td><span class='badge badge-{esc(d.verdict)}'>{esc(d.verdict)}</span></td>"
                f"<td>{d.min_draws_across_metrics}</td><td>{d.n_distinct_predictor_families}</td>"
                f"<td>{esc(p_s)}</td><td>{metrics_html or '-'}</td></tr>"
            )

        cause_rows = "".join(
            f"<tr><td><code>{esc(c.pillar)}</code></td><td>{c.n_affected}/{self.n_designs}</td>"
            f"<td>{100.0 * c.fraction_affected:.1f}% [{100.0 * c.wilson_ci95[0]:.1f}%, {100.0 * c.wilson_ci95[1]:.1f}%]</td>"
            f"<td><strong>{c.sole_blocker_count}</strong></td><td>{esc(c.recommended_action)}</td></tr>"
            for c in self.failure_attribution.causes
        )

        rec_block = ""
        if self.cohort_reconciliation is not None:
            diffs_li = "".join(f"<li>{esc(x)}</li>" for x in self.cohort_reconciliation.differences)
            rec_block = (
                f"<h2>Cross-Cohort Reconciliation</h2>"
                f"<p><strong>Directly Comparable:</strong> <code>{self.cohort_reconciliation.directly_comparable}</code> "
                f"— {esc(self.cohort_reconciliation.summary)}</p>"
                + (f"<ul>{diffs_li}</ul>" if diffs_li else "")
            )

        spec_block = ""
        if self.spec_audit is not None:
            spec_block = (
                f"<h2>Pre-Flight Specification Audit</h2>"
                f"<p><strong>Verdict:</strong> <code>{esc(self.spec_audit.verdict)}</code> "
                f"(satisfiable=<code>{self.spec_audit.satisfiable}</code>) — {esc(self.spec_audit.summary)}</p>"
            )

        cand_block = ""
        if self.candidate_reports:
            c_rows = "".join(
                f"<tr><td><code>{esc(cr.candidate_id)}</code></td><td><code>{esc(cr.cohort_id)}</code></td>"
                f"<td>{cr.n_passed} pass / {cr.n_failed} fail / {cr.n_missing} missing</td>"
                f"<td>{esc(cr.strongest_supported_conclusion)}</td></tr>"
                for cr in self.candidate_reports
            )
            cand_block = (
                "<h2>Candidate Evidence Summaries</h2>"
                "<table><thead><tr><th>Candidate</th><th>Cohort</th><th>Checks</th><th>Strongest Supported Conclusion</th></tr></thead>"
                f"<tbody>{c_rows}</tbody></table>"
            )

        raw_json = esc(json.dumps(sanitize_json_value(self.to_dict()), indent=2, allow_nan=False))
        return (
            "<!doctype html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'/>\n"
            f"<title>{esc(self.title)}</title>\n"
            "<style>"
            "body{font-family:system-ui,-apple-system,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1.25rem;color:#111827;line-height:1.5;}"
            "h1,h2{color:#0f172a;} table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:0.92rem;}"
            "th,td{border:1px solid #cbd5e1;padding:0.5rem 0.65rem;text-align:left;vertical-align:top;}"
            "th{background:#f1f5f9;} code{background:#f1f5f9;padding:0.1rem 0.3rem;border-radius:4px;}"
            ".card{background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:1rem 1.2rem;margin:1rem 0;}"
            ".badge{display:inline-block;padding:0.15rem 0.5rem;border-radius:999px;font-weight:600;font-size:0.8rem;}"
            ".badge-pass{background:#dcfce7;color:#166534;} .badge-near_miss,.badge-under_measured{background:#fef3c7;color:#92400e;}"
            ".badge-fail,.badge-vetoed{background:#fee2e2;color:#991b1b;}"
            "</style>\n</head>\n<body>\n"
            f"<h1>{esc(self.title)}</h1>\n"
            "<div class='card'>"
            f"<p><strong>Campaign:</strong> <code>{esc(self.campaign_name)}</code> | "
            f"<strong>Target:</strong> <code>{esc(self.target_id)}</code> | "
            f"<strong>Cohorts:</strong> {self.n_cohorts} | "
            f"<strong>Designs:</strong> {self.n_designs} | "
            f"<strong>Confirmed Pass:</strong> {self.n_passing}</p>"
            f"<p><strong>Strategic Decision:</strong> <code>{esc(self.decision.action.upper())}</code> "
            f"(confidence=<code>{esc(self.decision.confidence)}</code>, "
            f"Portfolio P(&ge;1 hit)={self.decision.current_portfolio_hit_prob:.1%})</p>"
            f"<p>{esc(self.decision.rationale)}</p>"
            "</div>\n"
            "<h2>Shortlist Candidates</h2>\n"
            + (
                "<table><thead><tr><th>#</th><th>UID</th><th>Verdict</th><th>Draws</th><th>Families</th>"
                "<th>Est. P(hit)</th><th>Locked Multi-Draw Medians (95% CI)</th></tr></thead>"
                f"<tbody>{''.join(short_rows)}</tbody></table>"
                if short_rows
                else "<p><em>No shortlist candidates yet.</em></p>"
            )
            + "<h2>Cohort Failure Attribution</h2>\n"
            f"<p>{esc(self.failure_attribution.summary)}</p>\n"
            + (
                "<table><thead><tr><th>Causal Pillar</th><th>Affected</th><th>Rate (95% Wilson CI)</th>"
                "<th>Sole-Blocker</th><th>Recommended Action</th></tr></thead>"
                f"<tbody>{cause_rows}</tbody></table>"
                if cause_rows
                else "<p><em>Zero failures detected across cohort.</em></p>"
            )
            + rec_block
            + spec_block
            + cand_block
            + "<h2>Full Provenance &amp; Canonical Payload (JSON)</h2>\n"
            f"<details><summary>Inspect full dossier JSON ({self.n_designs} designs)</summary>"
            f"<pre>{raw_json}</pre></details>\n"
            "</body>\n</html>\n"
        )


def _rank_shortlist_key(
    d: DesignResult, min_confirm_draws: int
) -> tuple[int, float, int, int, str]:
    """Rank confirmed multi-draw passes strictly ahead of unconfirmed 1-draw passes & near-misses."""
    if d.is_confirmed_pass(min_confirm_draws):
        tier = 0
    elif d.verdict == "pass":
        tier = 1  # unconfirmed screening pass (never outranks confirmed pass!)
    elif d.verdict == "near_miss":
        tier = 2
    elif d.verdict == "under_measured":
        tier = 3
    else:
        tier = 4
    p_hit = float(d.estimated_hit_prob) if d.estimated_hit_prob is not None else -1.0
    return (
        tier,
        -p_hit,
        -d.n_distinct_predictor_families,
        -d.min_draws_across_metrics,
        d.uid,
    )


def export_campaign_dossier(
    artifact: CanonicalCampaignArtifact,
    *,
    out_dir: str | Path | None = None,
    failure_attribution: CohortFailureAttributionReport | None = None,
    decision: CampaignDecisionReport | None = None,
    spec_audit: DesignSpecAuditReport | None = None,
    candidate_reports: Sequence[CandidateEvidenceReport] = (),
    top_k: int = 10,
    title: str | None = None,
    remaining_budget_usd: float = 1000.0,
) -> CampaignDossierReport:
    """Build (and optionally write HTML/MD/JSON) a unified, consistency-verified campaign dossier."""
    if failure_attribution is not None:
        attr = failure_attribution
    elif artifact.n_designs > 0:
        attr = attribute_failures(artifact, min_confirm_draws=artifact.min_confirm_draws)
    else:
        attr = CohortFailureAttributionReport(
            cohort_name=artifact.campaign_name,
            n_designs=0,
            n_passing=0,
            n_failing_or_under_measured=0,
            dominant_pillar=None,
            causes=(),
            bucket_counts={},
            summary=f"No designs evaluated yet in `{artifact.campaign_name}`.",
        )

    dom_rate = attr.causes[0].fraction_affected if attr.causes else 0.0
    dec = decision or recommend_campaign_action(
        artifact.to_decision_state(
            spec_satisfiable=spec_audit.satisfiable if spec_audit is not None else True,
            remaining_budget_usd=remaining_budget_usd,
            dominant_failure_cause=attr.dominant_pillar,
            dominant_failure_rate=dom_rate,
        )
    )

    coh_sums = artifact.cohort_summaries()
    reconcil = reconcile_cohort_summaries(coh_sums) if len(coh_sums) >= 2 else None

    eligible = [d for d in artifact.designs if d.verdict not in ("fail", "vetoed")]
    ranked = sorted(eligible, key=lambda d: _rank_shortlist_key(d, artifact.min_confirm_draws))
    shortlist = tuple(d.uid for d in ranked[: max(0, int(top_k))])

    n_confirmed = len(artifact.confirmed_passing_designs)
    dossier_title = title or f"Demotic Campaign Review Dossier — {artifact.campaign_name}"
    prov = capture_provenance(
        input_sha256=hash_payload([artifact.campaign_name, list(shortlist), dec.action]),
        parameters={
            "campaign_name": artifact.campaign_name,
            "n_designs": artifact.n_designs,
            "top_k": top_k,
        },
        device="cpu",
    )

    draft = CampaignDossierReport(
        title=dossier_title,
        campaign_name=artifact.campaign_name,
        target_id=artifact.target_id,
        n_cohorts=artifact.n_cohorts,
        n_designs=artifact.n_designs,
        n_passing=n_confirmed,
        shortlist_uids=shortlist,
        artifact=artifact,
        failure_attribution=attr,
        decision=dec,
        cohort_reconciliation=reconcil,
        spec_audit=spec_audit,
        candidate_reports=tuple(candidate_reports),
        provenance=prov,
    )

    if out_dir is None:
        return draft

    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    html_p = odir / "dossier.html"
    md_p = odir / "dossier.md"
    json_p = odir / "dossier.json"

    final = CampaignDossierReport(
        title=draft.title,
        campaign_name=draft.campaign_name,
        target_id=draft.target_id,
        n_cohorts=draft.n_cohorts,
        n_designs=draft.n_designs,
        n_passing=draft.n_passing,
        shortlist_uids=draft.shortlist_uids,
        artifact=draft.artifact,
        failure_attribution=draft.failure_attribution,
        decision=draft.decision,
        cohort_reconciliation=draft.cohort_reconciliation,
        spec_audit=draft.spec_audit,
        candidate_reports=draft.candidate_reports,
        html_path=str(html_p),
        markdown_path=str(md_p),
        json_path=str(json_p),
        provenance=draft.provenance,
    )
    atomic_write_text(html_p, final.to_html())
    atomic_write_text(md_p, final.to_markdown())
    atomic_write_json(json_p, final.to_dict())
    return final
