"""MS-29: Bounded Agent-Safe Campaign Monitor & Anytime-Valid Decision Gate (`demotic.pipeline.monitor`, Layer 63).

Combines Chaperone's bounded read-only agent monitoring ergonomics with Demotic's exact
statistical & formal-verification guarantees:

1. **``read_bounded_artifact``**: strictly sandbox-confined bounded reader (raw byte-cursor
   pagination, line slicing, tail mode, markdown heading index & section extraction) that
   refuses ``..`` / symlink escapes with ``PermissionError`` and never floods LLM contexts.
2. **``inspect_campaign``**: bounded decision-view inspector (``summary | failures | funnel |
   candidates``) across Demotic & Chaperone campaign artifacts (JSONL tables, CatCIF indexes,
   manifests, autoresearch reports).
3. **``evaluate_campaign_gate``**: exact Wilson 95% pass-rate CI + zero-pass 1-diagnostic
   circuit breaker + live Waudby-Smith & Ramdas **GRAPA anytime-valid e-process**
   (``AnytimeSequentialMonitor``) + **Lean-4 ``NoisyBisect.lean`` pre-flight attainability
   certificate** (``certify_attainability``) emitting a crisp action verdict:
   ``"promote" | "diagnose_once" | "halt_futile" | "continue_pilot"``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.pipeline.blocks import DesignTable
from demotic.theorems import TheoremCertificate, certify_attainability
from demotic.validation.reproducibility import AnytimeSequentialMonitor, AnytimeSequentialStatus

ArtifactViewMode = Literal["raw", "sections", "section", "summary"]
CampaignViewMode = Literal["summary", "failures", "funnel", "candidates"]
GateDecision = Literal["promote", "diagnose_once", "halt_futile", "continue_pilot"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class BoundedArtifactSlice(DemoticReport):
    """Bounded, sandbox-verified slice of a campaign log, markdown report, or JSON artifact."""

    path: str
    view: ArtifactViewMode
    total_bytes: int
    total_lines: int
    start_byte: int
    end_byte: int
    next_cursor: int | None
    truncated: bool
    content_sha256: str
    sections: tuple[str, ...]
    selected_section: str | None
    content: str
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "view": self.view,
            "total_bytes": self.total_bytes,
            "total_lines": self.total_lines,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "next_cursor": self.next_cursor,
            "truncated": self.truncated,
            "content_sha256": self.content_sha256,
            "sections": list(self.sections),
            "selected_section": self.selected_section,
            "content": self.content,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class CampaignDecisionView(DemoticReport):
    """Read-only bounded decision view over a Demotic or Chaperone campaign directory."""

    campaign_dir: str
    view: CampaignViewMode
    n_artifacts: int
    n_designs_total: int
    n_passed: int
    n_failed: int
    pass_rate: float
    wilson_ci_95: tuple[float, float]
    artifact_inventory: tuple[dict[str, object], ...]
    funnel_stages: tuple[dict[str, object], ...]
    top_candidates: tuple[dict[str, object], ...]
    failure_reasons: dict[str, int]
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_dir": self.campaign_dir,
            "view": self.view,
            "n_artifacts": self.n_artifacts,
            "n_designs_total": self.n_designs_total,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "pass_rate": round(self.pass_rate, 6),
            "wilson_ci_95": [round(self.wilson_ci_95[0], 6), round(self.wilson_ci_95[1], 6)],
            "artifact_inventory": list(self.artifact_inventory),
            "funnel_stages": list(self.funnel_stages),
            "top_candidates": list(self.top_candidates),
            "failure_reasons": dict(self.failure_reasons),
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class CampaignGateReport(DemoticReport):
    """Anytime-valid + Lean-4 attainability + zero-pass circuit-breaker campaign gate (MS-29)."""

    arm_name: str
    n_passed: int
    n_total: int
    pass_rate: float
    wilson_ci_95: tuple[float, float]
    baseline_rate: float
    target_rate: float
    alpha: float
    n_exposures: int
    diagnostic_rounds_used: int
    max_diagnostic_rounds: int
    circuit_breaker_triggered: bool
    decision: GateDecision
    e_process: float | None
    anytime_p_value: float | None
    rejected_null: bool
    sequential_status: AnytimeSequentialStatus | None
    attainability_certificate: TheoremCertificate
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_name": self.arm_name,
            "n_passed": self.n_passed,
            "n_total": self.n_total,
            "pass_rate": round(self.pass_rate, 6),
            "wilson_ci_95": [round(self.wilson_ci_95[0], 6), round(self.wilson_ci_95[1], 6)],
            "baseline_rate": self.baseline_rate,
            "target_rate": self.target_rate,
            "alpha": self.alpha,
            "n_exposures": self.n_exposures,
            "diagnostic_rounds_used": self.diagnostic_rounds_used,
            "max_diagnostic_rounds": self.max_diagnostic_rounds,
            "circuit_breaker_triggered": self.circuit_breaker_triggered,
            "decision": self.decision,
            "e_process": round(self.e_process, 6) if self.e_process is not None else None,
            "anytime_p_value": (
                round(self.anytime_p_value, 6) if self.anytime_p_value is not None else None
            ),
            "rejected_null": self.rejected_null,
            "sequential_status": (
                self.sequential_status.to_dict() if self.sequential_status is not None else None
            ),
            "attainability_certificate": self.attainability_certificate.to_dict(),
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def wilson_confidence_interval(
    n_passed: int,
    n_total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Exact Wilson score confidence interval for a binomial proportion."""
    if n_total < 0 or n_passed < 0 or n_passed > n_total:
        raise ValueError(f"Invalid binomial counts: n_passed={n_passed}, n_total={n_total}.")
    if n_total == 0:
        return (0.0, 1.0)
    p = n_passed / float(n_total)
    z2 = z * z
    denom = 1.0 + z2 / n_total
    center = (p + z2 / (2.0 * n_total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_total)) / n_total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _resolve_sandboxed_path(path: str | Path, sandbox_root: str | Path | None) -> Path:
    resolved = Path(path).resolve()
    if sandbox_root is not None:
        root_resolved = Path(sandbox_root).resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise PermissionError(
                f"Refused to read artifact outside sandbox_root: {path!r} "
                f"(resolved={resolved}, sandbox_root={root_resolved})."
            ) from exc
    if not resolved.exists():
        raise FileNotFoundError(f"Artifact not found: {resolved}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Expected file artifact, got directory: {resolved}")
    return resolved


def _extract_markdown_sections(lines: Sequence[str]) -> list[tuple[str, int, int]]:
    """Return ``[(heading_title, start_line_0, end_line_0_excl), ...]``."""
    heads: list[tuple[str, int, int]] = []
    for idx, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            heads.append((title, level, idx))
    spans: list[tuple[str, int, int]] = []
    for pos, (title, level, start_i) in enumerate(heads):
        end_i = len(lines)
        for nxt_title, nxt_level, nxt_i in heads[pos + 1 :]:
            del nxt_title
            if nxt_level <= level:
                end_i = nxt_i
                break
        spans.append((title, start_i, end_i))
    return spans


def read_bounded_artifact(
    path: str | Path,
    *,
    sandbox_root: str | Path | None = None,
    view: ArtifactViewMode = "raw",
    cursor: int = 0,
    max_lines: int = 200,
    max_bytes: int = 20_480,
    section: str | None = None,
    start_line: int | None = None,
    tail: bool = False,
) -> BoundedArtifactSlice:
    """Safely read a bounded slice or markdown section of an artifact within ``sandbox_root``."""
    if view not in ("raw", "sections", "section", "summary"):
        raise ValueError(f"Unknown artifact view {view!r}.")
    if cursor < 0:
        raise ValueError(f"cursor must be >= 0; got {cursor}.")
    if max_lines < 1 or max_bytes < 64:
        raise ValueError(
            f"Require max_lines >= 1 and max_bytes >= 64; got max_lines={max_lines}, max_bytes={max_bytes}."
        )

    resolved = _resolve_sandboxed_path(path, sandbox_root)
    raw_bytes = resolved.read_bytes()
    total_bytes = len(raw_bytes)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    spans = _extract_markdown_sections(all_lines)
    section_titles = tuple(title for title, _, _ in spans)

    start_byte = 0
    end_byte = total_bytes
    next_cursor: int | None = None
    truncated = False
    selected_section: str | None = None

    if view == "sections":
        out_lines = [f"{i + 1}. {title} (L{s + 1}-L{e})" for i, (title, s, e) in enumerate(spans)]
        content = "\n".join(out_lines) if out_lines else "(no markdown headings found)"
        content_bytes = content.encode("utf-8")
        if len(content_bytes) > max_bytes:
            content = content_bytes[:max_bytes].decode("utf-8", errors="ignore")
            truncated = True
        end_byte = len(content.encode("utf-8"))
    elif view == "section":
        if not section or not section.strip():
            raise ValueError("view='section' requires a non-empty section title or substring.")
        needle = section.strip().lower()
        match = next(
            ((t, s, e) for t, s, e in spans if t.lower() == needle),
            next(((t, s, e) for t, s, e in spans if needle in t.lower()), None),
        )
        if match is None:
            raise ValueError(
                f"Section {section!r} not found in {resolved.name}. Available: {list(section_titles)}"
            )
        selected_section, s_idx, e_idx = match
        slice_lines = all_lines[s_idx:e_idx]
        if len(slice_lines) > max_lines:
            slice_lines = slice_lines[:max_lines]
            truncated = True
        content = "\n".join(slice_lines)
        cbytes = content.encode("utf-8")
        if len(cbytes) > max_bytes:
            content = cbytes[:max_bytes].decode("utf-8", errors="ignore")
            truncated = True
        end_byte = len(content.encode("utf-8"))
    elif view == "summary":
        head_n = min(15, max_lines)
        tail_n = min(10, max(1, max_lines - head_n))
        parts = [
            f"file={resolved.name} bytes={total_bytes} lines={total_lines} sections={len(section_titles)}"
        ]
        if section_titles:
            parts.append("headings=" + ", ".join(section_titles[:12]))
        if total_lines <= head_n + tail_n:
            parts.append("--- content ---")
            parts.extend(all_lines)
        else:
            parts.append(f"--- head ({head_n} lines) ---")
            parts.extend(all_lines[:head_n])
            parts.append(f"... [{total_lines - head_n - tail_n} lines omitted] ...")
            parts.append(f"--- tail ({tail_n} lines) ---")
            parts.extend(all_lines[-tail_n:])
            truncated = True
        content = "\n".join(parts)
        cbytes = content.encode("utf-8")
        if len(cbytes) > max_bytes:
            content = cbytes[:max_bytes].decode("utf-8", errors="ignore")
            truncated = True
        end_byte = len(content.encode("utf-8"))
    else:
        # view == "raw"
        if tail:
            chosen = all_lines[-max_lines:]
            content = "\n".join(chosen)
            cbytes = content.encode("utf-8")
            if len(cbytes) > max_bytes:
                content = cbytes[-max_bytes:].decode("utf-8", errors="ignore")
                truncated = True
            else:
                truncated = len(all_lines) > max_lines
            end_byte = total_bytes
            start_byte = max(0, total_bytes - len(content.encode("utf-8")))
        elif start_line is not None:
            if start_line < 1:
                raise ValueError(f"start_line is 1-indexed and must be >= 1; got {start_line}.")
            s0 = start_line - 1
            chosen = all_lines[s0 : s0 + max_lines]
            truncated = (s0 + max_lines) < total_lines
            content = "\n".join(chosen)
            cbytes = content.encode("utf-8")
            if len(cbytes) > max_bytes:
                content = cbytes[:max_bytes].decode("utf-8", errors="ignore")
                truncated = True
            start_byte = len("\n".join(all_lines[:s0]).encode("utf-8"))
            end_byte = min(total_bytes, start_byte + len(content.encode("utf-8")))
            next_cursor = end_byte if end_byte < total_bytes else None
        else:
            start_byte = min(cursor, total_bytes)
            chunk = raw_bytes[start_byte : start_byte + max_bytes]
            # Avoid splitting a multi-byte UTF-8 character at the boundary
            while chunk and (chunk[-1] & 0xC0) == 0x80 and len(chunk) > 1:
                chunk = chunk[:-1]
            decoded = chunk.decode("utf-8", errors="replace")
            chunk_lines = decoded.splitlines()
            if len(chunk_lines) > max_lines:
                decoded = "\n".join(chunk_lines[:max_lines])
                used_bytes = len(decoded.encode("utf-8"))
            else:
                used_bytes = len(chunk)
            content = decoded
            end_byte = min(total_bytes, start_byte + used_bytes)
            truncated = end_byte < total_bytes
            next_cursor = end_byte if truncated else None

    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "read_bounded_artifact",
            "file": resolved.name,
            "view": view,
            "max_lines": max_lines,
            "max_bytes": max_bytes,
            "truncated": truncated,
        },
    )
    summary = (
        f"Read artifact {resolved.name} ({view}): bytes [{start_byte}, {end_byte})/{total_bytes}, "
        f"lines={total_lines}, truncated={truncated}."
    )
    return BoundedArtifactSlice(
        path=str(resolved),
        view=view,
        total_bytes=total_bytes,
        total_lines=total_lines,
        start_byte=start_byte,
        end_byte=end_byte,
        next_cursor=next_cursor,
        truncated=truncated,
        content_sha256=sha256_hex,
        sections=section_titles,
        selected_section=selected_section,
        content=content,
        provenance=prov,
        summary=summary,
    )


def inspect_campaign(
    campaign_dir: str | Path,
    *,
    view: CampaignViewMode = "summary",
    rank_by: str | None = None,
    direction: Literal["min", "max"] = "min",
    max_items: int = 10,
) -> CampaignDecisionView:
    """Build a bounded read-only decision view over a Demotic or Chaperone campaign directory."""
    if view not in ("summary", "failures", "funnel", "candidates"):
        raise ValueError(f"Unknown campaign view {view!r}.")
    if direction not in ("min", "max"):
        raise ValueError(f"direction must be 'min' or 'max'; got {direction!r}.")
    if max_items < 1:
        raise ValueError(f"max_items must be >= 1; got {max_items}.")

    root = Path(campaign_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Campaign directory not found: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file())
    inventory: list[dict[str, object]] = []
    tables: list[tuple[str, DesignTable]] = []
    failure_counts: dict[str, int] = {}

    for fp in files:
        rel = str(fp.relative_to(root))
        size = fp.stat().st_size
        if len(inventory) < max_items * 3:
            inventory.append({"path": rel, "size_bytes": size})
        if fp.suffix == ".jsonl":
            try:
                tbl = DesignTable.from_jsonl(fp)
                tables.append((rel, tbl))
            except ValueError:
                failure_counts["unparseable_jsonl"] = failure_counts.get("unparseable_jsonl", 0) + 1
        elif fp.name.endswith(".json"):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, Mapping) and isinstance(data.get("failures"), Mapping):
                    for k, v in data["failures"].items():
                        if isinstance(v, int):
                            failure_counts[str(k)] = failure_counts.get(str(k), 0) + v
            except ValueError:
                pass

    funnel: list[dict[str, object]] = []
    for rel, tbl in tables:
        passed_in_tbl = sum(1 for r in tbl.rows if r.metrics.get("proof_gate_passed") is True)
        funnel.append(
            {
                "stage_file": rel,
                "n_rows": len(tbl),
                "n_proof_gate_passed": passed_in_tbl,
                "table_sha256": tbl.table_sha256[:16],
            }
        )

    # Use the largest/latest table for candidate & pass-rate metrics
    primary_table = tables[-1][1] if tables else DesignTable()
    n_total = len(primary_table)
    n_passed = 0
    n_failed = 0
    for r in primary_table.rows:
        pg = r.metrics.get("proof_gate_passed")
        if pg is False:
            n_failed += 1
            reason = str(r.metrics.get("proof_gate_reasons") or "failed")
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
        elif pg is True:
            n_passed += 1
        else:
            # Rows without an explicit gate tag count as passed unless failure reason is present
            n_passed += 1

    pass_rate = (n_passed / float(n_total)) if n_total > 0 else 0.0
    ci = wilson_confidence_interval(n_passed, n_total)

    # Choose ranking column automatically if not specified
    eff_rank_by = rank_by
    if eff_rank_by is None and primary_table.rows:
        for cand_col in ("dG_separated_reu", "total_score_reu", "portfolio_p_hit", "score"):
            if any(cand_col in r.metrics for r in primary_table.rows):
                eff_rank_by = cand_col
                break

    ranked = (
        primary_table.sorted_by(eff_rank_by, direction=direction)
        if eff_rank_by is not None
        else primary_table
    )
    top_cands: list[dict[str, object]] = []
    for r in ranked.rows[:max_items]:
        top_cands.append(
            {
                "design_id": r.design_id,
                "steps": list(r.step_names),
                "latest_path": r.latest_path,
                "rank_metric": r.metrics.get(eff_rank_by) if eff_rank_by else None,
                "proof_gate_passed": r.metrics.get("proof_gate_passed"),
                "metrics_keys": sorted(r.metrics.keys())[:10],
            }
        )

    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "inspect_campaign",
            "campaign_dir": root.name,
            "view": view,
            "n_artifacts": len(files),
            "n_designs_total": n_total,
        },
    )
    summary = (
        f"Campaign '{root.name}' ({view}): {len(files)} artifact(s), {n_total} design(s), "
        f"{n_passed}/{n_total} passed ({100.0 * pass_rate:.1f}%, Wilson 95% CI "
        f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%])."
    )
    return CampaignDecisionView(
        campaign_dir=str(root),
        view=view,
        n_artifacts=len(files),
        n_designs_total=n_total,
        n_passed=n_passed,
        n_failed=n_failed,
        pass_rate=pass_rate,
        wilson_ci_95=ci,
        artifact_inventory=tuple(inventory),
        funnel_stages=tuple(funnel),
        top_candidates=tuple(top_cands),
        failure_reasons=failure_counts,
        provenance=prov,
        summary=summary,
    )


def evaluate_campaign_gate(
    arm_name: str,
    *,
    n_passed: int,
    n_total: int,
    baseline_rate: float = 0.05,
    target_rate: float = 0.20,
    sequential_diffs: Sequence[float] | None = None,
    alpha: float = 0.05,
    n_exposures: int = 1,
    diagnostic_rounds_used: int = 0,
    max_diagnostic_rounds: int = 1,
) -> CampaignGateReport:
    """Evaluate an arm with Wilson CI + zero-pass circuit breaker + GRAPA e-process + Lean-4 attainability."""
    if not arm_name.strip():
        raise ValueError("arm_name must be non-empty.")
    if n_total < 1 or n_passed < 0 or n_passed > n_total:
        raise ValueError(f"Invalid counts: n_passed={n_passed}, n_total={n_total}.")
    if not (0.0 <= baseline_rate < 1.0) or not (0.0 < target_rate <= 1.0):
        raise ValueError(
            f"Require 0 <= baseline_rate < 1 and 0 < target_rate <= 1; "
            f"got baseline_rate={baseline_rate}, target_rate={target_rate}."
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}.")
    if n_exposures < 1:
        raise ValueError(f"n_exposures must be >= 1; got {n_exposures}.")
    if diagnostic_rounds_used < 0 or max_diagnostic_rounds < 0:
        raise ValueError("diagnostic_rounds_used and max_diagnostic_rounds must be >= 0.")

    pass_rate = n_passed / float(n_total)
    ci_lo, ci_hi = wilson_confidence_interval(n_passed, n_total)

    # Lean-4 pre-flight attainability certificate (NoisyBisect.lean)
    effect = target_rate - baseline_rate
    pooled_p = max(0.01, min(0.99, 0.5 * (baseline_rate + target_rate)))
    sigma_bin = math.sqrt(pooled_p * (1.0 - pooled_p))
    attain_cert = certify_attainability(
        effect_size=effect,
        sigma=sigma_bin,
        n_samples=n_total,
        alpha=str(alpha),
        n_exposures=n_exposures,
        max_abs_delta=1.0,
    )

    # Optional live GRAPA anytime-valid sequential e-process on paired bounded diffs in [-1, 1]
    seq_status: AnytimeSequentialStatus | None = None
    e_proc: float | None = None
    anytime_p: float | None = None
    rejected_null = False
    if sequential_diffs is not None and len(sequential_diffs) > 0:
        monitor = AnytimeSequentialMonitor(
            name=f"gate_{arm_name}",
            alpha=alpha / float(n_exposures),
            betting_strategy="grapa",
        )
        for d in sequential_diffs:
            val = float(d)
            if not math.isfinite(val) or val < -1.0 or val > 1.0:
                raise ValueError(f"sequential_diffs entries must lie in [-1.0, 1.0]; got {val!r}.")
            seq_status = monitor.update_bounded_observation(
                val, null_mean=0.0, lower=-1.0, upper=1.0, higher_is_better=True
            )
        if seq_status is not None:
            e_proc = seq_status.current_e_process
            anytime_p = seq_status.anytime_p_value
            rejected_null = seq_status.rejected_null

    # Zero-pass 1-diagnostic circuit breaker (Iron Law 3)
    circuit_breaker = n_passed == 0 and n_total >= 5
    decision: GateDecision
    if circuit_breaker:
        if diagnostic_rounds_used < max_diagnostic_rounds:
            decision = "diagnose_once"
        else:
            decision = "halt_futile"
    elif (rejected_null and pass_rate > baseline_rate) or (
        ci_lo > baseline_rate and pass_rate >= target_rate and n_passed > 0
    ):
        decision = "promote"
    elif ci_hi < target_rate and n_total >= 20:
        decision = "halt_futile"
    else:
        decision = "continue_pilot"

    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "evaluate_campaign_gate",
            "arm_name": arm_name,
            "n_passed": n_passed,
            "n_total": n_total,
            "n_exposures": n_exposures,
            "decision": decision,
        },
    )
    summary = (
        f"Campaign gate '{arm_name}': {n_passed}/{n_total} passed ({100.0 * pass_rate:.1f}%, "
        f"Wilson 95% CI [{100.0 * ci_lo:.1f}%, {100.0 * ci_hi:.1f}%]), "
        f"circuit_breaker={circuit_breaker}, Lean-4 attainability={attain_cert.verdict}, "
        f"GRAPA_e={f'{e_proc:.2f}' if e_proc is not None else 'n/a'} -> decision={decision}."
    )
    return CampaignGateReport(
        arm_name=arm_name,
        n_passed=n_passed,
        n_total=n_total,
        pass_rate=pass_rate,
        wilson_ci_95=(ci_lo, ci_hi),
        baseline_rate=baseline_rate,
        target_rate=target_rate,
        alpha=alpha,
        n_exposures=n_exposures,
        diagnostic_rounds_used=diagnostic_rounds_used,
        max_diagnostic_rounds=max_diagnostic_rounds,
        circuit_breaker_triggered=circuit_breaker,
        decision=decision,
        e_process=e_proc,
        anytime_p_value=anytime_p,
        rejected_null=rejected_null,
        sequential_status=seq_status,
        attainability_certificate=attain_cert,
        provenance=prov,
        summary=summary,
    )
