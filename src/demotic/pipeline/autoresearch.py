"""MS-30: Proof-Carrying Closed-Loop AutoResearch & Order-Ready Packaging (`demotic.pipeline.autoresearch`, Layer 63).

Mechanically enforces all **6 Iron Laws** of reproducible autonomous protein/ligand design
(converting Chaperone's prose guidelines into fail-closed cryptographic & statistical code):

1. **Iron Law 1 (Frozen Scorer Hash)**: ``FrozenScorerSpec`` seals the evaluation metric,
   direction, threshold, required structure steps, and diversity cap into ``scorer_sha256``.
   Any attempt to change thresholds or criteria mid-campaign fails loud with ``ValueError``.
2. **Iron Law 2 (Holdout Pre-Registration via RFC 6962 ``MerkleExposureLedger``)**: every arm
   evaluation appends an immutable leaf, emits a chained ``SignedTreeHead``, and automatically
   adjusts exposure multiplicity ``M = ledger.panel_exposure_count(panel_name)``.
3. **Iron Law 3 (Zero-Pass 1-Diagnostic Circuit Breaker)**: scaling or promoting an arm with
   ``0/N`` passes (``N >= 5``) is refused with ``ValueError`` unless flagged as a single
   bounded diagnostic round (and never promoted).
4. **Iron Law 4 (Condition-Parity & Anytime-Valid Promotion)**: promoting a challenger over
   the baseline requires identical ``target_id`` and ``scorer_sha256``, ``n_passed > 0``,
   and GRAPA anytime e-process rejection or strictly superior non-overlapping Wilson CI.
5. **Iron Law 5 (Physics + Lean-4 Certificate Audit)**: every arm records full
   ``CampaignGateReport`` (Lean-4 ``NoisyBisect.lean`` + GRAPA e-process) and row-level
   ``table_sha256``.
6. **Iron Law 6 (Tamper-Evident Order Bundle)**: ``package_order_bundle`` emits a wet-lab
   synthesis bundle containing an MS-26 sealed ``.catcif`` archive + ``.idx.json``,
   ``dna_order_sheet.fasta``, ``order_metrics.csv``, Lean-4 & Merkle ``certificates.json``,
   and an optional Ed25519 DSSE-signed ``order_bundle_manifest.json``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from demotic.core.catcif import verify_catcif_archive, write_catcif_archive
from demotic.core.crypto import (
    VerificationStatus,
    build_in_toto_statement,
    canonical_json_bytes,
    compute_hmac_sha256,
    compute_verification_status,
    sign_dsse_envelope,
    verify_dsse_envelope,
    verify_hmac_sha256,
)
from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_text
from demotic.pipeline.blocks import DesignTable
from demotic.pipeline.monitor import CampaignGateReport, evaluate_campaign_gate
from demotic.pipeline.selection import OrderablePortfolioReport, select_certified_diverse_portfolio
from demotic.validation.exposure_ledger import MerkleExposureLedger

ORDER_BUNDLE_CRYPTO_DOMAIN = "demotic.pipeline.order_bundle.v1"


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class FrozenScorerSpec:
    """Hash-pinned evaluation contract enforcing Iron Law 1 (no goalpost moving)."""

    name: str
    target_id: str
    metric_col: str
    direction: Literal["min", "max"]
    pass_threshold: float
    required_structure_steps: tuple[str, ...] = ()
    max_seq_identity: float = 0.50
    max_tm_score: float | None = None
    min_binder_length: int = 1
    extra_rules: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.target_id.strip() or not self.metric_col.strip():
            raise ValueError("FrozenScorerSpec name, target_id, and metric_col must be non-empty.")
        if self.direction not in ("min", "max"):
            raise ValueError(f"direction must be 'min' or 'max'; got {self.direction!r}.")
        if not math.isfinite(self.pass_threshold):
            raise ValueError(f"pass_threshold must be finite; got {self.pass_threshold!r}.")
        if not (0.0 <= self.max_seq_identity <= 1.0):
            raise ValueError(f"max_seq_identity must lie in [0, 1]; got {self.max_seq_identity}.")

    @property
    def scorer_sha256(self) -> str:
        payload = {
            "name": self.name,
            "target_id": self.target_id,
            "metric_col": self.metric_col,
            "direction": self.direction,
            "pass_threshold": self.pass_threshold,
            "required_structure_steps": list(self.required_structure_steps),
            "max_seq_identity": self.max_seq_identity,
            "max_tm_score": self.max_tm_score,
            "min_binder_length": self.min_binder_length,
            "extra_rules": dict(self.extra_rules),
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def evaluates_pass(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.direction == "min":
            return value <= self.pass_threshold
        return value >= self.pass_threshold

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "target_id": self.target_id,
            "metric_col": self.metric_col,
            "direction": self.direction,
            "pass_threshold": self.pass_threshold,
            "required_structure_steps": list(self.required_structure_steps),
            "max_seq_identity": self.max_seq_identity,
            "max_tm_score": self.max_tm_score,
            "min_binder_length": self.min_binder_length,
            "extra_rules": dict(self.extra_rules),
            "scorer_sha256": self.scorer_sha256,
        }


@dataclass(frozen=True)
class AutoResearchArmRecord:
    """Immutable record for one evaluated hypothesis arm in ``AutoResearchCampaign``."""

    arm_name: str
    phase: Literal["baseline", "pilot", "diagnostic", "scale"]
    scorer_sha256: str
    target_id: str
    table_sha256: str
    n_total: int
    n_passed: int
    pass_rate: float
    exposure_index: int
    merkle_root_sha256: str
    gate_report: CampaignGateReport
    promoted: bool
    note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_name": self.arm_name,
            "phase": self.phase,
            "scorer_sha256": self.scorer_sha256,
            "target_id": self.target_id,
            "table_sha256": self.table_sha256,
            "n_total": self.n_total,
            "n_passed": self.n_passed,
            "pass_rate": round(self.pass_rate, 6),
            "exposure_index": self.exposure_index,
            "merkle_root_sha256": self.merkle_root_sha256,
            "gate_report": self.gate_report.to_dict(),
            "promoted": self.promoted,
            "note": self.note,
        }


@dataclass(frozen=True)
class AutoResearchReport(DemoticReport):
    """Proof-carrying closed-loop autoresearch campaign summary enforcing all 6 Iron Laws."""

    campaign_name: str
    target_id: str
    scorer_spec: FrozenScorerSpec
    n_arms: int
    n_exposures: int
    merkle_root_sha256: str
    baseline_arm_name: str | None
    champion_arm_name: str | None
    arms: tuple[AutoResearchArmRecord, ...]
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_name": self.campaign_name,
            "target_id": self.target_id,
            "scorer_spec": self.scorer_spec.to_dict(),
            "n_arms": self.n_arms,
            "n_exposures": self.n_exposures,
            "merkle_root_sha256": self.merkle_root_sha256,
            "baseline_arm_name": self.baseline_arm_name,
            "champion_arm_name": self.champion_arm_name,
            "arms": [a.to_dict() for a in self.arms],
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


@dataclass(frozen=True)
class OrderBundleReport(DemoticReport):
    """Tamper-evident wet-lab order bundle (CatCIF + FASTA + CSV + Lean-4 certs + DSSE)."""

    output_dir: str
    n_ordered: int
    catcif_path: str
    catcif_merkle_root_sha256: str
    fasta_path: str
    metrics_csv_path: str
    certificates_path: str
    manifest_path: str
    bundle_sha256: str
    dsse_envelope: dict[str, object] | None
    hmac_hex: str | None
    portfolio_report: OrderablePortfolioReport
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "output_dir": self.output_dir,
            "n_ordered": self.n_ordered,
            "catcif_path": self.catcif_path,
            "catcif_merkle_root_sha256": self.catcif_merkle_root_sha256,
            "fasta_path": self.fasta_path,
            "metrics_csv_path": self.metrics_csv_path,
            "certificates_path": self.certificates_path,
            "manifest_path": self.manifest_path,
            "bundle_sha256": self.bundle_sha256,
            "dsse_envelope": self.dsse_envelope,
            "hmac_hex": self.hmac_hex,
            "portfolio_report": self.portfolio_report.to_dict(),
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


class AutoResearchCampaign:
    """Stateful proof-carrying autoresearch harness mechanically enforcing Iron Laws 1–6."""

    def __init__(
        self,
        campaign_name: str,
        scorer_spec: FrozenScorerSpec,
        *,
        alpha: float = 0.05,
        target_pass_rate: float = 0.20,
        max_diagnostic_rounds_per_arm: int = 1,
    ) -> None:
        if not campaign_name.strip():
            raise ValueError("campaign_name must be non-empty.")
        self.campaign_name = campaign_name.strip()
        self.scorer_spec = scorer_spec
        self.alpha = alpha
        self.target_pass_rate = target_pass_rate
        self.max_diagnostic_rounds_per_arm = max_diagnostic_rounds_per_arm
        self._ledger = MerkleExposureLedger(ledger_id=f"autoresearch_{self.campaign_name}")
        self._arms: list[AutoResearchArmRecord] = []
        self._tables_by_arm: dict[str, DesignTable] = {}
        self._diag_counts: dict[str, int] = {}
        self._baseline_arm: AutoResearchArmRecord | None = None
        self._champion_arm: AutoResearchArmRecord | None = None

    @property
    def ledger(self) -> MerkleExposureLedger:
        return self._ledger

    @property
    def arms(self) -> tuple[AutoResearchArmRecord, ...]:
        return tuple(self._arms)

    @property
    def champion_arm_name(self) -> str | None:
        return self._champion_arm.arm_name if self._champion_arm is not None else None

    def get_arm_table(self, arm_name: str) -> DesignTable:
        if arm_name not in self._tables_by_arm:
            raise KeyError(f"Unknown arm {arm_name!r}; recorded: {sorted(self._tables_by_arm)}.")
        return self._tables_by_arm[arm_name]

    def evaluate_arm(
        self,
        arm_name: str,
        table: DesignTable,
        *,
        scorer_spec: FrozenScorerSpec | None = None,
        phase: Literal["baseline", "pilot", "diagnostic", "scale"] = "pilot",
        sequential_diffs: Sequence[float] | None = None,
        note: str = "",
    ) -> AutoResearchArmRecord:
        """Evaluate an arm under the frozen scorer, enforcing Iron Laws 1, 2, 3, 4, and 5."""
        if not arm_name.strip():
            raise ValueError("arm_name must be non-empty.")
        # Iron Law 1: Refuse any scorer specification drift!
        active_spec = scorer_spec if scorer_spec is not None else self.scorer_spec
        if active_spec.scorer_sha256 != self.scorer_spec.scorer_sha256:
            raise ValueError(
                "Iron Law 1 violation: scorer specification drift detected! "
                f"Campaign frozen scorer_sha256={self.scorer_spec.scorer_sha256[:16]}, "
                f"submitted={active_spec.scorer_sha256[:16]}."
            )
        if active_spec.target_id != self.scorer_spec.target_id:
            raise ValueError(
                "Iron Law 4 violation: target_id mismatch "
                f"({active_spec.target_id!r} != {self.scorer_spec.target_id!r})."
            )

        # Provenance guard: verify required upstream structure steps
        table.require_structure_steps(*self.scorer_spec.required_structure_steps)
        if len(table) == 0:
            raise ValueError(f"Arm {arm_name!r} submitted an empty DesignTable.")

        # Evaluate frozen scorer predicate over all rows
        n_total = len(table)
        n_passed = 0
        for row in table.rows:
            if (
                len(row.sequence.strip()) < self.scorer_spec.min_binder_length
                and row.sequence.strip()
            ):
                continue
            raw = row.metrics.get(self.scorer_spec.metric_col)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            if self.scorer_spec.evaluates_pass(float(raw)):
                n_passed += 1

        # Iron Law 3: Zero-pass circuit breaker blocks scaling dead arms!
        if phase == "scale" and n_passed == 0 and n_total >= 5:
            raise ValueError(
                f"Iron Law 3 violation: refused to scale zero-pass arm {arm_name!r} "
                f"({n_passed}/{n_total}). Run at most {self.max_diagnostic_rounds_per_arm} "
                "bounded diagnostic round or halt futile arm."
            )
        prior_diags = self._diag_counts.get(arm_name, 0)
        if phase == "diagnostic":
            if prior_diags >= self.max_diagnostic_rounds_per_arm:
                raise ValueError(
                    f"Iron Law 3 violation: arm {arm_name!r} already exhausted its "
                    f"{self.max_diagnostic_rounds_per_arm} allowed diagnostic round(s)."
                )
            self._diag_counts[arm_name] = prior_diags + 1

        # Iron Law 2: Pre-register exposure in RFC 6962 MerkleExposureLedger
        pass_rate = n_passed / float(n_total)
        baseline_rate = self._baseline_arm.pass_rate if self._baseline_arm is not None else 0.05
        exp_rec = self._ledger.record_exposure(
            panel_name=self.scorer_spec.target_id,
            query_id=f"{arm_name}:{phase}:{len(self._arms)}",
            protocol_sha256=self.scorer_spec.scorer_sha256,
            metric_name=self.scorer_spec.metric_col,
            observed_delta=pass_rate - baseline_rate,
            metadata={
                "arm_name": arm_name,
                "phase": phase,
                "n_passed": n_passed,
                "n_total": n_total,
            },
        )
        self._ledger.signed_tree_head()
        n_exp = self._ledger.panel_exposure_count(self.scorer_spec.target_id)

        # Iron Law 5: Evaluate Wilson CI + GRAPA e-process + Lean-4 attainability gate
        gate = evaluate_campaign_gate(
            arm_name,
            n_passed=n_passed,
            n_total=n_total,
            baseline_rate=min(0.99, max(0.0, baseline_rate)),
            target_rate=self.target_pass_rate,
            sequential_diffs=sequential_diffs,
            alpha=self.alpha,
            n_exposures=n_exp,
            diagnostic_rounds_used=self._diag_counts.get(arm_name, 0),
            max_diagnostic_rounds=self.max_diagnostic_rounds_per_arm,
        )

        # Iron Law 4: Condition-parity & statistically verified promotion
        promoted = False
        if phase == "baseline" and self._baseline_arm is None:
            promoted = n_passed > 0
        elif phase in ("pilot", "scale") and n_passed > 0:
            if self._champion_arm is None:
                promoted = gate.decision == "promote"
            else:
                champ_hi = self._champion_arm.gate_report.wilson_ci_95[1]
                arm_lo = gate.wilson_ci_95[0]
                if (gate.rejected_null and pass_rate > self._champion_arm.pass_rate) or (
                    arm_lo > champ_hi and gate.decision == "promote"
                ):
                    promoted = True

        record = AutoResearchArmRecord(
            arm_name=arm_name,
            phase=phase,
            scorer_sha256=self.scorer_spec.scorer_sha256,
            target_id=self.scorer_spec.target_id,
            table_sha256=table.table_sha256,
            n_total=n_total,
            n_passed=n_passed,
            pass_rate=pass_rate,
            exposure_index=exp_rec.index,
            merkle_root_sha256=self._ledger.root_sha256,
            gate_report=gate,
            promoted=promoted,
            note=note or gate.decision,
        )
        self._arms.append(record)
        self._tables_by_arm[arm_name] = table
        if phase == "baseline" and self._baseline_arm is None:
            self._baseline_arm = record
            if self._champion_arm is None and n_passed > 0:
                self._champion_arm = record
        elif promoted:
            self._champion_arm = record
        return record

    def report(self) -> AutoResearchReport:
        prov = capture_provenance(
            device="cpu",
            parameters={
                "method": "autoresearch_campaign",
                "campaign_name": self.campaign_name,
                "scorer_sha256": self.scorer_spec.scorer_sha256,
                "n_arms": len(self._arms),
                "merkle_root_sha256": self._ledger.root_sha256,
            },
        )
        champ = self.champion_arm_name or "none"
        base = self._baseline_arm.arm_name if self._baseline_arm is not None else "none"
        summary = (
            f"AutoResearch '{self.campaign_name}' on target '{self.scorer_spec.target_id}': "
            f"{len(self._arms)} arm(s), {self._ledger.size} Merkle exposure(s), "
            f"baseline={base}, champion={champ}, scorer={self.scorer_spec.scorer_sha256[:12]}..."
        )
        return AutoResearchReport(
            campaign_name=self.campaign_name,
            target_id=self.scorer_spec.target_id,
            scorer_spec=self.scorer_spec,
            n_arms=len(self._arms),
            n_exposures=self._ledger.size,
            merkle_root_sha256=self._ledger.root_sha256,
            baseline_arm_name=self._baseline_arm.arm_name if self._baseline_arm else None,
            champion_arm_name=self.champion_arm_name,
            arms=tuple(self._arms),
            provenance=prov,
            summary=summary,
        )


def package_order_bundle(
    table: DesignTable,
    output_dir: str | Path,
    *,
    scorer_spec: FrozenScorerSpec,
    target_count: int | None = None,
    require_target: bool = False,
    correlation: float = 0.50,
    campaign: AutoResearchCampaign | None = None,
    signing_key: str | bytes | None = None,
    hmac_key: bytes | None = None,
) -> OrderBundleReport:
    """Iron Law 6: Emit a tamper-evident wet-lab order bundle (CatCIF + FASTA + CSV + Certs + DSSE)."""
    if signing_key is not None and hmac_key is not None:
        raise ValueError("Provide at most one of signing_key (Ed25519) or hmac_key (HMAC).")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select certified diverse MIS + Gaussian-copula portfolio under frozen scorer contract
    portfolio = select_certified_diverse_portfolio(
        table,
        metric_col=scorer_spec.metric_col,
        direction=scorer_spec.direction,
        max_seq_identity=scorer_spec.max_seq_identity,
        max_tm_score=scorer_spec.max_tm_score,
        target_count=target_count,
        required_structure_steps=scorer_spec.required_structure_steps,
        require_target=require_target,
        correlation=correlation,
    )

    # 2. Seal ONLY the selected orderable structures into an MS-26 CatCIF archive
    catcif_path = out_dir / "order_structures.catcif"
    struct_entries: dict[str, Path | str] = {}
    for cand in portfolio.selected:
        if cand.structure_path is None:
            raise ValueError(
                f"Orderable candidate {cand.design_id!r} has no structure path for CatCIF sealing."
            )
        struct_entries[cand.design_id] = cand.structure_path

    archive = write_catcif_archive(
        catcif_path,
        struct_entries,
        ed25519_private_key=signing_key,
        hmac_key=hmac_key,
    )

    # 3. Write synthesis-ready FASTA DNA-order sheet
    fasta_lines: list[str] = []
    for cand in portfolio.selected:
        entry_sha = archive.entry_meta(cand.design_id).sha256[:12]
        header = (
            f">{cand.design_id} rank={cand.rank} {scorer_spec.metric_col}={cand.metric_value:.4f} "
            f"p_hit={cand.p_hit:.4f} max_seq_id={cand.max_seq_identity_to_selected:.3f} "
            f"sha256={entry_sha}"
        )
        fasta_lines.append(header)
        fasta_lines.append(cand.sequence.strip().upper())
    fasta_path = out_dir / "dna_order_sheet.fasta"
    atomic_write_text(fasta_path, "\n".join(fasta_lines) + "\n")

    # 4. Write clean wet-lab CSV metrics sheet
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(
        [
            "rank",
            "design_id",
            "length",
            scorer_spec.metric_col,
            "p_hit",
            "marginal_gain_p_at_least_one",
            "cumulative_p_at_least_one",
            "max_seq_identity_to_selected",
            "catcif_entry_ref",
            "catcif_entry_sha256",
            "sequence",
        ]
    )
    for cand in portfolio.selected:
        meta = archive.entry_meta(cand.design_id)
        writer.writerow(
            [
                cand.rank,
                cand.design_id,
                len(cand.sequence),
                f"{cand.metric_value:.6f}",
                f"{cand.p_hit:.6f}",
                f"{cand.marginal_gain_p_at_least_one:.6f}",
                f"{cand.cumulative_p_at_least_one:.6f}",
                f"{cand.max_seq_identity_to_selected:.6f}",
                f"{catcif_path.name}:{cand.design_id}",
                meta.sha256,
                cand.sequence.strip().upper(),
            ]
        )
    csv_path = out_dir / "order_metrics.csv"
    atomic_write_text(csv_path, csv_buf.getvalue())

    # 5. Write Lean-4 + Merkle certificates JSON
    certs_payload: dict[str, object] = {
        "scorer_spec": scorer_spec.to_dict(),
        "catcif_merkle_root_sha256": archive.merkle_root_sha256,
        "portfolio_correlation_certificate": portfolio.correlation_certificate.to_dict(),
        "autoresearch_campaign": campaign.report().to_dict() if campaign is not None else None,
    }
    certs_path = out_dir / "certificates.json"
    atomic_write_text(certs_path, json.dumps(certs_payload, indent=2, sort_keys=True) + "\n")

    # 6. Compute SHA-256 inventory & emit tamper-evident manifest (+ optional Ed25519 DSSE / HMAC)
    file_hashes: dict[str, str] = {}
    for fp in (catcif_path, archive.index_path, fasta_path, csv_path, certs_path):
        file_hashes[fp.name] = hashlib.sha256(fp.read_bytes()).hexdigest()

    manifest_core: dict[str, object] = {
        "schema": "demotic.order_bundle.v1",
        "target_id": scorer_spec.target_id,
        "scorer_sha256": scorer_spec.scorer_sha256,
        "n_ordered": portfolio.n_selected,
        "joint_prob_at_least_one_hit": portfolio.joint_prob_at_least_one_hit,
        "catcif_merkle_root_sha256": archive.merkle_root_sha256,
        "files_sha256": file_hashes,
    }
    core_bytes = _canonical_json(manifest_core).encode("utf-8")
    bundle_sha = hashlib.sha256(core_bytes).hexdigest()

    dsse_env: dict[str, object] | None = None
    hmac_sig: str | None = None
    if signing_key is not None:
        stmt = build_in_toto_statement(
            subject_name=f"order_bundle:{scorer_spec.target_id}",
            subject_sha256=bundle_sha,
            predicate_type="https://demotic.bio/attestations/order-bundle/v1",
            predicate=manifest_core,
        )
        dsse_env = sign_dsse_envelope(
            canonical_json_bytes(stmt),
            private_key=signing_key,
            artifact_domain=ORDER_BUNDLE_CRYPTO_DOMAIN,
        )
    elif hmac_key is not None:
        hmac_sig = compute_hmac_sha256(core_bytes, hmac_key, domain=ORDER_BUNDLE_CRYPTO_DOMAIN)

    manifest_full: dict[str, object] = {
        **manifest_core,
        "bundle_sha256": bundle_sha,
        "dsse_envelope": dsse_env,
        "hmac_hex": hmac_sig,
    }
    manifest_path = out_dir / "order_bundle_manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest_full, indent=2, sort_keys=True) + "\n")

    prov = capture_provenance(
        device="cpu",
        parameters={
            "method": "package_order_bundle",
            "target_id": scorer_spec.target_id,
            "n_ordered": portfolio.n_selected,
            "bundle_sha256": bundle_sha,
        },
    )
    summary = (
        f"MS-30 order bundle sealed in {out_dir.name}: {portfolio.n_selected} diverse design(s), "
        f"joint P(>=1 hit)={portfolio.joint_prob_at_least_one_hit:.3f}, "
        f"CatCIF Merkle={archive.merkle_root_sha256[:12]}..., bundle={bundle_sha[:12]}..."
    )
    return OrderBundleReport(
        output_dir=str(out_dir.resolve()),
        n_ordered=portfolio.n_selected,
        catcif_path=str(catcif_path.resolve()),
        catcif_merkle_root_sha256=archive.merkle_root_sha256,
        fasta_path=str(fasta_path.resolve()),
        metrics_csv_path=str(csv_path.resolve()),
        certificates_path=str(certs_path.resolve()),
        manifest_path=str(manifest_path.resolve()),
        bundle_sha256=bundle_sha,
        dsse_envelope=dsse_env,
        hmac_hex=hmac_sig,
        portfolio_report=portfolio,
        provenance=prov,
        summary=summary,
    )


@dataclass(frozen=True)
class OrderBundleVerificationReport(DemoticReport):
    """Fail-closed verification report for an MS-30 wet-lab order bundle."""

    bundle_dir: str
    verified: bool
    verification_status: VerificationStatus
    integrity_mode: str
    bundle_sha256: str
    catcif_merkle_root_sha256: str
    n_files_checked: int
    missing_files: tuple[str, ...]
    extra_files: tuple[str, ...]
    corrupted_files: tuple[str, ...]
    issues: tuple[str, ...]
    summary: str


def verify_order_bundle(
    bundle_dir: str | Path,
    *,
    ed25519_public_key: str | bytes | None = None,
    hmac_key: bytes | None = None,
    require_attested: bool = False,
) -> OrderBundleVerificationReport:
    """Fail-closed verifier for an MS-30 order bundle (files, extra-file rejection, CatCIF, DSSE/HMAC)."""
    root = Path(bundle_dir).resolve()
    manifest_path = root / "order_bundle_manifest.json"
    issues: list[str] = []
    missing_files: list[str] = []
    extra_files: list[str] = []
    corrupted_files: list[str] = []

    if not manifest_path.is_file():
        return OrderBundleVerificationReport(
            bundle_dir=str(root),
            verified=False,
            verification_status="failed",
            integrity_mode="unknown",
            bundle_sha256="",
            catcif_merkle_root_sha256="",
            n_files_checked=0,
            missing_files=("order_bundle_manifest.json",),
            extra_files=(),
            corrupted_files=(),
            issues=("Missing order_bundle_manifest.json",),
            summary=f"Order bundle verification FAILED: missing manifest in {root}.",
        )

    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return OrderBundleVerificationReport(
            bundle_dir=str(root),
            verified=False,
            verification_status="failed",
            integrity_mode="unknown",
            bundle_sha256="",
            catcif_merkle_root_sha256="",
            n_files_checked=0,
            missing_files=(),
            extra_files=(),
            corrupted_files=(),
            issues=("Malformed order_bundle_manifest.json",),
            summary=f"Order bundle verification FAILED: malformed manifest in {root}.",
        )

    raw_files = doc.get("files_sha256")
    files_sha: dict[str, str] = {}
    if isinstance(raw_files, dict):
        files_sha = {str(k): str(v) for k, v in raw_files.items()}
    else:
        issues.append("Manifest missing files_sha256 inventory.")

    # Reject any injected unexpected files in the bundle directory
    expected_names = set(files_sha.keys()) | {"order_bundle_manifest.json"}
    actual_names = {p.name for p in root.iterdir() if p.is_file()}
    for ef in sorted(actual_names - expected_names):
        extra_files.append(ef)
        issues.append(f"Unexpected extra file in order bundle: {ef}")

    for fname, expected_hex in sorted(files_sha.items()):
        fp = root / fname
        if not fp.is_file():
            missing_files.append(fname)
            issues.append(f"Missing bundle file: {fname}")
            continue
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            corrupted_files.append(fname)
            issues.append(f"SHA-256 mismatch for {fname}")

    manifest_core = {
        k: doc[k]
        for k in (
            "schema",
            "target_id",
            "scorer_sha256",
            "n_ordered",
            "joint_prob_at_least_one_hit",
            "catcif_merkle_root_sha256",
            "files_sha256",
        )
        if k in doc
    }
    core_bytes = _canonical_json(manifest_core).encode("utf-8")
    actual_bundle_sha = hashlib.sha256(core_bytes).hexdigest()
    if doc.get("bundle_sha256") != actual_bundle_sha:
        issues.append("Manifest bundle_sha256 mismatch.")

    # Verify embedded CatCIF archive strictly against manifest Merkle root & attestation
    catcif_file = root / "order_structures.catcif"
    expected_merkle = str(doc.get("catcif_merkle_root_sha256", ""))
    cat_req_status: VerificationStatus | None = None
    if require_attested:
        cat_req_status = (
            "authenticated_symmetric"
            if (hmac_key is not None and ed25519_public_key is None)
            else "attested_asymmetric"
        )
    cat_ver = verify_catcif_archive(
        catcif_file,
        ed25519_public_key=ed25519_public_key,
        hmac_key=hmac_key,
        expected_merkle_root=expected_merkle or None,
        require_status=cat_req_status,
    )
    if not cat_ver.verified:
        issues.extend(f"CatCIF: {iss}" for iss in cat_ver.issues)

    # Verify manifest cryptographic envelope (Ed25519 DSSE or HMAC-SHA256)
    dsse_env = doc.get("dsse_envelope")
    hmac_hex = doc.get("hmac_hex")
    if isinstance(dsse_env, dict):
        integrity_mode = "attested_ed25519"
        if ed25519_public_key is None:
            issues.append(
                "Ed25519-signed order bundle requires ed25519_public_key for verification."
            )
        else:
            ok_dsse, stmt_bytes, err_msg = verify_dsse_envelope(
                dsse_env,
                public_key=ed25519_public_key,
                expected_artifact_domain=ORDER_BUNDLE_CRYPTO_DOMAIN,
            )
            if not ok_dsse or stmt_bytes is None:
                issues.append(f"Order bundle DSSE verification failed: {err_msg}")
            else:
                stmt = json.loads(stmt_bytes.decode("utf-8"))
                subj_list = stmt.get("subject", []) if isinstance(stmt, dict) else []
                subj_sha = (
                    subj_list[0].get("digest", {}).get("sha256")
                    if isinstance(subj_list, list) and subj_list and isinstance(subj_list[0], dict)
                    else None
                )
                if subj_sha != actual_bundle_sha:
                    issues.append("Order bundle DSSE subject digest mismatch.")
    elif isinstance(hmac_hex, str) and hmac_hex:
        integrity_mode = "authenticated_hmac_sha256"
        if hmac_key is None or not hmac_key:
            issues.append("HMAC-sealed order bundle requires hmac_key for verification.")
        elif not verify_hmac_sha256(
            core_bytes, hmac_hex, hmac_key, domain=ORDER_BUNDLE_CRYPTO_DOMAIN
        ):
            issues.append("Order bundle HMAC-SHA256 verification failed.")
    else:
        integrity_mode = "integrity_only_unkeyed_sha256"
        if ed25519_public_key is not None or hmac_key is not None or require_attested:
            issues.append(
                "Order bundle is unkeyed (integrity_only) but cryptographic attestation was required."
            )

    status = compute_verification_status(checks_ok=not issues, integrity_mode=integrity_mode)
    if require_attested and status not in ("attested_asymmetric", "authenticated_symmetric"):
        issues.append(f"Required cryptographic attestation, observed status={status!r}.")
        status = "failed"
    verified = status in ("attested_asymmetric", "authenticated_symmetric", "integrity_only")

    return OrderBundleVerificationReport(
        bundle_dir=str(root),
        verified=verified,
        verification_status=status,
        integrity_mode=integrity_mode,
        bundle_sha256=actual_bundle_sha,
        catcif_merkle_root_sha256=cat_ver.merkle_root_sha256,
        n_files_checked=len(files_sha),
        missing_files=tuple(missing_files),
        extra_files=tuple(extra_files),
        corrupted_files=tuple(corrupted_files),
        issues=tuple(issues),
        summary=(
            f"Order bundle verification {'PASSED' if verified else 'FAILED'} "
            f"(status={status}, files={len(files_sha)}, issues={len(issues)})."
        ),
    )
