"""Enforced Prospective Validation Study Workflow (`demotic.dbtl.prospective`).

Turns ``DBTLLedger`` and ``FrozenPredictionSnapshot`` into a collaboration-grade registered
prospective study protocol suitable for university & multi-laboratory evaluations:

1. **Pre-Experiment Registration & Cryptographic Sealing (`register_and_seal`)**:
   Records candidate set, selection rule, primary endpoint, comparator baseline, eligibility rules,
   analysis plan, replicate/missingness policies, stopping criteria, software/model versions, and
   optional blinded lab IDs. **Refuses** to seal if ANY candidate already has a recorded outcome for
   the primary endpoint in the ledger (preventing silent retrospective leakage!).
2. **Collaborating Lab Receipt Acknowledgement (`acknowledge_receipt`)**:
   Verifies the external laboratory received the exact sealed SHA-256 study package.
3. **Tamper-Evident Integrity & Append-Only Amendments (`verify_integrity`, `record_amendment`)**:
   Recomputes SHA-256 hashes on reopen (raising ``StudyIntegrityError`` on disk tampering), and
   refuses silent overwrites of sealed predictions or primary endpoints (``ProtocolViolationError``).
4. **Blinded Result Ingestion & Timing Checks (`ingest_result`)**:
   Accepts blinded IDs, enforces study/round/candidate/endpoint consistency, detects outcomes with
   timestamps predating registration, and separates primary measurements from repeat confirmations.
5. **Complete Denominator Accounting (`evaluate_study`)**:
   Preserves EVERY selected candidate in CONSORT-style accounting — reporting BOTH **overall
   process yield** (hits / selected, including expression/assay failures) AND **assay-evaluable
   performance** (hits / measured valid, Brier score, ROC-AUC, and lift over baseline).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from demotic.core.provenance import (
    ProvenanceStamp,
    _package_version,
    capture_provenance,
    hash_payload,
)
from demotic.core.system import AssayCondition
from demotic.core.utils import atomic_write_json, wilson_ci95
from demotic.dbtl.ledger import (
    AssayMeasurement,
    CensoringKind,
    DBTLLedger,
    OutcomeStatus,
    ReplicateKind,
)
from demotic.types import DemoticError
from demotic.validation.certification import certify

ReplicatePolicy = Literal["primary_only", "median_by_condition", "mean_by_condition"]


class ProtocolViolationError(DemoticError, ValueError):
    """Raised when an operation violates a registered prospective study protocol."""


class StudyIntegrityError(DemoticError, RuntimeError):
    """Raised when a sealed prospective study package fails SHA-256 tamper verification."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_utc_aware(ts: str, *, field_name: str = "timestamp") -> datetime:
    """Strictly parse a timezone-aware ISO-8601 timestamp normalized to UTC."""
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise ProtocolViolationError(f"Malformed ISO-8601 {field_name}: {ts!r}.") from exc
    if dt.tzinfo is None:
        raise ProtocolViolationError(
            f"Naive timestamp without timezone offset is not permitted for {field_name}: {ts!r}. "
            "Use explicit UTC (e.g. '+00:00' or 'Z')."
        )
    return dt.astimezone(UTC)


def _default_software_version() -> str:
    return f"demotic=={_package_version('demotic')}"


@dataclass(frozen=True)
class ProspectiveStudyProtocol:
    """Registered pre-experiment prospective validation study specification."""

    study_id: str
    round_id: int
    candidate_ids: tuple[str, ...]
    selection_rule: str
    primary_endpoint: str
    comparator_baseline: str
    eligibility_rules: tuple[str, ...] = ()
    analysis_plan: str = ""
    replicate_policy: ReplicatePolicy = "primary_only"
    missingness_policy: str = "report_both_overall_yield_and_assay_evaluable"
    stopping_criteria: str = ""
    software_version: str = field(default_factory=_default_software_version)
    model_version: str = ""
    config_hash: str = ""
    blinded_id_map: dict[str, str] = field(default_factory=dict)  # blinded_id -> design_id

    def to_dict(self) -> dict[str, object]:
        return {
            "study_id": self.study_id,
            "round_id": self.round_id,
            "candidate_ids": list(self.candidate_ids),
            "selection_rule": self.selection_rule,
            "primary_endpoint": self.primary_endpoint,
            "comparator_baseline": self.comparator_baseline,
            "eligibility_rules": list(self.eligibility_rules),
            "analysis_plan": self.analysis_plan,
            "replicate_policy": self.replicate_policy,
            "missingness_policy": self.missingness_policy,
            "stopping_criteria": self.stopping_criteria,
            "software_version": self.software_version,
            "model_version": self.model_version,
            "config_hash": self.config_hash,
            "blinded_id_map": dict(self.blinded_id_map),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ProspectiveStudyProtocol:
        return cls(
            study_id=str(d["study_id"]),
            round_id=int(d["round_id"]),
            candidate_ids=tuple(str(x) for x in d["candidate_ids"]),
            selection_rule=str(d["selection_rule"]),
            primary_endpoint=str(d["primary_endpoint"]),
            comparator_baseline=str(d["comparator_baseline"]),
            eligibility_rules=tuple(str(x) for x in d.get("eligibility_rules", ())),
            analysis_plan=str(d.get("analysis_plan", "")),
            replicate_policy=d.get("replicate_policy", "primary_only"),
            missingness_policy=str(
                d.get("missingness_policy", "report_both_overall_yield_and_assay_evaluable")
            ),
            stopping_criteria=str(d.get("stopping_criteria", "")),
            software_version=str(d.get("software_version", _default_software_version())),
            model_version=str(d.get("model_version", "")),
            config_hash=str(d.get("config_hash", "")),
            blinded_id_map={str(k): str(v) for k, v in dict(d.get("blinded_id_map", {})).items()},
        )


@dataclass(frozen=True)
class LabAcknowledgement:
    """Collaborating laboratory receipt confirmation of the exact sealed study SHA-256."""

    lab_id: str
    receiver_name: str
    acknowledged_sha256: str
    timestamp_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, object]:
        return {
            "lab_id": self.lab_id,
            "receiver_name": self.receiver_name,
            "acknowledged_sha256": self.acknowledged_sha256,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class ProtocolDeviation:
    """Explicit append-only protocol deviation or amendment record."""

    deviation_id: str
    kind: Literal[
        "preexisting_outcome_at_seal",
        "pre_registration_outcome_timestamp",
        "amendment",
        "missing_candidate_outcome",
        "repeat_measurement_override",
        "other",
    ]
    design_id: str | None
    detail: str
    timestamp_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, object]:
        return {
            "deviation_id": self.deviation_id,
            "kind": self.kind,
            "design_id": self.design_id,
            "detail": self.detail,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class ProspectiveStudyReport:
    """Complete CONSORT-style prospective validation evaluation preserving every denominator."""

    study_id: str
    round_id: int
    primary_endpoint: str
    protocol_sha256: str
    predictions_sha256: str
    integrity_verified: bool
    n_lab_acknowledgements: int
    # Complete denominator accounting (invariant: sum of disjoint buckets == n_selected!)
    n_selected: int
    n_failed_expression: int
    n_assay_failed: int
    n_not_tested: int
    n_ambiguous_or_uncalled: int
    n_measured_valid: int
    n_no_detected_binding: int
    n_hits: int
    # Both headline rates (never hiding expression failures!)
    overall_process_yield: float  # n_hits / n_selected
    overall_yield_ci95: tuple[float, float]
    assay_evaluable_hit_rate: float | None  # n_hits / n_measured_valid
    assay_evaluable_ci95: tuple[float, float] | None
    # Calibration & discrimination among assay-evaluable candidates
    brier_score: float | None
    mean_predicted_prob: float | None
    roc_auc: float | None
    comparator_hit_rate: float | None
    lift_over_comparator: float | None
    n_primary_measurements: int
    n_repeat_measurements: int
    n_deviations: int
    deviations: tuple[ProtocolDeviation, ...]
    candidate_accounting: dict[str, dict[str, object]]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "study_id": self.study_id,
            "round_id": self.round_id,
            "primary_endpoint": self.primary_endpoint,
            "protocol_sha256": self.protocol_sha256,
            "predictions_sha256": self.predictions_sha256,
            "integrity_verified": self.integrity_verified,
            "n_lab_acknowledgements": self.n_lab_acknowledgements,
            "denominators": {
                "n_selected": self.n_selected,
                "n_failed_expression": self.n_failed_expression,
                "n_assay_failed": self.n_assay_failed,
                "n_not_tested": self.n_not_tested,
                "n_ambiguous_or_uncalled": self.n_ambiguous_or_uncalled,
                "n_measured_valid": self.n_measured_valid,
                "n_no_detected_binding": self.n_no_detected_binding,
                "n_hits": self.n_hits,
            },
            "overall_process_yield": round(self.overall_process_yield, 4),
            "overall_yield_ci95": [
                round(self.overall_yield_ci95[0], 4),
                round(self.overall_yield_ci95[1], 4),
            ],
            "assay_evaluable_hit_rate": (
                None
                if self.assay_evaluable_hit_rate is None
                else round(self.assay_evaluable_hit_rate, 4)
            ),
            "assay_evaluable_ci95": (
                None
                if self.assay_evaluable_ci95 is None
                else [
                    round(self.assay_evaluable_ci95[0], 4),
                    round(self.assay_evaluable_ci95[1], 4),
                ]
            ),
            "brier_score": None if self.brier_score is None else round(self.brier_score, 5),
            "mean_predicted_prob": None
            if self.mean_predicted_prob is None
            else round(self.mean_predicted_prob, 4),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 4),
            "comparator_hit_rate": None
            if self.comparator_hit_rate is None
            else round(self.comparator_hit_rate, 4),
            "lift_over_comparator": None
            if self.lift_over_comparator is None
            else round(self.lift_over_comparator, 4),
            "n_primary_measurements": self.n_primary_measurements,
            "n_repeat_measurements": self.n_repeat_measurements,
            "n_deviations": self.n_deviations,
            "deviations": [d.to_dict() for d in self.deviations],
            "candidate_accounting": dict(self.candidate_accounting),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Prospective Validation Study Report (`{self.study_id}`)",
            "",
            f"- **Primary Endpoint:** `{self.primary_endpoint}` | **Round:** `{self.round_id}` "
            f"| **Integrity Verified:** `{self.integrity_verified}`",
            f"- **Sealed Protocol SHA-256:** `{self.protocol_sha256[:16]}...` | "
            f"**Predictions SHA-256:** `{self.predictions_sha256[:16]}...` | "
            f"**Lab Acknowledgements:** `{self.n_lab_acknowledgements}`",
            "",
            "## 1. Complete Denominator Accounting (CONSORT-Style)",
            "",
            f"- **Selected:** `{self.n_selected}` | **Failed Expression:** `{self.n_failed_expression}` "
            f"| **Assay Failed:** `{self.n_assay_failed}` | **Not Tested:** `{self.n_not_tested}`",
            f"- **Valid Binding Measurements:** `{self.n_measured_valid}` "
            f"(**Hits:** `{self.n_hits}`, **No Detected Binding:** `{self.n_no_detected_binding}`)",
            f"- **Overall Process Yield (`n_hits / n_selected`):** `{100.0 * self.overall_process_yield:.1f}%` "
            f"(95% Wilson CI: `[{100.0 * self.overall_yield_ci95[0]:.1f}%, {100.0 * self.overall_yield_ci95[1]:.1f}%]`)",
        ]
        if self.assay_evaluable_hit_rate is not None and self.assay_evaluable_ci95 is not None:
            lines.append(
                f"- **Assay-Evaluable Hit Rate (`n_hits / n_measured_valid`):** "
                f"`{100.0 * self.assay_evaluable_hit_rate:.1f}%` "
                f"(95% Wilson CI: `[{100.0 * self.assay_evaluable_ci95[0]:.1f}%, {100.0 * self.assay_evaluable_ci95[1]:.1f}%]`)"
            )
        if self.brier_score is not None:
            auc_s = f"{self.roc_auc:.3f}" if self.roc_auc is not None else "n/a"
            lines.append(
                f"- **Prospective Calibration:** Brier=`{self.brier_score:.4f}`, ROC-AUC=`{auc_s}`"
            )
        if self.n_deviations > 0:
            lines.extend(["", f"## 2. Protocol Deviations ({self.n_deviations})", ""])
            for dev in self.deviations:
                lines.append(f"- **`{dev.kind}`** ({dev.design_id or 'study'}): {dev.detail}")
        return "\n".join(lines)


class ProspectiveStudyManager:
    """Manages an immutable, tamper-evident prospective validation study backed by ``DBTLLedger``."""

    def __init__(self, study_dir: str | Path, ledger: DBTLLedger) -> None:
        self.study_dir = Path(study_dir)
        self.ledger = ledger
        self.package_path = self.study_dir / "study_package.json"
        self.events_path = self.study_dir / "study_events.jsonl"

    def _load_package(self) -> dict[str, Any]:
        if not self.package_path.is_file():
            raise FileNotFoundError(
                f"No sealed prospective study package found at {self.package_path}. Call register_and_seal() first."
            )
        return json.loads(self.package_path.read_text(encoding="utf-8"))

    def _append_event(self, payload: Mapping[str, object]) -> None:
        self.study_dir.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True) + "\n")
            fh.flush()

    def _load_events(self) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def register_and_seal(
        self,
        protocol: ProspectiveStudyProtocol,
        predicted_hit_probabilities: Mapping[str, float],
        *,
        strict_prospective: bool = True,
    ) -> dict[str, object]:
        """Seal a prospective study protocol & pre-experiment predictions cryptographically.

        Refuses to overwrite an existing sealed study OR seal candidates that already have recorded
        outcomes for ``protocol.primary_endpoint`` in the ledger when ``strict_prospective=True``.
        """
        if self.package_path.is_file():
            raise ProtocolViolationError(
                f"Prospective study at {self.package_path} is already sealed and immutable. "
                "Record an append-only amendment instead of overwriting."
            )
        if not protocol.candidate_ids:
            raise ProtocolViolationError(
                "ProspectiveStudyProtocol requires at least one candidate_id."
            )
        if len(set(protocol.candidate_ids)) != len(protocol.candidate_ids):
            raise ProtocolViolationError(
                "ProspectiveStudyProtocol candidate_ids must be unique (no duplicates)."
            )

        cand_set = set(protocol.candidate_ids)
        missing_preds = [c for c in protocol.candidate_ids if c not in predicted_hit_probabilities]
        if missing_preds:
            raise ProtocolViolationError(
                f"Missing pre-experiment predicted probabilities for candidate(s): {missing_preds[:5]}."
            )

        # Check for already-recorded outcomes on primary_endpoint BEFORE sealing!
        preexisting = [
            m
            for m in self.ledger.assays
            if m.assay_name == protocol.primary_endpoint and m.design_id in cand_set
        ]
        if preexisting:
            ids = sorted({m.design_id for m in preexisting})
            if strict_prospective:
                raise ProtocolViolationError(
                    f"Cannot seal prospective study {protocol.study_id!r}: outcome(s) for primary endpoint "
                    f"{protocol.primary_endpoint!r} already exist in DBTLLedger for candidate(s) {ids}. "
                    "Prospective registration MUST occur BEFORE experimental outcomes are recorded."
                )

        clean_preds: dict[str, float] = {}
        for cid in protocol.candidate_ids:
            pv = float(predicted_hit_probabilities[cid])
            if not np.isfinite(pv):
                raise ProtocolViolationError(
                    f"Predicted probability for {cid!r} must be finite, got {pv!r}."
                )
            clean_preds[cid] = float(np.clip(pv, 0.0, 1.0))

        proto_dict = protocol.to_dict()
        sealed_utc = _utc_now()
        snapshot_id = f"study_{protocol.study_id}_r{protocol.round_id}"
        proto_sha = hash_payload(proto_dict, length=None)
        preds_sha = hash_payload({"study_id": protocol.study_id, "preds": clean_preds}, length=None)
        # Seal sealed_utc & snapshot_id inside package_sha256 so backdating is cryptographically detectable!
        package_sha = hash_payload(
            {
                "protocol_sha256": proto_sha,
                "predictions_sha256": preds_sha,
                "sealed_utc": sealed_utc,
                "snapshot_id": snapshot_id,
            },
            length=None,
        )

        pkg: dict[str, Any] = {
            "study_id": protocol.study_id,
            "sealed_utc": sealed_utc,
            "snapshot_id": snapshot_id,
            "protocol": proto_dict,
            "predicted_hit_probabilities": clean_preds,
            "protocol_sha256": proto_sha,
            "predictions_sha256": preds_sha,
            "package_sha256": package_sha,
        }
        # Write sealed package atomically BEFORE freezing into ledger (clean rollback if disk fails)
        atomic_write_json(self.package_path, pkg)
        self.ledger.freeze_predictions(
            round_id=protocol.round_id,
            assay_name=protocol.primary_endpoint,
            predicted_hit_probabilities=clean_preds,
            snapshot_id=snapshot_id,
            model_version=protocol.model_version or protocol.software_version,
        )

        if preexisting:
            for m in preexisting:
                self._append_event(
                    {
                        "event_type": "deviation",
                        **ProtocolDeviation(
                            deviation_id=f"dev_preexist_{m.design_id}",
                            kind="preexisting_outcome_at_seal",
                            design_id=m.design_id,
                            detail=(
                                f"Outcome for {m.design_id} on {m.assay_name} already existed "
                                f"(timestamp={m.timestamp_utc}) when study was sealed (strict_prospective=False)."
                            ),
                        ).to_dict(),
                    }
                )
        return {
            "study_id": protocol.study_id,
            "sealed_utc": sealed_utc,
            "protocol_sha256": proto_sha,
            "predictions_sha256": preds_sha,
            "package_sha256": package_sha,
            "package_path": str(self.package_path),
        }

    def verify_integrity(self) -> dict[str, Any]:
        """Recompute full 64-hex SHA-256 digests on protocol, predictions, sealed_utc & package."""
        pkg = self._load_package()
        actual_proto = hash_payload(pkg["protocol"], length=None)
        actual_preds = hash_payload(
            {"study_id": pkg["study_id"], "preds": pkg["predicted_hit_probabilities"]},
            length=None,
        )
        actual_pkg = hash_payload(
            {
                "protocol_sha256": actual_proto,
                "predictions_sha256": actual_preds,
                "sealed_utc": pkg["sealed_utc"],
                "snapshot_id": pkg["snapshot_id"],
            },
            length=None,
        )
        if actual_proto != pkg["protocol_sha256"]:
            raise StudyIntegrityError(
                f"Prospective study {pkg['study_id']!r} protocol failed SHA-256 verification "
                f"(expected {pkg['protocol_sha256']}, got {actual_proto})."
            )
        if actual_preds != pkg["predictions_sha256"]:
            raise StudyIntegrityError(
                f"Prospective study {pkg['study_id']!r} sealed predictions failed SHA-256 verification "
                f"(expected {pkg['predictions_sha256']}, got {actual_preds})."
            )
        if actual_pkg != pkg["package_sha256"]:
            raise StudyIntegrityError(
                f"Prospective study {pkg['study_id']!r} package/timestamp hash mismatch (possible backdating)."
            )
        return pkg

    def acknowledge_receipt(
        self,
        lab_id: str,
        receiver_name: str,
        expected_package_sha256: str,
    ) -> LabAcknowledgement:
        """Record collaborating laboratory receipt verifying exact sealed study SHA-256."""
        pkg = self.verify_integrity()
        if str(expected_package_sha256).strip() != str(pkg["package_sha256"]):
            raise ProtocolViolationError(
                f"Lab receipt SHA-256 mismatch for study {pkg['study_id']!r}: lab acknowledged "
                f"{expected_package_sha256!r} != sealed {pkg['package_sha256']!r}."
            )
        ack = LabAcknowledgement(
            lab_id=str(lab_id),
            receiver_name=str(receiver_name),
            acknowledged_sha256=str(expected_package_sha256),
        )
        self._append_event({"event_type": "acknowledgement", **ack.to_dict()})
        return ack

    def record_amendment(
        self,
        author: str,
        rationale: str,
        *,
        new_primary_endpoint: str | None = None,
    ) -> ProtocolDeviation:
        """Record an append-only protocol amendment; refuses silently changing the sealed primary endpoint."""
        pkg = self.verify_integrity()
        if (
            new_primary_endpoint is not None
            and new_primary_endpoint != pkg["protocol"]["primary_endpoint"]
        ):
            raise ProtocolViolationError(
                f"Cannot alter sealed primary_endpoint {pkg['protocol']['primary_endpoint']!r} to "
                f"{new_primary_endpoint!r} on registered study {pkg['study_id']!r}. "
                "Register a new study or treat the alternate endpoint as an exploratory secondary analysis."
            )
        dev = ProtocolDeviation(
            deviation_id=f"amend_{len(self._load_events()) + 1}",
            kind="amendment",
            design_id=None,
            detail=f"[{author}] {rationale}",
        )
        self._append_event({"event_type": "deviation", **dev.to_dict()})
        return dev

    def ingest_result(
        self,
        design_or_blinded_id: str,
        value: float,
        *,
        endpoint: str | None = None,
        round_id: int | None = None,
        unit: str = "nM",
        higher_is_better: bool = False,
        censoring: CensoringKind = "exact",
        outcome_status: OutcomeStatus | None = None,
        is_hit: bool | None = None,
        hit_threshold: float | None = None,
        condition: AssayCondition | None = None,
        lab_id: str = "",
        batch_id: str = "",
        replicate_id: str = "",
        replicate_kind: ReplicateKind = "primary",
        measurement_timestamp_utc: str | None = None,
        strict_timing: bool = True,
        notes: str = "",
    ) -> AssayMeasurement:
        """Ingest a blinded or unblinded result with study, round, endpoint & timestamp enforcement."""
        pkg = self.verify_integrity()
        proto = ProspectiveStudyProtocol.from_dict(pkg["protocol"])

        target_ep = endpoint or proto.primary_endpoint
        if target_ep != proto.primary_endpoint:
            raise ProtocolViolationError(
                f"Result endpoint {target_ep!r} does not match registered primary_endpoint "
                f"{proto.primary_endpoint!r} for study {proto.study_id!r}."
            )
        if round_id is not None and int(round_id) != proto.round_id:
            raise ProtocolViolationError(
                f"Result round_id={round_id} does not match registered study round_id={proto.round_id}."
            )

        # Resolve blinded ID -> design_id transparently
        blinded_used = ""
        if design_or_blinded_id in proto.blinded_id_map:
            did = proto.blinded_id_map[design_or_blinded_id]
            blinded_used = design_or_blinded_id
        else:
            did = design_or_blinded_id

        if did not in set(proto.candidate_ids):
            raise ProtocolViolationError(
                f"Candidate {design_or_blinded_id!r} (resolved={did!r}) is NOT in registered candidate "
                f"set for study {proto.study_id!r}."
            )

        ts = measurement_timestamp_utc or _utc_now()
        ts_dt = _parse_utc_aware(ts, field_name="measurement_timestamp_utc")
        sealed_dt = _parse_utc_aware(str(pkg["sealed_utc"]), field_name="sealed_utc")
        if ts_dt < sealed_dt:
            msg = (
                f"Outcome timestamp ({ts_dt.isoformat()}) for {did} predates study sealing "
                f"({sealed_dt.isoformat()})."
            )
            if strict_timing:
                raise ProtocolViolationError(f"Pre-registration outcome rejected: {msg}")
            self._append_event(
                {
                    "event_type": "deviation",
                    **ProtocolDeviation(
                        deviation_id=f"dev_time_{did}_{len(self._load_events()) + 1}",
                        kind="pre_registration_outcome_timestamp",
                        design_id=did,
                        detail=msg,
                    ).to_dict(),
                }
            )

        return self.ledger.record_assay(
            did,
            proto.primary_endpoint,
            value,
            round_id=proto.round_id,
            unit=unit,
            higher_is_better=higher_is_better,
            censoring=censoring,
            outcome_status=outcome_status,
            is_hit=is_hit,
            hit_threshold=hit_threshold,
            notes=notes,
            condition=condition,
            lab_id=lab_id,
            batch_id=batch_id,
            replicate_id=replicate_id,
            replicate_kind=replicate_kind,
            study_id=proto.study_id,
            blinded_id=blinded_used,
            timestamp_utc=ts,
        )

    def evaluate_study(
        self,
        *,
        comparator_hits: Sequence[bool] | None = None,
    ) -> ProspectiveStudyReport:
        """Evaluate sealed prospective predictions preserving EVERY selected candidate in denominators."""
        pkg = self.verify_integrity()
        proto = ProspectiveStudyProtocol.from_dict(pkg["protocol"])
        preds: dict[str, float] = {
            str(k): float(v) for k, v in pkg["predicted_hit_probabilities"].items()
        }
        events = self._load_events()
        acks = [e for e in events if e.get("event_type") == "acknowledgement"]
        deviations = [
            ProtocolDeviation(
                deviation_id=str(e["deviation_id"]),
                kind=e["kind"],
                design_id=e.get("design_id"),
                detail=str(e["detail"]),
                timestamp_utc=str(e.get("timestamp_utc", "")),
            )
            for e in events
            if e.get("event_type") == "deviation"
        ]

        # Collect matching measurements strictly belonging to this study + round + endpoint (after sealing!)
        sealed_dt = _parse_utc_aware(str(pkg["sealed_utc"]), field_name="sealed_utc")
        study_meas: dict[str, list[AssayMeasurement]] = {cid: [] for cid in proto.candidate_ids}
        n_prim = 0
        n_rep = 0
        for m in self.ledger.assays:
            if m.assay_name != proto.primary_endpoint:
                continue
            if m.design_id not in study_meas:
                continue
            if m.study_id != proto.study_id:
                continue
            if m.round_id != proto.round_id:
                continue
            m_dt = _parse_utc_aware(m.timestamp_utc, field_name="assay.timestamp_utc")
            if m_dt < sealed_dt:
                deviations.append(
                    ProtocolDeviation(
                        deviation_id=f"dev_eval_preseal_{m.design_id}",
                        kind="pre_registration_outcome_timestamp",
                        design_id=m.design_id,
                        detail=(
                            f"Excluded pre-seal ledger measurement ({m_dt.isoformat()} < {sealed_dt.isoformat()})."
                        ),
                    )
                )
                continue
            study_meas[m.design_id].append(m)
            if m.replicate_kind == "primary":
                n_prim += 1
            else:
                n_rep += 1

        n_selected = len(proto.candidate_ids)
        n_failed_expr = 0
        n_assay_failed = 0
        n_not_tested = 0
        n_ambig = 0
        n_valid = 0
        n_ndb = 0
        n_hits = 0

        y_true: list[float] = []
        y_prob: list[float] = []
        accounting: dict[str, dict[str, object]] = {}

        for cid in proto.candidate_ids:
            obs = study_meas[cid]
            if not obs:
                n_not_tested += 1
                accounting[cid] = {
                    "predicted_prob": round(preds[cid], 4),
                    "status": "not_tested",
                    "n_measurements": 0,
                    "is_hit": None,
                }
                continue

            # Enforce replicate_policy & refuse silent cross-condition pooling!
            conds = {m.condition_fingerprint for m in obs}
            if len(conds) > 1:
                raise ProtocolViolationError(
                    f"Candidate {cid!r} in study {proto.study_id!r} has outcomes across conflicting "
                    f"conditions {sorted(conds)}; evaluate one consistent condition per study."
                )

            if proto.replicate_policy == "primary_only":
                prim_obs = [m for m in obs if m.replicate_kind == "primary"]
                if not prim_obs:
                    n_not_tested += 1
                    deviations.append(
                        ProtocolDeviation(
                            deviation_id=f"dev_no_primary_{cid}",
                            kind="missing_candidate_outcome",
                            design_id=cid,
                            detail="replicate_policy='primary_only' but only non-primary repeat measurements found.",
                        )
                    )
                    accounting[cid] = {
                        "predicted_prob": round(preds[cid], 4),
                        "status": "not_tested",
                        "n_measurements": len(obs),
                        "is_hit": None,
                    }
                    continue
                chosen = prim_obs[0]
                agg_val = chosen.value
                ost = chosen.resolved_outcome_status
                hit = chosen.resolved_is_hit()
            else:
                # median_by_condition or mean_by_condition across replicates under the single study condition
                quant_obs = [m for m in obs if m.resolved_outcome_status == "quantitative"]
                if quant_obs:
                    vals = [m.value for m in quant_obs]
                    agg_val = (
                        float(np.median(vals))
                        if proto.replicate_policy == "median_by_condition"
                        else float(np.mean(vals))
                    )
                    ref_m = quant_obs[0]
                    ost = "quantitative"
                    if ref_m.hit_threshold is not None:
                        hit = (
                            bool(agg_val >= ref_m.hit_threshold)
                            if ref_m.higher_is_better
                            else bool(agg_val <= ref_m.hit_threshold)
                        )
                    else:
                        hits_q = [
                            m.resolved_is_hit()
                            for m in quant_obs
                            if m.resolved_is_hit() is not None
                        ]
                        hit = (sum(1 for h in hits_q if h) * 2 >= len(hits_q)) if hits_q else None
                    chosen = ref_m
                else:
                    chosen = obs[0]
                    agg_val = chosen.value
                    ost = chosen.resolved_outcome_status
                    hit = chosen.resolved_is_hit()

            if ost == "failed_expression":
                n_failed_expr += 1
                accounting[cid] = {
                    "predicted_prob": round(preds[cid], 4),
                    "status": "failed_expression",
                    "n_measurements": len(obs),
                    "is_hit": None,
                }
            elif ost == "assay_failed":
                n_assay_failed += 1
                accounting[cid] = {
                    "predicted_prob": round(preds[cid], 4),
                    "status": "assay_failed",
                    "n_measurements": len(obs),
                    "is_hit": None,
                }
            elif ost == "not_tested":
                n_not_tested += 1
                accounting[cid] = {
                    "predicted_prob": round(preds[cid], 4),
                    "status": "not_tested",
                    "n_measurements": len(obs),
                    "is_hit": None,
                }
            else:
                if ost == "no_detected_binding":
                    n_ndb += 1
                if hit is not None:
                    n_valid += 1
                    if hit:
                        n_hits += 1
                    y_true.append(1.0 if hit else 0.0)
                    y_prob.append(preds[cid])
                else:
                    n_ambig += 1
                accounting[cid] = {
                    "predicted_prob": round(preds[cid], 4),
                    "status": ost,
                    "value": agg_val,
                    "unit": chosen.unit,
                    "condition": chosen.condition_fingerprint,
                    "n_measurements": len(obs),
                    "is_hit": hit,
                }

        overall_yield = n_hits / float(n_selected) if n_selected > 0 else 0.0
        overall_ci = wilson_ci95(n_hits, n_selected)
        eval_rate: float | None = (n_hits / float(n_valid)) if n_valid > 0 else None
        eval_ci: tuple[float, float] | None = wilson_ci95(n_hits, n_valid) if n_valid > 0 else None

        brier: float | None = None
        mean_p: float | None = None
        auc_v: float | None = None
        if y_true:
            yt = np.asarray(y_true, dtype=np.float64)
            yp = np.asarray(y_prob, dtype=np.float64)
            brier = float(np.mean((yp - yt) ** 2))
            mean_p = float(np.mean(yp))
            if np.any(yt > 0.5) and np.any(yt <= 0.5):
                cert = certify(
                    None,
                    yp[yt > 0.5],
                    yp[yt <= 0.5],
                    descriptor_name=proto.study_id,
                    higher_is_better=True,
                    n_bootstrap=200,
                )
                auc_v = float(cert.auc)

        comp_rate: float | None = None
        lift: float | None = None
        if comparator_hits:
            comp_rate = float(np.mean([1.0 if h else 0.0 for h in comparator_hits]))
            lift = overall_yield - comp_rate

        prov = capture_provenance(
            input_sha256=pkg["package_sha256"],
            parameters={"study_id": proto.study_id, "n_selected": n_selected, "n_valid": n_valid},
            device="cpu",
        )
        return ProspectiveStudyReport(
            study_id=proto.study_id,
            round_id=proto.round_id,
            primary_endpoint=proto.primary_endpoint,
            protocol_sha256=str(pkg["protocol_sha256"]),
            predictions_sha256=str(pkg["predictions_sha256"]),
            integrity_verified=True,
            n_lab_acknowledgements=len(acks),
            n_selected=n_selected,
            n_failed_expression=n_failed_expr,
            n_assay_failed=n_assay_failed,
            n_not_tested=n_not_tested,
            n_ambiguous_or_uncalled=n_ambig,
            n_measured_valid=n_valid,
            n_no_detected_binding=n_ndb,
            n_hits=n_hits,
            overall_process_yield=overall_yield,
            overall_yield_ci95=overall_ci,
            assay_evaluable_hit_rate=eval_rate,
            assay_evaluable_ci95=eval_ci,
            brier_score=brier,
            mean_predicted_prob=mean_p,
            roc_auc=auc_v,
            comparator_hit_rate=comp_rate,
            lift_over_comparator=lift,
            n_primary_measurements=n_prim,
            n_repeat_measurements=n_rep,
            n_deviations=len(deviations),
            deviations=tuple(deviations),
            candidate_accounting=accounting,
            provenance=prov,
        )
