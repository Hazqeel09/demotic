"""Validated Condition- & Replicate-Preserving Experimental CSV Importer (`demotic.dbtl.imports`).

Allows university and wet-lab collaborators to import ordinary CSV/TSV assay spreadsheets into
``DBTLLedger`` without losing experimental meaning:
- Explicit column mapping with non-destructive preview (``preview_experimental_csv``) BEFORE commit.
- Automatic parsing of censoring limits (``>10000``, ``<0.1``) and structured non-binding /
  expression-failure outcomes (``NDB``, ``NB``, ``no binding``, ``failed expression``, ``assay failed``).
- Preserves typed ``AssayCondition`` (pH, temperature, ionic strength, buffer, construct) when
  recorded and keeps unrecorded conditions explicitly ``None`` (``"unknown"``) rather than silently
  substituting defaults.
- Preserves laboratory ID, batch ID, measurement date, technical/biological replicate IDs, and
  cryptographic SHA-256 fingerprint of the imported raw file.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_file
from demotic.core.system import AssayCondition
from demotic.dbtl.ledger import (
    AssayMeasurement,
    CensoringKind,
    DBTLLedger,
    OutcomeStatus,
    ReplicateKind,
)


@dataclass(frozen=True)
class ColumnMapping:
    """Explicit column mapping for an experimental CSV/TSV spreadsheet."""

    design_id_col: str = "design_id"
    value_col: str = "value"
    assay_name_col: str | None = "assay_name"
    unit_col: str | None = "unit"
    outcome_status_col: str | None = "outcome_status"
    ph_col: str | None = "ph"
    temperature_k_col: str | None = "temperature_k"
    ionic_strength_m_col: str | None = "ionic_strength_m"
    buffer_col: str | None = "buffer"
    construct_id_col: str | None = "construct_id"
    lab_id_col: str | None = "lab_id"
    batch_id_col: str | None = "batch_id"
    measurement_date_col: str | None = "measurement_date"
    replicate_id_col: str | None = "replicate_id"
    replicate_kind_col: str | None = "replicate_kind"
    study_id_col: str | None = "study_id"
    blinded_id_col: str | None = "blinded_id"
    notes_col: str | None = "notes"
    # Explicit fallback defaults (only applied when column absent; condition defaults NEVER silently fabricated!)
    default_assay_name: str = "spr_kd_nm"
    default_unit: str = "nM"
    default_higher_is_better: bool = False
    default_hit_threshold: float | None = None
    default_lab_id: str = ""
    default_batch_id: str = ""
    default_round_id: int = 0


@dataclass(frozen=True)
class ParsedAssayRow:
    """Single validated (or rejected) row from an experimental CSV preview."""

    row_index: int
    valid: bool
    design_id: str
    registered_in_ledger: bool
    condition_recorded: bool
    condition_fingerprint: str
    measurement: AssayMeasurement | None
    error: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "row_index": self.row_index,
            "valid": self.valid,
            "design_id": self.design_id,
            "registered_in_ledger": self.registered_in_ledger,
            "condition_recorded": self.condition_recorded,
            "condition_fingerprint": self.condition_fingerprint,
            "measurement": self.measurement.to_dict() if self.measurement is not None else None,
            "error": self.error,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ImportPreviewReport:
    """Dry-run validation preview of an experimental CSV file before committing to DBTLLedger."""

    source_path: str
    raw_file_sha256: str
    headers: tuple[str, ...]
    n_rows: int
    n_valid: int
    n_invalid: int
    n_unregistered_designs: int
    n_unknown_condition_rows: int
    distinct_conditions: tuple[str, ...]
    distinct_labs: tuple[str, ...]
    rows: tuple[ParsedAssayRow, ...]
    warnings: tuple[str, ...] = ()
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source_path": self.source_path,
            "raw_file_sha256": self.raw_file_sha256,
            "headers": list(self.headers),
            "n_rows": self.n_rows,
            "n_valid": self.n_valid,
            "n_invalid": self.n_invalid,
            "n_unregistered_designs": self.n_unregistered_designs,
            "n_unknown_condition_rows": self.n_unknown_condition_rows,
            "distinct_conditions": list(self.distinct_conditions),
            "distinct_labs": list(self.distinct_labs),
            "warnings": list(self.warnings),
            "rows": [r.to_dict() for r in self.rows],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class ImportCommitReport:
    """Audit summary returned after committing validated experimental rows into DBTLLedger."""

    source_path: str
    raw_file_sha256: str
    n_committed: int
    n_skipped_invalid: int
    n_skipped_unregistered: int
    distinct_conditions: tuple[str, ...]
    distinct_labs: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    committed_measurements: tuple[AssayMeasurement, ...] = field(default_factory=tuple)
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source_path": self.source_path,
            "raw_file_sha256": self.raw_file_sha256,
            "n_committed": self.n_committed,
            "n_skipped_invalid": self.n_skipped_invalid,
            "n_skipped_unregistered": self.n_skipped_unregistered,
            "distinct_conditions": list(self.distinct_conditions),
            "distinct_labs": list(self.distinct_labs),
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _parse_value_and_status(
    raw_val: str,
    raw_status: str,
) -> tuple[float, CensoringKind, OutcomeStatus]:
    """Parse numeric values, censoring bounds ('>10000', '<0.1'), and explicit failure statuses."""
    s = raw_val.strip()
    st = raw_status.strip().lower().replace(" ", "_").replace("-", "_")
    low = s.lower().replace(" ", "_").replace("-", "_")

    status_aliases: dict[str, OutcomeStatus] = {
        "ndb": "no_detected_binding",
        "nb": "no_detected_binding",
        "no_binding": "no_detected_binding",
        "no_detected_binding": "no_detected_binding",
        "no_expression": "failed_expression",
        "failed_expression": "failed_expression",
        "not_expressed": "failed_expression",
        "assay_failed": "assay_failed",
        "qc_failed": "assay_failed",
        "not_tested": "not_tested",
        "untested": "not_tested",
    }

    explicit_status: OutcomeStatus | None = status_aliases.get(st) or status_aliases.get(low)
    if st and st not in status_aliases and st not in ("quantitative", "censored", "exact"):
        raise ValueError(
            f"Unrecognized outcome_status {raw_status!r}; expected quantitative, censored, "
            "no_detected_binding, failed_expression, assay_failed, or not_tested."
        )
    if explicit_status in ("no_detected_binding", "failed_expression", "assay_failed", "not_tested"):
        # Parse numeric limit if provided alongside status (e.g. max concentration tested), else 0.0
        val_num = 0.0
        cens: CensoringKind = "exact"
        cleaned = s.lstrip("><= ").strip()
        if cleaned:
            try:
                parsed = float(cleaned)
                if math.isfinite(parsed):
                    val_num = parsed
                    if s.startswith(">"):
                        cens = "right_censored"
                    elif s.startswith("<"):
                        cens = "left_censored"
            except ValueError:
                pass
        return val_num, cens, explicit_status

    if not s:
        raise ValueError("Missing numeric assay value and no failure outcome_status provided.")

    censoring: CensoringKind = "exact"
    num_str = s
    if s.startswith(">="):
        censoring = "right_censored"
        num_str = s[2:].strip()
    elif s.startswith(">"):
        censoring = "right_censored"
        num_str = s[1:].strip()
    elif s.startswith("<="):
        censoring = "left_censored"
        num_str = s[2:].strip()
    elif s.startswith("<"):
        censoring = "left_censored"
        num_str = s[1:].strip()

    val = float(num_str)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite assay value {raw_val!r}.")
    outcome: OutcomeStatus = "censored" if censoring != "exact" else "quantitative"
    return val, censoring, outcome


def _get_col(row: dict[str, str], col: str | None) -> str:
    if col is None:
        return ""
    return (row.get(col) or "").strip()


def preview_experimental_csv(
    csv_path: str | Path,
    *,
    ledger: DBTLLedger | None = None,
    mapping: ColumnMapping | None = None,
    delimiter: str | None = None,
) -> ImportPreviewReport:
    """Validate and preview an experimental CSV/TSV file without mutating the ledger."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Experimental CSV file not found: {p}")
    mp = mapping or ColumnMapping()
    raw_sha = hash_file(p, length=None)
    registered_ids = set(ledger.designs.keys()) if ledger is not None else set()
    delim = delimiter if delimiter is not None else ("\t" if p.suffix.lower() in (".tsv", ".tab") else ",")

    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        headers = tuple(reader.fieldnames or ())
        if mp.design_id_col not in headers:
            raise ValueError(
                f"Required design_id column {mp.design_id_col!r} not found in CSV headers {headers}."
            )
        if mp.value_col not in headers:
            raise ValueError(
                f"Required value column {mp.value_col!r} not found in CSV headers {headers}."
            )

        parsed_rows: list[ParsedAssayRow] = []
        distinct_conds: set[str] = set()
        distinct_labs: set[str] = set()
        n_unknown_cond = 0

        for idx, row in enumerate(reader, start=1):
            # Skip completely blank trailing lines cleanly
            if not any((v or "").strip() for v in row.values()):
                continue
            did = _get_col(row, mp.design_id_col)
            row_warns: list[str] = []
            if not did:
                parsed_rows.append(
                    ParsedAssayRow(
                        row_index=idx,
                        valid=False,
                        design_id="",
                        registered_in_ledger=False,
                        condition_recorded=False,
                        condition_fingerprint="unknown",
                        measurement=None,
                        error="Empty design_id.",
                    )
                )
                continue

            is_reg = (did in registered_ids) if ledger is not None else True
            if ledger is not None and not is_reg:
                row_warns.append(f"Design {did!r} is not yet registered in DBTLLedger.")

            raw_val = _get_col(row, mp.value_col)
            raw_status = _get_col(row, mp.outcome_status_col)
            try:
                val, cens, ostatus = _parse_value_and_status(raw_val, raw_status)
            except ValueError as exc:
                parsed_rows.append(
                    ParsedAssayRow(
                        row_index=idx,
                        valid=False,
                        design_id=did,
                        registered_in_ledger=is_reg,
                        condition_recorded=False,
                        condition_fingerprint="unknown",
                        measurement=None,
                        error=str(exc),
                        warnings=tuple(row_warns),
                    )
                )
                continue

            # Build typed AssayCondition ONLY if at least one condition field is actually recorded!
            # Unrecorded conditions MUST remain explicitly None ('unknown'), never silently defaulted.
            ph_s = _get_col(row, mp.ph_col)
            temp_s = _get_col(row, mp.temperature_k_col)
            ion_s = _get_col(row, mp.ionic_strength_m_col)
            buf_s = _get_col(row, mp.buffer_col)
            cons_s = _get_col(row, mp.construct_id_col)
            has_cond = any(bool(x) for x in (ph_s, temp_s, ion_s, buf_s))

            cond_obj: AssayCondition | None = None
            if has_cond:
                missing_cond_fields: list[str] = []
                try:
                    ph_v = float(ph_s) if ph_s else 7.4
                    if not math.isfinite(ph_v):
                        raise ValueError(f"Non-finite pH {ph_s!r}")
                    if not ph_s:
                        missing_cond_fields.append("ph")
                    temp_v = float(temp_s) if temp_s else 298.15
                    if not math.isfinite(temp_v):
                        raise ValueError(f"Non-finite temperature_k {temp_s!r}")
                    if not temp_s:
                        missing_cond_fields.append("temperature_k")
                    ion_v = float(ion_s) if ion_s else 0.15
                    if not math.isfinite(ion_v):
                        raise ValueError(f"Non-finite ionic_strength_m {ion_s!r}")
                    if not ion_s:
                        missing_cond_fields.append("ionic_strength_m")
                except ValueError as exc:
                    parsed_rows.append(
                        ParsedAssayRow(
                            row_index=idx,
                            valid=False,
                            design_id=did,
                            registered_in_ledger=is_reg,
                            condition_recorded=False,
                            condition_fingerprint="unknown",
                            measurement=None,
                            error=f"Invalid numeric condition value: {exc}",
                            warnings=tuple(row_warns),
                        )
                    )
                    continue
                if not buf_s:
                    missing_cond_fields.append("buffer")
                cond_obj = AssayCondition(
                    ph=ph_v,
                    temperature_k=temp_v,
                    ionic_strength_m=ion_v,
                    buffer=buf_s or "unknown",
                    construct_id=cons_s or "unknown",
                    extra={"unrecorded_condition_fields": missing_cond_fields} if missing_cond_fields else {},
                )
                if missing_cond_fields:
                    row_warns.append(f"Partial condition recorded; unrecorded fields: {missing_cond_fields}.")
            else:
                n_unknown_cond += 1
                row_warns.append("Experimental condition not recorded in CSV (kept explicitly as 'unknown').")

            assay_name = _get_col(row, mp.assay_name_col) or mp.default_assay_name
            unit = _get_col(row, mp.unit_col) or mp.default_unit
            lab_id = _get_col(row, mp.lab_id_col) or mp.default_lab_id
            batch_id = _get_col(row, mp.batch_id_col) or mp.default_batch_id
            m_date = _get_col(row, mp.measurement_date_col)
            rep_id = _get_col(row, mp.replicate_id_col)
            rep_kind_raw = _get_col(row, mp.replicate_kind_col).lower().replace(" ", "_").replace("-", "_")
            if not rep_kind_raw:
                rep_kind: ReplicateKind = "primary"
            elif rep_kind_raw == "primary":
                rep_kind = "primary"
            elif rep_kind_raw == "technical_replicate":
                rep_kind = "technical_replicate"
            elif rep_kind_raw == "biological_replicate":
                rep_kind = "biological_replicate"
            elif rep_kind_raw == "repeat_confirmation":
                rep_kind = "repeat_confirmation"
            else:
                parsed_rows.append(
                    ParsedAssayRow(
                        row_index=idx,
                        valid=False,
                        design_id=did,
                        registered_in_ledger=is_reg,
                        condition_recorded=has_cond,
                        condition_fingerprint="unknown",
                        measurement=None,
                        error=(
                            f"Unrecognized replicate_kind {rep_kind_raw!r}; expected primary, "
                            "technical_replicate, biological_replicate, or repeat_confirmation."
                        ),
                        warnings=tuple(row_warns),
                    )
                )
                continue
            study_id = _get_col(row, mp.study_id_col)
            blinded_id = _get_col(row, mp.blinded_id_col)
            notes = _get_col(row, mp.notes_col)

            meas = AssayMeasurement(
                design_id=did,
                round_id=mp.default_round_id,
                assay_name=assay_name,
                value=val,
                unit=unit,
                higher_is_better=mp.default_higher_is_better,
                censoring=cens,
                outcome_status=ostatus,
                hit_threshold=mp.default_hit_threshold,
                notes=notes,
                condition=cond_obj,
                lab_id=lab_id,
                batch_id=batch_id,
                measurement_date=m_date,
                replicate_id=rep_id,
                replicate_kind=rep_kind,
                construct_id=cons_s,
                study_id=study_id,
                blinded_id=blinded_id,
                raw_file_path=str(p),
                raw_file_sha256=raw_sha,
            )
            distinct_conds.add(meas.condition_fingerprint)
            distinct_labs.add(lab_id or "unknown_lab")
            parsed_rows.append(
                ParsedAssayRow(
                    row_index=idx,
                    valid=True,
                    design_id=did,
                    registered_in_ledger=is_reg,
                    condition_recorded=has_cond,
                    condition_fingerprint=meas.condition_fingerprint,
                    measurement=meas,
                    warnings=tuple(row_warns),
                )
            )

    n_valid = sum(1 for r in parsed_rows if r.valid)
    n_invalid = len(parsed_rows) - n_valid
    n_unreg = sum(1 for r in parsed_rows if r.valid and not r.registered_in_ledger)
    top_warns: list[str] = []
    if len(distinct_conds) > 1:
        top_warns.append(
            f"Multiple distinct conditions detected ({sorted(distinct_conds)}): rows will be preserved "
            "separately and NOT silently pooled."
        )
    if n_unknown_cond > 0:
        top_warns.append(
            f"{n_unknown_cond} row(s) have no experimental condition recorded and are preserved as 'unknown'."
        )
    if n_unreg > 0:
        top_warns.append(f"{n_unreg} valid row(s) reference design_id(s) not yet registered in DBTLLedger.")

    prov = capture_provenance(
        input_sha256=raw_sha,
        parameters={"source_path": str(p), "n_rows": len(parsed_rows), "n_valid": n_valid},
    )
    return ImportPreviewReport(
        source_path=str(p),
        raw_file_sha256=raw_sha,
        headers=headers,
        n_rows=len(parsed_rows),
        n_valid=n_valid,
        n_invalid=n_invalid,
        n_unregistered_designs=n_unreg,
        n_unknown_condition_rows=n_unknown_cond,
        distinct_conditions=tuple(sorted(distinct_conds)),
        distinct_labs=tuple(sorted(distinct_labs)),
        rows=tuple(parsed_rows),
        warnings=tuple(top_warns),
        provenance=prov,
    )


def import_experimental_csv(
    csv_path: str | Path,
    ledger: DBTLLedger,
    *,
    mapping: ColumnMapping | None = None,
    delimiter: str | None = None,
    require_registered_designs: bool = False,
    allow_invalid_rows: bool = False,
) -> ImportCommitReport:
    """Validate and commit an experimental CSV file into ``DBTLLedger`` preserving conditions & replicates."""
    preview = preview_experimental_csv(csv_path, ledger=ledger, mapping=mapping, delimiter=delimiter)
    if preview.n_invalid > 0 and not allow_invalid_rows:
        errs = [f"row {r.row_index}: {r.error}" for r in preview.rows if not r.valid][:5]
        raise ValueError(
            f"Refused to import {csv_path}: {preview.n_invalid} invalid row(s) ({errs}). "
            "Fix CSV or pass allow_invalid_rows=True."
        )

    committed: list[AssayMeasurement] = []
    skipped_unreg = 0
    for r in preview.rows:
        if not r.valid or r.measurement is None:
            continue
        if require_registered_designs and not r.registered_in_ledger:
            skipped_unreg += 1
            continue
        m = r.measurement
        rec = ledger.record_assay(
            m.design_id,
            m.assay_name,
            m.value,
            round_id=m.round_id,
            unit=m.unit,
            higher_is_better=m.higher_is_better,
            censoring=m.censoring,
            outcome_status=m.resolved_outcome_status,
            is_hit=m.is_hit,
            hit_threshold=m.hit_threshold,
            notes=m.notes,
            condition=m.condition,
            lab_id=m.lab_id,
            batch_id=m.batch_id,
            measurement_date=m.measurement_date,
            replicate_id=m.replicate_id,
            replicate_kind=m.replicate_kind,
            construct_id=m.construct_id,
            study_id=m.study_id,
            blinded_id=m.blinded_id,
            raw_file_path=m.raw_file_path,
            raw_file_sha256=m.raw_file_sha256,
            timestamp_utc=m.timestamp_utc,
        )
        committed.append(rec)

    return ImportCommitReport(
        source_path=preview.source_path,
        raw_file_sha256=preview.raw_file_sha256,
        n_committed=len(committed),
        n_skipped_invalid=preview.n_invalid,
        n_skipped_unregistered=skipped_unreg,
        distinct_conditions=preview.distinct_conditions,
        distinct_labs=preview.distinct_labs,
        warnings=preview.warnings,
        committed_measurements=tuple(committed),
        provenance=preview.provenance,
    )
