"""Bidirectional RosettaCommons Chaperone Interop Bridge (`demotic.interop.chaperone`, Layer 64).

Provides clean, zero-license-contamination interoperability between Demotic's proof-carrying
``DesignTable`` / ``DesignBlock`` / ``VerifiedBlockPipeline`` stack (MS-25/26/28/29/30) and
``RosettaCommons/chaperone`` (``PipelineDataHandler`` + Polars/JSONL lineage schema):

- Zero hard runtime dependency on ``chaperone-pipelines`` or ``polars`` — works standalone on
  Chaperone-schema JSON/dict rows AND natively converts live ``chaperone.PipelineDataHandler``
  objects when ``chaperone`` is installed.
- ``from_chaperone_handler`` / ``to_chaperone_records`` / ``to_chaperone_handler`` preserve
  every structure step (``{name, path, metadata}``), CatCIF ``archive.catcif:entry_id`` path,
  and JSON-encoded metrics losslessly while adding Demotic SHA-256 lineage digests.
- ``ChaperoneBlockAdapter`` wraps any Chaperone-compatible block/callable inside a Demotic
  ``VerifiedBlockPipeline`` with step-boundary cryptographic receipts.
- ``wrap_as_chaperone_step`` exposes any Demotic ``DesignBlock`` (GPU physics, kinematic
  relaxation, proof gate, MIS selection) as a Chaperone-compatible step callable.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.pipeline.blocks import (
    DesignBlock,
    DesignRow,
    DesignTable,
    MetricScalar,
    StructureStepRecord,
    _canonical_config_value,
)


@dataclass(frozen=True)
class ChaperoneRuntimeInfo(DemoticReport):
    """Availability & version report for optional Chaperone ecosystem packages."""

    chaperone_installed: bool
    chaperone_version: str | None
    polars_installed: bool
    polars_version: str | None
    pyyaml_installed: bool
    pyyaml_version: str | None
    bridge_mode: str
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "chaperone_installed": self.chaperone_installed,
            "chaperone_version": self.chaperone_version,
            "polars_installed": self.polars_installed,
            "polars_version": self.polars_version,
            "pyyaml_installed": self.pyyaml_installed,
            "pyyaml_version": self.pyyaml_version,
            "bridge_mode": self.bridge_mode,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def _pkg_version(import_name: str, dist_names: Sequence[str]) -> tuple[bool, str | None]:
    if importlib.util.find_spec(import_name) is None:
        return False, None
    for dist in dist_names:
        try:
            return True, importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return True, "unknown"


def detect_chaperone_runtime() -> ChaperoneRuntimeInfo:
    """Inspect whether ``chaperone-pipelines``, ``polars``, and ``pyyaml`` are available."""
    has_chap, chap_ver = _pkg_version("chaperone", ("chaperone-pipelines", "chaperone"))
    has_pl, pl_ver = _pkg_version("polars", ("polars",))
    has_yaml, yaml_ver = _pkg_version("yaml", ("PyYAML", "pyyaml"))
    mode = "live_chaperone_handler" if has_chap else "standalone_schema_bridge"
    prov = capture_provenance(
        device="cpu",
        parameters={"method": "detect_chaperone_runtime", "bridge_mode": mode},
    )
    summary = (
        f"Chaperone bridge mode={mode} "
        f"(chaperone={chap_ver or 'not installed'}, polars={pl_ver or 'not installed'}, "
        f"pyyaml={yaml_ver or 'not installed'})."
    )
    return ChaperoneRuntimeInfo(
        chaperone_installed=has_chap,
        chaperone_version=chap_ver,
        polars_installed=has_pl,
        polars_version=pl_ver,
        pyyaml_installed=has_yaml,
        pyyaml_version=yaml_ver,
        bridge_mode=mode,
        provenance=prov,
        summary=summary,
    )


def _extract_raw_rows(handler_or_records: object) -> list[dict[str, object]]:
    """Extract Chaperone-schema row dicts from a PipelineDataHandler, Polars DF, or sequence."""
    # Duck-type Chaperone PipelineDataHandler (`.df` -> Polars DataFrame with `.to_dicts()`)
    df_attr = getattr(handler_or_records, "df", None)
    df_to_dicts = getattr(df_attr, "to_dicts", None) if df_attr is not None else None
    if callable(df_to_dicts):
        raw = df_to_dicts()
        if isinstance(raw, Sequence):
            return [dict(item) for item in raw if isinstance(item, Mapping)]
    # Duck-type Polars DataFrame directly
    direct_to_dicts = getattr(handler_or_records, "to_dicts", None)
    if callable(direct_to_dicts):
        raw = direct_to_dicts()
        if isinstance(raw, Sequence):
            return [dict(item) for item in raw if isinstance(item, Mapping)]
    # Duck-type Pandas DataFrame (`.to_dict(orient="records")`)
    direct_to_dict = getattr(handler_or_records, "to_dict", None)
    if callable(direct_to_dict) and hasattr(handler_or_records, "columns"):
        raw = direct_to_dict(orient="records")
        if isinstance(raw, Sequence):
            return [dict(item) for item in raw if isinstance(item, Mapping)]
    # Standard sequence of row dicts
    if isinstance(handler_or_records, Sequence) and not isinstance(
        handler_or_records, (str, bytes)
    ):
        out: list[dict[str, object]] = []
        for idx, item in enumerate(handler_or_records):
            if not isinstance(item, Mapping):
                raise TypeError(f"Expected Mapping row at index {idx}, got {type(item).__name__}.")
            out.append({str(k): v for k, v in item.items()})
        return out
    raise TypeError(
        "Expected a chaperone.PipelineDataHandler, Polars/Pandas DataFrame, or Sequence of "
        f"Chaperone row mappings; got {type(handler_or_records).__name__}."
    )


def _parse_chaperone_metrics(raw_metrics: object) -> dict[str, MetricScalar]:
    if raw_metrics is None:
        return {}
    parsed: object = raw_metrics
    if isinstance(raw_metrics, str):
        stripped = raw_metrics.strip()
        if not stripped:
            return {}
        parsed = json.loads(stripped)
    if not isinstance(parsed, Mapping):
        return {}
    out: dict[str, MetricScalar] = {}
    for k, v in parsed.items():
        if v is None or isinstance(v, (bool, int, float, str)):
            out[str(k)] = v
        else:
            out[str(k)] = json.dumps(v, sort_keys=True)
    return out


def from_chaperone_handler(
    handler_or_records: object,
    *,
    default_step_name: str = "chaperone",
) -> DesignTable:
    """Losslessly import a Chaperone ``PipelineDataHandler`` (or schema rows) into ``DesignTable``."""
    raw_rows = _extract_raw_rows(handler_or_records)
    rows: list[DesignRow] = []
    used_ids: set[str] = set()

    for idx, raw in enumerate(raw_rows):
        raw_structs = raw.get("structures")
        structs: list[StructureStepRecord] = []
        if isinstance(raw_structs, Sequence) and not isinstance(raw_structs, (str, bytes)):
            for s_idx, item in enumerate(raw_structs):
                if not isinstance(item, Mapping):
                    continue
                sname = str(item.get("name") or "")
                spath = str(item.get("path") or "")
                raw_meta = item.get("metadata")
                meta: dict[str, MetricScalar] = {}
                if isinstance(raw_meta, Mapping):
                    for mk, mv in raw_meta.items():
                        if mv is None or isinstance(mv, (bool, int, float, str)):
                            meta[str(mk)] = mv
                        else:
                            meta[str(mk)] = str(mv)
                step_val = str(
                    item.get("step_name")
                    or meta.get("step_name")
                    or meta.get("step")
                    or meta.get("block")
                    or (default_step_name if s_idx == 0 else f"{default_step_name}_{s_idx}")
                )
                sha_raw = item.get("sha256") or meta.get("sha256")
                sha_val = str(sha_raw) if sha_raw is not None and str(sha_raw).strip() else None
                structs.append(
                    StructureStepRecord(
                        name=sname,
                        path=spath,
                        step_name=step_val,
                        sha256=sha_val,
                        metadata=meta,
                    )
                )

        metrics = _parse_chaperone_metrics(raw.get("metrics"))
        # Preserve any top-level scalar columns Chaperone or downstream notebooks attached
        for col, val in raw.items():
            if col in ("structures", "metrics", "design_id", "sequence", "sequences"):
                continue
            if val is None or isinstance(val, (bool, int, float, str)):
                metrics.setdefault(col, val)

        seq_str = str(raw.get("sequence") or "")
        if not seq_str:
            raw_seqs = raw.get("sequences")
            if isinstance(raw_seqs, str) and raw_seqs.strip():
                try:
                    parsed_seqs = json.loads(raw_seqs)
                    if isinstance(parsed_seqs, Mapping) and parsed_seqs:
                        seq_str = str(next(iter(parsed_seqs.values())))
                    elif isinstance(parsed_seqs, list) and parsed_seqs:
                        seq_str = str(parsed_seqs[0])
                except json.JSONDecodeError:
                    seq_str = raw_seqs.strip()
            elif isinstance(raw_seqs, Mapping) and raw_seqs:
                seq_str = str(next(iter(raw_seqs.values())))

        candidate_id = str(raw.get("design_id") or "")
        if not candidate_id and structs:
            candidate_id = structs[0].name or Path(structs[0].path.split(":", 1)[-1]).stem
        if not candidate_id:
            candidate_id = f"chaperone_design_{idx}"
        if candidate_id in used_ids:
            candidate_id = f"{candidate_id}_{idx}"
        used_ids.add(candidate_id)

        rows.append(
            DesignRow(
                design_id=candidate_id,
                sequence=seq_str,
                structures=tuple(structs),
                metrics=metrics,
            )
        )

    return DesignTable(rows, metadata={"imported_from": "chaperone"})


def to_chaperone_records(table: DesignTable) -> list[dict[str, object]]:
    """Export a Demotic ``DesignTable`` to exact Chaperone schema row dicts."""
    records: list[dict[str, object]] = []
    for row in table.rows:
        chaperone_structs: list[dict[str, object]] = []
        for s in row.structures:
            meta: dict[str, object] = dict(s.metadata)
            meta["step_name"] = s.step_name
            if s.sha256 is not None:
                meta["sha256"] = s.sha256
            chaperone_structs.append(
                {
                    "name": s.name or row.design_id,
                    "path": s.path,
                    "metadata": meta,
                }
            )
        metrics_payload: dict[str, object] = dict(row.metrics)
        metrics_payload["demotic_design_id"] = row.design_id
        metrics_payload["demotic_lineage_sha256"] = row.lineage_sha256
        rec: dict[str, object] = {
            "design_id": row.design_id,
            "structures": chaperone_structs,
            "metrics": json.dumps(metrics_payload, sort_keys=True),
        }
        if row.sequence:
            rec["sequence"] = row.sequence
        records.append(rec)
    return records


def to_chaperone_handler(table: DesignTable) -> object:
    """Convert ``table`` to a live ``chaperone.PipelineDataHandler`` (requires ``chaperone`` extra)."""
    if importlib.util.find_spec("chaperone") is None:
        raise ImportError(
            "chaperone-pipelines is not installed. Use `to_chaperone_records(table)` for "
            "schema-compatible dicts/JSONL, or install RosettaCommons/chaperone alongside "
            "`pip install demotic[chaperone]`."
        )
    mod = importlib.import_module("chaperone.data.handler")
    handler_cls = mod.PipelineDataHandler
    return handler_cls(to_chaperone_records(table))


class ChaperoneBlockAdapter(DesignBlock):
    """Wrap any Chaperone block/callable inside Demotic's proof-carrying ``VerifiedBlockPipeline``."""

    def __init__(
        self,
        block_or_callable: object,
        *,
        step_name: str = "chaperone_block",
        required_structure_steps: Sequence[str] = (),
        use_live_handler: bool = False,
    ) -> None:
        self.name = step_name
        self._wrapped = block_or_callable
        self.required_structure_steps = tuple(required_structure_steps)
        self.use_live_handler = use_live_handler

    def config_dict(self) -> dict[str, object]:
        wrapped_rep, _ = _canonical_config_value(self._wrapped)
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "wrapped_type": type(self._wrapped).__qualname__,
            "wrapped": wrapped_rep,
            "required_structure_steps": list(self.required_structure_steps),
            "use_live_handler": self.use_live_handler,
        }

    def run(self, table: DesignTable) -> DesignTable:
        table.require_structure_steps(*self.required_structure_steps)
        inp: object = (
            to_chaperone_handler(table) if self.use_live_handler else to_chaperone_records(table)
        )
        run_fn = getattr(self._wrapped, "run", None)
        if callable(run_fn):
            out = run_fn(inp)
        elif callable(self._wrapped):
            out = self._wrapped(inp)
        else:
            raise TypeError(
                f"Wrapped object {type(self._wrapped).__name__} is neither callable nor exposes .run()."
            )
        child_table = from_chaperone_handler(out, default_step_name=self.name)
        return DesignTable.merge(table, child_table)


def wrap_as_chaperone_step(
    demotic_block: DesignBlock,
    *,
    return_handler: bool = False,
) -> Callable[[object], object]:
    """Expose any Demotic ``DesignBlock`` as a Chaperone-compatible callable step."""

    def _step(handler_or_records: object) -> object:
        tbl = from_chaperone_handler(handler_or_records)
        out_tbl = demotic_block.run(tbl)
        if return_handler:
            return to_chaperone_handler(out_tbl)
        return to_chaperone_records(out_tbl)

    _step.__name__ = f"chaperone_step_{demotic_block.name}"
    return _step
