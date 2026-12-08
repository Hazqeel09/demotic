"""MS-25: Proof-Carrying Declarative Design Blocks & Lineage Table (`demotic.pipeline.blocks`, Layer 63).

Unifies RosettaCommons Chaperone's composable design-table lineage model with Demotic's
cryptographic sealing, CatCIF archives (MS-26), batched ``tmol 1.0`` GPU physics (MS-27),
and ``FoldForest``/``MoveMap`` kinematic relaxation (MS-21).

Key guarantees beyond vanilla pipeline frameworks:
- **Hard step-provenance guards**: every ``DesignBlock`` declares ``required_structure_steps``
  and refuses to run on rows missing upstream verification (e.g. mixing raw generator outputs
  with physics/oracle-verified structures fails loud with ``ValueError``).
- **Content-addressed step caching**: deterministic cache key over
  ``(block_name, block_config_sha256, input_table_sha256)``.
- **Tamper-evident boundary receipts**: every step hashes input & output tables and can
  cryptographically sign the pipeline receipt via RFC 8032 Ed25519 DSSE or HMAC-SHA256.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from demotic.core.catcif import CatCIFArchive, write_catcif_archive
from demotic.core.crypto import (
    build_in_toto_statement,
    canonical_json_bytes,
    compute_hmac_sha256,
    sign_dsse_envelope,
)
from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_text

MetricScalar = float | int | str | bool | None

PIPELINE_RECEIPT_DOMAIN = "demotic.pipeline.blocks.v1"


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StructureStepRecord:
    """One immutable structure artifact in a design's lineage (Chaperone-compatible schema)."""

    name: str
    path: str
    step_name: str = "input"
    sha256: str | None = None
    metadata: dict[str, MetricScalar] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        meta: dict[str, object] = dict(self.metadata)
        meta.setdefault("step_name", self.step_name)
        if self.sha256 is not None:
            meta.setdefault("sha256", self.sha256)
        return {
            "name": self.name,
            "path": self.path,
            "step_name": self.step_name,
            "sha256": self.sha256,
            "metadata": meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> StructureStepRecord:
        raw_meta = data.get("metadata")
        meta: dict[str, MetricScalar] = {}
        if isinstance(raw_meta, Mapping):
            for k, v in raw_meta.items():
                if v is None or isinstance(v, (bool, int, float, str)):
                    meta[str(k)] = v
                else:
                    meta[str(k)] = str(v)
        step = str(data.get("step_name") or meta.get("step_name") or "input")
        raw_sha = data.get("sha256") or meta.get("sha256")
        sha_val = str(raw_sha) if raw_sha is not None and str(raw_sha).strip() else None
        return cls(
            name=str(data.get("name") or ""),
            path=str(data.get("path") or ""),
            step_name=step,
            sha256=sha_val,
            metadata=meta,
        )


def _compute_row_lineage_sha256(
    design_id: str,
    sequence: str,
    structures: Sequence[StructureStepRecord],
    metrics: Mapping[str, MetricScalar],
) -> str:
    payload = {
        "design_id": design_id,
        "sequence": sequence,
        "structures": [s.to_dict() for s in structures],
        "metrics": dict(metrics),
    }
    return _sha256_text(_canonical_json(payload))


@dataclass(frozen=True)
class DesignRow:
    """Immutable row representing one candidate design's full structure & metric lineage."""

    design_id: str
    sequence: str = ""
    structures: tuple[StructureStepRecord, ...] = ()
    metrics: dict[str, MetricScalar] = field(default_factory=dict)
    lineage_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.design_id.strip():
            raise ValueError("DesignRow.design_id must be non-empty.")
        if not self.lineage_sha256:
            digest = _compute_row_lineage_sha256(
                self.design_id, self.sequence, self.structures, self.metrics
            )
            object.__setattr__(self, "lineage_sha256", digest)

    @property
    def latest_structure(self) -> StructureStepRecord | None:
        return self.structures[-1] if self.structures else None

    @property
    def latest_path(self) -> str | None:
        return self.structures[-1].path if self.structures else None

    @property
    def step_names(self) -> tuple[str, ...]:
        return tuple(s.step_name for s in self.structures)

    def has_step(self, step_name: str) -> bool:
        return any(s.step_name == step_name for s in self.structures)

    def with_update(
        self,
        *,
        sequence: str | None = None,
        append_structure: StructureStepRecord | None = None,
        add_metrics: Mapping[str, MetricScalar] | None = None,
    ) -> DesignRow:
        new_seq = self.sequence if sequence is None else sequence
        new_structs = (
            (*self.structures, append_structure)
            if append_structure is not None
            else self.structures
        )
        new_metrics = dict(self.metrics)
        if add_metrics:
            new_metrics.update(add_metrics)
        return DesignRow(
            design_id=self.design_id,
            sequence=new_seq,
            structures=new_structs,
            metrics=new_metrics,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "design_id": self.design_id,
            "sequence": self.sequence,
            "structures": [s.to_dict() for s in self.structures],
            "metrics": dict(self.metrics),
            "lineage_sha256": self.lineage_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> DesignRow:
        raw_structs = data.get("structures")
        structs: list[StructureStepRecord] = []
        if isinstance(raw_structs, Sequence) and not isinstance(raw_structs, (str, bytes)):
            for item in raw_structs:
                if isinstance(item, Mapping):
                    structs.append(StructureStepRecord.from_dict(item))
        raw_metrics = data.get("metrics")
        if isinstance(raw_metrics, str) and raw_metrics.strip():
            parsed = json.loads(raw_metrics)
            raw_metrics = parsed if isinstance(parsed, Mapping) else {}
        metrics: dict[str, MetricScalar] = {}
        if isinstance(raw_metrics, Mapping):
            for k, v in raw_metrics.items():
                if v is None or isinstance(v, (bool, int, float, str)):
                    metrics[str(k)] = v
                else:
                    metrics[str(k)] = str(v)
        design_id = str(data.get("design_id") or "")
        if not design_id and structs:
            design_id = structs[0].name or Path(structs[0].path).stem
        return cls(
            design_id=design_id,
            sequence=str(data.get("sequence") or ""),
            structures=tuple(structs),
            metrics=metrics,
        )


class DesignTable:
    """Immutable, lineage-hashed, Chaperone-compatible table of candidate designs."""

    def __init__(
        self,
        rows: Sequence[DesignRow] = (),
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        seen: set[str] = set()
        deduped: list[DesignRow] = []
        for r in rows:
            if r.design_id in seen:
                raise ValueError(f"Duplicate design_id in DesignTable: {r.design_id!r}.")
            seen.add(r.design_id)
            deduped.append(r)
        self._rows: tuple[DesignRow, ...] = tuple(deduped)
        self._metadata: dict[str, object] = dict(metadata) if metadata else {}

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, index: int) -> DesignRow:
        return self._rows[index]

    @property
    def rows(self) -> tuple[DesignRow, ...]:
        return self._rows

    @property
    def metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    @property
    def design_ids(self) -> tuple[str, ...]:
        return tuple(r.design_id for r in self._rows)

    @property
    def table_sha256(self) -> str:
        payload = [r.lineage_sha256 for r in self._rows]
        return _sha256_text(_canonical_json(payload))

    def get(self, design_id: str) -> DesignRow | None:
        for r in self._rows:
            if r.design_id == design_id:
                return r
        return None

    def require_structure_steps(self, *step_names: str) -> None:
        """Fail loud if any row is missing any required upstream structure provenance step."""
        required = tuple(s.strip() for s in step_names if s.strip())
        if not required:
            return
        missing_report: list[str] = []
        for r in self._rows:
            absent = [st for st in required if not r.has_step(st)]
            if absent:
                missing_report.append(f"{r.design_id} (missing {absent}, has {list(r.step_names)})")
        if missing_report:
            sample = "; ".join(missing_report[:5])
            raise ValueError(
                f"Structure provenance guard failed for {len(missing_report)}/{len(self._rows)} "
                f"design(s); required steps={list(required)}. Examples: {sample}"
            )

    def filter_by_metric(
        self,
        metric_col: str,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> DesignTable:
        kept: list[DesignRow] = []
        for r in self._rows:
            raw = r.metrics.get(metric_col)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            val = float(raw)
            if not math.isfinite(val):
                continue
            if min_val is not None and val < min_val:
                continue
            if max_val is not None and val > max_val:
                continue
            kept.append(r)
        return DesignTable(kept, metadata=self._metadata)

    def sorted_by(
        self,
        metric_col: str,
        *,
        direction: Literal["min", "max"] = "min",
    ) -> DesignTable:
        if direction not in ("min", "max"):
            raise ValueError(f"direction must be 'min' or 'max'; got {direction!r}.")

        def _sort_key(row: DesignRow) -> tuple[int, float, str]:
            raw = row.metrics.get(metric_col)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return (1, 0.0, row.design_id)
            val = float(raw)
            if not math.isfinite(val):
                return (1, 0.0, row.design_id)
            return (0, val if direction == "min" else -val, row.design_id)

        return DesignTable(sorted(self._rows, key=_sort_key), metadata=self._metadata)

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[str | Path],
        *,
        step_name: str = "input",
        sequences: Mapping[str, str] | None = None,
        metrics_by_id: Mapping[str, Mapping[str, MetricScalar]] | None = None,
    ) -> DesignTable:
        rows: list[DesignRow] = []
        used_ids: set[str] = set()
        for idx, p in enumerate(paths):
            p_str = str(p)
            base_id = Path(p_str.split(":", 1)[-1]).stem if ":" in p_str else Path(p_str).stem
            did = base_id or f"design_{idx}"
            if did in used_ids:
                did = f"{did}_{idx}"
            used_ids.add(did)
            seq = sequences.get(did, "") if sequences else ""
            mets = dict(metrics_by_id.get(did, {})) if metrics_by_id else {}
            sha: str | None = None
            p_obj = Path(p_str)
            if ":" not in p_str and p_obj.is_file():
                sha = hashlib.sha256(p_obj.read_bytes()).hexdigest()
            rec = StructureStepRecord(name=did, path=p_str, step_name=step_name, sha256=sha)
            rows.append(DesignRow(design_id=did, sequence=seq, structures=(rec,), metrics=mets))
        return cls(rows)

    @classmethod
    def from_catcif(
        cls,
        archive_path: str | Path,
        *,
        step_name: str = "catcif_input",
    ) -> DesignTable:
        arch = CatCIFArchive.open(archive_path)
        rows: list[DesignRow] = []
        for entry_id in arch.list_entries():
            meta = arch.entry_meta(entry_id)
            rec = StructureStepRecord(
                name=entry_id,
                path=arch.uri_for(entry_id),
                step_name=step_name,
                sha256=meta.sha256,
            )
            rows.append(
                DesignRow(
                    design_id=entry_id,
                    structures=(rec,),
                    metrics={"catcif_size_bytes": meta.n_bytes},
                )
            )
        return cls(rows, metadata={"source_catcif": str(arch.archive_path)})

    def to_catcif(
        self,
        archive_path: str | Path,
        *,
        step_name: str = "catcif_sealed",
        signing_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
    ) -> tuple[DesignTable, CatCIFArchive]:
        """Materialize every row's latest structure into a sealed MS-26 CatCIF archive."""
        entries: dict[str, Path | str] = {}
        for r in self._rows:
            lp = r.latest_path
            if lp is None:
                raise ValueError(f"DesignRow {r.design_id!r} has no structure path to archive.")
            entries[r.design_id] = lp
        archive = write_catcif_archive(
            archive_path,
            entries,
            ed25519_private_key=signing_key,
            hmac_key=hmac_key,
        )
        updated: list[DesignRow] = []
        for r in self._rows:
            meta = archive.entry_meta(r.design_id)
            updated.append(
                r.with_update(
                    append_structure=StructureStepRecord(
                        name=r.design_id,
                        path=archive.uri_for(r.design_id),
                        step_name=step_name,
                        sha256=meta.sha256,
                    ),
                    add_metrics={"catcif_merkle_root": archive.merkle_root_sha256},
                )
            )
        return DesignTable(
            updated, metadata={**self._metadata, "catcif_path": str(archive.archive_path)}
        ), archive

    @classmethod
    def merge(cls, parent: DesignTable, child: DesignTable) -> DesignTable:
        """Chaperone-compatible backlinking merge: append child structures & metrics onto parent."""
        parent_map = {r.design_id: r for r in parent.rows}
        merged_rows: list[DesignRow] = []
        for cr in child.rows:
            pr = parent_map.get(cr.design_id)
            if pr is None:
                merged_rows.append(cr)
                continue
            combined_structs = list(pr.structures)
            existing_pairs = {(s.step_name, s.path) for s in combined_structs}
            for cs in cr.structures:
                if (cs.step_name, cs.path) not in existing_pairs:
                    combined_structs.append(cs)
                    existing_pairs.add((cs.step_name, cs.path))
            combined_metrics = dict(pr.metrics)
            combined_metrics.update(cr.metrics)
            merged_rows.append(
                DesignRow(
                    design_id=cr.design_id,
                    sequence=cr.sequence or pr.sequence,
                    structures=tuple(combined_structs),
                    metrics=combined_metrics,
                )
            )
        return cls(merged_rows, metadata={**parent.metadata, **child.metadata})

    def to_records(self) -> list[dict[str, object]]:
        return [r.to_dict() for r in self._rows]

    @classmethod
    def from_records(cls, records: Sequence[Mapping[str, object]]) -> DesignTable:
        return cls([DesignRow.from_dict(rec) for rec in records])

    def to_jsonl(self, path: str | Path) -> Path:
        out = Path(path)
        lines = [_canonical_json(r.to_dict()) for r in self._rows]
        atomic_write_text(out, ("\n".join(lines) + "\n") if lines else "")
        return out

    @classmethod
    def from_jsonl(cls, path: str | Path) -> DesignTable:
        p = Path(path)
        rows: list[DesignRow] = []
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                raise ValueError(f"Expected JSON object line in {p}, got {type(obj).__name__}.")
            rows.append(DesignRow.from_dict(obj))
        return cls(rows)


@dataclass(frozen=True)
class BlockStepReceipt:
    """Tamper-evident execution receipt for a single block inside ``VerifiedBlockPipeline``."""

    step_index: int
    block_name: str
    block_config_sha256: str
    input_table_sha256: str
    output_table_sha256: str
    n_in: int
    n_out: int
    cache_hit: bool
    elapsed_s: float
    device: str
    required_structure_steps: tuple[str, ...]
    note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "block_name": self.block_name,
            "block_config_sha256": self.block_config_sha256,
            "input_table_sha256": self.input_table_sha256,
            "output_table_sha256": self.output_table_sha256,
            "n_in": self.n_in,
            "n_out": self.n_out,
            "cache_hit": self.cache_hit,
            "elapsed_s": round(self.elapsed_s, 6),
            "device": self.device,
            "required_structure_steps": list(self.required_structure_steps),
            "note": self.note,
        }


@dataclass(frozen=True)
class VerifiedPipelineReport(DemoticReport):
    """Cryptographically sealed execution report for a ``VerifiedBlockPipeline`` run."""

    pipeline_name: str
    n_steps: int
    n_input_rows: int
    n_output_rows: int
    input_table_sha256: str
    output_table_sha256: str
    receipt_chain_sha256: str
    steps: tuple[BlockStepReceipt, ...]
    output_table: DesignTable
    dsse_envelope: dict[str, object] | None
    hmac_hex: str | None
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pipeline_name": self.pipeline_name,
            "n_steps": self.n_steps,
            "n_input_rows": self.n_input_rows,
            "n_output_rows": self.n_output_rows,
            "input_table_sha256": self.input_table_sha256,
            "output_table_sha256": self.output_table_sha256,
            "receipt_chain_sha256": self.receipt_chain_sha256,
            "steps": [s.to_dict() for s in self.steps],
            "output_table": self.output_table.to_records(),
            "dsse_envelope": self.dsse_envelope,
            "hmac_hex": self.hmac_hex,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


class DesignBlock(ABC):
    """Composable, self-describing design pipeline block supporting ``block_a >> block_b``."""

    name: str = "design_block"
    required_structure_steps: tuple[str, ...] = ()

    def config_dict(self) -> dict[str, object]:
        return {
            "block_name": self.name,
            "required_structure_steps": list(self.required_structure_steps),
        }

    @property
    def config_sha256(self) -> str:
        return _sha256_text(_canonical_json(self.config_dict()))

    def observed_device(self) -> str:
        return "cpu"

    @abstractmethod
    def run(self, table: DesignTable) -> DesignTable:
        """Transform ``table`` into a new ``DesignTable`` with appended lineage & metrics."""

    def __rshift__(self, other: DesignBlock | VerifiedBlockPipeline) -> VerifiedBlockPipeline:
        if isinstance(other, VerifiedBlockPipeline):
            return VerifiedBlockPipeline([self, *other.blocks], name=other.name)
        if isinstance(other, DesignBlock):
            return VerifiedBlockPipeline([self, other])
        raise TypeError(
            f"Cannot chain DesignBlock with {type(other).__name__}; expected DesignBlock or VerifiedBlockPipeline."
        )


class VerifiedBlockPipeline:
    """Proof-carrying sequential block pipeline with step provenance guards & content-addressed caching."""

    def __init__(
        self,
        blocks: Sequence[DesignBlock],
        *,
        name: str = "demotic_verified_pipeline",
        cache_dir: str | Path | None = None,
    ) -> None:
        if not blocks:
            raise ValueError("VerifiedBlockPipeline requires at least one DesignBlock.")
        self._blocks: tuple[DesignBlock, ...] = tuple(blocks)
        self.name = name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._mem_cache: dict[str, DesignTable] = {}

    @property
    def blocks(self) -> tuple[DesignBlock, ...]:
        return self._blocks

    def __rshift__(self, other: DesignBlock | VerifiedBlockPipeline) -> VerifiedBlockPipeline:
        if isinstance(other, VerifiedBlockPipeline):
            return VerifiedBlockPipeline(
                [*self._blocks, *other.blocks], name=self.name, cache_dir=self.cache_dir
            )
        if isinstance(other, DesignBlock):
            return VerifiedBlockPipeline(
                [*self._blocks, other], name=self.name, cache_dir=self.cache_dir
            )
        raise TypeError(f"Cannot chain VerifiedBlockPipeline with {type(other).__name__}.")

    def run(
        self,
        table: DesignTable,
        *,
        use_cache: bool = True,
        signing_key: str | bytes | None = None,
        hmac_key: bytes | None = None,
    ) -> VerifiedPipelineReport:
        """Execute every block with fail-closed provenance checks & tamper-evident receipts."""
        if signing_key is not None and hmac_key is not None:
            raise ValueError("Provide at most one of signing_key (Ed25519) or hmac_key (HMAC).")

        current = table
        input_sha = table.table_sha256
        receipts: list[BlockStepReceipt] = []
        observed_devices: list[str] = []

        for idx, block in enumerate(self._blocks):
            current.require_structure_steps(*block.required_structure_steps)
            step_in_sha = current.table_sha256
            cfg_sha = block.config_sha256
            cache_key = _sha256_text(f"{block.name}:{cfg_sha}:{step_in_sha}")

            t0 = time.perf_counter()
            cache_hit = False
            next_table: DesignTable | None = None

            if use_cache:
                if cache_key in self._mem_cache:
                    next_table = self._mem_cache[cache_key]
                    cache_hit = True
                elif self.cache_dir is not None:
                    cpath = self.cache_dir / f"{cache_key}.jsonl"
                    if cpath.is_file():
                        next_table = DesignTable.from_jsonl(cpath)
                        self._mem_cache[cache_key] = next_table
                        cache_hit = True

            if next_table is None:
                next_table = block.run(current)
                if use_cache:
                    self._mem_cache[cache_key] = next_table
                    if self.cache_dir is not None:
                        self.cache_dir.mkdir(parents=True, exist_ok=True)
                        next_table.to_jsonl(self.cache_dir / f"{cache_key}.jsonl")

            elapsed = time.perf_counter() - t0
            dev = block.observed_device()
            observed_devices.append(dev)
            receipts.append(
                BlockStepReceipt(
                    step_index=idx,
                    block_name=block.name,
                    block_config_sha256=cfg_sha,
                    input_table_sha256=step_in_sha,
                    output_table_sha256=next_table.table_sha256,
                    n_in=len(current),
                    n_out=len(next_table),
                    cache_hit=cache_hit,
                    elapsed_s=elapsed,
                    device=dev,
                    required_structure_steps=block.required_structure_steps,
                    note="cache_hit" if cache_hit else "executed",
                )
            )
            current = next_table

        chain_payload = {
            "pipeline_name": self.name,
            "input_table_sha256": input_sha,
            "output_table_sha256": current.table_sha256,
            "steps": [r.to_dict() for r in receipts],
        }
        chain_bytes = _canonical_json(chain_payload).encode("utf-8")
        chain_sha = hashlib.sha256(chain_bytes).hexdigest()

        dsse_env: dict[str, object] | None = None
        hmac_sig: str | None = None
        if signing_key is not None:
            stmt = build_in_toto_statement(
                subject_name=self.name,
                subject_sha256=chain_sha,
                predicate_type="https://demotic.bio/attestations/verified-pipeline/v1",
                predicate=chain_payload,
            )
            dsse_env = sign_dsse_envelope(
                canonical_json_bytes(stmt),
                private_key=signing_key,
                artifact_domain=PIPELINE_RECEIPT_DOMAIN,
            )
        elif hmac_key is not None:
            hmac_sig = compute_hmac_sha256(chain_bytes, hmac_key, domain=PIPELINE_RECEIPT_DOMAIN)

        # Prefer observed CUDA device if any block executed on CUDA, else CPU
        final_dev = next((d for d in observed_devices if d.startswith("cuda")), "cpu")
        prov = capture_provenance(
            device=final_dev,
            parameters={
                "pipeline_name": self.name,
                "blocks": [b.name for b in self._blocks],
                "n_input_rows": len(table),
                "n_output_rows": len(current),
                "receipt_chain_sha256": chain_sha,
            },
        )
        summary = (
            f"VerifiedBlockPipeline '{self.name}' ran {len(receipts)} step(s): "
            f"{len(table)} -> {len(current)} design(s), chain={chain_sha[:12]}..."
        )
        return VerifiedPipelineReport(
            pipeline_name=self.name,
            n_steps=len(receipts),
            n_input_rows=len(table),
            n_output_rows=len(current),
            input_table_sha256=input_sha,
            output_table_sha256=current.table_sha256,
            receipt_chain_sha256=chain_sha,
            steps=tuple(receipts),
            output_table=current,
            dsse_envelope=dsse_env,
            hmac_hex=hmac_sig,
            provenance=prov,
            summary=summary,
        )


# ---------------------------------------------------------------------------
# Concrete Production Demotic Blocks (tmol 1.0 GPU Physics + Proof Gate + KinRelax)
# ---------------------------------------------------------------------------


class DemoticPhysicsBlock(DesignBlock):
    """Score a ``DesignTable`` in one heterogeneous GPU batch via MS-27 ``BatchedPhysicsEngine``."""

    def __init__(
        self,
        *,
        device: str = "auto",
        interface_chains: str | None = None,
        verify_top_k_cpu: int = 0,
        step_name: str = "tmol_physics",
        required_structure_steps: Sequence[str] = (),
    ) -> None:
        self.name = step_name
        self.device = device
        self.interface_chains = interface_chains
        self.verify_top_k_cpu = verify_top_k_cpu
        self.required_structure_steps = tuple(required_structure_steps)
        self._last_device = "cpu"

    def config_dict(self) -> dict[str, object]:
        return {
            "block_name": self.name,
            "device": self.device,
            "interface_chains": self.interface_chains,
            "verify_top_k_cpu": self.verify_top_k_cpu,
            "required_structure_steps": list(self.required_structure_steps),
        }

    def observed_device(self) -> str:
        return self._last_device

    def run(self, table: DesignTable) -> DesignTable:
        if len(table) == 0:
            return table

        from demotic.core.pose import Pose
        from demotic.scoring.batched_engine import BatchedPhysicsEngine

        poses: list[Pose] = []
        row_seq_filled: list[str] = []
        for r in table.rows:
            lp = r.latest_path
            if lp is None:
                raise ValueError(f"DemoticPhysicsBlock: row {r.design_id!r} has no structure path.")
            p = Pose.from_file(lp, device=self.device)
            poses.append(p)
            row_seq_filled.append(r.sequence or p.sequence())

        engine = BatchedPhysicsEngine()
        self._last_device = str(poses[0].device)
        if self.interface_chains is not None:
            rep = engine.batch_interface_ddg(
                poses,
                self.interface_chains,
                verify_top_k_on_cpu=self.verify_top_k_cpu,
            )
        else:
            rep = engine.batch_score(
                poses,
                verify_top_k_on_cpu=self.verify_top_k_cpu,
            )

        entry_by_idx = {e.index: e for e in rep.entries}
        updated: list[DesignRow] = []
        for idx_pos, (r, seq_val) in enumerate(zip(table.rows, row_seq_filled, strict=True)):
            ent = entry_by_idx[idx_pos]
            mets: dict[str, MetricScalar] = {
                "total_score_reu": ent.energy_reu,
                "cuda_noise_floor_reu": ent.noise_floor_reu,
                "n_atoms": ent.n_atoms,
                "n_residues": ent.n_residues,
                "physics_rank": ent.rank,
                "physics_device": rep.device,
            }
            if self.interface_chains is not None:
                mets["dG_separated_reu"] = ent.energy_reu
            if ent.cpu_verified_energy_reu is not None:
                mets["cpu_canonical_score_reu"] = ent.cpu_verified_energy_reu
            lp_rec = r.latest_structure
            new_step = StructureStepRecord(
                name=r.design_id,
                path=lp_rec.path if lp_rec is not None else "",
                step_name=self.name,
                sha256=lp_rec.sha256 if lp_rec is not None else None,
                metadata={"device": rep.device, "energy_reu": ent.energy_reu},
            )
            updated.append(
                r.with_update(sequence=seq_val, append_structure=new_step, add_metrics=mets)
            )
        return DesignTable(updated, metadata={**table.metadata, "last_physics_device": rep.device})


class DemoticProofGateBlock(DesignBlock):
    """Fail-closed proof & physics filter gating rows on metric thresholds or custom predicates."""

    def __init__(
        self,
        *,
        max_metrics: Mapping[str, float] | None = None,
        min_metrics: Mapping[str, float] | None = None,
        required_structure_steps: Sequence[str] = (),
        predicate: Callable[[DesignRow], tuple[bool, str]] | None = None,
        drop_failed: bool = True,
        step_name: str = "proof_gate",
    ) -> None:
        self.name = step_name
        self.max_metrics = {k: float(v) for k, v in (max_metrics or {}).items()}
        self.min_metrics = {k: float(v) for k, v in (min_metrics or {}).items()}
        self.required_structure_steps = tuple(required_structure_steps)
        self.predicate = predicate
        self.drop_failed = drop_failed

    def config_dict(self) -> dict[str, object]:
        return {
            "block_name": self.name,
            "max_metrics": self.max_metrics,
            "min_metrics": self.min_metrics,
            "required_structure_steps": list(self.required_structure_steps),
            "drop_failed": self.drop_failed,
            "has_predicate": self.predicate is not None,
        }

    def run(self, table: DesignTable) -> DesignTable:
        table.require_structure_steps(*self.required_structure_steps)
        out_rows: list[DesignRow] = []
        for r in table.rows:
            reasons: list[str] = []
            for col, ceiling in self.max_metrics.items():
                raw = r.metrics.get(col)
                if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    reasons.append(f"missing:{col}")
                elif not math.isfinite(float(raw)) or float(raw) > ceiling:
                    reasons.append(f"{col}={float(raw):.3f}>{ceiling:.3f}")
            for col, floor in self.min_metrics.items():
                raw = r.metrics.get(col)
                if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    reasons.append(f"missing:{col}")
                elif not math.isfinite(float(raw)) or float(raw) < floor:
                    reasons.append(f"{col}={float(raw):.3f}<{floor:.3f}")
            if self.predicate is not None:
                ok_pred, msg = self.predicate(r)
                if not ok_pred:
                    reasons.append(msg or "predicate_failed")

            passed = len(reasons) == 0
            tagged = r.with_update(
                add_metrics={
                    "proof_gate_passed": passed,
                    "proof_gate_reasons": "; ".join(reasons) if reasons else "PASS",
                }
            )
            if passed or not self.drop_failed:
                out_rows.append(tagged)
        return DesignTable(out_rows, metadata=table.metadata)


class DemoticKinRelaxBlock(DesignBlock):
    """Relax structures in a ``DesignTable`` via MS-21 ``KinematicOptimizeMover`` & seal to CatCIF."""

    def __init__(
        self,
        output_archive: str | Path,
        *,
        device: str = "auto",
        max_iter: int = 40,
        kin_dtype: Literal["float32", "float64"] = "float32",
        ca_restraint_sd: float | None = 1.0,
        step_name: str = "kin_relax",
        required_structure_steps: Sequence[str] = (),
    ) -> None:
        self.name = step_name
        self.output_archive = Path(output_archive)
        self.device = device
        self.max_iter = max_iter
        self.kin_dtype: Literal["float32", "float64"] = kin_dtype
        self.ca_restraint_sd = ca_restraint_sd
        self.required_structure_steps = tuple(required_structure_steps)
        self._last_device = "cpu"

    def config_dict(self) -> dict[str, object]:
        return {
            "block_name": self.name,
            "output_archive": str(self.output_archive),
            "device": self.device,
            "max_iter": self.max_iter,
            "kin_dtype": self.kin_dtype,
            "ca_restraint_sd": self.ca_restraint_sd,
            "required_structure_steps": list(self.required_structure_steps),
        }

    def observed_device(self) -> str:
        return self._last_device

    def run(self, table: DesignTable) -> DesignTable:
        if len(table) == 0:
            return table

        from demotic.core.pose import Pose
        from demotic.movers.kinematics import kin_optimize_pose

        relaxed_pdbs: dict[str, str] = {}
        metrics_by_id: dict[str, dict[str, MetricScalar]] = {}
        seqs_by_id: dict[str, str] = {}

        for r in table.rows:
            lp = r.latest_path
            if lp is None:
                raise ValueError(
                    f"DemoticKinRelaxBlock: row {r.design_id!r} has no structure path."
                )
            pose = Pose.from_file(lp, device=self.device)
            self._last_device = str(pose.device)
            opt_pose, rep = kin_optimize_pose(
                pose,
                max_iter=self.max_iter,
                kin_dtype=self.kin_dtype,
                ca_restraint_sd_A=self.ca_restraint_sd,
            )
            relaxed_pdbs[r.design_id] = opt_pose.to_pdb_string()
            seqs_by_id[r.design_id] = r.sequence or opt_pose.sequence()
            kin_cert_ok = (
                rep.kinematics_certificate is not None
                and rep.kinematics_certificate.verdict == "certified"
            )
            metrics_by_id[r.design_id] = {
                "kin_initial_energy_reu": rep.energy_before_reu,
                "kin_final_energy_reu": rep.energy_after_reu,
                "kin_delta_energy_reu": rep.energy_delta_reu,
                "kin_max_bond_drift_A": rep.max_backbone_bond_drift_A,
                "kin_rmsd_A": rep.ca_rmsd_A,
                "kin_certified": kin_cert_ok,
            }

        archive = write_catcif_archive(self.output_archive, relaxed_pdbs)
        updated: list[DesignRow] = []
        for r in table.rows:
            meta = archive.entry_meta(r.design_id)
            updated.append(
                r.with_update(
                    sequence=seqs_by_id[r.design_id],
                    append_structure=StructureStepRecord(
                        name=r.design_id,
                        path=archive.uri_for(r.design_id),
                        step_name=self.name,
                        sha256=meta.sha256,
                        metadata={"kin_dtype": self.kin_dtype},
                    ),
                    add_metrics=metrics_by_id[r.design_id],
                )
            )
        return DesignTable(
            updated, metadata={**table.metadata, "kin_relax_archive": str(archive.archive_path)}
        )
