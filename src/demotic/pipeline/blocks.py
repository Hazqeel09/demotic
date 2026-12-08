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

import dataclasses
import functools
import hashlib
import hmac as _hmac_mod
import json
import math
import time
import types
import warnings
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
    ed25519_public_key_from_private,
    sign_dsse_envelope,
    verify_dsse_envelope,
    verify_hmac_sha256,
)
from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_text

MetricScalar = float | int | str | bool | None
CacheIntegrity = Literal[
    "recomputed",
    "memory_verified",
    "digest_verified",
    "cryptographically_verified",
]

PIPELINE_RECEIPT_DOMAIN = "demotic.pipeline.blocks.v1"
PIPELINE_CACHE_CRYPTO_DOMAIN = "demotic.pipeline.cache.v1"

_OPAQUE_CONFIG_MARKERS: frozenset[str] = frozenset(
    {"__opaque_type__", "__empty_cell__", "__max_depth_type__"}
)


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_code_object(code: types.CodeType, _depth: int) -> dict[str, object]:
    """Deterministically serialize a Python code object's bytecode and constants."""
    consts: list[object] = []
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            consts.append(_canonical_code_object(c, _depth + 1))
        else:
            rep, _ = _canonical_config_value(c, _depth + 1)
            consts.append(rep)
    return {
        "__code_sha256__": hashlib.sha256(code.co_code).hexdigest(),
        "co_names": list(code.co_names),
        "co_varnames": list(code.co_varnames),
        "co_freevars": list(code.co_freevars),
        "co_argcount": code.co_argcount,
        "co_kwonlyargcount": code.co_kwonlyargcount,
        "co_consts": consts,
    }


def _canonical_config_value(val: object, _depth: int = 0) -> tuple[object, bool]:
    """Convert a block config value into a JSON-safe canonical structure plus cacheability flag.

    Returns ``(json_safe_representation, is_cacheable)``. Primitives, paths, collections,
    dataclasses, nested ``DesignBlock``s, and Python functions/lambdas/partials (including
    bytecode, defaults, and closure cell values) are canonically serialized and cacheable.
    Opaque stateful objects (e.g., arbitrary class instances without ``config_dict()``,
    connections, or C callables) are tagged with ``__opaque_type__`` and marked
    ``is_cacheable=False`` so two distinct opaque instances never silently collide in cache.
    """
    if _depth >= 8:
        return (
            {
                "__max_depth_type__": f"{type(val).__module__}.{type(val).__qualname__}",
                "__id__": id(val),
            },
            False,
        )
    if val is None or isinstance(val, (bool, int, str)):
        return val, True
    if isinstance(val, float):
        return (val, True) if math.isfinite(val) else ({"__nonfinite_float__": str(val)}, True)
    if isinstance(val, (bytes, bytearray)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(val)).hexdigest()}, True
    if isinstance(val, Path):
        return {"__path__": str(val)}, True
    if isinstance(val, Mapping):
        out_m: dict[str, object] = {}
        ok_all = True
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            rep, ok = _canonical_config_value(v, _depth + 1)
            out_m[str(k)] = rep
            ok_all = ok_all and ok
        return out_m, ok_all
    if isinstance(val, (list, tuple)):
        out_l: list[object] = []
        ok_all = True
        for item in val:
            rep, ok = _canonical_config_value(item, _depth + 1)
            out_l.append(rep)
            ok_all = ok_all and ok
        return (out_l if isinstance(val, list) else {"__tuple__": out_l}), ok_all
    if isinstance(val, (set, frozenset)):
        reps: list[object] = []
        ok_all = True
        for item in val:
            rep, ok = _canonical_config_value(item, _depth + 1)
            reps.append(rep)
            ok_all = ok_all and ok
        reps.sort(key=_canonical_json)
        return {"__set__": reps}, ok_all
    if isinstance(val, types.FunctionType):
        ok_all = True
        defaults_rep: object = None
        if val.__defaults__ is not None:
            defaults_rep, ok_d = _canonical_config_value(val.__defaults__, _depth + 1)
            ok_all = ok_all and ok_d
        kwdefaults_rep: object = None
        if val.__kwdefaults__ is not None:
            kwdefaults_rep, ok_kw = _canonical_config_value(val.__kwdefaults__, _depth + 1)
            ok_all = ok_all and ok_kw
        closure_rep: list[object] = []
        if val.__closure__ is not None:
            for cell in val.__closure__:
                try:
                    c_val = cell.cell_contents
                except ValueError:
                    closure_rep.append({"__empty_cell__": True})
                    ok_all = False
                    continue
                c_rep, ok_c = _canonical_config_value(c_val, _depth + 1)
                closure_rep.append(c_rep)
                ok_all = ok_all and ok_c
        return (
            {
                "__function__": f"{val.__module__}.{val.__qualname__}",
                "code": _canonical_code_object(val.__code__, _depth + 1),
                "defaults": defaults_rep,
                "kwdefaults": kwdefaults_rep,
                "closure": closure_rep,
            },
            ok_all,
        )
    if isinstance(val, functools.partial):
        fn_rep, ok_f = _canonical_config_value(val.func, _depth + 1)
        args_rep, ok_a = _canonical_config_value(val.args, _depth + 1)
        kw_rep, ok_k = _canonical_config_value(val.keywords or {}, _depth + 1)
        return (
            {"__partial__": {"func": fn_rep, "args": args_rep, "keywords": kw_rep}},
            ok_f and ok_a and ok_k,
        )
    if isinstance(val, types.MethodType):
        fn_rep, ok_f = _canonical_config_value(val.__func__, _depth + 1)
        self_rep, ok_s = _canonical_config_value(val.__self__, _depth + 1)
        return {"__method__": {"func": fn_rep, "self": self_rep}}, ok_f and ok_s
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        dc_fields: dict[str, object] = {}
        ok_all = True
        for f in dataclasses.fields(val):
            rep, ok = _canonical_config_value(getattr(val, f.name), _depth + 1)
            dc_fields[f.name] = rep
            ok_all = ok_all and ok
        return (
            {
                "__dataclass__": f"{type(val).__module__}.{type(val).__qualname__}",
                "fields": dc_fields,
            },
            ok_all,
        )
    cfg_fn = getattr(val, "config_dict", None)
    if callable(cfg_fn) and not isinstance(val, type):
        cfg_rep, ok_cfg = _canonical_config_value(cfg_fn(), _depth + 1)
        return (
            {
                "__configurable__": f"{type(val).__module__}.{type(val).__qualname__}",
                "config": cfg_rep,
            },
            ok_cfg,
        )
    return (
        {
            "__opaque_type__": f"{type(val).__module__}.{type(val).__qualname__}",
            "__id__": id(val),
        },
        False,
    )


def _contains_opaque_marker(obj: object) -> bool:
    if isinstance(obj, Mapping):
        if any(k in _OPAQUE_CONFIG_MARKERS for k in obj):
            return True
        return any(_contains_opaque_marker(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_opaque_marker(v) for v in obj)
    return False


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
        ed25519_public_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
        require_attested: bool = False,
        expected_merkle_root: str | None = None,
    ) -> DesignTable:
        arch = CatCIFArchive.open(archive_path)
        if not arch.index_loaded:
            if require_attested or ed25519_public_key is not None or hmac_key is not None:
                raise RuntimeError(
                    f"CatCIF archive '{arch.archive_path}' has no companion index sidecar "
                    "(.idx.json); refusing to load under cryptographic verification."
                )
            warnings.warn(
                f"CatCIF archive '{arch.archive_path}' has no companion index sidecar (.idx.json); "
                "loaded via raw-scan without Merkle root or signature attestation. Pass "
                "ed25519_public_key=... or require_attested=True to enforce fail-closed verification.",
                UserWarning,
                stacklevel=2,
            )
        if (
            require_attested
            or ed25519_public_key is not None
            or hmac_key is not None
            or expected_merkle_root is not None
            or (arch.index_loaded and arch.integrity_mode != "integrity_only_unkeyed_sha256")
        ):
            req_status: Literal["attested_asymmetric", "authenticated_symmetric"] | None = None
            if require_attested:
                req_status = (
                    "authenticated_symmetric"
                    if (hmac_key is not None and ed25519_public_key is None)
                    else "attested_asymmetric"
                )
            vrep = arch.verify(
                ed25519_public_key=ed25519_public_key,
                hmac_key=hmac_key,
                expected_merkle_root=expected_merkle_root,
                require_status=req_status,
            )
            if not vrep.verified:
                issue_str = "; ".join(vrep.issues) if vrep.issues else vrep.summary
                raise RuntimeError(
                    f"CatCIF archive verification failed for '{arch.archive_path}': {issue_str}"
                )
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
    cache_integrity: CacheIntegrity = "recomputed"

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
            "cache_integrity": self.cache_integrity,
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
        """Return a canonical, cache-key-safe description of this block's configuration.

        Automatically captures ``block_class``, ``block_name``, ``required_structure_steps``,
        and all public (non-underscore) instance attributes via ``_canonical_config_value`` so
        custom subclasses with constructor parameters never silently collide in cache. Override
        ``config_dict()`` if a block stores configuration in private attributes.
        """
        attrs: dict[str, object] = {}
        for k, v in sorted(vars(self).items()):
            if k.startswith("_") or k in ("name", "required_structure_steps"):
                continue
            rep, _ = _canonical_config_value(v)
            attrs[k] = rep
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "required_structure_steps": list(self.required_structure_steps),
            "attrs": attrs,
        }

    def is_cacheable(self) -> bool:
        """Return True iff this block's configuration has no opaque/unserializable state."""
        rep, ok = _canonical_config_value(self.config_dict())
        return ok and not _contains_opaque_marker(rep)

    @property
    def config_sha256(self) -> str:
        raw_cfg = dict(self.config_dict())
        raw_cfg.setdefault("block_class", f"{type(self).__module__}.{type(self).__qualname__}")
        rep, _ = _canonical_config_value(raw_cfg)
        return _sha256_text(_canonical_json(rep))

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

    def _write_disk_cache(
        self,
        cache_key: str,
        *,
        block: DesignBlock,
        cfg_sha: str,
        step_in_sha: str,
        table: DesignTable,
        signing_key: str | bytes | None,
        hmac_key: bytes | None,
    ) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = self.cache_dir / f"{cache_key}.jsonl"
        meta_path = self.cache_dir / f"{cache_key}.cache_meta.json"
        table.to_jsonl(jsonl_path)
        file_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
        meta_core: dict[str, object] = {
            "schema_version": "demotic.pipeline_cache_meta.v1",
            "cache_key": cache_key,
            "block_name": block.name,
            "block_config_sha256": cfg_sha,
            "input_table_sha256": step_in_sha,
            "file_sha256": file_sha,
            "table_sha256": table.table_sha256,
            "n_rows": len(table),
        }
        meta_doc: dict[str, object] = dict(meta_core)
        if signing_key is not None:
            stmt = build_in_toto_statement(
                subject_name=f"{cache_key}.jsonl",
                subject_sha256=file_sha,
                predicate_type="https://demotic.bio/attestations/pipeline-cache-entry/v1",
                predicate=meta_core,
            )
            meta_doc["integrity_mode"] = "attested_ed25519"
            meta_doc["dsse_envelope"] = sign_dsse_envelope(
                canonical_json_bytes(stmt),
                private_key=signing_key,
                artifact_domain=PIPELINE_CACHE_CRYPTO_DOMAIN,
            )
        elif hmac_key is not None:
            meta_doc["integrity_mode"] = "authenticated_hmac_sha256"
            meta_doc["hmac_sha256"] = compute_hmac_sha256(
                canonical_json_bytes(meta_core),
                hmac_key,
                domain=PIPELINE_CACHE_CRYPTO_DOMAIN,
            )
        else:
            meta_doc["integrity_mode"] = "integrity_only"
        atomic_write_text(meta_path, _canonical_json(meta_doc) + "\n")

    def _read_disk_cache(
        self,
        cache_key: str,
        *,
        block: DesignBlock,
        cfg_sha: str,
        step_in_sha: str,
        signing_key: str | bytes | None,
        hmac_key: bytes | None,
        cache_public_key: str | bytes | None,
    ) -> tuple[DesignTable, Literal["digest_verified", "cryptographically_verified"]] | None:
        if self.cache_dir is None:
            return None
        jsonl_path = self.cache_dir / f"{cache_key}.jsonl"
        meta_path = self.cache_dir / f"{cache_key}.cache_meta.json"
        if not jsonl_path.is_file():
            return None
        if not meta_path.is_file():
            raise RuntimeError(
                f"Pipeline disk cache integrity failure for '{jsonl_path}': missing companion "
                f"'{meta_path.name}'. Refusing to trust unverified cache file."
            )
        try:
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Pipeline disk cache metadata '{meta_path}' is unreadable or corrupted: {exc}"
            ) from exc
        if not isinstance(raw_meta, Mapping):
            raise RuntimeError(f"Pipeline disk cache metadata '{meta_path}' must be a JSON object.")

        if (
            raw_meta.get("schema_version") != "demotic.pipeline_cache_meta.v1"
            or raw_meta.get("cache_key") != cache_key
            or raw_meta.get("block_name") != block.name
            or raw_meta.get("block_config_sha256") != cfg_sha
            or raw_meta.get("input_table_sha256") != step_in_sha
        ):
            raise RuntimeError(
                f"Pipeline disk cache metadata mismatch in '{meta_path}' "
                f"(key/block/config/input binding failed)."
            )

        raw_bytes = jsonl_path.read_bytes()
        actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        expected_file_sha = raw_meta.get("file_sha256")
        if not isinstance(expected_file_sha, str) or not _hmac_mod.compare_digest(
            actual_file_sha, expected_file_sha
        ):
            raise RuntimeError(
                f"Pipeline disk cache tamper detected in '{jsonl_path}': SHA-256 mismatch "
                f"(actual={actual_file_sha[:16]}..., expected={str(expected_file_sha)[:16]}...)."
            )

        loaded = DesignTable.from_jsonl(jsonl_path)
        expected_table_sha = raw_meta.get("table_sha256")
        expected_n_rows = raw_meta.get("n_rows")
        if (
            not isinstance(expected_table_sha, str)
            or not _hmac_mod.compare_digest(loaded.table_sha256, expected_table_sha)
            or expected_n_rows != len(loaded)
        ):
            raise RuntimeError(f"Pipeline disk cache lineage digest mismatch in '{jsonl_path}'.")

        meta_core: dict[str, object] = {
            "schema_version": "demotic.pipeline_cache_meta.v1",
            "cache_key": cache_key,
            "block_name": block.name,
            "block_config_sha256": cfg_sha,
            "input_table_sha256": step_in_sha,
            "file_sha256": actual_file_sha,
            "table_sha256": loaded.table_sha256,
            "n_rows": len(loaded),
        }
        mode = raw_meta.get("integrity_mode")
        expected_pub: str | bytes | None = (
            ed25519_public_key_from_private(signing_key)
            if signing_key is not None
            else cache_public_key
        )

        if expected_pub is not None:
            if mode != "attested_ed25519":
                raise RuntimeError(
                    f"Refusing to reuse unauthenticated disk cache entry '{jsonl_path}' "
                    f"(integrity_mode={mode!r}) under Ed25519 signing/verification; "
                    "delete stale cache or re-run with use_cache=False."
                )
            env = raw_meta.get("dsse_envelope")
            if not isinstance(env, Mapping):
                raise RuntimeError(
                    f"Pipeline disk cache '{meta_path}' claims attested_ed25519 but lacks dsse_envelope."
                )
            expected_stmt = build_in_toto_statement(
                subject_name=f"{cache_key}.jsonl",
                subject_sha256=actual_file_sha,
                predicate_type="https://demotic.bio/attestations/pipeline-cache-entry/v1",
                predicate=meta_core,
            )
            ok, _, err = verify_dsse_envelope(
                env,
                public_key=expected_pub,
                expected_artifact_domain=PIPELINE_CACHE_CRYPTO_DOMAIN,
                expected_payload_bytes=canonical_json_bytes(expected_stmt),
            )
            if not ok:
                raise RuntimeError(
                    f"Pipeline disk cache Ed25519 DSSE verification failed for '{jsonl_path}': {err}"
                )
            return loaded, "cryptographically_verified"

        if hmac_key is not None:
            if mode != "authenticated_hmac_sha256":
                raise RuntimeError(
                    f"Refusing to reuse unauthenticated disk cache entry '{jsonl_path}' "
                    f"(integrity_mode={mode!r}) under HMAC signing; delete stale cache or "
                    "re-run with use_cache=False."
                )
            mac_hex = raw_meta.get("hmac_sha256")
            if not isinstance(mac_hex, str) or not verify_hmac_sha256(
                canonical_json_bytes(meta_core),
                mac_hex,
                hmac_key,
                domain=PIPELINE_CACHE_CRYPTO_DOMAIN,
            ):
                raise RuntimeError(
                    f"Pipeline disk cache HMAC-SHA256 verification failed for '{jsonl_path}'."
                )
            return loaded, "cryptographically_verified"

        # Unsigned read: still auto-verify any claimed Ed25519 DSSE envelope for self-consistency
        if mode == "attested_ed25519":
            env = raw_meta.get("dsse_envelope")
            sigs = env.get("signatures") if isinstance(env, Mapping) else None
            emb_pub = (
                sigs[0].get("public_key_hex")
                if isinstance(sigs, list) and sigs and isinstance(sigs[0], Mapping)
                else None
            )
            if not isinstance(env, Mapping) or not isinstance(emb_pub, str) or not emb_pub:
                raise RuntimeError(
                    f"Pipeline disk cache '{meta_path}' claims attested_ed25519 with malformed DSSE envelope."
                )
            expected_stmt = build_in_toto_statement(
                subject_name=f"{cache_key}.jsonl",
                subject_sha256=actual_file_sha,
                predicate_type="https://demotic.bio/attestations/pipeline-cache-entry/v1",
                predicate=meta_core,
            )
            ok, _, err = verify_dsse_envelope(
                env,
                public_key=emb_pub,
                expected_artifact_domain=PIPELINE_CACHE_CRYPTO_DOMAIN,
                expected_payload_bytes=canonical_json_bytes(expected_stmt),
            )
            if not ok:
                raise RuntimeError(
                    f"Pipeline disk cache embedded DSSE signature invalid in '{jsonl_path}': {err}"
                )
            return loaded, "digest_verified"

        if mode not in ("integrity_only", "authenticated_hmac_sha256"):
            raise RuntimeError(
                f"Pipeline disk cache '{meta_path}' has unrecognized integrity_mode={mode!r}."
            )
        return loaded, "digest_verified"

    def run(
        self,
        table: DesignTable,
        *,
        use_cache: bool = True,
        signing_key: str | bytes | None = None,
        hmac_key: bytes | None = None,
        cache_public_key: str | bytes | None = None,
    ) -> VerifiedPipelineReport:
        """Execute every block with fail-closed provenance checks & tamper-evident receipts.

        When ``cache_dir`` is configured, disk cache files are paired with a fail-closed
        ``{key}.cache_meta.json`` manifest recording SHA-256 file + lineage digests and,
        when ``signing_key`` or ``hmac_key`` is provided, Ed25519 DSSE or HMAC-SHA256
        authentication. Signing a pipeline refuses to reuse any unverified or unauthenticated
        on-disk cache file (raising ``RuntimeError``).
        """
        if signing_key is not None and hmac_key is not None:
            raise ValueError("Provide at most one of signing_key (Ed25519) or hmac_key (HMAC).")
        if signing_key is not None and cache_public_key is not None:
            raise ValueError(
                "Do not pass both signing_key and cache_public_key; signing_key derives its own public key."
            )

        current = table
        input_sha = table.table_sha256
        receipts: list[BlockStepReceipt] = []
        observed_devices: list[str] = []

        for idx, block in enumerate(self._blocks):
            current.require_structure_steps(*block.required_structure_steps)
            step_in_sha = current.table_sha256
            cfg_sha = block.config_sha256
            cache_key = _sha256_text(f"{block.name}:{cfg_sha}:{step_in_sha}")
            block_cacheable = block.is_cacheable()

            t0 = time.perf_counter()
            cache_hit = False
            cache_integrity: CacheIntegrity = "recomputed"
            next_table: DesignTable | None = None

            if use_cache and block_cacheable:
                if cache_key in self._mem_cache:
                    next_table = self._mem_cache[cache_key]
                    cache_hit = True
                    cache_integrity = "memory_verified"
                elif self.cache_dir is not None:
                    disk_res = self._read_disk_cache(
                        cache_key,
                        block=block,
                        cfg_sha=cfg_sha,
                        step_in_sha=step_in_sha,
                        signing_key=signing_key,
                        hmac_key=hmac_key,
                        cache_public_key=cache_public_key,
                    )
                    if disk_res is not None:
                        next_table, cache_integrity = disk_res
                        self._mem_cache[cache_key] = next_table
                        cache_hit = True

            if next_table is None:
                next_table = block.run(current)
                if use_cache and block_cacheable:
                    self._mem_cache[cache_key] = next_table
                    self._write_disk_cache(
                        cache_key,
                        block=block,
                        cfg_sha=cfg_sha,
                        step_in_sha=step_in_sha,
                        table=next_table,
                        signing_key=signing_key,
                        hmac_key=hmac_key,
                    )

            elapsed = time.perf_counter() - t0
            dev = block.observed_device()
            observed_devices.append(dev)
            note = (
                "cache_hit"
                if cache_hit
                else ("uncacheable_opaque_config" if not block_cacheable else "executed")
            )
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
                    cache_integrity=cache_integrity,
                    elapsed_s=elapsed,
                    device=dev,
                    required_structure_steps=block.required_structure_steps,
                    note=note,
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
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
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
        pred_rep: object = None
        if self.predicate is not None:
            pred_rep, _ = _canonical_config_value(self.predicate)
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "max_metrics": self.max_metrics,
            "min_metrics": self.min_metrics,
            "required_structure_steps": list(self.required_structure_steps),
            "drop_failed": self.drop_failed,
            "predicate": pred_rep,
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
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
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


class DemoticMinimalRepairBlock(DesignBlock):
    """MS-31 / MS-32 / MS-35 primal-dual minimal-intervention repair block (zero score in gate).

    Projects each structure onto its feasible Euclidean constraint set via float64 Augmented
    Lagrangian L-BFGS-B, seals accepted repairs + per-atom coordinate blame into CatCIF
    (``seal_minimal_intervention_catcif``), and immediately refuses designs whose Lean-certified
    displacement floor ``L`` exceeds ``budget_A2`` (writing a machine-readable irreparability
    receipt without wasting compute).
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        scope: Literal["ca_backbone", "heavy_atoms"] = "ca_backbone",
        budget_A2: float | None = None,
        max_optimality_ratio: float = 2.0,
        max_outer_iters: int = 8,
        drop_unaccepted: bool = False,
        ed25519_private_key: str | bytes | None = None,
        hmac_key: bytes | None = None,
        device: str = "cpu",
        step_name: str = "minimal_repair",
        required_structure_steps: Sequence[str] = (),
    ) -> None:
        if ed25519_private_key is not None and hmac_key is not None:
            raise ValueError("Provide at most one of ed25519_private_key or hmac_key.")
        if max_optimality_ratio < 1.0 or not math.isfinite(max_optimality_ratio):
            raise ValueError(
                f"max_optimality_ratio must be finite and >= 1.0, got {max_optimality_ratio!r}."
            )
        if budget_A2 is not None and (not math.isfinite(budget_A2) or budget_A2 < 0.0):
            raise ValueError(f"budget_A2 must be finite and >= 0, got {budget_A2!r}.")
        self.name = step_name
        self.output_dir = Path(output_dir)
        self.scope: Literal["ca_backbone", "heavy_atoms"] = scope
        self.budget_A2 = budget_A2
        self.max_optimality_ratio = float(max_optimality_ratio)
        self.max_outer_iters = int(max_outer_iters)
        self.drop_unaccepted = bool(drop_unaccepted)
        self._ed25519_private_key = ed25519_private_key
        self._hmac_key = hmac_key
        self.device = device
        self.required_structure_steps = tuple(required_structure_steps)
        self._last_device = "cpu"

    def config_dict(self) -> dict[str, object]:
        signing_fingerprint: str = "none"
        if self._ed25519_private_key is not None:
            signing_fingerprint = (
                "ed25519:" + ed25519_public_key_from_private(self._ed25519_private_key)[:16]
            )
        elif self._hmac_key is not None:
            signing_fingerprint = "hmac:" + hashlib.sha256(self._hmac_key).hexdigest()[:16]
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "output_dir": str(self.output_dir),
            "scope": self.scope,
            "budget_A2": self.budget_A2,
            "max_optimality_ratio": self.max_optimality_ratio,
            "max_outer_iters": self.max_outer_iters,
            "drop_unaccepted": self.drop_unaccepted,
            "signing_fingerprint": signing_fingerprint,
            "device": self.device,
            "required_structure_steps": list(self.required_structure_steps),
        }

    def observed_device(self) -> str:
        return self._last_device

    def run(self, table: DesignTable) -> DesignTable:
        if len(table) == 0:
            return table

        from demotic.analysis.minimal_intervention import (
            MinimalConstraintSpec,
            project_minimal_intervention,
            seal_minimal_intervention_catcif,
        )
        from demotic.core.pose import Pose
        from demotic.theorems.base import attest_theorem_certificate

        self.output_dir.mkdir(parents=True, exist_ok=True)
        spec = MinimalConstraintSpec(scope=self.scope)

        updated: list[DesignRow] = []
        irreparable_receipts: list[dict[str, object]] = []

        for r in table.rows:
            lp = r.latest_path
            if lp is None:
                raise ValueError(
                    f"DemoticMinimalRepairBlock: row {r.design_id!r} has no structure path."
                )
            pose = Pose.from_file(lp, device=self.device)
            self._last_device = str(pose.device)
            repaired_pose, cert = project_minimal_intervention(
                pose,
                constraints=spec,
                budget_A2=self.budget_A2,
                max_outer_iters=self.max_outer_iters,
            )

            rho_val = cert.optimality_ratio
            already_clean = (
                cert.feasible
                and cert.n_violations_before == 0
                and cert.displacement_sq_achieved_A2 <= 1e-10
            )
            accepted = (
                cert.feasible
                and not cert.irreparable_within_budget
                and (
                    already_clean
                    or (
                        rho_val is not None
                        and math.isfinite(rho_val)
                        and rho_val <= self.max_optimality_ratio
                    )
                )
            )
            mets: dict[str, MetricScalar] = {
                "minimal_repair_accepted": accepted,
                "minimal_repair_feasible": cert.feasible,
                "minimal_repair_irreparable": cert.irreparable_within_budget,
                "minimal_repair_stop_reason": cert.stop_reason,
                "minimal_repair_L_A2": cert.displacement_sq_lower_bound_A2,
                "minimal_repair_U_A2": cert.displacement_sq_achieved_A2,
                "minimal_repair_rho": (
                    float(rho_val) if (rho_val is not None and math.isfinite(rho_val)) else None
                ),
                "minimal_repair_coverage": cert.bound_coverage_fraction,
                "minimal_repair_n_displaced": cert.n_displaced_atoms,
                "minimal_repair_certifies_accuracy": cert.certifies_accuracy,
            }

            if cert.irreparable_within_budget:
                attested_certs: list[dict[str, object]] = []
                for lc in cert.lean_certificates:
                    if self._ed25519_private_key is not None:
                        att = attest_theorem_certificate(
                            lc,
                            ed25519_private_key=self._ed25519_private_key,
                            input_sha256=cert.before_pose_sha256,
                            metric_id="minimal_repair_irreparability_wall",
                        )
                        attested_certs.append(dict(att.to_dict()))
                    else:
                        attested_certs.append(dict(lc.to_dict()))
                rec: dict[str, object] = {
                    "design_id": r.design_id,
                    "before_pose_sha256": cert.before_pose_sha256,
                    "budget_A2": cert.budget_A2,
                    "lower_bound_A2": cert.displacement_sq_lower_bound_A2,
                    "lower_bound_exact_fraction": cert.lower_bound_exact_fraction,
                    "margin_over_budget_A2": (
                        cert.displacement_sq_lower_bound_A2 - float(cert.budget_A2)
                        if cert.budget_A2 is not None
                        else 0.0
                    ),
                    "lean_certificates": attested_certs,
                    "summary": cert.summary,
                }
                rec_bytes = canonical_json_bytes(rec)
                rec_sha = hashlib.sha256(rec_bytes).hexdigest()
                rec["receipt_sha256"] = rec_sha
                if self._hmac_key is not None:
                    rec["hmac_sha256"] = compute_hmac_sha256(
                        rec_bytes,
                        self._hmac_key,
                        domain=PIPELINE_RECEIPT_DOMAIN,
                    )
                irreparable_receipts.append(rec)
                mets["minimal_repair_refutation_sha256"] = rec_sha

            if accepted:
                safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in r.design_id)
                arch_path = self.output_dir / f"{safe_id}.catcif"
                arch, mpath = seal_minimal_intervention_catcif(
                    pose,
                    repaired_pose,
                    cert,
                    arch_path,
                    ed25519_private_key=self._ed25519_private_key,
                    hmac_key=self._hmac_key,
                )
                after_meta = arch.entry_meta("after")
                mets["minimal_repair_blame_manifest"] = str(mpath)
                updated.append(
                    r.with_update(
                        sequence=r.sequence or repaired_pose.sequence(),
                        append_structure=StructureStepRecord(
                            name=r.design_id,
                            path=arch.uri_for("after"),
                            step_name=self.name,
                            sha256=after_meta.sha256,
                            metadata={
                                "scope": self.scope,
                                "L_A2": round(cert.displacement_sq_lower_bound_A2, 6),
                                "U_A2": round(cert.displacement_sq_achieved_A2, 6),
                                "rho": round(float(rho_val), 4) if rho_val is not None else None,
                                "blame_manifest": str(mpath),
                            },
                        ),
                        add_metrics=mets,
                    )
                )
            elif not self.drop_unaccepted:
                updated.append(
                    r.with_update(
                        sequence=r.sequence or pose.sequence(),
                        add_metrics=mets,
                    )
                )

        new_meta = dict(table.metadata)
        new_meta["minimal_repair_dir"] = str(self.output_dir)
        if irreparable_receipts:
            irrep_path = self.output_dir / "irreparable_certificates.json"
            atomic_write_text(
                irrep_path,
                json.dumps(
                    {
                        "schema_version": "demotic.irreparable_certificates.v1",
                        "block_name": self.name,
                        "n_irreparable": len(irreparable_receipts),
                        "receipts": irreparable_receipts,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
            new_meta["irreparable_certificates_path"] = str(irrep_path)
        return DesignTable(updated, metadata=new_meta)


class DemoticPredictBlock(DesignBlock):
    """Composable structure-prediction block wrapping any ``StructurePredictor`` backend.

    Enables end-to-end ``DemoticPredictBlock >> DemoticMinimalRepairBlock >> DemoticProofGateBlock``
    pipelines across Boltz, Chai, Protenix, ESMFold, Directory, or Callable predictor backends,
    sealing predicted structures into CatCIF with step provenance and confidence metrics.
    """

    def __init__(
        self,
        backend: object,
        output_archive: str | Path,
        *,
        chain_ids: Sequence[str] | None = None,
        seed: int = 42,
        device: str = "auto",
        ed25519_private_key: str | bytes | None = None,
        hmac_key: bytes | None = None,
        step_name: str = "predicted",
        required_structure_steps: Sequence[str] = (),
    ) -> None:
        from demotic.predict.backends import StructurePredictor

        if not isinstance(backend, StructurePredictor):
            raise TypeError(
                f"DemoticPredictBlock backend must implement StructurePredictor, got {type(backend).__name__}."
            )
        if ed25519_private_key is not None and hmac_key is not None:
            raise ValueError("Provide at most one of ed25519_private_key or hmac_key.")
        self.name = step_name
        self._backend: StructurePredictor = backend
        self.output_archive = Path(output_archive)
        self.chain_ids = tuple(chain_ids) if chain_ids is not None else None
        self.seed = int(seed)
        self.device = device
        self._ed25519_private_key = ed25519_private_key
        self._hmac_key = hmac_key
        self.required_structure_steps = tuple(required_structure_steps)
        self._last_device = "cpu"

    def config_dict(self) -> dict[str, object]:
        backend_repr: dict[str, object] = {
            "backend_class": f"{type(self._backend).__module__}.{type(self._backend).__qualname__}",
            "backend_name": self._backend.name,
            "backend_family": self._backend.family,
        }
        for attr in ("_monomer_fn", "_complex_fn", "directory", "model_name"):
            if hasattr(self._backend, attr):
                val = getattr(self._backend, attr)
                if val is not None:
                    rep, _ = _canonical_config_value(val)
                    backend_repr[attr.lstrip("_")] = rep
        return {
            "block_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "block_name": self.name,
            "backend": backend_repr,
            "output_archive": str(self.output_archive),
            "chain_ids": list(self.chain_ids) if self.chain_ids is not None else None,
            "seed": self.seed,
            "device": self.device,
            "required_structure_steps": list(self.required_structure_steps),
        }

    def observed_device(self) -> str:
        return self._last_device

    def run(self, table: DesignTable) -> DesignTable:
        if len(table) == 0:
            return table

        predicted_pdbs: dict[str, str] = {}
        metrics_by_id: dict[str, dict[str, MetricScalar]] = {}
        seqs_by_id: dict[str, str] = {}

        for r in table.rows:
            seq_str = r.sequence.strip()
            if not seq_str:
                raise ValueError(f"DemoticPredictBlock: row {r.design_id!r} has an empty sequence.")
            parts = [p.strip() for p in seq_str.split("/") if p.strip()]
            if len(parts) > 1:
                cids = (
                    list(self.chain_ids)
                    if self.chain_ids is not None
                    else [chr(ord("A") + i) for i in range(len(parts))]
                )
                if len(cids) != len(parts):
                    raise ValueError(
                        f"DemoticPredictBlock: chain_ids length ({len(cids)}) != sequence chains ({len(parts)}) for {r.design_id!r}."
                    )
                pred = self._backend.predict_complex(
                    dict(zip(cids, parts, strict=True)),
                    name=r.design_id,
                    seed=self.seed,
                    device=self.device,
                )
            else:
                pred = self._backend.predict_monomer(
                    parts[0],
                    name=r.design_id,
                    seed=self.seed,
                    device=self.device,
                )
            self._last_device = str(pred.pose.device)
            predicted_pdbs[r.design_id] = pred.pose.to_pdb_string()
            seqs_by_id[r.design_id] = seq_str
            mets: dict[str, MetricScalar] = {
                "pred_backend": self._backend.name,
                "pred_family": self._backend.family,
                "pred_source": str(pred.source),
            }
            if pred.iptm is not None:
                mets["pred_iptm"] = float(pred.iptm)
            if pred.ptm is not None:
                mets["pred_ptm"] = float(pred.ptm)
            if pred.plddt is not None and len(pred.plddt) > 0:
                mets["pred_mean_plddt"] = float(sum(float(x) for x in pred.plddt) / len(pred.plddt))
            metrics_by_id[r.design_id] = mets

        archive = write_catcif_archive(
            self.output_archive,
            predicted_pdbs,
            ed25519_private_key=self._ed25519_private_key,
            hmac_key=self._hmac_key,
        )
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
                        metadata={
                            "backend": self._backend.name,
                            "family": self._backend.family,
                            "seed": self.seed,
                        },
                    ),
                    add_metrics=metrics_by_id[r.design_id],
                )
            )
        return DesignTable(
            updated,
            metadata={
                **table.metadata,
                "predicted_archive": str(archive.archive_path),
                "predicted_backend": self._backend.name,
            },
        )
