"""Tagged, idempotent, immutable experiment stage runner (`StagePipeline`).

Ensures multi-stage protein/ligand design campaigns NEVER overwrite a committed batch:
- Each experiment lives under ``<root_dir>/<tag>/`` with an atomic ``manifest.json``
  embedding a cryptographic ``ProvenanceStamp``.
- Stages are **idempotent**: calling ``run_stage(name, fn, inputs_hash=...)`` skips
  already-completed stages whose ``inputs_hash`` matches and returns their cached output.
- Once ``pipeline.commit()`` is called, the batch is sealed permanently; any attempt to
  re-run, overwrite, or mutate a committed tag raises ``ImmutableStageError``.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from demotic.core.provenance import (
    ProvenanceStamp,
    capture_provenance,
    get_git_state,
    hash_payload,
)


class ImmutableStageError(RuntimeError):
    """Raised when attempting to modify or overwrite a committed stage or batch tag."""


class StageIntegrityError(RuntimeError):
    """Raised when a cached stage artifact fails SHA-256 output integrity verification."""


@dataclass(frozen=True)
class StageRecord:
    """Immutable metadata record for a single completed pipeline stage."""

    name: str
    inputs_hash: str
    output_hash: str
    output_path: str
    elapsed_s: float
    timestamp_utc: str
    from_cache: bool = False
    dependency_hash: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "inputs_hash": self.inputs_hash,
            "dependency_hash": self.dependency_hash or self.inputs_hash,
            "output_hash": self.output_hash,
            "output_path": self.output_path,
            "elapsed_s": round(self.elapsed_s, 4),
            "timestamp_utc": self.timestamp_utc,
        }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class StagePipeline:
    """Tagged, idempotent, commit-sealed experiment stage runner."""

    def __init__(
        self,
        root_dir: str | Path,
        tag: str,
        *,
        strict_clean_git: bool = False,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        clean_tag = tag.strip()
        if not clean_tag or "/" in clean_tag or "\\" in clean_tag or ".." in clean_tag:
            raise ValueError(f"Invalid pipeline tag {tag!r}.")
        self.root_dir = Path(root_dir)
        self.tag = clean_tag
        self.tag_dir = self.root_dir / clean_tag
        self.manifest_path = self.tag_dir / "manifest.json"
        self.strict_clean_git = strict_clean_git

        self._manifest: dict[str, Any] = self._load_or_init_manifest(metadata)

    def _load_or_init_manifest(self, metadata: Mapping[str, object] | None) -> dict[str, Any]:
        if self.manifest_path.is_file():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        prov = capture_provenance(
            parameters={"tag": self.tag, **(dict(metadata) if metadata else {})},
            strict_clean_git=self.strict_clean_git,
        )
        manifest: dict[str, Any] = {
            "tag": self.tag,
            "committed": False,
            "committed_utc": None,
            "created_utc": datetime.now(UTC).isoformat(),
            "provenance": prov.to_dict(),
            "metadata": dict(metadata) if metadata else {},
            "stages": {},
        }
        _atomic_write_json(self.manifest_path, manifest)
        return manifest

    @property
    def is_committed(self) -> bool:
        return bool(self._manifest.get("committed", False))

    @property
    def stages(self) -> dict[str, dict[str, Any]]:
        return dict(self._manifest.get("stages", {}))

    def run_stage(
        self,
        stage_name: str,
        fn: Callable[[], Any],
        *,
        inputs: Any = None,
        inputs_hash: str | None = None,
        params: Mapping[str, object] | None = None,
        track_code_version: bool = False,
        verify_output_integrity: bool = True,
    ) -> tuple[Any, StageRecord]:
        """Idempotently execute ``stage_name`` and persist its JSON-serializable output atomically.

        - Computes a composite ``dependency_hash`` over ``(inputs_hash, params, code_version)``.
        - Verifies the cached output file's SHA-256 against stored ``output_hash`` on every cache hit
          (raising ``StageIntegrityError`` on disk tampering or corruption).
        - If the batch tag is already committed and the stage needs to execute or overwrite,
          raises ``ImmutableStageError``.
        """
        clean_name = stage_name.strip()
        if not clean_name or "/" in clean_name or "\\" in clean_name:
            raise ValueError(f"Invalid stage name {stage_name!r}.")

        in_hash = inputs_hash if inputs_hash is not None else hash_payload(inputs)
        dep_payload: dict[str, object] = {
            "inputs_hash": in_hash,
            "params": dict(params) if params else {},
        }
        if track_code_version:
            git_commit, _branch, _dirty, _files = get_git_state()
            dep_payload["git_commit"] = git_commit
        dep_hash = hash_payload(dep_payload) if (params or track_code_version) else in_hash

        existing = self._manifest["stages"].get(clean_name)
        out_path = self.tag_dir / f"stage_{clean_name}.json"

        if existing is not None:
            stored_dep = existing.get("dependency_hash", existing["inputs_hash"])
            if stored_dep == dep_hash and out_path.is_file():
                cached = json.loads(out_path.read_text(encoding="utf-8"))
                if verify_output_integrity:
                    actual_hash = hash_payload(cached)
                    if actual_hash != existing["output_hash"]:
                        raise StageIntegrityError(
                            f"Cached output for stage {clean_name!r} failed SHA-256 integrity check "
                            f"(expected {existing['output_hash']}, got {actual_hash})."
                        )
                rec = StageRecord(
                    name=clean_name,
                    inputs_hash=in_hash,
                    dependency_hash=dep_hash,
                    output_hash=existing["output_hash"],
                    output_path=str(out_path),
                    elapsed_s=float(existing["elapsed_s"]),
                    timestamp_utc=str(existing["timestamp_utc"]),
                    from_cache=True,
                )
                return cached, rec
            if self.is_committed:
                raise ImmutableStageError(
                    f"Cannot overwrite stage {clean_name!r} in committed batch tag {self.tag!r} "
                    f"(committed at {self._manifest['committed_utc']}). Create a new tag instead."
                )
        elif self.is_committed:
            raise ImmutableStageError(
                f"Cannot add new stage {clean_name!r} to committed batch tag {self.tag!r}. "
                "Create a new tag instead."
            )

        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        _atomic_write_json(out_path, result)
        out_hash = hash_payload(result)
        rec = StageRecord(
            name=clean_name,
            inputs_hash=in_hash,
            dependency_hash=dep_hash,
            output_hash=out_hash,
            output_path=str(out_path),
            elapsed_s=elapsed,
            timestamp_utc=datetime.now(UTC).isoformat(),
            from_cache=False,
        )
        self._manifest["stages"][clean_name] = rec.to_dict()
        _atomic_write_json(self.manifest_path, self._manifest)
        return result, rec

    def commit(self, *, note: str = "") -> ProvenanceStamp:
        """Permanently seal this batch tag so no stage can be overwritten or added."""
        if self.is_committed:
            raise ImmutableStageError(
                f"Batch tag {self.tag!r} was already committed at {self._manifest['committed_utc']}."
            )
        prov = capture_provenance(
            input_sha256=hash_payload(self._manifest["stages"]),
            parameters={"tag": self.tag, "n_stages": len(self._manifest["stages"]), "note": note},
            strict_clean_git=self.strict_clean_git,
        )
        self._manifest["committed"] = True
        self._manifest["committed_utc"] = datetime.now(UTC).isoformat()
        self._manifest["commit_note"] = note
        self._manifest["commit_provenance"] = prov.to_dict()
        _atomic_write_json(self.manifest_path, self._manifest)
        return prov
