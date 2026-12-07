"""Stateful pose handle registry and SHA-256 provenance ledger for AI agents.

Keeps heavy 3D atomic structures out of LLM context windows by assigning compact
handles (e.g. ``'2ptc_wt'``, ``'p2'``) while recording an immutable parent->child
experiment provenance DAG with SHA-256 coordinate checksums.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from demotic.core.adapters import PredictedComplex, PredictionSource
from demotic.core.pose import Pose
from demotic.core.provenance import hash_pose
from demotic.core.utils import _fsync_parent_dir, sanitize_json_value


def _compute_ledger_chain(entries: Sequence[dict[str, object]]) -> tuple[str, list[str]]:
    """Compute a deterministic SHA-256 hash chain over serialized ledger entries."""
    prev = "0" * 64
    chain_hashes: list[str] = []
    for entry in entries:
        canonical = json.dumps(
            sanitize_json_value(entry),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        prev = hashlib.sha256(f"{prev}|{canonical}".encode()).hexdigest()
        chain_hashes.append(prev)
    return prev, chain_hashes


def _is_existing_demotic_snapshot_dir(path: Path) -> bool:
    """Return True iff ``path`` is an existing Demotic workspace snapshot directory."""
    manifest_path = path / "workspace.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(raw, dict):
        return False
    ver = raw.get("schema_version")
    return (
        isinstance(ver, int)
        and not isinstance(ver, bool)
        and ver in (1, 2)
        and isinstance(raw.get("poses"), list)
        and isinstance(raw.get("ledger"), list)
    )


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable provenance record in the agent experiment DAG."""

    step: int
    timestamp_utc: str
    pose_id: str
    parent_id: str | None
    operation: str
    params: dict[str, object]
    sha256: str
    n_residues: int
    chains: tuple[str, ...]
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "timestamp_utc": self.timestamp_utc,
            "pose_id": self.pose_id,
            "parent_id": self.parent_id,
            "operation": self.operation,
            "params": self.params,
            "sha256": self.sha256,
            "n_residues": self.n_residues,
            "chains": list(self.chains),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


MAX_WORKSPACE_ARTIFACT_BYTES: int = (
    256 * 1024 * 1024
)  # 256 MiB bounded workspace artifact lifecycle cap


class AgentWorkspace:
    """In-memory handle registry + provenance ledger enabling safe, optionally sandboxed agentic workflows."""

    def __init__(
        self,
        *,
        default_device: str = "auto",
        sandbox_root: str | Path | None = None,
        max_artifact_bytes: int = MAX_WORKSPACE_ARTIFACT_BYTES,
    ) -> None:
        if (
            isinstance(max_artifact_bytes, bool)
            or not isinstance(max_artifact_bytes, int)
            or max_artifact_bytes <= 0
        ):
            raise ValueError(
                f"max_artifact_bytes must be a positive integer, got {max_artifact_bytes!r}."
            )
        self.default_device = default_device
        env_sandbox = os.environ.get("DEMOTIC_SANDBOX_ROOT", "").strip()
        raw_root = sandbox_root if sandbox_root is not None else (env_sandbox or None)
        self.sandbox_root: Path | None = Path(raw_root).resolve() if raw_root is not None else None
        self.max_artifact_bytes: int = int(max_artifact_bytes)
        self._poses: dict[str, Pose] = {}
        self._predictions: dict[str, PredictedComplex] = {}
        self._artifacts: dict[str, dict[str, object]] = {}
        self._artifact_lru: dict[str, int] = {}
        self._artifact_eviction_count: int = 0
        self._ledger: list[LedgerEntry] = []
        self._counter = 0

    @property
    def artifact_total_bytes(self) -> int:
        """Total serialized byte footprint of all currently stored workspace artifacts."""
        return sum(self._artifact_lru.values())

    @property
    def artifact_eviction_count(self) -> int:
        """Monotonic count of elided workspace artifacts evicted by LRU pressure."""
        return self._artifact_eviction_count

    def has_artifact(self, artifact_id: str) -> bool:
        """Return ``True`` if ``artifact_id`` is currently stored in the workspace."""
        return artifact_id in self._artifacts

    @staticmethod
    def _is_evictable_artifact(artifact_id: str, record: Mapping[str, object]) -> bool:
        return artifact_id.startswith("elided:") or record.get("kind") == "mcp_elided_field"

    def store_artifact(
        self,
        artifact_id: str,
        payload: Mapping[str, object],
        *,
        kind: str = "diagnostic_table",
    ) -> dict[str, object]:
        """Store a large structured table/array under a compact, bounded workspace handle.

        - Idempotent on identical ``(artifact_id, sha256)`` content (updates LRU order without duplicating).
        - Enforces ``self.max_artifact_bytes`` by LRU-evicting elided artifacts (never evicting
          non-elided diagnostic/user artifacts) and failing loud with ``RuntimeError`` when a single
          artifact or non-evictable store exceeds the configured bound.
        """
        art_id = str(artifact_id)
        sanitized = sanitize_json_value(dict(payload))
        encoded = json.dumps(
            sanitized, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        n_bytes = len(encoded)
        record: dict[str, object] = {
            "artifact_id": art_id,
            "kind": str(kind),
            "n_bytes": n_bytes,
            "sha256": digest,
            "payload": sanitized,
        }
        record_bytes = len(
            json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )

        # Idempotent fast-path: identical artifact_id + sha256 refreshes LRU without duplicating
        existing = self._artifacts.get(art_id)
        if existing is not None and existing.get("sha256") == digest:
            self._artifact_lru.pop(art_id, None)
            self._artifact_lru[art_id] = record_bytes
            return {
                "artifact_id": art_id,
                "kind": str(existing.get("kind", kind)),
                "n_bytes": n_bytes,
                "record_bytes": record_bytes,
                "sha256": digest,
            }

        if record_bytes > self.max_artifact_bytes:
            raise RuntimeError(
                f"Artifact {art_id!r} ({record_bytes:,} B) exceeds workspace "
                f"max_artifact_bytes={self.max_artifact_bytes:,} B."
            )

        existing_bytes = self._artifact_lru.get(art_id, 0)
        projected = self.artifact_total_bytes - existing_bytes + record_bytes
        if projected > self.max_artifact_bytes:
            evictable_keys = [
                k
                for k in list(self._artifact_lru.keys())
                if k != art_id and self._is_evictable_artifact(k, self._artifacts[k])
            ]
            for ev_key in evictable_keys:
                if projected <= self.max_artifact_bytes:
                    break
                freed = self._artifact_lru.pop(ev_key, 0)
                if self._artifacts.pop(ev_key, None) is not None:
                    self._artifact_eviction_count += 1
                projected -= freed
            if projected > self.max_artifact_bytes:
                raise RuntimeError(
                    f"Workspace artifact store would reach {projected:,} B, exceeding "
                    f"max_artifact_bytes={self.max_artifact_bytes:,} B with no evictable "
                    "elided artifacts remaining."
                )

        self._artifacts[art_id] = record
        self._artifact_lru.pop(art_id, None)
        self._artifact_lru[art_id] = record_bytes
        return {
            "artifact_id": art_id,
            "kind": str(kind),
            "n_bytes": n_bytes,
            "record_bytes": record_bytes,
            "sha256": digest,
        }

    def get_artifact_meta(self, artifact_id: str) -> dict[str, object] | None:
        """Return compact metadata for an existing artifact (refreshing LRU), or ``None`` if absent."""
        rec = self._artifacts.get(artifact_id)
        if rec is None:
            return None
        sz = self._artifact_lru.pop(artifact_id, None)
        if sz is None:
            sz = len(json.dumps(rec, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        self._artifact_lru[artifact_id] = sz
        return {
            "artifact_id": str(rec["artifact_id"]),
            "kind": str(rec["kind"]),
            "n_bytes": rec["n_bytes"],
            "record_bytes": sz,
            "sha256": rec["sha256"],
        }

    def get_artifact(self, artifact_id: str) -> dict[str, object]:
        """Retrieve a previously stored workspace artifact record by handle and refresh LRU order."""
        if artifact_id not in self._artifacts:
            raise KeyError(
                f"Unknown artifact_id {artifact_id!r}. Available artifacts: {sorted(self._artifacts)}."
            )
        rec = self._artifacts[artifact_id]
        sz = self._artifact_lru.pop(artifact_id, None)
        if sz is None:
            sz = len(json.dumps(rec, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        self._artifact_lru[artifact_id] = sz
        return rec

    def list_artifacts(self) -> list[dict[str, object]]:
        """List compact summaries of all stored workspace artifacts (without inline payloads)."""
        return [
            {
                "artifact_id": rec["artifact_id"],
                "kind": rec["kind"],
                "n_bytes": rec["n_bytes"],
                "record_bytes": self._artifact_lru.get(str(rec["artifact_id"]), rec["n_bytes"]),
                "sha256": rec["sha256"],
            }
            for rec in self._artifacts.values()
        ]

    def resolve_path(
        self,
        path: str | Path,
        *,
        label: str = "path",
        allow_sandbox_root: bool = True,
    ) -> Path:
        """Resolve ``path`` and enforce strict ``sandbox_root`` containment when configured."""
        raw = Path(path)
        if self.sandbox_root is None:
            return raw
        candidate = (self.sandbox_root / raw) if not raw.is_absolute() else raw
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.sandbox_root):
            raise PermissionError(
                f"Sandbox containment blocked {label}={str(path)!r}: resolves outside sandbox_root={self.sandbox_root}."
            )
        if not allow_sandbox_root and resolved == self.sandbox_root:
            raise PermissionError(
                f"Sandbox containment blocked {label}={str(path)!r}: cannot overwrite sandbox_root itself "
                f"({self.sandbox_root}). Choose a subdirectory inside the sandbox."
            )
        return resolved

    def _allocate_id(self, preferred: str | None = None) -> str:
        if preferred:
            clean = "".join(c if (c.isalnum() or c in "_-") else "_" for c in preferred.strip())
            if clean and clean not in self._poses:
                return clean
            if clean:
                k = 2
                while f"{clean}_{k}" in self._poses:
                    k += 1
                return f"{clean}_{k}"
        self._counter += 1
        while f"p{self._counter}" in self._poses:
            self._counter += 1
        return f"p{self._counter}"

    def register(
        self,
        pose: Pose | PredictedComplex,
        *,
        pose_id: str | None = None,
        parent_id: str | None = None,
        operation: str = "register",
        params: Mapping[str, object] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> LedgerEntry:
        """Store a ``Pose`` (or ``PredictedComplex``) under a unique handle and append a SHA-256 record."""
        if isinstance(pose, PredictedComplex):
            pred_obj: PredictedComplex | None = pose
            raw_pose = pose.pose
        else:
            pred_obj = None
            raw_pose = pose
        pid = self._allocate_id(pose_id or raw_pose.name)
        stored = raw_pose.clone()
        stored.name = pid
        self._poses[pid] = stored
        if pred_obj is not None:
            self._predictions[pid] = PredictedComplex(
                pose=stored,
                pae=pred_obj.pae,
                plddt=pred_obj.plddt,
                source=pred_obj.source,
                iptm=pred_obj.iptm,
                ptm=pred_obj.ptm,
                confidence_score=pred_obj.confidence_score,
                chain_pair_iptm=dict(pred_obj.chain_pair_iptm),
                metadata=dict(pred_obj.metadata),
            )

        entry = LedgerEntry(
            step=len(self._ledger) + 1,
            timestamp_utc=datetime.now(UTC).isoformat(),
            pose_id=pid,
            parent_id=parent_id,
            operation=operation,
            params=dict(params) if params else {},
            sha256=hash_pose(stored),
            n_residues=stored.n_residues,
            chains=tuple(stored.chains),
            metrics=dict(metrics) if metrics else {},
        )
        self._ledger.append(entry)
        return entry

    def get(self, pose_id: str) -> Pose:
        if pose_id not in self._poses:
            avail = sorted(self._poses.keys())
            raise KeyError(f"Unknown pose_id {pose_id!r}. Available pose handles: {avail}.")
        return self._poses[pose_id]

    def get_prediction(self, pose_id: str) -> PredictedComplex | None:
        """Return attached ``PredictedComplex`` (PAE/pLDDT) if loaded from Boltz/AlphaFold."""
        return self._predictions.get(pose_id)

    def get_pose_or_complex(self, pose_id: str) -> Pose | PredictedComplex:
        """Return attached ``PredictedComplex`` if present, otherwise the ``Pose``."""
        pose = self.get(pose_id)
        return self._predictions.get(pose_id, pose)

    def drop(self, pose_id: str) -> bool:
        self._predictions.pop(pose_id, None)
        return self._poses.pop(pose_id, None) is not None

    def list_poses(self) -> list[dict[str, object]]:
        latest_by_id = {e.pose_id: e for e in self._ledger}
        out: list[dict[str, object]] = []
        for pid, pose in self._poses.items():
            entry = latest_by_id.get(pid)
            pred = self._predictions.get(pid)
            row: dict[str, Any] = {
                "pose_id": pid,
                "chains": pose.chains,
                "n_residues": pose.n_residues,
                "n_ligands": len(pose.ligand_residues),
                "device": str(pose.device),
                "parent_id": entry.parent_id if entry else None,
                "operation": entry.operation if entry else None,
                "sha256": entry.sha256 if entry else hash_pose(pose),
                "has_confidence_arrays": pred is not None and pred.pae is not None,
            }
            out.append(row)
        return out

    def ledger(self) -> list[dict[str, object]]:
        return [e.to_dict() for e in self._ledger]

    def export_ledger(self, path: str | Path) -> Path:
        from demotic.core.utils import atomic_write_json

        target = self.resolve_path(path, label="ledger_path")
        return atomic_write_json(target, self.ledger())

    def save_snapshot(self, directory: str | Path) -> Path:
        """Persist the entire workspace (Poses, ligands, confidence arrays, ledger) atomically as a directory unit.

        Safety invariants:
        - Refuses targeting ``sandbox_root`` itself (e.g. ``directory='.'`` when sandboxed).
        - Refuses overwriting any existing non-empty directory that is not already a valid
          Demotic workspace snapshot (preventing accidental deletion of user files).
        - Stages temporary and backup directories strictly inside ``sandbox_root`` when configured.
        """
        import numpy as np

        from demotic.core.provenance import hash_file
        from demotic.core.utils import atomic_write_bytes, atomic_write_json

        snap_dir = self.resolve_path(
            directory,
            label="snapshot_directory",
            allow_sandbox_root=False,
        )
        if snap_dir.is_symlink():
            raise PermissionError(
                f"Refusing to save workspace snapshot onto symlink path {str(snap_dir)!r}."
            )
        if snap_dir.exists():
            if not snap_dir.is_dir():
                raise PermissionError(
                    f"Refusing to overwrite non-directory path {str(snap_dir)!r} with workspace snapshot."
                )
            has_entries = any(snap_dir.iterdir())
            if has_entries and not _is_existing_demotic_snapshot_dir(snap_dir):
                raise PermissionError(
                    f"Refusing to overwrite non-empty directory {str(snap_dir)!r}: target is neither empty "
                    "nor an existing Demotic workspace snapshot (missing valid workspace.json). "
                    "Choose a new or empty subdirectory."
                )

        stage_parent = snap_dir.parent.resolve()
        if self.sandbox_root is not None and not stage_parent.is_relative_to(self.sandbox_root):
            raise PermissionError(
                f"Sandbox containment blocked staging parent {stage_parent} outside sandbox_root={self.sandbox_root}."
            )
        stage_parent.mkdir(parents=True, exist_ok=True)

        # Stage entire snapshot in a sibling temp directory inside stage_parent so crashes never
        # leave half-written pose files and staging never escapes sandbox_root.
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{snap_dir.name}.stage.", dir=str(stage_parent)))
        try:
            poses_dir = stage_dir / "poses"
            preds_dir = stage_dir / "predictions"
            poses_dir.mkdir(parents=True, exist_ok=True)
            preds_dir.mkdir(parents=True, exist_ok=True)

            pose_manifest: list[dict[str, object]] = []
            for pid, pose in self._poses.items():
                has_ligs = len(pose.ligand_residues) > 0
                # Use mmCIF for ligand-bearing poses so chemical bond orders/CCD codes survive round-trip!
                ext = "cif" if has_ligs else "pdb"
                struct_path = poses_dir / f"{pid}.{ext}"
                pose.save(struct_path)
                entry_meta: dict[str, object] = {
                    "pose_id": pid,
                    "structure_file": f"poses/{pid}.{ext}",
                    "has_ligands": has_ligs,
                    "sha256": hash_pose(pose),
                    "file_sha256": hash_file(struct_path, length=None),
                    "has_prediction": pid in self._predictions,
                }
                if pid in self._predictions:
                    pred = self._predictions[pid]
                    npz_path = preds_dir / f"{pid}.npz"
                    arrays: dict[str, Any] = {}
                    if pred.pae is not None:
                        arrays["pae"] = pred.pae
                    if pred.plddt is not None:
                        arrays["plddt"] = pred.plddt
                    if arrays:
                        buf = io.BytesIO()
                        np.savez_compressed(buf, **arrays)
                        atomic_write_bytes(npz_path, buf.getvalue())
                        entry_meta["prediction_npz_sha256"] = hash_file(npz_path, length=None)
                    pred_meta = {
                        "source": pred.source,
                        "iptm": pred.iptm,
                        "ptm": pred.ptm,
                        "confidence_score": pred.confidence_score,
                        "chain_pair_iptm": pred.chain_pair_iptm,
                        "metadata": pred.metadata,
                        "has_arrays": bool(arrays),
                    }
                    pmeta_path = preds_dir / f"{pid}.json"
                    atomic_write_json(pmeta_path, pred_meta)
                    entry_meta["prediction_meta_sha256"] = hash_file(pmeta_path, length=None)
                pose_manifest.append(entry_meta)

            ledger_rows = self.ledger()
            ledger_head, ledger_chain = _compute_ledger_chain(ledger_rows)
            manifest = {
                "schema_version": 2,
                "default_device": str(self.default_device),
                "counter": self._counter,
                "poses": pose_manifest,
                "ledger": ledger_rows,
                "ledger_chain_sha256": ledger_chain,
                "ledger_head_sha256": ledger_head,
            }
            atomic_write_json(stage_dir / "workspace.json", manifest)

            # Atomic directory swap (safe backup swap if snap_dir already exists)
            if snap_dir.exists():
                backup_dir = Path(
                    tempfile.mkdtemp(prefix=f".{snap_dir.name}.old.", dir=str(stage_parent))
                )
                backup_dir.rmdir()
                os.replace(snap_dir, backup_dir)
                try:
                    os.replace(stage_dir, snap_dir)
                except Exception:
                    os.replace(backup_dir, snap_dir)
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
            else:
                os.replace(stage_dir, snap_dir)
            _fsync_parent_dir(stage_parent)
            return snap_dir
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    @classmethod
    def load_snapshot(
        cls,
        directory: str | Path,
        *,
        device: str | None = None,
        sandbox_root: str | Path | None = None,
        verify_hashes: bool = True,
    ) -> AgentWorkspace:
        """Restore a durable ``AgentWorkspace`` snapshot with strict path containment and SHA-256 verification."""
        import numpy as np

        from demotic.core.provenance import hash_file

        ws_probe = cls(default_device=device or "auto", sandbox_root=sandbox_root)
        snap_dir = ws_probe.resolve_path(directory, label="snapshot_directory").resolve()
        manifest_path = snap_dir / "workspace.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Workspace snapshot manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dev = device if device is not None else manifest.get("default_device", "auto")
        ws = cls(default_device=dev, sandbox_root=sandbox_root)
        ws._counter = int(manifest.get("counter", 0))

        def _contained_snap_path(rel_str: str, label: str) -> Path:
            p = Path(rel_str)
            if p.is_absolute():
                raise ValueError(f"Absolute path blocked in snapshot {label}: {rel_str!r}")
            resolved = (snap_dir / p).resolve()
            if not resolved.is_relative_to(snap_dir):
                raise ValueError(
                    f"Path traversal blocked in snapshot {label}: {rel_str!r} escapes {snap_dir}."
                )
            return resolved

        for row in manifest.get("poses", []):
            pid = str(row["pose_id"])
            if "/" in pid or "\\" in pid or ".." in pid:
                raise ValueError(f"Unsafe pose_id in snapshot manifest: {pid!r}")
            struct_path = _contained_snap_path(str(row["structure_file"]), "structure_file")
            if not struct_path.is_file():
                raise FileNotFoundError(f"Snapshot structure file missing: {struct_path}")
            if verify_hashes:
                exp_file_sha = row.get("file_sha256")
                if not isinstance(exp_file_sha, str) or len(exp_file_sha) != 64:
                    raise ValueError(
                        f"Snapshot integrity failure for pose {pid!r}: missing or invalid 64-hex 'file_sha256' "
                        "(cannot skip verification when verify_hashes=True)."
                    )
                act_file_sha = hash_file(struct_path, length=None)
                if act_file_sha != exp_file_sha:
                    raise ValueError(
                        f"Snapshot tamper detected for pose {pid!r}: file_sha256 mismatch "
                        f"(expected {exp_file_sha[:12]}, got {act_file_sha[:12]})."
                    )
            has_ligs = bool(row.get("has_ligands", False))
            pose = Pose.from_file(
                struct_path,
                device=dev,
                prepare_ligands=has_ligs,
                no_opt_h=not has_ligs,
                name=pid,
            )
            ws._poses[pid] = pose
            if row.get("has_prediction"):
                pmeta_path = _contained_snap_path(f"predictions/{pid}.json", "prediction_meta")
                if verify_hashes:
                    exp_pm = row.get("prediction_meta_sha256")
                    if not isinstance(exp_pm, str) or len(exp_pm) != 64:
                        raise ValueError(
                            f"Snapshot integrity failure for pose {pid!r}: missing or invalid 64-hex 'prediction_meta_sha256'."
                        )
                    act_pm = hash_file(pmeta_path, length=None)
                    if act_pm != exp_pm:
                        raise ValueError(
                            f"Snapshot tamper detected for pose {pid!r}: prediction_meta_sha256 mismatch."
                        )
                pmeta = json.loads(pmeta_path.read_text(encoding="utf-8"))
                pae = None
                plddt = None
                npz_path = _contained_snap_path(f"predictions/{pid}.npz", "prediction_npz")
                if pmeta.get("has_arrays") and npz_path.is_file():
                    if verify_hashes:
                        exp_npz = row.get("prediction_npz_sha256")
                        if not isinstance(exp_npz, str) or len(exp_npz) != 64:
                            raise ValueError(
                                f"Snapshot integrity failure for pose {pid!r}: missing or invalid 64-hex 'prediction_npz_sha256'."
                            )
                        act_npz = hash_file(npz_path, length=None)
                        if act_npz != exp_npz:
                            raise ValueError(
                                f"Snapshot tamper detected for pose {pid!r}: prediction_npz_sha256 mismatch."
                            )
                    data = np.load(npz_path, allow_pickle=False)
                    if "pae" in data:
                        pae = data["pae"]
                    if "plddt" in data:
                        plddt = data["plddt"]
                raw_src = str(pmeta.get("source", "generic"))
                pred_source: PredictionSource = (
                    raw_src
                    if raw_src in ("boltz", "alphafold", "chai", "esmfold", "generic")
                    else "generic"
                )
                ws._predictions[pid] = PredictedComplex(
                    pose=pose,
                    pae=pae,
                    plddt=plddt,
                    source=pred_source,
                    iptm=pmeta.get("iptm"),
                    ptm=pmeta.get("ptm"),
                    confidence_score=pmeta.get("confidence_score"),
                    chain_pair_iptm=dict(pmeta.get("chain_pair_iptm", {})),
                    metadata=dict(pmeta.get("metadata", {})),
                )

        raw_ledger = manifest.get("ledger", [])
        if verify_hashes:
            exp_head = manifest.get("ledger_head_sha256")
            if not isinstance(exp_head, str) or len(exp_head) != 64:
                raise ValueError(
                    "Snapshot integrity failure: missing or invalid required 64-hex 'ledger_head_sha256'."
                )
            act_head, act_chain = _compute_ledger_chain(raw_ledger)
            if act_head != exp_head:
                raise ValueError(
                    f"Snapshot ledger hash-chain mismatch (expected head {exp_head[:12]}, got {act_head[:12]})."
                )
            declared_chain = manifest.get("ledger_chain_sha256")
            if not isinstance(declared_chain, list) or declared_chain != act_chain:
                raise ValueError(
                    "Snapshot ledger_chain_sha256 missing or does not match recomputed entry hash chain."
                )

        latest_ledger_sha_by_pose: dict[str, str] = {}
        for le in raw_ledger:
            entry = LedgerEntry(
                step=int(le["step"]),
                timestamp_utc=str(le["timestamp_utc"]),
                pose_id=str(le["pose_id"]),
                parent_id=le.get("parent_id"),
                operation=str(le["operation"]),
                params=dict(le.get("params", {})),
                sha256=str(le["sha256"]),
                n_residues=int(le["n_residues"]),
                chains=tuple(le.get("chains", ())),
                metrics=dict(le.get("metrics", {})),
            )
            ws._ledger.append(entry)
            latest_ledger_sha_by_pose[entry.pose_id] = entry.sha256

        if verify_hashes:
            for row in manifest.get("poses", []):
                pid = str(row["pose_id"])
                row_sha = row.get("sha256")
                if (
                    pid in latest_ledger_sha_by_pose
                    and isinstance(row_sha, str)
                    and row_sha != latest_ledger_sha_by_pose[pid]
                ):
                    raise ValueError(
                        f"Snapshot ledger/pose mismatch for {pid!r}: manifest sha256={row_sha[:12]} "
                        f"!= ledger sha256={latest_ledger_sha_by_pose[pid][:12]}."
                    )
        return ws
