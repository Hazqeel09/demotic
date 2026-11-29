"""Stateful pose handle registry and SHA-256 provenance ledger for AI agents.

Keeps heavy 3D atomic structures out of LLM context windows by assigning compact
handles (e.g. ``'2ptc_wt'``, ``'p2'``) while recording an immutable parent->child
experiment provenance DAG with SHA-256 coordinate checksums.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import hash_pose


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


class AgentWorkspace:
    """In-memory handle registry + provenance ledger enabling safe multi-turn agentic workflows."""

    def __init__(self, *, default_device: str = "auto") -> None:
        self.default_device = default_device
        self._poses: dict[str, Pose] = {}
        self._predictions: dict[str, PredictedComplex] = {}
        self._ledger: list[LedgerEntry] = []
        self._counter = 0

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
        params: dict[str, object] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> LedgerEntry:
        """Store a ``Pose`` (or ``PredictedComplex``) under a unique handle and append a SHA-256 record."""
        pred_obj: PredictedComplex | None = pose if isinstance(pose, PredictedComplex) else None
        raw_pose = pose.pose if pred_obj is not None else pose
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
            raise KeyError(
                f"Unknown pose_id {pose_id!r}. Available pose handles: {avail}."
            )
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

        return atomic_write_json(path, self.ledger())

    def save_snapshot(self, directory: str | Path) -> Path:
        """Persist the entire workspace (all Poses, ligands, PredictedComplex arrays, and SHA-256 ledger) atomically."""
        import numpy as np

        from demotic.core.utils import atomic_write_json

        snap_dir = Path(directory)
        poses_dir = snap_dir / "poses"
        preds_dir = snap_dir / "predictions"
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
                    np.savez_compressed(npz_path, **arrays)
                pred_meta = {
                    "source": pred.source,
                    "iptm": pred.iptm,
                    "ptm": pred.ptm,
                    "confidence_score": pred.confidence_score,
                    "chain_pair_iptm": pred.chain_pair_iptm,
                    "metadata": pred.metadata,
                    "has_arrays": bool(arrays),
                }
                atomic_write_json(preds_dir / f"{pid}.json", pred_meta)
            pose_manifest.append(entry_meta)

        manifest = {
            "schema_version": 2,
            "default_device": str(self.default_device),
            "counter": self._counter,
            "poses": pose_manifest,
            "ledger": self.ledger(),
        }
        atomic_write_json(snap_dir / "workspace.json", manifest)
        return snap_dir

    @classmethod
    def load_snapshot(
        cls,
        directory: str | Path,
        *,
        device: str | None = None,
    ) -> AgentWorkspace:
        """Restore a durable ``AgentWorkspace`` snapshot (poses, ligands, confidence arrays & provenance DAG)."""
        import numpy as np

        snap_dir = Path(directory)
        manifest_path = snap_dir / "workspace.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Workspace snapshot manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dev = device if device is not None else manifest.get("default_device", "auto")
        ws = cls(default_device=dev)
        ws._counter = int(manifest.get("counter", 0))

        for row in manifest.get("poses", []):
            pid = str(row["pose_id"])
            struct_path = snap_dir / str(row["structure_file"])
            has_ligs = bool(row.get("has_ligands", False))
            pose = Pose.from_file(
                struct_path,
                device=dev,
                prepare_ligands=has_ligs,
                name=pid,
            )
            ws._poses[pid] = pose
            if row.get("has_prediction"):
                pmeta_path = snap_dir / "predictions" / f"{pid}.json"
                pmeta = json.loads(pmeta_path.read_text(encoding="utf-8"))
                pae = None
                plddt = None
                npz_path = snap_dir / "predictions" / f"{pid}.npz"
                if pmeta.get("has_arrays") and npz_path.is_file():
                    data = np.load(npz_path)
                    if "pae" in data:
                        pae = data["pae"]
                    if "plddt" in data:
                        plddt = data["plddt"]
                ws._predictions[pid] = PredictedComplex(
                    pose=pose,
                    pae=pae,
                    plddt=plddt,
                    source=str(pmeta.get("source", "snapshot")),
                    iptm=pmeta.get("iptm"),
                    ptm=pmeta.get("ptm"),
                    confidence_score=pmeta.get("confidence_score"),
                    chain_pair_iptm=dict(pmeta.get("chain_pair_iptm", {})),
                    metadata=dict(pmeta.get("metadata", {})),
                )

        for le in manifest.get("ledger", []):
            ws._ledger.append(
                LedgerEntry(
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
            )
        return ws
