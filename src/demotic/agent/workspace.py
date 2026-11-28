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
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.ledger(), indent=2), encoding="utf-8")
        return out
