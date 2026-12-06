"""Typed Protein Architecture Spec Exporter & Matched-Capacity Parameter Accounting (`demotic.interop.arch`).

Emits content-addressed declarative protein architecture DAGs consumable by DeepSeek and ARAH ``ARCH``,
with strict separation of ``active_params``, ``train_only_params``, and ``external_teacher_params``
so matched-capacity shootouts never hide external teacher parameter counts (like Aegis v9's 651M ESM-2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .donors import ModelOriginClass
from .recipes import ARAH_PINNED_COMMIT, canonical_sha256

ProteinBlockKind = Literal[
    "engram_stem",
    "rope_transformer",
    "pairformer",
    "axial_pair_trunk",
    "ipa_decoder",
    "se3_flow",
    "msa_encoder",
    "plm_adapter",
    "contact_head",
    "confidence_head",
    "kinematics_circuit",
    "custom",
]


@dataclass(frozen=True)
class ProteinArchBlock:
    """Single typed block inside a declarative protein architecture DAG."""

    block_id: str
    kind: ProteinBlockKind
    origin_class: ModelOriginClass
    n_params: int
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    train_only: bool = False
    external_teacher: bool = False
    config: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.block_id or not self.block_id.strip():
            raise ValueError("ProteinArchBlock.block_id must be non-empty.")
        if self.n_params < 0:
            raise ValueError(
                f"Block {self.block_id!r}: n_params must be >= 0, got {self.n_params}."
            )
        if self.train_only and self.external_teacher:
            # Allowed (e.g. offline teacher distillation), keep explicit accounting
            pass

    def to_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "kind": self.kind,
            "origin_class": self.origin_class,
            "n_params": self.n_params,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "train_only": self.train_only,
            "external_teacher": self.external_teacher,
            "config": dict(self.config),
        }


@dataclass(frozen=True)
class ProteinArchSpec:
    """Content-addressed protein architecture DAG with complete honest parameter accounting."""

    arch_name: str
    version: str
    blocks: tuple[ProteinArchBlock, ...]
    modalities: tuple[str, ...] = ("protein",)
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.arch_name or not self.arch_name.strip():
            raise ValueError("ProteinArchSpec.arch_name must be non-empty.")
        if not self.blocks:
            raise ValueError("ProteinArchSpec requires at least one block.")
        seen: set[str] = set()
        for b in self.blocks:
            if b.block_id in seen:
                raise ValueError(
                    f"Duplicate block_id {b.block_id!r} in ProteinArchSpec {self.arch_name!r}."
                )
            seen.add(b.block_id)

    @property
    def owned_total_params(self) -> int:
        return sum(b.n_params for b in self.blocks if not b.external_teacher)

    @property
    def active_inference_params(self) -> int:
        return sum(b.n_params for b in self.blocks if not b.train_only and not b.external_teacher)

    @property
    def train_only_params(self) -> int:
        return sum(b.n_params for b in self.blocks if b.train_only and not b.external_teacher)

    @property
    def external_teacher_params(self) -> int:
        return sum(b.n_params for b in self.blocks if b.external_teacher)

    @property
    def true_runtime_params(self) -> int:
        return self.active_inference_params + sum(
            b.n_params for b in self.blocks if b.external_teacher and not b.train_only
        )

    @property
    def zero_teacher_standalone(self) -> bool:
        return all(not (b.external_teacher and not b.train_only) for b in self.blocks)

    @property
    def arch_sha256(self) -> str:
        return canonical_sha256(
            {
                "arch_name": self.arch_name,
                "version": self.version,
                "modalities": list(self.modalities),
                "blocks": [b.to_dict() for b in self.blocks],
            }
        )

    def to_arah_arch_spec(self) -> dict[str, object]:
        """Export ARAH ``ARCH``-compatible JSON DAG with honest parameter accounting."""
        return {
            "schema_version": "demotic.arah_arch_spec.v1",
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "arch_name": self.arch_name,
            "version": self.version,
            "arch_sha256": self.arch_sha256,
            "modalities": list(self.modalities),
            "parameter_accounting": {
                "owned_total_params": self.owned_total_params,
                "active_inference_params": self.active_inference_params,
                "train_only_params": self.train_only_params,
                "external_teacher_params": self.external_teacher_params,
                "true_runtime_params": self.true_runtime_params,
                "zero_teacher_standalone": self.zero_teacher_standalone,
            },
            "blocks": [b.to_dict() for b in self.blocks],
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ArchComparisonReport:
    """Structural diff and matched-capacity check between two ``ProteinArchSpec`` DAGs."""

    baseline_name: str
    candidate_name: str
    added_blocks: tuple[str, ...]
    removed_blocks: tuple[str, ...]
    modified_blocks: tuple[str, ...]
    runtime_param_ratio: float
    matched_capacity: bool
    capacity_tolerance_pct: float
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "added_blocks": list(self.added_blocks),
            "removed_blocks": list(self.removed_blocks),
            "modified_blocks": list(self.modified_blocks),
            "runtime_param_ratio": round(self.runtime_param_ratio, 4),
            "matched_capacity": self.matched_capacity,
            "capacity_tolerance_pct": self.capacity_tolerance_pct,
            "summary": self.summary,
        }


def compare_arch_specs(
    baseline: ProteinArchSpec,
    candidate: ProteinArchSpec,
    *,
    capacity_tolerance_pct: float = 10.0,
) -> ArchComparisonReport:
    """Diff two protein architectures and verify whether a shootout is genuinely capacity-matched."""
    if capacity_tolerance_pct < 0.0:
        raise ValueError(f"capacity_tolerance_pct must be >= 0, got {capacity_tolerance_pct}.")
    b_map = {b.block_id: b for b in baseline.blocks}
    c_map = {b.block_id: b for b in candidate.blocks}
    added = tuple(sorted(set(c_map) - set(b_map)))
    removed = tuple(sorted(set(b_map) - set(c_map)))
    modified = tuple(
        sorted(
            bid for bid in (set(b_map) & set(c_map)) if b_map[bid].to_dict() != c_map[bid].to_dict()
        )
    )
    b_rt = max(baseline.true_runtime_params, 1)
    c_rt = max(candidate.true_runtime_params, 1)
    ratio = c_rt / b_rt
    matched = abs(ratio - 1.0) * 100.0 <= float(capacity_tolerance_pct)
    summary = (
        f"Arch diff `{baseline.arch_name}` -> `{candidate.arch_name}`: "
        f"+{len(added)}/-{len(removed)}/~{len(modified)} blocks, "
        f"true_runtime_params {baseline.true_runtime_params:,} -> {candidate.true_runtime_params:,} "
        f"({ratio:.2f}x; matched_capacity={matched} within +/-{capacity_tolerance_pct:.1f}%)."
    )
    return ArchComparisonReport(
        baseline_name=baseline.arch_name,
        candidate_name=candidate.arch_name,
        added_blocks=added,
        removed_blocks=removed,
        modified_blocks=modified,
        runtime_param_ratio=ratio,
        matched_capacity=matched,
        capacity_tolerance_pct=float(capacity_tolerance_pct),
        summary=summary,
    )
