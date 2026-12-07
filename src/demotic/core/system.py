"""Explicit Molecular Systems: States, Conditions, Population Semantics & Backend Declarations.

Distinguishes a **collection of generated structures** (e.g. neural diffusion or BioEmu2 samples
whose frequencies are NOT calibrated thermodynamic probabilities) from a **validated physical
state distribution**, while declaring assay conditions (pH, temperature, ionic strength, construct)
and checking backend chemistry support before running expensive calculations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose

PopulationSource = Literal["unknown", "model_estimated", "experimental_constrained"]


@dataclass(frozen=True)
class AssayCondition:
    """Physical and experimental operating conditions for a molecular state or measurement."""

    ph: float = 7.4
    temperature_k: float = 298.15
    ionic_strength_m: float = 0.15
    buffer: str = "PBS"
    construct_id: str = "wt"
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "ph": self.ph,
            "temperature_k": self.temperature_k,
            "ionic_strength_m": self.ionic_strength_m,
            "buffer": self.buffer,
            "construct_id": self.construct_id,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class MolecularState:
    """Explicit conformational, chemical, and environmental state wrapping a Demotic ``Pose``."""

    state_id: str
    pose: Pose | PredictedComplex
    role: str = "bound"  # e.g. "bound", "apo", "active", "inactive", "endosomal_pH55", "off_target"
    condition: AssayCondition = field(default_factory=AssayCondition)
    protonation_source: str = "default_pH74"
    population_source: PopulationSource = "unknown"
    population_estimate: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.population_estimate is not None:
            p = float(self.population_estimate)
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(
                    f"MolecularState {self.state_id!r} population_estimate must be in [0, 1]; got {self.population_estimate!r}."
                )

    @property
    def raw_pose(self) -> Pose:
        return self.pose.pose if isinstance(self.pose, PredictedComplex) else self.pose

    @property
    def is_thermodynamically_calibrated(self) -> bool:
        """True ONLY when state populations are experimentally constrained (never raw ML sample frequencies)."""
        return (
            self.population_source == "experimental_constrained"
            and self.population_estimate is not None
        )

    def to_dict(self) -> dict[str, object]:
        p = self.raw_pose
        return {
            "state_id": self.state_id,
            "role": self.role,
            "chains": p.chains,
            "n_residues": p.n_residues,
            "n_ligands": len(p.ligand_residues),
            "pose_sha256": hash_pose(p),
            "condition": self.condition.to_dict(),
            "protonation_source": self.protonation_source,
            "population_source": self.population_source,
            "population_estimate": self.population_estimate,
            "is_thermodynamically_calibrated": self.is_thermodynamically_calibrated,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MolecularSystemReport:
    """Audit of a ``MolecularSystem``'s states, chemistry components, and backend compatibility."""

    system_id: str
    n_states: int
    has_ligands: bool
    has_multiple_conditions: bool
    distribution_status: Literal[
        "uncalibrated_structure_collection",
        "model_estimated_ensemble",
        "validated_physical_distribution",
    ]
    backend_support: dict[str, dict[str, object]]
    states: list[dict[str, object]]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "system_id": self.system_id,
            "n_states": self.n_states,
            "has_ligands": self.has_ligands,
            "has_multiple_conditions": self.has_multiple_conditions,
            "distribution_status": self.distribution_status,
            "backend_support": dict(self.backend_support),
            "states": list(self.states),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


class MolecularSystem:
    """Multi-state, condition-aware molecular system container with explicit backend capability checks."""

    def __init__(
        self,
        system_id: str,
        states: Sequence[MolecularState],
        *,
        description: str = "",
    ) -> None:
        if not states:
            raise ValueError("MolecularSystem requires at least one MolecularState.")
        seen_ids: set[str] = set()
        for s in states:
            if s.state_id in seen_ids:
                raise ValueError(
                    f"Duplicate MolecularState state_id {s.state_id!r} in MolecularSystem {system_id!r}."
                )
            seen_ids.add(s.state_id)
        if all(s.is_thermodynamically_calibrated for s in states):
            pop_sum = sum(float(s.population_estimate or 0.0) for s in states)
            if abs(pop_sum - 1.0) > 1e-2:
                raise ValueError(
                    f"Experimentally constrained state populations must sum to ~1.0; got {pop_sum:.4f}."
                )
        self.system_id = str(system_id)
        self.states: tuple[MolecularState, ...] = tuple(states)
        self.description = str(description)

    @property
    def distribution_status(
        self,
    ) -> Literal[
        "uncalibrated_structure_collection",
        "model_estimated_ensemble",
        "validated_physical_distribution",
    ]:
        if all(s.is_thermodynamically_calibrated for s in self.states):
            return "validated_physical_distribution"
        if all(
            s.population_source in ("model_estimated", "experimental_constrained")
            for s in self.states
        ):
            return "model_estimated_ensemble"
        return "uncalibrated_structure_collection"

    def audit(self) -> MolecularSystemReport:
        """Inspect chemical components, condition diversity, distribution status & backend support."""
        has_ligands = any(len(s.raw_pose.ligand_residues) > 0 for s in self.states)
        cond_keys = {
            (
                s.condition.ph,
                s.condition.temperature_k,
                s.condition.ionic_strength_m,
                s.condition.construct_id,
            )
            for s in self.states
        }
        has_multi_cond = len(cond_keys) > 1

        backend_support: dict[str, dict[str, object]] = {
            "tmol_beta2016": {
                "supported": True,
                "notes": "All-atom canonical protein + RosettaGenFF ligands (via prepare_ligands=True).",
            },
            "openmm_ff14sb_gbn2": {
                "supported": not has_ligands,
                "notes": (
                    "Native support for canonical protein complexes."
                    if not has_ligands
                    else "Small-molecule ligands require OpenFF/GAFF parameterization before OpenMM."
                ),
            },
            "mlip_universal": {
                "supported": True,
                "notes": "Element-universal (supports proteins, ligands, metals, non-canonical chemistry).",
            },
            "solvation_asp_grid": {
                "supported": True,
                "notes": "All heavy atoms supported via FreeSASA + 3D water-cavity grid.",
            },
        }

        prov = capture_provenance(
            input_sha256=hash_payload(
                [
                    (
                        s.state_id,
                        hash_pose(s.raw_pose),
                        s.role,
                        s.condition.to_dict(),
                        s.population_source,
                        s.population_estimate,
                    )
                    for s in self.states
                ]
            ),
            parameters={"system_id": self.system_id, "n_states": len(self.states)},
            device=str(self.states[0].raw_pose.device) if self.states else "cpu",
        )
        return MolecularSystemReport(
            system_id=self.system_id,
            n_states=len(self.states),
            has_ligands=has_ligands,
            has_multiple_conditions=has_multi_cond,
            distribution_status=self.distribution_status,
            backend_support=backend_support,
            states=[s.to_dict() for s in self.states],
            provenance=prov,
        )
