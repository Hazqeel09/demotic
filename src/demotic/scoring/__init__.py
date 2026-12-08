"""Dual-physics scoring (tmol beta2016 + OpenMM AMBER/GBn2), MLIPs, restraints, and CUDA noise floor."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .batched_engine import (
        BatchedPhysicsEngine,
        BatchedPhysicsReport,
        BatchedScoreEntry,
        CapturedGraphVerification,
        NativeConstraintSpec,
        batch_interface_ddg,
        batch_score_poses,
    )
    from .determinism import (
        CPU_CROSS_THREAD_NOISE_FLOOR_REU_PER_1K_ATOMS,
        CUDA_SCATTER_NONDETERMINISTIC_TERMS,
        CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS,
        cpu_batch_noise_floor_reu,
        cpu_cross_thread_noise_floor_reu,
        cuda_interface_noise_floor_reu,
        cuda_score_noise_floor_reu,
    )
    from .mlip import (
        EV_TO_KCAL_MOL,
        AnalyticalNonbondedBackend,
        ASECalculatorBackend,
        ConservativeForceAuditReport,
        HyFFBackend,
        MLIPBackend,
        MLIPBindingReport,
        MLIPRawOutput,
        MLIPScoreFunction,
        MLIPScoreReport,
        MultiFidelityMLIPReport,
        TorchCallableMLIPBackend,
        audit_conservative_forces,
        discover_mlip_backends,
        evaluate_multifidelity_mlip,
    )
    from .multimodal_terms import (
        MetalNAPhysicsReport,
        MetalSiteEnergy,
        NucleicAcidResidueStrain,
        analyze_metal_and_na_physics,
    )
    from .openmm_scoring import OpenMMEnergyBreakdown, OpenMMScoreFunction
    from .restraints import (
        DihedralRestraint,
        FlatBottomDistanceRestraint,
        HarmonicCoordinateRestraint,
        HarmonicDistanceRestraint,
        Restraint,
        RestraintSet,
    )
    from .score_function import (
        DifferentiableEnergyModule,
        ScoreBreakdown,
        ScoreFunction,
        get_fa_scorefxn,
    )

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "batched_engine",
        "determinism",
        "mlip",
        "multimodal_terms",
        "openmm_scoring",
        "restraints",
        "score_function",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BatchedPhysicsEngine": ("demotic.scoring.batched_engine", "BatchedPhysicsEngine"),
    "BatchedPhysicsReport": ("demotic.scoring.batched_engine", "BatchedPhysicsReport"),
    "BatchedScoreEntry": ("demotic.scoring.batched_engine", "BatchedScoreEntry"),
    "CapturedGraphVerification": ("demotic.scoring.batched_engine", "CapturedGraphVerification"),
    "NativeConstraintSpec": ("demotic.scoring.batched_engine", "NativeConstraintSpec"),
    "batch_interface_ddg": ("demotic.scoring.batched_engine", "batch_interface_ddg"),
    "batch_score_poses": ("demotic.scoring.batched_engine", "batch_score_poses"),
    "MetalNAPhysicsReport": ("demotic.scoring.multimodal_terms", "MetalNAPhysicsReport"),
    "MetalSiteEnergy": ("demotic.scoring.multimodal_terms", "MetalSiteEnergy"),
    "NucleicAcidResidueStrain": ("demotic.scoring.multimodal_terms", "NucleicAcidResidueStrain"),
    "analyze_metal_and_na_physics": (
        "demotic.scoring.multimodal_terms",
        "analyze_metal_and_na_physics",
    ),
    "CPU_CROSS_THREAD_NOISE_FLOOR_REU_PER_1K_ATOMS": (
        "demotic.scoring.determinism",
        "CPU_CROSS_THREAD_NOISE_FLOOR_REU_PER_1K_ATOMS",
    ),
    "CUDA_SCATTER_NONDETERMINISTIC_TERMS": (
        "demotic.scoring.determinism",
        "CUDA_SCATTER_NONDETERMINISTIC_TERMS",
    ),
    "CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS": (
        "demotic.scoring.determinism",
        "CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS",
    ),
    "cpu_batch_noise_floor_reu": (
        "demotic.scoring.determinism",
        "cpu_batch_noise_floor_reu",
    ),
    "cpu_cross_thread_noise_floor_reu": (
        "demotic.scoring.determinism",
        "cpu_cross_thread_noise_floor_reu",
    ),
    "cuda_interface_noise_floor_reu": (
        "demotic.scoring.determinism",
        "cuda_interface_noise_floor_reu",
    ),
    "cuda_score_noise_floor_reu": ("demotic.scoring.determinism", "cuda_score_noise_floor_reu"),
    "EV_TO_KCAL_MOL": ("demotic.scoring.mlip", "EV_TO_KCAL_MOL"),
    "ASECalculatorBackend": ("demotic.scoring.mlip", "ASECalculatorBackend"),
    "AnalyticalNonbondedBackend": ("demotic.scoring.mlip", "AnalyticalNonbondedBackend"),
    "ConservativeForceAuditReport": ("demotic.scoring.mlip", "ConservativeForceAuditReport"),
    "HyFFBackend": ("demotic.scoring.mlip", "HyFFBackend"),
    "MLIPBackend": ("demotic.scoring.mlip", "MLIPBackend"),
    "MLIPBindingReport": ("demotic.scoring.mlip", "MLIPBindingReport"),
    "MLIPRawOutput": ("demotic.scoring.mlip", "MLIPRawOutput"),
    "MLIPScoreFunction": ("demotic.scoring.mlip", "MLIPScoreFunction"),
    "MLIPScoreReport": ("demotic.scoring.mlip", "MLIPScoreReport"),
    "MultiFidelityMLIPReport": ("demotic.scoring.mlip", "MultiFidelityMLIPReport"),
    "TorchCallableMLIPBackend": ("demotic.scoring.mlip", "TorchCallableMLIPBackend"),
    "audit_conservative_forces": ("demotic.scoring.mlip", "audit_conservative_forces"),
    "discover_mlip_backends": ("demotic.scoring.mlip", "discover_mlip_backends"),
    "evaluate_multifidelity_mlip": ("demotic.scoring.mlip", "evaluate_multifidelity_mlip"),
    "OpenMMEnergyBreakdown": ("demotic.scoring.openmm_scoring", "OpenMMEnergyBreakdown"),
    "OpenMMScoreFunction": ("demotic.scoring.openmm_scoring", "OpenMMScoreFunction"),
    "DihedralRestraint": ("demotic.scoring.restraints", "DihedralRestraint"),
    "FlatBottomDistanceRestraint": ("demotic.scoring.restraints", "FlatBottomDistanceRestraint"),
    "HarmonicCoordinateRestraint": ("demotic.scoring.restraints", "HarmonicCoordinateRestraint"),
    "HarmonicDistanceRestraint": ("demotic.scoring.restraints", "HarmonicDistanceRestraint"),
    "Restraint": ("demotic.scoring.restraints", "Restraint"),
    "RestraintSet": ("demotic.scoring.restraints", "RestraintSet"),
    "DifferentiableEnergyModule": ("demotic.scoring.score_function", "DifferentiableEnergyModule"),
    "ScoreBreakdown": ("demotic.scoring.score_function", "ScoreBreakdown"),
    "ScoreFunction": ("demotic.scoring.score_function", "ScoreFunction"),
    "get_fa_scorefxn": ("demotic.scoring.score_function", "get_fa_scorefxn"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"demotic.scoring.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'demotic.scoring' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))


__all__ = [
    "BatchedPhysicsEngine",
    "BatchedPhysicsReport",
    "BatchedScoreEntry",
    "CPU_CROSS_THREAD_NOISE_FLOOR_REU_PER_1K_ATOMS",
    "CUDA_SCATTER_NONDETERMINISTIC_TERMS",
    "CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS",
    "CapturedGraphVerification",
    "EV_TO_KCAL_MOL",
    "ASECalculatorBackend",
    "AnalyticalNonbondedBackend",
    "ConservativeForceAuditReport",
    "DihedralRestraint",
    "DifferentiableEnergyModule",
    "FlatBottomDistanceRestraint",
    "HarmonicCoordinateRestraint",
    "HarmonicDistanceRestraint",
    "HyFFBackend",
    "MLIPBackend",
    "MLIPBindingReport",
    "MLIPRawOutput",
    "MLIPScoreFunction",
    "MLIPScoreReport",
    "MetalNAPhysicsReport",
    "MetalSiteEnergy",
    "MultiFidelityMLIPReport",
    "NativeConstraintSpec",
    "NucleicAcidResidueStrain",
    "OpenMMEnergyBreakdown",
    "OpenMMScoreFunction",
    "Restraint",
    "RestraintSet",
    "ScoreBreakdown",
    "ScoreFunction",
    "TorchCallableMLIPBackend",
    "analyze_metal_and_na_physics",
    "audit_conservative_forces",
    "batch_interface_ddg",
    "batch_score_poses",
    "cpu_batch_noise_floor_reu",
    "cpu_cross_thread_noise_floor_reu",
    "cuda_interface_noise_floor_reu",
    "cuda_score_noise_floor_reu",
    "discover_mlip_backends",
    "evaluate_multifidelity_mlip",
    "get_fa_scorefxn",
]
