"""Core macromolecular representations and structure I/O."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES: frozenset[str] = frozenset({
    "adapters",
    "batch",
    "evidence",
    "io",
    "pose",
    "prep",
    "provenance",
    "system",
    "utils",
})

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AssayCondition": ("demotic.core.system", "AssayCondition"),
    "CANONICAL_PKA_ACIDIC": ("demotic.core.utils", "CANONICAL_PKA_ACIDIC"),
    "CANONICAL_PKA_BASIC": ("demotic.core.utils", "CANONICAL_PKA_BASIC"),
    "CANONICAL_PKA_CTERM": ("demotic.core.utils", "CANONICAL_PKA_CTERM"),
    "CANONICAL_PKA_NTERM": ("demotic.core.utils", "CANONICAL_PKA_NTERM"),
    "ClaimStatus": ("demotic.core.evidence", "ClaimStatus"),
    "ClaimTier": ("demotic.core.evidence", "ClaimTier"),
    "EvidenceAuditReport": ("demotic.core.evidence", "EvidenceAuditReport"),
    "EvidenceClaim": ("demotic.core.evidence", "EvidenceClaim"),
    "EvidenceKind": ("demotic.core.evidence", "EvidenceKind"),
    "METHOD_PROVENANCE_REGISTRY": ("demotic.core.evidence", "METHOD_PROVENANCE_REGISTRY"),
    "MethodFidelity": ("demotic.core.evidence", "MethodFidelity"),
    "MethodProvenance": ("demotic.core.evidence", "MethodProvenance"),
    "MolecularState": ("demotic.core.system", "MolecularState"),
    "MolecularSystem": ("demotic.core.system", "MolecularSystem"),
    "MolecularSystemReport": ("demotic.core.system", "MolecularSystemReport"),
    "PopulationSource": ("demotic.core.system", "PopulationSource"),
    "Pose": ("demotic.core.pose", "Pose"),
    "PoseBatch": ("demotic.core.batch", "PoseBatch"),
    "PredictedComplex": ("demotic.core.adapters", "PredictedComplex"),
    "PredictionScope": ("demotic.core.evidence", "PredictionScope"),
    "ProvenanceStamp": ("demotic.core.provenance", "ProvenanceStamp"),
    "ScopedPredictionReport": ("demotic.core.evidence", "ScopedPredictionReport"),
    "SelfProvenanceAuditReport": ("demotic.core.evidence", "SelfProvenanceAuditReport"),
    "StructurePrepReport": ("demotic.core.prep", "StructurePrepReport"),
    "ValidationScope": ("demotic.core.evidence", "ValidationScope"),
    "atom_array_to_pdb_string": ("demotic.core.io", "atom_array_to_pdb_string"),
    "atomic_write_json": ("demotic.core.utils", "atomic_write_json"),
    "atomic_write_text": ("demotic.core.utils", "atomic_write_text"),
    "audit_demotic_self_provenance": ("demotic.core.evidence", "audit_demotic_self_provenance"),
    "audit_evidence_claims": ("demotic.core.evidence", "audit_evidence_claims"),
    "capture_provenance": ("demotic.core.provenance", "capture_provenance"),
    "classify_claim_tier": ("demotic.core.evidence", "classify_claim_tier"),
    "clean_atom_array": ("demotic.core.io", "clean_atom_array"),
    "get_git_state": ("demotic.core.provenance", "get_git_state"),
    "get_method_provenance": ("demotic.core.evidence", "get_method_provenance"),
    "hash_file": ("demotic.core.provenance", "hash_file"),
    "hash_payload": ("demotic.core.provenance", "hash_payload"),
    "hash_pose": ("demotic.core.provenance", "hash_pose"),
    "hash_poses": ("demotic.core.provenance", "hash_poses"),
    "is_gzip_file": ("demotic.core.io", "is_gzip_file"),
    "load_alphafold_complex": ("demotic.core.adapters", "load_alphafold_complex"),
    "load_atom_array": ("demotic.core.io", "load_atom_array"),
    "load_atom_array_from_string": ("demotic.core.io", "load_atom_array_from_string"),
    "load_boltz_complex": ("demotic.core.adapters", "load_boltz_complex"),
    "load_chai_complex": ("demotic.core.adapters", "load_chai_complex"),
    "parse_epitope_spec": ("demotic.core.utils", "parse_epitope_spec"),
    "parse_interface_spec": ("demotic.core.utils", "parse_interface_spec"),
    "prepare_structure": ("demotic.core.prep", "prepare_structure"),
    "residue_charge_at_ph": ("demotic.core.utils", "residue_charge_at_ph"),
    "sanitize_json_value": ("demotic.core.utils", "sanitize_json_value"),
    "warmup_demotic": ("demotic.core.pose", "warmup_demotic"),
    "wilson_ci95": ("demotic.core.utils", "wilson_ci95"),
    "write_atom_array": ("demotic.core.io", "write_atom_array"),
}

__all__ = [
    "AssayCondition",
    "CANONICAL_PKA_ACIDIC",
    "CANONICAL_PKA_BASIC",
    "CANONICAL_PKA_CTERM",
    "CANONICAL_PKA_NTERM",
    "ClaimStatus",
    "ClaimTier",
    "EvidenceAuditReport",
    "EvidenceClaim",
    "EvidenceKind",
    "METHOD_PROVENANCE_REGISTRY",
    "MethodFidelity",
    "MethodProvenance",
    "MolecularState",
    "MolecularSystem",
    "MolecularSystemReport",
    "PopulationSource",
    "Pose",
    "PoseBatch",
    "PredictedComplex",
    "PredictionScope",
    "ProvenanceStamp",
    "ScopedPredictionReport",
    "SelfProvenanceAuditReport",
    "StructurePrepReport",
    "ValidationScope",
    "atom_array_to_pdb_string",
    "atomic_write_json",
    "atomic_write_text",
    "audit_demotic_self_provenance",
    "audit_evidence_claims",
    "capture_provenance",
    "classify_claim_tier",
    "clean_atom_array",
    "get_git_state",
    "get_method_provenance",
    "hash_file",
    "hash_payload",
    "hash_pose",
    "hash_poses",
    "is_gzip_file",
    "load_alphafold_complex",
    "load_atom_array",
    "load_atom_array_from_string",
    "load_boltz_complex",
    "load_chai_complex",
    "parse_epitope_spec",
    "parse_interface_spec",
    "prepare_structure",
    "residue_charge_at_ph",
    "sanitize_json_value",
    "warmup_demotic",
    "wilson_ci95",
    "write_atom_array",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"demotic.core.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'demotic.core' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
