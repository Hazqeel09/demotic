"""DeepSeek + ARAH + Demotic Proven-Claim Interop Layer (`demotic.interop`, Layer 6).

Connects Demotic's domain physics, Lean-4 theorems, and biological oracles cleanly to ARAH
(pinned to commit ``dc5a2b5``) without duplicating ARAH's recipe/claim/ledger internals:
  - ``recipes``: ARAH ``arah-recipe-v1`` export, 100% provenance-coverage audit, hash-pinned
    frozen checkpoint import + zero-drift check, and Lean-4 Theorem -> Recipe compiler.
  - ``oracles``: Versioned, deterministic, digest-sealed domain oracle contracts + ARAH
    ``bind_artifact_claim`` bridge payload generator.
  - ``donors``: Explicit ``written/imported/fitted/trained`` donor taxonomy + frozen, cached,
    budgeted, leakage-audited ``FeatureDonor`` contract for PLM/MSA retrieval.
  - ``arch``: Content-addressed declarative ``ProteinArchSpec`` DAG & matched-capacity diffing.
  - ``bundle``: Cryptographically sealed, independently verifiable proven-claim evaluation bundles.
"""

from .arch import (
    ArchComparisonReport,
    ProteinArchBlock,
    ProteinArchSpec,
    ProteinBlockKind,
    compare_arch_specs,
)
from .bundle import (
    DEFECT_ATTESTATION_SCHEMA,
    PROVEN_CLAIM_BUNDLE_SCHEMA,
    DefectAttestation,
    DefectSeverity,
    ProvenClaimBundleReport,
    ProvenClaimVerificationReport,
    export_proven_claim_bundle,
    sign_defect_attestation,
    verify_defect_attestation,
    verify_proven_claim_bundle,
)
from .chaperone import (
    ChaperoneBlockAdapter,
    ChaperoneRuntimeInfo,
    detect_chaperone_runtime,
    from_chaperone_handler,
    to_chaperone_handler,
    to_chaperone_records,
    wrap_as_chaperone_step,
)
from .donors import (
    CANONICAL_DONOR_CATALOG,
    CachedFeatureDonor,
    DonorProvenanceRecord,
    FeatureBundle,
    FeatureDonorSpec,
    FeatureLeakageReport,
    FeatureModality,
    ModelOriginClass,
    audit_feature_leakage,
)
from .oracles import (
    ORACLE_REGISTRY,
    ORACLE_SCHEMA_VERSION,
    OracleEvidenceBundle,
    OracleId,
    OracleRegistryEntry,
    run_domain_oracle,
    verify_oracle_bundle_digest,
)
from .recipes import (
    ARAH_PINNED_COMMIT,
    ARAH_RECIPE_FORMAT,
    CompiledTheoremRecipe,
    ExportedArahRecipe,
    FrozenCheckpointSnapshot,
    ParameterProvenanceSpec,
    ParameterRole,
    ProvenanceCoverageReport,
    WeightBasis,
    audit_provenance_coverage,
    canonical_json_dumps,
    canonical_sha256,
    compile_theorem_to_arah_recipe,
    export_module_to_arah_recipes,
    import_arah_checkpoint,
    tensor_content_digest,
    verify_no_weight_drift,
)

__all__ = [
    "ARAH_PINNED_COMMIT",
    "ARAH_RECIPE_FORMAT",
    "CANONICAL_DONOR_CATALOG",
    "DEFECT_ATTESTATION_SCHEMA",
    "ORACLE_REGISTRY",
    "ORACLE_SCHEMA_VERSION",
    "PROVEN_CLAIM_BUNDLE_SCHEMA",
    "ArchComparisonReport",
    "CachedFeatureDonor",
    "ChaperoneBlockAdapter",
    "ChaperoneRuntimeInfo",
    "CompiledTheoremRecipe",
    "DefectAttestation",
    "DefectSeverity",
    "DonorProvenanceRecord",
    "ExportedArahRecipe",
    "FeatureBundle",
    "FeatureDonorSpec",
    "FeatureLeakageReport",
    "FeatureModality",
    "FrozenCheckpointSnapshot",
    "ModelOriginClass",
    "OracleEvidenceBundle",
    "OracleId",
    "OracleRegistryEntry",
    "ParameterProvenanceSpec",
    "ParameterRole",
    "ProteinArchBlock",
    "ProteinArchSpec",
    "ProteinBlockKind",
    "ProvenClaimBundleReport",
    "ProvenClaimVerificationReport",
    "ProvenanceCoverageReport",
    "WeightBasis",
    "audit_feature_leakage",
    "audit_provenance_coverage",
    "canonical_json_dumps",
    "canonical_sha256",
    "compare_arch_specs",
    "compile_theorem_to_arah_recipe",
    "detect_chaperone_runtime",
    "export_module_to_arah_recipes",
    "export_proven_claim_bundle",
    "from_chaperone_handler",
    "import_arah_checkpoint",
    "run_domain_oracle",
    "sign_defect_attestation",
    "tensor_content_digest",
    "to_chaperone_handler",
    "to_chaperone_records",
    "verify_defect_attestation",
    "verify_no_weight_drift",
    "verify_oracle_bundle_digest",
    "verify_proven_claim_bundle",
    "wrap_as_chaperone_step",
]
