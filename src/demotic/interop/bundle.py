"""Unified Cryptographically Sealed Proven-Claim Evaluation Bundle (`demotic.interop.bundle`).

Packages ARAH checkpoint digests + weight recipes + Lean-4 theorem certificates + Demotic oracle
evidence bundles + donor provenance taxonomy + architecture spec into ONE deterministic,
tamper-evident directory verifiable with ``verify_proven_claim_bundle(bundle_dir)``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_json
from demotic.theorems import TheoremCertificate

from .arch import ProteinArchSpec
from .donors import DonorProvenanceRecord
from .oracles import OracleEvidenceBundle, verify_oracle_bundle_digest
from .recipes import (
    ARAH_PINNED_COMMIT,
    CompiledTheoremRecipe,
    FrozenCheckpointSnapshot,
    canonical_sha256,
)

PROVEN_CLAIM_BUNDLE_SCHEMA: str = "demotic.proven_claim_bundle.v1"


@dataclass(frozen=True)
class ProvenClaimBundleReport:
    """Exported auditable proven-claim evaluation bundle metadata."""

    bundle_dir: str
    bundle_id: str
    manifest_path: str
    bundle_sha256: str
    n_oracles: int
    n_oracles_passed: int
    n_theorem_certificates: int
    n_theorem_recipes: int
    n_donors: int
    all_oracles_passed: bool
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PROVEN_CLAIM_BUNDLE_SCHEMA,
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "bundle_dir": self.bundle_dir,
            "bundle_id": self.bundle_id,
            "manifest_path": self.manifest_path,
            "bundle_sha256": self.bundle_sha256,
            "n_oracles": self.n_oracles,
            "n_oracles_passed": self.n_oracles_passed,
            "n_theorem_certificates": self.n_theorem_certificates,
            "n_theorem_recipes": self.n_theorem_recipes,
            "n_donors": self.n_donors,
            "all_oracles_passed": self.all_oracles_passed,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class ProvenClaimVerificationReport:
    """Independent integrity & tamper verification report for a proven-claim bundle."""

    bundle_dir: str
    verified: bool
    manifest_digest_ok: bool
    checked_files: int
    mismatched_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    oracle_digest_failures: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "bundle_dir": self.bundle_dir,
            "verified": self.verified,
            "manifest_digest_ok": self.manifest_digest_ok,
            "checked_files": self.checked_files,
            "mismatched_files": list(self.mismatched_files),
            "missing_files": list(self.missing_files),
            "oracle_digest_failures": list(self.oracle_digest_failures),
            "summary": self.summary,
        }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_proven_claim_bundle(
    output_dir: str | Path,
    *,
    bundle_id: str,
    oracle_bundles: Sequence[OracleEvidenceBundle] = (),
    theorem_certificates: Sequence[TheoremCertificate] = (),
    theorem_recipes: Sequence[CompiledTheoremRecipe] = (),
    checkpoint_snapshot: FrozenCheckpointSnapshot | None = None,
    recipe_export: dict[str, object] | None = None,
    donors: Sequence[DonorProvenanceRecord] = (),
    arch_spec: ProteinArchSpec | None = None,
    benchmark_config: dict[str, object] | None = None,
) -> ProvenClaimBundleReport:
    """Export one self-contained, SHA-256-sealed proven-claim bundle joining ARAH + Lean-4 + Demotic oracles."""
    if not bundle_id or not bundle_id.strip():
        raise ValueError("bundle_id must be non-empty.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Verify every oracle bundle before sealing
    for ob in oracle_bundles:
        if not verify_oracle_bundle_digest(ob):
            raise ValueError(f"Refusing to seal tampered OracleEvidenceBundle {ob.oracle_id!r}.")

    file_hashes: dict[str, str] = {}

    def _write(rel_name: str, payload: Any) -> None:
        p = out / rel_name
        atomic_write_json(p, payload)
        file_hashes[rel_name] = _file_sha256(p)

    oracle_files: list[dict[str, object]] = []
    for idx, ob in enumerate(oracle_bundles):
        rel = f"oracles/{idx:02d}_{ob.oracle_id}.json"
        _write(rel, ob.to_dict())
        oracle_files.append(
            {
                "path": rel,
                "oracle_id": ob.oracle_id,
                "passed": ob.passed,
                "artifact_digest": ob.artifact_digest,
            }
        )

    if theorem_certificates:
        _write("certificates/lean4_certificates.json", [c.to_dict() for c in theorem_certificates])
    if theorem_recipes:
        _write("recipes/theorem_recipes.json", [r.to_dict() for r in theorem_recipes])
    if checkpoint_snapshot is not None:
        _write("checkpoints/arah_snapshot.json", checkpoint_snapshot.to_dict())
    if recipe_export is not None:
        _write("recipes/arah_module_recipes.json", recipe_export)
    if donors:
        _write("donors/donor_taxonomy.json", [d.to_dict() for d in donors])
    if arch_spec is not None:
        _write("arch/protein_arch_spec.json", arch_spec.to_arah_arch_spec())
    if benchmark_config is not None:
        _write("benchmark/config.json", benchmark_config)

    n_passed = sum(1 for ob in oracle_bundles if ob.passed)
    all_passed = all(ob.passed for ob in oracle_bundles)
    manifest_core = {
        "schema_version": PROVEN_CLAIM_BUNDLE_SCHEMA,
        "arah_pinned_commit": ARAH_PINNED_COMMIT,
        "bundle_id": bundle_id,
        "n_oracles": len(oracle_bundles),
        "n_oracles_passed": n_passed,
        "all_oracles_passed": all_passed,
        "n_theorem_certificates": len(theorem_certificates),
        "n_theorem_recipes": len(theorem_recipes),
        "n_donors": len(donors),
        "checkpoint_snapshot_sha256": checkpoint_snapshot.snapshot_sha256 if checkpoint_snapshot else None,
        "arch_sha256": arch_spec.arch_sha256 if arch_spec else None,
        "oracle_summaries": oracle_files,
        "files_sha256": file_hashes,
    }
    bundle_sha = canonical_sha256(manifest_core)
    prov = capture_provenance(
        input_sha256=bundle_sha[:16],
        parameters={"bundle_id": bundle_id, "n_oracles": len(oracle_bundles)},
    )
    manifest = dict(manifest_core)
    manifest["bundle_sha256"] = bundle_sha
    manifest["provenance"] = prov.to_dict()

    manifest_path = out / "proven_claim_manifest.json"
    atomic_write_json(manifest_path, manifest)

    summary = (
        f"Sealed proven-claim bundle `{bundle_id}` ({bundle_sha[:12]}): "
        f"{n_passed}/{len(oracle_bundles)} oracle(s) passed, "
        f"{len(theorem_certificates)} Lean-4 cert(s), {len(theorem_recipes)} theorem recipe(s), "
        f"{len(donors)} donor record(s)."
    )
    return ProvenClaimBundleReport(
        bundle_dir=str(out),
        bundle_id=bundle_id,
        manifest_path=str(manifest_path),
        bundle_sha256=bundle_sha,
        n_oracles=len(oracle_bundles),
        n_oracles_passed=n_passed,
        n_theorem_certificates=len(theorem_certificates),
        n_theorem_recipes=len(theorem_recipes),
        n_donors=len(donors),
        all_oracles_passed=all_passed,
        summary=summary,
        provenance=prov,
    )


def verify_proven_claim_bundle(bundle_dir: str | Path) -> ProvenClaimVerificationReport:
    """Independently verify file SHA-256 digests, manifest digest, and embedded oracle digests."""
    root = Path(bundle_dir)
    mpath = root / "proven_claim_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing proven_claim_manifest.json in {root}.")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("bundle_sha256", ""))
    core = {k: v for k, v in manifest.items() if k not in ("bundle_sha256", "provenance")}
    manifest_ok = canonical_sha256(core) == expected_sha

    files_sha = manifest.get("files_sha256", {})
    missing: list[str] = []
    mismatched: list[str] = []
    oracle_failures: list[str] = []

    for rel, exp in files_sha.items():
        p = root / rel
        if not p.is_file():
            missing.append(str(rel))
            continue
        if _file_sha256(p) != exp:
            mismatched.append(str(rel))

    for osum in manifest.get("oracle_summaries", []):
        rel = osum["path"]
        p = root / rel
        if not p.is_file():
            oracle_failures.append(f"{rel} (missing)")
            continue
        odata = json.loads(p.read_text(encoding="utf-8"))
        # Recompute canonical payload digest directly from stored JSON
        canon = {
            k: odata[k]
            for k in (
                "schema_version",
                "arah_pinned_commit",
                "oracle_id",
                "oracle_version",
                "passed",
                "verdict",
                "sealed_holdout",
                "deterministic_seed",
                "budget_used",
                "budget_limit",
                "input_digest",
                "config_digest",
                "metrics",
                "controls_present",
                "required_controls",
                "certificates",
            )
            if k in odata
        }
        if canonical_sha256(canon) != odata.get("artifact_digest") or odata.get("artifact_digest") != osum.get(
            "artifact_digest"
        ):
            oracle_failures.append(str(rel))

    verified = manifest_ok and not missing and not mismatched and not oracle_failures
    summary = (
        f"Bundle verification {'PASSED' if verified else 'FAILED'}: "
        f"manifest_ok={manifest_ok}, checked={len(files_sha)}, "
        f"missing={len(missing)}, mismatched={len(mismatched)}, oracle_failures={len(oracle_failures)}."
    )
    return ProvenClaimVerificationReport(
        bundle_dir=str(root),
        verified=verified,
        manifest_digest_ok=manifest_ok,
        checked_files=len(files_sha),
        mismatched_files=tuple(mismatched),
        missing_files=tuple(missing),
        oracle_digest_failures=tuple(oracle_failures),
        summary=summary,
    )
