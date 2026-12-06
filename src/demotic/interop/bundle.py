"""Unified Cryptographically Sealed Proven-Claim Evaluation Bundle (`demotic.interop.bundle`).

Packages ARAH checkpoint digests + weight recipes + Lean-4 theorem certificates + Demotic oracle
evidence bundles + donor provenance taxonomy + architecture spec into ONE deterministic,
tamper-evident directory verifiable with ``verify_proven_claim_bundle(bundle_dir)``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from demotic.core.crypto import (
    KNOWN_INTEGRITY_MODES,
    IntegrityMode,
    VerificationStatus,
    canonical_json_bytes,
    compute_verification_status,
    ed25519_public_key_from_private,
    resolve_ed25519_private_key,
    resolve_ed25519_public_key,
    seal_bytes,
    sign_dsse_envelope,
    verify_dsse_envelope,
    verify_sealed_bytes,
)
from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_json
from demotic.theorems import (
    THEOREM_CERT_CRYPTO_DOMAIN,
    TheoremCertificate,
    attest_theorem_certificate,
    verify_theorem_certificate_provenance,
)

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
CLAIM_BUNDLE_CRYPTO_DOMAIN: str = "demotic.claim_bundle.v1"
DEFECT_ATTESTATION_SCHEMA: str = "demotic.defect_attestation.v1"
DEFECT_ATTESTATION_CRYPTO_DOMAIN: str = "demotic.defect_attestation.v1"
DefectSeverity = Literal["P0", "P1", "P2", "P3"]


@dataclass(frozen=True)
class ProvenClaimBundleReport(DemoticReport):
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
    n_attested_certificates: int = 0
    n_unattested_certificates: int = 0
    all_certificates_attested: bool = True
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    verification_status: VerificationStatus = "integrity_only"
    bundle_hmac_sha256: str | None = None
    dsse_envelope: dict[str, object] | None = None
    schema_version: str = PROVEN_CLAIM_BUNDLE_SCHEMA
    arah_pinned_commit: str = ARAH_PINNED_COMMIT
    provenance: ProvenanceStamp | None = None


@dataclass(frozen=True)
class ProvenClaimVerificationReport(DemoticReport):
    """Independent integrity & Ed25519/HMAC verification report for a proven-claim bundle."""

    bundle_dir: str
    verified: bool
    manifest_digest_ok: bool
    checked_files: int
    mismatched_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    oracle_digest_failures: tuple[str, ...]
    summary: str
    certificate_failures: tuple[str, ...] = ()
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    verification_status: VerificationStatus = "integrity_only"
    cryptographically_attested: bool = False


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_contained(root: Path, rel: str) -> Path | None:
    """Resolve a relative manifest path strictly inside ``root`` (blocks absolute paths & ``..``)."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    p = Path(rel)
    if p.is_absolute():
        return None
    base = root.resolve()
    target = (base / p).resolve()
    if not target.is_relative_to(base):
        return None
    return target


def _verify_and_attest_certificates(
    certs: Sequence[TheoremCertificate],
    *,
    ed25519_private_key: str | bytes | None,
    ed25519_public_key: str | bytes | None,
    require_attested: bool,
    boundary_name: str,
    context_tag: str,
) -> list[TheoremCertificate]:
    """MS-13 trust boundary: verify content/Lean provenance, auto-attest when signing key present, and enforce Ed25519 attestation."""
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    ed_pub = resolve_ed25519_public_key(ed25519_public_key)
    if ed_pub is None and ed_priv is not None:
        ed_pub = ed25519_public_key_from_private(ed_priv)

    prepared: list[TheoremCertificate] = []
    for cert in certs:
        if not verify_theorem_certificate_provenance(cert, require_attested=False):
            raise ValueError(
                f"Refusing to seal tampered TheoremCertificate {cert.theorem_id!r} in {boundary_name}."
            )
        cur = cert
        if cur.dsse_envelope is None and ed_priv is not None:
            cur = attest_theorem_certificate(
                cur,
                ed25519_private_key=ed_priv,
                metric_id=context_tag,
            )
        if require_attested and not verify_theorem_certificate_provenance(
            cur,
            ed25519_public_key=ed_pub,
            require_attested=True,
        ):
                raise ValueError(
                    f"Refusing to seal unattested TheoremCertificate {cur.theorem_id!r} in {boundary_name} "
                    "(MS-13 trust boundary: require_attested_certificates=True). Pass `ed25519_private_key` "
                    "to auto-attest, pass `ed25519_public_key` to verify an already-attested certificate, "
                    "or pass `require_attested_certificates=False` explicitly for integrity-only archival."
                )
        prepared.append(cur)
    return prepared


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
    signing_key: str | bytes | None = None,
    ed25519_private_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_attested_certificates: bool = True,
) -> ProvenClaimBundleReport:
    """Export one self-contained, cryptographically sealed proven-claim bundle joining ARAH + Lean-4 + Demotic oracles."""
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

    prepared_certs: list[TheoremCertificate] = []
    if theorem_certificates:
        prepared_certs = _verify_and_attest_certificates(
            theorem_certificates,
            ed25519_private_key=ed25519_private_key,
            ed25519_public_key=ed25519_public_key,
            require_attested=require_attested_certificates,
            boundary_name="proven claim bundle",
            context_tag=f"bundle:{bundle_id}",
        )
        _write("certificates/lean4_certificates.json", [c.to_dict() for c in prepared_certs])
    n_attested_certs = sum(1 for c in prepared_certs if c.dsse_envelope is not None)
    n_unattested_certs = len(prepared_certs) - n_attested_certs
    all_certs_attested = n_unattested_certs == 0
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
        "n_theorem_certificates": len(prepared_certs),
        "n_attested_certificates": n_attested_certs,
        "n_unattested_certificates": n_unattested_certs,
        "all_certificates_attested": all_certs_attested,
        "n_theorem_recipes": len(theorem_recipes),
        "n_donors": len(donors),
        "checkpoint_snapshot_sha256": checkpoint_snapshot.snapshot_sha256
        if checkpoint_snapshot
        else None,
        "arch_sha256": arch_spec.arch_sha256 if arch_spec else None,
        "oracle_summaries": oracle_files,
        "files_sha256": file_hashes,
    }
    manifest_bytes = canonical_json_bytes(manifest_core)
    bundle_sha, bundle_hmac, integrity_mode = seal_bytes(
        manifest_bytes,
        signing_key=signing_key,
        domain=CLAIM_BUNDLE_CRYPTO_DOMAIN,
    )
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    dsse_env: dict[str, object] | None = None
    if ed_priv is not None:
        dsse_env = sign_dsse_envelope(
            manifest_bytes,
            private_key=ed_priv,
            artifact_domain=CLAIM_BUNDLE_CRYPTO_DOMAIN,
        )
        integrity_mode = "attested_ed25519"
    v_status = compute_verification_status(True, integrity_mode)

    prov = capture_provenance(
        input_sha256=bundle_sha[:16],
        parameters={"bundle_id": bundle_id, "n_oracles": len(oracle_bundles)},
    )
    manifest: dict[str, Any] = dict(manifest_core)
    manifest["bundle_sha256"] = bundle_sha
    manifest["integrity_mode"] = integrity_mode
    if bundle_hmac is not None:
        manifest["bundle_hmac_sha256"] = bundle_hmac
    if dsse_env is not None:
        manifest["dsse_envelope"] = dsse_env
    manifest["provenance"] = prov.to_dict()

    manifest_path = out / "proven_claim_manifest.json"
    atomic_write_json(manifest_path, manifest)

    summary = (
        f"Sealed proven-claim bundle `{bundle_id}` ({bundle_sha[:12]}, {integrity_mode}, "
        f"status={v_status}): {n_passed}/{len(oracle_bundles)} oracle(s) passed, "
        f"{n_attested_certs}/{len(prepared_certs)} attested Lean-4 cert(s), "
        f"{len(theorem_recipes)} theorem recipe(s), {len(donors)} donor record(s)."
    )
    return ProvenClaimBundleReport(
        bundle_dir=str(out),
        bundle_id=bundle_id,
        manifest_path=str(manifest_path),
        bundle_sha256=bundle_sha,
        n_oracles=len(oracle_bundles),
        n_oracles_passed=n_passed,
        n_theorem_certificates=len(prepared_certs),
        n_theorem_recipes=len(theorem_recipes),
        n_donors=len(donors),
        all_oracles_passed=all_passed,
        summary=summary,
        n_attested_certificates=n_attested_certs,
        n_unattested_certificates=n_unattested_certs,
        all_certificates_attested=all_certs_attested,
        integrity_mode=integrity_mode,
        verification_status=v_status,
        bundle_hmac_sha256=bundle_hmac,
        dsse_envelope=dsse_env,
        provenance=prov,
    )


def verify_proven_claim_bundle(
    bundle_dir: str | Path,
    *,
    signing_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_authenticated: bool = False,
) -> ProvenClaimVerificationReport:
    """Independently verify contained file SHA-256 digests, extra files, Ed25519/HMAC seal, certificates, and oracle digests."""
    root = Path(bundle_dir)
    mpath = root / "proven_claim_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing proven_claim_manifest.json in {root}.")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("bundle_sha256", ""))
    expected_hmac = manifest.get("bundle_hmac_sha256")
    dsse_env = manifest.get("dsse_envelope")
    declared_mode = manifest.get("integrity_mode")
    core = {
        k: v
        for k, v in manifest.items()
        if k
        not in (
            "bundle_sha256",
            "bundle_hmac_sha256",
            "integrity_mode",
            "dsse_envelope",
            "provenance",
        )
    }
    manifest_ok, integrity_mode, _seal_err = verify_sealed_bytes(
        canonical_json_bytes(core),
        expected_sha256=expected_sha,
        expected_hmac=str(expected_hmac) if expected_hmac is not None else None,
        signing_key=signing_key,
        require_authenticated=require_authenticated,
        domain=CLAIM_BUNDLE_CRYPTO_DOMAIN,
        dsse_envelope=dsse_env if isinstance(dsse_env, Mapping) else None,
        ed25519_public_key=ed25519_public_key,
        declared_integrity_mode=str(declared_mode) if declared_mode is not None else None,
    )

    files_sha = manifest.get("files_sha256")
    oracle_sums = manifest.get("oracle_summaries")
    missing: list[str] = []
    mismatched: list[str] = []
    oracle_failures: list[str] = []

    if not isinstance(files_sha, dict) or len(files_sha) == 0:
        mismatched.append("files_sha256 is empty or missing (empty bundle cannot verify).")
        files_sha = {}
    if not isinstance(oracle_sums, list):
        oracle_failures.append("oracle_summaries is missing or malformed.")
        oracle_sums = []
    if manifest.get("n_oracles") != len(oracle_sums):
        oracle_failures.append(
            f"n_oracles mismatch: declared {manifest.get('n_oracles')}, found {len(oracle_sums)}."
        )

    declared_paths: set[Path] = {mpath.resolve()}
    for rel, exp in files_sha.items():
        if not isinstance(exp, str) or len(exp) != 64:
            mismatched.append(f"{rel} (invalid/truncated SHA-256)")
            continue
        p = _resolve_contained(root, str(rel))
        if p is None:
            mismatched.append(f"{rel} (path traversal or absolute path blocked)")
            continue
        if not p.is_file():
            missing.append(str(rel))
            continue
        declared_paths.add(p)
        if _file_sha256(p) != exp:
            mismatched.append(str(rel))

    # Detect undeclared extra files injected into bundle_dir
    for extra in sorted(root.rglob("*")):
        if extra.is_file() and extra.resolve() not in declared_paths:
            mismatched.append(f"{extra.relative_to(root)} (unexpected undeclared file)")

    for osum in oracle_sums:
        if not isinstance(osum, dict) or "path" not in osum:
            oracle_failures.append("malformed oracle_summaries entry")
            continue
        rel = str(osum["path"])
        if rel not in files_sha:
            oracle_failures.append(f"{rel} (not covered by files_sha256)")
            continue
        p = _resolve_contained(root, rel)
        if p is None:
            oracle_failures.append(f"{rel} (path traversal or absolute path blocked)")
            continue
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
        if canonical_sha256(canon) != odata.get("artifact_digest") or odata.get(
            "artifact_digest"
        ) != osum.get("artifact_digest"):
            oracle_failures.append(str(rel))

    cert_failures: list[str] = []
    cert_rel = "certificates/lean4_certificates.json"
    pub_key_resolved = resolve_ed25519_public_key(ed25519_public_key)
    if cert_rel in files_sha:
        cp = _resolve_contained(root, cert_rel)
        if cp is not None and cp.is_file():
            try:
                raw_certs = json.loads(cp.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                cert_failures.append(f"{cert_rel}: invalid JSON")
                raw_certs = []
            if isinstance(raw_certs, list):
                for idx_c, cobj in enumerate(raw_certs):
                    if not isinstance(cobj, Mapping):
                        cert_failures.append(f"cert[{idx_c}]: non-object entry")
                        continue
                    c_env = cobj.get("dsse_envelope")
                    if pub_key_resolved is not None or require_authenticated:
                        if not isinstance(c_env, Mapping):
                            cert_failures.append(
                                f"cert[{idx_c}] ({cobj.get('theorem_id', '?')}): missing Ed25519 DSSE attestation"
                            )
                            continue
                        if pub_key_resolved is not None:
                            ok_c, payload_c, err_c = verify_dsse_envelope(
                                c_env,
                                public_key=pub_key_resolved,
                                expected_artifact_domain=THEOREM_CERT_CRYPTO_DOMAIN,
                            )
                            if not ok_c or payload_c is None:
                                cert_failures.append(
                                    f"cert[{idx_c}] ({cobj.get('theorem_id', '?')}): DSSE verification failed ({err_c})"
                                )
                                continue
                            try:
                                body_c = json.loads(payload_c.decode("utf-8"))
                            except (ValueError, UnicodeDecodeError):
                                cert_failures.append(
                                    f"cert[{idx_c}] ({cobj.get('theorem_id', '?')}): malformed DSSE payload"
                                )
                                continue
                            if (
                                body_c.get("theorem_id") != cobj.get("theorem_id")
                                or body_c.get("certificate_content_sha256")
                                != cobj.get("certificate_content_sha256")
                                or body_c.get("lean_sha256") != cobj.get("lean_sha256")
                            ):
                                cert_failures.append(
                                    f"cert[{idx_c}] ({cobj.get('theorem_id', '?')}): DSSE payload digest mismatch"
                                )

    verified = (
        manifest_ok
        and not missing
        and not mismatched
        and not oracle_failures
        and not cert_failures
    )
    mode_for_status = (
        str(declared_mode)
        if (declared_mode is not None and str(declared_mode) not in KNOWN_INTEGRITY_MODES)
        else integrity_mode
    )
    v_status = compute_verification_status(verified, mode_for_status)
    if v_status == "attested_asymmetric":
        status_label = "ATTESTED_ASYMMETRIC (Ed25519 DSSE)"
    elif v_status == "authenticated_symmetric":
        status_label = "AUTHENTICATED_SYMMETRIC (shared-secret HMAC — NOT third-party Ed25519)"
    elif v_status == "integrity_only":
        status_label = "INTEGRITY_ONLY (unkeyed SHA-256 — NOT cryptographically attested)"
    elif v_status == "unknown_integrity_mode":
        status_label = f"UNKNOWN_INTEGRITY_MODE ({declared_mode!r})"
    else:
        status_label = "FAILED"
    summary = (
        f"Bundle verification {status_label} ({integrity_mode}): "
        f"manifest_ok={manifest_ok}, checked={len(files_sha)}, "
        f"missing={len(missing)}, mismatched={len(mismatched)}, "
        f"oracle_failures={len(oracle_failures)}, cert_failures={len(cert_failures)}."
    )
    return ProvenClaimVerificationReport(
        bundle_dir=str(root),
        verified=verified,
        manifest_digest_ok=manifest_ok,
        checked_files=len(files_sha),
        mismatched_files=tuple(mismatched),
        missing_files=tuple(missing),
        oracle_digest_failures=tuple(oracle_failures),
        certificate_failures=tuple(cert_failures),
        summary=summary,
        integrity_mode=integrity_mode,
        verification_status=v_status,
        cryptographically_attested=(v_status == "attested_asymmetric"),
    )


# ---------------------------------------------------------------------------
# MS-18: Machine-Verifiable DSSE-Signed Defect Attestation Artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefectAttestation(DemoticReport):
    """Machine-verifiable, Ed25519 DSSE / HMAC sealed scientific defect attestation (MS-18)."""

    schema_version: str
    defect_id: str
    severity: DefectSeverity
    category: str
    title: str
    summary: str
    target_repo: str
    target_commit: str
    affected_symbol: str
    reproducer_command: str
    evidence_metrics: dict[str, object]
    theorem_certificates: tuple[dict[str, object], ...]
    timestamp_utc: str
    content_sha256: str
    integrity_mode: IntegrityMode
    verification_status: VerificationStatus
    hmac_sha256: str | None = None
    dsse_envelope: dict[str, object] | None = None
    output_path: str | None = None
    provenance: ProvenanceStamp | None = None


def _defect_attestation_core_dict(
    *,
    defect_id: str,
    severity: DefectSeverity,
    category: str,
    title: str,
    summary: str,
    target_repo: str,
    target_commit: str,
    affected_symbol: str,
    reproducer_command: str,
    evidence_metrics: Mapping[str, object],
    theorem_certificates: Sequence[Mapping[str, object]],
    timestamp_utc: str,
) -> dict[str, object]:
    return {
        "schema_version": DEFECT_ATTESTATION_SCHEMA,
        "defect_id": str(defect_id).strip(),
        "severity": severity,
        "category": str(category).strip(),
        "title": str(title).strip(),
        "summary": str(summary).strip(),
        "target_repo": str(target_repo).strip(),
        "target_commit": str(target_commit).strip(),
        "affected_symbol": str(affected_symbol).strip(),
        "reproducer_command": str(reproducer_command).strip(),
        "evidence_metrics": dict(evidence_metrics),
        "theorem_certificates": [dict(c) for c in theorem_certificates],
        "timestamp_utc": str(timestamp_utc),
    }


def sign_defect_attestation(
    *,
    defect_id: str,
    severity: DefectSeverity,
    category: str,
    title: str,
    summary: str,
    target_repo: str,
    target_commit: str,
    affected_symbol: str,
    reproducer_command: str,
    evidence_metrics: Mapping[str, object],
    theorem_certificates: Sequence[TheoremCertificate] = (),
    output_path: str | Path | None = None,
    signing_key: str | bytes | None = None,
    ed25519_private_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_attested_certificates: bool = True,
) -> DefectAttestation:
    """Create and cryptographically seal a machine-verifiable ``DefectAttestation`` (MS-18).

    Enforces MS-13 trust boundaries: every attached ``TheoremCertificate`` is verified live via
    ``verify_theorem_certificate_provenance(..., require_attested=True)`` (auto-attested when
    ``ed25519_private_key`` is supplied) BEFORE sealing. Optionally writes the signed JSON
    attestation atomically to ``output_path``.
    """
    if not str(defect_id).strip() or not str(title).strip():
        raise ValueError("defect_id and title must be non-empty.")
    if severity not in ("P0", "P1", "P2", "P3"):
        raise ValueError(f"Unknown severity {severity!r}; expected one of P0, P1, P2, P3.")

    prepared_certs = _verify_and_attest_certificates(
        theorem_certificates,
        ed25519_private_key=ed25519_private_key,
        ed25519_public_key=ed25519_public_key,
        require_attested=require_attested_certificates,
        boundary_name="DefectAttestation",
        context_tag=f"defect:{defect_id}",
    )
    cert_dicts: list[dict[str, object]] = [c.to_dict() for c in prepared_certs]

    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = _defect_attestation_core_dict(
        defect_id=defect_id,
        severity=severity,
        category=category,
        title=title,
        summary=summary,
        target_repo=target_repo,
        target_commit=target_commit,
        affected_symbol=affected_symbol,
        reproducer_command=reproducer_command,
        evidence_metrics=evidence_metrics,
        theorem_certificates=cert_dicts,
        timestamp_utc=ts,
    )
    core_bytes = canonical_json_bytes(core)
    content_sha, hmac_hex, integrity_mode = seal_bytes(
        core_bytes,
        signing_key=signing_key,
        domain=DEFECT_ATTESTATION_CRYPTO_DOMAIN,
    )
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    dsse_env: dict[str, object] | None = None
    if ed_priv is not None:
        dsse_env = sign_dsse_envelope(
            core_bytes,
            private_key=ed_priv,
            artifact_domain=DEFECT_ATTESTATION_CRYPTO_DOMAIN,
        )
        integrity_mode = "attested_ed25519"
    v_status = compute_verification_status(True, integrity_mode)

    att = DefectAttestation(
        schema_version=DEFECT_ATTESTATION_SCHEMA,
        defect_id=str(defect_id).strip(),
        severity=severity,
        category=str(category).strip(),
        title=str(title).strip(),
        summary=str(summary).strip(),
        target_repo=str(target_repo).strip(),
        target_commit=str(target_commit).strip(),
        affected_symbol=str(affected_symbol).strip(),
        reproducer_command=str(reproducer_command).strip(),
        evidence_metrics=dict(evidence_metrics),
        theorem_certificates=tuple(cert_dicts),
        timestamp_utc=ts,
        content_sha256=content_sha,
        integrity_mode=integrity_mode,
        verification_status=v_status,
        hmac_sha256=hmac_hex,
        dsse_envelope=dsse_env,
        output_path=str(output_path) if output_path is not None else None,
        provenance=capture_provenance(
            input_sha256=content_sha[:16],
            parameters={
                "defect_id": defect_id,
                "severity": severity,
                "integrity_mode": integrity_mode,
            },
        ),
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_p, att.to_dict())
    return att


def verify_defect_attestation(
    attestation: DefectAttestation | Mapping[str, Any] | str | Path,
    *,
    signing_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_authenticated: bool = False,
) -> dict[str, object]:
    """Independently verify a sealed ``DefectAttestation`` (content SHA-256 + Ed25519 DSSE / HMAC)."""
    if isinstance(attestation, DefectAttestation):
        raw: dict[str, Any] = dict(attestation.to_dict())
    elif isinstance(attestation, (str, Path)):
        p = Path(attestation)
        if not p.is_file():
            raise FileNotFoundError(f"DefectAttestation JSON not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
    else:
        raw = dict(attestation)

    core = _defect_attestation_core_dict(
        defect_id=str(raw.get("defect_id", "")),
        severity=cast(DefectSeverity, raw.get("severity", "P2")),
        category=str(raw.get("category", "")),
        title=str(raw.get("title", "")),
        summary=str(raw.get("summary", "")),
        target_repo=str(raw.get("target_repo", "")),
        target_commit=str(raw.get("target_commit", "")),
        affected_symbol=str(raw.get("affected_symbol", "")),
        reproducer_command=str(raw.get("reproducer_command", "")),
        evidence_metrics=raw.get("evidence_metrics") or {},
        theorem_certificates=raw.get("theorem_certificates") or (),
        timestamp_utc=str(raw.get("timestamp_utc", "")),
    )
    core_bytes = canonical_json_bytes(core)
    expected_sha = str(raw.get("content_sha256", ""))
    expected_hmac = raw.get("hmac_sha256")
    dsse_env = raw.get("dsse_envelope")
    raw_mode_obj = raw.get("integrity_mode", "integrity_only_unkeyed_sha256")
    raw_mode_str = str(raw_mode_obj)
    verified, mode_used, reason = verify_sealed_bytes(
        core_bytes,
        expected_sha256=expected_sha,
        expected_hmac=str(expected_hmac) if isinstance(expected_hmac, str) else None,
        dsse_envelope=dsse_env if isinstance(dsse_env, Mapping) else None,
        signing_key=signing_key,
        ed25519_public_key=ed25519_public_key,
        domain=DEFECT_ATTESTATION_CRYPTO_DOMAIN,
        require_authenticated=require_authenticated,
        declared_integrity_mode=raw_mode_str,
    )
    mode_for_status = raw_mode_str if raw_mode_str not in KNOWN_INTEGRITY_MODES else mode_used
    v_status = compute_verification_status(verified, mode_for_status)
    return {
        "verified": verified,
        "defect_id": core["defect_id"],
        "severity": core["severity"],
        "integrity_mode": mode_used,
        "verification_status": v_status,
        "cryptographically_attested": v_status == "attested_asymmetric",
        "reason": reason,
    }
