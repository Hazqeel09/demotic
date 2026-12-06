"""Cryptographic integrity and HMAC-SHA256 authentication primitives (`demotic.core.crypto`, Layer 1).

Distinguishes explicitly between:
- ``integrity_only_unkeyed_sha256``: detects accidental corruption/bit-rot when no secret signing key
  is configured, but cannot prevent an attacker with write access to the artifact directory from
  recomputing the digest.
- ``authenticated_hmac_sha256``: keyed HMAC-SHA256 authentication using a secret key passed via
  ``signing_key`` or ``DEMOTIC_SIGNING_KEY`` stored outside the writable artifact directory,
  verified in constant time via ``hmac.compare_digest``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any, Literal

IntegrityMode = Literal["integrity_only_unkeyed_sha256", "authenticated_hmac_sha256"]

SIGNING_KEY_ENV_VAR = "DEMOTIC_SIGNING_KEY"


def resolve_signing_key(
    signing_key: str | bytes | None = None,
    *,
    env_var: str = SIGNING_KEY_ENV_VAR,
) -> bytes | None:
    """Resolve an explicit or environment-provided HMAC signing key (returns ``None`` if unset)."""
    if signing_key is not None:
        raw = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
        if not raw:
            raise ValueError("signing_key must not be empty when explicitly provided.")
        return raw
    env_val = os.environ.get(env_var, "")
    if env_val:
        return env_val.encode("utf-8")
    return None


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible payload into deterministic canonical UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def compute_sha256_hex(payload_bytes: bytes) -> str:
    """Return full 64-character lowercase hex SHA-256 digest."""
    return hashlib.sha256(payload_bytes).hexdigest()


def compute_hmac_sha256(payload_bytes: bytes, key: bytes) -> str:
    """Return full 64-character lowercase hex HMAC-SHA256 authentication tag."""
    if not key:
        raise ValueError("HMAC key must be non-empty.")
    return hmac.new(key, payload_bytes, hashlib.sha256).hexdigest()


def verify_hmac_sha256(payload_bytes: bytes, expected_hex: str, key: bytes) -> bool:
    """Verify an HMAC-SHA256 hex digest in constant time."""
    if not isinstance(expected_hex, str) or len(expected_hex) != 64:
        return False
    actual = compute_hmac_sha256(payload_bytes, key)
    return hmac.compare_digest(actual, expected_hex.lower())


def seal_bytes(
    payload_bytes: bytes,
    *,
    signing_key: str | bytes | None = None,
) -> tuple[str, str | None, IntegrityMode]:
    """Compute ``(sha256_hex, hmac_sha256_or_none, integrity_mode)`` for ``payload_bytes``."""
    sha = compute_sha256_hex(payload_bytes)
    key = resolve_signing_key(signing_key)
    if key is None:
        return sha, None, "integrity_only_unkeyed_sha256"
    return sha, compute_hmac_sha256(payload_bytes, key), "authenticated_hmac_sha256"


def verify_sealed_bytes(
    payload_bytes: bytes,
    *,
    expected_sha256: str,
    expected_hmac: str | None = None,
    signing_key: str | bytes | None = None,
    require_authenticated: bool = False,
) -> tuple[bool, IntegrityMode, str | None]:
    """Verify SHA-256 and optional/required HMAC-SHA256 seal in constant time.

    Returns ``(ok, integrity_mode, error_reason_or_none)``.
    """
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        return False, "integrity_only_unkeyed_sha256", "Invalid or truncated SHA-256 digest (64 hex chars required)."
    actual_sha = compute_sha256_hex(payload_bytes)
    if not hmac.compare_digest(actual_sha, expected_sha256.lower()):
        return False, "integrity_only_unkeyed_sha256", "SHA-256 digest mismatch."

    key = resolve_signing_key(signing_key)
    if expected_hmac is not None:
        if key is None:
            if require_authenticated:
                return (
                    False,
                    "authenticated_hmac_sha256",
                    "Artifact carries an HMAC seal and require_authenticated=True, but no signing_key / DEMOTIC_SIGNING_KEY was provided.",
                )
            return True, "integrity_only_unkeyed_sha256", None
        if not verify_hmac_sha256(payload_bytes, expected_hmac, key):
            return False, "authenticated_hmac_sha256", "HMAC-SHA256 authentication tag mismatch (forged or wrong signing key)."
        return True, "authenticated_hmac_sha256", None

    if require_authenticated or key is not None:
        if require_authenticated:
            return (
                False,
                "integrity_only_unkeyed_sha256",
                "require_authenticated=True, but artifact has no HMAC-SHA256 authentication tag (unkeyed SHA-256 only).",
            )
        # Key was supplied to verify, so reject an unsigned/stripped-HMAC artifact loudly!
        return (
            False,
            "integrity_only_unkeyed_sha256",
            "signing_key was supplied, but artifact lacks an HMAC-SHA256 authentication tag (possible downgrade attack).",
        )
    return True, "integrity_only_unkeyed_sha256", None
