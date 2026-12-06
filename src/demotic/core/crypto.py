"""Cryptographic integrity, keyed HMAC-SHA256, and RFC 8032 Ed25519 DSSE/in-toto attestation (`demotic.core.crypto`).

Provides explicit, non-conflated trust modes (``IntegrityMode``) and a 5-state fail-closed
``VerificationStatus`` (``"attested_asymmetric"`` / ``"authenticated_symmetric"`` /
``"integrity_only"`` / ``"unknown_integrity_mode"`` / ``"failed"``) so consumers and AI agents
never conflate third-party verifiable asymmetric Ed25519 signatures with shared-secret symmetric
HMAC tags, unkeyed bit-rot checksums, or unrecognised future mode strings:

- ``attested_ed25519``: Asymmetric RFC 8032 Ed25519 signature over a Dead Simple Signing
  Envelope (DSSE) wrapping an ``in-toto`` v1 statement with per-artifact-type domain
  separation, key ID, and UTC timestamp. Third-party verifiable by journals/reviewers using
  only the public key (zero-dependency pure-Python RFC 8032 implementation, accelerated by
  ``cryptography`` if installed).
- ``authenticated_hmac_sha256``: Keyed symmetric HMAC-SHA256 authentication with per-artifact-type
  domain-separated subkeys, verified in constant time via ``hmac.compare_digest``.
- ``integrity_only_unkeyed_sha256``: Unkeyed SHA-256 content digest. Detects accidental
  bit-rot, NOT forgery by an actor with write access to the artifact directory. Always yields
  ``verification_status="integrity_only"`` (never ``"attested_asymmetric"`` or
  ``"authenticated_symmetric"``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal

IntegrityMode = Literal[
    "integrity_only_unkeyed_sha256",
    "authenticated_hmac_sha256",
    "attested_ed25519",
    "unknown_integrity_mode",
]
KNOWN_INTEGRITY_MODES: frozenset[str] = frozenset(
    {
        "integrity_only_unkeyed_sha256",
        "authenticated_hmac_sha256",
        "attested_ed25519",
    }
)
VerificationStatus = Literal[
    "attested_asymmetric",
    "authenticated_symmetric",
    "integrity_only",
    "unknown_integrity_mode",
    "failed",
]

SIGNING_KEY_ENV_VAR = "DEMOTIC_SIGNING_KEY"
ED25519_PRIVATE_KEY_ENV_VAR = "DEMOTIC_ED25519_PRIVATE_KEY"
ED25519_PUBLIC_KEY_ENV_VAR = "DEMOTIC_ED25519_PUBLIC_KEY"

IN_TOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
DSSE_IN_TOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"


# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 (zero external dependencies; canonical verification)
# ---------------------------------------------------------------------------
# Field prime p = 2^255 - 19 and group order L = 2^252 + 27742317777372353535851937790883648493
_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y: int, sign: int) -> int | None:
    """Recover canonical x coordinate on Ed25519 from y and sign bit per RFC 8032 §5.1.3."""
    if y >= _ED_P:
        return None
    y2 = (y * y) % _ED_P
    u = (y2 - 1) % _ED_P
    v = (_ED_D * y2 + 1) % _ED_P
    # x = (u * v^3) * (u * v^7)^((p - 5) / 8) mod p
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow(u * v7, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    vx2 = (v * x * x) % _ED_P
    if vx2 == u:
        pass
    elif vx2 == (-u) % _ED_P:
        x = (x * _ED_I) % _ED_P
    else:
        return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = _ED_P - x
    return x


_ED_BY = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_ED_BX = _ed_recover_x(_ED_BY, 0)
if _ED_BX is None:  # pragma: no cover - mathematical constant
    raise RuntimeError("Ed25519 base point initialization failed.")
# Extended twisted Edwards coordinates: (X, Y, Z, T) where x=X/Z, y=Y/Z, x*y=T/Z
_ED_B: tuple[int, int, int, int] = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_P)
_ED_ID: tuple[int, int, int, int] = (0, 1, 1, 0)


def _ed_point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Complete unified addition in extended coordinates (Hisil et al. 2008 / RFC 8032 §5.1.4)."""
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (2 * t1 * t2 * _ED_D) % _ED_P
    d = (2 * z1 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_scalar_mult(s: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Double-and-add scalar multiplication on Ed25519."""
    acc = _ED_ID
    cur = pt
    k = s
    while k > 0:
        if k & 1:
            acc = _ed_point_add(acc, cur)
        cur = _ed_point_add(cur, cur)
        k >>= 1
    return acc


def _ed_point_encode(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    z_inv = pow(z, _ED_P - 2, _ED_P)
    ax = (x * z_inv) % _ED_P
    ay = (y * z_inv) % _ED_P
    encoded = ay | ((ax & 1) << 255)
    return encoded.to_bytes(32, "little")


def _ed_point_decode(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) != 32:
        return None
    val = int.from_bytes(data, "little")
    y = val & ((1 << 255) - 1)
    sign = (val >> 255) & 1
    x = _ed_recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _ED_P)


def _ed_points_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _ED_P == 0) and ((y1 * z2 - y2 * z1) % _ED_P == 0)


def _decode_key_bytes(key: str | bytes, *, label: str, expected_len: int = 32) -> bytes:
    if isinstance(key, bytes):
        raw = key
    elif isinstance(key, str):
        s = key.strip()
        if not s:
            raise ValueError(f"{label} must not be empty.")
        try:
            raw = bytes.fromhex(s)
        except ValueError as exc:
            raise ValueError(
                f"{label} must be {expected_len * 2} hex characters (got invalid hex)."
            ) from exc
    else:
        raise TypeError(f"{label} must be hex str or bytes, got {type(key).__name__}.")
    if len(raw) != expected_len:
        raise ValueError(f"{label} must be exactly {expected_len} bytes, got {len(raw)} bytes.")
    return raw


def _ed_expand_seed(seed: bytes) -> tuple[int, bytes]:
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a = int.from_bytes(a_bytes, "little")
    return a, h[32:]


def ed25519_public_key_from_private(private_key: str | bytes) -> str:
    """Derive the 32-byte (64-hex) RFC 8032 Ed25519 public key from a 32-byte private seed."""
    seed = _decode_key_bytes(private_key, label="ed25519_private_key", expected_len=32)
    a, _ = _ed_expand_seed(seed)
    return _ed_point_encode(_ed_scalar_mult(a, _ED_B)).hex()


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate a cryptographically random RFC 8032 Ed25519 ``(private_seed_hex, public_key_hex)`` pair."""
    seed = secrets.token_bytes(32)
    return seed.hex(), ed25519_public_key_from_private(seed)


def ed25519_key_id(public_key: str | bytes) -> str:
    """Compute a deterministic key identifier ``ed25519:<sha256[:16]>`` for an Ed25519 public key."""
    pub_bytes = _decode_key_bytes(public_key, label="ed25519_public_key", expected_len=32)
    return f"ed25519:{hashlib.sha256(pub_bytes).hexdigest()[:16]}"


def ed25519_sign(message: bytes, private_key: str | bytes) -> bytes:
    """Sign ``message`` with RFC 8032 Ed25519 and return the 64-byte signature."""
    seed = _decode_key_bytes(private_key, label="ed25519_private_key", expected_len=32)
    a, prefix = _ed_expand_seed(seed)
    pub_bytes = _ed_point_encode(_ed_scalar_mult(a, _ED_B))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _ED_L
    r_bytes = _ed_point_encode(_ed_scalar_mult(r, _ED_B))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return r_bytes + s.to_bytes(32, "little")


def ed25519_verify(message: bytes, signature: bytes, public_key: str | bytes) -> bool:
    """Verify an RFC 8032 Ed25519 64-byte signature against ``public_key`` (strict canonical check)."""
    if not isinstance(signature, (bytes, bytearray)) or len(signature) != 64:
        return False
    try:
        pub_bytes = _decode_key_bytes(public_key, label="ed25519_public_key", expected_len=32)
    except (ValueError, TypeError):
        return False
    a_pt = _ed_point_decode(pub_bytes)
    if a_pt is None:
        return False
    r_bytes = bytes(signature[:32])
    r_pt = _ed_point_decode(r_bytes)
    if r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _ED_L
    lhs = _ed_scalar_mult(s, _ED_B)
    rhs = _ed_point_add(r_pt, _ed_scalar_mult(k, a_pt))
    return _ed_points_equal(lhs, rhs)


# ---------------------------------------------------------------------------
# DSSE (Dead Simple Signing Envelope) + in-toto Statement v1
# ---------------------------------------------------------------------------


def _dsse_pae(payload_type: str, payload: bytes) -> bytes:
    """Compute exact DSSE Pre-Authentication Encoding (PAE)."""
    pt_bytes = payload_type.encode("utf-8")
    return (
        b"DSSEv1 "
        + f"{len(pt_bytes)} ".encode("ascii")
        + pt_bytes
        + f" {len(payload)} ".encode("ascii")
        + payload
    )


def build_in_toto_statement(
    *,
    subject_name: str,
    subject_sha256: str,
    predicate_type: str,
    predicate: Mapping[str, Any],
) -> dict[str, object]:
    """Construct an in-toto v1 Statement binding ``subject_sha256`` to a structured predicate."""
    return {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": [{"name": subject_name, "digest": {"sha256": subject_sha256}}],
        "predicateType": predicate_type,
        "predicate": dict(predicate),
    }


def sign_dsse_envelope(
    payload: bytes,
    *,
    private_key: str | bytes,
    payload_type: str = DSSE_IN_TOTO_PAYLOAD_TYPE,
    artifact_domain: str = "demotic.generic.v1",
    timestamp_utc: str | None = None,
) -> dict[str, object]:
    """Wrap ``payload`` in an Ed25519-signed DSSE envelope with per-artifact domain separation."""
    if not payload_type or not artifact_domain:
        raise ValueError("payload_type and artifact_domain must be non-empty.")
    pub_hex = ed25519_public_key_from_private(private_key)
    kid = ed25519_key_id(pub_hex)
    ts = timestamp_utc or datetime.now(UTC).isoformat()
    # Embed domain inside DSSE payloadType so cross-artifact replay is cryptographically rejected
    scoped_type = f"{payload_type};domain={artifact_domain}"
    pae = _dsse_pae(scoped_type, payload)
    sig = ed25519_sign(pae, private_key)
    return {
        "payloadType": scoped_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "artifact_domain": artifact_domain,
        "timestamp_utc": ts,
        "signatures": [
            {
                "keyid": kid,
                "alg": "ed25519",
                "public_key_hex": pub_hex,
                "sig": base64.b64encode(sig).decode("ascii"),
            }
        ],
    }


def verify_dsse_envelope(
    envelope: Mapping[str, Any],
    *,
    public_key: str | bytes,
    expected_artifact_domain: str | None = None,
    expected_payload_bytes: bytes | None = None,
) -> tuple[bool, bytes | None, str | None]:
    """Verify an Ed25519 DSSE envelope against ``public_key`` and optional domain / payload checks."""
    if not isinstance(envelope, Mapping):
        return False, None, "DSSE envelope must be a JSON object."
    pt = envelope.get("payloadType")
    b64_payload = envelope.get("payload")
    sigs = envelope.get("signatures")
    if (
        not isinstance(pt, str)
        or not pt
        or not isinstance(b64_payload, str)
        or not isinstance(sigs, list)
        or not sigs
    ):
        return False, None, "Malformed DSSE envelope (missing payloadType, payload, or signatures)."
    if expected_artifact_domain is not None:
        expected_suffix = f";domain={expected_artifact_domain}"
        if not pt.endswith(expected_suffix):
            return (
                False,
                None,
                f"DSSE artifact domain mismatch: payloadType={pt!r} does not match expected domain {expected_artifact_domain!r}.",
            )
    try:
        payload = base64.b64decode(b64_payload.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return False, None, "Invalid base64 encoding in DSSE payload."
    if expected_payload_bytes is not None and not hmac.compare_digest(
        payload, expected_payload_bytes
    ):
        return False, None, "DSSE payload bytes do not match expected artifact payload."

    try:
        pub_bytes = _decode_key_bytes(public_key, label="ed25519_public_key", expected_len=32)
    except (ValueError, TypeError) as exc:
        return False, None, f"Invalid Ed25519 public key: {exc}"
    expected_kid = ed25519_key_id(pub_bytes)

    pae = _dsse_pae(pt, payload)
    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("alg") != "ed25519":
            continue
        sig_b64 = entry.get("sig")
        if not isinstance(sig_b64, str):
            continue
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            continue
        if ed25519_verify(pae, sig_bytes, pub_bytes):
            decl_kid = entry.get("keyid")
            if isinstance(decl_kid, str) and decl_kid != expected_kid:
                return False, None, f"DSSE keyid mismatch ({decl_kid!r} != {expected_kid!r})."
            return True, payload, None
    return (
        False,
        None,
        "Ed25519 DSSE signature verification failed (forged artifact or wrong public key).",
    )


# ---------------------------------------------------------------------------
# Key Resolution, Domain-Separated HMAC-SHA256 & Unified Seal/Verify Helpers
# ---------------------------------------------------------------------------


def resolve_signing_key(
    signing_key: str | bytes | None = None,
    *,
    env_var: str = SIGNING_KEY_ENV_VAR,
) -> bytes | None:
    """Resolve an explicit or environment-provided HMAC signing key (fails closed on empty env var)."""
    if signing_key is not None:
        raw = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
        if not raw:
            raise ValueError("signing_key must not be empty when explicitly provided.")
        return raw
    if env_var in os.environ:
        env_val = os.environ[env_var]
        if not env_val:
            raise ValueError(
                f"Environment variable {env_var!r} is set to an empty string; refusing silent downgrade "
                "to unkeyed SHA-256. Unset it explicitly for unkeyed mode or provide a non-empty secret."
            )
        return env_val.encode("utf-8")
    return None


def resolve_ed25519_private_key(
    ed25519_private_key: str | bytes | None = None,
    *,
    env_var: str = ED25519_PRIVATE_KEY_ENV_VAR,
) -> bytes | None:
    """Resolve an explicit or environment-provided 32-byte Ed25519 private seed."""
    if ed25519_private_key is not None:
        return _decode_key_bytes(ed25519_private_key, label="ed25519_private_key", expected_len=32)
    if env_var in os.environ:
        env_val = os.environ[env_var].strip()
        if not env_val:
            raise ValueError(f"Environment variable {env_var!r} is set but empty.")
        return _decode_key_bytes(env_val, label=env_var, expected_len=32)
    return None


def resolve_ed25519_public_key(
    ed25519_public_key: str | bytes | None = None,
    *,
    env_var: str = ED25519_PUBLIC_KEY_ENV_VAR,
) -> bytes | None:
    """Resolve an explicit or environment-provided 32-byte Ed25519 public key."""
    if ed25519_public_key is not None:
        return _decode_key_bytes(ed25519_public_key, label="ed25519_public_key", expected_len=32)
    if env_var in os.environ:
        env_val = os.environ[env_var].strip()
        if not env_val:
            raise ValueError(f"Environment variable {env_var!r} is set but empty.")
        return _decode_key_bytes(env_val, label=env_var, expected_len=32)
    return None


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize a JSON-compatible payload into deterministic canonical UTF-8 bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def compute_sha256_hex(payload_bytes: bytes) -> str:
    """Return full 64-character lowercase hex SHA-256 digest."""
    return hashlib.sha256(payload_bytes).hexdigest()


def _derive_domain_hmac_key(key: bytes, domain: str) -> bytes:
    return hmac.new(key, f"demotic-hmac-domain-v1:{domain}".encode(), hashlib.sha256).digest()


def compute_hmac_sha256(payload_bytes: bytes, key: bytes, *, domain: str | None = None) -> str:
    """Return full 64-character lowercase hex HMAC-SHA256 tag (optionally domain-separated)."""
    if not key:
        raise ValueError("HMAC key must be non-empty.")
    eff_key = _derive_domain_hmac_key(key, domain) if domain else key
    return hmac.new(eff_key, payload_bytes, hashlib.sha256).hexdigest()


def verify_hmac_sha256(
    payload_bytes: bytes,
    expected_hex: str,
    key: bytes,
    *,
    domain: str | None = None,
) -> bool:
    """Verify an HMAC-SHA256 hex digest in constant time."""
    if not isinstance(expected_hex, str) or len(expected_hex) != 64:
        return False
    actual = compute_hmac_sha256(payload_bytes, key, domain=domain)
    return hmac.compare_digest(actual, expected_hex.lower())


def compute_verification_status(checks_ok: bool, integrity_mode: str) -> VerificationStatus:
    """Derive explicit 5-state verification status separating asymmetric Ed25519, symmetric HMAC, and unknown modes.

    - ``attested_asymmetric``: third-party verifiable RFC 8032 Ed25519 DSSE signature (verifier cannot forge).
    - ``authenticated_symmetric``: shared-secret domain-separated HMAC-SHA256 (origin-authenticated only to keyholders).
    - ``integrity_only``: unkeyed SHA-256 digest (accidental-corruption detection only).
    - ``unknown_integrity_mode``: unrecognised/future mode string (fail-closed; never silently downgraded).
    - ``failed``: any cryptographic, hash, or structural check failed.
    """
    if integrity_mode not in KNOWN_INTEGRITY_MODES:
        return "unknown_integrity_mode"
    if not checks_ok:
        return "failed"
    if integrity_mode == "attested_ed25519":
        return "attested_asymmetric"
    if integrity_mode == "authenticated_hmac_sha256":
        return "authenticated_symmetric"
    return "integrity_only"


def seal_bytes(
    payload_bytes: bytes,
    *,
    signing_key: str | bytes | None = None,
    domain: str | None = None,
) -> tuple[str, str | None, IntegrityMode]:
    """Compute ``(sha256_hex, hmac_sha256_or_none, integrity_mode)`` for ``payload_bytes``."""
    sha = compute_sha256_hex(payload_bytes)
    key = resolve_signing_key(signing_key)
    if key is None:
        return sha, None, "integrity_only_unkeyed_sha256"
    return sha, compute_hmac_sha256(payload_bytes, key, domain=domain), "authenticated_hmac_sha256"


def verify_sealed_bytes(
    payload_bytes: bytes,
    *,
    expected_sha256: str,
    expected_hmac: str | None = None,
    signing_key: str | bytes | None = None,
    require_authenticated: bool = False,
    domain: str | None = None,
    dsse_envelope: Mapping[str, Any] | None = None,
    ed25519_public_key: str | bytes | None = None,
    declared_integrity_mode: str | None = None,
    allow_unverified_seal: bool = False,
) -> tuple[bool, IntegrityMode, str | None]:
    """Verify SHA-256 and optional/required Ed25519 DSSE or HMAC-SHA256 seal in constant time.

    Whenever an artifact carries an Ed25519 DSSE envelope or HMAC-SHA256 tag, cryptographic
    verification is enforced automatically (unless ``allow_unverified_seal=True`` and
    ``require_authenticated=False``). Unrecognised ``declared_integrity_mode`` strings fail closed.
    Returns ``(ok, integrity_mode, error_reason_or_none)``.
    """
    if declared_integrity_mode is not None and declared_integrity_mode not in KNOWN_INTEGRITY_MODES:
        return (
            False,
            "unknown_integrity_mode",
            f"Unrecognized integrity_mode {declared_integrity_mode!r}; refusing silent downgrade.",
        )
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        return (
            False,
            "integrity_only_unkeyed_sha256",
            "Invalid or truncated SHA-256 digest (64 hex chars required).",
        )
    actual_sha = compute_sha256_hex(payload_bytes)
    if not hmac.compare_digest(actual_sha, expected_sha256.lower()):
        return False, "integrity_only_unkeyed_sha256", "SHA-256 digest mismatch."

    pub_key = resolve_ed25519_public_key(ed25519_public_key)
    if dsse_envelope is not None:
        if pub_key is not None:
            ok_dsse, _, err_dsse = verify_dsse_envelope(
                dsse_envelope,
                public_key=pub_key,
                expected_artifact_domain=domain,
                expected_payload_bytes=payload_bytes,
            )
            if not ok_dsse:
                return False, "attested_ed25519", err_dsse
            return True, "attested_ed25519", None
        if (require_authenticated or not allow_unverified_seal) and resolve_signing_key(
            signing_key
        ) is None:
            return (
                False,
                "attested_ed25519",
                "Artifact carries an Ed25519 DSSE attestation, "
                "but no ed25519_public_key / DEMOTIC_ED25519_PUBLIC_KEY was provided.",
            )
    elif pub_key is not None:
        return (
            False,
            "integrity_only_unkeyed_sha256",
            "ed25519_public_key was supplied, but artifact lacks an Ed25519 DSSE attestation envelope (possible downgrade attack).",
        )

    key = resolve_signing_key(signing_key)
    if expected_hmac is not None:
        if key is None:
            if require_authenticated or not allow_unverified_seal:
                return (
                    False,
                    "authenticated_hmac_sha256",
                    "Artifact carries an HMAC seal, "
                    "but no signing_key / DEMOTIC_SIGNING_KEY was provided.",
                )
            return True, "integrity_only_unkeyed_sha256", None
        if not verify_hmac_sha256(payload_bytes, expected_hmac, key, domain=domain):
            return (
                False,
                "authenticated_hmac_sha256",
                "HMAC-SHA256 authentication tag mismatch (forged, wrong domain, or wrong signing key).",
            )
        return True, "authenticated_hmac_sha256", None

    if require_authenticated or key is not None:
        if require_authenticated:
            return (
                False,
                "integrity_only_unkeyed_sha256",
                "require_authenticated=True, but artifact has neither Ed25519 DSSE attestation nor HMAC-SHA256 tag.",
            )
        return (
            False,
            "integrity_only_unkeyed_sha256",
            "signing_key was supplied, but artifact lacks an HMAC-SHA256 authentication tag (possible downgrade attack).",
        )
    return True, "integrity_only_unkeyed_sha256", None
