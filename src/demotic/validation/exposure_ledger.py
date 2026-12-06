"""Cryptographic Append-Only Merkle Exposure Ledger (`demotic.validation.exposure_ledger`, Layer 6 — MS-2).

Prevents silent holdout burn, p-hacking, and retroactive erasure of benchmark evaluations by recording
every dataset/panel query in an **RFC 6962-compliant SHA-256 Merkle tree** with:

- Domain-separated leaf (``0x00 || payload``) and interior-node (``0x01 || left || right``) hashing
  (immune to second-preimage tree-forging attacks).
- Exact **Merkle Inclusion Proofs** proving any recorded query is in the committed tree head.
- Exact **Merkle Consistency Proofs** proving a newer tree head (size ``n``) is a strict append-only
  extension of an older tree head (size ``m <= n``) with zero deletions, edits, or reorderings.
- Optional **RFC 8032 Ed25519 DSSE Signed Tree Heads (STH)** for third-party non-repudiation.
- Direct Lean-4 statistical exposure coupling:
  - ``Formal/Stats/NoisyBisect.lean`` (``exposure_bonferroni``): exposure-adjusted barrier ``M / alpha``.
  - ``Formal/Stats/LeaderboardFit.lean`` (``adaptive_probe_ceil``): adaptive probe overfitting bias
    ``sigma * sqrt(2 * ln(M) / n)``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from demotic.core.crypto import (
    VerificationStatus,
    compute_verification_status,
    sign_dsse_envelope,
    verify_dsse_envelope,
)
from demotic.core.utils import atomic_write_text
from demotic.theorems.base import (
    THEOREM_REGISTRY,
    RationalLike,
    TheoremCertificate,
    TheoremVerdict,
    check_finite_float,
    check_int,
    check_unit_open,
)

# ---------------------------------------------------------------------------
# Exact RFC 6962 Merkle Tree Primitives
# ---------------------------------------------------------------------------


def _largest_power_of_two_less_than(n: int) -> int:
    if n <= 1:
        raise ValueError(f"n must be > 1, got {n}.")
    return 1 << ((n - 1).bit_length() - 1)


def _merkle_leaf_hash(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def _merkle_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _merkle_tree_hash(leaf_hashes: Sequence[bytes]) -> bytes:
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaf_hashes[0]
    k = _largest_power_of_two_less_than(n)
    return _merkle_node_hash(_merkle_tree_hash(leaf_hashes[:k]), _merkle_tree_hash(leaf_hashes[k:]))


def _merkle_inclusion_path(index: int, leaf_hashes: Sequence[bytes]) -> list[bytes]:
    n = len(leaf_hashes)
    if not (0 <= index < n):
        raise ValueError(f"Leaf index {index} out of range [0, {n}).")
    if n == 1:
        return []
    k = _largest_power_of_two_less_than(n)
    if index < k:
        return _merkle_inclusion_path(index, leaf_hashes[:k]) + [_merkle_tree_hash(leaf_hashes[k:])]
    return _merkle_inclusion_path(index - k, leaf_hashes[k:]) + [_merkle_tree_hash(leaf_hashes[:k])]


def _merkle_consistency_subproof(m: int, leaf_hashes: Sequence[bytes], complete: bool) -> list[bytes]:
    n = len(leaf_hashes)
    if m == n:
        return [] if complete else [_merkle_tree_hash(leaf_hashes)]
    k = _largest_power_of_two_less_than(n)
    if m <= k:
        return _merkle_consistency_subproof(m, leaf_hashes[:k], complete) + [_merkle_tree_hash(leaf_hashes[k:])]
    return _merkle_consistency_subproof(m - k, leaf_hashes[k:], False) + [_merkle_tree_hash(leaf_hashes[:k])]


def _canonical_entry_bytes(entry: Mapping[str, object]) -> bytes:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


# ---------------------------------------------------------------------------
# Proof & Tree Head Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExposureRecord:
    """Single immutable holdout/panel evaluation entry in a ``MerkleExposureLedger``."""

    index: int
    panel_name: str
    query_id: str
    protocol_sha256: str
    metric_name: str
    observed_delta: float | None
    timestamp_utc: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "panel_name": self.panel_name,
            "query_id": self.query_id,
            "protocol_sha256": self.protocol_sha256,
            "metric_name": self.metric_name,
            "observed_delta": None if self.observed_delta is None else float(self.observed_delta),
            "timestamp_utc": self.timestamp_utc,
            "metadata": dict(self.metadata),
        }

    def leaf_hash_hex(self) -> str:
        return _merkle_leaf_hash(_canonical_entry_bytes(self.to_dict())).hex()


@dataclass(frozen=True)
class SignedTreeHead:
    """Merkle tree head checkpoint with optional RFC 8032 Ed25519 DSSE attestation."""

    ledger_id: str
    tree_size: int
    root_sha256: str
    timestamp_utc: str
    dsse_envelope: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ledger_id": self.ledger_id,
            "tree_size": self.tree_size,
            "root_sha256": self.root_sha256,
            "timestamp_utc": self.timestamp_utc,
            "dsse_envelope": dict(self.dsse_envelope) if self.dsse_envelope is not None else None,
        }

    def verify_signature(self, ed25519_public_key: bytes | str | None = None) -> tuple[bool, VerificationStatus]:
        if self.dsse_envelope is None or ed25519_public_key is None:
            return False, compute_verification_status(True, "integrity_only_unkeyed_sha256")
        ok, payload, _reason = verify_dsse_envelope(
            self.dsse_envelope,
            public_key=ed25519_public_key,
            expected_artifact_domain="demotic.merkle_exposure_sth.v1",
        )
        if not ok or payload is None:
            return False, "failed"
        try:
            body = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return False, "failed"
        matches = (
            body.get("ledger_id") == self.ledger_id
            and body.get("tree_size") == self.tree_size
            and body.get("root_sha256") == self.root_sha256
            and body.get("timestamp_utc") == self.timestamp_utc
        )
        status = compute_verification_status(matches, "attested_ed25519")
        return matches, status


@dataclass(frozen=True)
class MerkleInclusionProof:
    """RFC 6962 inclusion proof attesting that ``leaf_hash_sha256`` sits at ``leaf_index`` in ``root_sha256``."""

    leaf_index: int
    tree_size: int
    leaf_hash_sha256: str
    root_sha256: str
    audit_path: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "leaf_index": self.leaf_index,
            "tree_size": self.tree_size,
            "leaf_hash_sha256": self.leaf_hash_sha256,
            "root_sha256": self.root_sha256,
            "audit_path": list(self.audit_path),
        }


@dataclass(frozen=True)
class MerkleConsistencyProof:
    """RFC 6962 append-only consistency proof from ``old_size`` -> ``new_size``."""

    old_size: int
    new_size: int
    old_root_sha256: str
    new_root_sha256: str
    consistency_path: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "old_size": self.old_size,
            "new_size": self.new_size,
            "old_root_sha256": self.old_root_sha256,
            "new_root_sha256": self.new_root_sha256,
            "consistency_path": list(self.consistency_path),
        }


# ---------------------------------------------------------------------------
# Independent Stateless RFC 6962 Proof Verifiers
# ---------------------------------------------------------------------------


def verify_merkle_inclusion_proof(proof: MerkleInclusionProof) -> bool:
    """Independently verify an RFC 6962 Merkle inclusion proof (exact bit-level algorithm)."""
    if proof.tree_size <= 0 or not (0 <= proof.leaf_index < proof.tree_size):
        return False
    try:
        node = bytes.fromhex(proof.leaf_hash_sha256)
        expected_root = bytes.fromhex(proof.root_sha256)
        path = [bytes.fromhex(h) for h in proof.audit_path]
    except ValueError:
        return False
    if len(node) != 32 or len(expected_root) != 32 or any(len(h) != 32 for h in path):
        return False

    fn = proof.leaf_index
    sn = proof.tree_size - 1
    for p in path:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            node = _merkle_node_hash(p, node)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            node = _merkle_node_hash(node, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and node == expected_root


def verify_merkle_consistency_proof(proof: MerkleConsistencyProof) -> bool:
    """Independently verify an RFC 6962 append-only consistency proof (exact §2.1.4.2 algorithm)."""
    m = proof.old_size
    n = proof.new_size
    if m < 0 or n < m:
        return False
    try:
        old_root = bytes.fromhex(proof.old_root_sha256)
        new_root = bytes.fromhex(proof.new_root_sha256)
        path = [bytes.fromhex(h) for h in proof.consistency_path]
    except ValueError:
        return False
    if len(old_root) != 32 or len(new_root) != 32 or any(len(h) != 32 for h in path):
        return False

    if m == 0:
        return old_root == hashlib.sha256(b"").digest() and len(path) == 0
    if m == n:
        return old_root == new_root and len(path) == 0
    if not path:
        return False

    # RFC 6962-bis / CT v1 exact consistency verifier
    is_pow2 = (m & (m - 1)) == 0
    proof_nodes = [old_root, *path] if is_pow2 else list(path)

    fn = m - 1
    sn = n - 1
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1

    fr = proof_nodes[0]
    sr = proof_nodes[0]
    for c in proof_nodes[1:]:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            fr = _merkle_node_hash(c, fr)
            sr = _merkle_node_hash(c, sr)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = _merkle_node_hash(sr, c)
        fn >>= 1
        sn >>= 1

    return sn == 0 and fr == old_root and sr == new_root


# ---------------------------------------------------------------------------
# Append-Only Merkle Exposure Ledger
# ---------------------------------------------------------------------------


class MerkleExposureLedger:
    """Tamper-evident append-only holdout/benchmark exposure ledger with RFC 6962 proofs & Lean-4 bounds."""

    def __init__(self, *, ledger_id: str = "demotic_exposure_ledger") -> None:
        if not str(ledger_id).strip():
            raise ValueError("ledger_id must be non-empty.")
        self.ledger_id = str(ledger_id).strip()
        self._records: list[ExposureRecord] = []
        self._leaf_hashes: list[bytes] = []

    @property
    def size(self) -> int:
        return len(self._records)

    @property
    def root_sha256(self) -> str:
        return _merkle_tree_hash(self._leaf_hashes).hex()

    @property
    def records(self) -> tuple[ExposureRecord, ...]:
        return tuple(self._records)

    def panel_exposure_count(self, panel_name: str) -> int:
        target = str(panel_name).strip()
        return sum(1 for r in self._records if r.panel_name == target)

    def record_exposure(
        self,
        *,
        panel_name: str,
        query_id: str,
        protocol_sha256: str = "",
        metric_name: str = "score",
        observed_delta: float | None = None,
        metadata: Mapping[str, object] | None = None,
        timestamp_utc: str | None = None,
    ) -> ExposureRecord:
        """Append a new immutable holdout/panel exposure event and return it."""
        if not str(panel_name).strip() or not str(query_id).strip():
            raise ValueError("panel_name and query_id must be non-empty.")
        if observed_delta is not None:
            observed_delta = check_finite_float("observed_delta", observed_delta)
        ts = str(timestamp_utc) if timestamp_utc else datetime.now(UTC).isoformat()
        rec = ExposureRecord(
            index=len(self._records),
            panel_name=str(panel_name).strip(),
            query_id=str(query_id).strip(),
            protocol_sha256=str(protocol_sha256),
            metric_name=str(metric_name).strip() or "score",
            observed_delta=observed_delta,
            timestamp_utc=ts,
            metadata=dict(metadata) if metadata else {},
        )
        self._records.append(rec)
        self._leaf_hashes.append(_merkle_leaf_hash(_canonical_entry_bytes(rec.to_dict())))
        return rec

    def signed_tree_head(
        self,
        *,
        ed25519_private_key: bytes | str | None = None,
        timestamp_utc: str | None = None,
    ) -> SignedTreeHead:
        """Emit current Merkle Tree Head, optionally signed with RFC 8032 Ed25519 DSSE."""
        ts = str(timestamp_utc) if timestamp_utc else datetime.now(UTC).isoformat()
        root = self.root_sha256
        env: dict[str, object] | None = None
        if ed25519_private_key is not None:
            body = json.dumps(
                {
                    "ledger_id": self.ledger_id,
                    "tree_size": self.size,
                    "root_sha256": root,
                    "timestamp_utc": ts,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            env = sign_dsse_envelope(
                body,
                private_key=ed25519_private_key,
                artifact_domain="demotic.merkle_exposure_sth.v1",
            )
        return SignedTreeHead(
            ledger_id=self.ledger_id,
            tree_size=self.size,
            root_sha256=root,
            timestamp_utc=ts,
            dsse_envelope=env,
        )

    def inclusion_proof(self, index: int) -> MerkleInclusionProof:
        """Generate an RFC 6962 inclusion proof for entry ``index`` against the current tree head."""
        idx = check_int("index", index, low=0, high=self.size - 1)
        path = _merkle_inclusion_path(idx, self._leaf_hashes)
        return MerkleInclusionProof(
            leaf_index=idx,
            tree_size=self.size,
            leaf_hash_sha256=self._leaf_hashes[idx].hex(),
            root_sha256=self.root_sha256,
            audit_path=tuple(h.hex() for h in path),
        )

    def consistency_proof(self, old_size: int) -> MerkleConsistencyProof:
        """Generate an RFC 6962 consistency proof from prior ``old_size`` to current ``self.size``."""
        m = check_int("old_size", old_size, low=0, high=self.size)
        old_root = _merkle_tree_hash(self._leaf_hashes[:m]).hex()
        new_root = self.root_sha256
        if m == 0 or m == self.size:
            path_bytes: list[bytes] = []
        else:
            path_bytes = _merkle_consistency_subproof(m, self._leaf_hashes, True)
        return MerkleConsistencyProof(
            old_size=m,
            new_size=self.size,
            old_root_sha256=old_root,
            new_root_sha256=new_root,
            consistency_path=tuple(h.hex() for h in path_bytes),
        )

    def certify_exposure_budget(
        self,
        *,
        panel_name: str | None = None,
        alpha: RationalLike = "0.05",
        sigma: float | None = None,
        n_panel_samples: int | None = None,
        max_tolerable_bias: float | None = None,
    ) -> TheoremCertificate:
        """Emit Lean-4 exposure-adjusted barrier ``M/alpha`` & adaptive-probe bias certificate.

        Couples the tamper-evident exposure count ``M`` directly to:
        - ``Formal/Stats/NoisyBisect.lean`` (``exposure_bonferroni``): Ville barrier ``M / alpha``.
        - ``Formal/Stats/LeaderboardFit.lean`` (``adaptive_probe_ceil``): adaptive probing bias
          ``sigma * sqrt(2 * ln(M) / n)``.
        """
        m_raw = self.panel_exposure_count(panel_name) if panel_name is not None else self.size
        m_eff = max(1, m_raw)
        a_f = check_unit_open("alpha", alpha)
        barrier_f = Fraction(m_eff, 1) / a_f
        alpha_eff_f = a_f / Fraction(m_eff, 1)

        probe_bias: float | None = None
        max_safe_m: float | None = None
        if sigma is not None and n_panel_samples is not None:
            sd = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
            n_samp = check_int("n_panel_samples", n_panel_samples, low=1)
            probe_bias = sd * math.sqrt(2.0 * math.log(float(m_eff)) / float(n_samp)) if m_eff > 1 else 0.0
            if max_tolerable_bias is not None:
                eps = check_finite_float("max_tolerable_bias", max_tolerable_bias, low=0.0, strict_low=True)
                exp_arg = min(700.0, (n_samp * eps * eps) / (2.0 * sd * sd))
                max_safe_m = math.exp(exp_arg)

        if max_tolerable_bias is not None and probe_bias is not None and probe_bias >= max_tolerable_bias:
            verdict: TheoremVerdict = "refused"
            summary = (
                f"HOLDOUT EXPOSURE BUDGET EXCEEDED: M={m_raw} recorded query(ies) induce adaptive-probe "
                f"bias {probe_bias:.5f} >= tolerance {max_tolerable_bias:.5f} (Ville barrier M/alpha={float(barrier_f):.1f})."
            )
            fix = "Freeze this panel as exploratory-only and evaluate on a fresh, unexposed holdout split."
        elif m_raw > 1:
            verdict = "warning"
            summary = (
                f"REPEATED PANEL EXPOSURE (M={m_raw}): exposure-adjusted Ville barrier raised from "
                f"{float(Fraction(1, 1) / a_f):.1f} to {float(barrier_f):.1f} (alpha_eff={float(alpha_eff_f):.5g}"
                + (f", adaptive-probe bias={probe_bias:.5f}" if probe_bias is not None else "")
                + ")."
            )
            fix = "Apply exposure-adjusted alpha_eff = alpha / M or switch to an untouched sealed validation panel."
        else:
            verdict = "certified"
            summary = (
                f"CLEAN EXPOSURE LEDGER (M={m_raw}): base Ville barrier {float(barrier_f):.1f} "
                f"(Merkle root sha256:{self.root_sha256[:12]})."
            )
            fix = "Holdout panel has zero repeated-query inflation; preserve Merkle STH checkpoint."

        ref = THEOREM_REGISTRY["leaderboard_overfit_barriers"]
        return TheoremCertificate(
            theorem_id=ref.theorem_id,
            lean_module=ref.lean_module,
            verdict=verdict,
            headline_metric="exposure_adjusted_ville_barrier",
            bound_value=float(barrier_f),
            exact_rational=f"{barrier_f.numerator}/{barrier_f.denominator}",
            summary=summary,
            actionable_fix=fix,
            assumptions=(
                "Lean 4 exposure_bonferroni (NoisyBisect.lean): M-query Ville barrier = M / alpha",
                "Lean 4 adaptive_probe_ceil (LeaderboardFit.lean): probe bias <= sigma * sqrt(2 * ln(M) / n)",
            ),
            metrics={
                "ledger_id": self.ledger_id,
                "panel_name": panel_name,
                "recorded_exposures": m_raw,
                "effective_M": m_eff,
                "merkle_root_sha256": self.root_sha256,
                "tree_size": self.size,
                "alpha": float(a_f),
                "alpha_eff": float(alpha_eff_f),
                "exposure_adjusted_ville_barrier": float(barrier_f),
                "adaptive_probe_bias": None if probe_bias is None else round(probe_bias, 6),
                "max_safe_exposures_for_tolerance": None if max_safe_m is None else round(max_safe_m, 2),
                "companion_lean_module": "Formal/Stats/NoisyBisect.lean",
            },
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "demotic.merkle_exposure_ledger.v1",
            "ledger_id": self.ledger_id,
            "tree_size": self.size,
            "root_sha256": self.root_sha256,
            "records": [r.to_dict() for r in self._records],
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        atomic_write_text(out, json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_prior_sth: SignedTreeHead | None = None,
    ) -> MerkleExposureLedger:
        """Load ledger from disk, verifying root hash AND optional append-only consistency with prior STH."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid MerkleExposureLedger JSON payload.")
        ledger = cls(ledger_id=str(raw.get("ledger_id", "demotic_exposure_ledger")))
        recs = raw.get("records", [])
        if not isinstance(recs, list):
            raise ValueError("Invalid records array in MerkleExposureLedger.")
        for expected_idx, item in enumerate(recs):
            if not isinstance(item, Mapping):
                raise ValueError(f"Record {expected_idx} must be a JSON object.")
            if int(item.get("index", -1)) != expected_idx:
                raise ValueError(f"Non-sequential record index at position {expected_idx}: {item.get('index')!r}.")
            rec = ExposureRecord(
                index=expected_idx,
                panel_name=str(item["panel_name"]),
                query_id=str(item["query_id"]),
                protocol_sha256=str(item.get("protocol_sha256", "")),
                metric_name=str(item.get("metric_name", "score")),
                observed_delta=None if item.get("observed_delta") is None else float(item["observed_delta"]),
                timestamp_utc=str(item.get("timestamp_utc", "")),
                metadata=dict(item.get("metadata", {})) if isinstance(item.get("metadata"), Mapping) else {},
            )
            ledger._records.append(rec)
            ledger._leaf_hashes.append(_merkle_leaf_hash(_canonical_entry_bytes(rec.to_dict())))

        recorded_root = str(raw.get("root_sha256", ""))
        recorded_size = int(raw.get("tree_size", -1))
        if recorded_size != ledger.size or recorded_root != ledger.root_sha256:
            raise ValueError(
                f"MerkleExposureLedger integrity check FAILED: recorded (size={recorded_size}, root={recorded_root[:12]}) "
                f"!= recomputed (size={ledger.size}, root={ledger.root_sha256[:12]})."
            )

        if expected_prior_sth is not None:
            if ledger.size < expected_prior_sth.tree_size:
                raise ValueError(
                    f"Append-only rollback detected: loaded tree_size={ledger.size} < prior STH tree_size={expected_prior_sth.tree_size}."
                )
            cproof = ledger.consistency_proof(expected_prior_sth.tree_size)
            tampered_check = MerkleConsistencyProof(
                old_size=expected_prior_sth.tree_size,
                new_size=ledger.size,
                old_root_sha256=expected_prior_sth.root_sha256,
                new_root_sha256=ledger.root_sha256,
                consistency_path=cproof.consistency_path,
            )
            if not verify_merkle_consistency_proof(tampered_check):
                raise ValueError(
                    "Append-only Merkle consistency check FAILED against expected_prior_sth: "
                    "historical exposure entries were modified, deleted, or reordered!"
                )
        return ledger


__all__ = [
    "ExposureRecord",
    "MerkleConsistencyProof",
    "MerkleExposureLedger",
    "MerkleInclusionProof",
    "SignedTreeHead",
    "verify_merkle_consistency_proof",
    "verify_merkle_inclusion_proof",
]
