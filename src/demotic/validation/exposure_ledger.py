"""Cryptographic Append-Only Merkle Exposure Ledger, Self-Pricing Foreclosure & Certified Negative Results (`demotic.validation.exposure_ledger`, Layer 6 — MS-2, MS-15, MS-16).

Makes retroactive editing, silent holdout burn, and deletion of failed benchmark evaluations
cryptographically detectable to any verifier holding an earlier ``SignedTreeHead`` (or witness
co-signature) by recording every dataset/panel query in an **RFC 6962-compliant SHA-256 Merkle tree**:

- Domain-separated leaf (``0x00 || payload``) and interior-node (``0x01 || left || right``) hashing
  (immune to second-preimage tree-forging attacks).
- Exact **Merkle Inclusion Proofs** proving any recorded query is in the committed tree head.
- Exact **Merkle Consistency Proofs** proving a newer tree head (size ``n``) is a strict append-only
  extension of an older tree head (size ``m <= n``) with zero deletions, edits, or reorderings.
- **Lineage Chaining & Witness Co-Signatures (§3.5)**: every ``SignedTreeHead`` binds
  ``prev_sth_root_sha256`` and optional independent ``witness_signatures`` (Ed25519 DSSE),
  verified end-to-end by ``verify_sth_lineage()``.
- **Self-Pricing Attainability Foreclosure (MS-15)**: ``pre_register_exposure()`` and
  ``certify_exposure_budget(..., target_effect_size=...)`` price the next exposure against
  ``certify_attainability`` and emit ``foreclosed`` BEFORE compute is spent when ``n_panel_samples``
  falls below the exposure-adjusted floor.
- **Certified Negative Results (MS-16)**: ``certify_negative_result()`` bundles the hash-committed
  protocol, exact minimum detectable effect size (MDE at 80% power), Merkle inclusion + consistency
  proofs, observed outcome, attainability certificate, and Ed25519 DSSE attestation.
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
from typing import Literal

from demotic.core.crypto import (
    VerificationStatus,
    compute_verification_status,
    sign_dsse_envelope,
    verify_dsse_envelope,
)
from demotic.core.evidence import DemoticReport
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
from demotic.theorems.moonshot_v171 import certify_attainability, min_detectable_effect_size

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


def _merkle_consistency_subproof(
    m: int, leaf_hashes: Sequence[bytes], complete: bool
) -> list[bytes]:
    n = len(leaf_hashes)
    if m == n:
        return [] if complete else [_merkle_tree_hash(leaf_hashes)]
    k = _largest_power_of_two_less_than(n)
    if m <= k:
        return _merkle_consistency_subproof(m, leaf_hashes[:k], complete) + [
            _merkle_tree_hash(leaf_hashes[k:])
        ]
    return _merkle_consistency_subproof(m - k, leaf_hashes[k:], False) + [
        _merkle_tree_hash(leaf_hashes[:k])
    ]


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
class SignedTreeHead(DemoticReport):
    """Merkle tree head checkpoint with ``prev_sth_root_sha256`` lineage, Ed25519 DSSE, and witness co-signatures."""

    ledger_id: str
    tree_size: int
    root_sha256: str
    timestamp_utc: str
    prev_sth_root_sha256: str = ""
    dsse_envelope: dict[str, object] | None = None
    witness_signatures: tuple[dict[str, object], ...] = ()

    def canonical_statement_bytes(self) -> bytes:
        return json.dumps(
            {
                "ledger_id": self.ledger_id,
                "tree_size": self.tree_size,
                "root_sha256": self.root_sha256,
                "prev_sth_root_sha256": self.prev_sth_root_sha256,
                "timestamp_utc": self.timestamp_utc,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def verify_signature(
        self,
        ed25519_public_key: bytes | str | None = None,
        *,
        witness_public_keys: Mapping[str, bytes | str] | None = None,
        min_witnesses: int = 0,
    ) -> tuple[bool, VerificationStatus]:
        if self.dsse_envelope is None or ed25519_public_key is None:
            if min_witnesses > 0:
                return False, "failed"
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
            and body.get("prev_sth_root_sha256", "") == self.prev_sth_root_sha256
            and body.get("timestamp_utc") == self.timestamp_utc
        )
        if not matches:
            return False, "failed"

        if witness_public_keys is not None or min_witnesses > 0:
            verified_witnesses: set[str] = set()
            w_keys = witness_public_keys or {}
            expected_stmt = self.canonical_statement_bytes()
            for w_entry in self.witness_signatures:
                wid = str(w_entry.get("witness_id", ""))
                w_env = w_entry.get("dsse_envelope")
                if not wid or wid not in w_keys or not isinstance(w_env, Mapping):
                    continue
                w_ok, w_payload, _ = verify_dsse_envelope(
                    w_env,
                    public_key=w_keys[wid],
                    expected_artifact_domain="demotic.merkle_exposure_sth_witness.v1",
                )
                if w_ok and w_payload == expected_stmt:
                    verified_witnesses.add(wid)
            if len(verified_witnesses) < max(0, int(min_witnesses)):
                return False, "failed"

        status = compute_verification_status(True, "attested_ed25519")
        return True, status


def cosign_tree_head(
    sth: SignedTreeHead,
    *,
    witness_id: str,
    ed25519_private_key: bytes | str,
) -> SignedTreeHead:
    """Attach an independent second-party Ed25519 DSSE witness co-signature to ``sth`` (§3.5)."""
    wid = str(witness_id).strip()
    if not wid:
        raise ValueError("witness_id must be non-empty.")
    env = sign_dsse_envelope(
        sth.canonical_statement_bytes(),
        private_key=ed25519_private_key,
        artifact_domain="demotic.merkle_exposure_sth_witness.v1",
    )
    entry: dict[str, object] = {
        "witness_id": wid,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dsse_envelope": dict(env),
    }
    return SignedTreeHead(
        ledger_id=sth.ledger_id,
        tree_size=sth.tree_size,
        root_sha256=sth.root_sha256,
        timestamp_utc=sth.timestamp_utc,
        prev_sth_root_sha256=sth.prev_sth_root_sha256,
        dsse_envelope=dict(sth.dsse_envelope) if sth.dsse_envelope is not None else None,
        witness_signatures=(*sth.witness_signatures, entry),
    )


def verify_sth_lineage(
    sth_history: Sequence[SignedTreeHead],
    *,
    ed25519_public_key: bytes | str | None = None,
    witness_public_keys: Mapping[str, bytes | str] | None = None,
    min_witnesses: int = 0,
    consistency_proofs: Sequence[MerkleConsistencyProof] | None = None,
    allow_single_sth: bool = False,
) -> tuple[bool, list[str]]:
    """Verify monotonic size, unbroken ``prev_sth_root_sha256`` lineage, optional signatures/witnesses, and consistency.

    Refuses single-element histories by default (``allow_single_sth=False``) because a lone STH
    cannot prove absence of ledger rollback or scrubbing.
    """
    failures: list[str] = []
    if not sth_history:
        return False, ["Empty STH history cannot verify lineage."]
    if len(sth_history) == 1 and not allow_single_sth:
        return False, [
            "Single-STH history cannot prove absence of ledger rollback/scrubbing; "
            "supply >= 2 chained SignedTreeHeads (or pass allow_single_sth=True for genesis check)."
        ]
    for idx, sth in enumerate(sth_history):
        if ed25519_public_key is not None or min_witnesses > 0:
            ok, _status = sth.verify_signature(
                ed25519_public_key,
                witness_public_keys=witness_public_keys,
                min_witnesses=min_witnesses,
            )
            if not ok:
                failures.append(
                    f"STH[{idx}] (size={sth.tree_size}) failed signature/witness verification."
                )
        if idx > 0:
            prev = sth_history[idx - 1]
            if sth.ledger_id != prev.ledger_id:
                failures.append(
                    f"STH[{idx}] ledger_id mismatch ({sth.ledger_id!r} != {prev.ledger_id!r})."
                )
            if sth.tree_size < prev.tree_size:
                failures.append(
                    f"STH[{idx}] rollback detected: tree_size={sth.tree_size} < previous {prev.tree_size}."
                )
            if sth.prev_sth_root_sha256 != prev.root_sha256:
                failures.append(
                    f"STH[{idx}] broken prev_sth_root_sha256 lineage: expected {prev.root_sha256[:12]}, "
                    f"got {sth.prev_sth_root_sha256[:12]!r} (possible scrubbed/rebuilt ledger fork)."
                )
            if consistency_proofs is not None and (idx - 1) < len(consistency_proofs):
                cp = consistency_proofs[idx - 1]
                if (
                    cp.old_size != prev.tree_size
                    or cp.new_size != sth.tree_size
                    or cp.old_root_sha256 != prev.root_sha256
                    or cp.new_root_sha256 != sth.root_sha256
                    or not verify_merkle_consistency_proof(cp)
                ):
                    failures.append(
                        f"STH[{idx}] failed RFC 6962 consistency proof from STH[{idx - 1}]."
                    )
    return len(failures) == 0, failures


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
        self._last_sth_root: str = ""
        self._sth_log: list[SignedTreeHead] = []

    @property
    def size(self) -> int:
        return len(self._records)

    @property
    def root_sha256(self) -> str:
        return _merkle_tree_hash(self._leaf_hashes).hex()

    @property
    def records(self) -> tuple[ExposureRecord, ...]:
        return tuple(self._records)

    @property
    def sth_log(self) -> tuple[SignedTreeHead, ...]:
        """Append-only history of emitted SignedTreeHead checkpoints persisted across save/load."""
        return tuple(self._sth_log)

    @property
    def last_sth_root_sha256(self) -> str:
        """Read-only SHA-256 hex digest of the latest emitted SignedTreeHead (empty string before first STH)."""
        return self._last_sth_root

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
        prev_sth_root_sha256: str | None = None,
        timestamp_utc: str | None = None,
    ) -> SignedTreeHead:
        """Emit current Merkle Tree Head chained to persisted ``_last_sth_root`` and append it to ``sth_log``."""
        if self._sth_log:
            max_logged_size = max(s.tree_size for s in self._sth_log)
            if self.size < max_logged_size:
                raise ValueError(
                    f"Refusing STH rollback: current tree_size={self.size} < persisted STH log "
                    f"max tree_size={max_logged_size}."
                )
        ts = str(timestamp_utc) if timestamp_utc else datetime.now(UTC).isoformat()
        root = self.root_sha256
        prev_root = (
            self._last_sth_root if prev_sth_root_sha256 is None else str(prev_sth_root_sha256)
        )
        if self._sth_log and prev_root != self._last_sth_root:
            raise ValueError(
                f"Refusing forked STH lineage: prev_sth_root_sha256={prev_root[:12]!r} "
                f"!= persisted last_sth_root_sha256={self._last_sth_root[:12]!r}."
            )
        sth_unsigned = SignedTreeHead(
            ledger_id=self.ledger_id,
            tree_size=self.size,
            root_sha256=root,
            timestamp_utc=ts,
            prev_sth_root_sha256=prev_root,
        )
        env: dict[str, object] | None = None
        if ed25519_private_key is not None:
            env = sign_dsse_envelope(
                sth_unsigned.canonical_statement_bytes(),
                private_key=ed25519_private_key,
                artifact_domain="demotic.merkle_exposure_sth.v1",
            )
        emitted = SignedTreeHead(
            ledger_id=self.ledger_id,
            tree_size=self.size,
            root_sha256=root,
            timestamp_utc=ts,
            prev_sth_root_sha256=prev_root,
            dsse_envelope=env,
        )
        self._last_sth_root = root
        self._sth_log.append(emitted)
        return emitted

    def pre_register_exposure(
        self,
        *,
        panel_name: str,
        query_id: str,
        protocol_sha256: str,
        metric_name: str,
        target_effect_size: float,
        sigma: float,
        n_panel_samples: int,
        alpha: RationalLike = "0.05",
        target_power: float = 0.80,
        max_abs_delta: float | None = None,
        stopping_rule: str = "wsr_anytime_eprocess",
        allow_foreclosed: bool = False,
    ) -> tuple[ExposureRecord, TheoremCertificate]:
        """MS-15 Self-Pricing Pre-Registration: price the next query at M=panel_count+1 BEFORE spending compute.

        Computes the exact MS-1 attainability certificate at the upcoming exposure count ``M = count + 1``
        and commits the protocol hash, attainability verdict, stopping rule, and ``prev_sth_root``
        into the Merkle leaf. Raises ``ValueError`` if foreclosed unless ``allow_foreclosed=True``.
        """
        upcoming_m = self.panel_exposure_count(panel_name) + 1
        att_cert = certify_attainability(
            effect_size=target_effect_size,
            sigma=sigma,
            n_samples=n_panel_samples,
            alpha=alpha,
            target_power=target_power,
            n_exposures=upcoming_m,
            max_abs_delta=max_abs_delta,
        )
        foreclosed = not bool(att_cert.metrics.get("attainable", False))
        if foreclosed and not allow_foreclosed:
            raise ValueError(
                f"Exposure #{upcoming_m} on panel {panel_name!r} is FORECLOSED before execution: "
                f"{att_cert.summary} Pass allow_foreclosed=True to log an exploratory/negative-result entry."
            )
        rec = self.record_exposure(
            panel_name=panel_name,
            query_id=query_id,
            protocol_sha256=protocol_sha256,
            metric_name=metric_name,
            observed_delta=None,
            metadata={
                "kind": "preregistration",
                "upcoming_exposure_index": upcoming_m,
                "stopping_rule": str(stopping_rule),
                "prev_sth_root_sha256": self._last_sth_root,
                "foreclosed": foreclosed,
                "attainability_verdict": att_cert.verdict,
                "attainability_cert_sha256": att_cert.certificate_content_sha256,
                "n_min_t_power": att_cert.metrics.get("n_min_t_power"),
                "n_min_eprocess": att_cert.metrics.get("n_min_eprocess"),
            },
        )
        return rec, att_cert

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

    def consistency_proof(
        self,
        old_size: int,
        new_size: int | None = None,
    ) -> MerkleConsistencyProof:
        """Generate an RFC 6962 §2.1.2 append-only consistency proof from ``old_size`` to ``new_size`` (default ``self.size``)."""
        n = (
            self.size
            if new_size is None
            else check_int("new_size", new_size, low=0, high=self.size)
        )
        m = check_int("old_size", old_size, low=0, high=n)
        prefix = self._leaf_hashes[:n]
        old_root = _merkle_tree_hash(prefix[:m]).hex()
        new_root = _merkle_tree_hash(prefix).hex()
        if m == 0 or m == n:
            path_bytes: list[bytes] = []
        else:
            path_bytes = _merkle_consistency_subproof(m, prefix, True)
        return MerkleConsistencyProof(
            old_size=m,
            new_size=n,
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
        target_effect_size: float | None = None,
        target_power: float = 0.80,
        max_abs_delta: float | None = None,
    ) -> TheoremCertificate:
        """Emit Lean-4 exposure-adjusted barrier ``M/alpha``, adaptive-probe bias & MS-15 foreclosure certificate.

        Couples the tamper-evident exposure count ``M`` directly to:
        - ``Formal/Stats/NoisyBisect.lean`` (``exposure_bonferroni``): Ville barrier ``M / alpha``.
        - ``Formal/Stats/LeaderboardFit.lean`` (``probe_ceiling_threshold_iff`` &
          ``max_subgaussian_expectation``): adaptive probing bias ``sigma * sqrt(2 * ln(M) / n)``.
        - MS-15 Self-Pricing Foreclosure: when ``target_effect_size``, ``sigma``, and ``n_panel_samples``
          are provided, evaluates ``certify_attainability`` at the current exposure count ``M`` and flags
          ``foreclosed=True`` if the panel can no longer detect the planned effect.
        """
        m_raw = self.panel_exposure_count(panel_name) if panel_name is not None else self.size
        m_eff = max(1, m_raw)
        a_f = check_unit_open("alpha", alpha)
        barrier_f = Fraction(m_eff, 1) / a_f
        alpha_eff_f = a_f / Fraction(m_eff, 1)

        probe_bias: float | None = None
        max_safe_m: float | None = None
        att_cert: TheoremCertificate | None = None
        foreclosed = False
        if sigma is not None and n_panel_samples is not None:
            sd = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
            n_samp = check_int("n_panel_samples", n_panel_samples, low=1)
            probe_bias = (
                sd * math.sqrt(2.0 * math.log(float(m_eff)) / float(n_samp)) if m_eff > 1 else 0.0
            )
            if max_tolerable_bias is not None:
                eps = check_finite_float(
                    "max_tolerable_bias", max_tolerable_bias, low=0.0, strict_low=True
                )
                exp_arg = min(700.0, (n_samp * eps * eps) / (2.0 * sd * sd))
                max_safe_m = math.exp(exp_arg)
            if target_effect_size is not None:
                att_cert = certify_attainability(
                    effect_size=target_effect_size,
                    sigma=sd,
                    n_samples=n_samp,
                    alpha=alpha,
                    target_power=target_power,
                    n_exposures=m_eff,
                    max_abs_delta=max_abs_delta,
                )
                foreclosed = not bool(att_cert.metrics.get("attainable", False))

        if foreclosed and att_cert is not None:
            verdict: TheoremVerdict = att_cert.verdict
            summary = (
                f"QUERY FORECLOSED (M={m_raw}, panel n={n_panel_samples}): "
                f"{att_cert.summary} Stop or widen the minimum effect size you will claim."
            )
            fix = att_cert.actionable_fix
        elif (
            max_tolerable_bias is not None
            and probe_bias is not None
            and probe_bias >= max_tolerable_bias
        ):
            verdict = "refused"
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
                "Lean 4 probe_ceiling_threshold_iff (LeaderboardFit.lean): probe bias <= sigma * sqrt(2 * ln(M) / n)",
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
                "max_safe_exposures_for_tolerance": None
                if max_safe_m is None
                else round(max_safe_m, 2),
                "foreclosed": foreclosed,
                "n_min_t_power": att_cert.metrics.get("n_min_t_power")
                if att_cert is not None
                else None,
                "n_min_eprocess": att_cert.metrics.get("n_min_eprocess")
                if att_cert is not None
                else None,
                "companion_lean_module": "Formal/Stats/NoisyBisect.lean",
            },
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "demotic.merkle_exposure_ledger.v2",
            "ledger_id": self.ledger_id,
            "tree_size": self.size,
            "root_sha256": self.root_sha256,
            "last_sth_root_sha256": self._last_sth_root,
            "sth_log": [s.to_dict() for s in self._sth_log],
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
        ed25519_public_key: bytes | str | None = None,
        witness_public_keys: Mapping[str, bytes | str] | None = None,
        min_witnesses: int = 0,
        integrity_mode: Literal["strict", "allow_unsigned_empty_sth_log"] = "strict",
    ) -> MerkleExposureLedger:
        """Load ledger from disk, verifying root hash, persisted STH lineage, and optional prior STH consistency.

        In default ``integrity_mode="strict"``, refuses any non-empty ledger with an empty
        ``sth_log`` (closing rebuilt-ledger STH scrubbing even when ``expected_prior_sth`` is
        omitted) and refuses ``ed25519_public_key`` / ``min_witnesses > 0`` verification against an
        empty ``sth_log``.
        """
        if integrity_mode not in ("strict", "allow_unsigned_empty_sth_log"):
            raise ValueError(
                "integrity_mode must be 'strict' or 'allow_unsigned_empty_sth_log', "
                f"got {integrity_mode!r}."
            )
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
                raise ValueError(
                    f"Non-sequential record index at position {expected_idx}: {item.get('index')!r}."
                )
            rec = ExposureRecord(
                index=expected_idx,
                panel_name=str(item["panel_name"]),
                query_id=str(item["query_id"]),
                protocol_sha256=str(item.get("protocol_sha256", "")),
                metric_name=str(item.get("metric_name", "score")),
                observed_delta=None
                if item.get("observed_delta") is None
                else float(item["observed_delta"]),
                timestamp_utc=str(item.get("timestamp_utc", "")),
                metadata=dict(item.get("metadata", {}))
                if isinstance(item.get("metadata"), Mapping)
                else {},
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

        raw_sth_log = raw.get("sth_log", [])
        if not isinstance(raw_sth_log, list):
            raise ValueError("Invalid sth_log array in MerkleExposureLedger.")
        parsed_sths: list[SignedTreeHead] = []
        for idx_s, s_item in enumerate(raw_sth_log):
            if not isinstance(s_item, Mapping):
                raise ValueError(f"Invalid sth_log entry at index {idx_s}.")
            raw_ws = s_item.get("witness_signatures", [])
            ws_tuple = (
                tuple(dict(w) for w in raw_ws if isinstance(w, Mapping))
                if isinstance(raw_ws, list)
                else ()
            )
            raw_env = s_item.get("dsse_envelope")
            sth = SignedTreeHead(
                ledger_id=str(s_item.get("ledger_id", ledger.ledger_id)),
                tree_size=int(s_item["tree_size"]),
                root_sha256=str(s_item["root_sha256"]),
                timestamp_utc=str(s_item.get("timestamp_utc", "")),
                prev_sth_root_sha256=str(s_item.get("prev_sth_root_sha256", "")),
                dsse_envelope=dict(raw_env) if isinstance(raw_env, Mapping) else None,
                witness_signatures=ws_tuple,
            )
            if sth.ledger_id != ledger.ledger_id:
                raise ValueError(
                    f"Persisted sth_log[{idx_s}] ledger_id {sth.ledger_id!r} != {ledger.ledger_id!r}."
                )
            if sth.tree_size < 0 or sth.tree_size > ledger.size:
                raise ValueError(
                    f"Persisted sth_log[{idx_s}] rollback/tampering detected: "
                    f"sth.tree_size={sth.tree_size} exceeds loaded ledger size={ledger.size}."
                )
            prefix_root = _merkle_tree_hash(ledger._leaf_hashes[: sth.tree_size]).hex()
            if prefix_root != sth.root_sha256:
                raise ValueError(
                    f"Persisted sth_log[{idx_s}] (size={sth.tree_size}) root mismatch: "
                    f"expected {sth.root_sha256[:12]}, recomputed {prefix_root[:12]} "
                    "(historical exposure entries were modified or rebuilt)."
                )
            parsed_sths.append(sth)

        if parsed_sths:
            ok_lin, lin_errs = verify_sth_lineage(
                parsed_sths,
                ed25519_public_key=ed25519_public_key,
                witness_public_keys=witness_public_keys,
                min_witnesses=min_witnesses,
                allow_single_sth=True,
            )
            if not ok_lin:
                raise ValueError(
                    "Persisted MerkleExposureLedger STH lineage verification FAILED: "
                    + "; ".join(lin_errs)
                )
            ledger._sth_log = parsed_sths
            ledger._last_sth_root = parsed_sths[-1].root_sha256
            recorded_last = str(raw.get("last_sth_root_sha256", ""))
            if recorded_last and recorded_last != ledger._last_sth_root:
                raise ValueError(
                    f"Persisted last_sth_root_sha256 ({recorded_last[:12]}) != "
                    f"sth_log[-1].root_sha256 ({ledger._last_sth_root[:12]})."
                )
        else:
            recorded_last = str(raw.get("last_sth_root_sha256", "") or "")
            if recorded_last:
                raise ValueError(
                    "Persisted MerkleExposureLedger has non-empty last_sth_root_sha256 "
                    f"({recorded_last[:12]}) but empty sth_log (possible STH log scrubbing/tampering)."
                )
            if ed25519_public_key is not None or min_witnesses > 0:
                raise ValueError(
                    "Cannot verify Ed25519/witness attestation on a MerkleExposureLedger with an "
                    "empty sth_log (possible rebuilt/scrubbed ledger without SignedTreeHead checkpoints)."
                )
            if ledger.size > 0 and integrity_mode != "allow_unsigned_empty_sth_log":
                raise ValueError(
                    f"Refusing to load non-empty MerkleExposureLedger (size={ledger.size}) with "
                    "empty sth_log in strict mode (possible rebuilt/scrubbed ledger without "
                    "SignedTreeHead checkpoints). Emit signed_tree_head() before save(), or pass "
                    "integrity_mode='allow_unsigned_empty_sth_log' explicitly for uncheckpointed scratch files."
                )
            ledger._last_sth_root = ""

        # Verify no exposure record references a prev_sth_root_sha256 that was scrubbed from sth_log
        known_sth_roots = {s.root_sha256 for s in ledger._sth_log}
        for rec in ledger._records:
            ref_root = str(rec.metadata.get("prev_sth_root_sha256", "") or "")
            if ref_root and ref_root not in known_sth_roots:
                raise ValueError(
                    f"Persisted record #{rec.index} references prev_sth_root_sha256={ref_root[:12]} "
                    "which is missing from sth_log (possible STH log scrubbing/tampering)."
                )

        if expected_prior_sth is not None:
            if not isinstance(expected_prior_sth, SignedTreeHead):
                raise TypeError(
                    "expected_prior_sth must be a SignedTreeHead instance (not a raw root hex string), "
                    f"got {type(expected_prior_sth).__name__}. Pass the SignedTreeHead returned by "
                    "ledger.signed_tree_head() or SignedTreeHead.from_dict(...)."
                )
            if ed25519_public_key is not None or min_witnesses > 0:
                ok_prior, _ = expected_prior_sth.verify_signature(
                    ed25519_public_key,
                    witness_public_keys=witness_public_keys,
                    min_witnesses=min_witnesses,
                )
                if not ok_prior:
                    raise ValueError(
                        "Supplied expected_prior_sth failed Ed25519/witness signature verification."
                    )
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


# ---------------------------------------------------------------------------
# MS-16: Falsifiable Certified Negative Result Artifact
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NegativeResultCertificate(DemoticReport):
    """MS-16 machine-checkable negative-result artifact proving MDE ceiling + zero hidden exposures."""

    study_name: str
    panel_name: str
    metric_name: str
    protocol_sha256: str
    n_samples: int
    n_exposures: int
    sigma: float
    alpha: float
    target_power: float
    observed_effect: float
    min_detectable_effect: float
    effect_ruled_out_above_mde: bool
    attainability_certificate: TheoremCertificate
    exposure_budget_certificate: TheoremCertificate
    prereg_sth: SignedTreeHead
    final_sth: SignedTreeHead
    consistency_proof: MerkleConsistencyProof
    inclusion_proofs: tuple[MerkleInclusionProof, ...]
    all_merkle_proofs_verified: bool
    verification_status: VerificationStatus
    dsse_envelope: dict[str, object] | None = None
    summary: str = ""


def certify_negative_result(
    *,
    study_name: str,
    panel_name: str,
    metric_name: str,
    protocol_spec: Mapping[str, object] | str,
    observed_effect: float,
    sigma: float,
    n_samples: int,
    ledger: MerkleExposureLedger,
    prereg_sth: SignedTreeHead | None = None,
    alpha: RationalLike = "0.05",
    target_power: float = 0.80,
    max_abs_delta: float | None = None,
    ed25519_private_key: bytes | str | None = None,
) -> NegativeResultCertificate:
    """Emit an MS-16 falsifiable Negative Result Certificate backed by MS-1 + RFC 6962 Merkle proofs.

    Certifies in one auditable, optionally Ed25519-DSSE-attested bundle:
      1. What was asked (canonical ``protocol_sha256``).
      2. Exact minimum detectable effect size ``min_detectable_effect`` at ``target_power``,
         ``n_samples``, ``sigma``, ``alpha``, and ``M`` recorded panel exposures.
      3. Cryptographic proof that no attempts were hidden between ``prereg_sth`` and ``final_sth``
         (RFC 6962 consistency proof + inclusion proof for every panel exposure).
      4. Exact MS-1 attainability certificate for the observed effect and exposure budget certificate.
    """
    obs = check_finite_float("observed_effect", observed_effect)
    sd = check_finite_float("sigma", sigma, low=0.0, strict_low=True)
    n = check_int("n_samples", n_samples, low=2)
    a_f = check_unit_open("alpha", alpha)
    pwr = check_finite_float(
        "target_power", target_power, low=0.0, high=1.0, strict_low=True, strict_high=True
    )

    proto_bytes = (
        protocol_spec.encode("utf-8")
        if isinstance(protocol_spec, str)
        else json.dumps(protocol_spec, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    )
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()

    base_sth = (
        prereg_sth
        if prereg_sth is not None
        else ledger.signed_tree_head(ed25519_private_key=ed25519_private_key)
    )
    ledger.record_exposure(
        panel_name=panel_name,
        query_id=f"{study_name}_negative_result",
        protocol_sha256=proto_sha,
        metric_name=metric_name,
        observed_delta=obs,
        metadata={"kind": "certified_negative_result", "n_samples": n, "sigma": sd},
    )
    final_sth = ledger.signed_tree_head(
        ed25519_private_key=ed25519_private_key,
    )
    m_exp = max(1, ledger.panel_exposure_count(panel_name))
    mde = min_detectable_effect_size(
        sigma=sd,
        n_samples=n,
        alpha=alpha,
        target_power=pwr,
        n_exposures=m_exp,
    )
    att_cert = certify_attainability(
        effect_size=obs if obs > 0.0 else 0.0,
        sigma=sd,
        n_samples=n,
        alpha=alpha,
        target_power=pwr,
        n_exposures=m_exp,
        max_abs_delta=max_abs_delta,
    )
    exp_cert = ledger.certify_exposure_budget(
        panel_name=panel_name,
        alpha=alpha,
        sigma=sd,
        n_panel_samples=n,
        target_effect_size=obs if obs > 0.0 else None,
        target_power=pwr,
        max_abs_delta=max_abs_delta,
    )

    cproof_raw = ledger.consistency_proof(base_sth.tree_size)
    cproof = MerkleConsistencyProof(
        old_size=base_sth.tree_size,
        new_size=final_sth.tree_size,
        old_root_sha256=base_sth.root_sha256,
        new_root_sha256=final_sth.root_sha256,
        consistency_path=cproof_raw.consistency_path,
    )
    panel_indices = [r.index for r in ledger.records if r.panel_name == str(panel_name).strip()]
    incl_proofs = tuple(ledger.inclusion_proof(i) for i in panel_indices)
    proofs_ok = verify_merkle_consistency_proof(cproof) and all(
        verify_merkle_inclusion_proof(ip) for ip in incl_proofs
    )
    ruled_out = abs(obs) < mde

    dsse_env: dict[str, object] | None = None
    if ed25519_private_key is not None:
        bundle_bytes = json.dumps(
            {
                "study_name": study_name,
                "panel_name": panel_name,
                "metric_name": metric_name,
                "protocol_sha256": proto_sha,
                "n_samples": n,
                "n_exposures": m_exp,
                "sigma": sd,
                "alpha": float(a_f),
                "observed_effect": obs,
                "min_detectable_effect": round(mde, 8),
                "prereg_root_sha256": base_sth.root_sha256,
                "final_root_sha256": final_sth.root_sha256,
                "attainability_cert_sha256": att_cert.certificate_content_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        dsse_env = sign_dsse_envelope(
            bundle_bytes,
            private_key=ed25519_private_key,
            artifact_domain="demotic.negative_result_certificate.v1",
        )
    v_status = compute_verification_status(
        proofs_ok,
        "attested_ed25519" if dsse_env is not None else "integrity_only_unkeyed_sha256",
    )
    n_req_obs = att_cert.metrics.get("n_min_t_power")
    summary = (
        f"Certified Negative Result [{study_name} | {panel_name}/{metric_name}]: "
        f"observed={obs:+.5f}, MDE({pwr:.0%} power, n={n}, sigma={sd:.4g}, alpha={float(a_f):g}, M={m_exp})={mde:.5f}"
        + (f" (n_required for observed effect={n_req_obs})" if n_req_obs is not None else "")
        + f"; Merkle proofs verified={proofs_ok} ({len(incl_proofs)} exposures), status={v_status}."
    )
    return NegativeResultCertificate(
        study_name=study_name,
        panel_name=panel_name,
        metric_name=metric_name,
        protocol_sha256=proto_sha,
        n_samples=n,
        n_exposures=m_exp,
        sigma=sd,
        alpha=float(a_f),
        target_power=pwr,
        observed_effect=obs,
        min_detectable_effect=round(mde, 8),
        effect_ruled_out_above_mde=ruled_out,
        attainability_certificate=att_cert,
        exposure_budget_certificate=exp_cert,
        prereg_sth=base_sth,
        final_sth=final_sth,
        consistency_proof=cproof,
        inclusion_proofs=incl_proofs,
        all_merkle_proofs_verified=proofs_ok,
        verification_status=v_status,
        dsse_envelope=dsse_env,
        summary=summary,
    )


__all__ = [
    "ExposureRecord",
    "MerkleConsistencyProof",
    "MerkleExposureLedger",
    "MerkleInclusionProof",
    "NegativeResultCertificate",
    "SignedTreeHead",
    "certify_negative_result",
    "cosign_tree_head",
    "verify_merkle_consistency_proof",
    "verify_merkle_inclusion_proof",
    "verify_sth_lineage",
]
