"""Content-addressed, cryptographically attested CatCIF archives (MS-26).

Implements Chaperone-compatible ``archive.catcif:entry_id`` concatenated-mmCIF
archives with two zero-lock-in layers:

1. **Standard CatCIF stream (``*.catcif``)**: plain concatenated mmCIF blocks
   delimited by ``data_<entry_id>`` headers—readable natively by Chaperone,
   ``catcif-tools``, AtomWorks, Biotite, and standard mmCIF tools.
2. **Companion cryptographic index (``*.catcif.idx.json``)**: O(1) byte-offset
   random access, per-entry SHA-256 digests, an RFC 6962 binary Merkle root over
   sorted ``(entry_id, sha256)`` leaves, and optional fail-closed RFC 8032
   Ed25519 DSSE or domain-separated HMAC-SHA256 attestation across Demotic's
   5-state ``VerificationStatus`` model.

Keep this module Layer-1 pure-Python (zero eager ``torch``/``tmol``/``biotite``
imports) so ``Pose.from_file("run.catcif:design_001")`` preserves ``<5 ms``
cold startup.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from demotic.core.crypto import (
    VerificationStatus,
    build_in_toto_statement,
    canonical_json_bytes,
    compute_hmac_sha256,
    compute_sha256_hex,
    compute_verification_status,
    ed25519_public_key_from_private,
    sign_dsse_envelope,
    verify_dsse_envelope,
    verify_hmac_sha256,
)
from demotic.core.evidence import DemoticReport
from demotic.core.utils import atomic_write_bytes, atomic_write_json

CATCIF_SUFFIX = ".catcif"
CATCIF_TAG_SEP = ":"
CATCIF_INDEX_SUFFIX = ".idx.json"
CATCIF_HMAC_DOMAIN = "demotic:catcif:v1"
CATCIF_DSSE_PAYLOAD_TYPE = "application/vnd.in-toto+json"
_DATA_HEADER_RE = re.compile(rb"^data_([^\s]+)\s*$", re.MULTILINE)
_VALID_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def is_catcif_path(path: str | Path) -> bool:
    """Return ``True`` iff ``path`` is a Chaperone-compatible ``archive.catcif:entry_id`` URI."""
    raw = str(path)
    marker = f"{CATCIF_SUFFIX}{CATCIF_TAG_SEP}"
    idx = raw.lower().find(marker)
    if idx <= 0:
        return False
    entry_id = raw[idx + len(marker) :]
    return bool(entry_id) and ("/" not in entry_id) and ("\\" not in entry_id)


def split_catcif_path(path: str | Path) -> tuple[Path, str]:
    """Split ``archive.catcif:entry_id`` into ``(archive_path, entry_id)``."""
    raw = str(path)
    marker = f"{CATCIF_SUFFIX}{CATCIF_TAG_SEP}"
    idx = raw.lower().find(marker)
    if idx <= 0:
        raise ValueError(
            f"Expected a CatCIF URI of the form '<archive>.catcif:<entry_id>', got {raw!r}."
        )
    archive_str = raw[: idx + len(CATCIF_SUFFIX)]
    entry_id = raw[idx + len(marker) :]
    if not entry_id or "/" in entry_id or "\\" in entry_id:
        raise ValueError(f"Invalid CatCIF entry_id {entry_id!r} in {raw!r}.")
    return Path(archive_str), entry_id


def catcif_index_path(archive_path: str | Path) -> Path:
    """Return the companion ``*.catcif.idx.json`` path for ``archive_path``."""
    p = Path(archive_path)
    return Path(f"{p}{CATCIF_INDEX_SUFFIX}")


def _rfc6962_merkle_root(leaves: list[bytes]) -> str:
    """Compute an RFC 6962 domain-separated binary SHA-256 Merkle root hex digest."""
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + leaf).digest() for leaf in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
            else:
                nxt.append(level[i])
        level = nxt
    return level[0].hex()


def _normalize_entry_id(entry_id: str) -> str:
    clean = entry_id.strip()
    if not clean or not _VALID_ENTRY_ID_RE.match(clean):
        raise ValueError(
            f"CatCIF entry_id must match [A-Za-z0-9_.-]+ (no whitespace or slashes), got {entry_id!r}."
        )
    return clean


def _coerce_to_cif_bytes(entry_id: str, source: str | bytes | Path) -> bytes:
    """Convert raw CIF text/bytes or a PDB/mmCIF/gzipped structure file to a canonical ``data_<id>`` CIF block."""
    raw_bytes: bytes
    source_suffix = ".cif"
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(
                f"Structure source for CatCIF entry {entry_id!r} not found: {source}"
            )
        from demotic.core.io import is_gzip_file, read_gzip_bytes_bounded

        raw_bytes = read_gzip_bytes_bounded(source) if is_gzip_file(source) else source.read_bytes()
        non_gz = [s.lower() for s in source.suffixes if s.lower() != ".gz"]
        source_suffix = non_gz[-1] if non_gz else ".cif"
    elif isinstance(source, bytes):
        raw_bytes = source
    elif isinstance(source, str):
        # Support CatCIF-to-CatCIF subset extraction (`archive.catcif:entry_id`) cleanly with hash check!
        if "\n" not in source and is_catcif_path(source):
            src_arch_path, src_eid = split_catcif_path(source)
            src_arch = CatCIFArchive.open(src_arch_path)
            raw_bytes = src_arch.read_entry_bytes(src_eid, verify_hash=True)
            source_suffix = ".cif"
        # Treat existing filesystem paths as structure files; otherwise raw mmCIF/PDB text.
        elif "\n" not in source and len(source) < 1024 and Path(source).is_file():
            from demotic.core.io import is_gzip_file, read_gzip_bytes_bounded

            p = Path(source)
            raw_bytes = read_gzip_bytes_bounded(p) if is_gzip_file(p) else p.read_bytes()
            non_gz = [s.lower() for s in p.suffixes if s.lower() != ".gz"]
            source_suffix = non_gz[-1] if non_gz else ".cif"
        else:
            raw_bytes = source.encode("utf-8")
            if not source.lstrip().startswith(("data_", "_atom_site", "loop_")):
                source_suffix = ".pdb"
    else:
        raise TypeError(
            f"Unsupported CatCIF entry source type {type(source).__name__} for {entry_id!r}."
        )

    if source_suffix in (".pdb", ".ent"):
        # Lazy Biotite conversion only when packing PDB inputs into CatCIF
        import io as _io

        import biotite.structure.io.pdbx as _pdbx

        from demotic.core.io import load_atom_array_from_string

        arr = load_atom_array_from_string(
            raw_bytes.decode("utf-8", errors="replace"),
            format="pdb",
            remove_waters=False,
            remove_heterogens=False,
        )
        cif_file = _pdbx.CIFFile()
        _pdbx.set_structure(cif_file, arr)
        buf = _io.StringIO()
        cif_file.write(buf)
        text = buf.getvalue()
    else:
        text = raw_bytes.decode("utf-8")

    # Normalize the leading data_ header to exact `data_<entry_id>` for Chaperone / catcif-tools parity
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].startswith("data_"):
        lines[0] = f"data_{entry_id}"
    else:
        lines.insert(0, f"data_{entry_id}")
    normalized = "\n".join(lines).rstrip("\n") + "\n"
    return normalized.encode("utf-8")


@dataclass(frozen=True)
class CatCIFEntryMeta:
    """Byte-offset and SHA-256 index entry for one structure inside a ``.catcif`` archive."""

    entry_id: str
    offset: int
    n_bytes: int
    sha256: str
    metadata: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "offset": self.offset,
            "n_bytes": self.n_bytes,
            "sha256": self.sha256,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CatCIFVerificationReport(DemoticReport):
    """Fail-closed 5-state integrity and cryptographic verification report for a CatCIF archive."""

    archive_path: str
    index_path: str
    verified: bool
    verification_status: VerificationStatus
    integrity_mode: str
    index_loaded: bool
    n_entries: int
    archive_bytes: int
    archive_sha256: str
    merkle_root_sha256: str
    corrupted_entries: tuple[str, ...]
    missing_entries: tuple[str, ...]
    extra_entries: tuple[str, ...]
    issues: tuple[str, ...]
    summary: str


class CatCIFArchive:
    """O(1) random-access, Chaperone-compatible, Merkle-attested CatCIF archive."""

    def __init__(
        self,
        archive_path: str | Path,
        entries: Mapping[str, CatCIFEntryMeta],
        *,
        index_loaded: bool = False,
        index_document: Mapping[str, object] | None = None,
    ) -> None:
        self.archive_path = Path(archive_path)
        self.index_path = catcif_index_path(self.archive_path)
        self._entries: dict[str, CatCIFEntryMeta] = dict(entries)
        self.index_loaded = index_loaded
        self._index_document: dict[str, object] | None = (
            dict(index_document) if index_document is not None else None
        )

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    @property
    def merkle_root_sha256(self) -> str:
        leaves = [f"{eid}:{self._entries[eid].sha256}".encode() for eid in sorted(self._entries)]
        return _rfc6962_merkle_root(leaves)

    def list_entries(self) -> list[str]:
        return list(self._entries.keys())

    def has_entry(self, entry_id: str) -> bool:
        return entry_id in self._entries

    def entry_meta(self, entry_id: str) -> CatCIFEntryMeta:
        if entry_id not in self._entries:
            raise KeyError(
                f"CatCIF archive {self.archive_path} has no entry {entry_id!r}. "
                f"Available entries ({len(self._entries)}): {list(self._entries)[:10]}."
            )
        return self._entries[entry_id]

    def uri_for(self, entry_id: str) -> str:
        _ = self.entry_meta(entry_id)
        return f"{self.archive_path}{CATCIF_TAG_SEP}{entry_id}"

    @property
    def integrity_mode(self) -> str:
        """Integrity mode declared in the companion ``.idx.json`` (or ``integrity_only_unkeyed_sha256``)."""
        if self._index_document is None:
            return "integrity_only_unkeyed_sha256"
        return str(self._index_document.get("integrity_mode", "integrity_only_unkeyed_sha256"))

    def read_entry_bytes(
        self,
        entry_id: str,
        *,
        verify_hash: bool = True,
        ed25519_public_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
        require_attested: bool = False,
        expected_merkle_root: str | None = None,
    ) -> bytes:
        """O(1) byte-offset read of a single entry with fail-closed SHA-256 & attestation checks.

        Automatically verifies any Ed25519 DSSE or HMAC-SHA256 seal present on the companion
        ``.idx.json`` index (blocking index-rehash forgery even on default reads), and fails
        closed whenever ``require_attested=True``, ``ed25519_public_key``, ``hmac_key``, or
        ``expected_merkle_root`` is violated (including missing/scrubbed ``.idx.json`` files).
        """
        needs_verify = (
            require_attested
            or ed25519_public_key is not None
            or hmac_key is not None
            or expected_merkle_root is not None
            or (self.index_loaded and self.integrity_mode != "integrity_only_unkeyed_sha256")
        )
        if needs_verify:
            req_status: VerificationStatus | None = None
            if require_attested:
                req_status = (
                    "authenticated_symmetric"
                    if (hmac_key is not None and ed25519_public_key is None)
                    else "attested_asymmetric"
                )
            rep = self.verify(
                ed25519_public_key=ed25519_public_key,
                hmac_key=hmac_key,
                expected_merkle_root=expected_merkle_root,
                require_status=req_status,
            )
            if not rep.verified:
                issue_str = "; ".join(rep.issues) if rep.issues else rep.summary
                raise RuntimeError(
                    f"CatCIF integrity failure — read refused for {entry_id!r} in {self.archive_path} "
                    f"(status={rep.verification_status!r}, index_loaded={self.index_loaded}): "
                    f"{issue_str}"
                )

        meta = self.entry_meta(entry_id)
        with self.archive_path.open("rb") as fh:
            fh.seek(meta.offset)
            data = fh.read(meta.n_bytes)
        if len(data) != meta.n_bytes:
            raise RuntimeError(
                f"CatCIF archive {self.archive_path} truncated while reading {entry_id!r}: "
                f"expected {meta.n_bytes} B at offset {meta.offset}, got {len(data)} B."
            )
        if verify_hash:
            actual = compute_sha256_hex(data)
            if actual != meta.sha256:
                raise RuntimeError(
                    f"CatCIF integrity failure for {entry_id!r} in {self.archive_path}: "
                    f"expected sha256={meta.sha256}, observed sha256={actual}."
                )
        return data

    def read_entry_text(
        self,
        entry_id: str,
        *,
        verify_hash: bool = True,
        ed25519_public_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
        require_attested: bool = False,
        expected_merkle_root: str | None = None,
    ) -> str:
        return self.read_entry_bytes(
            entry_id,
            verify_hash=verify_hash,
            ed25519_public_key=ed25519_public_key,
            hmac_key=hmac_key,
            require_attested=require_attested,
            expected_merkle_root=expected_merkle_root,
        ).decode("utf-8")

    @classmethod
    def create(
        cls,
        archive_path: str | Path,
        entries: Mapping[str, str | bytes | Path],
        *,
        entry_metadata: Mapping[str, Mapping[str, object]] | None = None,
        archive_metadata: Mapping[str, object] | None = None,
        ed25519_private_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
    ) -> CatCIFArchive:
        """Atomically write a Chaperone-compatible ``.catcif`` archive and its signed ``.idx.json``."""
        if not entries:
            raise ValueError("CatCIFArchive.create requires at least one entry.")
        if ed25519_private_key is not None and hmac_key is not None:
            raise ValueError("Specify at most one of ed25519_private_key or hmac_key, not both.")

        out_path = Path(archive_path)
        if not out_path.name.lower().endswith(CATCIF_SUFFIX):
            out_path = out_path.with_suffix(CATCIF_SUFFIX)

        chunks: list[bytes] = []
        meta_map: dict[str, CatCIFEntryMeta] = {}
        offset = 0
        for raw_id, source in entries.items():
            eid = _normalize_entry_id(raw_id)
            if eid in meta_map:
                raise ValueError(f"Duplicate CatCIF entry_id {eid!r}.")
            block = _coerce_to_cif_bytes(eid, source)
            digest = compute_sha256_hex(block)
            extra = dict(entry_metadata.get(raw_id, {})) if entry_metadata else {}
            meta_map[eid] = CatCIFEntryMeta(
                entry_id=eid,
                offset=offset,
                n_bytes=len(block),
                sha256=digest,
                metadata=extra,
            )
            chunks.append(block)
            offset += len(block)

        archive_bytes = b"".join(chunks)
        archive_sha256 = compute_sha256_hex(archive_bytes)
        leaves = [f"{eid}:{meta_map[eid].sha256}".encode() for eid in sorted(meta_map)]
        merkle_root = _rfc6962_merkle_root(leaves)

        core_payload: dict[str, object] = {
            "schema_version": "demotic.catcif.v1",
            "archive_filename": out_path.name,
            "archive_bytes": len(archive_bytes),
            "archive_sha256": archive_sha256,
            "merkle_root_sha256": merkle_root,
            "n_entries": len(meta_map),
            "archive_metadata": dict(archive_metadata) if archive_metadata else {},
            "entries": {eid: m.to_dict() for eid, m in meta_map.items()},
        }
        payload_bytes = canonical_json_bytes(core_payload)

        index_doc: dict[str, object] = dict(core_payload)
        if ed25519_private_key is not None:
            pub_hex = ed25519_public_key_from_private(ed25519_private_key)
            stmt = build_in_toto_statement(
                subject_name=out_path.name,
                subject_sha256=archive_sha256,
                predicate_type="https://demotic.bio/attestation/catcif/v1",
                predicate={
                    "merkle_root_sha256": merkle_root,
                    "index_payload_sha256": compute_sha256_hex(payload_bytes),
                    "n_entries": len(meta_map),
                    "archive_bytes": len(archive_bytes),
                },
            )
            dsse = sign_dsse_envelope(
                canonical_json_bytes(stmt),
                private_key=ed25519_private_key,
                payload_type=CATCIF_DSSE_PAYLOAD_TYPE,
                artifact_domain=CATCIF_HMAC_DOMAIN,
            )
            index_doc["integrity_mode"] = "attested_ed25519"
            index_doc["dsse_envelope"] = dsse
            index_doc["ed25519_public_key_hex"] = pub_hex
        elif hmac_key is not None:
            key_bytes = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else hmac_key
            if not key_bytes:
                raise ValueError("hmac_key must be non-empty.")
            index_doc["integrity_mode"] = "authenticated_hmac_sha256"
            index_doc["hmac_domain"] = CATCIF_HMAC_DOMAIN
            index_doc["hmac_sha256"] = compute_hmac_sha256(
                payload_bytes, key_bytes, domain=CATCIF_HMAC_DOMAIN
            )
        else:
            index_doc["integrity_mode"] = "integrity_only_unkeyed_sha256"

        atomic_write_bytes(out_path, archive_bytes)
        atomic_write_json(catcif_index_path(out_path), index_doc)
        return cls(out_path, meta_map, index_loaded=True, index_document=index_doc)

    @classmethod
    def _scan_raw_catcif(cls, archive_path: Path) -> dict[str, CatCIFEntryMeta]:
        """Scan a plain Chaperone ``.catcif`` file without an index by ``data_<id>`` boundaries."""
        raw = archive_path.read_bytes()
        matches = list(_DATA_HEADER_RE.finditer(raw))
        if not matches:
            raise ValueError(
                f"CatCIF archive {archive_path} contains no 'data_<entry_id>' mmCIF blocks."
            )
        entries: dict[str, CatCIFEntryMeta] = {}
        for i, m in enumerate(matches):
            eid = m.group(1).decode("utf-8")
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            block = raw[start:end]
            entries[eid] = CatCIFEntryMeta(
                entry_id=eid,
                offset=start,
                n_bytes=len(block),
                sha256=compute_sha256_hex(block),
                metadata={},
            )
        return entries

    @classmethod
    def open(cls, archive_path: str | Path, *, require_index: bool = False) -> CatCIFArchive:
        """Open a ``.catcif`` archive using its O(1) ``.idx.json`` when present, else scanning blocks."""
        p = Path(archive_path)
        if not p.is_file():
            raise FileNotFoundError(f"CatCIF archive not found: {p}")
        idx_p = catcif_index_path(p)
        if idx_p.is_file():
            doc = json.loads(idx_p.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or not isinstance(doc.get("entries"), dict):
                raise ValueError(f"Malformed CatCIF index file: {idx_p}")
            entries: dict[str, CatCIFEntryMeta] = {}
            for eid, raw_meta in doc["entries"].items():
                if not isinstance(raw_meta, dict):
                    raise ValueError(f"Malformed CatCIF entry metadata for {eid!r} in {idx_p}")
                entries[str(eid)] = CatCIFEntryMeta(
                    entry_id=str(raw_meta.get("entry_id", eid)),
                    offset=int(raw_meta["offset"]),
                    n_bytes=int(raw_meta["n_bytes"]),
                    sha256=str(raw_meta["sha256"]),
                    metadata=dict(raw_meta.get("metadata", {}))
                    if isinstance(raw_meta.get("metadata"), dict)
                    else {},
                )
            return cls(p, entries, index_loaded=True, index_document=doc)
        if require_index:
            raise FileNotFoundError(
                f"Required CatCIF signed index not found: {idx_p} "
                "(refusing raw-scan fallback under require_index=True)."
            )
        scanned = cls._scan_raw_catcif(p)
        return cls(p, scanned, index_loaded=False, index_document=None)

    def verify(
        self,
        *,
        ed25519_public_key: str | bytes | None = None,
        hmac_key: str | bytes | None = None,
        expected_merkle_root: str | None = None,
        require_status: VerificationStatus | None = None,
    ) -> CatCIFVerificationReport:
        """Fail-closed 5-state integrity, Merkle root, and cryptographic signature verification."""
        issues: list[str] = []
        corrupted: list[str] = []
        missing: list[str] = []
        extra: list[str] = []

        if not self.archive_path.is_file():
            return CatCIFVerificationReport(
                archive_path=str(self.archive_path),
                index_path=str(self.index_path),
                verified=False,
                verification_status="failed",
                integrity_mode="unknown",
                index_loaded=self.index_loaded,
                n_entries=0,
                archive_bytes=0,
                archive_sha256="",
                merkle_root_sha256="",
                corrupted_entries=(),
                missing_entries=(),
                extra_entries=(),
                issues=(f"CatCIF archive missing: {self.archive_path}",),
                summary=f"CatCIF verification FAILED: archive missing ({self.archive_path}).",
            )

        raw = self.archive_path.read_bytes()
        actual_archive_sha256 = compute_sha256_hex(raw)
        scanned = self._scan_raw_catcif(self.archive_path)

        if not self.index_loaded or self._index_document is None:
            actual_merkle = _rfc6962_merkle_root(
                [f"{eid}:{scanned[eid].sha256}".encode() for eid in sorted(scanned)]
            )
            if ed25519_public_key is not None:
                issues.append(
                    f"Missing signed CatCIF index {self.index_path.name} "
                    "(ed25519_public_key was supplied; refusing silent downgrade to integrity_only)."
                )
            if hmac_key is not None:
                issues.append(
                    f"Missing authenticated CatCIF index {self.index_path.name} "
                    "(hmac_key was supplied; refusing silent downgrade to integrity_only)."
                )
            if expected_merkle_root is not None and actual_merkle != expected_merkle_root:
                issues.append(
                    f"RFC 6962 Merkle root mismatch: expected {expected_merkle_root[:16]}, "
                    f"observed {actual_merkle[:16]}."
                )
            if require_status is not None and require_status != "integrity_only":
                issues.append(
                    f"Missing signed CatCIF index {self.index_path.name}: required "
                    f"verification_status={require_status!r}, observed 'integrity_only' "
                    "(possible index scrubbing)."
                )
            status_no_idx: VerificationStatus = "failed" if issues else "integrity_only"
            verified_no_idx = not issues
            return CatCIFVerificationReport(
                archive_path=str(self.archive_path),
                index_path=str(self.index_path),
                verified=verified_no_idx,
                verification_status=status_no_idx,
                integrity_mode="integrity_only_unkeyed_sha256",
                index_loaded=False,
                n_entries=len(scanned),
                archive_bytes=len(raw),
                archive_sha256=actual_archive_sha256,
                merkle_root_sha256=actual_merkle,
                corrupted_entries=(),
                missing_entries=(),
                extra_entries=(),
                issues=tuple(issues),
                summary=(
                    f"CatCIF verification {'PASSED' if verified_no_idx else 'FAILED'} "
                    f"({len(scanned)} entries, no signed .idx.json; status={status_no_idx}, "
                    f"merkle={actual_merkle[:12]}, issues={len(issues)})."
                ),
            )

        if not self.index_path.is_file():
            issues.append(
                f"CatCIF index {self.index_path} vanished from disk after open (possible index scrubbing)."
            )

        doc = self._index_document
        raw_mode = str(doc.get("integrity_mode", "integrity_only_unkeyed_sha256"))
        expected_archive_sha = str(doc.get("archive_sha256", ""))
        expected_archive_bytes = doc.get("archive_bytes")
        expected_merkle = str(doc.get("merkle_root_sha256", ""))

        if expected_archive_bytes != len(raw):
            issues.append(
                f"Archive byte length mismatch: expected {expected_archive_bytes}, observed {len(raw)}."
            )
        if expected_archive_sha != actual_archive_sha256:
            issues.append(
                f"Archive SHA-256 mismatch: expected {expected_archive_sha[:16]}, observed {actual_archive_sha256[:16]}."
            )

        indexed_ids = set(self._entries.keys())
        scanned_ids = set(scanned.keys())
        missing.extend(sorted(indexed_ids - scanned_ids))
        extra.extend(sorted(scanned_ids - indexed_ids))
        if missing:
            issues.append(f"Missing indexed entries in archive: {missing}")
        if extra:
            issues.append(f"Unindexed extra entries in archive: {extra}")

        recomputed_leaves: list[bytes] = []
        for eid in sorted(self._entries):
            meta = self._entries[eid]
            chunk = raw[meta.offset : meta.offset + meta.n_bytes]
            actual_hash = compute_sha256_hex(chunk)
            if len(chunk) != meta.n_bytes or actual_hash != meta.sha256:
                corrupted.append(eid)
                issues.append(f"Entry {eid!r} byte slice/SHA-256 mismatch.")
            recomputed_leaves.append(f"{eid}:{actual_hash}".encode())

        actual_merkle = _rfc6962_merkle_root(recomputed_leaves)
        if expected_merkle != actual_merkle:
            issues.append(
                f"RFC 6962 Merkle root mismatch: expected {expected_merkle[:16]}, observed {actual_merkle[:16]}."
            )
        if expected_merkle_root is not None and actual_merkle != expected_merkle_root:
            issues.append(
                f"Caller expected_merkle_root mismatch: expected {expected_merkle_root[:16]}, "
                f"observed {actual_merkle[:16]}."
            )

        # Fail closed on integrity-mode downgrade when a verification key is explicitly supplied
        if ed25519_public_key is not None and raw_mode != "attested_ed25519":
            issues.append(
                f"Expected integrity_mode='attested_ed25519' (ed25519_public_key supplied), "
                f"observed {raw_mode!r} (possible index downgrade)."
            )
        if hmac_key is not None and raw_mode != "authenticated_hmac_sha256":
            issues.append(
                f"Expected integrity_mode='authenticated_hmac_sha256' (hmac_key supplied), "
                f"observed {raw_mode!r} (possible index downgrade)."
            )

        # Reconstruct canonical core payload for signature / HMAC verification
        core_payload = {
            k: doc[k]
            for k in (
                "schema_version",
                "archive_filename",
                "archive_bytes",
                "archive_sha256",
                "merkle_root_sha256",
                "n_entries",
                "archive_metadata",
                "entries",
            )
            if k in doc
        }
        core_bytes = canonical_json_bytes(core_payload)

        if raw_mode == "attested_ed25519":
            dsse = doc.get("dsse_envelope")
            pub_key: str | bytes | None = ed25519_public_key
            raw_pub = doc.get("ed25519_public_key_hex")
            if pub_key is None and isinstance(raw_pub, str):
                pub_key = raw_pub
            if not isinstance(dsse, dict) or pub_key is None:
                issues.append("Missing Ed25519 DSSE envelope or public key.")
            else:
                ok_dsse, stmt_bytes, err_msg = verify_dsse_envelope(
                    dsse,
                    public_key=pub_key,
                    expected_artifact_domain=CATCIF_HMAC_DOMAIN,
                )
                if not ok_dsse or stmt_bytes is None:
                    issues.append(f"Ed25519 DSSE verification failed: {err_msg}")
                else:
                    stmt = json.loads(stmt_bytes.decode("utf-8"))
                    pred = stmt.get("predicate", {}) if isinstance(stmt, dict) else {}
                    if pred.get("index_payload_sha256") != compute_sha256_hex(core_bytes):
                        issues.append("Ed25519 DSSE payload digest mismatch against index payload.")
                    elif pred.get("merkle_root_sha256") != actual_merkle:
                        issues.append("Ed25519 DSSE Merkle root mismatch against archive entries.")
        elif raw_mode == "authenticated_hmac_sha256":
            tag = doc.get("hmac_sha256")
            domain = str(doc.get("hmac_domain", CATCIF_HMAC_DOMAIN))
            key_bytes = (
                hmac_key.encode("utf-8")
                if isinstance(hmac_key, str)
                else (hmac_key if isinstance(hmac_key, bytes) else b"")
            )
            if not isinstance(tag, str) or not key_bytes:
                issues.append(
                    "HMAC-authenticated CatCIF archive requires non-empty hmac_key for verification."
                )
            elif not verify_hmac_sha256(core_bytes, tag, key_bytes, domain=domain):
                issues.append("HMAC-SHA256 verification failed.")
        elif raw_mode != "integrity_only_unkeyed_sha256":
            issues.append(f"Unknown integrity_mode {raw_mode!r}; failing closed.")

        status = compute_verification_status(checks_ok=not issues, integrity_mode=raw_mode)
        if require_status is not None and status != require_status:
            issues.append(f"Required verification_status={require_status!r}, observed {status!r}.")
            status = "failed"
        verified = status in (
            "attested_asymmetric",
            "authenticated_symmetric",
            "integrity_only",
        )

        return CatCIFVerificationReport(
            archive_path=str(self.archive_path),
            index_path=str(self.index_path),
            verified=verified,
            verification_status=status,
            integrity_mode=raw_mode,
            index_loaded=True,
            n_entries=len(self._entries),
            archive_bytes=len(raw),
            archive_sha256=actual_archive_sha256,
            merkle_root_sha256=actual_merkle,
            corrupted_entries=tuple(corrupted),
            missing_entries=tuple(missing),
            extra_entries=tuple(extra),
            issues=tuple(issues),
            summary=(
                f"CatCIF verification {'PASSED' if verified else 'FAILED'} "
                f"(status={status}, entries={len(self._entries)}, "
                f"merkle={actual_merkle[:12]}, issues={len(issues)})."
            ),
        )


def write_catcif_archive(
    archive_path: str | Path,
    entries: Mapping[str, str | bytes | Path],
    *,
    entry_metadata: Mapping[str, Mapping[str, object]] | None = None,
    archive_metadata: Mapping[str, object] | None = None,
    ed25519_private_key: str | bytes | None = None,
    hmac_key: str | bytes | None = None,
) -> CatCIFArchive:
    """Create an attested, Chaperone-compatible ``.catcif`` archive with O(1) index."""
    return CatCIFArchive.create(
        archive_path,
        entries,
        entry_metadata=entry_metadata,
        archive_metadata=archive_metadata,
        ed25519_private_key=ed25519_private_key,
        hmac_key=hmac_key,
    )


def verify_catcif_archive(
    archive_path: str | Path,
    *,
    ed25519_public_key: str | bytes | None = None,
    hmac_key: str | bytes | None = None,
    expected_merkle_root: str | None = None,
    require_status: VerificationStatus | None = None,
) -> CatCIFVerificationReport:
    """Verify a ``.catcif`` archive's entries, RFC 6962 Merkle root, and Ed25519/HMAC attestation."""
    arch = CatCIFArchive.open(archive_path)
    return arch.verify(
        ed25519_public_key=ed25519_public_key,
        hmac_key=hmac_key,
        expected_merkle_root=expected_merkle_root,
        require_status=require_status,
    )


__all__ = [
    "CATCIF_HMAC_DOMAIN",
    "CATCIF_INDEX_SUFFIX",
    "CATCIF_SUFFIX",
    "CATCIF_TAG_SEP",
    "CatCIFArchive",
    "CatCIFEntryMeta",
    "CatCIFVerificationReport",
    "catcif_index_path",
    "is_catcif_path",
    "split_catcif_path",
    "verify_catcif_archive",
    "write_catcif_archive",
]
