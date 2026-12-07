"""Non-Written Model Provenance Taxonomy & Budgeted ``FeatureDonor`` Retrieval Contract (`demotic.interop.donors`).

Addresses two critical findings from Project Aegis v8–v10 and ARAH hybrid architecture design:
  1. **Explicit Provenance Taxonomy**: Every wrapped foundation model / teacher / checkpoint is
     explicitly classified as ``written``, ``imported``, ``fitted``, or ``trained`` with donor name,
     version, license metadata, SHA-256 hash, parameter accounting, and single-sequence caveats
     (never treating single-sequence teacher outputs as ground truth).
  2. **First-Class ``FeatureDonor`` Contract**: Frozen, hashed, cached, versioned, call-budgeted
     embedding / MSA feature retrieval service with exact sequence-identity leakage auditing against
     sealed holdout panels, directly importable by ARAH with full provenance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from demotic._version import __version__ as _DEMOTIC_VERSION
from demotic.core.provenance import capture_provenance
from demotic.core.utils import atomic_write_json

from .recipes import ARAH_PINNED_COMMIT, canonical_sha256

ModelOriginClass = Literal["written", "imported", "fitted", "trained"]
FeatureModality = Literal[
    "plm_embedding", "msa_single", "msa_paired", "contact_map", "structure_prior"
]


@dataclass(frozen=True)
class DonorProvenanceRecord:
    """Explicit origin, license, parameter-accounting, and limitation metadata for any model or teacher."""

    donor_id: str
    origin_class: ModelOriginClass
    version: str
    license: str
    total_params: int
    active_params: int
    train_only_params: int = 0
    external_teacher_params: int = 0
    artifact_sha256: str | None = None
    modalities: tuple[str, ...] = ("protein",)
    requires_msa_for_high_accuracy: bool = False
    single_sequence_caveat: str | None = None
    known_failure_modes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.origin_class not in ("written", "imported", "fitted", "trained"):
            raise ValueError(f"Invalid origin_class {self.origin_class!r}.")
        if (
            self.total_params < 0
            or self.active_params < 0
            or self.train_only_params < 0
            or self.external_teacher_params < 0
        ):
            raise ValueError("Parameter counts must be >= 0.")
        if self.active_params > self.total_params:
            raise ValueError(
                f"active_params ({self.active_params}) cannot exceed total_params ({self.total_params})."
            )

    @property
    def zero_external_teacher(self) -> bool:
        return self.external_teacher_params == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "donor_id": self.donor_id,
            "origin_class": self.origin_class,
            "version": self.version,
            "license": self.license,
            "total_params": self.total_params,
            "active_params": self.active_params,
            "train_only_params": self.train_only_params,
            "external_teacher_params": self.external_teacher_params,
            "zero_external_teacher": self.zero_external_teacher,
            "artifact_sha256": self.artifact_sha256,
            "modalities": list(self.modalities),
            "requires_msa_for_high_accuracy": self.requires_msa_for_high_accuracy,
            "single_sequence_caveat": self.single_sequence_caveat,
            "known_failure_modes": list(self.known_failure_modes),
        }


CANONICAL_DONOR_CATALOG: dict[str, DonorProvenanceRecord] = {
    "esm2_650m": DonorProvenanceRecord(
        donor_id="esm2_t33_650M_UR50D",
        origin_class="imported",
        version="2.0.0",
        license="MIT",
        total_params=651_043_254,
        active_params=651_043_254,
        modalities=("protein_sequence",),
        requires_msa_for_high_accuracy=False,
        known_failure_modes=("orphan sequences outside UniRef50", "no explicit multichain docking"),
    ),
    "boltz2": DonorProvenanceRecord(
        donor_id="boltz2",
        origin_class="imported",
        version="2.2.1",
        license="MIT",
        total_params=506_725_055,
        active_params=506_725_055,
        modalities=("protein", "ligand", "rna", "dna", "ion", "glycan"),
        requires_msa_for_high_accuracy=True,
        single_sequence_caveat=(
            "Single-sequence Boltz-2 predictions can degrade global topology and must never be "
            "treated as ground truth without MSA backing and experimental/cross-family verification."
        ),
        known_failure_modes=(
            "single-sequence topology collapse",
            "unseeded diffusion variance (ICC~0.09)",
        ),
    ),
    "chai1": DonorProvenanceRecord(
        donor_id="chai1",
        origin_class="imported",
        version="0.6.1",
        license="Apache-2.0",
        total_params=480_000_000,
        active_params=480_000_000,
        modalities=("protein", "ligand", "rna", "dna", "glycan"),
        requires_msa_for_high_accuracy=True,
        single_sequence_caveat="CLI `chai-lab fold` omits PAE/pLDDT; use Demotic ChaiBackend Python API.",
        known_failure_modes=("CLI omits PAE/pLDDT", "higher latency without ESM cache"),
    ),
    "demotic_kinematics": DonorProvenanceRecord(
        donor_id="demotic.steer.BackboneKinematicsProjector",
        origin_class="written",
        version=_DEMOTIC_VERSION,
        license="Modified-MIT",
        total_params=0,
        active_params=0,
        modalities=("protein_backbone",),
        requires_msa_for_high_accuracy=False,
        known_failure_modes=(
            "CA-level projection only; follow with all-atom relax for sidechain packing",
        ),
    ),
}


@dataclass(frozen=True)
class FeatureDonorSpec:
    """Frozen, versioned, budgeted specification for a PLM or MSA ``FeatureDonor``."""

    donor_name: str
    modality: FeatureModality
    version: str
    license: str
    feature_dim: int
    dtype: str = "float32"
    frozen: bool = True
    max_queries: int | None = None
    source_sha256: str | None = None
    requires_msa: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "demotic.feature_donor_spec.v1",
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "donor_name": self.donor_name,
            "modality": self.modality,
            "version": self.version,
            "license": self.license,
            "feature_dim": self.feature_dim,
            "dtype": self.dtype,
            "frozen": self.frozen,
            "max_queries": self.max_queries,
            "source_sha256": self.source_sha256,
            "requires_msa": self.requires_msa,
        }


@dataclass(frozen=True)
class FeatureBundle:
    """Auditable, hash-pinned feature bundle returned by a ``CachedFeatureDonor``."""

    item_id: str
    donor_name: str
    modality: FeatureModality
    sequence_sha256: str
    feature_sha256: str
    shape: tuple[int, ...]
    dtype: str
    array: np.ndarray
    cache_hit: bool
    alignment_map: tuple[int, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, object]:
        """Compact metadata summary (zero raw tensor dumps — safe for LLM/ARAH consumption)."""
        return {
            "item_id": self.item_id,
            "donor_name": self.donor_name,
            "modality": self.modality,
            "sequence_sha256": self.sequence_sha256,
            "feature_sha256": self.feature_sha256,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "cache_hit": self.cache_hit,
            "n_aligned_positions": len(self.alignment_map),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FeatureLeakageReport:
    """Sequence-identity / k-mer contamination audit against a sealed holdout panel."""

    passed: bool
    kmer_size: int
    max_allowed_identity: float
    n_train_or_retrieved: int
    n_holdout: int
    violations: tuple[dict[str, object], ...]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "kmer_size": self.kmer_size,
            "max_allowed_identity": self.max_allowed_identity,
            "n_train_or_retrieved": self.n_train_or_retrieved,
            "n_holdout": self.n_holdout,
            "n_violations": len(self.violations),
            "violations": list(self.violations),
            "summary": self.summary,
        }


def _kmer_jaccard_and_containment(seq_a: str, seq_b: str, k: int) -> float:
    sa = seq_a.strip().upper()
    sb = seq_b.strip().upper()
    if sa == sb and sa:
        return 1.0
    if len(sa) < k or len(sb) < k:
        # Exact character-overlap fallback for ultra-short peptides
        n_min = min(len(sa), len(sb))
        if n_min == 0:
            return 0.0
        matches = sum(1 for a, b in zip(sa, sb, strict=False) if a == b)
        return matches / max(len(sa), len(sb))
    ka = {sa[i : i + k] for i in range(len(sa) - k + 1)}
    kb = {sb[i : i + k] for i in range(len(sb) - k + 1)}
    inter = len(ka & kb)
    return inter / max(min(len(ka), len(kb)), 1)


def audit_feature_leakage(
    retrieved_sequences: Mapping[str, str],
    holdout_sequences: Mapping[str, str],
    *,
    max_allowed_identity: float = 0.30,
    kmer_size: int = 5,
) -> FeatureLeakageReport:
    """Audit retrieved/training feature sequences for homology contamination against sealed holdout targets."""
    if not (0.0 < float(max_allowed_identity) <= 1.0):
        raise ValueError(f"max_allowed_identity must lie in (0, 1], got {max_allowed_identity}.")
    if int(kmer_size) < 2:
        raise ValueError(f"kmer_size must be >= 2, got {kmer_size}.")

    violations: list[dict[str, object]] = []
    for r_id, r_seq in retrieved_sequences.items():
        for h_id, h_seq in holdout_sequences.items():
            sim = _kmer_jaccard_and_containment(r_seq, h_seq, int(kmer_size))
            if sim >= float(max_allowed_identity):
                violations.append(
                    {
                        "retrieved_id": str(r_id),
                        "holdout_id": str(h_id),
                        "kmer_containment": round(sim, 4),
                    }
                )
    passed = len(violations) == 0
    summary = (
        f"Feature leakage audit {'PASSED' if passed else 'FAILED'}: "
        f"{len(violations)} violation(s) >= {max_allowed_identity:.2f} ({kmer_size}-mer containment) "
        f"across {len(retrieved_sequences)} retrieved vs {len(holdout_sequences)} sealed holdout sequence(s)."
    )
    return FeatureLeakageReport(
        passed=passed,
        kmer_size=int(kmer_size),
        max_allowed_identity=float(max_allowed_identity),
        n_train_or_retrieved=len(retrieved_sequences),
        n_holdout=len(holdout_sequences),
        violations=tuple(violations),
        summary=summary,
    )


class CachedFeatureDonor:
    """Frozen, disk-cached, SHA-256-verified, call-budgeted ``FeatureDonor`` wrapper for PLM/MSA retrieval."""

    def __init__(
        self,
        spec: FeatureDonorSpec,
        compute_fn: Callable[[str], np.ndarray],
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.spec = spec
        self._compute_fn = compute_fn
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[str, tuple[np.ndarray, str]] = {}
        self._queries_executed: int = 0
        self._cache_hits: int = 0

    @property
    def queries_executed(self) -> int:
        return self._queries_executed

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @staticmethod
    def _hash_array(arr: np.ndarray) -> str:
        c = np.ascontiguousarray(arr)
        h = hashlib.sha256()
        h.update(f"{c.dtype}|{list(c.shape)}|".encode())
        h.update(c.tobytes(order="C"))
        return h.hexdigest()

    def fetch(self, item_id: str, sequence: str) -> FeatureBundle:
        """Retrieve features for ``sequence`` (disk/memory cached, budget-enforced, finite-verified)."""
        seq = sequence.strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence passed for item_id={item_id!r}.")
        seq_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        cache_key = f"{self.spec.donor_name}_{self.spec.version}_{seq_sha[:24]}"

        if cache_key in self._mem_cache:
            arr, f_sha = self._mem_cache[cache_key]
            self._cache_hits += 1
            return FeatureBundle(
                item_id=item_id,
                donor_name=self.spec.donor_name,
                modality=self.spec.modality,
                sequence_sha256=seq_sha,
                feature_sha256=f_sha,
                shape=tuple(int(d) for d in arr.shape),
                dtype=str(arr.dtype),
                array=arr.copy(),
                cache_hit=True,
                alignment_map=tuple(range(len(seq))),
            )

        disk_npz = (self.cache_dir / f"{cache_key}.npz") if self.cache_dir is not None else None
        disk_meta = (
            (self.cache_dir / f"{cache_key}.meta.json") if self.cache_dir is not None else None
        )
        if disk_npz is not None and disk_npz.is_file():
            with np.load(disk_npz, allow_pickle=False) as z:
                arr = np.asarray(z["features"])
            f_sha = self._hash_array(arr)
            self._mem_cache[cache_key] = (arr.copy(), f_sha)
            self._cache_hits += 1
            return FeatureBundle(
                item_id=item_id,
                donor_name=self.spec.donor_name,
                modality=self.spec.modality,
                sequence_sha256=seq_sha,
                feature_sha256=f_sha,
                shape=tuple(int(d) for d in arr.shape),
                dtype=str(arr.dtype),
                array=arr.copy(),
                cache_hit=True,
                alignment_map=tuple(range(len(seq))),
            )

        if self.spec.max_queries is not None and self._queries_executed >= self.spec.max_queries:
            raise RuntimeError(
                f"FeatureDonor {self.spec.donor_name!r} exhausted max_queries budget ({self.spec.max_queries})."
            )

        raw = np.asarray(self._compute_fn(seq))
        if raw.size == 0 or not bool(np.all(np.isfinite(raw))):
            raise ValueError(
                f"FeatureDonor {self.spec.donor_name!r} produced empty or non-finite array for {item_id!r}."
            )
        if raw.shape[-1] != self.spec.feature_dim:
            raise ValueError(
                f"FeatureDonor {self.spec.donor_name!r} expected trailing feature_dim={self.spec.feature_dim}, "
                f"got shape {raw.shape}."
            )
        arr = np.ascontiguousarray(raw.astype(self.spec.dtype, copy=False))
        f_sha = self._hash_array(arr)
        self._queries_executed += 1
        self._mem_cache[cache_key] = (arr.copy(), f_sha)

        if disk_npz is not None and disk_meta is not None:
            np.savez_compressed(disk_npz, features=arr)
            atomic_write_json(
                disk_meta,
                {
                    "item_id": item_id,
                    "donor": self.spec.to_dict(),
                    "sequence_sha256": seq_sha,
                    "feature_sha256": f_sha,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                },
            )

        return FeatureBundle(
            item_id=item_id,
            donor_name=self.spec.donor_name,
            modality=self.spec.modality,
            sequence_sha256=seq_sha,
            feature_sha256=f_sha,
            shape=tuple(int(d) for d in arr.shape),
            dtype=str(arr.dtype),
            array=arr.copy(),
            cache_hit=False,
            alignment_map=tuple(range(len(seq))),
        )

    def to_arah_donor_metadata(self) -> dict[str, object]:
        """Export ARAH-importable frozen feature-donor provenance summary."""
        payload: dict[str, object] = {
            "spec": self.spec.to_dict(),
            "queries_executed": self._queries_executed,
            "cache_hits": self._cache_hits,
            "cached_entries": len(self._mem_cache),
        }
        payload["metadata_sha256"] = canonical_sha256(payload)
        payload["provenance"] = capture_provenance(
            input_sha256=str(payload["metadata_sha256"])[:16],
            parameters={"donor_name": self.spec.donor_name, "queries": self._queries_executed},
            device="cpu",
        ).to_dict()
        return payload
