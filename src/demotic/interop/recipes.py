"""Weight/Circuit <-> ARAH Recipe Interop, Provenance Coverage Audit & Theorem->Recipe Compiler (`demotic.interop.recipes`).

Separates computation (Demotic circuits) from weight accountability (ARAH ``arah-recipe-v1``):
  - Exports every circuit parameter with strict ARAH ``Basis`` provenance (``published_constant``,
    ``derived``, ``author_choice``), units, expected bounds, and exact float64 canonical recipes.
  - Audits 100% provenance coverage across any ``nn.Module`` (failing loud if any parameter is unnamed).
  - Imports hash-pinned ARAH-materialized checkpoints, freezes parameters, and verifies zero weight drift.
  - Compiles Lean-4 ``TheoremCertificate`` objects into ``arah-recipe-v1`` recipes carrying two-layer
    ``RealLayer`` (Lean theorem ref + exact rational) and ``FloatLayer`` (``PrecisionDrift.lean`` receipt).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.theorems import (
    THEOREM_REGISTRY,
    LeanTheoremRef,
    TheoremCertificate,
    certify_precision_drift,
)

ARAH_PINNED_COMMIT: str = "dc5a2b5"
ARAH_RECIPE_FORMAT: str = "arah-recipe-v1"

WeightBasis = Literal["published_constant", "derived", "author_choice"]
ParameterRole = Literal["authored_weight", "runtime_buffer"]

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.bool: "bool",
}


def _arah_canonical_encode(obj: Any) -> Any:
    """Encode JSON-like tree using ARAH's exact ``{"$f": float.hex()}`` canonical float convention."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, int):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (float, np.floating)):
        return {"$f": float(obj).hex()}
    if isinstance(obj, Mapping):
        return {str(k): _arah_canonical_encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_arah_canonical_encode(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not ARAH-canonical-JSON-able.")


def canonical_json_dumps(obj: Any) -> str:
    """Emit ARAH-compatible exact canonical JSON (``{"$f": float.hex()}``, sorted keys, compact UTF-8)."""
    return json.dumps(
        _arah_canonical_encode(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_sha256(obj: Any) -> str:
    """Compute exact 64-hex SHA-256 digest bit-identical to ``arah._canonical.canonical_digest``."""
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def tensor_content_digest(tensor: torch.Tensor) -> str:
    """Deterministic SHA-256 digest bound to dtype, shape, and little-endian raw bytes."""
    t = tensor.detach().cpu().contiguous()
    dname = _DTYPE_TO_NAME.get(t.dtype, str(t.dtype))
    arr = t.numpy() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy()
    if arr.dtype.byteorder == ">":
        arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
    h = hashlib.sha256()
    h.update(f"demotic-tensor-v1|{dname}|{list(t.shape)}|".encode())
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


@dataclass(frozen=True)
class ParameterProvenanceSpec:
    """ARAH-aligned provenance declaration for one circuit parameter or buffer."""

    name: str
    basis: WeightBasis
    why: str
    author: str
    role: ParameterRole = "authored_weight"
    citation: str | None = None
    derivation: str | None = None
    units: str = "dimensionless"
    expected_bounds: tuple[float, float] | None = None
    region: str = ":"
    theorem_id: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ParameterProvenanceSpec.name must be non-empty.")
        if not self.why or not self.why.strip():
            raise ValueError(f"Parameter {self.name!r}: `why` must be a non-empty string.")
        if not self.author or not self.author.strip():
            raise ValueError(f"Parameter {self.name!r}: `author` must be a non-empty string.")
        if self.basis not in ("published_constant", "derived", "author_choice"):
            raise ValueError(f"Parameter {self.name!r}: invalid basis {self.basis!r}.")
        if self.role not in ("authored_weight", "runtime_buffer"):
            raise ValueError(f"Parameter {self.name!r}: invalid role {self.role!r}.")
        # Enforce ARAH Basis triple contract strictly (mirrors arah.basis.check_basis)
        if self.basis == "published_constant":
            if self.derivation is not None:
                raise ValueError(
                    f"Parameter {self.name!r}: basis='published_constant' takes citation= only, not derivation=."
                )
            if not self.citation or not self.citation.strip():
                raise ValueError(
                    f"Parameter {self.name!r}: basis='published_constant' requires non-empty citation=."
                )
        elif self.basis == "derived":
            if self.citation is not None:
                raise ValueError(
                    f"Parameter {self.name!r}: basis='derived' takes derivation= only, not citation=."
                )
            if not self.derivation or not self.derivation.strip():
                raise ValueError(
                    f"Parameter {self.name!r}: basis='derived' requires non-empty derivation=."
                )
        else:
            if self.citation is not None or self.derivation is not None:
                raise ValueError(
                    f"Parameter {self.name!r}: basis='author_choice' takes neither citation= nor derivation=."
                )
        if self.expected_bounds is not None:
            lo, hi = float(self.expected_bounds[0]), float(self.expected_bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(
                    f"Parameter {self.name!r}: invalid expected_bounds {self.expected_bounds!r}."
                )
        if self.theorem_id is not None and self.theorem_id not in THEOREM_REGISTRY:
            raise ValueError(
                f"Parameter {self.name!r}: unknown theorem_id {self.theorem_id!r} "
                f"(not in demotic.theorems.THEOREM_REGISTRY)."
            )

    def to_dict(self) -> dict[str, object]:
        tref: LeanTheoremRef | None = (
            THEOREM_REGISTRY.get(self.theorem_id) if self.theorem_id else None
        )
        return {
            "name": self.name,
            "role": self.role,
            "basis": self.basis,
            "why": self.why,
            "author": self.author,
            "citation": self.citation,
            "derivation": self.derivation,
            "units": self.units,
            "expected_bounds": list(self.expected_bounds)
            if self.expected_bounds is not None
            else None,
            "region": self.region,
            "theorem_ref": tref.to_dict() if tref is not None else None,
        }


@dataclass(frozen=True)
class ProvenanceCoverageReport:
    """Complete parameter provenance-coverage audit across a PyTorch circuit or module."""

    module_name: str
    passed: bool
    n_parameters: int
    n_buffers: int
    n_declared: int
    unnamed_parameters: tuple[str, ...]
    extra_specs: tuple[str, ...]
    out_of_bounds_parameters: tuple[str, ...]
    nonfinite_parameters: tuple[str, ...]
    coverage_fraction: float
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "module_name": self.module_name,
            "passed": self.passed,
            "n_parameters": self.n_parameters,
            "n_buffers": self.n_buffers,
            "n_declared": self.n_declared,
            "unnamed_parameters": list(self.unnamed_parameters),
            "extra_specs": list(self.extra_specs),
            "out_of_bounds_parameters": list(self.out_of_bounds_parameters),
            "nonfinite_parameters": list(self.nonfinite_parameters),
            "coverage_fraction": round(self.coverage_fraction, 6),
            "summary": self.summary,
        }


def audit_provenance_coverage(
    module: nn.Module,
    specs: Sequence[ParameterProvenanceSpec],
    *,
    require_buffers: bool = False,
    fail_on_incomplete: bool = False,
) -> ProvenanceCoverageReport:
    """Audit 100% parameter provenance coverage across any Demotic/PyTorch circuit.

    Verifies that every ``nn.Parameter`` (and optionally buffer) has a valid ``ParameterProvenanceSpec``,
    contains only finite values, and lies within declared ``expected_bounds``.
    """
    spec_by_name: dict[str, ParameterProvenanceSpec] = {}
    for sp in specs:
        if sp.name in spec_by_name:
            raise ValueError(f"Duplicate ParameterProvenanceSpec for {sp.name!r}.")
        spec_by_name[sp.name] = sp

    params = dict(module.named_parameters())
    buffers = dict(module.named_buffers())
    required_tensors: dict[str, torch.Tensor] = dict(params)
    if require_buffers:
        required_tensors.update(buffers)

    unnamed = tuple(sorted(name for name in required_tensors if name not in spec_by_name))
    known_all = set(params) | set(buffers)
    extra = tuple(sorted(name for name in spec_by_name if name not in known_all))

    nonfinite: list[str] = []
    oob: list[str] = []
    for name, tensor in required_tensors.items():
        t_cpu = tensor.detach().cpu().to(torch.float64)
        if not bool(torch.all(torch.isfinite(t_cpu))):
            nonfinite.append(name)
            continue
        sp = spec_by_name.get(name)
        if sp is not None and sp.expected_bounds is not None and t_cpu.numel() > 0:
            lo, hi = sp.expected_bounds
            t_min = float(t_cpu.min().item())
            t_max = float(t_cpu.max().item())
            if t_min < lo - 1e-12 or t_max > hi + 1e-12:
                oob.append(f"{name} ([{t_min:.4g}, {t_max:.4g}] outside [{lo:.4g}, {hi:.4g}])")

    n_req = len(required_tensors)
    cov = ((n_req - len(unnamed)) / n_req) if n_req > 0 else 1.0
    passed = (len(unnamed) == 0) and (len(extra) == 0) and (len(nonfinite) == 0) and (len(oob) == 0)

    mod_name = type(module).__name__
    summary = (
        f"Provenance coverage for {mod_name}: {'PASSED' if passed else 'FAILED'} "
        f"({n_req - len(unnamed)}/{n_req} covered, unnamed={len(unnamed)}, "
        f"oob={len(oob)}, nonfinite={len(nonfinite)})."
    )
    rep = ProvenanceCoverageReport(
        module_name=mod_name,
        passed=passed,
        n_parameters=len(params),
        n_buffers=len(buffers),
        n_declared=len(spec_by_name),
        unnamed_parameters=unnamed,
        extra_specs=extra,
        out_of_bounds_parameters=tuple(oob),
        nonfinite_parameters=tuple(nonfinite),
        coverage_fraction=cov,
        summary=summary,
    )
    if fail_on_incomplete and not passed:
        raise ValueError(summary)
    return rep


@dataclass(frozen=True)
class ExportedArahRecipe:
    """Single ARAH ``arah-recipe-v1`` canonical recipe exported from a Demotic parameter."""

    name: str
    role: ParameterRole
    dtype: str
    shape: tuple[int, ...]
    tensor_sha256: str
    recipe_sha256: str
    recipe_json: dict[str, Any]
    provenance_spec: ParameterProvenanceSpec
    demotic_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "tensor_sha256": self.tensor_sha256,
            "recipe_sha256": self.recipe_sha256,
            "recipe_json": self.recipe_json,
            "demotic_metadata": dict(self.demotic_metadata),
            "provenance_spec": self.provenance_spec.to_dict(),
        }


ARAH_LITERAL_MAX_ELEMENTS: int = 4096


def _tensor_to_arah_construction(
    tensor_f64: torch.Tensor,
    *,
    source: str,
) -> dict[str, Any]:
    """Encode an exact float64 tensor as a canonical ARAH ``arah-recipe-v1`` base construction."""
    t_f64 = tensor_f64.detach().cpu().to(torch.float64).contiguous()
    arr = t_f64.numpy()
    if arr.size == 0 or bool(np.all(arr == 0.0)):
        return {"kind": "zeros", "params": {"shape": None}}
    first = float(arr.flat[0])
    if bool(np.all(arr == first)):
        return {"kind": "full", "params": {"shape": None, "value": first}}
    if arr.size <= ARAH_LITERAL_MAX_ELEMENTS:
        return {"kind": "literal", "params": {"values": arr.tolist()}}
    return {
        "kind": "imported",
        "params": {
            "digest": tensor_content_digest(t_f64),
            "source": source,
            "spec": {"dtype": "float64", "shape": [int(d) for d in t_f64.shape]},
        },
    }


def export_module_to_arah_recipes(
    module: nn.Module,
    specs: Sequence[ParameterProvenanceSpec],
    *,
    target_dtype: Literal["float64", "float32"] = "float64",
    require_buffers: bool = False,
) -> dict[str, object]:
    """Export every circuit parameter as a deterministic ``arah-recipe-v1`` JSON bundle with coverage audit."""
    coverage = audit_provenance_coverage(
        module, specs, require_buffers=require_buffers, fail_on_incomplete=True
    )
    spec_by_name = {sp.name: sp for sp in specs}
    all_tensors: dict[str, torch.Tensor] = dict(module.named_parameters())
    if require_buffers:
        all_tensors.update(dict(module.named_buffers()))

    mod_name = type(module).__name__
    exported: list[ExportedArahRecipe] = []
    for name in sorted(all_tensors):
        sp = spec_by_name[name]
        t_raw = all_tensors[name].detach().cpu()
        t_f64 = t_raw.to(torch.float64)
        t_mat = t_f64 if target_dtype == "float64" else t_f64.to(torch.float32)

        claim_entries: list[dict[str, Any]] = []
        if sp.theorem_id is not None:
            tref = THEOREM_REGISTRY[sp.theorem_id]
            claim_entries.append(
                {
                    "statement": tref.title,
                    "exactness": "exact",
                    "status": "heuristic",  # ARAH Claim.from_json contract: never self-promote checked/formal
                    "error_bound": None,
                    "evidence": [
                        {
                            "verifier": "demotic.theorems",
                            "theorem_id": tref.theorem_id,
                            "lean_module": tref.lean_module,
                        }
                    ],
                    "withdrawn_reason": None,
                    "withdrawn_from": None,
                }
            )

        # Strict 6-key arah-recipe-v1 payload (directly parseable by arah.recipe.Recipe.from_json)
        recipe_json: dict[str, Any] = {
            "format": ARAH_RECIPE_FORMAT,
            "spec": {"shape": [int(d) for d in t_mat.shape], "dtype": target_dtype},
            "base": _tensor_to_arah_construction(t_f64, source=f"demotic://{mod_name}/{name}"),
            "why": sp.why,
            "author": sp.author,
            "overlays": [],
        }
        demotic_meta: dict[str, Any] = {
            "parameter_name": name,
            "role": sp.role,
            "basis": sp.basis,
            "citation": sp.citation,
            "derivation": sp.derivation,
            "units": sp.units,
            "expected_bounds": list(sp.expected_bounds) if sp.expected_bounds is not None else None,
            "region": sp.region,
            "claims": claim_entries,
        }
        r_sha = canonical_sha256(recipe_json)
        t_sha = tensor_content_digest(t_mat)
        exported.append(
            ExportedArahRecipe(
                name=name,
                role=sp.role,
                dtype=target_dtype,
                shape=tuple(int(d) for d in t_mat.shape),
                tensor_sha256=t_sha,
                recipe_sha256=r_sha,
                recipe_json=recipe_json,
                provenance_spec=sp,
                demotic_metadata=demotic_meta,
            )
        )

    bundle_payload: dict[str, object] = {
        "schema_version": "demotic.arah_recipe_export.v1",
        "arah_pinned_commit": ARAH_PINNED_COMMIT,
        "arah_recipe_format": ARAH_RECIPE_FORMAT,
        "module_name": type(module).__name__,
        "target_dtype": target_dtype,
        "coverage": coverage.to_dict(),
        "recipes": [r.to_dict() for r in exported],
    }
    bundle_payload["bundle_sha256"] = canonical_sha256(bundle_payload)
    bundle_payload["provenance"] = capture_provenance(
        input_sha256=str(bundle_payload["bundle_sha256"])[:16],
        parameters={"module": type(module).__name__, "n_recipes": len(exported)},
        device="cpu",
    ).to_dict()
    return bundle_payload


@dataclass(frozen=True)
class FrozenCheckpointSnapshot:
    """Immutable hash-pinned snapshot returned by ``import_arah_checkpoint`` for zero-drift verification."""

    module_name: str
    frozen: bool
    parameter_digests: dict[str, str]
    snapshot_sha256: str
    n_parameters_loaded: int

    def to_dict(self) -> dict[str, object]:
        return {
            "module_name": self.module_name,
            "frozen": self.frozen,
            "n_parameters_loaded": self.n_parameters_loaded,
            "parameter_digests": dict(self.parameter_digests),
            "snapshot_sha256": self.snapshot_sha256,
        }


def import_arah_checkpoint(
    module: nn.Module,
    tensors_by_name: Mapping[str, torch.Tensor],
    *,
    expected_digests: Mapping[str, str] | None = None,
    freeze: bool = True,
    strict: bool = True,
) -> FrozenCheckpointSnapshot:
    """Load hash-pinned ARAH-materialized tensors into a Demotic circuit with strict digest verification & freeze.

    Never silently skips missing or unexpected parameters (when ``strict=True``) and optionally freezes
    every parameter ``requires_grad_(False)`` so no hidden training can corrupt imported weights.
    """
    params = dict(module.named_parameters())
    missing = sorted(set(params) - set(tensors_by_name))
    extra = sorted(set(tensors_by_name) - set(params))
    if strict and (missing or extra):
        raise ValueError(
            f"Strict ARAH checkpoint import mismatch for {type(module).__name__}: "
            f"missing={missing}, unexpected={extra}."
        )

    recorded: dict[str, str] = {}
    with torch.no_grad():
        for name, param in params.items():
            if name not in tensors_by_name:
                continue
            src = tensors_by_name[name].detach().cpu()
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for parameter {name!r}: expected {tuple(param.shape)}, got {tuple(src.shape)}."
                )
            if not bool(torch.all(torch.isfinite(src.to(torch.float64)))):
                raise ValueError(f"Imported ARAH tensor {name!r} contains NaN or Inf.")
            actual_sha = tensor_content_digest(src)
            if (
                expected_digests is not None
                and name in expected_digests
                and actual_sha != expected_digests[name]
            ):
                raise ValueError(
                    f"Digest mismatch for imported parameter {name!r}: "
                    f"expected {expected_digests[name]}, got {actual_sha}."
                )
            param.copy_(src.to(device=param.device, dtype=param.dtype))
            if freeze:
                param.requires_grad_(False)
            recorded[name] = tensor_content_digest(param)

    snap_sha = canonical_sha256(recorded)
    return FrozenCheckpointSnapshot(
        module_name=type(module).__name__,
        frozen=bool(freeze),
        parameter_digests=recorded,
        snapshot_sha256=snap_sha,
        n_parameters_loaded=len(recorded),
    )


def verify_no_weight_drift(
    module: nn.Module,
    snapshot: FrozenCheckpointSnapshot,
) -> dict[str, object]:
    """Verify bit-identical zero drift of every imported parameter against ``FrozenCheckpointSnapshot``."""
    params = dict(module.named_parameters())
    drifted: list[str] = []
    unfrozen: list[str] = []
    for name, expected_sha in snapshot.parameter_digests.items():
        if name not in params:
            drifted.append(f"{name} (missing)")
            continue
        p = params[name]
        cur_sha = tensor_content_digest(p)
        if cur_sha != expected_sha:
            drifted.append(f"{name} (digest changed)")
        if snapshot.frozen and p.requires_grad:
            unfrozen.append(name)

    passed = (len(drifted) == 0) and (len(unfrozen) == 0)
    return {
        "module_name": snapshot.module_name,
        "passed": passed,
        "drifted_parameters": drifted,
        "unfrozen_parameters": unfrozen,
        "snapshot_sha256": snapshot.snapshot_sha256,
    }


@dataclass(frozen=True)
class CompiledTheoremRecipe:
    """Theorem -> Circuit -> ARAH Recipe carrying Lean-4 ``RealLayer`` + finite-precision ``FloatLayer``."""

    tensor_name: str
    theorem_id: str
    lean_module: str
    dtype: str
    shape: tuple[int, ...]
    tensor_sha256: str
    recipe_sha256: str
    real_layer: dict[str, object]
    float_layer: dict[str, object]
    recipe_json: dict[str, Any]
    theorem_certificate: TheoremCertificate
    precision_certificate: TheoremCertificate
    demotic_metadata: dict[str, Any] = field(default_factory=dict)
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "demotic.theorem_recipe.v1",
            "arah_pinned_commit": ARAH_PINNED_COMMIT,
            "tensor_name": self.tensor_name,
            "theorem_id": self.theorem_id,
            "lean_module": self.lean_module,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "tensor_sha256": self.tensor_sha256,
            "recipe_sha256": self.recipe_sha256,
            "real_layer": dict(self.real_layer),
            "float_layer": dict(self.float_layer),
            "recipe_json": self.recipe_json,
            "demotic_metadata": dict(self.demotic_metadata),
            "theorem_certificate": self.theorem_certificate.to_dict(),
            "precision_certificate": self.precision_certificate.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def compile_theorem_to_arah_recipe(
    certificate: TheoremCertificate,
    *,
    tensor_name: str,
    values: Sequence[float] | np.ndarray | torch.Tensor,
    why: str,
    author: str = "demotic.theorem_compiler",
    dtype: Literal["float64", "float32"] = "float64",
    units: str = "dimensionless",
) -> CompiledTheoremRecipe:
    """Compile a Lean-4 ``TheoremCertificate`` + exact mathematical values into an ``arah-recipe-v1`` bundle.

    Separates the exact mathematical statement over R (``real_layer``) from the finite-precision
    realization receipt (``float_layer`` backed by ``PrecisionDrift.lean``), matching ARAH's
    two-layer ``CLAIM.5`` discipline without self-promoting ``formal`` status.
    """
    if not tensor_name or not tensor_name.strip():
        raise ValueError("tensor_name must be non-empty.")
    if certificate.theorem_id not in THEOREM_REGISTRY:
        raise ValueError(f"Unknown theorem_id {certificate.theorem_id!r}.")
    if certificate.verdict in ("impossible", "refused"):
        raise ValueError(
            f"Refusing to compile theorem recipe from non-certified certificate "
            f"{certificate.theorem_id!r} (verdict={certificate.verdict!r}): {certificate.summary}"
        )

    t_f64 = (
        values.detach().cpu().to(torch.float64)
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=torch.float64)
    )
    if t_f64.numel() == 0 or not bool(torch.all(torch.isfinite(t_f64))):
        raise ValueError("values must be non-empty and contain only finite numbers.")

    t_mat = t_f64 if dtype == "float64" else t_f64.to(torch.float32)
    cast_gap = float(torch.max(torch.abs(t_f64 - t_mat.to(torch.float64))).item())
    unit_roundoff = 2.0**-53 if dtype == "float64" else 2.0**-24
    prec_cert = certify_precision_drift(
        unit_roundoff=unit_roundoff,
        n_ops=max(1, int(t_mat.numel())),
    )

    tref = THEOREM_REGISTRY[certificate.theorem_id]
    cert_digest = canonical_sha256(certificate.to_dict())
    real_layer: dict[str, object] = {
        "statement": tref.title,
        "theorem_ref": f"{tref.lean_module}::{tref.theorem_id}",
        "status": "heuristic",  # Must be upgraded to 'formal' strictly by ARAH's Lean verifier
        "theorem_receipt_digest": cert_digest,
        "exact_rational": certificate.exact_rational,
        "headline_metric": certificate.headline_metric,
        "bound_value": certificate.bound_value,
    }
    float_layer: dict[str, object] = {
        "bounded_quantity": tensor_name,
        "norm": "linf",
        "dtype": dtype,
        "max_cast_gap_from_float64": cast_gap,
        "unit_roundoff": unit_roundoff,
        "precision_certificate_digest": canonical_sha256(prec_cert.to_dict()),
    }

    # Strict 6-key arah-recipe-v1 payload (directly parseable by arah.recipe.Recipe.from_json)
    recipe_json: dict[str, Any] = {
        "format": ARAH_RECIPE_FORMAT,
        "spec": {"shape": [int(d) for d in t_mat.shape], "dtype": dtype},
        "base": _tensor_to_arah_construction(
            t_f64, source=f"demotic://theorem/{tref.theorem_id}/{tensor_name}"
        ),
        "why": why,
        "author": author,
        "overlays": [],
    }
    demotic_meta: dict[str, Any] = {
        "parameter_name": tensor_name,
        "role": "authored_weight",
        "basis": "derived",
        "derivation": f"Compiled from Lean-4 theorem {tref.lean_module} ({tref.theorem_id})",
        "units": units,
        "real_layer": real_layer,
        "float_layer": float_layer,
    }
    t_sha = tensor_content_digest(t_mat)
    r_sha = canonical_sha256(recipe_json)
    return CompiledTheoremRecipe(
        tensor_name=tensor_name,
        theorem_id=tref.theorem_id,
        lean_module=tref.lean_module,
        dtype=dtype,
        shape=tuple(int(d) for d in t_mat.shape),
        tensor_sha256=t_sha,
        recipe_sha256=r_sha,
        real_layer=real_layer,
        float_layer=float_layer,
        recipe_json=recipe_json,
        theorem_certificate=certificate,
        precision_certificate=prec_cert,
        demotic_metadata=demotic_meta,
        provenance=capture_provenance(
            input_sha256=r_sha[:16],
            parameters={"theorem_id": tref.theorem_id, "tensor_name": tensor_name, "dtype": dtype},
            device="cpu",
        ),
    )
