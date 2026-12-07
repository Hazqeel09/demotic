"""Independently Runnable Workflow Run RO-Crate Reproduction Packages (`demotic.pipeline.repro`).

Turns Demotic provenance records into a self-contained, executable reproduction archive that an
external university researcher can install, run, and verify without undocumented files:

- **Workflow Run RO-Crate (`ro-crate-metadata.json`)**: JSON-LD 1.1 metadata conforming to the
  Process Run Crate / Workflow Run RO-Crate specification describing tools, pinned versions,
  input/output files, and execution actions.
- **Pinned Environment & Tolerance Manifest (`manifest.json`)**: Pinned Demotic + Python +
  NumPy/SciPy/PyTorch/tmol/OpenMM/Biotite/FreeSASA versions, hardware/RAM requirements, input
  SHA-256 fingerprints, expected numeric outputs, explicit numerical tolerances, and stochastic
  comparison rules.
- **Self-Contained Executable Replay (`replay.py`)**: Independently runnable CPU/GPU script
  recomputing the exact workflow from bundled inputs and emitting `replayed_outputs.json`.
- **Independent Verifier (`verify_reproduction_package`)**: Verifies all input SHA-256 digests,
  executes the workflow, compares every metric against `expected_outputs.json` within declared
  tolerances, and emits an auditable ``ReproductionVerificationReport``.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from demotic.analysis.metrics import compute_clashscore, compute_ramachandran
from demotic.analysis.surface import compute_sasa, compute_shape_complementarity
from demotic.core.crypto import (
    KNOWN_INTEGRITY_MODES,
    IntegrityMode,
    VerificationStatus,
    canonical_json_bytes,
    compute_verification_status,
    resolve_ed25519_private_key,
    seal_bytes,
    sign_dsse_envelope,
    verify_sealed_bytes,
)
from demotic.core.pose import Pose
from demotic.core.provenance import (
    ProvenanceStamp,
    _package_version,
    capture_provenance,
    hash_file,
    hash_payload,
)
from demotic.core.utils import atomic_write_json, atomic_write_text, parse_interface_spec
from demotic.validation.reference import run_reference_validation_suite

REPRO_CRYPTO_DOMAIN: str = "demotic.repro.v1"

_DEFAULT_MAX_TOLERANCES: dict[str, float] = {
    "n_residues": 0.0,
    "total_sasa_A2": 1e-2,
    "clashscore": 1e-3,
    "rama_favored_pct": 1e-3,
    "connolly_sc": 1e-4,
}

_CORE_PINNED_PACKAGES = (
    "demotic",
    "numpy",
    "scipy",
    "torch",
    "tmol",
    "openmm",
    "biotite",
    "freesasa",
    "gemmi",
    "pydantic",
)


def _pinned_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in _CORE_PINNED_PACKAGES:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


@dataclass(frozen=True)
class ReproductionPackageReport:
    """Summary of an exported Workflow Run RO-Crate reproduction package."""

    package_name: str
    package_dir: str
    ro_crate_path: str
    manifest_path: str
    replay_script_path: str
    expected_outputs_path: str
    input_files: dict[str, str]  # rel_path -> sha256
    expected_outputs: dict[str, float | bool]
    tolerances: dict[str, float]
    pinned_versions: dict[str, str]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "package_name": self.package_name,
            "package_dir": self.package_dir,
            "ro_crate_path": self.ro_crate_path,
            "manifest_path": self.manifest_path,
            "replay_script_path": self.replay_script_path,
            "expected_outputs_path": self.expected_outputs_path,
            "input_files": dict(self.input_files),
            "expected_outputs": dict(self.expected_outputs),
            "tolerances": dict(self.tolerances),
            "pinned_versions": dict(self.pinned_versions),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class ReproductionCheckDiff:
    """Single metric comparison between expected and replayed outputs."""

    metric_name: str
    expected: float | bool
    observed: float | bool
    abs_diff: float | None
    tolerance: float | None
    within_tolerance: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_name": self.metric_name,
            "expected": self.expected,
            "observed": self.observed,
            "abs_diff": None if self.abs_diff is None else round(self.abs_diff, 8),
            "tolerance": self.tolerance,
            "within_tolerance": self.within_tolerance,
        }


@dataclass(frozen=True)
class ReproductionVerificationReport:
    """Audit report stating exactly what reproduced and what differed."""

    package_name: str
    package_dir: str
    reproduced: bool
    ro_crate_valid: bool
    all_inputs_verified: bool
    input_mismatches: tuple[str, ...]
    n_metrics_checked: int
    n_metrics_passed: int
    n_metrics_failed: int
    diffs: tuple[ReproductionCheckDiff, ...]
    elapsed_s: float
    hardware_summary: str
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    verification_status: VerificationStatus = "integrity_only"
    cryptographically_attested: bool = False
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "package_name": self.package_name,
            "package_dir": self.package_dir,
            "reproduced": self.reproduced,
            "verification_status": self.verification_status,
            "cryptographically_attested": self.cryptographically_attested,
            "integrity_mode": self.integrity_mode,
            "ro_crate_valid": self.ro_crate_valid,
            "all_inputs_verified": self.all_inputs_verified,
            "input_mismatches": list(self.input_mismatches),
            "n_metrics_checked": self.n_metrics_checked,
            "n_metrics_passed": self.n_metrics_passed,
            "n_metrics_failed": self.n_metrics_failed,
            "diffs": [d.to_dict() for d in self.diffs],
            "elapsed_s": round(self.elapsed_s, 3),
            "hardware_summary": self.hardware_summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Reproduction Verification Report (`{self.package_name}`)",
            "",
            f"- **Reproduced:** `{'PASS' if self.reproduced else 'FAIL'}` "
            f"(`{self.n_metrics_passed}/{self.n_metrics_checked}` metrics within tolerance, "
            f"RO-Crate valid=`{self.ro_crate_valid}`, inputs verified=`{self.all_inputs_verified}`)",
            f"- **Hardware:** `{self.hardware_summary}` | **Elapsed:** `{self.elapsed_s:.2f}s`",
            "",
            "| Metric | Expected | Observed | Abs Diff | Tolerance | Status |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        for d in self.diffs:
            ad = f"{d.abs_diff:.2e}" if d.abs_diff is not None else "n/a"
            tol = f"{d.tolerance:.1e}" if d.tolerance is not None else "exact"
            lines.append(
                f"| `{d.metric_name}` | {d.expected} | {d.observed} | {ad} | {tol} | "
                f"**{'PASS' if d.within_tolerance else 'FAIL'}** |"
            )
        return "\n".join(lines)


def _compute_deterministic_metrics(
    structure_path: Path,
    *,
    interface: str | None,
    device: str,
    run_reference_checks: bool,
) -> dict[str, float | bool]:
    pose = Pose.from_file(structure_path, device=device)
    sasa = compute_sasa(pose)
    clash = compute_clashscore(pose)
    rama = compute_ramachandran(pose)

    out: dict[str, float | bool] = {
        "n_residues": float(pose.n_residues),
        "total_sasa_A2": round(float(sasa.total), 4),
        "clashscore": round(float(clash.clashscore), 4),
        "rama_favored_pct": round(float(rama.favored_pct), 4),
    }
    if interface is not None:
        side_a, side_b = parse_interface_spec(pose, interface)
        sc = compute_shape_complementarity(pose, side_a, side_b)
        out["connolly_sc"] = round(float(sc.sc), 5)
        if run_reference_checks:
            ref_suite = run_reference_validation_suite(pose, interface=interface, timing_repeats=1)
            out["reference_suite_all_passed"] = bool(ref_suite.all_passed)
    return out


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``base_dir`` (preventing path traversal)."""
    root = base_dir.resolve()
    target = (base_dir / rel_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(
            f"Path traversal blocked: {rel_path!r} resolves outside package directory {root}."
        )
    return target


def _build_replay_script() -> str:
    return '''#!/usr/bin/env python3
"""Self-contained Demotic Workflow Run RO-Crate replay script."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import demotic as dm


def main() -> int:
    pkg_dir = Path(__file__).resolve().parent
    rep = dm.verify_reproduction_package(pkg_dir)
    out_file = pkg_dir / "replayed_outputs.json"
    from demotic.core.utils import atomic_write_json

    atomic_write_json(out_file, rep.to_dict())
    print(rep.to_markdown())
    return 0 if rep.reproduced else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def _build_ro_crate_jsonld(
    *,
    package_name: str,
    input_rel: str,
    input_sha: str,
    created_utc: str,
    versions: dict[str, str],
) -> dict[str, Any]:
    """Generate JSON-LD 1.1 metadata conforming to Workflow Run RO-Crate (Process Run Crate 0.5)."""
    return {
        "@context": [
            "https://w3id.org/ro/crate/1.1/context",
            {"ProcessRunCrate": "https://w3id.org/ro/wfrun/process/0.5"},
        ],
        "@graph": [
            {
                "@id": "ro-crate-metadata.json",
                "@type": "CreativeWork",
                "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
                "about": {"@id": "./"},
            },
            {
                "@id": "https://w3id.org/ro/wfrun/process/0.5",
                "@type": "CreativeWork",
                "name": "Process Run Crate",
                "version": "0.5",
            },
            {
                "@id": "https://github.com/Hazqeel09/demotic/blob/main/LICENSE",
                "@type": "CreativeWork",
                "name": "Demotic Modified MIT License",
            },
            {
                "@id": "#python-language",
                "@type": "ComputerLanguage",
                "name": "Python",
                "version": versions.get("python", "3.12"),
            },
            {
                "@id": "./",
                "@type": "Dataset",
                "name": package_name,
                "description": "Independently runnable Demotic Workflow Run RO-Crate reproduction package.",
                "datePublished": created_utc,
                "license": {"@id": "https://github.com/Hazqeel09/demotic/blob/main/LICENSE"},
                "conformsTo": [
                    {"@id": "https://w3id.org/ro/wfrun/process/0.5"},
                ],
                "hasPart": [
                    {"@id": input_rel},
                    {"@id": "manifest.json"},
                    {"@id": "expected_outputs.json"},
                    {"@id": "replay.py"},
                ],
                "mentions": [{"@id": "#demotic-repro-action"}],
            },
            {
                "@id": "#demotic-software",
                "@type": "SoftwareApplication",
                "name": "Demotic",
                "version": versions.get("demotic", _package_version("demotic")),
                "url": "https://github.com/Hazqeel09/demotic",
            },
            {
                "@id": input_rel,
                "@type": "File",
                "encodingFormat": "chemical/x-pdb"
                if input_rel.lower().endswith(".pdb")
                else "chemical/x-mmcif",
                "sha256": input_sha,
            },
            {
                "@id": "manifest.json",
                "@type": "File",
                "encodingFormat": "application/json",
            },
            {
                "@id": "expected_outputs.json",
                "@type": "File",
                "encodingFormat": "application/json",
            },
            {
                "@id": "replay.py",
                "@type": ["File", "SoftwareSourceCode"],
                "programmingLanguage": {"@id": "#python-language"},
                "encodingFormat": "text/x-python",
            },
            {
                "@id": "#demotic-repro-action",
                "@type": "CreateAction",
                "name": f"Execute Demotic reproduction benchmark ({package_name})",
                "instrument": {"@id": "#demotic-software"},
                "object": [{"@id": input_rel}],
                "result": [{"@id": "expected_outputs.json"}],
                "endTime": created_utc,
            },
        ],
    }


def export_reproduction_package(
    out_dir: str | Path,
    *,
    structure_path: str | Path,
    interface: str | None = "E_I",
    device: str = "cpu",
    run_reference_checks: bool = True,
    package_name: str = "demotic_repro_package",
    signing_key: str | bytes | None = None,
    ed25519_private_key: str | bytes | None = None,
) -> ReproductionPackageReport:
    """Export a self-contained Workflow Run RO-Crate reproduction package with executable replay."""
    src = Path(structure_path)
    if not src.is_file():
        raise FileNotFoundError(f"Structure input not found: {src}")

    pkg_dir = Path(out_dir)
    inputs_dir = pkg_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    dst_struct = inputs_dir / src.name
    if src.resolve() != dst_struct.resolve():
        shutil.copy2(src, dst_struct)
    rel_struct = f"inputs/{src.name}"
    in_sha = hash_file(dst_struct, length=None)

    expected = _compute_deterministic_metrics(
        dst_struct,
        interface=interface,
        device=device,
        run_reference_checks=run_reference_checks,
    )
    tolerances: dict[str, float] = dict(_DEFAULT_MAX_TOLERANCES)
    versions = _pinned_versions()
    created_utc = datetime.now(UTC).isoformat()

    replay_text = _build_replay_script()
    crate_payload = _build_ro_crate_jsonld(
        package_name=package_name,
        input_rel=rel_struct,
        input_sha=in_sha,
        created_utc=created_utc,
        versions=versions,
    )
    manifest_core: dict[str, Any] = {
        "schema_version": "demotic.repro.v1",
        "package_name": package_name,
        "created_utc": created_utc,
        "workflow": {
            "structure_relpath": rel_struct,
            "interface": interface,
            "device": device,
            "run_reference_checks": run_reference_checks,
        },
        "hardware_requirements": {
            "cpu_supported": True,
            "min_ram_gb": 4.0,
            "gpu_optional": True,
            "recorded_host": f"{platform.system()} {platform.machine()}",
        },
        "stochastic_rules": {
            "deterministic_geometry": "Exact within declared abs_tol.",
            "stochastic_packing_or_cofold": "Compare multi-draw median & 95% Wilson/bootstrap CI; never compare single draws.",
        },
        "pinned_versions": versions,
        "input_files_sha256": {rel_struct: in_sha},
        "tolerances": tolerances,
        "expected_outputs_sha256": hash_payload(expected, length=None),
        "replay_script_sha256": hash_payload(replay_text, length=None),
        "ro_crate_sha256": hash_payload(crate_payload, length=None),
    }
    manifest_bytes = canonical_json_bytes(manifest_core)
    pkg_sha, pkg_hmac, integrity_mode = seal_bytes(
        manifest_bytes,
        signing_key=signing_key,
        domain=REPRO_CRYPTO_DOMAIN,
    )
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    dsse_env: dict[str, object] | None = None
    if ed_priv is not None:
        dsse_env = sign_dsse_envelope(
            manifest_bytes,
            private_key=ed_priv,
            artifact_domain=REPRO_CRYPTO_DOMAIN,
        )
        integrity_mode = "attested_ed25519"

    manifest: dict[str, Any] = {
        **manifest_core,
        "package_sha256": pkg_sha,
        "integrity_mode": integrity_mode,
    }
    if pkg_hmac is not None:
        manifest["package_hmac_sha256"] = pkg_hmac
    if dsse_env is not None:
        manifest["dsse_envelope"] = dsse_env

    manifest_path = pkg_dir / "manifest.json"
    expected_path = pkg_dir / "expected_outputs.json"
    crate_path = pkg_dir / "ro-crate-metadata.json"
    replay_path = pkg_dir / "replay.py"

    atomic_write_json(manifest_path, manifest)
    atomic_write_json(expected_path, expected)
    atomic_write_json(crate_path, crate_payload)
    atomic_write_text(replay_path, replay_text)

    prov = capture_provenance(
        input_sha256=in_sha,
        parameters={"package_name": package_name, "interface": interface, "device": device},
        device=str(device),
    )
    return ReproductionPackageReport(
        package_name=package_name,
        package_dir=str(pkg_dir),
        ro_crate_path=str(crate_path),
        manifest_path=str(manifest_path),
        replay_script_path=str(replay_path),
        expected_outputs_path=str(expected_path),
        input_files={rel_struct: in_sha},
        expected_outputs=expected,
        tolerances=tolerances,
        pinned_versions=versions,
        provenance=prov,
    )


def verify_reproduction_package(
    package_dir: str | Path,
    *,
    device_override: str | None = None,
    signing_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_authenticated: bool = False,
    max_tolerances: dict[str, float] | None = None,
) -> ReproductionVerificationReport:
    """Verify input hashes, RO-Crate metadata, replay.py, Ed25519/HMAC seals, extra files, and replayed outputs."""
    t0 = time.perf_counter()
    pkg_dir = Path(package_dir)
    manifest_path = pkg_dir / "manifest.json"
    expected_path = pkg_dir / "expected_outputs.json"
    crate_path = pkg_dir / "ro-crate-metadata.json"
    replay_path = pkg_dir / "replay.py"
    if not manifest_path.is_file() or not expected_path.is_file():
        raise FileNotFoundError(
            f"Incomplete reproduction package at {pkg_dir}: missing manifest.json or expected_outputs.json."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, Any] = json.loads(expected_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    # 1. Verify RO-Crate JSON-LD structure (metadata + root dataset + action) & cross-check sha256
    ro_valid = False
    crate_shas: dict[str, str] = {}
    crate_obj: Any = None
    if crate_path.is_file():
        try:
            crate_obj = json.loads(crate_path.read_text(encoding="utf-8"))
            graph = crate_obj.get("@graph") if isinstance(crate_obj, dict) else None
            if isinstance(graph, list):
                dict_nodes = [n for n in graph if isinstance(n, dict)]
                node_ids = {n.get("@id") for n in dict_nodes}
                ro_valid = {"ro-crate-metadata.json", "./", "#demotic-repro-action"}.issubset(
                    node_ids
                )
                for n in dict_nodes:
                    if isinstance(n.get("@id"), str) and isinstance(n.get("sha256"), str):
                        crate_shas[n["@id"]] = n["sha256"]
        except (json.JSONDecodeError, OSError):
            ro_valid = False

    # 2. Mandatory package_sha256, expected_outputs_sha256, replay_script_sha256, ro_crate_sha256 & Ed25519/HMAC
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    pkg_sha_exp = manifest.get("package_sha256")
    if not isinstance(pkg_sha_exp, str) or len(pkg_sha_exp) != 64:
        mismatches.append("Missing or invalid required package_sha256 (64-hex SHA-256 required).")
    else:
        core_check = {
            k: v
            for k, v in manifest.items()
            if k not in ("package_sha256", "package_hmac_sha256", "integrity_mode", "dsse_envelope")
        }
        pkg_hmac_exp = manifest.get("package_hmac_sha256")
        dsse_env = manifest.get("dsse_envelope")
        declared_mode = manifest.get("integrity_mode")
        seal_ok, integrity_mode, seal_err = verify_sealed_bytes(
            canonical_json_bytes(core_check),
            expected_sha256=pkg_sha_exp,
            expected_hmac=str(pkg_hmac_exp) if pkg_hmac_exp is not None else None,
            signing_key=signing_key,
            require_authenticated=require_authenticated,
            domain=REPRO_CRYPTO_DOMAIN,
            dsse_envelope=dsse_env if isinstance(dsse_env, Mapping) else None,
            ed25519_public_key=ed25519_public_key,
            declared_integrity_mode=str(declared_mode) if declared_mode is not None else None,
        )
        if not seal_ok:
            mismatches.append(f"manifest.json package seal verification failed: {seal_err}")

    exp_out_sha = manifest.get("expected_outputs_sha256")
    if not isinstance(exp_out_sha, str) or len(exp_out_sha) != 64:
        mismatches.append("Missing or invalid required expected_outputs_sha256.")
    elif hash_payload(expected, length=None) != exp_out_sha:
        mismatches.append("expected_outputs.json SHA-256 mismatch (expected outputs tampered).")

    replay_sha_exp = manifest.get("replay_script_sha256")
    if not isinstance(replay_sha_exp, str) or len(replay_sha_exp) != 64:
        mismatches.append("Missing or invalid required replay_script_sha256.")
    elif not replay_path.is_file():
        mismatches.append("Missing required replay.py script.")
    else:
        actual_replay_sha = hash_payload(replay_path.read_text(encoding="utf-8"), length=None)
        if actual_replay_sha != replay_sha_exp:
            mismatches.append("replay.py SHA-256 mismatch (replay script tampered).")

    ro_crate_sha_exp = manifest.get("ro_crate_sha256")
    if not isinstance(ro_crate_sha_exp, str) or len(ro_crate_sha_exp) != 64:
        mismatches.append("Missing or invalid required ro_crate_sha256 in manifest.")
    elif crate_obj is None or hash_payload(crate_obj, length=None) != ro_crate_sha_exp:
        mismatches.append("ro-crate-metadata.json SHA-256 mismatch (RO-Crate metadata tampered).")

    # 3. Verify every bundled input file & block unexpected extra files ANYWHERE in package_dir
    input_shas = dict(manifest.get("input_files_sha256", {}))
    wf = manifest["workflow"]
    struct_rel = str(wf["structure_relpath"])
    if not input_shas or struct_rel not in input_shas:
        mismatches.append(f"Missing required input hash entry for {struct_rel!r}.")
    verified_paths: set[Path] = {
        manifest_path.resolve(),
        expected_path.resolve(),
        crate_path.resolve(),
        replay_path.resolve(),
        (pkg_dir / "replayed_outputs.json").resolve(),
    }
    for rel_p, exp_sha in input_shas.items():
        if not isinstance(exp_sha, str) or len(exp_sha) != 64:
            mismatches.append(
                f"Truncated or invalid SHA-256 digest for {rel_p!r} (64 hex chars required)."
            )
            continue
        fp = _safe_resolve_under(pkg_dir, str(rel_p))
        if not fp.is_file():
            mismatches.append(f"Missing input file: {rel_p}")
            continue
        verified_paths.add(fp)
        act_sha = hash_file(fp, length=None)
        if act_sha != exp_sha:
            mismatches.append(f"SHA-256 mismatch on {rel_p}: expected {exp_sha}, got {act_sha}")
        if rel_p in crate_shas and crate_shas[rel_p] != exp_sha:
            mismatches.append(
                f"RO-Crate sha256 mismatch on {rel_p}: crate={crate_shas[rel_p]} vs manifest={exp_sha}"
            )

    for extra in sorted(pkg_dir.rglob("*")):
        if extra.is_file() and extra.resolve() not in verified_paths:
            mismatches.append(
                f"Unexpected undeclared file in package: {extra.relative_to(pkg_dir)}"
            )

    all_inputs_ok = len(mismatches) == 0
    struct_file = _safe_resolve_under(pkg_dir, struct_rel)
    diffs: list[ReproductionCheckDiff] = []

    if struct_file.is_file():
        observed = _compute_deterministic_metrics(
            struct_file,
            interface=wf.get("interface"),
            device=device_override or str(wf.get("device", "cpu")),
            run_reference_checks=bool(wf.get("run_reference_checks", True)),
        )
        tol_caps = dict(_DEFAULT_MAX_TOLERANCES if max_tolerances is None else max_tolerances)
        raw_tols: dict[str, float] = {
            k: float(v) for k, v in dict(manifest.get("tolerances", {})).items()
        }
        all_metric_names = list(expected) + [k for k in observed if k not in expected]
        for mname in all_metric_names:
            if mname not in expected:
                obs_val = observed[mname]
                diffs.append(
                    ReproductionCheckDiff(
                        metric_name=mname,
                        expected=False if isinstance(obs_val, bool) else float("nan"),
                        observed=obs_val,
                        abs_diff=None if isinstance(obs_val, bool) else float("inf"),
                        tolerance=None,
                        within_tolerance=False,
                    )
                )
                continue
            exp_val = expected[mname]
            obs_val = observed.get(mname)
            if isinstance(exp_val, bool):
                ok = obs_val is exp_val
                diffs.append(
                    ReproductionCheckDiff(
                        metric_name=mname,
                        expected=exp_val,
                        observed=obs_val if isinstance(obs_val, bool) else False,
                        abs_diff=None,
                        tolerance=None,
                        within_tolerance=ok,
                    )
                )
            else:
                cap = tol_caps.get(mname, 1e-4)
                declared_tol = raw_tols.get(mname, cap)
                tol = min(max(0.0, declared_tol), cap)
                ad = abs(float(obs_val) - float(exp_val)) if obs_val is not None else float("inf")
                diffs.append(
                    ReproductionCheckDiff(
                        metric_name=mname,
                        expected=float(exp_val),
                        observed=float(obs_val) if obs_val is not None else float("nan"),
                        abs_diff=ad,
                        tolerance=tol,
                        within_tolerance=(ad <= tol),
                    )
                )

    n_pass = sum(1 for d in diffs if d.within_tolerance)
    n_fail = len(diffs) - n_pass
    reproduced = bool(ro_valid and all_inputs_ok and len(diffs) > 0 and n_fail == 0)
    raw_declared_mode = manifest.get("integrity_mode")
    mode_for_status = (
        str(raw_declared_mode)
        if (raw_declared_mode is not None and str(raw_declared_mode) not in KNOWN_INTEGRITY_MODES)
        else integrity_mode
    )
    v_status = compute_verification_status(reproduced, mode_for_status)
    elapsed = time.perf_counter() - t0
    hw = f"{platform.system()} {platform.machine()} (Python {platform.python_version()})"
    prov = capture_provenance(
        input_sha256=hash_payload([manifest.get("package_name"), reproduced, n_pass, n_fail]),
        parameters={"package_dir": str(pkg_dir), "reproduced": reproduced},
        device=str(device_override or wf.get("device", "cpu")),
    )
    return ReproductionVerificationReport(
        package_name=str(manifest.get("package_name", pkg_dir.name)),
        package_dir=str(pkg_dir),
        reproduced=reproduced,
        ro_crate_valid=ro_valid,
        all_inputs_verified=all_inputs_ok,
        input_mismatches=tuple(mismatches),
        n_metrics_checked=len(diffs),
        n_metrics_passed=n_pass,
        n_metrics_failed=n_fail,
        diffs=tuple(diffs),
        elapsed_s=elapsed,
        hardware_summary=hw,
        integrity_mode=integrity_mode,
        verification_status=v_status,
        cryptographically_attested=(v_status == "attested_asymmetric"),
        provenance=prov,
    )
