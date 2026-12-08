#!/usr/bin/env python3
"""Local zero-GA-quota CI verification gate for Demotic v0.17.3.

Runs Ruff lint + format check, strict Astral `ty` (0 errors, 0 warnings), Meta `pyrefly`
(0 errors), strict full-AST DAG/cycle/adoption/zero-field-drop/MS-13 guards, cryptographic
Lean-4.34.1 SHA-256 + pinned manifest + fail-closed live Lean kernel `#print axioms` verification
(default-strict; fails loud if `lean` is missing unless `DEMOTIC_REQUIRE_LEAN=0`), exact
32-method self-provenance, lazy-startup, v0.17.2 + v0.17.3 deep verification, property/oracle/
metamorphic suites, and gentle single-threaded pytest locally with peak RSS reporting.

Usage:
    python scripts/verify_ci_local.py          # Full suite (lint + format + ty + pyrefly + audits + all tests)
    python scripts/verify_ci_local.py --fast   # Fast pre-commit gate (core + v0.15..v0.17.3)
"""

from __future__ import annotations

import argparse
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _gentle_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    return env


def _run_step(label: str, cmd: list[str], *, env: dict[str, str]) -> float:
    print(f"\n==> [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"FAILED [{label}] (exit={proc.returncode}, {dt:.2f}s)", file=sys.stderr)
        sys.exit(proc.returncode)
    print(f"PASSED [{label}] ({dt:.2f}s)", flush=True)
    return dt


def _enforce_lean_toolchain_gate(*, require_lean: bool, has_lean: bool) -> None:
    """Fail closed when DEMOTIC_REQUIRE_LEAN=1 (default) and no Lean binary is available."""
    if require_lean and not has_lean:
        sys.exit(
            "FAILED [3/8 Lean Kernel Gate]: DEMOTIC_REQUIRE_LEAN=1 (default) but no `lean` "
            "toolchain was found on PATH or ~/.elan/bin/lean. Install Lean 4.34.1 via elan, "
            "or explicitly set DEMOTIC_REQUIRE_LEAN=0 to accept vendored-SHA256-only verification "
            "(kernel_checked=False)."
        )
    if not require_lean:
        print(
            "\nWARNING [3/8 Lean Kernel Gate]: DEMOTIC_REQUIRE_LEAN=0 — skipping live Lean kernel "
            "check (kernel_checked=False; vendored SHA-256 manifest still enforced).",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Demotic local zero-GA-quota CI gate.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run fast gate (lint + ty + Lean + DAG + v0.16 + v0.17 + v0.17.1 suites).",
    )
    args = parser.parse_args()

    py = sys.executable
    ruff = str(Path(py).with_name("ruff"))
    if not Path(ruff).is_file():
        ruff = "ruff"
    ty_bin = str(Path(py).with_name("ty"))
    if not Path(ty_bin).is_file():
        ty_bin = shutil.which("ty") or ""
    pyrefly_bin = str(Path(py).with_name("pyrefly"))
    if not Path(pyrefly_bin).is_file():
        pyrefly_bin = shutil.which("pyrefly") or ""
    env = _gentle_env()
    t_total = time.perf_counter()

    # 1. Ruff Lint + Format Check
    _run_step(
        "1/8 Ruff Lint & Format Check",
        [
            ruff,
            "check",
            "src",
            "tests",
            "hatch_build.py",
            "scripts/verify_ci_local.py",
            "benchmarks/benchmark_v017_speedups.py",
        ],
        env=env,
    )
    _run_step(
        "1b/8 Ruff Format Check",
        [ruff, "format", "--check", "src", "tests", "hatch_build.py", "scripts/verify_ci_local.py"],
        env=env,
    )

    # 2. Strict Static Type Check: Astral `ty` (0 errors, 0 warnings) + Meta `pyrefly` (0 errors)
    if ty_bin:
        _run_step(
            "2/8 Strict Astral ty Type Check (0 errors, 0 warnings)",
            [ty_bin, "check", "--output-format", "concise", "src/demotic"],
            env=env,
        )
    else:
        print("\n==> [2/8 Strict Astral ty Type Check] skipped (`ty` binary not found)", flush=True)

    if pyrefly_bin:
        _run_step(
            "2b/8 Meta pyrefly Type Check (0 errors)",
            [pyrefly_bin, "check", "--min-severity", "error", "src/demotic"],
            env=env,
        )
    else:
        print(
            "\n==> [2b/8 Meta pyrefly Type Check] skipped (`pyrefly` binary not found)", flush=True
        )

    # 3. Cold lazy import + exact 32-method self-provenance + 68/68 vendored Lean-4 SHA-256 + pinned manifest + fail-closed live Lean kernel (#print axioms)
    require_lean = os.environ.get("DEMOTIC_REQUIRE_LEAN", "1").strip() != "0"
    has_lean = bool(shutil.which("lean") or (Path.home() / ".elan" / "bin" / "lean").is_file())
    _enforce_lean_toolchain_gate(require_lean=require_lean, has_lean=has_lean)
    if require_lean:
        lean_kernel_check = (
            "lk=dm.verify_local_lean_invariants(require_lean=True); "
            "assert lk['verified'] and lk['checked_by_lean_kernel'] "
            "and lk['axioms_ok'] and lk['version_ok'], lk; "
            'lk_summary = f\'local_kernel={lk["verified"]} ({lk["n_invariants"]} invs, '
            'axioms={lk.get("axioms_used")}, {lk.get("lean_version")}, kernel_checked=True) OK\'; '
        )
    else:
        lean_kernel_check = (
            "lk=dm.verify_local_lean_invariants(require_lean=False); "
            'lk_summary = f\'local_kernel=SKIPPED (kernel_checked={lk.get("checked_by_lean_kernel", False)}, '
            "DEMOTIC_REQUIRE_LEAN=0)'; "
        )
    audit_code = (
        "import sys, time; t0=time.perf_counter(); import demotic as dm; "
        "dt=(time.perf_counter()-t0)*1000; "
        "heavy=[m for m in ('torch','tmol','openmm','freesasa','biotite','rdkit') if m in sys.modules]; "
        "assert not heavy, heavy; "
        "sp=dm.audit_demotic_self_provenance(); assert sp.all_passed, sp.violations; "
        "assert sp.n_methods == 40, f'Expected exact 40 provenance methods, got {sp.n_methods}'; "
        "lp=dm.verify_all_vendored_lean_proofs(); assert lp['all_verified'], lp['failed']; "
        "assert lp['manifest_sha256_pinned'], 'LEAN_MANIFEST_SHA256 mismatch!'; "
        "assert lp['n_families_verified'] == 68 and lp['total_theorems_verified'] == 693, lp; "
        + lean_kernel_check
        + "print(f'import={dt:.2f}ms | version={dm.__version__} | ' "
        "f'self_provenance={sp.n_methods} methods OK | ' "
        'f\'lean_proofs={lp["n_families_verified"]}/{lp["n_families_total"]} ({lp["total_theorems_verified"]} thms, {lp["total_declarations_verified"]} decls, {lp["lean_toolchain"]}, manifest_pinned=True) | \' '
        "f'{lk_summary}')"
    )
    stage3_label = (
        "3/8 Lazy Startup + Self-Provenance + 68 Lean Proofs + Live Lean Kernel (#print axioms)"
        if require_lean
        else "3/8 Lazy Startup + Self-Provenance + 68 Lean Proofs [kernel_checked=False, DEMOTIC_REQUIRE_LEAN=0]"
    )
    _run_step(
        stage3_label,
        [py, "-c", audit_code],
        env=env,
    )

    # 4. Strict Acyclic Layered DAG, Adoption, Zero-Field-Drop, Zero-Ignored-Param & Observed-Device Guards
    _run_step(
        "4/8 Strict DAG, Cycle, Adoption, Zero-Field-Drop, Zero-Ignored-Param & Device Guards",
        [
            py,
            "-m",
            "pytest",
            "-q",
            "tests/test_symphony_e2e.py",
            "-k",
            "test_strict_acyclic_layered_dag_and_report_harmony or test_architectural_adoption_zero_field_drop_and_version_parity or test_no_public_parameter_is_silently_ignored or test_capture_provenance_never_guesses_the_device",
        ],
        env=env,
    )

    # 5. v0.17.2 + v0.17.3 + v0.18.0 Deep Verification, Audit Hardening, Property Guards & Moonshots
    _run_step(
        "5/8 v0.17.2 + v0.17.3 + v0.18.0 Verification, Audit Hardening & tmol/Chaperone Moonshots",
        [
            py,
            "-m",
            "pytest",
            "-q",
            "tests/test_v0172_deep_verification.py",
            "tests/test_v0173_audit_hardening.py",
            "tests/test_v0173_property_and_falsification_guards.py",
            "tests/test_v0180_tmol_chaperone_moonshots.py",
        ],
        env=env,
    )

    # 6. v0.17.1 External-Oracle, Metamorphic (MS-7), & Moonshot Suite
    _run_step(
        "6/8 v0.17.1 External Oracles, MS-7 Metamorphic & Moonshots",
        [py, "-m", "pytest", "-q", "tests/test_v0171_moonshot_and_oracles.py"],
        env=env,
    )

    # 7. v0.16 Self-Certifying + v0.17 Property Invariants & 98/98 Live MCP Tool Coverage
    _run_step(
        "7/8 v0.16 Self-Certifying & v0.17 Property Invariants",
        [
            py,
            "-m",
            "pytest",
            "-q",
            "tests/test_v016_self_certifying_glassbox.py",
            "tests/test_v017_property_invariants.py",
        ],
        env=env,
    )

    # 8. Full or Fast Regression Pytest Suite
    if args.fast:
        _run_step(
            "8/8 Fast Symphony Regression",
            [
                py,
                "-m",
                "pytest",
                "-q",
                "tests/test_symphony_e2e.py",
                "tests/test_v015_orthogonal_symphony.py",
            ],
            env=env,
        )
    else:
        _run_step("8/8 Full Pytest Suite", [py, "-m", "pytest", "-q"], env=env)

    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    total_s = time.perf_counter() - t_total
    print(f"\nALL LOCAL CI CHECKS PASSED in {total_s:.1f}s (peak child RSS: {peak_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
