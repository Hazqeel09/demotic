#!/usr/bin/env python3
"""Local zero-GA-quota CI verification gate for Demotic v0.17.1.

Runs every lint, `ty` type check, architectural DAG/cycle guard, cryptographic Lean-4.34.1 SHA-256
+ pinned manifest + live Lean kernel `#print axioms` verification, self-provenance, lazy-startup,
property/oracle/metamorphic suites, and gentle single-threaded pytest locally with peak RSS reporting.

Usage:
    python scripts/verify_ci_local.py          # Full suite (lint + ty + audits + all tests)
    python scripts/verify_ci_local.py --fast   # Fast pre-commit gate (core + v0.15..v0.17.1)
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
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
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
    env = _gentle_env()
    t_total = time.perf_counter()

    # 1. Ruff Lint
    _run_step(
        "1/7 Ruff Lint",
        [ruff, "check", "src", "tests", "hatch_build.py", "scripts/verify_ci_local.py", "benchmarks/benchmark_v017_speedups.py"],
        env=env,
    )

    # 2. Static Type Check via Astral `ty` (0 hard errors enforced)
    if ty_bin:
        _run_step(
            "2/7 Astral ty Type Check (0 errors)",
            [ty_bin, "check", "--exit-zero-on-warning", "--output-format", "concise", "src/demotic"],
            env=env,
        )
    else:
        print("\n==> [2/7 Astral ty Type Check] skipped (`ty` binary not found)", flush=True)

    # 3. Cold lazy import + self-provenance + 68/68 vendored Lean-4 SHA-256 + pinned manifest + live Lean kernel + #print axioms
    has_lean = bool(shutil.which("lean") or (Path.home() / ".elan" / "bin" / "lean").is_file())
    audit_code = (
        "import sys, time; t0=time.perf_counter(); import demotic as dm; "
        "dt=(time.perf_counter()-t0)*1000; "
        "heavy=[m for m in ('torch','tmol','openmm','freesasa','biotite','rdkit') if m in sys.modules]; "
        "assert not heavy, heavy; "
        "sp=dm.audit_demotic_self_provenance(); assert sp.all_passed, sp.violations; "
        "assert sp.n_methods >= 20, f'Expected >=20 provenance methods, got {sp.n_methods}'; "
        "lp=dm.verify_all_vendored_lean_proofs(); assert lp['all_verified'], lp['failed']; "
        "assert lp['manifest_sha256_pinned'], 'LEAN_MANIFEST_SHA256 mismatch!'; "
        "assert lp['n_families_verified'] == 68, lp; "
        "lk=dm.verify_local_lean_invariants(); "
        f"assert (lk['verified'] and lk['checked_by_lean_kernel'] and lk['axioms_ok'] and lk['version_ok']) if {has_lean!r} else True, lk; "
        "print(f'import={dt:.2f}ms | version={dm.__version__} | ' "
        "f'self_provenance={sp.n_methods} methods OK | ' "
        "f'lean_proofs={lp[\"n_families_verified\"]}/{lp[\"n_families_total\"]} ({lp[\"total_theorems_verified\"]} thms, {lp[\"total_declarations_verified\"]} decls, {lp[\"lean_toolchain\"]}, manifest_pinned=True) | ' "
        "f'local_kernel={lk[\"verified\"]} ({lk[\"n_invariants\"]} invs, axioms={lk.get(\"axioms_used\")}, {lk.get(\"lean_version\")}) OK')"
    )
    _run_step("3/7 Lazy Startup + Self-Provenance + 68 Lean Proofs + Live Lean Kernel (#print axioms)", [py, "-c", audit_code], env=env)

    # 4. Strict Acyclic Layered DAG & Report Harmony
    _run_step(
        "4/7 Strict DAG & Cycle Guard",
        [py, "-m", "pytest", "-q", "tests/test_symphony_e2e.py", "-k", "test_strict_acyclic_layered_dag_and_report_harmony"],
        env=env,
    )

    # 5. v0.17.1 External-Oracle, Metamorphic (MS-7), & Moonshot Suite
    _run_step(
        "5/7 v0.17.1 External Oracles, MS-7 Metamorphic & Moonshots",
        [py, "-m", "pytest", "-q", "tests/test_v0171_moonshot_and_oracles.py"],
        env=env,
    )

    # 6. v0.16 Self-Certifying + v0.17 Property Invariants & 98/98 Live MCP Tool Coverage
    _run_step(
        "6/7 v0.16 Self-Certifying & v0.17 Property Invariants",
        [py, "-m", "pytest", "-q", "tests/test_v016_self_certifying_glassbox.py", "tests/test_v017_property_invariants.py"],
        env=env,
    )

    # 7. Full or Fast Regression Pytest Suite
    if args.fast:
        _run_step(
            "7/7 Fast Symphony Regression",
            [py, "-m", "pytest", "-q", "tests/test_symphony_e2e.py", "tests/test_v015_orthogonal_symphony.py"],
            env=env,
        )
    else:
        _run_step("7/7 Full Pytest Suite", [py, "-m", "pytest", "-q"], env=env)

    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    total_s = time.perf_counter() - t_total
    print(f"\nALL LOCAL CI CHECKS PASSED in {total_s:.1f}s (peak child RSS: {peak_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
