#!/usr/bin/env python3
"""Local zero-GA-quota CI verification gate for Demotic.

Runs every lint, architectural DAG, cryptographic Lean-4 provenance, self-provenance,
lazy-startup, and gentle single-threaded pytest check locally with peak RSS reporting.

Usage:
    python scripts/verify_ci_local.py          # Full suite (lint + audits + all tests)
    python scripts/verify_ci_local.py --fast   # Fast pre-commit gate (core + v0.15 + v0.16)
"""

from __future__ import annotations

import argparse
import os
import resource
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
    parser.add_argument("--fast", action="store_true", help="Run fast gate (DAG + v0.15 + v0.16 tests).")
    args = parser.parse_args()

    py = sys.executable
    ruff = str(Path(py).with_name("ruff"))
    if not Path(ruff).is_file():
        ruff = "ruff"
    env = _gentle_env()
    t_total = time.perf_counter()

    # 1. Lint
    _run_step("1/5 Ruff Lint", [ruff, "check", "src", "tests", "hatch_build.py", "scripts/verify_ci_local.py"], env=env)

    # 2. Cold lazy import + self-provenance + 56/56 vendored Lean-4 SHA-256 verification
    audit_code = (
        "import sys, time; t0=time.perf_counter(); import demotic as dm; "
        "dt=(time.perf_counter()-t0)*1000; "
        "heavy=[m for m in ('torch','tmol','openmm','freesasa','biotite','rdkit') if m in sys.modules]; "
        "assert not heavy, heavy; "
        "sp=dm.audit_demotic_self_provenance(); assert sp.all_passed, sp.violations; "
        "lp=dm.verify_all_vendored_lean_proofs(); assert lp['all_verified'], lp['failed']; "
        "print(f'import={dt:.2f}ms | version={dm.__version__} | ' "
        "f'self_provenance={sp.n_methods} methods OK | ' "
        "f'lean_proofs={lp[\"n_families_verified\"]}/{lp[\"n_families_total\"]} ({lp[\"total_theorems_verified\"]} decls, {lp[\"lean_toolchain\"]}) OK')"
    )
    _run_step("2/5 Lazy Startup + Self-Provenance + 56/56 Lean SHA-256", [py, "-c", audit_code], env=env)

    # 3. Strict Acyclic Layered DAG & Report Harmony
    _run_step("3/5 Strict DAG & Cycle Guard", [py, "-m", "pytest", "-q", "tests/test_symphony_e2e.py", "-k", "test_strict_acyclic_layered_dag_and_report_harmony"], env=env)

    # 4. v0.16 Self-Certifying Glass-Box & Literature Anchor Suite
    _run_step("4/5 v0.16 Self-Certifying Suite", [py, "-m", "pytest", "-q", "tests/test_v016_self_certifying_glassbox.py"], env=env)

    # 5. Full or Fast Regression Pytest Suite
    if args.fast:
        _run_step(
            "5/5 Fast Symphony Regression",
            [py, "-m", "pytest", "-q", "tests/test_symphony_e2e.py", "tests/test_v015_orthogonal_symphony.py"],
            env=env,
        )
    else:
        _run_step("5/5 Full Pytest Suite", [py, "-m", "pytest", "-q"], env=env)

    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    total_s = time.perf_counter() - t_total
    print(f"\nALL LOCAL CI CHECKS PASSED in {total_s:.1f}s (peak child RSS: {peak_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
