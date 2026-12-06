"""Hatchling custom build hook for Demotic wheels.

Pre-compiles Demotic's C++17+OpenMP geometry engine (`_demotic_geom.cpp`) into an isolated
temporary staging directory (never dirtying the source tree) and forces it into the built
wheel under ``demotic/native/libdemotic_geom_{plat}_{arch}_{digest}{ext}`` with a
CPython-ABI-neutral ``py3-none-<platform>`` tag (since the binary is loaded via ``ctypes``).

Environment controls:
- ``DEMOTIC_SKIP_NATIVE_BUILD=1``: explicitly skip native pre-compilation and ship a pure-Python
  wheel (falls back to Demotic's atomic runtime JIT cache). By default, wheel builds REQUIRE
  native compilation to succeed so broken toolchains fail loud instead of shipping degraded wheels.
- ``CXX``: compiler command (supports multi-token wrappers such as ``CXX="ccache g++"``).
"""

from __future__ import annotations

import hashlib
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_COMPILE_TIMEOUT_S = 120.0


def _resolve_compiler_cmd() -> list[str] | None:
    raw = os.environ.get("CXX")
    if raw:
        parts = shlex.split(raw)
        if not parts:
            return None
        exe = shutil.which(parts[0]) or parts[0]
        return [exe, *parts[1:]]
    found = shutil.which("g++") or shutil.which("clang++")
    return [found] if found else None


def _wheel_platform_tag() -> str:
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


class DemoticBuildHook(BuildHookInterface):
    """Pre-compile `_demotic_geom.cpp` into wheel artifacts in an isolated staging dir."""

    PLUGIN_NAME = "custom"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._staging_dir: Path | None = None

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        if os.environ.get("DEMOTIC_SKIP_NATIVE_BUILD", "").strip().lower() in {"1", "true", "yes"}:
            return

        # Fail loud by default unless DEMOTIC_SKIP_NATIVE_BUILD=1 is explicitly set!
        require_native = os.environ.get("DEMOTIC_REQUIRE_NATIVE", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        root = Path(self.root)
        src = root / "src" / "demotic" / "native" / "_demotic_geom.cpp"
        if not src.is_file():
            if require_native:
                raise RuntimeError(f"DEMOTIC_REQUIRE_NATIVE=1 but missing C++ source: {src}")
            return

        compiler_cmd = _resolve_compiler_cmd()
        if not compiler_cmd:
            msg = "DemoticBuildHook: no C++17 compiler found; shipping wheel without pre-compiled native library."
            if require_native:
                raise RuntimeError(f"DEMOTIC_REQUIRE_NATIVE=1: {msg}")
            print(f"WARNING: {msg}", file=sys.stderr)
            return

        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        arch = platform.machine().lower() or "unknown"
        plat = sys.platform.lower()
        lib_name = f"libdemotic_geom_{plat}_{arch}_{digest}{ext}"

        staging = Path(tempfile.mkdtemp(prefix="demotic_wheel_native_"))
        self._staging_dir = staging
        tmp_out = staging / f"{lib_name}.tmp"
        final_out = staging / lib_name

        # Prefer OpenMP on every platform (including macOS with Homebrew libomp), falling back cleanly
        attempts: list[list[str]] = [
            [
                *compiler_cmd,
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(tmp_out),
            ],
            [*compiler_cmd, "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(tmp_out)],
        ]
        last_err = ""
        compiled = False
        for cmd in attempts:
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=_COMPILE_TIMEOUT_S,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                last_err = str(exc)
                tmp_out.unlink(missing_ok=True)
                continue
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                os.replace(tmp_out, final_out)
                compiled = True
                break
            last_err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            tmp_out.unlink(missing_ok=True)

        if not compiled:
            msg = f"DemoticBuildHook: failed to compile {src.name} with {compiler_cmd!r}: {last_err[:400]}"
            shutil.rmtree(staging, ignore_errors=True)
            self._staging_dir = None
            if require_native:
                raise RuntimeError(f"DEMOTIC_REQUIRE_NATIVE=1: {msg}")
            print(
                f"WARNING: {msg} (falling back to pure-Python wheel with runtime JIT).",
                file=sys.stderr,
            )
            return

        # ctypes shared library does NOT depend on CPython C-API -> py3-none-<platform>
        build_data["pure_python"] = False
        build_data["infer_tag"] = False
        build_data["tag"] = f"py3-none-{_wheel_platform_tag()}"
        build_data.setdefault("force_include", {})[str(final_out)] = f"demotic/native/{lib_name}"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        if self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)
            self._staging_dir = None
