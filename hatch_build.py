"""Hatchling custom build hook for Demotic wheels.

By default, ``uv build --wheel`` / ``pip wheel`` produces a universal, PyPI-valid
``py3-none-any`` wheel that ships ``demotic/native/_demotic_geom.cpp`` and compiles it
on first use via Demotic's security-hardened compiler-fingerprinted JIT cache.

To build a pre-compiled per-platform binary wheel (e.g. inside a ``manylinux_2_28_x86_64``
container with ``auditwheel repair``, or on macOS/Windows), set:

- ``DEMOTIC_BUILD_NATIVE_WHEEL=1``: pre-compile ``_demotic_geom.cpp`` into an isolated
  temporary staging directory (never dirtying the source tree) and bundle it under
  ``demotic/native/libdemotic_geom_{plat}_{arch}_{digest}{ext}`` with a CPython-ABI-neutral
  ``py3-none-<platform>`` tag (loaded via ``ctypes``). Fails loud if compilation fails.
- ``DEMOTIC_WHEEL_PLATFORM_TAG``: optional explicit platform tag override (for example
  ``manylinux_2_28_x86_64`` or ``macosx_14_0_arm64``).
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
    override = os.environ.get("DEMOTIC_WHEEL_PLATFORM_TAG", "").strip()
    if override:
        return override
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


class DemoticBuildHook(BuildHookInterface):
    """Build universal ``py3-none-any`` wheels by default, or opt-in native binary wheels."""

    PLUGIN_NAME = "custom"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._staging_dir: Path | None = None

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        build_native = os.environ.get("DEMOTIC_BUILD_NATIVE_WHEEL", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not build_native:
            # Universal PyPI-valid wheel: _demotic_geom.cpp is packaged and JIT-compiled on first use.
            build_data["pure_python"] = True
            build_data["infer_tag"] = False
            build_data["tag"] = "py3-none-any"
            return

        root = Path(self.root)
        src = root / "src" / "demotic" / "native" / "_demotic_geom.cpp"
        if not src.is_file():
            raise RuntimeError(f"DEMOTIC_BUILD_NATIVE_WHEEL=1 but missing C++ source: {src}")

        compiler_cmd = _resolve_compiler_cmd()
        if not compiler_cmd:
            raise RuntimeError(
                "DEMOTIC_BUILD_NATIVE_WHEEL=1: no C++17 compiler found (set CXX or install g++/clang++)."
            )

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
            raise RuntimeError(f"DEMOTIC_BUILD_NATIVE_WHEEL=1: {msg}")

        plat_tag = _wheel_platform_tag()
        if plat_tag.startswith("linux_"):
            print(
                f"WARNING: Built native wheel with bare platform tag '{plat_tag}'. "
                "PyPI rejects bare linux_* tags (PEP 513): run `auditwheel repair` or build in "
                "quay.io/pypa/manylinux_2_28_x86_64 with DEMOTIC_WHEEL_PLATFORM_TAG before uploading.",
                file=sys.stderr,
            )

        # ctypes shared library does NOT depend on CPython C-API -> py3-none-<platform>
        build_data["pure_python"] = False
        build_data["infer_tag"] = False
        build_data["tag"] = f"py3-none-{plat_tag}"
        build_data.setdefault("force_include", {})[str(final_out)] = f"demotic/native/{lib_name}"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        if self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)
            self._staging_dir = None
