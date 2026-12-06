"""Hatchling custom build hook for Demotic wheels.

Pre-compiles Demotic's C++17+OpenMP geometry engine (`_demotic_geom.cpp`) into the wheel when a
C++17 compiler is available (unless `DEMOTIC_SKIP_NATIVE_BUILD=1`), so end users installing from
pre-built wheels need zero runtime C++ compiler. If no compiler is available during build, the wheel
still builds cleanly and falls back to Demotic's atomic runtime JIT cache.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class DemoticBuildHook(BuildHookInterface):
    """Optionally pre-compile `_demotic_geom.cpp` into wheel artifacts."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel":
            return
        if os.environ.get("DEMOTIC_SKIP_NATIVE_BUILD", "").strip().lower() in {"1", "true", "yes"}:
            return

        root = Path(self.root)
        src = root / "src" / "demotic" / "native" / "_demotic_geom.cpp"
        if not src.is_file():
            return

        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            return

        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib_name = f"libdemotic_geom_{digest}{ext}"
        out_path = src.with_name(lib_name)

        if not out_path.is_file():
            cmd = [
                compiler,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(out_path),
            ]
            if sys.platform != "darwin":
                cmd.insert(3, "-fopenmp")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                out_path.unlink(missing_ok=True)
                return

        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        build_data.setdefault("force_include", {})[str(out_path)] = f"demotic/native/{lib_name}"
