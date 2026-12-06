"""Deterministic, security-hardened compiler and ctypes bindings for Demotic's C++17+OpenMP geometry engine."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_MAX_ATOM_RADIUS = 100.0
_MAX_PROBE_RADIUS = 50.0
_MAX_DOT_DENSITY = 500.0
_MAX_SEPARATION_CUTOFF = 25.0
_MAX_N_PROBES = 1024
_MAX_SPHERE_PTS = 100_000
_COMPILE_TIMEOUT_S = 120.0


class _ScResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("sc", ctypes.c_double),
        ("sc_ab", ctypes.c_double),
        ("sc_ba", ctypes.c_double),
        ("median_distance", ctypes.c_double),
        ("mean_distance", ctypes.c_double),
        ("trimmed_area", ctypes.c_double),
        ("n_dots_a", ctypes.c_int64),
        ("n_dots_b", ctypes.c_int64),
        ("n_trimmed_a", ctypes.c_int64),
        ("n_trimmed_b", ctypes.c_int64),
    ]


class _ClashResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("n_clashes", ctypes.c_int64),
        ("clashscore", ctypes.c_double),
        ("max_overlap", ctypes.c_double),
    ]


@dataclass(frozen=True, slots=True)
class ShapeComplementarityResult:
    """Result of exact Connolly (1983) / Lawrence & Colman (1993) Sc calculation."""

    sc: float
    sc_ab: float
    sc_ba: float
    median_distance: float
    mean_distance: float
    trimmed_area: float
    n_dots_a: int
    n_dots_b: int
    n_trimmed_a: int
    n_trimmed_b: int


@dataclass(frozen=True, slots=True)
class ClashScoreResult:
    """Result of MolProbity-style all-atom clashscore evaluation."""

    n_clashes: int
    clashscore: float
    max_overlap: float
    clashing_pairs: list[tuple[int, int, float]]


_LIB_CACHE: ctypes.CDLL | None = None


def _source_path() -> Path:
    return Path(__file__).with_name("_demotic_geom.cpp")


def _verify_safe_cache_path(path: Path, *, expect_dir: bool) -> None:
    """Reject symlinks, foreign owners, and group/world-writable cache entries before dlopen."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink in native JIT cache: {path}")
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Expected directory in native JIT cache: {path}")
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Expected regular shared object in native JIT cache: {path}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(
            f"Refusing native JIT cache entry {path} owned by uid={st.st_uid} (current uid={os.getuid()})."
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable native JIT cache entry {path} (mode={oct(stat.S_IMODE(st.st_mode))}); "
            "chmod 0700 (dir) / 0600 (file) required."
        )


def _verify_safe_bundled_path(path: Path) -> None:
    """Reject symlinks, foreign non-root owners, and group/world-writable bundled wheel binaries."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Refusing non-regular or symlink bundled native library: {path}")
    if hasattr(os, "getuid") and st.st_uid not in (os.getuid(), 0):
        raise PermissionError(
            f"Refusing bundled native library {path} owned by uid={st.st_uid} "
            f"(expected current uid={os.getuid()} or root)."
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable bundled native library {path} "
            f"(mode={oct(stat.S_IMODE(st.st_mode))})."
        )


def _cache_dir() -> Path:
    env_dir = os.environ.get("DEMOTIC_CACHE_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cache" / "demotic"
    if base.exists() or base.is_symlink():
        st = os.lstat(base)
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Refusing symlink as DEMOTIC_CACHE_DIR: {base}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Refusing DEMOTIC_CACHE_DIR {base} owned by uid={st.st_uid} (current uid={os.getuid()})."
            )
        if (st.st_mode & 0o022) != 0:
            if env_dir:
                raise PermissionError(
                    f"Refusing group/world-writable custom DEMOTIC_CACHE_DIR {base} "
                    f"(mode={oct(stat.S_IMODE(st.st_mode))}); chmod 0700 or choose a private directory."
                )
            # Only tighten Demotic's own default ~/.cache/demotic dir
            os.chmod(base, 0o700)
    else:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(base, 0o700)
    _verify_safe_cache_path(base, expect_dir=True)
    return base


def _compiler_fingerprint(compiler_cmd: list[str]) -> str:
    """Hash resolved compiler path, extra flags, and compiler version output to prevent stale cache reuse."""
    ver_line = ""
    try:
        proc = subprocess.run(
            [compiler_cmd[0], "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        ver_line = (
            (proc.stdout or proc.stderr or "").splitlines()[0]
            if (proc.stdout or proc.stderr)
            else ""
        )
    except (OSError, subprocess.SubprocessError):
        ver_line = ""
    resolved_exe = (
        str(Path(compiler_cmd[0]).resolve()) if Path(compiler_cmd[0]).exists() else compiler_cmd[0]
    )
    payload = "\0".join([resolved_exe, *compiler_cmd[1:], ver_line])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _resolve_compiler_cmd() -> tuple[list[str], str]:
    raw = os.environ.get("CXX")
    if raw:
        parts = shlex.split(raw)
        if not parts:
            raise RuntimeError("CXX environment variable is empty.")
        exe = shutil.which(parts[0]) or parts[0]
        cmd = [exe, *parts[1:]]
        tag = f"{Path(parts[0]).name}_{_compiler_fingerprint(cmd)}"
        return cmd, tag
    found = shutil.which("g++") or shutil.which("clang++")
    if not found:
        raise RuntimeError(
            "No C++17 compiler (g++ or clang++) found to compile Demotic native geometry engine."
        )
    cmd = [found]
    return cmd, f"{Path(found).name}_{_compiler_fingerprint(cmd)}"


def _cache_lib_name(src_digest: str, compiler_tag: str, omp_tag: str) -> str:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    arch = platform.machine().lower() or "unknown"
    plat = sys.platform.lower()
    safe_cc = "".join(c if (c.isalnum() or c in "_-") else "_" for c in compiler_tag)
    return f"libdemotic_geom_{plat}_{arch}_{safe_cc}_{omp_tag}_{src_digest}{ext}"


def _bundled_lib_candidates(src_digest: str) -> list[Path]:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    arch = platform.machine().lower() or "unknown"
    plat = sys.platform.lower()
    here = Path(__file__).parent
    return [
        here / f"libdemotic_geom_{plat}_{arch}_{src_digest}{ext}",
        here / f"libdemotic_geom_{src_digest}{ext}",
    ]


def _compile_library(*, skip_bundled: bool = False) -> Path:
    src = _source_path()
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    ext = ".dylib" if sys.platform == "darwin" else ".so"

    # 1. Prefer pre-compiled binary shipped inside a built Demotic wheel (zero compiler needed at runtime)
    if not skip_bundled:
        for bundled_lib in _bundled_lib_candidates(digest):
            if bundled_lib.exists() or bundled_lib.is_symlink():
                _verify_safe_bundled_path(bundled_lib)
                return bundled_lib

    compiler_cmd, compiler_tag = _resolve_compiler_cmd()
    use_omp = sys.platform != "darwin"
    omp_tag = "omp" if use_omp else "noomp"
    lib_name = _cache_lib_name(digest, compiler_tag, omp_tag)

    # 2. Reuse or atomically JIT-compile into hardened 0700 user cache directory
    cdir = _cache_dir()
    out_lib = cdir / lib_name
    if out_lib.exists() or out_lib.is_symlink():
        _verify_safe_cache_path(out_lib, expect_dir=False)
        return out_lib

    fd, tmp_name = tempfile.mkstemp(suffix=ext, dir=str(cdir))
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        *compiler_cmd,
        "-O3",
        "-std=c++17",
        *(["-fopenmp"] if use_omp else []),
        "-shared",
        "-fPIC",
        str(src),
        "-o",
        str(tmp_path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_COMPILE_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Native geometry compilation timed out after {_COMPILE_TIMEOUT_S:.0f}s: {' '.join(cmd)}"
        ) from exc

    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile native geometry engine:\n"
            f"cmd: {' '.join(cmd)}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    os.chmod(tmp_path, 0o700)
    os.replace(tmp_path, out_lib)
    _verify_safe_cache_path(out_lib, expect_dir=False)
    return out_lib


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    dbl_p = ctypes.POINTER(ctypes.c_double)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.demotic_compute_sc.argtypes = [
        ctypes.c_int,
        dbl_p,
        dbl_p,
        i32_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.demotic_compute_sc.restype = _ScResultC

    lib.demotic_multiprobe_sasa_fraction.argtypes = [
        ctypes.c_int,
        dbl_p,
        dbl_p,
        ctypes.c_int,
        dbl_p,
        ctypes.c_int,
        dbl_p,
    ]
    lib.demotic_multiprobe_sasa_fraction.restype = ctypes.c_int

    lib.demotic_compute_clashscore.argtypes = [
        ctypes.c_int,
        dbl_p,
        dbl_p,
        u8_p,
        u8_p,
        i32_p,
        ctypes.c_int64,
        i32_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        i32_p,
        i32_p,
        dbl_p,
    ]
    lib.demotic_compute_clashscore.restype = _ClashResultC

    lib.demotic_compute_sc_batch.argtypes = [
        ctypes.c_int,
        i64_p,
        dbl_p,
        dbl_p,
        i32_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_ScResultC),
    ]
    lib.demotic_compute_sc_batch.restype = ctypes.c_int

    lib.demotic_multiprobe_sasa_fraction_batch.argtypes = [
        ctypes.c_int,
        i64_p,
        dbl_p,
        dbl_p,
        ctypes.c_int,
        dbl_p,
        ctypes.c_int,
        dbl_p,
    ]
    lib.demotic_multiprobe_sasa_fraction_batch.restype = ctypes.c_int
    return lib


def _load_library() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = _compile_library(skip_bundled=False)
    try:
        lib = _configure_library(ctypes.CDLL(str(lib_path)))
    except OSError:
        # Bundled wheel .so may fail to load on an older GLIBC/libgomp host -> fall back cleanly to JIT
        jit_path = _compile_library(skip_bundled=True)
        lib = _configure_library(ctypes.CDLL(str(jit_path)))

    _LIB_CACHE = lib
    return lib


def _check_finite_scalar(
    name: str, val: float, *, low: float, high: float | None = None, strict_low: bool = False
) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if (fv <= low) if strict_low else (fv < low):
        op = ">" if strict_low else ">="
        raise ValueError(f"{name} must be {op} {low}, got {fv}.")
    if high is not None and fv > high:
        raise ValueError(f"{name} must be <= {high}, got {fv}.")
    return fv


def _validate_coords_and_radii(
    coords: np.ndarray, radii: np.ndarray, *, prefix: str = ""
) -> tuple[np.ndarray, np.ndarray]:
    c = np.ascontiguousarray(coords, dtype=np.float64)
    r = np.ascontiguousarray(radii, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError(f"{prefix}coords must have shape (N, 3), got {c.shape}.")
    if r.ndim != 1 or r.shape != (len(c),):
        raise ValueError(f"{prefix}radii must have shape ({len(c)},), got {r.shape}.")
    if c.size > 0 and not np.all(np.isfinite(c)):
        raise ValueError(f"{prefix}coords must contain only finite numbers (found NaN or Inf).")
    if r.size > 0:
        if not np.all(np.isfinite(r)):
            raise ValueError(f"{prefix}radii must contain only finite numbers (found NaN or Inf).")
        if float(np.min(r)) <= 0.0 or float(np.max(r)) > _MAX_ATOM_RADIUS:
            raise ValueError(
                f"{prefix}radii must lie in (0, {_MAX_ATOM_RADIUS}], got [{float(np.min(r))}, {float(np.max(r))}]."
            )
    return c, r


def _check_native_status(status: int, kernel_name: str) -> None:
    if status == 0:
        return
    if status == -2:
        raise MemoryError(f"{kernel_name}: native C++ allocation failed (out of memory).")
    raise ValueError(f"{kernel_name}: native C++ kernel rejected invalid inputs (status={status}).")


def _sc_c_to_python(res: _ScResultC) -> ShapeComplementarityResult:
    if res.status < 0:
        _check_native_status(res.status, "compute_connolly_sc")
    if res.status == 1:
        raise ValueError("Both interacting partners must contain at least one atom.")
    if res.status == 2:
        raise ValueError(
            "Coincident atoms detected within the same partner (distance <= 0.01 A). "
            "Ensure alternate conformations (altlocs) are deduplicated."
        )
    if res.status == 3:
        return ShapeComplementarityResult(
            sc=0.0,
            sc_ab=0.0,
            sc_ba=0.0,
            median_distance=float("inf"),
            mean_distance=float("inf"),
            trimmed_area=0.0,
            n_dots_a=int(res.n_dots_a),
            n_dots_b=int(res.n_dots_b),
            n_trimmed_a=int(res.n_trimmed_a),
            n_trimmed_b=int(res.n_trimmed_b),
        )
    return ShapeComplementarityResult(
        sc=float(res.sc),
        sc_ab=float(res.sc_ab),
        sc_ba=float(res.sc_ba),
        median_distance=float(res.median_distance),
        mean_distance=float(res.mean_distance),
        trimmed_area=float(res.trimmed_area),
        n_dots_a=int(res.n_dots_a),
        n_dots_b=int(res.n_dots_b),
        n_trimmed_a=int(res.n_trimmed_a),
        n_trimmed_b=int(res.n_trimmed_b),
    )


def _validate_mol_ids(mol_ids: np.ndarray, n_atoms: int, *, prefix: str = "") -> np.ndarray:
    """Strictly validate ``mol_ids`` as 1D integer array containing only ``0`` or ``1``."""
    raw = np.asarray(mol_ids)
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"{prefix}mol_ids must be an integer array with values in {{0, 1}}, got dtype={raw.dtype}."
        )
    m = np.ascontiguousarray(raw, dtype=np.int32)
    if m.ndim != 1 or m.shape != (n_atoms,):
        raise ValueError(f"{prefix}mol_ids must have shape ({n_atoms},), got {m.shape}.")
    if m.size > 0 and not bool(np.all((m == 0) | (m == 1))):
        bad = np.unique(m[(m != 0) & (m != 1)])[:5].tolist()
        raise ValueError(f"{prefix}mol_ids must contain only 0 or 1, found invalid values: {bad}.")
    return m


def _canonicalize_csr_sorted(ptr: np.ndarray, idx: np.ndarray, n_atoms: int) -> np.ndarray:
    """Ensure every CSR row of ``excl_indices`` is sorted ascending for ``std::binary_search``."""
    if idx.size <= 1 or n_atoms == 0:
        return idx
    # Fast check: check whether any row has an inversion
    needs_sort = False
    for i in range(n_atoms):
        a = int(ptr[i])
        b = int(ptr[i + 1])
        if b - a > 1:
            row = idx[a:b]
            if bool(np.any(row[1:] < row[:-1])):
                needs_sort = True
                break
    if not needs_sort:
        return idx
    sorted_idx = idx.copy()
    for i in range(n_atoms):
        a = int(ptr[i])
        b = int(ptr[i + 1])
        if b - a > 1:
            sorted_idx[a:b].sort()
    return sorted_idx


def compute_connolly_sc(
    coords: np.ndarray,
    radii: np.ndarray,
    mol_ids: np.ndarray,
    *,
    probe_radius: float = 1.7,
    dot_density: float = 15.0,
    peripheral_band: float = 1.5,
    separation_cutoff: float = 8.0,
    gaussian_w: float = 0.5,
) -> ShapeComplementarityResult:
    """Compute exact Lawrence & Colman (1993) Connolly Shape Complementarity (Sc)."""
    c, r = _validate_coords_and_radii(coords, radii)
    m = _validate_mol_ids(mol_ids, len(c))

    rp = _check_finite_scalar(
        "probe_radius", probe_radius, low=0.0, high=_MAX_PROBE_RADIUS, strict_low=True
    )
    dd = _check_finite_scalar(
        "dot_density", dot_density, low=0.0, high=_MAX_DOT_DENSITY, strict_low=True
    )
    pb = _check_finite_scalar("peripheral_band", peripheral_band, low=0.0, high=100.0)
    sc_cut = _check_finite_scalar(
        "separation_cutoff",
        separation_cutoff,
        low=0.0,
        high=_MAX_SEPARATION_CUTOFF,
        strict_low=True,
    )
    gw = _check_finite_scalar("gaussian_w", gaussian_w, low=0.0)

    lib = _load_library()
    res = lib.demotic_compute_sc(
        len(c),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rp,
        dd,
        pb,
        sc_cut,
        gw,
    )
    return _sc_c_to_python(res)


def compute_multiprobe_sasa_fractions(
    coords: np.ndarray,
    radii: np.ndarray,
    probe_radii: np.ndarray,
    *,
    n_sphere_pts: int = 162,
) -> np.ndarray:
    """Compute per-atom accessible surface fraction across multiple probe radii.

    Returns array of shape ``(n_atoms, len(probe_radii))`` with values in ``[0, 1]``.
    """
    c, r = _validate_coords_and_radii(coords, radii)
    p = np.ascontiguousarray(probe_radii, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"probe_radii must be 1D, got shape {p.shape}.")
    if p.size > _MAX_N_PROBES:
        raise ValueError(f"len(probe_radii)={p.size} exceeds safety cap of {_MAX_N_PROBES} probes.")
    if p.size > 0:
        if not np.all(np.isfinite(p)):
            raise ValueError("probe_radii must contain only finite numbers.")
        if float(np.min(p)) < 0.0 or float(np.max(p)) > _MAX_PROBE_RADIUS:
            raise ValueError(f"probe_radii must lie in [0, {_MAX_PROBE_RADIUS}].")
    if isinstance(n_sphere_pts, bool) or not isinstance(n_sphere_pts, (int, np.integer)):
        raise ValueError(f"n_sphere_pts must be an integer, got {n_sphere_pts!r}.")
    n_pts = int(n_sphere_pts)
    if not (1 <= n_pts <= _MAX_SPHERE_PTS):
        raise ValueError(f"n_sphere_pts must lie in [1, {_MAX_SPHERE_PTS}], got {n_pts}.")

    n = len(c)
    out = np.zeros((n, len(p)), dtype=np.float64)
    if n == 0 or len(p) == 0:
        return out

    lib = _load_library()
    status = int(
        lib.demotic_multiprobe_sasa_fraction(
            n,
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(p),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_pts,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    _check_native_status(status, "compute_multiprobe_sasa_fractions")
    return out


def compute_native_clashscore(
    coords: np.ndarray,
    vdw_radii: np.ndarray,
    is_polar_h: np.ndarray,
    is_acceptor: np.ndarray,
    excl_indptr: np.ndarray,
    excl_indices: np.ndarray,
    *,
    clash_cutoff: float = 0.40,
    hbond_allowance: float = 0.60,
    max_report_pairs: int = 500,
) -> ClashScoreResult:
    """Run C++17+OpenMP MolProbity-style clashscore calculation with strict bounds validation."""
    c, r = _validate_coords_and_radii(coords, vdw_radii)
    n = len(c)
    ph = np.ascontiguousarray(is_polar_h, dtype=np.uint8)
    acc = np.ascontiguousarray(is_acceptor, dtype=np.uint8)
    ptr = np.ascontiguousarray(excl_indptr, dtype=np.int32)
    idx = np.ascontiguousarray(excl_indices, dtype=np.int32)

    if ph.ndim != 1 or ph.shape != (n,):
        raise ValueError(f"is_polar_h must have shape ({n},), got {ph.shape}.")
    if acc.ndim != 1 or acc.shape != (n,):
        raise ValueError(f"is_acceptor must have shape ({n},), got {acc.shape}.")
    if ptr.ndim != 1 or ptr.shape != (n + 1,):
        raise ValueError(f"excl_indptr must have shape ({n + 1},), got {ptr.shape}.")
    if idx.ndim != 1:
        raise ValueError(f"excl_indices must be 1D, got shape {idx.shape}.")
    if int(ptr[0]) < 0 or (n > 0 and bool(np.any(ptr[1:] < ptr[:-1]))) or int(ptr[-1]) > len(idx):
        raise ValueError(
            f"Invalid CSR excl_indptr: must be non-negative, non-decreasing, and end <= len(excl_indices)={len(idx)}."
        )
    if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= n):
        raise ValueError(f"excl_indices entries must lie in [0, {n}).")
    idx = _canonicalize_csr_sorted(ptr, idx, n)

    cc = _check_finite_scalar("clash_cutoff", clash_cutoff, low=0.0)
    hba = _check_finite_scalar("hbond_allowance", hbond_allowance, low=0.0)
    if (
        isinstance(max_report_pairs, bool)
        or not isinstance(max_report_pairs, (int, np.integer))
        or int(max_report_pairs) < 0
    ):
        raise ValueError(
            f"max_report_pairs must be a non-negative integer, got {max_report_pairs!r}."
        )
    max_pairs = int(max_report_pairs)

    out_i = np.zeros(max(max_pairs, 1), dtype=np.int32)
    out_j = np.zeros(max(max_pairs, 1), dtype=np.int32)
    out_ov = np.zeros(max(max_pairs, 1), dtype=np.float64)

    lib = _load_library()
    res = lib.demotic_compute_clashscore(
        n,
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ph.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        acc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(idx),
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cc,
        hba,
        max_pairs,
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_j.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_ov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    _check_native_status(res.status, "compute_native_clashscore")

    n_pairs = min(int(res.n_clashes), max_pairs)
    pairs = [(int(out_i[k]), int(out_j[k]), float(out_ov[k])) for k in range(n_pairs)]
    return ClashScoreResult(
        n_clashes=int(res.n_clashes),
        clashscore=float(res.clashscore),
        max_overlap=float(res.max_overlap),
        clashing_pairs=pairs,
    )


def compute_connolly_sc_batch(
    coords_list: list[np.ndarray],
    radii_list: list[np.ndarray],
    mol_ids_list: list[np.ndarray],
    *,
    probe_radius: float = 1.7,
    dot_density: float = 15.0,
    peripheral_band: float = 1.5,
    separation_cutoff: float = 8.0,
    gaussian_w: float = 0.5,
) -> list[ShapeComplementarityResult]:
    """Compute exact Connolly Sc for a batch of complexes in one GIL-free OpenMP C++17 pass."""
    n_poses = len(coords_list)
    if n_poses == 0:
        return []
    if len(radii_list) != n_poses or len(mol_ids_list) != n_poses:
        raise ValueError("coords_list, radii_list, and mol_ids_list must have identical length.")

    rp = _check_finite_scalar(
        "probe_radius", probe_radius, low=0.0, high=_MAX_PROBE_RADIUS, strict_low=True
    )
    dd = _check_finite_scalar(
        "dot_density", dot_density, low=0.0, high=_MAX_DOT_DENSITY, strict_low=True
    )
    pb = _check_finite_scalar("peripheral_band", peripheral_band, low=0.0, high=100.0)
    sc_cut = _check_finite_scalar(
        "separation_cutoff",
        separation_cutoff,
        low=0.0,
        high=_MAX_SEPARATION_CUTOFF,
        strict_low=True,
    )
    gw = _check_finite_scalar("gaussian_w", gaussian_w, low=0.0)

    offsets = np.zeros(n_poses + 1, dtype=np.int64)
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    m_parts: list[np.ndarray] = []
    for i in range(n_poses):
        c, r = _validate_coords_and_radii(coords_list[i], radii_list[i], prefix=f"Item {i}: ")
        m = _validate_mol_ids(mol_ids_list[i], len(c), prefix=f"Item {i}: ")
        c_parts.append(c)
        r_parts.append(r)
        m_parts.append(m)
        offsets[i + 1] = offsets[i] + len(c)

    all_c = np.ascontiguousarray(np.concatenate(c_parts, axis=0), dtype=np.float64)
    all_r = np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float64)
    all_m = np.ascontiguousarray(np.concatenate(m_parts, axis=0), dtype=np.int32)

    out_arr = (_ScResultC * n_poses)()
    lib = _load_library()
    status = int(
        lib.demotic_compute_sc_batch(
            n_poses,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            all_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            all_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            all_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rp,
            dd,
            pb,
            sc_cut,
            gw,
            out_arr,
        )
    )
    _check_native_status(status, "compute_connolly_sc_batch")
    return [_sc_c_to_python(out_arr[i]) for i in range(n_poses)]


def compute_multiprobe_sasa_fractions_batch(
    coords_list: list[np.ndarray],
    radii_list: list[np.ndarray],
    probe_radii: np.ndarray,
    *,
    n_sphere_pts: int = 162,
) -> list[np.ndarray]:
    """Compute multi-probe SASA fractions for a batch of structures in one GIL-free OpenMP pass."""
    n_poses = len(coords_list)
    if n_poses == 0:
        return []
    if len(radii_list) != n_poses:
        raise ValueError("coords_list and radii_list must have identical length.")
    p = np.ascontiguousarray(probe_radii, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"probe_radii must be 1D, got shape {p.shape}.")
    if p.size > _MAX_N_PROBES:
        raise ValueError(f"len(probe_radii)={p.size} exceeds safety cap of {_MAX_N_PROBES} probes.")
    if p.size > 0:
        if not np.all(np.isfinite(p)):
            raise ValueError("probe_radii must contain only finite numbers.")
        if float(np.min(p)) < 0.0 or float(np.max(p)) > _MAX_PROBE_RADIUS:
            raise ValueError(f"probe_radii must lie in [0, {_MAX_PROBE_RADIUS}].")
    if isinstance(n_sphere_pts, bool) or not isinstance(n_sphere_pts, (int, np.integer)):
        raise ValueError(f"n_sphere_pts must be an integer, got {n_sphere_pts!r}.")
    n_pts = int(n_sphere_pts)
    if not (1 <= n_pts <= _MAX_SPHERE_PTS):
        raise ValueError(f"n_sphere_pts must lie in [1, {_MAX_SPHERE_PTS}], got {n_pts}.")

    offsets = np.zeros(n_poses + 1, dtype=np.int64)
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    for i in range(n_poses):
        c, r = _validate_coords_and_radii(coords_list[i], radii_list[i], prefix=f"Item {i}: ")
        c_parts.append(c)
        r_parts.append(r)
        offsets[i + 1] = offsets[i] + len(c)

    total_atoms = int(offsets[-1])
    out = np.zeros((total_atoms, len(p)), dtype=np.float64)
    if total_atoms > 0 and len(p) > 0:
        all_c = np.ascontiguousarray(np.concatenate(c_parts, axis=0), dtype=np.float64)
        all_r = np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float64)
        lib = _load_library()
        status = int(
            lib.demotic_multiprobe_sasa_fraction_batch(
                n_poses,
                offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                all_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                all_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(p),
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_pts,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        _check_native_status(status, "compute_multiprobe_sasa_fractions_batch")
    return [out[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(n_poses)]
