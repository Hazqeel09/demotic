"""Deterministic compiler and ctypes bindings for Demotic's C++17+OpenMP geometry engine."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


def _cache_dir() -> Path:
    env_dir = os.environ.get("DEMOTIC_CACHE_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".cache" / "demotic"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _compile_library() -> Path:
    src = _source_path()
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_name = f"libdemotic_geom_{digest}{ext}"
    # 1. Prefer pre-compiled binary shipped inside a built Demotic wheel (zero compiler needed at runtime)
    bundled_lib = Path(__file__).with_name(lib_name)
    if bundled_lib.is_file():
        return bundled_lib
    # 2. Reuse or atomically JIT-compile into user cache directory
    out_lib = _cache_dir() / lib_name
    if out_lib.is_file():
        return out_lib

    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError(
            "No C++17 compiler (g++ or clang++) found to compile Demotic native geometry engine."
        )

    # Atomic compile to temp file then rename (safe under concurrent pytest/worker processes)
    fd, tmp_name = tempfile.mkstemp(suffix=ext, dir=str(out_lib.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        str(src),
        "-o",
        str(tmp_path),
    ]
    if sys.platform != "darwin":
        cmd.insert(3, "-fopenmp")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile native geometry engine:\n"
            f"cmd: {' '.join(cmd)}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    os.replace(tmp_path, out_lib)
    return out_lib


def _load_library() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = _compile_library()
    lib = ctypes.CDLL(str(lib_path))

    dbl_p = ctypes.POINTER(ctypes.c_double)
    i32_p = ctypes.POINTER(ctypes.c_int32)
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
    lib.demotic_multiprobe_sasa_fraction.restype = None

    lib.demotic_compute_clashscore.argtypes = [
        ctypes.c_int,
        dbl_p,
        dbl_p,
        u8_p,
        u8_p,
        i32_p,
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
        i32_p,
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
    lib.demotic_compute_sc_batch.restype = None

    lib.demotic_multiprobe_sasa_fraction_batch.argtypes = [
        ctypes.c_int,
        i32_p,
        dbl_p,
        dbl_p,
        ctypes.c_int,
        dbl_p,
        ctypes.c_int,
        dbl_p,
    ]
    lib.demotic_multiprobe_sasa_fraction_batch.restype = None

    _LIB_CACHE = lib
    return lib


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
    c = np.ascontiguousarray(coords, dtype=np.float64)
    r = np.ascontiguousarray(radii, dtype=np.float64)
    m = np.ascontiguousarray(mol_ids, dtype=np.int32)

    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {c.shape}.")
    if r.shape != (len(c),) or m.shape != (len(c),):
        raise ValueError("radii and mol_ids must match len(coords).")

    lib = _load_library()
    res = lib.demotic_compute_sc(
        len(c),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        float(probe_radius),
        float(dot_density),
        float(peripheral_band),
        float(separation_cutoff),
        float(gaussian_w),
    )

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
    c = np.ascontiguousarray(coords, dtype=np.float64)
    r = np.ascontiguousarray(radii, dtype=np.float64)
    p = np.ascontiguousarray(probe_radii, dtype=np.float64)
    n = len(c)
    out = np.zeros((n, len(p)), dtype=np.float64)
    if n == 0 or len(p) == 0:
        return out

    lib = _load_library()
    lib.demotic_multiprobe_sasa_fraction(
        n,
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(p),
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_sphere_pts),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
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
    """Run C++17+OpenMP MolProbity-style clashscore calculation."""
    c = np.ascontiguousarray(coords, dtype=np.float64)
    r = np.ascontiguousarray(vdw_radii, dtype=np.float64)
    ph = np.ascontiguousarray(is_polar_h, dtype=np.uint8)
    acc = np.ascontiguousarray(is_acceptor, dtype=np.uint8)
    ptr = np.ascontiguousarray(excl_indptr, dtype=np.int32)
    idx = np.ascontiguousarray(excl_indices, dtype=np.int32)

    out_i = np.zeros(max_report_pairs, dtype=np.int32)
    out_j = np.zeros(max_report_pairs, dtype=np.int32)
    out_ov = np.zeros(max_report_pairs, dtype=np.float64)

    lib = _load_library()
    res = lib.demotic_compute_clashscore(
        len(c),
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ph.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        acc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        float(clash_cutoff),
        float(hbond_allowance),
        int(max_report_pairs),
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_j.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_ov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    n_pairs = min(int(res.n_clashes), max_report_pairs)
    pairs = [(int(out_i[k]), int(out_j[k]), float(out_ov[k])) for k in range(n_pairs)]
    return ClashScoreResult(
        n_clashes=int(res.n_clashes),
        clashscore=float(res.clashscore),
        max_overlap=float(res.max_overlap),
        clashing_pairs=pairs,
    )


def _sc_c_to_python(res: _ScResultC) -> ShapeComplementarityResult:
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

    offsets = np.zeros(n_poses + 1, dtype=np.int32)
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    m_parts: list[np.ndarray] = []
    for i in range(n_poses):
        c = np.ascontiguousarray(coords_list[i], dtype=np.float64)
        r = np.ascontiguousarray(radii_list[i], dtype=np.float64)
        m = np.ascontiguousarray(mol_ids_list[i], dtype=np.int32)
        if c.ndim != 2 or c.shape[1] != 3:
            raise ValueError(f"Item {i}: coords must have shape (N, 3), got {c.shape}.")
        if r.shape != (len(c),) or m.shape != (len(c),):
            raise ValueError(f"Item {i}: radii and mol_ids must match len(coords).")
        c_parts.append(c)
        r_parts.append(r)
        m_parts.append(m)
        offsets[i + 1] = offsets[i] + len(c)

    all_c = np.ascontiguousarray(np.concatenate(c_parts, axis=0), dtype=np.float64)
    all_r = np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float64)
    all_m = np.ascontiguousarray(np.concatenate(m_parts, axis=0), dtype=np.int32)

    out_arr = (_ScResultC * n_poses)()
    lib = _load_library()
    lib.demotic_compute_sc_batch(
        n_poses,
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        all_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        all_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        float(probe_radius),
        float(dot_density),
        float(peripheral_band),
        float(separation_cutoff),
        float(gaussian_w),
        out_arr,
    )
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
    p = np.ascontiguousarray(probe_radii, dtype=np.float64)
    offsets = np.zeros(n_poses + 1, dtype=np.int32)
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    for i in range(n_poses):
        c = np.ascontiguousarray(coords_list[i], dtype=np.float64)
        r = np.ascontiguousarray(radii_list[i], dtype=np.float64)
        c_parts.append(c)
        r_parts.append(r)
        offsets[i + 1] = offsets[i] + len(c)

    total_atoms = int(offsets[-1])
    out = np.zeros((total_atoms, len(p)), dtype=np.float64)
    if total_atoms > 0 and len(p) > 0:
        all_c = np.ascontiguousarray(np.concatenate(c_parts, axis=0), dtype=np.float64)
        all_r = np.ascontiguousarray(np.concatenate(r_parts, axis=0), dtype=np.float64)
        lib = _load_library()
        lib.demotic_multiprobe_sasa_fraction_batch(
            n_poses,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            all_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            all_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(p),
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_sphere_pts),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    return [out[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(n_poses)]
