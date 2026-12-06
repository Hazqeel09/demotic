"""Shared Layer-1 core utilities: interface/epitope parsing, atomic JSON I/O, Henderson-Hasselbalch chemistry & Wilson CI.

Centralizing these primitives in Layer 1 eliminates cross-module duplication and private imports
across Layers 2–7 while strictly preserving Demotic's acyclic layered DAG.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from demotic.core.pose import Pose

# ---------------------------------------------------------------------------
# Canonical Henderson-Hasselbalch sidechain & terminal pKa table (Pace et al. 2009 / Nozaki-Tanford)
# ---------------------------------------------------------------------------
CANONICAL_PKA_ACIDIC: dict[str, float] = {
    "D": 3.90,
    "ASP": 3.90,
    "E": 4.07,
    "GLU": 4.07,
    "C": 8.37,
    "CYS": 8.37,
    "Y": 10.46,
    "TYR": 10.46,
}

CANONICAL_PKA_BASIC: dict[str, float] = {
    "H": 6.04,
    "HIS": 6.04,
    "K": 10.54,
    "LYS": 10.54,
    "R": 12.48,
    "ARG": 12.48,
}

CANONICAL_PKA_NTERM: float = 8.00
CANONICAL_PKA_CTERM: float = 3.10


def residue_charge_at_ph(res_code: str, ph: float = 7.4) -> float:
    """Return exact Henderson-Hasselbalch net formal sidechain charge for a 1- or 3-letter residue at ``ph``."""
    code = str(res_code).strip().upper()
    if code in CANONICAL_PKA_BASIC:
        pka = CANONICAL_PKA_BASIC[code]
        return float(1.0 / (1.0 + 10.0 ** (float(ph) - pka)))
    if code in CANONICAL_PKA_ACIDIC:
        pka = CANONICAL_PKA_ACIDIC[code]
        return float(-1.0 / (1.0 + 10.0 ** (pka - float(ph))))
    return 0.0


# ---------------------------------------------------------------------------
# Interface & Epitope Parsing (fail-loud, mmCIF multi-char chain & ins-code aware)
# ---------------------------------------------------------------------------
def _split_partner_chains(side: str, present_chains: set[str]) -> tuple[str, ...]:
    s = side.strip()
    if not s:
        return ()
    if "," in s:
        raw = [tok.strip() for tok in s.split(",") if tok.strip()]
    elif s in present_chains:
        # Exact match for a single (potentially multi-char mmCIF) chain ID
        raw = [s]
    else:
        # PyRosetta-style concatenation e.g. "HL" -> ("H", "L")
        raw = [c for c in s if not c.isspace()]
    # Preserve order, deduplicate
    return tuple(dict.fromkeys(raw))


def parse_interface_spec(
    pose: Pose,
    interface: str | tuple[Sequence[str], Sequence[str]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse ``'A_B'``, ``'HL_A'``, ``'AA,BB_CC'``, or ``(['A'], ['B'])`` with strict fail-loud validation."""
    present = set(pose.chains)
    if isinstance(interface, str):
        if "_" not in interface:
            raise ValueError(
                f"Interface string {interface!r} must contain '_' separating partners "
                "(e.g. 'A_B', 'HL_A', or 'AA,BB_CC')."
            )
        left, right = interface.split("_", 1)
        pa = _split_partner_chains(left, present)
        pb = _split_partner_chains(right, present)
    else:
        if len(interface) != 2:
            raise ValueError(f"Interface tuple must have length 2; got length {len(interface)}.")
        pa = tuple(dict.fromkeys(str(c).strip() for c in interface[0] if str(c).strip()))
        pb = tuple(dict.fromkeys(str(c).strip() for c in interface[1] if str(c).strip()))

    if not pa or not pb:
        raise ValueError(f"Both interface partners must be non-empty; got {pa} vs {pb}.")
    overlap = set(pa) & set(pb)
    if overlap:
        raise ValueError(f"Interface partners must be disjoint; overlap: {sorted(overlap)}.")

    missing = (set(pa) | set(pb)) - present
    if missing:
        raise ValueError(
            f"Interface chain(s) {sorted(missing)} not found in Pose {pose.name!r} "
            f"(available: {pose.chains})."
        )
    return pa, pb


def _coords_to_f64_numpy(coords: object) -> np.ndarray:
    """Convert any array-like or CPU/CUDA PyTorch tensor to a float64 NumPy array without eager torch import."""
    detach = getattr(coords, "detach", None)
    cpu = getattr(coords, "cpu", None)
    if callable(detach) and callable(cpu):
        detached = detach()
        to_cpu = getattr(detached, "cpu", None)
        if callable(to_cpu):
            on_cpu = to_cpu()
            to_np = getattr(on_cpu, "numpy", None)
            if callable(to_np):
                return np.asarray(to_np(), dtype=np.float64)
    return np.asarray(coords, dtype=np.float64)


def canonical_se3_frame(coords: object) -> tuple[np.ndarray, np.ndarray]:
    """Compute a deterministic, right-handed SO(3) principal-axis frame ``(centroid [3], rot [3, 3])``.

    Applying ``(xyz - centroid) @ rot`` maps coordinates into an SE(3)-invariant frame preserving
    all pairwise distances and molecular chirality (``det(rot) = +1``). Passing a single shared
    frame computed on a bound complex to both complex and separated-partner SASA evaluations
    eliminates Lee-Richards Z-axis slicing mismatch between bound and unbound states.
    """
    c = _coords_to_f64_numpy(coords)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) == 0:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    centroid = np.mean(c, axis=0)
    x = c - centroid[None, :]
    if len(x) < 3:
        return centroid, np.eye(3, dtype=np.float64)
    cov = (x.T @ x) / float(len(x))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    rot = eigvecs[:, order].copy()
    proj = x @ rot
    for k in (0, 1):
        m3 = float(np.sum(proj[:, k] ** 3))
        if abs(m3) < 1e-12:
            idx = int(np.argmax(np.abs(proj[:, k])))
            m3 = float(proj[idx, k])
        if m3 < 0.0:
            rot[:, k] = -rot[:, k]
    if float(np.linalg.det(rot)) < 0.0:
        rot[:, 2] = -rot[:, 2]
    return centroid, rot


def canonicalize_se3_coords(
    coords: object,
    *,
    frame: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Map 3D coordinates ``(N, 3)`` into a deterministic, right-handed SO(3) principal-axis frame.

    When ``frame=(centroid, rot)`` from :func:`canonical_se3_frame` is supplied, transforms
    ``coords`` into that shared frame (guaranteeing identical Z-slicing planes across bound and
    unbound partner evaluations).
    """
    c = _coords_to_f64_numpy(coords)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) == 0:
        return c.copy()
    centroid, rot = canonical_se3_frame(c) if frame is None else frame
    return (c - np.asarray(centroid, dtype=np.float64)[None, :]) @ np.asarray(rot, dtype=np.float64)


def split_interface_chains(
    interface: str,
    pose: Pose | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse an interface string like ``'A_B'``, ``'AB_C'``, or ``'AA,BB_CC'`` with or without a Pose."""
    if pose is not None:
        return parse_interface_spec(pose, interface)
    if not isinstance(interface, str) or "_" not in interface:
        raise ValueError(
            f"Interface string {interface!r} must contain '_' separating partners "
            "(e.g. 'A_B', 'AB_C', or 'AA,BB_CC')."
        )
    left, right = interface.split("_", 1)
    pa = _split_partner_chains(left, set())
    pb = _split_partner_chains(right, set())
    if not pa or not pb:
        raise ValueError(f"Both interface partners must be non-empty; got {pa} vs {pb}.")
    overlap = set(pa) & set(pb)
    if overlap:
        raise ValueError(f"Interface partners must be disjoint; overlap: {sorted(overlap)}.")
    return pa, pb


_RES_NUM_INS_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")
_RANGE_RE = re.compile(r"^(-?\d+[A-Za-z]?)\s*-\s*(-?\d+[A-Za-z]?)$")


def _parse_res_token(token: str) -> tuple[int, str]:
    m = _RES_NUM_INS_RE.match(token.strip())
    if m is None:
        raise ValueError(
            f"Invalid residue identifier token {token!r}; expected e.g. '48', '-5', or '100A'."
        )
    return int(m.group(1)), m.group(2)


def parse_epitope_spec(
    pose: Pose,
    epitope: Sequence[str] | str,
    *,
    allow_missing: bool = False,
) -> np.ndarray:
    """Parse epitope residue specs (``'C:48'``, ``'C:45-52'``, ``'H:100A-100E'``, ``'H:-5-10'``) into a boolean mask.

    Supports single labels, insertion codes, negative residue numbers, and inclusive ranges ordered
    along the chain's residue sequence. Fails loud by default if any specifier matches zero residues.
    """
    specs = [epitope] if isinstance(epitope, str) else list(epitope)
    if not specs:
        raise ValueError("epitope specification must be non-empty.")

    residues = pose.residues
    mask = np.zeros(len(residues), dtype=bool)

    by_chain: dict[str, list[tuple[int, int, str]]] = {}
    label_to_idx: dict[str, int] = {}
    for r in residues:
        by_chain.setdefault(r.chain_id, []).append((r.index, r.res_id, r.ins_code))
        label_to_idx[r.pdb_label] = r.index

    unmatched: list[str] = []
    for raw in specs:
        tok = str(raw).strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(
                f"Epitope residue specifier {tok!r} must include chain prefix 'CHAIN:RES' "
                "(e.g. 'C:48' or 'C:45-52')."
            )
        ch, rest = tok.split(":", 1)
        ch = ch.strip()
        rest = rest.strip()
        if ch not in by_chain:
            unmatched.append(tok)
            continue

        # Direct exact label match first (handles negative single residue like 'H:-5' and 'H:100A')
        exact_key = f"{ch}:{rest}"
        if exact_key in label_to_idx:
            mask[label_to_idx[exact_key]] = True
            continue

        rm = _RANGE_RE.match(rest)
        if rm is not None:
            lo_num, lo_ins = _parse_res_token(rm.group(1))
            hi_num, hi_ins = _parse_res_token(rm.group(2))
            chain_res = by_chain[ch]

            # If exact start and end tokens exist in the chain, slice inclusively by sequence order
            # (handles insertion codes like 100A-100E cleanly).
            start_pos = next(
                (k for k, (_, rn, ic) in enumerate(chain_res) if rn == lo_num and ic == lo_ins),
                None,
            )
            end_pos = next(
                (k for k, (_, rn, ic) in enumerate(chain_res) if rn == hi_num and ic == hi_ins),
                None,
            )
            matched_any = False
            if start_pos is not None and end_pos is not None:
                a, b = (start_pos, end_pos) if start_pos <= end_pos else (end_pos, start_pos)
                for idx, _, _ in chain_res[a : b + 1]:
                    mask[idx] = True
                    matched_any = True
            else:
                lo_k, hi_k = ((lo_num, lo_ins), (hi_num, hi_ins))
                if lo_k > hi_k:
                    lo_k, hi_k = hi_k, lo_k
                for idx, rn, ic in chain_res:
                    if lo_k <= (rn, ic) <= hi_k:
                        mask[idx] = True
                        matched_any = True
            if not matched_any:
                unmatched.append(tok)
        else:
            unmatched.append(tok)

    if unmatched and not allow_missing:
        raise ValueError(
            f"Epitope residue specifier(s) not found in Pose {pose.name!r}: {unmatched} "
            f"(available chains: {pose.chains})."
        )
    return mask


# ---------------------------------------------------------------------------
# RFC 8259 Safe JSON Sanitization & Atomic fsync Persistence
# ---------------------------------------------------------------------------
def sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with ``None`` and convert NumPy/Path scalars."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json_value(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def _fsync_parent_dir(parent: Path) -> None:
    """Best-effort POSIX directory fsync so atomic os.replace survives power loss."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        dir_fd = os.open(str(parent), os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Crash-safe atomic binary file write via temporary sibling + ``fsync`` + ``os.replace`` + dir fsync."""
    import stat

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    preserved_mode: int | None = None
    if target.exists() and not target.is_symlink():
        with contextlib.suppress(OSError):
            preserved_mode = stat.S_IMODE(target.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if preserved_mode is not None:
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, preserved_mode)
        os.replace(tmp_path, target)
        _fsync_parent_dir(target.parent)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: str | Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Crash-safe atomic text file write via temporary sibling + ``fsync`` + ``os.replace`` + dir fsync."""
    return atomic_write_bytes(path, content.encode(encoding))


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Crash-safe atomic RFC-8259-compliant JSON write (``allow_nan=False``)."""
    clean = sanitize_json_value(payload)
    text = json.dumps(clean, indent=indent, allow_nan=False)
    return atomic_write_text(path, text)


# ---------------------------------------------------------------------------
# Exact Wilson 95% Binomial Confidence Interval
# ---------------------------------------------------------------------------
def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))
