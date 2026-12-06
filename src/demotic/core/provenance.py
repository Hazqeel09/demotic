"""Cryptographic provenance stamping for reproducible Demotic scientific results.

Every report, certification, ensemble sweep, and checkpoint carries a lightweight
``ProvenanceStamp`` recording exact code commit, git dirty state + dirty files,
package/runtime versions, deterministic input SHA-256 fingerprint, and parameters —
so no scientific number is ever detached from the exact code and inputs that produced it.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from demotic.core.pose import Pose

_GIT_CACHE: dict[str, Any] | None = None


def _package_version(name: str, fallback: str = "unknown") -> str:
    if name == "demotic":
        mod = sys.modules.get("demotic")
        ver = getattr(mod, "__version__", None) if mod is not None else None
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
    try:
        return version(name)
    except PackageNotFoundError:
        return fallback


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def get_git_state(*, refresh: bool = False) -> dict[str, Any]:
    """Query git commit, branch, and dirty file list (cached per process unless ``refresh=True``)."""
    global _GIT_CACHE
    if _GIT_CACHE is not None and not refresh:
        return dict(_GIT_CACHE)

    root = _repo_root()
    state: dict[str, Any] = {
        "commit": None,
        "short_commit": None,
        "branch": None,
        "dirty": False,
        "dirty_files": (),
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if commit.returncode == 0:
            sha = commit.stdout.strip()
            state["commit"] = sha
            state["short_commit"] = sha[:10]
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if branch.returncode == 0:
            state["branch"] = branch.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if status.returncode == 0:
            dirty_lines = [ln.strip() for ln in status.stdout.splitlines() if ln.strip()]
            state["dirty"] = len(dirty_lines) > 0
            state["dirty_files"] = tuple(dirty_lines[:50])
    except (OSError, subprocess.SubprocessError):
        pass

    _GIT_CACHE = dict(state)
    return state


def hash_pose(pose: Pose) -> str:
    """Deterministic SHA-256 fingerprint over chains, residue identities, and coordinates (1e-3 A)."""
    h = hashlib.sha256()
    h.update("|".join(pose.chains).encode("utf-8"))
    h.update(b"\x00")
    res_sig = ",".join(f"{r.pdb_label}:{r.res_name}" for r in pose.residues)
    h.update(res_sig.encode("utf-8"))
    h.update(b"\x00")
    coords_np = pose.coords.detach().cpu().numpy().round(3).tobytes()
    h.update(coords_np)
    return h.hexdigest()[:16]


def hash_poses(poses: Sequence[Pose]) -> str:
    """Deterministic SHA-256 fingerprint over an ordered sequence of poses."""
    h = hashlib.sha256()
    for p in poses:
        h.update(hash_pose(p).encode("utf-8"))
        h.update(b";")
    return h.hexdigest()[:16]


def hash_file(path: str | Path, *, length: int | None = 16) -> str:
    """Deterministic SHA-256 fingerprint of a file on disk (pass ``length=None`` for full 64-hex SHA-256)."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return digest if length is None else digest[:length]


def hash_payload(obj: Any, *, length: int | None = 16) -> str:
    """Deterministic SHA-256 fingerprint of a JSON-serializable payload (pass ``length=None`` for full 64-hex SHA-256)."""
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return digest if length is None else digest[:length]


@dataclass(frozen=True)
class ProvenanceStamp:
    """Immutable cryptographic provenance stamp attached to Demotic reports and sweeps."""

    demotic_version: str
    git_commit: str | None
    git_short_commit: str | None
    git_branch: str | None
    git_dirty: bool
    git_dirty_files: tuple[str, ...]
    timestamp_utc: str
    python_version: str
    torch_version: str
    tmol_version: str
    device: str
    hostname: str
    input_sha256: str | None = None
    parameters: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "demotic_version": self.demotic_version,
            "git_commit": self.git_commit,
            "git_short_commit": self.git_short_commit,
            "git_branch": self.git_branch,
            "git_dirty": self.git_dirty,
            "git_dirty_files": list(self.git_dirty_files),
            "timestamp_utc": self.timestamp_utc,
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "tmol_version": self.tmol_version,
            "device": self.device,
            "hostname": self.hostname,
            "input_sha256": self.input_sha256,
            "parameters": dict(self.parameters),
        }

    def short_line(self) -> str:
        commit_str = self.git_short_commit or "no-git"
        dirty_str = " [DIRTY]" if self.git_dirty else ""
        inp_str = f" input={self.input_sha256}" if self.input_sha256 else ""
        return (
            f"demotic=={self.demotic_version} ({commit_str}{dirty_str}, "
            f"device={self.device}{inp_str}, {self.timestamp_utc})"
        )


def capture_provenance(
    *,
    pose: Pose | None = None,
    poses: Sequence[Pose] | None = None,
    input_sha256: str | None = None,
    parameters: Mapping[str, object] | None = None,
    device: str | None = None,
    refresh_git: bool = False,
    strict_clean_git: bool = False,
) -> ProvenanceStamp:
    """Capture a ``ProvenanceStamp`` for the current Demotic environment and inputs.

    When ``strict_clean_git=True``, raises ``RuntimeError`` if tracked files in the
    Demotic repository have uncommitted modifications (preventing silent mid-sweep drift).
    """
    git = get_git_state(refresh=refresh_git)
    if strict_clean_git and git["dirty"]:
        files = ", ".join(git["dirty_files"][:10])
        raise RuntimeError(
            "Refusing to run with strict_clean_git=True on a dirty Demotic working tree. "
            f"Uncommitted tracked modifications: {files}. Commit or stash before running."
        )

    digest = input_sha256
    resolved_dev = device
    if pose is not None:
        if digest is None:
            digest = hash_pose(pose)
        if resolved_dev is None:
            resolved_dev = str(pose.device)
    elif poses is not None and len(poses) > 0:
        if digest is None:
            digest = hash_poses(poses)
        if resolved_dev is None:
            resolved_dev = str(poses[0].device)

    _torch_mod = sys.modules.get("torch")
    if resolved_dev is None:
        if _torch_mod is not None:
            resolved_dev = "cuda" if _torch_mod.cuda.is_available() else "cpu"
        else:
            resolved_dev = "cpu"

    torch_ver = (
        str(_torch_mod.__version__)
        if _torch_mod is not None
        else _package_version("torch", fallback="unknown")
    )

    return ProvenanceStamp(
        demotic_version=_package_version("demotic", fallback="0.16.0"),
        git_commit=git["commit"],
        git_short_commit=git["short_commit"],
        git_branch=git["branch"],
        git_dirty=bool(git["dirty"]),
        git_dirty_files=tuple(git["dirty_files"]),
        timestamp_utc=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        torch_version=torch_ver,
        tmol_version=_package_version("tmol", fallback="unknown"),
        device=resolved_dev,
        hostname=socket.gethostname(),
        input_sha256=digest,
        parameters=dict(parameters) if parameters else {},
    )
