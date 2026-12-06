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

from demotic._version import __version__ as _DEMOTIC_VERSION

if TYPE_CHECKING:
    from demotic.core.pose import Pose

_GIT_CACHE: dict[str, Any] | None = None


def _package_version(name: str, fallback: str = "unknown") -> str:
    if name == "demotic":
        return _DEMOTIC_VERSION
    try:
        return version(name)
    except PackageNotFoundError:
        return fallback


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_demotic_source_checkout(root: Path) -> bool:
    """Return True ONLY if ``root`` is an actual Demotic git checkout (never an enclosing user repo!)."""
    if not (root / ".git").exists():
        return False
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return False
    try:
        head = pyproject.read_text(encoding="utf-8", errors="ignore")[:2048]
    except OSError:
        return False
    return 'name = "demotic"' in head or "name = 'demotic'" in head


def get_git_state(*, refresh: bool = False) -> dict[str, Any]:
    """Query Demotic's own git commit, branch, and dirty file list (cached per process unless ``refresh=True``).

    Returns clean ``None`` fields when Demotic is installed from a wheel inside a user's virtual
    environment (preventing accidental leakage of the user's enclosing git repo or private filenames).
    On git status failure or timeout inside a real Demotic checkout, fails closed (``dirty=True``).
    """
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
        "untracked_files": (),
        "is_source_checkout": False,
        "git_status_ok": True,
    }
    if not _is_demotic_source_checkout(root):
        _GIT_CACHE = dict(state)
        return state

    state["is_source_checkout"] = True
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5.0,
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
            timeout=5.0,
            check=False,
        )
        if branch.returncode == 0:
            state["branch"] = branch.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if status.returncode == 0:
            raw_lines = [ln.rstrip() for ln in status.stdout.splitlines() if ln.strip()]
            tracked_dirty = [ln.strip() for ln in raw_lines if not ln.startswith("??")]
            untracked = [ln[3:].strip() for ln in raw_lines if ln.startswith("??")]
            # Untracked files inside src/demotic/ contaminate imports & count as dirty!
            src_untracked = [u for u in untracked if u.startswith("src/demotic/")]
            state["dirty"] = (len(tracked_dirty) > 0) or (len(src_untracked) > 0)
            state["dirty_files"] = tuple((tracked_dirty + [f"?? {u}" for u in src_untracked])[:50])
            state["untracked_files"] = tuple(untracked[:50])
        else:
            # Fail closed on non-zero git status exit
            state["dirty"] = True
            state["git_status_ok"] = False
            state["dirty_files"] = ("<git status failed>",)
    except (OSError, subprocess.SubprocessError):
        # Fail closed on git timeout/error: NEVER stamp an unknown tree as clean!
        state["dirty"] = True
        state["git_status_ok"] = False
        state["dirty_files"] = ("<git status timeout_or_error>",)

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
    is_source_checkout: bool = False
    git_untracked_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "demotic_version": self.demotic_version,
            "git_commit": self.git_commit,
            "git_short_commit": self.git_short_commit,
            "git_branch": self.git_branch,
            "git_dirty": self.git_dirty,
            "git_dirty_files": list(self.git_dirty_files),
            "git_untracked_files": list(self.git_untracked_files),
            "is_source_checkout": self.is_source_checkout,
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
    include_hostname: bool = False,
) -> ProvenanceStamp:
    """Capture a ``ProvenanceStamp`` for the current Demotic environment and inputs.

    When ``strict_clean_git=True``, ALWAYS forces a live git refresh (never trusting a stale
    process cache!) and raises ``RuntimeError`` if tracked files in the Demotic repository
    have uncommitted modifications or if ``git status`` fails/times out. Hostname is redacted
    by default (``include_hostname=False``) to avoid leaking internal infrastructure names.
    """
    git = get_git_state(refresh=bool(refresh_git or strict_clean_git))
    if strict_clean_git and (git["dirty"] or not git.get("git_status_ok", True)):
        files = ", ".join(git["dirty_files"][:10])
        raise RuntimeError(
            "Refusing to run with strict_clean_git=True on a dirty or unverifiable Demotic working tree. "
            f"Uncommitted tracked modifications / status errors: {files}. Commit or stash before running."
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
        demotic_version=_package_version("demotic", fallback=_DEMOTIC_VERSION),
        git_commit=git["commit"],
        git_short_commit=git["short_commit"],
        git_branch=git["branch"],
        git_dirty=bool(git["dirty"]),
        git_dirty_files=tuple(git["dirty_files"]),
        is_source_checkout=bool(git.get("is_source_checkout", False)),
        git_untracked_files=tuple(git.get("untracked_files", ())),
        timestamp_utc=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        torch_version=torch_ver,
        tmol_version=_package_version("tmol", fallback="unknown"),
        device=resolved_dev,
        hostname=socket.gethostname() if include_hostname else "",
        input_sha256=digest,
        parameters=dict(parameters) if parameters else {},
    )
