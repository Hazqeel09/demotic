"""Resource-Governed Resumable Campaign Orchestrator (`demotic.pipeline.campaign`).

Eliminates the brittle per-project glue code (stage wiring, artifact manifests, JSONL checkpoints,
resume logic, and OOM worker ceilings) by composing Demotic's existing ``StagePipeline``,
``BatchRunner``, and pre-flight ``audit_design_spec`` under one declarative ``CampaignRunner``:

- **Live OS Memory & Concurrency Governance (`ResourceBudget`)**:
  - Caps worker concurrency (`max_workers`) and thread counts (`omp_threads`) to prevent CPU/RAM
    oversubscription.
  - Inspects live OS available RAM (`/proc/meminfo` `MemAvailable` on Linux) and process RSS
    (`resource.getrusage`) before every stage & batch dispatch — failing loud with actionable
    guidance BEFORE hitting OOM (e.g., 27/30 GB RAM)!
  - Optional CUDA per-process memory fraction cap + automatic `gc.collect()` &
    `torch.cuda.empty_cache()` between stages to prevent VRAM fragmentation.
- **Pre-Flight Spec Guard**: When `target_pose` + `required_epitope` / `forbidden_patches` are
  supplied, automatically runs `audit_design_spec` BEFORE Stage 0 and refuses to burn GPU compute
  on an unsatisfiable specification (unless `allow_unsatisfiable=True`).
- **Two Native Stage Modes**:
  - `mode="stage"`: Single stage executed & cached atomically via `StagePipeline` (SHA-256 input
    & output integrity verification + resume).
  - `mode="map"`: Per-item mapped sweep executed via `BatchRunner` (append-only `fsync`'d JSONL
    checkpointing, crash resume, per-item timeouts, and fault isolation).
"""

from __future__ import annotations

import contextlib
import gc
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, get_git_state, hash_payload
from demotic.core.utils import atomic_write_json
from demotic.pipeline.runner import BatchRunner, IsolationMode
from demotic.pipeline.stages import ImmutableStageError, StagePipeline
from demotic.planning.requirements import BehavioralRequirement
from demotic.planning.spec_audit import DesignSpecAuditReport, audit_design_spec
from demotic.types import DemoticError

StageMode = Literal["stage", "map", "command", "command_map"]


class ResourceLimitExceededError(DemoticError, RuntimeError):
    """Raised when live host RAM or configured ResourceBudget ceiling would be breached."""


class UnsatisfiableDesignSpecError(DemoticError, ValueError):
    """Raised when pre-flight audit_design_spec finds a physically impossible design specification."""


class ExternalStageError(DemoticError, RuntimeError):
    """Raised when an external subprocess stage fails or times out."""


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time host RAM, process RSS, and optional GPU memory telemetry."""

    process_rss_gb: float
    system_available_gb: float | None
    system_total_gb: float | None
    gpu_allocated_mb: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "process_rss_gb": round(self.process_rss_gb, 3),
            "system_available_gb": None
            if self.system_available_gb is None
            else round(self.system_available_gb, 3),
            "system_total_gb": None
            if self.system_total_gb is None
            else round(self.system_total_gb, 3),
            "gpu_allocated_mb": None
            if self.gpu_allocated_mb is None
            else round(self.gpu_allocated_mb, 2),
        }


def get_memory_snapshot() -> MemorySnapshot:
    """Query live process RSS (VmRSS on Linux, ru_maxrss fallback), host MemAvailable, and CUDA VRAM."""
    rss_gb: float | None = None
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        with contextlib.suppress(OSError, ValueError):
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_gb = float(parts[1]) / (1024.0**2)  # KiB -> GiB
                        break
    if rss_gb is None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_gb = (
            (float(ru) / (1024.0**3)) if sys.platform == "darwin" else (float(ru) / (1024.0**2))
        )

    avail_gb: float | None = None
    total_gb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with contextlib.suppress(OSError, ValueError):
            info: dict[str, float] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = float(parts[1]) / (1024.0**2)  # KiB -> GiB
            if "MemAvailable" in info:
                avail_gb = info["MemAvailable"]
            if "MemTotal" in info:
                total_gb = info["MemTotal"]

    gpu_mb: float | None = None
    if torch.cuda.is_available():
        with contextlib.suppress(RuntimeError):
            gpu_mb = float(torch.cuda.memory_allocated()) / (1024.0**2)

    return MemorySnapshot(
        process_rss_gb=rss_gb,
        system_available_gb=avail_gb,
        system_total_gb=total_gb,
        gpu_allocated_mb=gpu_mb,
    )


def _default_max_ram_gb() -> float:
    """Derive a finite default process RSS ceiling (80% of host RAM, >= 2.0 GiB, fallback 16.0 GiB)."""
    snap = get_memory_snapshot()
    if snap.system_total_gb is not None and snap.system_total_gb > 0.0:
        return round(max(2.0, 0.80 * float(snap.system_total_gb)), 2)
    return 16.0


@dataclass(frozen=True)
class ResourceBudget(DemoticReport):
    """Explicit compute, memory, GPU-slot, thread, and timeout ceilings for a campaign run."""

    max_workers: int = 2
    max_gpus: int = 1
    gpu_device_ids: tuple[str, ...] | None = None
    max_ram_gb: float | None = field(
        default_factory=_default_max_ram_gb
    )  # finite RSS ceiling (GiB)
    min_free_ram_gb: float = 1.5  # minimum host MemAvailable required before launching a stage
    device: str = "auto"
    max_gpu_mem_fraction: float | None = None
    omp_threads: int = 4
    item_timeout_s: float | None = None
    isolation: IsolationMode = "inprocess"
    enforce_subprocess_rlimit_as: bool = (
        False  # opt-in only: RLIMIT_AS can break CUDA virtual-address reservations
    )

    def __post_init__(self) -> None:
        import math

        if isinstance(self.max_workers, bool) or self.max_workers < 1:
            raise ValueError(f"max_workers must be an int >= 1, got {self.max_workers!r}.")
        if isinstance(self.max_gpus, bool) or self.max_gpus < 0:
            raise ValueError(f"max_gpus must be an int >= 0, got {self.max_gpus!r}.")
        if isinstance(self.omp_threads, bool) or self.omp_threads < 1:
            raise ValueError(f"omp_threads must be an int >= 1, got {self.omp_threads!r}.")
        if self.max_ram_gb is not None and (
            isinstance(self.max_ram_gb, bool)
            or not math.isfinite(self.max_ram_gb)
            or self.max_ram_gb <= 0.0
        ):
            raise ValueError(f"max_ram_gb must be finite and > 0, got {self.max_ram_gb!r}.")
        if (
            isinstance(self.min_free_ram_gb, bool)
            or not math.isfinite(self.min_free_ram_gb)
            or self.min_free_ram_gb < 0.0
        ):
            raise ValueError(
                f"min_free_ram_gb must be finite and >= 0, got {self.min_free_ram_gb!r}."
            )
        if self.item_timeout_s is not None and (
            isinstance(self.item_timeout_s, bool)
            or not math.isfinite(self.item_timeout_s)
            or self.item_timeout_s <= 0.0
        ):
            raise ValueError(f"item_timeout_s must be finite and > 0, got {self.item_timeout_s!r}.")
        if self.max_gpu_mem_fraction is not None and (
            isinstance(self.max_gpu_mem_fraction, bool)
            or not math.isfinite(self.max_gpu_mem_fraction)
            or not (0.05 <= self.max_gpu_mem_fraction <= 1.0)
        ):
            raise ValueError(
                f"max_gpu_mem_fraction must be finite in [0.05, 1.0], got {self.max_gpu_mem_fraction!r}."
            )

    def resolved_gpu_pool(self) -> tuple[str, ...]:
        """Return concrete GPU device IDs capped to ``max_gpus`` for subprocess slot leasing."""
        if self.max_gpus <= 0:
            return ()
        if self.gpu_device_ids is not None:
            return tuple(str(x).strip() for x in self.gpu_device_ids if str(x).strip())[
                : self.max_gpus
            ]
        env_devs = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if env_devs:
            parsed = [x.strip() for x in env_devs.split(",") if x.strip()]
            if parsed:
                return tuple(parsed[: self.max_gpus])
        return tuple(str(i) for i in range(self.max_gpus))

    def apply_runtime_limits(self) -> None:
        """Apply conservative thread limits and optional CUDA memory fraction cap."""
        n_t = str(int(self.omp_threads))
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "TORCH_NUM_THREADS",
        ):
            os.environ[var] = n_t
        with contextlib.suppress(RuntimeError):
            torch.set_num_threads(int(self.omp_threads))
        if self.max_gpu_mem_fraction is not None and torch.cuda.is_available():
            with contextlib.suppress(RuntimeError):
                torch.cuda.set_per_process_memory_fraction(float(self.max_gpu_mem_fraction))

    def check_memory_headroom(self, stage_name: str) -> MemorySnapshot:
        """Verify host RAM & process RSS ceilings before launching ``stage_name``."""
        snap = get_memory_snapshot()
        if self.max_ram_gb is not None and snap.process_rss_gb > float(self.max_ram_gb):
            raise ResourceLimitExceededError(
                f"Stage {stage_name!r} blocked: process RSS ({snap.process_rss_gb:.2f} GiB) exceeds "
                f"ResourceBudget.max_ram_gb ({self.max_ram_gb:.2f} GiB). Reduce max_workers or batch size."
            )
        if snap.system_available_gb is not None and snap.system_available_gb < float(
            self.min_free_ram_gb
        ):
            raise ResourceLimitExceededError(
                f"Stage {stage_name!r} blocked: host available RAM ({snap.system_available_gb:.2f} GiB) "
                f"is below ResourceBudget.min_free_ram_gb ({self.min_free_ram_gb:.2f} GiB). "
                "Free system memory or lower max_workers before resuming."
            )
        return snap


class _GPUSlotPool:
    """Deadlock-free atomic GPU device-ID pool enforcing ``ResourceBudget.max_gpus``."""

    def __init__(self, device_ids: Sequence[str]) -> None:
        self._cond = threading.Condition()
        self._available: deque[str] = deque(str(d) for d in device_ids)
        self._size = len(self._available)

    @contextlib.contextmanager
    def lease(self, n_slots: int) -> Generator[tuple[str, ...], None, None]:
        if n_slots <= 0:
            yield ()
            return
        if n_slots > self._size:
            raise ResourceLimitExceededError(
                f"External stage requested {n_slots} GPU slot(s), but ResourceBudget provides only {self._size}."
            )
        leased: list[str] = []
        with self._cond:
            # Atomic all-or-nothing wait eliminates multi-GPU partial-allocation deadlocks!
            while len(self._available) < n_slots:
                self._cond.wait()
            for _ in range(n_slots):
                leased.append(self._available.popleft())
        try:
            yield tuple(leased)
        finally:
            with self._cond:
                for did in leased:
                    self._available.append(did)
                self._cond.notify_all()


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate an external subprocess and its entire process group cleanly."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=2.0)


def _resolve_command_argv(
    cmd_spec: Sequence[str] | Callable[[Any, Path], Sequence[str]],
    item: Any,
    work_dir: Path,
) -> list[str]:
    if isinstance(cmd_spec, Sequence):
        return [str(x) for x in cmd_spec]
    return [str(x) for x in cmd_spec(item, work_dir)]


def _run_external_command(
    argv: Sequence[str],
    *,
    stage_name: str,
    item_key: str,
    logs_dir: Path,
    item_out_dir: Path,
    budget: ResourceBudget,
    gpu_pool: _GPUSlotPool,
    gpu_slots: int = 0,
    timeout_s: float | None = None,
    extra_env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    output_parser: Callable[[Path, Path, Path], Any] | None = None,
    allow_nonzero_exit: bool = False,
) -> dict[str, object]:
    """Execute an external CLI command with GPU-slot leasing, process-group cleanup & durable logs."""
    if isinstance(argv, (str, bytes)):
        raise TypeError(
            f"External stage {stage_name!r} ({item_key}) requires an argv Sequence[str] (not a raw string)."
        )
    cmd_list = [str(x) for x in argv]
    if not cmd_list:
        raise ValueError(f"External stage {stage_name!r} ({item_key}) received empty argv.")

    logs_dir.mkdir(parents=True, exist_ok=True)
    item_out_dir.mkdir(parents=True, exist_ok=True)
    safe_key = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in item_key)
    stdout_log = logs_dir / f"{stage_name}_{safe_key}.stdout.log"
    stderr_log = logs_dir / f"{stage_name}_{safe_key}.stderr.log"

    eff_timeout = (
        timeout_s
        if timeout_s is not None
        else (budget.item_timeout_s if budget.item_timeout_s is not None else 3600.0)
    )

    with gpu_pool.lease(gpu_slots) as leased_gpus:
        child_env = dict(os.environ)
        # Strip signing keys and common cloud/API/auth secret env vars so external third-party
        # subprocesses never inherit ambient credentials (callers may still pass explicit extra_env).
        _SECRET_EXACT = {
            "DEMOTIC_SIGNING_KEY",
            "DEMOTIC_SIGNING_PRIVATE_KEY",
            "DEMOTIC_ED25519_PRIVATE_KEY",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "GH_TOKEN",
            "GITHUB_TOKEN",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "WANDB_API_KEY",
        }
        _SECRET_SUBSTRINGS = (
            "_API_KEY",
            "_SECRET",
            "_TOKEN",
            "_PASSWORD",
            "_PRIVATE_KEY",
            "SIGNING_KEY",
        )
        for env_k in list(child_env.keys()):
            up = env_k.upper()
            if up in _SECRET_EXACT or any(sub in up for sub in _SECRET_SUBSTRINGS):
                child_env.pop(env_k, None)
        n_t = str(int(budget.omp_threads))
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "TORCH_NUM_THREADS",
        ):
            child_env[var] = n_t
        # Strictly isolate GPUs: CPU stages (gpu_slots == 0) NEVER inherit ambient GPUs!
        if gpu_slots > 0:
            child_env["CUDA_VISIBLE_DEVICES"] = ",".join(leased_gpus)
        else:
            child_env["CUDA_VISIBLE_DEVICES"] = ""
        if extra_env:
            for k, v in extra_env.items():
                child_env[str(k)] = str(v)

        preexec: Callable[[], None] | None = None
        if (
            budget.enforce_subprocess_rlimit_as
            and budget.max_ram_gb is not None
            and os.name == "posix"
        ):
            limit_bytes = max(64 * 1024 * 1024, int(float(budget.max_ram_gb) * (1024**3)))

            def _apply_child_rlimit(_lim: int = limit_bytes) -> None:
                import resource

                with contextlib.suppress(ValueError, OSError):
                    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                    eff = _lim if hard in (-1, resource.RLIM_INFINITY) else min(_lim, hard)
                    resource.setrlimit(resource.RLIMIT_AS, (eff, hard))

            preexec = _apply_child_rlimit

        t0 = time.perf_counter()
        with (
            stdout_log.open("w", encoding="utf-8") as f_out,
            stderr_log.open("w", encoding="utf-8") as f_err,
        ):
            proc = subprocess.Popen(
                cmd_list,
                stdout=f_out,
                stderr=f_err,
                env=child_env,
                cwd=str(cwd) if cwd is not None else None,
                start_new_session=True,
                preexec_fn=preexec,
            )
            try:
                rc = proc.wait(timeout=eff_timeout)
            except subprocess.TimeoutExpired as exc:
                _kill_process_group(proc)
                raise ExternalStageError(
                    f"External stage {stage_name!r} ({item_key}) timed out after {eff_timeout}s: "
                    f"argv={cmd_list!r} (logs: {stderr_log})"
                ) from exc
            except BaseException:
                _kill_process_group(proc)
                raise
        elapsed = time.perf_counter() - t0

    if rc != 0 and not allow_nonzero_exit:
        err_tail = ""
        with contextlib.suppress(OSError):
            err_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-400:]
        raise ExternalStageError(
            f"External stage {stage_name!r} ({item_key}) exited with code {rc}: "
            f"argv={cmd_list!r}. stderr tail: {err_tail!r}"
        )

    parsed: Any = None
    if output_parser is not None:
        parsed = output_parser(stdout_log, stderr_log, item_out_dir)

    return {
        "returncode": int(rc),
        "elapsed_s": round(elapsed, 4),
        "argv": cmd_list,
        "gpu_ids": list(leased_gpus),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "out_dir": str(item_out_dir),
        "parsed": parsed,
    }


@dataclass(frozen=True)
class CampaignStage:
    """Declarative Python or external-CLI stage inside a ``CampaignRunner`` workflow."""

    name: str
    fn: Callable[[Any], Any] | None = None
    mode: StageMode = "stage"
    params: Mapping[str, object] | None = None
    track_code_version: bool = False
    depends_on: str | None = None
    retry_failed: bool = False
    # External command orchestration fields (used when mode is 'command' or 'command_map')
    command: Sequence[str] | Callable[[Any, Path], Sequence[str]] | None = None
    gpu_slots: int = 0
    timeout_s: float | None = None
    env: Mapping[str, str] | None = None
    cwd: str | Path | None = None
    output_parser: Callable[[Path, Path, Path], Any] | None = None
    allow_nonzero_exit: bool = False


def CommandStage(
    name: str,
    command: Sequence[str] | Callable[[Any, Path], Sequence[str]],
    *,
    mapped: bool = False,
    gpu_slots: int = 0,
    timeout_s: float | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    output_parser: Callable[[Path, Path, Path], Any] | None = None,
    depends_on: str | None = None,
    params: Mapping[str, object] | None = None,
    retry_failed: bool = False,
    allow_nonzero_exit: bool = False,
) -> CampaignStage:
    """Ergonomic factory for an external subprocess stage (e.g. BoltzGen, Boltz-2, Protenix, ProteinMPNN)."""
    return CampaignStage(
        name=name,
        fn=None,
        mode="command_map" if mapped else "command",
        params=params,
        depends_on=depends_on,
        retry_failed=retry_failed,
        command=command,
        gpu_slots=int(gpu_slots),
        timeout_s=timeout_s,
        env=env,
        cwd=cwd,
        output_parser=output_parser,
        allow_nonzero_exit=allow_nonzero_exit,
    )


@dataclass(frozen=True)
class CampaignStageTelemetry:
    """Per-stage execution telemetry recorded in the campaign manifest."""

    name: str
    mode: StageMode
    from_cache: bool
    elapsed_s: float
    n_items: int
    n_succeeded: int
    n_failed: int
    memory_after: MemorySnapshot
    artifact_path: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mode": self.mode,
            "from_cache": self.from_cache,
            "elapsed_s": round(self.elapsed_s, 4),
            "n_items": self.n_items,
            "n_succeeded": self.n_succeeded,
            "n_failed": self.n_failed,
            "memory_after": self.memory_after.to_dict(),
            "artifact_path": self.artifact_path,
        }


@dataclass(frozen=True)
class CampaignRunReport(DemoticReport):
    """Complete auditable summary of a ``CampaignRunner`` execution."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"stage_outputs", "final_output"})

    campaign_name: str
    tag: str
    out_dir: str
    resumed: bool
    committed: bool
    total_elapsed_s: float
    budget: ResourceBudget
    spec_audit: DesignSpecAuditReport | None
    stages: tuple[CampaignStageTelemetry, ...]
    stage_outputs: dict[str, Any]
    final_output: Any
    manifest_path: str
    provenance: ProvenanceStamp | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Campaign Run (`{self.campaign_name}` / tag `{self.tag}`)",
            "",
            f"- **Output Dir:** `{self.out_dir}` | **Total Elapsed:** `{self.total_elapsed_s:.2f}s` "
            f"| **Committed:** `{self.committed}`",
            f"- **Budget:** `max_workers={self.budget.max_workers}`, `omp_threads={self.budget.omp_threads}`, "
            f"`min_free_ram_gb={self.budget.min_free_ram_gb}`",
        ]
        if self.spec_audit is not None:
            lines.append(
                f"- **Pre-Flight Spec Audit:** `{self.spec_audit.verdict}` "
                f"(satisfiable=`{self.spec_audit.satisfiable}`)"
            )
        lines.extend(
            [
                "",
                "| Stage | Mode | Cached | Items (OK/Fail) | Elapsed (s) | RSS (GiB) |",
                "| :--- | :--- | :---: | :---: | ---: | ---: |",
            ]
        )
        for s in self.stages:
            lines.append(
                f"| `{s.name}` | `{s.mode}` | `{s.from_cache}` | {s.n_succeeded}/{s.n_failed} "
                f"| {s.elapsed_s:.2f} | {s.memory_after.process_rss_gb:.2f} |"
            )
        return "\n".join(lines)


class CampaignRunner:
    """Resource-governed, resumable, provenance-stamped multi-stage campaign orchestrator.

    Composes ``StagePipeline`` (stage-level caching, SHA-256 output integrity, commit sealing),
    ``BatchRunner`` (per-item JSONL checkpoints, timeouts, fault isolation), and pre-flight
    ``audit_design_spec`` so design campaigns run safely inside fixed RAM/GPU ceilings.
    """

    def __init__(
        self,
        out_dir: str | Path,
        campaign_name: str,
        stages: Sequence[CampaignStage],
        *,
        tag: str = "run_01",
        budget: ResourceBudget | None = None,
        caps: Mapping[str, int | float] | None = None,
        resume: bool = True,
        commit_on_success: bool = False,
        strict_clean_git: bool = False,
        target_pose: Pose | None = None,
        required_epitope: Sequence[str] = (),
        forbidden_patches: Sequence[str] = (),
        min_sep_A: float = 10.0,
        requirements: Sequence[BehavioralRequirement] = (),
        allow_unsatisfiable: bool = False,
    ) -> None:
        if not stages:
            raise ValueError("CampaignRunner requires at least one CampaignStage.")
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate stage names in CampaignRunner: {names}")
        import math as _math

        seen_prev: set[str] = set()
        for s in stages:
            if not s.name.strip() or "/" in s.name or "\\" in s.name or ".." in s.name:
                raise ValueError(
                    f"Invalid CampaignStage name {s.name!r}: must be non-empty and contain no path separators or '..'."
                )
            if s.mode not in ("stage", "map", "command", "command_map"):
                raise ValueError(
                    f"CampaignStage {s.name!r} mode must be 'stage', 'map', 'command', or 'command_map', got {s.mode!r}."
                )
            if s.mode in ("stage", "map") and s.fn is None:
                raise ValueError(
                    f"CampaignStage {s.name!r} (mode={s.mode!r}) requires a callable `fn`."
                )
            if s.mode in ("command", "command_map"):
                if s.command is None:
                    raise ValueError(
                        f"CampaignStage {s.name!r} (mode={s.mode!r}) requires `command` argv or builder."
                    )
                if isinstance(s.command, (str, bytes)):
                    raise TypeError(
                        f"CampaignStage {s.name!r} command must be a Sequence[str] or callable, not a raw string."
                    )
            if isinstance(s.gpu_slots, bool) or s.gpu_slots < 0:
                raise ValueError(
                    f"CampaignStage {s.name!r} gpu_slots must be an int >= 0, got {s.gpu_slots!r}."
                )
            if s.timeout_s is not None and (
                isinstance(s.timeout_s, bool)
                or not _math.isfinite(float(s.timeout_s))
                or float(s.timeout_s) <= 0.0
            ):
                raise ValueError(
                    f"CampaignStage {s.name!r} timeout_s must be finite and > 0, got {s.timeout_s!r}."
                )
            if s.depends_on is not None and s.depends_on not in seen_prev:
                raise ValueError(
                    f"CampaignStage {s.name!r} depends_on {s.depends_on!r} which is not an earlier stage ({sorted(seen_prev)})."
                )
            seen_prev.add(s.name)

        eff_budget = budget or ResourceBudget()
        if caps is not None:
            unknown_caps = set(caps.keys()) - {
                "gpu",
                "gpus",
                "workers",
                "omp_threads",
                "max_ram_gb",
                "min_free_ram_gb",
            }
            if unknown_caps:
                raise ValueError(
                    f"Unknown keys in caps={dict(caps)!r}: {sorted(unknown_caps)}. "
                    "Supported: gpu/gpus, workers, omp_threads, max_ram_gb, min_free_ram_gb."
                )
            if "gpu" in caps and "gpus" in caps and caps["gpu"] != caps["gpus"]:
                raise ValueError(
                    f"Conflicting caps keys 'gpu'={caps['gpu']} and 'gpus'={caps['gpus']}."
                )
            updates: dict[str, Any] = {}
            for k, v in caps.items():
                if isinstance(v, bool):
                    raise ValueError(f"caps[{k!r}] must not be a bool, got {v!r}.")
            if "gpu" in caps or "gpus" in caps:
                updates["max_gpus"] = int(caps.get("gpu", caps.get("gpus", eff_budget.max_gpus)))
            if "workers" in caps:
                updates["max_workers"] = int(caps["workers"])
            if "omp_threads" in caps:
                updates["omp_threads"] = int(caps["omp_threads"])
            if "max_ram_gb" in caps:
                updates["max_ram_gb"] = float(caps["max_ram_gb"])
            if "min_free_ram_gb" in caps:
                updates["min_free_ram_gb"] = float(caps["min_free_ram_gb"])
            if updates:
                eff_budget = replace(eff_budget, **updates)

        avail_gpu_pool = eff_budget.resolved_gpu_pool()
        for s in stages:
            if s.gpu_slots > len(avail_gpu_pool):
                raise ResourceLimitExceededError(
                    f"CampaignStage {s.name!r} requests gpu_slots={s.gpu_slots}, "
                    f"exceeding available GPU pool size {len(avail_gpu_pool)} (max_gpus={eff_budget.max_gpus})."
                )

        self.out_dir = Path(out_dir)
        self.campaign_name = str(campaign_name)
        self.tag = str(tag)
        self.stages = tuple(stages)
        self.budget = eff_budget
        self.resume = bool(resume)
        self.commit_on_success = bool(commit_on_success)
        self.strict_clean_git = bool(strict_clean_git)
        self.target_pose = target_pose
        self.required_epitope = tuple(required_epitope)
        self.forbidden_patches = tuple(forbidden_patches)
        self.min_sep_A = float(min_sep_A)
        self.requirements = tuple(requirements)
        self.allow_unsatisfiable = bool(allow_unsatisfiable)

    def run(self, initial_inputs: Any = None) -> CampaignRunReport:
        """Execute all configured stages with pre-flight spec audit, memory checks, and resume."""
        t_start = time.perf_counter()
        self.budget.apply_runtime_limits()

        # 0. Pre-flight design spec audit (prevents wasting GPU compute on impossible specs!)
        spec_rep: DesignSpecAuditReport | None = None
        if self.target_pose is not None and (
            self.required_epitope or self.forbidden_patches or self.requirements
        ):
            spec_rep = audit_design_spec(
                self.target_pose,
                required_epitope=self.required_epitope,
                forbidden_patches=self.forbidden_patches,
                min_sep_A=self.min_sep_A,
                requirements=self.requirements,
            )
            if not spec_rep.satisfiable and not self.allow_unsatisfiable:
                raise UnsatisfiableDesignSpecError(
                    f"Campaign {self.campaign_name!r} aborted by pre-flight audit_design_spec: "
                    f"{spec_rep.summary} Pass allow_unsatisfiable=True to override."
                )

        pipeline = StagePipeline(
            self.out_dir,
            self.tag,
            strict_clean_git=self.strict_clean_git,
            metadata={"campaign_name": self.campaign_name, "budget": self.budget.to_dict()},
        )
        # Hard immutability guard BEFORE unlinking or running any map/stage on a committed tag!
        if pipeline.is_committed and not self.resume:
            raise ImmutableStageError(
                f"Campaign tag {self.tag!r} is already committed and immutable; "
                "cannot run with resume=False. Create a new tag instead."
            )
        has_existing_map = any(
            (pipeline.tag_dir / f"batch_{s.name}.jsonl").is_file()
            for s in self.stages
            if s.mode in ("map", "command_map")
        )
        resumed = bool(pipeline.stages) or has_existing_map
        gpu_pool = _GPUSlotPool(self.budget.resolved_gpu_pool())
        logs_dir = pipeline.tag_dir / "logs"

        outputs: dict[str, Any] = {}
        telemetry: list[CampaignStageTelemetry] = []
        prev_output: Any = initial_inputs

        for st in self.stages:
            self.budget.check_memory_headroom(st.name)
            stage_in = outputs[st.depends_on] if st.depends_on is not None else prev_output
            t0 = time.perf_counter()

            if st.mode == "stage":
                if st.fn is None:
                    raise RuntimeError(
                        f"CampaignStage {st.name!r} (mode='stage') requires a callable `fn`."
                    )
                if not self.resume and (pipeline.tag_dir / f"stage_{st.name}.json").is_file():
                    (pipeline.tag_dir / f"stage_{st.name}.json").unlink()
                res, rec = pipeline.run_stage(
                    st.name,
                    lambda _fn=st.fn, _in=stage_in: _fn(_in),
                    inputs=stage_in,
                    params=st.params,
                    track_code_version=st.track_code_version,
                )
                elapsed = time.perf_counter() - t0
                n_items = len(res) if isinstance(res, (dict, list)) else 1
                n_ok, n_fail = n_items, 0
                from_cache = rec.from_cache
                art_path = rec.output_path
            elif st.mode == "command":
                if st.command is None:
                    raise RuntimeError(
                        f"CampaignStage {st.name!r} (mode='command') requires `command`."
                    )
                if not self.resume and (pipeline.tag_dir / f"stage_{st.name}.json").is_file():
                    (pipeline.tag_dir / f"stage_{st.name}.json").unlink()
                stage_work_dir = pipeline.tag_dir / f"cmd_{st.name}"
                if not pipeline.is_committed:
                    stage_work_dir.mkdir(parents=True, exist_ok=True)
                argv_resolved = _resolve_command_argv(st.command, stage_in, stage_work_dir)
                cmd_params = {
                    **(dict(st.params) if st.params else {}),
                    "argv": argv_resolved,
                    "gpu_slots": st.gpu_slots,
                    "env": sorted((str(k), str(v)) for k, v in (st.env or {}).items()),
                    "cwd": str(st.cwd) if st.cwd is not None else None,
                    "allow_nonzero_exit": st.allow_nonzero_exit,
                }
                res, rec = pipeline.run_stage(
                    st.name,
                    lambda _argv=argv_resolved, _st=st, _wd=stage_work_dir: _run_external_command(
                        _argv,
                        stage_name=_st.name,
                        item_key="single",
                        logs_dir=logs_dir,
                        item_out_dir=_wd,
                        budget=self.budget,
                        gpu_pool=gpu_pool,
                        gpu_slots=_st.gpu_slots,
                        timeout_s=_st.timeout_s,
                        extra_env=_st.env,
                        cwd=_st.cwd,
                        output_parser=_st.output_parser,
                        allow_nonzero_exit=_st.allow_nonzero_exit,
                    ),
                    inputs=stage_in,
                    params=cmd_params,
                    track_code_version=st.track_code_version,
                )
                elapsed = time.perf_counter() - t0
                n_items, n_ok, n_fail = 1, 1, 0
                from_cache = rec.from_cache
                art_path = rec.output_path
            else:
                # mode == "map" or "command_map": checkpoint every item atomically with BatchRunner!
                if isinstance(stage_in, Mapping):
                    item_map: dict[str, Any] = {str(k): v for k, v in stage_in.items()}
                elif isinstance(stage_in, Sequence) and not isinstance(stage_in, (str, bytes)):
                    item_map = {f"item_{i}": v for i, v in enumerate(stage_in)}
                else:
                    raise TypeError(
                        f"Map stage {st.name!r} requires a Mapping or Sequence input, got {type(stage_in).__name__}."
                    )

                ckpt_path = pipeline.tag_dir / f"batch_{st.name}.jsonl"
                if pipeline.is_committed and (not ckpt_path.is_file() or st.retry_failed):
                    raise ImmutableStageError(
                        f"Cannot execute or mutate map stage {st.name!r} in committed tag {self.tag!r}."
                    )
                if not self.resume and ckpt_path.is_file():
                    ckpt_path.unlink()

                map_params: dict[str, object] = dict(st.params) if st.params else {}
                if st.track_code_version:
                    map_params["git_commit"] = get_git_state().get("commit")

                if st.mode == "map":
                    if st.fn is None:
                        raise RuntimeError(
                            f"CampaignStage {st.name!r} (mode='map') requires a callable `fn`."
                        )
                    worker_fn: Callable[[Any], Any] = st.fn
                    dispatch_map: Mapping[str, Any] = item_map
                    eff_workers = self.budget.max_workers
                    eff_isolation: IsolationMode = self.budget.isolation

                    def _item_hash(item: Any, _mp: dict[str, object] = map_params) -> str:
                        base = hash_payload(item)
                        return hash_payload({"item": base, "params": _mp}) if _mp else base
                else:
                    if st.command is None:
                        raise RuntimeError(
                            f"CampaignStage {st.name!r} (mode='command_map') requires `command`."
                        )
                    cmd_root = pipeline.tag_dir / f"cmd_{st.name}"
                    map_params["gpu_slots"] = st.gpu_slots
                    map_params["env"] = sorted((str(k), str(v)) for k, v in (st.env or {}).items())
                    map_params["cwd"] = str(st.cwd) if st.cwd is not None else None
                    map_params["allow_nonzero_exit"] = st.allow_nonzero_exit

                    # Pre-resolve unique per-item workdirs (by item_id + payload hash) and argv so
                    # distinct keys with equal values NEVER collide and CLI flag changes invalidate cache!
                    resolved_entries: dict[str, tuple[str, Path, list[str]]] = {}
                    for k_id, v_val in item_map.items():
                        safe_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in k_id)[
                            :40
                        ]
                        uniq_key = f"{safe_id}_{hash_payload([k_id, v_val], length=10)}"
                        item_wd = cmd_root / uniq_key
                        if not pipeline.is_committed:
                            item_wd.mkdir(parents=True, exist_ok=True)
                        argv_i = _resolve_command_argv(st.command, v_val, item_wd)
                        resolved_entries[k_id] = (uniq_key, item_wd, argv_i)

                    dispatch_map = {k_id: (k_id, v_val) for k_id, v_val in item_map.items()}

                    def _item_hash(
                        pair: Any,
                        _mp: dict[str, object] = map_params,
                        _res_map: dict[str, tuple[str, Path, list[str]]] = resolved_entries,
                    ) -> str:
                        k_id, v_val = pair
                        argv_k = _res_map[k_id][2]
                        return hash_payload(
                            {"id": k_id, "item": v_val, "argv": argv_k, "params": _mp}
                        )

                    def _cmd_worker(
                        pair: Any,
                        _st: CampaignStage = st,
                        _res_map: dict[str, tuple[str, Path, list[str]]] = resolved_entries,
                    ) -> dict[str, object]:
                        k_id, _v_val = pair
                        uniq_key, item_wd, argv_i = _res_map[k_id]
                        return _run_external_command(
                            argv_i,
                            stage_name=_st.name,
                            item_key=uniq_key,
                            logs_dir=logs_dir,
                            item_out_dir=item_wd,
                            budget=self.budget,
                            gpu_pool=gpu_pool,
                            gpu_slots=_st.gpu_slots,
                            timeout_s=_st.timeout_s,
                            extra_env=_st.env,
                            cwd=_st.cwd,
                            output_parser=_st.output_parser,
                            allow_nonzero_exit=_st.allow_nonzero_exit,
                        )

                    worker_fn = _cmd_worker
                    eff_workers = (
                        min(
                            self.budget.max_workers,
                            max(1, len(self.budget.resolved_gpu_pool()) // st.gpu_slots),
                        )
                        if st.gpu_slots > 0 and self.budget.resolved_gpu_pool()
                        else self.budget.max_workers
                    )
                    # Real concurrent thread execution for command_map when eff_workers > 1!
                    eff_isolation = "thread" if eff_workers > 1 else "inprocess"

                runner = BatchRunner(
                    worker_fn,
                    checkpoint_path=ckpt_path,
                    timeout_s=self.budget.item_timeout_s if st.mode == "map" else None,
                    isolation=eff_isolation,
                    retry_failed=st.retry_failed,
                    strict_clean_git=self.strict_clean_git,
                    hash_fn=_item_hash,
                    parameters=map_params,
                    max_workers=eff_workers,
                )
                # Guard committed tag against new/modified pending items!
                if pipeline.is_committed:
                    existing_ckpt = runner._load_checkpoint()
                    for k_id, item_obj in dispatch_map.items():
                        rec_prev = existing_ckpt.get(k_id)
                        if (
                            rec_prev is None
                            or rec_prev.status != "succeeded"
                            or rec_prev.input_sha256 != _item_hash(item_obj)
                        ):
                            raise ImmutableStageError(
                                f"Cannot execute new or modified item {k_id!r} in map stage {st.name!r} "
                                f"of committed tag {self.tag!r}."
                            )
                batch_res = runner.run(dispatch_map)
                res = batch_res.succeeded_results
                elapsed = time.perf_counter() - t0
                n_items = batch_res.total_items
                n_ok = batch_res.n_succeeded
                n_fail = batch_res.n_failed + batch_res.n_timed_out
                from_cache = (
                    batch_res.n_resumed_from_checkpoint == batch_res.total_items
                    and batch_res.total_items > 0
                )
                art_path = str(ckpt_path)

            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(RuntimeError):
                    torch.cuda.empty_cache()

            mem_after = get_memory_snapshot()
            outputs[st.name] = res
            prev_output = res
            telemetry.append(
                CampaignStageTelemetry(
                    name=st.name,
                    mode=st.mode,
                    from_cache=from_cache,
                    elapsed_s=elapsed,
                    n_items=n_items,
                    n_succeeded=n_ok,
                    n_failed=n_fail,
                    memory_after=mem_after,
                    artifact_path=art_path,
                )
            )

        committed = pipeline.is_committed
        any_failed = any(t.n_failed > 0 for t in telemetry)
        if self.commit_on_success and not committed and not any_failed:
            pipeline.commit(note=f"CampaignRunner auto-commit for {self.campaign_name}")
            committed = True

        total_elapsed = time.perf_counter() - t_start
        manifest_path = pipeline.tag_dir / "campaign_manifest.json"
        prov = capture_provenance(
            input_sha256=hash_payload(
                [self.campaign_name, self.tag, [s.name for s in self.stages]]
            ),
            parameters={
                "campaign_name": self.campaign_name,
                "tag": self.tag,
                "n_stages": len(self.stages),
            },
            device="unknown",
        )
        rep = CampaignRunReport(
            campaign_name=self.campaign_name,
            tag=self.tag,
            out_dir=str(pipeline.tag_dir),
            resumed=resumed,
            committed=committed,
            total_elapsed_s=total_elapsed,
            budget=self.budget,
            spec_audit=spec_rep,
            stages=tuple(telemetry),
            stage_outputs=outputs,
            final_output=prev_output,
            manifest_path=str(manifest_path),
            provenance=prov,
        )
        if not pipeline.is_committed or not manifest_path.is_file():
            atomic_write_json(manifest_path, rep.to_dict())
        return rep
