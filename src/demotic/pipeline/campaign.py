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
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, get_git_state, hash_payload
from demotic.core.utils import atomic_write_json
from demotic.pipeline.runner import BatchRunner, IsolationMode
from demotic.pipeline.stages import ImmutableStageError, StagePipeline
from demotic.planning.requirements import BehavioralRequirement
from demotic.planning.spec_audit import DesignSpecAuditReport, audit_design_spec

StageMode = Literal["stage", "map"]


class ResourceLimitExceededError(RuntimeError):
    """Raised when live host RAM or configured ResourceBudget ceiling would be breached."""


class UnsatisfiableDesignSpecError(ValueError):
    """Raised when pre-flight audit_design_spec finds a physically impossible design specification."""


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
            "system_available_gb": None if self.system_available_gb is None else round(self.system_available_gb, 3),
            "system_total_gb": None if self.system_total_gb is None else round(self.system_total_gb, 3),
            "gpu_allocated_mb": None if self.gpu_allocated_mb is None else round(self.gpu_allocated_mb, 2),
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
                        rss_gb = float(parts[1]) / (1024.0 ** 2)  # KiB -> GiB
                        break
    if rss_gb is None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_gb = (float(ru) / (1024.0 ** 3)) if sys.platform == "darwin" else (float(ru) / (1024.0 ** 2))

    avail_gb: float | None = None
    total_gb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with contextlib.suppress(OSError, ValueError):
            info: dict[str, float] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = float(parts[1]) / (1024.0 ** 2)  # KiB -> GiB
            if "MemAvailable" in info:
                avail_gb = info["MemAvailable"]
            if "MemTotal" in info:
                total_gb = info["MemTotal"]

    gpu_mb: float | None = None
    if torch.cuda.is_available():
        with contextlib.suppress(RuntimeError):
            gpu_mb = float(torch.cuda.memory_allocated()) / (1024.0 ** 2)

    return MemorySnapshot(
        process_rss_gb=rss_gb,
        system_available_gb=avail_gb,
        system_total_gb=total_gb,
        gpu_allocated_mb=gpu_mb,
    )


@dataclass(frozen=True)
class ResourceBudget:
    """Explicit compute, memory, thread, and timeout ceilings for a campaign run."""

    max_workers: int = 2
    max_ram_gb: float | None = None  # max allowed process RSS (GiB)
    min_free_ram_gb: float = 1.5  # minimum host MemAvailable required before launching a stage
    device: str = "auto"
    max_gpu_mem_fraction: float | None = None
    omp_threads: int = 4
    item_timeout_s: float | None = None
    isolation: IsolationMode = "inprocess"

    def __post_init__(self) -> None:
        import math

        if self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {self.max_workers}.")
        if self.omp_threads < 1:
            raise ValueError(f"omp_threads must be >= 1, got {self.omp_threads}.")
        if self.max_ram_gb is not None and (not math.isfinite(self.max_ram_gb) or self.max_ram_gb <= 0.0):
            raise ValueError(f"max_ram_gb must be finite and > 0, got {self.max_ram_gb}.")
        if not math.isfinite(self.min_free_ram_gb) or self.min_free_ram_gb < 0.0:
            raise ValueError(f"min_free_ram_gb must be finite and >= 0, got {self.min_free_ram_gb}.")
        if self.item_timeout_s is not None and (not math.isfinite(self.item_timeout_s) or self.item_timeout_s <= 0.0):
            raise ValueError(f"item_timeout_s must be finite and > 0, got {self.item_timeout_s}.")
        if self.max_gpu_mem_fraction is not None and (
            not math.isfinite(self.max_gpu_mem_fraction) or not (0.05 <= self.max_gpu_mem_fraction <= 1.0)
        ):
            raise ValueError(
                f"max_gpu_mem_fraction must be finite in [0.05, 1.0], got {self.max_gpu_mem_fraction}."
            )

    def apply_runtime_limits(self) -> None:
        """Apply conservative thread limits and optional CUDA memory fraction cap."""
        n_t = str(int(self.omp_threads))
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS"):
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
        if snap.system_available_gb is not None and snap.system_available_gb < float(self.min_free_ram_gb):
            raise ResourceLimitExceededError(
                f"Stage {stage_name!r} blocked: host available RAM ({snap.system_available_gb:.2f} GiB) "
                f"is below ResourceBudget.min_free_ram_gb ({self.min_free_ram_gb:.2f} GiB). "
                "Free system memory or lower max_workers before resuming."
            )
        return snap

    def to_dict(self) -> dict[str, object]:
        return {
            "max_workers": self.max_workers,
            "max_ram_gb": self.max_ram_gb,
            "min_free_ram_gb": self.min_free_ram_gb,
            "device": self.device,
            "max_gpu_mem_fraction": self.max_gpu_mem_fraction,
            "omp_threads": self.omp_threads,
            "item_timeout_s": self.item_timeout_s,
            "isolation": self.isolation,
        }


@dataclass(frozen=True)
class CampaignStage:
    """Declarative stage definition inside a ``CampaignRunner`` workflow."""

    name: str
    fn: Callable[[Any], Any]
    mode: StageMode = "stage"
    params: Mapping[str, object] | None = None
    track_code_version: bool = False
    depends_on: str | None = None
    retry_failed: bool = False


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
class CampaignRunReport:
    """Complete auditable summary of a ``CampaignRunner`` execution."""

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

    def to_dict(self) -> dict[str, object]:
        return {
            "campaign_name": self.campaign_name,
            "tag": self.tag,
            "out_dir": self.out_dir,
            "resumed": self.resumed,
            "committed": self.committed,
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "budget": self.budget.to_dict(),
            "spec_audit": self.spec_audit.to_dict() if self.spec_audit is not None else None,
            "stages": [s.to_dict() for s in self.stages],
            "manifest_path": self.manifest_path,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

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
        seen_prev: set[str] = set()
        for s in stages:
            if s.mode not in ("stage", "map"):
                raise ValueError(f"CampaignStage {s.name!r} mode must be 'stage' or 'map', got {s.mode!r}.")
            if s.depends_on is not None and s.depends_on not in seen_prev:
                raise ValueError(
                    f"CampaignStage {s.name!r} depends_on {s.depends_on!r} which is not an earlier stage ({sorted(seen_prev)})."
                )
            seen_prev.add(s.name)

        self.out_dir = Path(out_dir)
        self.campaign_name = str(campaign_name)
        self.tag = str(tag)
        self.stages = tuple(stages)
        self.budget = budget or ResourceBudget()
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
            if s.mode == "map"
        )
        resumed = bool(pipeline.stages) or has_existing_map

        outputs: dict[str, Any] = {}
        telemetry: list[CampaignStageTelemetry] = []
        prev_output: Any = initial_inputs

        for st in self.stages:
            self.budget.check_memory_headroom(st.name)
            stage_in = outputs[st.depends_on] if st.depends_on is not None else prev_output
            t0 = time.perf_counter()

            if st.mode == "stage":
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
            else:
                # mode == "map": checkpoint every item atomically with BatchRunner!
                if isinstance(stage_in, Mapping):
                    item_map: Mapping[str, Any] = stage_in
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

                def _item_hash(item: Any, _mp: dict[str, object] = map_params) -> str:
                    base = hash_payload(item)
                    return hash_payload({"item": base, "params": _mp}) if _mp else base

                runner = BatchRunner(
                    st.fn,
                    checkpoint_path=ckpt_path,
                    timeout_s=self.budget.item_timeout_s,
                    isolation=self.budget.isolation,
                    retry_failed=st.retry_failed,
                    strict_clean_git=self.strict_clean_git,
                    hash_fn=_item_hash,
                    parameters=map_params,
                    max_workers=self.budget.max_workers,
                )
                batch_res = runner.run(item_map)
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
            input_sha256=hash_payload([self.campaign_name, self.tag, [s.name for s in self.stages]]),
            parameters={"campaign_name": self.campaign_name, "tag": self.tag, "n_stages": len(self.stages)},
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
