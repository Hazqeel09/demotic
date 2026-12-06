"""Production resumable batch runner with atomic JSONL checkpointing, per-item timeouts, and fault isolation.

Built so long macromolecular design sweeps NEVER lose completed work when a single
structure fails, hangs, OOMs, or the process is interrupted mid-run:
- Append-only JSONL journal with immediate flush + ``os.fsync()`` after every item.
- Cryptographic ``ProvenanceStamp`` header + per-item ``input_sha256`` validation
  (stale cached entries whose input hash changed are automatically recomputed).
- Three explicit isolation modes:
  - ``'inprocess'``: zero-overhead, CUDA-safe, full per-item exception isolation.
  - ``'thread'``: wall-clock per-item timeout via worker threads.
  - ``'process'``: hard-killable per-item timeout & crash/segfault/OOM isolation via
    ``multiprocessing.get_context('spawn')`` (kills hung workers cleanly).
- Clean resume: skips already-succeeded items and optionally retries failed/timed-out items.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

IsolationMode = Literal["inprocess", "thread", "process"]
ItemStatus = Literal["ok", "error", "timeout"]


def _persistent_worker_loop(
    fn: Callable[[Any], Any],
    task_conn: Any,
    result_conn: Any,
) -> None:
    """Persistent child process loop: pays Python/PyTorch/tmol startup ONCE per sweep."""
    result_conn.send(("ready", None, None, None))
    while True:
        try:
            msg = task_conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        try:
            val = fn(msg)
            result_conn.send(("ok", val, None, None))
        except Exception as exc:
            result_conn.send(("error", None, type(exc).__name__, f"{exc}\n{traceback.format_exc()}"))


class _PersistentProcessWorker:
    """Manages a persistent spawn child process with hard kill & auto-restart on timeout/crash."""

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        start_timeout_s: float = 120.0,
        max_start_attempts: int = 2,
    ) -> None:
        self.fn = fn
        self.start_timeout_s = max(5.0, float(start_timeout_s))
        self.max_start_attempts = max(1, int(max_start_attempts))
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._task_parent: Any = None
        self._res_parent: Any = None

    def _start(self) -> None:
        last_err: RuntimeError | None = None
        for attempt in range(1, self.max_start_attempts + 1):
            self.close()
            task_parent, task_child = self._ctx.Pipe(duplex=False)
            res_parent, res_child = self._ctx.Pipe(duplex=False)
            # Note: Pipe(duplex=False) returns (recv_conn, send_conn)
            proc = self._ctx.Process(
                target=_persistent_worker_loop,
                args=(self.fn, task_parent, res_child),
            )
            proc.start()
            task_parent.close()
            res_child.close()
            # Wait for worker ready signal (not charged to item timeout!)
            if res_parent.poll(timeout=self.start_timeout_s):
                _ = res_parent.recv()
                self._proc = proc
                self._task_parent = task_child
                self._res_parent = res_parent
                return
            proc.kill()
            proc.join(timeout=2.0)
            task_child.close()
            res_parent.close()
            last_err = RuntimeError(
                f"Persistent worker process failed to start within {self.start_timeout_s:.1f}s "
                f"(attempt {attempt}/{self.max_start_attempts})."
            )
        if last_err is not None:
            raise last_err

    def execute(self, item: Any, timeout_s: float | None) -> tuple[ItemStatus, Any, str | None, str | None]:
        if self._proc is None or not self._proc.is_alive():
            self._start()
        if self._task_parent is None or self._res_parent is None:
            raise RuntimeError("ProcessWorker IPC pipes were not initialized.")
        try:
            self._task_parent.send(item)
        except BrokenPipeError:
            self._start()
            if self._task_parent is None or self._res_parent is None:
                raise RuntimeError("ProcessWorker IPC pipes failed to restart.") from None
            self._task_parent.send(item)

        if self._res_parent.poll(timeout=timeout_s):
            try:
                status, val, err_t, err_m = self._res_parent.recv()
                return status, val, err_t, err_m
            except EOFError:
                code = self._proc.exitcode if self._proc is not None else -1
                self.close()
                return (
                    "error",
                    None,
                    "WorkerCrashError",
                    f"Worker process crashed unexpectedly (exitcode={code}).",
                )

        # Hard timeout exceeded: kill hung worker cleanly so next item restarts fresh
        self.close(force_kill=True)
        return (
            "timeout",
            None,
            "TimeoutError",
            f"Item exceeded hard process timeout of {timeout_s}s.",
        )

    def close(self, *, force_kill: bool = False) -> None:
        if self._task_parent is not None:
            with contextlib.suppress(OSError):
                if not force_kill and self._proc is not None and self._proc.is_alive():
                    self._task_parent.send(None)
            with contextlib.suppress(OSError):
                self._task_parent.close()
            self._task_parent = None
        if self._res_parent is not None:
            with contextlib.suppress(OSError):
                self._res_parent.close()
            self._res_parent = None
        if self._proc is not None:
            if force_kill:
                self._proc.terminate()
                self._proc.join(timeout=1.0)
                if self._proc.is_alive():
                    self._proc.kill()
                    self._proc.join(timeout=1.0)
            else:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
            self._proc = None


@dataclass(frozen=True)
class BatchItemRecord:
    """Persistent checkpoint record for a single batch item."""

    item_id: str
    status: ItemStatus
    input_sha256: str | None
    result: Any
    error_type: str | None
    error_message: str | None
    elapsed_s: float
    timestamp_utc: str
    from_checkpoint: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "item",
            "item_id": self.item_id,
            "status": self.status,
            "input_sha256": self.input_sha256,
            "result": self.result,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "elapsed_s": round(self.elapsed_s, 4),
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class BatchRunResult:
    """Aggregated outcome of a resumable ``BatchRunner`` sweep."""

    total_items: int
    n_succeeded: int
    n_failed: int
    n_timed_out: int
    n_resumed_from_checkpoint: int
    total_elapsed_s: float
    checkpoint_path: Path | None
    records: dict[str, BatchItemRecord]
    provenance: ProvenanceStamp

    @property
    def succeeded_results(self) -> dict[str, Any]:
        return {k: r.result for k, r in self.records.items() if r.status == "ok"}

    @property
    def failed_ids(self) -> list[str]:
        return [k for k, r in self.records.items() if r.status != "ok"]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_items": self.total_items,
            "n_succeeded": self.n_succeeded,
            "n_failed": self.n_failed,
            "n_timed_out": self.n_timed_out,
            "n_resumed_from_checkpoint": self.n_resumed_from_checkpoint,
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "failed_ids": self.failed_ids,
            "provenance": self.provenance.to_dict(),
        }


def _default_item_hash(item: Any) -> str:
    if hasattr(item, "coords") and hasattr(item, "residues"):
        from demotic.core.provenance import hash_pose

        return hash_pose(item)
    return hash_payload(item)


class BatchRunner:
    """Resumable, checkpointed, timeout-enforced, error-isolated batch sweep runner."""

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        checkpoint_path: str | Path | None = None,
        timeout_s: float | None = None,
        isolation: IsolationMode = "inprocess",
        retry_failed: bool = False,
        strict_clean_git: bool = False,
        hash_fn: Callable[[Any], str] | None = None,
        parameters: Mapping[str, object] | None = None,
        max_workers: int = 1,
        worker_start_timeout_s: float = 120.0,
    ) -> None:
        if isolation not in {"inprocess", "thread", "process"}:
            raise ValueError(
                f"Unknown isolation mode {isolation!r}; expected 'inprocess', 'thread', or 'process'."
            )
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}.")
        if int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}.")
        if float(worker_start_timeout_s) <= 0:
            raise ValueError(f"worker_start_timeout_s must be > 0, got {worker_start_timeout_s}.")
        self.fn = fn
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.timeout_s = timeout_s
        self.isolation: IsolationMode = isolation
        self.retry_failed = retry_failed
        self.strict_clean_git = strict_clean_git
        self.hash_fn = hash_fn or _default_item_hash
        self.parameters = dict(parameters) if parameters else {}
        self.max_workers = int(max_workers)
        self.worker_start_timeout_s = float(worker_start_timeout_s)
        self._io_lock = threading.Lock()

    def _load_checkpoint(self) -> dict[str, BatchItemRecord]:
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return {}
        loaded: dict[str, BatchItemRecord] = {}
        with self.checkpoint_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # Truncated trailing line from a hard mid-write crash — skip cleanly
                    continue
                if rec.get("type") != "item":
                    continue
                iid = str(rec["item_id"])
                loaded[iid] = BatchItemRecord(
                    item_id=iid,
                    status=rec["status"],
                    input_sha256=rec.get("input_sha256"),
                    result=rec.get("result"),
                    error_type=rec.get("error_type"),
                    error_message=rec.get("error_message"),
                    elapsed_s=float(rec.get("elapsed_s", 0.0)),
                    timestamp_utc=str(rec.get("timestamp_utc", "")),
                    from_checkpoint=True,
                )
        return loaded

    def _append_jsonl(self, payload: Mapping[str, object]) -> None:
        if self.checkpoint_path is None:
            return
        with self._io_lock:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with self.checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _run_one(
        self,
        item_id: str,
        item: Any,
        input_hash: str,
        proc_worker: _PersistentProcessWorker | None = None,
    ) -> BatchItemRecord:
        t0 = time.perf_counter()
        ts = datetime.now(UTC).isoformat()

        if self.isolation == "process":
            if proc_worker is None:
                raise RuntimeError("ProcessWorker was not instantiated for isolation='process'.")
            status, val, err_t, err_m = proc_worker.execute(item, self.timeout_s)
            elapsed = time.perf_counter() - t0
            return BatchItemRecord(
                item_id=item_id,
                status=status,
                input_sha256=input_hash,
                result=val,
                error_type=err_t,
                error_message=err_m,
                elapsed_s=elapsed,
                timestamp_utc=ts,
            )

        if self.isolation == "thread":
            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(self.fn, item)
            try:
                val = fut.result(timeout=self.timeout_s)
                pool.shutdown(wait=True)
                return BatchItemRecord(
                    item_id=item_id,
                    status="ok",
                    input_sha256=input_hash,
                    result=val,
                    error_type=None,
                    error_message=None,
                    elapsed_s=time.perf_counter() - t0,
                    timestamp_utc=ts,
                )
            except FuturesTimeoutError:
                fut.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                return BatchItemRecord(
                    item_id=item_id,
                    status="timeout",
                    input_sha256=input_hash,
                    result=None,
                    error_type="TimeoutError",
                    error_message=f"Item {item_id!r} exceeded thread timeout of {self.timeout_s}s.",
                    elapsed_s=time.perf_counter() - t0,
                    timestamp_utc=ts,
                )
            except Exception as exc:
                pool.shutdown(wait=True)
                return BatchItemRecord(
                    item_id=item_id,
                    status="error",
                    input_sha256=input_hash,
                    result=None,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    elapsed_s=time.perf_counter() - t0,
                    timestamp_utc=ts,
                )

        # isolation == "inprocess"
        try:
            val = self.fn(item)
            return BatchItemRecord(
                item_id=item_id,
                status="ok",
                input_sha256=input_hash,
                result=val,
                error_type=None,
                error_message=None,
                elapsed_s=time.perf_counter() - t0,
                timestamp_utc=ts,
            )
        except Exception as exc:
            return BatchItemRecord(
                item_id=item_id,
                status="error",
                input_sha256=input_hash,
                result=None,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s=time.perf_counter() - t0,
                timestamp_utc=ts,
            )

    def run(
        self,
        items: Mapping[str, Any] | Sequence[Any],
        *,
        on_item_done: Callable[[BatchItemRecord, int, int], None] | None = None,
    ) -> BatchRunResult:
        """Execute ``fn`` over ``items`` with automatic checkpoint resume, timeout, and fault isolation."""
        t_start = time.perf_counter()
        if isinstance(items, Mapping):
            ordered: list[tuple[str, Any]] = [(str(k), v) for k, v in items.items()]
        else:
            ordered = [
                (getattr(item, "name", None) or f"item_{i}", item) for i, item in enumerate(items)
            ]

        prov = capture_provenance(
            parameters={
                "n_items": len(ordered),
                "isolation": self.isolation,
                "timeout_s": self.timeout_s,
                "retry_failed": self.retry_failed,
                **self.parameters,
            },
            strict_clean_git=self.strict_clean_git,
        )

        existing = self._load_checkpoint()
        if self.checkpoint_path is not None:
            self._append_jsonl({"type": "header", "provenance": prov.to_dict()})

        records: dict[str, BatchItemRecord] = {}
        n_resumed = 0
        total = len(ordered)
        pending: list[tuple[int, str, Any, str]] = []
        for idx, (iid, item) in enumerate(ordered, start=1):
            inp_hash = self.hash_fn(item)
            prev = existing.get(iid)
            can_reuse = (
                prev is not None
                and prev.input_sha256 == inp_hash
                and (prev.status == "ok" or not self.retry_failed)
            )
            if can_reuse and prev is not None:
                records[iid] = prev
                n_resumed += 1
                if on_item_done is not None:
                    on_item_done(prev, idx, total)
            else:
                pending.append((idx, iid, item, inp_hash))

        if self.isolation == "thread" and self.max_workers > 1 and pending:
            done_count = n_resumed
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                fut_map = {
                    pool.submit(self._run_one, iid, item, inp_hash, None): (iid, inp_hash)
                    for _, iid, item, inp_hash in pending
                }
                for fut in as_completed(fut_map):
                    rec = fut.result()
                    records[rec.item_id] = rec
                    self._append_jsonl(rec.to_dict())
                    done_count += 1
                    if on_item_done is not None:
                        on_item_done(rec, done_count, total)
        else:
            proc_worker = (
                _PersistentProcessWorker(self.fn, start_timeout_s=self.worker_start_timeout_s)
                if (self.isolation == "process" and pending)
                else None
            )
            try:
                for idx, iid, item, inp_hash in pending:
                    rec = self._run_one(iid, item, inp_hash, proc_worker=proc_worker)
                    records[iid] = rec
                    self._append_jsonl(rec.to_dict())
                    if on_item_done is not None:
                        on_item_done(rec, idx, total)
            finally:
                if proc_worker is not None:
                    proc_worker.close()

        n_ok = sum(1 for r in records.values() if r.status == "ok")
        n_err = sum(1 for r in records.values() if r.status == "error")
        n_to = sum(1 for r in records.values() if r.status == "timeout")

        return BatchRunResult(
            total_items=total,
            n_succeeded=n_ok,
            n_failed=n_err,
            n_timed_out=n_to,
            n_resumed_from_checkpoint=n_resumed,
            total_elapsed_s=time.perf_counter() - t_start,
            checkpoint_path=self.checkpoint_path,
            records=records,
            provenance=prov,
        )
