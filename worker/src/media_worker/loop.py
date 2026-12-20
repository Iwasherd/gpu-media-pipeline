"""The worker loop: capabilities -> claim -> download -> step -> upload -> complete/fail.

- One task at a time; a `TaskReporter` thread heartbeats the lease every
  `heartbeat_interval_s` and at stage changes. A 409 `lease_lost` (or 404)
  flips the task to aborted: the running step raises `TaskAborted` at its
  next check (ComfyUI prompts are interrupted/dequeued) and the work is
  discarded without calling fail.
- While not claiming (pause file, ffmpeg missing, API trouble) an idle
  `POST /heartbeat` goes out every `heartbeat_interval_s`; a long-poll claim
  counts as a heartbeat by itself.
- SIGTERM sets the stop event: the loop stops claiming, the running step is
  aborted and the task is failed as retryable ("worker stopped").
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import __version__
from .capabilities import Decision, decide
from .config import Config
from .errors import (
    ApiError,
    LeaseLost,
    OutputMissing,
    StepError,
    TaskAborted,
    TaskNotFound,
    TransientError,
    Unauthorized,
    classify_failure,
)
from .protocol import (
    MAX_STAGE_CHARS,
    InvalidTask,
    Task,
    expected_outputs,
    parse_task_lenient,
    require_stage_code,
    safe_name,
    truncate,
)
from .steps import StepContext, StepResult, run_step

log = logging.getLogger(__name__)

META_LIMIT_BYTES = 4096
LEASE_LOST = "lease lost"
WORKER_STOPPING = "worker stopped"
UNAUTHORIZED_BACKOFF_S = 60.0
ERROR_BACKOFF_S = 10.0
PAUSED_POLL_S = 5.0


class ApiClient(Protocol):
    def claim(self, capabilities: list[str], version: str, wait_s: int, state: str = "online") -> dict[str, Any] | None: ...
    def heartbeat(self, capabilities: list[str], version: str, state: str) -> None: ...
    def task_heartbeat(
        self, task_id: str, progress: float, stage: str, stage_code: str | None = None, *, attempt: int | None = None
    ) -> str | None: ...
    def complete(self, task_id: str, outputs: dict[str, str], meta: dict[str, Any] | None = None, *, attempt: int | None = None) -> None: ...
    def fail(self, task_id: str, error: str, retryable: bool, *, attempt: int | None = None) -> bool: ...
    def download(self, url: str, dest: Path, *, check_abort: Callable[[], None] | None = None) -> Path: ...
    def upload(self, url: str, path: Path, content_type: str, *, check_abort: Callable[[], None] | None = None) -> None: ...


class ProbeSource(Protocol):
    def probe(self): ...


def bounded_meta(meta: dict[str, Any], limit: int = META_LIMIT_BYTES) -> dict[str, Any]:
    """Drops non-essential keys (largest first) until the JSON fits the contract's 4 KiB bound."""
    essential = ("duration_s", "width", "height", "render_s", "model")
    result = {k: v for k, v in meta.items() if _jsonable(v)}
    while len(json.dumps(result, separators=(",", ":")).encode()) > limit:
        optional = [k for k in result if k not in essential]
        if not optional:
            return {k: result[k] for k in essential if k in result}
        result.pop(max(optional, key=lambda k: len(json.dumps(result[k]))))
    return result


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


class TaskReporter:
    """Lease keeper: heartbeats from its own thread and exposes the abort check to the step."""

    def __init__(self, client: ApiClient, task_id: str, *, interval_s: float, stop_event: threading.Event, attempt: int | None = None):
        self._client = client
        self._task_id = task_id
        # Sent with every heartbeat so a stale process of an earlier attempt cannot extend the next one.
        self._attempt = attempt
        self._interval = interval_s
        self._stop_worker = stop_event
        self._done = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._progress = 0.0
        self._stage = "claimed"
        self._stage_code: str | None = None
        self.abort_reason: str | None = None
        self.heartbeats = 0
        self._thread = threading.Thread(target=self._run, name=f"lease-{task_id[:8]}", daemon=True)

    # --- step side ---
    def stage(self, text: str, progress: float | None = None, *, code: str) -> None:
        require_stage_code(code)
        with self._lock:
            changed = text != self._stage or code != self._stage_code
            self._stage = truncate(text, MAX_STAGE_CHARS)
            self._stage_code = code
            if progress is not None:
                self._progress = max(self._progress, min(1.0, progress))
        log.info("task %s: %s", self._task_id[:8], text)
        if changed:
            self._wake.set()
        self.check_abort()

    def progress(self, value: float) -> None:
        with self._lock:
            self._progress = max(self._progress, min(1.0, max(0.0, value)))

    def check_abort(self) -> None:
        if self.abort_reason is not None:
            raise TaskAborted(self.abort_reason)
        if self._stop_worker.is_set():
            raise TaskAborted(WORKER_STOPPING)

    def snapshot(self) -> tuple[float, str, str | None]:
        with self._lock:
            return self._progress, self._stage, self._stage_code

    # --- thread side ---
    def start(self) -> TaskReporter:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._done.set()
        self._wake.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=15)

    def beat(self) -> None:
        """One task heartbeat; marks the task aborted when the lease is gone."""
        progress, stage, stage_code = self.snapshot()
        try:
            self._client.task_heartbeat(self._task_id, progress, stage, stage_code, attempt=self._attempt)
            self.heartbeats += 1
        except (LeaseLost, TaskNotFound) as exc:
            log.warning("task %s: %s, aborting", self._task_id[:8], exc.code)
            self.abort_reason = LEASE_LOST
        except Unauthorized:
            log.error("task %s: worker token rejected, aborting", self._task_id[:8])
            self.abort_reason = LEASE_LOST
        except (TransientError, ApiError) as exc:
            # The lease is 180 s and beats go every 30 s: keep trying.
            log.warning("task %s: heartbeat failed: %s", self._task_id[:8], exc)

    def _run(self) -> None:
        while not self._done.is_set():
            self._wake.wait(self._interval)
            self._wake.clear()
            if self._done.is_set() or self.abort_reason is not None:
                return
            self.beat()


class Worker:
    def __init__(
        self,
        config: Config,
        client: ApiClient,
        prober: ProbeSource,
        *,
        runner: Callable[[StepContext], StepResult] = run_step,
        comfy=None,
        chrome=None,
        remote=None,
        version: str = __version__,
        stop_event: threading.Event | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.client = client
        self.prober = prober
        self.runner = runner
        self.comfy = comfy
        self.chrome = chrome
        self.remote = remote
        self.version = version
        self.stop_event = stop_event or threading.Event()
        self._clock = clock
        self._last_idle_heartbeat = float("-inf")
        self._claim_state_supported = True
        self.last_decision: Decision | None = None

    def request_stop(self) -> None:
        self.stop_event.set()

    # ----- main loop -------------------------------------------------------------------------

    def run_forever(self) -> None:
        log.info("media worker %s started (api %s)", self.version, self.config.api_base_url)
        while not self.stop_event.is_set():
            try:
                outcome = self.run_once()
            except Unauthorized:
                log.error("the pipeline server rejected the worker token (401); retrying in %.0fs", UNAUTHORIZED_BACKOFF_S)
                self._wait(UNAUTHORIZED_BACKOFF_S)
                continue
            except (TransientError, ApiError) as exc:
                log.warning("pipeline API unavailable: %s", exc)
                self._wait(ERROR_BACKOFF_S)
                continue
            except Exception:  # noqa: BLE001 - the loop must survive anything
                log.exception("unexpected error in the worker loop")
                self._wait(ERROR_BACKOFF_S)
                continue
            if outcome in ("paused", "blocked"):
                self._wait(PAUSED_POLL_S)
        log.info("media worker stopped")

    def _wait(self, seconds: float) -> None:
        self.stop_event.wait(seconds)

    def idle_heartbeat(self, decision: Decision, *, force: bool = False) -> bool:
        now = self._clock()
        if not force and now - self._last_idle_heartbeat < self.config.heartbeat_interval_s:
            return False
        self.client.heartbeat(decision.capabilities, self.version, decision.state)
        self._last_idle_heartbeat = now
        return True

    def run_once(self) -> str:
        """One cycle. Returns: paused | blocked | idle | done | failed | aborted | invalid | stopping."""
        if self.stop_event.is_set():
            return "stopping"
        decision = decide(self.prober.probe(), self.config.min_free_vram_mb)
        changed = self.last_decision is None or (
            (decision.capabilities, decision.state) != (self.last_decision.capabilities, self.last_decision.state)
        )
        if changed:
            log.info("capabilities %s, state %s%s", decision.capabilities, decision.state,
                     f" ({decision.reason})" if decision.reason else "")
        self.last_decision = decision
        if not decision.claim:
            # Report a new state (e.g. paused) right away, then at the regular interval.
            self.idle_heartbeat(decision, force=changed)
            return "paused" if decision.state == "paused" else "blocked"

        raw = self._claim(decision)
        if raw is None:
            return "idle"
        task_id, task, error = parse_task_lenient(raw)
        if error is not None or task is None:
            log.error("claimed an invalid task %s: %s", task_id, error)
            if task_id:
                attempt = raw.get("attempt") if isinstance(raw.get("attempt"), int) else None
                self._safe_fail(task_id, f"invalid task: {error}", False, attempt)
            return "invalid"
        return self.process(task)

    def _claim(self, decision: Decision) -> dict[str, Any] | None:
        state = decision.state if self._claim_state_supported else "online"
        try:
            raw = self.client.claim(decision.capabilities, self.version, self.config.claim_wait_s, state)
        except ApiError as exc:
            if state != "online" and exc.status in (400, 422):
                # A server that only accepts `online` in claims: claim as online, report the state separately.
                log.warning("server rejected claim state %r (%s); claiming as online", state, exc.code)
                self._claim_state_supported = False
                self.idle_heartbeat(decision, force=True)
                return self.client.claim(decision.capabilities, self.version, self.config.claim_wait_s, "online")
            raise
        self._last_idle_heartbeat = self._clock()  # a claim counts as a heartbeat
        if raw is None and state == "online" and decision.state != "online":
            self.idle_heartbeat(decision)
        return raw

    # ----- one task --------------------------------------------------------------------------

    def process(self, task: Task) -> str:
        started = time.monotonic()
        short = task.id[:8]
        log.info("task %s: %s attempt %d (project %s)", short, task.kind, task.attempt, task.project_id[:8])
        work_dir = self.config.work_dir / safe_name(task.id) / f"a{task.attempt}"
        reporter = TaskReporter(
            self.client, task.id, interval_s=self.config.heartbeat_interval_s, stop_event=self.stop_event, attempt=task.attempt
        )
        reporter.start()
        try:
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            work_dir.mkdir(parents=True, exist_ok=True)
            self._check_outputs(task)
            inputs = self._download_inputs(task, work_dir, reporter)
            ctx = StepContext(
                task_id=task.id, task_input=task.input, inputs=inputs, work_dir=work_dir, config=self.config,
                reporter=reporter, comfy=self.comfy, chrome=self.chrome, remote=self.remote, attempt=task.attempt,
            )
            result = self.runner(ctx)
            reporter.check_abort()
            missing = [name for name in task.outputs if name not in result.files or not result.files[name].exists()]
            if missing:
                raise StepError(f"step did not produce {', '.join(sorted(missing))}", retryable=False)
            meta = bounded_meta({**result.meta, "render_s": round(time.monotonic() - started, 1)})
            self._upload_and_complete(task, result, meta, reporter)
            log.info("task %s: done in %.1fs", short, time.monotonic() - started)
            return "done"
        except TaskAborted as exc:
            if exc.reason == LEASE_LOST:
                log.warning("task %s: lease lost, work discarded", short)
                return "aborted"
            log.warning("task %s: aborted (%s)", short, exc.reason)
            self._safe_fail(task.id, exc.reason, True, task.attempt)
            return "aborted"
        except (LeaseLost, TaskNotFound):
            log.warning("task %s: lease lost, work discarded", short)
            return "aborted"
        except Unauthorized:
            raise
        except Exception as exc:  # noqa: BLE001 - every failure is reported to the server
            message, retryable = classify_failure(exc)
            if isinstance(exc, (StepError, InvalidTask, TransientError, ApiError)):
                log.error("task %s failed (%s): %s", short, "retryable" if retryable else "final", message)
            else:
                log.exception("task %s failed with an unexpected error", short)
            self._safe_fail(task.id, message, retryable, task.attempt)
            return "failed"
        finally:
            reporter.stop()
            if not self.config.keep_work_dirs:
                shutil.rmtree(work_dir, ignore_errors=True)
                parent = work_dir.parent
                try:
                    parent.rmdir()
                except OSError:
                    pass

    def _check_outputs(self, task: Task) -> None:
        expected = expected_outputs(task.input)
        missing = sorted(set(expected) - set(task.outputs))
        if missing:
            raise InvalidTask(f"claim lacks output slots {', '.join(missing)}")
        unknown = sorted(set(task.outputs) - set(expected))
        if unknown:
            raise InvalidTask(f"claim has unexpected output slots {', '.join(unknown)}")
        for name, slot in task.outputs.items():
            if slot.content_type != expected[name]:
                log.warning("output %s: content type %s (expected %s); uploading with the claimed type",
                            name, slot.content_type, expected[name])

    def _download_inputs(self, task: Task, work_dir: Path, reporter: TaskReporter) -> dict[str, Path]:
        inputs_dir = work_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        total = max(1, len(task.inputs))
        for i, (name, ref) in enumerate(sorted(task.inputs.items())):
            reporter.stage(truncate(f"download {name}", MAX_STAGE_CHARS), 0.01 * i / total, code="prepare")
            dest = inputs_dir / (safe_name(name) + ref.extension)
            paths[name] = self.client.download(ref.url, dest, check_abort=reporter.check_abort)
        return paths

    def _upload_and_complete(self, task: Task, result: StepResult, meta: dict[str, Any], reporter: TaskReporter) -> None:
        keys = {name: slot.key for name, slot in task.outputs.items()}
        for attempt in range(2):
            for name, slot in sorted(task.outputs.items()):
                reporter.stage(truncate(f"upload {name}", MAX_STAGE_CHARS), 0.98, code="upload")
                self.client.upload(slot.url, result.files[name], slot.content_type, check_abort=reporter.check_abort)
            reporter.check_abort()
            try:
                self.client.complete(task.id, keys, meta, attempt=task.attempt)
                return
            except OutputMissing as exc:
                if attempt == 1:
                    raise TransientError(f"complete kept failing with output_missing: {exc.message}") from exc
                log.warning("task %s: output_missing after upload, uploading again", task.id[:8])

    def _safe_fail(self, task_id: str, message: str, retryable: bool, attempt: int | None = None) -> None:
        try:
            requeued = self.client.fail(task_id, message, retryable, attempt=attempt)
            log.info("task %s: reported failure (retryable=%s, requeued=%s)", task_id[:8], retryable, requeued)
        except (LeaseLost, TaskNotFound):
            log.warning("task %s: lease already gone, failure not recorded", task_id[:8])
        except (TransientError, ApiError) as exc:
            log.error("task %s: could not report failure: %s", task_id[:8], exc)
