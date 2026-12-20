from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest

from conftest import TASK_ID, clip_task, keyframe_task
from media_worker.capabilities import Probe, Prober
from media_worker.errors import ApiError, ComfyError, LeaseLost, OutputMissing, StepError, TaskAborted, Unauthorized
from media_worker.gpu import VramStatus
from media_worker.loop import Worker, bounded_meta
from media_worker.steps import StepContext, StepResult


class FakeClient:
    def __init__(self, tasks: list[dict[str, Any] | None] | None = None):
        self.tasks = list(tasks or [])
        self.calls: list[tuple[str, Any]] = []
        self.heartbeat_error: Exception | None = None
        self.claim_errors: list[Exception] = []
        self.complete_errors: list[Exception] = []

    def claim(self, capabilities, version, wait_s, state="online"):
        self.calls.append(("claim", {"capabilities": capabilities, "state": state, "wait_s": wait_s}))
        if self.claim_errors:
            raise self.claim_errors.pop(0)
        return self.tasks.pop(0) if self.tasks else None

    def heartbeat(self, capabilities, version, state):
        self.calls.append(("heartbeat", {"capabilities": capabilities, "state": state}))

    def task_heartbeat(self, task_id, progress, stage, stage_code=None, *, attempt=None):
        self.calls.append(("task_heartbeat", {"progress": progress, "stage": stage, "stage_code": stage_code, "attempt": attempt}))
        if self.heartbeat_error:
            raise self.heartbeat_error
        return "2026-09-29T12:06:00Z"

    def complete(self, task_id, outputs, meta=None, *, attempt=None):
        self.calls.append(("complete", {"outputs": outputs, "meta": meta, "attempt": attempt}))
        if self.complete_errors:
            raise self.complete_errors.pop(0)

    def fail(self, task_id, error, retryable, *, attempt=None):
        self.calls.append(("fail", {"task_id": task_id, "error": error, "retryable": retryable, "attempt": attempt}))
        return retryable

    def download(self, url, dest: Path, *, check_abort=None):
        self.calls.append(("download", url))
        dest.write_bytes(b"input")
        return dest

    def upload(self, url, path: Path, content_type, *, check_abort=None):
        self.calls.append(("upload", {"url": url, "content_type": content_type, "size": path.stat().st_size}))

    def named(self, name: str) -> list[Any]:
        return [body for call, body in self.calls if call == name]


class FakeProber:
    def __init__(self, probe: Probe):
        self.value = probe

    def probe(self) -> Probe:
        return self.value


READY = Probe(comfy_up=True, ffmpeg=True, chrome=True, vram=VramStatus(12227, 1000, 500), paused=False)


def writes_outputs(delay: float = 0.0):
    def runner(ctx: StepContext) -> StepResult:
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            ctx.reporter.check_abort()
            time.sleep(0.01)
        ctx.reporter.stage("render", 0.5, code="compose")
        name = "keyframe" if ctx.task_input.kind == "keyframe" else "clip"
        out = ctx.work_dir / f"{name}.bin"
        out.write_bytes(b"x" * 10)
        return StepResult(files={name: out}, meta={"model": "fake", "duration_s": 3.5})

    return runner


def raises(exc: Exception):
    def runner(ctx: StepContext) -> StepResult:
        raise exc

    return runner


def make_worker(config, client, runner, probe: Probe = READY) -> Worker:
    return Worker(config, client, FakeProber(probe), runner=runner, version="0.1.0-test")


def test_happy_path_downloads_renders_uploads_and_completes(config):
    client = FakeClient([clip_task()])
    worker = make_worker(config, client, writes_outputs(delay=0.2))
    assert worker.run_once() == "done"
    assert client.named("download") == ["https://media.example/get/kf.png?sig=secret"]
    upload = client.named("upload")[0]
    assert upload["content_type"] == "video/mp4" and upload["url"].startswith("https://media.example/put/clip.mp4")
    complete = client.named("complete")[0]
    assert complete["outputs"] == {"clip": clip_task()["outputs"]["clip"]["key"]}
    assert complete["meta"]["model"] == "fake" and "render_s" in complete["meta"]
    assert client.named("task_heartbeat"), "the lease thread must heartbeat while the step runs"
    assert not client.named("fail")
    assert not any((config.work_dir).iterdir()), "work dirs are removed after the task"
    # Every lease call names the attempt it belongs to, so a stale process cannot touch a newer one.
    assert complete["attempt"] == 1
    assert all(beat["attempt"] == 1 for beat in client.named("task_heartbeat"))


def test_claim_advertises_all_capabilities_when_ready(config):
    client = FakeClient([None])
    assert make_worker(config, client, writes_outputs()).run_once() == "idle"
    claim = client.named("claim")[0]
    assert claim["capabilities"] == ["comfyui", "ffmpeg", "chrome"] and claim["state"] == "online"
    assert claim["wait_s"] == config.claim_wait_s


def test_lease_lost_aborts_the_step_and_discards_the_work(config):
    client = FakeClient([clip_task()])
    client.heartbeat_error = LeaseLost(409, "lease_lost", "gone")
    observed = {}

    def runner(ctx: StepContext) -> StepResult:
        deadline = time.monotonic() + 5
        try:
            while time.monotonic() < deadline:
                ctx.reporter.check_abort()
                time.sleep(0.01)
        except TaskAborted as exc:
            observed["reason"] = exc.reason
            raise
        raise AssertionError("step was not aborted")

    assert make_worker(config, client, runner).run_once() == "aborted"
    assert observed["reason"] == "lease lost"
    assert not client.named("fail") and not client.named("complete") and not client.named("upload")


@pytest.mark.parametrize(
    ("exc", "retryable"),
    [
        (StepError("no green screen", retryable=False), False),
        (ComfyError("ComfyUI OOM at KSampler", retryable=True), True),
        (RuntimeError("bug"), False),
        (RuntimeError("CUDA error: out of memory"), True),
        (ConnectionError("connection refused"), True),
    ],
)
def test_failures_are_classified(config, exc, retryable):
    client = FakeClient([keyframe_task()])
    assert make_worker(config, client, raises(exc)).run_once() == "failed"
    fail = client.named("fail")[0]
    assert fail["retryable"] is retryable and fail["task_id"] == TASK_ID
    assert fail["attempt"] == 1


def test_invalid_claimed_task_is_failed_permanently(config):
    raw = keyframe_task()
    raw["input"]["scene"]["kind"] = "hologram"
    client = FakeClient([raw])
    assert make_worker(config, client, writes_outputs()).run_once() == "invalid"
    fail = client.named("fail")[0]
    assert fail["retryable"] is False and fail["error"].startswith("invalid task")


def test_missing_output_from_the_step_is_a_failure(config):
    client = FakeClient([keyframe_task()])
    runner = lambda ctx: StepResult(files={}, meta={})  # noqa: E731
    assert make_worker(config, client, runner).run_once() == "failed"
    assert client.named("fail")[0]["retryable"] is False
    assert not client.named("upload")


def test_output_missing_triggers_one_reupload(config):
    client = FakeClient([keyframe_task()])
    client.complete_errors = [OutputMissing(422, "output_missing", "keyframe")]
    worker = make_worker(config, client, lambda ctx: _keyframe_result(ctx))
    assert worker.run_once() == "done"
    assert len(client.named("upload")) == 2 and len(client.named("complete")) == 2


def _keyframe_result(ctx: StepContext) -> StepResult:
    out = ctx.work_dir / "keyframe.png"
    out.write_bytes(b"png")
    return StepResult(files={"keyframe": out})


def test_pause_file_stops_claiming_and_reports_paused(config, tmp_path):
    config = config.with_overrides(ffmpeg=sys.executable, ffprobe=sys.executable, chrome=sys.executable)
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.pause_file.touch()

    class DownComfy:
        def system_stats(self):
            return None

    client = FakeClient([keyframe_task()])
    worker = Worker(config, client, Prober(config, DownComfy()), runner=writes_outputs())
    assert worker.run_once() == "paused"
    assert not client.named("claim")
    assert client.named("heartbeat")[0]["state"] == "paused"

    config.pause_file.unlink()
    assert worker.run_once() == "done"
    assert client.named("claim")[0]["capabilities"] == ["ffmpeg", "chrome"], "no comfyui while ComfyUI is down"


def test_busy_gpu_drops_comfyui_and_claims_as_gpu_busy(config):
    busy = Probe(comfy_up=True, ffmpeg=True, chrome=True, vram=VramStatus(12227, 10842, 0), paused=False)
    client = FakeClient([None])
    worker = make_worker(config, client, writes_outputs(), busy)
    assert worker.run_once() == "idle"
    claim = client.named("claim")[0]
    assert claim["capabilities"] == ["ffmpeg", "chrome"] and claim["state"] == "gpu_busy"


def test_vram_held_by_comfyui_itself_does_not_count_as_busy(config):
    own = Probe(comfy_up=True, ffmpeg=True, chrome=True, vram=VramStatus(12227, 11500, 11000), paused=False)
    client = FakeClient([None])
    make_worker(config, client, writes_outputs(), own).run_once()
    assert "comfyui" in client.named("claim")[0]["capabilities"]


def test_claim_state_falls_back_to_online_when_rejected(config):
    busy = Probe(comfy_up=True, ffmpeg=True, chrome=True, vram=VramStatus(12227, 10842, 0), paused=False)
    client = FakeClient([None, None])
    client.claim_errors = [ApiError(422, "validation", "state")]
    worker = make_worker(config, client, writes_outputs(), busy)
    assert worker.run_once() == "idle"
    states = [c["state"] for c in client.named("claim")]
    assert states == ["gpu_busy", "online"]
    assert client.named("heartbeat")[-1]["state"] == "gpu_busy"


def test_no_ffmpeg_means_no_claim_and_throttled_idle_heartbeats(config):
    blocked = Probe(comfy_up=False, ffmpeg=False, chrome=True, vram=None, paused=False)
    client = FakeClient()
    now = [100.0]
    worker = Worker(config.with_overrides(heartbeat_interval_s=30), client, FakeProber(blocked),
                    runner=writes_outputs(), clock=lambda: now[0])
    assert worker.run_once() == "blocked"
    assert worker.run_once() == "blocked"
    assert len(client.named("heartbeat")) == 1
    now[0] += 31
    worker.run_once()
    assert len(client.named("heartbeat")) == 2
    assert not client.named("claim")


def test_stop_request_aborts_and_fails_retryable(config):
    client = FakeClient([clip_task()])
    worker = make_worker(config, client, writes_outputs(delay=5))

    def runner(ctx):
        worker.request_stop()
        return writes_outputs(delay=5)(ctx)

    worker.runner = runner
    assert worker.run_once() == "aborted"
    fail = client.named("fail")[0]
    assert fail["retryable"] is True and fail["error"] == "worker stopped"
    assert worker.run_once() == "stopping"


def test_unauthorized_claim_propagates_to_the_backoff(config):
    client = FakeClient()
    client.claim_errors = [Unauthorized(401, "unauthorized", "no")]
    with pytest.raises(Unauthorized):
        make_worker(config, client, writes_outputs()).run_once()


def test_bounded_meta_keeps_essentials_within_4kib():
    meta = {"duration_s": 3.5, "width": 1080, "model": "m", "debug": "x" * 5000, "other": 1, "obj": object()}
    bounded = bounded_meta(meta)
    assert bounded == {"duration_s": 3.5, "width": 1080, "model": "m", "other": 1}
