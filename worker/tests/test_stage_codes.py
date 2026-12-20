from __future__ import annotations

import ast
import json
import threading
from pathlib import Path

import httpx
import pytest

import media_worker
from conftest import TOKEN, clip_task
from media_worker.client import PipelineClient
from media_worker.loop import TaskReporter, Worker
from media_worker.protocol import STAGE_CODES, require_stage_code
from media_worker.steps import NullReporter
from test_loop import READY, FakeClient, FakeProber, writes_outputs

SRC = Path(media_worker.__file__).parent
BASE = "https://pipeline.example/api/worker"


def test_stage_codes_are_the_documented_set():
    assert STAGE_CODES == (
        "prepare", "keyframe", "template", "clip", "interpolate", "resize",
        "screen_replace", "compose", "music", "encode", "upload",
    )
    assert len(set(STAGE_CODES)) == len(STAGE_CODES)


def test_require_stage_code_accepts_known_and_rejects_unknown():
    for code in STAGE_CODES:
        assert require_stage_code(code) == code
    for bad in ("", "Prepare", "render", "unknown"):
        with pytest.raises(ValueError):
            require_stage_code(bad)


def test_null_reporter_records_codes_and_rejects_unknown():
    reporter = NullReporter()
    reporter.stage("render ui card", 0.4, code="template")
    assert reporter.stage_codes == ["template"] and reporter.stages == ["render ui card"]
    with pytest.raises(ValueError):
        reporter.stage("x", 0.1, code="bogus")
    assert reporter.stage_codes == ["template"]


def test_stage_requires_a_code_argument():
    with pytest.raises(TypeError):
        NullReporter().stage("x", 0.1)  # type: ignore[call-arg]


def _capture_bodies() -> tuple[list[dict], PipelineClient]:
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"lease_expires_at": "2026-09-29T12:06:00Z"})

    client = PipelineClient(BASE, TOKEN, transport=httpx.MockTransport(handler), media_transport=httpx.MockTransport(handler),
                          sleep=lambda _s: None)
    return bodies, client


def test_client_sends_stage_code_next_to_stage():
    bodies, client = _capture_bodies()
    client.task_heartbeat("t", 0.5, "wan i2v 81 frames", "clip")
    assert bodies[0] == {"progress": 0.5, "stage": "wan i2v 81 frames", "stage_code": "clip"}


def test_client_omits_stage_code_when_unset_and_rejects_unknown():
    bodies, client = _capture_bodies()
    client.task_heartbeat("t", 0.1, "claimed")
    assert "stage_code" not in bodies[0]
    with pytest.raises(ValueError):
        client.task_heartbeat("t", 0.1, "x", "bogus")
    assert len(bodies) == 1


def test_task_reporter_heartbeats_the_current_stage_code():
    client = FakeClient()
    reporter = TaskReporter(client, "task-1234", interval_s=60, stop_event=threading.Event())
    reporter.beat()
    reporter.stage("render ui card", 0.4, code="template")
    reporter.beat()
    beats = [payload for name, payload in client.calls if name == "task_heartbeat"]
    assert [b["stage_code"] for b in beats] == [None, "template"]
    assert beats[1]["stage"] == "render ui card"
    with pytest.raises(ValueError):
        reporter.stage("x", code="bogus")


def test_worker_reports_prepare_and_upload_codes(config):
    client = FakeClient([clip_task()])
    worker = Worker(config, client, FakeProber(READY), runner=writes_outputs(), version="0.1.0-test")
    seen: list[str] = []
    original = TaskReporter.stage

    def spy(self, text, progress=None, *, code):
        seen.append(code)
        return original(self, text, progress, code=code)

    TaskReporter.stage = spy  # type: ignore[method-assign]
    try:
        assert worker.run_once() == "done"
    finally:
        TaskReporter.stage = original  # type: ignore[method-assign]
    assert seen[0] == "prepare" and seen[-1] == "upload"
    assert set(seen) <= set(STAGE_CODES)


def _stage_calls() -> list[tuple[str, int, ast.Call]]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "stage":
                found.append((path.relative_to(SRC).as_posix(), node.lineno, node))
    return found


def test_every_stage_call_in_the_worker_uses_a_literal_valid_code():
    calls = _stage_calls()
    assert len(calls) >= 20, "the static scan must find the step and loop stage calls"
    for where, line, node in calls:
        codes = [kw.value for kw in node.keywords if kw.arg == "code"]
        assert len(codes) == 1, f"{where}:{line} stage() without code="
        value = codes[0]
        assert isinstance(value, ast.Constant) and value.value in STAGE_CODES, f"{where}:{line} invalid code {ast.dump(value)}"


def test_stage_codes_cover_every_step_module():
    used = {kw.value.value for _, _, node in _stage_calls() for kw in node.keywords if kw.arg == "code"}  # type: ignore[attr-defined]
    assert {"prepare", "keyframe", "template", "clip", "resize", "screen_replace", "compose", "music", "encode", "upload"} <= used
