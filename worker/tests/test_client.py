from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest

from conftest import TOKEN, keyframe_task
from media_worker.client import PipelineClient, backoff_delay, redact_url
from media_worker.errors import ApiError, LeaseLost, OutputMissing, TaskNotFound, TransientError, Unauthorized

BASE = "https://pipeline.example/api/worker"


def make_client(handler, media_handler=None, **kwargs) -> PipelineClient:
    return PipelineClient(
        BASE, TOKEN, transport=httpx.MockTransport(handler),
        media_transport=httpx.MockTransport(media_handler or handler), sleep=lambda _s: None, **kwargs,
    )


def error(status: int, code: str, message: str = "x") -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": message}})


def test_claim_sends_auth_and_body_and_parses_the_task():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=keyframe_task())

    task = make_client(handler).claim_task(["ffmpeg", "chrome"], "0.1.0", 20, "gpu_busy")
    assert seen["url"] == BASE + "/claim"
    assert seen["auth"] == f"Worker {TOKEN}"
    claim_key = seen["body"].pop("claim_key")
    assert claim_key and len(claim_key) <= 64
    assert seen["body"] == {"capabilities": ["ffmpeg", "chrome"], "version": "0.1.0", "wait_s": 20, "state": "gpu_busy"}
    assert task is not None and task.kind == "keyframe"


def test_a_retried_claim_resends_the_same_claim_key_and_a_new_call_gets_a_new_one():
    keys = []

    def handler(request):
        keys.append(json.loads(request.content)["claim_key"])
        if len(keys) == 1:
            raise httpx.ConnectError("response lost")
        return httpx.Response(204)

    client = make_client(handler)
    assert client.claim(["ffmpeg"], "0.1.0", 0) is None
    assert len(keys) == 2 and keys[0] == keys[1]
    assert client.claim(["ffmpeg"], "0.1.0", 0) is None
    assert keys[2] != keys[0]


def test_task_calls_carry_the_attempt_only_when_given():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if request.url.path.endswith("/fail"):
            return httpx.Response(200, json={"requeued": False})
        return httpx.Response(200, json={"lease_expires_at": "2026-09-29T12:06:00Z"})

    client = make_client(handler)
    client.task_heartbeat("t", 0.5, "s", attempt=2)
    client.complete("t", {"keyframe": "k"}, attempt=2)
    client.fail("t", "boom", False, attempt=2)
    assert [b["attempt"] for b in bodies] == [2, 2, 2]
    client.task_heartbeat("t", 0.5, "s")
    client.complete("t", {"keyframe": "k"})
    client.fail("t", "boom", False)
    assert all("attempt" not in b for b in bodies[3:])


def test_claim_204_means_no_task():
    assert make_client(lambda r: httpx.Response(204)).claim(["ffmpeg"], "0.1.0", 0) is None


def test_401_is_raised_immediately_without_retries():
    calls = []

    def handler(request):
        calls.append(request)
        return error(401, "unauthorized")

    with pytest.raises(Unauthorized):
        make_client(handler).heartbeat(["ffmpeg"], "0.1.0", "online")
    assert len(calls) == 1


def test_task_heartbeat_409_lease_lost_and_404():
    with pytest.raises(LeaseLost):
        make_client(lambda r: error(409, "lease_lost")).task_heartbeat("t", 0.5, "x")
    with pytest.raises(TaskNotFound):
        make_client(lambda r: error(404, "not_found")).task_heartbeat("t", 0.5, "x")


def test_409_with_another_code_is_a_plain_api_error():
    with pytest.raises(ApiError) as info:
        make_client(lambda r: error(409, "conflict")).task_heartbeat("t", 0.5, "x")
    assert not isinstance(info.value, LeaseLost)


def test_task_heartbeat_clamps_progress_and_truncates_stage():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"lease_expires_at": "2026-09-29T12:06:00Z"})

    lease = make_client(handler).task_heartbeat("t", 1.7, "s" * 200)
    assert lease == "2026-09-29T12:06:00Z"
    assert bodies[0]["progress"] == 1.0
    assert len(bodies[0]["stage"]) == 80


def test_complete_422_output_missing():
    with pytest.raises(OutputMissing):
        make_client(lambda r: error(422, "output_missing")).complete("t", {"keyframe": "k"})


def test_fail_returns_requeued_and_bounds_the_error():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"requeued": True})

    assert make_client(handler).fail("t", "e" * 5000, True) is True
    assert len(bodies[0]["error"]) == 2000 and bodies[0]["retryable"] is True


def test_5xx_and_network_errors_are_retried_then_transient():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom", request=request)
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={})

    make_client(handler).heartbeat(["ffmpeg"], "0.1.0", "online")
    assert len(calls) == 3

    with pytest.raises(TransientError):
        make_client(lambda r: httpx.Response(502), max_retries=2).heartbeat([], "0.1.0", "online")


def test_presigned_upload_has_no_auth_and_exact_content_type(tmp_path: Path):
    path = tmp_path / "keyframe.png"
    path.write_bytes(b"\x89PNG" + b"0" * 5000)
    seen = {}

    def media(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["headers"] = dict(request.headers)
        seen["body"] = request.read()
        return httpx.Response(200)

    make_client(lambda r: httpx.Response(500), media).upload("https://media.example/put?sig=1", path, "image/png")
    assert seen["method"] == "PUT"
    assert "authorization" not in {k.lower() for k in seen["headers"]}
    assert seen["headers"]["content-type"] == "image/png"
    assert seen["headers"]["content-length"] == str(path.stat().st_size)
    assert seen["body"] == path.read_bytes()


def test_download_streams_to_the_file(tmp_path: Path):
    def media(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, content=b"data" * 1000)

    dest = make_client(lambda r: httpx.Response(500), media).download("https://media.example/get?sig=1", tmp_path / "in.png")
    assert dest.read_bytes() == b"data" * 1000
    assert not (tmp_path / "in.png.part").exists()


def test_download_403_is_not_retried(tmp_path: Path):
    calls = []

    def media(request):
        calls.append(1)
        return httpx.Response(403)

    with pytest.raises(TransientError):
        make_client(lambda r: httpx.Response(500), media).download("https://media.example/get?sig=1", tmp_path / "x")
    assert len(calls) == 1


def test_secrets_never_reach_the_logs(tmp_path: Path, caplog):
    caplog.set_level(logging.DEBUG)
    calls = []

    def media(request):
        calls.append(1)
        return httpx.Response(500)

    client = make_client(lambda r: httpx.Response(503), media, max_retries=1)
    with pytest.raises(TransientError) as info:
        client.download("https://media.example/get?X-Amz-Signature=topsecret", tmp_path / "x")
    with pytest.raises(TransientError):
        client.heartbeat([], "0.1.0", "online")
    text = caplog.text + str(info.value) + repr(client)
    assert "topsecret" not in text
    assert TOKEN.split(".")[1] not in text


def test_redact_url_and_backoff():
    assert redact_url("https://media.example/a/b?sig=1&x=2") == "https://media.example/a/b"
    assert backoff_delay(0, jitter=0) == 0.5
    assert backoff_delay(10, jitter=0) == 30.0
