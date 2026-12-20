"""Remote image adapter (httpx.MockTransport) and the remote keyframe path."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image

from conftest import PROJECT, scene
from media_worker.config import config_from_dict
from media_worker.errors import StepError, TaskAborted
from media_worker.imaging import generation_size
from media_worker.protocol import Canvas, parse_task_input
from media_worker.remote_image import RemoteImageClient, usage_meta
from media_worker.steps import NullReporter, StepContext, run_step
from test_screen_track import GREEN, LAPTOP, _big, device_scene, texture

KEY = "key-proj-" + "K3y" * 16
PROMPT = "A person at a desk in a bright office, photorealistic"


def png_bytes(width: int = 64, height: int = 96, colour: tuple[int, int, int] = (40, 90, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buf, format="PNG")
    return buf.getvalue()


def ok_response(png: bytes, usage: dict | None = None) -> httpx.Response:
    body: dict = {"created": 1, "data": [{"b64_json": base64.b64encode(png).decode()}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def error_response(status: int, code: str | None, message: str, err_type: str = "invalid_request_error") -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "type": err_type, "message": message, "param": None}})


class Recorder:
    """MockTransport handler serving prepared responses in order and recording the requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(request) if callable(item) else item


def make_client(handler, **kwargs) -> tuple[RemoteImageClient, list[float]]:
    sleeps: list[float] = []
    client = RemoteImageClient(KEY, model="image-model-1", quality="high", base_url="https://remote.test/v1",
                               transport=httpx.MockTransport(handler), sleep=sleeps.append, **kwargs)
    return client, sleeps


# ----- adapter ----------------------------------------------------------------------------------------


def test_success_decodes_the_png_and_sends_the_documented_request():
    png = png_bytes()
    handler = Recorder(ok_response(png, {"total_tokens": 6300, "input_tokens": 60, "output_tokens": 6240}))
    client, sleeps = make_client(handler)
    result = client.generate(PROMPT, 1088, 1920)
    assert result.png == png and result.model == "image-model-1"
    assert result.total_tokens == 6300
    assert usage_meta(result.usage) == {"remote_total_tokens": 6300, "remote_input_tokens": 60, "remote_output_tokens": 6240}
    (request,) = handler.requests
    assert request.method == "POST" and str(request.url) == "https://remote.test/v1/images/generations"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {"model": "image-model-1", "prompt": PROMPT, "size": "1088x1920",
                                           "quality": "high", "n": 1, "output_format": "png"}
    assert sleeps == []


def test_rate_limit_and_server_errors_are_retried_with_backoff():
    png = png_bytes()
    handler = Recorder(error_response(429, "rate_limit_exceeded", "Rate limit reached", "requests"),
                       httpx.ConnectError("boom"), error_response(502, None, "bad gateway", "server_error"),
                       ok_response(png))
    client, sleeps = make_client(handler)
    assert client.generate(PROMPT, 1088, 1360).png == png
    assert len(handler.requests) == 4
    assert sum(sleeps) > 0


def test_retry_after_header_is_honoured_up_to_a_cap():
    handler = Recorder(httpx.Response(429, headers={"Retry-After": "7"}, json={"error": {"code": "rate_limit_exceeded"}}),
                       ok_response(png_bytes()))
    client, sleeps = make_client(handler)
    client.generate(PROMPT, 1088, 1360)
    assert sum(sleeps) == pytest.approx(7.0)


def test_exhausted_retries_fail_retryable():
    handler = Recorder(*[error_response(503, None, "overloaded", "server_error") for _ in range(3)])
    client, _ = make_client(handler, max_retries=2)
    with pytest.raises(StepError) as info:
        client.generate(PROMPT, 1088, 1360)
    assert info.value.retryable and "after 3 attempts" in str(info.value) and "503" in str(info.value)


def test_client_errors_fail_at_once_without_the_key_or_the_prompt():
    message = (f"Your request was rejected by the safety system. Prompt: {PROMPT}. Key {KEY[:12]}***{KEY[-4:]} "
               + "x" * 400)
    handler = Recorder(error_response(400, "moderation_blocked", message))
    client, sleeps = make_client(handler)
    with pytest.raises(StepError) as info:
        client.generate(PROMPT, 1088, 1920)
    text = str(info.value)
    assert not info.value.retryable
    assert text.startswith("remote image 400 moderation_blocked: Your request was rejected")
    assert KEY not in text and KEY[:12] not in text and PROMPT not in text
    assert len(text) < 260
    assert len(handler.requests) == 1 and sleeps == []


@pytest.mark.parametrize(("status", "code", "err_type"), [(401, "invalid_api_key", "invalid_request_error"),
                                                          (403, None, "permission_error"),
                                                          (429, "insufficient_quota", "insufficient_quota")])
def test_auth_and_quota_errors_are_not_retryable(status, code, err_type):
    handler = Recorder(error_response(status, code, f"Incorrect API key provided: {KEY}", err_type))
    client, _ = make_client(handler)
    with pytest.raises(StepError) as info:
        client.generate(PROMPT, 1088, 1920)
    assert not info.value.retryable
    assert f"{status} {code or err_type}" in str(info.value)
    assert KEY not in str(info.value) and "K3yK3y" not in str(info.value)
    assert len(handler.requests) == 1


def test_malformed_success_is_retryable():
    handler = Recorder(httpx.Response(200, json={"data": [{"url": "https://x"}]}))
    client, _ = make_client(handler)
    with pytest.raises(StepError) as info:
        client.generate(PROMPT, 1088, 1920)
    assert info.value.retryable


def test_abort_is_checked_between_attempts():
    handler = Recorder(error_response(500, None, "oops", "server_error"), ok_response(png_bytes()))
    client, _ = make_client(handler)
    calls = []

    def check_abort():
        calls.append(1)
        if len(calls) > 1:
            raise TaskAborted("lease lost")

    with pytest.raises(TaskAborted):
        client.generate(PROMPT, 1088, 1920, check_abort=check_abort)
    assert len(handler.requests) == 1


def test_repr_hides_the_key():
    client, _ = make_client(Recorder())
    assert KEY not in repr(client) and "K3y" not in repr(client)


def test_from_config_needs_a_key():
    cfg = config_from_dict({"api_base_url": "http://localhost"}, require_token=False)
    assert RemoteImageClient.from_config(cfg) is None
    cfg = config_from_dict({"api_base_url": "http://localhost", "models": {"remote_image_quality": "medium"}},
                           env={"MEDIA_WORKER_REMOTE_IMAGE_KEY": KEY}, require_token=False)
    client = RemoteImageClient.from_config(cfg)
    assert client is not None and client.quality == "medium" and client.model == "image-model-1"


# ----- keyframe step -----------------------------------------------------------------------------------


class NoComfy:
    def run(self, *_args, **_kwargs):
        raise AssertionError("remote keyframes must not use ComfyUI")


def test_generation_size_follows_the_project_choice():
    cfg = config_from_dict({"api_base_url": "http://localhost"}, require_token=False)
    assert generation_size(Canvas(1080, 1920), cfg.models, "remote") == (1088, 1920)
    assert generation_size(Canvas(1080, 1350), cfg.models, "remote") == (1088, 1360)
    assert generation_size(Canvas(1920, 1080), cfg.models, "remote") == (1920, 1088)
    assert generation_size(Canvas(1080, 1920), cfg.models, "local") == (928, 1664)


def _remote_ctx(tmp_path: Path, handler, *, scene_overrides: dict | None = None, canvas=(1080, 1920),
             with_remote: bool = True) -> StepContext:
    cfg = config_from_dict({"api_base_url": "http://localhost", "work_dir": str(tmp_path)},
                           env={"MEDIA_WORKER_REMOTE_IMAGE_KEY": KEY}, require_token=False)
    task_input = {"project": {**PROJECT, "keyframe_model": "remote"},
                  "canvas": {"width": canvas[0], "height": canvas[1]}, "fps": 30, "seed": 100,
                  "scene": scene(**(scene_overrides or {})), "scene_index": 0, "scene_count": 1}
    remote = None
    if with_remote:
        remote = RemoteImageClient.from_config(cfg, transport=httpx.MockTransport(handler), sleep=lambda _s: None)
    return StepContext(task_id="t", task_input=parse_task_input("keyframe", task_input), inputs={}, work_dir=tmp_path,
                       config=cfg, reporter=NullReporter(), comfy=NoComfy(), remote=remote)  # type: ignore[arg-type]


def test_remote_generated_keyframe_goes_through_remote_and_is_canvas_sized(tmp_path: Path):
    handler = Recorder(ok_response(png_bytes(1088, 1360), {"total_tokens": 4200}))
    ctx = _remote_ctx(tmp_path, handler, canvas=(1080, 1350))
    result = run_step(ctx)
    body = json.loads(handler.requests[0].content)
    assert body["size"] == "1088x1360" and body["quality"] == "high"
    assert body["prompt"].startswith("A person at a desk in a bright office.")
    with Image.open(result.files["keyframe"]) as img:
        assert img.size == (1080, 1350) and img.mode == "RGB"
    meta = result.meta
    assert meta["model"] == "image-model-1" and meta["keyframe_model"] == "remote"
    assert (meta["gen_width"], meta["gen_height"]) == (1088, 1360)
    assert (meta["width"], meta["height"]) == (1080, 1350)
    assert meta["remote_total_tokens"] == 4200
    assert any("image-model-1 keyframe" in stage for stage in ctx.reporter.stages)


def _png_of(frame_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", frame_bgr)
    assert ok
    return buf.tobytes()


def test_remote_device_keyframe_still_retries_until_the_screen_is_clean(tmp_path: Path):
    handler = Recorder(ok_response(_png_of(_big(device_scene(LAPTOP, GREEN, blob=True))), {"total_tokens": 100}),
                       ok_response(_png_of(_big(device_scene(LAPTOP, GREEN))), {"total_tokens": 150}))
    ctx = _remote_ctx(tmp_path, handler, scene_overrides={"kind": "device_screen", "device": "laptop", "asset_id": "asset-1"})
    result = run_step(ctx)
    assert len(handler.requests) == 2
    meta = result.meta
    assert meta["screen_detected"] and meta["screen_attempts"] == 2
    assert meta["remote_total_tokens"] == 250, "every billed attempt counts"
    quad = np.array(meta["screen_quad"])
    assert quad.shape == (4, 2) and np.abs(quad - LAPTOP * 3).max() < 12
    assert cv2.imread(str(result.files["keyframe"])).shape == (1920, 1080, 3)
    assert "screen" in json.loads(handler.requests[0].content)["prompt"].lower()


def test_remote_device_keyframe_without_a_screen_fails_retryable(tmp_path: Path):
    empty = ok_response(_png_of(_big(texture())))
    handler = Recorder(empty, empty, empty)
    ctx = _remote_ctx(tmp_path, handler, scene_overrides={"kind": "device_screen", "device": "laptop", "asset_id": "asset-1"})
    with pytest.raises(StepError) as info:
        run_step(ctx)
    assert info.value.retryable and len(handler.requests) == 3
    assert "attempt 1:" in str(info.value)


def test_remote_content_policy_rejection_stops_the_device_retries(tmp_path: Path):
    handler = Recorder(error_response(400, "moderation_blocked", "rejected by the safety system"))
    ctx = _remote_ctx(tmp_path, handler, scene_overrides={"kind": "device_screen", "device": "laptop", "asset_id": "asset-1"})
    with pytest.raises(StepError) as info:
        run_step(ctx)
    assert not info.value.retryable and len(handler.requests) == 1


def test_remote_keyframe_without_an_remote_client_is_a_clear_permanent_error(tmp_path: Path):
    ctx = _remote_ctx(tmp_path, Recorder(), with_remote=False)
    with pytest.raises(StepError) as info:
        run_step(ctx)
    assert not info.value.retryable and "remote image" in str(info.value)


# ----- reference image edits ---------------------------------------------------------------------------


def multipart(request: httpx.Request) -> tuple[dict[str, str], dict[str, tuple[str, str, bytes]]]:
    """(form fields, files as (filename, content type, bytes)) of a multipart/form-data request."""
    ctype = request.headers["content-type"]
    assert ctype.startswith("multipart/form-data; boundary=")
    boundary = ctype.split("boundary=", 1)[1].encode()
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, str, bytes]] = {}
    for part in request.read().split(b"--" + boundary)[1:]:
        if part.startswith(b"--"):
            break
        part = part[2:] if part.startswith(b"\r\n") else part
        part = part[:-2] if part.endswith(b"\r\n") else part
        head, _, body = part.partition(b"\r\n\r\n")
        headers = head.decode()
        name = re.search(r'name="([^"]+)"', headers)
        assert name is not None
        filename = re.search(r'filename="([^"]+)"', headers)
        if filename:
            content_type = re.search(r"Content-Type: (\S+)", headers)
            files[name.group(1)] = (filename.group(1), content_type.group(1) if content_type else "", body)
        else:
            fields[name.group(1)] = body.decode()
    return fields, files


def rgba_logo_png(width: int = 48, height: int = 24) -> bytes:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    img.paste((255, 120, 0, 255), (8, 4, 40, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_edit_sends_a_multipart_request_with_the_reference():
    png, ref = png_bytes(), rgba_logo_png()
    handler = Recorder(ok_response(png, {"total_tokens": 7000}))
    client, sleeps = make_client(handler, input_fidelity="high")
    result = client.edit(PROMPT, ref, 1088, 1920)
    assert result.png == png and result.total_tokens == 7000
    (request,) = handler.requests
    assert request.method == "POST" and str(request.url) == "https://remote.test/v1/images/edits"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    fields, files = multipart(request)
    assert fields == {"model": "image-model-1", "prompt": PROMPT, "size": "1088x1920", "quality": "high",
                      "n": "1", "output_format": "png", "input_fidelity": "high"}
    assert files == {"image[]": ("reference.png", "image/png", ref)}
    assert sleeps == []


def test_edit_omits_input_fidelity_when_empty():
    handler = Recorder(ok_response(png_bytes()))
    client, _ = make_client(handler, input_fidelity="")
    client.edit(PROMPT, rgba_logo_png(), 1088, 1360)
    fields, files = multipart(handler.requests[0])
    assert "input_fidelity" not in fields and "image[]" in files


def test_edit_retries_server_errors_and_resends_the_reference():
    ref = rgba_logo_png()
    handler = Recorder(error_response(502, None, "bad gateway", "server_error"), httpx.ConnectError("boom"),
                       ok_response(png_bytes()))
    client, sleeps = make_client(handler)
    client.edit(PROMPT, ref, 1088, 1920)
    assert len(handler.requests) == 3 and sum(sleeps) > 0
    for request in handler.requests:
        assert multipart(request)[1]["image[]"][2] == ref


def test_edit_exhausted_retries_fail_retryable():
    handler = Recorder(*[error_response(500, None, "oops", "server_error") for _ in range(2)])
    client, _ = make_client(handler, max_retries=1)
    with pytest.raises(StepError) as info:
        client.edit(PROMPT, rgba_logo_png(), 1088, 1920)
    assert info.value.retryable and "remote image edit failed after 2 attempts" in str(info.value)


def test_edit_client_errors_fail_at_once_without_the_key_or_the_prompt():
    message = f"Invalid image for prompt {PROMPT} with key {KEY}"
    handler = Recorder(error_response(400, "invalid_image", message))
    client, sleeps = make_client(handler)
    with pytest.raises(StepError) as info:
        client.edit(PROMPT, rgba_logo_png(), 1088, 1920)
    text = str(info.value)
    assert not info.value.retryable and text.startswith("remote image edit 400 invalid_image:")
    assert KEY not in text and "K3yK3y" not in text and PROMPT not in text
    assert len(handler.requests) == 1 and sleeps == []


def test_edit_rejects_a_non_png_reference_before_any_request():
    handler = Recorder()
    client, _ = make_client(handler)
    with pytest.raises(ValueError):
        client.edit(PROMPT, b"GIF89a....", 1088, 1920)
    assert handler.requests == []


def test_from_config_passes_the_input_fidelity():
    cfg = config_from_dict({"api_base_url": "http://localhost", "models": {"remote_image_input_fidelity": "low"}},
                           env={"MEDIA_WORKER_REMOTE_IMAGE_KEY": KEY}, require_token=False)
    client = RemoteImageClient.from_config(cfg)
    assert client is not None and client.input_fidelity == "low"


class ComfyCalled(Exception):
    pass


class RoutingComfy:
    def run(self, *_args, **_kwargs):
        raise ComfyCalled()

    def close(self):
        return None


def _scene_ctx(tmp_path: Path, handler, *, keyframe_model: str = "local", asset: Path | None = None,
               with_remote: bool = True, scene_overrides: dict | None = None) -> StepContext:
    cfg = config_from_dict({"api_base_url": "http://localhost", "work_dir": str(tmp_path)},
                           env={"MEDIA_WORKER_REMOTE_IMAGE_KEY": KEY}, require_token=False)
    overrides = {"asset_id": "asset-logo" if asset else None,
                 "prompt": "A wall with a poster showing the logo from the reference image",
                 **(scene_overrides or {})}
    task_input = {"project": {**PROJECT, "keyframe_model": keyframe_model}, "canvas": {"width": 1080, "height": 1920},
                  "fps": 30, "seed": 7, "scene": scene(**overrides), "scene_index": 0, "scene_count": 1,
                  "asset": {"id": "asset-logo", "kind": "image", "content_type": "image/png"} if asset else None}
    remote = None
    if with_remote:
        remote = RemoteImageClient.from_config(cfg, transport=httpx.MockTransport(handler), sleep=lambda _s: None)
    return StepContext(task_id="t", task_input=parse_task_input("keyframe", task_input),
                       inputs={"asset": asset} if asset else {}, work_dir=tmp_path, config=cfg, reporter=NullReporter(),
                       comfy=RoutingComfy(), remote=remote)  # type: ignore[arg-type]


def _logo_file(tmp_path: Path) -> Path:
    path = tmp_path / "logo.png"
    path.write_bytes(rgba_logo_png())
    return path


@pytest.mark.parametrize("keyframe_model", ["local", "remote"])
def test_generated_with_an_asset_is_a_remote_edit_whatever_the_project_chose(tmp_path: Path, keyframe_model: str):
    handler = Recorder(ok_response(png_bytes(1088, 1920), {"total_tokens": 5000, "input_tokens": 800}))
    ctx = _scene_ctx(tmp_path, handler, keyframe_model=keyframe_model, asset=_logo_file(tmp_path))
    result = run_step(ctx)
    (request,) = handler.requests
    assert request.url.path == "/v1/images/edits"
    fields, files = multipart(request)
    assert fields["size"] == "1088x1920" and "input_fidelity" not in fields
    assert fields["prompt"].startswith("A wall with a poster showing the logo from the reference image.")
    assert fields["prompt"].endswith("It is the only logo or text in the image.")
    _name, content_type, ref = files["image[]"]
    assert content_type == "image/png"
    with Image.open(io.BytesIO(ref)) as img:
        assert img.mode == "RGBA" and img.getpixel((0, 0))[3] == 0, "the logo keeps its transparency"
    with Image.open(result.files["keyframe"]) as img:
        assert img.size == (1080, 1920) and img.mode == "RGB"
    meta = result.meta
    assert meta["reference"] is True and meta["keyframe_model"] == "remote"
    assert meta["model"] == "image-model-1"
    assert meta["remote_total_tokens"] == 5000 and meta["remote_input_tokens"] == 800
    assert (meta["gen_width"], meta["gen_height"]) == (1088, 1920)
    assert "prepare" in ctx.reporter.stage_codes


def test_generated_with_an_asset_but_no_remote_client_fails_permanently(tmp_path: Path):
    ctx = _scene_ctx(tmp_path, Recorder(), asset=_logo_file(tmp_path), with_remote=False)
    with pytest.raises(StepError) as info:
        run_step(ctx)
    assert not info.value.retryable and "reference image needs the remote_image capability" in str(info.value)


def test_generated_without_an_asset_keeps_the_project_choice(tmp_path: Path):
    ctx = _scene_ctx(tmp_path, Recorder())
    with pytest.raises(ComfyCalled):
        run_step(ctx)
    handler = Recorder(ok_response(png_bytes(1088, 1920)))
    result = run_step(_scene_ctx(tmp_path, handler, keyframe_model="remote"))
    (request,) = handler.requests
    assert request.url.path == "/v1/images/generations"
    assert "reference image" not in json.loads(request.content)["prompt"].split(".", 1)[1]
    assert "reference" not in result.meta


def test_device_screen_keyframe_ignores_the_asset_input(tmp_path: Path):
    handler = Recorder(ok_response(_png_of(_big(device_scene(LAPTOP, GREEN)))))
    ctx = _scene_ctx(tmp_path, handler, keyframe_model="remote", asset=_logo_file(tmp_path),
                     scene_overrides={"kind": "device_screen", "device": "laptop", "prompt": "A laptop on a desk"})
    result = run_step(ctx)
    assert handler.requests[0].url.path == "/v1/images/generations"
    assert "reference" not in result.meta and result.meta["screen_detected"]


def test_render_local_runs_a_reference_keyframe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]):
    from media_worker import __main__ as cli

    handler = Recorder(ok_response(png_bytes(1088, 1920), {"total_tokens": 10}))
    remote = RemoteImageClient(KEY, model="image-model-1", quality="high", base_url="https://remote.test/v1",
                               transport=httpx.MockTransport(handler), sleep=lambda _s: None)
    monkeypatch.setattr(cli, "_adapters", lambda _config: (RoutingComfy(), object(), remote))
    task = {"kind": "keyframe", "input": {"project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30,
                                          "seed": 1, "scene": scene(asset_id="asset-logo")}}
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(task))
    out = tmp_path / "out"
    code = cli.main(["render-local", str(task_path), "--input", f"asset={_logo_file(tmp_path)}", "--out", str(out)])
    assert code == 0
    assert handler.requests[0].url.path == "/v1/images/edits"
    stdout = capsys.readouterr().out
    report = json.loads(stdout[stdout.index("\n{") + 1:])
    assert report["meta"]["reference"] is True and report["meta"]["keyframe_model"] == "remote"
    with Image.open(report["outputs"]["keyframe"]) as img:
        assert img.size == (1080, 1920)
