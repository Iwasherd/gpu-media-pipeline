from __future__ import annotations

import json

import httpx
import pytest

from media_worker.comfy import ComfyClient, execution_failure
from media_worker.config import ModelConfig
from media_worker.errors import ComfyError, TaskAborted
from media_worker.graphs import FAMILY_IMAGE, FAMILY_VIDEO, zimage_txt2img

GRAPH = zimage_txt2img("x", width=64, height=64, seed=1, models=ModelConfig())


class FakeComfy:
    def __init__(self, history_after: int = 2, entry: dict | None = None, submit_status: int = 200):
        self.requests: list[tuple[str, str, object]] = []
        self.history_after = history_after
        self.polls = 0
        self.entry = entry or {"status": {"status_str": "success", "messages": []},
                               "outputs": {"10": {"images": [{"filename": "a.png", "subfolder": "", "type": "temp"}]}}}
        self.submit_status = submit_status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content and request.headers.get("content-type") == "application/json" else None
        self.requests.append((request.method, request.url.path, body))
        path = request.url.path
        if path == "/prompt":
            if self.submit_status == 400:
                return httpx.Response(400, json={"error": {"message": "Prompt outputs failed validation"},
                                                 "node_errors": {"1": {"class_type": "UNETLoader", "errors": [
                                                     {"message": "Value not in list", "details": "unet_name: missing.safetensors"}]}}})
            return httpx.Response(200, json={"prompt_id": "p-1"})
        if path == "/history/p-1":
            self.polls += 1
            return httpx.Response(200, json={"p-1": self.entry} if self.polls > self.history_after else {})
        if path == "/queue" and request.method == "GET":
            return httpx.Response(200, json={"queue_running": [[0, "p-1"]], "queue_pending": []})
        return httpx.Response(200, json={})

    def paths(self, method: str | None = None) -> list[str]:
        return [p for m, p, _ in self.requests if method is None or m == method]


def client(fake: FakeComfy) -> ComfyClient:
    return ComfyClient("http://127.0.0.1:8188", transport=httpx.MockTransport(fake), sleep=lambda _s: None)


def test_run_polls_history_and_returns_output_images():
    fake = FakeComfy()
    progress = []
    prompt_id, refs = client(fake).run(GRAPH, family=FAMILY_IMAGE, on_progress=progress.append)
    assert prompt_id == "p-1"
    assert [r.filename for r in refs] == ["a.png"] and refs[0].type == "temp"
    submitted = next(b for m, p, b in fake.requests if p == "/prompt")
    assert submitted["prompt"] == GRAPH and submitted["client_id"].startswith("media-worker-")
    assert len(progress) == 2


def test_validation_error_is_not_retryable():
    with pytest.raises(ComfyError) as info:
        client(FakeComfy(submit_status=400)).run(GRAPH, family=FAMILY_IMAGE)
    assert info.value.retryable is False
    assert "missing.safetensors" in str(info.value)


def test_abort_interrupts_and_dequeues_only_our_prompt():
    fake = FakeComfy(history_after=10**6)
    calls = []

    def check_abort():
        calls.append(1)
        if len(calls) > 2:
            raise TaskAborted("lease lost")

    with pytest.raises(TaskAborted):
        client(fake).run(GRAPH, family=FAMILY_IMAGE, check_abort=check_abort)
    interrupt = [b for m, p, b in fake.requests if p == "/interrupt"]
    delete = [b for m, p, b in fake.requests if p == "/queue" and m == "POST"]
    assert interrupt == [{"prompt_id": "p-1"}]
    assert delete == [{"delete": ["p-1"]}]


def test_model_family_switch_frees_memory_once():
    fake = FakeComfy(history_after=0)
    c = client(fake)
    c.run(GRAPH, family=FAMILY_IMAGE)
    c.run(GRAPH, family=FAMILY_IMAGE)
    assert "/free" not in fake.paths()
    c.run(GRAPH, family=FAMILY_VIDEO)
    frees = [b for m, p, b in fake.requests if p == "/free"]
    assert frees == [{"unload_models": True, "free_memory": True}]


def test_execution_errors_are_classified():
    oom = execution_failure({"status": {"status_str": "error", "messages": [
        ["execution_start", {}],
        ["execution_error", {"node_type": "KSamplerAdvanced", "exception_type": "torch.OutOfMemoryError",
                             "exception_message": "CUDA out of memory. Tried to allocate 2 GiB"}]]}})
    assert oom is not None and oom.retryable and "OOM" in str(oom) and "KSamplerAdvanced" in str(oom)
    bad = execution_failure({"status": {"status_str": "error", "messages": [
        ["execution_error", {"node_type": "LoadImage", "exception_type": "FileNotFoundError",
                             "exception_message": "no such file"}]]}})
    assert bad is not None and not bad.retryable
    interrupted = execution_failure({"status": {"status_str": "error", "messages": [["execution_interrupted", {}]]}})
    assert interrupted is not None and interrupted.retryable
    assert execution_failure({"status": {"status_str": "success", "messages": []}}) is None


def test_failed_prompt_raises_from_run():
    entry = {"status": {"status_str": "error", "messages": [["execution_error", {
        "node_type": "VAEDecode", "exception_type": "RuntimeError", "exception_message": "CUDA error: illegal memory access"}]]},
        "outputs": {}}
    with pytest.raises(ComfyError) as info:
        client(FakeComfy(history_after=0, entry=entry)).run(GRAPH, family=FAMILY_IMAGE)
    assert info.value.retryable


def test_cleanup_only_touches_files_inside_the_comfyui_dir(tmp_path):
    from media_worker.comfy import ImageRef

    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "temp").mkdir(parents=True)
    (comfy_dir / "input" / "pipeline").mkdir(parents=True)
    temp_file = comfy_dir / "temp" / "ComfyUI_temp_1.png"
    temp_file.write_bytes(b"x")
    upload = comfy_dir / "input" / "pipeline" / "t-start.png"
    upload.write_bytes(b"x")
    outside = tmp_path / "keep.png"
    outside.write_bytes(b"x")
    fake = FakeComfy()
    c = ComfyClient("http://127.0.0.1:8188", comfyui_dir=comfy_dir, transport=httpx.MockTransport(fake))
    c.cleanup([ImageRef("ComfyUI_temp_1.png", "", "temp"), ImageRef("../../keep.png", "", "temp")], ["pipeline/t-start.png"], "p-1")
    assert not temp_file.exists() and not upload.exists() and outside.exists()
    assert ("POST", "/history", {"delete": ["p-1"]}) in fake.requests
