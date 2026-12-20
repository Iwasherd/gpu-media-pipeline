"""End to end on CPU: `Worker.run_once` with an in-memory pipeline API and the mock render backend.

A fake API serves claims and keeps uploads in memory, `MockComfy` / `MockRemoteImage` replace the GPU and the remote
image API, and ffmpeg / headless Chrome run for real. The chain keyframe -> clip -> compose feeds each task the files
the previous task uploaded. Run with `uv run pytest -m media`; skipped when ffmpeg or Chrome is missing.
"""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import CANVAS, PROJECT, PROJECT_ID, TOKEN, scene
from media_worker import media
from media_worker.backends import build_adapters
from media_worker.capabilities import Prober
from media_worker.config import Config, config_from_dict
from media_worker.loop import Worker
from media_worker.mock import MockComfy, MockRemoteImage, render_image, wants_green_screen

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
CHROME = os.environ.get("MEDIA_TEST_CHROME") or shutil.which("google-chrome") or shutil.which("chromium")

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(not (FFMPEG and FFPROBE and CHROME), reason="ffmpeg/ffprobe/chrome not installed"),
]


class FakeApi:
    """An in-memory pipeline: a task queue, an object store keyed by URL, and a record of what the worker did."""

    def __init__(self) -> None:
        self.queue: list[dict[str, Any]] = []
        self.store: dict[str, bytes] = {}
        self.claims: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []
        self.failed: list[dict[str, Any]] = []
        self.heartbeats = 0

    def claim(self, capabilities, version, wait_s, state="online"):
        self.claims.append({"capabilities": list(capabilities), "state": state})
        return self.queue.pop(0) if self.queue else None

    def heartbeat(self, capabilities, version, state):
        self.heartbeats += 1

    def task_heartbeat(self, task_id, progress, stage, stage_code=None, *, attempt=None):
        return "2030-01-01T00:00:00Z"

    def complete(self, task_id, outputs, meta=None, *, attempt=None):
        self.completed.append({"task_id": task_id, "outputs": outputs, "meta": meta})

    def fail(self, task_id, error, retryable, *, attempt=None):
        self.failed.append({"task_id": task_id, "error": error, "retryable": retryable})
        return retryable

    def download(self, url, dest: Path, *, check_abort=None):
        dest.write_bytes(self.store[url])
        return dest

    def upload(self, url, path: Path, content_type, *, check_abort=None):
        self.store[url] = path.read_bytes()


def make_config(tmp_path: Path) -> Config:
    return config_from_dict(
        {
            "api_base_url": "https://pipeline.example/api/worker",
            "state_dir": str(tmp_path / "state"),
            "work_dir": str(tmp_path / "work"),
            "heartbeat_interval_s": 0.05,
            "ffmpeg": FFMPEG,
            "ffprobe": FFPROBE,
            "chrome": CHROME,
            "backend": {"kind": "mock", "remote_image": "mock"},
            "render": {"x264_preset": "ultrafast", "end_card_cta": "Start", "footer_text": "example.com"},
        },
        env={"MEDIA_WORKER_TOKEN": TOKEN},
    )


class Rig:
    """A worker wired to a FakeApi and the mock backend."""

    def __init__(self, tmp_path: Path) -> None:
        self.config = make_config(tmp_path)
        self.api = FakeApi()
        self.comfy, chrome, self.remote = build_adapters(self.config, user_agent="media-worker-test")
        assert isinstance(self.comfy, MockComfy) and isinstance(self.remote, MockRemoteImage)
        self.worker = Worker(
            self.config, self.api, Prober(self.config, self.comfy), comfy=self.comfy, chrome=chrome, remote=self.remote,
            version="0.1.0-test",
        )
        self._n = 0

    def close(self) -> None:
        self.comfy.close()

    def put(self, name: str, data: bytes) -> str:
        url = f"https://store.example/get/{name}"
        self.api.store[url] = data
        return url

    def slot(self, task_id: str, name: str, file: str, content_type: str) -> dict[str, str]:
        key = f"renders/{PROJECT_ID}/{task_id}/a1/{file}"
        return {"key": key, "url": f"https://store.example/put/{key}", "content_type": content_type}

    def task(self, kind: str, task_input: dict[str, Any], inputs: dict[str, Any], outputs: dict[str, Any],
             scene_id: str | None = None) -> dict[str, Any]:
        self._n += 1
        return {
            "id": f"00000000-0000-4000-8000-{self._n:012d}", "kind": kind, "attempt": 1, "project_id": PROJECT_ID,
            "scene_id": scene_id, "lease_expires_at": "2030-01-01T00:00:00Z", "input": task_input, "inputs": inputs,
            "outputs": outputs,
        }

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        """Queue one task, run one worker cycle and return the completion the worker reported."""
        self.api.queue.append(task)
        assert self.worker.run_once() == "done", self.api.failed
        assert not self.api.failed
        return self.api.completed[-1]

    def uploaded(self, task: dict[str, Any], name: str) -> bytes:
        return self.api.store[task["outputs"][name]["url"]]


@pytest.fixture
def rig(tmp_path: Path):
    r = Rig(tmp_path)
    yield r
    r.close()


def base_input(s: dict[str, Any], *, project: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    return {"project": project or PROJECT, "canvas": CANVAS, "fps": 30, "scene": s, "scene_index": 0, "scene_count": 2,
            "seed": 77, "asset": None, **extra}


def keyframe_task(rig: Rig, s: dict[str, Any], **kw: Any) -> dict[str, Any]:
    tid = f"kf-{rig._n + 1}"
    return rig.task("keyframe", base_input(s, **kw), {}, {"keyframe": rig.slot(tid, "keyframe", "keyframe.png", "image/png")},
                    scene_id=s["id"])


def clip_task(rig: Rig, s: dict[str, Any], keyframe: bytes) -> dict[str, Any]:
    tid = f"clip-{rig._n + 1}"
    inputs = {"keyframe": {"url": rig.put(f"{tid}-kf.png", keyframe), "content_type": "image/png"}}
    return rig.task("clip", base_input(s, duration_s=s["duration_s"]), inputs,
                    {"clip": rig.slot(tid, "clip", "clip.mp4", "video/mp4")}, scene_id=s["id"])


def png_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as img:
        return img.size


# ----- the mock backend itself ---------------------------------------------------------------------


def test_render_image_is_deterministic_and_prompt_dependent():
    a = render_image("a quiet harbour", 64, 96, 5)
    assert a.size == (64, 96)
    assert np.array_equal(np.asarray(a), np.asarray(render_image("a quiet harbour", 64, 96, 5)))
    assert not np.array_equal(np.asarray(a), np.asarray(render_image("a quiet harbour", 64, 96, 6)))
    assert not np.array_equal(np.asarray(a), np.asarray(render_image("a loud market", 64, 96, 5)))


def test_green_screen_marker_draws_a_chroma_rectangle():
    assert wants_green_screen("A phone with a flat Chroma Green screen")
    plain = np.asarray(render_image("a quiet harbour", 200, 400, 1)).astype(int)
    green = np.asarray(render_image("a phone, flat chroma green screen", 200, 400, 1)).astype(int)
    is_green = lambda arr: ((arr[..., 0] < 30) & (arr[..., 1] > 225) & (arr[..., 2] < 30)).sum()  # noqa: E731
    assert is_green(plain) == 0 and is_green(green) > 1000


def test_mock_remote_image_is_deterministic():
    remote = MockRemoteImage()
    first = remote.generate("a lighthouse", 128, 128)
    assert first.png == remote.generate("a lighthouse", 128, 128).png
    assert png_size(first.png) == (128, 128) and first.model == "mock" and first.usage["total_tokens"] > 0
    edited = remote.edit("a lighthouse at dusk", first.png, 128, 128)
    assert png_size(edited.png) == (128, 128) and remote.calls == ["generate", "generate", "edit"]


def test_prober_advertises_every_capability_for_the_mock_backend(tmp_path: Path):
    config = make_config(tmp_path)
    probe = Prober(config, MockComfy()).probe()
    assert probe.comfy_up and probe.ffmpeg and probe.chrome and probe.remote
    assert probe.vram is None, "the mock backend never queries the GPU"


# ----- Worker.run_once end to end ------------------------------------------------------------------


def test_generated_keyframe_task_is_claimed_rendered_uploaded_and_completed(rig: Rig):
    task = keyframe_task(rig, scene())
    done = rig.run(task)
    assert set(rig.api.claims[0]["capabilities"]) == {"comfyui", "ffmpeg", "chrome", "remote_image"}
    assert done["task_id"] == task["id"] and done["outputs"] == {"keyframe": task["outputs"]["keyframe"]["key"]}
    assert done["meta"]["render_s"] >= 0
    assert png_size(rig.uploaded(task, "keyframe")) == (CANVAS["width"], CANVAS["height"])
    assert rig.comfy.runs == ["txt2img"] and rig.remote.calls == []
    assert not (rig.config.work_dir / task["id"]).exists(), "the work directory is removed after the task"


def test_keyframe_seed_is_deterministic_across_runs(rig: Rig):
    first = keyframe_task(rig, scene())
    second = keyframe_task(rig, scene())
    rig.run(first)
    rig.run(second)
    assert rig.uploaded(first, "keyframe") == rig.uploaded(second, "keyframe")


def test_remote_keyframe_model_uses_the_remote_image_api(rig: Rig):
    project = {**PROJECT, "keyframe_model": "remote"}
    task = keyframe_task(rig, scene(), project=project)
    done = rig.run(task)
    assert rig.remote.calls == ["generate"] and rig.comfy.runs == []
    assert done["meta"]["model"] == "mock" and any(key.startswith("remote_") for key in done["meta"])
    assert png_size(rig.uploaded(task, "keyframe")) == (CANVAS["width"], CANVAS["height"])


def test_image_card_keyframe_renders_a_template_with_the_asset(rig: Rig):
    screenshot = np.tile(np.linspace(0, 255, 390, dtype=np.uint8)[None, :, None], (844, 1, 3))
    ok, png = cv2.imencode(".png", screenshot)
    assert ok
    s = scene(id="ui", kind="image_card", asset_id="a1",
              overlay={"template": "bubbles", "title": "All in one", "lines": ["one", "two"]})
    asset = {"id": "a1", "kind": "screenshot", "content_type": "image/png"}
    tid = "kf-card"
    task = rig.task("keyframe", base_input(s, asset=asset),
                    {"asset": {"url": rig.put("asset.png", png.tobytes()), "content_type": "image/png"}},
                    {"keyframe": rig.slot(tid, "keyframe", "keyframe.png", "image/png")}, scene_id="ui")
    rig.run(task)
    assert rig.comfy.runs == [] and rig.remote.calls == [], "template scenes never touch a render backend"
    assert png_size(rig.uploaded(task, "keyframe")) == (CANVAS["width"], CANVAS["height"])


def test_generated_clip_runs_image_to_video_on_the_mock_backend(rig: Rig):
    s = scene(duration_s=1.0)
    keyframe = rig.run(keyframe_task(rig, s))
    assert keyframe["outputs"]
    kf_png = rig.api.store[next(url for url in rig.api.store if url.endswith("keyframe.png"))]
    task = clip_task(rig, s, kf_png)
    done = rig.run(task)
    assert rig.comfy.runs == ["txt2img", "i2v"]
    clip = rig.config.work_dir.parent / "clip.mp4"
    clip.write_bytes(rig.uploaded(task, "clip"))
    info = media.probe(FFPROBE, clip)
    assert (info.width, info.height, info.fps, info.has_audio) == (CANVAS["width"], CANVAS["height"], 30.0, False)
    assert abs(info.duration_s - 1.0) <= 0.3
    assert done["meta"]["duration_s"] == pytest.approx(1.0, abs=0.3)


def test_image_card_clip_is_an_ffmpeg_hold(rig: Rig):
    s = scene(id="end", kind="end_card", duration_s=1.0, overlay={"template": "caption", "title": "Thanks", "lines": []})
    keyframe_task_ = keyframe_task(rig, s)
    rig.run(keyframe_task_)
    task = clip_task(rig, s, rig.uploaded(keyframe_task_, "keyframe"))
    rig.run(task)
    assert rig.comfy.runs == [], "an end_card clip needs no GPU backend"
    clip = rig.config.work_dir.parent / "hold.mp4"
    clip.write_bytes(rig.uploaded(task, "clip"))
    assert abs(media.probe(FFPROBE, clip).duration_s - 1.0) <= 0.3


def test_full_video_chain_keyframes_clips_compose(rig: Rig):
    gen = scene(id="s1", duration_s=1.0)
    end = scene(id="s2", kind="end_card", duration_s=1.0,
                overlay={"template": "caption", "title": "Thanks", "lines": []})
    clips: dict[str, bytes] = {}
    for s in (gen, end):
        kf = keyframe_task(rig, s)
        rig.run(kf)
        clip = clip_task(rig, s, rig.uploaded(kf, "keyframe"))
        rig.run(clip)
        clips[s["id"]] = rig.uploaded(clip, "clip")

    inputs = {f"clip:{sid}": {"url": rig.put(f"{sid}.mp4", data), "content_type": "video/mp4"} for sid, data in clips.items()}
    compose_input = {
        "project": PROJECT, "canvas": CANVAS, "fps": 30,
        "scenes": [{"scene": gen, "clip_duration_s": 1.0}, {"scene": end, "clip_duration_s": 1.0}],
        "edit": {"clips": [{"scene_id": "s1", "in_s": 0.0, "out_s": 1.0}, {"scene_id": "s2", "in_s": 0.0, "out_s": 1.0}],
                 "music": None},
        "music": None,
    }
    outputs = {
        "video": rig.slot("compose", "video", "video.mp4", "video/mp4"),
        "video_silent": rig.slot("compose", "video_silent", "video-silent.mp4", "video/mp4"),
        "poster": rig.slot("compose", "poster", "poster.jpg", "image/jpeg"),
    }
    task = rig.task("compose", compose_input, inputs, outputs)
    done = rig.run(task)
    assert set(done["outputs"]) == {"video", "video_silent", "poster"}
    assert done["meta"]["duration_s"] == pytest.approx(2.0, abs=0.2) and done["meta"]["music"] is False
    video = rig.config.work_dir.parent / "video.mp4"
    video.write_bytes(rig.uploaded(task, "video"))
    info = media.probe(FFPROBE, video)
    assert (info.width, info.height) == (CANVAS["width"], CANVAS["height"])
    assert info.duration_s == pytest.approx(2.0, abs=0.2)
    poster = cv2.imdecode(np.frombuffer(rig.uploaded(task, "poster"), np.uint8), cv2.IMREAD_COLOR)
    assert poster.shape == (CANVAS["height"], CANVAS["width"], 3)


def test_slides_compose_returns_one_png_per_scene(rig: Rig):
    project = {**PROJECT, "format": "slides"}
    canvas = {"width": 270, "height": 338}
    scenes = [scene(id="a", overlay={"template": "pills", "title": "First", "lines": ["one"]}),
              scene(id="b", kind="text_card", prompt=None,
                    overlay={"template": "caption", "title": "Second", "lines": []})]
    inputs = {}
    for s in scenes:
        kf = keyframe_task(rig, s, project=project)
        kf["input"]["canvas"] = canvas
        rig.run(kf)
        inputs[f"keyframe:{s['id']}"] = {"url": rig.put(f"{s['id']}.png", rig.uploaded(kf, "keyframe")),
                                         "content_type": "image/png"}
    compose_input = {"project": project, "canvas": canvas, "fps": 30,
                     "scenes": [{"scene": s, "clip_duration_s": None} for s in scenes]}
    outputs = {f"slide:{s['id']}": rig.slot("slides", f"slide:{s['id']}", f"slide-{s['id']}.png", "image/png")
               for s in scenes}
    task = rig.task("compose", compose_input, inputs, outputs)
    done = rig.run(task)
    assert set(done["outputs"]) == {"slide:a", "slide:b"}
    for s in scenes:
        assert png_size(rig.uploaded(task, f"slide:{s['id']}")) == (canvas["width"], canvas["height"])


def test_an_invalid_claim_is_reported_as_a_final_failure(rig: Rig):
    task = keyframe_task(rig, scene())
    task["outputs"] = {}  # the claim lacks the keyframe slot
    rig.api.queue.append(task)
    assert rig.worker.run_once() == "invalid"
    assert rig.api.failed and rig.api.failed[0]["retryable"] is False and not rig.api.completed


def test_render_local_mock_writes_a_keyframe_without_any_server(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    import json

    from media_worker.__main__ import main

    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps({"kind": "keyframe", "input": base_input(scene())}), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["render-local", str(task_path), "--out", str(out), "--mock"]) == 0
    assert png_size((out / "keyframe.png").read_bytes()) == (CANVAS["width"], CANVAS["height"])
    printed = capsys.readouterr().out
    report = json.loads(printed[printed.index("{") :])
    assert set(report["outputs"]) == {"keyframe"} and report["meta"]["render_s"] >= 0
