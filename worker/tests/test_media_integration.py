"""End-to-end steps with real ffmpeg/Chrome on synthetic inputs (no GPU, no ComfyUI).

Run with `uv run pytest -m media`; skipped when the binaries are missing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import PROJECT, scene
from media_worker import media
from media_worker.chrome import ChromeRenderer
from media_worker.config import config_from_dict
from media_worker.protocol import parse_task_input
from media_worker.screen_replace import green_mask, replace_screen
from media_worker.steps import NullReporter, StepContext, run_step

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
CHROME = os.environ.get("MEDIA_TEST_CHROME") or shutil.which("google-chrome") or shutil.which("chromium")

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(not (FFMPEG and FFPROBE and CHROME), reason="ffmpeg/ffprobe/chrome not installed"),
]


@pytest.fixture
def cfg(tmp_path: Path):
    return config_from_dict(
        {"api_base_url": "http://localhost", "ffmpeg": FFMPEG, "ffprobe": FFPROBE, "chrome": CHROME,
         "work_dir": str(tmp_path / "work"), "render": {"x264_preset": "ultrafast", "end_card_cta": "Start", "footer_text": "example.com"}},
        require_token=False,
    )


def ctx_for(cfg, tmp_path: Path, kind: str, task_input: dict, inputs: dict[str, Path], name: str) -> StepContext:
    work = tmp_path / name
    work.mkdir()
    return StepContext(task_id=name, task_input=parse_task_input(kind, task_input), inputs=inputs, work_dir=work,
                       config=cfg, reporter=NullReporter(), comfy=None, chrome=ChromeRenderer(CHROME))


def base_input(s: dict, **extra) -> dict:
    return {"project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30, "scene": s, "seed": 1, **extra}


def test_card_keyframes_clips_and_video_compose(cfg, tmp_path: Path):
    screenshot = tmp_path / "screen.png"
    cv2.imwrite(str(screenshot), np.tile(np.linspace(0, 255, 390, dtype=np.uint8)[None, :, None], (844, 1, 3)))
    music = tmp_path / "music.m4a"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=20", "-c:a", "aac", str(music)], check=True)

    ui = scene(id="ui", kind="image_card", duration_s=2.0, asset_id="a1",
              overlay={"template": "bubbles", "title": "<b>All</b> in one", "lines": ["one", "two"]})
    end = scene(id="end", kind="end_card", duration_s=1.5, overlay={"template": "caption", "title": "From 10 units", "lines": []})

    kf_ui = run_step(ctx_for(cfg, tmp_path, "keyframe", base_input(ui, asset={"id": "a1", "kind": "screenshot", "content_type": "image/png"}),
                             {"asset": screenshot}, "kf-ui")).files["keyframe"]
    kf_end = run_step(ctx_for(cfg, tmp_path, "keyframe", base_input(end), {}, "kf-end")).files["keyframe"]
    for path in (kf_ui, kf_end):
        img = cv2.imread(str(path))
        assert img.shape == (1920, 1080, 3)

    clips = {}
    for s, kf in ((ui, kf_ui), (end, kf_end)):
        result = run_step(ctx_for(cfg, tmp_path, "clip", base_input(s, duration_s=s["duration_s"]), {"keyframe": kf}, f"clip-{s['id']}"))
        info = media.probe(FFPROBE, result.files["clip"])
        assert (info.width, info.height, info.fps, info.has_audio) == (1080, 1920, 30.0, False)
        assert abs(info.duration_s - s["duration_s"]) <= 0.25
        assert result.meta["duration_s"] == pytest.approx(s["duration_s"], abs=0.05)
        clips[s["id"]] = result.files["clip"]

    compose_input = {
        "project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30,
        "scenes": [{"scene": ui, "clip_duration_s": 2.0}, {"scene": end, "clip_duration_s": 1.5}],
        "edit": {"clips": [{"scene_id": "ui", "in_s": 0.5, "out_s": 2.0}, {"scene_id": "end", "in_s": 0.0, "out_s": 1.5}],
                 "music": {"asset_id": "m", "start_at_s": 1.0, "gain_db": -2.0, "fade_in_s": 0.3, "fade_out_s": 0.5}},
        "music": {"asset_id": "m", "duration_s": 20.0},
    }
    inputs = {"clip:ui": clips["ui"], "clip:end": clips["end"], "music": music}
    result = run_step(ctx_for(cfg, tmp_path, "compose", compose_input, inputs, "compose"))
    assert set(result.files) == {"video", "video_silent", "poster"}
    video = media.probe(FFPROBE, result.files["video"])
    silent = media.probe(FFPROBE, result.files["video_silent"])
    assert video.has_audio and not silent.has_audio
    assert video.duration_s == pytest.approx(3.0, abs=0.1) and silent.duration_s == pytest.approx(3.0, abs=0.05)
    assert result.meta["duration_s"] == pytest.approx(3.0, abs=0.05) and result.meta["music"] is True
    assert cv2.imread(str(result.files["poster"])).shape == (1920, 1080, 3)
    head = result.files["video"].read_bytes()[:4096]
    assert head.find(b"moov") != -1 and (head.find(b"mdat") == -1 or head.find(b"moov") < head.find(b"mdat"))


def test_slides_burn_overlays(cfg, tmp_path: Path):
    kf = tmp_path / "kf.png"
    cv2.imwrite(str(kf), np.full((1350, 1080, 3), 90, np.uint8))
    scenes = [scene(id="a", kind="generated", overlay={"template": "pills", "title": "Plain title", "lines": ["From 10 units"]}),
             scene(id="b", kind="text_card", overlay={"template": "caption", "title": "Burned already", "lines": []})]
    task_input = {"project": {**PROJECT, "format": "slides"}, "canvas": {"width": 1080, "height": 1350}, "fps": 30,
                  "scenes": [{"scene": s, "clip_duration_s": None} for s in scenes]}
    result = run_step(ctx_for(cfg, tmp_path, "compose", task_input, {"keyframe:a": kf, "keyframe:b": kf}, "slides"))
    a = cv2.imread(str(result.files["slide:a"]))
    b = cv2.imread(str(result.files["slide:b"]))
    assert a.shape == b.shape == (1350, 1080, 3)
    assert not np.array_equal(a, b), "generated slide gets its overlay, text_card is kept as is"
    assert np.all(b == 90)


def test_screen_replace_on_a_synthetic_green_phone(cfg, tmp_path: Path):
    w, h, frames = 360, 640, 20
    scene = tmp_path / "scene.mp4"
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30",
                            "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(scene)], stdin=subprocess.PIPE)
    for i in range(frames):
        frame = np.full((h, w, 3), (40, 50, 60), np.uint8)
        box = cv2.boxPoints(((180 + i, 320), (160, 300), 2.0)).astype(np.int32)
        cv2.fillConvexPoly(frame, box, (0, 255, 0))
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    ui = tmp_path / "ui.png"
    cv2.imwrite(str(ui), np.full((844, 390, 3), (200, 60, 30), np.uint8))
    out = tmp_path / "out.mp4"
    result = replace_screen(scene, ui, out, ffmpeg=FFMPEG, ffprobe=FFPROBE, fps=30, preset="ultrafast")
    assert result.frames == frames and result.misses == 0
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    cap.release()
    assert ok
    assert (green_mask(frame) > 0).mean() < 0.01, "the green screen is replaced"
    center = frame[300:340, 170:200].reshape(-1, 3).mean(axis=0)
    assert center[0] > 120 and center[1] < 120, "the UI colour shows through"


def test_screen_replace_tracks_a_washed_out_screen_from_the_keyframe_quad(tmp_path: Path):
    from test_screen_track import H as SH
    from test_screen_track import W as SW
    from test_screen_track import moving_clip

    clip, truth = moving_clip(20, washed_out=True, blob=True)
    scene = tmp_path / "scene.mp4"
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SW}x{SH}", "-r", "30",
                            "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(scene)], stdin=subprocess.PIPE)
    for frame in clip:
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    ui = tmp_path / "ui.png"
    cv2.imwrite(str(ui), np.full((900, 1440, 3), (200, 60, 30), np.uint8))
    out = tmp_path / "out.mp4"
    result = replace_screen(scene, ui, out, ffmpeg=FFMPEG, ffprobe=FFPROBE, fps=30, preset="ultrafast",
                            init_quad=truth[0], device="laptop", stabilize=0)
    assert result.frames == 20 and result.misses == 0 and result.green_frames == 1
    cap = cv2.VideoCapture(str(out))
    for i in range(20):
        ok, frame = cap.read()
        assert ok
        centre = truth[i].mean(axis=0).astype(int)
        pixel = frame[centre[1] - 5 : centre[1] + 5, centre[0] - 5 : centre[0] + 5].reshape(-1, 3).mean(axis=0)
        assert pixel[0] > 150 and pixel[1] < 110, f"frame {i}: the UI is on the white screen"
        assert green_mask(frame)[480:560, 40:120].mean() > 200, f"frame {i}: the green shirt keeps its colour"
    cap.release()
