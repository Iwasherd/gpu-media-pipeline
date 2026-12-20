from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import scene as scene_dict
from media_worker import media
from media_worker.config import ModelConfig
from media_worker.errors import MediaError
from media_worker.imaging import generation_size, wan_size
from media_worker.prompts import REFERENCE_VIDEO_CLAUSE, keyframe_prompt, reference_clause, video_prompt
from media_worker.protocol import Canvas, InvalidTask, parse_scene
from media_worker.screen_replace import green_fraction, green_mask, quad, smooth_track
from media_worker.steps.clip import check_clip


def test_keyframe_prompt_adds_screen_and_style():
    s = parse_scene(scene_dict(kind="device_screen", device="laptop", prompt="A desk in the morning"))
    prompt = keyframe_prompt(s, "photorealistic, no text")
    assert prompt.startswith("A desk in the morning.")
    assert "laptop screen" in prompt and "chroma green" in prompt
    assert prompt.endswith("photorealistic, no text.")


def test_video_prompt_prefers_motion_and_keeps_the_screen_green():
    s = parse_scene(scene_dict(kind="device_screen", device="phone", motion="The hand tilts the phone slightly"))
    prompt = video_prompt(s)
    assert prompt.startswith("The hand tilts the phone slightly.")
    assert "smartphone screen stays a flat, uniform chroma-key green (#00FF00) for the whole scene" in prompt
    assert "never turns white" in prompt


def test_reference_keyframe_prompt_puts_the_reference_clause_after_the_style():
    s = parse_scene(scene_dict(kind="generated", asset_id="asset-ref",
                             prompt="A wall with a poster showing the reference image"))
    prompt = keyframe_prompt(s, "photorealistic, plain walls", reference=True)
    assert prompt.startswith("A wall with a poster showing the reference image.")
    assert prompt.endswith(reference_clause())
    assert prompt.index("photorealistic, plain walls.") < prompt.index("Reproduce the reference image exactly")
    assert "same shapes, letters, proportions and colors" in prompt and "only logo or text in the image" in prompt


def test_reference_clause_is_only_for_generated_with_a_reference():
    scene = parse_scene(scene_dict(kind="generated", asset_id="asset-ref"))
    assert reference_clause() not in keyframe_prompt(scene, "photorealistic")
    device = parse_scene(scene_dict(kind="device_screen", device="phone", asset_id="asset-1"))
    assert reference_clause() not in keyframe_prompt(device, "photorealistic", reference=True)


def test_video_prompt_keeps_the_reference_stable_for_generated_with_an_asset():
    with_reference = video_prompt(parse_scene(scene_dict(kind="generated", asset_id="asset-ref")))
    assert REFERENCE_VIDEO_CLAUSE in with_reference and with_reference.endswith("Realistic.")
    assert REFERENCE_VIDEO_CLAUSE not in video_prompt(parse_scene(scene_dict(kind="generated")))
    assert REFERENCE_VIDEO_CLAUSE not in video_prompt(parse_scene(scene_dict(kind="device_screen", device="phone", asset_id="asset-1")))


def test_device_keyframe_prompt_keeps_green_only_on_the_screen():
    s = parse_scene(scene_dict(kind="device_screen", device="phone"))
    prompt = keyframe_prompt(s, "")
    assert "only green thing" in prompt and "no green clothes, plants, walls" in prompt
    assert "only green thing" not in keyframe_prompt(parse_scene(scene_dict(kind="generated")), "")


def test_generated_scenes_need_a_prompt():
    with pytest.raises(InvalidTask):
        keyframe_prompt(parse_scene(scene_dict(prompt=None)), "")
    with pytest.raises(InvalidTask):
        video_prompt(parse_scene(scene_dict(prompt=None, motion=None)))


def test_generation_and_wan_sizes_follow_the_canvas():
    models = ModelConfig()
    assert generation_size(Canvas(1080, 1920), models) == (928, 1664)
    assert generation_size(Canvas(1080, 1350), models) == (1056, 1320)
    assert generation_size(Canvas(1920, 1080), models) == (1664, 928)
    zimage = ModelConfig(keyframe_model="z_image")
    assert generation_size(Canvas(1080, 1920), zimage) == (1088, 1920)
    assert generation_size(Canvas(1080, 1350), zimage) == (1088, 1360)
    assert wan_size(Canvas(1080, 1920), models) == (576, 1024)
    assert wan_size(Canvas(1920, 1080), models) == (1024, 576)


def test_ken_burns_filter_prescales_and_zooms():
    vf = media.ken_burns_filter(width=1080, height=1920, fps=30, frames=90, zoom_start=1.0, zoom_end=1.12)
    assert vf.startswith("scale=4320:7680:force_original_aspect_ratio=increase:flags=lanczos,crop=4320:7680,")
    assert "zoompan=z='1+(0.12)*on/89'" in vf
    assert ":d=90:s=1080x1920:fps=30" in vf
    assert "\\" not in vf


def test_frames_to_clip_args():
    args = media.frames_to_clip_args("ffmpeg", Path("/w/%05d.png"), Path("/w/c.mp4"), in_fps=30, out_fps=30,
                                     width=1080, height=1920, frames=105, stretch=1.2)
    vf = args[args.index("-vf") + 1]
    assert vf.startswith("setpts=1.2*PTS,fps=30,scale=1080:1920")
    assert args[args.index("-frames:v") + 1] == "105" and "-an" in args
    assert args[args.index("-framerate") + 1] == "30"
    no_stretch = media.frames_to_clip_args("ffmpeg", Path("p"), Path("o"), in_fps=16, out_fps=30, width=8, height=8, frames=1)
    assert "setpts" not in no_stretch[no_stretch.index("-vf") + 1]


def test_parse_probe():
    info = media.parse_probe('{"streams":[{"codec_type":"video","codec_name":"h264","width":1080,"height":1920,'
                             '"r_frame_rate":"30/1","nb_frames":"105","pix_fmt":"yuv420p"}],"format":{"duration":"3.500000"}}')
    assert (info.width, info.height, info.fps, info.frames, info.duration_s) == (1080, 1920, 30.0, 105, 3.5)
    assert info.has_video and not info.has_audio


def test_check_clip_enforces_conventions():
    ok = media.MediaInfo(3.5, 1080, 1920, 30.0, 105, True, False)
    check_clip(ok, 3.6, 1080, 1920)
    with pytest.raises(MediaError):
        check_clip(ok, 4.0, 1080, 1920)
    with pytest.raises(MediaError):
        check_clip(media.MediaInfo(3.5, 1080, 1920, 30.0, 105, True, True), 3.5, 1080, 1920)
    with pytest.raises(MediaError):
        check_clip(media.MediaInfo(3.5, 720, 1280, 30.0, 105, True, False), 3.5, 1080, 1920)


def synthetic_phone(angle: float = 0.0) -> np.ndarray:
    frame = np.full((640, 360, 3), (40, 50, 60), np.uint8)
    rect = ((180, 320), (160, 300), angle)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(frame, box, (0, 255, 0))
    return frame


def test_green_screen_quad_is_found():
    corners = quad(green_mask(synthetic_phone()))
    assert corners is not None
    expected = np.array([[100, 170], [260, 170], [260, 470], [100, 470]], np.float32)
    assert np.abs(corners - expected).max() < 4
    assert 0.15 < green_fraction(synthetic_phone()) < 0.25
    assert quad(green_mask(np.zeros((64, 64, 3), np.uint8))) is None


def test_smooth_track_fills_misses_without_lag():
    track = np.array([np.full((4, 2), float(i)) for i in range(20)], np.float32)
    track[5] = np.nan
    smoothed = smooth_track(track, 2.0)
    assert not np.isnan(smoothed).any()
    assert smoothed[10, 0, 0] == pytest.approx(10.0, abs=0.01)  # a linear motion stays in place
