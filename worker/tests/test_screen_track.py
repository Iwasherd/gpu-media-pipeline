"""Screen quad validation, continuity, keyframe detection, tracking and the device_screen keyframe retries.

Pure numpy/OpenCV on synthetic frames: no ffmpeg, no ComfyUI.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import PROJECT, scene
from media_worker.comfy import ImageRef
from media_worker.config import config_from_dict
from media_worker.errors import StepError
from media_worker.imaging import cover
from media_worker.protocol import parse_task_input
from media_worker.screen_replace import (
    ScreenTracker,
    composite,
    continuity_problem,
    cover_matrix,
    detect_keyframe_screen,
    green_mask,
    lost_problem,
    map_quad,
    quad_problem,
    scale_quad,
    screen_candidates,
)
from media_worker.steps import NullReporter, StepContext, run_step
from media_worker.steps.keyframe import keyframe_seeds

W, H = 360, 640
LAPTOP = np.array([[80, 200], [280, 210], [275, 330], [85, 320]], np.float32)
GREEN, WHITE = (0, 255, 0), (245, 245, 245)


def texture(h: int = H, w: int = W, seed: int = 0) -> np.ndarray:
    """Grey blotchy texture: plenty of trackable corners and never keyed as green."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 220, (h // 8, w // 8), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def device_scene(screen: np.ndarray, colour: tuple[int, int, int], *, base: np.ndarray | None = None,
                 blob: bool = False) -> np.ndarray:
    frame = (texture() if base is None else base).copy()
    cv2.fillConvexPoly(frame, np.round(scale_quad(screen, 1.12)).astype(np.int32), (25, 25, 25))
    cv2.fillConvexPoly(frame, np.round(screen).astype(np.int32), colour)
    if blob:  # an irregular green "T-shirt" next to the device
        cv2.ellipse(frame, (90, 520), (80, 110), 20, 0, 360, GREEN, -1)
        cv2.fillConvexPoly(frame, np.array([[20, 420], [170, 400], [60, 470]], np.int32), GREEN)
    return frame


def camera(t: int) -> np.ndarray:
    """A slow dolly-in with a drift: scale about the centre plus translation."""
    s = 1 + 0.006 * t
    return np.array([[s, 0, (1 - s) * W / 2 + 1.2 * t], [0, s, (1 - s) * H / 2 + 0.7 * t], [0, 0, 1]], np.float64)


def moving_clip(frames: int, *, washed_out: bool, blob: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Frames and ground-truth quads; the screen is green on frame 0 and white afterwards when `washed_out`."""
    base = texture()
    clip, truth = [], []
    for t in range(frames):
        colour = WHITE if washed_out and t > 0 else GREEN
        world = device_scene(LAPTOP, colour, base=base, blob=blob)
        m = camera(t)
        clip.append(cv2.warpPerspective(world, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        truth.append(map_quad(LAPTOP, m))
    return clip, truth


# ----- quad shape --------------------------------------------------------------------------------


def test_a_screen_shaped_quad_passes():
    assert quad_problem(LAPTOP, W, H, "laptop") is None
    phone = np.array([[120, 150], [240, 150], [240, 420], [120, 420]], np.float32)
    assert quad_problem(phone, W, H, "phone") is None
    assert quad_problem(phone, W, H, None) is None  # unknown device: laptop or phone shapes


@pytest.mark.parametrize(
    ("q", "device", "reason"),
    [
        ([[80, 200], [280, 210], [150, 250], [85, 320]], "laptop", "convex"),  # concave (dart)
        ([[80, 200], [275, 330], [280, 210], [85, 320]], "laptop", "convex"),  # self-intersecting (bow tie)
        ([[120, 150], [240, 150], [240, 420], [120, 420]], "laptop", "aspect"),  # portrait: not a laptop screen
        ([[100, 200], [250, 200], [250, 340], [100, 340]], "phone", "aspect"),  # nearly square: not a phone
        ([[100, 200], [120, 200], [120, 212], [100, 212]], "laptop", "covers"),  # too small
        ([[0, 0], [360, 0], [360, 640], [0, 640]], "phone", "covers"),  # the whole frame
        ([[-60, 200], [140, 210], [135, 330], [-55, 320]], "laptop", "outside"),
        ([[60, 200], [200, 200], [350, 330], [210, 330]], "laptop", "angles"),  # strongly sheared
        ([[80, 200], [280, 200], [280, 330], [80, 330 + np.nan]], "laptop", "no quad"),
    ],
)
def test_irregular_quads_are_rejected(q, device, reason):
    problem = quad_problem(np.array(q, np.float32), W, H, device)
    assert problem is not None and reason in problem


def test_continuity_accepts_small_motion_and_rejects_jumps():
    moved = LAPTOP + [3, 2]
    assert continuity_problem(moved, LAPTOP) is None
    assert continuity_problem(scale_quad(LAPTOP, 1.04), LAPTOP) is None
    assert "jumped" in continuity_problem(LAPTOP + [60, 0], LAPTOP)
    assert "area" in continuity_problem(scale_quad(LAPTOP, 1.3), LAPTOP, max_shift=1.0)
    squashed = LAPTOP.copy()
    squashed[2:, 1] -= 30  # same top edge, a much flatter screen
    assert "aspect" in continuity_problem(squashed, LAPTOP, max_shift=1.0, max_area_change=1.0)


# ----- keyframe detection ------------------------------------------------------------------------


def test_clean_keyframe_has_exactly_one_screen():
    found = detect_keyframe_screen(device_scene(LAPTOP, GREEN), "laptop")
    assert found.ok and found.candidates == 1
    assert np.abs(found.quad - LAPTOP).max() < 3
    assert found.stray_fraction < 0.001


def test_green_shirt_is_not_a_screen_but_makes_the_keyframe_unclean():
    frame = device_scene(LAPTOP, GREEN, blob=True)
    assert len(screen_candidates(green_mask(frame), "laptop")) == 1, "the irregular blob is not screen-shaped"
    found = detect_keyframe_screen(frame, "laptop")
    assert not found.ok and "outside the screen" in found.problem
    assert found.quad is not None and np.abs(found.quad - LAPTOP).max() < 3


def test_keyframe_without_a_screen_or_with_two_is_rejected():
    only_blob = texture()
    cv2.ellipse(only_blob, (180, 400), (80, 110), 20, 0, 360, GREEN, -1)
    cv2.fillConvexPoly(only_blob, np.array([[100, 280], [260, 300], [150, 340]], np.int32), GREEN)
    assert detect_keyframe_screen(only_blob, "laptop").quad is None
    two = device_scene(LAPTOP, GREEN)
    cv2.fillConvexPoly(two, np.array([[80, 420], [280, 425], [278, 540], [82, 535]], np.int32), GREEN)
    found = detect_keyframe_screen(two, "laptop")
    assert found.quad is None and found.candidates == 2


def test_cover_matrix_matches_pillow_fit():
    img = np.zeros((1920, 1080, 3), np.uint8)
    img[298:303, 698:703] = 255
    covered = np.asarray(cover(Image.fromarray(img), 480, 832).convert("L")).astype(np.float64)
    ys, xs = np.nonzero(covered > 40)
    weights = covered[ys, xs]
    found = np.array([np.average(xs, weights=weights), np.average(ys, weights=weights)])
    mapped = map_quad(np.array([[700, 300]] * 4, np.float32), cover_matrix(1080, 1920, 480, 832))[0]
    assert np.abs(mapped - found).max() < 1.0


# ----- tracking -----------------------------------------------------------------------------------


def _track(clip: list[np.ndarray], init: np.ndarray, device: str = "laptop") -> tuple[ScreenTracker, list]:
    tracker = ScreenTracker(init, device, W, H)
    return tracker, [tracker.update(f) for f in clip]


def test_tracker_follows_a_washed_out_screen_by_flow():
    clip, truth = moving_clip(24, washed_out=True)
    tracker, quads = _track(clip, truth[0])
    assert all(q is not None for q in quads)
    errors = [float(np.abs(q - t).max()) for q, t in zip(quads, truth, strict=False)]
    assert max(errors) < 3.0, errors
    assert tracker.green_frames == 1, "only the first frame is still green"


def test_tracker_snaps_to_the_green_screen_and_ignores_a_green_shirt():
    clip, truth = moving_clip(16, washed_out=False, blob=True)
    tracker, quads = _track(clip, truth[0] + [4, -3])  # a slightly off start (resampling) is snapped to the green
    errors = [float(np.abs(q - t).max()) for q, t in zip(quads, truth, strict=False)]
    assert max(errors) < 2.5, errors
    assert tracker.green_frames == len(clip)


def test_tracker_does_not_jump_to_a_green_blob_when_the_screen_whitens():
    clip, truth = moving_clip(16, washed_out=True, blob=True)
    _, quads = _track(clip, truth[0])
    errors = [float(np.abs(q - t).max()) for q, t in zip(quads, truth, strict=False)]
    assert max(errors) < 3.0, errors


def test_tracker_marks_a_scene_cut_as_lost_and_recovers():
    clip, truth = moving_clip(10, washed_out=True)
    clip[5] = np.full_like(clip[5], 128)  # nothing to track
    tracker, quads = _track(clip, truth[0])
    assert quads[5] is None
    assert all(q is not None for i, q in enumerate(quads) if i != 5)
    assert np.abs(quads[9] - truth[9]).max() < 3.0


def test_lost_fraction_limit():
    assert lost_problem(0, 90, 0.15) is None
    assert lost_problem(13, 90, 0.15) is None
    assert "14 of 90" in lost_problem(14, 90, 0.15)
    assert lost_problem(0, 0, 0.15) == "no frames"


def test_composite_fills_the_tracked_quad_and_leaves_other_green_alone():
    frame = device_scene(LAPTOP, WHITE, blob=True)
    ui = np.full((900, 1440, 3), (200, 60, 30), np.uint8)
    out = composite(frame, ui, LAPTOP, 1.0)
    centre = out[250:280, 150:210].reshape(-1, 3).mean(axis=0)
    assert centre[0] > 180 and centre[1] < 90, "the washed-out screen shows the UI"
    assert np.array_equal(out[500:540, 60:120], frame[500:540, 60:120]), "the green shirt is untouched"


def test_composite_keeps_occluders_on_a_green_screen():
    frame = device_scene(LAPTOP, GREEN)
    cv2.circle(frame, (180, 300), 18, (90, 120, 200), -1)  # a fingertip on the screen
    ui = np.full((900, 1440, 3), (200, 60, 30), np.uint8)
    out = composite(frame, ui, LAPTOP, 1.0)
    assert np.abs(out[300, 180].astype(int) - [90, 120, 200]).max() < 20, "the finger stays on top"
    assert out[240, 150, 0] > 180, "the UI shows around it"


# ----- keyframe step retries -----------------------------------------------------------------------


def test_keyframe_seeds_continue_across_server_attempts():
    assert keyframe_seeds(10, 1, 3) == [10, 11, 12]
    assert keyframe_seeds(10, 2, 3) == [13, 14, 15]
    assert keyframe_seeds(2**32 - 1, 1, 2) == [2**32 - 1, 0]
    assert keyframe_seeds(5, 1, 0) == [5]


class StubComfy:
    """Returns a prepared image per seed instead of running the keyframe model."""

    def __init__(self, images: dict[int, np.ndarray]):
        self.images = images
        self.seeds: list[int] = []

    def run(self, graph, **_kwargs):
        seed = next(node["inputs"]["seed"] for node in graph.values() if node["class_type"] == "KSampler")
        self.seeds.append(seed)
        return f"p{seed}", [ImageRef(filename=f"{seed}.png", subfolder="", type="temp")]

    def download_image(self, ref: ImageRef, dest: Path) -> Path:
        cv2.imwrite(str(dest), self.images[int(ref.filename.split(".")[0])])
        return dest

    def cleanup(self, *_args, **_kwargs) -> None:
        return None


def _big(frame: np.ndarray) -> np.ndarray:
    """A 360x640 synthetic scene at the Z-Image portrait size."""
    return cv2.resize(frame, (1088, 1920), interpolation=cv2.INTER_CUBIC)


def _keyframe_ctx(tmp_path: Path, comfy: StubComfy, *, attempt: int = 1) -> StepContext:
    cfg = config_from_dict({"api_base_url": "http://localhost", "work_dir": str(tmp_path)}, require_token=False)
    task_input = {"project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30, "seed": 100,
                  "scene": scene(kind="device_screen", device="laptop", asset_id="asset-1"), "scene_index": 0, "scene_count": 1}
    return StepContext(task_id="t", task_input=parse_task_input("keyframe", task_input), inputs={}, work_dir=tmp_path,
                       config=cfg, reporter=NullReporter(), comfy=comfy, attempt=attempt)  # type: ignore[arg-type]


def test_device_keyframe_regenerates_until_the_screen_is_clean(tmp_path: Path):
    comfy = StubComfy({100: _big(device_scene(LAPTOP, GREEN, blob=True)), 101: _big(device_scene(LAPTOP, GREEN))})
    result = run_step(_keyframe_ctx(tmp_path, comfy))
    assert comfy.seeds == [100, 101]
    assert result.meta["seed"] == 101 and result.meta["screen_attempts"] == 2
    quad = np.array(result.meta["screen_quad"])
    assert quad.shape == (4, 2) and np.abs(quad - LAPTOP * 3).max() < 12  # 360x640 scene drawn at 1080x1920
    assert cv2.imread(str(result.files["keyframe"])).shape == (1920, 1080, 3)


def test_device_keyframe_falls_back_to_a_usable_screen_with_stray_green(tmp_path: Path):
    shirt = _big(device_scene(LAPTOP, GREEN, blob=True))
    comfy = StubComfy({100: shirt, 101: shirt, 102: shirt})
    result = run_step(_keyframe_ctx(tmp_path, comfy))
    assert comfy.seeds == [100, 101, 102]
    assert result.meta["screen_stray_fraction"] > 0.01 and result.meta["seed"] == 100


def test_device_keyframe_without_a_screen_fails_retryable_with_fresh_seeds_next_time(tmp_path: Path):
    empty = _big(texture())
    comfy = StubComfy({seed: empty for seed in range(100, 110)})
    with pytest.raises(StepError) as info:
        run_step(_keyframe_ctx(tmp_path, comfy, attempt=2))
    assert info.value.retryable
    assert comfy.seeds == [103, 104, 105]
    assert "no usable chroma-green laptop screen" in str(info.value)
