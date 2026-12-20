"""Clip step: Wan 2.2 I2V (+RIFE) for generated/device_screen, Ken Burns / hold for cards.

Output: `clip` H.264 yuv420p, +faststart, canvas size, `fps`, no audio,
duration within +-0.25 s of the requested `duration_s`.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from .. import media, proc
from ..errors import MediaError, StepError
from ..graphs import FAMILY_VIDEO, wan_i2v
from ..imaging import cover, open_image, save_png_rgb, wan_size
from ..prompts import video_prompt
from ..protocol import InvalidTask
from ..screen_replace import VIDEO_SUFFIXES, cover_matrix, detect_keyframe_screen, map_quad, replace_screen
from ..timing import frame_count, plan_wan_clip
from . import StepContext, StepResult

log = logging.getLogger(__name__)

DURATION_TOLERANCE_S = 0.25
# Warm Wan 14B I2V Q6_K at 576x1024 with 81 frames takes about 205 s on a 12 GB consumer GPU (rough figure for progress estimates).
WAN_SECONDS_PER_81_FRAMES = 210.0


def run_clip(ctx: StepContext) -> StepResult:
    ti = ctx.task_input
    scene = ti.require_scene()
    duration = ti.duration_s or scene.duration_s
    out = ctx.work_dir / "clip.mp4"
    if scene.kind in ("generated", "device_screen"):
        meta = _generated(ctx, out, duration)
    elif scene.kind == "image_card":
        meta = _zoom(ctx, out, duration, ctx.config.render.ken_burns_zoom, "ken_burns")
    else:
        meta = _zoom(ctx, out, duration, ctx.config.render.hold_zoom, "hold")
    ctx.reporter.stage("verify clip", 0.98, code="encode")
    info = media.probe(ctx.config.ffprobe, out)
    check_clip(info, duration, ti.canvas.width, ti.canvas.height)
    return StepResult(
        files={"clip": out},
        meta={"duration_s": round(info.duration_s, 3), "width": info.width, "height": info.height,
              "fps": ti.fps, "frames": info.frames, **meta},
    )


def check_clip(info: media.MediaInfo, duration_s: float, width: int, height: int) -> None:
    """Enforces the clip conventions on the probed result (pure)."""
    if not info.has_video:
        raise MediaError("rendered clip has no video stream", retryable=False)
    if info.has_audio:
        raise MediaError("rendered clip unexpectedly has an audio track", retryable=False)
    if (info.width, info.height) != (width, height):
        raise MediaError(f"rendered clip is {info.width}x{info.height}, expected {width}x{height}", retryable=False)
    if abs(info.duration_s - duration_s) > DURATION_TOLERANCE_S:
        raise MediaError(
            f"rendered clip lasts {info.duration_s:.2f}s, expected {duration_s:.2f}s +-{DURATION_TOLERANCE_S}s", retryable=False
        )


def _zoom(ctx: StepContext, out: Path, duration: float, zoom_end: float, model: str) -> dict:
    ti = ctx.task_input
    rc = ctx.config.render
    keyframe = ctx.input_path("keyframe", what="the approved keyframe")
    frames = frame_count(duration, ti.fps)
    ctx.reporter.stage(f"{model.replace('_', ' ')} {frames} frames", 0.1, code="encode")
    args = media.ken_burns_args(
        ctx.config.ffmpeg, keyframe, out, width=ti.canvas.width, height=ti.canvas.height, fps=ti.fps, frames=frames,
        zoom_start=1.0, zoom_end=zoom_end, prescale=rc.ken_burns_prescale, preset=rc.x264_preset, crf=rc.x264_crf,
    )
    proc.run(args, check_abort=ctx.reporter.check_abort, what="ffmpeg zoompan")
    return {"model": model, "zoom": zoom_end}


def _generated(ctx: StepContext, out: Path, duration: float) -> dict:
    ti = ctx.task_input
    scene = ti.require_scene()
    models = ctx.config.models
    rc = ctx.config.render
    comfy = ctx.require_comfy()
    keyframe = ctx.input_path("keyframe", what="the approved keyframe")
    ui_source = None
    multiplier = models.rife_multiplier if models.rife_enabled else 1
    plan = plan_wan_clip(duration, out_fps=ti.fps, src_fps=models.wan_fps, rife_multiplier=multiplier, max_frames=models.wan_max_frames)
    width, height = wan_size(ti.canvas, models)
    negative = rc.wan_negative
    screen_quad = None
    if scene.kind == "device_screen":
        ui_source = ctx.inputs.get("asset")
        if ui_source is None:
            raise InvalidTask("device_screen clip needs the scene's asset (no `asset` input) for the screen")
        # Locate the screen before spending minutes on Wan: the clip is tracked from this quad.
        screen_quad = keyframe_screen_in_scene(keyframe, scene.device, (width, height), (ti.canvas.width, ti.canvas.height))
        negative = f"{rc.wan_negative}, {rc.wan_screen_negative}" if rc.wan_screen_negative.strip() else rc.wan_negative

    ctx.reporter.stage("upload keyframe", 0.02, code="prepare")
    start = save_png_rgb(cover(open_image(keyframe), width, height), ctx.work_dir / "wan-start.png")
    uploaded = comfy.upload_image(start, f"{ctx.task_id}-start.png")
    graph = wan_i2v(
        video_prompt(scene), negative, uploaded, length=plan.length, seed=ti.seed, models=models,
        width=width, height=height, rife_multiplier=multiplier,
    )
    ctx.reporter.stage(f"wan i2v {plan.length} frames" + (f" + rife x{multiplier}" if multiplier > 1 else ""), 0.05, code="clip")
    refs = []
    prompt_id = None
    frames_dir = ctx.work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    try:
        prompt_id, refs = comfy.run(
            graph, family=FAMILY_VIDEO, check_abort=ctx.reporter.check_abort, on_progress=ctx.sub_progress(0.05, 0.7),
            expected_s=WAN_SECONDS_PER_81_FRAMES * plan.length / 81 + 10, timeout_s=ctx.config.comfy_timeout_s,
        )
        if len(refs) < 2:
            raise StepError(f"ComfyUI returned {len(refs)} frames", retryable=True)
        ctx.reporter.stage(f"fetch {len(refs)} frames", 0.7, code="clip")
        for i, ref in enumerate(refs):
            ctx.reporter.check_abort()
            comfy.download_image(ref, frames_dir / f"{i:05d}.png")
            if i % 16 == 0:
                ctx.reporter.progress(0.7 + 0.08 * i / len(refs))
    finally:
        comfy.cleanup(list(refs), [uploaded], prompt_id)
    if len(refs) != plan.interpolated_frames:
        log.warning("expected %d frames from ComfyUI, got %d", plan.interpolated_frames, len(refs))
    stretch = max(1.0, duration / (len(refs) / plan.playback_fps))

    meta = {
        "model": "wan2.2_i2v_a14b" + ("_lightning" if models.wan_lightning else "") + (f"+rife_x{multiplier}" if multiplier > 1 else ""),
        "seed": ti.seed, "wan_length": plan.length, "wan_width": width, "wan_height": height, "stretch": round(stretch, 4),
    }
    pattern = frames_dir / "%05d.png"
    common = dict(in_fps=plan.playback_fps, out_fps=ti.fps, width=ti.canvas.width, height=ti.canvas.height,
                  frames=plan.target_frames, stretch=stretch)
    if scene.kind == "generated":
        ctx.reporter.stage("lanczos to canvas", 0.8, code="resize")
        proc.run(media.frames_to_clip_args(ctx.config.ffmpeg, pattern, out, preset=rc.x264_preset, crf=rc.x264_crf, **common),
                 check_abort=ctx.reporter.check_abort, what="ffmpeg encode")
    else:
        ctx.reporter.stage("upscale scene", 0.8, code="resize")
        scene = ctx.work_dir / "scene.mp4"
        proc.run(media.frames_to_clip_args(ctx.config.ffmpeg, pattern, scene, preset="veryfast", crf=10, **common),
                 check_abort=ctx.reporter.check_abort, what="ffmpeg encode")
        ui = _prepare_ui(ctx, ui_source)
        ctx.reporter.stage("screen replace", 0.84, code="screen_replace")
        result = replace_screen(
            scene, ui, out, ffmpeg=ctx.config.ffmpeg, ffprobe=ctx.config.ffprobe, fps=ti.fps,
            init_quad=screen_quad, device=scene.device, max_lost_fraction=rc.screen_max_lost_fraction,
            brightness=rc.screen_brightness, smooth=rc.screen_smooth, stabilize=rc.screen_stabilize,
            preset=rc.x264_preset, crf=rc.x264_crf, check_abort=ctx.reporter.check_abort,
            on_progress=ctx.sub_progress(0.84, 0.97),
        )
        meta.update({"screen_frames": result.frames, "screen_misses": result.misses, "screen_green_frames": result.green_frames})
    if not ctx.config.keep_work_dirs:
        shutil.rmtree(frames_dir, ignore_errors=True)
    return meta


def keyframe_screen_in_scene(keyframe: Path, device: str | None, wan: tuple[int, int], canvas: tuple[int, int]) -> np.ndarray:
    """The keyframe's screen quad in scene (canvas) pixels.

    The scene's first frame is the keyframe after two cover resamplings:
    keyframe -> Wan size (start image) -> canvas (lanczos upscale).
    """
    bgr = cv2.imread(str(keyframe), cv2.IMREAD_COLOR)
    if bgr is None:
        raise MediaError("cannot read the keyframe", retryable=False)
    found = detect_keyframe_screen(bgr, device)
    if found.quad is None:
        raise MediaError(
            f"the approved keyframe has no usable chroma-green screen ({found.problem}); regenerate the keyframe",
            retryable=False,
        )
    h, w = bgr.shape[:2]
    m = cover_matrix(wan[0], wan[1], canvas[0], canvas[1]) @ cover_matrix(w, h, wan[0], wan[1])
    return map_quad(found.quad, m)


def _prepare_ui(ctx: StepContext, source: Path) -> Path:
    """Screen recordings are resampled to the clip fps (one UI frame per scene frame); images become PNG."""
    ti = ctx.task_input
    is_video = (ti.asset is not None and ti.asset.is_video) or source.suffix.lower() in VIDEO_SUFFIXES
    if is_video:
        ui = ctx.work_dir / "ui.mp4"
        ctx.reporter.stage("resample screen recording", 0.82, code="prepare")
        proc.run(media.normalize_video_args(ctx.config.ffmpeg, source, ui, fps=ti.fps), check_abort=ctx.reporter.check_abort,
                 what="ffmpeg ui")
        return ui
    return save_png_rgb(open_image(source), ctx.work_dir / "ui.png")
