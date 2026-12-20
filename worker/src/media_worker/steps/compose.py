"""Compose step: the final video (cut + overlays + music + poster) or slides.

All planning (cut, overlay timing, filtergraph, music chain) lives in
`editplan.py`; this module only renders overlay PNGs and runs ffmpeg.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .. import media, proc, templates
from ..editplan import (
    ClipInfo,
    Segment,
    clip_input_name,
    cut_video_args,
    music_measure_args,
    music_mix_args,
    overlay_starts,
    parse_loudnorm,
    plan_music,
    plan_segments,
)
from ..errors import MediaError
from ..imaging import composite_layers, cover, open_image, save_jpeg, save_png_rgb
from ..protocol import InvalidTask, Scene, output_file_name
from ..timing import frame_count
from . import StepContext, StepResult

log = logging.getLogger(__name__)


def run_compose(ctx: StepContext) -> StepResult:
    if ctx.task_input.project.format == "video":
        return _video(ctx)
    return _slides(ctx)


def keyframe_input_name(scene_id: str) -> str:
    return f"keyframe:{scene_id}"


def _render_layers(ctx: StepContext, scene: Scene, prefix: str) -> list[Path]:
    """Overlay layers of a scene as transparent canvas-sized PNGs (empty when nothing is burned)."""
    if not scene.burns_overlay:
        return []
    ti = ctx.task_input
    chrome = ctx.require_chrome()
    pages = templates.overlay_layers_html(scene.overlay, ti.canvas)
    out_dir = ctx.work_dir / "overlays"
    paths = []
    for name, page in zip(templates.layer_names(prefix, len(pages)), pages, strict=False):
        paths.append(chrome.render(page, out_dir / name, ti.canvas.width, ti.canvas.height, check_abort=ctx.reporter.check_abort))
    return paths


def clip_info(info: media.MediaInfo, fps: int) -> ClipInfo:
    """Frames as seen after the `fps` filter: the container count when the clip already runs at `fps`."""
    if info.frames and info.fps and abs(info.fps - fps) < 0.01:
        return ClipInfo(duration_s=info.duration_s, frames=info.frames)
    return ClipInfo(duration_s=info.duration_s, frames=frame_count(info.duration_s, fps))


def _video(ctx: StepContext) -> StepResult:
    ti = ctx.task_input
    cfg = ctx.config
    rc = cfg.render
    canvas, fps = ti.canvas, ti.fps
    cut_ids = [c.scene_id for c in ti.edit.clips] if ti.edit else [entry.scene.id for entry in ti.scenes]

    ctx.reporter.stage("probe clips", 0.05, code="prepare")
    clips: dict[str, ClipInfo] = {}
    paths: dict[str, Path] = {}
    for scene_id in cut_ids:
        path = ctx.input_path(clip_input_name(scene_id), what="rendered clip")
        info = media.probe(cfg.ffprobe, path)
        if not info.has_video or info.duration_s <= 0:
            raise MediaError(f"clip of scene {scene_id} has no video", retryable=False)
        clips[scene_id] = clip_info(info, fps)
        paths[scene_id] = path
    segments = plan_segments(ti.scenes, ti.edit, clips, fps)

    ctx.reporter.stage("render overlays", 0.1, code="template")
    layers: list[list[Path]] = []
    starts: list[list[float]] = []
    for i, segment in enumerate(segments):
        pngs = _render_layers(ctx, segment.scene, f"seg{i}")
        layers.append(pngs)
        starts.append(overlay_starts(len(pngs), segment.duration_s))
        ctx.reporter.progress(0.1 + 0.2 * (i + 1) / len(segments))

    ctx.reporter.stage(f"cut {len(segments)} clips", 0.3, code="compose")
    silent = ctx.work_dir / output_file_name("video_silent")
    args = cut_video_args(
        cfg.ffmpeg, [paths[s.scene.id] for s in segments], layers, segments, starts, silent,
        width=canvas.width, height=canvas.height, fps=fps, preset=rc.x264_preset, crf=rc.x264_crf,
    )
    proc.run(args, check_abort=ctx.reporter.check_abort, what="ffmpeg compose")
    silent_info = media.probe(cfg.ffprobe, silent)

    video = ctx.work_dir / output_file_name("video")
    meta: dict = {
        "duration_s": round(silent_info.duration_s, 3), "width": canvas.width, "height": canvas.height, "fps": fps,
        "segments": len(segments), "music": False,
    }
    music = ti.edit.music if ti.edit else None
    if music is not None:
        meta.update(_mix_music(ctx, silent, video, silent_info.duration_s))
    else:
        shutil.copyfile(silent, video)

    ctx.reporter.stage("poster", 0.95, code="compose")
    poster = ctx.work_dir / output_file_name("poster")
    _poster(ctx, silent, segments[0], layers[0], poster)
    return StepResult(files={"video": video, "video_silent": silent, "poster": poster}, meta=meta)


def _mix_music(ctx: StepContext, silent: Path, video: Path, video_duration_s: float) -> dict:
    ti = ctx.task_input
    cfg = ctx.config
    edit_music = ti.edit.music  # type: ignore[union-attr]
    track = ctx.input_path("music", what="the edit's music track")
    track_info = media.probe(cfg.ffprobe, track)
    if not track_info.has_audio:
        raise MediaError("music asset has no audio stream", retryable=False)
    track_duration = track_info.duration_s or (ti.music.duration_s if ti.music else 0.0)
    plan = plan_music(edit_music, video_duration_s, track_duration)
    ctx.reporter.stage("measure loudness", 0.7, code="music")
    _, stderr = proc.run_full(music_measure_args(cfg.ffmpeg, track, plan), check_abort=ctx.reporter.check_abort,
                              what="ffmpeg loudnorm")
    measured = parse_loudnorm(stderr)
    if measured is None:
        log.warning("loudness measurement unusable (silent track?); using single-pass loudnorm")
    ctx.reporter.stage("mix music", 0.8, code="music")
    proc.run(music_mix_args(cfg.ffmpeg, silent, track, plan, video, measured), check_abort=ctx.reporter.check_abort,
             what="ffmpeg mix")
    meta = {"music": True, "music_start_s": plan.start_at_s, "music_gain_db": plan.gain_db}
    if measured:
        meta["music_input_lufs"] = round(measured["input_i"], 2)
    return meta


def _poster(ctx: StepContext, silent: Path, first: Segment, layers: list[Path], out: Path) -> None:
    """First frame of the cut with every overlay layer of the first scene fully shown."""
    ti = ctx.task_input
    frame = ctx.work_dir / "poster-frame.png"
    proc.run(media.extract_frame_args(ctx.config.ffmpeg, silent, frame, at_s=0.0), check_abort=ctx.reporter.check_abort,
             what="ffmpeg poster")
    if not frame.exists():
        raise MediaError("could not extract the poster frame", retryable=False)
    base = cover(open_image(frame), ti.canvas.width, ti.canvas.height)
    save_jpeg(composite_layers(base, layers), out)


def _slides(ctx: StepContext) -> StepResult:
    ti = ctx.task_input
    canvas = ti.canvas
    files: dict[str, Path] = {}
    total = len(ti.scenes)
    for i, entry in enumerate(ti.scenes):
        scene = entry.scene
        ctx.reporter.stage(f"slide {i + 1}/{total}", 0.05 + 0.9 * i / total, code="compose")
        keyframe = ctx.input_path(keyframe_input_name(scene.id), what="approved keyframe")
        base = cover(open_image(keyframe), canvas.width, canvas.height)
        layers = _render_layers(ctx, scene, f"slide{i}")
        name = f"slide:{scene.id}"
        files[name] = save_png_rgb(composite_layers(base, layers), ctx.work_dir / output_file_name(name))
    if not files:
        raise InvalidTask("compose has no scenes")
    return StepResult(files=files, meta={"width": canvas.width, "height": canvas.height, "slides": len(files)})
