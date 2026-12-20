"""ffmpeg/ffprobe command builders (pure) and thin runners.

Every builder returns an argument list; nothing goes through a shell and no
admin-provided text ever reaches a filter expression (overlays are PNGs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import proc
from .errors import MediaError


def fmt(value: float) -> str:
    """Stable decimal formatting for filter arguments (no exponent, trimmed)."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def cover_filter(width: int, height: int) -> str:
    """Scale to cover the canvas with lanczos, center-crop, square pixels."""
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1"
    )


def x264_args(preset: str, crf: int, fps: int) -> list[str]:
    return [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", str(fps), "-movflags", "+faststart",
    ]


def frames_to_clip_args(
    ffmpeg: str,
    pattern: Path,
    out: Path,
    *,
    in_fps: float,
    out_fps: int,
    width: int,
    height: int,
    frames: int,
    stretch: float = 1.0,
    preset: str = "medium",
    crf: int = 17,
) -> list[str]:
    """PNG sequence -> H.264 clip at exactly `frames` frames of `out_fps`, lanczos to the canvas."""
    chain = []
    if stretch > 1.0001:
        chain.append(f"setpts={fmt(stretch)}*PTS")
    chain += [f"fps={out_fps}", cover_filter(width, height), "format=yuv420p"]
    return [
        ffmpeg, "-v", "error", "-y", "-framerate", fmt(in_fps), "-i", str(pattern),
        "-vf", ",".join(chain), "-frames:v", str(frames), "-an",
        *x264_args(preset, crf, out_fps), str(out),
    ]


def ken_burns_filter(
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    zoom_start: float,
    zoom_end: float,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
    prescale: int = 4,
) -> str:
    """zoompan over a still, pre-upscaled `prescale`x so the sub-pixel motion does not jitter (kenburns.sh)."""
    pw, ph = width * prescale, height * prescale
    steps = max(1, frames - 1)
    zoom = f"{fmt(zoom_start)}+({fmt(zoom_end - zoom_start)})*on/{steps}"
    fx, fy = min(1.0, max(0.0, focus_x)), min(1.0, max(0.0, focus_y))
    x = f"max(0,min(iw-iw/zoom,{fmt(fx)}*iw-iw/zoom/2))"
    y = f"max(0,min(ih-ih/zoom,{fmt(fy)}*ih-ih/zoom/2))"
    return (
        f"scale={pw}:{ph}:force_original_aspect_ratio=increase:flags=lanczos,crop={pw}:{ph},"
        f"zoompan=z='{zoom}':x='{x}':y='{y}':d={frames}:s={width}x{height}:fps={fps},"
        f"setsar=1,format=yuv420p"
    )


def ken_burns_args(
    ffmpeg: str,
    image: Path,
    out: Path,
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    zoom_start: float,
    zoom_end: float,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
    prescale: int = 4,
    preset: str = "medium",
    crf: int = 17,
) -> list[str]:
    vf = ken_burns_filter(
        width=width, height=height, fps=fps, frames=frames, zoom_start=zoom_start, zoom_end=zoom_end,
        focus_x=focus_x, focus_y=focus_y, prescale=prescale,
    )
    return [
        ffmpeg, "-v", "error", "-y", "-i", str(image), "-vf", vf, "-frames:v", str(frames), "-an",
        *x264_args(preset, crf, fps), str(out),
    ]


def normalize_video_args(ffmpeg: str, src: Path, out: Path, *, fps: int) -> list[str]:
    """A screen recording resampled to `fps` (the compositor reads one UI frame per scene frame)."""
    return [
        ffmpeg, "-v", "error", "-y", "-i", str(src), "-vf", f"fps={fps},format=yuv420p", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", str(out),
    ]


def scene_upscale_args(ffmpeg: str, src: Path, out: Path, *, width: int, height: int) -> list[str]:
    """Intermediate high-quality upscale before screen replace (UI text stays crisp)."""
    return [
        ffmpeg, "-v", "error", "-y", "-i", str(src), "-vf", f"{cover_filter(width, height)},format=yuv420p", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", str(out),
    ]


def extract_frame_args(ffmpeg: str, video: Path, out: Path, *, at_s: float = 0.0) -> list[str]:
    return [ffmpeg, "-v", "error", "-y", "-ss", fmt(max(0.0, at_s)), "-i", str(video), "-frames:v", "1", str(out)]


def probe_args(ffprobe: str, path: Path) -> list[str]:
    return [
        ffprobe, "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,pix_fmt,duration",
        "-of", "json", str(path),
    ]


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    width: int | None
    height: int | None
    fps: float | None
    frames: int | None
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    pix_fmt: str | None = None


def _rate(text: str | None) -> float | None:
    if not text or text in ("0/0",):
        return None
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            return float(num) / float(den) if float(den) else None
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_probe(text: str) -> MediaInfo:
    data = json.loads(text)
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = None
    for candidate in ((data.get("format") or {}).get("duration"), (video or {}).get("duration"), (audio or {}).get("duration")):
        try:
            duration = float(candidate)
            break
        except (TypeError, ValueError):
            continue
    frames = None
    if video and str(video.get("nb_frames", "")).isdigit():
        frames = int(video["nb_frames"])
    return MediaInfo(
        duration_s=duration or 0.0,
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        fps=_rate(video.get("r_frame_rate")) if video else None,
        frames=frames,
        has_video=video is not None,
        has_audio=audio is not None,
        video_codec=video.get("codec_name") if video else None,
        pix_fmt=video.get("pix_fmt") if video else None,
    )


def probe(ffprobe: str, path: Path) -> MediaInfo:
    try:
        return parse_probe(proc.run(probe_args(ffprobe, path), timeout_s=60, what="ffprobe"))
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {path.name}", retryable=False) from exc
