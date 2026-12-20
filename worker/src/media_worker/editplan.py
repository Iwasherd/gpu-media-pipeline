"""Compose planning (pure): the cut from an Edit, overlay timing, the video filtergraph and the music chain.

Nothing here touches the file system or runs processes, so every rule is unit-tested.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .errors import StepError
from .media import cover_filter, fmt, x264_args
from .protocol import ComposeScene, Edit, EditMusic, InvalidTask, Scene

OVERLAY_FADE_S = 0.2
FIRST_OVERLAY_AT_S = 0.3
BUBBLE_STAGGER_S = 0.6
LOUDNESS_I = -14.0
LOUDNESS_TP = -1.5
LOUDNESS_LRA = 11.0


@dataclass(frozen=True)
class ClipInfo:
    duration_s: float
    frames: int


@dataclass(frozen=True)
class Segment:
    scene: Scene
    input_name: str
    start_frame: int
    end_frame: int  # exclusive
    fps: int

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def in_s(self) -> float:
        return self.start_frame / self.fps

    @property
    def out_s(self) -> float:
        return self.end_frame / self.fps

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps


def clip_input_name(scene_id: str) -> str:
    return f"clip:{scene_id}"


def plan_segments(
    scenes: Sequence[ComposeScene],
    edit: Edit | None,
    clips: Mapping[str, ClipInfo],
    fps: int,
) -> list[Segment]:
    """The cut: edit clips in edit order with their trims, or every scene in script order, full length.

    Trims are snapped to frames and clamped to the rendered clip (the server
    validated against the recorded duration; the probe is the truth).
    """
    by_id = {entry.scene.id: entry.scene for entry in scenes}
    if edit is None:
        order = [(entry.scene.id, 0.0, None) for entry in scenes]
    else:
        order = [(clip.scene_id, clip.in_s, clip.out_s) for clip in edit.clips]
    segments: list[Segment] = []
    for scene_id, in_s, out_s in order:
        scene = by_id.get(scene_id)
        if scene is None:
            raise InvalidTask(f"edit references scene {scene_id} that is not in the compose input")
        info = clips.get(scene_id)
        if info is None:
            raise InvalidTask(f"no clip input for scene {scene_id}")
        total = max(1, info.frames)
        start = min(max(0, int(round(in_s * fps))), total - 1)
        end = total if out_s is None else min(total, int(round(out_s * fps)))
        if end - start < 1:
            raise InvalidTask(f"trim of scene {scene_id} leaves no frames")
        segments.append(Segment(scene=scene, input_name=clip_input_name(scene_id), start_frame=start, end_frame=end, fps=fps))
    return segments


def total_frames(segments: Sequence[Segment]) -> int:
    return sum(s.frames for s in segments)


def overlay_starts(layer_count: int, duration_s: float) -> list[float]:
    """Appearance time of each overlay layer inside a segment (segment-local seconds).

    The first layer appears after a short beat; bubbles then appear one by one,
    squeezed so the last one is on screen for at least half the segment.
    """
    if layer_count <= 0:
        return []
    first = min(FIRST_OVERLAY_AT_S, duration_s * 0.1)
    if layer_count == 1:
        return [round(first, 3)]
    budget = max(0.0, duration_s * 0.5 - first)
    stagger = min(BUBBLE_STAGGER_S, budget / (layer_count - 1))
    return [round(first + i * stagger, 3) for i in range(layer_count)]


def cut_filter(
    segments: Sequence[Segment],
    layer_starts: Sequence[Sequence[float]],
    *,
    width: int,
    height: int,
    fps: int,
) -> str:
    """filter_complex for the silent video.

    Input order: one clip per segment (0..N-1), then one looped PNG per overlay
    layer, segment by segment. Each segment is fps-normalised, trimmed by frame,
    scaled to the canvas, overlaid with its layers inside the segment's window
    (alpha fade-in), then all segments are concatenated.
    """
    if len(layer_starts) != len(segments):
        raise ValueError("layer_starts must have one entry per segment")
    parts: list[str] = []
    labels: list[str] = []
    next_input = len(segments)
    for i, segment in enumerate(segments):
        cur = f"v{i}"
        parts.append(
            f"[{i}:v]fps={fps},trim=start_frame={segment.start_frame}:end_frame={segment.end_frame},"
            f"setpts=PTS-STARTPTS,{cover_filter(width, height)},format=yuv420p[{cur}]"
        )
        end = segment.duration_s
        for k, start in enumerate(layer_starts[i]):
            src = next_input
            next_input += 1
            parts.append(f"[{src}:v]format=rgba,fade=t=in:st={fmt(start)}:d={fmt(OVERLAY_FADE_S)}:alpha=1[o{i}_{k}]")
            out = f"v{i}_{k}"
            parts.append(f"[{cur}][o{i}_{k}]overlay=0:0:enable='between(t,{fmt(start)},{fmt(end)})':eof_action=pass[{out}]")
            cur = out
        parts.append(f"[{cur}]format=yuv420p,setsar=1[s{i}]")
        labels.append(f"[s{i}]")
    parts.append(f"{''.join(labels)}concat=n={len(segments)}:v=1:a=0[vout]")
    return ";".join(parts)


def cut_video_args(
    ffmpeg: str,
    clip_paths: Sequence[Path],
    layer_pngs: Sequence[Sequence[Path]],
    segments: Sequence[Segment],
    layer_starts: Sequence[Sequence[float]],
    out: Path,
    *,
    width: int,
    height: int,
    fps: int,
    preset: str,
    crf: int,
) -> list[str]:
    if len(clip_paths) != len(segments) or len(layer_pngs) != len(segments):
        raise ValueError("one clip and one layer list per segment")
    args: list[str] = [ffmpeg, "-v", "error", "-y"]
    for path in clip_paths:
        args += ["-i", str(path)]
    for segment, pngs in zip(segments, layer_pngs, strict=False):
        for png in pngs:
            args += ["-loop", "1", "-framerate", str(fps), "-t", fmt(segment.duration_s), "-i", str(png)]
    graph = cut_filter(segments, layer_starts, width=width, height=height, fps=fps)
    return [
        *args, "-filter_complex", graph, "-map", "[vout]", "-an",
        "-frames:v", str(total_frames(segments)), *x264_args(preset, crf, fps), str(out),
    ]


# ----- Music -----------------------------------------------------------------------


@dataclass(frozen=True)
class MusicPlan:
    start_at_s: float
    gain_db: float
    fade_in_s: float
    fade_out_s: float
    fade_out_start_s: float
    video_duration_s: float

    @property
    def audible_s(self) -> float:
        return self.fade_out_start_s + self.fade_out_s


def plan_music(music: EditMusic, video_duration_s: float, track_duration_s: float) -> MusicPlan:
    """Clamps the edit's music settings to the probed track and the cut length."""
    if track_duration_s <= 0:
        raise StepError("music track has no duration", retryable=False)
    start = max(0.0, music.start_at_s)
    available = track_duration_s - start
    if available < 0.1:
        raise StepError(
            f"music start_at_s {start:.2f}s is beyond the track ({track_duration_s:.2f}s)", retryable=False
        )
    audible = min(video_duration_s, available)
    fade_in = min(max(0.0, music.fade_in_s), audible)
    fade_out = min(max(0.0, music.fade_out_s), audible)
    if fade_in + fade_out > audible and fade_in + fade_out > 0:
        scale = audible / (fade_in + fade_out)
        fade_in, fade_out = fade_in * scale, fade_out * scale
    gain = min(6.0, max(-30.0, music.gain_db))
    return MusicPlan(
        start_at_s=round(start, 4),
        gain_db=round(gain, 3),
        fade_in_s=round(fade_in, 4),
        fade_out_s=round(fade_out, 4),
        fade_out_start_s=round(audible - fade_out, 4),
        video_duration_s=round(video_duration_s, 4),
    )


def music_chain(plan: MusicPlan) -> str:
    """atrim from start_at_s, gain, afade in/out, padded and cut to the video (before loudness)."""
    chain = [f"atrim=start={fmt(plan.start_at_s)}", "asetpts=PTS-STARTPTS", f"volume={fmt(plan.gain_db)}dB"]
    if plan.fade_in_s > 0:
        chain.append(f"afade=t=in:st=0:d={fmt(plan.fade_in_s)}")
    if plan.fade_out_s > 0:
        chain.append(f"afade=t=out:st={fmt(plan.fade_out_start_s)}:d={fmt(plan.fade_out_s)}")
    chain += ["apad", f"atrim=end={fmt(plan.video_duration_s)}", "asetpts=PTS-STARTPTS"]
    return ",".join(chain)


def loudnorm_filter(measured: Mapping[str, float] | None = None) -> str:
    base = f"loudnorm=I={fmt(LOUDNESS_I)}:TP={fmt(LOUDNESS_TP)}:LRA={fmt(LOUDNESS_LRA)}"
    if not measured:
        return base
    return (
        f"{base}:measured_I={fmt(measured['input_i'])}:measured_TP={fmt(measured['input_tp'])}"
        f":measured_LRA={fmt(measured['input_lra'])}:measured_thresh={fmt(measured['input_thresh'])}"
        f":offset={fmt(measured['target_offset'])}:linear=true"
    )


def music_measure_args(ffmpeg: str, music: Path, plan: MusicPlan) -> list[str]:
    """Pass 1: measure the loudness of the prepared music (loudnorm prints JSON on stderr)."""
    graph = f"[0:a]{music_chain(plan)},{loudnorm_filter()}:print_format=json[a]"
    return [ffmpeg, "-hide_banner", "-nostats", "-v", "info", "-i", str(music), "-filter_complex", graph, "-map", "[a]", "-f", "null", "-"]


def music_mix_args(ffmpeg: str, video: Path, music: Path, plan: MusicPlan, out: Path, measured: Mapping[str, float] | None) -> list[str]:
    """Pass 2: the silent video's video (copied) plus the normalised music as AAC 192k."""
    graph = f"[1:a]{music_chain(plan)},{loudnorm_filter(measured)},aresample=48000[aout]"
    return [
        ffmpeg, "-v", "error", "-y", "-i", str(video), "-i", str(music),
        "-filter_complex", graph, "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000",
        "-t", fmt(plan.video_duration_s), "-movflags", "+faststart", str(out),
    ]


_LOUDNORM_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")


def parse_loudnorm(stderr: str) -> dict[str, float] | None:
    """The measured values of a loudnorm pass-1 run, or None when unusable (e.g. silence)."""
    blocks = re.findall(r"\{[^{}]*\}", stderr)
    for block in reversed(blocks):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not all(k in data for k in _LOUDNORM_KEYS):
            continue
        try:
            values = {k: float(data[k]) for k in _LOUDNORM_KEYS}
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in values.values()):
            return None
        return values
    return None
