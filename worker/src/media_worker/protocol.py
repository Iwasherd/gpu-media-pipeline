"""Wire types of the worker protocol (docs/worker-protocol.md) and pure parsing.

Everything here is data plus validation; no I/O. Parsing errors raise
`InvalidTask`, which the loop reports as a non-retryable failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

TaskKind = Literal["keyframe", "clip", "compose"]
TASK_KINDS: tuple[str, ...] = ("keyframe", "clip", "compose")
CAPABILITIES: tuple[str, ...] = ("comfyui", "ffmpeg", "chrome", "remote_image")
WORKER_STATES: tuple[str, ...] = ("online", "paused", "gpu_busy")
# Machine codes of render progress stages (`stage_code` of the task heartbeat, worker-protocol.md).
# UIs map them to their own text; the free-text `stage` is for logs.
STAGE_CODES: tuple[str, ...] = (
    "prepare", "keyframe", "template", "clip", "interpolate", "resize",
    "screen_replace", "compose", "music", "encode", "upload",
)


def require_stage_code(code: str) -> str:
    """Returns `code` when it is a known stage code, else raises ValueError (a programming error)."""
    if code not in STAGE_CODES:
        raise ValueError(f"unknown stage code {code!r}; expected one of {', '.join(STAGE_CODES)}")
    return code


SCENE_KINDS: tuple[str, ...] = ("generated", "device_screen", "image_card", "end_card", "text_card")
GENERATED_KINDS: frozenset[str] = frozenset({"generated", "device_screen"})
TEMPLATE_KINDS: frozenset[str] = frozenset({"end_card", "text_card"})
# Kinds whose keyframes/clips never contain text, so compose burns their overlay.
OVERLAY_KINDS: frozenset[str] = frozenset({"generated", "device_screen", "image_card"})
OVERLAY_TEMPLATES: tuple[str, ...] = ("bubbles", "pills", "caption", "none")
DEVICES: tuple[str, ...] = ("phone", "laptop")
FORMATS: tuple[str, ...] = ("video", "slides")
# Who renders a project's generated/device_screen keyframes: the local GPU model (ComfyUI) or a remote image API.
PROJECT_KEYFRAME_MODELS: tuple[str, ...] = ("local", "remote")

# Exact content types per output name (docs/worker-protocol.md, "Output names").
OUTPUT_CONTENT_TYPES: dict[str, str] = {
    "keyframe": "image/png",
    "clip": "video/mp4",
    "video": "video/mp4",
    "video_silent": "video/mp4",
    "poster": "image/jpeg",
}

# File extension for a downloaded input by its content type.
INPUT_EXTENSIONS: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/mp4": ".m4a",
}

MAX_STAGE_CHARS = 80
MAX_ERROR_CHARS = 2000


class InvalidTask(ValueError):
    """The claimed task (or a local TaskInput) does not match the contract."""


# ----- Scene -------------------------------------------------------------------


@dataclass(frozen=True)
class SceneOverlay:
    template: str
    title: str | None = None
    lines: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return self.template == "none" or (not self.title and not self.lines)


@dataclass(frozen=True)
class Scene:
    id: str
    kind: str
    duration_s: float
    prompt: str | None = None
    motion: str | None = None
    device: str | None = None
    asset_id: str | None = None
    overlay: SceneOverlay | None = None

    @property
    def burns_overlay(self) -> bool:
        """True when compose must draw this scene's overlay on top of its media."""
        return self.kind in OVERLAY_KINDS and self.overlay is not None and not self.overlay.is_empty


@dataclass(frozen=True)
class AssetRef:
    id: str
    kind: str
    content_type: str

    @property
    def is_video(self) -> bool:
        return self.content_type.startswith("video/")


@dataclass(frozen=True)
class ProjectRef:
    id: str
    format: str
    title: str
    keyframe_model: str = "local"  # PROJECT_KEYFRAME_MODELS; older servers omit it


@dataclass(frozen=True)
class Canvas:
    width: int
    height: int


@dataclass(frozen=True)
class EditClip:
    scene_id: str
    in_s: float
    out_s: float


@dataclass(frozen=True)
class EditMusic:
    asset_id: str
    start_at_s: float
    gain_db: float
    fade_in_s: float
    fade_out_s: float


@dataclass(frozen=True)
class Edit:
    clips: tuple[EditClip, ...]
    music: EditMusic | None = None


@dataclass(frozen=True)
class MusicRef:
    asset_id: str
    duration_s: float


@dataclass(frozen=True)
class ComposeScene:
    scene: Scene
    clip_duration_s: float | None


@dataclass(frozen=True)
class TaskInput:
    kind: str
    project: ProjectRef
    canvas: Canvas
    fps: int
    # keyframe / clip
    scene: Scene | None = None
    scene_index: int = 0
    scene_count: int = 1
    seed: int = 0
    asset: AssetRef | None = None
    duration_s: float | None = None
    # compose
    scenes: tuple[ComposeScene, ...] = ()
    edit: Edit | None = None
    music: MusicRef | None = None

    def require_scene(self) -> Scene:
        if self.scene is None:
            raise InvalidTask(f"{self.kind} task has no scene")
        return self.scene


# ----- Claim --------------------------------------------------------------------


@dataclass(frozen=True)
class InputRef:
    url: str
    content_type: str

    @property
    def extension(self) -> str:
        return INPUT_EXTENSIONS.get(self.content_type, ".bin")


@dataclass(frozen=True)
class OutputSlot:
    key: str
    url: str
    content_type: str


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    attempt: int
    project_id: str
    scene_id: str | None
    lease_expires_at: str
    input: TaskInput
    inputs: dict[str, InputRef] = field(default_factory=dict)
    outputs: dict[str, OutputSlot] = field(default_factory=dict)


# ----- Parsing helpers ----------------------------------------------------------


def _obj(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidTask(f"{path} must be an object")
    return value


def _str(value: Any, path: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or (not optional and not value):
        raise InvalidTask(f"{path} must be a non-empty string")
    return value


def _opt_text(value: Any, path: str) -> str | None:
    """Optional free text: None or blank means absent."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidTask(f"{path} must be a string")
    return value if value.strip() else None


def _num(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidTask(f"{path} must be a finite number")
    return float(value)


def _int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidTask(f"{path} must be an integer")
    return value


def _enum(value: Any, path: str, allowed: tuple[str, ...], *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if value not in allowed:
        raise InvalidTask(f"{path} must be one of {', '.join(allowed)}")
    return value


def parse_overlay(raw: Any, path: str) -> SceneOverlay | None:
    if raw is None:
        return None
    obj = _obj(raw, path)
    template = _enum(obj.get("template"), f"{path}.template", OVERLAY_TEMPLATES)
    lines_raw = obj.get("lines")
    lines: list[str] = []
    if lines_raw is not None:
        if not isinstance(lines_raw, list):
            raise InvalidTask(f"{path}.lines must be an array")
        for i, line in enumerate(lines_raw):
            text = _opt_text(line, f"{path}.lines[{i}]")
            if text is not None:
                lines.append(text)
    return SceneOverlay(template=template, title=_opt_text(obj.get("title"), f"{path}.title"), lines=tuple(lines))


def parse_scene(raw: Any, path: str = "scene") -> Scene:
    obj = _obj(raw, path)
    duration = _num(obj.get("duration_s"), f"{path}.duration_s")
    if duration <= 0:
        raise InvalidTask(f"{path}.duration_s must be positive")
    return Scene(
        id=_str(obj.get("id"), f"{path}.id"),
        kind=_enum(obj.get("kind"), f"{path}.kind", SCENE_KINDS),
        duration_s=duration,
        prompt=_opt_text(obj.get("prompt"), f"{path}.prompt"),
        motion=_opt_text(obj.get("motion"), f"{path}.motion"),
        device=_enum(obj.get("device"), f"{path}.device", DEVICES, optional=True),
        asset_id=_opt_text(obj.get("asset_id"), f"{path}.asset_id"),
        overlay=parse_overlay(obj.get("overlay"), f"{path}.overlay"),
    )


def parse_edit(raw: Any, path: str = "edit") -> Edit | None:
    if raw is None:
        return None
    obj = _obj(raw, path)
    clips_raw = obj.get("clips")
    if not isinstance(clips_raw, list) or not clips_raw:
        raise InvalidTask(f"{path}.clips must be a non-empty array")
    clips = []
    seen: set[str] = set()
    for i, clip in enumerate(clips_raw):
        c = _obj(clip, f"{path}.clips[{i}]")
        scene_id = _str(c.get("scene_id"), f"{path}.clips[{i}].scene_id")
        if scene_id in seen:
            raise InvalidTask(f"{path}.clips[{i}].scene_id is duplicated")
        seen.add(scene_id)
        in_s = _num(c.get("in_s"), f"{path}.clips[{i}].in_s")
        out_s = _num(c.get("out_s"), f"{path}.clips[{i}].out_s")
        if in_s < 0 or out_s <= in_s:
            raise InvalidTask(f"{path}.clips[{i}] needs 0 <= in_s < out_s")
        clips.append(EditClip(scene_id=scene_id, in_s=in_s, out_s=out_s))
    music = None
    if obj.get("music") is not None:
        m = _obj(obj["music"], f"{path}.music")
        music = EditMusic(
            asset_id=_str(m.get("asset_id"), f"{path}.music.asset_id"),
            start_at_s=max(0.0, _num(m.get("start_at_s", 0.0), f"{path}.music.start_at_s")),
            gain_db=_num(m.get("gain_db", 0.0), f"{path}.music.gain_db"),
            fade_in_s=max(0.0, _num(m.get("fade_in_s", 0.0), f"{path}.music.fade_in_s")),
            fade_out_s=max(0.0, _num(m.get("fade_out_s", 0.0), f"{path}.music.fade_out_s")),
        )
    return Edit(clips=tuple(clips), music=music)


def parse_task_input(kind: str, raw: Any) -> TaskInput:
    """Parses the TaskInput snapshot of a task of `kind`."""
    if kind not in TASK_KINDS:
        raise InvalidTask(f"unknown task kind {kind!r}")
    obj = _obj(raw, "input")
    pkg = _obj(obj.get("project"), "input.project")
    project = ProjectRef(
        id=_str(pkg.get("id"), "input.project.id"),
        format=_enum(pkg.get("format"), "input.project.format", FORMATS),
        title=pkg.get("title") if isinstance(pkg.get("title"), str) else "",
        keyframe_model=_enum(pkg.get("keyframe_model"), "input.project.keyframe_model", PROJECT_KEYFRAME_MODELS,
                             optional=True) or "local",
    )
    cv = _obj(obj.get("canvas"), "input.canvas")
    canvas = Canvas(width=_int(cv.get("width"), "input.canvas.width"), height=_int(cv.get("height"), "input.canvas.height"))
    if not (16 <= canvas.width <= 4096 and 16 <= canvas.height <= 4096) or canvas.width % 2 or canvas.height % 2:
        raise InvalidTask("input.canvas must be even and within 16..4096 px")
    fps = _int(obj.get("fps", 30), "input.fps")
    if not 1 <= fps <= 120:
        raise InvalidTask("input.fps must be within 1..120")

    base = dict(kind=kind, project=project, canvas=canvas, fps=fps)
    if kind in ("keyframe", "clip"):
        asset = None
        if obj.get("asset") is not None:
            a = _obj(obj["asset"], "input.asset")
            asset = AssetRef(
                id=_str(a.get("id"), "input.asset.id"),
                kind=_str(a.get("kind"), "input.asset.kind"),
                content_type=_str(a.get("content_type"), "input.asset.content_type"),
            )
        seed = _int(obj.get("seed", 0), "input.seed")
        if not 0 <= seed <= 0xFFFFFFFF:
            raise InvalidTask("input.seed must be a u32")
        scene = parse_scene(obj.get("scene"), "input.scene")
        duration = scene.duration_s
        if kind == "clip":
            duration = _num(obj.get("duration_s", scene.duration_s), "input.duration_s")
            if duration <= 0:
                raise InvalidTask("input.duration_s must be positive")
        return TaskInput(
            **base,
            scene=scene,
            scene_index=_int(obj.get("scene_index", 0), "input.scene_index"),
            scene_count=_int(obj.get("scene_count", 1), "input.scene_count"),
            seed=seed,
            asset=asset,
            duration_s=duration,
        )

    scenes_raw = obj.get("scenes")
    if not isinstance(scenes_raw, list) or not scenes_raw:
        raise InvalidTask("input.scenes must be a non-empty array")
    scenes = []
    for i, entry in enumerate(scenes_raw):
        e = _obj(entry, f"input.scenes[{i}]")
        clip_duration = e.get("clip_duration_s")
        scenes.append(
            ComposeScene(
                scene=parse_scene(e.get("scene"), f"input.scenes[{i}].scene"),
                clip_duration_s=None if clip_duration is None else _num(clip_duration, f"input.scenes[{i}].clip_duration_s"),
            )
        )
    music = None
    if obj.get("music") is not None:
        m = _obj(obj["music"], "input.music")
        music = MusicRef(asset_id=_str(m.get("asset_id"), "input.music.asset_id"), duration_s=_num(m.get("duration_s"), "input.music.duration_s"))
    return TaskInput(**base, scenes=tuple(scenes), edit=parse_edit(obj.get("edit"), "input.edit"), music=music)


def parse_task(raw: Any) -> Task:
    """Parses a 200 `POST /claim` body."""
    obj = _obj(raw, "task")
    kind = _enum(obj.get("kind"), "task.kind", TASK_KINDS)
    inputs: dict[str, InputRef] = {}
    for name, ref in _obj(obj.get("inputs") or {}, "task.inputs").items():
        r = _obj(ref, f"task.inputs.{name}")
        inputs[name] = InputRef(url=_str(r.get("url"), f"task.inputs.{name}.url"), content_type=_str(r.get("content_type"), f"task.inputs.{name}.content_type"))
    outputs: dict[str, OutputSlot] = {}
    for name, slot in _obj(obj.get("outputs") or {}, "task.outputs").items():
        s = _obj(slot, f"task.outputs.{name}")
        outputs[name] = OutputSlot(
            key=_str(s.get("key"), f"task.outputs.{name}.key"),
            url=_str(s.get("url"), f"task.outputs.{name}.url"),
            content_type=_str(s.get("content_type"), f"task.outputs.{name}.content_type"),
        )
    if not outputs:
        raise InvalidTask("task.outputs is empty")
    return Task(
        id=_str(obj.get("id"), "task.id"),
        kind=kind,
        attempt=_int(obj.get("attempt", 1), "task.attempt"),
        project_id=_str(obj.get("project_id"), "task.project_id"),
        scene_id=_str(obj.get("scene_id"), "task.scene_id", optional=True),
        lease_expires_at=obj.get("lease_expires_at") or "",
        input=parse_task_input(kind, obj.get("input")),
        inputs=inputs,
        outputs=outputs,
    )


def parse_task_lenient(raw: Any) -> tuple[str | None, Task | None, InvalidTask | None]:
    """Returns (task id, task, error): lets the loop fail a claimed task whose input is invalid."""
    task_id = raw.get("id") if isinstance(raw, dict) and isinstance(raw.get("id"), str) else None
    try:
        return task_id, parse_task(raw), None
    except InvalidTask as exc:
        return task_id, None, exc


# ----- Expected outputs ----------------------------------------------------------


def expected_outputs(task_input: TaskInput) -> dict[str, str]:
    """Output name -> content type that a task must produce (docs/worker-protocol.md)."""
    if task_input.kind == "keyframe":
        return {"keyframe": "image/png"}
    if task_input.kind == "clip":
        return {"clip": "video/mp4"}
    if task_input.project.format == "video":
        return {"video": "video/mp4", "video_silent": "video/mp4", "poster": "image/jpeg"}
    return {f"slide:{entry.scene.id}": "image/png" for entry in task_input.scenes}


def output_file_name(name: str) -> str:
    """Local file name for an output (mirrors the `{file}` part of the output keys)."""
    fixed = {
        "keyframe": "keyframe.png",
        "clip": "clip.mp4",
        "video": "video.mp4",
        "video_silent": "video-silent.mp4",
        "poster": "poster.jpg",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("slide:"):
        return f"slide-{safe_name(name[len('slide:'):])}.png"
    return safe_name(name)


def safe_name(value: str) -> str:
    """A file-system-safe version of an input/output name (e.g. `clip:<uuid>`)."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)
    return cleaned.strip(".") or "file"


def required_capabilities(
    kind: str, scene_kind: str | None, keyframe_model: str = "local", has_reference: bool = False
) -> frozenset[str]:
    """Capability table of the contract (used for local checks and docs).

    `keyframe_model` is the project's choice; `remote` keyframes need the remote image API instead of ComfyUI
    (their clips still run on ComfyUI). A `generated` keyframe with a reference image (`has_reference`) is an
    image edit and always needs the remote API, whatever the model.
    """
    if kind == "compose":
        return frozenset({"ffmpeg", "chrome"})
    if kind == "keyframe" and scene_kind == "generated" and has_reference:
        return frozenset({"remote_image", "ffmpeg"})
    if kind == "keyframe" and scene_kind in GENERATED_KINDS and keyframe_model == "remote":
        return frozenset({"remote_image", "ffmpeg"})
    if scene_kind in GENERATED_KINDS:
        return frozenset({"comfyui", "ffmpeg"})
    if kind == "keyframe":
        return frozenset({"chrome", "ffmpeg"})
    return frozenset({"ffmpeg"})


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "\u2026"
