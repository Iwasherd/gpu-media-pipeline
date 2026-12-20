"""Prompt building for generated scenes (pure).

The scene's `prompt` describes the picture and `motion` the camera/subject movement. The worker only appends the
technical clauses the pipeline relies on: the flat chroma-green device screen for `device_screen` scenes (screen
replace keys it later), the style suffix and, for a `generated` scene with a reference image, the clause that pins
the reference.
"""

from __future__ import annotations

from .protocol import InvalidTask, Scene

_DEVICE = {
    "phone": "smartphone",
    "laptop": "laptop",
}


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) else text + "."


def device_screen_clause(device: str | None) -> str:
    name = _DEVICE.get(device or "phone", "smartphone")
    return (
        f"The {name} screen is fully visible, facing the camera, and shows a flat uniform bright chroma green "
        f"(#00FF00) with no interface, no reflections and no glare. The {name} screen is the only green thing in "
        f"the image: there are no green clothes, plants, walls or objects anywhere."
    )


def video_screen_clause(device: str | None) -> str:
    """Video models tend to 'switch on' a keyed screen; say it twice, positively."""
    name = _DEVICE.get(device or "phone", "smartphone")
    return (
        f"The {name} screen stays a flat, uniform chroma-key green (#00FF00) for the whole scene: it never lights up, "
        f"never turns white and never shows any content."
    )


def reference_clause() -> str:
    """The reference image of a `generated` keyframe; the scene prompt says where it appears."""
    return (
        "Reproduce the reference image exactly where the scene describes it (same shapes, letters, proportions and "
        "colors), printed flat on that surface with matching perspective and lighting. It is the only logo or text "
        "in the image."
    )


REFERENCE_VIDEO_CLAUSE = "The reference image stays sharp, flat and unchanged for the whole scene."


def keyframe_prompt(scene: Scene, style: str, reference: bool = False) -> str:
    """Prompt for a `generated`/`device_screen` keyframe; `reference` = generated from a reference image (generated only).

    The reference clause comes after the style so it wins over the style's "no text/logos" wording.
    """
    if not scene.prompt:
        raise InvalidTask(f"scene {scene.id} ({scene.kind}) has no prompt")
    parts = [_sentence(scene.prompt)]
    if scene.kind == "device_screen":
        parts.append(device_screen_clause(scene.device))
    if style.strip():
        parts.append(_sentence(style))
    if reference and scene.kind == "generated":
        parts.append(reference_clause())
    return " ".join(parts)


def video_prompt(scene: Scene) -> str:
    """Image-to-video prompt: the motion (or the scene prompt), plus the screen constraint."""
    base = scene.motion or scene.prompt
    if not base:
        raise InvalidTask(f"scene {scene.id} ({scene.kind}) has neither motion nor prompt")
    parts = [_sentence(base)]
    if scene.kind == "device_screen":
        parts.append(video_screen_clause(scene.device))
    if scene.kind == "generated" and scene.asset_id:
        parts.append(REFERENCE_VIDEO_CLAUSE)
    parts.append("Realistic.")
    return " ".join(parts)
