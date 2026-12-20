"""CPU mock backends: deterministic synthetic images and frames instead of ComfyUI and the remote image API.

`MockComfy` implements the part of `ComfyClient` the steps use (`system_stats`, `run`, `upload_image`,
`download_image`, `cleanup`, `free`, `close`). It reads the width, height, prompt, seed, frame count and RIFE
multiplier out of the same graphs the real client would submit, so the steps run unchanged and the whole worker is
exercised end to end without a GPU. `MockRemoteImage` does the same for `RemoteImageClient`.

Images are a seeded gradient with the prompt hash drawn on it. A prompt that asks for a chroma-green device screen
gets a flat #00FF00 rectangle, so `detect_keyframe_screen` and the screen tracker work on mock output.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .comfy import UPLOAD_SUBFOLDER, ImageRef
from .errors import ComfyError
from .graphs import Graph, output_node_ids
from .remote_image import GeneratedImage

MOCK_MODEL = "mock"
SCREEN_MARKER = "chroma green"


def _digest(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()


def wants_green_screen(prompt: str) -> bool:
    return SCREEN_MARKER in prompt.lower()


def render_image(prompt: str, width: int, height: int, seed: int) -> Image.Image:
    """A deterministic RGB picture: seeded diagonal gradient, prompt hash, optional flat green screen."""
    d = _digest(prompt, seed)
    c1 = np.array([60 + d[0] % 120, 40 + d[1] % 120, 70 + d[2] % 120], dtype=np.float32)
    c2 = np.array([30 + d[3] % 90, 60 + d[4] % 120, 90 + d[5] % 120], dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = ((xx / max(1, width - 1)) + (yy / max(1, height - 1))) / 2.0
    arr = c1[None, None, :] * (1 - t[..., None]) + c2[None, None, :] * t[..., None]
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)
    draw.text((max(4, width // 40), max(4, height // 60)), f"mock {d[:4].hex()} seed {seed}", fill=(235, 235, 235))
    if wants_green_screen(prompt):
        if "laptop" in prompt.lower():
            sw = int(width * 0.55)
            sh = int(sw / 1.6)
        else:
            sh = int(height * 0.34)
            sw = sh // 2
        x0, y0 = (width - sw) // 2, int(height * 0.30)
        draw.rectangle((x0 - 10, y0 - 10, x0 + sw + 10, y0 + sh + 10), fill=(18, 18, 20))  # device bezel
        draw.rectangle((x0, y0, x0 + sw, y0 + sh), fill=(0, 255, 0))
    return img


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _node(graph: Graph, class_types: tuple[str, ...]) -> dict[str, Any] | None:
    for node in graph.values():
        if node.get("class_type") in class_types:
            return node
    return None


class MockComfy:
    """Stands in for `ComfyClient`; keeps its files in a private temp directory."""

    def __init__(self, root: Path | None = None):
        self._owns_root = root is None
        self._root = Path(tempfile.mkdtemp(prefix="mock-comfy-")) if root is None else root
        self._root.mkdir(parents=True, exist_ok=True)
        self._uploads: dict[str, Path] = {}
        self._family: str | None = None
        self.runs: list[str] = []  # "txt2img" / "i2v", for tests

    # ----- health / memory ----------------------------------------------------------------

    def system_stats(self) -> dict[str, Any] | None:
        return {"system": {"mock": True}, "devices": []}

    def free(self) -> None:
        return None

    def ensure_family(self, family: str) -> None:
        self._family = family

    def close(self) -> None:
        if self._owns_root:
            shutil.rmtree(self._root, ignore_errors=True)

    # ----- files ----------------------------------------------------------------------------

    def upload_image(self, path: Path, name: str) -> str:
        stored = f"{UPLOAD_SUBFOLDER}/{name}"
        dest = self._root / "input" / stored
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        self._uploads[stored] = dest
        return stored

    def download_image(self, ref: ImageRef, dest: Path) -> Path:
        src = self._root / ref.type / ref.subfolder / ref.filename
        if not src.is_file():
            raise ComfyError(f"mock ComfyUI has no image {ref.filename}", retryable=True)
        shutil.copyfile(src, dest)
        return dest

    def cleanup(self, refs: list[ImageRef], uploaded: list[str], prompt_id: str | None = None) -> None:
        for ref in refs:
            (self._root / ref.type / ref.subfolder / ref.filename).unlink(missing_ok=True)
        for name in uploaded:
            self._uploads.pop(name, None)
            (self._root / "input" / name).unlink(missing_ok=True)

    # ----- prompts ---------------------------------------------------------------------------

    def run(
        self,
        graph: Graph,
        *,
        family: str,
        check_abort: Callable[[], None] | None = None,
        on_progress: Callable[[float], None] | None = None,
        expected_s: float = 60.0,
        timeout_s: float = 1800.0,
    ) -> tuple[str, list[ImageRef]]:
        self.ensure_family(family)
        if check_abort:
            check_abort()
        prompt_id = f"mock-{uuid.uuid4()}"
        video = _node(graph, ("WanImageToVideo", "WanFirstLastFrameToVideo"))
        if video is not None:
            refs = self._i2v(graph, video, prompt_id, check_abort, on_progress)
            self.runs.append("i2v")
        else:
            refs = self._txt2img(graph, prompt_id)
            self.runs.append("txt2img")
        if on_progress:
            on_progress(0.95)
        if not output_node_ids(graph):
            raise ComfyError("mock graph has no output node", retryable=False)
        return prompt_id, refs

    def _write(self, img: Image.Image, prompt_id: str, name: str) -> ImageRef:
        folder = self._root / "temp"
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"{prompt_id}-{name}.png"
        img.save(folder / filename, format="PNG", compress_level=1)
        return ImageRef(filename=filename, subfolder="", type="temp")

    def _txt2img(self, graph: Graph, prompt_id: str) -> list[ImageRef]:
        latent = _node(graph, ("EmptySD3LatentImage",))
        text = _node(graph, ("CLIPTextEncode",))
        sampler = _node(graph, ("KSampler",))
        if latent is None or text is None or sampler is None:
            raise ComfyError("mock ComfyUI does not understand this text-to-image graph", retryable=False)
        width, height = int(latent["inputs"]["width"]), int(latent["inputs"]["height"])
        img = render_image(str(text["inputs"]["text"]), width, height, int(sampler["inputs"]["seed"]))
        return [self._write(img, prompt_id, "txt2img")]

    def _i2v(
        self,
        graph: Graph,
        video: dict[str, Any],
        prompt_id: str,
        check_abort: Callable[[], None] | None,
        on_progress: Callable[[float], None] | None,
    ) -> list[ImageRef]:
        inputs = video["inputs"]
        width, height, length = int(inputs["width"]), int(inputs["height"]), int(inputs["length"])
        load = _node(graph, ("LoadImage",))
        start_path = self._uploads.get(str(load["inputs"]["image"])) if load else None
        if start_path is None:
            raise ComfyError("mock ComfyUI: the start image was not uploaded", retryable=True)
        with Image.open(start_path) as start:
            base = np.asarray(start.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
        rife = _node(graph, ("RIFE VFI",))
        multiplier = int(rife["inputs"]["multiplier"]) if rife else 1
        total = (length - 1) * multiplier + 1 if multiplier > 1 else length
        refs = []
        for i in range(total):
            if check_abort:
                check_abort()
            # A slow horizontal drift (about 6 px over the whole clip) keeps the motion trackable.
            shift = int(round(6 * i / max(1, total - 1)))
            frame = np.roll(base, shift, axis=1)
            refs.append(self._write(Image.fromarray(frame, "RGB"), prompt_id, f"{i:05d}"))
            if on_progress and i % 16 == 0:
                on_progress(0.9 * i / total)
        return refs


class MockRemoteImage:
    """Stands in for `RemoteImageClient`: returns a deterministic PNG, no network."""

    def __init__(self, model: str = MOCK_MODEL):
        self.model = model
        self.calls: list[str] = []  # "generate" / "edit", for tests

    def close(self) -> None:
        return None

    def generate(self, prompt: str, width: int, height: int, *, check_abort: Callable[[], None] | None = None) -> GeneratedImage:
        if check_abort:
            check_abort()
        self.calls.append("generate")
        png = png_bytes(render_image(prompt, width, height, int.from_bytes(_digest(prompt)[:4], "big")))
        return GeneratedImage(png=png, model=self.model, usage={"total_tokens": 10, "input_tokens": 4, "output_tokens": 6})

    def edit(
        self, prompt: str, image_png: bytes, width: int, height: int, *, check_abort: Callable[[], None] | None = None
    ) -> GeneratedImage:
        if check_abort:
            check_abort()
        self.calls.append("edit")
        canvas = render_image(prompt, width, height, int.from_bytes(_digest(prompt, "edit")[:4], "big"))
        with Image.open(io.BytesIO(image_png)) as ref:
            ref = ref.convert("RGBA")
            ref.thumbnail((width // 3, height // 3))
            canvas.paste(ref, ((width - ref.width) // 2, int(height * 0.08)), ref)
        return GeneratedImage(png=png_bytes(canvas), model=self.model, usage={"total_tokens": 12})
