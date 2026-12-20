"""Still-image helpers (Pillow): cover-crop to the canvas, layer compositing, format conversion."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps

from .config import ModelConfig
from .errors import MediaError
from .protocol import Canvas


def generation_size(canvas: Canvas, models: ModelConfig, keyframe_model: str = "local") -> tuple[int, int]:
    """Keyframe generation size for a canvas: 9:16-ish canvases use the portrait size, others the 4:5 feed size.

    `keyframe_model` is the project's choice (`local` = `models.keyframe_model` on ComfyUI, `remote` = the remote
    image API). Landscape canvases swap the portrait size (not produced by the server today).
    """
    if keyframe_model == "remote":
        portrait, feed = models.remote_image_portrait, models.remote_image_feed
    elif models.keyframe_model == "qwen_image":
        portrait, feed = models.qwen_image_portrait, models.qwen_image_feed
    else:
        portrait, feed = models.zimage_portrait, models.zimage_feed
    ratio = canvas.height / canvas.width
    if ratio >= 1.5:
        return portrait
    if ratio >= 1.0:
        return feed
    w, h = portrait
    return h, w


def wan_size(canvas: Canvas, models: ModelConfig) -> tuple[int, int]:
    """Wan I2V size oriented like the canvas."""
    w, h = models.wan_width, models.wan_height
    if (canvas.width > canvas.height) != (w > h):
        w, h = h, w
    return w, h


def cover(img: Image.Image, width: int, height: int) -> Image.Image:
    """Scale to cover width x height (lanczos) and center-crop."""
    return ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def open_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as img:
            img.load()
            return ImageOps.exif_transpose(img) or img
    except (OSError, ValueError) as exc:
        raise MediaError(f"cannot read image {path.name}: {exc.__class__.__name__}", retryable=False) from exc


def save_png_rgb(img: Image.Image, out: Path) -> Path:
    """Opaque 8-bit RGB PNG (keyframes and slides never carry alpha)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = img
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (10, 11, 14))
        flat.paste(rgba, mask=rgba.getchannel("A"))
    elif img.mode != "RGB":
        flat = img.convert("RGB")
    flat.save(out, format="PNG", optimize=False)
    return out


def cover_to_png(src: Path, out: Path, width: int, height: int) -> Path:
    return save_png_rgb(cover(open_image(src), width, height), out)


def composite_layers(base: Image.Image, layers: Sequence[Path]) -> Image.Image:
    """Alpha-composites full-canvas RGBA layers over `base` (same size) in order."""
    result = base.convert("RGBA")
    for layer_path in layers:
        with Image.open(layer_path) as layer:
            layer = layer.convert("RGBA")
            if layer.size != result.size:
                layer = layer.resize(result.size, Image.Resampling.LANCZOS)
            result = Image.alpha_composite(result, layer)
    return result


def save_jpeg(img: Image.Image, out: Path, quality: int = 90) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, format="JPEG", quality=quality, optimize=True, progressive=True)
    return out
