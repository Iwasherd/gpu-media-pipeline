"""Keyframe step: the keyframe model for generated/device_screen, HTML templates for image_card/end_card/text_card.

Generated keyframes come from the local model on ComfyUI (Qwen-Image or Z-Image, `models.keyframe_model`)
or, when the project chose `remote`, from the remote image API over HTTP. A `generated` task with an `asset`
input (the reference image) always goes to a remote image edit, whatever the project
chose: the server routes those tasks to workers with the `remote_image` capability.

Output: `keyframe` PNG at exactly the canvas size. Only end_card/text_card
keyframes contain text (docs/worker-protocol.md, "Media conventions").
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .. import media, proc, templates
from ..errors import MediaError, StepError
from ..graphs import FAMILY_IMAGE, keyframe_txt2img
from ..imaging import cover, generation_size, open_image, save_png_rgb
from ..prompts import keyframe_prompt
from ..protocol import InvalidTask, TaskInput
from ..remote_image import usage_meta
from ..screen_replace import KeyframeScreen, detect_keyframe_screen
from . import StepContext, StepResult

if TYPE_CHECKING:
    from ..remote_image import RemoteImageClient

log = logging.getLogger(__name__)

KEYFRAME_EXPECTED_S = {"qwen_image": 45.0, "z_image": 35.0}
KEYFRAME_MODEL_META = {"qwen_image": "qwen_image_2512", "z_image": "z_image_turbo"}


def run_keyframe(ctx: StepContext) -> StepResult:
    scene = ctx.task_input.require_scene()
    out = ctx.work_dir / "keyframe.png"
    if scene.kind in ("generated", "device_screen"):
        meta = _generated(ctx, out)
    elif scene.kind == "image_card":
        meta = _image_card(ctx, out)
    elif scene.kind == "end_card":
        meta = _template(ctx, out, "end_card")
    elif scene.kind == "text_card":
        meta = _template(ctx, out, "text_card")
    else:  # parse_scene already restricts kinds
        raise InvalidTask(f"unsupported scene kind {scene.kind!r}")
    canvas = ctx.task_input.canvas
    return StepResult(files={"keyframe": out}, meta={"width": canvas.width, "height": canvas.height, **meta})


def keyframe_seeds(seed: int, attempt: int, tries: int) -> list[int]:
    """Keyframe seeds for one task attempt: server retries continue the sequence instead of repeating it (pure)."""
    tries = max(1, tries)
    first = seed + (max(1, attempt) - 1) * tries
    return [(first + k) % 2**32 for k in range(tries)]


def _generated(ctx: StepContext, out: Path) -> dict:
    ti = ctx.task_input
    scene = ti.require_scene()
    models = ctx.config.models
    reference = _reference_png(ctx) if scene.kind == "generated" and "asset" in ctx.inputs else None
    use_remote = ti.project.keyframe_model == "remote" or reference is not None
    prompt = keyframe_prompt(scene, ctx.config.render.scene_style, reference=reference is not None)
    width, height = generation_size(ti.canvas, models, "remote" if use_remote else ti.project.keyframe_model)
    device_screen = scene.kind == "device_screen"
    seeds = keyframe_seeds(ti.seed, ctx.attempt, ctx.config.render.screen_keyframe_attempts) if device_screen else [ti.seed]
    meta: dict = {"gen_width": width, "gen_height": height}
    if use_remote:
        remote = ctx.require_remote()
        meta = {"model": remote.model, "keyframe_model": "remote", **meta}
        if reference is not None:
            meta["reference"] = True

        def generate(k: int, seed: int, lo: float, hi: float) -> Image.Image:
            # The remote API has no seed: the seeds only label the attempts (device_screen screen retries).
            label = f" {k + 1}/{len(seeds)}" if len(seeds) > 1 else ""
            if reference is not None:
                label += " from reference"
            return _remote(ctx, remote, prompt, width, height, f"{remote.model} keyframe{label}", seed, lo, hi, meta,
                              reference=reference)
    else:
        meta = {"model": KEYFRAME_MODEL_META[models.keyframe_model], **meta}

        def generate(k: int, seed: int, lo: float, hi: float) -> Image.Image:
            return _txt2img(ctx, prompt, width, height, seed, lo, hi)
    fallback = None  # (image, detection, seed): a usable screen with stray green elsewhere
    problems = []
    span = 0.88 / len(seeds)
    for k, seed in enumerate(seeds):
        img = generate(k, seed, 0.02 + k * span, 0.02 + (k + 1) * span)
        if not device_screen:
            save_png_rgb(img, out)
            return {**meta, "seed": seed}
        found = detect_keyframe_screen(np.asarray(img)[..., ::-1].copy(), scene.device)
        if found.ok:
            return _accept_screen(img, found, seed, k + 1, out, meta)
        problems.append(f"{f'attempt {k + 1}' if use_remote else f'seed {seed}'}: {found.problem}")
        log.warning("device_screen keyframe attempt %d/%d rejected (%s)", k + 1, len(seeds), found.problem)
        if found.quad is not None and (fallback is None or found.stray_fraction < fallback[1].stray_fraction):
            fallback = (img, found, seed)
    if fallback is not None:
        # The screen itself is fine; the stray green stays as it is (tracking and compositing only look at the screen).
        img, found, seed = fallback
        return _accept_screen(img, found, seed, len(seeds), out, meta)
    raise StepError(
        f"no usable chroma-green {scene.device or 'device'} screen in {len(seeds)} keyframes (" + "; ".join(problems) + ")",
        retryable=True,  # the next server attempt continues with fresh seeds (keyframe_seeds)
    )


def _txt2img(ctx: StepContext, prompt: str, width: int, height: int, seed: int, lo: float, hi: float) -> Image.Image:
    ti = ctx.task_input
    comfy = ctx.require_comfy()
    models = ctx.config.models
    graph = keyframe_txt2img(prompt, width=width, height=height, seed=seed, models=models)
    ctx.reporter.stage(f"{models.keyframe_model} keyframe (seed {seed})", lo, code="keyframe")
    prompt_id, refs = comfy.run(
        graph,
        family=FAMILY_IMAGE,
        check_abort=ctx.reporter.check_abort,
        on_progress=ctx.sub_progress(lo, hi),
        expected_s=KEYFRAME_EXPECTED_S[models.keyframe_model],
        timeout_s=ctx.config.comfy_timeout_s,
    )
    try:
        if not refs:
            raise StepError("ComfyUI returned no image", retryable=True)
        raw = comfy.download_image(refs[0], ctx.work_dir / f"keyframe-{seed}.png")
    finally:
        comfy.cleanup(list(refs), [], prompt_id)
    return cover(open_image(raw), ti.canvas.width, ti.canvas.height).convert("RGB")


def _reference_png(ctx: StepContext) -> bytes:
    """The `asset` input as PNG bytes for a remote image edit (transparency kept); needs the remote image client."""
    if ctx.remote is None:
        # The server routes reference keyframes only to workers advertising `remote_image`.
        raise StepError("reference image needs the remote_image capability (no remote image API configured on this worker)",
                        retryable=False)
    ctx.reporter.stage("prepare reference image", 0.01, code="prepare")
    return _asset_still(ctx, ctx.task_input, keep_alpha=True).read_bytes()


def _remote(ctx: StepContext, remote: RemoteImageClient, prompt: str, width: int, height: int, stage: str,
               seed: int, lo: float, hi: float, meta: dict, *, reference: bytes | None = None) -> Image.Image:
    """One remote image generation (an edit when `reference` is set) cover-cropped to the canvas.

    Token usage is summed into `meta` across attempts.
    """
    ti = ctx.task_input
    ctx.reporter.stage(stage, lo, code="keyframe")
    if reference is not None:
        result = remote.edit(prompt, reference, width, height, check_abort=ctx.reporter.check_abort)
    else:
        result = remote.generate(prompt, width, height, check_abort=ctx.reporter.check_abort)
    ctx.reporter.progress(hi)
    for name, value in usage_meta(result.usage).items():
        meta[name] = meta.get(name, 0) + value
    raw = ctx.work_dir / f"keyframe-remote-{seed}.png"
    raw.write_bytes(result.png)
    return cover(open_image(raw), ti.canvas.width, ti.canvas.height).convert("RGB")


def _accept_screen(img: Image.Image, found: KeyframeScreen, seed: int, tries: int, out: Path, meta: dict) -> dict:
    assert found.quad is not None
    save_png_rgb(img, out)
    return {
        **meta, "seed": seed, "screen_detected": True, "screen_attempts": tries,
        "screen_quad": [[round(float(x), 1), round(float(y), 1)] for x, y in found.quad],
        "screen_fraction": round(found.fraction, 4), "screen_stray_fraction": round(found.stray_fraction, 4),
    }


def _asset_still(ctx: StepContext, ti: TaskInput, *, keep_alpha: bool = False) -> Path:
    """The referenced asset as a PNG (a frame of a screen recording for video assets).

    `keep_alpha` keeps an image's transparency (a transparent reference must not get a dark backing plate).
    """
    src = ctx.inputs.get("asset")
    if src is None:
        raise InvalidTask(f"{ti.require_scene().kind} keyframe needs the scene's asset (no `asset` input)")
    still = ctx.work_dir / "asset-still.png"
    if (ti.asset is not None and ti.asset.is_video) or src.suffix.lower() in (".mp4", ".mov", ".webm"):
        info = media.probe(ctx.config.ffprobe, src)
        at = 1.0 if info.duration_s > 2.0 else 0.0
        proc.run(media.extract_frame_args(ctx.config.ffmpeg, src, still, at_s=at), check_abort=ctx.reporter.check_abort, what="ffmpeg")
        if not still.exists():
            raise MediaError("could not extract a frame from the screen recording", retryable=False)
        return still
    img = open_image(src)
    if keep_alpha and img.mode in ("RGBA", "LA", "P", "PA"):
        img.convert("RGBA").save(still, format="PNG")
        return still
    return save_png_rgb(img, still)


def _image_card(ctx: StepContext, out: Path) -> dict:
    ti = ctx.task_input
    chrome = ctx.require_chrome()
    ctx.reporter.stage("prepare image", 0.1, code="prepare")
    still = _asset_still(ctx, ti)
    ctx.reporter.stage("render image card", 0.4, code="template")
    page = templates.image_card_html(still.as_uri(), ti.canvas, )
    rendered = chrome.render(page, ctx.work_dir / "ui-card-rgba.png", ti.canvas.width, ti.canvas.height,
                             check_abort=ctx.reporter.check_abort, assets_dir=ctx.work_dir)
    save_png_rgb(open_image(rendered), out)
    return {"model": "template:image_card"}


def _template(ctx: StepContext, out: Path, which: str) -> dict:
    ti = ctx.task_input
    scene = ti.require_scene()
    chrome = ctx.require_chrome()
    ctx.reporter.stage(f"render {which}", 0.3, code="template")
    render_cfg = ctx.config.render
    if which == "end_card":
        page = templates.end_card_html(
            scene.overlay, ti.canvas, cta=render_cfg.end_card_cta.strip() or None, footer=render_cfg.footer_text
        )
    else:
        page = templates.text_card_html(scene.overlay, ti.canvas, footer=render_cfg.footer_text)
    rendered = chrome.render(page, ctx.work_dir / f"{which}-rgba.png", ti.canvas.width, ti.canvas.height,
                             check_abort=ctx.reporter.check_abort)
    save_png_rgb(open_image(rendered), out)
    return {"model": f"template:{which}"}
