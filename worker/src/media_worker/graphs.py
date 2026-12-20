"""ComfyUI API-format graph builders (pure), kept free of I/O so every graph is unit-tested.

Node class_type names and input names match ComfyUI and the ComfyUI-GGUF / Frame-Interpolation
custom nodes. Results go to
`PreviewImage` (ComfyUI's temp dir) so nothing accumulates in `output/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .config import ModelConfig
from .timing import is_4n1

Graph = dict[str, dict[str, Any]]

# How many outputs each node type has (used to validate links in tests).
NODE_OUTPUTS: dict[str, int] = {
    "UNETLoader": 1,
    "UnetLoaderGGUF": 1,
    "CLIPLoader": 1,
    "VAELoader": 1,
    "LoraLoaderModelOnly": 1,
    "ModelSamplingAuraFlow": 1,
    "ModelSamplingSD3": 1,
    "CFGNorm": 1,
    "CLIPTextEncode": 1,
    "ConditioningZeroOut": 1,
    "EmptySD3LatentImage": 1,
    "KSampler": 1,
    "KSamplerAdvanced": 1,
    "VAEDecode": 1,
    "VAEEncode": 1,
    "LoadImage": 2,
    "ImageScaleToTotalPixels": 1,
    "TextEncodeQwenImageEditPlus": 1,
    "WanImageToVideo": 3,
    "WanFirstLastFrameToVideo": 3,
    "RIFE VFI": 1,
    "PreviewImage": 0,
    "SaveImage": 0,
}

FAMILY_IMAGE = "image"
FAMILY_VIDEO = "video"


def zimage_txt2img(prompt: str, *, width: int, height: int, seed: int, models: ModelConfig) -> Graph:
    """Z-Image-Turbo text-to-image. Turbo is distilled for cfg=1, so the negative is a zeroed conditioning."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": models.zimage_unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": models.zimage_clip, "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models.zimage_vae}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": models.zimage_shift}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {
            "model": ["4", 0], "seed": seed, "steps": models.zimage_steps, "cfg": 1.0,
            "sampler_name": models.zimage_sampler, "scheduler": models.zimage_scheduler,
            "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "PreviewImage", "inputs": {"images": ["9", 0]}},
    }


def qwen_image_txt2img(prompt: str, *, width: int, height: int, seed: int, models: ModelConfig) -> Graph:
    """Qwen-Image-2512 + Lightning 8-step text-to-image; Lightning runs at cfg=1 with a zeroed negative."""
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": models.qwen_image_unet}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": models.qwen_image_lora, "strength_model": 1.0}},
        "3": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": models.qwen_image_shift}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": models.qwen_edit_clip, "type": "qwen_image"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": models.qwen_edit_vae}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt}},
        "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
        "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "9": {"class_type": "KSampler", "inputs": {
            "model": ["3", 0], "seed": seed, "steps": models.qwen_image_steps, "cfg": 1.0, "sampler_name": "euler",
            "scheduler": "simple", "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 0]}},
        "11": {"class_type": "PreviewImage", "inputs": {"images": ["10", 0]}},
    }


def keyframe_txt2img(prompt: str, *, width: int, height: int, seed: int, models: ModelConfig) -> Graph:
    """The configured keyframe model's text-to-image graph."""
    build = qwen_image_txt2img if models.keyframe_model == "qwen_image" else zimage_txt2img
    return build(prompt, width=width, height=height, seed=seed, models=models)


def qwen_edit(prompt: str, images: Sequence[str], *, seed: int, models: ModelConfig, megapixels: float = 1.0) -> Graph:
    """Qwen-Image-Edit-2509 + Lightning 4-step; up to three reference images (names inside ComfyUI/input).

    The output canvas follows the first image.
    """
    if not 1 <= len(images) <= 3:
        raise ValueError("qwen_edit takes 1..3 images")
    graph: Graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": models.qwen_edit_unet}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": models.qwen_edit_lora, "strength_model": 1.0}},
        "3": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3.0}},
        "4": {"class_type": "CFGNorm", "inputs": {"model": ["3", 0], "strength": 1.0}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": models.qwen_edit_clip, "type": "qwen_image"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": models.qwen_edit_vae}},
    }
    pos: dict[str, Any] = {"clip": ["5", 0], "prompt": prompt, "vae": ["6", 0]}
    neg: dict[str, Any] = {"clip": ["5", 0], "prompt": "", "vae": ["6", 0]}
    for i, name in enumerate(images, start=1):
        load, scale = f"load{i}", f"scale{i}"
        graph[load] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[scale] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": [load, 0], "upscale_method": "lanczos", "megapixels": megapixels, "resolution_steps": 16}}
        pos[f"image{i}"] = [scale, 0]
        neg[f"image{i}"] = [scale, 0]
    graph["7"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos}
    graph["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["scale1", 0], "vae": ["6", 0]}}
    graph["10"] = {"class_type": "KSampler", "inputs": {
        "model": ["4", 0], "seed": seed, "steps": models.qwen_edit_steps, "cfg": 1.0, "sampler_name": "euler",
        "scheduler": "simple", "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0], "denoise": 1.0}}
    graph["11"] = {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["6", 0]}}
    graph["12"] = {"class_type": "PreviewImage", "inputs": {"images": ["11", 0]}}
    return graph


def wan_i2v(
    prompt: str,
    negative: str,
    start_image: str,
    *,
    length: int,
    seed: int,
    models: ModelConfig,
    width: int | None = None,
    height: int | None = None,
    end_image: str | None = None,
    rife_multiplier: int | None = None,
) -> Graph:
    """Wan 2.2 A14B I2V: the high-noise expert runs the first half of the steps, the low-noise expert finishes.

    With Lightning the 4-step LoRAs are applied (cfg 1, shift 5). `end_image`
    switches to WanFirstLastFrameToVideo. When `rife_multiplier` > 1 the frames
    go through RIFE VFI inside the same prompt before the preview output.
    """
    if not is_4n1(length):
        raise ValueError(f"Wan length must be 4n+1, got {length}")
    width = width or models.wan_width
    height = height or models.wan_height
    steps = models.wan_steps
    split = steps // 2
    shift = 5.0 if models.wan_lightning else 8.0
    graph: Graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": models.wan_high}},
        "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": models.wan_low}},
        "3": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["2", 0], "shift": shift}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": models.wan_clip, "type": "wan"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": models.wan_vae}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": prompt}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": negative}},
        "17": {"class_type": "LoadImage", "inputs": {"image": start_image}},
        "18": {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["7", 0], "negative": ["8", 0], "vae": ["6", 0], "start_image": ["17", 0],
            "width": width, "height": height, "length": length, "batch_size": 1}},
        "10": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["3", 0], "add_noise": "enable", "noise_seed": seed, "steps": steps, "cfg": models.wan_cfg,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["18", 0], "negative": ["18", 1],
            "latent_image": ["18", 2], "start_at_step": 0, "end_at_step": split,
            "return_with_leftover_noise": "enable"}},
        "11": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["4", 0], "add_noise": "disable", "noise_seed": seed, "steps": steps, "cfg": models.wan_cfg,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["18", 0], "negative": ["18", 1],
            "latent_image": ["10", 0], "start_at_step": split, "end_at_step": 10000,
            "return_with_leftover_noise": "disable"}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["6", 0]}},
    }
    if models.wan_lightning:
        graph["15"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": models.wan_lora_high, "strength_model": 1.0}}
        graph["16"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["2", 0], "lora_name": models.wan_lora_low, "strength_model": 1.0}}
        graph["3"]["inputs"]["model"] = ["15", 0]
        graph["4"]["inputs"]["model"] = ["16", 0]
    if end_image:
        graph["19"] = {"class_type": "LoadImage", "inputs": {"image": end_image}}
        graph["18"]["class_type"] = "WanFirstLastFrameToVideo"
        graph["18"]["inputs"]["end_image"] = ["19", 0]
    frames_ref: list[Any] = ["12", 0]
    if rife_multiplier and rife_multiplier > 1:
        graph["20"] = rife_node(frames_ref, multiplier=rife_multiplier, ckpt=models.rife_ckpt)
        frames_ref = ["20", 0]
    graph["30"] = {"class_type": "PreviewImage", "inputs": {"images": frames_ref}}
    return graph


def rife_node(frames: list[Any], *, multiplier: int, ckpt: str) -> dict[str, Any]:
    """RIFE VFI node (fp16, fast mode, ensemble)."""
    return {"class_type": "RIFE VFI", "inputs": {
        "ckpt_name": ckpt, "frames": frames, "clear_cache_after_n_frames": 10,
        "multiplier": multiplier, "fast_mode": True, "ensemble": True, "scale_factor": 1.0,
        "dtype": "float16", "torch_compile": False, "batch_size": 1}}


def output_node_ids(graph: Graph) -> list[str]:
    return [nid for nid, node in graph.items() if node["class_type"] in ("PreviewImage", "SaveImage")]


def graph_problems(graph: Graph) -> list[str]:
    """Wiring errors: links to missing nodes, output indexes a node does not have, unknown node types."""
    problems: list[str] = []
    for nid, node in graph.items():
        ctype = node.get("class_type")
        if ctype not in NODE_OUTPUTS:
            problems.append(f"{nid}: unknown class_type {ctype!r}")
        for name, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                target = graph.get(value[0])
                if target is None:
                    problems.append(f"{nid}.{name} -> missing node {value[0]}")
                    continue
                outputs = NODE_OUTPUTS.get(target.get("class_type"), 0)
                if not 0 <= value[1] < outputs:
                    problems.append(f"{nid}.{name} -> {value[0]}[{value[1]}] but {target['class_type']} has {outputs} outputs")
    return problems
