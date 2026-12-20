from __future__ import annotations

import pytest

from media_worker.config import ModelConfig
from media_worker.graphs import (
    graph_problems,
    keyframe_txt2img,
    output_node_ids,
    qwen_edit,
    qwen_image_txt2img,
    wan_i2v,
    zimage_txt2img,
)
from media_worker.timing import ceil_4n1, floor_4n1, is_4n1, plan_wan_clip, rife_output_frames

MODELS = ModelConfig()


def class_types(graph) -> set[str]:
    return {node["class_type"] for node in graph.values()}


def test_zimage_graph_is_wired_and_uses_the_spike_models():
    graph = zimage_txt2img("a desk", width=1088, height=1920, seed=7, models=MODELS)
    assert graph_problems(graph) == []
    assert graph["1"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"
    assert graph["2"]["inputs"] == {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "lumina2"}
    assert graph["8"]["inputs"]["steps"] == 9 and graph["8"]["inputs"]["sampler_name"] == "res_multistep"
    assert graph["7"]["inputs"]["width"] == 1088 and graph["7"]["inputs"]["height"] == 1920
    assert output_node_ids(graph) == ["10"]


def test_qwen_image_graph_is_wired_with_lightning_and_the_shared_encoder():
    graph = qwen_image_txt2img("a desk", width=928, height=1664, seed=7, models=MODELS)
    assert graph_problems(graph) == []
    assert graph["1"]["inputs"]["unet_name"] == "qwen-image-2512-Q4_K_S.gguf"
    assert graph["2"]["inputs"]["lora_name"] == "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
    assert graph["4"]["inputs"] == {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image"}
    assert graph["9"]["inputs"]["steps"] == 8 and graph["9"]["inputs"]["cfg"] == 1.0
    assert graph["8"]["inputs"]["width"] == 928 and graph["8"]["inputs"]["height"] == 1664
    assert output_node_ids(graph) == ["11"]


def test_keyframe_graph_follows_the_configured_model():
    qwen = keyframe_txt2img("x", width=64, height=64, seed=1, models=MODELS)
    zimage = keyframe_txt2img("x", width=64, height=64, seed=1, models=ModelConfig(keyframe_model="z_image"))
    assert qwen["1"]["class_type"] == "UnetLoaderGGUF"
    assert zimage["1"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"


def test_qwen_edit_graph_is_wired():
    graph = qwen_edit("make it night", ["pipeline/a.png", "pipeline/b.png"], seed=1, models=MODELS)
    assert graph_problems(graph) == []
    assert "TextEncodeQwenImageEditPlus" in class_types(graph)
    assert "UnetLoaderGGUF" in class_types(graph)


@pytest.mark.parametrize("rife", [None, 2])
@pytest.mark.parametrize("lightning", [True, False])
def test_wan_graph_is_wired(rife, lightning):
    models = ModelConfig(wan_lightning=lightning)
    graph = wan_i2v("push in", "blurry", "pipeline/start.png", length=53, seed=3, models=models, rife_multiplier=rife)
    assert graph_problems(graph) == []
    assert graph["1"]["inputs"]["unet_name"] == "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf"
    assert graph["2"]["inputs"]["unet_name"] == "Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf"
    assert graph["18"]["inputs"]["length"] == 53
    assert (graph["18"]["inputs"]["width"], graph["18"]["inputs"]["height"]) == (576, 1024)
    high, low = graph["10"]["inputs"], graph["11"]["inputs"]
    assert high["end_at_step"] == low["start_at_step"] == 2
    assert ("LoraLoaderModelOnly" in class_types(graph)) is lightning
    assert ("RIFE VFI" in class_types(graph)) is bool(rife)
    preview_source = graph["30"]["inputs"]["images"]
    assert preview_source == (["20", 0] if rife else ["12", 0])


def test_wan_first_last_frame_variant():
    graph = wan_i2v("x", "y", "a.png", length=81, seed=1, models=MODELS, end_image="b.png")
    assert graph["18"]["class_type"] == "WanFirstLastFrameToVideo"
    assert graph_problems(graph) == []


def test_wan_rejects_lengths_that_are_not_4n_plus_1():
    with pytest.raises(ValueError):
        wan_i2v("x", "y", "a.png", length=80, seed=1, models=MODELS)


def test_graph_problems_detects_bad_links():
    graph = zimage_txt2img("x", width=64, height=64, seed=1, models=MODELS)
    graph["9"]["inputs"]["samples"] = ["99", 0]
    graph["5"]["inputs"]["clip"] = ["3", 1]
    problems = graph_problems(graph)
    assert any("missing node 99" in p for p in problems)
    assert any("VAELoader has 1 outputs" in p for p in problems)


def test_4n1_helpers():
    assert [n for n in range(1, 30) if is_4n1(n)] == [1, 5, 9, 13, 17, 21, 25, 29]
    assert ceil_4n1(50) == 53 and ceil_4n1(53) == 53 and floor_4n1(80) == 77
    assert rife_output_frames(81, 2) == 161 and rife_output_frames(81, 1) == 81


@pytest.mark.parametrize(("duration", "length"), [(1.0, 17), (2.0, 33), (3.5, 53), (5.0, 77), (5.3, 81)])
def test_wan_plan_lengths_cover_the_duration(duration, length):
    plan = plan_wan_clip(duration)
    assert is_4n1(plan.length) and plan.length == length
    assert plan.stretch == 1.0
    assert plan.natural_duration_s >= duration
    assert plan.target_frames == round(duration * 30)


def test_long_scenes_are_stretched_at_the_maximum_length():
    plan = plan_wan_clip(10.0)
    assert plan.length == 81 and plan.interpolated_frames == 161
    assert plan.stretch == pytest.approx(10.0 / (161 / 30))


def test_without_rife_frames_play_at_the_source_rate():
    plan = plan_wan_clip(3.0, rife_multiplier=1)
    assert plan.playback_fps == 16 and plan.length == 49 and plan.interpolated_frames == 49


@pytest.mark.parametrize("duration", [0.3, 1.7, 2.9, 4.2, 6.0, 12.0])
def test_every_plan_is_valid(duration):
    plan = plan_wan_clip(duration)
    assert is_4n1(plan.length) and 5 <= plan.length <= 81
    assert plan.natural_duration_s * plan.stretch >= duration - 1e-6
