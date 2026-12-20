from __future__ import annotations

import pytest

from conftest import PROJECT, clip_task, copy_task, keyframe_task, scene
from media_worker.protocol import (
    InvalidTask,
    expected_outputs,
    output_file_name,
    parse_task,
    parse_task_input,
    parse_task_lenient,
    required_capabilities,
    safe_name,
    truncate,
)


def test_parses_a_keyframe_claim():
    task = parse_task(keyframe_task())
    assert task.kind == "keyframe"
    assert task.input.scene.kind == "generated"
    assert task.input.seed == 123456789
    assert task.outputs["keyframe"].content_type == "image/png"
    assert task.input.scene.overlay.title == "Everything in one place"


def test_clip_duration_defaults_to_the_scene():
    raw = clip_task()
    del raw["input"]["duration_s"]
    assert parse_task(raw).input.duration_s == 3.5


def test_blank_text_fields_become_absent():
    raw = keyframe_task(scene=scene(prompt="   ", overlay={"template": "bubbles", "title": "", "lines": ["a", " ", "b"]}))
    s = parse_task(raw).input.scene
    assert s.prompt is None
    assert s.overlay.title is None
    assert s.overlay.lines == ("a", "b")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t["input"]["scene"].update(kind="hologram"),
        lambda t: t["input"]["scene"].update(duration_s=0),
        lambda t: t["input"].update(seed=-1),
        lambda t: t["input"].update(canvas={"width": 1081, "height": 1920}),
        lambda t: t.update(outputs={}),
        lambda t: t["input"]["scene"]["overlay"].update(template="marquee"),
    ],
)
def test_rejects_invalid_input(mutate):
    raw = copy_task(keyframe_task())
    mutate(raw)
    with pytest.raises(InvalidTask):
        parse_task(raw)


def test_lenient_parse_keeps_the_task_id_for_failing():
    raw = keyframe_task()
    raw["input"]["scene"]["kind"] = "hologram"
    task_id, task, error = parse_task_lenient(raw)
    assert task_id == raw["id"] and task is None and isinstance(error, InvalidTask)


def test_compose_input_and_expected_outputs():
    scenes = [{"scene": scene(id="a"), "clip_duration_s": 3.5}, {"scene": scene(id="b", kind="end_card"), "clip_duration_s": None}]
    video = parse_task_input("compose", {"project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30,
                                        "scenes": scenes, "edit": {"clips": [{"scene_id": "b", "in_s": 0, "out_s": 2}],
                                                                 "music": None}, "music": None})
    assert expected_outputs(video) == {"video": "video/mp4", "video_silent": "video/mp4", "poster": "image/jpeg"}
    slides = parse_task_input("compose", {"project": {**PROJECT, "format": "slides"},
                                            "canvas": {"width": 1080, "height": 1350}, "fps": 30, "scenes": scenes})
    assert expected_outputs(slides) == {"slide:a": "image/png", "slide:b": "image/png"}


def test_edit_rejects_duplicate_and_inverted_clips():
    base = {"project": PROJECT, "canvas": {"width": 1080, "height": 1920}, "fps": 30, "scenes": [{"scene": scene(id="a")}]}
    with pytest.raises(InvalidTask):
        parse_task_input("compose", {**base, "edit": {"clips": [{"scene_id": "a", "in_s": 2, "out_s": 1}]}})
    with pytest.raises(InvalidTask):
        parse_task_input("compose", {**base, "edit": {"clips": [{"scene_id": "a", "in_s": 0, "out_s": 1},
                                                                {"scene_id": "a", "in_s": 1, "out_s": 2}]}})


def test_output_file_names_follow_the_key_convention():
    assert output_file_name("video_silent") == "video-silent.mp4"
    assert output_file_name("poster") == "poster.jpg"
    assert output_file_name("slide:abc-1") == "slide-abc-1.png"
    assert safe_name("clip:../../etc") == "clip_.._.._etc"


def test_required_capabilities_match_the_contract_table():
    assert required_capabilities("keyframe", "generated") == {"comfyui", "ffmpeg"}
    assert required_capabilities("keyframe", "image_card") == {"chrome", "ffmpeg"}
    assert required_capabilities("clip", "device_screen") == {"comfyui", "ffmpeg"}
    assert required_capabilities("clip", "end_card") == {"ffmpeg"}
    assert required_capabilities("compose", None) == {"ffmpeg", "chrome"}


def test_truncate_marks_cut_text():
    assert truncate("abc", 5) == "abc"
    assert truncate("abcdef", 4) == "abc\u2026"


def test_unknown_extra_fields_from_a_newer_server_are_ignored():
    raw = keyframe_task(extra={"id": "x"}, project={**PROJECT, "unknown": "en"})
    task = parse_task(raw)
    assert task.input.project.id == PROJECT["id"] and not hasattr(task.input, "extra")


def test_remote_keyframes_need_remote_but_their_clips_need_comfyui():
    assert required_capabilities("keyframe", "generated", "remote") == {"remote_image", "ffmpeg"}
    assert required_capabilities("keyframe", "device_screen", "remote") == {"remote_image", "ffmpeg"}
    assert required_capabilities("keyframe", "end_card", "remote") == {"chrome", "ffmpeg"}
    assert required_capabilities("clip", "generated", "remote") == {"comfyui", "ffmpeg"}


def test_reference_keyframes_always_need_the_remote_api():
    assert required_capabilities("keyframe", "generated", "local", has_reference=True) == {"remote_image", "ffmpeg"}
    assert required_capabilities("keyframe", "device_screen", "local", has_reference=True) == {"comfyui", "ffmpeg"}


def test_project_keyframe_model_defaults_to_local_for_older_servers():
    legacy = {k: v for k, v in PROJECT.items() if k != "keyframe_model"}
    assert parse_task(keyframe_task(project=legacy)).input.project.keyframe_model == "local"
    explicit_null = parse_task(keyframe_task(project={**PROJECT, "keyframe_model": None}))
    assert explicit_null.input.project.keyframe_model == "local"


@pytest.mark.parametrize("value", ["local", "remote"])
def test_project_keyframe_model_accepts_the_contract_values(value):
    task = parse_task(keyframe_task(project={**PROJECT, "keyframe_model": value}))
    assert task.input.project.keyframe_model == value


@pytest.mark.parametrize("value", ["other_model", "", 1, "REMOTE"])
def test_project_keyframe_model_rejects_other_values(value):
    with pytest.raises(InvalidTask, match="keyframe_model"):
        parse_task(keyframe_task(project={**PROJECT, "keyframe_model": value}))
