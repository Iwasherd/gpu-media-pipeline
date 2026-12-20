from __future__ import annotations

from pathlib import Path

import pytest

from conftest import scene as scene_dict
from media_worker.editplan import (
    ClipInfo,
    cut_filter,
    cut_video_args,
    loudnorm_filter,
    music_chain,
    music_measure_args,
    music_mix_args,
    overlay_starts,
    parse_loudnorm,
    plan_music,
    plan_segments,
    total_frames,
)
from media_worker.errors import StepError
from media_worker.protocol import ComposeScene, Edit, EditClip, EditMusic, InvalidTask, parse_scene


def scenes(*ids: str) -> list[ComposeScene]:
    return [ComposeScene(scene=parse_scene(scene_dict(id=i)), clip_duration_s=3.0) for i in ids]


CLIPS = {"a": ClipInfo(3.0, 90), "b": ClipInfo(2.5, 75), "c": ClipInfo(4.0, 120)}


def test_without_edit_every_scene_in_script_order_full_length():
    segments = plan_segments(scenes("a", "b", "c"), None, CLIPS, 30)
    assert [(s.scene.id, s.start_frame, s.end_frame) for s in segments] == [("a", 0, 90), ("b", 0, 75), ("c", 0, 120)]
    assert total_frames(segments) == 285


def test_edit_order_and_trims_snap_to_frames_and_clamp():
    edit = Edit(clips=(EditClip("c", 0.51, 2.0), EditClip("a", 0.0, 3.4)))
    segments = plan_segments(scenes("a", "b", "c"), edit, CLIPS, 30)
    assert [(s.scene.id, s.start_frame, s.end_frame) for s in segments] == [("c", 15, 60), ("a", 0, 90)]
    assert segments[0].in_s == 0.5 and segments[0].duration_s == 1.5


def test_edit_with_unknown_scene_or_empty_trim_is_invalid():
    with pytest.raises(InvalidTask):
        plan_segments(scenes("a"), Edit(clips=(EditClip("zzz", 0, 1),)), CLIPS, 30)
    with pytest.raises(InvalidTask):
        plan_segments(scenes("a"), Edit(clips=(EditClip("a", 1.0, 1.01),)), CLIPS, 30)


def test_overlay_starts_stagger_bubbles_within_half_the_segment():
    assert overlay_starts(0, 3.0) == []
    assert overlay_starts(1, 3.0) == [0.3]
    assert overlay_starts(3, 3.0) == [0.3, 0.9, 1.5]
    squeezed = overlay_starts(4, 2.0)
    assert squeezed[0] == 0.2 and squeezed[-1] <= 1.0
    assert overlay_starts(1, 1.0) == [0.1]


def test_cut_filter_graph_structure():
    segments = plan_segments(scenes("a", "b"), Edit(clips=(EditClip("a", 0.5, 2.5), EditClip("b", 0, 2.5))), CLIPS, 30)
    graph = cut_filter(segments, [[0.3, 0.9], []], width=1080, height=1920, fps=30)
    parts = graph.split(";")
    assert parts[0].startswith("[0:v]fps=30,trim=start_frame=15:end_frame=75,setpts=PTS-STARTPTS,scale=1080:1920")
    assert "[2:v]format=rgba,fade=t=in:st=0.3:d=0.2:alpha=1[o0_0]" in parts
    assert "[3:v]format=rgba,fade=t=in:st=0.9:d=0.2:alpha=1[o0_1]" in parts
    assert "[v0][o0_0]overlay=0:0:enable='between(t,0.3,2)':eof_action=pass[v0_0]" in parts
    assert "[v0_0][o0_1]overlay=0:0:enable='between(t,0.9,2)':eof_action=pass[v0_1]" in parts
    assert parts[-1] == "[s0][s1]concat=n=2:v=1:a=0[vout]"
    assert "[1:v]fps=30,trim=start_frame=0:end_frame=75" in graph


def test_cut_video_args_input_order_and_encoding(tmp_path: Path):
    segments = plan_segments(scenes("a", "b"), None, CLIPS, 30)
    args = cut_video_args(
        "ffmpeg", [tmp_path / "a.mp4", tmp_path / "b.mp4"], [[tmp_path / "o.png"], []], segments, [[0.3], []],
        tmp_path / "out.mp4", width=1080, height=1920, fps=30, preset="medium", crf=17,
    )
    inputs = [args[i + 1] for i, a in enumerate(args) if a == "-i"]
    assert inputs == [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4"), str(tmp_path / "o.png")]
    png_at = args.index(str(tmp_path / "o.png"))
    assert args[png_at - 7 : png_at - 1] == ["-loop", "1", "-framerate", "30", "-t", "3"]
    assert args[args.index("-frames:v") + 1] == "165"
    for flag, value in (("-pix_fmt", "yuv420p"), ("-r", "30"), ("-movflags", "+faststart"), ("-c:v", "libx264")):
        assert args[args.index(flag) + 1] == value
    assert "-an" in args


def test_mismatched_layer_lists_are_rejected():
    segments = plan_segments(scenes("a"), None, CLIPS, 30)
    with pytest.raises(ValueError):
        cut_filter(segments, [], width=1080, height=1920, fps=30)


def test_music_plan_clamps_fades_gain_and_track_length():
    plan = plan_music(EditMusic("m", 170.0, 20.0, 3.0, 4.0), video_duration_s=15.0, track_duration_s=175.0)
    assert plan.gain_db == 6.0
    assert plan.fade_in_s + plan.fade_out_s == pytest.approx(5.0)
    assert plan.audible_s == pytest.approx(5.0)
    with pytest.raises(StepError):
        plan_music(EditMusic("m", 200.0, 0, 0, 0), 15.0, 175.0)


def test_music_chain_order():
    plan = plan_music(EditMusic("m", 12.5, -6.0, 0.5, 1.5), video_duration_s=15.0, track_duration_s=180.0)
    assert music_chain(plan) == (
        "atrim=start=12.5,asetpts=PTS-STARTPTS,volume=-6dB,afade=t=in:st=0:d=0.5,"
        "afade=t=out:st=13.5:d=1.5,apad,atrim=end=15,asetpts=PTS-STARTPTS"
    )


def test_loudnorm_two_pass(tmp_path: Path):
    stderr = """
[Parsed_loudnorm_0 @ 0x1]
{
	"input_i" : "-23.54",
	"input_tp" : "-7.12",
	"input_lra" : "5.60",
	"input_thresh" : "-33.80",
	"output_i" : "-14.10",
	"target_offset" : "0.10"
}
"""
    measured = parse_loudnorm(stderr)
    assert measured == {"input_i": -23.54, "input_tp": -7.12, "input_lra": 5.6, "input_thresh": -33.8, "target_offset": 0.1}
    assert loudnorm_filter(measured).endswith(":offset=0.1:linear=true")
    assert loudnorm_filter(None) == "loudnorm=I=-14:TP=-1.5:LRA=11"
    assert parse_loudnorm('{"input_i": "-inf", "input_tp": "-inf", "input_lra": "0", "input_thresh": "-inf", "target_offset": "0"}') is None
    assert parse_loudnorm("nothing here") is None

    plan = plan_music(EditMusic("m", 0, 0, 0, 0), 8.0, 30.0)
    measure = music_measure_args("ffmpeg", tmp_path / "m.mp3", plan)
    assert measure[-3:] == ["-f", "null", "-"] and "print_format=json" in measure[measure.index("-filter_complex") + 1]
    mix = music_mix_args("ffmpeg", tmp_path / "v.mp4", tmp_path / "m.mp3", plan, tmp_path / "o.mp4", measured)
    for flag, value in (("-c:v", "copy"), ("-c:a", "aac"), ("-b:a", "192k"), ("-t", "8"), ("-movflags", "+faststart")):
        assert mix[mix.index(flag) + 1] == value
