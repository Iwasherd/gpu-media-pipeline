from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any

import pytest

from media_worker.config import Config, config_from_dict

TOKEN = str(uuid.UUID(int=7)) + "." + "A" * 43  # a fake token of the right shape
TASK_ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
PROJECT_ID = "11111111-2222-3333-4444-555555555555"

PROJECT = {"id": PROJECT_ID, "format": "video", "title": "Test", "keyframe_model": "local"}
CANVAS = {"width": 1080, "height": 1920}


def scene(**overrides: Any) -> dict[str, Any]:
    base = {
        "id": "scene-1",
        "kind": "generated",
        "duration_s": 3.5,
        "prompt": "A person at a desk in a bright office",
        "motion": "slow push-in",
        "device": None,
        "asset_id": None,
        "overlay": {"template": "caption", "title": "Everything in one place", "lines": []},
    }
    base.update(overrides)
    return base


def keyframe_task(**input_overrides: Any) -> dict[str, Any]:
    task_input = {"project": PROJECT, "canvas": CANVAS, "fps": 30, "scene": scene(), "scene_index": 0, "scene_count": 3,
                  "seed": 123456789, "asset": None}
    task_input.update(input_overrides)
    return {
        "id": TASK_ID,
        "kind": "keyframe",
        "attempt": 1,
        "project_id": PROJECT_ID,
        "scene_id": "scene-1",
        "lease_expires_at": "2026-09-29T12:03:00Z",
        "input": task_input,
        "inputs": {},
        "outputs": {"keyframe": {"key": f"renders/{PROJECT_ID}/{TASK_ID}/a1/keyframe.png",
                                 "url": "https://media.example/put/keyframe.png?X-Amz-Signature=secret",
                                 "content_type": "image/png"}},
    }


def clip_task() -> dict[str, Any]:
    task = keyframe_task()
    task["kind"] = "clip"
    task["input"]["duration_s"] = 3.5
    task["inputs"] = {"keyframe": {"url": "https://media.example/get/kf.png?sig=secret", "content_type": "image/png"}}
    task["outputs"] = {"clip": {"key": f"renders/{PROJECT_ID}/{TASK_ID}/a1/clip.mp4",
                                "url": "https://media.example/put/clip.mp4?sig=secret", "content_type": "video/mp4"}}
    return task


def copy_task(task: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(task)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return config_from_dict(
        {
            "api_base_url": "https://pipeline.example/api/worker",
            "state_dir": str(tmp_path / "state"),
            "work_dir": str(tmp_path / "work"),
            "heartbeat_interval_s": 0.05,
        },
        env={"MEDIA_WORKER_TOKEN": TOKEN},
    )
