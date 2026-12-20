from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import TOKEN
from media_worker.config import ConfigError, config_from_dict, load_config

API = "https://pipeline.example/api/worker"


def test_token_from_environment_is_hidden_from_repr():
    config = config_from_dict({"api_base_url": API}, env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config.token == TOKEN
    assert TOKEN not in repr(config)
    assert TOKEN.split(".")[1] not in repr(config)


def test_token_file_relative_to_the_config(tmp_path: Path):
    (tmp_path / "token").write_text(TOKEN + "\n")
    path = tmp_path / "worker.toml"
    path.write_text(f'api_base_url = "{API}"\ntoken_file = "token"\n')
    assert load_config(path, env={}).token == TOKEN


def test_missing_or_malformed_token_is_rejected():
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API}, env={})
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "token": "not-a-token"}, env={})


def test_plain_http_only_for_localhost():
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": "http://pipeline.example"}, env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config_from_dict({"api_base_url": "http://127.0.0.1:8080/api"}, env={"MEDIA_WORKER_TOKEN": TOKEN})


def test_unknown_keys_and_bad_values_fail_fast():
    env = {"MEDIA_WORKER_TOKEN": TOKEN}
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "claim_wiat_s": 5}, env=env)
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "models": {"wan_steps_typo": 4}}, env=env)
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "claim_wait_s": 30}, env=env)
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "models": {"wan_max_frames": 80}}, env=env)
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "models": {"wan_width": 500}}, env=env)
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "models": {"keyframe_model": "sdxl"}}, env=env)


def test_sections_and_paths_are_parsed(tmp_path: Path):
    config = config_from_dict(
        {"api_base_url": API + "/", "state_dir": "~/state", "models": {"zimage_portrait": [1024, 1792]},
         "render": {"end_card_cta": "Start", "footer_text": "example.com"}},
        env={"MEDIA_WORKER_TOKEN": TOKEN},
    )
    assert config.api_base_url == API
    assert config.state_dir == Path(os.path.expanduser("~/state"))
    assert config.pause_file == config.state_dir / "pause"
    assert config.models.zimage_portrait == (1024, 1792)
    assert config.render.end_card_cta == "Start" and config.render.footer_text == "example.com"


def test_example_config_loads():
    example = Path(__file__).resolve().parents[1] / "deploy" / "worker.example.toml"
    config = load_config(example, env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config.api_base_url.startswith("https://")


REMOTE_KEY = "key-proj-" + "Zx9" * 20


def test_remote_key_is_optional():
    config = config_from_dict({"api_base_url": API}, env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config.remote_image_key == ""
    assert config.remote_image_base_url == "https://images.example.com/v1"
    assert config.models.remote_image_model == "image-model-1"
    assert config.models.remote_image_quality == "high"
    assert config.models.remote_image_portrait == (1088, 1920) and config.models.remote_image_feed == (1088, 1360)


def test_remote_key_file_is_resolved_next_to_the_config_and_hidden_from_repr(tmp_path: Path):
    (tmp_path / "remote-key").write_text(REMOTE_KEY + "\n")
    path = tmp_path / "worker.toml"
    path.write_text(f'api_base_url = "{API}"\nremote_image_key_file = "remote-key"\n')
    config = load_config(path, env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config.remote_image_key == REMOTE_KEY
    assert REMOTE_KEY not in repr(config) and "Zx9Zx9" not in repr(config)


def test_remote_key_env_wins_over_the_file(tmp_path: Path):
    (tmp_path / "remote-key").write_text(REMOTE_KEY)
    other = "key-" + "e" * 40
    config = config_from_dict({"api_base_url": API, "remote_image_key_file": "remote-key"},
                              env={"MEDIA_WORKER_TOKEN": TOKEN, "MEDIA_WORKER_REMOTE_IMAGE_KEY": other}, base_dir=tmp_path)
    assert config.remote_image_key == other


def test_bad_remote_key_sources_fail_without_echoing_the_key(tmp_path: Path):
    env = {"MEDIA_WORKER_TOKEN": TOKEN}
    with pytest.raises(ConfigError, match="cannot read remote_image_key_file"):
        config_from_dict({"api_base_url": API, "remote_image_key_file": "missing"}, env=env, base_dir=tmp_path)
    bad = "not a key " + "q" * 30
    with pytest.raises(ConfigError) as info:
        config_from_dict({"api_base_url": API}, env={**env, "MEDIA_WORKER_REMOTE_IMAGE_KEY": bad})
    assert bad not in str(info.value)
    with pytest.raises(ConfigError, match="unknown config key remote_image_key"):
        config_from_dict({"api_base_url": API, "remote_image_key": REMOTE_KEY}, env=env)
    with pytest.raises(ConfigError, match="remote_image_base_url"):
        config_from_dict({"api_base_url": API, "remote_image_base_url": "http://images.example.com/v1"}, env=env)


@pytest.mark.parametrize(
    ("models", "match"),
    [
        ({"remote_image_quality": "ultra"}, "remote_image_quality"),
        ({"remote_image_portrait": [1080, 1920]}, "multiples of 16"),
        ({"remote_image_feed": [512, 512]}, "total pixels"),
        ({"remote_image_feed": [4096, 4096]}, "total pixels"),
        ({"remote_image_portrait": [640, 2048]}, "aspect ratio"),
        ({"remote_image_portrait": [1088]}, "width, height"),
        ({"remote_image_timeout_s": 0}, "timeout"),
    ],
)
def test_invalid_remote_image_settings_are_rejected(models, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({"api_base_url": API, "models": models}, env={"MEDIA_WORKER_TOKEN": TOKEN})


@pytest.mark.parametrize("quality", ["low", "medium", "high", "auto"])
def test_all_remote_image_qualities_are_accepted(quality):
    config = config_from_dict({"api_base_url": API, "models": {"remote_image_quality": quality}},
                              env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert config.models.remote_image_quality == quality


@pytest.mark.parametrize("value", ["", "low", "high"])
def test_remote_input_fidelity_accepts_the_documented_values(value: str):
    cfg = config_from_dict({"api_base_url": API, "models": {"remote_image_input_fidelity": value}},
                           env={"MEDIA_WORKER_TOKEN": TOKEN})
    assert cfg.models.remote_image_input_fidelity == value


def test_remote_input_fidelity_defaults_to_omitted_and_rejects_others():
    env = {"MEDIA_WORKER_TOKEN": TOKEN}
    assert config_from_dict({"api_base_url": API}, env=env).models.remote_image_input_fidelity == ""
    with pytest.raises(ConfigError):
        config_from_dict({"api_base_url": API, "models": {"remote_image_input_fidelity": "medium"}}, env=env)


def test_default_scene_style_is_a_short_neutral_technical_string():
    render = config_from_dict({"api_base_url": API}, env={"MEDIA_WORKER_TOKEN": TOKEN}).render
    assert "photorealistic" in render.scene_style and len(render.scene_style) < 200
    assert "watermark" in render.wan_negative


def test_backend_defaults_to_comfyui_and_http_and_accepts_the_mock():
    env = {"MEDIA_WORKER_TOKEN": TOKEN}
    default = config_from_dict({"api_base_url": API}, env=env).backend
    assert (default.kind, default.remote_image) == ("comfyui", "http")
    mock = config_from_dict({"api_base_url": API, "backend": {"kind": "mock", "remote_image": "mock"}}, env=env).backend
    assert (mock.kind, mock.remote_image) == ("mock", "mock")
    with pytest.raises(ConfigError, match="backend.kind"):
        config_from_dict({"api_base_url": API, "backend": {"kind": "cuda"}}, env=env)
    with pytest.raises(ConfigError, match="backend.remote_image"):
        config_from_dict({"api_base_url": API, "backend": {"remote_image": "carrier-pigeon"}}, env=env)
