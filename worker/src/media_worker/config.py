"""Worker configuration: a TOML file plus the token from the file, a token file or the environment.

The worker token and the optional remote image API key are never part of `repr()`, any log line or error.
"""

from __future__ import annotations

import os
import re
import stat
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

TOKEN_ENV = "MEDIA_WORKER_TOKEN"
REMOTE_IMAGE_KEY_ENV = "MEDIA_WORKER_REMOTE_IMAGE_KEY"
KEYFRAME_MODELS = ("qwen_image", "z_image")
REMOTE_IMAGE_QUALITIES = ("low", "medium", "high", "auto")
# `input_fidelity` of reference-image edits; "" omits the field (models that do not accept it).
REMOTE_IMAGE_INPUT_FIDELITIES = ("", "low", "high")
# Remote image API size limits: both edges multiples of 16, aspect within 1:3..3:1, total pixels in this range.
REMOTE_IMAGE_MIN_PIXELS = 655_360
REMOTE_IMAGE_MAX_PIXELS = 8_294_400
_API_KEY_RE = re.compile(r"^[A-Za-z0-9_.~+/=-]{8,}$")
BACKEND_KINDS = ("comfyui", "mock")
REMOTE_IMAGE_BACKENDS = ("http", "mock")
_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\.[A-Za-z0-9_-]{43}$")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    """ComfyUI model files and sampling settings (defaults are known-good settings)."""

    # Text-to-image model for generated/device_screen keyframes: "qwen_image" or "z_image".
    keyframe_model: str = "qwen_image"

    # Qwen-Image-2512 Q4 + Lightning 8-step keyframes; text encoder and VAE are shared with the edit model.
    qwen_image_unet: str = "qwen-image-2512-Q4_K_S.gguf"
    qwen_image_lora: str = "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
    qwen_image_steps: int = 8
    qwen_image_shift: float = 3.1
    qwen_image_portrait: tuple[int, int] = (928, 1664)  # 9:16 video
    qwen_image_feed: tuple[int, int] = (1056, 1320)  # 4:5 slides

    # Z-Image-Turbo keyframes.
    zimage_unet: str = "z_image_turbo_bf16.safetensors"
    zimage_clip: str = "qwen_3_4b_fp8_mixed.safetensors"
    zimage_vae: str = "ae.safetensors"
    zimage_steps: int = 9
    zimage_shift: float = 3.0
    zimage_sampler: str = "res_multistep"
    zimage_scheduler: str = "simple"
    # Generation size per canvas aspect; the result is center-cropped and scaled to the canvas.
    zimage_portrait: tuple[int, int] = (1088, 1920)  # 9:16 video
    zimage_feed: tuple[int, int] = (1088, 1360)  # 4:5 slides

    # Remote image API keyframes (projects with keyframe_model "remote"); needs `remote_image_key_file`
    # (or `[backend] remote_image = "mock"`).
    remote_image_model: str = "image-model-1"
    remote_image_quality: str = "high"  # REMOTE_IMAGE_QUALITIES
    remote_image_portrait: tuple[int, int] = (1088, 1920)  # 9:16 video
    remote_image_feed: tuple[int, int] = (1088, 1360)  # 4:5 slides
    remote_image_timeout_s: float = 300.0
    # generated keyframes with a reference image (logo) use /images/edits with this input_fidelity;
    # empty by default because some models reject the field (400 invalid_input_fidelity_model).
    remote_image_input_fidelity: str = ""  # REMOTE_IMAGE_INPUT_FIDELITIES

    # Qwen-Image-Edit-2509; graph kept for character-consistent edits.
    qwen_edit_unet: str = "Qwen-Image-Edit-2509-Q4_K_S.gguf"
    qwen_edit_lora: str = "qwen_edit_2509_lightning_4step.safetensors"
    qwen_edit_clip: str = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    qwen_edit_vae: str = "qwen_image_vae.safetensors"
    qwen_edit_steps: int = 4

    # Wan 2.2 A14B I2V, dual expert, Lightning LoRAs.
    wan_high: str = "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf"
    wan_low: str = "Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf"
    wan_lightning: bool = True
    wan_lora_high: str = "wan22_i2v_lightning_high.safetensors"
    wan_lora_low: str = "wan22_i2v_lightning_low.safetensors"
    wan_clip: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
    wan_vae: str = "wan_2.1_vae.safetensors"
    wan_width: int = 576
    wan_height: int = 1024
    wan_steps: int = 4
    wan_cfg: float = 1.0
    wan_fps: int = 16
    wan_max_frames: int = 81

    # RIFE frame interpolation.
    rife_enabled: bool = True
    rife_ckpt: str = "rife49.pth"
    rife_multiplier: int = 2


@dataclass(frozen=True)
class RenderConfig:
    x264_preset: str = "medium"
    x264_crf: int = 17
    # Ken Burns over image_card keyframes and the hold-with-zoom of end_card/text_card.
    ken_burns_zoom: float = 1.12
    hold_zoom: float = 1.04
    ken_burns_prescale: int = 4
    # Screen replace (device_screen).
    screen_brightness: float = 0.95
    screen_smooth: float = 4.0
    screen_stabilize: float = 1.03
    # device_screen keyframes: keyframe-model attempts (seed, seed+1, ...) until the screen is a single clean
    # green quad; clips fail when the tracked screen is rejected in more than this share of frames.
    screen_keyframe_attempts: int = 3
    screen_max_lost_fraction: float = 0.15
    # Prompt suffixes (English, appended to the script prompt).
    # Both keyframe models run at cfg 1, so negatives are ignored: describe what you want positively.
    scene_style: str = "photorealistic, natural light, realistic textures, plain surfaces without text or signs"
    wan_negative: str = (
        "blurry, low quality, distorted, extra limbs, deformed hands, watermark, text, subtitles, logo, "
        "static frame, jitter, overexposed, morphing objects"
    )
    # Added to the negative for device_screen clips (only effective when wan_cfg > 1).
    wan_screen_negative: str = (
        "white screen, glowing screen, lit display, screen content, user interface on screen, text on screen, "
        "reflections on screen"
    )
    # End card: optional call-to-action button text and footer line; empty = not shown.
    end_card_cta: str = ""
    footer_text: str = ""


@dataclass(frozen=True)
class BackendConfig:
    """Which implementations back the GPU and the remote image API.

    `kind = "mock"` replaces ComfyUI with a deterministic CPU renderer (tests, demos, machines without a GPU);
    `remote_image = "mock"` does the same for the remote image API.
    """

    kind: str = "comfyui"  # BACKEND_KINDS
    remote_image: str = "http"  # REMOTE_IMAGE_BACKENDS


@dataclass(frozen=True)
class Config:
    api_base_url: str
    token: str = field(repr=False)
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_dir: Path | None = None
    state_dir: Path = Path("~/.local/state/media-worker").expanduser()
    work_dir: Path = Path("~/.cache/media-worker").expanduser()
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    chrome: str = "/usr/bin/google-chrome"
    nvidia_smi: str = "nvidia-smi"
    min_free_vram_mb: int = 10000
    claim_wait_s: int = 20
    heartbeat_interval_s: float = 30.0
    request_timeout_s: float = 30.0
    max_retries: int = 5
    comfy_timeout_s: float = 1800.0
    keep_work_dirs: bool = False
    # Remote image API: with the http backend an empty key means no `remote_image` capability.
    remote_image_key: str = field(default="", repr=False)
    remote_image_base_url: str = "https://images.example.com/v1"
    models: ModelConfig = field(default_factory=ModelConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)

    @property
    def pause_file(self) -> Path:
        return self.state_dir / "pause"

    def with_overrides(self, **changes: Any) -> Config:
        return replace(self, **changes)


def _section(cls: type, raw: dict[str, Any], path: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in known:
            raise ConfigError(f"unknown config key {path}.{key}")
        if isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def _expand(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value)))


def valid_token(token: str) -> bool:
    return bool(_TOKEN_RE.match(token))


def valid_api_key(key: str) -> bool:
    return bool(_API_KEY_RE.match(key))


def remote_image_size_problem(size: Any) -> str | None:
    """Why a (width, height) cannot be a remote image size, or None when it can (pure)."""
    if (not isinstance(size, tuple) or len(size) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)):
        return "must be [width, height] in positive integers"
    w, h = size
    if w % 16 or h % 16:
        return "edges must be multiples of 16"
    if max(w, h) > 3 * min(w, h):
        return "aspect ratio must be within 1:3..3:1"
    if not REMOTE_IMAGE_MIN_PIXELS <= w * h <= REMOTE_IMAGE_MAX_PIXELS:
        return f"total pixels must be within {REMOTE_IMAGE_MIN_PIXELS}..{REMOTE_IMAGE_MAX_PIXELS}"
    return None


def _resolve(value: str, base_dir: Path | None) -> Path:
    path = _expand(value)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


def _remote_image_key(raw: dict[str, Any], env: dict[str, str], base_dir: Path | None) -> str:
    """$MEDIA_WORKER_REMOTE_IMAGE_KEY, then `remote_image_key_file`; "" when neither is set. The key is never echoed."""
    key_file = raw.pop("remote_image_key_file", None)
    key = env.get(REMOTE_IMAGE_KEY_ENV, "").strip()
    if not key and key_file:
        if not isinstance(key_file, str):
            raise ConfigError("remote_image_key_file must be a path")
        kf = _resolve(key_file, base_dir)
        try:
            key = kf.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"cannot read remote_image_key_file {kf}: {exc.strerror}") from exc
        if not key:
            raise ConfigError(f"remote_image_key_file {kf} is empty")
    if key and not valid_api_key(key):
        raise ConfigError("remote image API key must be one line without spaces")
    return key


def load_config(path: Path | str, *, env: dict[str, str] | None = None, require_token: bool = True) -> Config:
    env = dict(os.environ) if env is None else env
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return config_from_dict(raw, env=env, require_token=require_token, base_dir=path.parent, source=path)


def config_from_dict(
    raw: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
    require_token: bool = True,
    base_dir: Path | None = None,
    source: Path | None = None,
) -> Config:
    env = {} if env is None else env
    raw = dict(raw)
    models = _section(ModelConfig, raw.pop("models", {}), "models")
    render = _section(RenderConfig, raw.pop("render", {}), "render")
    backend = _section(BackendConfig, raw.pop("backend", {}), "backend")

    token = env.get(TOKEN_ENV) or raw.pop("token", None) or ""
    raw.pop("token", None)
    token_file = raw.pop("token_file", None)
    if not token and token_file:
        tf = _resolve(token_file, base_dir)
        try:
            token = tf.read_text(encoding="utf-8").strip()
        except OSError as exc:
            if require_token:
                raise ConfigError(f"cannot read token_file {tf}: {exc.strerror}") from exc
            token = ""
    token = token.strip()
    if require_token and not token:
        raise ConfigError(f"no worker token: set token_file, token, or ${TOKEN_ENV}")
    if token and not valid_token(token):
        raise ConfigError("worker token must look like <worker uuid>.<43-char base64url secret>")

    remote_key = _remote_image_key(raw, env, base_dir)
    remote_base = raw.pop("remote_image_base_url", Config.remote_image_base_url)
    if not isinstance(remote_base, str) or not remote_base.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ConfigError("remote_image_base_url must be an https URL (plain http is allowed only for localhost)")

    api = raw.pop("api_base_url", None)
    if not isinstance(api, str) or not api.startswith(("https://", "http://")):
        raise ConfigError("api_base_url must be an http(s) URL")
    if api.startswith("http://") and not api.startswith(("http://127.0.0.1", "http://localhost")):
        raise ConfigError("api_base_url must use https (plain http is allowed only for localhost)")

    kwargs: dict[str, Any] = {"api_base_url": api.rstrip("/"), "token": token, "models": models, "render": render,
                              "backend": backend, "remote_image_key": remote_key,
                              "remote_image_base_url": remote_base.rstrip("/")}
    known = {f.name for f in fields(Config)}
    for key, value in raw.items():
        if key not in known or key == "remote_image_key":  # the key itself only comes from the file or the env
            raise ConfigError(f"unknown config key {key}")
        if key in ("state_dir", "work_dir", "comfyui_dir"):
            value = _expand(value)
        kwargs[key] = value
    config = Config(**kwargs)
    if config.min_free_vram_mb < 0:
        raise ConfigError("min_free_vram_mb must be >= 0")
    if not 0 <= config.claim_wait_s <= 25:
        raise ConfigError("claim_wait_s must be within 0..25")
    if config.models.keyframe_model not in KEYFRAME_MODELS:
        raise ConfigError(f"models.keyframe_model must be one of {', '.join(KEYFRAME_MODELS)}")
    if config.models.remote_image_quality not in REMOTE_IMAGE_QUALITIES:
        raise ConfigError(f"models.remote_image_quality must be one of {', '.join(REMOTE_IMAGE_QUALITIES)}")
    for name in ("remote_image_portrait", "remote_image_feed"):
        problem = remote_image_size_problem(getattr(config.models, name))
        if problem:
            raise ConfigError(f"models.{name} {problem}")
    if config.models.remote_image_input_fidelity not in REMOTE_IMAGE_INPUT_FIDELITIES:
        raise ConfigError('models.remote_image_input_fidelity must be one of "", "low", "high"')
    if not config.models.remote_image_timeout_s > 0:
        raise ConfigError("models.remote_image_timeout_s must be > 0")
    if not isinstance(config.models.remote_image_model, str) or not config.models.remote_image_model:
        raise ConfigError("models.remote_image_model must be a non-empty string")
    if config.backend.kind not in BACKEND_KINDS:
        raise ConfigError(f"backend.kind must be one of {', '.join(BACKEND_KINDS)}")
    if config.backend.remote_image not in REMOTE_IMAGE_BACKENDS:
        raise ConfigError(f"backend.remote_image must be one of {', '.join(REMOTE_IMAGE_BACKENDS)}")
    if (config.models.wan_width % 16) or (config.models.wan_height % 16):
        raise ConfigError("models.wan_width/wan_height must be multiples of 16")
    if (config.models.wan_max_frames - 1) % 4:
        raise ConfigError("models.wan_max_frames must be 4n+1")
    if source is not None and token and "token" in _raw_keys(source):
        _warn_if_world_readable(source)
    return config


def _raw_keys(source: Path) -> set[str]:
    try:
        return set(tomllib.loads(source.read_text(encoding="utf-8")).keys())
    except (OSError, tomllib.TOMLDecodeError):
        return set()


def _warn_if_world_readable(path: Path) -> None:
    import logging

    try:
        mode = path.stat().st_mode
    except OSError:
        return
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        logging.getLogger(__name__).warning("config file %s contains the token and is readable by others; chmod 600 it", path)
