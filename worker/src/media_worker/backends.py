"""Builds the adapters (GPU backend, Chrome renderer, remote image client) a `Config` selects."""

from __future__ import annotations

from typing import Any

from .chrome import ChromeRenderer
from .comfy import ComfyClient
from .config import Config
from .mock import MockComfy, MockRemoteImage
from .remote_image import RemoteImageClient


def build_comfy(config: Config) -> Any:
    if config.backend.kind == "mock":
        return MockComfy()
    return ComfyClient(config.comfyui_url, comfyui_dir=config.comfyui_dir)


def build_remote(config: Config, *, user_agent: str) -> Any:
    """The remote image client, a mock, or None when the capability is not configured."""
    if config.backend.remote_image == "mock":
        return MockRemoteImage()
    return RemoteImageClient.from_config(config, user_agent=user_agent)


def build_adapters(config: Config, *, user_agent: str) -> tuple[Any, ChromeRenderer, Any]:
    return build_comfy(config), ChromeRenderer(config.chrome), build_remote(config, user_agent=user_agent)
